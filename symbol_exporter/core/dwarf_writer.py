"""Emit DWARF 4 debug information for exported symbols and their types.

One compile unit is written to ``.debug_info``; its abbreviation table
(``.debug_abbrev``) is generated from the entry shapes actually used, names
are shared through ``.debug_str`` (``DW_FORM_strp``) and the address ranges of
split functions go to ``.debug_ranges``:

* ``DW_TAG_compile_unit`` - producer, language (C99, C++ or Rust, detected
  from the mangling of the names unless given), name, optional ``comp_dir``
  and the code range (``low_pc``/``high_pc``, or ``DW_AT_ranges`` when the code
  is not contiguous);
* types - ``DW_TAG_base_type``, ``pointer_type``, ``const_type``,
  ``volatile_type``, ``typedef``, ``structure_type``/``union_type``/
  with ``DW_TAG_inheritance`` (base classes) and ``DW_TAG_member`` children
  (``data_member_location``, or ``data_bit_offset``/``bit_size`` for
  bit-fields), ``enumeration_type``
  with ``DW_TAG_enumerator`` children, ``array_type`` with a
  ``subrange_type`` and ``subroutine_type``; references are ``DW_FORM_ref4``
  (``ref8`` in 64-bit DWARF), so recursive types are fine;
* scopes - ``DW_TAG_namespace`` for each namespace of the qualified symbol and
  type names; types named ``ns::Cls`` are declared in their namespace as
  ``Cls``, and a scope that is a known structure, union or class is that
  type's own entry: its methods and static data members are declared in it
  (``DW_AT_declaration``) and defined at the unit level with
  ``DW_AT_specification``, as compilers emit out-of-line member definitions;
* ``DW_TAG_subprogram`` - name, ``linkage_name``, ``external`` (not for local
  symbols), ``prototyped`` (when the prototype is known), ``noreturn``, ``low_pc``/``high_pc`` or
  ``DW_AT_ranges`` plus ``DW_AT_entry_pc`` (the entry chunk listed first), the
  return type, and ``DW_TAG_formal_parameter``/``unspecified_parameters``
  children;
* ``DW_TAG_variable`` - one per typed data object, located with ``DW_OP_addr``.

The unit uses the 32-bit DWARF format and switches to the 64-bit format when
an offset or the unit would not fit 32 bits.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Callable, Iterable, Sequence, cast

from . import dwarf_format as dw
from .arch import ArchSpec, resolve_arch
from .byte_reader import encode_sleb128, encode_uleb128
from .elf_writer import ExtraSection, build_elf
from .errors import ExportError
from .layout import Section
from .models import (
    AGGREGATE_ENCODINGS,
    BASE_ENCODINGS,
    DERIVED_ENCODINGS,
    MAX_SCOPE_DEPTH,
    Symbol,
    SymbolBinding,
    SymbolKind,
    TypeEncoding,
    TypeInfo,
    derived_type_name,
    dwarf_type_name,
    normalize_symbols,
    normalize_types,
    validate_name,
)
from .names import detect_language, split_qualified_name

__all__ = [
    "DEFAULT_CU_NAME",
    "DWARF_VERSION",
    "DebugSections",
    "PRODUCER",
    "build_debug_info",
    "debug_sections",
    "write_dwarf",
]

DWARF_VERSION = 4
PRODUCER = "symbol_exporter"
DEFAULT_CU_NAME = "exported_symbols"

#: 32-bit DWARF unit lengths and offsets must stay below the 0xfffffff0 escape values.
_MAX_UNIT_LENGTH = 0xFFFFFFEF
#: Limit for the 64-bit format (far beyond anything that fits in memory).
_MAX_UNIT_LENGTH_64 = (1 << 62) - 1
#: Gaps between functions up to this size (alignment padding) do not split the compile unit's ranges.
CU_GAP = 256

_ATE = MappingProxyType(
    {
        TypeEncoding.SIGNED: dw.DW_ATE_signed,
        TypeEncoding.UNSIGNED: dw.DW_ATE_unsigned,
        TypeEncoding.SIGNED_CHAR: dw.DW_ATE_signed_char,
        TypeEncoding.UNSIGNED_CHAR: dw.DW_ATE_unsigned_char,
        TypeEncoding.BOOLEAN: dw.DW_ATE_boolean,
        TypeEncoding.FLOAT: dw.DW_ATE_float,
        TypeEncoding.UTF: dw.DW_ATE_UTF,
    }
)
_AGGREGATE_TAGS = MappingProxyType({TypeEncoding.STRUCT: dw.DW_TAG_structure_type,
                                    TypeEncoding.UNION: dw.DW_TAG_union_type,
                                    TypeEncoding.CLASS: dw.DW_TAG_class_type})
_MODIFIER_TAGS = MappingProxyType({TypeEncoding.POINTER: dw.DW_TAG_pointer_type,
                                   TypeEncoding.CONST: dw.DW_TAG_const_type,
                                   TypeEncoding.VOLATILE: dw.DW_TAG_volatile_type,
                                   TypeEncoding.TYPEDEF: dw.DW_TAG_typedef})


@dataclass(frozen=True, slots=True)
class DebugSections:
    """Contents of the DWARF sections for one compile unit."""

    abbrev: bytes
    info: bytes
    strings: bytes
    ranges: bytes
    offset_size: int

    def extra_sections(self) -> tuple[ExtraSection, ...]:
        """The sections as :class:`~.elf_writer.ExtraSection` objects for :func:`~.elf_writer.build_elf`."""
        sections = [ExtraSection(".debug_abbrev", self.abbrev), ExtraSection(".debug_info", self.info),
                    ExtraSection(".debug_str", self.strings, flags=0x30, entsize=1)]
        if self.ranges:
            sections.append(ExtraSection(".debug_ranges", self.ranges))
        return tuple(sections)


class _TooLarge(Exception):
    """The 32-bit DWARF format cannot hold the output."""


class _Strings:
    __slots__ = ("buffer", "offsets")

    def __init__(self) -> None:
        self.buffer = bytearray()
        self.offsets: dict[str, int] = {}

    def add(self, text: str) -> int:
        offset = self.offsets.get(text)
        if offset is None:
            offset = len(self.buffer)
            self.buffer += text.encode("utf-8") + b"\x00"
            self.offsets[text] = offset
        return offset


class _Encoder:
    """Appends DIEs to ``.debug_info`` with abbreviations generated on first use."""

    def __init__(self, spec: ArchSpec, offset_size: int, limit: int) -> None:
        self.spec = spec
        self.order = spec.byte_order
        self.address_size = spec.address_size
        self.offset_size = offset_size
        self.header_size = 11 if offset_size == 4 else 23
        self.offset_limit = 0xFFFFFFFF if offset_size == 4 else (1 << 64) - 1
        self.limit = limit
        self.ref_form = dw.DW_FORM_ref4 if offset_size == 4 else dw.DW_FORM_ref8
        self.ref_size = 4 if offset_size == 4 else 8
        self.high_pc_form = dw.DW_FORM_data8 if spec.address_size == 8 else dw.DW_FORM_data4
        self.body = bytearray()
        self.abbrev = bytearray()
        self.codes: dict[tuple, int] = {}
        self.strings = _Strings()
        self.ranges = bytearray()
        self.offsets: dict[str, int] = {}
        self.patches: list[tuple[int, str]] = []

    # -- primitives -----------------------------------------------------------------------------

    def position(self) -> int:
        return self.header_size + len(self.body)

    def check_size(self) -> None:
        if 2 + self.offset_size + 1 + len(self.body) > self.limit:
            raise _TooLarge

    def code(self, tag: int, children: bool, specs: tuple[tuple[int, int], ...]) -> bytes:
        key = (tag, children, specs)
        code = self.codes.get(key)
        if code is None:
            code = len(self.codes) + 1
            self.codes[key] = code
            out = self.abbrev
            out += encode_uleb128(code) + encode_uleb128(tag)
            out.append(dw.DW_CHILDREN_yes if children else dw.DW_CHILDREN_no)
            for attribute, form in specs:
                out += encode_uleb128(attribute) + encode_uleb128(form)
            out += b"\x00\x00"
        return encode_uleb128(code)

    def offset(self, value: int) -> bytes:
        if value > self.offset_limit:
            raise _TooLarge
        return value.to_bytes(self.offset_size, self.order)

    def strp(self, text: str) -> bytes:
        return self.offset(self.strings.add(text))

    def address(self, value: int, what: str) -> bytes:
        if value > self.spec.max_address:
            raise ExportError(f"{what} {value:#x} does not fit a {self.spec.bits}-bit address")
        return value.to_bytes(self.address_size, self.order)

    def length(self, value: int, start: int, what: str) -> bytes:
        if value > self.spec.max_address or start + value > self.spec.max_address + 1:
            raise ExportError(f"{what} length {value:#x} does not fit the {self.spec.bits}-bit address space")
        return value.to_bytes(self.address_size, self.order)

    def reference(self, key: str, at: int) -> bytes:
        """``DW_FORM_ref*`` to the type ``key``; ``at`` is where the value will be written in ``body``."""
        target = self.offsets.get(key)
        if target is None:
            self.patches.append((at, key))
            return bytes(self.ref_size)
        return target.to_bytes(self.ref_size, self.order)

    def emit(self, tag: int, children: bool, attributes: Sequence[tuple[int, int, object]]) -> None:
        """Append one DIE; attribute values are already-encoded ``bytes`` or a type key (``str``) for refs."""
        specs = tuple((attribute, form) for attribute, form, _ in attributes)
        self.body += self.code(tag, children, specs)
        for _, form, value in attributes:
            if isinstance(value, str):
                self.body += self.reference(value, len(self.body))
            else:
                self.body += value  # type: ignore[operator]

    def end_children(self) -> None:
        self.body.append(0)

    def range_list(self, ranges: Sequence[tuple[int, int]], cu_base: int) -> bytes:
        """Append a ``.debug_ranges`` list (entries relative to ``cu_base``); return its ``sec_offset``."""
        offset = len(self.ranges)
        for start, end in ranges:
            low = start - cu_base
            # DWARF 2-4 range entries hold addresses, so an exclusive end at the top of the address space
            # (2**bits) cannot be written: the entry ends one byte early instead.
            high = min(end - cu_base, self.spec.max_address)
            self.ranges += low.to_bytes(self.address_size, self.order)
            self.ranges += high.to_bytes(self.address_size, self.order)
        self.ranges += bytes(2 * self.address_size)
        return self.offset(offset)

    def finish(self) -> DebugSections:
        for at, key in self.patches:
            self.body[at:at + self.ref_size] = self.offsets[key].to_bytes(self.ref_size, self.order)
        self.abbrev.append(0)
        unit_length = 2 + self.offset_size + 1 + len(self.body)
        if unit_length > self.limit:
            raise _TooLarge
        if self.offset_size == 4:
            header = unit_length.to_bytes(4, self.order)
        else:
            header = b"\xff\xff\xff\xff" + unit_length.to_bytes(8, self.order)
        header += DWARF_VERSION.to_bytes(2, self.order) + bytes(self.offset_size) + bytes((self.address_size,))
        return DebugSections(bytes(self.abbrev), header + bytes(self.body), bytes(self.strings.buffer),
                             bytes(self.ranges), self.offset_size)


def _udata(value: int) -> bytes:
    return encode_uleb128(value)


def _emittable_types(types: Sequence[TypeInfo]) -> dict[str, TypeInfo]:
    """Types whose hard dependencies exist (array elements, function parameter types).

    Other references to missing types are dropped when the DIE is written: a
    pointer, typedef or modifier then refers to ``void`` and a member is left out.
    """
    by_name = {info.name: info for info in types}
    dependents: dict[str, list[str]] = {}
    removed: list[str] = []
    for info in types:
        hard = [info.target] if info.encoding is TypeEncoding.ARRAY else []
        if info.encoding is TypeEncoding.FUNCTION:
            hard += list(info.params)
        for name in hard:
            if name not in by_name:
                removed.append(info.name)
            else:
                dependents.setdefault(name, []).append(info.name)
    gone: set[str] = set()
    while removed:
        name = removed.pop()
        if name in gone:
            continue
        gone.add(name)
        removed.extend(dependents.get(name, ()))
    return {name: info for name, info in by_name.items() if name not in gone}


def _code_extents(symbols: Sequence[Symbol], base: int) -> list[tuple[int, int]]:
    """Absolute code ranges of all functions, merged across gaps of up to :data:`CU_GAP` bytes.

    A size-0 function counts as one byte.
    """
    extents = []
    for symbol in symbols:
        if symbol.kind is not SymbolKind.FUNC or symbol.symtab_only:
            continue
        if symbol.ranges:
            extents += [(base + start, base + end) for start, end in symbol.ranges]
        extents.append((base + symbol.addr, base + symbol.addr + max(symbol.size, 1)))
    extents.sort()
    merged: list[list[int]] = []
    for start, end in extents:
        if merged and start <= merged[-1][1] + CU_GAP:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(start, end) for start, end in merged]


#: Key prefix of member declarations in ``_Encoder.offsets`` (type names cannot contain NUL).
_DECLARATION_KEY = "\x00declaration:"


class _Scope:
    """One scope of the DIE tree: the compile unit, a namespace, a class type or a class declaration.

    ``kind`` is ``"unit"``, ``"namespace"``, ``"class"`` (the ``DW_TAG_*_type``
    entry of the known type ``type_key``) or ``"declaration"`` (an incomplete
    ``DW_TAG_structure_type`` for a scope below a class that is not a known
    type: only classes can be nested in classes).  ``types`` are the
    ``(key, DW_AT_name)`` pairs of the other types declared in the scope.
    """

    __slots__ = ("name", "kind", "type_key", "types", "symbols", "children")

    def __init__(self, name: str, kind: str, type_key: str | None = None) -> None:
        self.name = name
        self.kind = kind
        self.type_key = type_key
        self.types: list[tuple[str, str]] = []
        self.symbols: list[Symbol] = []
        self.children: dict[str, _Scope] = {}

    @property
    def is_class(self) -> bool:
        return self.kind in ("class", "declaration")

    def resolve(self, path: Sequence[str], classes: dict[tuple[str, ...], str]) -> "_Scope":
        """The scope for ``path`` below this one (the unit), created on first use."""
        node = self
        for depth, part in enumerate(path):
            child = node.children.get(part)
            if child is None:
                key = classes.get(tuple(path[:depth + 1]))
                kind = "class" if key is not None else ("declaration" if node.is_class else "namespace")
                child = node.children[part] = _Scope(part, kind, key)
            node = child
        return node


def _type_placement(info: TypeInfo) -> tuple[tuple[str, ...], str] | None:
    """``(scope, DW_AT_name)`` of a named aggregate, enumeration or typedef with a qualified name.

    ``class ns::Cls`` is declared in namespace (or class) ``ns`` as ``Cls``.
    Names that do not split back into exactly the same text, such as
    ``ns :: x`` or ``f(int)::local``, stay whole at the compile-unit level.
    """
    if info.encoding not in AGGREGATE_ENCODINGS and info.encoding not in (TypeEncoding.ENUM, TypeEncoding.TYPEDEF):
        return None
    text = dwarf_type_name(info)
    if text is None or "::" not in text:
        return None
    scope, local = split_qualified_name(text)
    if not scope or len(scope) > MAX_SCOPE_DEPTH or "::".join(scope + (local,)) != text:
        return None
    return scope, local


def _class_types(known: dict[str, TypeInfo]) -> dict[tuple[str, ...], str]:
    """Qualified-name path -> key of the named structure, union or class that defines that scope.

    When several types share a qualified name (``struct X`` and ``class X``),
    a definition wins over a declaration, then the smaller key.
    """
    classes: dict[tuple[str, ...], str] = {}
    for key, info in known.items():
        if info.encoding not in AGGREGATE_ENCODINGS or info.anonymous:
            continue
        placement = _type_placement(info)
        if placement is not None:
            path = placement[0] + (placement[1],)
        else:
            text = dwarf_type_name(info)
            if text is None or "::" in text:
                continue
            path = (text,)
        current = classes.get(path)
        if current is None or (info.declaration, key) < (known[current].declaration, current):
            classes[path] = key
    return classes


def _object_pointer(parameter_type: str | None, class_key: str | None, known: dict[str, TypeInfo]) -> bool:
    """Whether ``parameter_type`` is a pointer to the class ``class_key`` (possibly const/volatile)."""
    info = known.get(parameter_type) if parameter_type is not None else None
    if class_key is None or info is None or info.encoding is not TypeEncoding.POINTER:
        return False
    target = info.target
    for _ in range(2):
        inner = known.get(target) if target is not None else None
        if inner is None or inner.encoding not in (TypeEncoding.CONST, TypeEncoding.VOLATILE):
            break
        target = inner.target
    return target == class_key


def _encode(symbols: Sequence[Symbol], types: Sequence[TypeInfo], spec: ArchSpec, base: int, cu_name: str,
            comp_dir: str | None, language: int, offset_size: int, limit: int) -> DebugSections:
    out = _Encoder(spec, offset_size, limit)
    known = _emittable_types(types)

    extents = _code_extents(symbols, base)
    for start, end in extents:
        if end > spec.max_address + 1:
            raise ExportError(f"function code range {start:#x}..{end:#x} does not fit the {spec.bits}-bit address "
                              "space")
    cu_attributes: list[tuple[int, int, object]] = [
        (dw.DW_AT_producer, dw.DW_FORM_strp, out.strp(PRODUCER)),
        (dw.DW_AT_language, dw.DW_FORM_data2, language.to_bytes(2, out.order)),
        (dw.DW_AT_name, dw.DW_FORM_strp, out.strp(cu_name)),
    ]
    if comp_dir is not None:
        cu_attributes.append((dw.DW_AT_comp_dir, dw.DW_FORM_strp, out.strp(comp_dir)))
    if len(extents) > 1:
        cu_base = 0
        cu_attributes.append((dw.DW_AT_low_pc, dw.DW_FORM_addr, out.address(0, "compile unit low_pc")))
        cu_attributes.append((dw.DW_AT_ranges, dw.DW_FORM_sec_offset, out.range_list(extents, 0)))
    else:
        cu_base = extents[0][0] if extents else 0
        cu_size = extents[0][1] - cu_base if extents else 0
        cu_attributes.append((dw.DW_AT_low_pc, dw.DW_FORM_addr, out.address(cu_base, "compile unit low_pc")))
        cu_attributes.append((dw.DW_AT_high_pc, out.high_pc_form, out.length(cu_size, cu_base, "compile unit")))
    out.emit(dw.DW_TAG_compile_unit, True, cu_attributes)

    def type_ref(name: str | None) -> str | None:
        return name if name is not None and name in known else None

    # -- the scope tree: namespaces, classes and what is declared in them ---------------------
    classes = _class_types(known)
    root = _Scope("", "unit")
    for path in sorted(classes):
        root.resolve(path, classes)
    class_keys = set(classes.values())
    unit_types: list[TypeInfo] = []
    for info in types:
        if info.name not in known or info.name in class_keys:
            continue
        placement = _type_placement(info)
        if placement is None:
            unit_types.append(info)
        else:
            root.resolve(placement[0], classes).types.append((info.name, placement[1]))
    for symbol in symbols:
        if symbol.kind is SymbolKind.LABEL or symbol.symtab_only:
            continue
        if symbol.kind is SymbolKind.OBJECT and type_ref(symbol.type_name) is None:
            continue
        root.resolve(symbol.scope, classes).symbols.append(symbol)

    # -- emission -------------------------------------------------------------------------------
    members: list[tuple[Symbol, str]] = []  # class members, defined after the tree

    def emit_contents(node: _Scope) -> None:
        for key, local in node.types:
            out.offsets[key] = out.position()
            _emit_type(out, known[key], type_ref, name=local)
            out.check_size()
        for name in sorted(node.children):
            emit_scope(node.children[name])
        for symbol in node.symbols:
            if node.is_class:
                key = f"{_DECLARATION_KEY}{len(members)}"
                out.offsets[key] = out.position()
                _emit_declaration(out, symbol, type_ref,
                                  lambda name, node=node: _object_pointer(name, node.type_key, known))
                members.append((symbol, key))
            else:
                _emit_symbol(out, symbol, base, cu_base, type_ref)
            out.check_size()

    def emit_scope(node: _Scope) -> None:
        if node.kind == "class":
            key = cast(str, node.type_key)
            out.offsets[key] = out.position()
            nested = bool(node.types or node.children or node.symbols)
            _emit_type(out, known[key], type_ref, name=node.name,
                       extra=(lambda: emit_contents(node)) if nested else None)
            out.check_size()
            return
        if node.kind == "namespace":
            out.emit(dw.DW_TAG_namespace, True, [(dw.DW_AT_name, dw.DW_FORM_strp, out.strp(node.name))])
        else:
            out.emit(dw.DW_TAG_structure_type, True, [(dw.DW_AT_name, dw.DW_FORM_strp, out.strp(node.name)),
                                                      (dw.DW_AT_declaration, dw.DW_FORM_flag_present, b"")])
        emit_contents(node)
        out.end_children()

    for info in unit_types:
        out.offsets[info.name] = out.position()
        _emit_type(out, info, type_ref)
        out.check_size()
    emit_contents(root)
    for symbol, key in members:
        _emit_symbol(out, symbol, base, cu_base, type_ref, specification=key)
        out.check_size()
    out.end_children()  # the compile unit
    return out.finish()


def _emit_type(out: _Encoder, info: TypeInfo, type_ref, *, name: str | None = None,
               extra: Callable[[], None] | None = None) -> None:
    """Append the DIE of ``info``; ``name`` replaces its ``DW_AT_name`` (the unqualified name in a scope).

    ``extra`` (aggregates only) appends further children after the members:
    nested types and member declarations.
    """
    encoding = info.encoding
    target = type_ref(info.target)
    if encoding in DERIVED_ENCODINGS:
        # Anonymous unless the name differs from the canonical one for what is actually referenced.
        canonical = derived_type_name(encoding, target, count=info.count, params=info.params,
                                      variadic=info.variadic)
        name_text = None if canonical == info.name else info.name
    else:
        name_text = dwarf_type_name(info) if name is None else name
    named = [] if name_text is None else [(dw.DW_AT_name, dw.DW_FORM_strp, out.strp(name_text))]
    typed = [] if target is None else [(dw.DW_AT_type, out.ref_form, target)]
    if encoding in BASE_ENCODINGS:
        out.emit(dw.DW_TAG_base_type, False, named + [
            (dw.DW_AT_encoding, dw.DW_FORM_data1, bytes((_ATE[encoding],))),
            (dw.DW_AT_byte_size, dw.DW_FORM_udata, _udata(info.size))])
    elif encoding is TypeEncoding.POINTER:
        out.emit(dw.DW_TAG_pointer_type, False,
                 named + [(dw.DW_AT_byte_size, dw.DW_FORM_udata, _udata(info.size))] + typed)
    elif encoding in _MODIFIER_TAGS:
        out.emit(_MODIFIER_TAGS[encoding], False, named + typed)
    elif encoding in AGGREGATE_ENCODINGS:
        members = [member for member in info.members if type_ref(member.type_name) is not None]
        attributes = list(named)
        if info.declaration:
            attributes.append((dw.DW_AT_declaration, dw.DW_FORM_flag_present, b""))
        else:
            attributes.append((dw.DW_AT_byte_size, dw.DW_FORM_udata, _udata(info.size)))
        children = bool(members) or extra is not None
        out.emit(_AGGREGATE_TAGS[encoding], children, attributes)
        for member in members:
            attributes = [] if member.name is None else [(dw.DW_AT_name, dw.DW_FORM_strp, out.strp(member.name))]
            attributes.append((dw.DW_AT_type, out.ref_form, member.type_name))
            if member.inheritance:
                attributes.append((dw.DW_AT_data_member_location, dw.DW_FORM_udata, _udata(member.offset)))
                out.emit(dw.DW_TAG_inheritance, False, attributes)
                continue
            if member.bit_size:
                attributes += [(dw.DW_AT_data_bit_offset, dw.DW_FORM_udata, _udata(member.bit_offset)),
                               (dw.DW_AT_bit_size, dw.DW_FORM_udata, _udata(member.bit_size))]
            else:
                attributes.append((dw.DW_AT_data_member_location, dw.DW_FORM_udata, _udata(member.offset)))
            out.emit(dw.DW_TAG_member, False, attributes)
        if extra is not None:
            extra()
        if children:
            out.end_children()
    elif encoding is TypeEncoding.ENUM:
        attributes = named + typed + [(dw.DW_AT_byte_size, dw.DW_FORM_udata, _udata(info.size))]
        if info.declaration:
            attributes.append((dw.DW_AT_declaration, dw.DW_FORM_flag_present, b""))
        out.emit(dw.DW_TAG_enumeration_type, bool(info.enumerators), attributes)
        for enumerator in info.enumerators:
            value = enumerator.value
            constant = ((dw.DW_AT_const_value, dw.DW_FORM_sdata, encode_sleb128(value)) if value < 0
                        else (dw.DW_AT_const_value, dw.DW_FORM_udata, _udata(value)))
            out.emit(dw.DW_TAG_enumerator, False, [(dw.DW_AT_name, dw.DW_FORM_strp, out.strp(enumerator.name)),
                                                    constant])
        if info.enumerators:
            out.end_children()
    elif encoding is TypeEncoding.ARRAY:
        sized = [(dw.DW_AT_byte_size, dw.DW_FORM_udata, _udata(info.size))] if info.size else []
        out.emit(dw.DW_TAG_array_type, True, named + sized + typed)
        count = [] if info.count is None else [(dw.DW_AT_count, dw.DW_FORM_udata, _udata(info.count))]
        out.emit(dw.DW_TAG_subrange_type, False, count)
        out.end_children()
    else:  # TypeEncoding.FUNCTION
        children = bool(info.params) or info.variadic
        out.emit(dw.DW_TAG_subroutine_type, children,
                 named + [(dw.DW_AT_prototyped, dw.DW_FORM_flag_present, b"")] + typed)
        for parameter in info.params:
            out.emit(dw.DW_TAG_formal_parameter, False, [(dw.DW_AT_type, out.ref_form, parameter)])
        if info.variadic:
            out.emit(dw.DW_TAG_unspecified_parameters, False, [])
        if children:
            out.end_children()


def _emit_parameters(out: _Encoder, symbol: Symbol, type_ref, artificial: Callable[[str | None], bool] | None) -> None:
    """``formal_parameter`` and ``unspecified_parameters`` children; ``artificial`` marks an implicit ``this``."""
    for index, parameter in enumerate(symbol.params or ()):
        attributes: list[tuple[int, int, object]] = []
        if parameter.name is not None:
            attributes.append((dw.DW_AT_name, dw.DW_FORM_strp, out.strp(parameter.name)))
        parameter_type = type_ref(parameter.type_name)
        if parameter_type is not None:
            attributes.append((dw.DW_AT_type, out.ref_form, parameter_type))
        if index == 0 and artificial is not None and parameter.name == "this" and artificial(parameter_type):
            attributes.append((dw.DW_AT_artificial, dw.DW_FORM_flag_present, b""))
        out.emit(dw.DW_TAG_formal_parameter, False, attributes)
    if symbol.variadic:
        out.emit(dw.DW_TAG_unspecified_parameters, False, [])


def _has_parameters(symbol: Symbol) -> bool:
    return bool(symbol.params) or symbol.variadic


def _emit_declaration(out: _Encoder, symbol: Symbol, type_ref, artificial: Callable[[str | None], bool]) -> None:
    """The declaration of a class member: a method (``DW_TAG_subprogram``) or a static data member.

    The definition that :func:`_emit_symbol` writes later refers to it with
    ``DW_AT_specification``, as compilers do for out-of-line member
    definitions; names, linkage name, type and prototype are on the
    declaration.  A first parameter ``this`` that points to the class is
    marked ``DW_AT_artificial``, which makes the method a non-static member.
    """
    attributes: list[tuple[int, int, object]] = [(dw.DW_AT_name, dw.DW_FORM_strp, out.strp(symbol.dwarf_name))]
    if symbol.linkage_name is not None:
        attributes.append((dw.DW_AT_linkage_name, dw.DW_FORM_strp, out.strp(symbol.linkage_name)))
    if symbol.kind is SymbolKind.OBJECT:
        # DWARF 4 static data member: a member declaration without a location (always external).
        attributes += [(dw.DW_AT_type, out.ref_form, symbol.type_name),
                       (dw.DW_AT_external, dw.DW_FORM_flag_present, b""),
                       (dw.DW_AT_declaration, dw.DW_FORM_flag_present, b"")]
        out.emit(dw.DW_TAG_member, False, attributes)
        return
    if symbol.binding is not SymbolBinding.LOCAL:
        attributes.append((dw.DW_AT_external, dw.DW_FORM_flag_present, b""))
    attributes.append((dw.DW_AT_declaration, dw.DW_FORM_flag_present, b""))
    if symbol.params is not None:
        attributes.append((dw.DW_AT_prototyped, dw.DW_FORM_flag_present, b""))
    if symbol.noreturn:
        attributes.append((dw.DW_AT_noreturn, dw.DW_FORM_flag_present, b""))
    returns = type_ref(symbol.type_name)
    if returns is not None:
        attributes.append((dw.DW_AT_type, out.ref_form, returns))
    children = _has_parameters(symbol)
    out.emit(dw.DW_TAG_subprogram, children, attributes)
    _emit_parameters(out, symbol, type_ref, artificial)
    if children:
        out.end_children()


def _emit_symbol(out: _Encoder, symbol: Symbol, base: int, cu_base: int, type_ref,
                 specification: str | None = None) -> None:
    """The definition of a function or variable; with ``specification`` that of a declared class member."""
    low = base + symbol.addr
    attributes: list[tuple[int, int, object]]
    if specification is not None:
        attributes = [(dw.DW_AT_specification, out.ref_form, specification)]
    else:
        attributes = [(dw.DW_AT_name, dw.DW_FORM_strp, out.strp(symbol.dwarf_name))]
        if symbol.linkage_name is not None:
            attributes.append((dw.DW_AT_linkage_name, dw.DW_FORM_strp, out.strp(symbol.linkage_name)))
        if symbol.binding is not SymbolBinding.LOCAL:
            attributes.append((dw.DW_AT_external, dw.DW_FORM_flag_present, b""))
    if symbol.kind is SymbolKind.OBJECT:
        expression = bytes((dw.DW_OP_addr,)) + out.address(low, f"variable {symbol.name!r} address")
        attributes.append((dw.DW_AT_location, dw.DW_FORM_exprloc, _udata(len(expression)) + expression))
        if specification is None:
            attributes.append((dw.DW_AT_type, out.ref_form, symbol.type_name))
        out.emit(dw.DW_TAG_variable, False, attributes)
        return
    if specification is None:
        if symbol.params is not None:
            attributes.append((dw.DW_AT_prototyped, dw.DW_FORM_flag_present, b""))
        if symbol.noreturn:
            attributes.append((dw.DW_AT_noreturn, dw.DW_FORM_flag_present, b""))
    entry = out.address(low, f"function {symbol.name!r} address")
    if len(symbol.ranges) > 1:
        ordered = sorted(symbol.ranges, key=lambda item: (not item[0] <= symbol.addr < item[1], item[0]))
        absolute = [(base + start, base + end) for start, end in ordered]
        attributes.append((dw.DW_AT_ranges, dw.DW_FORM_sec_offset, out.range_list(absolute, cu_base)))
        attributes.append((dw.DW_AT_entry_pc, dw.DW_FORM_addr, entry))
    else:
        attributes.append((dw.DW_AT_low_pc, dw.DW_FORM_addr, entry))
        if symbol.size > 0:
            attributes.append((dw.DW_AT_high_pc, out.high_pc_form,
                               out.length(symbol.size, low, f"function {symbol.name!r}")))
    if specification is None:
        returns = type_ref(symbol.type_name)
        if returns is not None:
            attributes.append((dw.DW_AT_type, out.ref_form, returns))
    children = _has_parameters(symbol)
    out.emit(dw.DW_TAG_subprogram, children, attributes)
    _emit_parameters(out, symbol, type_ref, None)
    if children:
        out.end_children()


def build_debug_info(symbols: Sequence[Symbol], types: Sequence[TypeInfo], spec: ArchSpec | str, base: int,
                     cu_name: str = DEFAULT_CU_NAME, *, comp_dir: str | None = None,
                     language: int | None = None) -> DebugSections:
    """Encode the compile unit and its abbreviation, string and range tables.

    ``symbols`` and ``types`` must already be normalised.  References to
    types that are not in ``types`` are dropped (a function then returns
    ``void``, a data object gets no ``DW_TAG_variable``, a pointer points to
    ``void``); array and function types whose element or parameter types are
    missing are left out.  ``language`` (a ``DW_LANG_*`` value) defaults to
    the one the symbols' mangled names indicate.
    """
    spec = resolve_arch(spec)
    cu_name = validate_name(cu_name, "compile unit name")
    if comp_dir is not None:
        comp_dir = validate_name(comp_dir, "compilation directory")
    if isinstance(base, bool) or not isinstance(base, int) or not 0 <= base <= spec.max_address:
        raise ExportError(f"base address {base!r} does not fit a {spec.bits}-bit target")
    if language is None:
        language = detect_language(symbol.linkage_name or symbol.name for symbol in symbols
                                   if symbol.kind is not SymbolKind.LABEL)
    elif isinstance(language, bool) or not isinstance(language, int) or not 0 <= language <= 0xFFFF:
        raise ExportError("language must be a DW_LANG_* value")
    try:
        return _encode(symbols, types, spec, base, cu_name, comp_dir, language, 4, _MAX_UNIT_LENGTH)
    except _TooLarge:
        pass
    try:
        return _encode(symbols, types, spec, base, cu_name, comp_dir, language, 8, _MAX_UNIT_LENGTH_64)
    except _TooLarge:
        raise ExportError("debug information exceeds the DWARF size limit") from None


def debug_sections(symbols: Iterable[Symbol], types: Iterable[TypeInfo], arch: str | ArchSpec, base: int = 0,
                   *, cu_name: str = DEFAULT_CU_NAME, comp_dir: str | None = None,
                   language: int | None = None) -> DebugSections:
    """Return the DWARF section contents for ``symbols`` and ``types``."""
    spec = resolve_arch(arch)
    return build_debug_info(normalize_symbols(symbols), normalize_types(types), spec, base, cu_name,
                            comp_dir=comp_dir, language=language)


def write_dwarf(symbols: Iterable[Symbol], types: Iterable[TypeInfo], arch: str | ArchSpec, base: int = 0,
                *, cu_name: str = DEFAULT_CU_NAME, comp_dir: str | None = None, language: int | None = None,
                sections: Sequence[Section] | None = None, build_id: bytes | None = None) -> bytes:
    """Return an ELF symbol file with ``.symtab`` plus the ``.debug_*`` sections.

    ``types`` is the type graph; ``Symbol.type_name`` refers to it by name
    (return type for functions, object type for data).  ``sections`` and
    ``build_id`` are passed to :func:`~.elf_writer.build_elf`.
    """
    spec = resolve_arch(arch)
    normalized = normalize_symbols(symbols)
    type_list = normalize_types(types)
    debug = build_debug_info(normalized, type_list, spec, base, cu_name, comp_dir=comp_dir, language=language)
    return build_elf(normalized, spec, base, debug.extra_sections(), sections=sections, build_id=build_id)
