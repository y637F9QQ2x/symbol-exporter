"""Bounds-checked DWARF reader: abbreviation tables, ``.debug_info`` DIE trees
and a summary of the functions, variables and types they describe.

Handles DWARF versions 2-5 (32- and 64-bit formats) and every standard
attribute form plus the common GNU extensions.  The DIE tree is built
iteratively (no recursion) and every count, length and nesting level is
capped; malformed input raises :class:`~.errors.ParseError` only.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from types import MappingProxyType
from typing import Sequence

from . import dwarf_format as dw
from .byte_reader import Budget, ByteReader, as_bytes, cstring_at
from .errors import ExportError, ParseError, guard_parser
from .models import (
    MAX_NAME_BYTES,
    MAX_PARAMETERS,
    MAX_SCOPE_DEPTH,
    Enumerator,
    Member,
    Parameter,
    TypeEncoding,
    TypeInfo,
    derived_type_name,
    validate_name,
)

__all__ = [
    "MAX_ABBREV_ATTRS",
    "MAX_ABBREV_DECLS",
    "MAX_DIE_DEPTH",
    "MAX_DIES",
    "MAX_UNITS",
    "AbbrevDecl",
    "AttrSpec",
    "AttrValue",
    "CompileUnit",
    "DIE",
    "DwarfFunction",
    "DwarfSummary",
    "DwarfVariable",
    "parse_abbrev_table",
    "parse_debug_info",
    "summarize_units",
]

MAX_ABBREV_DECLS = 65536
MAX_ABBREV_ATTRS = 256
#: Distinct attribute specifications plus distinct attribute lists kept per parse (real files have a few thousand).
MAX_SHARED_SPECS = 1 << 20
MAX_UNITS = 65536
#: Enough for everything the writer can emit (4 million symbols plus types).
MAX_DIES = 4_500_000
MAX_DIE_DEPTH = 256
MAX_STRING = 65536
MAX_INDIRECT = 4
#: DIEs decoded may number at most one per this many bytes of ``.debug_info`` (plus slack, up to MAX_DIES).
DIE_FACTOR = 2
#: Attributes decoded may total this many per byte of ``.debug_info`` (zero-sized forms cost no bytes).
ATTRIBUTE_FACTOR = 8
#: ``DW_FORM_strp`` strings decoded may total this many times the input size.
STRING_FACTOR = 8
#: Abbreviation bytes scanned may total this many times ``.debug_abbrev`` (units sharing overlapping tables).
ABBREV_FACTOR = 2
#: Range list entries decoded (or reused from the cache) may total this many per two bytes of ``.debug_ranges``
#: (subprograms sharing one list, or pointing into the middle of one).
RANGE_FACTOR = 2
#: Type keys built by the summary (qualified and derived type names) may total this many characters per byte of
#: ``.debug_info`` (plus slack); a 5-byte pointer entry to a long name would otherwise cost a 16 KiB string.
KEY_FACTOR = 64
KEY_SLACK = 1 << 20
BUDGET_SLACK = 1 << 16


@dataclass(frozen=True, slots=True)
class AttrSpec:
    name: int
    form: int
    implicit_const: int | None = None


@dataclass(frozen=True, slots=True)
class AbbrevDecl:
    code: int
    tag: int
    has_children: bool
    attrs: tuple[AttrSpec, ...]


@dataclass(frozen=True, slots=True)
class AttrValue:
    """A decoded attribute.

    ``value`` is an ``int`` (addresses, constants, flags as 0/1, offsets and
    references - references are converted to ``.debug_info`` offsets), a
    ``str`` (inline or resolved strings), ``bytes`` (blocks, expressions,
    16-byte data) or ``True`` (``DW_FORM_flag_present``).
    """

    name: int
    form: int
    value: object


@dataclass(frozen=True, slots=True)
class DIE:
    offset: int
    tag: int
    attrs: tuple[AttrValue, ...]
    children: tuple["DIE", ...]

    def get(self, name: int, default: object = None) -> object:
        for attr in self.attrs:
            if attr.name == name:
                return attr.value
        return default

    def form(self, name: int) -> int | None:
        for attr in self.attrs:
            if attr.name == name:
                return attr.form
        return None

    def has(self, name: int) -> bool:
        return any(attr.name == name for attr in self.attrs)


@dataclass(frozen=True, slots=True)
class CompileUnit:
    offset: int
    length: int
    version: int
    unit_type: int
    offset_size: int
    address_size: int
    abbrev_offset: int
    little_endian: bool
    dies: tuple[DIE, ...]

    @property
    def root(self) -> DIE | None:
        return self.dies[0] if self.dies else None


@dataclass(frozen=True, slots=True)
class DwarfFunction:
    """A ``DW_TAG_subprogram``: entry address, size of the entry range and prototype.

    ``ranges`` holds the absolute ``(start, end)`` pairs of a non-contiguous
    function (from ``DW_AT_ranges``); ``params`` is ``None`` when the entry
    has no prototype.
    """

    name: str
    low_pc: int
    size: int
    type_name: str | None
    linkage_name: str | None = None
    scope: tuple[str, ...] = ()
    params: tuple[Parameter, ...] | None = None
    variadic: bool = False
    noreturn: bool = False
    external: bool = False
    ranges: tuple[tuple[int, int], ...] = ()

    @property
    def qualified_name(self) -> str | None:
        """``scope::name`` (``None`` when longer than :data:`~.models.MAX_NAME_BYTES`, so no symbol has it)."""
        return _qualified(self.scope, self.name)


@dataclass(frozen=True, slots=True)
class DwarfVariable:
    name: str
    address: int
    type_name: str | None
    linkage_name: str | None = None
    scope: tuple[str, ...] = ()
    external: bool = False

    @property
    def qualified_name(self) -> str | None:
        """``scope::name`` (``None`` when longer than :data:`~.models.MAX_NAME_BYTES`, so no symbol has it)."""
        return _qualified(self.scope, self.name)


def _joined_length(scope: tuple[str, ...], name: str) -> int:
    """Characters in ``"::".join(scope + (name,))`` (a lower bound on its UTF-8 size), without building it."""
    return sum(len(part) for part in scope) + 2 * len(scope) + len(name)


def _qualified(scope: tuple[str, ...], name: str) -> str | None:
    if not scope:
        return name
    if _joined_length(scope, name) > MAX_NAME_BYTES:
        return None  # longer than any valid name: never built
    return "::".join(scope + (name,))


@dataclass(frozen=True, slots=True)
class DwarfSummary:
    """The summary, with counts of what it had to leave out (callers report them as "at least N").

    * ``skipped_types`` - type entries that got no :class:`TypeInfo` (unnamed or unresolvable references,
      cycles, names over the length limit, records that do not validate, or types pruned with them);
    * ``skipped_entries`` - subprograms and variables dropped because their name or address uses a form this
      reader does not resolve (``DW_FORM_strx``/``addrx``, ``DW_OP_addrx``, ``strp`` without ``.debug_str``,
      or a DWARF 5 range list as the only address);
    * ``skipped_ranges`` - subprograms whose ``DW_AT_ranges`` were not decoded (DWARF 5 ``.debug_rnglists``);
    * ``truncated_scopes`` - namespaces and classes nested deeper than :data:`~.models.MAX_SCOPE_DEPTH`,
      whose names are left out of their contents' scopes.
    """

    functions: tuple[DwarfFunction, ...]
    variables: tuple[DwarfVariable, ...]
    types: tuple[TypeInfo, ...]
    skipped_types: int = 0
    skipped_entries: int = 0
    skipped_ranges: int = 0
    truncated_scopes: int = 0


# -- abbreviation tables -----------------------------------------------------------


def parse_abbrev_table(data: object, offset: int = 0) -> dict[int, AbbrevDecl]:
    """Parse the abbreviation table starting at ``offset`` in ``.debug_abbrev``.

    The table ends at a zero code (or exactly at the end of the data).
    """
    buf = as_bytes(data)
    if isinstance(offset, bool) or not isinstance(offset, int):
        raise TypeError("offset must be an int")
    return _parse_abbrev_table(buf, offset)


@guard_parser
def _parse_abbrev_table(buf: bytes, offset: int) -> dict[int, AbbrevDecl]:
    return _scan_abbrev_table(buf, offset)[0]


def _scan_abbrev_table(buf: bytes, offset: int, shared: dict | None = None) -> tuple[dict[int, AbbrevDecl], int]:
    """Parse one table; return it with the number of bytes it occupies.

    Equal attribute specifications and attribute lists are stored once (in
    ``shared``, which the tables of one parse have in common): a 2-byte
    specification would otherwise cost a 64-byte object.
    """
    if shared is None:
        shared = {}
    if offset < 0 or offset > len(buf):
        raise ParseError("abbreviation table offset is outside .debug_abbrev", offset)
    reader = ByteReader(buf)
    reader.seek(offset)
    table: dict[int, AbbrevDecl] = {}
    while not reader.at_end:
        code_offset = reader.pos
        code = reader.uleb128()
        if code == 0:
            break
        if code in table:
            raise ParseError(f"duplicate abbreviation code {code}", code_offset)
        if len(table) >= MAX_ABBREV_DECLS:
            raise ParseError(f"more than {MAX_ABBREV_DECLS} abbreviations", code_offset)
        tag = reader.uleb128()
        if tag == 0:
            raise ParseError("abbreviation has tag 0", code_offset)
        children = reader.u8()
        if children not in (dw.DW_CHILDREN_no, dw.DW_CHILDREN_yes):
            raise ParseError(f"invalid DW_CHILDREN value {children}", code_offset)
        attrs: list[AttrSpec] = []
        while True:
            spec_offset = reader.pos
            name = reader.uleb128()
            form = reader.uleb128()
            if name == 0 and form == 0:
                break
            if name == 0 or form == 0:
                raise ParseError("malformed attribute specification", spec_offset)
            implicit = reader.sleb128() if form == dw.DW_FORM_implicit_const else None
            if len(attrs) >= MAX_ABBREV_ATTRS:
                raise ParseError(f"abbreviation has more than {MAX_ABBREV_ATTRS} attributes", spec_offset)
            key = (name, form, implicit)
            spec = shared.get(key)
            if spec is None:
                if len(shared) >= MAX_SHARED_SPECS:
                    raise ParseError("distinct attribute specifications exceed the safety budget", spec_offset)
                spec = shared[key] = AttrSpec(name, form, implicit)
            attrs.append(spec)
        attr_list = tuple(attrs)
        attr_list = shared.setdefault(attr_list, attr_list)
        table[code] = AbbrevDecl(code, tag, children == dw.DW_CHILDREN_yes, attr_list)
    return table, reader.pos - offset


# -- .debug_info ---------------------------------------------------------------------


class _State:
    """Bookkeeping shared by the units of one :func:`parse_debug_info` call."""

    __slots__ = ("strings", "string_cache", "string_budget", "attribute_budget", "die_limit", "dies_left",
                 "shared_values")

    def __init__(self, info: bytes, strings: bytes | None) -> None:
        self.strings = strings
        self.string_cache: dict[int, str] = {}
        size = len(info) + (len(strings) if strings is not None else 0)
        self.string_budget = Budget(STRING_FACTOR * size + BUDGET_SLACK, "DW_FORM_strp strings")
        self.attribute_budget = Budget(ATTRIBUTE_FACTOR * len(info) + BUDGET_SLACK, "DIE attributes")
        # Every DIE the writer emits averages well over DIE_FACTOR bytes; a stream of 1-byte attribute-less
        # DIEs would otherwise cost hundreds of bytes of memory per input byte up to MAX_DIES.
        self.die_limit = min(MAX_DIES, len(info) // DIE_FACTOR + BUDGET_SLACK)
        self.dies_left = self.die_limit
        self.shared_values: dict[tuple[int, int, object], AttrValue] = {}

    def shared(self, name: int, form: int, value: object) -> AttrValue:
        """One immutable object per distinct zero-size attribute (``flag_present``, ``implicit_const``).

        Such attributes consume no input bytes, so a fresh object for each
        would cost far more memory than the input they came from; there are
        at most as many distinct ones as attribute specifications.
        """
        key = (name, form, value)
        item = self.shared_values.get(key)
        if item is None:
            item = self.shared_values[key] = AttrValue(name, form, value)
        return item

    def string(self, offset: int) -> str:
        """Resolve a ``DW_FORM_strp`` offset (decoded once per offset)."""
        text = self.string_cache.get(offset)
        if text is None:
            raw = cstring_at(self.strings or b"", offset, MAX_STRING, "DW_FORM_strp string")
            self.string_budget.spend(len(raw) + 1, offset)
            text = raw.decode("utf-8", "replace")
            self.string_cache[offset] = text
        return text


@dataclass(frozen=True, slots=True)
class _Unit:
    offset: int
    version: int
    offset_size: int
    address_size: int
    state: _State


def parse_debug_info(info: object, abbrev: object, *, little_endian: bool = True,
                     debug_str: object = None) -> tuple[CompileUnit, ...]:
    """Parse every unit in ``.debug_info`` into DIE trees.

    ``debug_str`` (optional ``.debug_str`` contents) resolves ``DW_FORM_strp``
    strings; without it their offsets are returned.
    """
    info_bytes = as_bytes(info, "info")
    abbrev_bytes = as_bytes(abbrev, "abbrev")
    strings = None if debug_str is None else as_bytes(debug_str, "debug_str")
    return _parse_debug_info(info_bytes, abbrev_bytes, bool(little_endian), strings)


@guard_parser
def _parse_debug_info(info: bytes, abbrev: bytes, little: bool, strings: bytes | None) -> tuple[CompileUnit, ...]:
    units: list[CompileUnit] = []
    tables: dict[int, dict[int, AbbrevDecl]] = {}
    abbrev_budget = Budget(ABBREV_FACTOR * len(abbrev) + BUDGET_SLACK, "abbreviation table bytes")
    state = _State(info, strings)
    shared_specs: dict = {}
    offset = 0
    reader = ByteReader(info, little_endian=little)
    while offset < len(info):
        if len(units) >= MAX_UNITS:
            raise ParseError(f"more than {MAX_UNITS} units", offset)
        reader.seek(offset)
        unit_length = reader.u32()
        offset_size = 4
        if unit_length == 0xFFFFFFFF:
            unit_length = reader.u64()
            offset_size = 8
        elif unit_length >= 0xFFFFFFF0:
            raise ParseError(f"reserved unit length {unit_length:#x}", offset)
        content = reader.pos
        if unit_length > len(info) - content:
            raise ParseError("unit extends past the end of .debug_info", offset)
        unit_reader = reader.sub(content, unit_length)
        version = unit_reader.u16()
        if not 2 <= version <= 5:
            raise ParseError(f"unsupported DWARF version {version}", offset)
        unit_type = dw.DW_UT_compile
        if version >= 5:
            unit_type = unit_reader.u8()
            address_size = unit_reader.u8()
            abbrev_offset = unit_reader.uint(offset_size)
            if unit_type in (dw.DW_UT_skeleton, dw.DW_UT_split_compile):
                unit_reader.skip(8)  # dwo_id
            elif unit_type in (dw.DW_UT_type, dw.DW_UT_split_type):
                unit_reader.skip(8 + offset_size)  # type_signature, type_offset
            elif unit_type not in (dw.DW_UT_compile, dw.DW_UT_partial):
                raise ParseError(f"unknown unit type {unit_type:#x}", offset)
        else:
            abbrev_offset = unit_reader.uint(offset_size)
            address_size = unit_reader.u8()
        if address_size not in (1, 2, 4, 8):
            raise ParseError(f"unsupported address size {address_size}", offset)
        table = tables.get(abbrev_offset)
        if table is None:
            table, consumed = _scan_abbrev_table(abbrev, abbrev_offset, shared_specs)
            abbrev_budget.spend(consumed, abbrev_offset)
            tables[abbrev_offset] = table
        context = _Unit(offset, version, offset_size, address_size, state)
        dies = _parse_dies(unit_reader, table, context)
        units.append(CompileUnit(offset, unit_length, version, unit_type, offset_size, address_size,
                                 abbrev_offset, little, dies))
        offset = content + unit_length
    return tuple(units)


def _attach(stack: list, roots: list, node: DIE) -> None:
    (stack[-1][3] if stack else roots).append(node)


def _parse_dies(reader: ByteReader, table: dict[int, AbbrevDecl], unit: _Unit) -> tuple[DIE, ...]:
    state = unit.state
    roots: list[DIE] = []
    stack: list[tuple[int, int, tuple[AttrValue, ...], list[DIE]]] = []
    while not reader.at_end:
        die_offset = reader.pos
        code = reader.uleb128()
        if code == 0:
            if stack:
                offset, tag, attrs, children = stack.pop()
                _attach(stack, roots, DIE(offset, tag, attrs, tuple(children)))
            continue  # a null entry at the top level is padding
        decl = table.get(code)
        if decl is None:
            raise ParseError(f"unknown abbreviation code {code}", die_offset)
        state.dies_left -= 1
        if state.dies_left < 0:
            raise ParseError(f"more than {state.die_limit} DIEs", die_offset)
        state.attribute_budget.spend(len(decl.attrs) + 1, die_offset)
        attrs = tuple(_read_attribute(reader, spec, unit) for spec in decl.attrs)
        if decl.has_children:
            if len(stack) >= MAX_DIE_DEPTH:
                raise ParseError(f"DIEs nested deeper than {MAX_DIE_DEPTH} levels", die_offset)
            stack.append((die_offset, decl.tag, attrs, []))
        else:
            _attach(stack, roots, DIE(die_offset, decl.tag, attrs, ()))
    while stack:  # tolerate a unit that ends without its closing null entries
        offset, tag, attrs, children = stack.pop()
        _attach(stack, roots, DIE(offset, tag, attrs, tuple(children)))
    return tuple(roots)


_FIXED_SIZES = MappingProxyType(
    {
        dw.DW_FORM_data1: 1,
        dw.DW_FORM_ref1: 1,
        dw.DW_FORM_strx1: 1,
        dw.DW_FORM_addrx1: 1,
        dw.DW_FORM_data2: 2,
        dw.DW_FORM_ref2: 2,
        dw.DW_FORM_strx2: 2,
        dw.DW_FORM_addrx2: 2,
        dw.DW_FORM_strx3: 3,
        dw.DW_FORM_addrx3: 3,
        dw.DW_FORM_data4: 4,
        dw.DW_FORM_ref4: 4,
        dw.DW_FORM_ref_sup4: 4,
        dw.DW_FORM_strx4: 4,
        dw.DW_FORM_addrx4: 4,
        dw.DW_FORM_data8: 8,
        dw.DW_FORM_ref8: 8,
        dw.DW_FORM_ref_sig8: 8,
        dw.DW_FORM_ref_sup8: 8,
    }
)
_UNIT_REFERENCES = frozenset({dw.DW_FORM_ref1, dw.DW_FORM_ref2, dw.DW_FORM_ref4, dw.DW_FORM_ref8, dw.DW_FORM_ref_udata})
_ULEB_FORMS = frozenset({dw.DW_FORM_udata, dw.DW_FORM_ref_udata, dw.DW_FORM_strx, dw.DW_FORM_addrx,
                         dw.DW_FORM_loclistx, dw.DW_FORM_rnglistx, dw.DW_FORM_GNU_addr_index,
                         dw.DW_FORM_GNU_str_index})
_OFFSET_FORMS = frozenset({dw.DW_FORM_strp, dw.DW_FORM_sec_offset, dw.DW_FORM_line_strp, dw.DW_FORM_strp_sup,
                           dw.DW_FORM_GNU_ref_alt, dw.DW_FORM_GNU_strp_alt})
_BLOCK_LENGTH_SIZES = MappingProxyType({dw.DW_FORM_block1: 1, dw.DW_FORM_block2: 2, dw.DW_FORM_block4: 4})


def _read_attribute(reader: ByteReader, spec: AttrSpec, unit: _Unit) -> AttrValue:
    form = spec.form
    hops = 0
    while form == dw.DW_FORM_indirect:
        hops += 1
        if hops > MAX_INDIRECT:
            raise ParseError("DW_FORM_indirect chain is too long", reader.pos)
        form = reader.uleb128()
    if form == dw.DW_FORM_implicit_const:
        if spec.form != dw.DW_FORM_implicit_const or spec.implicit_const is None:
            raise ParseError("DW_FORM_implicit_const cannot be selected indirectly", reader.pos)
        return unit.state.shared(spec.name, form, spec.implicit_const)
    if form == dw.DW_FORM_flag_present:
        return unit.state.shared(spec.name, form, True)
    return AttrValue(spec.name, form, _read_value(reader, form, unit))


def _read_value(reader: ByteReader, form: int, unit: _Unit) -> object:
    size = _FIXED_SIZES.get(form)
    if size is not None:
        value = reader.uint(size)
        return unit.offset + value if form in _UNIT_REFERENCES else value
    if form in _ULEB_FORMS:
        value = reader.uleb128()
        return unit.offset + value if form in _UNIT_REFERENCES else value
    if form in _OFFSET_FORMS:
        value = reader.uint(unit.offset_size)
        if form == dw.DW_FORM_strp and unit.state.strings is not None:
            return unit.state.string(value)
        return value
    length_size = _BLOCK_LENGTH_SIZES.get(form)
    if length_size is not None:
        return reader.read(reader.uint(length_size))
    if form in (dw.DW_FORM_block, dw.DW_FORM_exprloc):
        return reader.read(reader.uleb128())
    if form == dw.DW_FORM_addr:
        return reader.uint(unit.address_size)
    if form == dw.DW_FORM_string:
        return reader.cstring(MAX_STRING).decode("utf-8", "replace")
    if form == dw.DW_FORM_sdata:
        return reader.sleb128()
    if form == dw.DW_FORM_flag:
        return reader.u8()
    if form == dw.DW_FORM_data16:
        return reader.read(16)
    if form == dw.DW_FORM_ref_addr:
        return reader.uint(unit.address_size if unit.version == 2 else unit.offset_size)
    raise ParseError(f"unsupported attribute form {form:#x}", reader.pos)


# -- summary -----------------------------------------------------------------------------

_ENCODINGS = MappingProxyType(
    {
        dw.DW_ATE_signed: TypeEncoding.SIGNED,
        dw.DW_ATE_unsigned: TypeEncoding.UNSIGNED,
        dw.DW_ATE_signed_char: TypeEncoding.SIGNED_CHAR,
        dw.DW_ATE_unsigned_char: TypeEncoding.UNSIGNED_CHAR,
        dw.DW_ATE_boolean: TypeEncoding.BOOLEAN,
        dw.DW_ATE_float: TypeEncoding.FLOAT,
        dw.DW_ATE_UTF: TypeEncoding.UTF,
    }
)
_AGGREGATES = MappingProxyType({dw.DW_TAG_structure_type: TypeEncoding.STRUCT,
                                dw.DW_TAG_union_type: TypeEncoding.UNION,
                                dw.DW_TAG_class_type: TypeEncoding.CLASS,
                                dw.DW_TAG_enumeration_type: TypeEncoding.ENUM})
_KEYWORDS = MappingProxyType({TypeEncoding.STRUCT: "struct", TypeEncoding.UNION: "union",
                              TypeEncoding.CLASS: "class", TypeEncoding.ENUM: "enum"})
_MODIFIERS = MappingProxyType({dw.DW_TAG_pointer_type: TypeEncoding.POINTER,
                               dw.DW_TAG_const_type: TypeEncoding.CONST,
                               dw.DW_TAG_volatile_type: TypeEncoding.VOLATILE})
_TYPE_TAGS = frozenset({dw.DW_TAG_base_type, dw.DW_TAG_typedef, dw.DW_TAG_array_type, dw.DW_TAG_subroutine_type}
                       | set(_AGGREGATES) | set(_MODIFIERS))
_SCOPE_TAGS = frozenset({dw.DW_TAG_namespace, dw.DW_TAG_structure_type, dw.DW_TAG_class_type, dw.DW_TAG_union_type})
#: Deepest chain of anonymous derived types (``int***...``) the summary resolves to a name.
MAX_TYPE_NESTING = 64
MAX_POINTER_CHAIN = MAX_TYPE_NESTING
#: Most entries one ``.debug_ranges`` list may have.
MAX_RANGE_ENTRIES = 65536
#: ``DW_OP_addrx`` and ``DW_OP_GNU_addr_index``: an address taken from ``.debug_addr``.
_ADDRESS_INDEX_OPS = frozenset({b"\xa1", b"\xfb"})


#: Characters :func:`~.models.derived_type_name` appends to a modifier's target.
_SUFFIX_LENGTHS = MappingProxyType({TypeEncoding.POINTER: 1, TypeEncoding.CONST: 6, TypeEncoding.VOLATILE: 9})
_ANONYMOUS_SCOPES = MappingProxyType({dw.DW_TAG_namespace: "(anonymous namespace)",
                                       dw.DW_TAG_structure_type: "(anonymous struct)",
                                       dw.DW_TAG_class_type: "(anonymous class)",
                                       dw.DW_TAG_union_type: "(anonymous union)"})


def _walk(units: Sequence[CompileUnit], truncated: list[int] | None = None):
    """Yield ``(unit, die, scope)`` for every DIE, depth first, without recursion.

    ``scope`` holds the names of the enclosing namespaces and classes.  Scopes
    nested deeper than :data:`MAX_SCOPE_DEPTH` are not added; each one is
    counted in ``truncated[0]`` when given.
    """
    for unit in units:
        stack: list[tuple[DIE, tuple[str, ...]]] = [(die, ()) for die in reversed(unit.dies)]
        while stack:
            die, scope = stack.pop()
            yield unit, die, scope
            inner = scope
            if die.tag in _SCOPE_TAGS:
                name = _string(die.get(dw.DW_AT_name))
                if len(scope) < MAX_SCOPE_DEPTH:
                    inner = scope + (name if name is not None else _ANONYMOUS_SCOPES[die.tag],)
                elif truncated is not None and die.children:
                    truncated[0] += 1
            stack.extend((child, inner) for child in reversed(die.children))


def _string(value: object) -> str | None:
    return value if isinstance(value, str) and value and "\x00" not in value else None


def _integer(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _flag(die: DIE, name: int) -> bool:
    value = die.get(name)
    return value is True or (_integer(value) or 0) != 0


def _range_list(data: bytes, offset: int, unit: CompileUnit, base: int,
                budget: Budget) -> tuple[tuple[int, int], ...]:
    """Absolute ``(start, end)`` pairs of the DWARF 2-4 range list at ``offset``.

    Every entry decoded (base selectors and empty pairs included) is spent
    from ``budget``, which all the lists of one summary share.
    """
    size = unit.address_size
    marker = (1 << (8 * size)) - 1
    if offset < 0 or offset > len(data):
        raise ParseError("range list offset is outside .debug_ranges", offset)
    reader = ByteReader(data, little_endian=unit.little_endian)
    reader.seek(offset)
    result = []
    for _ in range(MAX_RANGE_ENTRIES):
        budget.spend(1, offset)
        start, end = reader.uint(size), reader.uint(size)
        if start == 0 and end == 0:
            return tuple(result)
        if start == marker:
            base = end
            continue
        if end > start:
            result.append((base + start, base + end))
    raise ParseError(f"range list has more than {MAX_RANGE_ENTRIES} entries", offset)


def _limited(name: str | None) -> str | None:
    if name is None or len(name) > MAX_NAME_BYTES:
        return None  # more characters than the limit has bytes: too long without encoding it
    try:
        return validate_name(name)
    except ExportError:
        return None


class _Types:
    """Reconstructs :class:`TypeInfo` keys and records from type DIEs.

    Keys are resolved without recursion: a named type's key is its name; an
    anonymous derived type's key is built from the keys of the types it
    refers to once those are known.  Cycles of anonymous types, references
    to missing entries and chains of anonymous types nested deeper than
    :data:`MAX_TYPE_NESTING` get no key.
    """

    def __init__(self, dies: dict[int, tuple[CompileUnit, DIE]], scopes: dict[int, tuple[str, ...]],
                 budget: Budget) -> None:
        self.dies = dies
        self.scopes = scopes
        self.keys: dict[int, str | None] = {}
        self.nesting: dict[int, int] = {}
        # Every key built here (a new string, not one decoded from the input) is spent before it is built.
        self.budget = budget

    def _dependencies(self, offset: int) -> list[object] | None:
        """References an anonymous derived type's key depends on (``None`` for types named directly)."""
        die = self.dies[offset][1]
        tag = die.tag
        if tag not in _MODIFIERS and tag not in (dw.DW_TAG_array_type, dw.DW_TAG_subroutine_type):
            return None
        if _string(die.get(dw.DW_AT_name)) is not None:
            return None
        references = [] if die.get(dw.DW_AT_type) is None else [die.get(dw.DW_AT_type)]
        if tag == dw.DW_TAG_subroutine_type:
            references += [child.get(dw.DW_AT_type) for child in die.children
                           if child.tag == dw.DW_TAG_formal_parameter]
        return references

    def _direct(self, offset: int) -> str | None:
        die = self.dies[offset][1]
        name = _string(die.get(dw.DW_AT_name))
        scope = self.scopes.get(offset, ())
        if name is not None and scope:
            length = _joined_length(scope, name)
            if length > MAX_NAME_BYTES:
                return None  # longer than any valid name: never built
            self.budget.spend(length, offset)
            name = "::".join(scope + (name,))  # declared in a namespace or class: ns::Cls
        tag = die.tag
        if tag in _AGGREGATES:
            keyword = _KEYWORDS[_AGGREGATES[tag]]
            return f"{keyword} {name}" if name is not None else f"{keyword} <anonymous@{offset:#x}>"
        if tag in _TYPE_TAGS:
            return name
        return None

    def _derived(self, offset: int) -> str | None:
        die = self.dies[offset][1]
        tag = die.tag
        target = self.target(die)
        if target is False:
            return None
        inner = len(target) if isinstance(target, str) else 4  # "void"
        if tag in _MODIFIERS:
            encoding = _MODIFIERS[tag]
            return self._build(offset, inner + _SUFFIX_LENGTHS[encoding], derived_type_name, encoding, target)
        if tag == dw.DW_TAG_array_type:
            if target is None:
                return None
            count = self.count(die)
            return self._build(offset, inner + 2 + (0 if count is None else len(str(count))), derived_type_name,
                               TypeEncoding.ARRAY, target, count=count)
        params = self.params(die)
        if params is None or len(params) > MAX_PARAMETERS:
            return None
        variadic = self.variadic(die)
        arguments = len(params) + (1 if variadic else 0)
        length = inner + 2 + sum(len(item) for item in params) + (3 if variadic else 0) + 2 * max(arguments - 1, 0)
        return self._build(offset, length, derived_type_name, TypeEncoding.FUNCTION, target, params=params,
                           variadic=variadic)

    def _build(self, offset: int, length: int, build, *args, **kwargs) -> str | None:
        """``build(*args, **kwargs)``, a name of ``length`` characters, if it can be valid and is in the budget."""
        if length > MAX_NAME_BYTES:
            return None  # longer than any valid name: never built
        self.budget.spend(length, offset)
        return build(*args, **kwargs)

    def key(self, offset: object) -> str | None:
        """The type key of the DIE at ``offset`` (memoised; ``None`` if it cannot be named)."""
        if _integer(offset) is None:
            return None
        if offset in self.keys:
            return self.keys[offset]  # type: ignore[index]
        # Depth-first with explicit frames [node, dependencies, next index]: one pending dependency is pushed
        # at a time, so ``path`` holds exactly the chain being resolved and a dependency on it is a real cycle
        # (a sibling queued by the same parent but not yet resolved is not).
        frames: list[list] = [[offset, None, 0]]
        path = {offset}
        while frames:
            frame = frames[-1]
            current = frame[0]
            if current in self.keys:
                frames.pop()
                path.discard(current)
                continue
            if current not in self.dies:
                self.keys[current] = None
                continue
            if frame[1] is None:
                dependencies = self._dependencies(current)
                if dependencies is None:
                    self.keys[current] = _limited(self._direct(current))
                    self.nesting[current] = 0
                    continue
                frame[1] = [item for item in dependencies if _integer(item) is not None]
            deps, index = frame[1], frame[2]
            while index < len(deps) and deps[index] in self.keys:
                index += 1
            frame[2] = index
            if index < len(deps):
                item = deps[index]
                if item in path:
                    self.keys[current] = None  # a cycle of anonymous types
                    continue
                frames.append([item, None, 0])
                path.add(item)
                continue
            depth = 1 + max((self.nesting.get(item, 0) for item in deps), default=0)
            self.nesting[current] = depth
            self.keys[current] = _limited(self._derived(current)) if depth <= MAX_TYPE_NESTING else None
        return self.keys[offset]  # type: ignore[index]

    def target(self, die: DIE) -> str | None | bool:
        """Key of ``die``'s ``DW_AT_type`` (``None`` for none, ``False`` if it cannot be resolved)."""
        reference = die.get(dw.DW_AT_type)
        if reference is None:
            return None
        key = self.key(reference)
        return False if key is None else key

    def params(self, die: DIE) -> tuple[str, ...] | None:
        result = []
        for child in die.children:
            if child.tag == dw.DW_TAG_formal_parameter:
                key = self.key(child.get(dw.DW_AT_type))
                if key is None:
                    return None
                result.append(key)
        return tuple(result)

    @staticmethod
    def variadic(die: DIE) -> bool:
        return any(child.tag == dw.DW_TAG_unspecified_parameters for child in die.children)

    @staticmethod
    def count(die: DIE) -> int | None:
        for child in die.children:
            if child.tag == dw.DW_TAG_subrange_type:
                count = _integer(child.get(dw.DW_AT_count))
                if count is not None:
                    return count if count >= 0 else None
                upper = _integer(child.get(dw.DW_AT_upper_bound))
                return upper + 1 if upper is not None and upper >= 0 else None
        return None

    def info(self, offset: int, unit: CompileUnit, die: DIE, key: str) -> TypeInfo | None:
        """The :class:`TypeInfo` for a named type DIE (``None`` when it does not validate)."""
        tag = die.tag
        size = _integer(die.get(dw.DW_AT_byte_size))
        try:
            if tag == dw.DW_TAG_base_type:
                encoding = _ENCODINGS.get(_integer(die.get(dw.DW_AT_encoding)))  # type: ignore[arg-type]
                if encoding is None or size is None:
                    return None
                return TypeInfo(key, size, encoding)
            target = self.target(die)
            target_name = target if isinstance(target, str) else None
            if tag in _MODIFIERS:
                default = unit.address_size if tag == dw.DW_TAG_pointer_type else 0
                return TypeInfo(key, size if size is not None else default, _MODIFIERS[tag], target_name)
            if tag == dw.DW_TAG_typedef:
                return TypeInfo(key, size or 0, TypeEncoding.TYPEDEF, target_name)
            if tag == dw.DW_TAG_array_type:
                return TypeInfo(key, size or 0, TypeEncoding.ARRAY, target_name, count=self.count(die))
            if tag == dw.DW_TAG_subroutine_type:
                return TypeInfo(key, 0, TypeEncoding.FUNCTION, target_name, params=self.params(die) or (),
                                variadic=self.variadic(die))
            encoding = _AGGREGATES[tag]
            declaration = _flag(die, dw.DW_AT_declaration)
            anonymous = _string(die.get(dw.DW_AT_name)) is None
            if encoding is TypeEncoding.ENUM:
                enumerators = []
                for child in die.children:
                    value = _integer(child.get(dw.DW_AT_const_value))
                    name = _string(child.get(dw.DW_AT_name))
                    if child.tag == dw.DW_TAG_enumerator and value is not None and name is not None:
                        enumerators.append(Enumerator(name, value))
                return TypeInfo(key, size or 1, encoding, target_name, enumerators=tuple(enumerators),
                                declaration=declaration, anonymous=anonymous)
            members = []
            for child in die.children:
                if child.tag not in (dw.DW_TAG_member, dw.DW_TAG_inheritance) or _flag(child, dw.DW_AT_declaration):
                    continue  # nested types, methods and static data members are not data members
                member_type = self.key(child.get(dw.DW_AT_type))
                if member_type is None:
                    continue
                if child.tag == dw.DW_TAG_inheritance:
                    location = _integer(child.get(dw.DW_AT_data_member_location))
                    members.append(Member(None, location or 0, member_type, inheritance=True))
                    continue
                bit_size = _integer(child.get(dw.DW_AT_bit_size)) or 0
                bit_offset = _integer(child.get(dw.DW_AT_data_bit_offset))
                location = _integer(child.get(dw.DW_AT_data_member_location))
                if bit_size and bit_offset is not None:
                    offset_value = bit_offset // 8
                else:
                    bit_size = bit_offset = 0
                    offset_value = location if location is not None else 0
                members.append(Member(_string(child.get(dw.DW_AT_name)), offset_value, member_type,
                                      bit_offset or 0, bit_size))
            return TypeInfo(key, 0 if declaration else (size or 0), encoding, members=tuple(members),
                            declaration=declaration, anonymous=anonymous)
        except ExportError:
            return None


def _prune(types: dict[str, TypeInfo]) -> dict[str, TypeInfo]:
    """Drop references to types that did not survive, cascading through arrays and function types."""
    dependents: dict[str, list[str]] = {}
    removed: list[str] = []
    for info in types.values():
        hard = ([info.target] if info.encoding is TypeEncoding.ARRAY else []) + list(info.params)
        for name in hard:
            if name not in types:
                removed.append(info.name)
            else:
                dependents.setdefault(name, []).append(info.name)
    gone: set[str] = set()
    while removed:
        name = removed.pop()
        if name not in gone:
            gone.add(name)
            removed.extend(dependents.get(name, ()))
    result = {}
    for name, info in types.items():
        if name in gone:
            continue
        target = info.target if info.target is None or info.target in types and info.target not in gone else None
        members = tuple(member for member in info.members if member.type_name in types and member.type_name not in gone)
        if target != info.target or members != info.members:
            info = dataclasses.replace(info, target=target, members=members)
        result[name] = info
    return result


def summarize_units(units: Sequence[CompileUnit], *, ranges: object = None) -> DwarfSummary:
    """Extract named functions, located variables and the type graph.

    Interpreted constructs: ``DW_TAG_subprogram`` with a ``low_pc``,
    ``entry_pc`` or ``DW_AT_ranges`` (resolved through ``ranges``, the
    ``.debug_ranges`` contents), its ``formal_parameter`` children and
    attributes; ``DW_TAG_variable`` with a lone ``DW_OP_addr`` location;
    enclosing ``DW_TAG_namespace``/class entries (the ``scope``); definitions
    that complete a declaration through ``DW_AT_specification`` (out-of-line
    class members), which take the declaration's name, scope, type and
    prototype; and the base, pointer, ``const``, ``volatile``, typedef,
    structure, union, class, enumeration, array and subroutine types.  Types
    declared in a namespace or class get qualified names (``ns::Cls``).
    Anonymous derived types are named with
    :func:`~.models.derived_type_name`, aggregates with their keyword
    (``struct node``); member declarations in a structure are not data
    members.  Anything else is ignored.
    """
    if isinstance(units, (str, bytes)):
        raise TypeError("units must be a sequence of CompileUnit objects")
    units = tuple(units)
    if not all(isinstance(unit, CompileUnit) for unit in units):
        raise TypeError("units must be a sequence of CompileUnit objects")
    range_data = b"" if ranges is None else as_bytes(ranges, "ranges")
    return _summarize(units, range_data)


@guard_parser
def _summarize(units: tuple[CompileUnit, ...], range_data: bytes) -> DwarfSummary:
    dies: dict[int, tuple[CompileUnit, DIE]] = {}
    scopes: dict[int, tuple[str, ...]] = {}
    truncated = [0]
    for unit, die, scope in _walk(units, truncated):
        if die.offset not in dies:
            dies[die.offset] = (unit, die)
            if scope:  # lookups default to the empty scope: no entry for the (common) top-level DIEs
                scopes[die.offset] = scope
    key_budget = Budget(KEY_FACTOR * sum(unit.length for unit in units) + KEY_SLACK, "type names")
    resolver = _Types(dies, scopes, key_budget)

    types: dict[str, TypeInfo] = {}
    skipped_types = 0
    for offset, (unit, die) in dies.items():
        if die.tag not in _TYPE_TAGS:
            continue
        key = resolver.key(offset)
        if key is None:
            skipped_types += 1
            continue
        if key in types:
            continue
        info = resolver.info(offset, unit, die, key)
        if info is not None:
            types[key] = info
        else:
            skipped_types += 1
    kept = len(types)
    types = _prune(types)
    skipped_types += kept - len(types)

    def known_type(die: DIE) -> str | None:
        key = resolver.key(die.get(dw.DW_AT_type))
        return key if key in types else None

    def origins(die: DIE) -> list[DIE]:
        """The declarations ``die`` completes through ``DW_AT_specification`` (nearest first)."""
        chain: list[DIE] = []
        seen = {die.offset}
        current = die
        for _ in range(MAX_INDIRECT):
            reference = current.get(dw.DW_AT_specification)
            entry = dies.get(reference) if _integer(reference) is not None else None  # type: ignore[arg-type]
            if entry is None or entry[1].offset in seen:
                break  # no declaration there, or a cycle
            current = entry[1]
            seen.add(current.offset)
            chain.append(current)
        return chain

    functions: list[DwarfFunction] = []
    variables: list[DwarfVariable] = []
    cu_bases: dict[int, int] = {}
    # Lists shared by many subprograms are decoded once; reusing one still costs its length, so the range pairs
    # handed out in total stay linear in the size of .debug_ranges.
    range_budget = Budget(RANGE_FACTOR * (len(range_data) // 2) + BUDGET_SLACK, "range list entries")
    range_cache: dict[tuple[int, int, int, bool], tuple[tuple[int, int], ...]] = {}
    skipped_entries = skipped_ranges = 0
    for unit, die, scope in _walk(units):
        if die.tag == dw.DW_TAG_compile_unit:
            cu_bases[unit.offset] = _integer(die.get(dw.DW_AT_low_pc)) or 0
            continue
        if die.tag not in (dw.DW_TAG_subprogram, dw.DW_TAG_variable) or _flag(die, dw.DW_AT_declaration):
            continue
        # An out-of-line member definition takes its name, scope and prototype from its declaration.
        sources = [die] + origins(die)

        def first(attribute: int, sources: list[DIE] = sources) -> object:
            return next((item.get(attribute) for item in sources if item.has(attribute)), None)

        name = _string(first(dw.DW_AT_name))
        if name is None:
            if any(item.has(dw.DW_AT_name) for item in sources):
                skipped_entries += 1  # a name this reader cannot resolve (strx, or strp without .debug_str)
            continue
        if len(sources) > 1:
            scope = scopes.get(sources[-1].offset, ())  # top-level DIEs have no entry
        linkage = _limited(_string(first(dw.DW_AT_linkage_name)))
        external = any(_flag(item, dw.DW_AT_external) for item in sources)
        typed = next((item for item in sources if item.has(dw.DW_AT_type)), die)
        if die.tag == dw.DW_TAG_subprogram:
            low = die.get(dw.DW_AT_low_pc)
            if die.form(dw.DW_AT_low_pc) != dw.DW_FORM_addr or not isinstance(low, int):
                low = None
            pieces: tuple[tuple[int, int], ...] = ()
            offset = die.get(dw.DW_AT_ranges)
            if _integer(offset) is not None and (unit.version >= 5 or die.form(dw.DW_AT_ranges) == dw.DW_FORM_rnglistx):
                skipped_ranges += 1  # a .debug_rnglists list (DWARF 5) or index: not decoded here
            elif _integer(offset) is not None:
                cu_base = cu_bases.get(unit.offset, 0)
                range_key = (offset, cu_base, unit.address_size, unit.little_endian)
                cached = range_cache.get(range_key)  # type: ignore[arg-type]
                if cached is None:
                    pieces = _range_list(range_data, offset, unit, cu_base, range_budget)  # type: ignore[arg-type]
                    range_cache[range_key] = pieces  # type: ignore[index]
                else:
                    range_budget.spend(len(cached), offset)  # type: ignore[arg-type]
                    pieces = cached
            entry = die.get(dw.DW_AT_entry_pc)
            if low is None:
                low = entry if die.form(dw.DW_AT_entry_pc) == dw.DW_FORM_addr else (pieces[0][0] if pieces else None)
            if low is None:
                if any(die.has(item) for item in (dw.DW_AT_low_pc, dw.DW_AT_entry_pc, dw.DW_AT_ranges)):
                    skipped_entries += 1  # an address this reader cannot resolve (addrx, or a DWARF 5 range list)
                continue
            size = 0
            high = die.get(dw.DW_AT_high_pc)
            if die.form(dw.DW_AT_high_pc) == dw.DW_FORM_addr:
                if isinstance(high, int) and high >= low:
                    size = high - low
            elif _integer(high) is not None and high >= 0:  # type: ignore[operator]
                size = high  # type: ignore[assignment]
            parameters = []
            variadic = False
            listed = next((item for item in sources if any(
                child.tag in (dw.DW_TAG_formal_parameter, dw.DW_TAG_unspecified_parameters)
                for child in item.children)), die)
            for child in listed.children:
                if child.tag == dw.DW_TAG_formal_parameter:
                    parameter_type = known_type(child)
                    parameters.append(Parameter(_limited(_string(child.get(dw.DW_AT_name))), parameter_type))
                elif child.tag == dw.DW_TAG_unspecified_parameters:
                    variadic = True
            prototyped = any(_flag(item, dw.DW_AT_prototyped) for item in sources) or bool(parameters) or variadic
            functions.append(DwarfFunction(name, low, size, known_type(typed), linkage, scope,
                                           tuple(parameters) if prototyped else None, variadic,
                                           any(_flag(item, dw.DW_AT_noreturn) for item in sources), external,
                                           pieces))
        else:  # DW_TAG_variable
            location = die.get(dw.DW_AT_location)
            if isinstance(location, bytes) and location[:1] in _ADDRESS_INDEX_OPS:
                skipped_entries += 1  # a static address through .debug_addr, which this reader does not resolve
                continue
            if not isinstance(location, bytes) or len(location) != 1 + unit.address_size:
                continue
            if location[0] != dw.DW_OP_addr:
                continue
            address = int.from_bytes(location[1:], "little" if unit.little_endian else "big")
            variables.append(DwarfVariable(name, address, known_type(typed), linkage, scope, external))
    return DwarfSummary(tuple(functions), tuple(variables), tuple(types[name] for name in sorted(types)),
                        skipped_types, skipped_entries, skipped_ranges, truncated[0])
