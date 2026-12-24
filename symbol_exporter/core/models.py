"""Validated, immutable data models shared by every writer and reader.

Addresses in :class:`Symbol` are *offsets from an origin* (normally the
module's image base); the writers take the origin's address separately, so one
symbol list can be emitted for the analysis base, the link-time base, a
rebased module or a running process.

Types form a graph keyed by name: :attr:`Symbol.type_name`, the ``target`` of
derived types, structure members, array elements and function parameters all
refer to a :class:`TypeInfo` by its ``name``.  Derived types without a name of
their own (pointers, ``const``/``volatile``, arrays, function types) use the
canonical key :func:`derived_type_name` builds, which is also what the DWARF
reader reconstructs.
"""

from __future__ import annotations

import enum
import re
from dataclasses import dataclass
from types import MappingProxyType
from typing import Iterable, Sequence

from .errors import ExportError

__all__ = [
    "AGGREGATE_ENCODINGS",
    "BASE_ENCODINGS",
    "DATA_SECTION",
    "DERIVED_ENCODINGS",
    "MAX_AGGREGATE_SIZE",
    "MAX_MEMBERS",
    "MAX_NAME_BYTES",
    "MAX_PARAMETERS",
    "MAX_RANGES",
    "MAX_SCOPE_DEPTH",
    "MAX_SYMBOLS",
    "MAX_TYPES",
    "MAX_TYPE_SIZE",
    "TEXT_SECTION",
    "U64_MAX",
    "Enumerator",
    "Member",
    "Parameter",
    "SectionRange",
    "Symbol",
    "SymbolBinding",
    "SymbolKind",
    "TypeEncoding",
    "TypeInfo",
    "count_kinds",
    "derived_type_name",
    "dwarf_type_name",
    "normalize_symbols",
    "normalize_types",
    "parse_address",
    "sanitize_name",
    "section_layout",
    "validate_name",
]

#: Longest accepted symbol or type name, in UTF-8 bytes.
MAX_NAME_BYTES = 16384
#: Most symbols accepted by the writers (and produced by the readers).
MAX_SYMBOLS = 4_000_000
#: Most distinct types accepted by the DWARF writer.
MAX_TYPES = 65536
#: Largest basic-type (integer, float, character...) size in bytes.
MAX_TYPE_SIZE = 255
#: Largest structure, array or typedef size in bytes.
MAX_AGGREGATE_SIZE = (1 << 63) - 1
#: Most members of one structure/union or enumerators of one enumeration.
MAX_MEMBERS = 65536
#: Most parameters of one function or function type.
MAX_PARAMETERS = 1024
#: Most address ranges of one function.
MAX_RANGES = 4096
#: Deepest namespace nesting of one symbol.
MAX_SCOPE_DEPTH = 64
U64_MAX = (1 << 64) - 1
_I64_MIN = -(1 << 63)

#: Name of the placeholder section that holds function symbols (fallback layout).
TEXT_SECTION = ".text"
#: Name of the placeholder section that holds data-object symbols (fallback layout).
DATA_SECTION = ".data"


class SymbolKind(enum.Enum):
    """What a symbol names: code (``FUNC``), data (``OBJECT``) or a plain label (``NOTYPE``).

    Labels are local code labels and ARM/AArch64 mapping symbols (``$a``,
    ``$t``, ``$x``, ``$d``); they appear only in the ELF symbol table.
    """

    FUNC = "FUNC"
    OBJECT = "OBJECT"
    LABEL = "NOTYPE"


class SymbolBinding(enum.Enum):
    """ELF symbol binding (``STB_LOCAL``, ``STB_GLOBAL``, ``STB_WEAK``)."""

    LOCAL = "local"
    GLOBAL = "global"
    WEAK = "weak"


class TypeEncoding(enum.Enum):
    """Kind of a type: a basic encoding (``DW_ATE_*``) or a DWARF type constructor."""

    SIGNED = "signed"
    UNSIGNED = "unsigned"
    SIGNED_CHAR = "signed_char"
    UNSIGNED_CHAR = "unsigned_char"
    BOOLEAN = "boolean"
    FLOAT = "float"
    UTF = "utf"
    POINTER = "pointer"
    STRUCT = "struct"
    UNION = "union"
    CLASS = "class"
    ENUM = "enum"
    ARRAY = "array"
    FUNCTION = "function"
    TYPEDEF = "typedef"
    CONST = "const"
    VOLATILE = "volatile"


#: Encodings of basic (``DW_TAG_base_type``) types.
BASE_ENCODINGS = frozenset({TypeEncoding.SIGNED, TypeEncoding.UNSIGNED, TypeEncoding.SIGNED_CHAR,
                            TypeEncoding.UNSIGNED_CHAR, TypeEncoding.BOOLEAN, TypeEncoding.FLOAT, TypeEncoding.UTF})
#: Structure-like encodings (members, optional name, may be a declaration).
AGGREGATE_ENCODINGS = frozenset({TypeEncoding.STRUCT, TypeEncoding.UNION, TypeEncoding.CLASS})
#: Encodings whose DWARF entries are anonymous unless the name differs from :func:`derived_type_name`.
DERIVED_ENCODINGS = frozenset({TypeEncoding.POINTER, TypeEncoding.CONST, TypeEncoding.VOLATILE, TypeEncoding.ARRAY,
                               TypeEncoding.FUNCTION})
_TARGET_ENCODINGS = DERIVED_ENCODINGS | {TypeEncoding.TYPEDEF, TypeEncoding.ENUM}
#: Encodings whose size is that of their target (DWARF records none), so ``size`` must be 0.
_SIZELESS_ENCODINGS = frozenset({TypeEncoding.TYPEDEF, TypeEncoding.CONST, TypeEncoding.VOLATILE,
                                 TypeEncoding.FUNCTION})
_KEYWORDS = MappingProxyType({TypeEncoding.STRUCT: "struct ", TypeEncoding.UNION: "union ",
                              TypeEncoding.CLASS: "class ", TypeEncoding.ENUM: "enum "})


def validate_name(value: object, what: str = "name") -> str:
    """Return ``value`` as a plain ``str`` if it is a usable symbol/type name.

    A usable name is non-empty, contains no NUL, is valid Unicode (no lone
    surrogates) and is at most :data:`MAX_NAME_BYTES` bytes in UTF-8.
    """
    if not isinstance(value, str):
        raise ExportError(f"{what} must be a string, not {type(value).__name__}")
    if not value:
        raise ExportError(f"{what} must not be empty")
    if "\x00" in value:
        raise ExportError(f"{what} must not contain NUL characters")
    try:
        encoded = value.encode("utf-8")
    except UnicodeEncodeError:
        raise ExportError(f"{what} is not valid Unicode (it contains a lone surrogate)") from None
    if len(encoded) > MAX_NAME_BYTES:
        raise ExportError(f"{what} is longer than {MAX_NAME_BYTES} UTF-8 bytes")
    return str(value)


def _optional_name(value: object, what: str) -> str | None:
    return None if value is None else validate_name(value, what)


def _check_int(value: object, what: str, low: int, high: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ExportError(f"{what} must be an integer, not {type(value).__name__}")
    value = int(value)
    if value < low or value > high:
        raise ExportError(f"{what} {value:#x} is outside the range {low:#x}..{high:#x}")
    return value


def _check_bool(value: object, what: str) -> bool:
    if not isinstance(value, bool):
        raise ExportError(f"{what} must be a bool")
    return value


def _coerce_enum(value: object, enum_type: type[enum.Enum], what: str, transform) -> enum.Enum:
    if isinstance(value, enum_type):
        return value
    if isinstance(value, str):
        try:
            return enum_type(transform(value))
        except ValueError:
            pass
    raise ExportError(f"unknown {what} {value!r}")


def _tuple_of(value: object, item_type: type, what: str, limit: int) -> tuple:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, (tuple, list)):
        raise ExportError(f"{what} must be a tuple")
    if len(value) > limit:
        raise ExportError(f"{what} has more than {limit} entries")
    for index, item in enumerate(value):
        if not isinstance(item, item_type):
            raise ExportError(f"{what}[{index}] is a {type(item).__name__}, not a {item_type.__name__}")
    return tuple(value)


@dataclass(frozen=True, slots=True)
class Parameter:
    """One function parameter: optional name and type (by :attr:`TypeInfo.name`)."""

    name: str | None = None
    type_name: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _optional_name(self.name, "parameter name"))
        object.__setattr__(self, "type_name", _optional_name(self.type_name, "parameter type name"))


def _symbol_kind(value: object) -> SymbolKind:
    if isinstance(value, str) and value.upper() == "LABEL":
        return SymbolKind.LABEL
    return _coerce_enum(value, SymbolKind, "symbol kind", str.upper)  # type: ignore[return-value]


def _check_ranges(value: object, name: str) -> tuple[tuple[int, int], ...]:
    ranges = _tuple_of(value, tuple, "function ranges", MAX_RANGES)
    if len(ranges) == 1:
        raise ExportError(f"function {name!r}: ranges are only for functions split into two or more ranges")
    previous_end = -1
    result = []
    for index, item in enumerate(ranges):
        if len(item) != 2:
            raise ExportError(f"function {name!r}: ranges[{index}] must be a (start, end) pair")
        start = _check_int(item[0], "range start", 0, U64_MAX)
        end = _check_int(item[1], "range end", 0, U64_MAX + 1)
        if end <= start:
            raise ExportError(f"function {name!r}: range {start:#x}..{end:#x} is empty")
        if start <= previous_end:
            raise ExportError(f"function {name!r}: ranges must be sorted, disjoint and not adjacent")
        previous_end = end
        result.append((start, end))
    return tuple(result)


@dataclass(frozen=True, slots=True)
class Symbol:
    """One exported name.

    ``addr`` is relative to the origin and ``size`` covers the contiguous code
    or data that starts there.  ``type_name`` names a :class:`TypeInfo` (the
    return type of a function or the type of a data object).  ``thumb`` marks
    ARM Thumb functions; writers set bit 0 of the ELF symbol value for them on
    ARM targets.

    Function details used by the DWARF writer:

    * ``ranges`` - every address range of a function split into chunks
      (sorted, disjoint; one of them contains ``addr``), empty otherwise;
    * ``params`` - the prototype's parameters (``None`` when unknown),
      ``variadic`` and ``noreturn``;
    * ``scope`` - enclosing namespaces/classes, outermost first;
      ``debug_name`` - the unqualified name for ``DW_AT_name`` (default
      ``name``); ``linkage_name`` - the mangled name for ``DW_AT_linkage_name``;
    * ``symtab_only`` - an alias or chunk label that gets an ELF symbol but no
      DWARF entry of its own.
    """

    name: str
    addr: int
    size: int = 0
    kind: SymbolKind = SymbolKind.FUNC
    type_name: str | None = None
    thumb: bool = False
    binding: SymbolBinding = SymbolBinding.GLOBAL
    ranges: tuple[tuple[int, int], ...] = ()
    params: tuple[Parameter, ...] | None = None
    variadic: bool = False
    noreturn: bool = False
    scope: tuple[str, ...] = ()
    debug_name: str | None = None
    linkage_name: str | None = None
    symtab_only: bool = False

    def __post_init__(self) -> None:
        set_field = object.__setattr__
        kind = _symbol_kind(self.kind)
        set_field(self, "kind", kind)
        set_field(self, "binding", _coerce_enum(self.binding, SymbolBinding, "symbol binding", str.lower))
        set_field(self, "name", validate_name(self.name, "symbol name"))
        addr = _check_int(self.addr, "symbol address", 0, U64_MAX)
        size = _check_int(self.size, "symbol size", 0, U64_MAX)
        if addr + size > U64_MAX + 1:
            raise ExportError(f"symbol {self.name!r} extends past the end of the 64-bit address space")
        set_field(self, "addr", addr)
        set_field(self, "size", size)
        if self.type_name is not None:
            if kind is SymbolKind.LABEL:
                raise ExportError("labels cannot have a type")
            set_field(self, "type_name", validate_name(self.type_name, "type name"))
        _check_bool(self.thumb, "thumb")
        if self.thumb and kind is not SymbolKind.FUNC:
            raise ExportError("only FUNC symbols can be Thumb functions")
        if self.thumb and addr & 1:
            raise ExportError(f"Thumb function {self.name!r} has an odd address {addr:#x}")
        for flag in ("variadic", "noreturn", "symtab_only"):
            _check_bool(getattr(self, flag), flag)
        ranges = _check_ranges(self.ranges, self.name)
        set_field(self, "ranges", ranges)
        if self.params is not None:
            set_field(self, "params", _tuple_of(self.params, Parameter, "params", MAX_PARAMETERS))
        scope = _tuple_of(self.scope, str, "scope", MAX_SCOPE_DEPTH)
        set_field(self, "scope", tuple(validate_name(part, "scope name") for part in scope))
        set_field(self, "debug_name", _optional_name(self.debug_name, "debug name"))
        set_field(self, "linkage_name", _optional_name(self.linkage_name, "linkage name"))
        if kind is not SymbolKind.FUNC:
            if ranges or self.params is not None or self.variadic or self.noreturn or self.symtab_only:
                raise ExportError(f"symbol {self.name!r}: only functions can have ranges, prototypes or aliases")
        if ranges and not any(start <= addr < end for start, end in ranges):
            raise ExportError(f"function {self.name!r}: no range contains the entry point {addr:#x}")
        if self.variadic and self.params is None:
            raise ExportError(f"function {self.name!r}: a variadic function needs a parameter list")

    @property
    def end(self) -> int:
        """First address after the symbol (``addr + size``)."""
        return self.addr + self.size

    @property
    def is_function(self) -> bool:
        return self.kind is SymbolKind.FUNC

    @property
    def dwarf_name(self) -> str:
        """``DW_AT_name`` of the symbol's DWARF entry."""
        return self.debug_name if self.debug_name is not None else self.name


@dataclass(frozen=True, slots=True)
class Member:
    """A structure/union member.

    ``offset`` is the byte offset; bit-fields set ``bit_size`` (> 0) and
    ``bit_offset``, the field's bit offset from the start of the structure.
    ``inheritance`` marks a C++ base-class subobject (``DW_TAG_inheritance``),
    which has no name.
    """

    name: str | None
    offset: int
    type_name: str
    bit_offset: int = 0
    bit_size: int = 0
    inheritance: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _optional_name(self.name, "member name"))
        object.__setattr__(self, "type_name", validate_name(self.type_name, "member type name"))
        object.__setattr__(self, "offset", _check_int(self.offset, "member offset", 0, MAX_AGGREGATE_SIZE))
        bit_size = _check_int(self.bit_size, "member bit size", 0, 1 << 16)
        bit_offset = _check_int(self.bit_offset, "member bit offset", 0, U64_MAX)
        if not bit_size and bit_offset:
            raise ExportError("only bit-field members have a bit offset")
        object.__setattr__(self, "bit_size", bit_size)
        object.__setattr__(self, "bit_offset", bit_offset)
        _check_bool(self.inheritance, "inheritance")
        if self.inheritance and (self.name is not None or bit_size):
            raise ExportError("a base-class member has no name and is not a bit-field")


@dataclass(frozen=True, slots=True)
class Enumerator:
    """One enumeration constant (a signed or unsigned 64-bit value)."""

    name: str
    value: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", validate_name(self.name, "enumerator name"))
        object.__setattr__(self, "value", _check_int(self.value, "enumerator value", _I64_MIN, U64_MAX))


def derived_type_name(encoding: TypeEncoding, target: str | None, *, count: int | None = None,
                      params: Sequence[str] = (), variadic: bool = False) -> str:
    """Canonical key of an anonymous derived type (``int*``, ``char const``, ``int[4]``, ``void(int, ...)``)."""
    inner = target if target is not None else "void"
    if encoding is TypeEncoding.POINTER:
        return inner + "*"
    if encoding is TypeEncoding.CONST:
        return inner + " const"
    if encoding is TypeEncoding.VOLATILE:
        return inner + " volatile"
    if encoding is TypeEncoding.ARRAY:
        return f"{inner}[{'' if count is None else count}]"
    if encoding is TypeEncoding.FUNCTION:
        arguments = list(params) + (["..."] if variadic else [])
        return f"{inner}({', '.join(arguments)})"
    raise ExportError(f"{encoding.value} types have their own names")


def dwarf_type_name(info: "TypeInfo") -> str | None:
    """``DW_AT_name`` for a type's DWARF entry, or ``None`` for an anonymous one.

    Derived types are anonymous when their name is the canonical
    :func:`derived_type_name`; aggregates and enumerations drop a leading
    ``struct``/``union``/``class``/``enum`` keyword.
    """
    if info.anonymous:
        return None
    if info.encoding in DERIVED_ENCODINGS:
        canonical = derived_type_name(info.encoding, info.target, count=info.count, params=info.params,
                                      variadic=info.variadic)
        return None if canonical == info.name else info.name
    keyword = _KEYWORDS.get(info.encoding)
    if keyword is not None and info.name.startswith(keyword) and len(info.name) > len(keyword):
        return info.name[len(keyword):]
    return info.name


@dataclass(frozen=True, slots=True)
class TypeInfo:
    """A type in the exported type graph.

    * basic types (``SIGNED`` ... ``UTF``): ``size`` 1..:data:`MAX_TYPE_SIZE`;
    * ``POINTER``/``CONST``/``VOLATILE``/``TYPEDEF``: ``target`` is the
      referenced type (``None`` means ``void``); only pointers have a size,
      the others (and function types) take their target's and use 0;
    * ``STRUCT``/``UNION``/``CLASS``: ``members``; ``declaration`` marks an
      incomplete (forward-declared) type with size 0 and no members;
    * ``ENUM``: ``enumerators`` and optionally the underlying integer type as
      ``target``;
    * ``ARRAY``: ``target`` is the element type, ``count`` the element count
      (``None`` for an unknown bound) and ``size`` the total size (0 if unknown);
    * ``FUNCTION``: ``target`` is the return type, ``params`` the parameter
      type names, ``variadic`` a trailing ``...``.

    ``anonymous`` suppresses ``DW_AT_name`` for unnamed aggregates and
    enumerations (whose ``name`` is then just a unique key).
    """

    name: str
    size: int
    encoding: TypeEncoding
    target: str | None = None
    members: tuple[Member, ...] = ()
    enumerators: tuple[Enumerator, ...] = ()
    count: int | None = None
    params: tuple[str, ...] = ()
    variadic: bool = False
    declaration: bool = False
    anonymous: bool = False

    def __post_init__(self) -> None:
        set_field = object.__setattr__
        encoding = _coerce_enum(self.encoding, TypeEncoding, "type encoding", str.lower)
        set_field(self, "encoding", encoding)
        set_field(self, "name", validate_name(self.name, "type name"))
        if encoding in BASE_ENCODINGS:
            size = _check_int(self.size, "type size", 1, MAX_TYPE_SIZE)
        elif encoding is TypeEncoding.POINTER:
            size = _check_int(self.size, "type size", 1, 16)
        elif encoding is TypeEncoding.ENUM:
            size = _check_int(self.size, "type size", 1, 16)
        elif encoding in _SIZELESS_ENCODINGS:
            size = _check_int(self.size, "type size", 0, 0)
        else:
            size = _check_int(self.size, "type size", 0, MAX_AGGREGATE_SIZE)
        set_field(self, "size", size)
        if self.target is not None:
            if encoding not in _TARGET_ENCODINGS:
                raise ExportError(f"type {self.name!r}: only pointer types and other derived types can have a "
                                  "target")
            set_field(self, "target", validate_name(self.target, "pointer target name"))
        members = _tuple_of(self.members, Member, "members", MAX_MEMBERS)
        enumerators = _tuple_of(self.enumerators, Enumerator, "enumerators", MAX_MEMBERS)
        params = tuple(validate_name(item, "parameter type name")
                       for item in _tuple_of(self.params, str, "params", MAX_PARAMETERS))
        set_field(self, "members", members)
        set_field(self, "enumerators", enumerators)
        set_field(self, "params", params)
        for flag in ("variadic", "declaration", "anonymous"):
            _check_bool(getattr(self, flag), flag)
        if members and encoding not in AGGREGATE_ENCODINGS:
            raise ExportError(f"type {self.name!r}: only structures, unions and classes have members")
        if enumerators and encoding is not TypeEncoding.ENUM:
            raise ExportError(f"type {self.name!r}: only enumerations have enumerators")
        if (params or self.variadic) and encoding is not TypeEncoding.FUNCTION:
            raise ExportError(f"type {self.name!r}: only function types have parameters")
        if self.count is not None:
            if encoding is not TypeEncoding.ARRAY:
                raise ExportError(f"type {self.name!r}: only arrays have an element count")
            set_field(self, "count", _check_int(self.count, "array count", 0, U64_MAX))
        if encoding is TypeEncoding.ARRAY and self.target is None:
            raise ExportError(f"array type {self.name!r} needs an element type")
        if self.declaration:
            if encoding not in AGGREGATE_ENCODINGS and encoding is not TypeEncoding.ENUM:
                raise ExportError(f"type {self.name!r}: only structures, unions, classes and enumerations can be "
                                  "declarations")
            if members or enumerators or (size and encoding is not TypeEncoding.ENUM):
                raise ExportError(f"declaration {self.name!r} cannot have a size or members")
        if self.anonymous and encoding not in AGGREGATE_ENCODINGS and encoding is not TypeEncoding.ENUM:
            raise ExportError(f"type {self.name!r}: only structures, unions, classes and enumerations can be "
                              "anonymous")

    def references(self) -> tuple[str, ...]:
        """Names of the types this type refers to (target, members, parameters)."""
        names = [self.target] if self.target is not None else []
        names += [member.type_name for member in self.members]
        names += list(self.params)
        return tuple(names)


_KIND_ORDER = MappingProxyType({SymbolKind.FUNC: 0, SymbolKind.OBJECT: 1, SymbolKind.LABEL: 2})


def _symbol_sort_key(symbol: Symbol) -> tuple:
    return (
        symbol.addr,
        _KIND_ORDER[symbol.kind],
        symbol.name,
        -symbol.size,
        symbol.type_name is None,
        symbol.type_name or "",
        not symbol.thumb,
        symbol.symtab_only,
        symbol.binding.value,
        repr((symbol.ranges, symbol.params, symbol.variadic, symbol.noreturn, symbol.scope, symbol.debug_name,
              symbol.linkage_name)),
    )


def _iterate(items: object, what: str):
    if isinstance(items, (str, bytes, bytearray)):
        raise ExportError(f"{what} must be an iterable of objects, not {type(items).__name__}")
    try:
        return iter(items)  # type: ignore[call-overload]
    except TypeError:
        raise ExportError(f"{what} must be iterable, not {type(items).__name__}") from None


def normalize_symbols(symbols: Iterable[Symbol]) -> tuple[Symbol, ...]:
    """Validate, sort and de-duplicate a symbol list deterministically.

    Symbols are ordered by address, then kind (functions, data, labels), then
    name.  Entries sharing name, address and kind are merged: the largest size
    wins, then a typed entry over an untyped one, then a fixed order of the
    remaining fields, so the result never depends on the input order.
    """
    items: list[Symbol] = []
    for index, symbol in enumerate(_iterate(symbols, "symbols")):
        if not isinstance(symbol, Symbol):
            raise ExportError(f"symbols[{index}] is a {type(symbol).__name__}, not a Symbol")
        if len(items) >= MAX_SYMBOLS:
            raise ExportError(f"more than {MAX_SYMBOLS} symbols")
        items.append(symbol)
    items.sort(key=_symbol_sort_key)
    result: list[Symbol] = []
    seen: set[tuple[SymbolKind, int, str]] = set()
    for symbol in items:
        key = (symbol.kind, symbol.addr, symbol.name)
        if key not in seen:
            seen.add(key)
            result.append(symbol)
    return tuple(result)


def normalize_types(types: Iterable[TypeInfo]) -> tuple[TypeInfo, ...]:
    """Validate and de-duplicate types; the result is sorted by name.

    Identical duplicates are merged; two different definitions with the same
    name raise :class:`ExportError`.
    """
    by_name: dict[str, TypeInfo] = {}
    for index, info in enumerate(_iterate(types, "types")):
        if not isinstance(info, TypeInfo):
            raise ExportError(f"types[{index}] is a {type(info).__name__}, not a TypeInfo")
        previous = by_name.get(info.name)
        if previous is None:
            if len(by_name) >= MAX_TYPES:
                raise ExportError(f"more than {MAX_TYPES} types")
            by_name[info.name] = info
        elif previous != info:
            raise ExportError(f"conflicting definitions for type {info.name!r}")
    return tuple(by_name[name] for name in sorted(by_name))


def count_kinds(symbols: Iterable[Symbol]) -> tuple[int, int]:
    """Return ``(function_count, object_count)``; labels are not counted."""
    functions = objects = 0
    for symbol in symbols:
        if symbol.kind is SymbolKind.FUNC:
            functions += 1
        elif symbol.kind is SymbolKind.OBJECT:
            objects += 1
    return functions, objects


@dataclass(frozen=True, slots=True)
class SectionRange:
    """Address range (relative to the module base) covered by one section."""

    name: str
    kind: SymbolKind
    start: int
    end: int

    @property
    def size(self) -> int:
        return self.end - self.start


def section_layout(symbols: Sequence[Symbol]) -> tuple[SectionRange, ...]:
    """Legacy per-kind spans: ``.text`` over all functions, ``.data`` over all objects.

    The two spans may overlap, so the writers no longer use them (they use
    :func:`~.layout.plan_sections`); this helper is kept for callers of the
    1.0 API.  Zero-sized symbols count as one byte.
    """
    ranges: list[SectionRange] = []
    for kind, name in ((SymbolKind.FUNC, TEXT_SECTION), (SymbolKind.OBJECT, DATA_SECTION)):
        start: int | None = None
        end = 0
        for symbol in symbols:
            if symbol.kind is not kind:
                continue
            if start is None or symbol.addr < start:
                start = symbol.addr
            end = max(end, symbol.addr + max(symbol.size, 1))
        if start is not None:
            ranges.append(SectionRange(name, kind, start, end))
    return tuple(ranges)


#: C0 and C1 control characters, DEL and the bidirectional-text controls, which debuggers print as they are.
_UNSAFE_NAME_CHARS = re.compile("[\x01-\x1f\x7f-\x9f\u061c\u200e\u200f\u2028\u2029\u202a-\u202e\u2066-\u2069]")


def sanitize_name(value: object, max_bytes: int = MAX_NAME_BYTES) -> str | None:
    """Best-effort conversion of an untrusted name into a valid one.

    Bytes are decoded as UTF-8 (invalid sequences replaced), NULs removed,
    control characters (C0, DEL, C1) and bidirectional-text controls replaced
    with ``?`` (GDB and LLDB print names as they are, so escape sequences
    would reach the terminal), lone surrogates replaced with ``?`` and the
    result truncated to ``max_bytes`` at a character boundary.  Returns
    ``None`` when nothing printable remains.  :func:`validate_name` does not
    apply these replacements: direct callers of the writers keep full control.
    """
    if isinstance(value, (bytes, bytearray)):
        text = bytes(value).decode("utf-8", "replace")
    elif isinstance(value, str):
        text = str(value)
    else:
        return None
    text = text.replace("\x00", "")
    text = _UNSAFE_NAME_CHARS.sub("?", text)
    text = text.encode("utf-8", "replace").decode("utf-8")
    limit = max(1, min(int(max_bytes), MAX_NAME_BYTES))
    encoded = text.encode("utf-8")
    if len(encoded) > limit:
        text = encoded[:limit].decode("utf-8", "ignore")
    if not text.strip():
        return None
    return text


_ADDRESS_RE = re.compile(r"(?:0[xX])?([0-9A-Fa-f]{1,16})")


def parse_address(text: object) -> int:
    """Parse a hexadecimal address such as ``0x7ff6a0b30000`` or ``00007ff6`a0b30000``.

    The ``0x`` prefix is optional (debuggers usually print bare hex); backtick
    and underscore digit separators are ignored.
    """
    if isinstance(text, (bytes, bytearray)):
        try:
            text = bytes(text).decode("ascii")
        except UnicodeDecodeError:
            raise ExportError("address text is not ASCII") from None
    if not isinstance(text, str):
        raise ExportError(f"address must be text, not {type(text).__name__}")
    cleaned = text.strip().replace("`", "").replace("_", "")
    match = _ADDRESS_RE.fullmatch(cleaned)
    if match is None:
        shown = text if len(text) <= 40 else text[:40] + "..."
        raise ExportError(f"not a hexadecimal address: {shown!r}")
    return int(match.group(1), 16)
