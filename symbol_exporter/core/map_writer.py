"""Linker map files in the MSVC ``link.exe /MAP`` layout.

Example output::

     target

     Timestamp is 00000000 (Thu Jan  1 00:00:00 1970)

     Preferred load address is 0000000140000000

     Start         Length     Name                   Class
     0001:00000000 00001000H .text                   CODE
     0002:00000000 00000800H .rdata                  DATA
     0003:00000000 00000200H .data                   DATA

      Address         Publics by Value              Rva+Base               Lib:Object

     0000:40000000       __dos_header               0000000140000000     exported.obj
     0001:00000000       main                       0000000140001000 f   exported.obj
     0003:00000000       counter                    0000000140003000     exported.obj

     entry point at        0001:00000000

     Static symbols

     0001:00000040       helper                     0000000140001040 f   exported.obj

Sections are numbered in address order from the analysed binary's own
sections (for a PE file, its section table), so ``section:offset`` locations
match the real image the way IDA's and x64dbg's map loaders expect: offsets
are relative to the start of the section that contains the symbol.  Symbols
outside every section use section ``0000`` with their absolute address as the
offset.  When the binary's sections are unknown, the sections are synthesised
from the symbols (see :func:`~.layout.plan_sections`) and numbered instead.
``Rva+Base`` is the absolute address and ``f`` marks functions; local symbols
are listed under "Static symbols".  The map format has no per-symbol sizes or
types.  Names are written with whitespace and non-printable characters
replaced by ``_`` because the format is whitespace-delimited.  With
``decorated_names``, a symbol whose linkage name is MSVC-decorated
(``?bar@Foo@@QEAAXH@Z``) is listed under that name, as ``link.exe /MAP``
lists it, instead of its demangled name.

:func:`parse_linker_map` reads this layout (and IDA-style maps without the
``Rva+Base`` column) line by line; unrecognised lines are skipped.
"""

from __future__ import annotations

import bisect
import re
from dataclasses import dataclass
from typing import Iterable, Sequence

from .errors import ExportError, ParseError, guard_parser
from .derived import is_mapping_symbol
from .layout import Section, SectionKind, plan_sections
from .models import Symbol, SymbolBinding, SymbolKind, normalize_symbols, validate_name
from .names import mangling_scheme

__all__ = [
    "DEFAULT_MODULE_NAME",
    "DEFAULT_OBJECT_NAME",
    "LinkerMap",
    "MapPublic",
    "MapSection",
    "map_name",
    "parse_linker_map",
    "symbols_from_map",
    "write_linker_map",
]

DEFAULT_MODULE_NAME = "symbols"
DEFAULT_OBJECT_NAME = "exported.obj"
MAX_MAP_CHARS = 256 * 1024 * 1024
MAX_MAP_LINES = 10_000_000
MAX_MAP_LINE = 65536
MAX_MAP_PUBLICS = 4_000_000

_TIMESTAMP = " Timestamp is 00000000 (Thu Jan  1 00:00:00 1970)"
_SECTION_HEADER = " Start         Length     Name                   Class"
_PUBLICS_HEADER = "  Address         Publics by Value              Rva+Base               Lib:Object"
_LOCATION_RE = re.compile(r"([0-9A-Fa-f]{4}):([0-9A-Fa-f]{8,16})")
_ADDRESS_RE = re.compile(r"[0-9A-Fa-f]{8,16}")
_LENGTH_RE = re.compile(r"([0-9A-Fa-f]{1,16})[Hh]")
_HEX_RE = re.compile(r"[0-9A-Fa-f]{1,16}")


def map_name(text: str) -> str:
    """``text`` with whitespace and non-printable characters replaced by ``_``."""
    return "".join("_" if char.isspace() or not char.isprintable() else char for char in text)


def write_linker_map(symbols: Iterable[Symbol], base: int = 0, *, module_name: str = DEFAULT_MODULE_NAME,
                     bits: int = 64, object_name: str = DEFAULT_OBJECT_NAME, sections: Sequence[Section] | None = None,
                     entry: int | None = None, preferred_base: int | None = None,
                     decorated_names: bool = False) -> str:
    """Return a linker map listing ``symbols`` at ``base + symbol.addr``.

    ``bits`` (32 or 64) sets the width of the address columns.  ``sections``
    are the binary's own sections (offsets from ``base``); only those that are
    not synthetic get section numbers, unless there are no real ones at all.
    ``entry`` is the entry point's offset from ``base``.  ``preferred_base``
    (default ``base``) is the "Preferred load address", the image base when
    ``base`` is a lower origin.  Labels and mapping symbols are left out.
    ``decorated_names`` lists symbols with an MSVC-decorated linkage name
    under that name (as ``link.exe /MAP`` does) instead of their demangled
    name; other names are unchanged.
    """
    normalized = [symbol for symbol in normalize_symbols(symbols)
                  if symbol.kind is not SymbolKind.LABEL and not is_mapping_symbol(symbol)]
    if bits not in (32, 64) or isinstance(bits, bool):
        raise ExportError("bits must be 32 or 64")
    width = bits // 4
    max_address = (1 << bits) - 1
    if isinstance(base, bool) or not isinstance(base, int) or not 0 <= base <= max_address:
        raise ExportError(f"base address {base!r} does not fit {bits} bits")
    if entry is not None and (isinstance(entry, bool) or not isinstance(entry, int) or entry < 0):
        raise ExportError("entry must be a non-negative offset")
    preferred = base if preferred_base is None else preferred_base
    if isinstance(preferred, bool) or not isinstance(preferred, int) or not 0 <= preferred <= max_address:
        raise ExportError(f"preferred base {preferred!r} does not fit {bits} bits")
    module = map_name(validate_name(module_name, "module name"))
    obj = map_name(validate_name(object_name, "object name"))
    layout = plan_sections(normalized, sections or ())
    real = [section for section in layout if not section.synthetic]
    numbered = real if real else list(layout)
    starts = [section.start for section in numbered]

    lines = [
        f" {module}",
        "",
        _TIMESTAMP,
        "",
        f" Preferred load address is {preferred:0{width}x}",
        "",
        _SECTION_HEADER,
    ]
    for number, section in enumerate(numbered, 1):
        if base + section.end > max_address + 1:
            raise ExportError(f"section {section.name} does not fit {bits} bits")
        klass = "CODE" if section.kind is SectionKind.CODE else "DATA"
        lines.append(f" {number:04x}:{0:08x} {section.size:08x}H {map_name(section.name):<23} {klass}")
    lines += ["", _PUBLICS_HEADER, ""]
    statics = []
    for symbol in normalized:
        address = base + symbol.addr
        if address > max_address:
            raise ExportError(f"symbol {symbol.name!r} address {address:#x} does not fit {bits} bits")
        number, offset = _locate(numbered, starts, symbol.addr, base)
        flag = "f" if symbol.kind is SymbolKind.FUNC else " "
        line = (f" {number:04x}:{offset:08x}       {map_name(_listed_name(symbol, decorated_names)):<26} "
                f"{address:0{width}x} {flag}   {obj}")
        (statics if symbol.binding is SymbolBinding.LOCAL else lines).append(line)
    if entry is not None:
        if base + entry > max_address:
            raise ExportError(f"entry point {base + entry:#x} does not fit {bits} bits")
        number, offset = _locate(numbered, starts, entry, base)
        lines += ["", f" entry point at        {number:04x}:{offset:08x}"]
    if statics:
        lines += ["", " Static symbols", ""] + statics
    lines.append("")
    return "\n".join(lines) + "\n"


def _listed_name(symbol: Symbol, decorated: bool) -> str:
    """The name a map lists: the MSVC-decorated linkage name when ``decorated`` and there is one.

    An import address slot is named ``__imp_`` + its import but carries the import's own linkage name, so the
    prefix is kept on the decorated name (``__imp_?bar@Foo@@QEAAXH@Z``, as ``link.exe`` lists it).
    """
    linkage = symbol.linkage_name
    if not decorated or linkage is None:
        return symbol.name
    prefix = "__imp_" if symbol.name.startswith("__imp_") else ""
    if prefix and linkage.startswith(prefix):
        linkage = linkage[len(prefix):]
    if mangling_scheme(linkage) == "msvc":
        return prefix + linkage
    return symbol.name


def _locate(numbered: Sequence[Section], starts: list[int], offset: int, base: int) -> tuple[int, int]:
    """``(section number, offset in section)``, or ``(0, absolute address)`` outside every section."""
    position = bisect.bisect_right(starts, offset) - 1
    if position >= 0 and numbered[position].contains(offset):
        return position + 1, offset - numbered[position].start
    return 0, base + offset


@dataclass(frozen=True, slots=True)
class MapSection:
    number: int
    offset: int
    length: int
    name: str
    klass: str


@dataclass(frozen=True, slots=True)
class MapPublic:
    section: int
    offset: int
    name: str
    address: int | None
    is_function: bool
    object_name: str
    static: bool


@dataclass(frozen=True, slots=True)
class LinkerMap:
    module_name: str | None
    preferred_base: int | None
    sections: tuple[MapSection, ...]
    publics: tuple[MapPublic, ...]
    entry_point: tuple[int, int] | None


def parse_linker_map(text: object) -> LinkerMap:
    """Parse an MSVC- or IDA-style linker map (``str`` or ``bytes``).

    Bytes are decoded as UTF-8, falling back to Latin-1.  Raises
    :class:`ParseError` for NUL characters and for inputs over the size,
    line-count, line-length or symbol-count caps.
    """
    if isinstance(text, (bytes, bytearray, memoryview)):
        raw = bytes(text)
        if len(raw) > MAX_MAP_CHARS:
            raise ParseError(f"map is larger than {MAX_MAP_CHARS} bytes")
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            text = raw.decode("latin-1")
    if not isinstance(text, str):
        raise TypeError("map text must be str or bytes")
    if len(text) > MAX_MAP_CHARS:
        raise ParseError(f"map is longer than {MAX_MAP_CHARS} characters")
    return _parse_linker_map(text)


def _location(word: str) -> tuple[int, int] | None:
    match = _LOCATION_RE.fullmatch(word)
    if match is None:
        return None
    return int(match.group(1), 16), int(match.group(2), 16)


def _section_line(location: tuple[int, int], words: list[str]) -> MapSection | None:
    if len(words) != 4:
        return None
    length = _LENGTH_RE.fullmatch(words[1])
    if length is None:
        return None
    return MapSection(location[0], location[1], int(length.group(1), 16), words[2], words[3])


def _public_line(location: tuple[int, int], words: list[str], static: bool) -> MapPublic | None:
    if len(words) < 2:
        return None
    if len(words) == 2:
        return MapPublic(location[0], location[1], words[1], None, False, "", static)
    if not _ADDRESS_RE.fullmatch(words[2]):
        return None
    index = 3
    flags = set()
    while index < len(words) and words[index] in ("f", "i"):
        flags.add(words[index])
        index += 1
    return MapPublic(location[0], location[1], words[1], int(words[2], 16), "f" in flags,
                     " ".join(words[index:]), static)


@guard_parser
def _parse_linker_map(text: str) -> LinkerMap:
    if "\x00" in text:
        raise ParseError("map contains NUL characters")
    if text.count("\n") >= MAX_MAP_LINES:  # checked before split() builds the line list
        raise ParseError(f"map has more than {MAX_MAP_LINES} lines")
    lines = text.split("\n")
    module_name: str | None = None
    preferred: int | None = None
    entry: tuple[int, int] | None = None
    sections: list[MapSection] = []
    publics: list[MapPublic] = []
    state = "header"
    for number, raw in enumerate(lines, 1):
        line = raw[:-1] if raw.endswith("\r") else raw
        if len(line) > MAX_MAP_LINE:
            raise ParseError(f"line {number} is longer than {MAX_MAP_LINE} characters", number)
        words = line.split()
        if not words:
            continue
        location = _location(words[0])
        if location is not None:
            if state == "sections":
                section = _section_line(location, words)
                if section is not None:
                    if len(sections) >= 0xFFFF:
                        raise ParseError("map lists more than 65535 sections", number)
                    sections.append(section)
            elif state in ("publics", "statics"):
                public = _public_line(location, words, state == "statics")
                if public is not None:
                    if len(publics) >= MAX_MAP_PUBLICS:
                        raise ParseError(f"map lists more than {MAX_MAP_PUBLICS} symbols", number)
                    publics.append(public)
            continue
        lowered = [word.lower() for word in words[:6]]
        if "publics" in lowered and "value" in lowered:
            state = "publics"
        elif lowered == ["static", "symbols"]:
            state = "statics"
        elif lowered[:4] == ["start", "length", "name", "class"]:
            state = "sections"
        elif lowered[:4] == ["preferred", "load", "address", "is"]:
            if len(words) == 5 and _HEX_RE.fullmatch(words[4]):
                preferred = int(words[4], 16)
        elif lowered[:2] == ["timestamp", "is"]:
            pass
        elif "entry" in lowered and "point" in lowered and "at" in lowered:
            location = _location(words[-1])
            if location is not None:
                entry = location
        elif state == "header" and module_name is None:
            module_name = line.strip()
    return LinkerMap(module_name, preferred, tuple(sections), tuple(publics), entry)


def symbols_from_map(linker_map: LinkerMap, base: int | None = None, *,
                     with_skipped: bool = False) -> tuple[Symbol, ...] | tuple[tuple[Symbol, ...], int]:
    """Symbols for the map's publics that carry an absolute (``Rva+Base``) address.

    Addresses become offsets from ``base`` (default: the map's preferred load
    address, or 0).  ``<absolute>`` publics (link-time constants), publics
    below ``base`` and names that are not valid :class:`Symbol` names are
    skipped; "Static symbols" come back with local binding.
    Sizes are 0 because the format does not record them.  With
    ``with_skipped``, the result is ``(symbols, skipped)``, where ``skipped``
    counts the located publics left out because they lie below ``base`` or
    have invalid names.
    """
    if not isinstance(linker_map, LinkerMap):
        raise TypeError("linker_map must be a LinkerMap")
    if base is None:
        base = linker_map.preferred_base or 0
    if isinstance(base, bool) or not isinstance(base, int) or base < 0:
        raise ExportError("base must be a non-negative integer")
    result = []
    skipped = 0
    for public in linker_map.publics:
        if public.address is None or public.object_name == "<absolute>":
            continue
        if public.address < base:
            skipped += 1
            continue
        kind = SymbolKind.FUNC if public.is_function else SymbolKind.OBJECT
        binding = SymbolBinding.LOCAL if public.static else SymbolBinding.GLOBAL
        try:
            result.append(Symbol(public.name, public.address - base, 0, kind, binding=binding))
        except ExportError:
            skipped += 1
            continue
    symbols = normalize_symbols(result)
    return (symbols, skipped) if with_skipped else symbols
