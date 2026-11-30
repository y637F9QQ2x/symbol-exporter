"""Read an exported symbol file back into :class:`Symbol` and :class:`TypeInfo` objects."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

from . import elf_format as ef
from .byte_reader import as_bytes
from .dwarf_reader import CompileUnit, DwarfFunction, DwarfVariable, _parse_debug_info, _summarize
from .elf_reader import ElfImage, _read_elf, read_build_id, symbols_from_elf
from .errors import ExportError, guard_parser
from .models import Symbol, SymbolKind, TypeInfo, normalize_symbols

__all__ = ["SymbolFile", "read_symbol_file"]


@dataclass(frozen=True, slots=True)
class SymbolFile:
    """Contents of an ELF symbol file.

    ``symbols`` carry addresses relative to the ``base`` given to
    :func:`read_symbol_file`; type names, prototypes, scopes and the ranges
    of split functions come from the DWARF information when present.
    Function symbols without a DWARF entry of their own in a file that has
    DWARF are aliases or chunk labels and come back with ``symtab_only``.
    """

    image: ElfImage
    symbols: tuple[Symbol, ...]
    types: tuple[TypeInfo, ...]
    units: tuple[CompileUnit, ...]
    build_id: bytes | None = None

    @property
    def has_dwarf(self) -> bool:
        return bool(self.units)


def read_symbol_file(data: object, base: int = 0) -> SymbolFile:
    """Parse an ELF symbol file (``.symtab``, optional ``.debug_*`` and build-id note)."""
    buf = as_bytes(data)
    if isinstance(base, bool) or not isinstance(base, int) or base < 0:
        raise ExportError("base must be a non-negative integer")
    return _read_symbol_file(buf, int(base))


def _section_data(image: ElfImage, name: str) -> bytes | None:
    section = image.section(name)
    if section is None or section.sh_type == ef.SHT_NOBITS:
        return None
    return section.data


def _pick(candidates: list, symbol: Symbol, used: set[int]):
    """The DWARF entry at the symbol's address that names it (by linkage, qualified or plain name)."""
    free = [entry for entry in candidates if id(entry) not in used]
    for key in ("linkage_name", "qualified_name", "name"):
        for entry in free:
            if getattr(entry, key) == symbol.name:
                return entry
    return None


def _merge_function(symbol: Symbol, entry: DwarfFunction, base: int) -> Symbol:
    ranges = tuple((start - base, end - base) for start, end in sorted(entry.ranges)) if len(entry.ranges) > 1 else ()
    try:
        return dataclasses.replace(
            symbol, type_name=entry.type_name, params=entry.params, variadic=entry.variadic,
            noreturn=entry.noreturn, ranges=ranges, scope=entry.scope,
            debug_name=entry.name if entry.name != symbol.name else None, linkage_name=entry.linkage_name)
    except ExportError:
        return dataclasses.replace(symbol, type_name=entry.type_name)


def _merge_variable(symbol: Symbol, entry: DwarfVariable) -> Symbol:
    try:
        return dataclasses.replace(symbol, type_name=entry.type_name, scope=entry.scope,
                                   debug_name=entry.name if entry.name != symbol.name else None,
                                   linkage_name=entry.linkage_name)
    except ExportError:
        return dataclasses.replace(symbol, type_name=entry.type_name)


@guard_parser
def _read_symbol_file(buf: bytes, base: int) -> SymbolFile:
    image = _read_elf(buf)
    build_id = read_build_id(image)
    info = _section_data(image, ".debug_info")
    abbrev = _section_data(image, ".debug_abbrev")
    if info is None or abbrev is None:
        return SymbolFile(image, symbols_from_elf(image, base), (), (), build_id)
    symbols = symbols_from_elf(image, base, labels=True)
    units = _parse_debug_info(info, abbrev, image.little_endian, _section_data(image, ".debug_str"))
    summary = _summarize(units, _section_data(image, ".debug_ranges") or b"")
    functions: dict[int, list[DwarfFunction]] = {}
    for function in summary.functions:
        functions.setdefault(function.low_pc, []).append(function)
    variables: dict[int, list[DwarfVariable]] = {}
    for variable in summary.variables:
        variables.setdefault(variable.address, []).append(variable)

    merged: list[Symbol | None] = list(symbols)
    used: set[int] = set()
    unmatched: list[int] = []
    for position, symbol in enumerate(symbols):
        if symbol.kind is SymbolKind.LABEL:
            continue
        table = functions if symbol.kind is SymbolKind.FUNC else variables
        candidates = table.get(base + symbol.addr, [])
        entry = _pick(candidates, symbol, used)
        if entry is None:
            unmatched.append(position)
            continue
        used.add(id(entry))
        merged[position] = (_merge_function(symbol, entry, base) if symbol.kind is SymbolKind.FUNC
                            else _merge_variable(symbol, entry))
    for position in unmatched:
        symbol = symbols[position]
        table = functions if symbol.kind is SymbolKind.FUNC else variables
        free = [entry for entry in table.get(base + symbol.addr, []) if id(entry) not in used]
        if len(free) == 1:  # the DWARF entry names it differently (for example a demangled symbol name)
            used.add(id(free[0]))
            merged[position] = (_merge_function(symbol, free[0], base) if symbol.kind is SymbolKind.FUNC
                                else _merge_variable(symbol, free[0]))
        elif symbol.kind is SymbolKind.FUNC:
            merged[position] = dataclasses.replace(symbol, symtab_only=True)
    return SymbolFile(image, normalize_symbols(item for item in merged if item is not None), summary.types, units,
                      build_id)
