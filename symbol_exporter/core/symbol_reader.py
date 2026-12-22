"""Read an exported symbol file back into :class:`Symbol` and :class:`TypeInfo` objects."""

from __future__ import annotations

import dataclasses
from collections import deque
from dataclasses import dataclass

from . import elf_format as ef
from .byte_reader import Budget, as_bytes
from .dwarf_reader import CompileUnit, DwarfFunction, DwarfVariable, _parse_debug_info, _summarize
from .elf_reader import ElfImage, _read_elf, _symbols_from_elf, read_build_id, symbols_from_elf  # noqa: F401
from .errors import ExportError, guard_parser
from .models import Symbol, SymbolKind, TypeInfo, normalize_symbols

__all__ = ["SymbolFile", "read_symbol_file"]

#: Qualified names built to match symbols may total this many characters per byte of the file (plus slack).
QUALIFIED_NAME_FACTOR = 16
QUALIFIED_NAME_SLACK = 1 << 20


@dataclass(frozen=True, slots=True)
class SymbolFile:
    """Contents of an ELF symbol file.

    ``symbols`` carry addresses relative to the ``base`` given to
    :func:`read_symbol_file`; type names, prototypes, scopes and the ranges
    of split functions come from the DWARF information when present.
    Function symbols without a DWARF entry of their own in a file that has
    DWARF are aliases or chunk labels and come back with ``symtab_only``.

    What the reader had to leave out is counted (callers report "at least N"):
    ``skipped_symbols`` - ``.symtab`` symbols below ``base`` or with names that
    are not valid :class:`Symbol` names; ``incomplete_symbols`` - symbols whose
    DWARF prototype, scope, ranges or names did not validate (only the type is
    kept); ``dwarf_compressed`` - the DWARF sections are ``SHF_COMPRESSED`` and
    were not read; ``skipped_types``, ``skipped_entries``, ``skipped_ranges``
    and ``truncated_scopes`` as in :class:`~.dwarf_reader.DwarfSummary`.
    """

    image: ElfImage
    symbols: tuple[Symbol, ...]
    types: tuple[TypeInfo, ...]
    units: tuple[CompileUnit, ...]
    build_id: bytes | None = None
    skipped_symbols: int = 0
    incomplete_symbols: int = 0
    dwarf_compressed: bool = False
    skipped_types: int = 0
    skipped_entries: int = 0
    skipped_ranges: int = 0
    truncated_scopes: int = 0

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


def _compressed_debug_sections(image: ElfImage) -> bool:
    """Whether a DWARF section this reader uses is ``SHF_COMPRESSED`` (not decoded here)."""
    for name in (".debug_info", ".debug_abbrev", ".debug_str", ".debug_ranges"):
        section = image.section(name)
        if section is not None and section.flags & ef.SHF_COMPRESSED:
            return True
    return False


_NAME_KEYS = ("linkage_name", "qualified_name", "name")


class _Candidates:
    """The DWARF entries at one address, indexed by each of their names.

    ``free`` counts the entries not yet matched to a symbol; matched entries
    are dropped from the front of the name queues lazily, so every entry is
    looked at a bounded number of times however many share the address.
    """

    __slots__ = ("entries", "free", "_index")

    def __init__(self, entries: list, budget: Budget | None = None) -> None:
        self.entries = entries
        self.free = len(entries)
        self._index: dict[str, dict[str, deque]] = {key: {} for key in _NAME_KEYS}
        for entry in entries:
            for key in _NAME_KEYS:
                value = getattr(entry, key)
                if value is not None:
                    if key == "qualified_name" and entry.scope and budget is not None:
                        budget.spend(len(value))  # a new string per entry, not one decoded from the input
                    self._index[key].setdefault(value, deque()).append(entry)

    def pick(self, name: str, used: set[int]):
        """The first free entry, in candidate order, whose linkage, qualified or plain name is ``name``."""
        for key in _NAME_KEYS:
            queue = self._index[key].get(name)
            while queue and id(queue[0]) in used:
                queue.popleft()
            if queue:
                return queue[0]
        return None

    def take(self, entry, used: set[int]) -> None:
        used.add(id(entry))
        self.free -= 1

    def only_free(self, used: set[int]):
        """The single unmatched entry, or ``None`` when none or several are left."""
        if self.free != 1:
            return None
        return next(entry for entry in self.entries if id(entry) not in used)


def _merge_function(symbol: Symbol, entry: DwarfFunction, base: int, failures: list[int] | None = None) -> Symbol:
    """``symbol`` with ``entry``'s details (only its type when they do not validate, counted in ``failures[0]``)."""
    ranges = tuple((start - base, end - base) for start, end in sorted(entry.ranges)) if len(entry.ranges) > 1 else ()
    try:
        return dataclasses.replace(
            symbol, type_name=entry.type_name, params=entry.params, variadic=entry.variadic,
            noreturn=entry.noreturn, ranges=ranges, scope=entry.scope,
            debug_name=entry.name if entry.name != symbol.name else None, linkage_name=entry.linkage_name)
    except ExportError:
        if failures is not None:
            failures[0] += 1
        return dataclasses.replace(symbol, type_name=entry.type_name)


def _merge_variable(symbol: Symbol, entry: DwarfVariable, failures: list[int] | None = None) -> Symbol:
    """``symbol`` with ``entry``'s details (only its type when they do not validate, counted in ``failures[0]``)."""
    try:
        return dataclasses.replace(symbol, type_name=entry.type_name, scope=entry.scope,
                                   debug_name=entry.name if entry.name != symbol.name else None,
                                   linkage_name=entry.linkage_name)
    except ExportError:
        if failures is not None:
            failures[0] += 1
        return dataclasses.replace(symbol, type_name=entry.type_name)


@guard_parser
def _read_symbol_file(buf: bytes, base: int) -> SymbolFile:
    image = _read_elf(buf)
    build_id = read_build_id(image)
    info = _section_data(image, ".debug_info")
    abbrev = _section_data(image, ".debug_abbrev")
    compressed = _compressed_debug_sections(image)
    if info is None or abbrev is None or compressed:
        # No DWARF, or SHF_COMPRESSED DWARF (objcopy --compress-debug-sections): keep the .symtab
        symbols, skipped = _symbols_from_elf(image, base, False)
        return SymbolFile(image, symbols, (), (), build_id, skipped_symbols=skipped, dwarf_compressed=compressed)
    symbols, skipped = _symbols_from_elf(image, base, True)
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
    indexed: dict[tuple[bool, int], _Candidates | None] = {}
    failures = [0]
    budget = Budget(QUALIFIED_NAME_FACTOR * len(buf) + QUALIFIED_NAME_SLACK, "qualified names")

    def candidates_of(symbol: Symbol) -> _Candidates | None:
        """The DWARF entries at the symbol's address (indexed once per table and address)."""
        is_function = symbol.kind is SymbolKind.FUNC
        key = (is_function, base + symbol.addr)
        if key not in indexed:
            entries = (functions if is_function else variables).get(key[1])
            indexed[key] = _Candidates(entries, budget) if entries else None
        return indexed[key]

    for position, symbol in enumerate(symbols):
        if symbol.kind is SymbolKind.LABEL:
            continue
        candidates = candidates_of(symbol)
        entry = candidates.pick(symbol.name, used) if candidates is not None else None
        if entry is None:
            unmatched.append(position)
            continue
        candidates.take(entry, used)  # type: ignore[union-attr]
        merged[position] = (_merge_function(symbol, entry, base, failures) if symbol.kind is SymbolKind.FUNC
                            else _merge_variable(symbol, entry, failures))
    for position in unmatched:
        symbol = symbols[position]
        candidates = candidates_of(symbol)
        entry = candidates.only_free(used) if candidates is not None else None
        if entry is not None:  # the DWARF entry names it differently (for example a demangled symbol name)
            candidates.take(entry, used)  # type: ignore[union-attr]
            merged[position] = (_merge_function(symbol, entry, base, failures) if symbol.kind is SymbolKind.FUNC
                                else _merge_variable(symbol, entry, failures))
        elif symbol.kind is SymbolKind.FUNC:
            merged[position] = dataclasses.replace(symbol, symtab_only=True)
    return SymbolFile(image, normalize_symbols(item for item in merged if item is not None), summary.types, units,
                      build_id, skipped, failures[0], False, summary.skipped_types, summary.skipped_entries,
                      summary.skipped_ranges, summary.truncated_scopes)
