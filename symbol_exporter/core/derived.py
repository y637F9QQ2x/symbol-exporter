"""Symbols derived from the exported ones: ARM/AArch64 mapping symbols and chunk labels.

* Mapping symbols (ARM ELF ABI, "Mapping symbols"): ``$a``/``$t`` mark the
  start of A32/T32 code and ``$d`` the start of data on ARM; ``$x`` and ``$d``
  do the same on AArch64.  Debuggers use them to pick the instruction set for
  addresses that are not function entries and to treat literal pools as data.
* Chunk labels: a function split into several address ranges gets a local
  ``<name>.cold.<n>`` function symbol at every range that does not contain its
  entry point, the way compilers label hot/cold-split code.
"""

from __future__ import annotations

import bisect
from typing import Iterable, Sequence

from .arch import EM_AARCH64, EM_ARM, ArchSpec
from .errors import ExportError
from .layout import Section, SectionIndex
from .models import Symbol, SymbolBinding, SymbolKind

__all__ = ["MAPPING_SYMBOL_NAMES", "chunk_symbols", "is_mapping_symbol", "mapping_symbols"]

#: Names of mapping symbols (a mapping symbol may also carry a ``.<suffix>``).
MAPPING_SYMBOL_NAMES = frozenset({"$a", "$t", "$d", "$x"})
#: Code extents examined (backwards from the nearest one) to find the function a data object ends in.
_SEARCH_WINDOW = 64


def is_mapping_symbol(symbol: Symbol) -> bool:
    """True for ``$a``/``$t``/``$d``/``$x`` labels (with or without a ``.suffix``)."""
    return symbol.kind is SymbolKind.LABEL and symbol.name.split(".", 1)[0] in MAPPING_SYMBOL_NAMES


def chunk_symbols(symbols: Iterable[Symbol]) -> list[Symbol]:
    """Local ``<name>.cold.<n>`` labels for the detached chunks of split functions."""
    result = []
    for symbol in symbols:
        if symbol.kind is not SymbolKind.FUNC or not symbol.ranges or symbol.symtab_only:
            continue
        number = 0
        for start, end in symbol.ranges:
            if start <= symbol.addr < end:
                continue
            number += 1
            try:
                result.append(Symbol(f"{symbol.name}.cold.{number}", start, end - start, SymbolKind.FUNC,
                                     thumb=symbol.thumb, binding=SymbolBinding.LOCAL, symtab_only=True))
            except ExportError:
                continue  # the suffixed name would be too long
    return result


def _code_extents(symbols: Sequence[Symbol]) -> list[tuple[int, int, bool]]:
    extents = []
    for symbol in symbols:
        if symbol.kind is not SymbolKind.FUNC:
            continue
        if symbol.size:
            extents.append((symbol.addr, symbol.addr + symbol.size, symbol.thumb))
        for start, end in symbol.ranges:
            extents.append((start, end, symbol.thumb))
    extents.sort()
    return extents


def mapping_symbols(symbols: Sequence[Symbol], sections: Sequence[Section], spec: ArchSpec) -> list[Symbol]:
    """Mapping symbols for ``symbols`` on ARM and AArch64 targets (empty for other machines).

    A code symbol goes at every function entry and range start (``$t`` for
    Thumb functions, ``$a`` otherwise; ``$x`` on AArch64), a ``$d`` at every
    data object that lies in a code section, and a code symbol again where
    such data ends inside a function.  Addresses that already carry a mapping
    symbol in ``symbols`` are left alone; at one address a function start
    wins over data, and data over the end of earlier data.
    """
    if spec.machine not in (EM_ARM, EM_AARCH64):
        return []
    aarch64 = spec.machine == EM_AARCH64

    def code(thumb: bool) -> str:
        return "$x" if aarch64 else ("$t" if thumb else "$a")

    existing = {symbol.addr for symbol in symbols if is_mapping_symbol(symbol)}
    chosen: dict[int, tuple[int, str]] = {}

    def offer(address: int, priority: int, name: str) -> None:
        if address in existing:
            return
        current = chosen.get(address)
        if current is None or priority > current[0]:
            chosen[address] = (priority, name)

    for symbol in symbols:
        if symbol.kind is SymbolKind.FUNC:
            offer(symbol.addr, 3, code(symbol.thumb))
            for start, _ in symbol.ranges:
                offer(start, 3, code(symbol.thumb))
    index = SectionIndex(sections)
    extents = _code_extents(symbols)
    starts = [start for start, _, _ in extents]
    for symbol in symbols:
        if symbol.kind is not SymbolKind.OBJECT:
            continue
        section = index.section_of(symbol.addr)
        if section is None or not section.executable:
            continue
        offer(symbol.addr, 2, "$d")
        end = symbol.addr + max(symbol.size, 1)
        position = bisect.bisect_right(starts, end) - 1
        for candidate in range(position, max(position - _SEARCH_WINDOW, -1), -1):
            start, stop, thumb = extents[candidate]
            if start <= end < stop:
                offer(end, 1, code(thumb))
                break
    return [Symbol(name, address, 0, SymbolKind.LABEL, binding=SymbolBinding.LOCAL)
            for address, (_, name) in sorted(chosen.items())]
