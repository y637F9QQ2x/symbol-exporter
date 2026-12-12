"""Section layout of exported symbol files.

The ELF writer describes every address that symbols live at with an
``SHF_ALLOC`` ``SHT_NOBITS`` section, so debuggers can classify each symbol and
relocate it with its section.  Allocated sections must never overlap: GDB
drops one of two overlapping sections from its pc-to-section map and then
resolves addresses in the dropped one to symbols of the other.

:func:`plan_sections` therefore starts from the analysed binary's real sections
(clipped so that none overlap) and covers every symbol outside them with
*synthetic* sections that fill only the gaps between real ones.  Without real
sections the whole layout is synthetic: one section per run of consecutive
code or data symbols.
"""

from __future__ import annotations

import bisect
import enum
import re
from dataclasses import dataclass
from typing import Iterable, Sequence

from .errors import ExportError
from .models import U64_MAX, Symbol, SymbolKind

__all__ = [
    "MAX_SECTIONS",
    "RESERVED_SECTION_NAMES",
    "Section",
    "SectionIndex",
    "SectionKind",
    "plan_sections",
    "sanitize_section_name",
]

#: Most allocated sections in one layout (the ELF writer adds a few more of its own).
MAX_SECTIONS = 0xFE00
#: Most synthetic sections before the runs of one gap are merged into a single section.
MAX_SYNTHETIC_SECTIONS = 4096
#: Names the ELF and DWARF writers use for their own sections.
RESERVED_SECTION_NAMES = frozenset({
    "", ".symtab", ".strtab", ".shstrtab", ".debug_abbrev", ".debug_info", ".debug_str", ".debug_ranges",
    ".debug_aranges", ".debug_line",
})
_NAME_RE = re.compile(r"\.?[A-Za-z_][A-Za-z0-9_.$-]*")
_BAD_CHARS = re.compile(r"[^A-Za-z0-9_.$-]")
_MAX_SECTION_NAME = 128


class SectionKind(enum.Enum):
    """Contents of a section, which selects its ELF flags."""

    CODE = "code"  # SHF_ALLOC | SHF_EXECINSTR
    RODATA = "rodata"  # SHF_ALLOC
    DATA = "data"  # SHF_ALLOC | SHF_WRITE


def sanitize_section_name(text: object) -> str:
    """A section name usable in ELF files and GDB/LLDB commands.

    Characters other than ``[A-Za-z0-9_.$-]`` become ``_``; a name that would
    start with a digit gets a ``_`` prefix; names the writers reserve get a
    ``_`` suffix.  Empty input becomes ``.sect``.
    """
    name = _BAD_CHARS.sub("_", text if isinstance(text, str) else "")[:_MAX_SECTION_NAME]
    if not name.strip("."):
        name = ".sect"
    if not _NAME_RE.fullmatch(name):
        name = ("." + "_" + name[1:]) if name.startswith(".") else "_" + name
        name = name[:_MAX_SECTION_NAME]
        if not _NAME_RE.fullmatch(name):
            name = ".sect"
    if name in RESERVED_SECTION_NAMES or name.startswith(".debug_"):
        name += "_"
    return name


@dataclass(frozen=True, slots=True)
class Section:
    """An allocated address range (offsets from the layout's origin)."""

    name: str
    start: int
    end: int
    kind: SectionKind = SectionKind.DATA
    synthetic: bool = False
    overlay: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not _NAME_RE.fullmatch(self.name) or len(self.name) > _MAX_SECTION_NAME:
            raise ExportError(f"invalid section name {self.name!r}")
        for what, value, high in (("start", self.start, U64_MAX), ("end", self.end, U64_MAX + 1)):
            if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= high:
                raise ExportError(f"section {self.name!r} {what} must be an integer in 0..{high:#x}")
        if self.end <= self.start:
            raise ExportError(f"section {self.name!r} is empty")
        if not isinstance(self.kind, SectionKind):
            raise ExportError("section kind must be a SectionKind")
        if not isinstance(self.synthetic, bool):
            raise ExportError("synthetic must be a bool")
        if not isinstance(self.overlay, bool):
            raise ExportError("overlay must be a bool")

    @property
    def size(self) -> int:
        return self.end - self.start

    @property
    def executable(self) -> bool:
        return self.kind is SectionKind.CODE

    def contains(self, address: int) -> bool:
        return self.start <= address < self.end


class SectionIndex:
    """Find the section containing an address (sections must be sorted and disjoint)."""

    __slots__ = ("sections", "_starts")

    def __init__(self, sections: Sequence[Section]) -> None:
        self.sections = tuple(sections)
        self._starts = [section.start for section in self.sections]

    def index_of(self, address: int) -> int | None:
        position = bisect.bisect_right(self._starts, address) - 1
        if position >= 0 and self.sections[position].contains(address):
            return position
        return None

    def section_of(self, address: int) -> Section | None:
        position = self.index_of(address)
        return None if position is None else self.sections[position]


def _unique(name: str, used: set[str], counters: dict[str, int]) -> str:
    """``name``, or the first free ``name.N`` (``counters`` remembers the last ``N`` taken per name).

    The base is shortened rather than the suffixed string, so the suffix is
    never cut off: a name already at the length limit still gets distinct
    candidates.  ``used`` only grows, so resuming at the remembered number
    finds the same first free ``N`` as counting from 1.
    """
    if name not in used:
        used.add(name)
        return name
    number = counters.get(name, 0)
    while True:
        number += 1
        suffix = f".{number}"
        candidate = name[:_MAX_SECTION_NAME - len(suffix)] + suffix
        if candidate not in used:
            counters[name] = number
            used.add(candidate)
            return candidate


def _clean_real(sections: Iterable[Section]) -> list[Section]:
    items = []
    for index, section in enumerate(sections):
        if not isinstance(section, Section):
            raise ExportError(f"sections[{index}] is a {type(section).__name__}, not a Section")
        items.append(section)
        if len(items) > MAX_SECTIONS:
            raise ExportError(f"more than {MAX_SECTIONS} sections")
    items.sort(key=lambda item: (item.overlay, item.start, -item.end, item.name, item.kind.value, item.synthetic))
    result: list[Section] = []
    used: set[str] = set()
    counters: dict[str, int] = {}
    overlays: list[Section] = []
    for section in items:
        if section.overlay:
            overlays.append(section)
            continue
        start = section.start
        if result and start < result[-1].end:
            start = result[-1].end  # clip the overlap away; drop sections contained in earlier ones
        if start >= section.end:
            continue
        name = _unique(section.name, used, counters)
        result.append(Section(name, start, section.end, section.kind, section.synthetic))
    # An overlay keeps only the gap that begins at its own start, up to the next section.  When another
    # section already covers its start, the overlay is shadowed: the addresses it spans belong to the
    # sections there (a .tbss template's range is reused by .init_array, .fini_array, ...), so any hole
    # left further on (alignment padding, the space past those sections) is not the overlay's and is
    # left to the synthetic gap sections instead of attributing its symbols to the overlay.
    # Overlays come in ascending start order, so of the overlays placed so far only the last one can
    # contain this start, and the next section above it is always a real one: one index over the real
    # sections serves every overlay.
    real = result
    index = SectionIndex(real)
    placed: list[Section] = []
    last_end = -1
    for section in overlays:
        start = section.start
        if index.index_of(start) is not None or start < last_end:
            continue
        following = bisect.bisect_right(index._starts, start)
        end = min(section.end, real[following].start) if following < len(real) else section.end
        name = _unique(section.name, used, counters)
        placed.append(Section(name, start, end, section.kind, section.synthetic, True))
        last_end = end
    return sorted(real + placed, key=lambda item: item.start)


def _points(symbols: Iterable[Symbol]) -> list[tuple[int, int, bool]]:
    """``(start, end, is_code)`` address extents that must lie inside sections."""
    points = []
    for symbol in symbols:
        code = symbol.kind is SymbolKind.FUNC or (symbol.kind is SymbolKind.LABEL
                                                  and symbol.name.split(".", 1)[0] != "$d")
        points.append((symbol.addr, min(symbol.addr + max(symbol.size, 1), U64_MAX + 1), code))
        for start, end in symbol.ranges:
            points.append((start, end, True))
    points.sort()
    return points


def _runs(points: list[tuple[int, int, bool]], limit: int) -> list[tuple[int, int, bool]]:
    """Merge address-ordered points into runs of one kind, each clipped to ``limit`` and the next run."""
    runs: list[list] = []
    for start, end, code in points:
        if runs and runs[-1][2] == code:
            runs[-1][1] = max(runs[-1][1], end)
        else:
            runs.append([start, end, code])
    result = []
    for index, (start, end, code) in enumerate(runs):
        stop = runs[index + 1][0] if index + 1 < len(runs) else limit
        end = min(end, stop, limit)
        if end > start:
            result.append((start, end, code))
    return result


def plan_sections(symbols: Iterable[Symbol], sections: Iterable[Section] = ()) -> tuple[Section, ...]:
    """Disjoint sections covering ``sections`` (the real ones) and every symbol.

    Real sections are kept (overlaps clipped away, duplicate names numbered;
    overlay sections give way to every other section: one keeps only the gap
    at its own start, and is dropped when another section covers that start);
    symbols outside them get synthetic sections named ``.text``/``.data``
    (numbered when taken) that fill only the gaps between real sections.  The
    result is sorted by address.
    """
    real = _clean_real(sections)
    index = SectionIndex(real)
    used = {section.name for section in real}
    counters: dict[str, int] = {}
    outside: dict[int, list[tuple[int, int, bool]]] = {}
    for start, end, code in _points(symbols):
        if index.index_of(start) is not None:
            continue
        gap = bisect.bisect_right(index._starts, start)  # real sections at positions >= gap start above it
        outside.setdefault(gap, []).append((start, end, code))
    synthetic: list[tuple[int, int, bool]] = []
    for gap, points in outside.items():
        limit = real[gap].start if gap < len(real) else U64_MAX + 1
        synthetic += _runs(points, limit)
    if len(synthetic) > MAX_SYNTHETIC_SECTIONS:
        merged = []
        for gap, points in outside.items():
            limit = real[gap].start if gap < len(real) else U64_MAX + 1
            end = min(max(point[1] for point in points), limit)
            merged.append((points[0][0], end, any(point[2] for point in points)))
        synthetic = merged
    created = []
    for start, end, code in sorted(synthetic):
        name = _unique(".text" if code else ".data", used, counters)
        created.append(Section(name, start, end, SectionKind.CODE if code else SectionKind.DATA, True))
    result = sorted(real + created, key=lambda item: item.start)
    if len(result) > MAX_SECTIONS:
        raise ExportError(f"the symbols need more than {MAX_SECTIONS} sections")
    return tuple(result)
