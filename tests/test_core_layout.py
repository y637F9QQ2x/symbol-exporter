"""Section layout: real sections, synthetic gap sections, and no overlapping allocated sections."""

from __future__ import annotations

import bisect
import os
import random
import time

import pytest

from symbol_exporter.core import layout as layout_module
from symbol_exporter.core.elf_reader import read_elf
from symbol_exporter.core.elf_writer import write_elf_symtab
from symbol_exporter.core.errors import ExportError
from symbol_exporter.core.layout import (
    RESERVED_SECTION_NAMES,
    Section,
    SectionIndex,
    SectionKind,
    plan_sections,
    sanitize_section_name,
)
from symbol_exporter.core.models import U64_MAX, Symbol, SymbolKind

FUNC, OBJECT, LABEL = SymbolKind.FUNC, SymbolKind.OBJECT, SymbolKind.LABEL
CODE, RODATA, DATA = SectionKind.CODE, SectionKind.RODATA, SectionKind.DATA
SHF_ALLOC = 2


@pytest.mark.parametrize(
    "text, name",
    [
        (".text", ".text"),
        (".text$mn", ".text$mn"),
        ("__TEXT,__text", "__TEXT___text"),
        ("odd name!", "odd_name_"),
        ("1st", "_1st"),
        (".1st", "._1st"),
        ("", ".sect"),
        ("...", ".sect"),
        (None, ".sect"),
        (".symtab", ".symtab_"),
        (".debug_info", ".debug_info_"),
        (".debug_custom", ".debug_custom_"),
        ("x" * 300, "x" * 128),
        ("été", "_t_"),
    ],
)
def test_sanitize_section_name(text, name):
    result = sanitize_section_name(text)
    assert result == name
    Section(result, 0, 1)  # always valid


def test_section_validation_and_helpers():
    section = Section(".text", 0x10, 0x20, CODE)
    assert section.size == 0x10 and section.executable and section.contains(0x10) and not section.contains(0x20)
    assert not Section(".data", 0, 1).executable and not Section(".data", 0, 1).synthetic
    for kwargs, message in (
        ({"name": "bad name"}, "invalid section name"),
        ({"name": "x" * 129}, "invalid section name"),
        ({"name": 5}, "invalid section name"),
        ({"start": -1}, "start must be"),
        ({"start": True}, "start must be"),
        ({"end": U64_MAX + 2}, "end must be"),
        ({"end": 0x10}, "is empty"),
        ({"kind": "code"}, "SectionKind"),
        ({"synthetic": 1}, "bool"),
    ):
        arguments = {"name": ".text", "start": 0x10, "end": 0x20, "kind": CODE, "synthetic": False}
        arguments.update(kwargs)
        with pytest.raises(ExportError, match=message):
            Section(**arguments)
    assert ".symtab" in RESERVED_SECTION_NAMES


def test_section_index():
    index = SectionIndex([Section(".a", 0x10, 0x20), Section(".b", 0x30, 0x40)])
    assert [index.index_of(address) for address in (0, 0x10, 0x1F, 0x20, 0x30, 0x40)] == [None, 0, 0, None, 1, None]
    assert index.section_of(0x35).name == ".b" and index.section_of(0x25) is None


def test_real_sections_are_kept_cleaned_and_symbols_outside_get_gap_sections():
    real = [Section(".data", 0x3000, 0x3100, DATA), Section(".text", 0x1000, 0x2000, CODE),
            Section(".text", 0x2000, 0x2100, CODE), Section(".inner", 0x1100, 0x1200, CODE),
            Section(".over", 0x1F00, 0x2400, RODATA)]
    symbols = [Symbol("__elf_header", 0, 0x40, OBJECT), Symbol("__elf_program_headers", 0x40, 0x38, OBJECT),
               Symbol("main", 0x1010, 0x10), Symbol("tail_code", 0x2800, 0x10), Symbol("tail_data", 0x2810, 8, OBJECT),
               Symbol("tail_code2", 0x2820, 0x900), Symbol("far", 0x10000, 0)]
    planned = plan_sections(symbols, real)
    assert planned == (
        Section(".data.1", 0, 0x78, DATA, True),  # the headers below the first real section
        Section(".text", 0x1000, 0x2000, CODE),  # .inner lies inside it and is dropped
        Section(".over", 0x2000, 0x2400, RODATA),  # clipped; the second .text is then covered and dropped
        Section(".text.1", 0x2800, 0x2810, CODE, True),
        Section(".data.2", 0x2810, 0x2818, DATA, True),
        Section(".text.2", 0x2820, 0x3000, CODE, True),  # clipped at the next real section
        Section(".data", 0x3000, 0x3100, DATA),
        Section(".text.3", 0x10000, 0x10001, CODE, True),
    )
    assert plan_sections(symbols, planned) == planned  # planning is idempotent


def test_without_real_sections_runs_of_code_and_data_become_sections():
    symbols = [Symbol("f", 0x1000, 0x10), Symbol("g", 0x1100, 0), Symbol("table", 0x1200, 8, OBJECT),
               Symbol("$d", 0x1200, 0, LABEL), Symbol("h", 0x1300, 4), Symbol("x", 0x3000, 4, OBJECT),
               Symbol("split", 0x4000, 0x10, ranges=((0x4000, 0x4010), (0x5000, 0x5020)))]
    assert plan_sections(symbols) == (
        Section(".text", 0x1000, 0x1101, CODE, True),
        Section(".data", 0x1200, 0x1208, DATA, True),
        Section(".text.1", 0x1300, 0x1304, CODE, True),
        Section(".data.1", 0x3000, 0x3004, DATA, True),
        Section(".text.2", 0x4000, 0x5020, CODE, True),
    )
    assert plan_sections([]) == ()
    assert plan_sections([Symbol("top", U64_MAX)]) == (Section(".text", U64_MAX, U64_MAX + 1, CODE, True),)


def test_too_many_runs_are_merged_per_gap(monkeypatch):
    monkeypatch.setattr(layout_module, "MAX_SYNTHETIC_SECTIONS", 3)
    symbols = [Symbol(f"s{i}", i * 0x10, 4, FUNC if i % 2 else OBJECT) for i in range(8)]
    real = [Section(".mid", 0x40, 0x48, RODATA)]
    assert plan_sections(symbols, real) == (Section(".text", 0, 0x34, CODE, True), Section(".mid", 0x40, 0x48, RODATA),
                                            Section(".text.1", 0x50, 0x74, CODE, True))


def test_section_count_and_input_validation(monkeypatch):
    with pytest.raises(ExportError, match="not a Section"):
        plan_sections([], [("x", 0, 1)])  # type: ignore[list-item]
    monkeypatch.setattr(layout_module, "MAX_SECTIONS", 2)
    with pytest.raises(ExportError, match="more than 2 sections"):
        plan_sections([], [Section(f".s{i}", i, i + 1) for i in range(3)])
    with pytest.raises(ExportError, match="need more than 2 sections"):
        plan_sections([Symbol("a", 0x10, 1), Symbol("b", 0x30, 1, OBJECT), Symbol("c", 0x50, 1)])


def test_data_symbols_at_the_image_base_do_not_overlap_the_code():
    """Loader header symbols at the image base below the functions (the GDB 'unexpected overlap' case)."""
    symbols = [Symbol("__elf_header", 0, 0x40, OBJECT), Symbol("main", 0x1000, 0x40),
               Symbol("helper", 0x1040, 0x10), Symbol("counter", 0x3000, 4, OBJECT),
               Symbol("__elf_dynamic_table", 0x2E00, 0x1F0, OBJECT)]
    for sections in ((), (Section(".text", 0x1000, 0x2000, CODE), Section(".dynamic", 0x2E00, 0x2FF0, DATA),
                          Section(".data", 0x3000, 0x3010, DATA))):
        image = read_elf(write_elf_symtab(symbols, "x86_64", 0x400000, sections=sections))
        allocated = sorted((s.addr, s.addr + s.size) for s in image.sections if s.flags & SHF_ALLOC)
        assert all(end <= next_start for (_, end), (next_start, _) in zip(allocated, allocated[1:]))
        by_index = {s.index: s for s in image.sections}
        for elf_symbol in image.symbols[1:]:
            section = by_index[elf_symbol.shndx]
            assert section.addr <= elf_symbol.value < section.addr + section.size
            expected_code = elf_symbol.name in ("main", "helper")
            assert bool(section.flags & 4) is expected_code


# -- overlay (TLS .tbss) sections ---------------------------------------------------------------------


def _section_of(layout, address):
    found = SectionIndex(layout).section_of(address)
    return found.name if found is not None else None


def test_tls_overlay_gives_way_to_the_sections_it_overlaps():
    """A .tbss placeholder overlapping .init_array/.fini_array must not swallow them (LLDB mapped TLS addresses to .tbss)."""
    sections = [Section(".tdata", 0x3DE0, 0x3DF0, DATA), Section(".tbss", 0x3DF0, 0x3E00, DATA, overlay=True),
                Section(".init_array", 0x3DF0, 0x3DF8, DATA), Section(".fini_array", 0x3DF8, 0x3E00, DATA),
                Section(".dynamic", 0x3E00, 0x3FC0, DATA)]
    entry = Symbol("__frame_dummy_init_array_entry", 0x3DF0, 8, OBJECT)
    finish = Symbol("__do_global_dtors_aux_fini_array_entry", 0x3DF8, 8, OBJECT)
    layout = plan_sections([entry, finish], sections)
    assert [(item.name, item.start, item.end) for item in layout] == [
        (".tdata", 0x3DE0, 0x3DF0), (".init_array", 0x3DF0, 0x3DF8), (".fini_array", 0x3DF8, 0x3E00),
        (".dynamic", 0x3E00, 0x3FC0)]
    assert _section_of(layout, entry.addr) == ".init_array" and _section_of(layout, finish.addr) == ".fini_array"
    image = read_elf(write_elf_symtab([entry, finish], "x86_64", 0x400000, sections=sections))
    names = {section.name for section in image.sections}
    assert ".tbss" not in names and {".init_array", ".fini_array"} <= names
    by_index = {index: section.name for index, section in enumerate(image.sections)}
    shndx = {symbol.name: by_index[symbol.shndx] for symbol in image.symbols if symbol.name}
    assert shndx == {entry.name: ".init_array", finish.name: ".fini_array"}


def test_overlay_keeps_only_the_uncovered_part_at_its_start():
    # Start uncovered: keeps the part from its start up to the next section.
    sections = [Section(".a", 0x100, 0x110, DATA), Section(".tbss", 0x110, 0x140, DATA, overlay=True),
                Section(".c", 0x130, 0x200, DATA)]
    layout = plan_sections([], sections)
    assert [(item.name, item.start, item.end, item.overlay) for item in layout] == [
        (".a", 0x100, 0x110, False), (".tbss", 0x110, 0x130, True), (".c", 0x130, 0x200, False)]
    # Alone in a gap: kept whole; ordering of the input does not matter.
    alone = plan_sections([], [Section(".tbss", 0x500, 0x520, DATA, overlay=True), Section(".x", 0x100, 0x200)])
    assert [(item.name, item.start, item.end) for item in alone] == [(".x", 0x100, 0x200), (".tbss", 0x500, 0x520)]
    # Uncovered start past the last section: runs to its own end.
    tail = plan_sections([], [Section(".x", 0x100, 0x200), Section(".tbss", 0x280, 0x300, DATA, overlay=True)])
    assert [(item.name, item.start, item.end) for item in tail] == [(".x", 0x100, 0x200), (".tbss", 0x280, 0x300)]
    # Two adjacent overlays both keep their own start; a name clash is numbered.
    twice = plan_sections([], [Section(".tbss", 0x0, 0x10, DATA, overlay=True),
                               Section(".tbss", 0x10, 0x20, DATA, overlay=True)])
    assert [(item.name, item.start, item.end) for item in twice] == [(".tbss", 0x0, 0x10), (".tbss.1", 0x10, 0x20)]
    # Symbols in the overlay's surviving part stay there; symbols outside every section still get gap sections.
    mixed = plan_sections([Symbol("tls", 0x124, 4, OBJECT), Symbol("f", 0x300, 4)], sections)
    assert _section_of(mixed, 0x124) == ".tbss" and _section_of(mixed, 0x300) == ".text"


def test_overlay_with_a_covered_start_is_dropped_and_leaves_its_holes_to_gap_sections():
    """A shadowed overlay must not claim the holes after the sections covering its start."""
    # Covered start, hole between covering sections and the next one (alignment padding).
    sections = [Section(".a", 0x100, 0x110, DATA), Section(".b", 0x110, 0x120, DATA),
                Section(".tbss", 0x100, 0x140, DATA, overlay=True), Section(".c", 0x130, 0x200, DATA)]
    layout = plan_sections([], sections)
    assert [(item.name, item.start, item.end) for item in layout] == [
        (".a", 0x100, 0x110), (".b", 0x110, 0x120), (".c", 0x130, 0x200)]
    padded = plan_sections([Symbol("g_flag", 0x124, 4, OBJECT), Symbol("f", 0x128, 4)], sections)
    assert _section_of(padded, 0x124) == ".data" and _section_of(padded, 0x128) == ".text"
    assert all(not item.overlay for item in padded)
    # Trailing .tbss past the last real section: nothing of it is kept, a symbol there gets a gap section.
    tail_sections = [Section(".x", 0x100, 0x200), Section(".tbss", 0x180, 0x300, DATA, overlay=True)]
    assert [(item.name, item.start, item.end) for item in plan_sections([], tail_sections)] == [(".x", 0x100, 0x200)]
    tail = plan_sections([Symbol("g_counter", 0x240, 8, OBJECT)], tail_sections)
    assert _section_of(tail, 0x240) == ".data" and ".tbss" not in {item.name for item in tail}
    # An overlay whose start is covered by an earlier overlay is dropped as well.
    twice = plan_sections([], [Section(".tbss", 0x0, 0x10, DATA, overlay=True),
                               Section(".tbss", 0x8, 0x20, DATA, overlay=True)])
    assert [(item.name, item.start, item.end) for item in twice] == [(".tbss", 0x0, 0x10)]
    # The written ELF agrees: no .tbss section, and the symbol lives in the synthetic one.
    image = read_elf(write_elf_symtab([Symbol("g_counter", 0x240, 8, OBJECT)], "x86_64", 0x400000,
                                      sections=tail_sections))
    names = {section.name for section in image.sections}
    assert ".tbss" not in names
    by_index = {index: section.name for index, section in enumerate(image.sections)}
    assert {by_index[s.shndx] for s in image.symbols if s.name == "g_counter"} == {".data"}


def test_overlay_flag_validation():
    with pytest.raises(ExportError, match="overlay must be a bool"):
        Section(".tbss", 0, 1, DATA, overlay=1)  # type: ignore[arg-type]
    assert Section(".tbss", 0, 1).overlay is False


# -- duplicate names at the length limit, and the cost of numbering -----------------------------------


def _assert_distinct_valid_names(layout, count):
    names = [section.name for section in layout]
    assert len(names) == count and len(set(names)) == count
    for name in names:
        assert len(name) <= 128
        Section(name, 0, 1)  # always valid


@pytest.mark.parametrize("name, count", [("A" * 128, 2), ("A" * 128, 3), ("B" * 127, 12), ("C" * 126, 12)])
def test_duplicate_names_at_the_length_limit_get_distinct_numbers(name, count):
    """Numbering used to cut the suffix off again, so the loop never ended for names of 126-128 characters."""
    sections = [Section(name, index * 0x10, index * 0x10 + 8, DATA) for index in range(count)]
    layout = plan_sections([], sections)
    _assert_distinct_valid_names(layout, count)
    assert layout[0].name == name and layout[1].name == name[:126] + ".1"
    assert all(section.name.startswith(name[:120]) for section in layout)
    assert plan_sections([], layout) == layout  # the numbered names are kept as they are


def test_many_duplicate_names_and_synthetic_runs_are_numbered_in_linear_time():
    sections = [Section(".x", index * 0x10, index * 0x10 + 8, DATA) for index in range(20_000)]
    symbols = [Symbol(f"s{index}", 0x100000 + index * 0x10, 4, FUNC if index % 2 else OBJECT)
               for index in range(layout_module.MAX_SYNTHETIC_SECTIONS)]
    started = time.monotonic()
    layout = plan_sections(symbols, sections)
    elapsed = time.monotonic() - started
    if os.environ.get("SYMBOL_EXPORTER_PERF"):
        assert elapsed < 30  # an algorithmic bound: numbering used to be quadratic
    _assert_distinct_valid_names(layout, 20_000 + layout_module.MAX_SYNTHETIC_SECTIONS)
    assert layout[0].name == ".x" and layout[1].name == ".x.1" and layout[19_999].name == ".x.19999"
    synthetic = [section.name for section in layout if section.synthetic]
    assert synthetic[:4] == [".data", ".text", ".data.1", ".text.1"]
    assert synthetic[-1] == f".text.{layout_module.MAX_SYNTHETIC_SECTIONS // 2 - 1}"


def _old_clean_real(sections):
    """The overlay placement before the single-index rewrite (one index rebuild per overlay)."""
    items = sorted(sections, key=lambda item: (item.overlay, item.start, -item.end, item.name, item.kind.value,
                                               item.synthetic))
    result, used, overlays = [], set(), []

    def unique(name):
        if name not in used:
            used.add(name)
            return name
        counter = 1
        while f"{name}.{counter}" in used:
            counter += 1
        used.add(f"{name}.{counter}")
        return f"{name}.{counter}"

    for section in items:
        if section.overlay:
            overlays.append(section)
            continue
        start = section.start
        if result and start < result[-1].end:
            start = result[-1].end
        if start >= section.end:
            continue
        result.append(Section(unique(section.name), start, section.end, section.kind, section.synthetic))
    for section in overlays:
        index = SectionIndex(result)
        start = section.start
        if index.index_of(start) is not None:
            continue
        following = bisect.bisect_right(index._starts, start)
        end = min(section.end, result[following].start) if following < len(result) else section.end
        result.insert(following, Section(unique(section.name), start, end, section.kind, section.synthetic, True))
    return result


def test_overlay_placement_matches_the_previous_algorithm():
    rng = random.Random(42)
    kinds = (CODE, RODATA, DATA)
    for _ in range(20):
        sections = []
        for _ in range(500):
            start = rng.randrange(0, 0x4000)
            sections.append(Section(rng.choice((".a", ".b", ".tbss", ".a.1")), start, start + rng.randint(1, 0x180),
                                    rng.choice(kinds), rng.random() < 0.1, rng.random() < 0.4))
        assert layout_module._clean_real(sections) == _old_clean_real(sections)


def test_many_overlays_are_placed_in_linear_time():
    count = 30_000
    sections = []
    for index in range(count):
        sections.append(Section(".tbss", index * 0x20, index * 0x20 + 0x18, DATA, overlay=True))
        sections.append(Section(".r", index * 0x20 + 0x10, index * 0x20 + 0x18, DATA))
    started = time.monotonic()
    layout = plan_sections([], sections)
    elapsed = time.monotonic() - started
    if os.environ.get("SYMBOL_EXPORTER_PERF"):
        assert elapsed < 30  # an algorithmic bound: placement used to rebuild an index per overlay
    assert len(layout) == 2 * count
    overlays = [section for section in layout if section.overlay]
    assert len(overlays) == count and all(section.size == 0x10 for section in overlays)
    assert overlays[0].name == ".tbss" and overlays[-1].name == f".tbss.{count - 1}"
