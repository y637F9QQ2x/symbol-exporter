"""Round trips: write symbols (and types) to an ELF/DWARF file, read them back, compare."""

from __future__ import annotations

import dataclasses
import os
import struct
import time

import pytest

from symbol_exporter.core.arch import supported_architectures
from symbol_exporter.core.dwarf_writer import write_dwarf
from symbol_exporter.core.elf_reader import read_elf
from symbol_exporter.core.elf_writer import ExtraSection, build_elf, write_elf_symtab
from symbol_exporter.core.arch import resolve_arch
from symbol_exporter.core.errors import ExportError, ParseError
from symbol_exporter.core.models import (
    Member,
    Parameter,
    Symbol,
    SymbolBinding,
    SymbolKind,
    TypeEncoding,
    TypeInfo,
    normalize_symbols,
    normalize_types,
)
from symbol_exporter.core.symbol_reader import read_symbol_file

FUNC = SymbolKind.FUNC
OBJECT = SymbolKind.OBJECT

TYPES = [
    TypeInfo("int", 4, TypeEncoding.SIGNED),
    TypeInfo("unsigned int", 4, TypeEncoding.UNSIGNED),
    TypeInfo("char", 1, TypeEncoding.SIGNED_CHAR),
    TypeInfo("uint8_t", 1, TypeEncoding.UNSIGNED_CHAR),
    TypeInfo("bool", 1, TypeEncoding.BOOLEAN),
    TypeInfo("double", 8, TypeEncoding.FLOAT),
    TypeInfo("wchar16", 2, TypeEncoding.UTF),
    TypeInfo("char*", 8, TypeEncoding.POINTER, "char"),
    TypeInfo("char**", 8, TypeEncoding.POINTER, "char*"),
    TypeInfo("void*", 8, TypeEncoding.POINTER),
]

SYMBOLS = [
    Symbol("main", 0x1000, 0x80, FUNC, "int"),
    Symbol("_ZN3foo3barEv", 0x1080, 0x20, FUNC),
    Symbol("get_name", 0x10A0, 0, FUNC, "char*"),
    Symbol("argv_copy", 0x4000, 8, OBJECT, "char**"),
    Symbol("ratio", 0x4008, 8, OBJECT, "double"),
    Symbol("untyped_blob", 0x4010, 64, OBJECT),
    Symbol("flag", 0x4050, 1, OBJECT, "bool"),
]


@pytest.mark.parametrize("arch", supported_architectures())
def test_dwarf_round_trip_on_every_architecture(arch):
    base = 0x10000
    result = read_symbol_file(write_dwarf(SYMBOLS, TYPES, arch, base), base)
    assert result.symbols == normalize_symbols(SYMBOLS)
    assert result.types == normalize_types(TYPES)
    assert result.has_dwarf and len(result.units) == 1
    assert result.image.machine == resolve_arch(arch).machine


def test_symbol_table_only_round_trip():
    result = read_symbol_file(write_elf_symtab(SYMBOLS, "x86_64", 0x400000), 0x400000)
    assert not result.has_dwarf and result.types == () and result.units == ()
    assert result.symbols == normalize_symbols(Symbol(s.name, s.addr, s.size, s.kind) for s in SYMBOLS)


def test_thumb_functions_round_trip():
    symbols = [Symbol("t", 0x100, 8, FUNC, "int", thumb=True), Symbol("a", 0x200, 8, FUNC, "int")]
    result = read_symbol_file(write_dwarf(symbols, TYPES[:1], "thumb2", 0x8000), 0x8000)
    assert result.symbols == normalize_symbols(symbols)


def test_unresolved_types_come_back_as_none():
    symbols = [Symbol("f", 0x10, 4, FUNC, "missing_t"), Symbol("v", 0x20, 4, OBJECT, "missing_t")]
    result = read_symbol_file(write_dwarf(symbols, [], "x86"))
    assert [s.type_name for s in result.symbols] == [None, None]


def test_reading_with_another_base():
    data = write_dwarf(SYMBOLS, TYPES, "aarch64", 0x10000)
    absolute = read_symbol_file(data)
    assert [s.addr for s in absolute.symbols] == [0x10000 + s.addr for s in normalize_symbols(SYMBOLS)]
    assert [s.type_name for s in absolute.symbols] == [s.type_name for s in normalize_symbols(SYMBOLS)]
    partial = read_symbol_file(data, 0x14000)
    assert [s.name for s in partial.symbols] == ["argv_copy", "ratio", "untyped_blob", "flag"]


def test_strp_names_resolve_through_debug_str():
    abbrev = bytes([1, 0x11, 1, 0, 0, 2, 0x2E, 0, 0x03, 0x0E, 0x11, 0x01, 0x49, 0x13, 0, 0,
                    3, 0x24, 0, 0x03, 0x0E, 0x3E, 0x0B, 0x0B, 0x0B, 0, 0, 0])
    strings = b"\x00entry\x00long\x00"
    body = b"\x01" + b"\x02" + struct.pack("<II", 1, 0x401000) + struct.pack("<I", 11 + 1 + 13) + b"\x03"
    body += struct.pack("<I", 7) + b"\x05\x08" + b"\x00"
    info = struct.pack("<IHIB", 7 + len(body), 4, 0, 4) + body
    sections = (ExtraSection(".debug_abbrev", abbrev), ExtraSection(".debug_info", info),
                ExtraSection(".debug_str", strings))
    data = build_elf(normalize_symbols([Symbol("entry", 0x1000, 4)]), resolve_arch("x86"), 0x400000, sections)
    result = read_symbol_file(data, 0x400000)
    assert result.types == (TypeInfo("long", 8, TypeEncoding.SIGNED),)
    assert result.symbols == (Symbol("entry", 0x1000, 4, FUNC, "long"),)


@pytest.mark.parametrize("compressed", [".debug_info", ".debug_abbrev", ".debug_str"])
def test_compressed_debug_sections_fall_back_to_the_symbol_table(compressed):
    """objcopy --compress-debug-sections=zlib-gabi output keeps its .symtab instead of failing."""
    import zlib

    abbrev = bytes([1, 0x11, 1, 0, 0, 2, 0x2E, 0, 0x03, 0x0E, 0x11, 0x01, 0x49, 0x13, 0, 0,
                    3, 0x24, 0, 0x03, 0x0E, 0x3E, 0x0B, 0x0B, 0x0B, 0, 0, 0])
    strings = b"\x00entry\x00long\x00"
    body = b"\x01" + b"\x02" + struct.pack("<II", 1, 0x401000) + struct.pack("<I", 11 + 1 + 13) + b"\x03"
    body += struct.pack("<I", 7) + b"\x05\x08" + b"\x00"
    info = struct.pack("<IHIB", 7 + len(body), 4, 0, 4) + body
    contents = {".debug_abbrev": abbrev, ".debug_info": info, ".debug_str": strings}
    sections = []
    for name, data in contents.items():
        if name == compressed:  # Elf32_Chdr (ELFCOMPRESS_ZLIB) + zlib stream, flagged SHF_COMPRESSED
            sections.append(ExtraSection(name, struct.pack("<III", 1, len(data), 1) + zlib.compress(data),
                                         flags=0x800, addralign=4))
        else:
            sections.append(ExtraSection(name, data))
    data = build_elf(normalize_symbols([Symbol("entry", 0x1000, 4)]), resolve_arch("x86"), 0x400000, tuple(sections))
    result = read_symbol_file(data, 0x400000)
    assert not result.has_dwarf and result.types == ()
    assert result.symbols == (Symbol("entry", 0x1000, 4, FUNC),)


def test_reader_errors():
    with pytest.raises(TypeError):
        read_symbol_file("elf")
    for base in (-1, True, 1.5):
        with pytest.raises(ExportError):
            read_symbol_file(write_elf_symtab(SYMBOLS, "x86"), base)
    data = bytearray(write_dwarf(SYMBOLS, TYPES, "x86_64"))
    info_offset = read_elf(bytes(data)).section(".debug_info").offset  # the unit header starts the section
    struct.pack_into("<H", data, info_offset + 4, 9)  # DWARF version 9
    with pytest.raises(ParseError, match="unsupported DWARF version 9"):
        read_symbol_file(bytes(data))
    with pytest.raises(ParseError, match="bad ELF magic"):
        read_symbol_file(b"MZ" + bytes(100))


# -- the full symbol model round trips ------------------------------------------------------------------------

FULL_TYPES = [
    TypeInfo("int", 4, TypeEncoding.SIGNED),
    TypeInfo("char", 1, TypeEncoding.SIGNED_CHAR),
    TypeInfo("char*", 8, TypeEncoding.POINTER, "char"),
    TypeInfo("struct node", 16, TypeEncoding.STRUCT, members=(Member("next", 0, "struct node*"),
                                                             Member("value", 8, "int"))),
    TypeInfo("struct node*", 8, TypeEncoding.POINTER, "struct node"),
]
FULL_SYMBOLS = [
    Symbol("_ZN2ns4mainEv", 0x1000, 0x40, FUNC, "int", params=(Parameter("argc", "int"), Parameter(None, "char*")),
           scope=("ns",), debug_name="main", linkage_name="_ZN2ns4mainEv"),
    Symbol("printf_like", 0x1040, 0x10, FUNC, "int", params=(Parameter("fmt", "char*"),), variadic=True),
    Symbol("die", 0x1050, 0x10, FUNC, params=(), noreturn=True, binding=SymbolBinding.LOCAL),
    Symbol("split", 0x1100, 0x10, FUNC, ranges=((0x1100, 0x1110), (0x1800, 0x1820))),
    Symbol("split.cold.1", 0x1800, 0x20, FUNC, binding=SymbolBinding.LOCAL, symtab_only=True),
    Symbol("die_alias", 0x1050, 0x10, FUNC, symtab_only=True),
    Symbol("weak_hook", 0x1060, 4, FUNC, binding=SymbolBinding.WEAK, params=()),
    Symbol("$x", 0x1000, 0, SymbolKind.LABEL, binding=SymbolBinding.LOCAL),
    Symbol("list_head", 0x4000, 16, OBJECT, "struct node"),
    Symbol("_ZN2ns7counterE", 0x4010, 4, OBJECT, "int", scope=("ns",), debug_name="counter",
           linkage_name="_ZN2ns7counterE"),
    Symbol("hidden", 0x4020, 4, OBJECT, "int", binding=SymbolBinding.LOCAL),
]


def test_full_symbol_model_round_trip_with_sections_and_build_id():
    from symbol_exporter.core.layout import Section, SectionKind

    sections = [Section(".text", 0x1000, 0x2000, SectionKind.CODE), Section(".bss", 0x4000, 0x5000, SectionKind.DATA)]
    data = write_dwarf(FULL_SYMBOLS, FULL_TYPES, "aarch64", 0x400000, sections=sections, build_id=b"\xab" * 20)
    result = read_symbol_file(data, 0x400000)
    assert result.symbols == normalize_symbols(FULL_SYMBOLS)
    assert result.types == normalize_types(FULL_TYPES)
    assert result.build_id == b"\xab" * 20
    assert read_symbol_file(write_elf_symtab(FULL_SYMBOLS, "aarch64", 0x400000)).build_id is None


def test_dwarf_entries_match_demangled_symbol_names_by_address():
    symbols = [Symbol("ns::main()", 0x1000, 0x10, FUNC, "int", params=(), scope=("ns",), debug_name="main",
                      linkage_name="_ZN2ns4mainEv"),
               Symbol("ns::counter", 0x2000, 4, OBJECT, "int", scope=("ns",), debug_name="counter",
                      linkage_name="_ZN2ns7counterE"),
               Symbol("first_alias", 0x3000, 4, FUNC, symtab_only=True),
               Symbol("second", 0x3000, 4, FUNC, params=())]
    result = read_symbol_file(write_dwarf(symbols, [TypeInfo("int", 4, TypeEncoding.SIGNED)], "x86_64"))
    assert result.symbols == normalize_symbols(symbols)


def test_unmatched_symbols_and_unrepresentable_dwarf_details():
    # Symbols without a DWARF entry of their own in a file with DWARF are aliases or labels.
    from symbol_exporter.core.dwarf_writer import debug_sections

    debug = debug_sections([Symbol("a", 0x10, 4)], [], "x86")
    both = normalize_symbols([Symbol("a", 0x10, 4), Symbol("b", 0x10, 4)])
    lone = read_symbol_file(build_elf(both, resolve_arch("x86"), 0, debug.extra_sections()))
    assert [(s.name, s.symtab_only) for s in lone.symbols] == [("a", False), ("b", True)]
    # A split function read with a base above one of its chunks cannot keep its ranges, but keeps its type.
    split = [Symbol("split", 0x2000, 0x10, FUNC, "int", ranges=((0x1000, 0x1010), (0x2000, 0x2010)))]
    data = write_dwarf(split, [TypeInfo("int", 4, TypeEncoding.SIGNED)], "x86_64", 0)
    (symbol,) = [s for s in read_symbol_file(data, 0x1800).symbols if s.name == "split"]
    assert symbol.ranges == () and symbol.type_name == "int"
    variable = [Symbol("v", 0x10, 4, OBJECT, "int", scope=("x" * 16384,))]
    from symbol_exporter.core import symbol_reader

    entry = symbol_reader.DwarfVariable("v", 0x10, "int", None, ("",))
    assert symbol_reader._merge_variable(Symbol("v", 0x10, 4, OBJECT), entry).type_name == "int"
    assert read_symbol_file(write_dwarf(variable, [TypeInfo("int", 4, TypeEncoding.SIGNED)], "x86")).symbols[0].scope


# -- many symbols and DWARF entries at one address ----------------------------------------------------------

INT = TypeInfo("int", 4, TypeEncoding.SIGNED)


def test_many_entries_at_one_address_are_matched_in_linear_time():
    """Matching used to rescan every candidate at the address for every symbol (quadratic)."""
    symbols = [Symbol(f"v{index}", 0x4000, 4, OBJECT, "int") for index in range(20_000)]
    data = write_dwarf(symbols, [INT], "x86_64")
    started = time.monotonic()
    result = read_symbol_file(data)
    elapsed = time.monotonic() - started
    if os.environ.get("SYMBOL_EXPORTER_PERF"):
        assert elapsed < 30  # an algorithmic bound, not a benchmark
    assert len(result.symbols) == 20_000 and all(symbol.type_name == "int" for symbol in result.symbols)
    assert result.symbols == normalize_symbols(symbols)


def _old_symbols(data: bytes, base: int = 0):
    """The symbols as the reader matched them before the candidate index (rescanning all candidates)."""
    from symbol_exporter.core import symbol_reader as sr

    image = sr._read_elf(data)
    symbols = sr.symbols_from_elf(image, base, labels=True)
    units = sr._parse_debug_info(sr._section_data(image, ".debug_info"), sr._section_data(image, ".debug_abbrev"),
                                 image.little_endian, sr._section_data(image, ".debug_str"))
    summary = sr._summarize(units, sr._section_data(image, ".debug_ranges") or b"")
    tables = {True: {}, False: {}}
    for function in summary.functions:
        tables[True].setdefault(function.low_pc, []).append(function)
    for variable in summary.variables:
        tables[False].setdefault(variable.address, []).append(variable)

    def pick(candidates, symbol, used):
        free = [entry for entry in candidates if id(entry) not in used]
        for key in ("linkage_name", "qualified_name", "name"):
            for entry in free:
                if getattr(entry, key) == symbol.name:
                    return entry
        return None

    def merge(symbol, entry):
        return (sr._merge_function(symbol, entry, base) if symbol.kind is FUNC else sr._merge_variable(symbol, entry))

    merged, used, unmatched = list(symbols), set(), []
    for position, symbol in enumerate(symbols):
        if symbol.kind is SymbolKind.LABEL:
            continue
        entry = pick(tables[symbol.kind is FUNC].get(base + symbol.addr, []), symbol, used)
        if entry is None:
            unmatched.append(position)
            continue
        used.add(id(entry))
        merged[position] = merge(symbol, entry)
    for position in unmatched:
        symbol = symbols[position]
        free = [entry for entry in tables[symbol.kind is FUNC].get(base + symbol.addr, []) if id(entry) not in used]
        if len(free) == 1:
            used.add(id(free[0]))
            merged[position] = merge(symbol, free[0])
        elif symbol.kind is FUNC:
            merged[position] = dataclasses.replace(symbol, symtab_only=True)
    return normalize_symbols(merged)


@pytest.mark.parametrize(
    "dwarf_names, elf_names, kind",
    [
        (["v0", "v1", "v2", "v3", "v4"], ["v0", "w1", "v2", "w3", "w4"], OBJECT),  # three left over: none matched
        (["v0", "v1", "v2", "v3", "v4"], ["v0", "v1", "v2", "v3", "z"], OBJECT),  # one left over: matched by address
        (["f0", "f1", "f2", "f3", "f4"], ["f0", "f1", "g", "f3", "f4"], FUNC),
        (["f0", "f1", "f2", "f3", "f4"], ["f4", "a", "b", "f0", "c"], FUNC),  # aliases become symtab_only
        (["f0", "f1"], ["f0", "f1", "f0x", "f1x", "f2x"], FUNC),
    ],
)
def test_matching_by_address_is_unchanged_with_mismatched_names(dwarf_names, elf_names, kind):
    from symbol_exporter.core.dwarf_writer import debug_sections

    dwarf_symbols = [Symbol(name, 0x10, 4, kind, "int") for name in dwarf_names]
    dwarf_symbols.append(Symbol("_ZN2ns5otherE", 0x10, 4, kind, "int", scope=("ns",), debug_name="other",
                                linkage_name="_ZN2ns5otherE"))
    elf_symbols = [Symbol(name, 0x10, 4, kind) for name in elf_names] + [Symbol("ns::other", 0x10, 4, kind)]
    debug = debug_sections(dwarf_symbols, [INT], "x86")
    data = build_elf(normalize_symbols(elf_symbols), resolve_arch("x86"), 0, debug.extra_sections())
    result = read_symbol_file(data)
    assert result.symbols == _old_symbols(data)
    by_name = {symbol.name: symbol for symbol in result.symbols}
    assert by_name["ns::other"].scope == ("ns",) and by_name["ns::other"].type_name == "int"


# -- drop counts and the qualified-name budget ------------------------------------------------------------


def test_dropped_symbols_and_details_are_counted():
    from symbol_exporter.core.elf_reader import read_elf, symbols_from_elf

    symbols = [Symbol("low", 0x100, 4, FUNC, "int"), Symbol("main", 0x2000, 0x10, FUNC, "int"),
               Symbol("split", 0x3000, 0x10, FUNC, "int", ranges=((0x1000, 0x1010), (0x3000, 0x3010)))]
    data = write_dwarf(symbols, [TypeInfo("int", 4, TypeEncoding.SIGNED)], "x86_64", 0)
    result = read_symbol_file(data, 0x1800)
    # "low" lies below the base; "split" keeps its type but not the chunk below the base.
    assert [s.name for s in result.symbols if s.kind is FUNC] == ["main", "split"]
    assert result.skipped_symbols == 1 and result.incomplete_symbols == 1 and not result.dwarf_compressed
    image = read_elf(data)
    kept, skipped = symbols_from_elf(image, 0x1800, with_skipped=True)
    assert kept == symbols_from_elf(image, 0x1800) and skipped == 1
    assert symbols_from_elf(image, with_skipped=True)[1] == 0


def test_compressed_dwarf_is_flagged():
    import zlib

    debug = write_dwarf(SYMBOLS, TYPES, "x86_64", 0x400000)
    plain = read_symbol_file(debug, 0x400000)
    assert plain.has_dwarf and not plain.dwarf_compressed
    from symbol_exporter.core.dwarf_writer import debug_sections

    sections = []
    for section in debug_sections(SYMBOLS, TYPES, "x86_64", 0x400000).extra_sections():
        if section.name == ".debug_info":  # Elf64_Chdr (ELFCOMPRESS_ZLIB) + zlib stream, flagged SHF_COMPRESSED
            section = ExtraSection(section.name, struct.pack("<IIQQ", 1, 0, len(section.data), 1)
                                   + zlib.compress(section.data), flags=0x800, addralign=8)
        sections.append(section)
    result = read_symbol_file(build_elf(normalize_symbols(SYMBOLS), resolve_arch("x86_64"), 0x400000,
                                        tuple(sections)), 0x400000)
    assert result.dwarf_compressed and not result.has_dwarf and len(result.symbols) == len(SYMBOLS)


def test_qualified_names_built_for_matching_are_budgeted(monkeypatch):
    from symbol_exporter.core import symbol_reader

    symbols = [Symbol(f"v{index}", 0x4000, 4, OBJECT, "int", scope=("s" * 1000,)) for index in range(50)]
    data = write_dwarf(symbols, [TypeInfo("int", 4, TypeEncoding.SIGNED)], "x86_64")
    assert len(read_symbol_file(data).symbols) == 50
    monkeypatch.setattr(symbol_reader, "QUALIFIED_NAME_SLACK", 0)
    monkeypatch.setattr(symbol_reader, "QUALIFIED_NAME_FACTOR", 1)
    with pytest.raises(ParseError, match="qualified names exceed the safety budget"):
        read_symbol_file(data)
