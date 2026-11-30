"""MSVC-style linker map writer and parser."""

from __future__ import annotations

import pytest

from symbol_exporter.core import map_writer
from symbol_exporter.core.errors import ExportError, ParseError
from symbol_exporter.core.map_writer import (
    LinkerMap,
    MapPublic,
    MapSection,
    map_name,
    parse_linker_map,
    symbols_from_map,
    write_linker_map,
)
from symbol_exporter.core.layout import Section, SectionKind
from symbol_exporter.core.models import Symbol, SymbolBinding, SymbolKind, normalize_symbols

FUNC = SymbolKind.FUNC
OBJECT = SymbolKind.OBJECT

SYMBOLS = [
    Symbol("main", 0x1000, 0x40),
    Symbol("helper", 0x1040, 0),
    Symbol("counter", 0x3000, 4, OBJECT),
]


def public(location: str, name: str, address: str, flag: str, obj: str = "exported.obj") -> str:
    return " " + location + " " * 7 + name.ljust(26) + " " + address + " " + flag + "   " + obj


EXPECTED_MAP = "\n".join([
    " target",
    "",
    " Timestamp is 00000000 (Thu Jan  1 00:00:00 1970)",
    "",
    " Preferred load address is 0000000140000000",
    "",
    " Start         Length     Name                   Class",
    " 0001:00000000 00000041H .text" + " " * 19 + "CODE",
    " 0002:00000000 00000004H .data" + " " * 19 + "DATA",
    "",
    "  Address         Publics by Value              Rva+Base               Lib:Object",
    "",
    public("0001:00000000", "main", "0000000140001000", "f"),
    public("0001:00000040", "helper", "0000000140001040", "f"),
    public("0002:00000000", "counter", "0000000140003000", " "),
    "",
]) + "\n"

MSVC_SAMPLE = """\
 test

 Timestamp is 5e8b6b2a (Mon Apr  6 17:46:18 2020)

 Preferred load address is 0000000140000000

 Start         Length     Name                   Class
 0001:00000000 00000b3eH .text$mn                CODE
 0002:00000000 00000148H .idata$5                DATA
 0003:00000000 00000020H .data                   DATA

  Address         Publics by Value              Rva+Base               Lib:Object

 0000:00000000       __guard_flags              0000000000000000     <absolute>
 0001:00000000       main                       0000000140001000 f   test.obj
 0001:00000030       ?foo@@YAHH@Z               0000000140001030 f   test.obj
 0001:000000a0       __security_init_cookie     00000001400010a0 f   LIBCMT:gs_support.obj
 0002:00000000       __imp_ExitProcess          0000000140002000     kernel32:KERNEL32.dll
 0003:00000010       g_counter                  0000000140003010     test.obj

 entry point at        0001:000000b8

 Static symbols

 0001:00000100       static_helper              0000000140001100 f   test.obj
"""

IDA_SAMPLE = """\

 Start         Length     Name                   Class
 0001:00000000 000012A0H .text                   CODE
 0002:00000000 00000400H .data                   DATA


  Address         Publics by Value

 0001:00000000       _main
 0001:00000040       _helper
 0002:00000010       _gvar

Program entry point at 0001:00000000
"""


def test_writer_known_answer():
    assert write_linker_map(SYMBOLS, 0x140000000, module_name="target") == EXPECTED_MAP


def test_writer_32_bit_columns_and_defaults():
    text = write_linker_map(SYMBOLS, 0x400000, bits=32)
    assert text.splitlines()[0] == " symbols"
    assert " Preferred load address is 00400000" in text
    assert public("0001:00000000", "main", "00401000", "f") in text
    with pytest.raises(ExportError, match="does not fit 32 bits"):
        write_linker_map([Symbol("far", 0x1_0000_0000)], 0, bits=32)
    with pytest.raises(ExportError, match="does not fit 32 bits"):
        write_linker_map(SYMBOLS, 1 << 32, bits=32)


def test_writer_sanitises_names_that_would_break_columns():
    symbols = [Symbol("operator new(unsigned long)", 0x10), Symbol("tab\there", 0x20), Symbol("bell\x07", 0x30)]
    text = write_linker_map(symbols, 0, module_name="my module", object_name="a b.obj")
    assert "operator_new(unsigned_long)" in text and "tab_here" in text and "bell_" in text
    assert text.splitlines()[0] == " my_module" and "a_b.obj" in text
    assert map_name("a b c") == "a_b_c"


@pytest.mark.parametrize(
    "kwargs, message",
    [({"bits": 16}, "bits"), ({"bits": True}, "bits"), ({"base": -1}, "base address"), ({"base": 1.0}, "base address"),
     ({"module_name": ""}, "module name"), ({"object_name": "x\x00"}, "object name")],
)
def test_writer_argument_validation(kwargs, message):
    with pytest.raises(ExportError, match=message):
        write_linker_map(SYMBOLS, **kwargs)


def test_empty_map_is_still_parseable():
    text = write_linker_map([], 0x1000)
    parsed = parse_linker_map(text)
    assert parsed.sections == () and parsed.publics == () and parsed.preferred_base == 0x1000


def test_parse_msvc_sample():
    parsed = parse_linker_map(MSVC_SAMPLE)
    assert parsed.module_name == "test"
    assert parsed.preferred_base == 0x140000000
    assert parsed.entry_point == (1, 0xB8)
    assert parsed.sections == (MapSection(1, 0, 0xB3E, ".text$mn", "CODE"), MapSection(2, 0, 0x148, ".idata$5", "DATA"),
                               MapSection(3, 0, 0x20, ".data", "DATA"))
    assert parsed.publics[0] == MapPublic(0, 0, "__guard_flags", 0, False, "<absolute>", False)
    assert parsed.publics[3] == MapPublic(1, 0xA0, "__security_init_cookie", 0x1400010A0, True,
                                          "LIBCMT:gs_support.obj", False)
    assert parsed.publics[-1] == MapPublic(1, 0x100, "static_helper", 0x140001100, True, "test.obj", True)
    symbols = symbols_from_map(parsed)
    assert [(s.name, s.addr, s.kind) for s in symbols] == [
        ("main", 0x1000, FUNC), ("?foo@@YAHH@Z", 0x1030, FUNC), ("__security_init_cookie", 0x10A0, FUNC),
        ("static_helper", 0x1100, FUNC), ("__imp_ExitProcess", 0x2000, OBJECT), ("g_counter", 0x3010, OBJECT)]
    assert all(s.size == 0 for s in symbols)


def test_parse_ida_style_map_without_addresses():
    parsed = parse_linker_map(IDA_SAMPLE)
    assert parsed.module_name is None and parsed.preferred_base is None
    assert parsed.entry_point == (1, 0)
    assert [(p.section, p.offset, p.name, p.address) for p in parsed.publics] == [
        (1, 0, "_main", None), (1, 0x40, "_helper", None), (2, 0x10, "_gvar", None)]
    assert parsed.sections[0] == MapSection(1, 0, 0x12A0, ".text", "CODE")
    assert symbols_from_map(parsed) == ()


def test_round_trip_known_symbols():
    for bits in (32, 64):
        text = write_linker_map(SYMBOLS, 0x400000, bits=bits)
        assert symbols_from_map(parse_linker_map(text)) == normalize_symbols(
            Symbol(s.name, s.addr, 0, s.kind) for s in SYMBOLS)
        assert symbols_from_map(parse_linker_map(text.encode("utf-8"))) == symbols_from_map(parse_linker_map(text))


def test_round_trip_sanitised_and_unicode_names():
    symbols = [Symbol("café", 0x10), Symbol("a b", 0x20, 0, OBJECT), Symbol("a_b", 0x20, 0, OBJECT),
               Symbol("publics value", 0x30), Symbol("f", 0x40), Symbol("i", 0x50, 0, OBJECT)]
    result = symbols_from_map(parse_linker_map(write_linker_map(symbols, 0x10000)))
    assert [(s.name, s.addr, s.kind) for s in result] == [
        ("café", 0x10, FUNC), ("a_b", 0x20, OBJECT), ("publics_value", 0x30, FUNC), ("f", 0x40, FUNC),
        ("i", 0x50, OBJECT)]


def test_symbols_from_map_base_handling():
    parsed = parse_linker_map(MSVC_SAMPLE)
    absolute = symbols_from_map(parsed, 0)
    assert absolute[0] == Symbol("main", 0x140001000, 0, FUNC)
    high = symbols_from_map(parsed, 0x140002000)
    assert [s.name for s in high] == ["__imp_ExitProcess", "g_counter"]
    for base in (-1, True):
        with pytest.raises(ExportError):
            symbols_from_map(parsed, base)
    with pytest.raises(TypeError):
        symbols_from_map(MSVC_SAMPLE)
    long_name = LinkerMap(None, 0, (), (MapPublic(1, 0, "x" * 20000, 0x10, True, "", False),), None)
    assert symbols_from_map(long_name) == ()


def test_parser_tolerates_noise_and_odd_lines():
    text = "\r\n".join([
        " mod", " Preferred load address is nothex", " Preferred load address is 1000",
        " 0001:00000000 deadbeefH",  # a location line before any table: ignored
        " Start Length Name Class", " 0001:00000000 00000010H .text CODE", " garbage line",
        " 0001:00000000 xyz .text CODE", " 0002:00000000 00000010H .data DATA extra", "  Address  Publics by Value",
        " 0001:00000010 sym 00001010 f i lib:obj with space.obj", " 0001:00000020 bad zzzz",
        " 0001:0000003",  # truncated location
        " 0001:00000040",  # location without a name
        " entry point at nowhere",
    ])
    parsed = parse_linker_map(text)
    assert parsed.module_name == "mod" and parsed.preferred_base == 0x1000 and parsed.entry_point is None
    assert parsed.sections == (MapSection(1, 0, 0x10, ".text", "CODE"),)
    assert parsed.publics == (MapPublic(1, 0x10, "sym", 0x1010, True, "lib:obj with space.obj", False),)


def test_parser_limits_and_input_types(monkeypatch):
    with pytest.raises(ParseError, match="NUL"):
        parse_linker_map("a\x00b")
    with pytest.raises(ParseError, match="longer than"):
        parse_linker_map("x" * (map_writer.MAX_MAP_LINE + 1))
    with pytest.raises(TypeError):
        parse_linker_map(12)
    latin = parse_linker_map(" caf\xe9\n".encode("latin-1"))
    assert latin.module_name == "café"
    monkeypatch.setattr(map_writer, "MAX_MAP_LINES", 2)
    with pytest.raises(ParseError, match="more than 2 lines"):
        parse_linker_map("a\nb\nc")
    monkeypatch.setattr(map_writer, "MAX_MAP_LINES", 100)
    monkeypatch.setattr(map_writer, "MAX_MAP_PUBLICS", 2)
    with pytest.raises(ParseError, match="more than 2 symbols"):
        parse_linker_map(write_linker_map(SYMBOLS))
    monkeypatch.setattr(map_writer, "MAX_MAP_CHARS", 10)
    with pytest.raises(ParseError, match="longer than 10"):
        parse_linker_map("x" * 11)
    with pytest.raises(ParseError, match="larger than 10"):
        parse_linker_map(b"x" * 11)


def test_parser_section_cap():
    lines = [" Start Length Name Class"] + [f" {index % 0xFFFF + 1:04x}:00000000 00000001H .s{index} CODE"
                                            for index in range(0x10000)]
    with pytest.raises(ParseError, match="more than 65535 sections"):
        parse_linker_map("\n".join(lines))


# -- real sections, section 0, statics and the entry point ------------------------------------------------

PE_SECTIONS = [Section(".text", 0x1000, 0x2000, SectionKind.CODE), Section(".rdata", 0x2000, 0x2800, SectionKind.RODATA),
               Section(".data", 0x3000, 0x3200, SectionKind.DATA)]
PE_SYMBOLS = [Symbol("__dos_header", 0, 0x40, OBJECT), Symbol("main", 0x1010, 0x40),
              Symbol("helper", 0x1100, 0x10, binding=SymbolBinding.LOCAL), Symbol("message", 0x2008, 12, OBJECT),
              Symbol("counter", 0x3010, 4, OBJECT), Symbol("$x", 0x1010, 0, SymbolKind.LABEL),
              Symbol("loop", 0x1104, 0, SymbolKind.LABEL)]

EXPECTED_PE_MAP = "\n".join([
    " app",
    "",
    " Timestamp is 00000000 (Thu Jan  1 00:00:00 1970)",
    "",
    " Preferred load address is 0000000140000000",
    "",
    " Start         Length     Name                   Class",
    " 0001:00000000 00001000H .text" + " " * 19 + "CODE",
    " 0002:00000000 00000800H .rdata" + " " * 18 + "DATA",
    " 0003:00000000 00000200H .data" + " " * 19 + "DATA",
    "",
    "  Address         Publics by Value              Rva+Base               Lib:Object",
    "",
    public("0000:140000000", "__dos_header", "0000000140000000", " "),
    public("0001:00000010", "main", "0000000140001010", "f"),
    public("0002:00000008", "message", "0000000140002008", " "),
    public("0003:00000010", "counter", "0000000140003010", " "),
    "",
    " entry point at        0001:00000010",
    "",
    " Static symbols",
    "",
    public("0001:00000100", "helper", "0000000140001100", "f"),
    "",
]) + "\n"


def test_writer_numbers_the_binary_sections():
    text = write_linker_map(PE_SYMBOLS, 0x140000000, module_name="app", sections=PE_SECTIONS, entry=0x1010)
    assert text == EXPECTED_PE_MAP
    parsed = parse_linker_map(text)
    assert parsed.entry_point == (1, 0x10)
    assert [(p.section, p.offset, p.name, p.static) for p in parsed.publics] == [
        (0, 0x140000000, "__dos_header", False), (1, 0x10, "main", False), (2, 8, "message", False),
        (3, 0x10, "counter", False), (1, 0x100, "helper", True)]
    symbols = symbols_from_map(parsed)
    assert [(s.name, s.addr, s.binding) for s in symbols] == [
        ("__dos_header", 0, SymbolBinding.GLOBAL), ("main", 0x1010, SymbolBinding.GLOBAL),
        ("helper", 0x1100, SymbolBinding.LOCAL), ("message", 0x2008, SymbolBinding.GLOBAL),
        ("counter", 0x3010, SymbolBinding.GLOBAL)]


def test_writer_entry_outside_sections_and_preferred_base():
    text = write_linker_map(PE_SYMBOLS[:2], 0x8000000, bits=32, sections=PE_SECTIONS[:1], entry=0x9000,
                            preferred_base=0x8001000)
    assert " Preferred load address is 08001000" in text
    assert " entry point at        0000:08009000" in text
    assert public("0000:08000000", "__dos_header", "08000000", " ") in text
    synthetic = [Section(".text", 0x1000, 0x2000, SectionKind.CODE, True)]
    numbered = write_linker_map([Symbol("f", 0x1000, 4)], 0, sections=synthetic)
    assert " 0001:00000000 00001000H .text" in numbered  # synthetic sections are numbered when no real ones exist


@pytest.mark.parametrize(
    "kwargs, message",
    [({"entry": -1}, "entry must be"), ({"entry": True}, "entry must be"), ({"entry": 1 << 40}, "entry point"),
     ({"preferred_base": 1 << 33}, "preferred base"), ({"preferred_base": "x"}, "preferred base"),
     ({"sections": [Section(".big", 0, 1 << 33, SectionKind.DATA)]}, "section .big does not fit")],
)
def test_writer_rejects_bad_sections_and_entries(kwargs, message):
    with pytest.raises(ExportError, match=message):
        write_linker_map(SYMBOLS, 0, bits=32, **kwargs)
