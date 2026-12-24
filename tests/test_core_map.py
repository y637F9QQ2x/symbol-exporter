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

# Both samples below were written by hand for this suite in the layouts that link.exe /MAP and IDA's
# map export produce (made-up module, symbols and numbers); no real map file is reproduced.
MSVC_SAMPLE = """\
 demo

 Timestamp is 12345678 (Wed Sep  5 22:51:36 1979)

 Preferred load address is 0000000140000000

 Start         Length     Name                   Class
 0001:00000000 00000c20H .text$mn                CODE
 0002:00000000 00000090H .idata$5                DATA
 0003:00000000 00000040H .data                   DATA

  Address         Publics by Value              Rva+Base               Lib:Object

 0000:00000000       __abs_marker               0000000000000000     <absolute>
 0001:00000000       main                       0000000140001000 f   demo.obj
 0001:00000030       ?scale@@YAHH@Z             0000000140001030 f   demo.obj
 0001:000000a0       rt_startup_hook            00000001400010a0 f   rtlib:startup.obj
 0002:00000000       __imp_DemoImport           0000000140002000     demodll:DEMO.dll
 0003:00000010       g_counter                  0000000140003010     demo.obj

 entry point at        0001:000000b8

 Static symbols

 0001:00000100       static_helper              0000000140001100 f   demo.obj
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
    assert map_name("a\u2028b\u00a0c") == "a_b_c"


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
    assert parsed.module_name == "demo"
    assert parsed.preferred_base == 0x140000000
    assert parsed.entry_point == (1, 0xB8)
    assert parsed.sections == (MapSection(1, 0, 0xC20, ".text$mn", "CODE"), MapSection(2, 0, 0x90, ".idata$5", "DATA"),
                               MapSection(3, 0, 0x40, ".data", "DATA"))
    assert parsed.publics[0] == MapPublic(0, 0, "__abs_marker", 0, False, "<absolute>", False)
    assert parsed.publics[3] == MapPublic(1, 0xA0, "rt_startup_hook", 0x1400010A0, True, "rtlib:startup.obj", False)
    assert parsed.publics[-1] == MapPublic(1, 0x100, "static_helper", 0x140001100, True, "demo.obj", True)
    symbols = symbols_from_map(parsed)
    assert [(s.name, s.addr, s.kind) for s in symbols] == [
        ("main", 0x1000, FUNC), ("?scale@@YAHH@Z", 0x1030, FUNC), ("rt_startup_hook", 0x10A0, FUNC),
        ("static_helper", 0x1100, FUNC), ("__imp_DemoImport", 0x2000, OBJECT), ("g_counter", 0x3010, OBJECT)]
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
    assert [s.name for s in high] == ["__imp_DemoImport", "g_counter"]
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


def test_line_cap_is_checked_before_the_line_list_is_built(monkeypatch):
    import tracemalloc

    monkeypatch.setattr(map_writer, "MAX_MAP_LINES", 10)
    text = "\n" * 2_000_000
    tracemalloc.start()
    try:
        with pytest.raises(ParseError, match="more than 10 lines"):
            parse_linker_map(text)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 4 << 20  # split() first would hold a 2M-entry list (16 MiB) before rejecting


def test_symbols_from_map_counts_what_it_skips():
    parsed = parse_linker_map(MSVC_SAMPLE)
    symbols, skipped = symbols_from_map(parsed, 0x140002000, with_skipped=True)
    assert symbols == symbols_from_map(parsed, 0x140002000) and skipped == 4  # the four publics below the base
    assert symbols_from_map(parsed, with_skipped=True) == (symbols_from_map(parsed), 0)  # <absolute> is no address
    long_name = LinkerMap(None, 0, (), (MapPublic(1, 0, "x" * 20000, 0x10, True, "", False),), None)
    assert symbols_from_map(long_name, with_skipped=True) == ((), 1)


def test_decorated_names_list_msvc_linkage_names_only_when_asked():
    """``link.exe /MAP`` lists decorated MSVC names; the default keeps the exported (demangled) names."""
    symbols = [
        Symbol("public: void __cdecl Foo::bar(int)", 0x1000, 0x10, linkage_name="?bar@Foo@@QEAAXH@Z"),
        Symbol("_ZN3foo3barEv", 0x1010, 0x10, linkage_name="_ZN3foo3barEv"),
        Symbol("foo::baz()", 0x1020, 0x10, linkage_name="_ZN3foo3bazEv"),
        Symbol("plain", 0x1030, 0x10),
        Symbol("Foo::count", 0x3000, 4, OBJECT, linkage_name="?count@Foo@@2HA"),
    ]
    default = write_linker_map(symbols, 0x140000000)
    assert default == write_linker_map(symbols, 0x140000000, decorated_names=False)
    assert "public:_void___cdecl_Foo::bar(int)" in default and "?bar@Foo@@" not in default
    decorated = write_linker_map(symbols, 0x140000000, decorated_names=True)
    names = [public.name for public in parse_linker_map(decorated).publics]
    assert names == ["?bar@Foo@@QEAAXH@Z", "_ZN3foo3barEv", "foo::baz()", "plain", "?count@Foo@@2HA"]
    assert decorated.count("\n") == default.count("\n")  # only the listed names change
    parsed = {public.name: public for public in parse_linker_map(decorated).publics}
    assert parsed["?bar@Foo@@QEAAXH@Z"].address == 0x140001000 and parsed["?bar@Foo@@QEAAXH@Z"].is_function
    assert parsed["?count@Foo@@2HA"].address == 0x140003000 and not parsed["?count@Foo@@2HA"].is_function


def test_decorated_names_keep_the_imp_prefix_of_import_slots():
    """An ``__imp_`` slot carrying its import's (unprefixed or prefixed) linkage name is listed with the prefix."""
    symbols = [
        Symbol("__imp_public: void __cdecl Foo::bar(int)", 0x2000, 8, OBJECT, linkage_name="?bar@Foo@@QEAAXH@Z"),
        Symbol("__imp_Foo::baz", 0x2008, 8, OBJECT, linkage_name="__imp_?baz@Foo@@QEAAXXZ"),
        Symbol("__imp_qux", 0x2010, 8, OBJECT, linkage_name="_ZN3qux3quxEv"),
        Symbol("other", 0x2018, 8, OBJECT, linkage_name="__imp_?x@@3HA"),
    ]
    names = [public.name for public in parse_linker_map(write_linker_map(symbols, 0x140000000,
                                                                         decorated_names=True)).publics]
    assert names == ["__imp_?bar@Foo@@QEAAXH@Z", "__imp_?baz@Foo@@QEAAXXZ", "__imp_qux", "other"]
    default = [public.name for public in parse_linker_map(write_linker_map(symbols, 0x140000000)).publics]
    assert default == ["__imp_public:_void___cdecl_Foo::bar(int)", "__imp_Foo::baz", "__imp_qux", "other"]
