"""DWARF summary of hand-assembled units: range lists, scopes, declarations and the type graph edge cases."""

from __future__ import annotations

import struct

import pytest

from symbol_exporter.core import dwarf_reader
from symbol_exporter.core.byte_reader import encode_sleb128, encode_uleb128
from symbol_exporter.core.dwarf_reader import parse_debug_info, summarize_units
from symbol_exporter.core.dwarf_writer import write_dwarf
from symbol_exporter.core.errors import ParseError
from symbol_exporter.core.models import (
    Enumerator,
    Member,
    Symbol,
    SymbolKind,
    TypeEncoding,
    TypeInfo,
    normalize_symbols,
    normalize_types,
)
from symbol_exporter.core.symbol_reader import read_symbol_file

# DWARF constants as literals
CU, BASE, POINTER, TYPEDEF, SUBPROGRAM, VARIABLE, NAMESPACE, STRUCT, CLASS, MEMBER = (
    0x11, 0x24, 0x0F, 0x16, 0x2E, 0x34, 0x39, 0x13, 0x02, 0x0D)
ARRAY, SUBRANGE, SUBROUTINE, PARAMETER, UNSPECIFIED, ENUM, ENUMERATOR, CONST, INHERITANCE = (
    0x01, 0x21, 0x15, 0x05, 0x18, 0x04, 0x28, 0x26, 0x1C)
NAME, LOW_PC, HIGH_PC, TYPE, BYTE_SIZE, ENCODING, RANGES, ENTRY_PC, DECLARATION = (
    0x03, 0x11, 0x12, 0x49, 0x0B, 0x3E, 0x55, 0x52, 0x3C)
LOCATION, LINKAGE, EXTERNAL, UPPER_BOUND, COUNT, CONST_VALUE, MEMBER_LOCATION, BIT_SIZE = (
    0x02, 0x6E, 0x3F, 0x2F, 0x37, 0x1C, 0x38, 0x0D)
DATA_BIT_OFFSET, PROTOTYPED = 0x6B, 0x27
ADDR, DATA1, DATA4, STRING, SDATA, UDATA, REF4, SEC_OFFSET, EXPRLOC, FLAG_PRESENT, RNGLISTX = (
    0x01, 0x0B, 0x06, 0x08, 0x0D, 0x0F, 0x13, 0x17, 0x18, 0x19, 0x23)
HEADER = 11


class Unit:
    """Assembles one DWARF 4 unit (x86_64) from DIE descriptions, tracking each DIE's offset."""

    def __init__(self) -> None:
        self.abbrev = bytearray()
        self.codes: dict[tuple, int] = {}
        self.body = bytearray()
        self.patches: list[tuple[int, str]] = []
        self.labels: dict[str, int] = {}

    def die(self, tag: int, attrs=(), children: bool = False, label: str | None = None) -> None:
        specs = tuple((name, form) for name, form, _ in attrs)
        key = (tag, children, specs)
        if key not in self.codes:
            code = len(self.codes) + 1
            self.codes[key] = code
            self.abbrev += encode_uleb128(code) + encode_uleb128(tag) + bytes([1 if children else 0])
            for name, form in specs:
                self.abbrev += encode_uleb128(name) + encode_uleb128(form)
            self.abbrev += b"\x00\x00"
        if label is not None:
            self.labels[label] = HEADER + len(self.body)
        self.body += encode_uleb128(self.codes[key])
        for _, form, value in attrs:
            if form == REF4 and isinstance(value, str):
                self.patches.append((len(self.body), value))
                self.body += bytes(4)
            elif form == REF4:
                self.body += struct.pack("<I", value)
            elif form == STRING:
                self.body += value.encode() + b"\x00"
            elif form in (ADDR,):
                self.body += struct.pack("<Q", value)
            elif form in (DATA4, SEC_OFFSET):
                self.body += struct.pack("<I", value)
            elif form == DATA1:
                self.body += bytes([value])
            elif form == UDATA:
                self.body += encode_uleb128(value)
            elif form == SDATA:
                self.body += encode_sleb128(value)
            elif form == EXPRLOC:
                self.body += encode_uleb128(len(value)) + value
            elif form == RNGLISTX:
                self.body += encode_uleb128(value)

    def end(self) -> None:
        self.body.append(0)

    def units(self, address_size: int = 8):
        for position, label in self.patches:
            self.body[position:position + 4] = struct.pack("<I", self.labels[label])
        info = struct.pack("<IHIB", 7 + len(self.body), 4, 0, address_size) + bytes(self.body)
        return parse_debug_info(info, bytes(self.abbrev) + b"\x00")


def base(unit: Unit, label: str, name: str, size: int = 4, encoding: int = 5) -> None:
    unit.die(BASE, [(NAME, STRING, name), (ENCODING, DATA1, encoding), (BYTE_SIZE, DATA1, size)], label=label)


def test_range_lists_entry_pc_and_cu_base():
    ranges = (struct.pack("<QQ", 0x10, 0x20) + struct.pack("<QQ", 0xFFFFFFFFFFFFFFFF, 0x500000)
              + struct.pack("<QQ", 0x0, 0x8) + struct.pack("<QQ", 0x30, 0x30) + bytes(16))
    unit = Unit()
    unit.die(CU, [(LOW_PC, ADDR, 0x400000)], children=True)
    unit.die(SUBPROGRAM, [(NAME, STRING, "split"), (RANGES, SEC_OFFSET, 0), (ENTRY_PC, ADDR, 0x400010)])
    unit.die(SUBPROGRAM, [(NAME, STRING, "first_range"), (RANGES, SEC_OFFSET, 0)])
    unit.die(SUBPROGRAM, [(NAME, STRING, "v5_list"), (RANGES, RNGLISTX, 0)])  # DWARF 5 index: not followed
    unit.end()
    functions = {f.name: f for f in summarize_units(unit.units(), ranges=ranges).functions}
    assert functions["split"].ranges == ((0x400010, 0x400020), (0x500000, 0x500008))
    assert functions["split"].low_pc == 0x400010 and functions["first_range"].low_pc == 0x400010
    assert "v5_list" not in functions  # no address at all
    with pytest.raises(ParseError, match="truncated"):
        summarize_units(unit.units(), ranges=ranges[:20])  # a list without its terminator
    far = Unit()
    far.die(CU, [], children=True)
    far.die(SUBPROGRAM, [(NAME, STRING, "f"), (RANGES, SEC_OFFSET, 0x100)])
    far.end()
    with pytest.raises(ParseError, match="outside .debug_ranges"):
        summarize_units(far.units(), ranges=ranges)
    with pytest.raises(TypeError):
        summarize_units(unit.units(), ranges=5)


def test_range_list_entry_cap(monkeypatch):
    monkeypatch.setattr(dwarf_reader, "MAX_RANGE_ENTRIES", 2)
    unit = Unit()
    unit.die(CU, [], children=True)
    unit.die(SUBPROGRAM, [(NAME, STRING, "f"), (RANGES, SEC_OFFSET, 0)])
    unit.end()
    with pytest.raises(ParseError, match="more than 2 entries"):
        summarize_units(unit.units(), ranges=struct.pack("<QQ", 1, 2) * 3 + bytes(16))


def _shared_range_list_unit(offsets):
    unit = Unit()
    unit.die(CU, [], children=True)
    for index, offset in enumerate(offsets):
        unit.die(SUBPROGRAM, [(NAME, STRING, f"f{index}"), (RANGES, SEC_OFFSET, offset)])
    unit.end()
    return unit.units(address_size=1)


def test_range_lists_shared_by_many_subprograms_have_one_budget():
    """One long list (1-byte addresses) shared by many subprograms used to be decoded again for each of them."""
    ranges = bytes([1, 2]) * 65_535 + bytes(2)  # 65,535 (1, 2) pairs and the terminator
    with pytest.raises(ParseError, match="range list entries exceed the safety budget") as shared:
        summarize_units(_shared_range_list_unit([0] * 50), ranges=ranges)
    assert not shared.value.internal
    # Offsets into the middle of the list defeat the cache, but not the budget.
    with pytest.raises(ParseError, match="range list entries exceed the safety budget") as inner:
        summarize_units(_shared_range_list_unit(range(0, 200, 2)), ranges=ranges)
    assert not inner.value.internal
    # A few subprograms sharing the list stay within the budget; the list is decoded once and reused.
    functions = summarize_units(_shared_range_list_unit([0, 0]), ranges=ranges).functions
    assert len(functions) == 2 and functions[0].ranges is functions[1].ranges
    assert len(functions[0].ranges) == 65_535 and functions[0].ranges[0] == (1, 2)


def test_split_functions_round_trip_with_the_range_budget():
    split = [Symbol("split", 0x2000, 0x10, SymbolKind.FUNC, ranges=((0x1000, 0x1010), (0x2000, 0x2010),
                                                                     (0x3000, 0x3040))),
             Symbol("other", 0x5000, 0x20, SymbolKind.FUNC, ranges=((0x5000, 0x5020), (0x6000, 0x6008)))]
    result = read_symbol_file(write_dwarf(split, [], "x86_64", 0x400000), 0x400000)
    by_name = {symbol.name: symbol for symbol in result.symbols}
    assert by_name["split"].ranges == split[0].ranges and by_name["other"].ranges == split[1].ranges


def test_function_types_whose_parameter_types_are_written_after_them_round_trip():
    """``int(int*, int**)`` is written before ``int*``: resolving it must not mistake a sibling for a cycle."""
    types = [TypeInfo("int", 4, TypeEncoding.SIGNED),
             TypeInfo("int*", 8, TypeEncoding.POINTER, "int"),
             TypeInfo("int**", 8, TypeEncoding.POINTER, "int*"),
             TypeInfo("int(int*, int**)", 0, TypeEncoding.FUNCTION, "int", params=("int*", "int**")),
             TypeInfo("int(int*, int**)*", 8, TypeEncoding.POINTER, "int(int*, int**)")]
    symbols = [Symbol("handler", 0x4000, 8, SymbolKind.OBJECT, "int(int*, int**)*"),
               Symbol("dispatch", 0x1000, 0x10, SymbolKind.FUNC, "int")]
    result = read_symbol_file(write_dwarf(symbols, types, "x86_64", 0x400000), 0x400000)
    assert result.types == normalize_types(types)
    assert result.symbols == normalize_symbols(symbols)
    assert {symbol.name: symbol.type_name for symbol in result.symbols}["handler"] == "int(int*, int**)*"


def test_scopes_declarations_linkage_and_flags():
    unit = Unit()
    unit.die(CU, [], children=True)
    base(unit, "int", "int")
    unit.die(NAMESPACE, [(NAME, STRING, "outer")], children=True)
    unit.die(NAMESPACE, [], children=True)  # anonymous namespace
    unit.die(SUBPROGRAM, [(NAME, STRING, "f"), (LINKAGE, STRING, "_ZN5outer12_GLOBAL__N_11fEv"), (EXTERNAL,
                                                                                                FLAG_PRESENT, True),
                          (LOW_PC, ADDR, 0x1000)])
    unit.end()
    unit.die(CLASS, [(NAME, STRING, "Widget"), (BYTE_SIZE, DATA1, 4)], children=True)
    unit.die(SUBPROGRAM, [(NAME, STRING, "method"), (DECLARATION, FLAG_PRESENT, True)])  # declaration: skipped
    unit.die(VARIABLE, [(NAME, STRING, "count"), (LOCATION, EXPRLOC, b"\x03" + struct.pack("<Q", 0x2000)),
                        (TYPE, REF4, "int")])
    unit.end()
    unit.end()
    unit.die(SUBPROGRAM, [(NAME, STRING, "proto"), (PROTOTYPED, FLAG_PRESENT, True), (LOW_PC, ADDR, 0x1100)])
    unit.die(SUBPROGRAM, [(NAME, STRING, "unproto"), (LOW_PC, ADDR, 0x1200)], children=True)
    unit.die(VARIABLE, [(NAME, STRING, "local")])  # a child that is not a parameter
    unit.end()
    unit.end()
    summary = summarize_units(unit.units())
    functions = {f.name: f for f in summary.functions}
    assert functions["f"].scope == ("outer", "(anonymous namespace)") and functions["f"].external
    assert functions["f"].linkage_name == "_ZN5outer12_GLOBAL__N_11fEv"
    assert functions["f"].qualified_name == "outer::(anonymous namespace)::f"
    assert "method" not in functions
    assert functions["proto"].params == () and functions["unproto"].params is None
    (count,) = summary.variables
    assert (count.scope, count.type_name, count.external) == (("outer", "Widget"), "int", False)


def test_scope_depth_is_capped():
    unit = Unit()
    unit.die(CU, [], children=True)
    for index in range(70):
        unit.die(NAMESPACE, [(NAME, STRING, f"n{index}")], children=True)
    unit.die(SUBPROGRAM, [(NAME, STRING, "deep"), (LOW_PC, ADDR, 0x10)])
    for _ in range(71):
        unit.end()
    (function,) = summarize_units(unit.units()).functions
    assert len(function.scope) == 64 and function.scope[-1] == "n63"


def test_type_graph_edge_cases():
    unit = Unit()
    unit.die(CU, [], children=True)
    base(unit, "int", "int")
    base(unit, "uchar", "unsigned char", 1, 8)
    unit.die(ARRAY, [(TYPE, REF4, "int")], children=True, label="int[5]")
    unit.die(SUBRANGE, [(UPPER_BOUND, DATA1, 4)])
    unit.end()
    unit.die(ARRAY, [(TYPE, REF4, "int")], children=True, label="int[]")
    unit.die(SUBRANGE, [])
    unit.end()
    unit.die(ARRAY, [(TYPE, REF4, "int")], children=True, label="negative")
    unit.die(SUBRANGE, [(COUNT, SDATA, -3)])
    unit.end()
    unit.die(ARRAY, [], children=True, label="elementless")  # no element type: dropped
    unit.die(SUBRANGE, [(COUNT, DATA1, 2)])
    unit.end()
    unit.die(SUBROUTINE, [(TYPE, REF4, "int")], children=True, label="callback")
    unit.die(PARAMETER, [(TYPE, REF4, "int")])
    unit.die(UNSPECIFIED, [])
    unit.end()
    unit.die(SUBROUTINE, [], children=True, label="broken_fn")
    unit.die(PARAMETER, [(TYPE, REF4, 0x7FFF)])  # dangling parameter type: the function type is dropped
    unit.end()
    unit.die(POINTER, [(TYPE, REF4, "broken_fn")], label="broken_ptr")  # points at a dropped type: dropped too
    unit.die(POINTER, [(TYPE, REF4, "cycle_b")], label="cycle_a")  # anonymous cycle: no names
    unit.die(CONST, [(TYPE, REF4, "cycle_a")], label="cycle_b")
    unit.die(TYPEDEF, [(NAME, STRING, "word"), (TYPE, REF4, "int")], label="word")
    unit.die(STRUCT, [(NAME, STRING, "s"), (BYTE_SIZE, DATA1, 16)], children=True, label="s")
    unit.die(MEMBER, [(NAME, STRING, "a"), (TYPE, REF4, "int"), (MEMBER_LOCATION, DATA1, 0)])
    unit.die(MEMBER, [(NAME, STRING, "bits"), (TYPE, REF4, "int"), (DATA_BIT_OFFSET, DATA1, 35),
                      (BIT_SIZE, DATA1, 3)])
    unit.die(MEMBER, [(NAME, STRING, "lost"), (TYPE, REF4, "broken_ptr")])  # type dropped: member dropped
    unit.die(MEMBER, [(NAME, STRING, "unplaced"), (TYPE, REF4, "int")])  # no location: offset 0
    unit.die(INHERITANCE, [(TYPE, REF4, "fwd")])
    unit.die(VARIABLE, [(NAME, STRING, "static_member")])  # not a member: ignored
    unit.end()
    unit.die(STRUCT, [(NAME, STRING, "fwd"), (DECLARATION, FLAG_PRESENT, True)], label="fwd")
    unit.die(STRUCT, [(BYTE_SIZE, DATA1, 4)], label="anonymous")
    unit.die(ENUM, [(NAME, STRING, "e"), (TYPE, REF4, "uchar"), (BYTE_SIZE, DATA1, 1)], children=True)
    unit.die(ENUMERATOR, [(NAME, STRING, "A"), (CONST_VALUE, SDATA, -1)])
    unit.die(ENUMERATOR, [(NAME, STRING, "B"), (CONST_VALUE, UDATA, 300)])
    unit.die(ENUMERATOR, [(NAME, STRING, "C")])  # no value: dropped
    unit.die(MEMBER, [])  # not an enumerator: ignored
    unit.end()
    unit.die(ENUM, [(NAME, STRING, "huge"), (BYTE_SIZE, DATA1, 99)])  # invalid size: dropped
    unit.die(VARIABLE, [(NAME, STRING, "cb"), (LOCATION, EXPRLOC, b"\x03" + struct.pack("<Q", 0x10)),
                        (TYPE, REF4, "callback")])
    unit.end()
    summary = summarize_units(unit.units())
    types = {info.name: info for info in summary.types}
    anonymous = next(name for name in types if name.startswith("struct <anonymous@"))
    assert types[anonymous].anonymous and types[anonymous].size == 4
    assert types["int[5]"] == TypeInfo("int[5]", 0, TypeEncoding.ARRAY, "int", count=5)
    assert types["int[]"].count is None and "int[-3]" not in types and "int[]" in types
    assert types["int(int, ...)"] == TypeInfo("int(int, ...)", 0, TypeEncoding.FUNCTION, "int", params=("int",),
                                              variadic=True)
    assert not any("broken" in name or name.startswith("void") for name in types)
    assert types["word"] == TypeInfo("word", 0, TypeEncoding.TYPEDEF, "int")
    assert types["struct s"].members == (Member("a", 0, "int"), Member("bits", 4, "int", 35, 3),
                                         Member("unplaced", 0, "int"),
                                         Member(None, 0, "struct fwd", inheritance=True))
    assert types["struct fwd"] == TypeInfo("struct fwd", 0, TypeEncoding.STRUCT, declaration=True)
    assert types["enum e"] == TypeInfo("enum e", 1, TypeEncoding.ENUM, "unsigned char",
                                       enumerators=(Enumerator("A", -1), Enumerator("B", 300)))
    assert "enum huge" not in types
    assert summary.variables[0].type_name == "int(int, ...)"
    assert len([name for name in types if "cycle" in name or "*" in name]) == 0


SPECIFICATION, ARTIFICIAL = 0x47, 0x34


def test_definitions_follow_their_specification_to_the_declaration():
    unit = Unit()
    unit.die(CU, [], children=True)
    base(unit, "int", "int")
    unit.die(NAMESPACE, [(NAME, STRING, "ns")], children=True)
    unit.die(CLASS, [(NAME, STRING, "Cls"), (BYTE_SIZE, DATA1, 4)], children=True)
    unit.die(MEMBER, [(NAME, STRING, "a"), (TYPE, REF4, "int"), (MEMBER_LOCATION, DATA1, 0)])
    unit.die(MEMBER, [(NAME, STRING, "count"), (TYPE, REF4, "int"), (EXTERNAL, FLAG_PRESENT, True),
                      (DECLARATION, FLAG_PRESENT, True)], label="count_decl")
    unit.die(SUBPROGRAM, [(NAME, STRING, "m"), (LINKAGE, STRING, "_ZN2ns3Cls1mEi"), (TYPE, REF4, "int"),
                          (EXTERNAL, FLAG_PRESENT, True), (DECLARATION, FLAG_PRESENT, True)], children=True,
             label="m_decl")
    unit.die(PARAMETER, [(TYPE, REF4, "int"), (ARTIFICIAL, FLAG_PRESENT, True)])
    unit.end()
    unit.die(SUBPROGRAM, [(NAME, STRING, "n"), (DECLARATION, FLAG_PRESENT, True)], label="n_decl")
    unit.end()  # Cls
    unit.die(TYPEDEF, [(NAME, STRING, "handle"), (TYPE, REF4, "int")])
    unit.end()  # ns
    unit.die(SUBPROGRAM, [(SPECIFICATION, REF4, "m_decl"), (LOW_PC, ADDR, 0x1000), (HIGH_PC, DATA4, 0x10)])
    unit.die(SUBPROGRAM, [(SPECIFICATION, REF4, "n_decl"), (LOW_PC, ADDR, 0x1100)], children=True)
    unit.die(PARAMETER, [(NAME, STRING, "own"), (TYPE, REF4, "int")])  # the definition's own parameters win
    unit.end()
    unit.die(VARIABLE, [(SPECIFICATION, REF4, "count_decl"), (LOCATION, EXPRLOC, b"\x03" + struct.pack("<Q", 0x2000))])
    # A definition whose specification chain loops, and one that points nowhere: no name, so skipped.
    unit.die(SUBPROGRAM, [(SPECIFICATION, REF4, "loop_b"), (LOW_PC, ADDR, 0x1200)], label="loop_a")
    unit.die(SUBPROGRAM, [(SPECIFICATION, REF4, "loop_a"), (LOW_PC, ADDR, 0x1300)], label="loop_b")
    unit.die(SUBPROGRAM, [(SPECIFICATION, REF4, 0x7FFF), (LOW_PC, ADDR, 0x1400)])
    # A chain: definition -> intermediate declaration -> declaration with the name.
    unit.die(SUBPROGRAM, [(SPECIFICATION, REF4, "m_decl"), (DECLARATION, FLAG_PRESENT, True)], label="middle")
    unit.die(SUBPROGRAM, [(SPECIFICATION, REF4, "middle"), (LOW_PC, ADDR, 0x1500)])
    unit.end()
    summary = summarize_units(unit.units())
    functions = sorted(summary.functions, key=lambda function: function.low_pc)
    assert [(f.qualified_name, f.low_pc) for f in functions] == [
        ("ns::Cls::m", 0x1000), ("ns::Cls::n", 0x1100), ("ns::Cls::m", 0x1500)]
    m = functions[0]
    assert (m.linkage_name, m.type_name, m.external, m.size) == ("_ZN2ns3Cls1mEi", "int", True, 0x10)
    assert m.params == (dwarf_reader.Parameter(None, "int"),)  # taken from the declaration
    assert functions[1].params == (dwarf_reader.Parameter("own", "int"),) and not functions[1].external
    (count,) = summary.variables
    assert (count.qualified_name, count.address, count.type_name, count.external) == (
        "ns::Cls::count", 0x2000, "int", True)
    types = {info.name: info for info in summary.types}
    assert set(types) == {"int", "class ns::Cls", "ns::handle"}  # names qualified by their scope
    assert [member.name for member in types["class ns::Cls"].members] == ["a"]  # declarations are not members


def test_a_definition_takes_the_empty_scope_of_a_top_level_declaration():
    """The declaration's scope wins even when it is the top level and the definition sits in a namespace."""
    unit = Unit()
    unit.die(CU, [], children=True)
    unit.die(SUBPROGRAM, [(NAME, STRING, "f"), (EXTERNAL, FLAG_PRESENT, True), (DECLARATION, FLAG_PRESENT, True)],
             label="f_decl")
    unit.die(VARIABLE, [(NAME, STRING, "v"), (DECLARATION, FLAG_PRESENT, True)], label="v_decl")
    unit.die(NAMESPACE, [(NAME, STRING, "N")], children=True)
    unit.die(SUBPROGRAM, [(SPECIFICATION, REF4, "f_decl"), (LOW_PC, ADDR, 0x1000), (HIGH_PC, DATA4, 0x10)])
    unit.die(VARIABLE, [(SPECIFICATION, REF4, "v_decl"), (LOCATION, EXPRLOC, b"\x03" + struct.pack("<Q", 0x2000))])
    unit.die(SUBPROGRAM, [(NAME, STRING, "g"), (LOW_PC, ADDR, 0x1100)])  # its own scope is kept
    unit.end()  # N
    unit.end()
    summary = summarize_units(unit.units())
    functions = sorted(summary.functions, key=lambda function: function.low_pc)
    assert [(f.name, f.scope, f.qualified_name) for f in functions] == [("f", (), "f"), ("g", ("N",), "N::g")]
    (v,) = summary.variables
    assert (v.name, v.scope, v.qualified_name) == ("v", (), "v")
