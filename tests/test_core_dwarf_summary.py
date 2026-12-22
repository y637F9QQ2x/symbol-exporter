"""DWARF summary of hand-assembled units: range lists, scopes, declarations and the type graph edge cases."""

from __future__ import annotations

import struct

import pytest

from symbol_exporter.core import dwarf_reader
from symbol_exporter.core.byte_reader import encode_sleb128, encode_uleb128
from symbol_exporter.core.dwarf_reader import DwarfFunction, parse_debug_info, summarize_units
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
STRP, STRX1, ADDRX1 = 0x0E, 0x25, 0x29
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
            elif form in (DATA1, STRX1, ADDRX1):
                self.body += bytes([value])
            elif form == STRP:
                self.body += struct.pack("<I", value)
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

    def units(self, address_size: int = 8, version: int = 4, debug_str: bytes | None = None):
        shift = 1 if version >= 5 else 0  # the DWARF 5 header has one more byte (unit_type)
        for position, label in self.patches:
            self.body[position:position + 4] = struct.pack("<I", self.labels[label] + shift)
        if version >= 5:
            info = struct.pack("<IHBBI", 8 + len(self.body), version, 1, address_size, 0) + bytes(self.body)
        else:
            info = struct.pack("<IHIB", 7 + len(self.body), version, 0, address_size) + bytes(self.body)
        self.info = info
        return parse_debug_info(info, bytes(self.abbrev) + b"\x00", debug_str=debug_str)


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


# -- bounded name building, DWARF 5 forms and drop counts ------------------------------------------------


def _nested_namespaces(unit: Unit, depth: int, attrs) -> None:
    for _ in range(depth):
        unit.die(NAMESPACE, attrs, children=True)


def test_qualified_names_longer_than_the_limit_are_never_built():
    """64 nested namespaces sharing one 60000-byte strp name: every name inside is far over the limit."""
    long_name = "n" * 60000
    debug_str = b"\x00" + long_name.encode() + b"\x00"
    unit = Unit()
    unit.die(CU, [], children=True)
    _nested_namespaces(unit, 64, [(NAME, STRP, 1)])
    for _ in range(400):  # 7 bytes each; used to build a 4 MB name apiece
        unit.die(BASE, [(NAME, STRING, "t"), (ENCODING, DATA1, 5), (BYTE_SIZE, DATA1, 4)])
    unit.die(SUBPROGRAM, [(NAME, STRING, "f"), (LOW_PC, ADDR, 0x10)])
    for _ in range(65):
        unit.end()
    built = []
    real_join = dwarf_reader._qualified

    def spy(scope, name):
        result = real_join(scope, name)
        built.append(result)
        return result

    summary = summarize_units(unit.units(debug_str=debug_str))
    assert summary.types == () and summary.skipped_types == 400  # dropped, and counted
    (function,) = summary.functions
    assert len(function.scope) == 64 and function.scope[0] == long_name
    dwarf_reader._qualified = spy
    try:
        assert function.qualified_name is None  # no symbol can have a name this long
    finally:
        dwarf_reader._qualified = real_join
    assert built == [None]
    assert DwarfFunction("g", 0, 0, None).qualified_name == "g"  # unscoped: the name itself


def test_type_names_built_from_scopes_are_budgeted(monkeypatch):
    """Scoped names under the length limit still cost a new string per entry: they are spent from a budget."""
    unit = Unit()
    unit.die(CU, [], children=True)
    _nested_namespaces(unit, 64, [(NAME, STRING, "s" * 200)])  # 12.8 KB scope, below the 16 KiB limit
    for _ in range(20):
        unit.die(BASE, [(NAME, STRING, "t"), (ENCODING, DATA1, 5), (BYTE_SIZE, DATA1, 4)])
    for _ in range(65):
        unit.end()
    units = unit.units()
    (info,) = summarize_units(units).types  # within the budget: one key, the duplicates are dropped
    assert info.name.endswith("::t") and len(info.name) == 64 * 202 + 1
    monkeypatch.setattr(dwarf_reader, "KEY_SLACK", 0)
    monkeypatch.setattr(dwarf_reader, "KEY_FACTOR", 1)
    with pytest.raises(ParseError, match="type names exceed the safety budget"):
        summarize_units(units)
    monkeypatch.undo()
    many = Unit()  # 7 bytes per entry, each of which used to cost a new 12.9 KB name: refused by default
    many.die(CU, [], children=True)
    _nested_namespaces(many, 64, [(NAME, STRING, "s" * 200)])
    for _ in range(400):
        many.die(BASE, [(NAME, STRING, "t"), (ENCODING, DATA1, 5), (BYTE_SIZE, DATA1, 4)])
    for _ in range(65):
        many.end()
    with pytest.raises(ParseError, match="type names exceed the safety budget"):
        summarize_units(many.units())


def test_derived_type_names_are_budgeted():
    """5-byte pointer entries to a 16383-byte name used to keep a new 16 KiB string each (about 3000x)."""
    unit = Unit()
    unit.die(CU, [], children=True)
    base(unit, "long", "L" * 16383)
    for _ in range(2000):
        unit.die(POINTER, [(TYPE, REF4, "long")])
    unit.end()
    with pytest.raises(ParseError, match="type names exceed the safety budget"):
        summarize_units(unit.units())
    few = Unit()
    few.die(CU, [], children=True)
    base(few, "long", "L" * 16383)
    few.die(POINTER, [(TYPE, REF4, "long")])
    few.die(CONST, [(TYPE, REF4, "long")])
    few.end()
    summary = summarize_units(few.units())
    # "L...L*" is exactly 16384 bytes (valid); "L...L const" is over the limit and dropped without being built.
    assert sorted(info.name for info in summary.types) == ["L" * 16383, "L" * 16383 + "*"]
    assert summary.skipped_types == 1


def test_function_type_names_are_checked_before_they_are_built(monkeypatch):
    built = []
    real = dwarf_reader.derived_type_name

    def spy(encoding, target, **kwargs):
        built.append((encoding, len(kwargs.get("params", ()))))
        return real(encoding, target, **kwargs)

    monkeypatch.setattr(dwarf_reader, "derived_type_name", spy)
    monkeypatch.setattr(dwarf_reader, "MAX_PARAMETERS", 2)
    unit = Unit()
    unit.die(CU, [], children=True)
    base(unit, "wide", "W" * 9000)
    base(unit, "int", "int")
    unit.die(SUBROUTINE, [], children=True, label="too_long")  # two 9000-character parameters: over the limit
    unit.die(PARAMETER, [(TYPE, REF4, "wide")])
    unit.die(PARAMETER, [(TYPE, REF4, "wide")])
    unit.end()
    unit.die(SUBROUTINE, [], children=True, label="too_many")  # three parameters: over MAX_PARAMETERS
    for _ in range(3):
        unit.die(PARAMETER, [(TYPE, REF4, "int")])
    unit.end()
    unit.die(SUBROUTINE, [], children=True, label="fine")
    unit.die(PARAMETER, [(TYPE, REF4, "int")])
    unit.end()
    unit.end()
    summary = summarize_units(unit.units())
    assert built == [(TypeEncoding.FUNCTION, 1)]  # only the valid one is ever built
    names = {info.name for info in summary.types}
    assert "void(int)" in names and summary.skipped_types == 2


def test_dwarf5_range_lists_are_skipped_and_counted_instead_of_failing():
    """A DWARF 5 DW_AT_ranges (sec_offset) points into .debug_rnglists, not .debug_ranges."""
    unit = Unit()
    unit.die(CU, [], children=True)
    unit.die(SUBPROGRAM, [(NAME, STRING, "f"), (RANGES, SEC_OFFSET, 12)])  # no other address: dropped
    unit.die(SUBPROGRAM, [(NAME, STRING, "g"), (LOW_PC, ADDR, 0x1000), (RANGES, SEC_OFFSET, 0)])
    unit.die(SUBPROGRAM, [(NAME, STRING, "h"), (RANGES, RNGLISTX, 0)])
    unit.end()
    summary = summarize_units(unit.units(version=5), ranges=b"")
    assert [(f.name, f.low_pc, f.ranges) for f in summary.functions] == [("g", 0x1000, ())]
    assert summary.skipped_ranges == 3 and summary.skipped_entries == 2


def test_dwarf5_index_forms_are_counted_when_entries_are_skipped():
    unit = Unit()
    unit.die(CU, [], children=True)
    unit.die(SUBPROGRAM, [(NAME, STRX1, 0), (LOW_PC, ADDR, 0x1000)])  # name through .debug_str_offsets
    unit.die(SUBPROGRAM, [(NAME, STRING, "f"), (LOW_PC, ADDRX1, 0)])  # address through .debug_addr
    unit.die(VARIABLE, [(NAME, STRING, "v"), (LOCATION, EXPRLOC, b"\xa1\x00")])  # DW_OP_addrx
    unit.die(VARIABLE, [(NAME, STRING, "w"), (LOCATION, EXPRLOC, b"\xfb\x00")])  # DW_OP_GNU_addr_index
    unit.die(SUBPROGRAM, [(NAME, STRING, "abstract")])  # no address at all: not a dropped entry
    unit.die(VARIABLE, [(NAME, STRING, "local"), (LOCATION, EXPRLOC, b"\x91\x00")])  # frame-relative: not counted
    unit.die(SUBPROGRAM, [(NAME, STRING, "kept"), (LOW_PC, ADDR, 0x2000)])
    unit.end()
    summary = summarize_units(unit.units(version=5))
    assert [f.name for f in summary.functions] == ["kept"] and summary.variables == ()
    assert summary.skipped_entries == 4 and summary.skipped_ranges == 0


def test_strp_names_without_debug_str_are_counted():
    unit = Unit()
    unit.die(CU, [], children=True)
    unit.die(SUBPROGRAM, [(NAME, STRP, 1), (LOW_PC, ADDR, 0x1000)])
    unit.end()
    assert summarize_units(unit.units()).skipped_entries == 1
    assert [f.name for f in summarize_units(unit.units(debug_str=b"\x00f\x00")).functions] == ["f"]


def test_truncated_scopes_and_invalid_types_are_counted(monkeypatch):
    unit = Unit()
    unit.die(CU, [], children=True)
    for index in range(70):
        unit.die(NAMESPACE, [(NAME, STRING, f"n{index}")], children=True)
    unit.die(SUBPROGRAM, [(NAME, STRING, "deep"), (LOW_PC, ADDR, 0x10)])
    for _ in range(70):
        unit.end()
    base(unit, "int", "int")
    unit.die(STRUCT, [(NAME, STRING, "pair"), (BYTE_SIZE, DATA1, 8)], children=True)
    unit.die(MEMBER, [(NAME, STRING, "a"), (TYPE, REF4, "int"), (MEMBER_LOCATION, DATA1, 0)])
    unit.die(MEMBER, [(NAME, STRING, "b"), (TYPE, REF4, "int"), (MEMBER_LOCATION, DATA1, 4)])
    unit.end()
    unit.end()
    summary = summarize_units(unit.units())
    assert summary.truncated_scopes == 6 and summary.skipped_types == 0
    from symbol_exporter.core import models

    monkeypatch.setattr(models, "MAX_MEMBERS", 1)  # the structure no longer validates
    summary = summarize_units(unit.units())
    assert [info.name for info in summary.types] == ["int"] and summary.skipped_types == 1


def test_anonymous_aggregate_scopes_are_named_by_their_tag():
    UNION = 0x17
    unit = Unit()
    unit.die(CU, [], children=True)
    for tag in (STRUCT, CLASS, UNION, NAMESPACE):
        unit.die(tag, [], children=True)
        unit.die(STRUCT, [(NAME, STRING, "Inner"), (BYTE_SIZE, DATA1, 1)])
        unit.end()
    unit.end()
    names = {info.name for info in summarize_units(unit.units()).types if not info.anonymous}
    assert names == {"struct (anonymous struct)::Inner", "struct (anonymous class)::Inner",
                     "struct (anonymous union)::Inner", "struct (anonymous namespace)::Inner"}


def test_written_files_report_nothing_skipped():
    symbols = [Symbol("main", 0x1000, 0x10, SymbolKind.FUNC, "int", params=()),
               Symbol("counter", 0x2000, 4, SymbolKind.OBJECT, "int", scope=("ns",))]
    result = read_symbol_file(write_dwarf(symbols, [TypeInfo("int", 4, TypeEncoding.SIGNED)], "x86_64", 0x400000),
                              0x400000)
    assert (result.skipped_symbols, result.incomplete_symbols, result.dwarf_compressed, result.skipped_types,
            result.skipped_entries, result.skipped_ranges, result.truncated_scopes) == (0, 0, False, 0, 0, 0, 0)
