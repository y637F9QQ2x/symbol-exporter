"""DWARF writer and reader.

Known answers: a small compile unit, its generated abbreviation table and its
``.debug_str`` are encoded by hand below from the DWARF 4 constant values
(chapter 7), and the reader is checked against a unit assembled by hand for
this suite, including a ``DW_FORM_indirect`` attribute.
"""

from __future__ import annotations

import struct

import pytest

from symbol_exporter.core import dwarf_reader, dwarf_writer
from symbol_exporter.core.arch import resolve_arch
from symbol_exporter.core.byte_reader import encode_sleb128, encode_uleb128
from symbol_exporter.core.dwarf_reader import (
    AbbrevDecl,
    AttrSpec,
    CompileUnit,
    parse_abbrev_table,
    parse_debug_info,
    summarize_units,
)
from symbol_exporter.core.dwarf_writer import (
    DebugSections,
    build_debug_info,
    debug_sections,
    write_dwarf,
)
from symbol_exporter.core.elf_reader import read_elf
from symbol_exporter.core.errors import ExportError, ParseError
from symbol_exporter.core.models import (
    Enumerator,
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

FUNC = SymbolKind.FUNC
OBJECT = SymbolKind.OBJECT

# DWARF 4 constants as literals (deliberately not imported from the package)
TAG_COMPILE_UNIT, TAG_BASE_TYPE, TAG_POINTER, TAG_TYPEDEF, TAG_SUBPROGRAM, TAG_VARIABLE = (
    0x11, 0x24, 0x0F, 0x16, 0x2E, 0x34)
TAG_ARRAY, TAG_CLASS, TAG_ENUM, TAG_PARAMETER, TAG_MEMBER, TAG_STRUCT, TAG_SUBROUTINE, TAG_UNION = (
    0x01, 0x02, 0x04, 0x05, 0x0D, 0x13, 0x15, 0x17)
TAG_UNSPECIFIED, TAG_INHERITANCE, TAG_SUBRANGE, TAG_CONST, TAG_ENUMERATOR, TAG_VOLATILE, TAG_NAMESPACE = (
    0x18, 0x1C, 0x21, 0x26, 0x28, 0x35, 0x39)
AT_LOCATION, AT_NAME, AT_BYTE_SIZE, AT_STMT_LIST, AT_LOW_PC, AT_HIGH_PC, AT_LANGUAGE = (
    0x02, 0x03, 0x0B, 0x10, 0x11, 0x12, 0x13)
AT_COMP_DIR, AT_PRODUCER, AT_ENCODING, AT_EXTERNAL, AT_TYPE = 0x1B, 0x25, 0x3E, 0x3F, 0x49
AT_BIT_SIZE, AT_CONST_VALUE, AT_PROTOTYPED, AT_COUNT, AT_MEMBER_LOCATION, AT_DECLARATION = (
    0x0D, 0x1C, 0x27, 0x37, 0x38, 0x3C)
AT_ENTRY_PC, AT_RANGES, AT_DATA_BIT_OFFSET, AT_LINKAGE_NAME, AT_NORETURN = 0x52, 0x55, 0x6B, 0x6E, 0x87
FORM_ADDR, FORM_DATA2, FORM_DATA4, FORM_DATA8, FORM_STRING, FORM_DATA1 = 0x01, 0x05, 0x06, 0x07, 0x08, 0x0B
FORM_SDATA, FORM_STRP, FORM_UDATA = 0x0D, 0x0E, 0x0F
FORM_REF4, FORM_REF8, FORM_INDIRECT, FORM_SEC_OFFSET, FORM_EXPRLOC, FORM_FLAG_PRESENT = (
    0x13, 0x14, 0x16, 0x17, 0x18, 0x19)
LANG_C_PLUS_PLUS, LANG_C99, LANG_RUST = 0x04, 0x0C, 0x1C

INT = TypeInfo("int", 4, TypeEncoding.SIGNED)
CHAR = TypeInfo("char", 1, TypeEncoding.SIGNED_CHAR)
CHAR_PTR = TypeInfo("char*", 8, TypeEncoding.POINTER, "char")
VOID_PTR = TypeInfo("void*", 8, TypeEncoding.POINTER)
TYPES = [INT, CHAR, CHAR_PTR, VOID_PTR]
SYMBOLS = [
    Symbol("main", 0x1000, 0x40, FUNC, "int"),
    Symbol("init", 0x1040, 0x10, FUNC),
    Symbol("stub", 0x1050, 0, FUNC, "char*"),
    Symbol("blank", 0x1060, 0, FUNC),
    Symbol("counter", 0x3000, 4, OBJECT, "int"),
    Symbol("buffer", 0x3008, 8, OBJECT, "void*"),
    Symbol("opaque", 0x3010, 16, OBJECT),
]

# A type graph that uses every type constructor.
GRAPH = [
    INT,
    CHAR,
    TypeInfo("unsigned int", 4, TypeEncoding.UNSIGNED),
    TypeInfo("struct node", 24, TypeEncoding.STRUCT, members=(
        Member("next", 0, "struct node*"), Member("value", 8, "int"), Member("flags", 12, "unsigned int", 99, 3),
        Member(None, 16, "char*"))),
    TypeInfo("struct node*", 8, TypeEncoding.POINTER, "struct node"),
    CHAR_PTR,
    TypeInfo("union value", 8, TypeEncoding.UNION, members=(Member("i", 0, "int"), Member("p", 0, "char*"))),
    TypeInfo("class Derived", 32, TypeEncoding.CLASS, members=(Member(None, 0, "struct node", inheritance=True),
                                                             Member("extra", 24, "int"))),
    TypeInfo("struct opaque", 0, TypeEncoding.STRUCT, declaration=True),
    TypeInfo("struct opaque*", 8, TypeEncoding.POINTER, "struct opaque"),
    TypeInfo("enum Color", 4, TypeEncoding.ENUM, "unsigned int", enumerators=(
        Enumerator("RED", 0), Enumerator("NEGATIVE", -5), Enumerator("BIG", (1 << 64) - 1))),
    TypeInfo("struct <anonymous #1>", 4, TypeEncoding.STRUCT, members=(Member("x", 0, "int"),), anonymous=True),
    TypeInfo("int[4]", 16, TypeEncoding.ARRAY, "int", count=4),
    TypeInfo("char[]", 0, TypeEncoding.ARRAY, "char"),
    TypeInfo("node_t", 0, TypeEncoding.TYPEDEF, "struct node"),
    TypeInfo("int const", 0, TypeEncoding.CONST, "int"),
    TypeInfo("int volatile", 0, TypeEncoding.VOLATILE, "int"),
    TypeInfo("void const", 0, TypeEncoding.CONST),
    TypeInfo("void const*", 8, TypeEncoding.POINTER, "void const"),
    TypeInfo("int(int, ...)", 0, TypeEncoding.FUNCTION, "int", params=("int",), variadic=True),
    TypeInfo("int(int, ...)*", 8, TypeEncoding.POINTER, "int(int, ...)"),
    TypeInfo("void()", 0, TypeEncoding.FUNCTION),
]
GRAPH_SYMBOLS = [
    Symbol("_ZN2ns3Cls6methodEi", 0x1000, 0x20, FUNC, "int", params=(Parameter("x", "int"),), scope=("ns", "Cls"),
           debug_name="method", linkage_name="_ZN2ns3Cls6methodEi"),
    Symbol("printf_like", 0x1020, 0x10, FUNC, "int", params=(Parameter("fmt", "char*"),), variadic=True),
    Symbol("abort_now", 0x1030, 0x10, FUNC, params=(), noreturn=True),
    Symbol("split", 0x1100, 0x10, FUNC, ranges=((0x0F00, 0x0F20), (0x1100, 0x1110), (0x2000, 0x2008))),
    Symbol("local_fn", 0x1200, 4, FUNC, binding=SymbolBinding.LOCAL),
    Symbol("weak_fn", 0x1210, 4, FUNC, binding=SymbolBinding.WEAK),
    Symbol("alias_of_local", 0x1200, 4, FUNC, symtab_only=True),
    Symbol("$x", 0x1200, 0, SymbolKind.LABEL, binding=SymbolBinding.LOCAL),
    Symbol("head", 0x3000, 24, OBJECT, "node_t"),
    Symbol("color", 0x3020, 4, OBJECT, "enum Color"),
    Symbol("table", 0x3030, 16, OBJECT, "int[4]"),
    Symbol("callback", 0x3040, 8, OBJECT, "int(int, ...)*"),
    Symbol("_ZN2ns5countE", 0x3048, 4, OBJECT, "int volatile", scope=("ns",), debug_name="count",
           linkage_name="_ZN2ns5countE"),
    Symbol("hidden", 0x3050, 4, OBJECT, "int", binding=SymbolBinding.LOCAL),
]


def sections(arch: str = "x86_64", base: int = 0x400000, symbols=SYMBOLS, types=TYPES, **kwargs) -> DebugSections:
    return debug_sections(symbols, types, arch, base, **kwargs)


def parsed(arch: str = "x86_64", base: int = 0x400000, symbols=SYMBOLS, types=TYPES, **kwargs):
    debug = sections(arch, base, symbols, types, **kwargs)
    spec = resolve_arch(arch)
    return parse_debug_info(debug.info, debug.abbrev, little_endian=spec.little_endian, debug_str=debug.strings)


def summary_of(debug: DebugSections, little: bool = True):
    units = parse_debug_info(debug.info, debug.abbrev, little_endian=little, debug_str=debug.strings)
    return summarize_units(units, ranges=debug.ranges)


# -- known answers ----------------------------------------------------------------------------


def test_debug_info_known_answer():
    """``main`` (returns ``int``) at 0x401000, size 0x20, x86_64: abbreviations, strings and the unit."""
    debug = sections(symbols=[Symbol("main", 0x1000, 0x20, FUNC, "int")], types=[INT])
    assert debug.strings == b"symbol_exporter\x00exported_symbols\x00int\x00main\x00"
    assert debug.abbrev == bytes([
        1, TAG_COMPILE_UNIT, 1, AT_PRODUCER, FORM_STRP, AT_LANGUAGE, FORM_DATA2, AT_NAME, FORM_STRP,
        AT_LOW_PC, FORM_ADDR, AT_HIGH_PC, FORM_DATA8, 0, 0,
        2, TAG_BASE_TYPE, 0, AT_NAME, FORM_STRP, AT_ENCODING, FORM_DATA1, AT_BYTE_SIZE, FORM_UDATA, 0, 0,
        3, TAG_SUBPROGRAM, 0, AT_NAME, FORM_STRP, AT_EXTERNAL, FORM_FLAG_PRESENT, AT_LOW_PC, FORM_ADDR,
        AT_HIGH_PC, FORM_DATA8, AT_TYPE, FORM_REF4, 0, 0,
        0,
    ])
    body = (
        b"\x01" + struct.pack("<IHI", 0, LANG_C99, 16) + struct.pack("<QQ", 0x401000, 0x20)  # CU: 27 bytes at 11
        + b"\x02" + struct.pack("<I", 33) + b"\x05\x04"  # base type at offset 38
        + b"\x03" + struct.pack("<IQQI", 37, 0x401000, 0x20, 38)  # subprogram at offset 45
        + b"\x00"
    )
    assert len(body) == 60
    assert debug.info == struct.pack("<IHIB", 2 + 4 + 1 + len(body), 4, 0, 8) + body
    assert debug.ranges == b"" and debug.offset_size == 4
    assert [section.name for section in debug.extra_sections()] == [".debug_abbrev", ".debug_info", ".debug_str"]


def hand_assembled_sections() -> tuple[bytes, bytes]:
    """A small unit written for this suite: inline strings, a 2-byte language and ``DW_FORM_indirect``.

    The abbreviation table also declares a typedef shape that no entry uses.
    """
    abbrev = bytes([
        1, TAG_COMPILE_UNIT, 1, AT_PRODUCER, FORM_STRING, AT_LANGUAGE, FORM_DATA2, AT_NAME, FORM_STRING,
        AT_COMP_DIR, FORM_STRING, AT_LOW_PC, FORM_ADDR, AT_HIGH_PC, FORM_DATA2, AT_STMT_LIST, FORM_INDIRECT, 0, 0,
        2, TAG_BASE_TYPE, 0, AT_BYTE_SIZE, FORM_DATA1, AT_ENCODING, FORM_DATA1, AT_NAME, FORM_STRING, 0, 0,
        3, TAG_POINTER, 0, AT_BYTE_SIZE, FORM_DATA1, AT_TYPE, FORM_REF4, 0, 0,
        4, TAG_TYPEDEF, 0, AT_NAME, FORM_STRING, AT_TYPE, FORM_REF4, 0, 0,
        0,
    ])
    dies = (
        b"\x01hand-assembled\x00" + struct.pack("<H", LANG_C99) + b"unit.c\x00/src\x00"  # unit at offset 11
        + struct.pack("<IH", 0x1000, 0x80)  # low_pc, high_pc (a length)
        + bytes([FORM_SEC_OFFSET]) + struct.pack("<I", 0x20)  # stmt_list through DW_FORM_indirect
        + b"\x02\x04\x05int\x00"  # offset 52: 4-byte DW_ATE_signed "int"
        + b"\x03\x04" + struct.pack("<I", 52)  # offset 59: 4-byte pointer to it
        + b"\x00"
    )
    info = struct.pack("<IHIB", 2 + 4 + 1 + len(dies), 4, 0, 4) + dies
    return abbrev, info


def test_reader_parses_a_hand_assembled_unit():
    abbrev, info = hand_assembled_sections()
    table = parse_abbrev_table(abbrev)
    assert sorted(table) == [1, 2, 3, 4]
    assert table[1] == AbbrevDecl(1, TAG_COMPILE_UNIT, True, (
        AttrSpec(AT_PRODUCER, FORM_STRING), AttrSpec(AT_LANGUAGE, FORM_DATA2), AttrSpec(AT_NAME, FORM_STRING),
        AttrSpec(AT_COMP_DIR, FORM_STRING), AttrSpec(AT_LOW_PC, FORM_ADDR), AttrSpec(AT_HIGH_PC, FORM_DATA2),
        AttrSpec(AT_STMT_LIST, FORM_INDIRECT)))
    assert table[4] == AbbrevDecl(4, TAG_TYPEDEF, False, (AttrSpec(AT_NAME, FORM_STRING), AttrSpec(AT_TYPE, FORM_REF4)))
    (unit,) = parse_debug_info(info, abbrev)
    assert (unit.offset, unit.version, unit.offset_size, unit.address_size, unit.abbrev_offset) == (0, 4, 4, 4, 0)
    assert len(info) == 66
    root = unit.root
    assert root.tag == TAG_COMPILE_UNIT and root.offset == 11
    assert root.get(AT_NAME) == "unit.c"
    assert root.get(AT_PRODUCER) == "hand-assembled"
    assert root.get(AT_COMP_DIR) == "/src"
    assert (root.get(AT_LANGUAGE), root.get(AT_LOW_PC), root.get(AT_HIGH_PC)) == (LANG_C99, 0x1000, 0x80)
    assert root.get(AT_STMT_LIST) == 0x20 and root.form(AT_STMT_LIST) == FORM_SEC_OFFSET
    base, pointer = root.children
    assert (base.offset, base.tag, base.get(AT_NAME), base.get(AT_ENCODING), base.get(AT_BYTE_SIZE)) == (
        52, TAG_BASE_TYPE, "int", 5, 4)
    assert (pointer.offset, pointer.tag, pointer.get(AT_TYPE), pointer.get(AT_BYTE_SIZE)) == (59, TAG_POINTER, 52, 4)
    assert not pointer.children
    summary = summarize_units([unit])
    assert summary.types == (TypeInfo("int", 4, TypeEncoding.SIGNED), TypeInfo("int*", 4, TypeEncoding.POINTER, "int"))
    assert summary.functions == () and summary.variables == ()


# -- writer output, read back ------------------------------------------------------------------------------


def test_generated_abbreviations_are_unique_and_parse_back():
    debug = sections("x86_64", 0x400000, GRAPH_SYMBOLS, GRAPH)
    table = parse_abbrev_table(debug.abbrev)
    shapes = [(decl.tag, decl.has_children, decl.attrs) for decl in table.values()]
    assert len(shapes) == len(set(shapes)) and sorted(table) == list(range(1, len(table) + 1))
    assert table[1].tag == TAG_COMPILE_UNIT
    used_tags = {decl.tag for decl in table.values()}
    assert {TAG_BASE_TYPE, TAG_POINTER, TAG_STRUCT, TAG_UNION, TAG_CLASS, TAG_MEMBER, TAG_INHERITANCE, TAG_ENUM,
            TAG_ENUMERATOR, TAG_ARRAY, TAG_SUBRANGE, TAG_TYPEDEF, TAG_CONST, TAG_VOLATILE, TAG_SUBROUTINE,
            TAG_PARAMETER, TAG_UNSPECIFIED, TAG_NAMESPACE, TAG_SUBPROGRAM, TAG_VARIABLE} <= used_tags


def test_written_compile_unit_structure():
    (unit,) = parsed()
    assert (unit.version, unit.unit_type, unit.offset_size, unit.address_size) == (4, 1, 4, 8)
    root = unit.root
    assert root.get(AT_PRODUCER) == "symbol_exporter" and root.get(AT_NAME) == "exported_symbols"
    assert root.form(AT_PRODUCER) == FORM_STRP and root.get(AT_LANGUAGE) == LANG_C99
    assert (root.get(AT_LOW_PC), root.get(AT_HIGH_PC)) == (0x401000, 0x61)  # gaps below 256 bytes are merged
    by_offset = {die.offset: die for die in root.children}
    kinds = [(die.tag, die.get(AT_NAME)) for die in root.children]
    assert kinds == [(TAG_BASE_TYPE, "char"), (TAG_POINTER, None), (TAG_BASE_TYPE, "int"), (TAG_POINTER, None),
                     (TAG_SUBPROGRAM, "main"), (TAG_SUBPROGRAM, "init"), (TAG_SUBPROGRAM, "stub"),
                     (TAG_SUBPROGRAM, "blank"), (TAG_VARIABLE, "counter"), (TAG_VARIABLE, "buffer")]
    char, char_ptr, int_type, void_ptr, main, init, stub, blank, counter, buffer = root.children
    assert (int_type.get(AT_ENCODING), int_type.get(AT_BYTE_SIZE)) == (0x05, 4)
    assert (char.get(AT_ENCODING), char.get(AT_BYTE_SIZE)) == (0x06, 1)
    assert by_offset[char_ptr.get(AT_TYPE)] is char and char_ptr.get(AT_BYTE_SIZE) == 8
    assert not void_ptr.has(AT_TYPE) and not void_ptr.has(AT_NAME)
    assert (main.get(AT_LOW_PC), main.get(AT_HIGH_PC), main.get(AT_EXTERNAL)) == (0x401000, 0x40, True)
    assert by_offset[main.get(AT_TYPE)] is int_type
    assert main.form(AT_HIGH_PC) == FORM_DATA8 and main.form(AT_TYPE) == FORM_REF4
    assert not main.has(AT_PROTOTYPED) and not main.children  # no prototype known
    assert init.get(AT_HIGH_PC) == 0x10 and not init.has(AT_TYPE)
    assert not stub.has(AT_HIGH_PC) and by_offset[stub.get(AT_TYPE)] is char_ptr
    assert not blank.has(AT_HIGH_PC) and not blank.has(AT_TYPE)
    assert counter.get(AT_LOCATION) == b"\x03" + struct.pack("<Q", 0x403000)
    assert by_offset[counter.get(AT_TYPE)] is int_type
    assert by_offset[buffer.get(AT_TYPE)] is void_ptr


def test_type_graph_entries():
    (unit,) = parsed("x86_64", 0x400000, GRAPH_SYMBOLS, GRAPH)
    root = unit.root
    by_offset = {}
    stack = list(root.children)
    while stack:
        die = stack.pop()
        by_offset[die.offset] = die
        stack.extend(die.children)
    types = {die.get(AT_NAME): die for die in root.children if die.tag in (TAG_STRUCT, TAG_UNION, TAG_CLASS,
                                                                          TAG_ENUM, TAG_TYPEDEF)}
    node = types["node"]
    assert node.tag == TAG_STRUCT and node.get(AT_BYTE_SIZE) == 24
    next_, value, flags, unnamed = node.children
    assert (next_.get(AT_NAME), next_.get(AT_MEMBER_LOCATION)) == ("next", 0)
    assert by_offset[by_offset[next_.get(AT_TYPE)].get(AT_TYPE)] is node  # struct node { struct node *next; }
    assert (flags.get(AT_DATA_BIT_OFFSET), flags.get(AT_BIT_SIZE), flags.has(AT_MEMBER_LOCATION)) == (99, 3, False)
    assert not unnamed.has(AT_NAME) and unnamed.get(AT_MEMBER_LOCATION) == 16
    assert types["value"].tag == TAG_UNION and len(types["value"].children) == 2
    base, extra = types["Derived"].children
    assert base.tag == TAG_INHERITANCE and by_offset[base.get(AT_TYPE)] is node and base.get(AT_MEMBER_LOCATION) == 0
    assert extra.get(AT_MEMBER_LOCATION) == 24
    opaque = types["opaque"]
    assert opaque.get(AT_DECLARATION) is True and not opaque.has(AT_BYTE_SIZE) and not opaque.children
    color = types["Color"]
    assert by_offset[color.get(AT_TYPE)].get(AT_NAME) == "unsigned int"
    assert [(e.get(AT_NAME), e.get(AT_CONST_VALUE), e.form(AT_CONST_VALUE)) for e in color.children] == [
        ("RED", 0, FORM_UDATA), ("NEGATIVE", -5, FORM_SDATA), ("BIG", (1 << 64) - 1, FORM_UDATA)]
    assert by_offset[types["node_t"].get(AT_TYPE)] is node
    anonymous = [die for die in root.children if die.tag == TAG_STRUCT and not die.has(AT_NAME)]
    assert len(anonymous) == 1 and anonymous[0].children[0].get(AT_NAME) == "x"
    arrays = [die for die in root.children if die.tag == TAG_ARRAY]
    assert sorted((die.children[0].get(AT_COUNT), die.get(AT_BYTE_SIZE)) for die in arrays
                  if die.children[0].has(AT_COUNT)) == [(4, 16)]
    assert any(not die.children[0].has(AT_COUNT) for die in arrays)  # char[]: unknown bound
    routines = [die for die in root.children if die.tag == TAG_SUBROUTINE]
    variadic = next(die for die in routines if die.children)
    assert variadic.get(AT_PROTOTYPED) is True
    assert [child.tag for child in variadic.children] == [TAG_PARAMETER, TAG_UNSPECIFIED]
    void_function = next(die for die in routines if not die.children)
    assert not void_function.has(AT_TYPE)
    modifiers = {die.tag for die in root.children if die.tag in (TAG_CONST, TAG_VOLATILE)}
    assert modifiers == {TAG_CONST, TAG_VOLATILE}
    assert all(not die.has(AT_NAME) for die in root.children if die.tag in (TAG_POINTER, TAG_CONST, TAG_VOLATILE,
                                                                           TAG_ARRAY, TAG_SUBROUTINE))


def test_symbols_prototypes_scopes_ranges_and_bindings():
    debug = sections("x86_64", 0x400000, GRAPH_SYMBOLS, GRAPH)
    (unit,) = parse_debug_info(debug.info, debug.abbrev, debug_str=debug.strings)
    root = unit.root
    assert root.get(AT_LANGUAGE) == LANG_C_PLUS_PLUS  # _Z names
    assert root.get(AT_LOW_PC) == 0 and root.form(AT_RANGES) == FORM_SEC_OFFSET
    subprograms = {die.get(AT_NAME): die for die in root.children if die.tag == TAG_SUBPROGRAM}
    assert "alias_of_local" not in subprograms and "$x" not in subprograms  # symtab-only and labels
    printf = subprograms["printf_like"]
    assert printf.get(AT_PROTOTYPED) is True and [c.tag for c in printf.children] == [TAG_PARAMETER, TAG_UNSPECIFIED]
    assert printf.children[0].get(AT_NAME) == "fmt"
    assert subprograms["abort_now"].get(AT_NORETURN) is True and not subprograms["abort_now"].children
    assert not subprograms["local_fn"].has(AT_EXTERNAL) and subprograms["weak_fn"].get(AT_EXTERNAL) is True
    split = subprograms["split"]
    assert not split.has(AT_LOW_PC) and split.get(AT_ENTRY_PC) == 0x401100
    ranges = debug.ranges
    offset = split.get(AT_RANGES)
    pairs = [struct.unpack_from("<QQ", ranges, offset + 16 * i) for i in range(4)]
    assert pairs == [(0x401100, 0x401110), (0x400F00, 0x400F20), (0x402000, 0x402008), (0, 0)]  # entry chunk first
    namespace = next(die for die in root.children if die.tag == TAG_NAMESPACE)
    assert namespace.get(AT_NAME) == "ns"
    inner = {die.tag: die for die in namespace.children}
    assert inner[TAG_VARIABLE].get(AT_NAME) == "count" and inner[TAG_VARIABLE].get(AT_LINKAGE_NAME) == "_ZN2ns5countE"
    (method,) = inner[TAG_NAMESPACE].children
    assert inner[TAG_NAMESPACE].get(AT_NAME) == "Cls"
    assert (method.get(AT_NAME), method.get(AT_LINKAGE_NAME)) == ("method", "_ZN2ns3Cls6methodEi")
    variables = {die.get(AT_NAME): die for die in root.children if die.tag == TAG_VARIABLE}
    assert not variables["hidden"].has(AT_EXTERNAL) and variables["head"].get(AT_EXTERNAL) is True


def test_type_graph_round_trips_through_the_reader():
    summary = summary_of(sections("x86_64", 0x400000, GRAPH_SYMBOLS, GRAPH))
    expected = {info.name: info for info in normalize_types(GRAPH)}
    got = {info.name: info for info in summary.types}
    anonymous = [name for name in got if "<anonymous@" in name]
    assert len(anonymous) == 1 and got[anonymous[0]].anonymous and got[anonymous[0]].members == (Member("x", 0, "int"),)
    del expected["struct <anonymous #1>"]
    del got[anonymous[0]]
    assert got == expected
    functions = {f.name: f for f in summary.functions}
    method = functions["method"]
    assert (method.scope, method.linkage_name, method.params) == (("ns", "Cls"), "_ZN2ns3Cls6methodEi",
                                                                  (Parameter("x", "int"),))
    assert method.qualified_name == "ns::Cls::method" and method.external
    assert functions["printf_like"].variadic and functions["abort_now"].noreturn
    assert functions["abort_now"].params == () and functions["split"].params is None
    assert functions["split"].ranges == ((0x401100, 0x401110), (0x400F00, 0x400F20), (0x402000, 0x402008))
    assert functions["split"].low_pc == 0x401100 and not functions["local_fn"].external
    variables = {v.name: v for v in summary.variables}
    assert variables["count"].scope == ("ns",) and variables["count"].qualified_name == "ns::count"
    assert variables["callback"].type_name == "int(int, ...)*"


def test_language_detection_and_override():
    assert parsed()[0].root.get(AT_LANGUAGE) == LANG_C99
    rust = [Symbol("_ZN4core3fmt5write17h0123456789abcdefE", 0x1000, 4)]
    assert parsed(symbols=rust, types=[])[0].root.get(AT_LANGUAGE) == LANG_RUST
    assert parsed(language=0x0001)[0].root.get(AT_LANGUAGE) == 0x0001
    for bad in (-1, 0x10000, True, "c"):
        with pytest.raises(ExportError, match="DW_LANG"):
            sections(language=bad)


def test_compile_unit_name_and_directory():
    (unit,) = parsed("x86", cu_name="firmware.bin", comp_dir="/build/firmware/src")
    assert unit.root.get(AT_NAME) == "firmware.bin" and unit.root.get(AT_COMP_DIR) == "/build/firmware/src"
    assert not parsed()[0].root.has(AT_COMP_DIR)
    with pytest.raises(ExportError):
        write_dwarf(SYMBOLS, TYPES, "x86", cu_name="")
    with pytest.raises(ExportError):
        write_dwarf(SYMBOLS, TYPES, "x86", comp_dir="a\x00b")


def test_big_endian_32_bit_compile_unit():
    (unit,) = parsed("mips32", 0x80000000)
    assert unit.address_size == 4 and not unit.little_endian
    counter = next(die for die in unit.root.children if die.get(AT_NAME) == "counter")
    assert counter.get(AT_LOCATION) == b"\x03" + struct.pack(">I", 0x80003000)
    main = next(die for die in unit.root.children if die.get(AT_NAME) == "main")
    assert main.form(AT_HIGH_PC) == FORM_DATA4 and main.get(AT_LOW_PC) == 0x80001000
    debug = sections("mips32", 0x80000000, GRAPH_SYMBOLS, GRAPH)
    summary = summary_of(debug, little=False)
    split = next(f for f in summary.functions if f.name == "split")
    assert split.ranges[0] == (0x80001100, 0x80001110)


def test_summary_of_written_unit():
    summary = summary_of(sections())
    assert summary.types == normalize_types(TYPES)
    functions = {f.name: (f.low_pc, f.size, f.type_name) for f in summary.functions}
    assert functions == {"main": (0x401000, 0x40, "int"), "init": (0x401040, 0x10, None),
                         "stub": (0x401050, 0, "char*"), "blank": (0x401060, 0, None)}
    variables = {v.name: (v.address, v.type_name) for v in summary.variables}
    assert variables == {"counter": (0x403000, "int"), "buffer": (0x403008, "void*")}


def test_unresolved_type_references_are_dropped():
    symbols = [Symbol("f", 0x10, 4, FUNC, "missing"), Symbol("v", 0x20, 4, OBJECT, "missing")]
    pointer = TypeInfo("ghost*", 8, TypeEncoding.POINTER, "ghost")
    (unit,) = parsed("x86_64", 0, symbols, [pointer])
    names = [(die.tag, die.get(AT_NAME), die.has(AT_TYPE)) for die in unit.root.children]
    assert names == [(TAG_POINTER, "ghost*", False), (TAG_SUBPROGRAM, "f", False)]


def test_types_with_missing_hard_dependencies_are_left_out():
    types = [INT, TypeInfo("ghost[2]", 0, TypeEncoding.ARRAY, "ghost", count=2),
             TypeInfo("ghost[2]*", 8, TypeEncoding.POINTER, "ghost[2]"),
             TypeInfo("int(ghost)", 0, TypeEncoding.FUNCTION, "int", params=("ghost",)),
             TypeInfo("struct s", 8, TypeEncoding.STRUCT, members=(Member("a", 0, "int"), Member("b", 4, "ghost"))),
             TypeInfo("alias", 0, TypeEncoding.TYPEDEF, "ghost")]
    symbols = [Symbol("f", 0x10, 4, FUNC, "int", params=(Parameter("p", "ghost"), Parameter(None, "int")))]
    (unit,) = parsed("x86_64", 0, symbols, types)
    root = unit.root
    tags = sorted((die.tag, die.get(AT_NAME)) for die in root.children if die.tag != TAG_SUBPROGRAM)
    assert tags == sorted([(TAG_BASE_TYPE, "int"), (TAG_POINTER, "ghost[2]*"), (TAG_STRUCT, "s"),
                           (TAG_TYPEDEF, "alias")])
    struct_die = next(die for die in root.children if die.tag == TAG_STRUCT)
    assert [member.get(AT_NAME) for member in struct_die.children] == ["a"]
    function = next(die for die in root.children if die.tag == TAG_SUBPROGRAM)
    first, second = function.children
    assert first.get(AT_NAME) == "p" and not first.has(AT_TYPE)
    assert not second.has(AT_NAME) and second.has(AT_TYPE)


def test_self_referencing_pointer_type():
    looping = TypeInfo("node*", 8, TypeEncoding.POINTER, "node*")
    (unit,) = parsed("x86_64", 0, [], [looping])
    (die,) = unit.root.children
    assert die.get(AT_TYPE) == die.offset and die.get(AT_NAME) == "node*"  # not the canonical name, so kept
    assert summary_of(sections("x86_64", 0, [], [looping])).types == (looping,)


def test_compile_unit_without_functions():
    (unit,) = parsed("x86", 0, [Symbol("v", 8, 4, OBJECT, "int")], [INT])
    assert (unit.root.get(AT_LOW_PC), unit.root.get(AT_HIGH_PC)) == (0, 0)
    empty = sections("x86", 0, [], [])
    (unit,) = parse_debug_info(empty.info, empty.abbrev, debug_str=empty.strings)
    assert unit.root.children == ()


def test_write_dwarf_embeds_sections_in_the_symbol_file():
    data = write_dwarf(SYMBOLS, TYPES, "x86_64", 0x400000)
    image = read_elf(data)
    assert [s.name for s in image.sections] == ["", ".text", ".data", ".debug_abbrev", ".debug_info", ".debug_str",
                                               ".symtab", ".strtab", ".shstrtab"]
    debug = sections()
    assert image.section(".debug_abbrev").data == debug.abbrev
    assert image.section(".debug_info").data == debug.info
    strings = image.section(".debug_str")
    assert strings.data == debug.strings and (strings.flags, strings.entsize) == (0x30, 1)
    assert image.section(".debug_info").flags == 0 and image.section(".debug_info").sh_type == 1
    assert write_dwarf(list(reversed(SYMBOLS)), list(reversed(TYPES)), "x86_64", 0x400000) == data
    split = read_elf(write_dwarf(GRAPH_SYMBOLS, GRAPH, "x86_64", 0x400000))
    assert split.section(".debug_ranges") is not None


def test_64_bit_dwarf_fallback(monkeypatch):
    monkeypatch.setattr(dwarf_writer, "_MAX_UNIT_LENGTH", 120)
    debug = sections("x86_64", 0x400000, GRAPH_SYMBOLS, GRAPH)
    assert debug.offset_size == 8 and debug.info[:4] == b"\xff\xff\xff\xff"
    (unit,) = parse_debug_info(debug.info, debug.abbrev, debug_str=debug.strings)
    assert unit.offset_size == 8
    table = parse_abbrev_table(debug.abbrev)
    assert all(spec.form != FORM_REF4 for decl in table.values() for spec in decl.attrs)
    assert any(spec.form == FORM_REF8 for decl in table.values() for spec in decl.attrs)
    monkeypatch.setattr(dwarf_writer, "_MAX_UNIT_LENGTH", dwarf_writer._MAX_UNIT_LENGTH)
    small = summary_of(sections("x86_64", 0x400000, GRAPH_SYMBOLS, GRAPH))
    assert summarize_units([unit], ranges=debug.ranges) == small  # the same information either way


def test_writer_errors(monkeypatch):
    with pytest.raises(ExportError, match="does not fit"):
        write_dwarf([Symbol("far", 1 << 32)], [], "x86")
    with pytest.raises(ExportError):
        build_debug_info(normalize_symbols(SYMBOLS), normalize_types(TYPES), "x86", -5)
    with pytest.raises(ExportError, match="length"):
        build_debug_info((Symbol("f", 0, 1 << 32),), (), "x86", 0)
    with pytest.raises(ExportError, match="variable"):
        build_debug_info((Symbol("v", 1 << 32, 0, OBJECT, "int"),), (INT,), "x86", 0)
    with pytest.raises(ExportError, match="code range"):
        build_debug_info((Symbol("f", 0xFFFFFFF0, 0, FUNC, ranges=((0xFFFFFFF0, 0xFFFFFFF8),
                                                                 (0xFFFFFFFC, (1 << 32) + 4))),), (), "x86", 0)
    with pytest.raises(ExportError, match="conflicting"):
        write_dwarf(SYMBOLS, [INT, TypeInfo("int", 8, TypeEncoding.SIGNED)], "x86")
    monkeypatch.setattr(dwarf_writer, "_MAX_UNIT_LENGTH", 120)
    monkeypatch.setattr(dwarf_writer, "_MAX_UNIT_LENGTH_64", 120)
    with pytest.raises(ExportError, match="size limit"):
        write_dwarf(SYMBOLS, TYPES, "x86_64")
    monkeypatch.setattr(dwarf_writer, "_MAX_UNIT_LENGTH", 40)
    monkeypatch.setattr(dwarf_writer, "_MAX_UNIT_LENGTH_64", 40)
    with pytest.raises(ExportError, match="size limit"):
        write_dwarf([Symbol("x", 0)], [], "x86_64")  # the DIEs fit, the finished unit does not


def test_32_bit_offsets_overflow_into_64_bit_format(monkeypatch):
    original = dwarf_writer._Encoder.__init__

    def tiny_offsets(self, spec, offset_size, limit):
        original(self, spec, offset_size, limit)
        if offset_size == 4:
            self.offset_limit = 8  # pretend .debug_str grew past 4 GiB
    monkeypatch.setattr(dwarf_writer._Encoder, "__init__", tiny_offsets)
    assert sections().offset_size == 8


# -- reader: forms, headers and malformed input --------------------------------------------------------------


def unit_bytes(body: bytes, *, version: int = 4, address_size: int = 8, abbrev_offset: int = 0,
               dwarf64: bool = False, little: bool = True, header_extra: bytes = b"", unit_type: int = 1) -> bytes:
    order = "<" if little else ">"
    offset_format = "Q" if dwarf64 else "I"
    if version >= 5:
        header = struct.pack(order + "HBB" + offset_format, version, unit_type, address_size, abbrev_offset)
    else:
        header = struct.pack(order + "H" + offset_format + "B", version, abbrev_offset, address_size)
    content = header + header_extra + body
    if dwarf64:
        return struct.pack(order + "IQ", 0xFFFFFFFF, len(content)) + content
    return struct.pack(order + "I", len(content)) + content


def single_die_abbrev(forms, *, tag: int = TAG_VARIABLE, children: bool = False, implicit: int = -7) -> bytes:
    out = bytearray(encode_uleb128(1) + encode_uleb128(tag) + bytes([1 if children else 0]))
    for index, form in enumerate(forms, 1):
        out += encode_uleb128(index) + encode_uleb128(form)
        if form == 0x21:
            out += encode_sleb128(implicit)
    out += b"\x00\x00\x00"
    return bytes(out)


ALL_FORMS = [
    (0x01, struct.pack("<Q", 0x1122334455667788), 0x1122334455667788),  # addr
    (0x03, b"\x02\x00ab", b"ab"),  # block2
    (0x04, b"\x01\x00\x00\x00z", b"z"),  # block4
    (0x05, b"\x34\x12", 0x1234),  # data2
    (0x06, b"\x78\x56\x34\x12", 0x12345678),  # data4
    (0x07, struct.pack("<Q", 7), 7),  # data8
    (0x08, b"text\x00", "text"),  # string
    (0x09, b"\x03xyz", b"xyz"),  # block
    (0x0A, b"\x01q", b"q"),  # block1
    (0x0B, b"\x7f", 0x7F),  # data1
    (0x0C, b"\x01", 1),  # flag
    (0x0D, b"\x7e", -2),  # sdata
    (0x0E, struct.pack("<I", 1), "debug"),  # strp, resolved against .debug_str
    (0x0F, b"\xe5\x8e\x26", 624485),  # udata
    (0x10, struct.pack("<I", 0x40), 0x40),  # ref_addr (DWARF 3+: offset size)
    (0x11, b"\x05", 5),  # ref1 (unit offset 0)
    (0x12, b"\x06\x00", 6),  # ref2
    (0x13, struct.pack("<I", 7), 7),  # ref4
    (0x14, struct.pack("<Q", 8), 8),  # ref8
    (0x15, b"\x09", 9),  # ref_udata
    (0x16, bytes([0x05]) + b"\xcd\xab", 0xABCD),  # indirect -> data2
    (0x17, struct.pack("<I", 0x99), 0x99),  # sec_offset
    (0x18, b"\x02\x03\x04", b"\x03\x04"),  # exprloc
    (0x19, b"", True),  # flag_present
    (0x1A, b"\x0a", 10),  # strx
    (0x1B, b"\x0b", 11),  # addrx
    (0x1C, struct.pack("<I", 12), 12),  # ref_sup4
    (0x1D, struct.pack("<I", 13), 13),  # strp_sup
    (0x1E, bytes(range(16)), bytes(range(16))),  # data16
    (0x1F, struct.pack("<I", 14), 14),  # line_strp
    (0x20, struct.pack("<Q", 15), 15),  # ref_sig8
    (0x21, b"", -7),  # implicit_const
    (0x22, b"\x10", 16),  # loclistx
    (0x23, b"\x11", 17),  # rnglistx
    (0x24, struct.pack("<Q", 18), 18),  # ref_sup8
    (0x25, b"\x13", 19),  # strx1
    (0x26, b"\x14\x00", 20),  # strx2
    (0x27, b"\x15\x00\x00", 21),  # strx3
    (0x28, struct.pack("<I", 22), 22),  # strx4
    (0x29, b"\x17", 23),  # addrx1
    (0x2A, b"\x18\x00", 24),  # addrx2
    (0x2B, b"\x19\x00\x00", 25),  # addrx3
    (0x2C, struct.pack("<I", 26), 26),  # addrx4
    (0x1F01, b"\x1b", 27),  # GNU_addr_index
    (0x1F02, b"\x1c", 28),  # GNU_str_index
    (0x1F20, struct.pack("<I", 29), 29),  # GNU_ref_alt
    (0x1F21, struct.pack("<I", 30), 30),  # GNU_strp_alt
]


def test_reader_decodes_every_attribute_form():
    abbrev = single_die_abbrev([form for form, _, _ in ALL_FORMS])
    info = unit_bytes(b"\x01" + b"".join(data for _, data, _ in ALL_FORMS))
    (unit,) = parse_debug_info(info, abbrev, debug_str=b"\x00debug\x00")
    (die,) = unit.dies
    assert [attr.value for attr in die.attrs] == [value for _, _, value in ALL_FORMS]
    assert [attr.form for attr in die.attrs][20] == 0x05  # the indirect attribute reports its real form
    unresolved = parse_debug_info(info, abbrev)[0].dies[0]
    assert unresolved.attrs[12].value == 1  # strp without .debug_str stays an offset


def test_unit_relative_references_add_the_unit_offset():
    abbrev = single_die_abbrev([0x13])
    first = unit_bytes(b"\x01" + struct.pack("<I", 3))
    (_, second) = parse_debug_info(first + first, abbrev)
    assert second.offset == len(first)
    assert second.dies[0].get(1) == len(first) + 3


def test_dwarf_versions_and_header_layouts():
    abbrev = single_die_abbrev([0x10, 0x17])
    body = b"\x01" + struct.pack("<I", 0x10) + struct.pack("<I", 0x20)
    (v4,) = parse_debug_info(unit_bytes(body, version=4), abbrev)
    assert [a.value for a in v4.dies[0].attrs] == [0x10, 0x20]
    v2_body = b"\x01" + struct.pack("<Q", 0x10) + struct.pack("<I", 0x20)  # ref_addr is address-sized
    (v2,) = parse_debug_info(unit_bytes(v2_body, version=2), abbrev)
    assert v2.version == 2 and v2.dies[0].get(1) == 0x10
    v64_body = b"\x01" + struct.pack("<Q", 0x10) + struct.pack("<Q", 0x20)
    (v64,) = parse_debug_info(unit_bytes(v64_body, dwarf64=True), abbrev)
    assert v64.offset_size == 8 and [a.value for a in v64.dies[0].attrs] == [0x10, 0x20]
    (v5,) = parse_debug_info(unit_bytes(body, version=5), abbrev)
    assert (v5.version, v5.unit_type) == (5, 1)
    (partial,) = parse_debug_info(unit_bytes(body, version=5, unit_type=3), abbrev)
    assert partial.unit_type == 3
    (skeleton,) = parse_debug_info(unit_bytes(body, version=5, unit_type=4, header_extra=bytes(8)), abbrev)
    assert skeleton.unit_type == 4 and skeleton.dies[0].get(2) == 0x20
    (type_unit,) = parse_debug_info(unit_bytes(body, version=5, unit_type=2, header_extra=bytes(12)), abbrev)
    assert type_unit.dies[0].get(1) == 0x10
    (big,) = parse_debug_info(unit_bytes(b"\x01" + struct.pack(">II", 1, 2), little=False), abbrev,
                              little_endian=False)
    assert [a.value for a in big.dies[0].attrs] == [1, 2]


@pytest.mark.parametrize(
    "info, message",
    [
        (struct.pack("<I", 0xFFFFFFF0) + bytes(16), "reserved unit length"),
        (struct.pack("<I", 100) + bytes(8), "past the end"),
        (struct.pack("<IQ", 0xFFFFFFFF, 1 << 40), "past the end"),
        (b"\x05\x00", "truncated"),
        (unit_bytes(b"\x01", version=1), "unsupported DWARF version"),
        (unit_bytes(b"\x01", version=6), "unsupported DWARF version"),
        (unit_bytes(b"\x01", version=5, unit_type=9), "unknown unit type"),
        (unit_bytes(b"\x01", address_size=3), "unsupported address size"),
        (unit_bytes(b"\x01", abbrev_offset=500), "outside .debug_abbrev"),
        (unit_bytes(b"\x02"), "unknown abbreviation code 2"),
        (unit_bytes(b"\x01\xff"), "truncated"),
    ],
)
def test_reader_rejects_malformed_units(info, message):
    with pytest.raises(ParseError, match=message):
        parse_debug_info(info, single_die_abbrev([FORM_DATA2]))


def test_reader_form_errors():
    with pytest.raises(ParseError, match="unsupported attribute form 0x7f"):
        parse_debug_info(unit_bytes(b"\x01\x00"), single_die_abbrev([0x7F]))
    chain = b"\x01" + bytes([FORM_INDIRECT] * 5) + bytes([FORM_DATA1, 0])
    with pytest.raises(ParseError, match="indirect chain"):
        parse_debug_info(unit_bytes(chain), single_die_abbrev([FORM_INDIRECT]))
    sneaky = b"\x01" + bytes([0x21])
    with pytest.raises(ParseError, match="implicit_const"):
        parse_debug_info(unit_bytes(sneaky), single_die_abbrev([FORM_INDIRECT]))
    with pytest.raises(ParseError, match="truncated"):
        parse_debug_info(unit_bytes(b"\x01\x10"), single_die_abbrev([0x09]))
    with pytest.raises(ParseError, match="unterminated"):
        parse_debug_info(unit_bytes(b"\x01abc"), single_die_abbrev([FORM_STRING]))
    with pytest.raises(ParseError, match="outside its string table"):
        parse_debug_info(unit_bytes(b"\x01" + struct.pack("<I", 9)), single_die_abbrev([0x0E]), debug_str=b"\x00")


def test_reader_tree_tolerance_and_caps(monkeypatch):
    nested = single_die_abbrev([], tag=TAG_COMPILE_UNIT, children=True)
    (unit,) = parse_debug_info(unit_bytes(b"\x01\x01\x01"), nested)  # three opens, no closing nulls
    assert len(unit.dies) == 1 and len(unit.root.children) == 1 and len(unit.root.children[0].children) == 1
    (padded,) = parse_debug_info(unit_bytes(b"\x00\x00\x01\x00\x00"), nested)
    assert len(padded.dies) == 1 and padded.dies[0].children == ()
    (siblings,) = parse_debug_info(unit_bytes(b"\x01\x00\x01\x00"), nested)
    assert len(siblings.dies) == 2
    monkeypatch.setattr(dwarf_reader, "MAX_DIE_DEPTH", 3)
    with pytest.raises(ParseError, match="nested deeper than 3"):
        parse_debug_info(unit_bytes(b"\x01" * 4), nested)
    monkeypatch.setattr(dwarf_reader, "MAX_DIES", 5)
    flat = single_die_abbrev([])
    with pytest.raises(ParseError, match="more than 5 DIEs"):
        parse_debug_info(unit_bytes(b"\x01" * 3) * 2, flat)
    monkeypatch.setattr(dwarf_reader, "MAX_UNITS", 2)
    with pytest.raises(ParseError, match="more than 2 units"):
        parse_debug_info(unit_bytes(b"\x01") * 3, flat)


def test_abbreviation_specs_are_stored_once():
    """65536 decls x 256 (DW_AT_name, data1) specs used to cost ~32 bytes of memory per input byte."""
    import tracemalloc

    decl = bytes([0x24, 0]) + bytes([0x03, 0x0B]) * 256 + b"\x00\x00"
    abbrev = b"".join(encode_uleb128(code) + decl for code in range(1, 2049)) + b"\x00"
    tracemalloc.start()
    try:
        table = parse_abbrev_table(abbrev)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert len(table) == 2048 and all(len(item.attrs) == 256 for item in table.values())
    assert table[1].attrs[0] == AttrSpec(0x03, 0x0B) and table[1].attrs[0] is table[2048].attrs[255]
    assert peak < 3 * len(abbrev)  # was over 30x the input


def test_distinct_abbreviation_specs_are_budgeted(monkeypatch):
    monkeypatch.setattr(dwarf_reader, "MAX_SHARED_SPECS", 64)
    decl = bytes([0x24, 0]) + b"".join(encode_uleb128(name) + b"\x0b" for name in range(1, 100)) + b"\x00\x00"
    with pytest.raises(ParseError, match="safety budget"):
        parse_abbrev_table(b"\x01" + decl + b"\x00")
    with pytest.raises(ParseError, match="safety budget"):
        parse_debug_info(unit_bytes(b"\x01"), b"\x01" + decl + b"\x00")


def test_die_count_is_budgeted_by_input_size():
    """A stream of 1-byte attribute-less DIEs cost ~400 bytes of memory per input byte, up to 4.5M DIEs."""
    flat = single_die_abbrev([], tag=0x24)
    count = 200_000  # far below MAX_DIES, but more than one DIE per DIE_FACTOR bytes plus the slack
    assert count < dwarf_reader.MAX_DIES
    with pytest.raises(ParseError, match="DIEs"):
        parse_debug_info(unit_bytes(b"\x01" * count), flat)
    limit = len(unit_bytes(b"")) // dwarf_reader.DIE_FACTOR + dwarf_reader.BUDGET_SLACK
    (unit,) = parse_debug_info(unit_bytes(b"\x01" * (limit - 1000)), flat)  # within the slack: still accepted
    assert len(unit.dies) == limit - 1000


def test_reader_budget_for_zero_sized_attributes(monkeypatch):
    wide = single_die_abbrev([FORM_FLAG_PRESENT] * 256)  # 256 attributes that occupy no bytes
    (unit,) = parse_debug_info(unit_bytes(b"\x01" * 2), wide)  # within the fixed slack
    assert len(unit.dies) == 2 and len(unit.dies[0].attrs) == 256
    # Zero-size attributes are shared objects, not one allocation per attribute and DIE.
    assert unit.dies[0].attrs[0] is unit.dies[1].attrs[0]
    assert all(first is second for first, second in zip(unit.dies[0].attrs, unit.dies[1].attrs))
    assert all(attr.value is True for die in unit.dies for attr in die.attrs)
    assert len({id(attr) for attr in unit.dies[0].attrs}) == 256  # one object per attribute name
    constants = single_die_abbrev([0x21, FORM_DATA1, 0x21], implicit=-7)  # implicit_const, data1, implicit_const
    (unit,) = parse_debug_info(unit_bytes(b"\x01\x05\x01\x06"), constants)
    first, second = unit.dies
    assert first.attrs[0] is second.attrs[0] and first.attrs[2] is second.attrs[2]
    assert [attr.value for attr in first.attrs] == [-7, 5, -7] and [attr.value for attr in second.attrs] == [-7, 6, -7]
    assert first.attrs[1] is not second.attrs[1]  # values read from the input are not shared
    monkeypatch.setattr(dwarf_reader, "BUDGET_SLACK", 0)
    with pytest.raises(ParseError, match="DIE attributes exceed the safety budget"):
        parse_debug_info(unit_bytes(b"\x01" * 1000), wide)


def test_reader_budget_for_shared_strp_strings(monkeypatch):
    monkeypatch.setattr(dwarf_reader, "BUDGET_SLACK", 0)
    strings = b"\x00" + b"S" * 60000 + b"\x00"
    abbrev = single_die_abbrev([0x0E])
    shared = parse_debug_info(unit_bytes(b"".join(b"\x01" + struct.pack("<I", 1) for _ in range(100))), abbrev,
                              debug_str=strings)
    values = [die.attrs[0].value for die in shared[0].dies]
    assert len(values) == 100 and all(value is values[0] for value in values)  # decoded once
    distinct = b"".join(b"\x01" + struct.pack("<I", offset) for offset in range(1, 101))
    with pytest.raises(ParseError, match="DW_FORM_strp strings exceed the safety budget"):
        parse_debug_info(unit_bytes(distinct), abbrev, debug_str=strings)


def test_reader_budget_for_overlapping_abbreviation_tables(monkeypatch):
    monkeypatch.setattr(dwarf_reader, "BUDGET_SLACK", 0)
    declarations = b"".join(encode_uleb128(code) + bytes([TAG_BASE_TYPE, 0, 0, 0]) for code in range(1, 501))
    abbrev = declarations + b"\x00"
    starts = [len(b"".join(encode_uleb128(code) + bytes([TAG_BASE_TYPE, 0, 0, 0]) for code in range(1, first)))
              for first in range(1, 501)]
    assert len(parse_debug_info(unit_bytes(b"") * 3, abbrev)) == 3  # one shared table: scanned once
    with pytest.raises(ParseError, match="abbreviation table bytes exceed the safety budget"):
        parse_debug_info(b"".join(unit_bytes(b"", abbrev_offset=start) for start in starts), abbrev)


def test_reader_input_types():
    abbrev, info = hand_assembled_sections()
    assert parse_debug_info(bytearray(info), memoryview(abbrev)) == parse_debug_info(info, abbrev)
    with pytest.raises(TypeError):
        parse_debug_info("info", abbrev)
    with pytest.raises(TypeError):
        parse_debug_info(info, abbrev, debug_str="strings")
    with pytest.raises(TypeError):
        parse_abbrev_table("abbrev")
    with pytest.raises(TypeError):
        parse_abbrev_table(abbrev, 1.0)
    assert parse_debug_info(b"", abbrev) == ()


@pytest.mark.parametrize(
    "abbrev, message",
    [
        (b"\x01\x11\x01\x03\x08\x00\x00\x01\x24\x00\x00\x00\x00", "duplicate abbreviation code 1"),
        (b"\x01\x00\x00\x00\x00\x00", "tag 0"),
        (b"\x01\x11\x02\x00\x00\x00", "DW_CHILDREN value 2"),
        (b"\x01\x11\x00\x03\x00\x00", "malformed attribute"),
        (b"\x01\x11\x00\x00\x08\x00", "malformed attribute"),
        (b"\x01\x11\x00\x03\x08", "truncated"),
        (b"\x01\x11", "truncated"),
        (b"\x01\x11\x00\x01\x21", "truncated"),
    ],
)
def test_abbrev_table_errors(abbrev, message):
    with pytest.raises(ParseError, match=message):
        parse_abbrev_table(abbrev)


def test_abbrev_table_offsets_caps_and_end_of_data(monkeypatch):
    table = sections().abbrev
    assert parse_abbrev_table(table[:-1]) == parse_abbrev_table(table)  # no terminating 0 at EOF
    assert parse_abbrev_table(b"\xff" + b"\x01\x24\x00\x00\x00\x00", 1)[1].tag == TAG_BASE_TYPE
    assert parse_abbrev_table(table, len(table)) == {}
    with pytest.raises(ParseError, match="outside"):
        parse_abbrev_table(table, len(table) + 1)
    with pytest.raises(ParseError, match="outside"):
        parse_abbrev_table(table, -1)
    implicit = parse_abbrev_table(b"\x01\x34\x00\x05\x21\x7e\x00\x00\x00")
    assert implicit[1].attrs == (AttrSpec(5, 0x21, -2),)
    monkeypatch.setattr(dwarf_reader, "MAX_ABBREV_DECLS", 3)
    with pytest.raises(ParseError, match="more than 3 abbreviations"):
        parse_abbrev_table(table)
    monkeypatch.setattr(dwarf_reader, "MAX_ABBREV_ATTRS", 2)
    with pytest.raises(ParseError, match="more than 2 attributes"):
        parse_abbrev_table(table)


# -- summary edge cases ----------------------------------------------------------------------------------------


def custom_unit(abbrev_specs, body: bytes, address_size: int = 8) -> CompileUnit:
    out = bytearray()
    for code, tag, children, attributes in abbrev_specs:
        out += encode_uleb128(code) + encode_uleb128(tag) + bytes([1 if children else 0])
        for name, form in attributes:
            out += encode_uleb128(name) + encode_uleb128(form)
        out += b"\x00\x00"
    out += b"\x00"
    (unit,) = parse_debug_info(unit_bytes(body, address_size=address_size), bytes(out))
    return unit


def test_summary_synthesises_names_and_ignores_unusable_entries():
    specs = [
        (1, TAG_COMPILE_UNIT, True, ()),
        (2, TAG_BASE_TYPE, False, ((AT_NAME, FORM_STRING), (AT_ENCODING, FORM_DATA1), (AT_BYTE_SIZE, FORM_DATA1))),
        (3, TAG_POINTER, False, ((AT_TYPE, FORM_REF4),)),
        (4, TAG_POINTER, False, ()),
        (5, TAG_SUBPROGRAM, False, ((AT_NAME, FORM_STRING), (AT_LOW_PC, FORM_ADDR), (AT_HIGH_PC, FORM_ADDR),
                                    (AT_TYPE, FORM_REF4))),
        (6, TAG_SUBPROGRAM, False, ((AT_NAME, FORM_STRING), (AT_LOW_PC, 0x1B))),  # addrx low_pc: skipped
        (7, TAG_VARIABLE, False, ((AT_NAME, FORM_STRING), (AT_LOCATION, FORM_EXPRLOC), (AT_TYPE, FORM_REF4))),
        (8, TAG_TYPEDEF, False, ((AT_NAME, FORM_STRING), (AT_TYPE, FORM_REF4))),
        (9, TAG_BASE_TYPE, False, ((AT_NAME, FORM_STRING), (AT_ENCODING, FORM_DATA1))),  # no size: skipped
        (10, TAG_SUBPROGRAM, False, ((AT_LOW_PC, FORM_ADDR),)),  # unnamed: skipped
    ]
    header = 11
    cu = b"\x01"
    int_die = b"\x02int\x00\x05\x04"
    int_offset = header + len(cu)
    pointer_offset = int_offset + len(int_die)
    pointer = b"\x03" + struct.pack("<I", int_offset)
    pointer_pointer_offset = pointer_offset + len(pointer)
    pointer_pointer = b"\x03" + struct.pack("<I", pointer_offset)
    void_pointer_offset = pointer_pointer_offset + len(pointer_pointer)
    void_pointer = b"\x04"
    cycle_offset = void_pointer_offset + len(void_pointer)
    cycle = b"\x03" + struct.pack("<I", cycle_offset)
    typedef_offset = cycle_offset + len(cycle)
    typedef = b"\x08size_t\x00" + struct.pack("<I", int_offset)
    function_high = b"\x05f\x00" + struct.pack("<QQI", 0x100, 0x180, pointer_pointer_offset)
    function_backwards = b"\x05g\x00" + struct.pack("<QQI", 0x200, 0x100, typedef_offset)
    addrx = b"\x06h\x00\x01"
    variable = b"\x07v\x00\x09\x03" + struct.pack("<Q", 0x5000) + struct.pack("<I", void_pointer_offset)
    variable_cycle = b"\x07w\x00\x09\x03" + struct.pack("<Q", 0x5008) + struct.pack("<I", cycle_offset)
    bad_location = b"\x07x\x00\x02\x91\x10" + struct.pack("<I", int_offset)  # DW_OP_fbreg: skipped
    sizeless = b"\x09odd\x00\x05"
    unnamed = b"\x0a" + struct.pack("<Q", 0x300)
    body = (cu + int_die + pointer + pointer_pointer + void_pointer + cycle + typedef + function_high
            + function_backwards + addrx + variable + variable_cycle + bad_location + sizeless + unnamed + b"\x00")
    summary = summarize_units([custom_unit(specs, body)])
    assert summary.types == (
        TypeInfo("int", 4, TypeEncoding.SIGNED),
        TypeInfo("int*", 8, TypeEncoding.POINTER, "int"),
        TypeInfo("int**", 8, TypeEncoding.POINTER, "int*"),
        TypeInfo("size_t", 0, TypeEncoding.TYPEDEF, "int"),
        TypeInfo("void*", 8, TypeEncoding.POINTER),
    )
    assert [(f.name, f.low_pc, f.size, f.type_name) for f in summary.functions] == [
        ("f", 0x100, 0x80, "int**"), ("g", 0x200, 0, "size_t")]
    assert [(v.name, v.address, v.type_name) for v in summary.variables] == [("v", 0x5000, "void*"),
                                                                             ("w", 0x5008, None)]


def test_summary_gives_up_on_very_long_unnamed_pointer_chains():
    specs = [(1, TAG_COMPILE_UNIT, True, ()),
             (2, TAG_BASE_TYPE, False, ((AT_NAME, FORM_STRING), (AT_ENCODING, FORM_DATA1), (AT_BYTE_SIZE, FORM_DATA1))),
             (3, TAG_POINTER, False, ((AT_TYPE, FORM_REF4),))]
    body = bytearray(b"\x01" + b"\x02int\x00\x05\x04")
    previous = 12  # offset of the base type
    for _ in range(dwarf_reader.MAX_POINTER_CHAIN + 2):
        offset = 11 + len(body)
        body += b"\x03" + struct.pack("<I", previous)
        previous = offset
    body += b"\x00"
    summary = summarize_units([custom_unit(specs, bytes(body))])
    names = [info.name for info in summary.types]
    assert "int" + "*" * dwarf_reader.MAX_POINTER_CHAIN in names
    assert len(names) == dwarf_reader.MAX_POINTER_CHAIN + 1  # int plus the nameable pointers


def test_summary_shares_synthesised_names_and_rejects_oversized_ones():
    specs = [(1, TAG_COMPILE_UNIT, True, ()),
             (2, TAG_BASE_TYPE, False, ((AT_NAME, FORM_STRING), (AT_ENCODING, FORM_DATA1), (AT_BYTE_SIZE, FORM_DATA1))),
             (3, TAG_POINTER, False, ((AT_TYPE, FORM_REF4),)),
             (4, TAG_SUBPROGRAM, False, ((AT_NAME, FORM_STRING), (AT_LOW_PC, FORM_ADDR), (AT_TYPE, FORM_STRING)))]
    body = bytearray(b"\x01" + b"\x02int\x00\x05\x04")
    for _ in range(3):
        body += b"\x03" + struct.pack("<I", 12)  # three unnamed pointers to int
    huge_offset = 11 + len(body)
    body += b"\x02" + b"L" * 20000 + b"\x00\x05\x04"  # base type name over MAX_NAME_BYTES
    body += b"\x03" + struct.pack("<I", huge_offset)
    body += b"\x04f\x00" + struct.pack("<Q", 0x100) + b"int\x00"  # DW_AT_type in a non-reference form
    body += b"\x00"
    summary = summarize_units([custom_unit(specs, bytes(body))])
    assert summary.types == (TypeInfo("int", 4, TypeEncoding.SIGNED), TypeInfo("int*", 8, TypeEncoding.POINTER, "int"))
    assert summary.functions == (dwarf_reader.DwarfFunction("f", 0x100, 0, None),)


def test_summary_validates_types_and_input():
    specs = [(1, TAG_COMPILE_UNIT, True, ()),
             (2, TAG_BASE_TYPE, False, ((AT_NAME, FORM_STRING), (AT_ENCODING, FORM_DATA1), (AT_BYTE_SIZE, FORM_DATA2))),
             (3, TAG_POINTER, False, ((AT_NAME, FORM_STRING), (AT_BYTE_SIZE, FORM_DATA2), (AT_TYPE, FORM_REF4)))]
    big = b"\x02huge\x00\x05" + struct.pack("<H", 300)  # size over 255: skipped
    unknown = b"\x02cplx\x00\x03" + struct.pack("<H", 8)  # DW_ATE_complex_float: unsupported
    duplicate = b"\x02huge\x00\x07" + struct.pack("<H", 4)  # same name, later: first valid wins
    pointer = b"\x03p\x00" + struct.pack("<HI", 8, 11 + 1)  # points at the oversized type
    unit = custom_unit(specs, b"\x01" + big + unknown + duplicate + pointer + b"\x00")
    summary = summarize_units([unit])
    assert summary.types == (TypeInfo("huge", 4, TypeEncoding.UNSIGNED), TypeInfo("p", 8, TypeEncoding.POINTER, "huge"))
    assert summarize_units(iter([unit])) == summary
    with pytest.raises(TypeError):
        summarize_units(b"units")
    with pytest.raises(TypeError):
        summarize_units([object()])


# -- code at the very top of the address space ---------------------------------------------------------------


def test_code_ending_at_the_top_of_the_address_space():
    """A range ending at 2**32 cannot be written as a DWARF address; it used to leak OverflowError."""
    from symbol_exporter.core.symbol_reader import read_symbol_file

    symbols = [Symbol("top", 0xFFFFFFF0, 0x10), Symbol("below", 0xFFF00000, 0x10)]  # two compile-unit ranges
    data = write_dwarf(symbols, [], "x86", 0)
    result = read_symbol_file(data)
    assert [(s.name, s.addr, s.size) for s in result.symbols] == [("below", 0xFFF00000, 0x10),
                                                                 ("top", 0xFFFFFFF0, 0x10)]
    summary = summary_of(debug_sections(symbols, [], "x86", 0))
    assert sorted((f.name, f.low_pc, f.size) for f in summary.functions) == [("below", 0xFFF00000, 0x10),
                                                                            ("top", 0xFFFFFFF0, 0x10)]
    split = [Symbol("split", 0xFFFFF000, 0x10, ranges=((0xFFF80000, 0xFFF80010), (0xFFFFF000, 1 << 32)))]
    (function,) = summary_of(debug_sections(split, [], "x86", 0)).functions
    assert sorted(function.ranges) == [(0xFFF80000, 0xFFF80010), (0xFFFFF000, 0xFFFFFFFF)]  # minus the last byte
    (symbol,) = [s for s in read_symbol_file(write_dwarf(split, [], "x86", 0)).symbols if s.name == "split"]
    assert symbol.ranges == ((0xFFF80000, 0xFFF80010), (0xFFFFF000, 0xFFFFFFFF))
