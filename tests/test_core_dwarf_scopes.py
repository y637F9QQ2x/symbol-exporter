"""DWARF scopes: qualified type names nested in namespaces and classes, and class members.

What LLDB needs to find ``ns::Cls`` by name (``image lookup -t ns::Cls``,
``expr sizeof(ns::Cls)``) is the compiler layout: the type entry named ``Cls``
inside ``DW_TAG_namespace ns``, and a method's or static member's scope being
that class entry itself (a declaration in the class, the definition at unit
level with ``DW_AT_specification``) instead of a ``DW_TAG_namespace Cls``.
"""

from __future__ import annotations

import struct

import pytest

from symbol_exporter.core.dwarf_reader import parse_debug_info, summarize_units
from symbol_exporter.core.dwarf_writer import debug_sections, write_dwarf
from symbol_exporter.core.models import (
    MAX_SCOPE_DEPTH,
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
from symbol_exporter.core.symbol_reader import read_symbol_file

FUNC, OBJECT = SymbolKind.FUNC, SymbolKind.OBJECT
E = TypeEncoding

# DWARF 4 constants as literals (deliberately not imported from the package)
TAG_CLASS, TAG_ENUM, TAG_PARAMETER, TAG_MEMBER, TAG_STRUCT, TAG_TYPEDEF = 0x02, 0x04, 0x05, 0x0D, 0x13, 0x16
TAG_SUBPROGRAM, TAG_VARIABLE, TAG_NAMESPACE, TAG_BASE = 0x2E, 0x34, 0x39, 0x24
AT_LOCATION, AT_NAME, AT_LOW_PC, AT_ARTIFICIAL, AT_DECLARATION, AT_EXTERNAL = 0x02, 0x03, 0x11, 0x34, 0x3C, 0x3F
AT_SPECIFICATION, AT_TYPE, AT_LINKAGE_NAME, AT_PROTOTYPED = 0x47, 0x49, 0x6E, 0x27
BASE = 0x140000000

TYPES = [
    TypeInfo("int", 4, E.SIGNED),
    TypeInfo("class ns::Cls", 8, E.CLASS, members=(Member("a", 0, "int"), Member("inner", 4, "struct ns::Cls::Inner"))),
    TypeInfo("struct ns::Cls::Inner", 4, E.STRUCT, members=(Member("v", 0, "int"),)),
    TypeInfo("class ns::Cls*", 8, E.POINTER, "class ns::Cls"),
    TypeInfo("enum ns::Color", 4, E.ENUM, "int", enumerators=(Enumerator("RED", 0),)),
    TypeInfo("ns::handle_t", 0, E.TYPEDEF, "int"),
    TypeInfo("struct Outer", 4, E.STRUCT, members=(Member("x", 0, "int"),)),
]
SYMBOLS = [
    Symbol("_ZN2ns3Cls6methodEi", 0x1000, 0x20, FUNC, "int",
           params=(Parameter("this", "class ns::Cls*"), Parameter("x", "int")), scope=("ns", "Cls"),
           debug_name="method", linkage_name="_ZN2ns3Cls6methodEi"),
    Symbol("_ZN2ns3Cls6helperEv", 0x1040, 0x10, FUNC, params=(), variadic=False, noreturn=True, scope=("ns", "Cls"),
           debug_name="helper", linkage_name="_ZN2ns3Cls6helperEv", binding=SymbolBinding.LOCAL),
    Symbol("_ZN2ns3Cls5countE", 0x3000, 4, OBJECT, "int", scope=("ns", "Cls"), debug_name="count",
           linkage_name="_ZN2ns3Cls5countE"),
    Symbol("g_obj", 0x3010, 8, OBJECT, "class ns::Cls"),
    Symbol("g_color", 0x3020, 4, OBJECT, "enum ns::Color"),
    Symbol("g_handle", 0x3024, 4, OBJECT, "ns::handle_t"),
    Symbol("_ZN5Outer5Inner1fEv", 0x1100, 0x10, FUNC, params=(), scope=("Outer", "Inner"), debug_name="f",
           linkage_name="_ZN5Outer5Inner1fEv"),
    Symbol("_ZN2ns4freeEv", 0x1200, 0x10, FUNC, params=(), scope=("ns",), debug_name="free",
           linkage_name="_ZN2ns4freeEv"),
    Symbol("main", 0x1300, 0x10, FUNC, "int", params=()),
]


def units(symbols=SYMBOLS, types=TYPES):
    debug = debug_sections(symbols, types, "x86_64", BASE)
    return parse_debug_info(debug.info, debug.abbrev, little_endian=True, debug_str=debug.strings), debug


def children(die, tag=None, name=None):
    return [child for child in die.children if (tag is None or child.tag == tag)
            and (name is None or child.get(AT_NAME) == name)]


def only(items):
    assert len(items) == 1, items
    return items[0]


def test_qualified_types_are_declared_in_their_namespace_and_class():
    (unit,), _ = units()
    root = unit.root
    ns = only(children(root, TAG_NAMESPACE, "ns"))
    cls = only(children(ns, TAG_CLASS, "Cls"))  # DW_TAG_class_type named "Cls", not "ns::Cls" at unit level
    assert [child.get(AT_NAME) for child in children(cls, TAG_MEMBER) if not child.has(AT_DECLARATION)] == [
        "a", "inner"]
    inner = only(children(cls, TAG_STRUCT, "Inner"))  # a type nested in the class
    assert [child.get(AT_NAME) for child in inner.children] == ["v"]
    assert only(children(ns, TAG_ENUM, "Color")) and only(children(ns, TAG_TYPEDEF, "handle_t"))
    assert not children(cls, TAG_NAMESPACE) and not children(ns, TAG_NAMESPACE)  # no namespace "Cls"
    flat = {child.get(AT_NAME) for child in root.children}
    assert not any(isinstance(name, str) and "::" in name for name in flat)
    assert {"int", "Outer"} <= flat and only(children(ns, TAG_SUBPROGRAM, "free"))


def test_class_members_are_declared_in_the_class_and_defined_with_a_specification():
    (unit,), _ = units()
    root = unit.root
    cls = only(children(only(children(root, TAG_NAMESPACE, "ns")), TAG_CLASS, "Cls"))
    method = only(children(cls, TAG_SUBPROGRAM, "method"))
    assert method.has(AT_DECLARATION) and method.get(AT_LINKAGE_NAME) == "_ZN2ns3Cls6methodEi"
    assert method.has(AT_EXTERNAL) and method.has(AT_PROTOTYPED) and not method.has(AT_LOW_PC)
    this, x = children(method, TAG_PARAMETER)
    assert this.get(AT_NAME) == "this" and this.has(AT_ARTIFICIAL)  # an instance method
    assert x.get(AT_NAME) == "x" and not x.has(AT_ARTIFICIAL)
    helper = only(children(cls, TAG_SUBPROGRAM, "helper"))
    assert not helper.has(AT_EXTERNAL)  # a local symbol
    count = only([child for child in children(cls, TAG_MEMBER, "count")])
    assert count.has(AT_DECLARATION) and count.has(AT_EXTERNAL) and not count.has(AT_LOCATION)
    definitions = {child.get(AT_SPECIFICATION): child for child in root.children if child.has(AT_SPECIFICATION)}
    outer_f = only(children(only(children(only(children(root, TAG_STRUCT, "Outer")), TAG_STRUCT, "Inner")),
                            TAG_SUBPROGRAM, "f"))
    assert set(definitions) == {method.offset, helper.offset, count.offset, outer_f.offset}
    body = definitions[method.offset]
    assert body.tag == TAG_SUBPROGRAM and body.get(AT_LOW_PC) == BASE + 0x1000 and not body.has(AT_NAME)
    assert [child.get(AT_NAME) for child in children(body, TAG_PARAMETER)] == ["this", "x"]
    variable = definitions[count.offset]
    assert variable.tag == TAG_VARIABLE and variable.get(AT_LOCATION) == b"\x03" + struct.pack("<Q", BASE + 0x3000)


def test_scopes_below_a_class_without_a_known_type_become_class_declarations():
    (unit,), _ = units()
    outer = only(children(unit.root, TAG_STRUCT, "Outer"))
    inner = only(children(outer, TAG_STRUCT, "Inner"))  # only a class can be nested in a class
    assert inner.has(AT_DECLARATION) and only(children(inner, TAG_SUBPROGRAM, "f")).has(AT_DECLARATION)
    assert not children(outer, TAG_NAMESPACE)


def test_scoped_symbols_and_types_round_trip_through_the_reader():
    data = write_dwarf(SYMBOLS, TYPES, "x86_64", BASE)
    read = read_symbol_file(data, BASE)
    assert read.symbols == normalize_symbols(SYMBOLS)
    expected = normalize_types(TYPES + [TypeInfo("struct Outer::Inner", 0, E.STRUCT, declaration=True)])
    assert read.types == expected
    _, debug = units()
    summary = summarize_units(parse_debug_info(debug.info, debug.abbrev, debug_str=debug.strings))
    functions = {function.qualified_name: function for function in summary.functions}
    assert set(functions) == {"ns::Cls::method", "ns::Cls::helper", "Outer::Inner::f", "ns::free", "main"}
    assert functions["ns::Cls::method"].type_name == "int" and functions["ns::Cls::method"].external
    assert functions["ns::Cls::helper"].noreturn and functions["ns::Cls::helper"].params == ()
    assert not functions["ns::Cls::helper"].external
    (count,) = [variable for variable in summary.variables if variable.name == "count"]
    assert count.qualified_name == "ns::Cls::count" and count.linkage_name == "_ZN2ns3Cls5countE"
    assert count.type_name == "int" and count.address == BASE + 0x3000


def test_this_is_artificial_only_for_a_pointer_to_the_class():
    types = TYPES + [TypeInfo("class ns::Cls const", 0, E.CONST, "class ns::Cls"),
                     TypeInfo("class ns::Cls const*", 8, E.POINTER, "class ns::Cls const"),
                     TypeInfo("int*", 8, E.POINTER, "int")]
    cases = {"const_this": ("this", "class ns::Cls const*", True), "int_this": ("this", "int*", False),
             "named_self": ("self", "class ns::Cls*", False), "untyped": ("this", None, False)}
    symbols = [Symbol(f"_ZN2ns3Cls{len(name)}{name}Ev", 0x1000 + index * 0x10, 0x10, FUNC,
                      params=(Parameter(param, kind),), scope=("ns", "Cls"), debug_name=name)
               for index, (name, (param, kind, _)) in enumerate(cases.items())]
    (unit,), _ = units(symbols, types)
    cls = only(children(only(children(unit.root, TAG_NAMESPACE, "ns")), TAG_CLASS, "Cls"))
    for name, (_, _, artificial) in cases.items():
        declaration = only(children(cls, TAG_SUBPROGRAM, name))
        assert only(children(declaration, TAG_PARAMETER)).has(AT_ARTIFICIAL) is artificial, name
    assert read_symbol_file(write_dwarf(symbols, types, "x86_64", BASE), BASE).symbols == normalize_symbols(symbols)


def test_names_that_do_not_split_cleanly_stay_at_unit_level():
    deep = "::".join(f"n{index}" for index in range(MAX_SCOPE_DEPTH + 1)) + "::T"
    types = [TypeInfo("int", 4, E.SIGNED), TypeInfo("unsigned int", 4, E.UNSIGNED),
             TypeInfo("ns :: spaced", 0, E.TYPEDEF, "int"), TypeInfo("f(int)::local", 0, E.TYPEDEF, "int"),
             TypeInfo(deep, 0, E.TYPEDEF, "int"), TypeInfo("struct ::leading", 4, E.STRUCT),
             TypeInfo("std::pair<int, a::b>", 0, E.TYPEDEF, "int")]
    symbols = [Symbol(f"v{index}", 0x3000 + index * 4, 4, OBJECT, info.name) for index, info in enumerate(types)]
    (unit,), _ = units(symbols, types)
    flat = {child.get(AT_NAME) for child in unit.root.children}
    assert {"unsigned int", "ns :: spaced", "f(int)::local", deep, "::leading"} <= flat
    std = only(children(unit.root, TAG_NAMESPACE, "std"))  # template arguments are not split
    assert only(children(std, TAG_TYPEDEF)).get(AT_NAME) == "pair<int, a::b>"
    read = read_symbol_file(write_dwarf(symbols, types, "x86_64", BASE), BASE)
    assert read.types == normalize_types(types) and read.symbols == normalize_symbols(symbols)


def test_a_class_definition_wins_over_a_declaration_with_the_same_name():
    types = [TypeInfo("int", 4, E.SIGNED), TypeInfo("struct ns::X", 0, E.STRUCT, declaration=True),
             TypeInfo("class ns::X", 4, E.CLASS, members=(Member("m", 0, "int"),))]
    symbols = [Symbol("_ZN2ns1X3getEv", 0x1000, 0x10, FUNC, "int", params=(), scope=("ns", "X"), debug_name="get"),
               Symbol("decl_user", 0x3000, 4, OBJECT, "int")]
    (unit,), _ = units(symbols, types)
    ns = only(children(unit.root, TAG_NAMESPACE, "ns"))
    cls = only(children(ns, TAG_CLASS, "X"))
    assert only(children(cls, TAG_SUBPROGRAM, "get")).has(AT_DECLARATION)
    declaration = only(children(ns, TAG_STRUCT, "X"))  # still emitted, in its namespace, without members
    assert declaration.has(AT_DECLARATION) and not declaration.children
    read = read_symbol_file(write_dwarf(symbols, types, "x86_64", BASE), BASE)
    assert read.types == normalize_types(types) and read.symbols == normalize_symbols(symbols)


def test_a_class_scope_without_members_or_without_a_type():
    # A known class used only as a variable type, and a class scope with no known type (a namespace then).
    types = [TypeInfo("int", 4, E.SIGNED), TypeInfo("struct Point", 8, E.STRUCT, members=(Member("x", 0, "int"),))]
    symbols = [Symbol("p", 0x3000, 8, OBJECT, "struct Point"),
               Symbol("_ZN7Unknown1fEv", 0x1000, 4, FUNC, scope=("Unknown",), debug_name="f")]
    (unit,), _ = units(symbols, types)
    point = only(children(unit.root, TAG_STRUCT, "Point"))
    assert [child.get(AT_NAME) for child in point.children] == ["x"]
    assert only(children(only(children(unit.root, TAG_NAMESPACE, "Unknown")), TAG_SUBPROGRAM, "f")).has(AT_LOW_PC)
    read = read_symbol_file(write_dwarf(symbols, types, "x86_64", BASE), BASE)
    assert read.symbols == normalize_symbols(symbols)


@pytest.mark.parametrize("arch", ["x86", "armv7eb", "aarch64"])
def test_scoped_output_is_deterministic_and_round_trips_on_other_targets(arch):
    symbols = [Symbol(s.name, s.addr, s.size, s.kind, s.type_name, params=s.params, scope=s.scope,
                      debug_name=s.debug_name, linkage_name=s.linkage_name, binding=s.binding, noreturn=s.noreturn)
               for s in SYMBOLS]
    types = [TypeInfo(t.name, 4, t.encoding, t.target) if t.encoding is E.POINTER else t for t in TYPES]
    base = 0x10000
    first = write_dwarf(symbols, types, arch, base)
    assert first == write_dwarf(list(reversed(symbols)), list(reversed(types)), arch, base)
    assert read_symbol_file(first, base).symbols == normalize_symbols(symbols)


def test_unprototyped_members_and_cv_qualified_this():
    types = TYPES + [TypeInfo("class ns::Cls const", 0, E.CONST, "class ns::Cls"),
                     TypeInfo("class ns::Cls const volatile", 0, E.VOLATILE, "class ns::Cls const"),
                     TypeInfo("class ns::Cls const volatile*", 8, E.POINTER, "class ns::Cls const volatile")]
    symbols = [Symbol("_ZN2ns3Cls7unknownEv", 0x1000, 0x10, FUNC, scope=("ns", "Cls"), debug_name="unknown"),
               Symbol("_ZNVK2ns3Cls2cvEv", 0x1010, 0x10, FUNC,
                      params=(Parameter("this", "class ns::Cls const volatile*"),), scope=("ns", "Cls"),
                      debug_name="cv")]
    (unit,), _ = units(symbols, types)
    cls = only(children(only(children(unit.root, TAG_NAMESPACE, "ns")), TAG_CLASS, "Cls"))
    unknown = only(children(cls, TAG_SUBPROGRAM, "unknown"))
    assert not unknown.has(AT_PROTOTYPED) and not unknown.children
    assert only(children(only(children(cls, TAG_SUBPROGRAM, "cv")), TAG_PARAMETER)).has(AT_ARTIFICIAL)
    read = read_symbol_file(write_dwarf(symbols, types, "x86_64", BASE), BASE)
    assert read.symbols == normalize_symbols(symbols)
