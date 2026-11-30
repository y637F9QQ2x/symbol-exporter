"""Mangling schemes, language detection and qualified-name splitting."""

from __future__ import annotations

import pytest

from symbol_exporter.core.names import detect_language, is_mangled, mangling_scheme, split_qualified_name

LANG_C_PLUS_PLUS, LANG_C99, LANG_RUST = 0x04, 0x0C, 0x1C


@pytest.mark.parametrize(
    "name, scheme",
    [
        ("_ZN3foo3barEv", "itanium"),
        ("__ZN3foo3barEv", "itanium"),  # Mach-O adds an underscore
        ("_Z1fv", "itanium"),
        ("_ZN4core3fmt5write17h0123456789abcdefE", "rust"),
        ("_ZN4core3fmt5write17h0123456789abcdefE.llvm.123", "rust"),
        ("_RNvCs1234_7mycrate4main", "rust"),
        ("__RNvC6_123foo3bar", "rust"),
        ("?foo@@YAXXZ", "msvc"),
        ("??0Widget@@QEAA@XZ", "msvc"),
        ("main", None),
        ("_Z", None),
        ("_Zx", None),
        ("_R", None),
        ("_Rx_lower", None),
        ("?", None),
        ("_main", None),
        ("", None),
        (None, None),
        (42, None),
    ],
)
def test_mangling_scheme(name, scheme):
    assert mangling_scheme(name) == scheme  # type: ignore[arg-type]
    assert is_mangled(name) is (scheme is not None)  # type: ignore[arg-type]


def test_detect_language():
    assert detect_language([]) == LANG_C99
    assert detect_language(["main", "printf"]) == LANG_C99
    assert detect_language(["main", "_Z1fv"]) == LANG_C_PLUS_PLUS
    assert detect_language(["?f@@YAXXZ"]) == LANG_C_PLUS_PLUS
    rust = "_ZN4core3fmt5write17h0123456789abcdefE"
    assert detect_language([rust, rust, "_Z1fv"]) == LANG_RUST
    assert detect_language([rust, "_Z1fv"]) == LANG_C_PLUS_PLUS  # a tie goes to C++
    assert detect_language(iter(["_RNvC1a4main"])) == LANG_RUST


@pytest.mark.parametrize(
    "text, scope, base",
    [
        ("main", (), "main"),
        ("ns::Cls<int>::method(int) const", ("ns", "Cls<int>"), "method"),
        ("int32_t foo::bar()", ("foo",), "bar"),
        ("char* foo::get()", ("foo",), "get"),
        ("char *foo::get()", ("foo",), "get"),
        ("public: static void __cdecl Foo::Bar(int)", ("Foo",), "Bar"),
        ("foo::operator<<(int)", ("foo",), "operator<<"),
        ("foo::operator()(int)", ("foo",), "operator()"),
        ("foo::operator delete[](void*)", ("foo",), "operator delete[]"),
        ("foo::operator unsigned int()", ("foo",), "operator unsigned int"),
        ("foo::operator std::vector<int>()", ("foo",), "operator std::vector<int>"),
        ("operator new(unsigned long)", (), "operator new"),
        ("a::~a()", ("a",), "~a"),
        ("(anonymous namespace)::helper", ("(anonymous namespace)",), "helper"),
        ("`anonymous namespace'::x", ("`anonymous namespace'",), "x"),
        ("std::vector<std::pair<int, int> >::push_back", ("std", "vector<std::pair<int, int> >"), "push_back"),
        ("ns:: spaced :: name", ("ns", "spaced"), "name"),
        ("  padded  ", (), "padded"),
        ("operatorish::f", ("operatorish",), "f"),
        ("x::my_operator()", ("x",), "my_operator"),
        ("f(", (), "f"),  # a truncated parameter list is not part of the name
    ],
)
def test_split_qualified_name(text, scope, base):
    assert split_qualified_name(text) == (scope, base)


@pytest.mark.parametrize("text", ["foo<a>b>::x", "::x", "x::", "a::::b", "a<b", "x)", "", "   ", "a::b::"])
def test_split_qualified_name_gives_up_cleanly(text):
    scope, base = split_qualified_name(text)
    assert scope == () and base == text.strip()


def test_split_qualified_name_input_types_and_depth():
    assert split_qualified_name(None) == ((), "")  # type: ignore[arg-type]
    deep = "a" + "<" * 300 + ">" * 300 + "::f"
    assert split_qualified_name(deep) == ((), deep)
