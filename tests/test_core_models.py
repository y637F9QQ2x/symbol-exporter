"""Data models, normalisation, name sanitising, address parsing and architecture tables."""

from __future__ import annotations

import enum

import pytest

from symbol_exporter.core import arch as arch_module
from symbol_exporter.core import models
from symbol_exporter.core.arch import (
    EM_386,
    EM_AARCH64,
    EM_ARM,
    EM_MIPS,
    EM_MSP430,
    EM_NONE,
    EM_PPC,
    EM_PPC64,
    EM_RISCV,
    EM_X86_64,
    ArchSpec,
    infer_arch,
    resolve_arch,
    supported_architectures,
)
from symbol_exporter.core.errors import ExportError
from symbol_exporter.core.models import (
    MAX_NAME_BYTES,
    U64_MAX,
    SectionRange,
    Symbol,
    SymbolKind,
    TypeEncoding,
    TypeInfo,
    count_kinds,
    normalize_symbols,
    normalize_types,
    parse_address,
    sanitize_name,
    section_layout,
    validate_name,
)

FUNC = SymbolKind.FUNC
OBJECT = SymbolKind.OBJECT


class _Number(enum.IntEnum):
    VALUE = 0x40


# -- Symbol -----------------------------------------------------------------------


def test_symbol_defaults_and_coercion():
    symbol = Symbol("main", 0x1000)
    assert (symbol.size, symbol.kind, symbol.type_name, symbol.thumb) == (0, FUNC, None, False)
    assert symbol.end == 0x1000 and symbol.is_function
    assert Symbol("x", 0, kind="object").kind is OBJECT
    assert Symbol("x", 0, kind="FUNC").kind is FUNC
    coerced = Symbol("x", _Number.VALUE, _Number.VALUE)
    assert type(coerced.addr) is int and type(coerced.size) is int
    assert not Symbol("d", 4, 4, OBJECT).is_function


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"name": ""}, "must not be empty"),
        ({"name": 5}, "must be a string"),
        ({"name": "a\x00b"}, "NUL"),
        ({"name": "bad\ud800"}, "surrogate"),
        ({"name": "x" * (MAX_NAME_BYTES + 1)}, "longer than"),
        ({"addr": -1}, "outside the range"),
        ({"addr": U64_MAX + 1}, "outside the range"),
        ({"addr": True}, "must be an integer"),
        ({"addr": 1.0}, "must be an integer"),
        ({"size": -1}, "outside the range"),
        ({"addr": U64_MAX, "size": 2}, "extends past"),
        ({"kind": "CODE"}, "unknown symbol kind"),
        ({"kind": 1}, "unknown symbol kind"),
        ({"type_name": ""}, "must not be empty"),
        ({"thumb": 1}, "thumb must be a bool"),
        ({"thumb": True, "kind": OBJECT}, "only FUNC"),
        ({"thumb": True, "addr": 0x1001}, "odd address"),
    ],
)
def test_symbol_validation(kwargs, message):
    arguments = {"name": "main", "addr": 0x1000, "size": 0, "kind": FUNC, "type_name": None, "thumb": False}
    arguments.update(kwargs)
    with pytest.raises(ExportError, match=message):
        Symbol(**arguments)


def test_symbol_edge_values_are_accepted():
    assert Symbol("top", U64_MAX).end == U64_MAX
    assert Symbol("fill", 0x10, U64_MAX + 1 - 0x10).end == U64_MAX + 1
    assert Symbol("x" * MAX_NAME_BYTES, 0).name == "x" * MAX_NAME_BYTES
    assert Symbol("été", 1).name == "été"
    assert Symbol("thumb_fn", 0x1000, thumb=True).thumb


def test_symbols_are_immutable_and_hashable():
    symbol = Symbol("main", 0x10)
    with pytest.raises(AttributeError):
        symbol.addr = 5  # type: ignore[misc]
    assert len({symbol, Symbol("main", 0x10)}) == 1


# -- TypeInfo ---------------------------------------------------------------------


def test_type_info_coercion_and_validation():
    assert TypeInfo("int", 4, "signed").encoding is TypeEncoding.SIGNED
    assert TypeInfo("p", 8, "POINTER", "int").target == "int"
    assert TypeInfo("vp", 8, TypeEncoding.POINTER).target is None
    for kwargs, message in (
        ({"size": 0}, "outside the range"),
        ({"size": 256}, "outside the range"),
        ({"encoding": "complex"}, "unknown type encoding"),
        ({"encoding": TypeEncoding.SIGNED, "target": "int"}, "only pointer types"),
        ({"name": ""}, "must not be empty"),
        ({"encoding": TypeEncoding.POINTER, "target": "a\x00"}, "NUL"),
    ):
        arguments = {"name": "t", "size": 4, "encoding": TypeEncoding.SIGNED, "target": None}
        arguments.update(kwargs)
        with pytest.raises(ExportError, match=message):
            TypeInfo(**arguments)


# -- normalisation ---------------------------------------------------------------------


def test_normalize_symbols_orders_deterministically():
    symbols = [
        Symbol("b", 0x20), Symbol("data", 0x10, 4, OBJECT), Symbol("a", 0x20), Symbol("start", 0x10),
    ]
    expected = [("start", 0x10), ("data", 0x10), ("a", 0x20), ("b", 0x20)]
    assert [(s.name, s.addr) for s in normalize_symbols(symbols)] == expected
    assert normalize_symbols(reversed(symbols)) == normalize_symbols(symbols)
    assert normalize_symbols([]) == ()
    assert normalize_symbols(s for s in symbols) == normalize_symbols(symbols)


def test_normalize_symbols_merges_duplicates():
    symbols = [
        Symbol("f", 0x10, 4),
        Symbol("f", 0x10, 8),
        Symbol("f", 0x10, 8, type_name="int"),
        Symbol("f", 0x10, 2, OBJECT),
        Symbol("f", 0x30, 1),
    ]
    result = normalize_symbols(symbols)
    assert result == (Symbol("f", 0x10, 8, type_name="int"), Symbol("f", 0x10, 2, OBJECT), Symbol("f", 0x30, 1))


def test_normalize_symbols_rejects_bad_input(monkeypatch):
    with pytest.raises(ExportError, match="not a Symbol"):
        normalize_symbols([Symbol("a", 0), ("b", 1)])
    for bad in ("main", b"main", 5, None):
        with pytest.raises(ExportError):
            normalize_symbols(bad)
    monkeypatch.setattr(models, "MAX_SYMBOLS", 3)
    with pytest.raises(ExportError, match="more than 3"):
        normalize_symbols(Symbol(f"s{i}", i) for i in range(4))
    assert len(normalize_symbols(Symbol(f"s{i}", i) for i in range(3))) == 3


def test_normalize_types(monkeypatch):
    int_type = TypeInfo("int", 4, TypeEncoding.SIGNED)
    char = TypeInfo("char", 1, TypeEncoding.SIGNED_CHAR)
    assert normalize_types([int_type, char, int_type]) == (char, int_type)
    with pytest.raises(ExportError, match="conflicting"):
        normalize_types([int_type, TypeInfo("int", 8, TypeEncoding.SIGNED)])
    with pytest.raises(ExportError, match="not a TypeInfo"):
        normalize_types([int_type, "char"])
    with pytest.raises(ExportError):
        normalize_types("int")
    monkeypatch.setattr(models, "MAX_TYPES", 1)
    with pytest.raises(ExportError, match="more than 1 types"):
        normalize_types([int_type, char])


def test_count_kinds():
    assert count_kinds([Symbol("a", 0), Symbol("b", 4, kind=OBJECT), Symbol("c", 8)]) == (2, 1)
    assert count_kinds([]) == (0, 0)


# -- section layout ----------------------------------------------------------------------


def test_section_layout():
    assert section_layout(()) == ()
    symbols = normalize_symbols([
        Symbol("f", 0x1000, 0x10), Symbol("g", 0x1100, 0), Symbol("d", 0x3000, 8, OBJECT),
        Symbol("e", 0x2000, 0, OBJECT),
    ])
    text, data = section_layout(symbols)
    assert text == SectionRange(".text", FUNC, 0x1000, 0x1101)
    assert data == SectionRange(".data", OBJECT, 0x2000, 0x3008)
    assert text.size == 0x101 and data.size == 0x1008
    only_data = section_layout([Symbol("d", 8, 4, OBJECT)])
    assert only_data == (SectionRange(".data", OBJECT, 8, 12),)
    top = section_layout([Symbol("top", U64_MAX)])
    assert top[0].end == U64_MAX + 1


# -- sanitising and parsing ------------------------------------------------------------------


def test_sanitize_name():
    assert sanitize_name("main") == "main"
    assert sanitize_name(b"caf\xc3\xa9") == "café"
    assert sanitize_name(b"bad\xff") == "bad�"
    assert sanitize_name("a\x00b") == "ab"
    assert sanitize_name("x\ud800y") == "x?y"
    assert sanitize_name("   ") is None
    assert sanitize_name("") is None
    assert sanitize_name("\x00") is None
    assert sanitize_name(None) is None
    assert sanitize_name(42) is None
    assert sanitize_name("é" * 10, max_bytes=5) == "éé"
    assert sanitize_name("x" * (MAX_NAME_BYTES + 10)) == "x" * MAX_NAME_BYTES
    validate_name(sanitize_name("\U0001f600" * 6000))
    # Terminal control and bidirectional-text characters never reach a debugger's output.
    assert sanitize_name("a\x1b[2Jb") == "a?[2Jb"
    assert sanitize_name("x\u202ey") == "x?y"
    assert sanitize_name("t\tab") == "t?ab"
    assert sanitize_name("\x9b") == "?"
    assert sanitize_name("evil\x1b]52;c;AAAA\x07") == "evil?]52;c;AAAA?"
    assert sanitize_name("r\u2066l\u2069\x7f\u061c\u200e\u2028") == "r?l?????"
    assert sanitize_name("café \u5165\u53e3") == "café \u5165\u53e3"  # printable text is kept
    assert validate_name("a\x1b[2Jb") == "a\x1b[2Jb"  # direct callers of the writers keep full control


@pytest.mark.parametrize(
    "text, value",
    [
        ("0x1000", 0x1000),
        ("1000", 0x1000),
        ("  0X1f  ", 0x1F),
        ("00007ff6`a0b30000", 0x7FF6A0B30000),
        ("dead_beef", 0xDEADBEEF),
        (b"0x10", 0x10),
        ("ffffffffffffffff", U64_MAX),
    ],
)
def test_parse_address(text, value):
    assert parse_address(text) == value


@pytest.mark.parametrize("text", ["", "0x", "xyz", "0x" + "1" * 17, "-1", "0x10 20", "1" * 50, b"\xff", 5, None])
def test_parse_address_rejects(text):
    with pytest.raises(ExportError):
        parse_address(text)


# -- architectures -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name, machine, bits, little, thumb",
    [
        ("x86", EM_386, 32, True, False),
        ("x86_64", EM_X86_64, 64, True, False),
        ("armv7", EM_ARM, 32, True, True),
        ("thumb2", EM_ARM, 32, True, True),
        ("armv7eb", EM_ARM, 32, False, True),
        ("thumb2eb", EM_ARM, 32, False, True),
        ("aarch64", EM_AARCH64, 64, True, False),
        ("mips32", EM_MIPS, 32, False, False),
        ("mipsel32", EM_MIPS, 32, True, False),
        ("mips64", EM_MIPS, 64, False, False),
        ("mipsel64", EM_MIPS, 64, True, False),
        ("ppc", EM_PPC, 32, False, False),
        ("ppc_le", EM_PPC, 32, True, False),
        ("ppc64", EM_PPC64, 64, False, False),
        ("ppc64_le", EM_PPC64, 64, True, False),
        ("rv32gc", EM_RISCV, 32, True, False),
        ("rv64gc", EM_RISCV, 64, True, False),
        ("msp430", EM_MSP430, 32, True, False),
    ],
)
def test_known_architectures(name, machine, bits, little, thumb):
    spec = resolve_arch(name)
    assert (spec.name, spec.machine, spec.bits, spec.little_endian, spec.thumb_bit) == (name, machine, bits, little,
                                                                                       thumb)
    assert spec.address_size == bits // 8
    assert spec.max_address == (1 << bits) - 1
    assert spec.byte_order == ("little" if little else "big")
    assert name in supported_architectures()


def test_architecture_flags_follow_the_abi_documents():
    assert resolve_arch("armv7").flags == 0x05000000  # EF_ARM_EABI_VER5
    assert resolve_arch("armv7eb").flags == 0x05800000  # ... | EF_ARM_BE8
    assert resolve_arch("rv64gc").flags == 0x0005  # EF_RISCV_RVC | EF_RISCV_FLOAT_ABI_DOUBLE
    assert resolve_arch("ppc64_le").flags == 0x0002  # ELFv2 ABI
    assert resolve_arch("x86_64").flags == 0


def test_architecture_aliases_and_errors():
    assert resolve_arch(" AMD64 ").name == "x86_64"
    assert resolve_arch("arm64").name == "aarch64"
    assert resolve_arch("i686").name == "x86"
    spec = ArchSpec("custom", 0x1234, 32, False)
    assert resolve_arch(spec) is spec
    with pytest.raises(ExportError, match="unsupported architecture"):
        resolve_arch("z80")
    with pytest.raises(ExportError, match="unsupported architecture 'xxxxxxxx"):
        resolve_arch("x" * 100)
    with pytest.raises(ExportError):
        resolve_arch(64)
    assert list(supported_architectures()) == sorted(supported_architectures())


@pytest.mark.parametrize(
    "kwargs",
    [
        {"name": ""},
        {"name": "a\x00"},
        {"name": "n" * 129},
        {"machine": -1},
        {"machine": 0x10000},
        {"machine": True},
        {"bits": 16},
        {"bits": True},
        {"flags": 1 << 32},
        {"little_endian": 1},
        {"thumb_bit": "yes"},
    ],
)
def test_arch_spec_validation(kwargs):
    arguments = {"name": "a", "machine": 3, "bits": 32, "little_endian": True}
    arguments.update(kwargs)
    with pytest.raises(ExportError):
        ArchSpec(**arguments)


@pytest.mark.parametrize(
    "name, size, little, machine, bits, thumb",
    [
        ("x86_64", 8, True, EM_X86_64, 64, False),
        ("x86_16", 2, True, EM_386, 32, False),
        ("x86-64-custom", 8, True, EM_X86_64, 64, False),
        ("armv8m", 4, True, EM_ARM, 32, True),
        ("thumb1", 4, False, EM_ARM, 32, True),
        ("arm64e", 8, True, EM_AARCH64, 64, False),
        ("cavium-mips64", 8, False, EM_MIPS, 64, False),
        ("r5900l", 4, True, EM_MIPS, 32, False),
        ("ppcvle", 4, False, EM_PPC, 32, False),
        ("ppc64x", 8, False, EM_PPC64, 64, False),
        ("riscv-custom", 8, True, EM_RISCV, 64, False),
        ("msp430x", 4, True, EM_MSP430, 32, False),
        ("6502", 2, True, EM_NONE, 32, False),
        ("z80", 2, False, arch_module.EM_Z80, 32, False),
        ("pdp11", 2, True, EM_NONE, 32, False),
    ],
)
def test_infer_arch(name, size, little, machine, bits, thumb):
    spec = infer_arch(name, size, little)
    assert (spec.machine, spec.bits, spec.little_endian, spec.thumb_bit) == (machine, bits, little, thumb)


def test_infer_arch_prefers_the_exact_table_and_handles_odd_names():
    assert infer_arch("mips32", 8, True) is resolve_arch("mips32")
    assert infer_arch("", 4, True).name == "unknown"
    assert infer_arch(None, 4, True).name == "unknown"  # type: ignore[arg-type]
    assert infer_arch("we\x00ird", 4, True).name == "weird"
    assert infer_arch("q" * 300, 4, True).name == "q" * 128
    assert infer_arch("arm64", 8, True).name == "aarch64"
    big_arm = infer_arch("armcustom", 4, False)
    assert big_arm.flags == arch_module.EF_ARM_EABI_VER5 | arch_module.EF_ARM_BE8
    for size in (0, 9, True, "8"):
        with pytest.raises(ExportError):
            infer_arch("x", size, True)  # type: ignore[arg-type]
