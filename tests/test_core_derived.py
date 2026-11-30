"""ARM/AArch64 mapping symbols and chunk labels of split functions."""

from __future__ import annotations

from symbol_exporter.core.arch import resolve_arch
from symbol_exporter.core.derived import chunk_symbols, is_mapping_symbol, mapping_symbols
from symbol_exporter.core.layout import Section, SectionKind
from symbol_exporter.core.models import MAX_NAME_BYTES, Symbol, SymbolBinding, SymbolKind

FUNC, OBJECT, LABEL = SymbolKind.FUNC, SymbolKind.OBJECT, SymbolKind.LABEL
LOCAL = SymbolBinding.LOCAL
CODE_SECTIONS = [Section(".text", 0x1000, 0x2000, SectionKind.CODE), Section(".data", 0x3000, 0x4000,
                                                                            SectionKind.DATA)]


def label(name: str, address: int) -> Symbol:
    return Symbol(name, address, 0, LABEL, binding=LOCAL)


def test_is_mapping_symbol():
    assert is_mapping_symbol(label("$t", 0)) and is_mapping_symbol(label("$d.realdata", 0))
    assert not is_mapping_symbol(label("$x1", 0)) and not is_mapping_symbol(label("loop", 0))
    assert not is_mapping_symbol(Symbol("$a", 0))  # a function that happens to be called $a


def test_chunk_symbols():
    split = Symbol("split", 0x2000, 0x10, ranges=((0x1000, 0x1008), (0x2000, 0x2010), (0x3000, 0x3004)), thumb=True)
    alias = Symbol("alias", 0x2000, 0x10, ranges=((0x1000, 0x1008), (0x2000, 0x2010)), symtab_only=True)
    assert chunk_symbols([split, alias, Symbol("plain", 0x10, 4), Symbol("data", 0x20, 4, OBJECT)]) == [
        Symbol("split.cold.1", 0x1000, 8, FUNC, thumb=True, binding=LOCAL, symtab_only=True),
        Symbol("split.cold.2", 0x3000, 4, FUNC, thumb=True, binding=LOCAL, symtab_only=True)]
    long_name = Symbol("x" * MAX_NAME_BYTES, 0x2000, 0x10, ranges=((0x1000, 0x1008), (0x2000, 0x2010)))
    assert chunk_symbols([long_name]) == []  # the suffixed name would exceed the limit


def test_arm_mapping_symbols():
    symbols = [
        Symbol("thumb_fn", 0x1000, 0x40, thumb=True),
        Symbol("arm_fn", 0x1100, 0x40),
        Symbol("pool", 0x1120, 8, OBJECT),  # a literal pool inside arm_fn: $d, then $a after it
        Symbol("tail_pool", 0x1138, 8, OBJECT),  # ends exactly where arm_fn ends: no code after it
        Symbol("split", 0x1200, 0x10, thumb=True, ranges=((0x1200, 0x1210), (0x1800, 0x1810))),
        Symbol("ram", 0x3000, 4, OBJECT),  # data in a data section needs no $d
        Symbol("nowhere", 0x9000, 4, OBJECT),  # outside every section
        Symbol("clash", 0x1300, 4, OBJECT),
        Symbol("clash_fn", 0x1300, 4),  # a function start beats data at the same address
        label("$t", 0x1104),  # already marked: left alone
    ]
    result = mapping_symbols(symbols, CODE_SECTIONS, resolve_arch("armv7"))
    assert [(s.name, s.addr) for s in result] == [
        ("$t", 0x1000), ("$a", 0x1100), ("$d", 0x1120), ("$a", 0x1128), ("$d", 0x1138), ("$t", 0x1200),
        ("$a", 0x1300), ("$t", 0x1800)]
    assert all(s.kind is LABEL and s.binding is LOCAL and s.size == 0 for s in result)


def test_aarch64_and_other_machines():
    symbols = [Symbol("f", 0x1000, 0x20), Symbol("table", 0x1010, 4, OBJECT)]
    assert [(s.name, s.addr) for s in mapping_symbols(symbols, CODE_SECTIONS, resolve_arch("aarch64"))] == [
        ("$x", 0x1000), ("$d", 0x1010), ("$x", 0x1014)]
    assert mapping_symbols(symbols, CODE_SECTIONS, resolve_arch("x86_64")) == []
    assert mapping_symbols([], [], resolve_arch("armv7")) == []
