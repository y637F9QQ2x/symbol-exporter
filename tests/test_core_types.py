"""The extended data models: symbol details, the type graph and the RISC-V/family architecture tables."""

from __future__ import annotations

import dataclasses

import pytest

from symbol_exporter.core import arch as arch_module
from symbol_exporter.core.arch import ArchSpec, infer_arch, resolve_arch, riscv_flags, with_elf_header
from symbol_exporter.core.errors import ExportError
from symbol_exporter.core.models import (
    MAX_PARAMETERS,
    MAX_SCOPE_DEPTH,
    U64_MAX,
    Enumerator,
    Member,
    Parameter,
    Symbol,
    SymbolBinding,
    SymbolKind,
    TypeEncoding,
    TypeInfo,
    count_kinds,
    derived_type_name,
    dwarf_type_name,
    normalize_symbols,
)

FUNC, OBJECT, LABEL = SymbolKind.FUNC, SymbolKind.OBJECT, SymbolKind.LABEL
E = TypeEncoding


def test_symbol_detail_fields_and_coercion():
    symbol = Symbol("f", 0x10, 4, ranges=((0x10, 0x14), (0x20, 0x30)), params=[Parameter("a", "int")],
                    variadic=True, noreturn=True, scope=["ns", "Cls"], debug_name="g", linkage_name="_ZN2ns3Cls1gEv",
                    binding="local")
    assert symbol.params == (Parameter("a", "int"),) and symbol.scope == ("ns", "Cls")
    assert symbol.binding is SymbolBinding.LOCAL and symbol.dwarf_name == "g"
    assert Symbol("x", 0).dwarf_name == "x" and Symbol("x", 0, kind="label").kind is LABEL
    assert Symbol("x", 0, kind="NOTYPE").kind is LABEL and Symbol("x", 0, binding="WEAK").binding is SymbolBinding.WEAK
    assert Parameter() == Parameter(None, None)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"binding": "static"}, "unknown symbol binding"),
        ({"kind": LABEL, "type_name": "int"}, "labels cannot have a type"),
        ({"ranges": ((0x10, 0x20),)}, "two or more ranges"),
        ({"ranges": ((0x10, 0x20), (0x18, 0x30))}, "sorted, disjoint"),
        ({"ranges": ((0x10, 0x20), (0x20, 0x30))}, "sorted, disjoint"),
        ({"ranges": ((0x20, 0x20), (0x30, 0x40))}, "is empty"),
        ({"ranges": ((0x10, 0x20, 0x30), (0x40, 0x50))}, "pair"),
        ({"ranges": ((0x100, 0x110), (0x120, 0x130))}, "no range contains the entry"),
        ({"ranges": [[0x10, 0x20]]}, "is a list"),
        ({"ranges": "x"}, "must be a tuple"),
        ({"params": (("a", "int"),)}, "not a Parameter"),
        ({"params": tuple(Parameter() for _ in range(MAX_PARAMETERS + 1))}, "more than"),
        ({"variadic": True}, "needs a parameter list"),
        ({"variadic": 1, "params": ()}, "variadic must be a bool"),
        ({"noreturn": "yes"}, "noreturn must be a bool"),
        ({"symtab_only": None}, "symtab_only must be a bool"),
        ({"scope": ("ns", "")}, "must not be empty"),
        ({"scope": ("x",) * (MAX_SCOPE_DEPTH + 1)}, "more than"),
        ({"scope": "ns"}, "must be a tuple"),
        ({"debug_name": ""}, "must not be empty"),
        ({"linkage_name": "a\x00"}, "NUL"),
        ({"kind": OBJECT, "params": ()}, "only functions"),
        ({"kind": OBJECT, "ranges": ((0x10, 0x20), (0x30, 0x40))}, "only functions"),
        ({"kind": LABEL, "symtab_only": True}, "only functions"),
    ],
)
def test_symbol_detail_validation(kwargs, message):
    arguments = {"name": "f", "addr": 0x10, "size": 0x10}
    arguments.update(kwargs)
    with pytest.raises(ExportError, match=message):
        Symbol(**arguments)


def test_parameters_members_and_enumerators_validate():
    with pytest.raises(ExportError, match="parameter name"):
        Parameter("")
    with pytest.raises(ExportError, match="parameter type name"):
        Parameter("a", "")
    assert Member(None, 4, "int") == Member(None, 4, "int", 0, 0, False)
    for kwargs, message in (
        ({"name": ""}, "member name"),
        ({"type_name": None}, "member type name"),
        ({"offset": -1}, "member offset"),
        ({"bit_size": -1}, "bit size"),
        ({"bit_size": (1 << 16) + 1}, "bit size"),
        ({"bit_offset": 3}, "only bit-field members"),
        ({"inheritance": 1}, "inheritance must be a bool"),
        ({"inheritance": True}, "base-class member has no name"),
        ({"inheritance": True, "name": None, "bit_size": 2, "bit_offset": 1}, "base-class member"),
    ):
        arguments = {"name": "m", "offset": 0, "type_name": "int"}
        arguments.update(kwargs)
        with pytest.raises(ExportError, match=message):
            Member(**arguments)
    assert Enumerator("LOW", -(1 << 63)).value == -(1 << 63) and Enumerator("HIGH", U64_MAX).value == U64_MAX
    for value in (-(1 << 63) - 1, U64_MAX + 1, 1.0, True):
        with pytest.raises(ExportError):
            Enumerator("X", value)  # type: ignore[arg-type]
    with pytest.raises(ExportError):
        Enumerator("", 1)


def test_type_info_constructors_for_every_encoding():
    assert TypeInfo("struct s", 1 << 40, E.STRUCT, members=[Member("a", 0, "int")]).members == (Member("a", 0, "int"),)
    assert TypeInfo("struct fwd", 0, E.STRUCT, declaration=True).declaration
    assert TypeInfo("enum fwd", 4, E.ENUM, declaration=True).size == 4
    assert TypeInfo("union u", 8, "UNION").encoding is E.UNION
    assert TypeInfo("class c", 8, "class", anonymous=True).anonymous
    assert TypeInfo("int[]", 0, E.ARRAY, "int").count is None
    assert TypeInfo("int[0]", 0, E.ARRAY, "int", count=0).count == 0
    assert TypeInfo("f", 0, E.FUNCTION, params=["int", "char"], variadic=True).params == ("int", "char")
    assert TypeInfo("T", 0, E.TYPEDEF).target is None
    assert TypeInfo("e", 16, E.ENUM, "int", enumerators=(Enumerator("A", 1),)).references() == ("int",)
    graph = TypeInfo("struct g", 8, E.STRUCT, members=(Member("a", 0, "int"), Member("b", 4, "char")))
    assert graph.references() == ("int", "char")
    assert TypeInfo("fn", 0, E.FUNCTION, "int", params=("a", "b")).references() == ("int", "a", "b")


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"encoding": E.POINTER, "size": 17}, "type size"),
        ({"encoding": E.POINTER, "size": 0}, "type size"),
        ({"encoding": E.ENUM, "size": 0}, "type size"),
        ({"encoding": E.TYPEDEF, "size": 4}, "type size"),
        ({"encoding": E.FUNCTION, "size": 1}, "type size"),
        ({"encoding": E.STRUCT, "size": -1}, "type size"),
        ({"encoding": E.STRUCT, "target": "int"}, "only pointer types"),
        ({"encoding": E.SIGNED, "members": (Member("a", 0, "int"),)}, "only structures"),
        ({"encoding": E.STRUCT, "enumerators": (Enumerator("A", 0),)}, "only enumerations"),
        ({"encoding": E.STRUCT, "params": ("int",)}, "only function types"),
        ({"encoding": E.POINTER, "variadic": True}, "only function types"),
        ({"encoding": E.STRUCT, "count": 3}, "only arrays"),
        ({"encoding": E.ARRAY, "count": -1, "target": "int"}, "array count"),
        ({"encoding": E.ARRAY}, "needs an element type"),
        ({"encoding": E.POINTER, "declaration": True}, "can be declarations"),
        ({"encoding": E.STRUCT, "declaration": True, "size": 4}, "cannot have a size"),
        ({"encoding": E.STRUCT, "declaration": True, "members": (Member("a", 0, "int"),)}, "cannot have a size"),
        ({"encoding": E.POINTER, "anonymous": True}, "can be anonymous"),
        ({"encoding": E.STRUCT, "members": [("a", 0, "int")]}, "not a Member"),
        ({"encoding": E.FUNCTION, "size": 0, "params": ("",)}, "must not be empty"),
        ({"encoding": E.STRUCT, "declaration": "yes"}, "declaration must be a bool"),
        ({"encoding": E.STRUCT, "members": "abc"}, "must be a tuple"),
    ],
)
def test_type_info_validation(kwargs, message):
    arguments = {"name": "t", "size": 8, "encoding": E.STRUCT}
    arguments.update(kwargs)
    with pytest.raises(ExportError, match=message):
        TypeInfo(**arguments)


def test_derived_and_dwarf_type_names():
    assert derived_type_name(E.POINTER, "int") == "int*" and derived_type_name(E.POINTER, None) == "void*"
    assert derived_type_name(E.CONST, "int") == "int const" and derived_type_name(E.VOLATILE, None) == "void volatile"
    assert derived_type_name(E.ARRAY, "int", count=3) == "int[3]" and derived_type_name(E.ARRAY, "int") == "int[]"
    assert derived_type_name(E.FUNCTION, "int", params=("char*",), variadic=True) == "int(char*, ...)"
    assert derived_type_name(E.FUNCTION, None) == "void()"
    with pytest.raises(ExportError, match="own names"):
        derived_type_name(E.STRUCT, None)
    assert dwarf_type_name(TypeInfo("int*", 8, E.POINTER, "int")) is None
    assert dwarf_type_name(TypeInfo("PINT", 8, E.POINTER, "int")) == "PINT"
    assert dwarf_type_name(TypeInfo("struct node", 8, E.STRUCT)) == "node"
    assert dwarf_type_name(TypeInfo("node", 8, E.STRUCT)) == "node"
    assert dwarf_type_name(TypeInfo("struct ", 8, E.STRUCT)) == "struct "
    assert dwarf_type_name(TypeInfo("enum Color", 4, E.ENUM)) == "Color"
    assert dwarf_type_name(TypeInfo("struct x", 8, E.STRUCT, anonymous=True)) is None
    assert dwarf_type_name(TypeInfo("size_t", 0, E.TYPEDEF, "unsigned long")) == "size_t"


def test_count_kinds_ignores_labels_and_normalisation_is_order_independent():
    symbols = [Symbol("f", 0), Symbol("$a", 0, kind=LABEL), Symbol("d", 4, 4, OBJECT)]
    assert count_kinds(symbols) == (1, 1)
    variants = [Symbol("f", 0x10, 4, params=(Parameter("a", "int"),)), Symbol("f", 0x10, 4, params=()),
                Symbol("f", 0x10, 4, scope=("n",)), Symbol("f", 0x10, 4, binding=SymbolBinding.LOCAL),
                Symbol("f", 0x10, 4, symtab_only=True), Symbol("$d", 0x10, 0, LABEL)]
    first = normalize_symbols(variants)
    assert normalize_symbols(list(reversed(variants))) == first
    assert [s.kind for s in first] == [FUNC, LABEL]


# -- architectures -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text, flags",
    [("rv64gc", 0x5), ("rv32imac", 0x1), ("rv32imc", 0x1), ("rv32ima", 0x0), ("rv32imafc", 0x3),
     ("rv64imafdc", 0x5), ("rv64gqc", 0x7), ("rv32ec", 0x9), ("linux-rv64gc", 0x5), ("rv32i_zicsr", 0x0),
     ("riscv", None), ("x86", None), (None, None), ("RV64GC", 0x5)],
)
def test_riscv_flags(text, flags):
    assert riscv_flags(text) == flags


@pytest.mark.parametrize(
    "name, size, machine",
    [("sh4", 4, arch_module.EM_SH), ("m68k", 4, arch_module.EM_68K), ("xtensa", 4, arch_module.EM_XTENSA),
     ("avr", 2, arch_module.EM_AVR), ("tricore", 4, arch_module.EM_TRICORE), ("nios2", 4, arch_module.EM_ALTERA_NIOS2),
     ("sparc", 4, arch_module.EM_SPARC), ("sparc64", 8, arch_module.EM_SPARCV9),
     ("loongarch64", 8, arch_module.EM_LOONGARCH), ("hexagon", 4, arch_module.EM_QDSP6),
     ("arcompact", 4, arch_module.EM_ARC_COMPACT), ("arcv2", 4, arch_module.EM_ARC_COMPACT2),
     ("s390x", 8, arch_module.EM_S390), ("bpf", 8, arch_module.EM_BPF), ("8051", 2, arch_module.EM_8051),
     ("rl78", 2, arch_module.EM_RL78), ("rx", 4, arch_module.EM_RX), ("v850", 4, arch_module.EM_V850)],
)
def test_more_architecture_families(name, size, machine):
    assert infer_arch(name, size, True).machine == machine


def test_riscv_flags_follow_the_platform_and_the_name():
    assert infer_arch("rv32gc", 4, True, "linux-rv32imc").flags == 0x1
    assert infer_arch("rv32gc", 4, True, "linux-rv32gc") is resolve_arch("rv32gc")
    assert infer_arch("rv32gc", 4, True, "windows") is resolve_arch("rv32gc")
    assert infer_arch("rv32imac-custom", 4, True).flags == 0x1
    assert infer_arch("riscv-custom", 4, True, "rv32imfc").flags == 0x3


def test_with_elf_header():
    spec = with_elf_header(resolve_arch("armv7"), machine=40, flags=0x05000400, osabi=97, abi_version=1)
    assert (spec.machine, spec.flags, spec.osabi, spec.abi_version, spec.thumb_bit) == (40, 0x05000400, 97, 1, True)
    mips = with_elf_header(resolve_arch("mips32"), machine=8, flags=0x70001007)
    assert not mips.thumb_bit and mips.flags == 0x70001007
    for field in ("osabi", "abi_version"):
        with pytest.raises(ExportError):
            ArchSpec("a", 3, 32, True, **{field: 256})
    assert dataclasses.replace(spec, osabi=0).osabi == 0
