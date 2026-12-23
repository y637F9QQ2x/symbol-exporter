"""bn_adapter against the fake Binary Ninja API."""

from __future__ import annotations

import os
import stat
import struct
import sys

import binaryninja as bn
import pytest

from symbol_exporter import bn_adapter
from symbol_exporter.bn_adapter import (
    ExportCancelled,
    ExportOptions,
    ExportReport,
    NothingToExport,
    analysis_running,
    arch_spec_for_view,
    bundle_paths,
    bundle_stem,
    collect,
    convert_type,
    export_bundle,
    export_linker_map,
    export_symbol_file,
    function_size,
    image_base,
    is_auto_name,
    is_generated_symbol,
    module_name,
    view_identity,
    view_sections,
    write_file_atomic,
    write_files_atomic,
)
from symbol_exporter.core.arch import EM_ARM, EM_NONE, EM_X86_64
from symbol_exporter.core.elf_reader import read_build_id, read_elf
from symbol_exporter.core.errors import ExportError
from symbol_exporter.core.identity import BinaryIdentity
from symbol_exporter.core.layout import Section, SectionKind
from symbol_exporter.core.map_writer import parse_linker_map, symbols_from_map
from symbol_exporter.core.models import (
    MAX_PARAMETERS,
    MAX_RANGES,
    MAX_SCOPE_DEPTH,
    Enumerator,
    Member,
    Parameter,
    Symbol,
    SymbolBinding,
    SymbolKind,
    TypeEncoding,
    TypeInfo,
)
from symbol_exporter.core.script_gen import check_script
from symbol_exporter.core.symbol_reader import read_symbol_file

FUNC = SymbolKind.FUNC
OBJECT = SymbolKind.OBJECT
LABEL = SymbolKind.LABEL
LOCAL = SymbolBinding.LOCAL
T = bn.Type
NTR = bn.NamedTypeReferenceClass


def make_view(arch: str = "x86_64", start: int = 0x400000, size: int = 0x5000, **kwargs) -> bn.BinaryView:
    return bn.BinaryView(b"\x00" * size, start, arch=bn.Architecture[arch], **kwargs)


@pytest.fixture
def view() -> bn.BinaryView:
    bv = make_view(filename="/samples/target.exe")
    arch = bv.arch
    bv.add_function(0x401000, "main", size=0x40, return_type=T.int(4))
    bv.add_function(0x401040, None, size=0x10)
    bv.add_function(0x401050, "printf", size=6, symbol_type=bn.SymbolType.ImportedFunctionSymbol)
    bv.add_function(0x401060, "_ZN3foo3barEv", full_name="foo::bar()", size=0x20,
                    return_type=T.pointer(arch, T.char()))
    bv.add_function(0x401080, "lib_memcpy", size=0x10, symbol_type=bn.SymbolType.LibraryFunctionSymbol,
                    return_type=T.void())
    bv.add_function(0x3FF000, "below_base", size=4)
    bv.define_user_data_var(0x403000, T.int(4), "counter")
    bv.define_user_data_var(0x403008, T.pointer(arch, T.void()), "buffer")
    bv.define_user_data_var(0x403010, T.array(T.char(), 16), "name_buf")
    bv.define_user_data_var(0x403100, T.int(4))  # unnamed: not a symbol
    bv.define_user_symbol(bn.Symbol(bn.SymbolType.DataSymbol, 0x403200, "orphan"))
    bv.define_auto_symbol(bn.Symbol(bn.SymbolType.DataSymbol, 0x403300, "data_403300"))
    bv.define_user_symbol(bn.Symbol(bn.SymbolType.ImportedDataSymbol, 0x404000, "__imp_exit"))
    return bv


EXPECTED = (
    Symbol("main", 0x1000, 0x40, FUNC, "int32_t", params=()),
    Symbol("sub_401040", 0x1040, 0x10, FUNC, params=()),
    Symbol("printf@plt", 0x1050, 6, FUNC, symtab_only=True),
    Symbol("_ZN3foo3barEv", 0x1060, 0x20, FUNC, "char*", params=(), scope=("foo",), debug_name="bar",
           linkage_name="_ZN3foo3barEv"),
    Symbol("lib_memcpy", 0x1080, 0x10, FUNC, params=()),
    Symbol("counter", 0x3000, 4, OBJECT, "int32_t"),
    Symbol("buffer", 0x3008, 8, OBJECT, "void*"),
    Symbol("name_buf", 0x3010, 16, OBJECT, "char[16]"),
    Symbol("orphan", 0x3200, 0, OBJECT),
    Symbol("data_403300", 0x3300, 0, OBJECT),
    Symbol("__imp_exit", 0x4000, 0, OBJECT),
)
EXPECTED_TYPES = (
    TypeInfo("char", 1, TypeEncoding.SIGNED_CHAR),
    TypeInfo("char*", 8, TypeEncoding.POINTER, "char"),
    TypeInfo("char[16]", 16, TypeEncoding.ARRAY, "char", count=16),
    TypeInfo("int32_t", 4, TypeEncoding.SIGNED),
    TypeInfo("void*", 8, TypeEncoding.POINTER),
)


# -- collection ----------------------------------------------------------------------------------


def test_collect_functions_data_and_types(view):
    collection = collect(view)
    assert collection.symbols == EXPECTED
    assert collection.types == EXPECTED_TYPES
    assert collection.skipped == 1  # below_base
    assert collection.skipped_details == ("below_base at 0x3ff000: below the lowest mapped address",)
    assert (collection.function_count, collection.object_count) == (4, 6)
    assert collection.image_base == 0x400000 and collection.arch.machine == EM_X86_64
    assert collection.sections == (Section(".text", 0, 0x5000, SectionKind.CODE),)
    assert (collection.view_origin, collection.link_origin, collection.image_offset) == (0x400000, 0x400000, 0)
    assert collection.cu_name == "target.exe" and collection.comp_dir == "/samples"
    assert collection.entry == 0 and collection.identity is None and not collection.is_empty


def test_collect_options(view):
    demangled = collect(view, ExportOptions(use_raw_names=False))
    names = {s.name for s in demangled.symbols}
    assert "foo::bar()" in names and "_ZN3foo3barEv" not in names
    bar = next(s for s in demangled.symbols if s.name == "foo::bar()")
    assert (bar.linkage_name, bar.debug_name, bar.scope) == ("_ZN3foo3barEv", "bar", ("foo",))
    no_auto = collect(view, ExportOptions(include_auto_names=False))
    assert {"sub_401040", "data_403300"}.isdisjoint(s.name for s in no_auto.symbols)
    assert dict(no_auto.excluded) == {"generated": 2}
    functions_only = collect(view, ExportOptions(include_data=False))
    assert all(s.kind is FUNC for s in functions_only.symbols) and functions_only.function_count == 4
    data_only = collect(view, ExportOptions(include_functions=False))
    assert all(s.kind is OBJECT for s in data_only.symbols)
    untyped = collect(view, ExportOptions(include_dwarf=False))
    assert untyped.types == () and all(s.type_name is None and s.params is None for s in untyped.symbols)
    no_imports = collect(view, ExportOptions(include_import_stubs=False))
    assert {"printf@plt", "__imp_exit"}.isdisjoint(s.name for s in no_imports.symbols)
    assert dict(no_imports.excluded) == {"import": 2}
    with pytest.raises(ExportError, match="verify_limit"):
        ExportOptions(verify_limit=-1)
    with pytest.raises(ExportError, match="verify_limit"):
        ExportOptions(verify_limit=True)


def test_generated_names_follow_the_symbol_not_the_spelling():
    bv = make_view()
    bv.add_function(0x401000, "sub_1234", size=4)  # renamed by the user to a default-looking name
    bv.add_function(0x401010, "main", size=4, auto=True)  # from the binary's own symbol table
    bv.add_function(0x401020, "sub_401020", size=4, auto=True)  # an automatic default name
    bv.add_function(0x401030, None, size=4)  # no symbol at all
    bv.define_auto_symbol(bn.Symbol(bn.SymbolType.DataSymbol, 0x400000, "__elf_header"))
    bv.define_auto_symbol(bn.Symbol(bn.SymbolType.DataSymbol, 0x400040, "__elf_program_headers"))
    bv.define_auto_symbol(bn.Symbol(bn.SymbolType.DataSymbol, 0x400100, "__dos_stub"))
    bv.define_auto_symbol(bn.Symbol(bn.SymbolType.DataSymbol, 0x403000, "__security_cookie"))
    bv.define_user_symbol(bn.Symbol(bn.SymbolType.DataSymbol, 0x403008, "__elf_header"))
    kept = collect(bv, ExportOptions(include_auto_names=False))
    assert [(s.name, s.addr) for s in kept.symbols] == [
        ("sub_1234", 0x1000), ("main", 0x1010), ("__security_cookie", 0x3000), ("__elf_header", 0x3008)]
    assert dict(kept.excluded) == {"generated": 5}
    assert len(collect(bv).symbols) == 9


def test_is_generated_symbol():
    class Bare:
        raw_name = "sub_10"

    class Broken:
        @property
        def auto(self):
            raise RuntimeError("stale")

        name = "data_20"

    assert is_generated_symbol(None) and is_generated_symbol(Bare()) and is_generated_symbol(Broken())
    user = bn.Symbol(bn.SymbolType.FunctionSymbol, 0, "sub_401000")
    assert not is_generated_symbol(user)
    loader = bn.Symbol(bn.SymbolType.DataSymbol, 0, "__pe64_optional_header", auto=True)
    assert is_generated_symbol(loader)
    assert not is_generated_symbol(bn.Symbol(bn.SymbolType.FunctionSymbol, 0, "__dos_header", auto=True))
    assert not is_generated_symbol(bn.Symbol(bn.SymbolType.DataSymbol, 0, "__dos_header_copy", auto=True))
    assert not is_generated_symbol(bn.Symbol(bn.SymbolType.DataSymbol, 0, "environ", auto=True))


def test_aliases_unanalysed_symbols_bindings_and_labels():
    bv = make_view()
    bv.add_function(0x401000, "main", size=0x10, binding=bn.SymbolBinding.GlobalBinding)
    bv.define_user_symbol(bn.Symbol(bn.SymbolType.LibraryFunctionSymbol, 0x401000, "_main_alias"))
    bv._symbols.append(bn.Symbol(bn.SymbolType.FunctionSymbol, 0x401000, "main"))  # duplicate of the primary
    bv.add_function(0x401010, "helper", size=4, binding=bn.SymbolBinding.LocalBinding)
    bv.add_function(0x401020, "weak_one", size=4, binding=bn.SymbolBinding.WeakBinding)
    bv.define_user_symbol(bn.Symbol(bn.SymbolType.FunctionSymbol, 0x402000, "never_analysed"))
    bv.define_auto_symbol(bn.Symbol(bn.SymbolType.FunctionSymbol, 0x402010, "sub_402010"))
    bv.define_user_symbol(bn.Symbol(bn.SymbolType.FunctionSymbol, 0x3F0000, "too_low"))
    bv.define_user_symbol(bn.Symbol(bn.SymbolType.FunctionSymbol, 0x402020, "\x00"))
    bv.define_user_symbol(bn.Symbol(bn.SymbolType.LocalLabelSymbol, 0x401004, "loop_head"))
    bv.define_user_symbol(bn.Symbol(bn.SymbolType.LocalLabelSymbol, 0x3F0000, "low_label"))
    bv.define_user_symbol(bn.Symbol(bn.SymbolType.DataSymbol, 0x403000, "static_var",
                                    binding=bn.SymbolBinding.LocalBinding))
    collection = collect(bv, ExportOptions(include_local_labels=True, include_auto_names=False))
    by_name = {s.name: s for s in collection.symbols}
    assert by_name["_main_alias"] == Symbol("_main_alias", 0x1000, 0x10, FUNC, symtab_only=True)
    assert by_name["helper"].binding is LOCAL and by_name["weak_one"].binding is SymbolBinding.WEAK
    assert by_name["never_analysed"] == Symbol("never_analysed", 0x2000)
    assert "sub_402010" not in by_name and "too_low" not in by_name
    assert by_name["loop_head"] == Symbol("loop_head", 0x1004, kind=LABEL, binding=LOCAL)
    assert by_name["static_var"].binding is LOCAL
    assert collection.function_count == 4 and collection.skipped == 3
    assert "low_label" not in by_name
    assert [s.name for s in collect(bv).symbols if s.kind is LABEL] == []  # labels are off by default


def test_import_stubs_and_slots_inside_the_module_only():
    bv = make_view(segments=[bn.Segment(0x400000, 0x5000, bn.SegmentFlag.SegmentReadable
                                        | bn.SegmentFlag.SegmentExecutable)])
    bv.add_section(".text", 0x401000, 0x1000, bn.SectionSemantics.ReadOnlyCodeSectionSemantics)
    bv.add_section(".got", 0x403000, 0x100, bn.SectionSemantics.ReadWriteDataSectionSemantics)
    bv.add_section("extern", 0x500000, 0x100, bn.SectionSemantics.ExternalSectionSemantics)
    bv.add_function(0x401000, "puts", size=6, symbol_type=bn.SymbolType.ImportedFunctionSymbol)
    bv.add_function(0x401010, "free@plt", size=6, symbol_type=bn.SymbolType.ImportedFunctionSymbol)
    bv.add_function(0x500000, "malloc", symbol_type=bn.SymbolType.ImportedFunctionSymbol)
    bv.add_function(0x500010, "ext", symbol_type=bn.SymbolType.ExternalSymbol)
    bv.define_user_symbol(bn.Symbol(bn.SymbolType.ImportAddressSymbol, 0x403000, "puts"))
    bv.define_user_symbol(bn.Symbol(bn.SymbolType.ImportAddressSymbol, 0x403008, "__imp_free"))
    bv.define_user_symbol(bn.Symbol(bn.SymbolType.ImportAddressSymbol, 0x500020, "outside"))
    bv.define_user_data_var(0x403000, T.pointer(bv.arch, T.void()))
    collection = collect(bv)
    assert [(s.name, s.addr, s.kind, s.symtab_only) for s in collection.symbols] == [
        ("puts@plt", 0x1000, FUNC, True), ("free@plt", 0x1010, FUNC, True), ("__imp_puts", 0x3000, OBJECT, False),
        ("__imp_free", 0x3008, OBJECT, False)]
    assert dict(collection.excluded) == {"external": 1, "import": 2}
    assert collection.function_count == 0 and not collection.is_empty


def test_prototypes_and_noreturn():
    bv = make_view()
    arch = bv.arch
    bv.add_function(0x401000, "printf", size=8, return_type=T.int(4),
                    params=[(T.pointer(arch, T.char()), "fmt")], variadic=True)
    bv.add_function(0x401010, "exit", size=8, params=[(T.int(4), "status")], can_return=False)
    bv.add_function(0x401020, "odd", size=8, params=[(T.function(), ""), (T.int(4), "\x00")])
    by_name = {s.name: s for s in collect(bv).symbols}
    assert by_name["printf"].params == (Parameter("fmt", "char*"),) and by_name["printf"].variadic
    assert by_name["printf"].type_name == "int32_t" and not by_name["printf"].noreturn
    assert by_name["exit"].noreturn and by_name["exit"].params == (Parameter("status", "int32_t"),)
    assert by_name["odd"].params == (Parameter(None, "void()"), Parameter(None, "int32_t"))


def test_split_functions_get_ranges_and_chunk_labels():
    bv = make_view()
    bv.add_function(0x402000, "split", address_ranges=[(0x402000, 0x402010), (0x402010, 0x402020),
                                                       (0x401000, 0x401008), (0x403000, 0x403004)])
    bv.add_function(0x402100, "single", address_ranges=[(0x402100, 0x402110)])
    collection = collect(bv)
    by_name = {s.name: s for s in collection.symbols}
    split = by_name["split"]
    assert (split.size, split.ranges) == (0x20, ((0x1000, 0x1008), (0x2000, 0x2020), (0x3000, 0x3004)))
    assert by_name["split.cold.1"] == Symbol("split.cold.1", 0x1000, 8, FUNC, binding=LOCAL, symtab_only=True)
    assert by_name["split.cold.2"] == Symbol("split.cold.2", 0x3000, 4, FUNC, binding=LOCAL, symtab_only=True)
    assert by_name["single"].ranges == ()
    assert collection.function_count == 2
    below = make_view(start=0x400000)
    below.add_function(0x402000, "partly_low", address_ranges=[(0x402000, 0x402010), (0x300000, 0x300010)])
    assert collect(below).symbols[0].ranges == ()  # a chunk below the origin cannot be described


def test_thumb_and_odd_arm_functions():
    bv = make_view("armv7", 0x8000)
    bv.add_function(0x8100, "thumb_fn", size=8, arch=bn.Architecture["thumb2"])
    bv.add_function(0x8200, "arm_fn", size=8)
    bv.add_function(0x8301, "odd_fn", size=8, arch=bn.Architecture["thumb2"])
    bv.define_user_symbol(bn.Symbol(bn.SymbolType.FunctionSymbol, 0x8401, "thumb_symbol_only"))
    collection = collect(bv)
    functions = [(s.name, s.addr, s.thumb) for s in collection.symbols if s.kind is FUNC]
    assert functions == [("thumb_fn", 0x100, True), ("arm_fn", 0x200, False), ("thumb_symbol_only", 0x400, True)]
    labels = [(s.name, s.addr) for s in collection.symbols if s.kind is LABEL]
    assert labels == [("$t", 0x100), ("$a", 0x200), ("$t", 0x400)]
    assert collection.skipped == 1 and collection.arch.machine == EM_ARM
    assert collection.skipped_details == ("odd_fn at 0x8301: odd address for an ARM function",)
    x86 = make_view("x86", 0x1000)
    x86.add_function(0x1001, "odd_ok", size=1)
    assert collect(x86).symbols == (Symbol("odd_ok", 1, 1, params=()),)


def test_arm_mode_switches_inside_functions_and_data_in_code():
    thumb = bn.Architecture["thumb2"]
    arm = bn.Architecture["armv7"]
    bv = make_view("armv7", 0x8000)
    bv.add_section(".text", 0x8000, 0x1000, bn.SectionSemantics.ReadOnlyCodeSectionSemantics)
    bv.add_function(0x8100, "mixed", size=0x40, arch=thumb,
                    basic_blocks=[bn.BasicBlock(0x8100, 0x8110, thumb), bn.BasicBlock(0x8110, 0x8120, arm),
                                  bn.BasicBlock(0x8120, 0x8140, thumb), bn.BasicBlock(0x7000, 0x7004, arm)])
    bv.define_user_data_var(0x8130, T.int(4), "literal_pool")
    labels = [(s.name, s.addr) for s in collect(bv).symbols if s.kind is LABEL]
    assert labels == [("$t", 0x100), ("$a", 0x110), ("$t", 0x120), ("$d", 0x130), ("$t", 0x134)]


def test_architecture_mapping():
    assert arch_spec_for_view(make_view("ppc64")).bits == 64
    odd = bn.BinaryView(b"", 0, arch=bn.Architecture("weird16", 2, bn.Endianness.BigEndian))
    spec = arch_spec_for_view(odd)
    assert (spec.machine, spec.bits, spec.little_endian, spec.name) == (EM_NONE, 32, False, "weird16")
    with pytest.raises(ExportError, match="no architecture"):
        arch_spec_for_view(bn.BinaryView(b""))

    class BrokenArch:
        name = "x86_64"

        @property
        def address_size(self):
            raise RuntimeError("core error")

        @property
        def endianness(self):
            raise RuntimeError("core error")

    broken = bn.BinaryView(b"", arch=BrokenArch())  # type: ignore[arg-type]
    assert arch_spec_for_view(broken).machine == EM_X86_64
    unnamed = bn.BinaryView(b"", arch=bn.Architecture("", 4))
    assert arch_spec_for_view(unnamed).name == "unknown"
    soft_float = bn.BinaryView(b"", arch=bn.Architecture["rv32gc"], platform="linux-rv32imac")
    assert arch_spec_for_view(soft_float).flags == 0x0001  # RVC, soft-float ABI


def elf_header(machine: int, flags: int, *, bits: int = 64, little: bool = True, osabi: int = 3,
               build_id: bytes | None = None) -> bytes:
    """A minimal ELF file: header plus one PT_NOTE program header holding a GNU build-id."""
    order = "<" if little else ">"
    note = b""
    if build_id is not None:
        note = struct.pack(order + "III", 4, len(build_id), 3) + b"GNU\x00" + build_id
    if bits == 64:
        header = struct.pack(order + "16sHHIQQQIHHHHHH", b"\x7fELF" + bytes([2, 1 if little else 2, 1, osabi, 1])
                             + bytes(7), 3, machine, 1, 0, 64, 0, flags, 64, 56, 1 if note else 0, 64, 0, 0)
        phdr = struct.pack(order + "IIQQQQQQ", 4, 4, 120, 0, 0, len(note), len(note), 4) if note else b""
    else:
        header = struct.pack(order + "16sHHIIIIIHHHHHH", b"\x7fELF" + bytes([1, 1 if little else 2, 1, osabi, 1])
                             + bytes(7), 3, machine, 1, 0, 52, 0, flags, 52, 32, 1 if note else 0, 40, 0, 0)
        phdr = struct.pack(order + "IIIIIIII", 4, 84, 0, 0, len(note), len(note), 4, 4) if note else b""
    return header + phdr + note


def test_identity_from_the_raw_parent_view():
    build_id = bytes(range(20))
    parent = elf_header(243, 0x0001, build_id=build_id)  # RISC-V soft-float + RVC from the real header
    bv = make_view("rv64gc", 0x10000, parent_data=parent, view_type="ELF")
    identity = view_identity(bv)
    assert identity.format == "elf" and identity.uuid == build_id and identity.elf.osabi == 3
    spec = arch_spec_for_view(bv, identity)
    assert (spec.machine, spec.flags, spec.osabi, spec.abi_version) == (243, 0x0001, 3, 1)
    assert view_identity(make_view()) is None
    garbage = make_view(parent_data=b"\x7fELF" + b"\x09" * 60)
    assert view_identity(garbage) is None  # malformed headers are ignored
    mismatched = make_view("x86_64", parent_data=elf_header(62, 0, bits=32))
    assert arch_spec_for_view(mismatched, view_identity(mismatched)).osabi == 0  # different class: not copied


def test_symbol_file_carries_the_module_build_id(tmp_path):
    build_id = bytes(range(1, 21))
    bv = make_view(parent_data=elf_header(62, 0, build_id=build_id), filename="/bins/app")
    bv.add_function(0x401000, "main", size=4)
    report = export_symbol_file(bv, str(tmp_path / "app.sym.elf"))
    assert read_build_id(read_elf((tmp_path / "app.sym.elf").read_bytes())) == build_id
    assert any("target symbols add" in line for line in report.instructions)
    export_bundle(bv, str(tmp_path))
    lldb = (tmp_path / "app.lldb").read_text(encoding="utf-8")
    assert "target symbols add" in lldb.splitlines()[lldb.splitlines().index(next(
        line for line in lldb.splitlines() if line.startswith("target"))) ]
    gdb = (tmp_path / "app.gdb").read_text(encoding="utf-8")
    assert ".build-id/01/02030405060708090a0b0c0d0e0f1011121314.debug" in gdb


def test_image_base_fallbacks():
    assert image_base(make_view(start=0x1000, image_base=0x800)) == 0x800

    class StartOnly:
        start = 0x2000

    class Nothing:
        @property
        def start(self):
            raise RuntimeError("closed")

    class Negative:
        image_base = -5
        start = 0x30

    class Boolean:
        image_base = True
        start = 0x40

    assert image_base(StartOnly()) == 0x2000
    assert image_base(Nothing()) == 0
    assert image_base(Negative()) == 0x30
    assert image_base(Boolean()) == 0x40


def test_sections_come_from_the_view():
    bv = make_view(segments=[bn.Segment(0x400000, 0x1000, bn.SegmentFlag.SegmentReadable),
                             bn.Segment(0x401000, 0x1000, bn.SegmentFlag.SegmentReadable
                                        | bn.SegmentFlag.SegmentExecutable),
                             bn.Segment(0x402000, 0x2000, bn.SegmentFlag.SegmentReadable
                                        | bn.SegmentFlag.SegmentWritable)])
    bv.add_section(".text", 0x401000, 0x800, bn.SectionSemantics.ReadOnlyCodeSectionSemantics)
    bv.add_section(".rodata", 0x402000, 0x100, bn.SectionSemantics.ReadOnlyDataSectionSemantics)
    bv.add_section(".data", 0x402100, 0x100, bn.SectionSemantics.ReadWriteDataSectionSemantics)
    bv.add_section(".init", 0x401800, 0x10)  # default semantics: from its segment (executable)
    bv.add_section(".bss", 0x403000, 0x100)  # default semantics, writable segment
    bv.add_section(".note", 0x400200, 0x20)  # default semantics, read-only segment
    bv.add_section("extern", 0x500000, 0x100, bn.SectionSemantics.ExternalSectionSemantics)
    bv.add_section(".unmapped", 0x600000, 0x100)
    bv.add_section(".empty", 0x401900, 0)
    bv.add_section("odd name!", 0x403800, 0x10, bn.SectionSemantics.ReadWriteDataSectionSemantics)
    assert view_sections(bv) == (
        Section(".note", 0x200, 0x220, SectionKind.RODATA), Section(".text", 0x1000, 0x1800, SectionKind.CODE),
        Section(".init", 0x1800, 0x1810, SectionKind.CODE), Section(".rodata", 0x2000, 0x2100, SectionKind.RODATA),
        Section(".data", 0x2100, 0x2200, SectionKind.DATA), Section(".bss", 0x3000, 0x3100, SectionKind.DATA),
        Section("odd_name_", 0x3800, 0x3810, SectionKind.DATA))


def test_segments_stand_in_for_missing_sections_and_set_the_origin():
    bv = make_view("thumb2", 0x8001000, size=0x10, image_base=0x8001000, original_image_base=0x8001000,
                   segments=[bn.Segment(0x8000000, 0x1000, bn.SegmentFlag.SegmentReadable),
                             bn.Segment(0x8001000, 0x1000, bn.SegmentFlag.SegmentReadable
                                        | bn.SegmentFlag.SegmentExecutable),
                             bn.Segment(0x8002000, 0x1000, bn.SegmentFlag.SegmentReadable
                                        | bn.SegmentFlag.SegmentExecutable),
                             bn.Segment(0x20000000, 0x1000, bn.SegmentFlag.SegmentReadable
                                        | bn.SegmentFlag.SegmentWritable)])
    bv.define_user_data_var(0x8000000, T.array(T.int(4), 16), "vectors")
    bv.add_function(0x8001100, "reset", size=8)
    bv.define_user_data_var(0x20000010, T.int(4), "ram_var")
    collection = collect(bv)
    assert collection.view_origin == 0x8000000 and collection.image_offset == 0x1000
    assert [section.name for section in collection.sections] == [".rodata", ".text", ".text.1", ".data"]
    assert [(s.name, s.addr) for s in collection.symbols if s.kind is not LABEL] == [
        ("vectors", 0), ("reset", 0x1100), ("ram_var", 0x18000010)]
    assert collection.file_image_base == 0x8001000


def test_rebased_views_write_link_time_addresses(tmp_path):
    bv = make_view(start=0x7FF600000000, image_base=0x7FF600000000, original_image_base=0x140000000,
                   filename="/bins/app.exe")
    bv.add_function(0x7FF600001000, "main", size=0x10)
    collection = collect(bv)
    assert collection.link_origin == 0x140000000 and collection.file_image_base == 0x140000000
    export_symbol_file(bv, str(tmp_path / "a.elf"))
    assert read_symbol_file((tmp_path / "a.elf").read_bytes(), 0x140000000).symbols[0].addr == 0x1000
    export_bundle(bv, str(tmp_path))
    lldb = check_script((tmp_path / "app.exe.lldb").read_text(encoding="utf-8"), "lldb")
    assert lldb.addresses[0] == 0x7FF600000000 - 0x140000000  # the slide
    gdb = check_script((tmp_path / "app.exe.gdb").read_text(encoding="utf-8"), "gdb")
    assert gdb.addresses[:2] == (0x7FF600000000, 0x7FF600001000)  # .text, then the first lookup
    parsed = parse_linker_map((tmp_path / "app.exe.map").read_text(encoding="utf-8"))
    assert parsed.preferred_base == 0x140000000 and parsed.publics[0].address == 0x140001000
    weird = make_view("x86", original_image_base=0xFFFFF000)  # the image would not fit there: ignored
    assert collect(weird).link_origin == 0x400000
    assert collect(make_view("x86", original_image_base=0x10)).link_origin == 0x10


def test_function_size_uses_the_contiguous_run_at_the_entry():
    bv = make_view(start=0)
    merged = bv.add_function(0x1000, "f", address_ranges=[(0x1000, 0x1010), (0x1010, 0x1020), (0x1030, 0x1040),
                                                          (0xF00, 0xF10)])
    assert function_size(merged) == 0x20
    overlapping = bv.add_function(0x1000, "g", address_ranges=[(0xFF0, 0x1008), (0x1004, 0x1030), (0x1020, 0x1028)])
    assert function_size(overlapping) == 0x30
    uncovered = bv.add_function(0x2000, "h", address_ranges=[(0x2100, 0x2200)])
    assert function_size(uncovered) == 0
    empty = bv.add_function(0x3000, "i", address_ranges=[(0x3000, 0x3000)])
    assert function_size(empty) == 0
    huge = bv.add_function(0x4000, "j", address_ranges=[(0x4000, (1 << 64) + 0x10)])
    assert function_size(huge) == 0

    class Broken:
        start = 0x10

        @property
        def address_ranges(self):
            raise RuntimeError("analysis not complete")

    assert function_size(Broken()) == 0

    class NoStart:
        @property
        def start(self):
            raise RuntimeError("deleted")

    assert function_size(NoStart()) == 0


# -- types ---------------------------------------------------------------------------------------------


def test_convert_type_supported_classes():
    bv = make_view()
    arch = bv.arch
    registry: dict[str, TypeInfo] = {}
    assert convert_type(bv, T.bool(), registry) == "bool"
    assert convert_type(bv, T.float(8), registry) == "double"
    assert convert_type(bv, T.wide_char(2), registry) == "wchar16"
    assert convert_type(bv, T.int(1, False), registry) == "uint8_t"
    assert convert_type(bv, T.int(1, False, "unsigned char"), registry) == "unsigned char"
    color = T.enumeration_type("enum Color", 4, members=[bn.EnumerationMember("RED"), bn.EnumerationMember("GREEN"),
                                                         bn.EnumerationMember("BLUE", 10),
                                                         bn.EnumerationMember("NEXT")])
    assert convert_type(bv, color, registry) == "enum Color"
    assert convert_type(bv, T.pointer(arch, T.structure_type("struct node", 16)), registry) == "struct node*"
    bv.define_user_type("size_t", T.int(8, False))
    assert convert_type(bv, T.named_type_reference("size_t"), registry) == "size_t"
    assert convert_type(bv, T.int(1, False), registry) == "uint8_t"  # cached
    assert registry == {
        "bool": TypeInfo("bool", 1, TypeEncoding.BOOLEAN),
        "double": TypeInfo("double", 8, TypeEncoding.FLOAT),
        "wchar16": TypeInfo("wchar16", 2, TypeEncoding.UTF),
        "uint8_t": TypeInfo("uint8_t", 1, TypeEncoding.UNSIGNED),
        "unsigned char": TypeInfo("unsigned char", 1, TypeEncoding.UNSIGNED_CHAR),
        "uint32_t": TypeInfo("uint32_t", 4, TypeEncoding.UNSIGNED),
        "enum Color": TypeInfo("enum Color", 4, TypeEncoding.ENUM, "uint32_t", enumerators=(
            Enumerator("RED", 0), Enumerator("GREEN", 1), Enumerator("BLUE", 10), Enumerator("NEXT", 11))),
        "struct node": TypeInfo("struct node", 16, TypeEncoding.STRUCT),
        "struct node*": TypeInfo("struct node*", 8, TypeEncoding.POINTER, "struct node"),
        "uint64_t": TypeInfo("uint64_t", 8, TypeEncoding.UNSIGNED),
        "size_t": TypeInfo("size_t", 0, TypeEncoding.TYPEDEF, "uint64_t"),
    }


def test_convert_structures_unions_classes_and_recursion():
    bv = make_view()
    arch = bv.arch
    node_ref = T.named_type_reference("node", type_class=NTR.StructNamedTypeClass)
    node = T.structure_type("struct node", 24, [
        bn.StructureMember(T.pointer(arch, node_ref), "next", 0),
        bn.StructureMember(T.int(4), "value", 8),
        bn.StructureMember(T.int(4, False), "flags", 12, bit_position=3, bit_width=5),
        bn.StructureMember(T.void(), "nothing", 16),
        bn.StructureMember(T.int(4), "\x00", 16),
        bn.StructureMember(T.int(4), "negative", -4),
    ])
    bv.define_user_type("node", node)
    union = T.structure([(T.int(4), "i"), (T.float(4), "f")], type=bn.StructureVariant.UnionStructureType)
    bv.define_user_type("value", union)
    derived = T.structure_type("class Derived", 32, [bn.StructureMember(T.int(4), "extra", 24)])
    derived._bases = [bn.BaseStructure(node_ref, 0, 24), bn.BaseStructure(T.void(), 0, 0)]
    registry: dict[str, TypeInfo] = {}
    assert convert_type(bv, node_ref, registry) == "struct node"
    assert registry["struct node"] == TypeInfo("struct node", 24, TypeEncoding.STRUCT, members=(
        Member("next", 0, "struct node*"), Member("value", 8, "int32_t"), Member("flags", 12, "uint32_t", 99, 5),
        Member(None, 16, "int32_t")))
    assert convert_type(bv, T.named_type_reference("value", type_class=NTR.UnionNamedTypeClass), registry) == \
        "union value"
    assert registry["union value"].encoding is TypeEncoding.UNION and registry["union value"].size == 4
    assert convert_type(bv, derived, registry) == "class Derived"
    assert registry["class Derived"].members == (Member(None, 0, "struct node", inheritance=True),
                                                Member("extra", 24, "int32_t"))
    anonymous = T.structure([(T.char(), "c")])
    first = convert_type(bv, anonymous, registry)
    assert first == "struct <anonymous #1>" and registry[first].anonymous
    assert convert_type(bv, T.structure([(T.char(), "c")]), registry) == first  # same shape, same key
    assert convert_type(bv, T.structure([(T.int(2), "s")]), registry) == "struct <anonymous #2>"
    forward = T.named_type_reference("opaque", type_class=NTR.StructNamedTypeClass)
    assert convert_type(bv, T.pointer(arch, forward), registry) == "struct opaque*"
    assert registry["struct opaque"] == TypeInfo("struct opaque", 0, TypeEncoding.STRUCT, declaration=True)
    missing_enum = T.named_type_reference("mode", 2, type_class=NTR.EnumNamedTypeClass)
    assert convert_type(bv, missing_enum, registry) == "enum mode"
    assert registry["enum mode"] == TypeInfo("enum mode", 2, TypeEncoding.ENUM, declaration=True)
    bv.define_user_type("level", T.enumeration(members=[("LOW", -1), ("HIGH", None)], width=1, sign=True))
    assert convert_type(bv, T.named_type_reference("level", type_class=NTR.EnumNamedTypeClass), registry) == \
        "enum level"
    assert registry["enum level"].enumerators == (Enumerator("LOW", -1), Enumerator("HIGH", 0))
    assert registry["enum level"].target == "int8_t"


def test_convert_arrays_functions_qualifiers_and_typedef_chains():
    bv = make_view()
    arch = bv.arch
    registry: dict[str, TypeInfo] = {}
    assert convert_type(bv, T.array(T.array(T.int(2), 3), 4), registry) == "int16_t[3][4]"
    assert registry["int16_t[3][4]"] == TypeInfo("int16_t[3][4]", 24, TypeEncoding.ARRAY, "int16_t[3]", count=4)
    callback = T.function(T.int(4), [(T.pointer(arch, T.char()), "fmt")], variable_arguments=True)
    assert convert_type(bv, T.pointer(arch, callback), registry) == "int32_t(char*, ...)*"
    assert registry["int32_t(char*, ...)"].params == ("char*",) and registry["int32_t(char*, ...)"].variadic
    constant = T.int(4).mutable_copy()
    constant.const = True
    assert convert_type(bv, T.pointer(arch, constant.immutable_copy()), registry) == "int32_t const*"
    assert registry["int32_t const"] == TypeInfo("int32_t const", 0, TypeEncoding.CONST, "int32_t")
    both = T.void().mutable_copy()
    both.const = both.volatile = True
    assert convert_type(bv, both.immutable_copy(), registry) == "void const volatile"
    assert registry["void const volatile"].target == "void const"
    bv.define_user_type("u32", T.int(4, False))
    bv.define_user_type("DWORD", T.named_type_reference("u32"))
    assert convert_type(bv, T.named_type_reference("DWORD"), registry) == "DWORD"
    assert registry["DWORD"].target == "u32" and registry["u32"].target == "uint32_t"
    bv.define_user_type("uint8_t", T.int(1, False))  # a typedef named like its target: no typedef entry
    assert convert_type(bv, T.named_type_reference("uint8_t"), registry) == "uint8_t"
    assert registry["uint8_t"].encoding is TypeEncoding.UNSIGNED


def test_convert_type_rejects_and_degrades():
    bv = make_view()
    arch = bv.arch
    registry: dict[str, TypeInfo] = {}
    assert convert_type(bv, None, registry) is None
    assert convert_type(bv, T.void(), registry) is None
    assert convert_type(bv, T.int(512), registry) is None  # too wide for a basic type
    assert convert_type(bv, T.named_type_reference("unknown_t"), registry) is None
    bv.define_user_type("loop_t", T.named_type_reference("loop_t"))
    assert convert_type(bv, T.named_type_reference("loop_t"), registry) is None
    assert convert_type(bv, T.array(T.void(), 4), registry) is None  # arrays of void do not exist
    assert convert_type(bv, T.function(T.int(4), [(T.void(), "v")]), registry) is None
    assert convert_type(bv, T.function(T.int(512)), registry) is None
    assert convert_type(bv, bn.Type(bn.TypeClass.VarArgsTypeClass, 0, "..."), registry) is None
    deep = T.int(4)
    for _ in range(12):
        deep = T.pointer(arch, deep)
    assert convert_type(bv, deep, registry) == "int32_t" + "*" * 12
    chain = registry["int32_t" + "*" * 12]
    assert chain.target == "int32_t" + "*" * 11
    deeper = T.int(4)
    for _ in range(bn_adapter._MAX_TYPE_DEPTH + 5):
        deeper = T.pointer(arch, deeper)
    key = convert_type(bv, deeper, registry)
    assert key.startswith("void*") and set(key[4:]) == {"*"}  # the innermost levels degrade to void*
    assert convert_type(bv, T.pointer(arch, T.int(512), width=99), registry) == "void*"

    class Unprintable:
        type_class = bn.TypeClass.IntegerTypeClass
        width = 4

        def __str__(self):
            raise RuntimeError("no printer")

    class BadClass:
        @property
        def type_class(self):
            raise RuntimeError("stale handle")

    assert convert_type(bv, Unprintable(), registry) is None
    assert convert_type(bv, BadClass(), registry) is None
    nameless = T.named_type_reference("x")
    nameless._name = bn.QualifiedName("")
    assert convert_type(bv, nameless, registry) is None


def test_convert_type_pointer_alias_cycle_terminates():
    bv = make_view()
    arch = bv.arch
    bv.define_user_type("PNODE", T.pointer(arch, T.named_type_reference("PNODE")))
    registry: dict[str, TypeInfo] = {}
    assert convert_type(bv, T.named_type_reference("PNODE"), registry) == "PNODE"
    assert registry["PNODE"] == TypeInfo("PNODE", 0, TypeEncoding.TYPEDEF, "PNODE*")
    assert registry["PNODE*"] == TypeInfo("PNODE*", 8, TypeEncoding.POINTER, "PNODE")


def test_type_registry_cap(monkeypatch):
    monkeypatch.setattr(bn_adapter, "MAX_TYPES", 1)
    registry: dict[str, TypeInfo] = {}
    bv = make_view()
    assert convert_type(bv, T.int(4), registry) == "int32_t"
    assert convert_type(bv, T.int(2), registry) is None


def test_data_without_a_representable_type_becomes_a_byte_array():
    bv = make_view()
    bv.define_user_data_var(0x403000, bn.Type(bn.TypeClass.VarArgsTypeClass, 12, "opaque"), "blob")
    bv.define_user_data_var(0x403100, T.named_type_reference("node", type_class=NTR.StructNamedTypeClass), "node")
    bv.define_user_type("node", T.structure_type("struct node", 16))
    by_name = {s.name: s for s in collect(bv).symbols}
    assert (by_name["blob"].type_name, by_name["blob"].size) == ("unsigned char[12]", 12)
    assert (by_name["node"].type_name, by_name["node"].size) == ("struct node", 16)  # size from the type


def test_collect_survives_a_broken_view():
    class BrokenView:
        arch = bn.Architecture["x86"]
        image_base = 0
        start = 0

        @property
        def functions(self):
            raise RuntimeError("database closed")

        def get_symbols_of_type(self, sym_type, start=None, length=None, namespace=None):
            raise RuntimeError("database closed")

    collection = collect(BrokenView())
    assert collection.symbols == () and collection.skipped == 0 and collection.is_empty

    bv = make_view("x86", 0)

    class NamelessSymbol:
        type = bn.SymbolType.FunctionSymbol
        raw_name = full_name = short_name = name = ""

    func = bv.add_function(0x10, "named", size=4)
    func._symbol = NamelessSymbol()
    bv.define_user_symbol(bn.Symbol(bn.SymbolType.DataSymbol, 0x20, "\x00"))
    collection = collect(bv)
    assert collection.symbols == () and collection.skipped == 2


def test_collect_skips_values_that_cannot_be_represented():
    bv = make_view("x86_64", 0)
    top = 0xFFFF_FFFF_FFFF_FFF0
    bv.add_function(top, "edge_fn", address_ranges=[(top, top + 0x100)])
    bv.add_function("not-an-address", "weird_start")  # type: ignore[arg-type]
    bv.define_user_data_var(top, T.array(T.int(4), 0x100), "edge_data")

    class SymbolLess:
        start = 0x40
        symbol = None
        name = "from_function_name"
        address_ranges = [bn.AddressRange(0x40, 0x48)]
        return_type = None
        arch = None

    bv._functions.append(SymbolLess())
    collection = collect(bv)
    assert collection.symbols == (Symbol("from_function_name", 0x40, 8),)
    assert collection.skipped == 3
    assert any("past the end of the 64-bit address space" in detail for detail in collection.skipped_details)
    assert any("cannot be represented" in detail for detail in collection.skipped_details)


def test_progress_and_cancellation():
    bv = make_view()
    for index in range(600):
        bv.add_function(0x401000 + index * 4, f"f{index}", size=4)
    messages = []
    collect(bv, progress=messages.append)
    assert messages[0] == "collecting functions (0/600)" and "collecting functions (512/600)" in messages
    assert messages[-1] == "laying out sections"

    def cancel(message):
        if "256" in message:
            raise ExportCancelled("stop")

    with pytest.raises(ExportCancelled):
        collect(bv, progress=cancel)
    for export, last in ((lambda progress: export_symbol_file(bv, os.devnull + "x", progress=progress),
                          "writing the symbol file"),
                         (lambda progress: export_linker_map(bv, os.devnull + "y", progress=progress),
                          "writing the linker map")):
        seen = []

        def record(message, seen=seen):
            seen.append(message)
            if message.startswith("writing"):
                raise ExportCancelled("stop before writing")

        with pytest.raises(ExportCancelled):
            export(record)
        assert seen[-1] == last


@pytest.mark.parametrize("symbol_type, what", [("FunctionSymbol", "function symbols"),
                                               ("LibraryFunctionSymbol", "function symbols"),
                                               ("LocalLabelSymbol", "labels")])
def test_symbols_without_functions_and_labels_report_progress_and_cancel(symbol_type, what):
    """Unanalysed function symbols and labels used to be walked without one progress or cancel check."""
    bv = make_view()
    for index in range(600):
        bv.define_user_symbol(bn.Symbol(getattr(bn.SymbolType, symbol_type), 0x401000 + index * 4, f"s{index}"))
    options = ExportOptions(include_local_labels=True)
    messages = []
    collect(bv, options, progress=messages.append)
    assert f"collecting {what} (0/600)" in messages and f"collecting {what} (512/600)" in messages

    def cancel(message):
        if message == f"collecting {what} (256/600)":
            raise ExportCancelled("stop")

    with pytest.raises(ExportCancelled):
        collect(bv, options, progress=cancel)


def test_is_auto_name():
    assert is_auto_name("sub_401000") and is_auto_name("data_DEAD") and is_auto_name("j_sub_10")
    assert not is_auto_name("sub_main") and not is_auto_name("main") and not is_auto_name("sub_")


def test_analysis_running():
    assert not analysis_running(make_view())
    assert analysis_running(make_view(analysis_state=bn.AnalysisState.AnalyzeState))

    class NoProgress:
        pass

    assert not analysis_running(NoProgress())


@pytest.mark.parametrize("state, running", [
    (bn.AnalysisState.InitialState, False), (bn.AnalysisState.HoldState, False), (bn.AnalysisState.IdleState, False),
    (bn.AnalysisState.DiscoveryState, True), (bn.AnalysisState.DisassembleState, True),
    (bn.AnalysisState.AnalyzeState, True), (bn.AnalysisState.ExtendedAnalyzeState, True)])
def test_analysis_running_only_in_active_phases(state, running):
    # A held (or never started) analysis does not reach IdleState by itself: waiting for it would never end.
    assert analysis_running(make_view(analysis_state=state)) is running


# -- file naming ----------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "filename, original, stem, module",
    [
        ("/samples/target.exe", None, "target.exe", "target"),
        ("C:\\db\\target.exe.bndb", "", "target.exe", "target"),
        ("/x/My App (x64).dll", None, "My_App__x64_.dll", "My_App__x64_"),
        ("/x/a.bndb", "C:\\bins\\firmware.bin", "firmware.bin", "firmware"),
        ("", "", "symbols", "symbols"),
        ("/x/...", None, "symbols", "symbols"),
        ("/x/.hidden", None, "hidden", "hidden"),
        ("/x/noext", None, "noext", "noext"),
        ("/x/real.bin", "/only/a/directory/", "real.bin", "real"),
    ],
)
def test_bundle_stem_and_module_name(filename, original, stem, module):
    bv = make_view(filename=filename, original_filename=original)
    assert bundle_stem(bv) == stem
    assert module_name(bv) == module


def test_bundle_stem_without_file_metadata():
    class NoFile:
        @property
        def file(self):
            raise RuntimeError("no file")

    assert bundle_stem(NoFile()) == "symbols"


def test_bundle_paths_and_compile_unit_names(tmp_path):
    bv = make_view(filename="C:\\bins\\tool.exe.bndb")
    assert bundle_paths(bv, str(tmp_path)) == tuple(str(tmp_path / ("tool.exe" + suffix))
                                                     for suffix in (".sym.elf", ".map", ".gdb", ".lldb"))
    bv.add_function(0x401000, "main", size=4)
    collection = collect(bv)
    assert collection.cu_name == "tool.exe" and collection.comp_dir == "C:\\bins"
    relative = make_view(filename="tool")
    relative.add_function(0x401000, "main", size=4)
    assert collect(relative).comp_dir is None and collect(relative).cu_name == "tool"
    directory_only = make_view(filename="/x/real.bin", original_filename="/only/a/directory/")
    directory_only.add_function(0x401000, "main", size=4)
    assert (collect(directory_only).cu_name, collect(directory_only).comp_dir) == ("real.bin", "/x")
    nameless = make_view(filename="")
    nameless.add_function(0x401000, "main", size=4)
    assert collect(nameless).cu_name == "exported_symbols"


# -- exports ---------------------------------------------------------------------------------------------


def test_export_symbol_file_round_trips(view, tmp_path):
    path = tmp_path / "out.sym.elf"
    report = export_symbol_file(view, str(path))
    assert report.paths == (str(path),) and (report.functions, report.objects, report.types) == (4, 6, 5)
    result = read_symbol_file(path.read_bytes(), 0x400000)
    assert result.symbols == EXPECTED and result.types == EXPECTED_TYPES
    assert not [name for name in os.listdir(tmp_path) if name.endswith(".tmp")]
    text = "\n".join(report.instructions)
    quoted = '"' + str(path).replace("\\", "\\\\") + '"'
    assert f"add-symbol-file {quoted} -o BASE-0x400000" in text and "target modules load" in text
    assert f"target modules add {quoted}" in text and '--file "out.sym.elf" --slide BASE-0x400000' in text
    assert "BASE+0x0" in text
    odd = tmp_path / "back`tick.elf"
    lldb_text = "\n".join(export_symbol_file(view, str(odd)).instructions)
    assert "target modules add FILE" in lldb_text  # LLDB would evaluate the backtick: show a placeholder


def test_export_symbol_file_without_dwarf_and_rebased(view, tmp_path):
    path = tmp_path / "plain.elf"
    report = export_symbol_file(view, str(path), ExportOptions(include_dwarf=False), base=0)
    result = read_symbol_file(path.read_bytes(), 0)
    assert not result.has_dwarf and report.types == 0 and not report.types_supported
    assert [s.addr for s in result.symbols] == [s.addr for s in EXPECTED]
    assert report.instructions == ()
    with pytest.raises(ExportError, match="below the module's lowest mapped address"):
        export_symbol_file(view, str(path), base=True)  # type: ignore[arg-type]


def test_export_linker_map(view, tmp_path):
    path = tmp_path / "target.map"
    report = export_linker_map(view, str(path))
    text = path.read_text(encoding="utf-8")
    assert text.startswith(" target\n") and report.types == 0 and not report.types_supported
    parsed = parse_linker_map(text)
    assert parsed.preferred_base == 0x400000 and parsed.entry_point == (1, 0)
    assert [(s.name, s.addr, s.kind) for s in symbols_from_map(parsed)] == [(s.name, s.addr, s.kind) for s in EXPECTED]
    assert "section" in report.instructions[0] and "types" not in report.summary()


def test_linker_map_uses_the_binary_sections(tmp_path):
    bv = make_view(filename="/x/app.exe")
    bv.add_section(".text", 0x401000, 0x1000, bn.SectionSemantics.ReadOnlyCodeSectionSemantics)
    bv.add_section(".rdata", 0x402000, 0x800, bn.SectionSemantics.ReadOnlyDataSectionSemantics)
    bv.add_section(".data", 0x403000, 0x200, bn.SectionSemantics.ReadWriteDataSectionSemantics)
    bv.define_auto_symbol(bn.Symbol(bn.SymbolType.DataSymbol, 0x400000, "__dos_header"))
    bv.add_function(0x401010, "main", size=0x10)
    bv.add_function(0x401100, "helper", size=0x10, binding=bn.SymbolBinding.LocalBinding)
    bv.define_user_data_var(0x403010, T.int(4), "counter")
    export_linker_map(bv, str(tmp_path / "app.map"))
    parsed = parse_linker_map((tmp_path / "app.map").read_text(encoding="utf-8"))
    assert [(s.number, s.name, s.length, s.klass) for s in parsed.sections] == [
        (1, ".text", 0x1000, "CODE"), (2, ".rdata", 0x800, "DATA"), (3, ".data", 0x200, "DATA")]
    publics = {p.name: p for p in parsed.publics}
    assert (publics["__dos_header"].section, publics["__dos_header"].offset) == (0, 0x400000)
    assert (publics["main"].section, publics["main"].offset) == (1, 0x10)
    assert (publics["counter"].section, publics["counter"].offset) == (3, 0x10)
    assert publics["helper"].static and parsed.entry_point == (0, 0x400000)


def test_export_bundle(view, tmp_path):
    report = export_bundle(view, str(tmp_path), runtime_base=0x7FF600000000)
    names = sorted(os.listdir(tmp_path))
    assert names == ["target.exe.gdb", "target.exe.lldb", "target.exe.map", "target.exe.sym.elf"]
    assert len(report.paths) == 4 and report.functions == 4
    elf_path = os.path.abspath(tmp_path / "target.exe.sym.elf")
    gdb = check_script((tmp_path / "target.exe.gdb").read_text(encoding="utf-8"), "gdb")
    assert gdb.symbol_files == (elf_path,)
    assert gdb.variables == (("$sym_base", 0x7FF600000000),)
    assert gdb.sections == () and gdb.addresses[0] == 0x7FF600000000  # one .text section, passed positionally
    assert gdb.addresses[1] == 0x7FF600001000
    lldb = check_script((tmp_path / "target.exe.lldb").read_text(encoding="utf-8"), "lldb")
    assert lldb.symbol_files == (elf_path, "target.exe.sym.elf") and lldb.addresses[-1] == 0x7FF600004000
    assert lldb.addresses[0] == 0x7FF600000000 - 0x400000
    assert read_symbol_file((tmp_path / "target.exe.sym.elf").read_bytes(), 0x400000).symbols == EXPECTED
    again = tmp_path / "again"
    again.mkdir()
    export_bundle(view, str(again))
    first = (tmp_path / "target.exe.map").read_bytes()
    assert (again / "target.exe.map").read_bytes() == first
    default_gdb = check_script((again / "target.exe.gdb").read_text(encoding="utf-8"), "gdb")
    assert default_gdb.addresses[0] == 0x400000
    markdown = report.markdown()
    assert "source " in markdown and "command source " in markdown and "$sym_base" in markdown


def test_export_bundle_validates_the_directory(view, tmp_path):
    with pytest.raises(ExportError, match="does not exist"):
        export_bundle(view, str(tmp_path / "missing"))
    with pytest.raises(ExportError, match="required"):
        export_bundle(view, "")


def test_export_bundle_writes_nothing_when_generation_fails(tmp_path):
    bv = make_view(filename="/x/app")
    bv.add_function(0x401000, "f", size=4)
    target = tmp_path / "bad`dir"
    target.mkdir()
    with pytest.raises(ExportError, match="backtick"):
        export_bundle(bv, str(target))
    assert os.listdir(target) == []


def test_export_bundle_replaces_all_files_or_none(tmp_path, monkeypatch):
    bv = make_view(filename="/x/app")
    bv.add_function(0x401000, "f", size=4)
    for path in bundle_paths(bv, str(tmp_path)):
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("old")
    real_replace = os.replace
    calls = []

    def failing_replace(source, target):
        calls.append(target)
        if str(target).endswith(".gdb") and str(source).endswith(".tmp"):
            raise OSError("disk full")
        return real_replace(source, target)

    monkeypatch.setattr(bn_adapter.os, "replace", failing_replace)
    with pytest.raises(OSError, match="disk full"):
        export_bundle(bv, str(tmp_path))
    monkeypatch.setattr(bn_adapter.os, "replace", real_replace)
    assert sorted(os.listdir(tmp_path)) == ["app.gdb", "app.lldb", "app.map", "app.sym.elf"]
    assert all(open(path, encoding="utf-8").read() == "old" for path in bundle_paths(bv, str(tmp_path)))
    export_bundle(bv, str(tmp_path))
    assert all(open(path, "rb").read() != b"old" for path in bundle_paths(bv, str(tmp_path)))


def test_nothing_to_export_writes_nothing_and_explains(tmp_path):
    bv = make_view(filename="/x/stripped")
    bv.add_function(0x401000, None, size=4)
    bv.add_function(0x401010, "puts", symbol_type=bn.SymbolType.ImportedFunctionSymbol)
    bv.add_function(0x500000, "far", symbol_type=bn.SymbolType.ExternalSymbol)
    bv.add_function(0x3F0000, "too_low", size=4)
    options = ExportOptions(include_auto_names=False, include_import_stubs=False, include_data=False)
    for export in (lambda: export_symbol_file(bv, str(tmp_path / "a.elf"), options),
                   lambda: export_linker_map(bv, str(tmp_path / "a.map"), options),
                   lambda: export_bundle(bv, str(tmp_path), options)):
        with pytest.raises(NothingToExport) as info:
            export()
        text = info.value.explanation
        assert "no files were written" in text and "symbol_exporter.includeAutoNames" in text
        assert "symbol_exporter.includeImportStubs" in text and "never exported" in text
        assert "symbol_exporter.includeDataSymbols" in text and "too_low at 0x3f0000" in text
    assert os.listdir(tmp_path) == []
    empty = make_view()
    with pytest.raises(NothingToExport, match="no named functions or data symbols"):
        export_linker_map(empty, str(tmp_path / "e.map"))
    report = export_linker_map(empty, str(tmp_path / "e.map"), allow_empty=True)
    assert report.functions == 0 and (tmp_path / "e.map").exists()


def test_write_file_atomic(tmp_path):
    path = tmp_path / "file.bin"
    write_file_atomic(str(path), b"first")
    write_file_atomic(str(path), b"second")
    assert path.read_bytes() == b"second"
    directory = tmp_path / "occupied"
    directory.mkdir()
    with pytest.raises(OSError):
        write_file_atomic(str(directory), b"data")
    assert sorted(os.listdir(tmp_path)) == ["file.bin", "occupied"]


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root may write read-only files")
def test_write_files_atomic_refuses_a_read_only_target(tmp_path):
    """A read-only target used to be swapped out, leaving a hidden .bak behind on Windows."""
    locked, other = tmp_path / "x.sym.elf", tmp_path / "x.map"
    locked.write_bytes(b"old")
    os.chmod(locked, stat.S_IREAD)
    try:
        with pytest.raises(PermissionError):
            write_files_atomic([(str(other), b"map"), (str(locked), b"new")])
        assert locked.read_bytes() == b"old" and not os.access(locked, os.W_OK)
        assert sorted(os.listdir(tmp_path)) == ["x.sym.elf"]
    finally:
        os.chmod(locked, stat.S_IREAD | stat.S_IWRITE)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permission bits")
def test_write_file_atomic_keeps_the_permission_bits(tmp_path):
    path = tmp_path / "private.sym.elf"
    path.write_bytes(b"old")
    os.chmod(path, 0o600)
    write_file_atomic(str(path), b"new")
    assert path.read_bytes() == b"new" and stat.S_IMODE(os.stat(path).st_mode) == 0o600


def test_write_files_atomic_cleans_up_failed_writes(tmp_path):
    good = tmp_path / "good.bin"
    missing_dir = tmp_path / "missing" / "x.bin"
    with pytest.raises(OSError):
        write_files_atomic([(str(good), b"1"), (str(missing_dir), b"2")])
    assert os.listdir(tmp_path) == []
    write_files_atomic([(str(good), b"1"), (str(tmp_path / "other.bin"), b"2")])
    assert sorted(os.listdir(tmp_path)) == ["good.bin", "other.bin"]


def test_export_report_summary():
    report = ExportReport(("a.elf",), 2, 1, 3, 0)
    assert report.summary() == "exported 2 functions, 1 data symbol and 3 types to a.elf"
    assert "(4 entries skipped)" in ExportReport(("a", "b"), 0, 0, 0, 4).summary()
    assert "(1 entry skipped)" in ExportReport(("a",), 1, 1, 1, 1).summary()
    no_types = ExportReport(("a.map",), 1, 2, 0, 0, types_supported=False)
    assert no_types.summary() == "exported 1 function and 2 data symbols to a.map"
    detailed = ExportReport(("a.elf",), 1, 0, 0, 3, skipped_details=("x at 0x1: why",), instructions=("Load it.",))
    markdown = detailed.markdown()
    assert markdown.startswith("**Exported 1 function, 0 data symbols and 0 types.**")
    assert "* `a.elf`" in markdown and "Load it." in markdown and "* x at 0x1: why" in markdown
    assert "* ... and 2 more" in markdown and "3 entries could not be exported" in markdown


def test_adapter_module_does_not_keep_view_state(view):
    before = {name: value for name, value in vars(bn_adapter).items() if not name.startswith("__")}
    collect(view)
    after = {name: value for name, value in vars(bn_adapter).items() if not name.startswith("__")}
    assert before.keys() == after.keys()


def test_load_instructions_handle_sections_below_the_base_and_missing_text(tmp_path):
    bv = make_view("x86", 0x8001000, size=0x10, filename="/fw/boot.bin",
                   segments=[bn.Segment(0x8000000, 0x1000, bn.SegmentFlag.SegmentReadable),
                             bn.Segment(0x8001000, 0x1000, bn.SegmentFlag.SegmentReadable
                                        | bn.SegmentFlag.SegmentWritable)])
    bv.define_user_data_var(0x8000000, T.int(4), "vectors")
    bv.define_user_data_var(0x8001010, T.int(4), "state")
    report = export_symbol_file(bv, str(tmp_path / "boot.elf"))
    text = "\n".join(report.instructions)
    assert 'add-symbol-file "' in text and " BASE-0x1000 -s .rodata BASE-0x1000 -s .data BASE+0x0" in text
    assert "-o BASE-0x8001000" in text


# -- overlay sections, PE modules in LLDB, verification lookups --------------------------------------


def test_tls_template_and_overhanging_sections_are_overlays():
    bv = make_view(segments=[bn.Segment(0x403000, 0x1000, bn.SegmentFlag.SegmentReadable
                                        | bn.SegmentFlag.SegmentWritable)])
    bv.add_section(".tdata", 0x403DE0, 0x10, bn.SectionSemantics.ReadWriteDataSectionSemantics)
    bv.add_section(".tbss", 0x403DF0, 0x10, bn.SectionSemantics.ReadWriteDataSectionSemantics)
    bv.add_section(".init_array", 0x403DF0, 0x8, bn.SectionSemantics.ReadWriteDataSectionSemantics)
    bv.add_section(".fini_array", 0x403DF8, 0x8, bn.SectionSemantics.ReadWriteDataSectionSemantics)
    bv.add_section(".tbss.hot", 0x403E00, 0x10)
    bv.add_section(".overhang", 0x403F00, 0x200)  # extends past the end of its segment
    sections = {section.name: section for section in view_sections(bv, 0x400000)}
    assert [name for name, section in sections.items() if section.overlay] == [".tbss", ".tbss.hot", ".overhang"]
    assert not sections[".tdata"].overlay and not sections[".init_array"].overlay
    bv.define_user_data_var(0x403DF0, T.pointer(bv.arch, T.void()), "__frame_dummy_init_array_entry")
    collection = collect(bv)
    layout = {section.name: section for section in collection.sections}
    assert ".tbss" not in layout and ".init_array" in layout and ".fini_array" in layout
    entry = next(symbol for symbol in collection.symbols if symbol.name == "__frame_dummy_init_array_entry")
    assert layout[".init_array"].contains(entry.addr)


def _pe_view(tmp_path):
    bv = make_view(filename=str(tmp_path / "app.exe"))
    bv.add_function(0x401000, "main", size=0x40)
    bv.define_user_data_var(0x403000, T.int(4), "counter")
    return bv


@pytest.mark.parametrize("dwarf", [True, False])
def test_pe_modules_load_the_symbol_file_as_a_separate_module_in_lldb(tmp_path, monkeypatch, dwarf):
    uuid = bytes(range(16)) + b"\x00\x00\x00\x01"
    monkeypatch.setattr(bn_adapter, "view_identity", lambda bv: BinaryIdentity("pe", uuid, bytes(range(16))))
    bv = _pe_view(tmp_path)
    options = ExportOptions(include_dwarf=dwarf)
    report = export_symbol_file(bv, str(tmp_path / "app.sym.elf"), options)
    assert read_build_id(read_elf((tmp_path / "app.sym.elf").read_bytes())) == uuid  # the note is still there
    text = "\n".join(report.instructions)
    assert "target symbols add" not in text.replace("with `target symbols add`", "")
    assert "target modules add" in text and "--slide BASE-0x400000" in text and "only the DWARF part" in text
    export_bundle(bv, str(tmp_path), options)
    lldb = (tmp_path / "app.exe.lldb").read_text(encoding="utf-8")
    check = check_script(lldb, "lldb")
    assert [command.words[:3] for command in check.commands[:2]] == [
        ("target", "modules", "add"), ("target", "modules", "load")]
    assert all(command.words[:3] != ("target", "symbols", "add") for command in check.commands)
    assert "00010203-0405-0607-0809-0A0B0C0D0E0F-00000001" in lldb and "not an ELF file" in lldb


def test_elf_modules_still_attach_by_build_id(tmp_path, monkeypatch):
    monkeypatch.setattr(bn_adapter, "view_identity", lambda bv: BinaryIdentity("elf", b"\x01" * 20, b"\x01" * 20))
    bv = _pe_view(tmp_path)
    for dwarf in (True, False):
        report = export_symbol_file(bv, str(tmp_path / "app.sym.elf"), ExportOptions(include_dwarf=dwarf))
        assert "    target symbols add" in "\n".join(report.instructions)
        assert "only the DWARF part" not in "\n".join(report.instructions)


def test_verification_lookups_prefer_functions_over_loader_header_symbols(tmp_path):
    bv = make_view(filename=str(tmp_path / "app.exe"),
                   segments=[bn.Segment(0x400000, 0x1000, bn.SegmentFlag.SegmentReadable),
                             bn.Segment(0x401000, 0x1000, bn.SegmentFlag.SegmentReadable
                                        | bn.SegmentFlag.SegmentExecutable),
                             bn.Segment(0x403000, 0x1000, bn.SegmentFlag.SegmentReadable
                                        | bn.SegmentFlag.SegmentWritable)])
    bv.add_section(".text", 0x401000, 0x1000, bn.SectionSemantics.ReadOnlyCodeSectionSemantics)
    bv.add_section(".data", 0x403000, 0x1000, bn.SectionSemantics.ReadWriteDataSectionSemantics)
    for offset, name in enumerate(("__dos_header", "__dos_stub", "__rich_header", "__coff_header",
                                   "__pe64_optional_header", "__section_headers")):
        bv.define_auto_symbol(bn.Symbol(bn.SymbolType.DataSymbol, 0x400000 + offset * 0x40, name))
    for index in range(10):
        bv.add_function(0x401000 + index * 0x100, f"f{index}", size=0x10)
    bv.define_user_data_var(0x403000, T.int(4), "counter")
    export_bundle(bv, str(tmp_path), ExportOptions(verify_limit=4))
    gdb = check_script((tmp_path / "app.exe.gdb").read_text(encoding="utf-8"), "gdb")
    lookups = gdb.addresses[1:]
    assert len(lookups) == 4 and 0x403000 in lookups  # every real section is checked once
    assert all(0x401000 <= address < 0x402000 for address in lookups if address != 0x403000)
    assert not any(address < 0x401000 for address in lookups)  # no header symbol takes a lookup


# -- large and hostile inputs ----------------------------------------------------------------------------


def test_sections_whose_long_names_share_a_prefix_export(tmp_path):
    """Names are cut to 128 characters; numbering the clash used to loop forever."""
    prefix = "s" * 128
    bv = make_view(filename="/x/app")
    bv.add_section(prefix + "a" * 72, 0x401000, 0x100, bn.SectionSemantics.ReadOnlyCodeSectionSemantics)
    bv.add_section(prefix + "b" * 72, 0x402000, 0x100, bn.SectionSemantics.ReadOnlyCodeSectionSemantics)
    bv.add_function(0x401000, "f", size=4)
    bv.add_function(0x402000, "g", size=4)
    assert [section.name for section in view_sections(bv)] == [prefix, prefix]
    export_bundle(bv, str(tmp_path))
    numbered = prefix[:126] + ".1"
    assert [section.name for section in collect(bv).sections] == [prefix, numbered]
    image = read_elf((tmp_path / "app.sym.elf").read_bytes())
    assert {prefix, numbered} <= {section.name for section in image.sections}
    gdb = check_script((tmp_path / "app.gdb").read_text(encoding="utf-8"), "gdb")
    assert gdb.sections == ((prefix, 0x401000), (numbered, 0x402000)) and gdb.addresses[0] == 0x401000


def test_bundle_for_a_view_with_thousands_of_sections(tmp_path):
    """The add-symbol-file line lists every section; about 1,500 of them used to fail the script check."""
    count = 3000
    bv = make_view(size=0x100000, filename="/x/objects.o")
    for index in range(count):
        bv.add_section(f".text.function_with_a_long_name_{index:04d}", 0x400000 + index * 0x100, 0x80,
                       bn.SectionSemantics.ReadOnlyCodeSectionSemantics)
    for index in range(0, count, 300):
        bv.add_function(0x400000 + index * 0x100, f"f{index}", size=8)
    report = export_bundle(bv, str(tmp_path))
    assert len(report.paths) == 4
    gdb = check_script((tmp_path / "objects.o.gdb").read_text(encoding="utf-8"), "gdb")
    assert len(gdb.sections) == count and gdb.addresses[0] == 0x400000  # no .text: the first is positional too
    assert gdb.sections[-1] == (f".text.function_with_a_long_name_{count - 1:04d}", 0x400000 + (count - 1) * 0x100)
    image = read_elf((tmp_path / "objects.o.sym.elf").read_bytes())
    assert sum(section.name.startswith(".text.function_with") for section in image.sections) == count


def test_many_unnamed_unions_are_matched_without_rescanning_the_registry(monkeypatch):
    """Finding an identical unnamed aggregate used to compare it with every registered one (minutes for 5,000)."""
    count = 5000
    bv = make_view(size=0x10000)
    for index in range(count):
        union = T.structure([bn.StructureMember(T.int(4), "a", 0), bn.StructureMember(T.array(T.char(), index + 1),
                                                                                       "b", 0)],
                            type=bn.StructureVariant.UnionStructureType)
        record = T.structure_type(f"struct S{index}", union.width, [bn.StructureMember(union, "u", 0)])
        address = 0x400000 + index * 8
        bv._data_vars[address] = bn.DataVariable(bv, address, record)
        bv._symbols.append(bn.Symbol(bn.SymbolType.DataSymbol, address, f"var{index}"))
    calls = []
    real_replace = bn_adapter.replace

    def counting_replace(*args, **kwargs):
        calls.append(1)
        return real_replace(*args, **kwargs)

    monkeypatch.setattr(bn_adapter, "replace", counting_replace)
    collection = collect(bv)
    unions = {info.name: info for info in collection.types if info.name.startswith("union <anonymous #")}
    assert len(unions) == count and "union <anonymous #1>" in unions and f"union <anonymous #{count}>" in unions
    assert len(calls) <= len(collection.types) + count
    by_name = {symbol.name: symbol for symbol in collection.symbols}
    assert by_name["var0"].type_name == "struct S0" and by_name[f"var{count - 1}"].type_name == f"struct S{count - 1}"


def test_shared_unnamed_types_are_converted_once(monkeypatch):
    """Each level uses the level below twice: without memoisation the conversion doubles with every level."""
    bv = make_view()
    inner = T.structure([(T.int(4), "x")])
    for _ in range(40):
        inner = T.structure([(inner, "a"), (inner, "b")])
    calls = []
    real_key = bn_adapter._TypeConverter.key

    def counting_key(self, bn_type, depth=0):
        calls.append(depth)
        return real_key(self, bn_type, depth)

    monkeypatch.setattr(bn_adapter._TypeConverter, "key", counting_key)
    registry: dict[str, TypeInfo] = {}
    assert convert_type(bv, inner, registry) == "struct <anonymous #41>"
    assert len(calls) < 500
    expected = {
        "int32_t": TypeInfo("int32_t", 4, TypeEncoding.SIGNED),
        "struct <anonymous #1>": TypeInfo("struct <anonymous #1>", 4, TypeEncoding.STRUCT,
                                          members=(Member("x", 0, "int32_t"),), anonymous=True),
    }
    for level in range(1, 41):
        below = f"struct <anonymous #{level}>"
        expected[f"struct <anonymous #{level + 1}>"] = TypeInfo(
            f"struct <anonymous #{level + 1}>", 4 << level, TypeEncoding.STRUCT,
            members=(Member("a", 0, below), Member("b", 2 << level, below)), anonymous=True)
    assert registry == expected


def test_pointers_of_another_width_get_their_own_type(tmp_path):
    bv = make_view(filename="/x/app")
    arch = bv.arch
    record = T.structure_type("struct record", 16, [bn.StructureMember(T.pointer(arch, T.void(), width=4), "low", 0),
                                                    bn.StructureMember(T.pointer(arch, T.void()), "full", 8)])
    registry: dict[str, TypeInfo] = {}
    assert convert_type(bv, record, registry) == "struct record"
    assert registry["void*"] == TypeInfo("void*", 8, TypeEncoding.POINTER)
    assert registry["void* __ptr32"] == TypeInfo("void* __ptr32", 4, TypeEncoding.POINTER)
    members = (Member("low", 0, "void* __ptr32"), Member("full", 8, "void*"))
    assert registry["struct record"].members == members
    bv.define_user_data_var(0x403000, record, "rec")
    export_symbol_file(bv, str(tmp_path / "app.elf"))
    types = {info.name: info for info in read_symbol_file((tmp_path / "app.elf").read_bytes(), 0x400000).types}
    assert (types["void* __ptr32"].size, types["void*"].size) == (4, 8)
    assert types["struct record"].members == members


def test_details_beyond_the_format_limits_do_not_drop_the_function(tmp_path):
    """Too many chunks, parameters or scopes used to skip the whole function (and its aliases) from every output."""
    bv = make_view(size=0x20000, filename="/x/app")
    chunks = [(0x401000 + index * 0x10, 0x401000 + index * 0x10 + 8) for index in range(MAX_RANGES + 904)]
    bv.add_function(0x401000, "many_chunks", address_ranges=chunks)
    bv.add_function(0x41F000, "wide", size=8,
                    params=[(T.int(4), f"p{index}") for index in range(MAX_PARAMETERS + 76)])
    qualified = "::".join(f"n{index}" for index in range(MAX_SCOPE_DEPTH + 6)) + "::deep"
    bv.add_function(0x41F100, "_ZN2n04deepEv", full_name=qualified + "()", short_name=qualified, size=8)
    collection = collect(bv)
    assert collection.skipped == 0 and collection.skipped_details == ()
    by_name = {symbol.name: symbol for symbol in collection.symbols}
    assert by_name["many_chunks"].ranges == () and by_name["many_chunks"].size == 8
    assert by_name["wide"].params is None and not by_name["wide"].variadic
    deep = by_name["_ZN2n04deepEv"]
    assert (deep.scope, deep.debug_name, deep.linkage_name) == ((), None, "_ZN2n04deepEv")
    export_symbol_file(bv, str(tmp_path / "app.elf"))
    exported = {symbol.name: symbol for symbol in read_symbol_file((tmp_path / "app.elf").read_bytes(),
                                                                   0x400000).symbols}
    assert {"many_chunks", "wide", "_ZN2n04deepEv"} <= set(exported)
    assert exported["many_chunks"].ranges == () and exported["wide"].params is None
    assert exported["_ZN2n04deepEv"].scope == ()


def test_report_markdown_escapes_names_from_the_binary():
    detail = "[a](file:///x) <img src=y> `z` at 0x1: why"
    markdown = ExportReport(("a.elf",), 1, 0, 0, 1, skipped_details=(detail,)).markdown()
    line = next(line for line in markdown.splitlines() if line.endswith("why"))
    assert line == "* \\[a\\]\\(file:///x\\) \\<img src=y\\> \\`z\\` at 0x1: why"
    body = line[2:]
    for index, char in enumerate(body):
        if char in "[]()<>`":
            assert body[index - 1] == "\\", (index, char)
    long = ExportReport(("a.elf",), 1, 0, 0, 1, skipped_details=("x" * 5000 + "\x1b",)).markdown()
    assert "* " + "x" * 300 + "...\n" in long and "x" * 301 not in long


def test_control_characters_in_names_do_not_reach_the_outputs(tmp_path):
    bv = make_view(filename="/x/app")
    bv.add_function(0x401000, "evil\x1b]52;c;AAAA\x07", size=4)
    assert [symbol.name for symbol in collect(bv).symbols] == ["evil?]52;c;AAAA?"]
    export_symbol_file(bv, str(tmp_path / "app.elf"))
    names = [symbol.name for symbol in read_symbol_file((tmp_path / "app.elf").read_bytes(), 0x400000).symbols]
    assert names == ["evil?]52;c;AAAA?"]


@pytest.mark.parametrize(
    "filename, stem",
    [
        ("/x/nul.dll", "_nul.dll"),
        ("/x/CON", "_CON"),
        ("C:\\db\\com1.sys.bndb", "_com1.sys"),
        ("/x/Lpt9.bin", "_Lpt9.bin"),
        ("/x/aux.c.o", "_aux.c.o"),
        ("/x/console.exe", "console.exe"),
        ("/x/nullify.bin", "nullify.bin"),
        ("/x/com10.sys", "com10.sys"),
    ],
)
def test_bundle_stem_avoids_windows_device_names(filename, stem):
    assert bundle_stem(make_view(filename=filename)) == stem


def _one_function_view():
    bv = make_view(filename="/x/app")
    bv.add_function(0x401000, "main", size=4)
    return bv


def test_temporary_names_are_random_and_retried_when_taken(tmp_path, monkeypatch):
    names = iter(["taken", "fresh"])
    monkeypatch.setattr(bn_adapter.secrets, "token_hex", lambda nbytes: next(names))
    (tmp_path / ".out.elf.taken.tmp").write_bytes(b"someone else's")
    export_symbol_file(_one_function_view(), str(tmp_path / "out.elf"))
    assert (tmp_path / ".out.elf.taken.tmp").read_bytes() == b"someone else's"  # never opened or removed
    assert sorted(os.listdir(tmp_path)) == [".out.elf.taken.tmp", "out.elf"]
    assert read_symbol_file((tmp_path / "out.elf").read_bytes(), 0x400000).symbols[0].name == "main"
    monkeypatch.setattr(bn_adapter.secrets, "token_hex", lambda nbytes: "taken")
    with pytest.raises(FileExistsError, match="cannot create a temporary file"):
        write_file_atomic(str(tmp_path / "out.elf"), b"new")
    assert (tmp_path / "out.elf").read_bytes() != b"new"


@pytest.mark.skipif(sys.platform == "win32", reason="symbolic links need privileges on Windows")
def test_planted_symbolic_links_at_the_old_temporary_names_are_not_followed(tmp_path):
    victim = tmp_path / "victim.txt"
    victim.write_bytes(b"precious")
    planted = [tmp_path / f".out.elf.{os.getpid()}.{suffix}" for suffix in ("tmp", "bak")]
    for link in planted:
        os.symlink(victim, link)  # the predictable names the previous scheme used
    (tmp_path / "out.elf").write_bytes(b"old")  # an existing target is backed up too
    export_symbol_file(_one_function_view(), str(tmp_path / "out.elf"))
    assert victim.read_bytes() == b"precious"
    assert all(os.path.islink(link) for link in planted)
    assert read_symbol_file((tmp_path / "out.elf").read_bytes(), 0x400000).symbols[0].name == "main"
    assert sorted(os.listdir(tmp_path)) == sorted([link.name for link in planted] + ["out.elf", "victim.txt"])


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permission bits")
def test_exported_files_get_the_permissions_the_umask_allows(tmp_path):
    mask = os.umask(0)
    os.umask(mask)
    export_symbol_file(_one_function_view(), str(tmp_path / "out.elf"))
    assert stat.S_IMODE(os.stat(tmp_path / "out.elf").st_mode) == 0o666 & ~mask


def test_section_and_module_lookups_scale_with_many_segments():
    """Each section and import used to scan every segment: 20000 x 20000 took ~16 s on the fake view."""
    import time

    count = 30_000
    segments = [bn.Segment(0x400000 + index * 0x100, 0x100) for index in range(count)]
    bv = bn.BinaryView(b"\x00" * 0x100, 0x400000, arch=bn.Architecture["x86_64"], segments=segments)
    for index in range(count):
        bv.add_section(f".s{index}", 0x400000 + index * 0x100, 0x80)
    started = time.monotonic()
    sections = view_sections(bv)
    elapsed = time.monotonic() - started
    if os.environ.get("SYMBOL_EXPORTER_PERF"):
        assert elapsed < 10  # only catches the quadratic scan, never a slow machine
    assert len(sections) == count and sections[-1].start == (count - 1) * 0x100


def test_segment_and_range_lookups_keep_first_match_semantics():
    finder = bn_adapter._segment_finder([(0, 100, True, False), (50, 60, False, True), (200, 300, False, False)])
    assert finder(55) == (0, 100, True, False) and finder(150) is None and finder(250)[0] == 200
    disjoint = bn_adapter._segment_finder([(10, 20, True, False), (20, 30, False, True)])
    assert disjoint(9) is None and disjoint(19)[0] == 10 and disjoint(20)[0] == 20 and disjoint(30) is None
    assert bn_adapter._segment_finder([])(0) is None
    ranges = bn_adapter._Ranges([(50, 60), (0, 10), (5, 20), (30, 30), (20, 25)])
    assert [address in ranges for address in (0, 19, 20, 24, 25, 30, 49, 50, 59, 60)] == \
        [True, True, True, True, False, False, False, True, True, False]
    assert 0 not in bn_adapter._Ranges([])


def test_imports_inside_and_outside_the_module_with_many_external_ranges():
    bv = make_view()
    for index in range(50):
        bv.add_section(f".extern{index}", 0x900000 + index * 0x10, 0x10, bn.SectionSemantics.ExternalSectionSemantics)
    bv.define_user_symbol(bn.Symbol(bn.SymbolType.ImportAddressSymbol, 0x402000, "inside"))
    bv.define_user_symbol(bn.Symbol(bn.SymbolType.ImportAddressSymbol, 0x900120, "external"))
    collection = collect(bv, ExportOptions(include_import_stubs=True))
    assert [symbol.name for symbol in collection.symbols] == ["__imp_inside"]


def test_data_past_the_end_of_a_32_bit_address_space_is_cut_not_fatal(tmp_path):
    """One 4 GiB variable (or one running past 2**32) used to make the whole ELF export fail."""
    bv = make_view("x86")
    bv.add_function(0x401000, "main", size=0x40)
    bv.define_user_data_var(0x402000, T.array(T.char(), 0x100000000), "huge")
    bv.define_user_symbol(bn.Symbol(bn.SymbolType.DataSymbol, 0xFFFFFF00, "tail"))
    bv.define_user_data_var(0xFFFFFF00, T.array(T.char(), 0x200), "tail")
    path = tmp_path / "x.sym.elf"
    export_symbol_file(bv, str(path))
    sizes = {symbol.name: (symbol.addr, symbol.size) for symbol in read_symbol_file(path.read_bytes(), 0x400000).symbols}
    assert sizes["main"] == (0x1000, 0x40)
    assert sizes["huge"] == (0x2000, 0x100000000 - 0x402000)
    assert sizes["tail"] == (0xFFFFFF00 - 0x400000, 0x100)
    export_bundle(bv, str(tmp_path))  # the ELF, map and scripts all succeed


def _named_struct_graph(bv, edges):
    """``struct G<i>`` with one pointer member per entry of ``edges[i]`` and an ``int x``."""
    arch = bv.arch
    for index, targets in enumerate(edges):
        members = [bn.StructureMember(T.pointer(arch, T.named_type_reference(f"G{target}",
                                                                              type_class=NTR.StructNamedTypeClass)),
                                      f"p{slot}", slot * 8) for slot, target in enumerate(targets)]
        members.append(bn.StructureMember(T.int(4), "x", len(targets) * 8))
        bv.define_user_type(f"G{index}", T.structure_type(f"struct G{index}", len(targets) * 8 + 8, members))
    return T.pointer(arch, T.named_type_reference("G0", type_class=NTR.StructNamedTypeClass))


def _check_named_graph(types, edges):
    for index, targets in enumerate(edges):
        info = types[f"struct G{index}"]
        assert [member.type_name for member in info.members] == [f"struct G{target}*" for target in targets] + \
            ["int32_t"], f"struct G{index}"


def test_long_chains_of_named_structures_keep_their_member_types():
    """A chain of 40 named structures used to come out with 'struct S31' { void* next } and S32..S39 missing."""
    import random

    chain = [[(index + 1) % 40] for index in range(40)]
    bv = make_view()
    bv.add_function(0x401000, "main", size=0x40, return_type=_named_struct_graph(bv, chain))
    _check_named_graph({info.name: info for info in collect(bv).types}, chain)
    registry: dict[str, TypeInfo] = {}
    assert convert_type(bv, T.named_type_reference("G0", type_class=NTR.StructNamedTypeClass), registry) == "struct G0"
    _check_named_graph(registry, chain)

    rng = random.Random(7)
    graph = [[rng.randrange(300) for _ in range(3)] for _ in range(300)]
    graph[0] = [1, 2, 3]
    bv = make_view()
    bv.add_function(0x401000, "main", size=0x40, return_type=_named_struct_graph(bv, graph))
    types = {info.name: info for info in collect(bv).types}
    reachable, stack = set(), [0]
    while stack:
        node = stack.pop()
        if node not in reachable:
            reachable.add(node)
            stack.extend(graph[node])
    assert {name for name in types if name.startswith("struct G") and not name.endswith("*")} == \
        {f"struct G{node}" for node in reachable}
    for node in reachable:
        assert [member.type_name for member in types[f"struct G{node}"].members][:3] == \
            [f"struct G{target}*" for target in graph[node]]


class _NoMemo(dict):
    """A memo that stores nothing (real Binary Ninja types hash by handle, so equal types can miss the memo)."""

    def __setitem__(self, key, value):
        pass


class _NoFailed(set):
    def add(self, item):
        pass


def test_deferred_named_structures_drain_when_they_cannot_be_registered(monkeypatch):
    """A ring of named structures with a full registry used to re-queue its members from each other forever."""
    original_init = bn_adapter._TypeConverter.__init__
    original_structure = bn_adapter._TypeConverter.structure
    calls = [0]

    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self._memo, self._failed, self._cut_memo = _NoMemo(), _NoFailed(), _NoMemo()

    def structure(self, *args, **kwargs):
        calls[0] += 1
        assert calls[0] < 10_000, "the deferred worklist does not converge"
        return original_structure(self, *args, **kwargs)

    monkeypatch.setattr(bn_adapter._TypeConverter, "__init__", init)
    monkeypatch.setattr(bn_adapter._TypeConverter, "structure", structure)
    ring = [[(index + 1) % 20] for index in range(20)]
    bv = make_view()
    root = _named_struct_graph(bv, ring)
    monkeypatch.setattr(bn_adapter, "MAX_TYPES", 0)
    registry: dict[str, TypeInfo] = {}
    assert convert_type(bv, root, registry) is None
    assert registry == {} and calls[0] <= len(ring) * bn_adapter._DEFER_DEPTH  # linear: each key queued once

    # With room in the registry the same converter settings still give every structure its member types.
    monkeypatch.setattr(bn_adapter, "MAX_TYPES", 1_000_000)
    calls[0] = 0
    assert convert_type(bv, root, registry) == "struct G0*"
    _check_named_graph(registry, ring)


def test_a_deep_shared_unnamed_type_is_not_rewalked_for_every_use(monkeypatch):
    """70 levels of an unnamed struct holding two of the next level: every use re-walked 200,000 steps."""
    calls = [0]
    original = bn_adapter._TypeConverter._convert

    def counting(self, bn_type, depth):
        calls[0] += 1
        return original(self, bn_type, depth)

    monkeypatch.setattr(bn_adapter._TypeConverter, "_convert", counting)
    nested = T.int(4)
    for _ in range(70):
        nested = T.structure([(nested, "a"), (nested, "b")])
    bv = make_view()
    for index in range(4):
        bv.add_function(0x401000 + index * 0x10, f"f{index}", size=0x10, return_type=T.pointer(bv.arch, nested))
    collection = collect(bv)
    assert calls[0] < 2_000  # was 4 x 200,000 (the step limit), producing nothing more
    assert all(symbol.type_name is not None for symbol in collection.symbols)


# -- details cut by format or work limits are reported, never silent ---------------------------------------


def _limits_view():
    bv = make_view(size=0x20000, filename="/x/app")
    chunks = [(0x401000 + index * 0x10, 0x401000 + index * 0x10 + 8) for index in range(MAX_RANGES + 904)]
    bv.add_function(0x401000, "many_chunks", address_ranges=chunks)
    bv.add_function(0x41F000, "wide", size=8,
                    params=[(T.int(4), f"p{index}") for index in range(MAX_PARAMETERS + 76)])
    qualified = "::".join(f"n{index}" for index in range(MAX_SCOPE_DEPTH + 6)) + "::deep"
    bv.add_function(0x41F100, "_ZN2n04deepEv", full_name=qualified + "()", short_name=qualified, size=8)
    bv.define_user_symbol(bn.Symbol(bn.SymbolType.DataSymbol, 0x41F200, qualified[:-4] + "value",
                                    raw_name="_ZN2n05valueE"))
    return bv


def test_format_limit_cuts_are_counted_and_reported(tmp_path):
    bv = _limits_view()
    collection = collect(bv)
    assert collection.skipped == 0
    assert dict(collection.incomplete) == {"ranges": 1, "params": 1, "scope": 2}
    report = export_symbol_file(bv, str(tmp_path / "app.elf"))
    assert report.incomplete == collection.incomplete
    lines = report.incomplete_lines()
    assert len(lines) == 3
    assert any(f"more than {MAX_RANGES} separate address ranges" in line and line.endswith(": 1") for line in lines)
    assert any(f"more than {MAX_PARAMETERS} parameters" in line and line.endswith(": 1") for line in lines)
    assert any(f"deeper than {MAX_SCOPE_DEPTH} namespaces" in line and line.endswith(": 2") for line in lines)
    text = report.markdown()
    assert "Described incompletely (format or work limits):" in text
    assert all(f"* {line}" in text for line in lines)
    bundle = export_bundle(bv, str(tmp_path))
    assert bundle.incomplete == collection.incomplete
    # A linker map records none of these details, so its report has nothing to add.
    linker = export_linker_map(bv, str(tmp_path / "app.map"))
    assert linker.incomplete == () and "Described incompletely" not in linker.markdown()
    # Without DWARF, prototypes and scopes are not written, so only the range cut (symbol table chunks) counts.
    assert dict(collect(bv, ExportOptions(include_dwarf=False)).incomplete) == {"ranges": 1}


def test_a_complete_export_reports_no_cuts(view, tmp_path):
    assert collect(view).incomplete == ()
    report = export_symbol_file(view, str(tmp_path / "x.elf"))
    assert report.incomplete == () and report.incomplete_lines() == []
    assert "Described incompletely" not in report.markdown()


def test_type_depth_cuts_are_counted_as_a_lower_bound():
    bv = make_view()
    deeper = T.int(4)
    for _ in range(bn_adapter._MAX_TYPE_DEPTH + 5):
        deeper = T.pointer(bv.arch, deeper)
    bv.add_function(0x401000, "main", size=0x10, return_type=deeper)
    bv.define_user_data_var(0x403000, deeper, "chain")
    bv.define_user_data_var(0x403100, T.int(4), "plain")
    collection = collect(bv)
    assert dict(collection.incomplete) == {"type_cut": 2}
    report = ExportReport(("x",), 1, 2, 3, 0, incomplete=collection.incomplete)
    (line,) = report.incomplete_lines()
    assert f"deeper than {bn_adapter._MAX_TYPE_DEPTH} levels" in line and line.endswith("at least 2")
    assert dict(collect(bv, ExportOptions(include_dwarf=False)).incomplete) == {}


def test_a_full_type_table_is_counted(monkeypatch):
    bv = make_view()
    bv.add_function(0x401000, "main", size=0x10, return_type=T.int(4))
    bv.define_user_data_var(0x403000, T.int(2), "short_value")
    bv.define_user_data_var(0x403100, bn.Type(bn.TypeClass.VarArgsTypeClass, 12, "opaque"), "blob")
    monkeypatch.setattr(bn_adapter, "MAX_TYPES", 1)
    collection = collect(bv)
    # main's int32_t fills the table; the int16_t and the byte array for the opaque blob are refused.
    assert dict(collection.incomplete) == {"type_table_full": 2}
    by_name = {symbol.name: symbol for symbol in collection.symbols}
    assert by_name["main"].type_name == "int32_t" and by_name["short_value"].type_name is None
    assert by_name["blob"].type_name is None
    (line,) = ExportReport(("x",), 1, 2, 1, 0, incomplete=collection.incomplete).incomplete_lines()
    assert "type table reached its limit" in line and line.endswith("at least 2")


def test_data_cut_at_the_end_of_the_address_space_is_counted():
    bv = make_view("x86")
    bv.add_function(0x401000, "main", size=0x40)
    bv.define_user_data_var(0x402000, T.array(T.char(), 0x100000000), "huge")
    bv.define_user_symbol(bn.Symbol(bn.SymbolType.DataSymbol, 0xFFFFFF00, "tail"))
    bv.define_user_data_var(0xFFFFFF00, T.array(T.char(), 0x200), "tail")
    bv.define_user_data_var(0x403000, T.int(4), "fits")
    assert dict(collect(bv).incomplete) == {"data_size": 2}


def test_report_ignores_unknown_or_empty_cut_kinds():
    report = ExportReport(("x",), 1, 0, 0, 0, incomplete=(("future_kind", 3), ("ranges", 0)))
    assert report.incomplete_lines() == [] and "Described incompletely" not in report.markdown()
    assert set(bn_adapter._INCOMPLETE_TEXT) == {"type_cut", "type_table_full", "ranges", "params", "scope",
                                                "data_size"}
    for text in bn_adapter._INCOMPLETE_TEXT.values():
        assert text.format(count=7).endswith("7") and text.isascii()


# -- decorated MSVC names in linker maps (opt-in) ----------------------------------------------------------------


def _msvc_view():
    bv = make_view(filename="/samples/app.exe")
    bv.add_function(0x401000, "?bar@Foo@@QEAAXH@Z", full_name="public: void __cdecl Foo::bar(int)",
                    short_name="Foo::bar", size=0x10)
    bv.add_function(0x401010, "_ZN3foo3barEv", full_name="foo::bar()", short_name="foo::bar", size=0x10)
    bv.add_function(0x401020, "plain", size=0x10)
    return bv


def test_linker_map_lists_decorated_msvc_names_only_when_enabled(tmp_path):
    bv = _msvc_view()
    default_path, decorated_path = tmp_path / "default.map", tmp_path / "decorated.map"
    export_linker_map(bv, str(default_path))
    export_linker_map(bv, str(decorated_path), ExportOptions(map_decorated_names=True))
    default = [public.name for public in parse_linker_map(default_path.read_text(encoding="utf-8")).publics]
    decorated = [public.name for public in parse_linker_map(decorated_path.read_text(encoding="utf-8")).publics]
    assert "Foo::bar(int)" in default and "?bar@Foo@@QEAAXH@Z" not in default
    assert decorated == [("?bar@Foo@@QEAAXH@Z" if name == "Foo::bar(int)" else name) for name in default]
    assert "_ZN3foo3barEv" in decorated and "plain" in decorated
    # The bundle's map follows the setting; its ELF symbol file does not change.
    plain_dir, decorated_dir = tmp_path / "plain", tmp_path / "dec"
    plain_dir.mkdir()
    decorated_dir.mkdir()
    export_bundle(bv, str(plain_dir))
    export_bundle(bv, str(decorated_dir), ExportOptions(map_decorated_names=True))
    assert (plain_dir / "app.exe.sym.elf").read_bytes() == (decorated_dir / "app.exe.sym.elf").read_bytes()
    assert "?bar@Foo@@QEAAXH@Z" in (decorated_dir / "app.exe.map").read_text(encoding="utf-8")
    assert "?bar@Foo@@QEAAXH@Z" not in (plain_dir / "app.exe.map").read_text(encoding="utf-8")


def test_linker_map_keeps_the_imp_prefix_of_decorated_import_slots(tmp_path):
    """An import address slot is ``__imp_`` + its import, so its decorated map name keeps the prefix."""
    bv = _msvc_view()
    bv.define_user_symbol(bn.Symbol(bn.SymbolType.ImportAddressSymbol, 0x403000, "Foo::bar",
                                    full_name="public: void __cdecl Foo::bar(int)", raw_name="?bar@Foo@@QEAAXH@Z"))
    bv.define_user_symbol(bn.Symbol(bn.SymbolType.ImportedDataSymbol, 0x403010, "Foo::count",
                                    full_name="Foo::count", raw_name="?count@Foo@@2HA"))
    options = ExportOptions(include_import_stubs=True)
    default_path, decorated_path = tmp_path / "default.map", tmp_path / "decorated.map"
    export_linker_map(bv, str(default_path), options)
    export_linker_map(bv, str(decorated_path), ExportOptions(include_import_stubs=True, map_decorated_names=True))
    default = {public.address: public.name
               for public in parse_linker_map(default_path.read_text(encoding="utf-8")).publics}
    decorated = {public.address: public.name
                 for public in parse_linker_map(decorated_path.read_text(encoding="utf-8")).publics}
    assert default[0x403000] == "__imp_Foo::bar(int)"
    assert decorated[0x403000] == "__imp_?bar@Foo@@QEAAXH@Z"
    assert decorated[0x403010] == "?count@Foo@@2HA"  # an imported data symbol is not renamed
    assert decorated[0x401000] == "?bar@Foo@@QEAAXH@Z"
