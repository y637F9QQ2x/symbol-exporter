"""ELF writer: real section layout, bindings and symbol types, build-id notes, header ABI fields."""

from __future__ import annotations

import struct

import pytest

from symbol_exporter.core import elf_writer
from symbol_exporter.core.arch import ArchSpec, resolve_arch, with_elf_header
from symbol_exporter.core.elf_reader import read_build_id, read_elf, symbols_from_elf
from symbol_exporter.core.elf_writer import BUILD_ID_SECTION, ExtraSection, build_elf, build_id_note, write_elf_symtab
from symbol_exporter.core.errors import ExportError
from symbol_exporter.core.layout import Section, SectionKind
from symbol_exporter.core.models import Symbol, SymbolBinding, SymbolKind, normalize_symbols

FUNC, OBJECT, LABEL = SymbolKind.FUNC, SymbolKind.OBJECT, SymbolKind.LABEL
LOCAL, GLOBAL, WEAK = SymbolBinding.LOCAL, SymbolBinding.GLOBAL, SymbolBinding.WEAK
# Literal gABI constants
SHT_PROGBITS, SHT_NOTE, SHT_NOBITS = 1, 7, 8
SHF_WRITE, SHF_ALLOC, SHF_EXECINSTR = 1, 2, 4
STB_LOCAL, STB_GLOBAL, STB_WEAK = 0, 1, 2
STT_NOTYPE, STT_OBJECT, STT_FUNC = 0, 1, 2

SECTIONS = [Section(".text", 0x1000, 0x2000, SectionKind.CODE), Section(".rodata", 0x2000, 0x2800, SectionKind.RODATA),
            Section(".data", 0x3000, 0x3100, SectionKind.DATA)]
SYMBOLS = [
    Symbol("main", 0x1000, 0x20),
    Symbol("static_fn", 0x1100, 0x10, binding=LOCAL),
    Symbol("weak_fn", 0x1200, 0x10, binding=WEAK),
    Symbol("$x", 0x1000, 0, LABEL, binding=LOCAL),
    Symbol("loop", 0x1104, 0, LABEL, binding=LOCAL),
    Symbol("message", 0x2000, 12, OBJECT),
    Symbol("counter", 0x3000, 4, OBJECT, binding=LOCAL),
    Symbol("__elf_header", 0, 0x40, OBJECT),
]


def test_real_sections_flags_and_symbol_section_indices():
    image = read_elf(write_elf_symtab(SYMBOLS, "aarch64", 0x400000, sections=SECTIONS))
    names = [section.name for section in image.sections]
    assert names == ["", ".data.1", ".text", ".rodata", ".data", ".symtab", ".strtab", ".shstrtab"]
    by_name = {section.name: section for section in image.sections}
    assert (by_name[".text"].flags, by_name[".text"].sh_type) == (SHF_ALLOC | SHF_EXECINSTR, SHT_NOBITS)
    assert by_name[".rodata"].flags == SHF_ALLOC and by_name[".data"].flags == SHF_ALLOC | SHF_WRITE
    assert (by_name[".data.1"].addr, by_name[".data.1"].size) == (0x400000, 0x40)
    assert (by_name[".rodata"].addr, by_name[".rodata"].size) == (0x402000, 0x800)
    symbols = {symbol.name: symbol for symbol in image.symbols[1:]}
    for name, section in (("main", ".text"), ("message", ".rodata"), ("counter", ".data"), ("__elf_header", ".data.1"),
                          ("loop", ".text")):
        assert image.sections[symbols[name].shndx].name == section
    symtab = by_name[".symtab"]
    local_count = sum(1 for symbol in image.symbols if symbol.bind == STB_LOCAL)
    assert symtab.info == local_count == 5  # the null symbol plus four locals come first
    assert all(symbol.bind == STB_LOCAL for symbol in image.symbols[:local_count])
    assert all(symbol.bind != STB_LOCAL for symbol in image.symbols[local_count:])
    assert (symbols["weak_fn"].bind, symbols["weak_fn"].type) == (STB_WEAK, STT_FUNC)
    assert (symbols["$x"].type, symbols["loop"].type, symbols["counter"].type) == (STT_NOTYPE, STT_NOTYPE, STT_OBJECT)


def test_reader_returns_bindings_and_optionally_labels():
    image = read_elf(write_elf_symtab(SYMBOLS, "aarch64", 0x400000, sections=SECTIONS))
    plain = symbols_from_elf(image, 0x400000)
    assert all(symbol.kind is not LABEL for symbol in plain)
    with_labels = symbols_from_elf(image, 0x400000, labels=True)
    assert with_labels == normalize_symbols(SYMBOLS)
    assert {s.name: s.binding for s in plain}["static_fn"] is LOCAL


def test_build_id_note():
    build_id = bytes(range(1, 21))
    assert build_id_note(build_id, True) == struct.pack("<III", 4, 20, 3) + b"GNU\x00" + build_id
    assert build_id_note(b"\x01\x02\x03", False) == struct.pack(">III", 4, 3, 3) + b"GNU\x00" + b"\x01\x02\x03\x00"
    for bad in (b"", bytes(65), "abc"):
        with pytest.raises(ExportError, match="build-id"):
            build_id_note(bad, True)  # type: ignore[arg-type]
    image = read_elf(write_elf_symtab(SYMBOLS, "x86_64", 0x400000, sections=SECTIONS, build_id=build_id))
    note = image.section(BUILD_ID_SECTION)
    assert (note.sh_type, note.flags, note.addralign) == (SHT_NOTE, 0, 4)
    assert read_build_id(image) == build_id
    assert read_build_id(read_elf(write_elf_symtab(SYMBOLS, "x86_64"))) is None


def test_build_id_fills_a_real_note_section():
    build_id = bytes(20)
    real = SECTIONS + [Section(".note.gnu.build-id", 0x800, 0x824, SectionKind.RODATA)]
    image = read_elf(write_elf_symtab(SYMBOLS, "x86_64", 0x400000, sections=real, build_id=build_id))
    note = image.section(BUILD_ID_SECTION)
    assert (note.sh_type, note.flags, note.addr, note.size) == (SHT_NOTE, SHF_ALLOC, 0x400800, 36)
    assert [s.name for s in image.sections].count(BUILD_ID_SECTION) == 1
    small = SECTIONS + [Section(".note.gnu.build-id", 0x800, 0x810, SectionKind.RODATA)]
    image = read_elf(write_elf_symtab(SYMBOLS, "x86_64", 0x400000, sections=small, build_id=build_id))
    assert image.section(".note.gnu.build-id_").sh_type == SHT_NOBITS  # the placeholder keeps its address
    assert image.section(BUILD_ID_SECTION).flags == 0 and read_build_id(image) == build_id
    no_note = read_elf(write_elf_symtab(SYMBOLS, "x86_64", 0x400000, sections=real))
    assert no_note.section(BUILD_ID_SECTION).sh_type == SHT_NOBITS


def test_read_build_id_skips_other_and_broken_notes():
    other = struct.pack("<III", 4, 4, 1) + b"GNU\x00" + b"abcd"
    broken = struct.pack("<III", 4, 99, 3) + b"GNU\x00"
    sections = (ExtraSection(".note.other", other, SHT_NOTE), ExtraSection(".note.broken", broken, SHT_NOTE))
    image = read_elf(build_elf(normalize_symbols([Symbol("f", 0)]), resolve_arch("x86_64"), 0, sections))
    assert read_build_id(image) is None
    with pytest.raises(TypeError):
        read_build_id(b"elf")  # type: ignore[arg-type]


def test_header_carries_the_os_abi():
    spec = with_elf_header(resolve_arch("x86_64"), machine=62, flags=0, osabi=3, abi_version=1)
    data = write_elf_symtab(SYMBOLS, spec)
    image = read_elf(data)
    assert (image.header.osabi, image.header.abi_version) == (3, 1)
    assert data[7:9] == b"\x03\x01"


def test_extra_section_rules():
    assert ExtraSection(".debug_str", b"a\x00", flags=0x30, entsize=1).entsize == 1
    with pytest.raises(ExportError, match="entsize"):
        ExtraSection(".x", b"", entsize=-1)
    with pytest.raises(ExportError, match="invalid extra section name"):
        ExtraSection(BUILD_ID_SECTION, b"")
    with pytest.raises(ExportError, match="name of an allocated section"):
        build_elf(normalize_symbols(SYMBOLS), resolve_arch("x86_64"), 0, (ExtraSection(".rodata", b"x"),),
                  sections=SECTIONS)


def test_section_count_limit(monkeypatch):
    monkeypatch.setattr(elf_writer.ef, "SHN_LORESERVE", 6)
    with pytest.raises(ExportError, match="too many sections"):
        write_elf_symtab(SYMBOLS, "x86_64", 0, sections=SECTIONS)


def test_section_ranges_must_fit():
    with pytest.raises(ExportError, match="does not fit a 32-bit ELF file"):
        write_elf_symtab([Symbol("f", 0x10)], "x86", 0, sections=[Section(".big", 0, 1 << 33, SectionKind.CODE)])
    assert ArchSpec("custom", 3, 32, True).osabi == 0


@pytest.mark.parametrize("arch, bits", [("x86", 32), ("x86_64", 64)])
def test_a_section_covering_the_whole_address_space(arch, bits):
    """sh_size cannot hold 2**bits: such a section loses its last byte instead of failing with struct.error."""
    flash_section = Section(".flash", 0, 1 << bits, SectionKind.CODE)
    image = read_elf(write_elf_symtab([Symbol("f", 0x1000, 4)], arch, 0, sections=[flash_section]))
    flash = image.section(".flash")
    assert (flash.addr, flash.size, flash.sh_type) == (0, (1 << bits) - 1, SHT_NOBITS)
    (symbol,) = [s for s in image.symbols if s.name == "f"]
    assert image.sections[symbol.shndx].name == ".flash"
