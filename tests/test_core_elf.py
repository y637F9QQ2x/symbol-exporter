"""ELF writer and reader.

Known answers are assembled independently in this file with ``struct`` from
the System V gABI record layouts (Elf32/Elf64 ``Ehdr``, ``Shdr``, ``Sym``),
using literal constant values rather than the package's own tables.
"""

from __future__ import annotations

import random
import struct

import pytest

from symbol_exporter.core import elf_reader
from symbol_exporter.core.arch import ArchSpec, resolve_arch, supported_architectures
from symbol_exporter.core.elf_reader import read_elf, symbols_from_elf
from symbol_exporter.core.elf_writer import ExtraSection, build_elf, write_elf_symtab
from symbol_exporter.core.errors import ExportError, ParseError
from symbol_exporter.core.models import Symbol, SymbolKind, normalize_symbols

FUNC = SymbolKind.FUNC
OBJECT = SymbolKind.OBJECT

# Literal gABI constants (deliberately not imported from the package)
ET_EXEC = 2
EV_CURRENT = 1
SHT_NULL, SHT_PROGBITS, SHT_SYMTAB, SHT_STRTAB, SHT_NOBITS, SHT_SYMTAB_SHNDX = 0, 1, 2, 3, 8, 18
SHF_WRITE, SHF_ALLOC, SHF_EXECINSTR = 1, 2, 4
STB_GLOBAL = 1
STT_NOTYPE, STT_OBJECT, STT_FUNC, STT_SECTION = 0, 1, 2, 3
SHN_UNDEF, SHN_ABS, SHN_COMMON, SHN_XINDEX = 0, 0xFFF1, 0xFFF2, 0xFFFF

SAMPLE = [
    Symbol("main", 0x1000, 0x20, FUNC),
    Symbol("helper", 0x1020, 0, FUNC),
    Symbol("counter", 0x3000, 4, OBJECT),
]


# -- independent oracle ----------------------------------------------------------------------


def expected_x86_64_single_function() -> bytes:
    """Hand-laid-out ELF64 LSB file for ``main`` at 0x401000 (size 0x20)."""
    ident = b"\x7fELF" + bytes([2, 1, 1, 0, 0]) + bytes(7)
    header = struct.pack("<16sHHIQQQIHHHHHH", ident, ET_EXEC, 62, EV_CURRENT, 0, 0, 152, 0, 64, 0, 0, 64, 5, 4)
    symtab = bytes(24) + struct.pack("<IBBHQQ", 1, 0x12, 0, 1, 0x401000, 0x20)  # offset 64, 48 bytes
    strtab = b"\x00main\x00"  # offset 112
    shstrtab = b"\x00.text\x00.symtab\x00.strtab\x00.shstrtab\x00"  # offset 118, 33 bytes
    padding = bytes(1)  # 151 -> 152
    headers = (
        bytes(64)
        + struct.pack("<IIQQQQIIQQ", 1, SHT_NOBITS, SHF_ALLOC | SHF_EXECINSTR, 0x401000, 64, 0x20, 0, 0, 1, 0)
        + struct.pack("<IIQQQQIIQQ", 7, SHT_SYMTAB, 0, 0, 64, 48, 3, 1, 8, 24)
        + struct.pack("<IIQQQQIIQQ", 15, SHT_STRTAB, 0, 0, 112, 6, 0, 0, 1, 0)
        + struct.pack("<IIQQQQIIQQ", 23, SHT_STRTAB, 0, 0, 118, 33, 0, 0, 1, 0)
    )
    return header + symtab + strtab + shstrtab + padding + headers


def expected_mips32_single_object() -> bytes:
    """Hand-laid-out ELF32 MSB file for ``counter`` at 0x80000010 (size 4)."""
    ident = b"\x7fELF" + bytes([1, 2, 1, 0, 0]) + bytes(7)
    header = struct.pack(">16sHHIIIIIHHHHHH", ident, ET_EXEC, 8, EV_CURRENT, 0, 0, 128, 0, 52, 0, 0, 40, 5, 4)
    symtab = bytes(16) + struct.pack(">IIIBBH", 1, 0x80000010, 4, 0x11, 0, 1)  # offset 52, 32 bytes
    strtab = b"\x00counter\x00"  # offset 84, 9 bytes
    shstrtab = b"\x00.data\x00.symtab\x00.strtab\x00.shstrtab\x00"  # offset 93, 33 bytes
    padding = bytes(2)  # 126 -> 128
    headers = (
        bytes(40)
        + struct.pack(">IIIIIIIIII", 1, SHT_NOBITS, SHF_ALLOC | SHF_WRITE, 0x80000010, 52, 4, 0, 0, 1, 0)
        + struct.pack(">IIIIIIIIII", 7, SHT_SYMTAB, 0, 0, 52, 32, 3, 1, 4, 16)
        + struct.pack(">IIIIIIIIII", 15, SHT_STRTAB, 0, 0, 84, 9, 0, 0, 1, 0)
        + struct.pack(">IIIIIIIIII", 23, SHT_STRTAB, 0, 0, 93, 33, 0, 0, 1, 0)
    )
    return header + symtab + strtab + shstrtab + padding + headers


def pack_symbol(bits: int, little: bool, name: int, value: int, size: int, info: int, other: int, shndx: int) -> bytes:
    order = "<" if little else ">"
    if bits == 32:
        return struct.pack(order + "IIIBBH", name, value, size, info, other, shndx)
    return struct.pack(order + "IBBHQQ", name, info, other, shndx, value, size)


def craft_elf(sections, *, bits=64, little=True, machine=62, null=None, shstrndx=None, shnum=None, shoff=None,
              shentsize=None, names=True) -> bytes:
    """Assemble an ELF file from explicit section dictionaries (for malformed-input tests).

    Each section: name, type, data, and optional flags/addr/size/link/info/align/entsize/offset.
    A ``.shstrtab`` is appended unless ``names`` is False.
    """
    order = "<" if little else ">"
    entries = [dict(null or {"name": "", "type": SHT_NULL})] + [dict(section) for section in sections]
    if names:
        entries.append({"name": ".shstrtab", "type": SHT_STRTAB})
    table = bytearray(b"\x00")
    name_offsets = []
    for entry in entries:
        if entry.get("name"):
            name_offsets.append(len(table))
            table += entry["name"].encode() + b"\x00"
        else:
            name_offsets.append(entry.get("name_offset", 0))
    if names:
        entries[-1]["data"] = bytes(table)
    header_size = 52 if bits == 32 else 64
    body = bytearray()
    position = header_size
    offsets = []
    for entry in entries:
        data = entry.get("data", b"")
        if entry["type"] in (SHT_NULL, SHT_NOBITS) or not data:
            offsets.append(entry.get("offset", 0))
            continue
        padding = (-position) % 8
        body += bytes(padding)
        position += padding
        offsets.append(entry.get("offset", position))
        body += data
        position += len(data)
    padding = (-position) % 8
    body += bytes(padding)
    position += padding
    table_offset = position
    word = "I" if bits == 32 else "Q"
    shdr_format = order + ("IIIIIIIIII" if bits == 32 else "IIQQQQIIQQ")
    headers = b"".join(
        struct.pack(shdr_format, name_offsets[index], entry["type"], entry.get("flags", 0), entry.get("addr", 0),
                    offsets[index], entry.get("size", len(entry.get("data", b""))), entry.get("link", 0),
                    entry.get("info", 0), entry.get("align", 1), entry.get("entsize", 0))
        for index, entry in enumerate(entries)
    )
    ident = b"\x7fELF" + bytes([1 if bits == 32 else 2, 1 if little else 2, 1, 0, 0]) + bytes(7)
    header = struct.pack(
        order + "16sHHI" + word * 3 + "IHHHHHH", ident, ET_EXEC, machine, EV_CURRENT, 0, 0,
        table_offset if shoff is None else shoff, 0, header_size, 0, 0,
        (40 if bits == 32 else 64) if shentsize is None else shentsize,
        len(entries) if shnum is None else shnum,
        (len(entries) - 1 if names else 0) if shstrndx is None else shstrndx,
    )
    return header + bytes(body) + headers


def symtab_section(bits, little, records, *, link=2, entsize=None, extra=b""):
    data = b"".join(pack_symbol(bits, little, *record) for record in records) + extra
    return {"name": ".symtab", "type": SHT_SYMTAB, "data": data, "link": link, "info": 1,
            "entsize": (16 if bits == 32 else 24) if entsize is None else entsize, "align": 8}


# -- known answers --------------------------------------------------------------------------------


def test_known_answer_elf64_lsb():
    assert write_elf_symtab([Symbol("main", 0x1000, 0x20)], "x86_64", 0x400000) == expected_x86_64_single_function()


def test_known_answer_elf32_msb():
    produced = write_elf_symtab([Symbol("counter", 0x10, 4, OBJECT)], "mips32", 0x80000000)
    assert produced == expected_mips32_single_object()


def test_canonical_x86_64_header_prefix():
    data = write_elf_symtab(SAMPLE, "x86_64", 0x400000)
    # What `readelf -h` shows for every x86-64 executable: magic, ELF64, LSB, version 1, ET_EXEC, EM_X86_64.
    assert data[:24] == bytes.fromhex("7f454c46020101000000000000000000" "02003e0001000000")


# -- writer structure ---------------------------------------------------------------------------------


@pytest.mark.parametrize("arch", supported_architectures())
def test_header_fields_for_every_architecture(arch):
    spec = resolve_arch(arch)
    image = read_elf(write_elf_symtab(SAMPLE, arch, 0x10000))
    header = image.header
    assert header.bits == spec.bits and header.little_endian == spec.little_endian
    assert (header.e_type, header.e_machine, header.e_version, header.e_flags) == (ET_EXEC, spec.machine,
                                                                                   EV_CURRENT, spec.flags)
    assert header.e_ehsize == (52 if spec.bits == 32 else 64)
    assert header.e_shentsize == (40 if spec.bits == 32 else 64)
    assert (header.e_phoff, header.e_phnum, header.e_phentsize, header.e_entry) == (0, 0, 0, 0)
    assert (header.ident_version, header.osabi, header.abi_version) == (1, 0, 0)
    assert header.e_shnum == len(image.sections) == 6
    assert image.sections[header.e_shstrndx].name == ".shstrtab"
    names = [symbol.name for symbol in image.symbols]
    assert names == ["", "main", "helper", "counter"]


@pytest.mark.parametrize(
    "symbols, names",
    [
        (SAMPLE, ["", ".text", ".data", ".symtab", ".strtab", ".shstrtab"]),
        ([Symbol("f", 0)], ["", ".text", ".symtab", ".strtab", ".shstrtab"]),
        ([Symbol("d", 0, 4, OBJECT)], ["", ".data", ".symtab", ".strtab", ".shstrtab"]),
        ([], ["", ".symtab", ".strtab", ".shstrtab"]),
    ],
)
def test_section_count_follows_symbol_kinds(symbols, names):
    image = read_elf(write_elf_symtab(symbols, "x86_64"))
    assert [section.name for section in image.sections] == names
    assert len(image.symbols) == len(symbols) + 1


def test_sections_and_symbols_are_well_formed():
    data = write_elf_symtab(SAMPLE, "x86_64", 0x400000)
    image = read_elf(data)
    text, dat, symtab, strtab, shstrtab = (image.section(name) for name in
                                          (".text", ".data", ".symtab", ".strtab", ".shstrtab"))
    assert (text.sh_type, text.flags, text.addr, text.size) == (SHT_NOBITS, SHF_ALLOC | SHF_EXECINSTR, 0x401000, 0x21)
    assert (dat.sh_type, dat.flags, dat.addr, dat.size) == (SHT_NOBITS, SHF_ALLOC | SHF_WRITE, 0x403000, 4)
    assert (symtab.sh_type, symtab.link, symtab.info, symtab.entsize) == (SHT_SYMTAB, strtab.index, 1, 24)
    assert symtab.offset % 8 == 0 and symtab.addralign == 8
    assert strtab.data.startswith(b"\x00") and strtab.data.endswith(b"\x00")
    assert shstrtab.data.startswith(b"\x00") and image.header.e_shoff % 8 == 0
    ranges = sorted((s.offset, s.offset + s.size) for s in image.sections if s.sh_type not in (SHT_NULL, SHT_NOBITS))
    assert all(end <= len(data) for _, end in ranges)
    assert all(previous[1] <= current[0] for previous, current in zip(ranges, ranges[1:]))
    assert image.header.e_shoff >= ranges[-1][1]
    assert image.header.e_shoff + image.header.e_shnum * 64 == len(data)
    by_name = {symbol.name: symbol for symbol in image.symbols}
    null = image.symbols[0]
    assert (null.name, null.value, null.size, null.info, null.other, null.shndx) == ("", 0, 0, 0, 0, 0)
    main, helper, counter = by_name["main"], by_name["helper"], by_name["counter"]
    assert (main.value, main.size, main.info, main.other, main.shndx) == (0x401000, 0x20, 0x12, 0, text.index)
    assert (helper.value, helper.size, helper.bind, helper.type) == (0x401020, 0, STB_GLOBAL, STT_FUNC)
    assert (counter.value, counter.size, counter.info, counter.shndx) == (0x403000, 4, 0x11, dat.index)
    assert counter.type == STT_OBJECT


def test_string_table_deduplicates_names():
    image = read_elf(write_elf_symtab([Symbol("dup", 0x10), Symbol("dup", 0x20), Symbol("dup", 0x30, 1, OBJECT)],
                                      "x86"))
    assert [symbol.name for symbol in image.symbols[1:]] == ["dup", "dup", "dup"]
    assert image.section(".strtab").data == b"\x00dup\x00"
    raw = image.section(".symtab").data
    assert {struct.unpack_from("<I", raw, 16 * index)[0] for index in (1, 2, 3)} == {1}


def test_unicode_names_round_trip():
    names = ["café", "入口", "emoji_\U0001f600", "std::vector<int>::push_back(int)"]
    symbols = [Symbol(name, 0x100 * (index + 1)) for index, name in enumerate(names)]
    image = read_elf(write_elf_symtab(symbols, "aarch64"))
    assert [symbol.name for symbol in image.symbols[1:]] == names


def test_output_is_deterministic_and_order_independent():
    shuffled = list(SAMPLE)
    random.Random(42).shuffle(shuffled)
    assert write_elf_symtab(SAMPLE, "ppc64", 0x10000000) == write_elf_symtab(shuffled, "ppc64", 0x10000000)
    assert write_elf_symtab(SAMPLE, "ppc64", 0x10000000) == write_elf_symtab(tuple(SAMPLE), resolve_arch("ppc64"),
                                                                            0x10000000)


def test_base_shifts_every_address():
    low = read_elf(write_elf_symtab(SAMPLE, "x86_64", 0))
    high = read_elf(write_elf_symtab(SAMPLE, "x86_64", 0x7FF600000000))
    assert [s.value + 0x7FF600000000 for s in low.symbols[1:]] == [s.value for s in high.symbols[1:]]
    assert high.section(".text").addr == low.section(".text").addr + 0x7FF600000000


@pytest.mark.parametrize("base", [-1, 1 << 32, True, "0", 1.5])
def test_base_validation_32_bit(base):
    with pytest.raises(ExportError):
        write_elf_symtab(SAMPLE, "x86", base)


def test_addresses_must_fit_the_elf_class():
    with pytest.raises(ExportError, match="does not fit a 32-bit"):
        write_elf_symtab([Symbol("far", 0x1_0000_0000)], "x86")
    with pytest.raises(ExportError, match="does not fit a 32-bit"):
        write_elf_symtab([Symbol("near", 0x10)], "x86", 0xFFFFFFF8)
    with pytest.raises(ExportError, match="size"):
        write_elf_symtab([Symbol("big", 0, 1 << 32, OBJECT)], "armv7")
    with pytest.raises(ExportError, match="does not fit a 32-bit"):
        write_elf_symtab([Symbol("bigger", 0, 1 << 33, OBJECT)], "armv7")
    top = read_elf(write_elf_symtab([Symbol("top", (1 << 64) - 1)], "x86_64"))
    assert top.symbols[1].value == (1 << 64) - 1
    assert top.section(".text").size == 1
    edge = read_elf(write_elf_symtab([Symbol("edge", 0xFFFFFFF0, 0x10)], "x86"))
    assert edge.section(".text").addr + edge.section(".text").size == 1 << 32


def test_size_limits_of_the_container(monkeypatch):
    from symbol_exporter.core import elf_writer

    monkeypatch.setattr(elf_writer, "_U32_MAX", 8)  # stand-in for the 4 GiB limits
    with pytest.raises(ExportError, match="string table exceeds"):
        write_elf_symtab([Symbol("first_name", 0), Symbol("second_name", 4)], "x86_64")
    monkeypatch.setattr(elf_writer, "_U32_MAX", 200)
    with pytest.raises(ExportError, match="4 GiB limit of a 32-bit ELF"):
        write_elf_symtab([Symbol("f", 0)], "x86")
    assert read_elf(write_elf_symtab([Symbol("f", 0)], "x86_64")).symbols[1].name == "f"


def test_thumb_functions_carry_bit_zero_on_arm_only():
    symbols = [Symbol("thumb_fn", 0x100, 8, FUNC, thumb=True), Symbol("arm_fn", 0x200, 8)]
    arm = read_elf(write_elf_symtab(symbols, "thumb2", 0x8000))
    values = {symbol.name: symbol.value for symbol in arm.symbols[1:]}
    assert values == {"thumb_fn": 0x8101, "arm_fn": 0x8200}
    assert arm.header.e_flags == 0x05000000
    x86 = read_elf(write_elf_symtab(symbols, "x86", 0x8000))
    assert {symbol.name: symbol.value for symbol in x86.symbols[1:]} == {"thumb_fn": 0x8100, "arm_fn": 0x8200}
    with pytest.raises(ExportError, match="odd address"):
        write_elf_symtab(symbols, "armv7", 0x8001)
    with pytest.raises(ExportError, match="ARM function 'arm_odd' has an odd address"):
        write_elf_symtab([Symbol("arm_odd", 0x201)], "armv7eb")
    assert read_elf(write_elf_symtab([Symbol("x86_odd", 0x201)], "x86")).symbols[1].value == 0x201
    data_odd = read_elf(write_elf_symtab([Symbol("byte", 0x201, 1, OBJECT)], "armv7"))
    assert data_odd.symbols[1].value == 0x201


def test_custom_arch_spec_and_unknown_names():
    spec = ArchSpec("custom16", 0xABCD, 32, False, 0x1234)
    image = read_elf(write_elf_symtab(SAMPLE, spec))
    assert (image.header.e_machine, image.header.e_flags, image.little_endian) == (0xABCD, 0x1234, False)
    with pytest.raises(ExportError, match="unsupported architecture"):
        write_elf_symtab(SAMPLE, "pdp11")
    with pytest.raises(ExportError, match="not a Symbol"):
        write_elf_symtab([("main", 0)], "x86")


def test_extra_sections_are_aligned_and_named():
    extras = (ExtraSection(".note.test", b"abc", addralign=16), ExtraSection(".comment", b"xyz\x00", flags=0x30))
    data = build_elf(normalize_symbols(SAMPLE), resolve_arch("x86_64"), 0, extras)
    image = read_elf(data)
    note, comment = image.section(".note.test"), image.section(".comment")
    assert note.data == b"abc" and note.offset % 16 == 0 and note.addralign == 16
    assert comment.data == b"xyz\x00" and comment.flags == 0x30
    assert [s.name for s in image.sections] == ["", ".text", ".data", ".note.test", ".comment", ".symtab", ".strtab",
                                               ".shstrtab"]
    assert image.section(".symtab").link == image.section(".strtab").index


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"name": ".symtab"}, "invalid extra section name"),
        ({"name": ""}, "must not be empty"),
        ({"name": ".débug"}, "invalid extra section name"),
        ({"name": ".a b\n"}, "invalid extra section name"),
        ({"data": "text"}, "must be bytes"),
        ({"sh_type": SHT_NOBITS}, "file contents"),
        ({"sh_type": SHT_SYMTAB}, "file contents"),
        ({"sh_type": -1}, "sh_type"),
        ({"flags": True}, "flags"),
        ({"addralign": 3}, "power of two"),
        ({"addralign": 0}, "power of two"),
        ({"addralign": 8192}, "no larger than 4096"),
    ],
)
def test_extra_section_validation(kwargs, message):
    arguments = {"name": ".x", "data": b"", "sh_type": SHT_PROGBITS, "flags": 0, "addralign": 1}
    arguments.update(kwargs)
    with pytest.raises(ExportError, match=message):
        ExtraSection(**arguments)


def test_build_elf_rejects_bad_extra_section_lists():
    symbols = normalize_symbols(SAMPLE)
    spec = resolve_arch("x86")
    with pytest.raises(ExportError, match="unique"):
        build_elf(symbols, spec, 0, (ExtraSection(".a", b""), ExtraSection(".a", b"1")))
    with pytest.raises(ExportError, match="ExtraSection objects"):
        build_elf(symbols, spec, 0, ("not a section",))


# -- reader: malformed input ---------------------------------------------------------------------------


def valid_file() -> bytes:
    return write_elf_symtab(SAMPLE, "x86_64", 0x400000)


@pytest.mark.parametrize(
    "data, message",
    [
        (b"", "too small"),
        (b"\x7fELF", "too small"),
        (b"\x7fELG" + bytes(60), "bad ELF magic"),
        (b"\x7fELF\x03\x01\x01" + bytes(57), "unsupported ELF class"),
        (b"\x7fELF\x02\x00\x01" + bytes(57), "data encoding"),
        (b"\x7fELF\x02\x01\x02" + bytes(57), "identification version"),
        (b"\x7fELF\x02\x01\x01" + bytes(33), "truncated ELF header"),
        (b"\x7fELF\x01\x01\x01" + bytes(40), "truncated ELF header"),
    ],
)
def test_reader_rejects_bad_identification(data, message):
    with pytest.raises(ParseError, match=message):
        read_elf(data)


def test_reader_rejects_non_bytes():
    with pytest.raises(TypeError):
        read_elf("not bytes")
    assert read_elf(bytearray(valid_file())).symbols == read_elf(valid_file()).symbols
    assert read_elf(memoryview(valid_file())).header == read_elf(valid_file()).header


def patch(data: bytes, offset: int, fmt: str, value: int) -> bytes:
    raw = struct.pack(fmt, value)
    return data[:offset] + raw + data[offset + len(raw):]


E_SHOFF, E_SHENTSIZE, E_SHNUM, E_SHSTRNDX = 40, 58, 60, 62  # Elf64_Ehdr field offsets


def test_reader_header_table_errors():
    data = valid_file()
    with pytest.raises(ParseError, match="without a section header table"):
        read_elf(patch(data, E_SHOFF, "<Q", 0))
    assert read_elf(patch(patch(data, E_SHOFF, "<Q", 0), E_SHNUM, "<H", 0)).sections == ()
    with pytest.raises(ParseError, match="entry size"):
        read_elf(patch(data, E_SHENTSIZE, "<H", 10))
    with pytest.raises(ParseError, match="entry size"):
        read_elf(patch(data, E_SHENTSIZE, "<H", 5000))
    with pytest.raises(ParseError, match="outside the file"):
        read_elf(patch(data, E_SHOFF, "<Q", len(data)))
    with pytest.raises(ParseError, match="outside the file"):
        read_elf(patch(data, E_SHOFF, "<Q", (1 << 64) - 1))
    with pytest.raises(ParseError, match="past the end"):
        read_elf(patch(data, E_SHNUM, "<H", 200))
    with pytest.raises(ParseError, match="index .* out of range"):
        read_elf(patch(data, E_SHSTRNDX, "<H", 6))
    with pytest.raises(ParseError, match="past the end"):
        read_elf(data[:-1])


def test_reader_without_section_names():
    image = read_elf(patch(valid_file(), E_SHSTRNDX, "<H", 0))
    assert {section.name for section in image.sections} == {""}
    assert [s.name for s in image.symbols] == ["", "main", "helper", "counter"]


def test_reader_section_contents_out_of_bounds():
    sections = [{"name": ".blob", "type": SHT_PROGBITS, "data": b"abcd", "offset": 10_000}]
    with pytest.raises(ParseError, match="contents extend past"):
        read_elf(craft_elf(sections))
    nobits = [{"name": ".bss", "type": SHT_NOBITS, "size": 1 << 40, "offset": 1 << 50}]
    image = read_elf(craft_elf(nobits))
    assert image.section(".bss").size == 1 << 40 and image.section(".bss").data == b""


def test_reader_section_name_errors():
    with pytest.raises(ParseError, match="outside its string table"):
        read_elf(craft_elf([{"name": "", "name_offset": 500, "type": SHT_PROGBITS, "data": b"x"}]))
    unterminated = {"name": ".names", "type": SHT_STRTAB, "data": b"\x00abc"}
    data = craft_elf([unterminated, {"name": "", "name_offset": 1, "type": SHT_PROGBITS, "data": b"x"}],
                     names=False, shstrndx=1)
    with pytest.raises(ParseError, match="not NUL-terminated"):
        read_elf(data)


def test_reader_extended_section_numbering():
    base = [{"name": ".strtab", "type": SHT_STRTAB, "data": b"\x00f\x00"},
            symtab_section(64, True, [(0, 0, 0, 0, 0, 0), (1, 0x10, 4, 0x12, 0, SHN_ABS)], link=1)]
    reference = read_elf(craft_elf(base))
    count = len(reference.sections)
    extended = craft_elf(base, null={"name": "", "type": SHT_NULL, "size": count, "link": count - 1},
                         shnum=0, shstrndx=SHN_XINDEX)
    image = read_elf(extended)
    assert [s.name for s in image.sections] == [s.name for s in reference.sections]
    assert [s.name for s in image.symbols] == ["", "f"]
    with pytest.raises(ParseError, match="no entries"):
        read_elf(craft_elf(base, shnum=0))


def test_reader_section_count_cap(monkeypatch):
    monkeypatch.setattr(elf_reader, "MAX_ELF_SECTIONS", 3)
    with pytest.raises(ParseError, match="more than 3 sections"):
        read_elf(valid_file())


@pytest.mark.parametrize("bits, little", [(32, True), (32, False), (64, True), (64, False)])
def test_reader_symbol_records_in_every_class_and_order(bits, little):
    records = [(0, 0, 0, 0, 0, 0), (1, 0x1234, 8, 0x12, 0, 1), (3, 0x5678, 2, 0x21, 3, SHN_ABS)]
    sections = [{"name": ".text", "type": SHT_NOBITS, "size": 0x100, "addr": 0x1000},
                {"name": ".strtab", "type": SHT_STRTAB, "data": b"\x00f\x00g\x00"},
                symtab_section(bits, little, records, link=2)]
    image = read_elf(craft_elf(sections, bits=bits, little=little))
    assert [(s.name, s.value, s.size, s.info, s.other, s.shndx) for s in image.symbols] == [
        ("", 0, 0, 0, 0, 0), ("f", 0x1234, 8, 0x12, 0, 1), ("g", 0x5678, 2, 0x21, 3, SHN_ABS)]
    assert image.symtab_index == 3
    assert image.symbols[2].bind == 2 and image.symbols[2].type == 1


def test_reader_symbol_table_errors(monkeypatch):
    strtab = {"name": ".strtab", "type": SHT_STRTAB, "data": b"\x00f\x00"}
    records = [(0, 0, 0, 0, 0, 0), (1, 0x10, 0, 0x12, 0, SHN_ABS)]
    with pytest.raises(ParseError, match="multiple of its entry size"):
        read_elf(craft_elf([strtab, symtab_section(64, True, records, link=1, extra=b"\x01")]))
    with pytest.raises(ParseError, match="symbol entry size"):
        read_elf(craft_elf([strtab, symtab_section(64, True, records, link=1, entsize=8)]))
    with pytest.raises(ParseError, match="missing string table"):
        read_elf(craft_elf([strtab, symtab_section(64, True, records, link=9)]))
    with pytest.raises(ParseError, match="outside its string table"):
        read_elf(craft_elf([strtab, symtab_section(64, True, [(0, 0, 0, 0, 0, 0), (40, 1, 0, 0x12, 0, 1)], link=1)]))
    no_strings = read_elf(craft_elf([symtab_section(64, True, [(0, 0, 0, 0, 0, 0), (0, 5, 0, 0x12, 0, 1)], link=0)]))
    assert [s.value for s in no_strings.symbols] == [0, 5]
    with pytest.raises(ParseError, match="outside its string table"):
        read_elf(craft_elf([symtab_section(64, True, [(1, 0, 0, 0, 0, 0)], link=0)]))
    zero_entsize = read_elf(craft_elf([strtab, symtab_section(64, True, records, link=1, entsize=0)]))
    assert [s.name for s in zero_entsize.symbols] == ["", "f"]
    padded = b"".join(pack_symbol(64, True, *record) + bytes(8) for record in records)
    wide = {"name": ".symtab", "type": SHT_SYMTAB, "data": padded, "link": 1, "entsize": 32}
    assert [s.name for s in read_elf(craft_elf([strtab, wide])).symbols] == ["", "f"]
    monkeypatch.setattr(elf_reader, "MAX_ELF_SYMBOLS", 1)
    with pytest.raises(ParseError, match="more than 1 symbols"):
        read_elf(craft_elf([strtab, symtab_section(64, True, records, link=1)]))


def test_reader_extended_symbol_section_indices():
    strtab = {"name": ".strtab", "type": SHT_STRTAB, "data": b"\x00f\x00"}
    records = [(0, 0, 0, 0, 0, 0), (1, 0x10, 0, 0x12, 0, SHN_XINDEX)]
    symtab = symtab_section(64, True, records, link=1)
    shndx = {"name": ".symtab_shndx", "type": SHT_SYMTAB_SHNDX, "data": struct.pack("<II", 0, 0x12345), "link": 2}
    image = read_elf(craft_elf([strtab, symtab, shndx]))
    assert image.symbols[1].shndx == 0x12345
    short = dict(shndx, data=struct.pack("<I", 0))
    with pytest.raises(ParseError, match="truncated"):
        read_elf(craft_elf([strtab, symtab, short]))
    unresolved = read_elf(craft_elf([strtab, symtab]))
    assert unresolved.symbols[1].shndx == SHN_XINDEX


def test_reader_without_symbol_table():
    image = read_elf(craft_elf([{"name": ".blob", "type": SHT_PROGBITS, "data": b"data"}]))
    assert image.symbols == () and image.symtab_index is None
    assert image.section(".blob").data == b"data" and image.section(".missing") is None
    assert image.bits == 64 and image.machine == 62 and image.little_endian


def test_reader_budget_for_overlapping_section_contents(monkeypatch):
    monkeypatch.setattr(elf_reader, "BUDGET_SLACK", 0)
    blob = {"name": ".blob", "type": SHT_PROGBITS, "data": bytes(range(256)) * 256}  # 64 KiB at offset 64
    alias = {"name": "", "type": SHT_PROGBITS, "offset": 64, "size": 65536}
    assert len(read_elf(craft_elf([blob, alias])).sections) == 4  # a little overlap is fine
    with pytest.raises(ParseError, match="overlapping section contents exceed the safety budget"):
        read_elf(craft_elf([blob] + [alias] * 10))


def test_reader_budget_for_names_shared_through_offsets(monkeypatch):
    monkeypatch.setattr(elf_reader, "BUDGET_SLACK", 0)
    strtab = {"name": ".strtab", "type": SHT_STRTAB, "data": b"\x00" + b"A" * 60000 + b"\x00"}
    shared = [(0, 0, 0, 0, 0, 0)] + [(1, 0x10 * index, 0, 0x12, 0, SHN_ABS) for index in range(1, 200)]
    image = read_elf(craft_elf([strtab, symtab_section(64, True, shared, link=1)]))
    names = [symbol.name for symbol in image.symbols[1:]]
    assert len(names) == 199 and all(name is names[0] for name in names)  # decoded once
    distinct = [(0, 0, 0, 0, 0, 0)] + [(index, 0x10 * index, 0, 0x12, 0, SHN_ABS) for index in range(1, 200)]
    with pytest.raises(ParseError, match="decoded section and symbol names exceed the safety budget"):
        read_elf(craft_elf([strtab, symtab_section(64, True, distinct, link=1)]))


# -- symbols_from_elf -----------------------------------------------------------------------------------


def test_symbols_from_elf_round_trip_and_base():
    image = read_elf(write_elf_symtab(SAMPLE, "x86_64", 0x400000))
    assert symbols_from_elf(image, 0x400000) == normalize_symbols(SAMPLE)
    absolute = symbols_from_elf(image)
    assert [s.addr for s in absolute] == [0x401000, 0x401020, 0x403000]
    assert [s.name for s in symbols_from_elf(image, 0x402000)] == ["counter"]
    with pytest.raises(ExportError):
        symbols_from_elf(image, -1)
    with pytest.raises(ExportError):
        symbols_from_elf(image, True)
    with pytest.raises(TypeError):
        symbols_from_elf(b"\x7fELF")


def test_symbols_from_elf_filters_and_decodes_thumb():
    records = [
        (0, 0, 0, 0, 0, 0),
        (1, 0x1001, 4, 0x12, 0, 1),  # thumb function on ARM
        (3, 0x2000, 4, 0x11, 0, 1),  # object
        (5, 0x3000, 0, 0x10, 0, 1),  # STT_NOTYPE: skipped
        (7, 0x4000, 0, 0x03, 0, 1),  # STT_SECTION: skipped
        (9, 0x5000, 0, 0x12, 0, SHN_UNDEF),  # undefined: skipped
        (11, 0x6000, 4, 0x11, 0, SHN_COMMON),  # common: skipped
        (13, 0x7000, 0, 0x12, 0, SHN_ABS),  # absolute: kept
        (0, 0x8000, 0, 0x12, 0, 1),  # empty name: skipped
    ]
    strtab = {"name": ".strtab", "type": SHT_STRTAB, "data": b"\x00t\x00o\x00n\x00s\x00u\x00c\x00a\x00"}
    arm = read_elf(craft_elf([strtab, symtab_section(32, True, records, link=1)], bits=32, machine=40))
    result = symbols_from_elf(arm)
    assert [(s.name, s.addr, s.kind, s.thumb) for s in result] == [
        ("t", 0x1000, FUNC, True), ("o", 0x2000, OBJECT, False), ("a", 0x7000, FUNC, False)]
    x86 = read_elf(craft_elf([strtab, symtab_section(32, True, records, link=1)], bits=32, machine=3))
    assert symbols_from_elf(x86)[0] == Symbol("t", 0x1001, 4, FUNC)
