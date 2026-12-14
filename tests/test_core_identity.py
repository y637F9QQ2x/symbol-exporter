"""Binary identity: ELF header fields and build-id, PE CodeView GUID, Mach-O UUID (hand-built files)."""

from __future__ import annotations

import random
import struct

import pytest

from symbol_exporter.core import identity as identity_module
from symbol_exporter.core.errors import ParseError
from symbol_exporter.core.identity import BinaryIdentity, format_uuid, read_identity

SEED = 42
BUILD_ID = bytes(range(0xA0, 0xB4))
GUID = bytes.fromhex("67452301ab89efcd0011223344556677")  # a made-up GUID {01234567-89AB-CDEF-...}, stored little-endian


def reader(data: bytes):
    return lambda offset, length: data[offset:offset + length]


def identify(data: bytes, sized: bool = True):
    return read_identity(reader(data), len(data) if sized else None)


def note(name: bytes, note_type: int, desc: bytes, order: str = "<", align: int = 4) -> bytes:
    """One note laid out as the gABI and binutils do: the descriptor starts at align_up(12 + namesz, align)."""
    padded_name = name + bytes(-(12 + len(name)) % align)
    padded_desc = desc + bytes(-len(desc) % align)
    return struct.pack(order + "III", len(name), len(desc), note_type) + padded_name + padded_desc


def elf(bits: int = 64, little: bool = True, *, machine: int = 62, flags: int = 0, osabi: int = 0,
        notes: bytes = b"", via: str = "program", align: int = 4, section_align: int | None = None) -> bytes:
    """One note region found through a PT_NOTE segment, an SHT_NOTE section, or (``via="both"``) both."""
    order = "<" if little else ">"
    ident = b"\x7fELF" + bytes([1 if bits == 32 else 2, 1 if little else 2, 1, osabi, 2]) + bytes(7)
    header_size = 52 if bits == 32 else 64
    body_offset = header_size + (32 if bits == 32 else 56) + (40 if bits == 32 else 64) * 2
    phnum = 1 if via in ("program", "both") else 0
    shnum = 2 if via in ("section", "both") else 0
    phoff = header_size if phnum else 0
    shoff = header_size + (32 if bits == 32 else 56) if shnum else 0
    section_align = align if section_align is None else section_align
    if bits == 32:
        header = struct.pack(order + "16sHHIIIIIHHHHHH", ident, 3, machine, 1, 0, phoff, shoff, flags, header_size, 32,
                             phnum, 40, shnum, 0)
        phdr = struct.pack(order + "IIIIIIII", 4, body_offset, 0, 0, len(notes), len(notes), 4, align)
        shdrs = bytes(40) + struct.pack(order + "IIIIIIIIII", 0, 7, 2, 0, body_offset, len(notes), 0, 0, section_align,
                                        0)
    else:
        header = struct.pack(order + "16sHHIQQQIHHHHHH", ident, 3, machine, 1, 0, phoff, shoff, flags, header_size,
                             56, phnum, 64, shnum, 0)
        phdr = struct.pack(order + "IIQQQQQQ", 4, 4, body_offset, 0, 0, len(notes), len(notes), align)
        shdrs = bytes(64) + struct.pack(order + "IIQQQQIIQQ", 0, 7, 2, 0, body_offset, len(notes), 0, 0, section_align,
                                        0)
    return header + phdr + shdrs + notes


def note_table_elf(regions, body: bytes, *, program: bool = False) -> bytes:
    """An ELF32 file whose PT_NOTE (or SHT_NOTE) headers cover the ``(offset, size)`` regions of ``body``."""
    entry = 32 if program else 40
    body_offset = 52 + len(regions) * entry
    table = b""
    for offset, size in regions:
        if program:
            table += struct.pack("<IIIIIIII", 4, body_offset + offset, 0, 0, size, size, 4, 4)
        else:
            table += struct.pack("<IIIIIIIIII", 0, 7, 2, 0, body_offset + offset, size, 0, 0, 4, 0)
    ident = b"\x7fELF" + bytes([1, 1, 1, 0, 0]) + bytes(7)
    header = struct.pack("<16sHHIIIIIHHHHHH", ident, 3, 3, 1, 0, 52 if program else 0, 0 if program else 52, 0, 52,
                         32, len(regions) if program else 0, 40, 0 if program else len(regions), 0)
    return header + table + body


def counting_reader(data: bytes):
    requests: list[tuple[int, int]] = []

    def read(offset, length):
        requests.append((offset, length))
        return data[offset:offset + length]

    return read, requests


def pe(*, plus: bool = True, age: int = 1, signature: bytes = b"RSDS", debug_type: int = 2, with_debug: bool = True,
       directories: int = 16, section_hit: bool = True) -> bytes:
    data = bytearray(0x400)
    data[0:2] = b"MZ"
    struct.pack_into("<I", data, 0x3C, 0x80)
    optional_size = (112 if plus else 96) + directories * 8
    data[0x80:0x84] = b"PE\x00\x00"
    struct.pack_into("<HHIIIHH", data, 0x84, 0x8664, 1, 0, 0, 0, optional_size, 0x22)
    optional = 0x98
    struct.pack_into("<H", data, optional, 0x20B if plus else 0x10B)
    count_offset = optional + (108 if plus else 92)
    struct.pack_into("<I", data, count_offset, directories)
    if with_debug and directories > 6:
        struct.pack_into("<II", data, count_offset + 4 + 6 * 8, 0x2010, 28)
    table = optional + optional_size
    data[table:table + 8] = b".rdata\x00\x00"
    struct.pack_into("<IIII", data, table + 8, 0x100, 0x2000 if section_hit else 0x9000, 0x100, 0x200)
    struct.pack_into("<IIHHIIII", data, 0x210, 0, 0, 0, 0, debug_type, 24 + 9, 0x2100, 0x300)
    data[0x300:0x304] = signature
    data[0x304:0x314] = GUID
    struct.pack_into("<I", data, 0x314, age)
    data[0x318:0x321] = b"a.pdb\x00\x00\x00\x00"
    return bytes(data)


def macho(*, is64: bool = True, little: bool = True, uuid: bool = True) -> bytes:
    order = "<" if little else ">"
    magic = 0xFEEDFACF if is64 else 0xFEEDFACE
    commands = struct.pack(order + "II", 0x19, 16) + bytes(8)  # LC_SEGMENT_64 stub
    if uuid:
        commands += struct.pack(order + "II", 0x1B, 24) + bytes(range(16))
    header = struct.pack(order + "IiiIIII", magic, 0, 0, 2, 2 if uuid else 1, len(commands), 0)
    if is64:
        header += bytes(4)
    return header + commands


# -- ELF ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("little", [True, False])
@pytest.mark.parametrize("via", ["program", "section"])
def test_elf_header_and_build_id(bits, little, via):
    order = "<" if little else ">"
    notes = note(b"Go\x00\x00", 4, b"go-build", order) + note(b"GNU\x00", 1, b"\x00" * 16, order) + \
        note(b"GNU\x00", 3, BUILD_ID, order)
    result = identify(elf(bits, little, machine=243, flags=0x5, osabi=3, notes=notes, via=via))
    assert result.format == "elf" and result.uuid == BUILD_ID and result.gdb_build_id == BUILD_ID
    assert (result.elf.bits, result.elf.little_endian, result.elf.machine, result.elf.flags) == (bits, little, 243, 5)
    assert (result.elf.osabi, result.elf.abi_version, result.elf.e_type) == (3, 2, 3)
    assert result.uuid_text == format_uuid(BUILD_ID)
    assert result.gdb_build_id_path == ".build-id/a0/" + BUILD_ID[1:].hex() + ".debug"


def test_elf_without_build_id_and_eight_byte_notes():
    assert identify(elf()).uuid is None and identify(elf()).gdb_build_id_path is None
    aligned = note(b"GNU\x00", 3, BUILD_ID[:13], align=8)
    assert identify(elf(notes=aligned, align=8)).uuid == BUILD_ID[:13]
    oversized = note(b"GNU\x00", 3, bytes(100))
    assert identify(elf(notes=oversized)).uuid is None


@pytest.mark.parametrize(
    "data, message",
    [
        (b"\x7fELF" + bytes([3, 1]) + bytes(58), "class or byte order"),
        (b"\x7fELF" + bytes([2, 1]) + bytes(10), "past the end of the file"),
    ],
)
def test_malformed_elf(data, message):
    with pytest.raises(ParseError, match=message):
        identify(data)


@pytest.mark.parametrize("via", ["program", "section"])
@pytest.mark.parametrize(
    "notes",
    [
        struct.pack("<III", 100, 4, 3) + b"GNU\x00",  # the note name overruns its region
        struct.pack("<III", 4, 100, 3) + b"GNU\x00" + bytes(4),  # the note descriptor overruns its region
    ],
)
def test_malformed_note_regions_keep_the_header_identity(notes, via):
    """A bad note region is skipped: the ELF header fields still reach the symbol file."""
    result = identify(elf(machine=243, flags=0x5, osabi=3, notes=notes, via=via))
    assert result.format == "elf" and result.uuid is None and result.gdb_build_id is None
    assert (result.elf.machine, result.elf.flags, result.elf.osabi) == (243, 0x5, 3)
    with pytest.raises(ParseError, match="past the end of the file"):
        identify(elf(notes=notes, via=via)[:40])  # a truncated header still raises


def test_a_misparsed_note_segment_falls_back_to_the_note_sections():
    """A PT_NOTE with p_align 8 that merges 4-aligned notes overruns; the SHT_NOTE (align 4) has the build-id."""
    notes = note(b"GNU\x00", 1, bytes(12)) + note(b"GNU\x00", 3, BUILD_ID)  # a 12-byte desc breaks 8-alignment
    data = elf(notes=notes, via="both", align=8, section_align=4)
    assert identify(elf(notes=notes, via="program", align=8)).uuid is None  # the segment alone misparses
    result = identify(data)
    assert result.uuid == BUILD_ID and result.elf.machine == 62


@pytest.mark.parametrize("program", [False, True])
def test_overlapping_note_headers_share_one_note_budget(program):
    """Every header pointing into the same 1 MiB of empty notes used to rescan it: hours of CPU for a 2 MiB file."""
    body = bytes((1 << 20) + 64 * 12)  # empty notes (all zero), 12 bytes each
    data = note_table_elf([(12 * index, 1 << 20) for index in range(64)], body, program=program)
    read, requests = counting_reader(data)
    with pytest.raises(ParseError, match="ELF note data exceed the safety budget") as info:
        read_identity(read, len(data))
    assert not info.value.internal
    header_reads = 4 + 16 + 52 + 64 * (32 if program else 40)
    assert sum(length for _, length in requests) <= identity_module.MAX_NOTE_BYTES + header_reads


@pytest.mark.parametrize("program", [False, True])
def test_identical_note_headers_are_scanned_once(program):
    body = note(b"Go\x00\x00", 4, b"go-build")
    count = 1000 if not program else identity_module.MAX_PROGRAM_HEADERS
    data = note_table_elf([(0, len(body))] * count, body, program=program)
    read, requests = counting_reader(data)
    result = read_identity(read, len(data))
    assert result.format == "elf" and result.uuid is None
    body_offset = len(data) - len(body)
    assert [request for request in requests if request[0] == body_offset] == [(body_offset, len(body))]
    oversized = note_table_elf([(0, identity_module.MAX_READ + 1)], body, program=program)
    assert identify(oversized).uuid is None  # a corrupt size skips the region instead of failing


@pytest.mark.parametrize("via", ["program", "section"])
def test_eight_byte_aligned_build_id_note_uses_the_gabi_descriptor_offset(via):
    """readelf -n prints 0102..1314 for this note: the descriptor sits at offset 16, not 20."""
    raw = struct.pack("<III", 4, 20, 3) + b"GNU\x00" + bytes(range(1, 21)) + bytes(4)
    result = identify(elf(notes=raw, via=via, align=8))
    assert result.uuid == bytes(range(1, 21)) and result.gdb_build_id == bytes(range(1, 21))
    two = struct.pack("<III", 4, 3, 1) + b"GNU\x00" + b"abc" + bytes(5) + raw  # next note at align_up(16 + 3, 8)
    assert identify(elf(notes=two, via=via, align=8)).uuid == bytes(range(1, 21))


@pytest.mark.parametrize("field, value, via, uuid", [
    ("shoff", 0xDEADBEEF, "section", None),  # no PT_NOTE and a corrupt e_shoff (an anti-analysis trick)
    ("shnum", 0xFFFF, "section", None),
    ("phoff", 0xDEADBEEF, "both", BUILD_ID),  # the section headers still yield the build-id
])
def test_header_tables_outside_the_file_keep_the_elf_header_fields(field, value, via, uuid):
    """A corrupt e_shoff/e_shnum/e_phoff must not discard machine, e_flags and OS ABI."""
    data = bytearray(elf(bits=32, machine=8, flags=0x70001007, osabi=3, notes=note(b"GNU\x00", 3, BUILD_ID), via=via))
    offsets = {"phoff": (28, "<I"), "shoff": (32, "<I"), "shnum": (48, "<H")}
    struct.pack_into(offsets[field][1], data, offsets[field][0], value)
    result = identify(bytes(data))
    assert result.format == "elf" and (result.elf.machine, result.elf.flags, result.elf.osabi) == (8, 0x70001007, 3)
    assert result.uuid == uuid


def test_elf_table_limits(monkeypatch):
    data = bytearray(elf(notes=note(b"GNU\x00", 3, BUILD_ID)))
    struct.pack_into("<H", data, 54, 8)  # e_phentsize below the record size
    with pytest.raises(ParseError, match="program header table"):
        identify(bytes(data))
    sections = bytearray(elf(notes=note(b"GNU\x00", 3, BUILD_ID), via="section"))
    struct.pack_into("<H", sections, 58, 8)  # e_shentsize below the record size
    with pytest.raises(ParseError, match="section header table"):
        identify(bytes(sections))
    monkeypatch.setattr(identity_module, "MAX_READ", 16)
    with pytest.raises(ParseError, match="too large"):
        identify(elf())


# -- PE -----------------------------------------------------------------------------------------------


def test_pe_codeview_identity():
    result = identify(pe())
    expected_guid = bytes.fromhex("0123456789abcdef0011223344556677")
    assert result.format == "pe" and result.gdb_build_id == expected_guid
    assert result.uuid == expected_guid + b"\x00\x00\x00\x01"
    assert result.uuid_text == "01234567-89AB-CDEF-0011-223344556677-00000001"  # as LLDB prints it
    assert identify(pe(age=0)).uuid == expected_guid
    assert identify(pe(plus=False)).uuid == result.uuid


@pytest.mark.parametrize(
    "kwargs",
    [{"signature": b"NB10"}, {"debug_type": 13}, {"with_debug": False}, {"directories": 4},
     {"section_hit": False}],
)
def test_pe_without_a_codeview_record(kwargs):
    result = identify(pe(**kwargs))
    assert result == BinaryIdentity("pe") and result.uuid_text is None


def test_pe_edge_cases():
    not_pe = bytearray(pe())
    not_pe[0x80:0x84] = b"NE\x00\x00"
    assert identify(bytes(not_pe)) is None
    short = bytearray(pe())
    struct.pack_into("<H", short, 0x94, 50)  # optional header too short for the directory count
    struct.pack_into("<H", short, 0x98, 0x20B)
    assert identify(bytes(short)) == BinaryIdentity("pe")
    bad_magic = bytearray(pe())
    struct.pack_into("<H", bad_magic, 0x98, 0x1234)
    with pytest.raises(ParseError, match="optional header magic"):
        identify(bytes(bad_magic))
    many = bytearray(pe())
    struct.pack_into("<H", many, 0x86, 1000)
    with pytest.raises(ParseError, match="section table"):
        identify(bytes(many))


# -- Mach-O and others ----------------------------------------------------------------------------------


@pytest.mark.parametrize("is64", [True, False])
@pytest.mark.parametrize("little", [True, False])
def test_macho_uuid(is64, little):
    result = identify(macho(is64=is64, little=little))
    assert result.format == "macho" and result.uuid == bytes(range(16)) and result.gdb_build_id == bytes(range(16))
    assert identify(macho(is64=is64, little=little, uuid=False)) == BinaryIdentity("macho")


def test_macho_errors():
    data = bytearray(macho())
    struct.pack_into("<I", data, 36, 2)  # a load command smaller than its own header
    with pytest.raises(ParseError, match="malformed Mach-O load command"):
        identify(bytes(data))
    many = bytearray(macho())
    struct.pack_into("<I", many, 16, 1 << 20)
    with pytest.raises(ParseError, match="too many"):
        identify(bytes(many))
    truncated = bytearray(macho())
    struct.pack_into("<I", truncated, 16, 5)  # more commands announced than present
    assert identify(bytes(truncated)).uuid == bytes(range(16))


def test_unknown_files_and_callback_problems():
    assert identify(b"\x00asm\x01\x00\x00\x00") is None
    assert identify(b"MZ") is None
    assert read_identity(lambda offset, length: b"") is None  # size unknown and the file is empty

    def failing(offset, length):
        raise OSError("device gone")

    with pytest.raises(ParseError, match="cannot read file magic: OSError"):
        read_identity(failing)
    assert read_identity(lambda offset, length: None) is None  # type: ignore[arg-type, return-value]
    with pytest.raises(ParseError, match="ELF header is truncated"):
        read_identity(lambda offset, length: elf()[offset:offset + min(length, 20)])
    with pytest.raises(ParseError, match="past the end"):
        read_identity(reader(elf()), 20)
    with pytest.raises(TypeError):
        read_identity(b"\x7fELF")  # type: ignore[arg-type]
    for size in (-1, True, 1.5):
        with pytest.raises(TypeError):
            read_identity(reader(b""), size)  # type: ignore[arg-type]
    assert format_uuid(b"\x01\x02") == "0102"


def test_fuzz_identity_parsers():
    rng = random.Random(SEED)
    overlapping = [(12 * index, 12 * 16) for index in range(32)]  # note headers sharing one block of notes
    seeds = [elf(notes=note(b"GNU\x00", 3, BUILD_ID)), elf(32, False, notes=note(b"GNU\x00", 3, BUILD_ID, ">"),
                                                                via="section"),
             pe(), pe(plus=False), macho(), macho(is64=False, little=False),
             note_table_elf(overlapping, bytes(12 * 48) + note(b"GNU\x00", 3, BUILD_ID)),
             note_table_elf(overlapping, bytes(12 * 48), program=True)]
    recognised = 0
    for _ in range(3000):
        data = bytearray(rng.choice(seeds))
        for _ in range(rng.randint(1, 6)):
            if not data:
                break
            position = rng.randrange(len(data))
            choice = rng.randrange(4)
            if choice == 0:
                data[position] = rng.randrange(256)
            elif choice == 1:
                width = rng.choice((2, 4, 8))
                value = rng.choice((0, 1, 0xFF, 0xFFFF, 0x7FFFFFFF, 0xFFFFFFFF, rng.randrange(1 << 32)))
                data[position:position + width] = (value & ((1 << (8 * width)) - 1)).to_bytes(width, "little")
            elif choice == 2:
                del data[position:]
            else:
                data[position:position] = bytes(rng.randrange(256) for _ in range(rng.randint(1, 8)))
        sized = rng.random() < 0.8
        try:
            result = identify(bytes(data), sized)
        except ParseError as exc:
            assert not exc.internal, exc
            continue
        if result is not None:
            recognised += 1
            assert result.uuid is None or 1 <= len(result.uuid) <= 64
    assert recognised > 300
