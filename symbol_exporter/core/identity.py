"""Identify the analysed binary: ELF header fields, GNU build-id, PE CodeView GUID, Mach-O UUID.

Debuggers match a separate symbol file to a loaded module by the module's
identity.  LLDB's module UUID is the ELF ``NT_GNU_BUILD_ID`` note, the PE
CodeView (``RSDS``) GUID plus age, or the Mach-O ``LC_UUID``; an ELF symbol
file carrying the same bytes in its ``.note.gnu.build-id`` gets the same UUID.
GDB uses the build-id note for ELF files and the 16-byte GUID for PE files.

The parsers read the file through a ``read(offset, length) -> bytes``
callback, fetch only the headers and records they need (each read is capped),
bounds-check everything and raise only :class:`~.errors.ParseError`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .byte_reader import Budget, ByteReader
from .errors import ParseError, guard_parser

__all__ = [
    "BinaryIdentity",
    "ElfHeaderInfo",
    "MAX_READ",
    "format_uuid",
    "read_identity",
]

Reader = Callable[[int, int], bytes]

#: Largest single read a parser issues.
MAX_READ = 1 << 20
MAX_PROGRAM_HEADERS = 4096
MAX_SECTION_HEADERS = 65536
MAX_PE_SECTIONS = 96
MAX_DEBUG_ENTRIES = 64
MAX_LOAD_COMMANDS = 65536
MAX_BUILD_ID = 64
#: Most note bytes one ELF file may have scanned in total, over all its note segments and sections
#: (overlapping note headers could otherwise rescan the same region thousands of times).
MAX_NOTE_BYTES = 2 << 20

NT_GNU_BUILD_ID = 3
PT_NOTE = 4
SHT_NOTE = 7
IMAGE_DEBUG_TYPE_CODEVIEW = 2
LC_UUID = 0x1B


@dataclass(frozen=True, slots=True)
class ElfHeaderInfo:
    """Fields of the analysed binary's own ELF header."""

    bits: int
    little_endian: bool
    osabi: int
    abi_version: int
    e_type: int
    machine: int
    flags: int


@dataclass(frozen=True, slots=True)
class BinaryIdentity:
    """What a debugger matches a separate symbol file against.

    ``uuid`` is LLDB's module UUID (and the payload written to the symbol
    file's ``.note.gnu.build-id``); ``gdb_build_id`` is what GDB uses for
    build-id lookups (the same bytes for ELF, the GUID alone for PE).
    """

    format: str
    uuid: bytes | None = None
    gdb_build_id: bytes | None = None
    elf: ElfHeaderInfo | None = None

    @property
    def uuid_text(self) -> str | None:
        return None if self.uuid is None else format_uuid(self.uuid)

    @property
    def gdb_build_id_path(self) -> str | None:
        """``.build-id/xx/yyyy.debug`` path GDB searches in its debug-file directory."""
        if not self.gdb_build_id or len(self.gdb_build_id) < 2:
            return None
        text = self.gdb_build_id.hex()
        return f".build-id/{text[:2]}/{text[2:]}.debug"


def format_uuid(data: bytes) -> str:
    """LLDB's text form: upper-case hex with dashes after bytes 4, 6, 8, 10 and 16."""
    text = []
    for index, byte in enumerate(bytes(data)):
        if index in (4, 6, 8, 10, 16):
            text.append("-")
        text.append(f"{byte:02X}")
    return "".join(text)


class _Source:
    """Bounded random access to the file through the callback."""

    __slots__ = ("_read", "size")

    def __init__(self, read: Reader, size: int | None) -> None:
        self._read = read
        self.size = size

    def get(self, offset: int, length: int, what: str) -> bytes:
        if offset < 0 or length < 0 or length > MAX_READ:
            raise ParseError(f"{what} is too large or out of range", offset)
        if self.size is not None and (offset > self.size or length > self.size - offset):
            raise ParseError(f"{what} extends past the end of the file", offset)
        try:
            data = self._read(offset, length)
        except ParseError:
            raise
        except Exception as exc:  # noqa: BLE001 - the callback is foreign code (a Binary Ninja view)
            raise ParseError(f"cannot read {what}: {type(exc).__name__}", offset) from None
        if not isinstance(data, (bytes, bytearray, memoryview)) or len(data) < length:
            raise ParseError(f"{what} is truncated", offset)
        return bytes(data[:length])


def read_identity(read: Reader, size: int | None = None) -> BinaryIdentity | None:
    """Identify an ELF, PE or Mach-O file; ``None`` for anything else.

    ``read(offset, length)`` returns file bytes; ``size`` (when known) bounds
    every read.  Raises :class:`ParseError` for a recognised file with
    malformed headers.  An ELF program or section header table that lies
    outside the file, and a malformed ELF note region, are skipped (the other note
    segments and sections are still searched for the build-id), and the note
    data scanned in total is capped at :data:`MAX_NOTE_BYTES`.
    """
    if not callable(read):
        raise TypeError("read must be callable")
    if size is not None and (isinstance(size, bool) or not isinstance(size, int) or size < 0):
        raise TypeError("size must be a non-negative int or None")
    return _read_identity(_Source(read, size))


@guard_parser
def _read_identity(source: _Source) -> BinaryIdentity | None:
    if source.size is not None and source.size < 4:
        return None
    try:
        magic = source.get(0, 4, "file magic")
    except ParseError as exc:
        if "truncated" in exc.reason:
            return None  # a file shorter than any magic number
        raise
    if magic == b"\x7fELF":
        return _elf_identity(source)
    if magic[:2] == b"MZ":
        return _pe_identity(source)
    if magic in (b"\xce\xfa\xed\xfe", b"\xcf\xfa\xed\xfe", b"\xfe\xed\xfa\xce", b"\xfe\xed\xfa\xcf"):
        return _macho_identity(source, magic)
    return None


# -- ELF -------------------------------------------------------------------------------------------


def _parse_notes(data: bytes, little: bool, alignment: int) -> bytes | None:
    reader = ByteReader(data, little_endian=little)
    while reader.remaining >= 12:
        namesz, descsz, note_type = reader.u32(), reader.u32(), reader.u32()
        # gABI/binutils: the descriptor starts at align_up(12 + namesz, alignment) from the note start
        name_padded = (12 + namesz + alignment - 1) // alignment * alignment - 12
        desc_padded = (descsz + alignment - 1) // alignment * alignment
        if name_padded > reader.remaining:
            raise ParseError("note name extends past its section", reader.pos)
        name = reader.read(name_padded)[:namesz]
        if desc_padded > reader.remaining and descsz > reader.remaining:
            raise ParseError("note descriptor extends past its section", reader.pos)
        desc = reader.read(min(desc_padded, reader.remaining))[:descsz]
        if note_type == NT_GNU_BUILD_ID and name == b"GNU\x00" and 1 <= descsz <= MAX_BUILD_ID:
            return desc
    return None


def _elf_identity(source: _Source) -> BinaryIdentity:
    ident = source.get(0, 16, "ELF identification")
    if ident[4] not in (1, 2) or ident[5] not in (1, 2):
        raise ParseError("unsupported ELF class or byte order", 4)
    bits = 32 if ident[4] == 1 else 64
    little = ident[5] == 1
    header = ByteReader(source.get(0, 52 if bits == 32 else 64, "ELF header"), little_endian=little)
    header.seek(16)
    e_type, machine = header.u16(), header.u16()
    header.skip(4)  # e_version
    word = header.u32 if bits == 32 else header.u64
    word()  # e_entry
    phoff, shoff = word(), word()
    flags = header.u32()
    header.skip(2)  # e_ehsize
    phentsize, phnum, shentsize, shnum = header.u16(), header.u16(), header.u16(), header.u16()
    info = ElfHeaderInfo(bits, little, ident[7], ident[8], e_type, machine, flags)
    scanned = Budget(MAX_NOTE_BYTES, "ELF note data")
    visited: set[tuple[int, int, int]] = set()

    def notes(offset: int, size: int, align: int, what: str) -> bytes | None:
        """The build-id in one note region (``None`` if absent, already scanned or malformed)."""
        alignment = 8 if align == 8 else 4
        key = (offset, size, alignment)
        if key in visited:
            return None  # the same bytes with the same alignment were already scanned
        visited.add(key)
        if size > MAX_READ:
            return None  # a corrupt size: skip this region
        scanned.spend(size, offset)  # outside the try: exceeding the budget still raises, before any fetch
        try:
            return _parse_notes(source.get(offset, size, what), little, alignment)
        except ParseError:
            return None  # a malformed note region: try the next segment or section

    def header_table(offset: int, length: int, what: str) -> ByteReader | None:
        """A header table, or ``None`` when it lies outside the file (the header fields are still kept)."""
        try:
            return ByteReader(source.get(offset, length, what), little_endian=little)
        except ParseError:
            return None  # e.g. a corrupt e_shoff that the loader ignores

    build_id = None
    if phoff and phnum:
        if phnum > MAX_PROGRAM_HEADERS or phentsize < (32 if bits == 32 else 56):
            raise ParseError("unsupported program header table", phoff)
        table = header_table(phoff, phnum * phentsize, "program headers")
        for index in range(phnum if table is not None else 0):
            table.seek(index * phentsize)
            if bits == 32:
                p_type, offset = table.u32(), table.u32()
                table.skip(8)  # p_vaddr, p_paddr
                filesz = table.u32()
                table.skip(8)  # p_memsz, p_flags
                align = table.u32()
            else:
                p_type = table.u32()
                table.skip(4)  # p_flags
                offset = table.u64()
                table.skip(16)  # p_vaddr, p_paddr
                filesz = table.u64()
                table.skip(8)  # p_memsz
                align = table.u64()
            if p_type == PT_NOTE and filesz:
                build_id = notes(offset, filesz, align, "note segment")
                if build_id is not None:
                    break
    if build_id is None and shoff and shnum:
        if shnum > MAX_SECTION_HEADERS or shentsize < (40 if bits == 32 else 64):
            raise ParseError("unsupported section header table", shoff)
        table = header_table(shoff, shnum * shentsize, "section headers")
        for index in range(shnum if table is not None else 0):
            table.seek(index * shentsize)
            table.skip(4)  # sh_name
            sh_type = table.u32()
            if bits == 32:
                table.skip(8)
                offset, size = table.u32(), table.u32()
                table.skip(8)
                align = table.u32()
            else:
                table.skip(16)
                offset, size = table.u64(), table.u64()
                table.skip(8)
                align = table.u64()
            if sh_type == SHT_NOTE and size:
                build_id = notes(offset, size, align, "note section")
                if build_id is not None:
                    break
    return BinaryIdentity("elf", build_id, build_id, info)


# -- PE --------------------------------------------------------------------------------------------


def _pe_identity(source: _Source) -> BinaryIdentity | None:
    dos = ByteReader(source.get(0, 64, "DOS header"))
    dos.seek(0x3C)
    pe_offset = dos.u32()
    signature = source.get(pe_offset, 24, "PE header")
    if signature[:4] != b"PE\x00\x00":
        return None
    coff = ByteReader(signature)
    coff.seek(6)
    section_count = coff.u16()
    coff.skip(12)
    optional_size = coff.u16()
    if section_count > MAX_PE_SECTIONS or optional_size < 2:
        raise ParseError("unsupported PE section table or optional header", pe_offset)
    optional = ByteReader(source.get(pe_offset + 24, optional_size, "PE optional header"))
    magic = optional.u16()
    if magic not in (0x10B, 0x20B):
        raise ParseError(f"unknown PE optional header magic {magic:#x}", pe_offset + 24)
    count_offset = 92 if magic == 0x10B else 108
    if optional_size < count_offset + 4:
        return BinaryIdentity("pe")
    optional.seek(count_offset)
    directory_count = optional.u32()
    if directory_count <= 6 or optional_size < count_offset + 4 + 7 * 8:
        return BinaryIdentity("pe")
    optional.seek(count_offset + 4 + 6 * 8)
    debug_rva, debug_size = optional.u32(), optional.u32()
    if not debug_rva or not debug_size:
        return BinaryIdentity("pe")
    sections_offset = pe_offset + 24 + optional_size
    table = ByteReader(source.get(sections_offset, section_count * 40, "PE section table"))
    debug_offset = None
    for index in range(section_count):
        table.seek(index * 40 + 8)
        virtual_size, virtual_address, raw_size, raw_pointer = table.u32(), table.u32(), table.u32(), table.u32()
        if virtual_address <= debug_rva < virtual_address + max(virtual_size, raw_size):
            debug_offset = raw_pointer + (debug_rva - virtual_address)
            break
    if debug_offset is None:
        return BinaryIdentity("pe")
    entries = min(debug_size // 28, MAX_DEBUG_ENTRIES)
    directory = ByteReader(source.get(debug_offset, entries * 28, "PE debug directory"))
    for index in range(entries):
        directory.seek(index * 28 + 12)
        debug_type, data_size = directory.u32(), directory.u32()
        directory.skip(4)
        data_pointer = directory.u32()
        if debug_type != IMAGE_DEBUG_TYPE_CODEVIEW or data_size < 24:
            continue
        record = ByteReader(source.get(data_pointer, 24, "CodeView record"))
        if record.read(4) != b"RSDS":
            continue
        data1, data2, data3, data4, age = record.u32(), record.u16(), record.u16(), record.read(8), record.u32()
        guid = data1.to_bytes(4, "big") + data2.to_bytes(2, "big") + data3.to_bytes(2, "big") + data4
        uuid = guid + age.to_bytes(4, "big") if age else guid
        return BinaryIdentity("pe", uuid, guid)
    return BinaryIdentity("pe")


# -- Mach-O ----------------------------------------------------------------------------------------


def _macho_identity(source: _Source, magic: bytes) -> BinaryIdentity:
    little = magic[0] in (0xCE, 0xCF)
    is64 = magic in (b"\xcf\xfa\xed\xfe", b"\xfe\xed\xfa\xcf")
    header_size = 32 if is64 else 28
    header = ByteReader(source.get(0, header_size, "Mach-O header"), little_endian=little)
    header.seek(16)
    count, total = header.u32(), header.u32()
    if count > MAX_LOAD_COMMANDS:
        raise ParseError("too many Mach-O load commands", 16)
    commands = ByteReader(source.get(header_size, min(total, MAX_READ), "Mach-O load commands"), little_endian=little)
    for _ in range(count):
        if commands.remaining < 8:
            break
        start = commands.pos
        command, size = commands.u32(), commands.u32()
        if size < 8 or size > commands.end - start:
            raise ParseError("malformed Mach-O load command", header_size + start)
        if command == LC_UUID and size >= 24:
            uuid = commands.read(16)
            return BinaryIdentity("macho", uuid, uuid)
        commands.seek(start + size)
    return BinaryIdentity("macho")
