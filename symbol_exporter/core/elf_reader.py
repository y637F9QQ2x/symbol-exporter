"""Bounds-checked ELF reader (section headers, ``.symtab`` and string tables).

Used to verify exported symbol files and to read them back.  Every count,
offset and size is checked against the input length and a hard cap before it
is used; malformed input raises :class:`~.errors.ParseError` only.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

from . import elf_format as ef
from .arch import EM_ARM
from .byte_reader import Budget, ByteReader, as_bytes, cstring_at
from .errors import ExportError, ParseError, guard_parser
from .models import Symbol, SymbolBinding, SymbolKind, normalize_symbols

__all__ = [
    "MAX_ELF_SECTIONS",
    "MAX_ELF_SYMBOLS",
    "ElfHeader",
    "ElfImage",
    "ElfSection",
    "ElfSymbol",
    "read_build_id",
    "read_elf",
    "symbols_from_elf",
]

MAX_ELF_SECTIONS = 65536
MAX_ELF_SYMBOLS = 4_000_000
MAX_SECTION_NAME = 4096
MAX_SYMBOL_NAME = 65536
MAX_ENTRY_SIZE = 4096
#: Section contents may be copied at most this many times the input size (overlapping sections).
CONTENT_FACTOR = 4
#: Decoded names may total at most this many times the input size (records sharing name offsets).
NAME_FACTOR = 8
BUDGET_SLACK = 1 << 20


class _Names:
    """Decode NUL-terminated names from one string table, once per offset, within a budget."""

    __slots__ = ("_table", "_limit", "_what", "_budget", "_cache")

    def __init__(self, table: bytes, limit: int, what: str, budget: Budget) -> None:
        self._table = table
        self._limit = limit
        self._what = what
        self._budget = budget
        self._cache: dict[int, str] = {}

    def get(self, offset: int) -> str:
        name = self._cache.get(offset)
        if name is None:
            raw = cstring_at(self._table, offset, self._limit, self._what)
            self._budget.spend(len(raw) + 1, offset)
            name = raw.decode("utf-8", "replace")
            self._cache[offset] = name
        return name


@dataclass(frozen=True, slots=True)
class ElfHeader:
    bits: int
    little_endian: bool
    ident_version: int
    osabi: int
    abi_version: int
    e_type: int
    e_machine: int
    e_version: int
    e_entry: int
    e_phoff: int
    e_shoff: int
    e_flags: int
    e_ehsize: int
    e_phentsize: int
    e_phnum: int
    e_shentsize: int
    e_shnum: int
    e_shstrndx: int


@dataclass(frozen=True, slots=True)
class ElfSection:
    index: int
    name: str
    sh_type: int
    flags: int
    addr: int
    offset: int
    size: int
    link: int
    info: int
    addralign: int
    entsize: int
    data: bytes


@dataclass(frozen=True, slots=True)
class ElfSymbol:
    index: int
    name: str
    value: int
    size: int
    info: int
    other: int
    shndx: int

    @property
    def bind(self) -> int:
        return ef.st_bind(self.info)

    @property
    def type(self) -> int:
        return ef.st_type(self.info)


@dataclass(frozen=True, slots=True)
class ElfImage:
    header: ElfHeader
    sections: tuple[ElfSection, ...]
    symbols: tuple[ElfSymbol, ...]
    symtab_index: int | None

    @property
    def bits(self) -> int:
        return self.header.bits

    @property
    def little_endian(self) -> bool:
        return self.header.little_endian

    @property
    def machine(self) -> int:
        return self.header.e_machine

    def section(self, name: str) -> ElfSection | None:
        """First section called ``name``, or ``None``."""
        for section in self.sections:
            if section.name == name:
                return section
        return None


def read_elf(data: object) -> ElfImage:
    """Parse an ELF file's header, section table and first ``SHT_SYMTAB``."""
    return _read_elf(as_bytes(data))


@guard_parser
def _read_elf(buf: bytes) -> ElfImage:
    if len(buf) < ef.EI_NIDENT:
        raise ParseError("file is too small for an ELF identification block", 0)
    if buf[:4] != ef.ELFMAG:
        raise ParseError("bad ELF magic", 0)
    elf_class = buf[ef.EI_CLASS]
    encoding = buf[ef.EI_DATA]
    if elf_class not in (ef.ELFCLASS32, ef.ELFCLASS64):
        raise ParseError(f"unsupported ELF class {elf_class}", ef.EI_CLASS)
    if encoding not in (ef.ELFDATA2LSB, ef.ELFDATA2MSB):
        raise ParseError(f"unsupported ELF data encoding {encoding}", ef.EI_DATA)
    if buf[ef.EI_VERSION] != ef.EV_CURRENT:
        raise ParseError(f"unsupported ELF identification version {buf[ef.EI_VERSION]}", ef.EI_VERSION)
    bits = 32 if elf_class == ef.ELFCLASS32 else 64
    little = encoding == ef.ELFDATA2LSB
    if len(buf) < ef.EHDR_SIZE[bits]:
        raise ParseError("truncated ELF header", 0)

    reader = ByteReader(buf, little_endian=little)
    reader.seek(ef.EI_NIDENT)
    e_type = reader.u16()
    e_machine = reader.u16()
    e_version = reader.u32()
    word = reader.u32 if bits == 32 else reader.u64
    e_entry = word()
    e_phoff = word()
    e_shoff = word()
    header = ElfHeader(
        bits=bits,
        little_endian=little,
        ident_version=buf[ef.EI_VERSION],
        osabi=buf[ef.EI_OSABI],
        abi_version=buf[ef.EI_ABIVERSION],
        e_type=e_type,
        e_machine=e_machine,
        e_version=e_version,
        e_entry=e_entry,
        e_phoff=e_phoff,
        e_shoff=e_shoff,
        e_flags=reader.u32(),
        e_ehsize=reader.u16(),
        e_phentsize=reader.u16(),
        e_phnum=reader.u16(),
        e_shentsize=reader.u16(),
        e_shnum=reader.u16(),
        e_shstrndx=reader.u16(),
    )
    names = Budget(NAME_FACTOR * len(buf) + BUDGET_SLACK, "decoded section and symbol names")
    sections = _read_sections(buf, header, names)
    symbols, symtab_index = _read_symbols(sections, header, names)
    return ElfImage(header, sections, symbols, symtab_index)


def _read_section_header(buf: bytes, offset: int, header: ElfHeader) -> tuple[int, ...]:
    reader = ByteReader(buf, little_endian=header.little_endian)
    reader.seek(offset)
    if header.bits == 32:
        return tuple(reader.u32() for _ in range(10))
    return (reader.u32(), reader.u32(), reader.u64(), reader.u64(), reader.u64(), reader.u64(),
            reader.u32(), reader.u32(), reader.u64(), reader.u64())


def _read_sections(buf: bytes, header: ElfHeader, name_budget: Budget) -> tuple[ElfSection, ...]:
    if header.e_shoff == 0:
        if header.e_shnum != 0:
            raise ParseError("section count given without a section header table")
        return ()
    entry_size = header.e_shentsize
    if entry_size < ef.SHDR_SIZE[header.bits] or entry_size > MAX_ENTRY_SIZE:
        raise ParseError(f"unsupported section header entry size {entry_size}")
    if header.e_shoff > len(buf) or entry_size > len(buf) - header.e_shoff:
        raise ParseError("section header table lies outside the file", header.e_shoff)
    first = _read_section_header(buf, header.e_shoff, header)
    count = header.e_shnum
    if count == 0:
        count = first[5]  # extended numbering: section 0's sh_size holds the count
        if count == 0:
            raise ParseError("section header table has no entries", header.e_shoff)
    if count > MAX_ELF_SECTIONS:
        raise ParseError(f"more than {MAX_ELF_SECTIONS} sections", header.e_shoff)
    if count * entry_size > len(buf) - header.e_shoff:
        raise ParseError("section header table extends past the end of the file", header.e_shoff)
    shstrndx = header.e_shstrndx
    if shstrndx == ef.SHN_XINDEX:
        shstrndx = first[6]  # extended numbering: section 0's sh_link holds the index
    if shstrndx >= count:
        raise ParseError(f"section name table index {shstrndx} is out of range")

    raw = [first] + [_read_section_header(buf, header.e_shoff + index * entry_size, header)
                     for index in range(1, count)]
    copies = Budget(CONTENT_FACTOR * len(buf) + BUDGET_SLACK, "overlapping section contents")
    contents: list[bytes] = []
    for index, fields in enumerate(raw):
        sh_type, offset, size = fields[1], fields[4], fields[5]
        if sh_type in (ef.SHT_NULL, ef.SHT_NOBITS) or size == 0:
            contents.append(b"")
            continue
        if offset > len(buf) or size > len(buf) - offset:
            raise ParseError(f"section {index} contents extend past the end of the file", offset)
        copies.spend(size, offset)
        contents.append(buf[offset:offset + size])

    names = _Names(contents[shstrndx], MAX_SECTION_NAME, "section name", name_budget) if shstrndx else None
    sections = []
    for index, fields in enumerate(raw):
        name = names.get(fields[0]) if names is not None else ""
        sections.append(
            ElfSection(
                index=index,
                name=name,
                sh_type=fields[1],
                flags=fields[2],
                addr=fields[3],
                offset=fields[4],
                size=fields[5],
                link=fields[6],
                info=fields[7],
                addralign=fields[8],
                entsize=fields[9],
                data=contents[index],
            )
        )
    return tuple(sections)


def _read_symbols(sections: tuple[ElfSection, ...], header: ElfHeader,
                  name_budget: Budget) -> tuple[tuple[ElfSymbol, ...], int | None]:
    symtab = next((section for section in sections if section.sh_type == ef.SHT_SYMTAB), None)
    if symtab is None:
        return (), None
    record_size = ef.SYM_SIZE[header.bits]
    entry_size = symtab.entsize or record_size
    if entry_size < record_size or entry_size > MAX_ENTRY_SIZE:
        raise ParseError(f"unsupported symbol entry size {entry_size}", symtab.offset)
    if symtab.size % entry_size:
        raise ParseError("symbol table size is not a multiple of its entry size", symtab.offset)
    count = symtab.size // entry_size
    if count > MAX_ELF_SYMBOLS:
        raise ParseError(f"more than {MAX_ELF_SYMBOLS} symbols", symtab.offset)
    if symtab.link >= len(sections):
        raise ParseError("symbol table links to a missing string table", symtab.offset)
    strings = sections[symtab.link].data if symtab.link != ef.SHN_UNDEF else b""

    extended: bytes | None = None
    for section in sections:
        if section.sh_type == ef.SHT_SYMTAB_SHNDX and section.link == symtab.index:
            extended = section.data
            break

    reader = ByteReader(symtab.data, little_endian=header.little_endian)
    index_reader = ByteReader(extended, little_endian=header.little_endian) if extended is not None else None
    names = _Names(strings, MAX_SYMBOL_NAME, "symbol name", name_budget)
    symbols = []
    for index in range(count):
        reader.seek(index * entry_size)
        if header.bits == 32:
            name_offset, value, size = reader.u32(), reader.u32(), reader.u32()
            info, other, shndx = reader.u8(), reader.u8(), reader.u16()
        else:
            name_offset, info, other, shndx = reader.u32(), reader.u8(), reader.u8(), reader.u16()
            value, size = reader.u64(), reader.u64()
        if shndx == ef.SHN_XINDEX and index_reader is not None:
            index_reader.seek(min(index * 4, index_reader.end))
            shndx = index_reader.u32()
        symbols.append(ElfSymbol(index, names.get(name_offset), value, size, info, other, shndx))
    return tuple(symbols), symtab.index


_BINDINGS = MappingProxyType({ef.STB_LOCAL: SymbolBinding.LOCAL, ef.STB_WEAK: SymbolBinding.WEAK})


def symbols_from_elf(image: ElfImage, base: int = 0, *, labels: bool = False,
                     with_skipped: bool = False) -> tuple[Symbol, ...] | tuple[tuple[Symbol, ...], int]:
    """Convert the defined ``STT_FUNC``/``STT_OBJECT`` symbols back into :class:`Symbol` objects.

    Addresses become offsets from ``base``; symbols below ``base``, undefined
    or common symbols, and names that are not valid :class:`Symbol` names are
    skipped.  On ARM, bit 0 of a function value is decoded as the Thumb flag.
    ``STB_LOCAL`` and ``STB_WEAK`` become the matching :class:`SymbolBinding`
    (anything else is global).  With ``labels``, ``STT_NOTYPE`` symbols that
    belong to a section (code labels, mapping symbols) are returned as
    :attr:`SymbolKind.LABEL` symbols too.  With ``with_skipped``, the result
    is ``(symbols, skipped)``, where ``skipped`` counts the defined symbols
    left out because they lie below ``base`` or have invalid names.
    """
    if not isinstance(image, ElfImage):
        raise TypeError("image must be an ElfImage")
    if isinstance(base, bool) or not isinstance(base, int) or base < 0:
        raise ExportError("base must be a non-negative integer")
    symbols, skipped = _symbols_from_elf(image, base, labels)
    return (symbols, skipped) if with_skipped else symbols


def _symbols_from_elf(image: ElfImage, base: int, labels: bool) -> tuple[tuple[Symbol, ...], int]:
    arm = image.machine == EM_ARM
    skipped = 0
    result = []
    for elf_symbol in image.symbols:
        if elf_symbol.type == ef.STT_FUNC:
            kind = SymbolKind.FUNC
        elif elf_symbol.type == ef.STT_OBJECT:
            kind = SymbolKind.OBJECT
        elif labels and elf_symbol.type == ef.STT_NOTYPE and elf_symbol.index:
            kind = SymbolKind.LABEL
            if elf_symbol.shndx >= ef.SHN_LORESERVE:
                continue
        else:
            continue
        if elf_symbol.shndx in (ef.SHN_UNDEF, ef.SHN_COMMON):
            continue
        value = elf_symbol.value
        thumb = False
        if arm and kind is SymbolKind.FUNC and value & 1:
            value &= ~1
            thumb = True
        if value < base:
            skipped += 1
            continue
        binding = _BINDINGS.get(elf_symbol.bind, SymbolBinding.GLOBAL)
        try:
            result.append(Symbol(elf_symbol.name, value - base, elf_symbol.size, kind, thumb=thumb, binding=binding))
        except ExportError:
            skipped += 1
            continue
    return normalize_symbols(result), skipped


def read_build_id(image: ElfImage) -> bytes | None:
    """The ``NT_GNU_BUILD_ID`` payload of the first ``SHT_NOTE`` section that has one."""
    if not isinstance(image, ElfImage):
        raise TypeError("image must be an ElfImage")
    for section in image.sections:
        if section.sh_type != ef.SHT_NOTE:
            continue
        reader = ByteReader(section.data, little_endian=image.little_endian)
        while reader.remaining >= 12:
            namesz, descsz, note_type = reader.u32(), reader.u32(), reader.u32()
            name_size = (namesz + 3) & ~3
            desc_size = (descsz + 3) & ~3
            if name_size + desc_size > reader.remaining:
                break
            name = reader.read(name_size)[:namesz]
            desc = reader.read(desc_size)[:descsz]
            if note_type == 3 and name == b"GNU\x00" and desc:
                return desc
    return None
