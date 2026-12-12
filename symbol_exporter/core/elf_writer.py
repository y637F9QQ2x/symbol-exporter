"""Write ELF symbol files.

The output is an ``ET_EXEC`` image without program headers whose section
table holds:

* one ``SHT_NOBITS`` placeholder per section of the layout
  (:func:`~.layout.plan_sections`): the analysed binary's own sections where
  they are known, plus synthetic ones for symbols outside them.  No two of
  them overlap; their flags follow the section contents (code
  ``SHF_ALLOC|SHF_EXECINSTR``, read-only data ``SHF_ALLOC``, writable data
  ``SHF_ALLOC|SHF_WRITE``).  Every symbol points at the section that contains
  it, so debuggers classify and relocate it with that section;
* ``.note.gnu.build-id`` (``SHT_NOTE``) when a build-id is given, so
  debuggers can match the file to the module it describes;
* optional extra sections (the DWARF writer adds ``.debug_*`` here);
* ``.symtab`` - local symbols first (``sh_info`` is the first non-local
  index), then global and weak ones; ``STT_FUNC``, ``STT_OBJECT`` or
  ``STT_NOTYPE`` (labels and mapping symbols);
* ``.strtab`` and ``.shstrtab``.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from types import MappingProxyType
from typing import Iterable, Sequence

from . import elf_format as ef
from .arch import ArchSpec, resolve_arch
from .errors import ExportError
from .layout import Section, SectionIndex, SectionKind, plan_sections
from .models import Symbol, SymbolBinding, SymbolKind, normalize_symbols, validate_name

__all__ = ["BUILD_ID_SECTION", "ExtraSection", "build_elf", "build_id_note", "write_elf_symtab"]

BUILD_ID_SECTION = ".note.gnu.build-id"
_RESERVED_SECTION_NAMES = frozenset({"", ".text", ".data", ".symtab", ".strtab", ".shstrtab", BUILD_ID_SECTION})
_U32_MAX = 0xFFFFFFFF
_MAX_ALIGNMENT = 4096
_MAX_BUILD_ID = 64
_SECTION_FLAGS = MappingProxyType({
    SectionKind.CODE: ef.SHF_ALLOC | ef.SHF_EXECINSTR,
    SectionKind.RODATA: ef.SHF_ALLOC,
    SectionKind.DATA: ef.SHF_ALLOC | ef.SHF_WRITE,
})
_BINDINGS = MappingProxyType({SymbolBinding.LOCAL: ef.STB_LOCAL, SymbolBinding.GLOBAL: ef.STB_GLOBAL,
                              SymbolBinding.WEAK: ef.STB_WEAK})
_TYPES = MappingProxyType({SymbolKind.FUNC: ef.STT_FUNC, SymbolKind.OBJECT: ef.STT_OBJECT,
                           SymbolKind.LABEL: ef.STT_NOTYPE})


@dataclass(frozen=True, slots=True)
class ExtraSection:
    """A non-allocated section with file contents (for example ``.debug_info``)."""

    name: str
    data: bytes
    sh_type: int = ef.SHT_PROGBITS
    flags: int = 0
    addralign: int = 1
    entsize: int = 0

    def __post_init__(self) -> None:
        validate_name(self.name, "section name")
        if not self.name.isascii() or not self.name.isprintable() or self.name in _RESERVED_SECTION_NAMES:
            raise ExportError(f"invalid extra section name {self.name!r}")
        if not isinstance(self.data, bytes):
            raise ExportError("extra section data must be bytes")
        for field_name, value in (("sh_type", self.sh_type), ("flags", self.flags), ("addralign", self.addralign),
                                  ("entsize", self.entsize)):
            if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= _U32_MAX:
                raise ExportError(f"extra section {field_name} must be an integer in 0..{_U32_MAX:#x}")
        if self.sh_type in (ef.SHT_NULL, ef.SHT_NOBITS, ef.SHT_SYMTAB):
            raise ExportError("extra sections must have file contents and cannot be symbol tables")
        if self.addralign < 1 or self.addralign & (self.addralign - 1) or self.addralign > _MAX_ALIGNMENT:
            raise ExportError(f"extra section alignment must be a power of two no larger than {_MAX_ALIGNMENT}")


class _StringTable:
    """ELF string table with de-duplicated entries (offset 0 is the empty string)."""

    __slots__ = ("_buffer", "_offsets")

    def __init__(self) -> None:
        self._buffer = bytearray(b"\x00")
        self._offsets: dict[str, int] = {"": 0}

    def add(self, text: str) -> int:
        offset = self._offsets.get(text)
        if offset is None:
            offset = len(self._buffer)
            if offset > _U32_MAX:
                raise ExportError("string table exceeds 4 GiB")
            self._buffer += text.encode("utf-8") + b"\x00"
            self._offsets[text] = offset
        return offset

    def data(self) -> bytes:
        return bytes(self._buffer)


class _Section:
    __slots__ = ("name", "sh_type", "flags", "addr", "size", "data", "link", "info", "addralign", "entsize", "offset")

    def __init__(self, name: str, sh_type: int, flags: int = 0, *, addr: int = 0, size: int | None = None,
                 data: bytes = b"", link: int = 0, info: int = 0, addralign: int = 1, entsize: int = 0) -> None:
        self.name = name
        self.sh_type = sh_type
        self.flags = flags
        self.addr = addr
        self.data = data
        self.size = len(data) if size is None else size
        self.link = link
        self.info = info
        self.addralign = addralign
        self.entsize = entsize
        self.offset = 0


def _check_base(base: object, spec: ArchSpec) -> int:
    if isinstance(base, bool) or not isinstance(base, int):
        raise ExportError(f"base address must be an integer, not {type(base).__name__}")
    base = int(base)
    if base < 0 or base > spec.max_address:
        raise ExportError(f"base address {base:#x} does not fit a {spec.bits}-bit ELF file")
    return base


def _align(value: int, alignment: int) -> int:
    return (value + alignment - 1) & ~(alignment - 1)


def build_id_note(build_id: bytes, little_endian: bool) -> bytes:
    """An ``NT_GNU_BUILD_ID`` note record (owner ``GNU``) carrying ``build_id``."""
    if not isinstance(build_id, (bytes, bytearray)) or not 1 <= len(build_id) <= _MAX_BUILD_ID:
        raise ExportError(f"build-id must be 1..{_MAX_BUILD_ID} bytes")
    order = "<" if little_endian else ">"
    payload = bytes(build_id) + bytes(-len(build_id) % 4)
    return struct.pack(order + "III", 4, len(build_id), 3) + b"GNU\x00" + payload


def write_elf_symtab(symbols: Iterable[Symbol], arch: str | ArchSpec, base: int = 0, *,
                     sections: Sequence[Section] | None = None, build_id: bytes | None = None) -> bytes:
    """Return an ELF file containing ``symbols`` placed at ``base + symbol.addr``.

    ``arch`` is a Binary Ninja architecture name (see
    :func:`~.arch.supported_architectures`) or an :class:`~.arch.ArchSpec`; it
    selects ELF32/ELF64, the byte order, ``e_machine`` and ``e_flags``.
    ``sections`` are the binary's sections (offsets from ``base``); without
    them the layout is synthesised from the symbols.
    """
    spec = resolve_arch(arch)
    return build_elf(normalize_symbols(symbols), spec, base, sections=sections, build_id=build_id)


def build_elf(symbols: Sequence[Symbol], spec: ArchSpec, base: int, extra_sections: Sequence[ExtraSection] = (),
              *, sections: Sequence[Section] | None = None, build_id: bytes | None = None) -> bytes:
    """Assemble the ELF image; ``symbols`` must come from :func:`normalize_symbols`."""
    spec = resolve_arch(spec)
    base = _check_base(base, spec)
    bits = spec.bits
    endian = "<" if spec.little_endian else ">"
    max_address = spec.max_address
    word = spec.address_size

    for extra in extra_sections:
        if not isinstance(extra, ExtraSection):
            raise ExportError("extra_sections must contain ExtraSection objects")
    names = [extra.name for extra in extra_sections]
    if len(set(names)) != len(names):
        raise ExportError("extra section names must be unique")
    layout = plan_sections(symbols, sections or ())
    if set(names) & {section.name for section in layout}:
        raise ExportError("an extra section has the name of an allocated section")
    note = build_id_note(build_id, spec.little_endian) if build_id is not None else None

    elf_sections: list[_Section] = [_Section("", ef.SHT_NULL)]
    note_placed = False
    for section in layout:
        start = base + section.start
        end = base + section.end
        if start > max_address or end > max_address + 1:
            raise ExportError(f"section {section.name} range {start:#x}..{end:#x} does not fit a {bits}-bit ELF file")
        flags = _SECTION_FLAGS[section.kind]
        name = section.name
        if name == BUILD_ID_SECTION and note is not None:
            if len(note) <= section.size:
                elf_sections.append(_Section(name, ef.SHT_NOTE, ef.SHF_ALLOC, addr=start, data=note, addralign=4))
                note_placed = True
                continue
            name += "_"
        # sh_size cannot hold 2**bits: a section covering the entire address space loses its last byte (symbols
        # keep their section index, which comes from the unclipped layout).
        elf_sections.append(_Section(name, ef.SHT_NOBITS, flags, addr=start, size=min(end - start, max_address)))
    if note is not None and not note_placed:
        elf_sections.append(_Section(BUILD_ID_SECTION, ef.SHT_NOTE, data=note, addralign=4))
    for extra in extra_sections:
        elf_sections.append(_Section(extra.name, extra.sh_type, extra.flags, data=extra.data,
                                     addralign=extra.addralign, entsize=extra.entsize))

    symtab_index = len(elf_sections)
    strtab_index = symtab_index + 1
    shstrtab_index = symtab_index + 2
    if shstrtab_index >= ef.SHN_LORESERVE:
        raise ExportError("too many sections for an ELF file without extended section numbering")

    index = SectionIndex(layout)
    strtab = _StringTable()
    sym_format = endian + ef.SYM_FORMAT[bits]
    locals_: list[bytes] = [struct.pack(sym_format, *([0] * 6))]
    globals_: list[bytes] = []
    for symbol in symbols:
        value = base + symbol.addr
        if spec.thumb_bit and symbol.kind is SymbolKind.FUNC:
            # On ARM, bit 0 of a function value is the Thumb marker, so it must be free.
            if value & 1:
                raise ExportError(f"ARM function {symbol.name!r} has an odd address {value:#x}")
            if symbol.thumb:
                value |= 1
        if value > max_address:  # pragma: no cover - implied by the section range check above
            raise ExportError(f"symbol {symbol.name!r} address {value:#x} does not fit a {bits}-bit ELF file")
        if symbol.size > max_address:
            raise ExportError(f"symbol {symbol.name!r} size {symbol.size:#x} does not fit a {bits}-bit ELF file")
        info = ef.st_info(_BINDINGS[symbol.binding], _TYPES[symbol.kind])
        name_offset = strtab.add(symbol.name)
        position = index.index_of(symbol.addr)
        shndx = ef.SHN_ABS if position is None else position + 1  # the plan covers every symbol
        if bits == 32:
            record = struct.pack(sym_format, name_offset, value, symbol.size, info, ef.STV_DEFAULT, shndx)
        else:
            record = struct.pack(sym_format, name_offset, info, ef.STV_DEFAULT, shndx, value, symbol.size)
        (locals_ if symbol.binding is SymbolBinding.LOCAL else globals_).append(record)
    elf_sections.append(_Section(".symtab", ef.SHT_SYMTAB, data=b"".join(locals_ + globals_), link=strtab_index,
                                 info=len(locals_), addralign=word, entsize=ef.SYM_SIZE[bits]))
    elf_sections.append(_Section(".strtab", ef.SHT_STRTAB, data=strtab.data()))

    shstrtab = _StringTable()
    name_offsets = [shstrtab.add(section.name) for section in elf_sections]
    name_offsets.append(shstrtab.add(".shstrtab"))
    elf_sections.append(_Section(".shstrtab", ef.SHT_STRTAB, data=shstrtab.data()))

    header_size = ef.EHDR_SIZE[bits]
    offset = header_size
    body = bytearray()
    for section in elf_sections:
        if section.sh_type == ef.SHT_NULL:
            continue
        if section.sh_type == ef.SHT_NOBITS:
            section.offset = header_size
            continue
        aligned = _align(offset, section.addralign)
        body += bytes(aligned - offset)
        section.offset = aligned
        body += section.data
        offset = aligned + len(section.data)
    section_header_offset = _align(offset, word)
    body += bytes(section_header_offset - offset)
    total_size = section_header_offset + len(elf_sections) * ef.SHDR_SIZE[bits]
    if bits == 32 and total_size > _U32_MAX:
        raise ExportError("output exceeds the 4 GiB limit of a 32-bit ELF file")

    ident = (
        ef.ELFMAG
        + bytes(
            (
                ef.ELFCLASS64 if bits == 64 else ef.ELFCLASS32,
                ef.ELFDATA2LSB if spec.little_endian else ef.ELFDATA2MSB,
                ef.EV_CURRENT,
                spec.osabi,
                spec.abi_version,
            )
        )
        + bytes(ef.EI_NIDENT - 9)
    )
    header = struct.pack(
        endian + ef.EHDR_FORMAT[bits],
        ident,
        ef.ET_EXEC,
        spec.machine,
        ef.EV_CURRENT,
        0,  # e_entry
        0,  # e_phoff: no program headers
        section_header_offset,
        spec.flags,
        header_size,
        0,  # e_phentsize
        0,  # e_phnum
        ef.SHDR_SIZE[bits],
        len(elf_sections),
        shstrtab_index,
    )
    shdr_format = endian + ef.SHDR_FORMAT[bits]
    headers = b"".join(
        struct.pack(
            shdr_format,
            name_offsets[position],
            section.sh_type,
            section.flags,
            section.addr,
            section.offset,
            section.size,
            section.link,
            section.info,
            section.addralign if section.sh_type != ef.SHT_NULL else 0,
            section.entsize,
        )
        for position, section in enumerate(elf_sections)
    )
    return header + bytes(body) + headers
