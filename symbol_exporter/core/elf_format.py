"""ELF constants and record layouts (System V gABI, "Object Files" chapter)."""

from __future__ import annotations

from types import MappingProxyType

ELFMAG = b"\x7fELF"
EI_NIDENT = 16
EI_CLASS = 4
EI_DATA = 5
EI_VERSION = 6
EI_OSABI = 7
EI_ABIVERSION = 8

ELFCLASS32 = 1
ELFCLASS64 = 2
ELFDATA2LSB = 1
ELFDATA2MSB = 2
EV_CURRENT = 1
ELFOSABI_NONE = 0

ET_NONE = 0
ET_REL = 1
ET_EXEC = 2
ET_DYN = 3
ET_CORE = 4

SHT_NULL = 0
SHT_PROGBITS = 1
SHT_SYMTAB = 2
SHT_STRTAB = 3
SHT_RELA = 4
SHT_HASH = 5
SHT_DYNAMIC = 6
SHT_NOTE = 7
SHT_NOBITS = 8
SHT_REL = 9
SHT_DYNSYM = 11
SHT_SYMTAB_SHNDX = 18

SHF_WRITE = 0x1
SHF_ALLOC = 0x2
SHF_EXECINSTR = 0x4
SHF_COMPRESSED = 0x800

SHN_UNDEF = 0
SHN_LORESERVE = 0xFF00
SHN_ABS = 0xFFF1
SHN_COMMON = 0xFFF2
SHN_XINDEX = 0xFFFF

STB_LOCAL = 0
STB_GLOBAL = 1
STB_WEAK = 2

STT_NOTYPE = 0
STT_OBJECT = 1
STT_FUNC = 2
STT_SECTION = 3
STT_FILE = 4

STV_DEFAULT = 0

#: ``struct`` formats (without byte-order prefix) for Elf32/Elf64 records.
EHDR_FORMAT = MappingProxyType({32: "16sHHIIIIIHHHHHH", 64: "16sHHIQQQIHHHHHH"})
SHDR_FORMAT = MappingProxyType({32: "IIIIIIIIII", 64: "IIQQQQIIQQ"})
SYM_FORMAT = MappingProxyType({32: "IIIBBH", 64: "IBBHQQ"})

#: Record sizes in bytes.
EHDR_SIZE = MappingProxyType({32: 52, 64: 64})
SHDR_SIZE = MappingProxyType({32: 40, 64: 64})
SYM_SIZE = MappingProxyType({32: 16, 64: 24})


def st_info(bind: int, sym_type: int) -> int:
    """``ELF32_ST_INFO`` / ``ELF64_ST_INFO``."""
    return ((bind & 0xF) << 4) | (sym_type & 0xF)


def st_bind(info: int) -> int:
    return (info >> 4) & 0xF


def st_type(info: int) -> int:
    return info & 0xF
