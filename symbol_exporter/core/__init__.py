"""Pure-Python core of Symbol Exporter (standard library only, no Binary Ninja imports).

Writers: :func:`write_elf_symtab`, :func:`write_dwarf`, :func:`write_linker_map`,
:func:`gdb_script`, :func:`lldb_script`; layout and derived symbols:
:func:`plan_sections`, :func:`mapping_symbols`, :func:`chunk_symbols`.
Readers (used for verification and round trips): :func:`read_elf`,
:func:`read_symbol_file`, :func:`parse_abbrev_table`, :func:`parse_debug_info`,
:func:`parse_linker_map`, :func:`check_script`, :func:`read_identity`.
"""

from __future__ import annotations

from .arch import ArchSpec, infer_arch, resolve_arch, supported_architectures
from .derived import chunk_symbols, mapping_symbols
from .dwarf_reader import parse_abbrev_table, parse_debug_info, summarize_units
from .dwarf_writer import write_dwarf
from .elf_reader import read_elf, symbols_from_elf
from .elf_writer import write_elf_symtab
from .errors import ExportError, ParseError, SymbolExporterError
from .identity import BinaryIdentity, read_identity
from .layout import Section, SectionKind, plan_sections
from .map_writer import parse_linker_map, symbols_from_map, write_linker_map
from .models import (
    Enumerator,
    Member,
    Parameter,
    Symbol,
    SymbolBinding,
    SymbolKind,
    TypeEncoding,
    TypeInfo,
    normalize_symbols,
    normalize_types,
)
from .script_gen import check_script, gdb_script, lldb_script
from .symbol_reader import read_symbol_file

__all__ = [
    "ArchSpec",
    "BinaryIdentity",
    "Enumerator",
    "ExportError",
    "Member",
    "Parameter",
    "ParseError",
    "Section",
    "SectionKind",
    "Symbol",
    "SymbolBinding",
    "SymbolExporterError",
    "SymbolKind",
    "TypeEncoding",
    "TypeInfo",
    "check_script",
    "chunk_symbols",
    "gdb_script",
    "infer_arch",
    "lldb_script",
    "mapping_symbols",
    "normalize_symbols",
    "normalize_types",
    "parse_abbrev_table",
    "parse_debug_info",
    "parse_linker_map",
    "plan_sections",
    "read_elf",
    "read_identity",
    "read_symbol_file",
    "resolve_arch",
    "summarize_units",
    "supported_architectures",
    "symbols_from_elf",
    "symbols_from_map",
    "write_dwarf",
    "write_elf_symtab",
    "write_linker_map",
]
