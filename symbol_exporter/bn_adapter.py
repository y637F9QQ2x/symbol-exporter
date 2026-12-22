"""Binary Ninja glue: collect names, types and layout from a BinaryView and write the exports.

Everything that touches the Binary Ninja API lives here; the formats are
produced by the pure-Python ``core`` package.  Addresses handed to the core
are offsets from the *origin*: the image base, or the lowest mapped address
when a segment lies below it.
"""

from __future__ import annotations

import bisect
import errno
import os
import re
import secrets
import stat
from collections import deque
from dataclasses import dataclass, replace
from typing import Any, Callable, Iterable, Sequence

from binaryninja import (
    AnalysisState,
    Endianness,
    NamedTypeReferenceClass,
    SectionSemantics,
    StructureVariant,
    SymbolBinding,
    SymbolType,
    TypeClass,
)

from .core.arch import EM_ARM, EM_NONE, ArchSpec, infer_arch, with_elf_header
from .core.derived import chunk_symbols, mapping_symbols
from .core.dwarf_writer import DEFAULT_CU_NAME, write_dwarf
from .core.elf_writer import write_elf_symtab
from .core.errors import ExportError, ParseError, SymbolExporterError
from .core.identity import BinaryIdentity, read_identity
from .core.layout import Section, SectionKind, plan_sections, sanitize_section_name
from .core.map_writer import write_linker_map
from .core.models import (
    MAX_PARAMETERS,
    MAX_RANGES,
    MAX_SCOPE_DEPTH,
    MAX_TYPE_SIZE,
    MAX_TYPES,
    U64_MAX,
    Enumerator,
    Member,
    Parameter,
    Symbol,
    SymbolBinding as Binding,
    SymbolKind,
    TypeEncoding,
    TypeInfo,
    count_kinds,
    derived_type_name,
    normalize_symbols,
    normalize_types,
    sanitize_name,
)
from .core.names import mangling_scheme, split_qualified_name
from .core.script_gen import DEFAULT_VERIFY_LIMIT, MAX_VERIFY_LIMIT, gdb_script, lldb_script, quote_argument

__all__ = [
    "Collection",
    "ExportCancelled",
    "ExportOptions",
    "ExportReport",
    "NothingToExport",
    "analysis_running",
    "arch_spec_for_view",
    "bundle_paths",
    "bundle_stem",
    "collect",
    "convert_type",
    "export_bundle",
    "export_linker_map",
    "export_symbol_file",
    "function_size",
    "image_base",
    "is_auto_name",
    "is_generated_symbol",
    "module_name",
    "view_identity",
    "view_sections",
    "write_file_atomic",
    "write_files_atomic",
]

#: Symbol types naming code or data that lives in another module (never exported).
_EXTERNAL_SYMBOL_TYPES = frozenset({SymbolType.ExternalSymbol})
#: Import-related symbols at addresses inside this module (exported as stubs and slots when enabled).
_IMPORT_SYMBOL_TYPES = frozenset({SymbolType.ImportAddressSymbol, SymbolType.ImportedFunctionSymbol,
                                  SymbolType.ImportedDataSymbol})
_FUNCTION_SYMBOL_TYPES = frozenset({SymbolType.FunctionSymbol, SymbolType.LibraryFunctionSymbol})
#: Binary Ninja's default names for unnamed functions and data.
_AUTO_NAME_RE = re.compile(r"(?:sub|data|j_sub)_[0-9a-fA-F]+")
#: Data symbols Binary Ninja's ELF, PE and Mach-O loaders define for the file's own headers and tables.
_LOADER_NAME_RE = re.compile(
    r"__(?:elf_(?:header|program_headers|section_headers|dynamic_table|hash_table|interp|rel_table|rela_table"
    r"|symbol_table)|dos_header|dos_stub|rich_header|coff_header|te_header|pe(?:32|64)?_\w+|section_headers"
    r"|sec_hdr_\w*|debug_directory_entries|delay_import_\w+|delay_export_\w+|export_directory_table"
    r"|export_name_ptr_table_\w*|import_directory_entries|import_lookup_table_\w*|import_name_\w*"
    r"|load_configuration_directory_table|tls_directory|seh_table|macho_\w+|fat_header|fat_arch_entries"
    r"|chain_starts|thread_starts)"
)
_UNSAFE_FILE_CHARS = re.compile(r"[^A-Za-z0-9._-]")
#: Names Windows maps to devices in any directory, also with an extension (``nul.dll.sym.elf``).
_WINDOWS_DEVICES = frozenset({"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$", *(f"COM{i}" for i in range(1, 10)),
                              *(f"LPT{i}" for i in range(1, 10))})
_CV_RE = re.compile(r"^(?:(?:const|volatile)\s+)+|(?:\s+(?:const|volatile))+$")
#: Characters with a meaning in Markdown, escaped where untrusted names reach the report.
_MARKDOWN_SPECIAL = re.compile(r"([\\`*_\[\]()<>#!|~{}])")
_MAX_TYPE_DEPTH = 64
#: A named structure, union or class reached this deep is converted after the current top-level type, from depth
#: 0, instead of inline: chains of pointers between named types would otherwise reach _MAX_TYPE_DEPTH and be cut.
_DEFER_DEPTH = 16
#: Most type conversions (``key()`` calls) for one top-level type before the rest is cut off.
_MAX_TYPE_STEPS = 200_000
_ANONYMOUS_MARKER = " <anonymous #"
_MAX_DETAILS = 20
#: What each kind of cut in ``Collection.incomplete`` means.  Type cuts can hide further cuts below them, so
#: their counts are lower bounds.
_INCOMPLETE_TEXT = {
    "type_cut": (f"Symbol or parameter types cut short (nested deeper than {_MAX_TYPE_DEPTH} levels, or more than "
                 f"{_MAX_TYPE_STEPS} conversion steps; the rest is left out or described as void, a byte array or "
                 "a declaration): at least {count}"),
    "type_table_full": (f"Symbol or parameter types not fully described because the type table reached its limit "
                        f"of {MAX_TYPES} types: at least {{count}}"),
    "ranges": (f"Functions with more than {MAX_RANGES} separate address ranges, described by their entry chunk "
               "only: {count}"),
    "params": f"Functions with more than {MAX_PARAMETERS} parameters, exported without a prototype: {{count}}",
    "scope": (f"Names nested deeper than {MAX_SCOPE_DEPTH} namespaces or classes, exported without their scope in "
              "DWARF: {count}"),
    "data_size": "Data symbols running past the end of the target's address space, cut at its end: {count}",
}
_PROGRESS_EVERY = 256
_FAIL = object()
Progress = Callable[[str], None]


class ExportCancelled(SymbolExporterError):
    """The user cancelled the export."""


class NothingToExport(ExportError):
    """No function or data symbol qualified; ``explanation`` says why and nothing was written."""

    def __init__(self, explanation: str) -> None:
        super().__init__(explanation)
        self.explanation = explanation


@dataclass(frozen=True)
class ExportOptions:
    include_functions: bool = True
    include_data: bool = True
    include_auto_names: bool = True
    use_raw_names: bool = True
    include_dwarf: bool = True
    verify_limit: int = DEFAULT_VERIFY_LIMIT
    include_import_stubs: bool = True
    include_local_labels: bool = False
    #: Write the decorated (mangled) form of MSVC names in linker maps, as ``link.exe /MAP`` does.
    map_decorated_names: bool = False

    def __post_init__(self) -> None:
        limit = self.verify_limit
        if isinstance(limit, bool) or not isinstance(limit, int) or not 0 <= limit <= MAX_VERIFY_LIMIT:
            raise ExportError(f"verify_limit must be an integer in 0..{MAX_VERIFY_LIMIT}")


@dataclass(frozen=True)
class Collection:
    """Symbols, types and layout collected from one view.

    Symbol addresses are offsets from ``origin`` (the view address of offset
    0, normally the image base); the files are written with offset 0 at
    ``file_origin``, the corresponding link-time address.
    """

    symbols: tuple[Symbol, ...]
    types: tuple[TypeInfo, ...]
    arch: ArchSpec
    image_base: int
    skipped: int
    sections: tuple[Section, ...] = ()
    origin: int | None = None
    file_origin: int | None = None
    entry: int | None = None
    identity: BinaryIdentity | None = None
    skipped_details: tuple[str, ...] = ()
    excluded: tuple[tuple[str, int], ...] = ()
    cu_name: str = DEFAULT_CU_NAME
    comp_dir: str | None = None
    #: ``(reason, count)`` for details a format or work limit left out (see :data:`_INCOMPLETE_TEXT`).
    incomplete: tuple[tuple[str, int], ...] = ()

    @property
    def function_count(self) -> int:
        return sum(1 for s in self.symbols if s.kind is SymbolKind.FUNC and not s.symtab_only)

    @property
    def object_count(self) -> int:
        return count_kinds(self.symbols)[1]

    @property
    def view_origin(self) -> int:
        return self.image_base if self.origin is None else self.origin

    @property
    def image_offset(self) -> int:
        """How far the image base lies above the origin."""
        return self.image_base - self.view_origin

    @property
    def link_origin(self) -> int:
        return self.view_origin if self.file_origin is None else self.file_origin

    @property
    def file_image_base(self) -> int:
        """The image base in the written files (the module's link-time base)."""
        return self.link_origin + self.image_offset

    @property
    def is_empty(self) -> bool:
        return not any(s.kind is not SymbolKind.LABEL for s in self.symbols)


def _plural(count: int, word: str) -> str:
    return f"{count} {word}" if count == 1 else f"{count} {word}s"


def _entries(count: int) -> str:
    return "1 entry" if count == 1 else f"{count} entries"


def _markdown_text(text: str, limit: int = 300) -> str:
    """Untrusted text (names from the analysed binary) as literal Markdown: shortened, printable, escaped."""
    text = "".join(char if char.isprintable() else "?" for char in text)
    if len(text) > limit:
        text = text[:limit] + "..."
    return _MARKDOWN_SPECIAL.sub(r"\\\1", text)


@dataclass(frozen=True)
class ExportReport:
    """Outcome of one export: files, counts, skipped entries and how to load the result."""

    paths: tuple[str, ...]
    functions: int
    objects: int
    types: int
    skipped: int
    types_supported: bool = True
    skipped_details: tuple[str, ...] = ()
    instructions: tuple[str, ...] = ()
    #: ``(reason, count)`` for details a format or work limit left out of the written files.
    incomplete: tuple[tuple[str, int], ...] = ()

    def incomplete_lines(self) -> list[str]:
        """One sentence per kind of detail a limit left out (empty when nothing was cut)."""
        return [_INCOMPLETE_TEXT[reason].format(count=count) for reason, count in self.incomplete
                if reason in _INCOMPLETE_TEXT and count > 0]

    def counts(self) -> str:
        """``2 functions, 1 data symbol and 3 types`` (no type count for formats without types)."""
        parts = [_plural(self.functions, "function"), _plural(self.objects, "data symbol")]
        if self.types_supported:
            parts.append(_plural(self.types, "type"))
        return f"{', '.join(parts[:-1])} and {parts[-1]}"

    def summary(self) -> str:
        """One-line summary for the log."""
        text = f"exported {self.counts()} to {', '.join(self.paths)}"
        if self.skipped:
            text += f" ({_entries(self.skipped)} skipped)"
        return text

    def markdown(self) -> str:
        """The report shown after the export (Markdown)."""
        lines = [f"**Exported {self.counts()}.**", "", "Files written:", ""]
        lines += [f"* `{path}`" for path in self.paths]
        if self.instructions:
            lines += [""] + list(self.instructions)
        if self.skipped:
            lines += ["", f"{_entries(self.skipped)} could not be exported:", ""]
            lines += [f"* {_markdown_text(detail)}" for detail in self.skipped_details]
            if self.skipped > len(self.skipped_details):
                lines.append(f"* ... and {self.skipped - len(self.skipped_details)} more")
        incomplete = self.incomplete_lines()
        if incomplete:
            lines += ["", "Described incompletely (format or work limits):", ""]
            lines += [f"* {line}" for line in incomplete]
        return "\n".join(lines) + "\n"


# -- small helpers ---------------------------------------------------------------------------------


def _safe(getter: Callable[[], Any], default: Any = None) -> Any:
    """Call a Binary Ninja accessor, mapping any API failure to ``default``."""
    try:
        return getter()
    except Exception:  # noqa: BLE001 - the API may raise anything for odd views
        return default


def _int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return None


def _flag(value: Any, default: bool) -> bool:
    if value is None:
        return default
    try:
        return bool(value)
    except Exception:  # noqa: BLE001
        return default


def image_base(bv: Any) -> int:
    """The view's image base (``image_base``, falling back to ``start``)."""
    for name in ("image_base", "start"):
        value = _int(_safe(lambda name=name: getattr(bv, name)))
        if value is not None and 0 <= value <= U64_MAX:
            return value
    return 0


def analysis_running(bv: Any) -> bool:
    """True while Binary Ninja's auto-analysis of ``bv`` is in one of its active phases.

    ``HoldState`` (analysis held or auto-analysis disabled) and ``InitialState``
    (analysis never started) do not move to ``IdleState`` by themselves, so
    they do not count as running: waiting for them would never finish.
    """
    state = _safe(lambda: bv.analysis_progress.state)
    return state is not None and state in (AnalysisState.DiscoveryState, AnalysisState.DisassembleState,
                                           AnalysisState.AnalyzeState, AnalysisState.ExtendedAnalyzeState)


def view_identity(bv: Any) -> BinaryIdentity | None:
    """The analysed file's identity (ELF header, build-id, CodeView GUID, Mach-O UUID), read from the raw view."""
    parent = _safe(lambda: bv.parent_view)
    if parent is None:
        return None
    size = _int(_safe(lambda: parent.length))

    def read(offset: int, length: int) -> bytes:
        return parent.read(offset, length)

    try:
        return read_identity(read, size if size is not None and size >= 0 else None)
    except (ParseError, TypeError):
        return None


def arch_spec_for_view(bv: Any, identity: BinaryIdentity | None = None) -> ArchSpec:
    """ELF target description for the view's default architecture.

    When the analysed file is itself an ELF file of the same class and byte
    order, its ``e_machine``, ``e_flags`` and OS ABI are copied, so ABI
    details (RISC-V float ABI, MIPS ABI and ISA level...) match exactly.
    """
    arch = _safe(lambda: bv.arch)
    if arch is None:
        raise ExportError("the view has no architecture")
    name = _safe(lambda: arch.name, "") or ""
    address_size = _int(_safe(lambda: arch.address_size))
    endianness = _safe(lambda: arch.endianness, Endianness.LittleEndian)
    platform = _safe(lambda: bv.platform.name, "") or ""
    if address_size is None:
        address_size = 8
    spec = infer_arch(str(name), address_size, endianness != Endianness.BigEndian, str(platform))
    header = identity.elf if identity is not None else None
    if (header is not None and header.bits == spec.bits and header.little_endian == spec.little_endian
            and header.machine != EM_NONE):
        spec = with_elf_header(spec, machine=header.machine, flags=header.flags, osabi=header.osabi,
                               abi_version=header.abi_version)
    return spec


def is_auto_name(name: str) -> bool:
    """True for Binary Ninja's default names (``sub_401000``, ``data_404000``, ``j_sub_401000``)."""
    return _AUTO_NAME_RE.fullmatch(name) is not None


def is_generated_symbol(symbol: Any) -> bool:
    """True when Binary Ninja made the name up rather than taking it from the binary or the user.

    A missing symbol is generated (Binary Ninja shows a default ``sub_...``
    name).  A user-defined symbol never is, whatever its name.  An automatic
    symbol is generated when it has a default name, or when it is one of the
    data symbols Binary Ninja's loaders define for the file's own headers
    (``__elf_header``, ``__dos_header``, ...).  Names from the binary's own
    symbol tables are automatic symbols too, so ``auto`` alone is not enough.
    """
    if symbol is None:
        return True
    name = _safe(lambda: symbol.raw_name) or _safe(lambda: symbol.name) or ""
    auto = _safe(lambda: symbol.auto)
    if auto is not None and not auto:
        return False
    if is_auto_name(str(name)):
        return True
    return bool(auto) and _safe(lambda: symbol.type) == SymbolType.DataSymbol and \
        _LOADER_NAME_RE.fullmatch(str(name)) is not None


def function_size(func: Any) -> int:
    """Length of the contiguous run of address ranges that starts at the entry point.

    Ranges are merged while they touch or overlap; disjoint chunks (cold code
    placed elsewhere) are excluded.  Returns 0 when no range covers the entry.
    """
    start = _int(_safe(lambda: func.start))
    if start is None:
        return 0
    for low, high in _merged_ranges(func) or ():
        if low <= start < high:
            return high - start
    return 0


def _merged_ranges(func: Any) -> list[tuple[int, int]] | None:
    """The function's address ranges, merged where they touch; ``None`` if one runs past 64 bits."""
    ranges = []
    for item in _safe(lambda: list(func.address_ranges), []) or []:
        low = _int(_safe(lambda item=item: item.start))
        high = _int(_safe(lambda item=item: item.end))
        if low is None or high is None or high <= low or low < 0:
            continue
        if high > U64_MAX + 1:
            return None
        ranges.append((low, high))
    ranges.sort()
    merged: list[list[int]] = []
    for low, high in ranges:
        if merged and low <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], high)
        else:
            merged.append([low, high])
    return [(low, high) for low, high in merged]


# -- names --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Names:
    symtab: str
    debug_name: str | None = None
    scope: tuple[str, ...] = ()
    linkage_name: str | None = None
    #: The scope was nested too deeply to describe and was left out.
    scope_cut: bool = False


def _demangled(full: str | None, short: str | None) -> str | None:
    """``full`` without a leading return type or calling convention (``int foo::bar(int)`` -> ``foo::bar(int)``)."""
    if full is None:
        return short
    if short and short != full:
        position = full.find(short)
        while position >= 0:
            after = full[position + len(short):position + len(short) + 1]
            if after in ("", "("):
                return full[position:]
            position = full.find(short, position + 1)
    return full


def _pick_names(symbol: Any, fallback: Any, use_raw: bool) -> _Names | None:
    get = (lambda attribute: sanitize_name(_safe(lambda: getattr(symbol, attribute)))) if symbol is not None else (
        lambda attribute: None)
    raw = get("raw_name") or get("name")
    full = get("full_name")
    short = get("short_name")
    raw = raw or full or short or sanitize_name(fallback)
    if raw is None:
        return None
    scheme = mangling_scheme(raw)
    demangled = _demangled(full, short) or raw
    if scheme is None:
        return _Names(raw if use_raw else (full or raw))
    symtab = demangled if (scheme == "msvc" or not use_raw) and demangled != raw else raw
    scope, base = split_qualified_name(short or demangled)
    if demangled == raw:
        scope, base = (), raw  # Binary Ninja could not demangle it
    scope = tuple(sanitize_name(part) or "_" for part in scope)
    if len(scope) > MAX_SCOPE_DEPTH:
        return _Names(symtab, None, (), raw, True)  # too deep to describe: keep the names, drop the scope and debug name
    return _Names(symtab, base if base != symtab else None, scope, raw)


def _binding(symbol: Any) -> Binding:
    value = _safe(lambda: symbol.binding) if symbol is not None else None
    if value == SymbolBinding.LocalBinding:
        return Binding.LOCAL
    if value == SymbolBinding.WeakBinding:
        return Binding.WEAK
    return Binding.GLOBAL


# -- types --------------------------------------------------------------------------------------------


def _base_name(bn_type: Any) -> str | None:
    text = _safe(lambda: str(bn_type))
    if not isinstance(text, str):
        return None
    return sanitize_name(_CV_RE.sub("", text.strip()))


_STRUCT_ENCODINGS = {StructureVariant.StructStructureType: TypeEncoding.STRUCT,
                     StructureVariant.UnionStructureType: TypeEncoding.UNION,
                     StructureVariant.ClassStructureType: TypeEncoding.CLASS}
_NTR_ENCODINGS = {NamedTypeReferenceClass.StructNamedTypeClass: TypeEncoding.STRUCT,
                  NamedTypeReferenceClass.UnionNamedTypeClass: TypeEncoding.UNION,
                  NamedTypeReferenceClass.ClassNamedTypeClass: TypeEncoding.CLASS,
                  NamedTypeReferenceClass.EnumNamedTypeClass: TypeEncoding.ENUM}
_KEYWORDS = {TypeEncoding.STRUCT: "struct", TypeEncoding.UNION: "union", TypeEncoding.CLASS: "class",
             TypeEncoding.ENUM: "enum"}


class _TypeConverter:
    """Turns Binary Ninja types into the core's type graph (``registry``, keyed by type name).

    ``key()`` returns the registered name, ``None`` for ``void`` or the
    ``_FAIL`` marker for types that cannot be represented.
    """

    def __init__(self, bv: Any, registry: dict[str, TypeInfo], address_size: int = 8) -> None:
        self.bv = bv
        self.registry = registry
        self.address_size = address_size
        self.in_progress: set[str] = set()
        self.cycles: set[str] = set()
        # Unnamed aggregates by shape (with the name ``<prefix>0>``) and the names taken per prefix, built on
        # first use from the registry, so finding an identical one does not scan the whole registry.
        self._anonymous: dict[TypeInfo, str] | None = None
        self._anonymous_counts: dict[str, int] = {}
        # Results per Binary Ninja type object, so a type shared by many members or parameters (an unnamed
        # structure used twice in each of its parents, nested deeply) is converted once.  Only results that no
        # depth or step limit cut short are kept: those do not depend on where the type was reached.
        self._memo: dict[Any, str] = {}
        self._failed: set[Any] = set()
        # Results that a depth limit cut short, per (type, depth): a shared type reached again at the same depth is
        # not walked again (a deep unnamed type used twice per level is otherwise re-walked to the step limit).
        self._cut_memo: dict[tuple[Any, int], Any] = {}
        # Named aggregates deferred by reference() (key, Binary Ninja type, encoding), converted by convert().
        self._pending: deque[tuple[str, Any, TypeEncoding]] = deque()
        self._pending_keys: set[str] = set()
        # Every key ever deferred: each is queued at most once per converter, so the worklist always drains (a
        # ring of named types that cannot be registered, e.g. with the registry full, would otherwise re-queue
        # its members from each other forever).
        self._deferred: set[str] = set()
        self.cuts = 0
        self.step_cuts = 0
        self.steps = 0
        #: Types not registered because the registry held MAX_TYPES types.
        self.refused = 0

    def _note(self, name: str, info: TypeInfo) -> None:
        """Index a registered type for :meth:`anonymous` (only names containing ``<anonymous #``)."""
        position = name.find(_ANONYMOUS_MARKER)
        if position < 0 or self._anonymous is None:
            return
        prefix = name[:position + len(_ANONYMOUS_MARKER)]
        self._anonymous_counts[prefix] = self._anonymous_counts.get(prefix, 0) + 1
        if info.anonymous:
            self._anonymous.setdefault(replace(info, name=prefix + "0>"), name)

    def register(self, info: TypeInfo) -> Any:
        if info.name not in self.registry:
            if len(self.registry) >= MAX_TYPES:
                self.refused += 1
                return _FAIL
            self.registry[info.name] = info
            if self._anonymous is not None:
                self._note(info.name, info)
        return info.name

    def make(self, *args: Any, **kwargs: Any) -> Any:
        try:
            return self.register(TypeInfo(*args, **kwargs))
        except ExportError:
            return _FAIL

    def convert(self, bn_type: Any, depth: int = 0) -> Any:
        """Convert one top-level type (a symbol's or a parameter's), with a fresh step budget."""
        self.steps = 0
        result = self.key(bn_type, depth)
        while self._pending:  # named aggregates reached too deep to convert inline, each from depth 0
            key, resolved, encoding = self._pending.popleft()
            self._pending_keys.discard(key)
            if key in self.registry:
                continue
            self.steps = 0
            if self.structure(resolved, key, 0) is _FAIL and key not in self.registry:
                self.make(key, 0, encoding, declaration=True)
        return result

    def key(self, bn_type: Any, depth: int = 0) -> Any:
        if bn_type is None:
            return _FAIL
        if depth > _MAX_TYPE_DEPTH:
            self.cuts += 1
            return _FAIL
        known = _safe(lambda: self._memo.get(bn_type))
        if known is not None:
            return known
        if _safe(lambda: bn_type in self._failed, False):
            return _FAIL
        cut = _safe(lambda: self._cut_memo.get((bn_type, depth)))
        if cut is not None:
            self.cuts += 1  # what contains it was cut short as well
            return cut
        self.steps += 1
        if self.steps > _MAX_TYPE_STEPS:
            self.cuts += 1
            self.step_cuts += 1
            return _FAIL
        cuts, step_cuts = self.cuts, self.step_cuts
        result = self._convert(bn_type, depth)
        if self.cuts == cuts:  # nothing was cut short: the result holds wherever the type is reached
            if isinstance(result, str) and result in self.registry:
                _safe(lambda: self._memo.__setitem__(bn_type, result))
            elif result is _FAIL:
                _safe(lambda: self._failed.add(bn_type))
        elif self.step_cuts == step_cuts and (result is _FAIL or (isinstance(result, str) and result in self.registry)):
            _safe(lambda: self._cut_memo.__setitem__((bn_type, depth), result))  # only the depth limit cut it
        return result

    def _convert(self, bn_type: Any, depth: int) -> Any:
        type_class = _safe(lambda: bn_type.type_class)
        if type_class is None:
            return _FAIL
        if type_class == TypeClass.VoidTypeClass:
            base: Any = None
        else:
            base = self.unqualified(bn_type, type_class, depth)
            if base is _FAIL:
                return _FAIL
        if _flag(_safe(lambda: bn_type.const), False):
            base = self.make(derived_type_name(TypeEncoding.CONST, base), 0, TypeEncoding.CONST, base)
        if base is not _FAIL and _flag(_safe(lambda: bn_type.volatile), False):
            base = self.make(derived_type_name(TypeEncoding.VOLATILE, base), 0, TypeEncoding.VOLATILE, base)
        return base

    def unqualified(self, bn_type: Any, type_class: Any, depth: int) -> Any:
        width = _int(_safe(lambda: bn_type.width))
        if type_class in (TypeClass.IntegerTypeClass, TypeClass.BoolTypeClass, TypeClass.FloatTypeClass,
                          TypeClass.WideCharTypeClass):
            name = _base_name(bn_type)
            if name is None or width is None or not 1 <= width <= MAX_TYPE_SIZE:
                return _FAIL
            if type_class == TypeClass.IntegerTypeClass:
                signed = _flag(_safe(lambda: bn_type.signed), False)
                if width == 1 and "char" in name:
                    encoding = TypeEncoding.SIGNED_CHAR if signed else TypeEncoding.UNSIGNED_CHAR
                else:
                    encoding = TypeEncoding.SIGNED if signed else TypeEncoding.UNSIGNED
            else:
                encoding = {TypeClass.BoolTypeClass: TypeEncoding.BOOLEAN, TypeClass.FloatTypeClass: TypeEncoding.FLOAT,
                            TypeClass.WideCharTypeClass: TypeEncoding.UTF}[type_class]
            existing = self.registry.get(name)
            return name if existing is not None else self.make(name, width, encoding)
        if type_class == TypeClass.PointerTypeClass:
            target = self.key(_safe(lambda: bn_type.target), depth + 1)
            target = None if target is _FAIL else target
            if width is None or not 1 <= width <= 16:
                width = self.address_size
            name = derived_type_name(TypeEncoding.POINTER, target)
            if width != self.address_size:
                name = f"{name} __ptr{width * 8}"  # e.g. 'void* __ptr32' in a 64-bit view: not the same type
            return self.make(name, width, TypeEncoding.POINTER, target)
        if type_class == TypeClass.ArrayTypeClass:
            element = self.key(_safe(lambda: bn_type.element_type), depth + 1)
            count = _int(_safe(lambda: bn_type.count))
            if element is _FAIL or element is None or count is None or count < 0:
                return _FAIL
            size = width if width is not None and width >= 0 else 0
            return self.make(derived_type_name(TypeEncoding.ARRAY, element, count=count), size, TypeEncoding.ARRAY,
                             element, count=count)
        if type_class == TypeClass.FunctionTypeClass:
            return self.function(bn_type, depth)
        if type_class == TypeClass.StructureTypeClass:
            return self.structure(bn_type, None, depth)
        if type_class == TypeClass.EnumerationTypeClass:
            return self.enumeration(bn_type, None)
        if type_class == TypeClass.NamedTypeReferenceClass:
            return self.reference(bn_type, depth)
        return _FAIL

    def function(self, bn_type: Any, depth: int) -> Any:
        returns = self.key(_safe(lambda: bn_type.return_value), depth + 1)
        if returns is _FAIL:
            return _FAIL
        params = []
        for parameter in _safe(lambda: list(bn_type.parameters), None) or []:
            key = self.key(_safe(lambda parameter=parameter: parameter.type), depth + 1)
            if key is _FAIL or key is None:
                return _FAIL
            params.append(key)
        variadic = _flag(_safe(lambda: bn_type.has_variable_arguments), False)
        return self.make(derived_type_name(TypeEncoding.FUNCTION, returns, params=params, variadic=variadic), 0,
                         TypeEncoding.FUNCTION, returns, params=tuple(params), variadic=variadic)

    def anonymous(self, keyword: str, *args: Any, **kwargs: Any) -> Any:
        """Register an unnamed aggregate; identical ones share a key (``struct <anonymous #N>``)."""
        prefix = f"{keyword}{_ANONYMOUS_MARKER}"
        try:
            probe = TypeInfo(prefix + "0>", *args, anonymous=True, **kwargs)
        except ExportError:
            return _FAIL
        if self._anonymous is None:  # first use: index what the registry already holds, in its order
            self._anonymous = {}
            for name, info in self.registry.items():
                self._note(name, info)
        existing = self._anonymous.get(probe)
        if existing is not None:
            return existing
        return self.make(f"{prefix}{self._anonymous_counts.get(prefix, 0) + 1}>", *args, anonymous=True, **kwargs)

    def registered(self, bn_type: Any) -> str | None:
        reference = _safe(lambda: bn_type.registered_name)
        return sanitize_name(_safe(lambda: str(reference.name))) if reference is not None else None

    def structure(self, bn_type: Any, key: str | None, depth: int) -> Any:
        encoding = _STRUCT_ENCODINGS.get(_safe(lambda: bn_type.type), TypeEncoding.STRUCT)
        name = self.registered(bn_type)
        anonymous = key is None and name is None
        if key is None and name:
            key = f"{_KEYWORDS[encoding]} {name}"
        if key is not None and (key in self.registry or key in self.in_progress):
            return key
        width = _int(_safe(lambda: bn_type.width))
        if key is not None:
            self.in_progress.add(key)
        try:
            members = []
            for base in _safe(lambda: list(bn_type.base_structures), None) or []:
                member_type = self.key(_safe(lambda base=base: base.type), depth + 1)
                offset = _int(_safe(lambda base=base: base.offset))
                if isinstance(member_type, str) and offset is not None and offset >= 0:
                    members.append(Member(None, offset, member_type, inheritance=True))
            for item in _safe(lambda: list(bn_type.members), None) or []:
                member_type = self.key(_safe(lambda item=item: item.type), depth + 1)
                offset = _int(_safe(lambda item=item: item.offset))
                if not isinstance(member_type, str) or offset is None or offset < 0:
                    continue
                name_text = sanitize_name(_safe(lambda item=item: item.name))
                bit_width = _int(_safe(lambda item=item: item.bit_width)) or 0
                bit_position = _int(_safe(lambda item=item: item.bit_position)) or 0
                try:
                    if bit_width > 0:
                        members.append(Member(name_text, offset, member_type, offset * 8 + bit_position, bit_width))
                    else:
                        members.append(Member(name_text, offset, member_type))
                except ExportError:
                    continue
            size = width if width is not None and width >= 0 else 0
            if anonymous:
                return self.anonymous(_KEYWORDS[encoding], size, encoding, members=tuple(members))
            return self.make(key, size, encoding, members=tuple(members))
        finally:
            if key is not None:
                self.in_progress.discard(key)

    def enumeration(self, bn_type: Any, key: str | None) -> Any:
        name = self.registered(bn_type)
        anonymous = key is None and name is None
        if key is None and name:
            key = f"enum {name}"
        if key is not None and key in self.registry:
            return key
        width = _int(_safe(lambda: bn_type.width))
        if width is None or not 1 <= width <= 16:
            width = 4
        signed = _flag(_safe(lambda: bn_type.signed), False)
        underlying = self.make(f"{'' if signed else 'u'}int{width * 8}_t", width,
                               TypeEncoding.SIGNED if signed else TypeEncoding.UNSIGNED)
        enumerators = []
        next_value = 0
        for item in _safe(lambda: list(bn_type.members), None) or []:
            value = _int(_safe(lambda item=item: item.value))
            value = next_value if value is None else value
            next_value = value + 1
            label = sanitize_name(_safe(lambda item=item: item.name))
            if label is None:
                continue
            try:
                enumerators.append(Enumerator(label, value))
            except ExportError:
                continue
        target = None if underlying is _FAIL else underlying
        if anonymous:
            return self.anonymous("enum", width, TypeEncoding.ENUM, target, enumerators=tuple(enumerators))
        return self.make(key, width, TypeEncoding.ENUM, target, enumerators=tuple(enumerators))

    def reference(self, bn_type: Any, depth: int) -> Any:
        name = sanitize_name(_safe(lambda: str(bn_type.name)))
        if name is None:
            return _FAIL
        type_class = _safe(lambda: bn_type.named_type_class)
        encoding = _NTR_ENCODINGS.get(type_class)
        resolved = _safe(lambda: self.bv.get_type_by_name(bn_type.name))
        if resolved is None:
            resolved = _safe(lambda: bn_type.target(self.bv))
        if encoding is not None:
            key = f"{_KEYWORDS[encoding]} {name}"
            if key in self.registry or key in self.in_progress:
                return key
            resolved_class = _safe(lambda: resolved.type_class) if resolved is not None else None
            if encoding is TypeEncoding.ENUM and resolved_class == TypeClass.EnumerationTypeClass:
                return self.enumeration(resolved, key)
            if encoding is not TypeEncoding.ENUM and resolved_class == TypeClass.StructureTypeClass:
                if depth >= _DEFER_DEPTH:
                    if key in self._deferred:
                        # Still queued, or already converted from depth 0 and not registered (checked above): it
                        # cannot be registered, as inline conversion would have found.
                        return key if key in self._pending_keys else _FAIL
                    self._deferred.add(key)
                    self._pending.append((key, resolved, encoding))
                    self._pending_keys.add(key)
                    return key
                return self.structure(resolved, key, depth)
            size = _int(_safe(lambda: bn_type.width)) if encoding is TypeEncoding.ENUM else 0
            return self.make(key, size if size and 1 <= size <= 16 else (4 if encoding is TypeEncoding.ENUM else 0),
                             encoding, declaration=True)
        if name in self.in_progress:
            self.cycles.add(name)
            return name
        if name in self.registry:
            return name
        self.in_progress.add(name)
        try:
            target = self.key(resolved, depth + 1)
        finally:
            self.in_progress.discard(name)
        if target is _FAIL:
            return _FAIL
        if target == name:
            return _FAIL if name in self.cycles else name
        return self.make(name, 0, TypeEncoding.TYPEDEF, target)


def convert_type(bv: Any, bn_type: Any, registry: dict[str, TypeInfo], depth: int = 0) -> str | None:
    """Register a Binary Ninja type (and every type it refers to) in ``registry``; return its name.

    Supported: integers (``char`` variants become character types), booleans,
    floats, wide characters (UTF), pointers, ``const``/``volatile``,
    structures/unions/classes (members, bit-fields, base classes), enumerations
    (enumerators, underlying integer type), arrays, function types and named
    references (typedefs; references to undefined structures become
    declarations).  Returns ``None`` for ``void`` and for types that cannot be
    represented.  Recursive types are fine (``struct node { struct node *next; }``).
    """
    arch_size = _int(_safe(lambda: bv.arch.address_size)) or 8
    result = _TypeConverter(bv, registry, arch_size).convert(bn_type, depth)
    return result if isinstance(result, str) else None


# -- sections -----------------------------------------------------------------------------------------


def _segments(bv: Any) -> list[tuple[int, int, bool, bool]]:
    result = []
    for segment in _safe(lambda: list(bv.segments), []) or []:
        start = _int(_safe(lambda segment=segment: segment.start))
        end = _int(_safe(lambda segment=segment: segment.end))
        if start is None or end is None or not 0 <= start < end <= U64_MAX + 1:
            continue
        result.append((start, end, _flag(_safe(lambda segment=segment: segment.executable), False),
                       _flag(_safe(lambda segment=segment: segment.writable), False)))
    result.sort()
    return result


class _Ranges:
    """Membership in a union of half-open ``(start, end)`` ranges in O(log n) per lookup."""

    __slots__ = ("_starts", "_ends")

    def __init__(self, ranges: Iterable[tuple[int, ...]]) -> None:
        merged: list[list[int]] = []
        for start, end in sorted((item[0], item[1]) for item in ranges if item[0] < item[1]):
            if merged and start <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], end)
            else:
                merged.append([start, end])
        self._starts = [start for start, _ in merged]
        self._ends = [end for _, end in merged]

    def __contains__(self, address: int) -> bool:
        index = bisect.bisect_right(self._starts, address) - 1
        return index >= 0 and address < self._ends[index]


def _segment_finder(
        segments: Sequence[tuple[int, int, bool, bool]]) -> Callable[[int], tuple[int, int, bool, bool] | None]:
    """``address -> the first of the sorted segments containing it`` (binary search when they do not overlap)."""
    disjoint = all(previous[1] <= current[0] for previous, current in zip(segments, segments[1:]))
    if not disjoint:
        return lambda address: next((item for item in segments if item[0] <= address < item[1]), None)
    starts = [item[0] for item in segments]

    def find(address: int) -> tuple[int, int, bool, bool] | None:
        index = bisect.bisect_right(starts, address) - 1
        return segments[index] if index >= 0 and address < segments[index][1] else None

    return find


def _origin(bv: Any, segments: Sequence[tuple[int, int, bool, bool]]) -> int:
    base = image_base(bv)
    return min([base] + [start for start, _, _, _ in segments])


def _is_tls_template(name: str) -> bool:
    """An ELF ``SHT_NOBITS`` thread-local section (``.tbss``), which overlaps the sections it shares addresses with."""
    return name == ".tbss" or name.startswith(".tbss.")


def view_sections(bv: Any, origin: int | None = None) -> tuple[Section, ...]:
    """The view's sections as :class:`Section` objects (offsets from ``origin``), or its segments.

    Section kinds follow the section semantics (read-only code, read-only
    data, read/write data; default semantics use the flags of the segment the
    section starts in).  External (synthetic import) sections and sections
    outside every segment are left out.  Thread-local ``.tbss`` sections and
    sections that extend past the segment they start in are *overlay*
    sections, which give way to the others when the layout is planned.  A
    view without usable sections, such as a raw firmware image, is described
    by its segments instead.
    """
    segments = _segments(bv)
    origin = _origin(bv, segments) if origin is None else origin

    segment_at = _segment_finder(segments)

    sections = []
    mapping = _safe(lambda: bv.sections, {}) or {}
    for name, section in sorted(_safe(lambda: list(mapping.items()), []) or [], key=lambda item: str(item[0])):
        start = _int(_safe(lambda section=section: section.start))
        length = _int(_safe(lambda section=section: section.length))
        if length is None:
            end = _int(_safe(lambda section=section: section.end))
            length = None if end is None or start is None else end - start
        semantics = _safe(lambda section=section: section.semantics)
        if start is None or length is None or length <= 0 or start < origin or start + length > U64_MAX + 1:
            continue
        if semantics == SectionSemantics.ExternalSectionSemantics:
            continue
        segment = segment_at(start)
        if segments and segment is None:
            continue
        if semantics == SectionSemantics.ReadOnlyCodeSectionSemantics:
            kind = SectionKind.CODE
        elif semantics == SectionSemantics.ReadOnlyDataSectionSemantics:
            kind = SectionKind.RODATA
        elif semantics == SectionSemantics.ReadWriteDataSectionSemantics:
            kind = SectionKind.DATA
        elif segment is not None and segment[2]:
            kind = SectionKind.CODE
        elif segment is not None and segment[3]:
            kind = SectionKind.DATA
        else:
            kind = SectionKind.RODATA
        label = str(_safe(lambda section=section: section.name) or name)
        # A thread-local .tbss takes no address space (it overlaps the sections after it), so it gives way to them.
        overlay = _is_tls_template(label) or (segment is not None and start + length > segment[1])
        sections.append(Section(sanitize_section_name(label), start - origin, start - origin + length, kind,
                                overlay=overlay))
    if sections:
        return tuple(sorted(sections, key=lambda item: item.start))
    counters: dict[str, int] = {}
    result = []
    for start, end, executable, writable in segments:
        if start < origin:
            continue
        kind = SectionKind.CODE if executable else (SectionKind.DATA if writable else SectionKind.RODATA)
        base = {SectionKind.CODE: ".text", SectionKind.DATA: ".data", SectionKind.RODATA: ".rodata"}[kind]
        number = counters.get(base, 0)
        counters[base] = number + 1
        result.append(Section(base if not number else f"{base}.{number}", start - origin, end - origin, kind))
    return tuple(result)


# -- collection ---------------------------------------------------------------------------------------


class _Collector:
    """State of one :func:`collect` run."""

    def __init__(self, bv: Any, options: ExportOptions, spec: ArchSpec, origin: int,
                 segments: Sequence[tuple[int, int, bool, bool]], progress: Progress | None) -> None:
        self.bv = bv
        self.options = options
        self.spec = spec
        self.origin = origin
        self.segments = segments
        self.progress = progress
        self.registry: dict[str, TypeInfo] = {}
        self.types = _TypeConverter(bv, self.registry, spec.address_size) if options.include_dwarf else None
        self.symbols: list[Symbol] = []
        self.skipped = 0
        self.details: list[str] = []
        self.excluded: dict[str, int] = {}
        #: Details a format or work limit left out, per kind (keys of _INCOMPLETE_TEXT).
        self.incomplete: dict[str, int] = {}
        self.function_starts: set[int] = set()
        #: How far the link-time addresses lie above the view's (sizes must fit the target address space in both).
        self.link_shift = 0
        self.externals = self._external_ranges()
        self._external_set = _Ranges(self.externals)
        self._segment_set = _Ranges(segments)

    def _external_ranges(self) -> list[tuple[int, int]]:
        ranges = []
        mapping = _safe(lambda: self.bv.sections, {}) or {}
        for section in _safe(lambda: list(mapping.values()), []) or []:
            if _safe(lambda section=section: section.semantics) == SectionSemantics.ExternalSectionSemantics:
                start = _int(_safe(lambda section=section: section.start))
                length = _int(_safe(lambda section=section: section.length))
                if start is not None and length:
                    ranges.append((start, start + length))
        return ranges

    def tick(self, index: int, total: int, what: str) -> None:
        if self.progress is not None and index % _PROGRESS_EVERY == 0:
            self.progress(f"collecting {what} ({index}/{total})")

    def skip(self, name: str | None, address: int | None, reason: str) -> None:
        self.skipped += 1
        if len(self.details) < _MAX_DETAILS:
            where = f" at {address:#x}" if isinstance(address, int) and address >= 0 else ""
            self.details.append(f"{name or '<unnamed>'}{where}: {reason}")

    def exclude(self, reason: str) -> None:
        self.excluded[reason] = self.excluded.get(reason, 0) + 1

    def note(self, reason: str) -> None:
        """Count a detail that a format or work limit left out (reported, never silent)."""
        self.incomplete[reason] = self.incomplete.get(reason, 0) + 1

    def converting(self, convert: Callable[[], Any]) -> Any:
        """Run the conversion of one symbol's or parameter's type; note whether a limit cut it (once per call)."""
        if self.types is None:
            return convert()
        cuts, refused = self.types.cuts, self.types.refused
        result = convert()
        if self.types.cuts != cuts:
            self.note("type_cut")
        if self.types.refused != refused:
            self.note("type_table_full")
        return result

    def in_module(self, address: int) -> bool:
        return address not in self._external_set and address in self._segment_set

    def type_key(self, bn_type: Any, counted: bool = True) -> str | None:
        """The registered name of ``bn_type`` (``counted``: note a cut, unless the caller notes it itself)."""
        if self.types is None or bn_type is None:
            return None
        types = self.types
        key = self.converting(lambda: types.convert(bn_type)) if counted else types.convert(bn_type)
        return key if isinstance(key, str) else None

    def blob_type(self, size: int) -> str | None:
        """``unsigned char[size]`` for data whose own type cannot be represented."""
        if self.types is None or size <= 0:
            return None
        byte = self.types.make("unsigned char", 1, TypeEncoding.UNSIGNED_CHAR)
        if byte is _FAIL:
            return None
        key = self.types.make(derived_type_name(TypeEncoding.ARRAY, byte, count=size), size, TypeEncoding.ARRAY,
                              byte, count=size)
        return key if isinstance(key, str) else None

    def add(self, name: str, address: int, **fields: Any) -> Symbol | None:
        try:
            symbol = Symbol(name, address - self.origin, **fields)
        except ExportError as exc:
            self.skip(name, address, f"cannot be represented ({exc})")
            return None
        self.symbols.append(symbol)
        return symbol


def _note_scope(ctx: _Collector, names: _Names) -> None:
    """Count an exported name whose scope was too deep for DWARF (only DWARF records scopes)."""
    if names.scope_cut and ctx.options.include_dwarf:
        ctx.note("scope")


def _thumb(spec: ArchSpec, arch: Any) -> bool:
    name = str(_safe(lambda: arch.name, "") or "")
    return spec.thumb_bit and name.lower().startswith("thumb")


def _prototype(ctx: _Collector, func: Any) -> dict[str, Any]:
    fields: dict[str, Any] = {"type_name": ctx.type_key(_safe(lambda: func.return_type))}
    function_type = _safe(lambda: func.type)
    parameters = _safe(lambda: list(function_type.parameters), None) if function_type is not None else None
    if parameters is not None and len(parameters) <= MAX_PARAMETERS:  # more cannot be described: no prototype
        params = []
        for parameter in parameters:
            name = sanitize_name(_safe(lambda parameter=parameter: parameter.name))
            params.append(Parameter(name, ctx.type_key(_safe(lambda parameter=parameter: parameter.type))))
        fields["params"] = tuple(params)
        fields["variadic"] = _flag(_safe(lambda: function_type.has_variable_arguments), False)
    elif parameters is not None:
        ctx.note("params")
    can_return = _safe(lambda: func.can_return)
    fields["noreturn"] = not _flag(can_return, True)
    return fields


def _mode_labels(ctx: _Collector, func: Any, start: int, thumb: bool) -> None:
    """``$a``/``$t`` labels where an ARM function's basic blocks switch instruction set."""
    blocks = []
    for block in _safe(lambda: list(func.basic_blocks), []) or []:
        block_start = _int(_safe(lambda block=block: block.start))
        if block_start is not None:
            blocks.append((block_start, _thumb(ctx.spec, _safe(lambda block=block: block.arch))))
    previous = thumb
    for block_start, block_thumb in sorted(blocks):
        if block_start == start:
            previous = block_thumb
            continue
        if block_thumb != previous and block_start >= ctx.origin:
            ctx.add("$t" if block_thumb else "$a", block_start, kind=SymbolKind.LABEL, binding=Binding.LOCAL)
        previous = block_thumb


def _collect_functions(ctx: _Collector) -> None:
    bv, options, spec = ctx.bv, ctx.options, ctx.spec
    functions = _safe(lambda: list(bv.functions), []) or []
    for index, func in enumerate(functions):
        ctx.tick(index, len(functions), "functions")
        start = _int(_safe(lambda func=func: func.start))
        bn_symbol = _safe(lambda func=func: func.symbol)
        names = _pick_names(bn_symbol, _safe(lambda func=func: func.name), options.use_raw_names)
        label = names.symtab if names is not None else None
        if start is not None:
            ctx.function_starts.add(start)
        if start is None or names is None:
            ctx.skip(label, start, "no usable name or address")
            continue
        symbol_type = _safe(lambda: bn_symbol.type) if bn_symbol is not None else None
        if symbol_type in _EXTERNAL_SYMBOL_TYPES:
            ctx.exclude("external")
            continue
        stub = symbol_type in _IMPORT_SYMBOL_TYPES
        if stub and (not options.include_import_stubs or not ctx.in_module(start)):
            ctx.exclude("import")
            continue
        defined = _safe(lambda start=start: bv.get_symbol_at(start))
        if defined is not None and _safe(lambda: defined.type) not in _FUNCTION_SYMBOL_TYPES | _IMPORT_SYMBOL_TYPES:
            defined = None
        if not stub and not options.include_auto_names and is_generated_symbol(defined):
            ctx.exclude("generated")
            continue
        if start < ctx.origin:
            ctx.skip(label, start, "below the lowest mapped address")
            continue
        if spec.thumb_bit and start & 1:  # bit 0 is reserved for the Thumb marker on ARM
            ctx.skip(label, start, "odd address for an ARM function")
            continue
        thumb = _thumb(spec, _safe(lambda func=func: func.arch))
        merged = _merged_ranges(func)
        if merged is None:
            ctx.skip(label, start, "its address range extends past the end of the 64-bit address space")
            continue
        size = next((high - start for low, high in merged if low <= start < high), 0)
        ranges = tuple((low - ctx.origin, high - ctx.origin) for low, high in merged if low >= ctx.origin)
        if len(ranges) < 2 or len(ranges) != len(merged) or not any(low <= start - ctx.origin < high
                                                                    for low, high in ranges):
            ranges = ()
        if len(ranges) > MAX_RANGES:
            ranges = ()  # too many chunks to describe: the function keeps the size of its entry chunk
            ctx.note("ranges")
        binding = _binding(bn_symbol)
        if stub:
            name = label if label.endswith("@plt") else label + "@plt"
            ctx.add(name, start, size=size, thumb=thumb, binding=binding, symtab_only=True)
            continue
        fields = _prototype(ctx, func) if options.include_dwarf else {}
        primary = ctx.add(names.symtab, start, size=size, thumb=thumb, binding=binding, ranges=ranges,
                          scope=names.scope, debug_name=names.debug_name, linkage_name=names.linkage_name, **fields)
        if primary is None:
            continue
        _note_scope(ctx, names)
        for alias in _safe(lambda start=start: list(bv.get_symbols(start, 1)), []) or []:
            if _safe(lambda alias=alias: alias.address) != start:
                continue
            if _safe(lambda alias=alias: alias.type) not in _FUNCTION_SYMBOL_TYPES:
                continue
            alias_names = _pick_names(alias, None, options.use_raw_names)
            if alias_names is None or alias_names.symtab == primary.name:
                continue
            if not options.include_auto_names and is_generated_symbol(alias):
                continue
            ctx.add(alias_names.symtab, start, size=size, thumb=thumb, binding=_binding(alias), symtab_only=True)
        if spec.machine == EM_ARM:
            _mode_labels(ctx, func, start, thumb)


def _collect_symbols_without_functions(ctx: _Collector) -> None:
    """Function symbols Binary Ninja did not analyse into functions (exported with size 0)."""
    bv, options, spec = ctx.bv, ctx.options, ctx.spec
    for symbol_type in (SymbolType.FunctionSymbol, SymbolType.LibraryFunctionSymbol):
        found = _safe(lambda symbol_type=symbol_type: list(bv.get_symbols_of_type(symbol_type)), []) or []
        for index, bn_symbol in enumerate(found):
            ctx.tick(index, len(found), "function symbols")
            address = _int(_safe(lambda bn_symbol=bn_symbol: bn_symbol.address))
            if address is None or address in ctx.function_starts:
                continue  # unlocatable, or the symbol of an analysed function (handled above)
            names = _pick_names(bn_symbol, None, options.use_raw_names)
            if names is None:
                ctx.skip(None, address, "no usable name or address")
                continue
            thumb = False
            if spec.thumb_bit and address & 1:
                address, thumb = address - 1, True
            if address in ctx.function_starts:
                continue
            if not options.include_auto_names and is_generated_symbol(bn_symbol):
                ctx.exclude("generated")
                continue
            if address < ctx.origin:
                ctx.skip(names.symtab, address, "below the lowest mapped address")
                continue
            if ctx.add(names.symtab, address, thumb=thumb, binding=_binding(bn_symbol), scope=names.scope,
                       debug_name=names.debug_name, linkage_name=names.linkage_name) is not None:
                _note_scope(ctx, names)


def _collect_data(ctx: _Collector) -> None:
    bv, options = ctx.bv, ctx.options
    candidates = [(SymbolType.DataSymbol, s) for s in _safe(lambda: list(bv.get_symbols_of_type(SymbolType.DataSymbol)),
                                                             []) or []]
    for symbol_type in (SymbolType.ImportAddressSymbol, SymbolType.ImportedDataSymbol):
        found = _safe(lambda symbol_type=symbol_type: list(bv.get_symbols_of_type(symbol_type)), []) or []
        candidates += [(symbol_type, s) for s in found]
    for index, (symbol_type, bn_symbol) in enumerate(candidates):
        ctx.tick(index, len(candidates), "data symbols")
        names = _pick_names(bn_symbol, None, options.use_raw_names)
        address = _int(_safe(lambda bn_symbol=bn_symbol: bn_symbol.address))
        if names is None or address is None:
            ctx.skip(names.symtab if names else None, address, "no usable name or address")
            continue
        name = names.symtab
        if symbol_type != SymbolType.DataSymbol:
            if not options.include_import_stubs or not ctx.in_module(address):
                ctx.exclude("import")
                continue
            if symbol_type == SymbolType.ImportAddressSymbol and not name.startswith("__imp_"):
                name = "__imp_" + name
        elif not options.include_auto_names and is_generated_symbol(bn_symbol):
            ctx.exclude("generated")
            continue
        if address < ctx.origin:
            ctx.skip(name, address, "below the lowest mapped address")
            continue
        variable = _safe(lambda address=address: bv.get_data_var_at(address))
        bn_type = _safe(lambda: variable.type) if variable is not None else None
        size, type_name = ctx.converting(lambda address=address, bn_type=bn_type: _data_type(ctx, address, bn_type))
        if ctx.add(name, address, size=size, kind=SymbolKind.OBJECT, type_name=type_name,
                   binding=_binding(bn_symbol), scope=names.scope, debug_name=names.debug_name,
                   linkage_name=names.linkage_name) is not None:
            _note_scope(ctx, names)


def _data_type(ctx: _Collector, address: int, bn_type: Any) -> tuple[int, str | None]:
    """Size and type name of the data at ``address`` (its type, or a byte array when that cannot be described)."""
    size = _int(_safe(lambda: bn_type.width)) if bn_type is not None else None
    size = size if size is not None and 0 < size <= U64_MAX else 0
    type_name = ctx.type_key(bn_type, counted=False)  # counted once with the byte-array fallback by the caller
    if not size and type_name is not None:
        size = _type_size(ctx.registry, type_name)
    if ctx.spec.max_address < U64_MAX:
        # A variable that runs past the end of a narrower address space (a 4 GiB array in a 32-bit view) is cut
        # at its end, so that one symbol cannot make the whole ELF export fail.
        clipped = max(0, min(size, ctx.spec.max_address + 1 - (address + ctx.link_shift), ctx.spec.max_address))
        if clipped < size:
            ctx.note("data_size")
        size = clipped
    if type_name is None:
        type_name = ctx.blob_type(size)
    return size, type_name


def _type_size(registry: dict[str, TypeInfo], name: str) -> int:
    """Size of a registered type, looking through typedefs and qualifiers."""
    for _ in range(_MAX_TYPE_DEPTH):
        info = registry.get(name)
        if info is None:
            return 0
        if info.encoding not in (TypeEncoding.TYPEDEF, TypeEncoding.CONST, TypeEncoding.VOLATILE):
            return info.size
        if info.target is None:
            return 0
        name = info.target
    return 0


def _collect_labels(ctx: _Collector) -> None:
    labels = _safe(lambda: list(ctx.bv.get_symbols_of_type(SymbolType.LocalLabelSymbol)), []) or []
    for index, bn_symbol in enumerate(labels):
        ctx.tick(index, len(labels), "labels")
        names = _pick_names(bn_symbol, None, True)
        address = _int(_safe(lambda bn_symbol=bn_symbol: bn_symbol.address))
        if names is None or address is None or address < ctx.origin:
            ctx.skip(names.symtab if names else None, address, "unusable local label")
            continue
        ctx.add(names.symtab, address, kind=SymbolKind.LABEL, binding=Binding.LOCAL)


def collect(bv: Any, options: ExportOptions | None = None, *, progress: Progress | None = None) -> Collection:
    """Collect function, data and label symbols, their types and the section layout from ``bv``.

    External symbols are never exported; import stubs and slots inside the
    module only with ``include_import_stubs``; generated names only with
    ``include_auto_names``.  Entries that cannot be represented (no usable
    name, below the lowest mapped address, invalid size) are counted in
    ``skipped`` with the first few described in ``skipped_details``.
    ``progress`` is called with a status text now and then; it may raise
    :class:`ExportCancelled` to stop.
    """
    options = options or ExportOptions()
    identity = view_identity(bv)
    spec = arch_spec_for_view(bv, identity)
    base = image_base(bv)
    segments = _segments(bv)
    origin = _origin(bv, segments)
    sections = view_sections(bv, origin)
    original = _int(_safe(lambda: bv.original_image_base))
    file_origin = origin
    extent = max((section.end for section in sections), default=0)
    if original is not None and base - origin <= original and original - (base - origin) + extent <= \
            spec.max_address + 1:
        file_origin = original - (base - origin)  # the link-time address of the origin
    ctx = _Collector(bv, options, spec, origin, segments, progress)
    ctx.link_shift = max(0, file_origin - origin)
    if options.include_functions:
        _collect_functions(ctx)
        _collect_symbols_without_functions(ctx)
    if options.include_data:
        _collect_data(ctx)
    if options.include_local_labels:
        _collect_labels(ctx)
    if progress is not None:
        progress("laying out sections")
    symbols = normalize_symbols(ctx.symbols)
    layout = plan_sections(symbols, sections)
    symbols = normalize_symbols(list(symbols) + chunk_symbols(symbols))
    symbols = normalize_symbols(list(symbols) + mapping_symbols(symbols, layout, spec))
    layout = plan_sections(symbols, layout)
    used = _used_types(symbols, ctx.registry) if options.include_dwarf else ()
    entry = _int(_safe(lambda: bv.entry_point))
    path, label = _file_source(bv)
    directory = path[: len(path) - len(re.split(r"[\\/]", path)[-1])].rstrip("\\/")
    return Collection(
        symbols, normalize_types(used), spec, base, ctx.skipped, layout, origin, file_origin,
        entry - origin if entry is not None and entry >= origin else None, identity, tuple(ctx.details),
        tuple(sorted(ctx.excluded.items())), sanitize_name(label) or DEFAULT_CU_NAME,
        sanitize_name(directory) if directory and (directory.startswith("/") or ":" in directory) else None,
        tuple(sorted(ctx.incomplete.items())))


def _used_types(symbols: Iterable[Symbol], registry: dict[str, TypeInfo]) -> list[TypeInfo]:
    """The registered types reachable from the symbols."""
    pending = []
    for symbol in symbols:
        if symbol.type_name is not None:
            pending.append(symbol.type_name)
        pending += [parameter.type_name for parameter in symbol.params or () if parameter.type_name is not None]
    seen: dict[str, TypeInfo] = {}
    while pending:
        name = pending.pop()
        info = registry.get(name)
        if info is None or name in seen:
            continue
        seen[name] = info
        pending.extend(info.references())
    return list(seen.values())


# -- file naming and writing ------------------------------------------------------------------------


def _file_source(bv: Any) -> tuple[str, str]:
    """``(path, file name)`` of the analysed file (the original name, else the database's, without ``.bndb``)."""
    file = _safe(lambda: bv.file)
    for attribute in ("original_filename", "filename"):
        value = _safe(lambda attribute=attribute: getattr(file, attribute)) if file is not None else None
        if isinstance(value, str) and value.strip():
            name = re.split(r"[\\/]", value.strip())[-1]
            if name.lower().endswith(".bndb"):
                name = name[:-5]
            if name:
                return value.strip(), name
    return "", ""


def _file_label(bv: Any) -> str:
    return _file_source(bv)[1]


def bundle_stem(bv: Any) -> str:
    """File-name stem for exports: the binary's file name made filesystem-safe.

    A stem whose first component is a Windows device name (``nul.dll``,
    ``CON``, ``com1.sys``) gets a ``_`` prefix, since Windows would otherwise
    open the device instead of the file.
    """
    stem = _UNSAFE_FILE_CHARS.sub("_", _file_label(bv)).strip("._")[:128]
    if stem.split(".", 1)[0].upper() in _WINDOWS_DEVICES:
        stem = "_" + stem
    return stem or "symbols"


def module_name(bv: Any) -> str:
    """Module name for the linker map header (file name without its extension)."""
    stem = bundle_stem(bv)
    head, dot, _ = stem.rpartition(".")
    return head if dot and head else stem


def bundle_paths(bv: Any, directory: str) -> tuple[str, str, str, str]:
    """Absolute paths of the ELF, map, GDB and LLDB files the bundle writes into ``directory``."""
    stem = bundle_stem(bv)
    return tuple(os.path.abspath(os.path.join(directory, stem + suffix))  # type: ignore[return-value]
                 for suffix in (".sym.elf", ".map", ".gdb", ".lldb"))


def _create_own_file(target: str, suffix: str) -> tuple[str, int]:
    """Create a new, randomly named ``.<name>.<random>.<suffix>`` file next to ``target``.

    Returns its path and an open descriptor.  The file is created exclusively
    (``O_EXCL``, and ``O_NOFOLLOW`` where the platform has it), so a file or
    symbolic link planted under a predictable name cannot redirect the write.
    Mode 0o666 lets the umask decide the permissions, as ``open()`` does.
    """
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    directory, base = os.path.dirname(target), os.path.basename(target)
    for _ in range(100):
        path = os.path.join(directory, f".{base}.{secrets.token_hex(8)}.{suffix}")
        try:
            return path, os.open(path, flags, 0o666)
        except FileExistsError:
            continue
    raise FileExistsError(f"cannot create a temporary file next to {target}")


def _discard_own_file(path: str) -> None:
    """Delete a file that the current :func:`write_files_atomic` call created itself.

    That is one of its staging temporaries, a backup it made (or reserved),
    or a target it placed and is rolling back.  It is the plugin's only file
    deletion; nothing else is ever removed.  ``tests/test_structure.py``
    (``DELETE_ALLOWED``) allows ``os.remove`` in this function alone.
    """
    try:
        os.remove(path)
    except OSError:
        pass


def _copy_mode(target: str, temporary: str) -> None:
    """Give the staged file the permission bits of the regular file it replaces (best effort)."""
    try:
        info = os.lstat(target)
        if stat.S_ISREG(info.st_mode):
            os.chmod(temporary, stat.S_IMODE(info.st_mode))
    except OSError:
        pass  # no file to replace, or a file system without permission bits


def write_file_atomic(path: str, data: bytes) -> None:
    """Write ``data`` to ``path`` through a temporary file in the same directory."""
    write_files_atomic([(path, data)])


def write_files_atomic(items: Sequence[tuple[str, bytes]]) -> None:
    """Write several files so that either all of them are replaced or none is.

    Every file is first written to a new, randomly named temporary file next
    to it; only when all writes succeeded are they renamed into place.  If a
    rename fails, the files already replaced are restored from backups.  A
    read-only existing file is refused (:class:`PermissionError`), as a plain
    ``open(path, "wb")`` would; a replaced file keeps its permission bits.
    """
    targets = [os.path.abspath(path) for path, _ in items]
    for target in targets:
        if os.path.isdir(target):
            raise IsADirectoryError(f"{target} is a directory")
        if os.path.exists(target) and not os.access(target, os.W_OK):
            raise PermissionError(errno.EACCES, "the existing file is read-only", target)
    staged: list[tuple[str, str]] = []
    try:
        for path, data in items:
            target = os.path.abspath(path)
            temporary, descriptor = _create_own_file(target, "tmp")
            staged.append((temporary, target))
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(data)
            _copy_mode(target, temporary)
    except BaseException:
        for temporary, _ in staged:
            _discard_own_file(temporary)
        raise
    backups: list[tuple[str, str]] = []
    placed: list[str] = []
    try:
        for temporary, target in staged:
            if os.path.lexists(target):
                backup, descriptor = _create_own_file(target, "bak")  # reserve an unpredictable name
                os.close(descriptor)
                try:
                    os.replace(target, backup)
                except BaseException:
                    _discard_own_file(backup)  # the empty reservation
                    raise
                backups.append((backup, target))
            os.replace(temporary, target)
            placed.append(target)
    except BaseException:
        for target in placed:
            _discard_own_file(target)
        for backup, target in backups:
            try:
                os.replace(backup, target)
            except OSError:
                pass
        for temporary, _ in staged:
            _discard_own_file(temporary)
        raise
    for backup, _ in backups:
        _discard_own_file(backup)


# -- exports --------------------------------------------------------------------------------------


_EXCLUSION_TEXT = {
    "generated": ("{count} names were generated by Binary Ninja (such as sub_401000); enable "
                  "'Export Generated Names' (symbol_exporter.includeAutoNames) to include them."),
    "import": ("{count} import stubs or slots were left out; they are exported only when they lie inside the "
               "module and 'Export Import Stubs and Slots' (symbol_exporter.includeImportStubs) is on."),
    "external": "{count} external symbols name code in other modules and are never exported.",
}


def _explain_empty(collection: Collection, options: ExportOptions) -> str:
    lines = ["Nothing was exported: no function or data symbol qualified, so no files were written."]
    for reason, count in collection.excluded:
        lines.append("- " + _EXCLUSION_TEXT[reason].format(count=count))
    if not options.include_data:
        lines.append("- Data symbols are turned off ('Export Data Symbols', symbol_exporter.includeDataSymbols).")
    if collection.skipped:
        lines.append(f"- {_entries(collection.skipped)} could not be represented: "
                     + "; ".join(collection.skipped_details[:5]))
    if len(lines) == 1:
        lines.append("- The view has no named functions or data symbols.")
    return "\n".join(lines)


def _collect_for_export(bv: Any, options: ExportOptions, progress: Progress | None, allow_empty: bool) -> Collection:
    collection = collect(bv, options, progress=progress)
    if collection.is_empty and not allow_empty:
        raise NothingToExport(_explain_empty(collection, options))
    return collection


def _symbol_file_bytes(collection: Collection, origin: int, options: ExportOptions) -> bytes:
    build_id = collection.identity.uuid if collection.identity is not None else None
    if options.include_dwarf:
        return write_dwarf(collection.symbols, collection.types, collection.arch, origin,
                           cu_name=collection.cu_name, comp_dir=collection.comp_dir, sections=collection.sections,
                           build_id=build_id)
    return write_elf_symtab(collection.symbols, collection.arch, origin, sections=collection.sections,
                            build_id=build_id)


def _uuid_for_lldb(collection: Collection) -> str | None:
    """The module UUID LLDB derives from the module and from the symbol file's build-id note (ELF and PE)."""
    identity = collection.identity
    if identity is None or identity.uuid is None or identity.format not in ("elf", "pe"):
        return None
    return identity.uuid_text


def _lldb_attaches(collection: Collection) -> bool:
    """Whether ``target symbols add`` gives LLDB the whole symbol file.

    That holds for ELF modules only: LLDB matches the file to a PE module by
    its CodeView UUID too, but then uses only its DWARF (symbols that exist
    only in the ELF symbol table stay invisible, and a file without DWARF
    does not match), so PE modules load the file as a separate module.
    """
    identity = collection.identity
    return _uuid_for_lldb(collection) is not None and identity is not None and identity.format == "elf"


def _report(paths: Sequence[str], collection: Collection, options: ExportOptions, *, types_supported: bool,
            instructions: Sequence[str] = ()) -> ExportReport:
    # The cuts concern sizes, ranges, types, prototypes and scopes, none of which a linker map records.
    return ExportReport(tuple(paths), collection.function_count, collection.object_count,
                        len(collection.types) if options.include_dwarf and types_supported else 0, collection.skipped,
                        types_supported and options.include_dwarf, collection.skipped_details, tuple(instructions),
                        collection.incomplete if types_supported else ())


def _relative(offset: int) -> str:
    return f"BASE+{offset:#x}" if offset >= 0 else f"BASE-{-offset:#x}"


def _quoted(path: str, dialect: str, positional: bool = True) -> str:
    try:
        return quote_argument(path, dialect, positional=positional)
    except ExportError:
        return "FILE"  # a path the debugger cannot take as typed (control characters, LLDB backticks)


def _load_instructions(collection: Collection, path: str) -> list[str]:
    base = collection.file_image_base
    gdb_path = _quoted(path, "gdb")
    sections = list(collection.sections)
    text = next((section for section in sections if section.name == ".text"), None)
    first = text if text is not None else (sections[0] if sections else None)
    lines = [
        f"The symbols are at the module's link-time addresses (image base `{base:#x}`).",
        "",
        "**GDB** (8.3 and later), with the module loaded at `BASE`:",
        "",
        f"    add-symbol-file {gdb_path} -o BASE-{base:#x}",
    ]
    if first is not None:
        others = " ".join(f"-s {section.name} {_relative(section.start - collection.image_offset)}"
                          for section in sections if section is not text)
        lines += ["", "Older GDB versions need every section address:", "",
                  f"    add-symbol-file {gdb_path} {_relative(first.start - collection.image_offset)} {others}".rstrip()]
    lines += ["", "**LLDB**:", ""]
    lldb_path = _quoted(path, "lldb")
    if _lldb_attaches(collection):
        lines.append(f"    target symbols add {lldb_path}")
    else:
        name = _quoted(re.split(r"[\\/]", path)[-1], "lldb", positional=False)
        lines += [f"    target modules add {lldb_path}",
                  f"    target modules load --file {name} --slide BASE-{base:#x}"]
        if _uuid_for_lldb(collection) is not None:
            lines += ["", "LLDB would match the file to this PE module by its UUID with `target symbols add`, but "
                          "it then uses only the DWARF part (no ELF symbol table, and no match at all without "
                          "DWARF), so load it as a separate module as shown."]
    lines += ["", "*Export GDB/LLDB Bundle...* writes ready-made scripts with these addresses filled in."]
    return lines


def export_symbol_file(bv: Any, path: str, options: ExportOptions | None = None, *, base: int | None = None,
                       progress: Progress | None = None, allow_empty: bool = False) -> ExportReport:
    """Write an ELF symbol file (with DWARF when ``options.include_dwarf``) to ``path``.

    The image base is placed at ``base`` (default: the module's link-time
    image base, so debuggers can relocate the file with the module).
    Raises :class:`NothingToExport` (writing nothing) when no symbol qualifies
    unless ``allow_empty``.
    """
    options = options or ExportOptions()
    collection = _collect_for_export(bv, options, progress, allow_empty)
    if base is None:
        origin = collection.link_origin
    else:
        if isinstance(base, bool) or not isinstance(base, int) or base < collection.image_offset:
            raise ExportError(f"base address {base!r} is below the module's lowest mapped address")
        origin = base - collection.image_offset
    if progress is not None:
        progress("writing the symbol file")
    data = _symbol_file_bytes(collection, origin, options)
    write_file_atomic(path, data)
    absolute = os.path.abspath(path)
    return _report([absolute], collection, options, types_supported=True,
                   instructions=_load_instructions(collection, absolute) if base is None else ())


def export_linker_map(bv: Any, path: str, options: ExportOptions | None = None, *, progress: Progress | None = None,
                      allow_empty: bool = False) -> ExportReport:
    """Write an MSVC-style linker map for the view to ``path``."""
    options = options or ExportOptions()
    collection = _collect_for_export(bv, options, progress, allow_empty)
    if progress is not None:
        progress("writing the linker map")
    write_file_atomic(path, _map_text(bv, collection, options).encode("utf-8"))
    notes = ["Sections are numbered after the binary's own sections; symbols outside them are listed in section "
             "`0000` with their absolute address. The `Rva+Base` column holds every symbol's absolute address."]
    return _report([os.path.abspath(path)], collection, options, types_supported=False, instructions=notes)


def _map_text(bv: Any, collection: Collection, options: ExportOptions) -> str:
    return write_linker_map(collection.symbols, collection.link_origin, module_name=module_name(bv),
                            bits=collection.arch.bits, sections=collection.sections, entry=collection.entry,
                            preferred_base=collection.file_image_base,
                            decorated_names=options.map_decorated_names)


def export_bundle(bv: Any, directory: str, options: ExportOptions | None = None, *, runtime_base: int | None = None,
                  progress: Progress | None = None, allow_empty: bool = False) -> ExportReport:
    """Write ``<name>.sym.elf``, ``<name>.map``, ``<name>.gdb`` and ``<name>.lldb`` into ``directory``.

    The ELF and map use the module's link-time addresses; the scripts load the
    ELF for a module whose image base is at ``runtime_base`` (default: the
    view's image base) and refer to it by absolute path.  All outputs are
    generated in memory and then written together: either all four files are
    replaced or none is.
    """
    options = options or ExportOptions()
    if not isinstance(directory, str) or not directory:
        raise ExportError("an output directory is required")
    if not os.path.isdir(directory):
        raise ExportError(f"output directory does not exist: {directory}")
    collection = _collect_for_export(bv, options, progress, allow_empty)
    runtime = collection.image_base if runtime_base is None else runtime_base
    elf_path, map_path, gdb_path, lldb_path = bundle_paths(bv, directory)
    if progress is not None:
        progress("writing files")
    identity = collection.identity
    common = {"symbol_file": elf_path, "verify_limit": options.verify_limit, "sections": collection.sections,
              "image_offset": collection.image_offset, "file_base": collection.link_origin}
    outputs = [
        (elf_path, _symbol_file_bytes(collection, collection.link_origin, options)),
        (map_path, _map_text(bv, collection, options).encode("utf-8")),
        (gdb_path, gdb_script(collection.symbols, runtime, build_id_path=(
            identity.gdb_build_id_path if identity is not None and identity.format == "elf" else None),
            **common).encode("utf-8")),
        (lldb_path, lldb_script(collection.symbols, runtime, uuid=_uuid_for_lldb(collection),
                                elf_module=identity is not None and identity.format == "elf",
                                **common).encode("utf-8")),
    ]
    write_files_atomic(outputs)
    instructions = [
        f"The scripts expect the module at `{runtime:#x}`. Start or attach to the process, then run:",
        "",
        f"* GDB: `source {gdb_path}`",
        f"* LLDB: `command source {lldb_path}`",
        "",
        "When ASLR loads the module elsewhere, edit the base in the script (the `$sym_base` line for GDB, the "
        "`--slide` value for LLDB) instead of exporting again.",
    ]
    return _report(bundle_paths(bv, directory), collection, options, types_supported=True, instructions=instructions)

