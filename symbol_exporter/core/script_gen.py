"""GDB and LLDB command scripts that load an exported symbol file.

Generated scripts contain only fixed command words, hexadecimal addresses,
one debugger variable holding the module's base address and the symbol-file
path; symbol names never appear in them, so names taken from an analysed
binary cannot inject debugger commands.  The path is validated (no control,
format or line-separator characters; no backticks for LLDB, which would
evaluate them) and quoted for each debugger's argument parser.

GDB scripts set ``$sym_base`` once and compute every section address from it
(GDB evaluates expressions in ``add-symbol-file`` and ``info symbol``), so a
module that ASLR loads elsewhere needs a one-line edit.  The text address is
passed positionally, which every GDB version accepts (8.2 and earlier require
it).  LLDB scripts attach the file to the loaded module with ``target symbols
add`` when the module is an ELF file with a build-id the symbol file carries
too, and otherwise load it as a separate module with a single ``--slide``
(LLDB attaches only the DWARF of a symbol file to a PE module).

:func:`check_script` re-parses a script with the same quoting rules and
validates every command; the generators run it on their own output.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Iterable, Sequence

from .derived import is_mapping_symbol
from .errors import ExportError, ParseError, guard_parser
from .layout import Section, SectionIndex, plan_sections
from .models import U64_MAX, Symbol, SymbolKind, count_kinds, normalize_symbols

__all__ = [
    "BASE_VARIABLE",
    "DEFAULT_SYMBOL_FILE",
    "DEFAULT_VERIFY_LIMIT",
    "DIALECTS",
    "MAX_VERIFY_LIMIT",
    "ScriptCheck",
    "ScriptCommand",
    "check_script",
    "gdb_script",
    "lldb_script",
    "quote_argument",
    "tokenize",
    "verification_symbols",
]

DIALECTS = ("gdb", "lldb")
DEFAULT_SYMBOL_FILE = "symbols.elf"
DEFAULT_VERIFY_LIMIT = 16
MAX_VERIFY_LIMIT = 100_000
MAX_PATH_CHARS = 4096
MAX_SCRIPT_CHARS = 64 * 1024 * 1024
MAX_SCRIPT_LINES = 1_000_000
#: Longest line the checker accepts.  The generators' longest line is the GDB ``add-symbol-file`` command, which
#: lists every section: at most MAX_SECTIONS * len(" -s <128-char name> $sym_base+0x<16 digits>") plus the quoted
#: path (up to 2 * MAX_PATH_CHARS + 2 characters), about 10.5 million characters.  GDB has no line limit.
MAX_LINE_CHARS = 16 * 1024 * 1024
#: GDB convenience variable that holds the module's runtime base address.
BASE_VARIABLE = "$sym_base"

_HEX_RE = re.compile(r"0x[0-9a-fA-F]{1,16}")
_VARIABLE_RE = re.compile(r"\$[A-Za-z_][A-Za-z0-9_]{0,63}")
_EXPRESSION_RE = re.compile(r"(\$[A-Za-z_][A-Za-z0-9_]{0,63})(?:([+-])(0x[0-9a-fA-F]{1,16}))?")
_SECTION_RE = re.compile(r"\.?[A-Za-z_][A-Za-z0-9_.$-]*")
_FORBIDDEN_CATEGORIES = frozenset({"Cc", "Cf", "Cs", "Zl", "Zp"})


def _check_dialect(dialect: object) -> str:
    if dialect not in DIALECTS:
        raise ExportError(f"unknown debugger dialect {dialect!r}; expected one of {DIALECTS}")
    return dialect  # type: ignore[return-value]


def _bad_character(text: str, allow_tab: bool = False) -> str | None:
    for char in text:
        if allow_tab and char == "\t":
            continue
        if unicodedata.category(char) in _FORBIDDEN_CATEGORIES:
            return f"U+{ord(char):04X}"
    return None


def quote_argument(text: str, dialect: str, *, positional: bool = True) -> str:
    """Quote a path for a GDB or LLDB command line.

    Inside double quotes both debuggers treat ``\\\\`` and ``\\"`` as escapes
    for a backslash and a quote, which is all this function emits.  A
    positional argument starting with ``-`` gets a ``./`` prefix so it cannot
    be mistaken for an option.
    """
    _check_dialect(dialect)
    if not isinstance(text, str) or not text:
        raise ExportError("path must be a non-empty string")
    if len(text) > MAX_PATH_CHARS:
        raise ExportError(f"path is longer than {MAX_PATH_CHARS} characters")
    bad = _bad_character(text)
    if bad is not None:
        raise ExportError(f"path contains the control or format character {bad}")
    if dialect == "lldb" and "`" in text:
        raise ExportError("LLDB evaluates backtick expressions; the path must not contain '`'")
    if positional and text.startswith("-"):
        text = "./" + text
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _basename(path: str) -> str:
    name = re.split(r"[\\/]", path)[-1]
    if not name:
        raise ExportError(f"symbol file path {path!r} names a directory")
    return name


def _hex(value: int) -> str:
    if value < 0 or value > U64_MAX:
        raise ExportError(f"address {value:#x} does not fit in 64 bits")
    return f"{value:#x}"


def _check_address(value: object, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= U64_MAX:
        raise ExportError(f"{what} must be an integer in the 64-bit range")
    return int(value)


def _check_limit(limit: object) -> int:
    if isinstance(limit, bool) or not isinstance(limit, int) or not 0 <= limit <= MAX_VERIFY_LIMIT:
        raise ExportError(f"verify_limit must be an integer in 0..{MAX_VERIFY_LIMIT}")
    return int(limit)


def _spread(items: Sequence[Symbol], count: int) -> list[Symbol]:
    """``count`` items spread evenly over ``items`` (all of them when there are no more)."""
    if count >= len(items):
        return list(items)
    return [items[index * len(items) // count] for index in range(count)]


def verification_symbols(symbols: Sequence[Symbol], sections: Sequence[Section], limit: int) -> list[Symbol]:
    """Up to ``limit`` symbols at distinct addresses worth a lookup, in address order.

    Every real (not synthetic) section that holds symbols gets one lookup
    first (code sections first, a function preferred over data and data over
    aliases or stubs), so that the relocation of each section is checked.
    The remaining lookups go to functions, spread over all of them, then to
    data in real sections, then to aliases and import stubs.  Symbols outside
    the real sections, such as the loader's header symbols at the image
    base, come last; labels and mapping symbols are never looked up.
    """
    if limit <= 0:
        return []
    index = SectionIndex(sections)
    primary: list[Symbol] = []
    data: list[Symbol] = []
    rest: list[Symbol] = []
    outside: list[Symbol] = []
    by_section: dict[int, list[tuple[int, Symbol]]] = {}
    for symbol in symbols:
        if symbol.kind is SymbolKind.LABEL or is_mapping_symbol(symbol):
            continue
        position = index.index_of(symbol.addr)
        real = position is not None and not index.sections[position].synthetic
        if symbol.kind is SymbolKind.FUNC and not symbol.symtab_only:
            primary.append(symbol)
            tier = 0
        elif symbol.kind is SymbolKind.OBJECT and real:
            data.append(symbol)
            tier = 1
        else:
            (rest if real else outside).append(symbol)
            tier = 2
        if real:
            by_section.setdefault(position, []).append((tier, symbol))  # type: ignore[arg-type]
    chosen: dict[int, Symbol] = {}  # by address: one lookup per address

    def take(candidates: Sequence[Symbol]) -> None:
        free: dict[int, Symbol] = {}
        for symbol in candidates:
            if symbol.addr not in chosen:
                free.setdefault(symbol.addr, symbol)
        for symbol in _spread(list(free.values()), limit - len(chosen)):
            chosen[symbol.addr] = symbol

    order = sorted(by_section, key=lambda position: (not index.sections[position].executable, position))
    take([min(by_section[position], key=lambda item: (item[0], item[1].addr))[1] for position in order])
    take(primary)
    take(data)
    take(rest)
    take(outside)
    return [chosen[address] for address in sorted(chosen)]


class _Plan:
    """Validated generator inputs: symbols, sections and the address arithmetic."""

    def __init__(self, symbols: Iterable[Symbol], base: object, sections: Sequence[Section] | None,
                 image_offset: object, file_base: object, verify_limit: object) -> None:
        self.symbols = normalize_symbols(symbols)
        self.base = _check_address(base, "base address")
        self.image_offset = _check_address(image_offset, "image offset")
        if self.image_offset > self.base:
            raise ExportError(f"base address {self.base:#x} is too low: the module has sections "
                              f"{self.image_offset:#x} bytes below its image base")
        self.origin = self.base - self.image_offset
        self.file_base = self.origin if file_base is None else _check_address(file_base, "file base address")
        self.limit = _check_limit(verify_limit)
        self.sections = plan_sections(self.symbols, sections or ()) if self.symbols else ()
        for section in self.sections:
            _hex(self.origin + section.start)
        self.verify = verification_symbols(self.symbols, self.sections, self.limit)
        for symbol in self.verify:
            _hex(self.origin + symbol.addr)

    def relative(self, offset: int) -> str:
        """``$sym_base`` plus or minus the distance of ``offset`` from the image base."""
        delta = offset - self.image_offset
        if delta == 0:
            return BASE_VARIABLE
        return f"{BASE_VARIABLE}{'+' if delta > 0 else '-'}{abs(delta):#x}"

    @property
    def slide(self) -> int:
        return (self.origin - self.file_base) & U64_MAX


def _plural(count: int, word: str) -> str:
    return f"{count} {word}" if count == 1 else f"{count} {word}s"


def _header(debugger: str, plan: _Plan) -> list[str]:
    functions, objects = count_kinds(plan.symbols)
    return [
        f"# {debugger} script generated by symbol_exporter",
        f"# Module base address: {plan.base:#x}",
        f"# Symbols: {functions + objects} ({_plural(functions, 'function')}, {_plural(objects, 'data object')})",
    ]


def _finish(lines: list[str], dialect: str) -> str:
    text = "\n".join(lines) + "\n"
    try:
        check_script(text, dialect)
    except ParseError as exc:  # pragma: no cover - would be a generator bug
        raise ExportError(f"generated {dialect} script failed validation: {exc}") from exc
    return text


def gdb_script(symbols: Iterable[Symbol], base: int, *, symbol_file: str = DEFAULT_SYMBOL_FILE,
               verify_limit: int = DEFAULT_VERIFY_LIMIT, sections: Sequence[Section] | None = None,
               image_offset: int = 0, file_base: int | None = None, build_id_path: str | None = None) -> str:
    """GDB commands that load ``symbol_file`` for a module whose image base is at ``base``.

    Symbol offsets count from an origin ``image_offset`` bytes below the
    image base; ``sections`` are the symbol file's sections (as passed to the
    ELF writer) and ``file_base`` the origin's address in the symbol file
    (default: the runtime origin).  Emits ``set $sym_base = <base>``, then
    ``add-symbol-file <path> <.text address> -s <section> <address> ...``
    with every address written as ``$sym_base+offset`` or
    ``$sym_base-offset``, a commented ``-o``
    alternative for GDB 8.3 and later, and up to ``verify_limit``
    ``info symbol`` checks.  ``build_id_path`` (``.build-id/xx/yyyy.debug``)
    adds a note on GDB's automatic loading by build-id.
    """
    plan = _Plan(symbols, base, sections, image_offset, file_base, verify_limit)
    path = quote_argument(symbol_file, "gdb")
    lines = _header("GDB", plan)
    if not plan.symbols:
        lines.append("# Nothing to load: the symbol list is empty.")
        return _finish(lines, "gdb")
    lines += [
        "#",
        "# Run it with 'source <this file>' once the module is mapped (start or attach to the process first).",
        f"# When the module loads at another address (ASLR), set {BASE_VARIABLE} below to the new base",
        "# (see 'info proc mappings' or 'info sharedlibrary') and source the script again.",
    ]
    if build_id_path is not None:
        lines += [
            f"# GDB can also load the symbol file automatically: copy it to <dir>/{build_id_path}",
            "# and run 'set debug-file-directory <dir>' before loading the program.",
        ]
    lines.append(f"set {BASE_VARIABLE} = {_hex(plan.base)}")
    text = next((section for section in plan.sections if section.name == ".text"), None)
    first = text if text is not None else plan.sections[0]
    arguments = [plan.relative(first.start)]
    for section in plan.sections:
        if section is not text:
            arguments.append(f"-s {section.name} {plan.relative(section.start)}")
    lines.append(f"add-symbol-file {path} {' '.join(arguments)}")
    if text is None:
        lines.append("# The file has no .text section, so GDB warns that '.text' is not found; that is harmless.")
    lines.append("# GDB 8.3 and later can instead relocate every section by one offset (for the base above):")
    lines.append(f"#   add-symbol-file {path} -o {_hex(plan.slide)}")
    if plan.verify:
        lines.append("# Verification: each command below should name an exported symbol.")
        lines.extend(f"info symbol {plan.relative(symbol.addr)}" for symbol in plan.verify)
    return _finish(lines, "gdb")


def lldb_script(symbols: Iterable[Symbol], base: int, *, symbol_file: str = DEFAULT_SYMBOL_FILE,
                verify_limit: int = DEFAULT_VERIFY_LIMIT, sections: Sequence[Section] | None = None,
                image_offset: int = 0, file_base: int | None = None, uuid: str | None = None,
                elf_module: bool = True) -> str:
    """LLDB commands that load ``symbol_file`` for a module whose image base is at ``base``.

    With ``uuid`` (the module UUID the symbol file's build-id note carries)
    and an ELF module, the file is attached to the loaded module with
    ``target symbols add``, LLDB relocating it with the module; a commented
    fallback loads it as a separate module.  Otherwise the script loads it as
    a separate module: ``target modules add`` and ``target modules load
    --file <name> --slide <runtime origin - file_base>``.  That includes a
    module with a UUID that is not an ELF file (``elf_module=False``, a PE
    file): LLDB matches the symbol file to such a module by its UUID but then
    uses only its DWARF, so symbols that exist only in the ELF symbol table
    would stay invisible, and a file without DWARF does not match at all.
    Up to ``verify_limit`` ``image lookup --address`` checks follow (see
    :func:`verification_symbols`).
    """
    plan = _Plan(symbols, base, sections, image_offset, file_base, verify_limit)
    path = quote_argument(symbol_file, "lldb")
    module = quote_argument(_basename(symbol_file), "lldb", positional=False)
    if uuid is not None and (not isinstance(uuid, str) or not re.fullmatch(r"[0-9A-Fa-f-]{1,200}", uuid)):
        raise ExportError("uuid must be hexadecimal digits and dashes")
    if not isinstance(elf_module, bool):
        raise ExportError("elf_module must be a bool")
    lines = _header("LLDB", plan)
    if not plan.symbols:
        lines.append("# Nothing to load: the symbol list is empty.")
        return _finish(lines, "lldb")
    lines += [
        "#",
        "# Run it with 'command source <this file>' once the module is loaded (launch or attach first).",
    ]
    load = f"target modules load --file {module} --slide {_hex(plan.slide)}"
    separate = [
        "# The slide is the module's runtime base minus its base in the symbol file; change it",
        "# when the module loads at another address (see 'image list').",
        f"target modules add {path}",
        load,
    ]
    if uuid is not None and elf_module:
        lines += [
            f"# LLDB attaches the symbol file to the module whose UUID is {uuid}, wherever it is loaded.",
            f"target symbols add {path}",
            "# If LLDB reports that the symbol file matches no module, load it as a",
            "# separate module instead with these two commands:",
            f"#   target modules add {path}",
            f"#   {load}",
        ]
    elif uuid is not None:
        lines += [
            f"# The module has the UUID {uuid}, but it is not an ELF file:",
            "# 'target symbols add' would attach only the DWARF part of the symbol file to it (symbols",
            "# that exist only in the ELF symbol table stay invisible, and a file without DWARF matches",
            "# no module), so the file is loaded as a separate module.",
        ] + separate
    else:
        lines += [
            "# The module has no UUID (build-id or CodeView record) to match the symbol file by, so it",
            "# is loaded as a separate module.",
        ] + separate
    if plan.verify:
        lines.append(f"# Verification (for the module at {plan.base:#x}): each lookup should resolve to an exported "
                     "symbol.")
        lines.extend(f"image lookup --address {_hex(plan.origin + symbol.addr)}" for symbol in plan.verify)
    return _finish(lines, "lldb")


# -- validation ------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ScriptCommand:
    line: int
    words: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ScriptCheck:
    """Result of :func:`check_script`; addresses are evaluated (variables substituted)."""

    dialect: str
    commands: tuple[ScriptCommand, ...]
    symbol_files: tuple[str, ...]
    sections: tuple[tuple[str, int], ...]
    addresses: tuple[int, ...]
    variables: tuple[tuple[str, int], ...] = ()


def tokenize(line: str, dialect: str) -> list[str]:
    """Split one command line into words with the debugger's quoting rules.

    These are the checker's own conservative rules for the commands the
    generators write.  GDB: single quotes are literal, double quotes group,
    a backslash escapes the next character outside single quotes.
    LLDB: single quotes are literal, inside double quotes only ``\\"`` and
    ``\\\\`` are escapes, a backslash outside quotes escapes the next
    character, and backticks are rejected (LLDB would evaluate them).
    Unbalanced quotes and a trailing lone backslash raise :class:`ParseError`.
    """
    _check_dialect(dialect)
    if not isinstance(line, str):
        raise TypeError("line must be a str")
    words: list[str] = []
    current: list[str] = []
    in_word = False
    quote: str | None = None
    index = 0
    length = len(line)
    while index < length:
        char = line[index]
        if quote == "'":
            if char == "'":
                quote = None
            else:
                current.append(char)
        elif quote == '"':
            if char == '"':
                quote = None
            elif char == "\\" and index + 1 < length and (dialect == "gdb" or line[index + 1] in '"\\'):
                index += 1
                current.append(line[index])
            elif char == "`" and dialect == "lldb":
                raise ParseError("backtick in an LLDB command", index)
            else:
                current.append(char)
        elif char.isspace():
            if in_word:
                words.append("".join(current))
                current = []
                in_word = False
        elif char == "`" and dialect == "lldb":
            raise ParseError("backtick in an LLDB command", index)
        elif char == "\\":
            if index + 1 >= length:
                raise ParseError("line ends with a lone backslash", index)
            index += 1
            current.append(line[index])
            in_word = True
        elif char in "'\"":
            quote = char
            in_word = True
        else:
            current.append(char)
            in_word = True
        index += 1
    if quote is not None:
        raise ParseError(f"unbalanced {quote} quote", length)
    if in_word:
        words.append("".join(current))
    return words


def _hex_argument(word: str, line: int) -> int:
    if not _HEX_RE.fullmatch(word):
        raise ParseError(f"line {line}: {word[:40]!r} is not a valid hexadecimal address")
    return int(word, 16)


def _section_argument(word: str, line: int) -> str:
    if not _SECTION_RE.fullmatch(word):
        raise ParseError(f"line {line}: {word[:40]!r} is not a valid section name")
    return word


class _Collector:
    __slots__ = ("files", "sections", "addresses", "variables")

    def __init__(self) -> None:
        self.files: list[str] = []
        self.sections: list[tuple[str, int]] = []
        self.addresses: list[int] = []
        self.variables: dict[str, int] = {}

    def file(self, word: str, line: int) -> None:
        if not word:
            raise ParseError(f"line {line}: empty file name")
        self.files.append(word)

    def address(self, word: str, line: int) -> int:
        """A GDB address argument: ``0x...``, ``$var``, ``$var+0x...`` or ``$var-0x...``."""
        if _HEX_RE.fullmatch(word):
            return int(word, 16)
        match = _EXPRESSION_RE.fullmatch(word)
        if match is None:
            raise ParseError(f"line {line}: {word[:40]!r} is not a valid hexadecimal address or $variable expression")
        name, sign, offset = match.groups()
        if name not in self.variables:
            raise ParseError(f"line {line}: {name[:40]!r} is used before it is set")
        value = self.variables[name]
        if offset is not None:
            value = value + int(offset, 16) if sign == "+" else value - int(offset, 16)
        if not 0 <= value <= U64_MAX:
            raise ParseError(f"line {line}: {word[:40]!r} is outside the 64-bit address space")
        return value


def _check_gdb(words: list[str], line: int, out: _Collector) -> None:
    if words[0] == "add-symbol-file":
        if len(words) < 2:
            raise ParseError(f"line {line}: add-symbol-file needs a file name")
        out.file(words[1], line)
        index = 2
        if index < len(words) and not words[index].startswith("-"):
            out.addresses.append(out.address(words[index], line))  # GDB's positional .text address
            index += 1
        while index < len(words):
            option = words[index]
            if option == "-s":
                if index + 2 >= len(words):
                    raise ParseError(f"line {line}: -s needs a section name and an address")
                name = _section_argument(words[index + 1], line)
                out.sections.append((name, out.address(words[index + 2], line)))
                index += 3
            elif option == "-o":
                if index + 1 >= len(words):
                    raise ParseError(f"line {line}: -o needs an offset")
                out.addresses.append(out.address(words[index + 1], line))
                index += 2
            elif option in ("-readnow", "-readnever"):
                index += 1
            else:
                raise ParseError(f"line {line}: unexpected add-symbol-file argument {option[:40]!r}")
    elif words[0] == "info" and len(words) >= 2 and words[1] == "symbol":
        if len(words) != 3:
            raise ParseError(f"line {line}: info symbol takes exactly one address")
        out.addresses.append(out.address(words[2], line))
    elif words[0] == "set" and len(words) >= 2 and words[1].startswith("$"):
        if len(words) != 4 or words[2] != "=" or not _VARIABLE_RE.fullmatch(words[1]):
            raise ParseError(f"line {line}: expected 'set $name = 0x...'")
        out.variables[words[1]] = _hex_argument(words[3], line)
    else:
        raise ParseError(f"line {line}: unsupported GDB command {words[0][:40]!r}")


def _check_lldb(words: list[str], line: int, out: _Collector) -> None:
    head = tuple(words[:3])
    if head in (("target", "symbols", "add"), ("target", "modules", "add")):
        if len(words) != 4:
            raise ParseError(f"line {line}: {' '.join(head)} takes exactly one file name")
        out.file(words[3], line)
    elif head == ("target", "modules", "load"):
        index = 3
        seen_file = False
        pairs = 0
        while index < len(words):
            word = words[index]
            if word == "--file":
                if seen_file or index + 1 >= len(words):
                    raise ParseError(f"line {line}: --file needs exactly one module name")
                out.file(words[index + 1], line)
                seen_file = True
                index += 2
            elif word == "--slide":
                if index + 1 >= len(words):
                    raise ParseError(f"line {line}: --slide needs an offset")
                out.addresses.append(_hex_argument(words[index + 1], line))
                pairs += 1
                index += 2
            else:
                if index + 1 >= len(words):
                    raise ParseError(f"line {line}: section {word[:40]!r} has no load address")
                name = _section_argument(word, line)
                out.sections.append((name, _hex_argument(words[index + 1], line)))
                pairs += 1
                index += 2
        if not seen_file or not pairs:
            raise ParseError(f"line {line}: target modules load needs --file and at least one address")
    elif head == ("image", "lookup", "--address"):
        if len(words) != 4:
            raise ParseError(f"line {line}: image lookup --address takes exactly one address")
        out.addresses.append(_hex_argument(words[3], line))
    else:
        raise ParseError(f"line {line}: unsupported LLDB command {' '.join(words[:3])[:60]!r}")


def check_script(text: object, dialect: str) -> ScriptCheck:
    """Validate a script produced by :func:`gdb_script` or :func:`lldb_script`.

    Checks every line for control characters, balanced quotes and dangling
    escapes, then checks each command against the subset of GDB/LLDB syntax
    the generators emit (hexadecimal addresses, ``set $var = 0x...`` and
    ``$var+0x...`` or ``$var-0x...`` address expressions for GDB, section
    names, file names).
    Comment lines start with ``#``.
    """
    _check_dialect(dialect)
    if isinstance(text, (bytes, bytearray)):
        try:
            text = bytes(text).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ParseError("script is not valid UTF-8", exc.start) from None
    if not isinstance(text, str):
        raise TypeError("script text must be str or bytes")
    if len(text) > MAX_SCRIPT_CHARS:
        raise ParseError(f"script is longer than {MAX_SCRIPT_CHARS} characters")
    return _check_script(text, dialect)


@guard_parser
def _check_script(text: str, dialect: str) -> ScriptCheck:
    if text.count("\n") >= MAX_SCRIPT_LINES:  # checked before split() builds the line list
        raise ParseError(f"script has more than {MAX_SCRIPT_LINES} lines")
    lines = text.split("\n")
    commands: list[ScriptCommand] = []
    out = _Collector()
    for number, raw in enumerate(lines, 1):
        line = raw[:-1] if raw.endswith("\r") else raw
        if len(line) > MAX_LINE_CHARS:
            raise ParseError(f"line {number} is longer than {MAX_LINE_CHARS} characters")
        bad = _bad_character(line, allow_tab=True)
        if bad is not None:
            raise ParseError(f"line {number} contains the control or format character {bad}")
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        try:
            words = tokenize(line, dialect)  # a non-blank line always yields at least one word
        except ParseError as exc:
            raise ParseError(f"line {number}: {exc.reason}") from None
        if dialect == "gdb":
            _check_gdb(words, number, out)
        else:
            _check_lldb(words, number, out)
        commands.append(ScriptCommand(number, tuple(words)))
    return ScriptCheck(dialect, tuple(commands), tuple(out.files), tuple(out.sections), tuple(out.addresses),
                       tuple(out.variables.items()))
