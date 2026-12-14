"""Symbol-name analysis: mangling schemes, source language and qualified-name splitting."""

from __future__ import annotations

import re
from types import MappingProxyType
from typing import Iterable

from .dwarf_format import DW_LANG_C99, DW_LANG_C_plus_plus, DW_LANG_Rust

__all__ = [
    "CPP_MANGLINGS",
    "detect_language",
    "is_mangled",
    "mangling_scheme",
    "split_qualified_name",
]

#: Mangling schemes that mean C++ source.
CPP_MANGLINGS = frozenset({"itanium", "msvc"})

_RUST_LEGACY_RE = re.compile(r"17h[0-9a-f]{16}E(?:\.[0-9A-Za-z_.$]*)?\Z")
# Rust v0: ``_R``, an optional decimal encoding version, a path tag, then an
# ASCII body that holds at least one decimal identifier length (an optional
# LLVM ``.suffix`` may follow). C names such as ``_RTC_CheckEsp``, ``_RSA_new``
# or ``_RNG_init`` do not match.
_RUST_V0_RE = re.compile(r"_?_R[0-9]*[NCMXYIB](?=[0-9A-Za-z_]*[0-9])[0-9A-Za-z_]*(?:[.$][0-9A-Za-z_.$]*)?\Z")
_OPERATOR_TOKENS = (
    "<=>", "<<=", ">>=", "->*", "new[]", "delete[]", "()", "[]", "<<", ">>", "<=", ">=", "->", "&&", "||", "++",
    "--", "==", "!=", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "new", "delete", "<", ">", "+", "-", "*",
    "/", "%", "^", "&", "|", "~", "!", "=", ",",
)
_OPENERS = MappingProxyType({"<": ">", "(": ")", "[": "]", "`": "'"})
_MAX_DEPTH = 256


def mangling_scheme(name: str) -> str | None:
    """``"itanium"``, ``"rust"``, ``"msvc"`` or ``None`` for an unmangled name.

    Itanium names start with ``_Z`` (``__Z`` on Mach-O); Rust uses ``_R`` (v0)
    or Itanium-style names ending in a ``17h<hash>E`` path component; MSVC
    names start with ``?``.
    """
    if not isinstance(name, str):
        return None
    if name.startswith(("_R", "__R")) and _RUST_V0_RE.match(name):
        return "rust"
    if name.startswith(("_Z", "__Z")) and len(name) > 3:
        return "rust" if _RUST_LEGACY_RE.search(name) else "itanium"
    if name.startswith("?") and len(name) > 2:
        return "msvc"
    return None


def is_mangled(name: str) -> bool:
    return mangling_scheme(name) is not None


def detect_language(names: Iterable[str]) -> int:
    """``DW_LANG_*`` for a set of (raw) symbol names: Rust, C++ or C99.

    The most frequent mangling family wins (C++ on a tie); names without a
    recognised mangling count for nothing, so plain C programs get C99.
    """
    rust = cpp = 0
    for name in names:
        scheme = mangling_scheme(name)
        if scheme == "rust":
            rust += 1
        elif scheme in CPP_MANGLINGS:
            cpp += 1
    if rust > cpp:
        return DW_LANG_Rust
    if cpp:
        return DW_LANG_C_plus_plus
    return DW_LANG_C99


def _operator_end(text: str, index: int) -> int:
    """Index just past the operator symbol that follows the keyword ``operator`` at ``index``."""
    position = index + len("operator")
    while position < len(text) and text[position] == " ":
        position += 1
    for token in _OPERATOR_TOKENS:
        if text.startswith(token, position):
            return position + len(token)
    # Conversion operator (``operator unsigned int``): everything up to the parameter list.
    depth = 0
    while position < len(text):
        char = text[position]
        if char in "<[":
            depth += 1
        elif char in ">]":
            depth -= 1
        elif char == "(" and depth <= 0:
            break
        position += 1
    return position


def _continues_word(text: str, index: int) -> bool:
    return index < len(text) and (text[index].isalnum() or text[index] in "_$")


def _is_word_start(text: str, index: int) -> bool:
    return index == 0 or not (text[index - 1].isalnum() or text[index - 1] in "_$")


def split_qualified_name(text: str) -> tuple[tuple[str, ...], str]:
    """Split a demangled name into ``(scope, base_name)``.

    ``"ns::Cls<int>::method(int) const"`` becomes ``(("ns", "Cls<int>"),
    "method")``.  Template arguments, parenthesised components such as
    ``(anonymous namespace)``, MSVC ```anonymous namespace'`` quotes,
    operators and a leading return type or access specifier are handled; a
    name that cannot be split cleanly is returned whole with an empty scope.
    """
    stripped = text.strip() if isinstance(text, str) else ""
    if not stripped:
        return (), stripped
    components: list[str] = []
    current: list[str] = []
    stack: list[str] = []
    index = 0
    length = len(stripped)
    while index < length:
        char = stripped[index]
        if stack:
            if char == stack[-1]:
                stack.pop()
            elif char in _OPENERS:
                if len(stack) >= _MAX_DEPTH:
                    return (), stripped
                stack.append(_OPENERS[char])
            current.append(char)
            index += 1
            continue
        if stripped.startswith("operator", index) and _is_word_start(stripped, index) and not _continues_word(
                stripped, index + len("operator")):
            end = _operator_end(stripped, index)
            current.append(stripped[index:end])
            index = end
            continue
        if stripped.startswith("::", index):
            if not current:
                return (), stripped
            components.append("".join(current).strip())
            current = []
            index += 2
            continue
        if char == "(" and "".join(current).strip():
            break  # the parameter list (and any trailing qualifiers) follows
        if char == " ":
            if not current or stripped.startswith("::", index + 1):
                index += 1  # spacing around "::"
                continue
            # A space at depth 0 separates a return type or specifier from the name.
            components = []
            current = []
            index += 1
            continue
        if char in _OPENERS:
            stack.append(_OPENERS[char])
        elif char in ">)]'":
            return (), stripped
        if not current and char in "*&":
            index += 1
            continue
        current.append(char)
        index += 1
    if stack:
        return (), stripped
    base = "".join(current).strip()
    if not base or any(not part for part in components):
        return (), stripped
    return tuple(components), base
