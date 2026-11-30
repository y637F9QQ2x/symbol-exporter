"""Exception hierarchy shared by every core module.

Writers raise :class:`ExportError` for inputs that cannot be represented.
Readers raise :class:`ParseError` for truncated, corrupt or oversized data and
never let ``IndexError``, ``struct.error``, ``RecursionError`` or similar
low-level exceptions escape: :func:`guard_parser` converts anything that slips
through into a :class:`ParseError` flagged ``internal=True`` (the test-suite's
fuzzers assert that flag is never set).
"""

from __future__ import annotations

import functools
import struct
from typing import Any, Callable, TypeVar

__all__ = ["SymbolExporterError", "ExportError", "ParseError", "guard_parser"]

_F = TypeVar("_F", bound=Callable[..., Any])


class SymbolExporterError(Exception):
    """Base class of every error raised on purpose by ``symbol_exporter.core``."""


class ExportError(SymbolExporterError, ValueError):
    """Export inputs are invalid or cannot be represented in the output format."""


class ParseError(SymbolExporterError, ValueError):
    """Input data is truncated, corrupt, or exceeds a hard safety cap.

    ``offset`` is the byte offset (or line number for text formats) at which
    the problem was detected, when known.  ``internal`` is True only when an
    unexpected low-level exception was converted by :func:`guard_parser`.
    """

    def __init__(self, message: str, offset: int | None = None, *, internal: bool = False) -> None:
        self.reason = message
        self.offset = offset
        self.internal = internal
        if offset is not None:
            message = f"{message} (at offset {offset:#x})"
        super().__init__(message)


_CONVERTED = (
    IndexError,
    KeyError,
    struct.error,
    ValueError,
    TypeError,
    OverflowError,
    UnicodeError,
    RecursionError,
    MemoryError,
    AttributeError,
    ZeroDivisionError,
)


def guard_parser(func: _F) -> _F:
    """Make ``func`` raise only :class:`ParseError` for any data it is given.

    Callers validate argument *types* before entering a guarded function, so
    every exception converted here indicates a parser bug, never bad input;
    the resulting error carries ``internal=True``.
    """

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return func(*args, **kwargs)
        except ParseError:
            raise
        except _CONVERTED as exc:
            raise ParseError(f"internal parser error ({type(exc).__name__}: {exc})", internal=True) from exc

    return wrapper  # type: ignore[return-value]
