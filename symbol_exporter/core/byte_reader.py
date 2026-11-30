"""Bounds-checked binary reading and LEB128 encoding.

Every read goes through :class:`ByteReader`, which keeps an absolute cursor
inside a ``[start, end)`` window of an immutable ``bytes`` object and raises
:class:`~.errors.ParseError` instead of reading past the window.  Values are
decoded with ``int.from_bytes``, so no ``struct.error`` can occur.
"""

from __future__ import annotations

from .errors import ExportError, ParseError

__all__ = [
    "MAX_LEB128_BYTES",
    "Budget",
    "ByteReader",
    "as_bytes",
    "cstring_at",
    "decode_sleb128",
    "decode_uleb128",
    "encode_sleb128",
    "encode_uleb128",
]

#: A 64-bit value needs at most ten 7-bit groups.
MAX_LEB128_BYTES = 10
_U64_LIMIT = 1 << 64
_S64_MIN = -(1 << 63)
_S64_MAX = (1 << 63) - 1
_MAX_INT_BYTES = 16


def as_bytes(data: object, what: str = "data") -> bytes:
    """Return ``data`` as immutable ``bytes`` (copying bytearray/memoryview)."""
    if isinstance(data, bytes):
        return data
    if isinstance(data, (bytearray, memoryview)):
        return bytes(data)
    raise TypeError(f"{what} must be bytes-like, not {type(data).__name__}")


def _require_int(value: object, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{what} must be an int, not {type(value).__name__}")
    return int(value)


def encode_uleb128(value: int) -> bytes:
    """Encode an unsigned 64-bit integer as ULEB128 (DWARF 4, section 7.6)."""
    value = _require_int(value, "value")
    if value < 0 or value >= _U64_LIMIT:
        raise ExportError(f"ULEB128 value {value} is outside the unsigned 64-bit range")
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def encode_sleb128(value: int) -> bytes:
    """Encode a signed 64-bit integer as SLEB128 (DWARF 4, section 7.6)."""
    value = _require_int(value, "value")
    if value < _S64_MIN or value > _S64_MAX:
        raise ExportError(f"SLEB128 value {value} is outside the signed 64-bit range")
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if (value == 0 and not byte & 0x40) or (value == -1 and byte & 0x40):
            out.append(byte)
            return bytes(out)
        out.append(byte | 0x80)


def _leb_limit(data: bytes, offset: int, end: int | None) -> int:
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError(f"data must be bytes-like, not {type(data).__name__}")
    offset = _require_int(offset, "offset")
    limit = len(data) if end is None else _require_int(end, "end")
    if limit < 0 or limit > len(data) or offset < 0:
        raise ParseError("LEB128 read window is outside the data", offset)
    return limit


def decode_uleb128(data: bytes, offset: int = 0, end: int | None = None) -> tuple[int, int]:
    """Decode a ULEB128 value; return ``(value, offset_after)``.

    Encodings longer than :data:`MAX_LEB128_BYTES` bytes or values that do not
    fit in 64 bits are rejected.
    """
    limit = _leb_limit(data, offset, end)
    result = 0
    shift = 0
    pos = offset
    for _ in range(MAX_LEB128_BYTES):
        if pos >= limit:
            raise ParseError("truncated ULEB128 value", offset)
        byte = data[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if not byte & 0x80:
            if result >= _U64_LIMIT:
                raise ParseError("ULEB128 value does not fit in 64 bits", offset)
            return result, pos
        shift += 7
    raise ParseError(f"ULEB128 value is longer than {MAX_LEB128_BYTES} bytes", offset)


def decode_sleb128(data: bytes, offset: int = 0, end: int | None = None) -> tuple[int, int]:
    """Decode an SLEB128 value; return ``(value, offset_after)``."""
    limit = _leb_limit(data, offset, end)
    result = 0
    shift = 0
    pos = offset
    for _ in range(MAX_LEB128_BYTES):
        if pos >= limit:
            raise ParseError("truncated SLEB128 value", offset)
        byte = data[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        shift += 7
        if not byte & 0x80:
            if byte & 0x40:
                result -= 1 << shift
            if result < _S64_MIN or result > _S64_MAX:
                raise ParseError("SLEB128 value does not fit in 64 bits", offset)
            return result, pos
    raise ParseError(f"SLEB128 value is longer than {MAX_LEB128_BYTES} bytes", offset)


class Budget:
    """A per-parse allowance that guards against amplification.

    Readers create one per call (never shared or global) and ``spend`` the
    bytes they copy or decode, or the objects they create, that are not
    already bounded by the input size - for example names that many records
    point at, or overlapping section contents.  Exceeding the allowance raises
    :class:`ParseError`.
    """

    __slots__ = ("_remaining", "_what")

    def __init__(self, limit: int, what: str) -> None:
        self._remaining = _require_int(limit, "limit")
        self._what = what

    @property
    def remaining(self) -> int:
        return self._remaining

    def spend(self, amount: int, offset: int | None = None) -> None:
        self._remaining -= amount
        if self._remaining < 0:
            raise ParseError(f"{self._what} exceed the safety budget for this input", offset)


def cstring_at(table: bytes, offset: int, max_len: int, what: str = "string") -> bytes:
    """Return the NUL-terminated byte string at ``offset`` inside ``table``.

    Offset 0 of an empty table is the empty string (ELF convention).  The
    terminator must appear within ``max_len`` bytes and inside the table.
    """
    if offset == 0 and not table:
        return b""
    if offset < 0 or offset >= len(table):
        raise ParseError(f"{what} offset {offset:#x} is outside its string table")
    stop = min(len(table), offset + max_len + 1)
    nul = table.find(b"\x00", offset, stop)
    if nul < 0:
        if stop < len(table):
            raise ParseError(f"{what} is longer than {max_len} bytes", offset)
        raise ParseError(f"{what} is not NUL-terminated", offset)
    return table[offset:nul]


class ByteReader:
    """Cursor over a window of an immutable byte string.

    Positions are absolute offsets into the underlying data; the window is
    ``[start, end)``.  All reads are bounds-checked against the window.
    """

    __slots__ = ("_data", "_start", "_end", "_pos", "_little")

    def __init__(self, data: object, offset: int = 0, length: int | None = None, *, little_endian: bool = True) -> None:
        buf = as_bytes(data)
        offset = _require_int(offset, "offset")
        if offset < 0 or offset > len(buf):
            raise ParseError("reader window starts outside the data", offset)
        if length is None:
            end = len(buf)
        else:
            length = _require_int(length, "length")
            if length < 0 or length > len(buf) - offset:
                raise ParseError("reader window extends past the end of the data", offset)
            end = offset + length
        self._data = buf
        self._start = offset
        self._end = end
        self._pos = offset
        self._little = bool(little_endian)

    # -- properties -------------------------------------------------------------

    @property
    def data(self) -> bytes:
        return self._data

    @property
    def start(self) -> int:
        return self._start

    @property
    def end(self) -> int:
        return self._end

    @property
    def pos(self) -> int:
        return self._pos

    @property
    def remaining(self) -> int:
        return self._end - self._pos

    @property
    def at_end(self) -> bool:
        return self._pos >= self._end

    @property
    def little_endian(self) -> bool:
        return self._little

    # -- positioning ------------------------------------------------------------

    def seek(self, pos: int) -> None:
        pos = _require_int(pos, "pos")
        if pos < self._start or pos > self._end:
            raise ParseError("seek outside the reader window", pos)
        self._pos = pos

    def _need(self, count: int) -> None:
        if count < 0:
            raise ParseError("negative read size", self._pos)
        if count > self._end - self._pos:
            raise ParseError(f"truncated data: need {count} bytes, {self._end - self._pos} available", self._pos)

    def skip(self, count: int) -> None:
        count = _require_int(count, "count")
        self._need(count)
        self._pos += count

    def sub(self, offset: int, length: int) -> ByteReader:
        """Return a reader over ``[offset, offset + length)`` of this window."""
        offset = _require_int(offset, "offset")
        length = _require_int(length, "length")
        if offset < self._start or offset > self._end or length < 0 or length > self._end - offset:
            raise ParseError("sub-window lies outside the reader window", offset)
        reader = ByteReader.__new__(ByteReader)
        reader._data = self._data
        reader._start = offset
        reader._end = offset + length
        reader._pos = offset
        reader._little = self._little
        return reader

    # -- reads ------------------------------------------------------------------

    def read(self, count: int) -> bytes:
        count = _require_int(count, "count")
        self._need(count)
        pos = self._pos
        self._pos = pos + count
        return self._data[pos:pos + count]

    def peek(self, count: int) -> bytes:
        count = _require_int(count, "count")
        self._need(count)
        return self._data[self._pos:self._pos + count]

    def uint(self, size: int) -> int:
        """Unsigned integer of ``size`` bytes (1..16) in the reader's byte order."""
        size = _require_int(size, "size")
        if size < 1 or size > _MAX_INT_BYTES:
            raise ParseError(f"unsupported integer size {size}", self._pos)
        raw = self.read(size)
        return int.from_bytes(raw, "little" if self._little else "big")

    def sint(self, size: int) -> int:
        value = self.uint(size)
        sign = 1 << (size * 8 - 1)
        return value - (sign << 1) if value & sign else value

    def u8(self) -> int:
        self._need(1)
        value = self._data[self._pos]
        self._pos += 1
        return value

    def u16(self) -> int:
        return self.uint(2)

    def u32(self) -> int:
        return self.uint(4)

    def u64(self) -> int:
        return self.uint(8)

    def uleb128(self) -> int:
        value, self._pos = decode_uleb128(self._data, self._pos, self._end)
        return value

    def sleb128(self) -> int:
        value, self._pos = decode_sleb128(self._data, self._pos, self._end)
        return value

    def cstring(self, max_len: int = 65536) -> bytes:
        """Read a NUL-terminated string (terminator consumed, not returned)."""
        max_len = _require_int(max_len, "max_len")
        stop = min(self._end, self._pos + max_len + 1)
        nul = self._data.find(b"\x00", self._pos, stop)
        if nul < 0:
            if stop < self._end:
                raise ParseError(f"string is longer than {max_len} bytes", self._pos)
            raise ParseError("unterminated string", self._pos)
        value = self._data[self._pos:nul]
        self._pos = nul + 1
        return value
