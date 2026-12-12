"""ByteReader and LEB128: hand-derived known answers, bounds and caps."""

from __future__ import annotations

import pytest

from symbol_exporter.core.byte_reader import (
    MAX_LEB128_BYTES,
    Budget,
    ByteReader,
    as_bytes,
    cstring_at,
    decode_sleb128,
    decode_uleb128,
    encode_sleb128,
    encode_uleb128,
)
from symbol_exporter.core.errors import ExportError, ParseError, SymbolExporterError, guard_parser

# Known answers written for this suite from the LEB128 definition (7 value bits per byte, least
# significant group first, bit 7 set on every byte but the last; the signed form ends once the rest is
# the sign extension of bit 6).  Each value sits at a length boundary or exercises every byte position.
ULEB128_VECTORS = [
    (0, b"\x00"),
    (1, b"\x01"),
    (0x7F, b"\x7f"),  # the largest one-byte value
    (0x80, b"\x80\x01"),  # the smallest two-byte value
    (0x3FFF, b"\xff\x7f"),  # the largest two-byte value
    (0x4000, b"\x80\x80\x01"),  # the smallest three-byte value
    (0x12345, b"\xc5\xc6\x04"),  # groups 0x45, 0x46, 0x04
    (0xFFFFFFFF, b"\xff\xff\xff\xff\x0f"),
    ((1 << 64) - 1, b"\xff\xff\xff\xff\xff\xff\xff\xff\xff\x01"),
]

SLEB128_VECTORS = [
    (0, b"\x00"),
    (-1, b"\x7f"),
    (63, b"\x3f"),  # the largest one-byte value
    (64, b"\xc0\x00"),  # bit 6 set: a second byte keeps it positive
    (-64, b"\x40"),  # the smallest one-byte value
    (-65, b"\xbf\x7f"),
    (0x1FFF, b"\xff\x3f"),  # the largest two-byte value
    (-0x2000, b"\x80\x40"),  # the smallest two-byte value
    (0x2000, b"\x80\xc0\x00"),
    (-0x12345, b"\xbb\xb9\x7b"),  # groups 0x3b, 0x39, 0x7b of the two's complement
    ((1 << 63) - 1, b"\xff\xff\xff\xff\xff\xff\xff\xff\xff\x00"),
    (-(1 << 63), b"\x80\x80\x80\x80\x80\x80\x80\x80\x80\x7f"),
]


@pytest.mark.parametrize("value, encoded", ULEB128_VECTORS)
def test_uleb128_known_answers(value, encoded):
    assert encode_uleb128(value) == encoded
    assert decode_uleb128(encoded) == (value, len(encoded))


@pytest.mark.parametrize("value, encoded", SLEB128_VECTORS)
def test_sleb128_known_answers(value, encoded):
    assert encode_sleb128(value) == encoded
    assert decode_sleb128(encoded) == (value, len(encoded))


def test_leb128_decode_honours_offset_and_end():
    data = b"\xaa\x80\x01\xbb"
    assert decode_uleb128(data, 1) == (128, 3)
    assert decode_sleb128(data, 1, 3) == (128, 3)
    with pytest.raises(ParseError, match="truncated"):
        decode_uleb128(data, 1, 2)
    with pytest.raises(ParseError, match="truncated"):
        decode_sleb128(data, 1, 2)


def test_leb128_accepts_redundant_padding():
    assert decode_uleb128(b"\x80\x80\x00") == (0, 3)
    assert decode_sleb128(b"\xff\xff\x7f") == (-1, 3)


@pytest.mark.parametrize("decoder", [decode_uleb128, decode_sleb128])
def test_leb128_rejects_overlong_and_truncated(decoder):
    with pytest.raises(ParseError, match="longer than"):
        decoder(b"\x80" * MAX_LEB128_BYTES + b"\x00")
    with pytest.raises(ParseError, match="truncated"):
        decoder(b"")
    with pytest.raises(ParseError, match="truncated"):
        decoder(b"\x80\x80")
    with pytest.raises(ParseError):
        decoder(b"\x00", 0, 5)
    with pytest.raises(ParseError):
        decoder(b"\x00", -1)
    with pytest.raises(TypeError):
        decoder("text")
    with pytest.raises(TypeError):
        decoder(b"\x00", 1.5)


def test_leb128_rejects_values_beyond_64_bits():
    with pytest.raises(ParseError, match="64 bits"):
        decode_uleb128(b"\xff" * 9 + b"\x02")
    with pytest.raises(ParseError, match="64 bits"):
        decode_sleb128(b"\xff" * 9 + b"\x01")  # 2**63 + ... positive overflow
    with pytest.raises(ParseError, match="64 bits"):
        decode_sleb128(b"\x80" * 9 + b"\x7e")  # below -2**63


def test_leb128_encoders_validate_range_and_type():
    for bad in (-1, 1 << 64):
        with pytest.raises(ExportError):
            encode_uleb128(bad)
    for bad in (-(1 << 63) - 1, 1 << 63):
        with pytest.raises(ExportError):
            encode_sleb128(bad)
    for encoder in (encode_uleb128, encode_sleb128):
        with pytest.raises(TypeError):
            encoder(True)
        with pytest.raises(TypeError):
            encoder(1.0)


def test_leb128_round_trip_sweep(rng):
    for _ in range(3000):
        bits = rng.randint(0, 64)
        unsigned = rng.getrandbits(bits) if bits else 0
        assert decode_uleb128(encode_uleb128(unsigned)) == (unsigned, len(encode_uleb128(unsigned)))
        signed = rng.randint(-(1 << 63), (1 << 63) - 1)
        encoded = encode_sleb128(signed)
        assert decode_sleb128(encoded) == (signed, len(encoded))
        assert len(encoded) <= MAX_LEB128_BYTES


def test_as_bytes_copies_mutable_inputs():
    source = bytearray(b"abc")
    view = as_bytes(source)
    source[0] = 0x7A
    assert view == b"abc" and isinstance(view, bytes)
    assert as_bytes(memoryview(b"xyz")) == b"xyz"
    data = b"same"
    assert as_bytes(data) is data
    with pytest.raises(TypeError, match="payload"):
        as_bytes("text", "payload")


def test_reader_integers_in_both_byte_orders():
    data = bytes(range(1, 17))
    little = ByteReader(data)
    assert little.u8() == 0x01
    assert little.u16() == 0x0302
    assert little.u32() == 0x07060504
    assert little.u64() == 0x0F0E0D0C0B0A0908
    assert little.remaining == 1 and not little.at_end
    big = ByteReader(data, little_endian=False)
    assert big.u16() == 0x0102
    assert big.uint(3) == 0x030405
    assert big.u32() == 0x06070809
    assert not big.little_endian and little.little_endian


def test_reader_signed_values():
    reader = ByteReader(b"\xff\x80\x7f\xfe\xff")
    assert reader.sint(1) == -1
    assert reader.sint(1) == -128
    assert reader.sint(1) == 127
    assert reader.sint(2) == -2


def test_reader_window_and_bounds():
    data = b"0123456789"
    reader = ByteReader(data, 2, 5)
    assert (reader.start, reader.end, reader.pos) == (2, 7, 2)
    assert reader.data is data
    assert reader.read(3) == b"234"
    assert reader.peek(2) == b"56"
    with pytest.raises(ParseError, match="truncated"):
        reader.read(3)
    reader.skip(2)
    assert reader.at_end
    with pytest.raises(ParseError):
        reader.u8()
    with pytest.raises(ParseError):
        reader.seek(1)
    with pytest.raises(ParseError):
        reader.seek(8)
    reader.seek(7)
    with pytest.raises(ParseError):
        reader.skip(1)
    with pytest.raises(ParseError, match="negative"):
        reader.read(-1)
    for offset, length in ((-1, None), (11, None), (5, 6), (0, -1)):
        with pytest.raises(ParseError):
            ByteReader(data, offset, length)
    with pytest.raises(TypeError):
        ByteReader("text")
    with pytest.raises(TypeError):
        ByteReader(data, 0.5)


def test_reader_uint_size_limits():
    reader = ByteReader(bytes(32))
    assert reader.uint(16) == 0
    for size in (0, 17, -1):
        with pytest.raises(ParseError, match="integer size"):
            reader.uint(size)
    with pytest.raises(TypeError):
        reader.uint(True)


def test_reader_leb128_respects_window():
    reader = ByteReader(b"\x80\x01\x80\x01", 0, 3)
    assert reader.uleb128() == 128
    with pytest.raises(ParseError, match="truncated"):
        reader.uleb128()
    signed = ByteReader(b"\x7e")
    assert signed.sleb128() == -2


def test_reader_cstring():
    reader = ByteReader(b"abc\x00\x00xyz")
    assert reader.cstring() == b"abc"
    assert reader.cstring() == b""
    with pytest.raises(ParseError, match="unterminated"):
        reader.cstring()
    long = ByteReader(b"a" * 20 + b"\x00")
    with pytest.raises(ParseError, match="longer than 10"):
        long.cstring(10)
    assert ByteReader(b"a" * 10 + b"\x00").cstring(10) == b"a" * 10


def test_reader_sub_windows():
    reader = ByteReader(b"0123456789", 1, 8)
    sub = reader.sub(3, 4)
    assert (sub.start, sub.end, sub.pos) == (3, 7, 3)
    assert sub.read(4) == b"3456"
    assert sub.little_endian == reader.little_endian
    for offset, length in ((0, 1), (3, 7), (9, 1), (10, 0), (3, -1)):
        with pytest.raises(ParseError):
            reader.sub(offset, length)
    assert reader.sub(9, 0).at_end


def test_budget():
    budget = Budget(10, "decoded names")
    budget.spend(4)
    budget.spend(6)
    assert budget.remaining == 0
    with pytest.raises(ParseError, match="decoded names exceed the safety budget") as error:
        budget.spend(1, 0x20)
    assert error.value.offset == 0x20
    with pytest.raises(TypeError):
        Budget(1.5, "x")


def test_error_hierarchy_and_parse_error_details():
    assert issubclass(ParseError, SymbolExporterError) and issubclass(ParseError, ValueError)
    assert issubclass(ExportError, SymbolExporterError) and issubclass(ExportError, ValueError)
    located = ParseError("bad header", 0x40)
    assert str(located) == "bad header (at offset 0x40)"
    assert (located.reason, located.offset, located.internal) == ("bad header", 0x40, False)
    assert str(ParseError("plain")) == "plain" and ParseError("plain").offset is None


def test_guard_parser_converts_unexpected_errors():
    @guard_parser
    def broken(kind):
        if kind == "index":
            return [][1]
        if kind == "parse":
            raise ParseError("clean failure", 3)
        if kind == "recursion":
            raise RecursionError("deep")
        return "fine"

    assert broken("ok") == "fine"
    assert broken.__name__ == "broken"
    with pytest.raises(ParseError) as clean:
        broken("parse")
    assert not clean.value.internal and clean.value.offset == 3
    for kind, name in (("index", "IndexError"), ("recursion", "RecursionError")):
        with pytest.raises(ParseError, match=f"internal parser error \\({name}") as converted:
            broken(kind)
        assert converted.value.internal and isinstance(converted.value.__cause__, (IndexError, RecursionError))


def test_cstring_at():
    table = b"\x00main\x00x\x00"
    assert cstring_at(table, 0, 100) == b""
    assert cstring_at(table, 1, 100) == b"main"
    assert cstring_at(table, 2, 100) == b"ain"
    assert cstring_at(b"", 0, 100) == b""
    with pytest.raises(ParseError, match="outside"):
        cstring_at(table, len(table), 100)
    with pytest.raises(ParseError, match="outside"):
        cstring_at(b"", 1, 100)
    with pytest.raises(ParseError, match="not NUL-terminated"):
        cstring_at(b"\x00abc", 1, 100)
    with pytest.raises(ParseError, match="longer than 2"):
        cstring_at(table, 1, 2)
