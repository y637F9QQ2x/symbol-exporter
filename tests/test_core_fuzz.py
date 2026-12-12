"""Seeded fuzzing of every parser plus property-based round trips of every writer.

Each parser gets at least 2000 mutated or random inputs from
``random.Random(42)``.  A parser may return a result or raise
:class:`ParseError`; any other exception fails the test, and so does a
``ParseError`` flagged ``internal`` (which :func:`guard_parser` sets when it had
to convert an unexpected low-level exception).
"""

from __future__ import annotations

import dataclasses
import random

import pytest

from symbol_exporter.core.arch import resolve_arch, supported_architectures
from symbol_exporter.core.byte_reader import ByteReader, decode_sleb128, decode_uleb128, encode_sleb128, encode_uleb128
from symbol_exporter.core.dwarf_reader import parse_abbrev_table, parse_debug_info, summarize_units
from symbol_exporter.core.dwarf_writer import debug_sections, write_dwarf
from symbol_exporter.core.elf_reader import read_elf, symbols_from_elf
from symbol_exporter.core.elf_writer import write_elf_symtab
from symbol_exporter.core.errors import ParseError
from symbol_exporter.core.layout import plan_sections
from symbol_exporter.core.map_writer import map_name, parse_linker_map, symbols_from_map, write_linker_map
from symbol_exporter.core.models import (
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
from symbol_exporter.core.script_gen import check_script, gdb_script, lldb_script, tokenize, verification_symbols
from symbol_exporter.core.symbol_reader import read_symbol_file

SEED = 42
ITERATIONS = 2000

INTERESTING_BYTES = (0x00, 0x01, 0x7F, 0x80, 0xFF)
INTERESTING_INTS = (0, 1, 2, 3, 0x7F, 0x80, 0xFF, 0x100, 0x7FFF, 0x8000, 0xFFFF, 0x10000, 0x7FFFFFFF, 0x80000000,
                    0xFFFFFFF0, 0xFFFFFFFF, 0x100000000, 0x7FFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFF)


def mutate(rng: random.Random, data: bytes, hot: tuple[tuple[int, int], ...] = (), in_place: float = 0.5) -> bytes:
    """Apply 1-4 random mutations, preferring the ``hot`` byte ranges.

    With probability ``in_place`` only length-preserving mutations are used, so
    offsets and lengths stay consistent and the parser gets past its headers.
    """
    buf = bytearray(data)
    keep_length = rng.random() < in_place
    for _ in range(rng.randint(1, 4)):
        if not buf:
            buf += bytes(rng.randrange(256) for _ in range(rng.randint(1, 8)))
            continue
        regions = [(low, min(high, len(buf))) for low, high in hot if low < min(high, len(buf))]
        if regions and rng.random() < 0.6:
            low, high = rng.choice(regions)
            pos = rng.randrange(low, high)
        else:
            pos = rng.randrange(len(buf))
        choice = rng.randrange(4) if keep_length else rng.randrange(8)
        if choice == 0:
            buf[pos] ^= 1 << rng.randrange(8)
        elif choice == 1:
            buf[pos] = rng.randrange(256)
        elif choice == 2:
            buf[pos] = rng.choice(INTERESTING_BYTES)
        elif choice == 3:
            width = rng.choice((1, 2, 4, 8))
            value = rng.choice(INTERESTING_INTS) & ((1 << (8 * width)) - 1)
            raw = value.to_bytes(width, rng.choice(("little", "big")))
            if keep_length:
                raw = raw[:len(buf) - pos]
            buf[pos:pos + len(raw)] = raw
        elif choice == 4:
            del buf[rng.randrange(len(buf)):]
        elif choice == 5:
            buf[pos:pos] = bytes(rng.randrange(256) for _ in range(rng.randint(1, 16)))
        elif choice == 6:
            del buf[pos:pos + rng.randint(1, 32)]
        else:
            start = rng.randrange(len(buf))
            buf[pos:pos] = buf[start:start + rng.randint(1, 32)]
    return bytes(buf)


def outcome(function, *args, **kwargs):
    """Run a parser; return its result, or None for a clean ParseError."""
    try:
        return function(*args, **kwargs)
    except ParseError as exc:
        assert not exc.internal, f"internal parser error: {exc}"
        return None


# -- corpus ------------------------------------------------------------------------------------

CORPUS_TYPES = [
    TypeInfo("int", 4, TypeEncoding.SIGNED),
    TypeInfo("char", 1, TypeEncoding.SIGNED_CHAR),
    TypeInfo("char*", 8, TypeEncoding.POINTER, "char"),
    TypeInfo("void*", 4, TypeEncoding.POINTER),
    TypeInfo("double", 8, TypeEncoding.FLOAT),
    TypeInfo("struct node", 16, TypeEncoding.STRUCT, members=(Member("next", 0, "struct node*"),
                                                             Member("bits", 8, "int", 64, 3))),
    TypeInfo("struct node*", 8, TypeEncoding.POINTER, "struct node"),
    TypeInfo("enum mode", 4, TypeEncoding.ENUM, "int", enumerators=(Enumerator("A", -1), Enumerator("B", 2))),
    TypeInfo("int[3]", 12, TypeEncoding.ARRAY, "int", count=3),
    TypeInfo("int(char*, ...)", 0, TypeEncoding.FUNCTION, "int", params=("char*",), variadic=True),
    TypeInfo("node_t", 0, TypeEncoding.TYPEDEF, "struct node"),
    TypeInfo("int const", 0, TypeEncoding.CONST, "int"),
]
CORPUS_SYMBOLS = [
    Symbol("main", 0x1000, 0x40, SymbolKind.FUNC, "int", params=(Parameter("argc", "int"),)),
    Symbol("parse", 0x1040, 0x80, SymbolKind.FUNC, "char*", variadic=True, params=(Parameter(None, "char*"),)),
    Symbol("noop", 0x10C0, 0, SymbolKind.FUNC, binding=SymbolBinding.LOCAL),
    Symbol("split", 0x1200, 0x10, SymbolKind.FUNC, ranges=((0x1200, 0x1210), (0x3000, 0x3020))),
    Symbol("_ZN1n1fEv", 0x1300, 8, SymbolKind.FUNC, scope=("n",), debug_name="f", linkage_name="_ZN1n1fEv"),
    Symbol("table", 0x4000, 0x20, SymbolKind.OBJECT, "void*"),
    Symbol("ratio", 0x4020, 8, SymbolKind.OBJECT, "double"),
    Symbol("raw", 0x4030, 0, SymbolKind.OBJECT),
    Symbol("head", 0x4040, 16, SymbolKind.OBJECT, "node_t"),
    Symbol("mode", 0x4050, 4, SymbolKind.OBJECT, "enum mode"),
    Symbol("triple", 0x4060, 12, SymbolKind.OBJECT, "int[3]"),
]
CORPUS_ARCHES = ("x86_64", "x86", "mips32", "ppc64", "thumb2", "aarch64")


def elf_corpus() -> list[tuple[bytes, tuple[tuple[int, int], ...]]]:
    items = []
    for arch in CORPUS_ARCHES:
        for data in (write_elf_symtab(CORPUS_SYMBOLS, arch, 0x10000),
                     write_dwarf(CORPUS_SYMBOLS, CORPUS_TYPES, arch, 0x10000)):
            image = read_elf(data)
            hot = [(0, 64), (image.header.e_shoff, len(data))]
            for section in image.sections:
                if section.name in (".debug_info", ".debug_abbrev", ".debug_str", ".debug_ranges", ".symtab"):
                    hot.append((section.offset, section.offset + section.size))
            items.append((data, tuple(hot)))
    return items


# -- parsers -------------------------------------------------------------------------------------------


def test_fuzz_read_elf():
    rng = random.Random(SEED)
    corpus = elf_corpus()
    parsed = 0
    for _ in range(ITERATIONS + 500):
        data, hot = rng.choice(corpus)
        sample = mutate(rng, data, hot) if rng.random() < 0.95 else bytes(rng.randrange(256)
                                                                           for _ in range(rng.randint(0, 200)))
        image = outcome(read_elf, sample)
        if image is None:
            continue
        parsed += 1
        assert all(len(section.data) <= len(sample) for section in image.sections)
        assert len(image.symbols) <= len(sample)
        symbols_from_elf(image)
    assert parsed > 100  # the mutations must also exercise the success paths


def test_fuzz_read_symbol_file():
    rng = random.Random(SEED)
    corpus = [item for index, item in enumerate(elf_corpus()) if index % 2]  # the DWARF-carrying files
    for _ in range(ITERATIONS + 500):
        data, hot = rng.choice(corpus)
        result = outcome(read_symbol_file, mutate(rng, data, hot), rng.choice((0, 0x10000)))
        if result is not None:
            assert all(isinstance(symbol, Symbol) for symbol in result.symbols)
            names = {info.name for info in result.types}
            assert all(symbol.type_name is None or symbol.type_name in names for symbol in result.symbols)


def test_fuzz_abbrev_table():
    rng = random.Random(SEED)
    seeds = [debug_sections(CORPUS_SYMBOLS, CORPUS_TYPES, arch, 0x10000).abbrev for arch in ("x86", "x86_64")]
    for _ in range(ITERATIONS + 1000):
        if rng.random() < 0.2:
            sample = bytes(rng.randrange(256) for _ in range(rng.randint(0, 64)))
        else:
            sample = mutate(rng, rng.choice(seeds))
        table = outcome(parse_abbrev_table, sample, rng.choice((0, 0, rng.randint(0, 8))))
        if table is not None:
            assert all(code > 0 and decl.tag > 0 for code, decl in table.items())


def test_fuzz_debug_info():
    rng = random.Random(SEED)
    seeds = []
    for arch in ("x86_64", "mips32", "x86"):
        debug = debug_sections(CORPUS_SYMBOLS, CORPUS_TYPES, arch, 0x10000)
        seeds.append((debug.abbrev, debug.info, debug.strings, debug.ranges, resolve_arch(arch).little_endian))
    successes = 0
    for _ in range(ITERATIONS + 1000):
        abbrev, info, strings, ranges, little = rng.choice(seeds)
        choice = rng.random()
        if choice < 0.7:
            info = mutate(rng, info)
        elif choice < 0.8:
            abbrev = mutate(rng, abbrev)
        elif choice < 0.9:
            ranges = mutate(rng, ranges)
        else:
            strings = mutate(rng, strings)
        strings = rng.choice((None, b"", b"\x00name\x00", strings, strings))
        units = outcome(parse_debug_info, info, abbrev, little_endian=little, debug_str=strings)
        if units is not None:
            successes += 1
            summary = outcome(summarize_units, units, ranges=rng.choice((None, ranges)))
            if summary is not None:
                assert all(isinstance(info_, TypeInfo) for info_ in summary.types)
                names = {info_.name for info_ in summary.types}
                assert all(ref in names for info_ in summary.types for ref in info_.references()
                           if info_.encoding in (TypeEncoding.ARRAY, TypeEncoding.FUNCTION))
    assert successes > 100


def test_fuzz_leb128():
    rng = random.Random(SEED)
    for _ in range(ITERATIONS * 3):
        sample = bytes(rng.choice((rng.randrange(256), 0x80, 0xFF, 0x7F, 0x00)) for _ in range(rng.randint(0, 12)))
        offset = rng.randint(0, 2)
        for decoder, encoder in ((decode_uleb128, encode_uleb128), (decode_sleb128, encode_sleb128)):
            decoded = outcome(decoder, sample, offset)
            if decoded is not None:
                value, end = decoded
                assert offset < end <= len(sample)
                assert decoder(encoder(value)) == (value, len(encoder(value)))


def test_fuzz_byte_reader_operations():
    rng = random.Random(SEED)
    for _ in range(ITERATIONS):
        data = bytes(rng.randrange(256) for _ in range(rng.randint(0, 48)))
        reader = outcome(ByteReader, data, rng.randint(0, 50), rng.choice((None, rng.randint(-2, 50))),
                         little_endian=rng.random() < 0.5)
        if reader is None:
            continue
        for _ in range(rng.randint(1, 12)):
            operation = rng.randrange(11)
            if operation == 0:
                outcome(reader.u8)
            elif operation == 1:
                outcome(reader.uint, rng.randint(-1, 17))
            elif operation == 2:
                outcome(reader.uleb128)
            elif operation == 3:
                outcome(reader.sleb128)
            elif operation == 4:
                outcome(reader.cstring, rng.randint(0, 20))
            elif operation == 5:
                outcome(reader.read, rng.randint(-1, 20))
            elif operation == 6:
                outcome(reader.skip, rng.randint(-1, 20))
            elif operation == 7:
                outcome(reader.seek, rng.randint(-5, 60))
            elif operation == 8:
                sub = outcome(reader.sub, rng.randint(-5, 60), rng.randint(-5, 60))
                if sub is not None:
                    assert reader.start <= sub.start <= sub.end <= reader.end
            elif operation == 9:
                outcome(reader.peek, rng.randint(-1, 20))
            else:
                outcome(reader.sint, rng.randint(1, 8))
            assert reader.start <= reader.pos <= reader.end


MAP_ALPHABET = "0123456789abcdefABCDEF:H f\t\r\n\x00x.$?@_ \u00e9\u2028" + "Publics by Value Start Length Name Class"


def mutate_text(rng: random.Random, text: str) -> str:
    chars = list(text)
    for _ in range(rng.randint(1, 6)):
        if not chars:
            chars.append(rng.choice(MAP_ALPHABET))
            continue
        pos = rng.randrange(len(chars))
        choice = rng.randrange(6)
        if choice == 0:
            chars[pos] = rng.choice(MAP_ALPHABET)
        elif choice == 1:
            chars[pos:pos] = [rng.choice(MAP_ALPHABET) for _ in range(rng.randint(1, 10))]
        elif choice == 2:
            del chars[pos:pos + rng.randint(1, 20)]
        elif choice == 3:
            del chars[pos:]
        elif choice == 4:
            start = rng.randrange(len(chars))
            chars[pos:pos] = chars[start:start + rng.randint(1, 80)]
        else:
            lines = "".join(chars).split("\n")
            rng.shuffle(lines)
            chars = list("\n".join(lines))
    return "".join(chars)


def test_fuzz_linker_map():
    rng = random.Random(SEED)
    seeds = [write_linker_map(CORPUS_SYMBOLS, 0x140000000), write_linker_map(CORPUS_SYMBOLS, 0x400000, bits=32)]
    recovered = 0
    for _ in range(ITERATIONS + 500):
        text = mutate_text(rng, rng.choice(seeds))
        sample = text.encode("utf-8", "surrogatepass") if rng.random() < 0.2 else text
        if isinstance(sample, bytes) and rng.random() < 0.5:
            sample = mutate(rng, sample)
        parsed = outcome(parse_linker_map, sample)
        if parsed is not None:
            symbols = symbols_from_map(parsed)
            recovered += bool(symbols)
    assert recovered > 100


def test_fuzz_script_checker():
    rng = random.Random(SEED)
    seeds = [(gdb_script(CORPUS_SYMBOLS, 0x555555554000, symbol_file=r"C:\sym files\a.elf"), "gdb"),
             (lldb_script(CORPUS_SYMBOLS, 0x555555554000, symbol_file='/tmp/q"uote.elf'), "lldb")]
    for _ in range(ITERATIONS + 500):
        text, dialect = rng.choice(seeds)
        mutated = mutate_text(rng, text) + rng.choice(("", "\\", '"', "'", "`"))
        dialect = dialect if rng.random() < 0.9 else ("lldb" if dialect == "gdb" else "gdb")
        checked = outcome(check_script, mutated, dialect)
        if checked is not None:
            assert all(0 <= address < 1 << 64 for address in checked.addresses)
        line = mutated.split("\n")[rng.randrange(len(mutated.split("\n")))]
        words = outcome(tokenize, line, dialect)
        assert words is None or all(isinstance(word, str) for word in words)


# -- writers: property-based round trips -----------------------------------------------------------------

NAME_ALPHABET = "abcxyzABCXYZ0189_$.@?<>:~ \t\"'\\`#\u00e9\u00df\u5165\u53e3\U0001f600\u202e\n"
TYPE_POOL = [
    TypeInfo("int", 4, TypeEncoding.SIGNED),
    TypeInfo("unsigned long", 8, TypeEncoding.UNSIGNED),
    TypeInfo("char", 1, TypeEncoding.SIGNED_CHAR),
    TypeInfo("bool", 1, TypeEncoding.BOOLEAN),
    TypeInfo("float", 4, TypeEncoding.FLOAT),
    TypeInfo("char16_t", 2, TypeEncoding.UTF),
    TypeInfo("char*", 8, TypeEncoding.POINTER, "char"),
    TypeInfo("char**", 8, TypeEncoding.POINTER, "char*"),
    TypeInfo("void*", 8, TypeEncoding.POINTER),
    TypeInfo("ghost*", 4, TypeEncoding.POINTER, "ghost"),
    # A function type whose parameter types sort (and are written) after it, one of them a pointer to the other.
    TypeInfo("int*", 8, TypeEncoding.POINTER, "int"),
    TypeInfo("int**", 8, TypeEncoding.POINTER, "int*"),
    TypeInfo("int(int*, int**)", 0, TypeEncoding.FUNCTION, "int", params=("int*", "int**")),
    TypeInfo("int(int*, int**)*", 8, TypeEncoding.POINTER, "int(int*, int**)"),
    TypeInfo("char(char**, ...)", 0, TypeEncoding.FUNCTION, "char", params=("char**",), variadic=True),
]
PATH_ALPHABET = "abc XYZ019_-./\\\"'$#~\u00e9\u5165"


def random_name(rng: random.Random) -> str:
    return "".join(rng.choice(NAME_ALPHABET) for _ in range(rng.randint(1, 12)))


def random_case(rng: random.Random):
    arch = rng.choice(supported_architectures())
    spec = resolve_arch(arch)
    span = 1 << 24
    base = rng.randrange(0, (1 << spec.bits) - span, 0x1000) if rng.random() < 0.8 else 0
    types = [info for info in TYPE_POOL if rng.random() < 0.6]
    type_names = [info.name for info in types] + ["missing_t"]
    symbols = []
    for _ in range(rng.randint(0, 12)):
        kind = rng.choice((SymbolKind.FUNC, SymbolKind.OBJECT))
        addr = rng.randrange(0, span // 2)
        if kind is SymbolKind.FUNC and spec.thumb_bit:
            addr &= ~1
        size = rng.choice((0, 1, 2, 4, 16, rng.randrange(0, 0x10000)))
        type_name = rng.choice(type_names) if rng.random() < 0.7 else None
        thumb = kind is SymbolKind.FUNC and spec.thumb_bit and rng.random() < 0.5
        symbols.append(Symbol(random_name(rng), addr, size, kind, type_name, thumb))
    if symbols and rng.random() < 0.2:
        symbols.append(rng.choice(symbols))  # exact duplicate
    return arch, spec, base, symbols, types


def emitted_names(types):
    """Names of the types the DWARF writer emits: those whose array element and parameter types exist."""
    names = {info.name for info in types}
    changed = True
    while changed:
        changed = False
        for info in types:
            hard = ([info.target] if info.encoding is TypeEncoding.ARRAY else []) + list(info.params)
            if info.name in names and any(name not in names for name in hard):
                names.discard(info.name)
                changed = True
    return names


def expected_types(types):
    names = emitted_names(types)
    return normalize_types(
        dataclasses.replace(info, target=info.target if info.target in names else None) for info in types
        if info.name in names)


def expected_symbols(symbols, types):
    names = emitted_names(types)
    return tuple(dataclasses.replace(symbol, type_name=symbol.type_name if symbol.type_name in names else None)
                 for symbol in normalize_symbols(symbols))


def test_round_trip_property_elf_dwarf_map_and_scripts():
    rng = random.Random(SEED)
    for _ in range(ITERATIONS):
        arch, spec, base, symbols, types = random_case(rng)
        with_dwarf = read_symbol_file(write_dwarf(symbols, types, arch, base), base)
        assert with_dwarf.symbols == expected_symbols(symbols, types)
        assert with_dwarf.types == expected_types(types)
        plain = read_symbol_file(write_elf_symtab(symbols, arch, base), base)
        assert plain.symbols == tuple(dataclasses.replace(s, type_name=None) for s in normalize_symbols(symbols))
        mapped = symbols_from_map(parse_linker_map(write_linker_map(symbols, base, bits=spec.bits)))
        assert mapped == normalize_symbols(Symbol(map_name(s.name), s.addr, 0, s.kind)
                                           for s in normalize_symbols(symbols))
        runtime = rng.randrange(0, 1 << 47, 0x1000)
        path = "".join(rng.choice(PATH_ALPHABET) for _ in range(rng.randint(1, 30))) + "x.elf"
        limit = rng.randint(0, 20)
        layout = plan_sections(normalize_symbols(symbols)) if symbols else ()
        text = next((item for item in layout if item.name == ".text"), layout[0] if layout else None)
        chosen = verification_symbols(normalize_symbols(symbols), layout, limit)
        eligible = [s for s in normalize_symbols(symbols) if s.kind is not SymbolKind.LABEL]
        addresses = {s.addr for s in eligible}
        assert len(chosen) == min(limit, len(addresses)) and all(s in eligible for s in chosen)
        assert [s.addr for s in chosen] == sorted({s.addr for s in chosen})  # distinct, in address order
        function_addresses = {s.addr for s in eligible if s.kind is SymbolKind.FUNC and not s.symtab_only}
        assert sum(s.addr in function_addresses for s in chosen) == min(len(chosen), len(function_addresses))
        lookups = tuple(runtime + s.addr for s in chosen)
        for generator, dialect in ((gdb_script, "gdb"), (lldb_script, "lldb")):
            check = check_script(generator(symbols, runtime, symbol_file=path, verify_limit=limit), dialect)
            if not layout:
                assert check.addresses == () and check.commands == ()
                continue
            assert check.symbol_files[0] == ("./" + path if path.startswith("-") else path)
            if dialect == "gdb":
                assert check.addresses == (runtime + text.start,) + lookups
                assert check.sections == tuple((item.name, runtime + item.start) for item in layout
                                               if item is not text or item.name != ".text")
                assert check.variables == (("$sym_base", runtime),)
            else:
                assert check.addresses == (0,) + lookups  # --slide 0: the file is at the runtime addresses


@pytest.mark.parametrize("arch", ["x86_64", "armv7eb"])
def test_writers_are_deterministic_under_permutation(arch):
    rng = random.Random(SEED)
    for _ in range(50):
        _, _, base, symbols, types = random_case(rng)
        spec = resolve_arch(arch)
        symbols = [dataclasses.replace(s, thumb=False, addr=s.addr & ~1) for s in symbols]
        base = (base % (1 << (spec.bits - 1))) & ~0xFFF
        shuffled = list(symbols)
        rng.shuffle(shuffled)
        assert write_dwarf(symbols, types, arch, base) == write_dwarf(shuffled, list(reversed(types)), arch, base)
        assert write_linker_map(symbols, base, bits=spec.bits) == write_linker_map(shuffled, base, bits=spec.bits)
