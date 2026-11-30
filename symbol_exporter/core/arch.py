"""Target descriptions: ELF machine number, class, byte order, flags and OS ABI."""

from __future__ import annotations

import re
from dataclasses import dataclass
from types import MappingProxyType

from .errors import ExportError

__all__ = [
    "EM_386",
    "EM_AARCH64",
    "EM_ARM",
    "EM_MIPS",
    "EM_MSP430",
    "EM_NONE",
    "EM_PPC",
    "EM_PPC64",
    "EM_RISCV",
    "EM_X86_64",
    "ArchSpec",
    "infer_arch",
    "resolve_arch",
    "riscv_flags",
    "supported_architectures",
    "with_elf_header",
]

# e_machine values (System V gABI / registered machine numbers)
EM_NONE = 0
EM_SPARC = 2
EM_386 = 3
EM_68K = 4
EM_MIPS = 8
EM_PPC = 20
EM_PPC64 = 21
EM_S390 = 22
EM_ARM = 40
EM_SH = 42
EM_SPARCV9 = 43
EM_TRICORE = 44
EM_H8_300 = 46
EM_IA_64 = 50
EM_X86_64 = 62
EM_AVR = 83
EM_V850 = 87
EM_M32R = 88
EM_MN10300 = 89
EM_ARC_COMPACT = 93
EM_XTENSA = 94
EM_MSP430 = 105
EM_ALTERA_NIOS2 = 113
EM_QDSP6 = 164
EM_8051 = 165
EM_RX = 173
EM_AARCH64 = 183
EM_ARC_COMPACT2 = 195
EM_RL78 = 197
EM_Z80 = 220
EM_RISCV = 243
EM_BPF = 247
EM_CSKY = 252
EM_LOONGARCH = 258

# e_flags values
EF_ARM_EABI_VER5 = 0x05000000
EF_ARM_BE8 = 0x00800000
EF_RISCV_RVC = 0x0001
EF_RISCV_FLOAT_ABI_SOFT = 0x0000
EF_RISCV_FLOAT_ABI_SINGLE = 0x0002
EF_RISCV_FLOAT_ABI_DOUBLE = 0x0004
EF_RISCV_FLOAT_ABI_QUAD = 0x0006
EF_RISCV_RVE = 0x0008
EF_PPC64_ABI_V2 = 0x0002


@dataclass(frozen=True, slots=True)
class ArchSpec:
    """How to encode an ELF file for one target.

    ``thumb_bit`` means function symbols carry the ARM Thumb marker in bit 0
    of their value.  ``osabi`` and ``abi_version`` are written to
    ``EI_OSABI``/``EI_ABIVERSION`` (0 unless copied from the analysed binary's
    own ELF header by :func:`with_elf_header`).
    """

    name: str
    machine: int
    bits: int
    little_endian: bool
    flags: int = 0
    thumb_bit: bool = False
    osabi: int = 0
    abi_version: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name or "\x00" in self.name or len(self.name) > 128:
            raise ExportError("architecture name must be a non-empty string of at most 128 characters")
        for field_name, value, high in (("machine", self.machine, 0xFFFF), ("flags", self.flags, 0xFFFFFFFF),
                                        ("osabi", self.osabi, 0xFF), ("abi_version", self.abi_version, 0xFF)):
            if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= high:
                raise ExportError(f"architecture {field_name} must be an integer in 0..{high:#x}")
        if self.bits not in (32, 64) or isinstance(self.bits, bool):
            raise ExportError("architecture bits must be 32 or 64")
        if not isinstance(self.little_endian, bool) or not isinstance(self.thumb_bit, bool):
            raise ExportError("little_endian and thumb_bit must be bools")

    @property
    def address_size(self) -> int:
        return self.bits // 8

    @property
    def max_address(self) -> int:
        return (1 << self.bits) - 1

    @property
    def byte_order(self) -> str:
        return "little" if self.little_endian else "big"


_ARM_LE = EF_ARM_EABI_VER5
_ARM_BE = EF_ARM_EABI_VER5 | EF_ARM_BE8
_RV_GC = EF_RISCV_RVC | EF_RISCV_FLOAT_ABI_DOUBLE

_KNOWN = MappingProxyType(
    {
        spec.name: spec
        for spec in (
            ArchSpec("x86", EM_386, 32, True),
            ArchSpec("x86_64", EM_X86_64, 64, True),
            ArchSpec("armv7", EM_ARM, 32, True, _ARM_LE, True),
            ArchSpec("thumb2", EM_ARM, 32, True, _ARM_LE, True),
            ArchSpec("armv7eb", EM_ARM, 32, False, _ARM_BE, True),
            ArchSpec("thumb2eb", EM_ARM, 32, False, _ARM_BE, True),
            ArchSpec("aarch64", EM_AARCH64, 64, True),
            ArchSpec("mips32", EM_MIPS, 32, False),
            ArchSpec("mipsel32", EM_MIPS, 32, True),
            ArchSpec("mips64", EM_MIPS, 64, False),
            ArchSpec("mipsel64", EM_MIPS, 64, True),
            ArchSpec("ppc", EM_PPC, 32, False),
            ArchSpec("ppc_le", EM_PPC, 32, True),
            ArchSpec("ppc64", EM_PPC64, 64, False),
            ArchSpec("ppc64_le", EM_PPC64, 64, True, EF_PPC64_ABI_V2),
            ArchSpec("rv32gc", EM_RISCV, 32, True, _RV_GC),
            ArchSpec("rv64gc", EM_RISCV, 64, True, _RV_GC),
            ArchSpec("msp430", EM_MSP430, 32, True),
        )
    }
)

_ALIASES = MappingProxyType(
    {
        "i386": "x86",
        "i686": "x86",
        "ia32": "x86",
        "amd64": "x86_64",
        "x64": "x86_64",
        "x86-64": "x86_64",
        "arm": "armv7",
        "armel": "armv7",
        "armeb": "armv7eb",
        "thumb": "thumb2",
        "arm64": "aarch64",
        "mips": "mips32",
        "mipsel": "mipsel32",
        "powerpc": "ppc",
        "powerpc64": "ppc64",
        "ppc64le": "ppc64_le",
        "riscv32": "rv32gc",
        "riscv64": "rv64gc",
    }
)

#: ``(name prefixes, machine, machine for 64-bit targets)`` of the families :func:`infer_arch` recognises.
FAMILIES = (
    (("x86_64", "x86-64", "amd64", "x64"), EM_X86_64, EM_X86_64),
    (("x86", "i386", "i486", "i586", "i686"), EM_386, EM_X86_64),
    (("aarch64", "arm64"), EM_AARCH64, EM_AARCH64),
    (("ppc", "powerpc"), EM_PPC, EM_PPC64),
    (("rv32", "rv64", "rv128", "riscv"), EM_RISCV, EM_RISCV),
    (("msp430",), EM_MSP430, EM_MSP430),
    (("sh4", "sh3", "sh2", "superh"), EM_SH, EM_SH),
    (("m68k", "68k", "m680", "coldfire"), EM_68K, EM_68K),
    (("xtensa",), EM_XTENSA, EM_XTENSA),
    (("avr",), EM_AVR, EM_AVR),
    (("tricore",), EM_TRICORE, EM_TRICORE),
    (("nios2",), EM_ALTERA_NIOS2, EM_ALTERA_NIOS2),
    (("sparc",), EM_SPARC, EM_SPARCV9),
    (("loongarch",), EM_LOONGARCH, EM_LOONGARCH),
    (("hexagon", "qdsp6"), EM_QDSP6, EM_QDSP6),
    (("arcv2", "archs", "arc64"), EM_ARC_COMPACT2, EM_ARC_COMPACT2),
    (("arc",), EM_ARC_COMPACT, EM_ARC_COMPACT2),
    (("s390", "systemz"), EM_S390, EM_S390),
    (("ia64",), EM_IA_64, EM_IA_64),
    (("v850",), EM_V850, EM_V850),
    (("m32r",), EM_M32R, EM_M32R),
    (("mn10300", "am33"), EM_MN10300, EM_MN10300),
    (("h8300", "h8s"), EM_H8_300, EM_H8_300),
    (("8051", "mcs51"), EM_8051, EM_8051),
    (("rl78",), EM_RL78, EM_RL78),
    (("rx",), EM_RX, EM_RX),
    (("z80",), EM_Z80, EM_Z80),
    (("bpf", "ebpf"), EM_BPF, EM_BPF),
    (("csky",), EM_CSKY, EM_CSKY),
)

_RISCV_RE = re.compile(r"rv(?:32|64|128)([ieg])([a-z0-9_]*)")


def supported_architectures() -> tuple[str, ...]:
    """Names accepted by :func:`resolve_arch` (aliases excluded), sorted."""
    return tuple(sorted(_KNOWN))


def resolve_arch(arch: str | ArchSpec) -> ArchSpec:
    """Return the :class:`ArchSpec` for a Binary Ninja architecture name or alias."""
    if isinstance(arch, ArchSpec):
        return arch
    if not isinstance(arch, str):
        raise ExportError(f"architecture must be a name or ArchSpec, not {type(arch).__name__}")
    key = arch.strip().lower()
    spec = _KNOWN.get(_ALIASES.get(key, key))
    if spec is None:
        shown = arch if len(arch) <= 40 else arch[:40] + "..."
        raise ExportError(f"unsupported architecture {shown!r}; known: {', '.join(supported_architectures())}")
    return spec


def riscv_flags(name: object) -> int | None:
    """RISC-V ``e_flags`` for an ISA string such as ``rv64gc`` or ``rv32imac`` (``None`` if there is none).

    ``c`` selects ``EF_RISCV_RVC``; the float ABI follows the widest floating
    point extension (``q`` quad, ``d``/``g`` double, ``f`` single, otherwise
    soft float); an ``rv32e``/``rv64e`` base sets ``EF_RISCV_RVE``.
    """
    match = _RISCV_RE.search(name.lower()) if isinstance(name, str) else None
    if match is None:
        return None
    base = match.group(1)
    extensions = base + match.group(2).split("_", 1)[0]
    flags = EF_RISCV_RVE if base == "e" else 0
    if "c" in extensions:
        flags |= EF_RISCV_RVC
    if "q" in extensions:
        flags |= EF_RISCV_FLOAT_ABI_QUAD
    elif "d" in extensions or "g" in extensions:
        flags |= EF_RISCV_FLOAT_ABI_DOUBLE
    elif "f" in extensions:
        flags |= EF_RISCV_FLOAT_ABI_SINGLE
    return flags


def infer_arch(name: str, address_size: int, little_endian: bool, platform: str = "") -> ArchSpec:
    """Best-effort :class:`ArchSpec` for any architecture.

    Known names resolve exactly.  Otherwise the ELF machine is guessed from
    the name's family prefix (see :data:`FAMILIES`, plus ``*mips*`` and
    ``arm*``/``thumb*``) and the class and byte order come from
    ``address_size`` and ``little_endian``; unknown families get ``EM_NONE``.
    For RISC-V the ``RVC`` and float-ABI flags follow the ISA string in the
    architecture name, else in the ``platform`` name (``rv32imc`` is soft
    float).
    """
    if isinstance(address_size, bool) or not isinstance(address_size, int) or not 1 <= address_size <= 8:
        raise ExportError(f"unsupported address size {address_size!r}")
    label = name.strip().replace("\x00", "")[:128] if isinstance(name, str) else ""
    label = label or "unknown"
    try:
        spec = resolve_arch(label)
    except ExportError:
        spec = None
    if spec is not None:
        platform_flags = riscv_flags(platform) if spec.machine == EM_RISCV else None
        if platform_flags is not None and platform_flags != spec.flags:
            return ArchSpec(spec.name, spec.machine, spec.bits, spec.little_endian, platform_flags)
        return spec
    bits = 64 if address_size > 4 else 32
    little = bool(little_endian)
    lowered = label.strip().lower()
    machine = EM_NONE
    flags = 0
    thumb = False
    if lowered.startswith(("arm", "thumb")) and not lowered.startswith("arm64") and bits == 32:
        machine, flags, thumb = EM_ARM, (_ARM_LE if little else _ARM_BE), True
    elif "mips" in lowered or lowered.startswith("r5900"):
        machine = EM_MIPS
    else:
        for prefixes, narrow, wide in FAMILIES:
            if lowered.startswith(prefixes):
                machine = wide if bits == 64 else narrow
                break
    if machine == EM_RISCV:
        own = riscv_flags(lowered)
        flags = own if own is not None else (riscv_flags(platform) or 0)
    return ArchSpec(label, machine, bits, little, flags, thumb)


def with_elf_header(spec: ArchSpec, *, machine: int, flags: int, osabi: int = 0, abi_version: int = 0) -> ArchSpec:
    """``spec`` with the machine, flags and OS ABI copied from the analysed binary's ELF header."""
    return ArchSpec(spec.name, machine, spec.bits, spec.little_endian, flags, machine == EM_ARM, osabi, abi_version)
