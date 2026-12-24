"""Minimal stand-in for the Binary Ninja Python API, used only by the tests.

Only the names Symbol Exporter (and its tests) touch exist here.  This
stand-in was written for this repository and contains no Binary Ninja code:
it mirrors only the public interface (class, function and parameter names
and enum values) of the Binary Ninja Python API, which Vector 35 publishes
under the MIT license in binaryninja-api, so that the plugin can be tested
without Binary Ninja.  ``tests/test_api_conformance.py`` checks that
interface against a local installation when one is available.  State the
tests inspect (registered commands, settings, log lines, prompts, started
tasks) is recorded on module-level lists and classes; :func:`_reset` clears it.
"""

from __future__ import annotations

import contextlib
import copy
import enum
import json
import sys
import types as _types
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

__version__ = "5.2.0-fake"
IS_FAKE = True

# ---------------------------------------------------------------------------
# logging
# ---------------------------------------------------------------------------

LOG: List[Tuple[str, str]] = []


def log_debug(text: Any, logger: str = "") -> None:
    LOG.append(("debug", str(text)))


def log_info(text: Any, logger: str = "") -> None:
    LOG.append(("info", str(text)))


def log_warn(text: Any, logger: str = "") -> None:
    LOG.append(("warn", str(text)))


def log_error(text: Any, logger: str = "") -> None:
    LOG.append(("error", str(text)))


# ---------------------------------------------------------------------------
# enums: the members used here, with the numeric values of the public API (binaryninja.enums)
# ---------------------------------------------------------------------------


class Endianness(enum.IntEnum):
    LittleEndian = 0
    BigEndian = 1


class SymbolType(enum.IntEnum):
    FunctionSymbol = 0
    ImportAddressSymbol = 1
    ImportedFunctionSymbol = 2
    DataSymbol = 3
    ImportedDataSymbol = 4
    ExternalSymbol = 5
    LibraryFunctionSymbol = 6
    SymbolicFunctionSymbol = 7
    LocalLabelSymbol = 8


class SymbolBinding(enum.IntEnum):
    NoBinding = 0
    LocalBinding = 1
    GlobalBinding = 2
    WeakBinding = 3


class TypeClass(enum.IntEnum):
    VoidTypeClass = 0
    BoolTypeClass = 1
    IntegerTypeClass = 2
    FloatTypeClass = 3
    StructureTypeClass = 4
    EnumerationTypeClass = 5
    PointerTypeClass = 6
    ArrayTypeClass = 7
    FunctionTypeClass = 8
    VarArgsTypeClass = 9
    ValueTypeClass = 10
    NamedTypeReferenceClass = 11
    WideCharTypeClass = 12
    FragmentTypeClass = 13


class HighlightStandardColor(enum.IntEnum):
    NoHighlightColor = 0
    BlueHighlightColor = 1
    GreenHighlightColor = 2
    CyanHighlightColor = 3
    RedHighlightColor = 4
    MagentaHighlightColor = 5
    YellowHighlightColor = 6
    OrangeHighlightColor = 7
    WhiteHighlightColor = 8
    BlackHighlightColor = 9


class MessageBoxButtonSet(enum.IntEnum):
    OKButtonSet = 0
    YesNoButtonSet = 1
    YesNoCancelButtonSet = 2


class MessageBoxIcon(enum.IntEnum):
    InformationIcon = 0
    QuestionIcon = 1
    WarningIcon = 2
    ErrorIcon = 3


class MessageBoxButtonResult(enum.IntEnum):
    NoButton = 0
    YesButton = 1
    OKButton = 2
    CancelButton = 3


class SegmentFlag(enum.IntFlag):
    SegmentExecutable = 1
    SegmentWritable = 2
    SegmentReadable = 4
    SegmentContainsData = 8
    SegmentContainsCode = 16
    SegmentDenyWrite = 32
    SegmentDenyExecute = 64


class SectionSemantics(enum.IntEnum):
    DefaultSectionSemantics = 0
    ReadOnlyCodeSectionSemantics = 1
    ReadOnlyDataSectionSemantics = 2
    ReadWriteDataSectionSemantics = 3
    ExternalSectionSemantics = 4


class SettingsScope(enum.IntFlag):
    SettingsInvalidScope = 0
    SettingsAutoScope = 1
    SettingsDefaultScope = 2
    SettingsUserScope = 4
    SettingsProjectScope = 8
    SettingsResourceScope = 16


class AnalysisState(enum.IntEnum):
    InitialState = 0
    HoldState = 1
    IdleState = 2
    DiscoveryState = 3
    DisassembleState = 4
    AnalyzeState = 5
    ExtendedAnalyzeState = 6


class NamedTypeReferenceClass(enum.IntEnum):
    UnknownNamedTypeClass = 0
    TypedefNamedTypeClass = 1
    ClassNamedTypeClass = 2
    StructNamedTypeClass = 3
    UnionNamedTypeClass = 4
    EnumNamedTypeClass = 5


class StructureVariant(enum.IntEnum):
    ClassStructureType = 0
    StructStructureType = 1
    UnionStructureType = 2


class MemberAccess(enum.IntEnum):
    NoAccess = 0
    PrivateAccess = 1
    ProtectedAccess = 2
    PublicAccess = 3


class MemberScope(enum.IntEnum):
    NoScope = 0
    StaticScope = 1
    VirtualScope = 2
    ThunkScope = 3
    FriendScope = 4


# ---------------------------------------------------------------------------
# settings
# ---------------------------------------------------------------------------

_SETTING_TYPES = {"array": list, "boolean": bool, "number": (int, float), "string": str, "object": dict}
_ALLOWED_PROPERTIES = {
    "title", "type", "sorted", "isSerialized", "enum", "enumDescriptions", "minValue", "maxValue",
    "precision", "default", "aliases", "description", "ignore", "message", "readOnly", "optional",
    "hidden", "requiresRestart", "uiSelectionAction",
}
_SCOPE_NAMES = {"SettingsDefaultScope", "SettingsUserScope", "SettingsProjectScope", "SettingsResourceScope"}


class Settings:
    """Dictionary-backed settings that validate registrations like the core schema.

    Like the real default ``Settings()`` instance, every instance shares one store.
    """

    groups: Dict[str, str] = {}
    schema: Dict[str, Dict[str, Any]] = {}
    values: Dict[str, Any] = {}
    rejected: List[Tuple[str, str]] = []

    def __init__(self, instance_id: str = "default", handle: Any = None) -> None:
        self._instance_id = instance_id

    def register_group(self, group: str, title: str) -> bool:
        Settings.groups[group] = title
        return True

    def register_setting(self, key: str, properties: str) -> bool:
        try:
            props = json.loads(properties)
        except ValueError:
            Settings.rejected.append((key, "invalid JSON"))
            return False
        problem = self._validate(key, props)
        if problem:
            Settings.rejected.append((key, problem))
            return False
        if key in Settings.schema:
            return False  # like Binary Ninja 6.0: a key is registered once; later calls return False
        Settings.schema[key] = props
        # "aliases" names deprecated keys.  As Binary Ninja 6.0 does, a value stored under one of them (a
        # settings file written by an earlier version) becomes the value of the new key, and the deprecated
        # key resolves to the new one.  A value the new key already has is kept.
        for alias in props.get("aliases", []):
            if alias in Settings.values:
                stored = Settings.values.pop(alias)
                Settings.values.setdefault(key, stored)
        return True

    @staticmethod
    def _validate(key: str, props: Any) -> Optional[str]:
        if not isinstance(props, dict):
            return "properties must be an object"
        if "." not in key or key.split(".", 1)[0] not in Settings.groups:
            return "unknown group"
        for required in ("title", "type", "description"):
            if not isinstance(props.get(required), str) or not props[required]:
                return f"missing {required}"
        if props["type"] not in _SETTING_TYPES:
            return "bad type"
        unknown = set(props) - _ALLOWED_PROPERTIES
        if unknown:
            return f"unknown properties {sorted(unknown)}"
        if "default" not in props:
            return "missing default"
        default = props["default"]
        expected = _SETTING_TYPES[props["type"]]
        if (isinstance(default, bool) and props["type"] != "boolean") or not isinstance(default, expected):
            return "default has the wrong type"
        if props["type"] == "number":
            low, high = props.get("minValue"), props.get("maxValue")
            if (low is not None and default < low) or (high is not None and default > high):
                return "default outside minValue/maxValue"
        for scope in props.get("ignore", []):
            if scope not in _SCOPE_NAMES:
                return f"bad ignore scope {scope}"
        aliases = props.get("aliases", [])
        if not isinstance(aliases, list) or not all(isinstance(alias, str) and "." in alias for alias in aliases):
            return "aliases must be an array of setting keys"
        if key in aliases:
            return "a key cannot be its own alias"
        return None

    @staticmethod
    def _canonical(key: str) -> str:
        """``key``, or the registered key that lists ``key`` among its aliases."""
        if key in Settings.schema:
            return key
        return next((name for name, props in Settings.schema.items() if key in props.get("aliases", [])), key)

    def contains(self, key: str) -> bool:
        return self._canonical(key) in Settings.schema

    def _get(self, key: str) -> Any:
        key = self._canonical(key)
        if key not in Settings.schema:
            raise KeyError(f"setting {key!r} is not registered")
        return Settings.values.get(key, Settings.schema[key].get("default"))

    def get_bool(self, key: str, resource: Any = None) -> bool:
        return bool(self._get(key))

    def get_integer(self, key: str, resource: Any = None) -> int:
        return int(self._get(key))

    def get_string(self, key: str, resource: Any = None) -> str:
        return str(self._get(key))

    def _set(self, key: str, value: Any) -> bool:
        key = self._canonical(key)
        if key not in Settings.schema:
            return False
        Settings.values[key] = value
        return True

    def set_bool(self, key: str, value: bool, resource: Any = None,
                 scope: SettingsScope = SettingsScope.SettingsAutoScope) -> bool:
        return self._set(key, bool(value))

    def set_integer(self, key: str, value: int, resource: Any = None,
                    scope: SettingsScope = SettingsScope.SettingsAutoScope) -> bool:
        return self._set(key, int(value))

    def set_string(self, key: str, value: str, resource: Any = None,
                   scope: SettingsScope = SettingsScope.SettingsAutoScope) -> bool:
        return self._set(key, str(value))

    @classmethod
    def _reset(cls) -> None:
        cls.groups = {}
        cls.schema = {}
        cls.values = {}
        cls.rejected = []


# ---------------------------------------------------------------------------
# plugin commands and background tasks
# ---------------------------------------------------------------------------


@dataclass
class RegisteredCommand:
    kind: str
    name: str
    description: str
    action: Callable[..., Any]
    is_valid: Optional[Callable[..., bool]]


class PluginCommand:
    registered: List[RegisteredCommand] = []

    @classmethod
    def _add(cls, kind: str, name: str, description: str, action: Callable[..., Any], is_valid: Any) -> None:
        if not callable(action) or (is_valid is not None and not callable(is_valid)):
            raise TypeError("action and is_valid must be callable")
        cls.registered.append(RegisteredCommand(kind, name, description, action, is_valid))

    @classmethod
    def register(cls, name: str, description: str, action: Callable[..., Any],
                 is_valid: Optional[Callable[..., bool]] = None) -> None:
        cls._add("view", name, description, action, is_valid)

    @classmethod
    def register_for_address(cls, name: str, description: str, action: Callable[..., Any],
                             is_valid: Optional[Callable[..., bool]] = None) -> None:
        cls._add("address", name, description, action, is_valid)

    @classmethod
    def register_for_function(cls, name: str, description: str, action: Callable[..., Any],
                              is_valid: Optional[Callable[..., bool]] = None) -> None:
        cls._add("function", name, description, action, is_valid)

    @classmethod
    def _reset(cls) -> None:
        cls.registered = []


class BackgroundTask:
    def __init__(self, initial_progress_text: str = "", can_cancel: bool = False, handle: Any = None) -> None:
        self._progress = initial_progress_text
        self._can_cancel = can_cancel
        self._cancelled = False
        self._finished = False

    @property
    def progress(self) -> str:
        return self._progress

    @progress.setter
    def progress(self, value: str) -> None:
        self._progress = str(value)

    @property
    def can_cancel(self) -> bool:
        return self._can_cancel

    @property
    def finished(self) -> bool:
        return self._finished

    def finish(self) -> None:
        self._finished = True

    @property
    def cancelled(self) -> bool:
        return self._cancelled

    def cancel(self) -> None:
        self._cancelled = True


class BackgroundTaskThread(BackgroundTask):
    """Runs ``run()`` synchronously inside ``start()`` (then ``finish()``, like the real thread)."""

    started: List["BackgroundTaskThread"] = []

    def __init__(self, initial_progress_text: str = "", can_cancel: bool = False) -> None:
        BackgroundTask.__init__(self, initial_progress_text, can_cancel)

    def run(self) -> None:
        pass

    def start(self) -> None:
        BackgroundTaskThread.started.append(self)
        try:
            self.run()
        finally:
            self.finish()

    def join(self, timeout: Optional[float] = None) -> None:
        pass


# ---------------------------------------------------------------------------
# interaction (scripted answers)
# ---------------------------------------------------------------------------

RESPONSES: Dict[str, List[Any]] = {}
PROMPTS: List[Tuple[str, str]] = []
MESSAGES: List[Tuple[str, str, Any]] = []
REPORTS: List[Tuple[str, str, str]] = []


def queue_response(kind: str, value: Any) -> None:
    """Queue the answer for the next prompt of ``kind`` (save_filename, directory, text_line...)."""
    RESPONSES.setdefault(kind, []).append(value)


def _answer(kind: str, prompt: str) -> Any:
    PROMPTS.append((kind, prompt))
    queue = RESPONSES.get(kind)
    return queue.pop(0) if queue else None


def get_text_line_input(prompt: str, title: str) -> Optional[bytes]:
    # The real API returns the raw ``c_char_p`` value, i.e. bytes.
    value = _answer("text_line", prompt)
    return value.encode("utf-8") if isinstance(value, str) else value


def get_int_input(prompt: str, title: str) -> Optional[int]:
    return _answer("int", prompt)


def get_address_input(prompt: str, title: str) -> Optional[int]:
    return _answer("address", prompt)


def get_save_filename_input(prompt: str, ext: str = "", default_name: str = "") -> Optional[str]:
    return _answer("save_filename", prompt)


def get_open_filename_input(prompt: str, ext: str = "") -> Optional[str]:
    return _answer("open_filename", prompt)


def get_directory_name_input(prompt: str, default_name: str = "") -> Optional[str]:
    return _answer("directory", prompt)


def show_message_box(title: str, text: str, buttons: Any = MessageBoxButtonSet.OKButtonSet,
                     icon: Any = MessageBoxIcon.InformationIcon) -> Any:
    """Records the box; answers with the next queued ``message_box`` response (default: OK)."""
    MESSAGES.append((title, text, icon))
    queue = RESPONSES.get("message_box")
    return queue.pop(0) if queue else MessageBoxButtonResult.OKButton


def show_markdown_report(title: str, contents: str, plaintext: str = "") -> None:
    REPORTS.append((title, contents, plaintext))


interaction = _types.ModuleType("binaryninja.interaction")
for _name in ("get_text_line_input", "get_int_input", "get_address_input", "get_save_filename_input",
              "get_open_filename_input", "get_directory_name_input", "show_message_box", "show_markdown_report"):
    setattr(interaction, _name, globals()[_name])
sys.modules["binaryninja.interaction"] = interaction

enums = _types.ModuleType("binaryninja.enums")
for _enum in (Endianness, SymbolType, SymbolBinding, TypeClass, HighlightStandardColor, MessageBoxButtonSet,
              MessageBoxIcon, MessageBoxButtonResult, SegmentFlag, SectionSemantics, SettingsScope, AnalysisState,
              NamedTypeReferenceClass, StructureVariant, MemberAccess, MemberScope):
    setattr(enums, _enum.__name__, _enum)
sys.modules["binaryninja.enums"] = enums

# ---------------------------------------------------------------------------
# architectures
# ---------------------------------------------------------------------------

_ARCHITECTURES = {
    "x86": (4, Endianness.LittleEndian),
    "x86_64": (8, Endianness.LittleEndian),
    "armv7": (4, Endianness.LittleEndian),
    "thumb2": (4, Endianness.LittleEndian),
    "armv7eb": (4, Endianness.BigEndian),
    "thumb2eb": (4, Endianness.BigEndian),
    "aarch64": (8, Endianness.LittleEndian),
    "mips32": (4, Endianness.BigEndian),
    "mipsel32": (4, Endianness.LittleEndian),
    "mips64": (8, Endianness.BigEndian),
    "ppc": (4, Endianness.BigEndian),
    "ppc_le": (4, Endianness.LittleEndian),
    "ppc64": (8, Endianness.BigEndian),
    "ppc64_le": (8, Endianness.LittleEndian),
    "rv32gc": (4, Endianness.LittleEndian),
    "rv64gc": (8, Endianness.LittleEndian),
    "msp430": (2, Endianness.LittleEndian),
}


class _ArchitectureMeta(type):
    def __getitem__(cls, name: str) -> "Architecture":
        if name not in _ARCHITECTURES:
            raise KeyError(f"fake architecture {name!r} is not defined")
        size, endianness = _ARCHITECTURES[name]
        return cls(name, size, endianness)


class Architecture(metaclass=_ArchitectureMeta):
    def __init__(self, name: str = "x86_64", address_size: int = 8,
                 endianness: Endianness = Endianness.LittleEndian) -> None:
        self.name = name
        self.address_size = address_size
        self.endianness = endianness
        self.default_int_size = min(address_size, 4)

    def __repr__(self) -> str:
        return f"<arch: {self.name}>"


# ---------------------------------------------------------------------------
# types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BoolWithConfidence:
    value: bool
    confidence: int = 255

    def __bool__(self) -> bool:
        return self.value


class QualifiedName:
    """``binaryninja.types.QualifiedName``: a list of components joined with ``::``."""

    def __init__(self, name: Any = None, join: str = "::") -> None:
        if isinstance(name, QualifiedName):
            self.name = list(name.name)
        elif isinstance(name, (list, tuple)):
            self.name = [str(part) for part in name]
        elif name:
            self.name = [str(name)]
        else:
            self.name = []
        self.join = join

    def __str__(self) -> str:
        return self.join.join(self.name)

    def __repr__(self) -> str:
        return repr(str(self))

    def __eq__(self, other: Any) -> bool:
        return str(self) == str(other)

    def __hash__(self) -> int:
        return hash(str(self))


@dataclass
class StructureMember:
    type: "Type"
    name: str
    offset: int
    access: "MemberAccess" = None  # type: ignore[assignment]
    scope: "MemberScope" = None  # type: ignore[assignment]
    bit_position: int = 0
    bit_width: int = 0


@dataclass
class BaseStructure:
    type: "NamedTypeReferenceType"
    offset: int
    width: int = 0


@dataclass
class EnumerationMember:
    name: str
    value: Optional[int] = None


class FunctionParameter:
    def __init__(self, type: "Type", name: str = "", location: Any = None) -> None:
        self.type = type
        self.name = name
        self.location = location


class TypeBuilder:
    """``mutable_copy()`` result: only the ``const``/``volatile`` qualifiers can change."""

    def __init__(self, source: "Type") -> None:
        self._source = source
        self.const = bool(source.const)
        self.volatile = bool(source.volatile)

    def immutable_copy(self) -> "Type":
        result = copy.copy(self._source)
        result._const = bool(self.const)
        result._volatile = bool(self.volatile)
        return result


class Type:
    """Immutable fake type; ``str()`` renders it like Binary Ninja does."""

    def __init__(self, type_class: TypeClass, width: int, text: str) -> None:
        self._type_class = type_class
        self._width = width
        self._text = text
        self._const = False
        self._volatile = False
        self._registered_name: Optional["NamedTypeReferenceType"] = None

    @property
    def type_class(self) -> TypeClass:
        return self._type_class

    @property
    def width(self) -> int:
        return self._width

    @property
    def const(self) -> BoolWithConfidence:
        return BoolWithConfidence(self._const)

    @property
    def volatile(self) -> BoolWithConfidence:
        return BoolWithConfidence(self._volatile)

    @property
    def registered_name(self) -> Optional["NamedTypeReferenceType"]:
        return self._registered_name

    def mutable_copy(self) -> TypeBuilder:
        return TypeBuilder(self)

    def get_string(self) -> str:
        return str(self)

    def __str__(self) -> str:
        text = self._text
        if self._const:
            text += " const"
        if self._volatile:
            text += " volatile"
        return text

    def __repr__(self) -> str:
        return f"<type: {self}>"

    # constructors mirroring binaryninja.types.Type
    @staticmethod
    def void() -> "VoidType":
        return VoidType(TypeClass.VoidTypeClass, 0, "void")

    @staticmethod
    def bool() -> "BoolType":
        return BoolType(TypeClass.BoolTypeClass, 1, "bool")

    @staticmethod
    def int(width: int, sign: bool = True, alt_name: str = "") -> "IntegerType":
        text = alt_name or f"{'' if sign else 'u'}int{width * 8}_t"
        return IntegerType(TypeClass.IntegerTypeClass, width, text, sign)

    @staticmethod
    def char(alt_name: str = "char") -> "IntegerType":
        return IntegerType(TypeClass.IntegerTypeClass, 1, alt_name, True)

    @staticmethod
    def float(width: int, alt_name: str = "") -> "FloatType":
        default = {2: "float16", 4: "float", 8: "double", 10: "long double"}.get(width, f"float{width * 8}")
        return FloatType(TypeClass.FloatTypeClass, width, alt_name or default)

    @staticmethod
    def wide_char(width: int, alt_name: str = "") -> "WideCharType":
        return WideCharType(TypeClass.WideCharTypeClass, width, alt_name or f"wchar{width * 8}")

    @staticmethod
    def pointer(arch: Architecture, type: "Type", width: Optional[int] = None) -> "PointerType":
        size = width if width is not None else arch.address_size
        return PointerType(TypeClass.PointerTypeClass, size, f"{type}*", type)

    @staticmethod
    def structure(members: Optional[List[Any]] = None, packed: bool = False,
                  type: "StructureVariant" = None) -> "StructureType":  # type: ignore[assignment]
        """``Type.structure``: ``members`` are ``(type, name)`` pairs or :class:`StructureMember` objects."""
        variant = StructureVariant.StructStructureType if type is None else type
        result: List[StructureMember] = []
        offset = 0
        for item in members or []:
            if isinstance(item, StructureMember):
                result.append(item)
                offset = max(offset, item.offset + item.type.width)
            else:
                member_type, name = item
                result.append(StructureMember(member_type, name, offset))
                offset += member_type.width
        width = max((m.offset + m.type.width for m in result), default=0)
        if variant == StructureVariant.UnionStructureType:
            width = max((m.type.width for m in result), default=0)
        return StructureType(width, variant, result)

    @staticmethod
    def structure_type(name: str, width: int, members: Optional[List[StructureMember]] = None,
                       variant: "StructureVariant" = None) -> "StructureType":  # type: ignore[assignment]
        """Test helper: a registered structure called ``name`` (``struct node`` registers ``node``)."""
        keyword, _, bare = name.partition(" ")
        variants = {"struct": StructureVariant.StructStructureType, "union": StructureVariant.UnionStructureType,
                    "class": StructureVariant.ClassStructureType}
        if keyword not in variants or not bare:
            keyword, bare = "struct", name
        kind = variant if variant is not None else variants[keyword]
        result = StructureType(width, kind, list(members or []))
        result._registered_name = NamedTypeReferenceType.create(
            {StructureVariant.StructStructureType: NamedTypeReferenceClass.StructNamedTypeClass,
             StructureVariant.UnionStructureType: NamedTypeReferenceClass.UnionNamedTypeClass,
             StructureVariant.ClassStructureType: NamedTypeReferenceClass.ClassNamedTypeClass}[kind], None, bare,
            width=width)
        return result

    @staticmethod
    def array(type: "Type", count: int) -> "ArrayType":
        return ArrayType(type, count)

    @staticmethod
    def enumeration_type(name: str, width: int, sign: bool = False,
                         members: Optional[List[EnumerationMember]] = None) -> "EnumerationType":
        """Test helper: an enumeration registered as ``name`` (``enum Color`` registers ``Color``)."""
        bare = name[5:] if name.startswith("enum ") else name
        result = EnumerationType(TypeClass.EnumerationTypeClass, width, f"enum {bare}", sign, members or [])
        result._registered_name = NamedTypeReferenceType.create(NamedTypeReferenceClass.EnumNamedTypeClass, None,
                                                                bare, width=width)
        return result

    @staticmethod
    def enumeration(arch: Optional[Architecture] = None, members: Optional[List[Any]] = None,
                    width: Optional[int] = None, sign: bool = False) -> "EnumerationType":
        items = [m if isinstance(m, EnumerationMember) else EnumerationMember(*m) for m in members or []]
        return EnumerationType(TypeClass.EnumerationTypeClass, width or 4, "enum", sign, items)

    @staticmethod
    def function(ret: Optional["Type"] = None, params: Optional[List[Any]] = None, calling_convention: Any = None,
                 variable_arguments: Any = False, stack_adjust: Any = None, can_return: Any = True) -> "FunctionType":
        parameters = [p if isinstance(p, FunctionParameter) else FunctionParameter(*p) if isinstance(p, tuple)
                      else FunctionParameter(p) for p in params or []]
        return FunctionType(ret if ret is not None else Type.void(), parameters, bool(variable_arguments),
                            bool(can_return))

    @staticmethod
    def named_type_reference(name: str, width: int = 0,
                             type_class: "NamedTypeReferenceClass" = None) -> "NamedTypeReferenceType":  # type: ignore
        """Test helper (the real API takes the class first); the default class is a typedef."""
        kind = NamedTypeReferenceClass.TypedefNamedTypeClass if type_class is None else type_class
        return NamedTypeReferenceType.create(kind, None, name, width=width)


class VoidType(Type):
    pass


class BoolType(Type):
    pass


class FloatType(Type):
    pass


class WideCharType(Type):
    pass


class IntegerType(Type):
    def __init__(self, type_class: TypeClass, width: int, text: str, signed: bool) -> None:
        super().__init__(type_class, width, text)
        self._signed = signed

    @property
    def signed(self) -> BoolWithConfidence:
        return BoolWithConfidence(self._signed)


class EnumerationType(IntegerType):
    def __init__(self, type_class: TypeClass, width: int, text: str, signed: bool,
                 members: Optional[List[EnumerationMember]] = None) -> None:
        super().__init__(type_class, width, text, signed)
        self._members = list(members or [])

    @property
    def members(self) -> List[EnumerationMember]:
        return list(self._members)


class StructureType(Type):
    def __init__(self, width: int, variant: "StructureVariant", members: List[StructureMember],
                 base_structures: Optional[List[BaseStructure]] = None) -> None:
        keyword = {StructureVariant.StructStructureType: "struct", StructureVariant.UnionStructureType: "union",
                   StructureVariant.ClassStructureType: "class"}[variant]
        super().__init__(TypeClass.StructureTypeClass, width, keyword)
        self._variant = variant
        self._members = list(members)
        self._bases = list(base_structures or [])

    @property
    def members(self) -> List[StructureMember]:
        return list(self._members)

    @property
    def base_structures(self) -> List[BaseStructure]:
        return list(self._bases)

    @property
    def type(self) -> "StructureVariant":
        return self._variant

    def __str__(self) -> str:
        keyword = self._text
        if self._registered_name is not None:
            return f"{keyword} {self._registered_name.name}"
        return keyword + " { ... }"


class PointerType(Type):
    def __init__(self, type_class: TypeClass, width: int, text: str, target: Type) -> None:
        super().__init__(type_class, width, text)
        self._target = target

    @property
    def target(self) -> Type:
        return self._target


class ArrayType(Type):
    def __init__(self, element: Type, count: int) -> None:
        super().__init__(TypeClass.ArrayTypeClass, element.width * count, f"{element}[{count}]")
        self._element = element
        self._count = count

    @property
    def element_type(self) -> Type:
        return self._element

    @property
    def count(self) -> int:
        return self._count


class FunctionType(Type):
    def __init__(self, ret: Type, parameters: List[FunctionParameter], variadic: bool, can_return: bool) -> None:
        text = f"{ret}({', '.join(str(p.type) for p in parameters)}{', ...' if variadic else ''})"
        super().__init__(TypeClass.FunctionTypeClass, 0, text)
        self._ret = ret
        self._parameters = list(parameters)
        self._variadic = variadic
        self._can_return = can_return

    @property
    def return_value(self) -> Type:
        return self._ret

    @property
    def parameters(self) -> List[FunctionParameter]:
        return list(self._parameters)

    @property
    def has_variable_arguments(self) -> BoolWithConfidence:
        return BoolWithConfidence(self._variadic)

    @property
    def can_return(self) -> BoolWithConfidence:
        return BoolWithConfidence(self._can_return)


class NamedTypeReferenceType(Type):
    @classmethod
    def create(cls, named_type_class: "NamedTypeReferenceClass", type_id: Optional[str], name: Any,
               alignment: int = 1, width: int = 0) -> "NamedTypeReferenceType":
        result = cls(TypeClass.NamedTypeReferenceClass, width, str(QualifiedName(name)))
        result._class = named_type_class
        result._name = QualifiedName(name)
        return result

    @property
    def name(self) -> QualifiedName:
        return self._name

    @property
    def named_type_class(self) -> "NamedTypeReferenceClass":
        return self._class

    def __str__(self) -> str:
        prefix = {NamedTypeReferenceClass.StructNamedTypeClass: "struct ",
                  NamedTypeReferenceClass.UnionNamedTypeClass: "union ",
                  NamedTypeReferenceClass.ClassNamedTypeClass: "class ",
                  NamedTypeReferenceClass.EnumNamedTypeClass: "enum "}.get(self._class, "")
        text = prefix + str(self._name)
        if self._const:
            text += " const"
        if self._volatile:
            text += " volatile"
        return text

    def target(self, bv: "BinaryView") -> Optional[Type]:
        """Follows chains of references, like the real ``_target_helper``."""
        seen = set()
        current: Optional[Type] = bv.get_type_by_name(self._name)
        while isinstance(current, NamedTypeReferenceType) and str(current.name) not in seen:
            seen.add(str(current.name))
            current = bv.get_type_by_name(current.name)
        return None if isinstance(current, NamedTypeReferenceType) else current


# ---------------------------------------------------------------------------
# symbols, functions, data variables
# ---------------------------------------------------------------------------


class CoreSymbol:
    def __init__(self, sym_type: SymbolType, addr: int, short_name: str, full_name: Optional[str] = None,
                 raw_name: Optional[str] = None, binding: Optional[SymbolBinding] = None, namespace: Any = None,
                 ordinal: int = 0, auto: bool = False) -> None:
        self._type = SymbolType[sym_type] if isinstance(sym_type, str) else SymbolType(sym_type)
        self._address = addr
        self._short_name = short_name
        self._full_name = full_name if full_name is not None else short_name
        self._raw_name = raw_name if raw_name is not None else self._full_name
        self._binding = binding if binding is not None else SymbolBinding.NoBinding
        self._namespace = namespace
        self._ordinal = ordinal
        self._auto = auto

    @property
    def type(self) -> SymbolType:
        return self._type

    @property
    def address(self) -> int:
        return self._address

    @property
    def name(self) -> str:
        # Binary Ninja's CoreSymbol.name returns the raw name.
        return self._raw_name

    @property
    def short_name(self) -> str:
        return self._short_name

    @property
    def full_name(self) -> str:
        return self._full_name

    @property
    def raw_name(self) -> str:
        return self._raw_name

    @property
    def binding(self) -> SymbolBinding:
        return self._binding

    @property
    def auto(self) -> bool:
        return self._auto

    def __repr__(self) -> str:
        return f"<{self._type.name}: \"{self._full_name}\" @ {self._address:#x}>"


class Symbol(CoreSymbol):
    """``binaryninja.Symbol(sym_type, addr, short_name, full_name=None, raw_name=None, binding=None, ...)``."""


@dataclass(frozen=True)
class AddressRange:
    start: int
    end: int


class BasicBlock:
    def __init__(self, start: int, end: int, arch: Optional[Architecture] = None) -> None:
        self._start = start
        self._end = end
        self._arch = arch

    @property
    def start(self) -> int:
        return self._start

    @property
    def end(self) -> int:
        return self._end

    @property
    def arch(self) -> Optional[Architecture]:
        return self._arch


class Function:
    def __init__(self, view: "BinaryView", start: int, symbol: CoreSymbol, size: int = 0,
                 address_ranges: Optional[List[Tuple[int, int]]] = None, return_type: Optional[Type] = None,
                 arch: Optional[Architecture] = None, params: Optional[List[Any]] = None, variadic: bool = False,
                 can_return: bool = True, basic_blocks: Optional[List[BasicBlock]] = None) -> None:
        self._view = view
        self._start = start
        self._symbol = symbol
        if address_ranges is None:
            address_ranges = [(start, start + size)] if size > 0 else []
        self._ranges = [AddressRange(low, high) for low, high in address_ranges]
        self._return_type = return_type
        self._arch = arch
        self._params = [p if isinstance(p, FunctionParameter) else FunctionParameter(p[0], p[1])
                        for p in params or []]
        self._variadic = variadic
        self._can_return = can_return
        self._blocks = list(basic_blocks or [])
        self.comments: Dict[int, str] = {}

    @property
    def type(self) -> "FunctionType":
        return FunctionType(self._return_type if self._return_type is not None else Type.void(), self._params,
                            self._variadic, self._can_return)

    @property
    def can_return(self) -> BoolWithConfidence:
        return BoolWithConfidence(self._can_return)

    @property
    def basic_blocks(self) -> List[BasicBlock]:
        return list(self._blocks)

    @property
    def view(self) -> "BinaryView":
        return self._view

    @property
    def start(self) -> int:
        return self._start

    @property
    def symbol(self) -> CoreSymbol:
        return self._symbol

    @property
    def name(self) -> str:
        return self._symbol.name

    @property
    def arch(self) -> Optional[Architecture]:
        return self._arch if self._arch is not None else self._view.arch

    @property
    def address_ranges(self) -> List[AddressRange]:
        return list(self._ranges)

    @property
    def total_bytes(self) -> int:
        return sum(item.end - item.start for item in self._ranges)

    @property
    def lowest_address(self) -> int:
        return min((item.start for item in self._ranges), default=self._start)

    @property
    def highest_address(self) -> int:
        return max((item.end - 1 for item in self._ranges), default=self._start)

    @property
    def return_type(self) -> Optional[Type]:
        return self._return_type

    def get_comment_at(self, addr: int) -> str:
        return self.comments.get(addr, "")

    def set_comment_at(self, addr: int, comment: str) -> None:
        if comment:
            self.comments[addr] = comment
        else:
            self.comments.pop(addr, None)


class DataVariable:
    def __init__(self, view: "BinaryView", address: int, type: Type, auto_discovered: bool = False) -> None:
        self.view = view
        self._address = address
        self._type = type
        self._auto_discovered = auto_discovered

    @property
    def address(self) -> int:
        return self._address

    @property
    def type(self) -> Type:
        return self._type

    @property
    def auto_discovered(self) -> bool:
        return self._auto_discovered

    @property
    def symbol(self) -> Optional[CoreSymbol]:
        return self.view.get_symbol_at(self._address)

    @property
    def name(self) -> Optional[str]:
        symbol = self.symbol
        return None if symbol is None else symbol.name


# ---------------------------------------------------------------------------
# binary views
# ---------------------------------------------------------------------------


class FileMetadata:
    def __init__(self, filename: str = "sample.bin", original_filename: Optional[str] = None) -> None:
        self.filename = filename
        self.original_filename = original_filename if original_filename is not None else filename


class Segment:
    def __init__(self, start: int, length: int, flags: int = SegmentFlag.SegmentReadable) -> None:
        self._start = start
        self._length = length
        self._flags = int(flags)

    @property
    def start(self) -> int:
        return self._start

    @property
    def end(self) -> int:
        return self._start + self._length

    @property
    def length(self) -> int:
        return self._length

    @property
    def readable(self) -> bool:
        return bool(self._flags & SegmentFlag.SegmentReadable)

    @property
    def writable(self) -> bool:
        return bool(self._flags & SegmentFlag.SegmentWritable)

    @property
    def executable(self) -> bool:
        return bool(self._flags & SegmentFlag.SegmentExecutable)


class Section:
    def __init__(self, name: str, start: int, length: int,
                 semantics: SectionSemantics = SectionSemantics.DefaultSectionSemantics) -> None:
        self.name = name
        self.start = start
        self.length = length
        self.semantics = semantics

    @property
    def end(self) -> int:
        return self.start + self.length


@dataclass(frozen=True)
class AnalysisProgress:
    state: AnalysisState
    count: int = 0
    total: int = 0


class Platform:
    def __init__(self, name: str) -> None:
        self.name = name


class BinaryView:
    """``bytearray``-backed stand-in for ``binaryninja.BinaryView``.

    ``parent_data`` becomes the raw ``parent_view``; ``original_image_base``
    defaults to the image base; ``analysis_state`` sets ``analysis_progress``.
    """

    def __init__(self, data: bytes = b"", start: int = 0, *, arch: Optional[Architecture] = None,
                 filename: str = "sample.bin", original_filename: Optional[str] = None,
                 image_base: Optional[int] = None, segments: Optional[List[Segment]] = None,
                 original_image_base: Optional[int] = None, parent_data: Optional[bytes] = None,
                 view_type: str = "Raw", platform: Optional[str] = None, entry_point: Optional[int] = None,
                 analysis_state: "AnalysisState" = None) -> None:  # type: ignore[assignment]
        self._data = bytearray(data)
        self._start = start
        self._image_base = start if image_base is None else image_base
        self._original_image_base = self._image_base if original_image_base is None else original_image_base
        self._parent = BinaryView(parent_data, 0) if parent_data is not None else None
        self.view_type = view_type
        self.platform = Platform(platform) if platform else None
        self.entry_point = start if entry_point is None else entry_point
        self.analysis_progress = AnalysisProgress(AnalysisState.IdleState if analysis_state is None
                                                  else analysis_state)
        self.analysis_waits = 0
        self.arch = arch
        self.file = FileMetadata(filename, original_filename)
        default_segments = [Segment(start, len(data), SegmentFlag.SegmentReadable | SegmentFlag.SegmentExecutable)]
        self._segments = list(segments) if segments is not None else (default_segments if data else [])
        self._sections: Dict[str, Section] = {}
        self._functions: List[Function] = []
        self._symbols: List[CoreSymbol] = []
        self._data_vars: Dict[int, DataVariable] = {}
        self._types: Dict[str, Type] = {}
        self.comments: Dict[int, str] = {}
        self.metadata: Dict[str, Any] = {}
        self.transactions = 0

    # -- layout -----------------------------------------------------------------

    @property
    def start(self) -> int:
        return self._start

    @property
    def end(self) -> int:
        return self._start + len(self._data)

    @property
    def length(self) -> int:
        return len(self._data)

    @property
    def image_base(self) -> int:
        return self._image_base

    @property
    def original_image_base(self) -> int:
        return self._original_image_base

    @property
    def parent_view(self) -> Optional["BinaryView"]:
        return self._parent

    def update_analysis_and_wait(self) -> None:
        self.analysis_waits += 1
        self.analysis_progress = AnalysisProgress(AnalysisState.IdleState)

    @property
    def segments(self) -> List[Segment]:
        return list(self._segments)

    @property
    def sections(self) -> Dict[str, Section]:
        return dict(self._sections)

    def add_section(self, name: str, start: int, length: int,
                    semantics: SectionSemantics = SectionSemantics.DefaultSectionSemantics) -> Section:
        section = Section(name, start, length, semantics)
        self._sections[name] = section
        return section

    def get_segment_at(self, addr: int) -> Optional[Segment]:
        return next((segment for segment in self._segments if segment.start <= addr < segment.end), None)

    def get_sections_at(self, addr: int) -> List[Section]:
        return [section for section in self._sections.values() if section.start <= addr < section.end]

    def is_valid_offset(self, addr: int) -> bool:
        return self._start <= addr < self.end

    # -- data -------------------------------------------------------------------

    def read(self, addr: int, length: int) -> bytes:
        offset = addr - self._start
        if offset < 0 or offset >= len(self._data) or length <= 0:
            return b""
        return bytes(self._data[offset:offset + length])

    def write(self, addr: int, data: bytes, except_on_relocation: bool = True) -> int:
        offset = addr - self._start
        if offset < 0 or offset > len(self._data):
            return 0
        count = min(len(data), len(self._data) - offset)
        self._data[offset:offset + count] = data[:count]
        return count

    # -- functions and symbols ----------------------------------------------------

    @property
    def functions(self) -> List[Function]:
        return list(self._functions)

    def add_function(self, start: int, name: Optional[str] = None, *, size: int = 0,
                     address_ranges: Optional[List[Tuple[int, int]]] = None, return_type: Optional[Type] = None,
                     arch: Optional[Architecture] = None, symbol_type: SymbolType = SymbolType.FunctionSymbol,
                     full_name: Optional[str] = None, short_name: Optional[str] = None,
                     params: Optional[List[Any]] = None, variadic: bool = False, can_return: bool = True,
                     basic_blocks: Optional[List[BasicBlock]] = None, binding: Optional[SymbolBinding] = None,
                     auto: bool = False) -> Function:
        """Test helper: create a function (and its symbol, as analysis would).

        ``name`` is the raw (possibly mangled) name; ``full_name``/``short_name``
        are the demangled forms.  Without a name the function gets ``sub_<addr>``
        and no symbol is defined (like an unnamed function in Binary Ninja).
        ``auto`` marks a named symbol as defined by the loader rather than the user.
        """
        raw = name if name is not None else f"sub_{start:x}"
        full = full_name if full_name is not None else raw
        symbol = CoreSymbol(symbol_type, start, short_name if short_name is not None else full, full, raw,
                            binding=binding, auto=auto or name is None)
        func = Function(self, start, symbol, size, address_ranges, return_type, arch, params, variadic, can_return,
                        basic_blocks)
        self._functions.append(func)
        if name is not None:
            self._symbols.append(symbol)
        return func

    def get_function_at(self, addr: int, plat: Any = None) -> Optional[Function]:
        return next((func for func in self._functions if func.start == addr), None)

    def define_user_symbol(self, sym: CoreSymbol) -> None:
        self._symbols = [existing for existing in self._symbols
                         if not (existing.address == sym.address and existing.type == sym.type)]
        self._symbols.append(sym)

    def define_auto_symbol(self, sym: CoreSymbol) -> None:
        sym._auto = True
        self.define_user_symbol(sym)

    def get_symbol_at(self, addr: int, namespace: Any = None) -> Optional[CoreSymbol]:
        return next((symbol for symbol in self._symbols if symbol.address == addr), None)

    def get_symbols(self, start: Optional[int] = None, length: Optional[int] = None,
                    namespace: Any = None) -> List[CoreSymbol]:
        if start is None:
            return list(self._symbols)
        stop = start + (length if length is not None else 1)
        return [symbol for symbol in self._symbols if start <= symbol.address < stop]

    def get_symbols_of_type(self, sym_type: SymbolType, start: Optional[int] = None, length: Optional[int] = None,
                            namespace: Any = None) -> List[CoreSymbol]:
        return [symbol for symbol in self.get_symbols(start, length) if symbol.type == sym_type]

    @property
    def symbols(self) -> Dict[str, List[CoreSymbol]]:
        result: Dict[str, List[CoreSymbol]] = {}
        for symbol in self._symbols:
            result.setdefault(symbol.raw_name, []).append(symbol)
        return result

    # -- data variables and types -------------------------------------------------

    def define_user_data_var(self, addr: int, var_type: Type, name: Optional[str] = None) -> DataVariable:
        variable = DataVariable(self, addr, var_type)
        self._data_vars[addr] = variable
        if name is not None:
            self.define_user_symbol(CoreSymbol(SymbolType.DataSymbol, addr, name))
        return variable

    def get_data_var_at(self, addr: int) -> Optional[DataVariable]:
        return self._data_vars.get(addr)

    @property
    def data_vars(self) -> Dict[int, DataVariable]:
        return dict(self._data_vars)

    def define_user_type(self, name: Any, type_obj: Type) -> None:
        """Registers ``type_obj``; structures and enumerations remember the name (``registered_name``)."""
        key = str(QualifiedName(name))
        if isinstance(type_obj, (StructureType, EnumerationType)):
            type_obj = copy.copy(type_obj)
            if isinstance(type_obj, EnumerationType):
                kind = NamedTypeReferenceClass.EnumNamedTypeClass
            else:
                kind = {StructureVariant.StructStructureType: NamedTypeReferenceClass.StructNamedTypeClass,
                        StructureVariant.UnionStructureType: NamedTypeReferenceClass.UnionNamedTypeClass,
                        StructureVariant.ClassStructureType: NamedTypeReferenceClass.ClassNamedTypeClass}[type_obj.type]
            type_obj._registered_name = NamedTypeReferenceType.create(kind, None, name, width=type_obj.width)
        self._types[key] = type_obj

    def get_type_by_name(self, name: Any) -> Optional[Type]:
        return self._types.get(str(name))

    @property
    def types(self) -> Dict[str, Type]:
        return dict(self._types)

    # -- annotations, metadata, undo ------------------------------------------------

    def get_comment_at(self, addr: int) -> str:
        return self.comments.get(addr, "")

    def set_comment_at(self, addr: int, comment: str) -> None:
        if comment:
            self.comments[addr] = comment
        else:
            self.comments.pop(addr, None)

    def store_metadata(self, key: str, md: Any, flags: Any = None, isAuto: Optional[bool] = None) -> None:
        self.metadata[key] = md

    def query_metadata(self, key: str) -> Any:
        if key not in self.metadata:
            raise KeyError(key)
        return self.metadata[key]

    def remove_metadata(self, key: str) -> None:
        self.metadata.pop(key, None)

    @contextlib.contextmanager
    def undoable_transaction(self) -> Iterator[None]:
        self.transactions += 1
        yield


FakeBinaryView = BinaryView


# ---------------------------------------------------------------------------
# test helpers
# ---------------------------------------------------------------------------


def _reset() -> None:
    """Forget everything recorded so far (registrations, settings, logs, prompts, tasks)."""
    LOG.clear()
    RESPONSES.clear()
    PROMPTS.clear()
    MESSAGES.clear()
    REPORTS.clear()
    Settings._reset()
    PluginCommand._reset()
    BackgroundTaskThread.started = []
