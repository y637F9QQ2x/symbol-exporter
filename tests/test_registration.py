"""Load the plugin the way Binary Ninja does: the repository folder imported as a package.

Vector35 chooses the install folder name, so the entry point is imported under a
random package name here; an absolute import of the inner package would either
fail or load a second copy under the plain name, which these tests detect.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import uuid

import binaryninja as bn
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PACKAGE_DIR = next(
    entry.name
    for entry in os.scandir(ROOT)
    if entry.is_dir() and os.path.isfile(os.path.join(entry.path, "plugin.py"))
)


def _load_entry(name: str):
    spec = importlib.util.spec_from_file_location(
        name, os.path.join(ROOT, "__init__.py"), submodule_search_locations=[ROOT]
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _unload(name: str) -> None:
    for module_name in [m for m in sys.modules if m == name or m.startswith(name + ".")]:
        del sys.modules[module_name]


def _plain_package_modules():
    return {m for m in sys.modules if m == PACKAGE_DIR or m.startswith(PACKAGE_DIR + ".")}


def test_entry_point_registers_under_a_random_package_name():
    name = "bnplugin_" + uuid.uuid4().hex[:12]
    before = _plain_package_modules()
    try:
        _load_entry(name)
        plugin = sys.modules[f"{name}.{PACKAGE_DIR}.plugin"]
        for module in ("bn_adapter", "core.elf_writer", "core.dwarf_writer", "core.script_gen", "core.map_writer"):
            assert f"{name}.{PACKAGE_DIR}.{module}" in sys.modules, module
        assert _plain_package_modules() == before

        names = [command.name for command in bn.PluginCommand.registered]
        assert names == [f"Symbol Exporter\\{entry[0]}" for entry in plugin.COMMANDS]
        assert len(names) == 3
        assert set(bn.Settings.schema) == {key for key, _ in plugin.SETTINGS}
        assert bn.Settings.rejected == []

        # a second call is a no-op
        assert plugin.register() is False
        assert len(bn.PluginCommand.registered) == len(names)
        assert set(bn.Settings.schema) == {key for key, _ in plugin.SETTINGS}
    finally:
        _unload(name)


def test_every_registered_command_has_a_working_validity_check():
    name = "bnplugin_" + uuid.uuid4().hex[:12]
    try:
        _load_entry(name)
        bv = bn.BinaryView(b"\x00" * 16, arch=bn.Architecture["x86_64"])
        for command in bn.PluginCommand.registered:
            assert command.kind == "view"
            assert command.is_valid(bv) is True
            assert command.is_valid(None) is False
            assert command.description
    finally:
        _unload(name)


def test_entry_point_swallows_import_error_without_binary_ninja(monkeypatch):
    name = "bnplugin_" + uuid.uuid4().hex[:12]
    monkeypatch.setitem(sys.modules, "binaryninja", None)  # makes "import binaryninja" raise ImportError
    try:
        module = _load_entry(name)
        assert module.__name__ == name
        assert bn.PluginCommand.registered == []
    finally:
        _unload(name)


def test_entry_point_reraises_unrelated_import_errors(monkeypatch):
    """Only a missing Binary Ninja is tolerated; a broken import inside the plugin must not hide it."""
    name = "bnplugin_" + uuid.uuid4().hex[:12]
    monkeypatch.setitem(sys.modules, "json", None)  # makes the plugin's own "import json" raise ImportError
    try:
        with pytest.raises(ImportError) as info:
            _load_entry(name)
        assert info.value.name == "json"
        assert bn.PluginCommand.registered == []
    finally:
        _unload(name)


def test_two_installs_register_independently():
    first, second = ("bnplugin_" + uuid.uuid4().hex[:12] for _ in range(2))
    try:
        _load_entry(first)
        count = len(bn.PluginCommand.registered)
        _load_entry(second)
        assert len(bn.PluginCommand.registered) == 2 * count  # separate module objects, separate flags
        assert sys.modules[f"{first}.{PACKAGE_DIR}.plugin"].register() is False
        assert sys.modules[f"{second}.{PACKAGE_DIR}.plugin"].register() is False
        # The second install's settings are already registered (Binary Ninja returns False): no warning.
        assert not any("could not register setting" in text for _, text in bn.LOG)
        assert set(bn.Settings.schema) == {key for key, _ in sys.modules[f"{first}.{PACKAGE_DIR}.plugin"].SETTINGS}
    finally:
        _unload(first)
        _unload(second)
