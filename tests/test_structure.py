"""Static checks of the repository layout and of the engineering rules (AST based)."""

from __future__ import annotations

import ast
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PACKAGE_DIR = next(
    entry.name
    for entry in os.scandir(ROOT)
    if entry.is_dir() and os.path.isfile(os.path.join(entry.path, "plugin.py"))
)
PACKAGE = os.path.join(ROOT, PACKAGE_DIR)
CORE = os.path.join(PACKAGE, "core")
BN_MODULES = {"bn_adapter.py", "plugin.py"}
FORBIDDEN_MODULES = {
    "subprocess", "socket", "ssl", "urllib", "http", "ftplib", "smtplib", "telnetlib", "xmlrpc",
    "requests", "ctypes", "pickle", "marshal", "shelve", "multiprocessing", "webbrowser", "asyncio",
}
FORBIDDEN_CALLS = {"eval", "exec", "compile", "__import__", "breakpoint", "input"}
DANGEROUS_OS = {"system", "popen", "startfile", "fork", "forkpty", "remove", "unlink", "rmdir", "removedirs"}
DANGEROUS_OS_PREFIXES = ("spawn", "exec", "posix_spawn")
#: The one function allowed to delete files: those its own write_files_atomic call created.
DELETE_ALLOWED = {(os.path.join(PACKAGE, "bn_adapter.py"), "_discard_own_file")}


def _python_files(base):
    for directory, subdirectories, files in os.walk(base):
        subdirectories[:] = [name for name in subdirectories if name != "__pycache__"]
        for name in sorted(files):
            if name.endswith(".py"):
                yield os.path.join(directory, name)


def _parse(path):
    with open(path, encoding="utf-8") as handle:
        return ast.parse(handle.read(), filename=path)


def _imports(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node, alias.name, 0
        elif isinstance(node, ast.ImportFrom):
            yield node, node.module or "", node.level


PACKAGE_FILES = list(_python_files(PACKAGE))
CORE_FILES = list(_python_files(CORE))
CORE_MODULES = ("errors", "byte_reader", "models", "arch", "elf_format", "elf_writer", "elf_reader", "dwarf_format",
                "dwarf_writer", "dwarf_reader", "symbol_reader", "script_gen", "map_writer")


def test_layout():
    for relative in (
        "__init__.py", "plugin.json", "LICENSE", "README.md", "pyproject.toml", ".gitignore",
        f"{PACKAGE_DIR}/__init__.py", f"{PACKAGE_DIR}/core/__init__.py", f"{PACKAGE_DIR}/bn_adapter.py",
        f"{PACKAGE_DIR}/plugin.py", "tests/conftest.py", "tests/fake_binaryninja/binaryninja/__init__.py",
        "tests/test_adapter.py", "tests/test_manifest.py", "tests/test_registration.py",
    ):
        assert os.path.isfile(os.path.join(ROOT, relative)), relative
    for module in CORE_MODULES:
        assert os.path.isfile(os.path.join(CORE, f"{module}.py")), module
    for module in ("elf", "dwarf", "scripts", "map", "fuzz", "models", "byte_reader", "symbol_reader"):
        assert os.path.isfile(os.path.join(ROOT, "tests", f"test_core_{module}.py")), module


def test_entry_point_contract():
    with open(os.path.join(ROOT, "__init__.py"), encoding="utf-8") as handle:
        text = handle.read()
    assert text == (
        "try:\n"
        f"    from .{PACKAGE_DIR}.plugin import register as _r\n"
        "\n"
        "    _r()\n"
        "except ImportError as _exc:\n"
        '    if __package__ and (_exc.name or "").partition(".")[0] != "binaryninja":\n'
        "        raise\n"
    )


@pytest.mark.parametrize("path", CORE_FILES, ids=os.path.basename)
def test_core_imports_only_the_standard_library(path):
    for _, module, level in _imports(_parse(path)):
        if level:
            assert level == 1, (path, module)  # core modules only import their siblings
            continue
        top = module.split(".")[0]
        assert top != "binaryninja", path
        assert top == "__future__" or top in sys.stdlib_module_names, (path, module)


@pytest.mark.parametrize("path", CORE_FILES, ids=os.path.basename)
def test_core_has_no_global_mutable_state(path):
    tree = _parse(path)
    mutable = (ast.List, ast.Dict, ast.Set, ast.ListComp, ast.DictComp, ast.SetComp)
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names = [target.id for target in targets if isinstance(target, ast.Name)]
            if names == ["__all__"]:
                continue
            value = node.value
            assert not isinstance(value, mutable), (path, names)
            if isinstance(value, ast.Call) and isinstance(value.func, ast.Name):
                assert value.func.id not in ("list", "dict", "set", "bytearray"), (path, names)
    for node in ast.walk(tree):
        assert not isinstance(node, ast.Global), (path, node.lineno)


@pytest.mark.parametrize("path", PACKAGE_FILES, ids=os.path.basename)
def test_only_glue_modules_import_binaryninja(path):
    uses_bn = any(module.split(".")[0] == "binaryninja" and not level for _, module, level in _imports(_parse(path)))
    if uses_bn:
        assert os.path.basename(path) in BN_MODULES and os.path.dirname(path) == PACKAGE


@pytest.mark.parametrize("path", PACKAGE_FILES, ids=os.path.basename)
def test_package_imports_are_relative(path):
    for node, module, level in _imports(_parse(path)):
        if level:
            continue
        top = module.split(".")[0]
        assert top != PACKAGE_DIR, f"{path}:{node.lineno} imports the package by name"
        assert top in sys.stdlib_module_names or top in ("__future__", "binaryninja"), (path, module)


def _functions_with_calls(tree):
    """``(function name, call)`` for every call inside a function (a call in a nested function counts for both)."""
    for function in [node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]:
        for node in ast.walk(function):
            if isinstance(node, ast.Call):
                yield function.name, node


def _dangerous_os(name):
    return name in DANGEROUS_OS or name.startswith(DANGEROUS_OS_PREFIXES)


def _os_attribute(call):
    func = call.func
    if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id == "os":
        return func.attr
    return None


def _process_and_delete_violations(tree, path):
    """Process starts and file deletions in ``tree``; only ``os.remove`` inside an allowlisted function passes."""
    allowed = {id(call) for name, call in _functions_with_calls(tree)
               if (path, name) in DELETE_ALLOWED and _os_attribute(call) == "remove"}
    problems = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "os" and not node.level:
            problems += [f"line {node.lineno}: from os import {alias.name}" for alias in node.names
                         if _dangerous_os(alias.name)]
        if not isinstance(node, ast.Call):
            continue
        attribute = _os_attribute(node)
        if attribute is not None and _dangerous_os(attribute) and id(node) not in allowed:
            problems.append(f"line {node.lineno}: os.{attribute}")
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr in ("unlink", "rmtree"):
            problems.append(f"line {node.lineno}: .{func.attr}()")
        if isinstance(func, ast.Name) and func.id == "rmtree":
            problems.append(f"line {node.lineno}: rmtree()")
    return problems


@pytest.mark.parametrize("path", PACKAGE_FILES + [os.path.join(ROOT, "__init__.py")], ids=os.path.basename)
def test_no_dynamic_code_execution_network_or_processes(path):
    tree = _parse(path)
    for _, module, level in _imports(tree):
        if not level:
            assert module.split(".")[0] not in FORBIDDEN_MODULES, (path, module)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                assert node.func.id not in FORBIDDEN_CALLS, (path, node.lineno)
            if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                if node.func.value.id == "importlib":
                    assert node.func.attr != "import_module", (path, node.lineno)
    assert _process_and_delete_violations(tree, path) == [], path


def test_the_deletion_rule_rejects_deletions_outside_the_allowlisted_helper():
    allowed_path, allowed_name = next(iter(DELETE_ALLOWED))
    other_path = os.path.join(PACKAGE, "plugin.py")

    def violations(source, path=allowed_path):
        return _process_and_delete_violations(ast.parse(source), path)

    assert violations(f"import os\ndef {allowed_name}(p):\n    os.remove(p)\n") == []
    for source in (
        "import os\ndef helper(p):\n    os.unlink(p)\n",
        "import os\ndef helper(p):\n    os.remove(p)\n",
        f"import os\ndef {allowed_name}(p):\n    os.unlink(p)\n",
        f"import os\ndef {allowed_name}(p):\n    os.rmdir(p)\n",
        "import os\nos.remove('x')\n",
        "import os\ndef run():\n    os.spawnlp(0, 'x')\n",
        "import os\ndef run():\n    os.posix_spawn('x', [], {})\n",
        "import os\ndef run():\n    os.execvp('x', [])\n",
        "import os\ndef run():\n    os.forkpty()\n",
        "def helper(path):\n    path.unlink()\n",
        "import shutil\ndef helper(path):\n    shutil.rmtree(path)\n",
        "from shutil import rmtree\ndef helper(path):\n    rmtree(path)\n",
        "from os import remove\n",
    ):
        assert violations(source), source
    assert violations(f"import os\ndef {allowed_name}(p):\n    os.remove(p)\n", other_path)  # wrong module


@pytest.mark.parametrize("path", PACKAGE_FILES, ids=os.path.basename)
def test_future_annotations(path):
    if os.path.basename(path) == "__init__.py" and os.path.dirname(path) == PACKAGE:
        return  # holds only __version__
    tree = _parse(path)
    body = [node for node in tree.body if not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant))]
    assert body and isinstance(body[0], ast.ImportFrom) and body[0].module == "__future__", path
    assert any(alias.name == "annotations" for alias in body[0].names), path


@pytest.mark.parametrize("path", PACKAGE_FILES + list(_python_files(os.path.join(ROOT, "tests"))),
                         ids=os.path.basename)
def test_python_310_compatible_constructs(path):
    tree = _parse(path)
    for _, module, level in _imports(tree):
        assert module not in ("tomllib",), path
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module in ("typing", "typing_extensions"):
            assert not {alias.name for alias in node.names} & {"Self", "override", "TypeAlias", "LiteralString"}, path
        if isinstance(node, ast.Name):
            assert node.id not in ("ExceptionGroup", "BaseExceptionGroup"), path
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            assert (node.value.id, node.attr) not in {("datetime", "UTC"), ("itertools", "batched")}, path
        for newer in ("TryStar", "TypeAlias", "TypeVar", "ParamSpec", "TypeVarTuple"):
            node_type = getattr(ast, newer, None)
            assert node_type is None or not isinstance(node, node_type), (path, newer)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            assert not getattr(node, "type_params", None), path


def test_text_files_are_utf8_without_bom():
    for directory, subdirectories, files in os.walk(ROOT):
        subdirectories[:] = [name for name in subdirectories if name not in ("__pycache__", ".pytest_cache", ".git")]
        for name in files:
            if name.endswith((".py", ".md", ".json", ".toml")) or name in ("LICENSE", ".gitignore"):
                with open(os.path.join(directory, name), "rb") as handle:
                    raw = handle.read()
                assert not raw.startswith(b"\xef\xbb\xbf"), name
                raw.decode("utf-8")


def test_readme_documents_every_command_setting_and_architecture():
    from symbol_exporter import plugin
    from symbol_exporter.core.arch import supported_architectures

    with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as handle:
        readme = handle.read()
    assert "## Installation" in readme
    for name, _, _ in plugin.COMMANDS:
        assert name in readme, name
        assert f"Plugins > Symbol Exporter > {name}" in readme, name
    for key, properties in plugin.SETTINGS:
        assert f"`{key}`" in readme, key
        assert properties["title"] in readme, key
    for arch in supported_architectures():
        assert f"`{arch}`" in readme, arch


#: Projects the README's "Prior art" section credits (with their licenses).
PRIOR_ART = ("DWARF Export", "Vector 35", "syms2elf", "dwarfexport", "ghidra2dwarf", "decomp2dbg", "ret-sync",
             "Create MAP file", "Hex-Rays")


def _readme_text():
    with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as handle:
        return handle.read()


def _readme_section(text, heading):
    start = text.index(f"\n## {heading}\n")
    end = text.find("\n## ", start + 1)
    return text[start:] if end == -1 else text[start:end]


def test_readme_credits_prior_art():
    readme = _readme_text()
    assert readme.index("## Limitations") < readme.index("## Prior art") < readme.index("## Development")
    section = _readme_section(readme, "Prior art")
    for name in PRIOR_ART:
        assert name in section, name
    for license_name in ("GPL-3.0", "LGPL-2.1", "MIT", "BSD-2-Clause", "Apache-2.0", "commercial"):
        assert license_name in section, license_name
    flat = " ".join(section.split())  # sentences wrap across lines
    assert "No code from these projects is used; this implementation follows the public" in flat
    assert "not affiliated with or endorsed by Vector 35, Hex-Rays or the authors of the projects above" in flat
    words = {word.strip(".,;:()*`").lower() for word in section.split()}
    assert not words & {"first", "only", "best", "better", "faster", "superior", "unique"}, words


def test_readme_license_footer_without_a_byline():
    readme = _readme_text()
    assert readme.endswith("MIT, see [LICENSE](LICENSE).\n")
    license_section = " ".join(_readme_section(readme, "License").split())
    assert "Vector35/sample_plugin" in license_section and "(MIT license)" in license_section
    assert "Kazuma Matsumoto" not in readme
