"""Binary Ninja registration: settings and the three export commands."""

from __future__ import annotations

import json
import os
import time
from typing import Any, Callable

import binaryninja
from binaryninja import BackgroundTaskThread, PluginCommand, Settings, log_error, log_info, log_warn

from . import bn_adapter
from .core.errors import SymbolExporterError
from .core.models import parse_address

TITLE = "Symbol Exporter"
SETTINGS_GROUP = "symbol_exporter"
#: The settings group earlier releases used (keys ``symbolExporter.<name>``).  Every current key lists its
#: earlier name under ``"aliases"``, the property Binary Ninja's settings schema provides for deprecated
#: keys: the settings core then reads a value saved under the earlier name as the value of the current key
#: (checked with Binary Ninja 6.0 for a user settings file), so nobody loses a setting on upgrade.
LEGACY_SETTINGS_GROUP = "symbolExporter"


def _setting(name: str, properties: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """``(key, properties)`` for ``symbol_exporter.<name>``, aliased to the key earlier releases used."""
    return f"{SETTINGS_GROUP}.{name}", {**properties, "aliases": [f"{LEGACY_SETTINGS_GROUP}.{name}"]}


SETTINGS: tuple[tuple[str, dict[str, Any]], ...] = (
    _setting("includeDwarf", {
        "title": "Embed DWARF Debug Info",
        "type": "boolean",
        "default": True,
        "description": "Add DWARF debug information to exported ELF symbol files: function ranges and prototypes, "
                       "namespaces, and the types of functions and data (structures, unions, enumerations, arrays, "
                       "typedefs, pointers and basic types).",
    }),
    _setting("includeDataSymbols", {
        "title": "Export Data Symbols",
        "type": "boolean",
        "default": True,
        "description": "Export named data variables as STT_OBJECT symbols in addition to functions.",
    }),
    _setting("includeAutoNames", {
        "title": "Export Generated Names",
        "type": "boolean",
        "default": True,
        "description": "Also export names Binary Ninja made up: default names of unnamed functions (sub_401000) "
                       "and the header symbols its loaders define (__elf_header, __dos_header...). Names from the "
                       "binary's symbol tables and names you set are always exported.",
    }),
    _setting("useRawNames", {
        "title": "Prefer Raw (Mangled) Names",
        "type": "boolean",
        "default": True,
        "description": "Name ELF symbols with raw Itanium (_Z...) and Rust mangled names, which GDB and LLDB demangle "
                       "themselves. MSVC-mangled names (?foo@@...), which GDB cannot demangle, are always exported "
                       "demangled. When off, every name is exported demangled. DWARF always records both forms.",
    }),
    _setting("includeImportStubs", {
        "title": "Export Import Stubs and Slots",
        "type": "boolean",
        "default": True,
        "description": "Also export the import stubs (PLT entries, import thunks) as name@plt functions and the "
                       "import address table or GOT slots as __imp_name objects, when they lie inside the module.",
    }),
    _setting("includeLocalLabels", {
        "title": "Export Local Labels",
        "type": "boolean",
        "default": False,
        "description": "Also export local code labels as STT_NOTYPE symbols. Without DWARF, GDB may then show a "
                       "label instead of the function name in backtraces.",
    }),
    _setting("mapDecoratedNames", {
        "title": "Decorated MSVC Names in Linker Maps",
        "type": "boolean",
        "default": False,
        "description": "List MSVC C++ functions and data in linker maps under their decorated names (?bar@Foo@@...), "
                       "as link.exe /MAP does, instead of their demangled names. Other names and the ELF symbol "
                       "file are unchanged.",
    }),
    _setting("verifyLimit", {
        "title": "Script Verification Lookups",
        "type": "number",
        "default": 16,
        "minValue": 0,
        "maxValue": 1000,
        "description": "Number of address lookups appended to generated GDB/LLDB scripts to confirm the "
                       "symbols loaded.",
    }),
)

_REGISTERED = False


def _is_valid(bv: Any) -> bool:
    try:
        return bv is not None and bv.arch is not None
    except Exception:  # noqa: BLE001 - a broken view is simply not exportable
        return False


def _register_settings() -> None:
    settings = Settings()
    settings.register_group(SETTINGS_GROUP, TITLE)
    for key, properties in SETTINGS:
        # Binary Ninja returns False for a key that is already registered (a second install of the plugin).
        if not settings.register_setting(key, json.dumps(properties)) and not settings.contains(key):
            log_warn(f"{TITLE}: could not register setting {key}")


def load_options(bv: Any = None) -> bn_adapter.ExportOptions:
    """Export options from the current settings (falling back to the defaults)."""
    defaults = bn_adapter.ExportOptions()
    settings = Settings()

    def flag(key: str, default: bool) -> bool:
        try:
            return bool(settings.get_bool(key, bv))
        except Exception:  # noqa: BLE001
            return default

    try:
        limit = int(settings.get_integer("symbol_exporter.verifyLimit", bv))
    except Exception:  # noqa: BLE001
        limit = defaults.verify_limit
    limit = min(max(limit, 0), 1000)
    return bn_adapter.ExportOptions(
        include_functions=True,
        include_data=flag("symbol_exporter.includeDataSymbols", defaults.include_data),
        include_auto_names=flag("symbol_exporter.includeAutoNames", defaults.include_auto_names),
        use_raw_names=flag("symbol_exporter.useRawNames", defaults.use_raw_names),
        include_dwarf=flag("symbol_exporter.includeDwarf", defaults.include_dwarf),
        verify_limit=limit,
        include_import_stubs=flag("symbol_exporter.includeImportStubs", defaults.include_import_stubs),
        include_local_labels=flag("symbol_exporter.includeLocalLabels", defaults.include_local_labels),
        map_decorated_names=flag("symbol_exporter.mapDecoratedNames", defaults.map_decorated_names),
    )


def _message(text: str, icon: Any, buttons: Any = None) -> Any:
    return binaryninja.show_message_box(
        TITLE, text, binaryninja.MessageBoxButtonSet.OKButtonSet if buttons is None else buttons, icon)


Job = Callable[[bn_adapter.Progress], bn_adapter.ExportReport]

#: How often a task that waits for analysis checks whether analysis finished or the task was cancelled.
ANALYSIS_POLL_SECONDS = 0.25
_IDLE_POLLS = 2
_sleep = time.sleep


class ExportTask(BackgroundTaskThread):
    """Runs one export off the UI thread, shows progress, and reports the outcome in a dialog and the log.

    The task can be cancelled from Binary Ninja's task list, also while it
    waits for analysis to finish.  ``outcome`` is
    ``"done"``, ``"empty"`` (nothing qualified, nothing written),
    ``"cancelled"`` or ``"failed"``.
    """

    def __init__(self, label: str, job: Job, *, bv: Any = None, wait_for_analysis: bool = False,
                 title: str | None = None) -> None:
        BackgroundTaskThread.__init__(self, f"{TITLE}: {label}...", True)
        self.label = label
        self.title = title or label
        self.job = job
        self.bv = bv
        self.wait_for_analysis = wait_for_analysis
        self.report: bn_adapter.ExportReport | None = None
        self.error: str | None = None
        self.outcome: str | None = None

    def _update_progress(self, message: str) -> None:
        if self.cancelled:
            raise bn_adapter.ExportCancelled("cancelled")
        self.progress = f"{TITLE}: {self.label}: {message}"

    def _wait_for_analysis(self) -> None:
        """Poll until analysis is idle, so that cancelling the task works while it waits.

        (``update_analysis_and_wait`` would block the task until analysis
        ends, ignoring a cancel request.)  Analysis counts as finished once it
        is seen idle on two polls in a row, which skips the short idle gaps
        between analysis phases.
        """
        idle = 0
        while True:
            if self.cancelled:
                raise bn_adapter.ExportCancelled("cancelled")
            if bn_adapter.analysis_running(self.bv):
                idle = 0
                self.progress = f"{TITLE}: waiting for analysis to finish (cancel to stop waiting)..."
            else:
                idle += 1
                if idle >= _IDLE_POLLS:
                    return
            _sleep(ANALYSIS_POLL_SECONDS)

    def run(self) -> None:
        try:
            if self.wait_for_analysis and self.bv is not None:
                self._wait_for_analysis()
            self._update_progress("starting")
            self.report = self.job(self._update_progress)
        except bn_adapter.ExportCancelled:
            self.outcome = "cancelled"
            log_info(f"{TITLE}: {self.label} cancelled; no files were written")
            return
        except bn_adapter.NothingToExport as exc:
            self.outcome = "empty"
            self.error = exc.explanation
            log_warn(f"{TITLE}: {exc.explanation}")
            _message(exc.explanation, binaryninja.MessageBoxIcon.WarningIcon)
            return
        except (SymbolExporterError, OSError) as exc:
            self._fail(str(exc), f"{self.label} failed: {exc}")
            return
        except Exception as exc:  # noqa: BLE001 - never let the worker thread die silently
            self._fail(f"{type(exc).__name__}: {exc}", f"{self.label} failed unexpectedly: {type(exc).__name__}: {exc}")
            return
        self.outcome = "done"
        report = self.report
        log_info(f"{TITLE}: {report.summary()}")
        if report.skipped:
            details = "; ".join(report.skipped_details)
            log_warn(f"{TITLE}: {report.skipped} entries could not be exported" + (f": {details}" if details else ""))
        incomplete = report.incomplete_lines()
        if incomplete:
            log_warn(f"{TITLE}: described incompletely (format or work limits): " + "; ".join(incomplete))
        binaryninja.show_markdown_report(f"{TITLE}: {self.title}", report.markdown(), report.markdown())

    def _fail(self, error: str, text: str) -> None:
        self.outcome = "failed"
        self.error = error
        log_error(f"{TITLE}: {text}")
        _message(f"{text[0].upper()}{text[1:]}\n\nNo files were written or changed.", binaryninja.MessageBoxIcon.ErrorIcon)


def _text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, bytes):
        value = value.decode("utf-8", "replace")
    text = str(value).strip()
    return text or None


def _analysis_choice(bv: Any) -> bool | None:
    """Whether to wait for analysis first: ``False`` (no need, or export now), ``True`` (wait), ``None`` (cancel)."""
    if not bn_adapter.analysis_running(bv):
        return False
    answer = _message(
        "Binary Ninja is still analysing this binary, so functions and names found later would be missing.\n\n"
        "Yes: wait for the analysis to finish, then export.\nNo: export what is known now.\nCancel: do not export.",
        binaryninja.MessageBoxIcon.QuestionIcon, binaryninja.MessageBoxButtonSet.YesNoCancelButtonSet)
    if answer == binaryninja.MessageBoxButtonResult.YesButton:
        return True
    if answer == binaryninja.MessageBoxButtonResult.NoButton:
        return False
    return None


def _start(label: str, job: Job, bv: Any, wait: bool, title: str) -> ExportTask:
    task = ExportTask(label, job, bv=bv, wait_for_analysis=wait, title=title)
    task.start()
    return task


def export_symbol_file_command(bv: Any) -> ExportTask | None:
    wait = _analysis_choice(bv)
    if wait is None:
        return None
    path = _text(binaryninja.get_save_filename_input("Export ELF symbol file", "*.elf",
                                                     bn_adapter.bundle_stem(bv) + ".sym.elf"))
    if path is None:
        return None
    options = load_options(bv)
    return _start("exporting ELF symbol file",
                  lambda progress: bn_adapter.export_symbol_file(bv, path, options, progress=progress), bv, wait,
                  "ELF Symbol File")


def export_linker_map_command(bv: Any) -> ExportTask | None:
    wait = _analysis_choice(bv)
    if wait is None:
        return None
    path = _text(binaryninja.get_save_filename_input("Export linker map", "*.map",
                                                     bn_adapter.bundle_stem(bv) + ".map"))
    if path is None:
        return None
    options = load_options(bv)
    return _start("exporting linker map",
                  lambda progress: bn_adapter.export_linker_map(bv, path, options, progress=progress), bv, wait,
                  "Linker Map")


def _confirm_overwrite(bv: Any, directory: str) -> bool:
    existing = [path for path in bn_adapter.bundle_paths(bv, directory) if os.path.lexists(path)]
    if not existing:
        return True
    names = "\n".join(os.path.basename(path) for path in existing)
    answer = _message(f"These files already exist in {os.path.abspath(directory)}:\n\n{names}\n\nReplace them?",
                      binaryninja.MessageBoxIcon.WarningIcon, binaryninja.MessageBoxButtonSet.YesNoButtonSet)
    return answer == binaryninja.MessageBoxButtonResult.YesButton


def export_bundle_command(bv: Any) -> ExportTask | None:
    wait = _analysis_choice(bv)
    if wait is None:
        return None
    stem = bn_adapter.bundle_stem(bv)
    directory = _text(binaryninja.get_directory_name_input(
        f"Folder for {stem}.sym.elf, {stem}.map, {stem}.gdb and {stem}.lldb"))
    if directory is None:
        return None
    base = bn_adapter.image_base(bv)
    answer = binaryninja.get_text_line_input(
        f"Runtime base address of the module in the debugged process (hex; leave empty for the image base "
        f"{base:#x}). GDB 'info proc mappings', LLDB 'image list' and WinDbg 'lm' show it:", TITLE)
    if answer is None:
        return None
    text = _text(answer)
    runtime = base
    if text is not None:
        try:
            runtime = parse_address(text)
        except SymbolExporterError as exc:
            log_error(f"{TITLE}: {exc}")
            _message(str(exc), binaryninja.MessageBoxIcon.ErrorIcon)
            return None
    if not _confirm_overwrite(bv, directory):
        return None
    options = load_options(bv)
    return _start("exporting GDB/LLDB bundle",
                  lambda progress: bn_adapter.export_bundle(bv, directory, options, runtime_base=runtime,
                                                            progress=progress), bv, wait, "GDB/LLDB Bundle")


COMMANDS: tuple[tuple[str, str, Callable[[Any], Any]], ...] = (
    ("Export ELF Symbol File...",
     "Write the view's function and data names, types and sections to an ELF symbol file with DWARF.",
     export_symbol_file_command),
    ("Export Linker Map...",
     "Write the view's function and data names to an MSVC-style linker map numbered by the binary's sections.",
     export_linker_map_command),
    ("Export GDB/LLDB Bundle...",
     "Write an ELF symbol file, a linker map, and GDB and LLDB scripts that load the symbols at a runtime base.",
     export_bundle_command),
)


def register() -> bool:
    """Register settings and commands once; later calls return False and do nothing."""
    global _REGISTERED
    if _REGISTERED:
        return False
    _register_settings()
    for name, description, action in COMMANDS:
        PluginCommand.register(f"{TITLE}\\{name}", description, action, _is_valid)
    _REGISTERED = True
    return True
