"""plugin.py: settings, option loading, command flows, dialogs and the background task."""

from __future__ import annotations

import os

import binaryninja as bn
import pytest

from symbol_exporter import bn_adapter, plugin
from symbol_exporter.core.errors import ExportError
from symbol_exporter.core.script_gen import check_script
from symbol_exporter.core.symbol_reader import read_symbol_file

YES, NO, CANCEL = bn.MessageBoxButtonResult.YesButton, bn.MessageBoxButtonResult.NoButton, \
    bn.MessageBoxButtonResult.CancelButton


@pytest.fixture
def registered(monkeypatch):
    monkeypatch.setattr(plugin, "_REGISTERED", False)
    assert plugin.register() is True
    return plugin


@pytest.fixture
def view() -> bn.BinaryView:
    bv = bn.BinaryView(b"\x00" * 0x4000, 0x10000, arch=bn.Architecture["x86_64"], filename="/bins/demo.elf")
    bv.add_function(0x11000, "main", size=0x20, return_type=bn.Type.int(4))
    bv.add_function(0x11020, None, size=0x10)
    bv.define_user_data_var(0x13000, bn.Type.int(4), "counter")
    return bv


def test_register_settings_and_commands(registered):
    assert bn.Settings.groups == {plugin.SETTINGS_GROUP: "Symbol Exporter"}
    assert set(bn.Settings.schema) == {key for key, _ in plugin.SETTINGS}
    assert bn.Settings.rejected == []
    names = [command.name for command in bn.PluginCommand.registered]
    assert names == [f"Symbol Exporter\\{name}" for name, _, _ in plugin.COMMANDS]
    assert names[-1] == "Symbol Exporter\\Export GDB/LLDB Bundle..."
    assert all(command.kind == "view" and command.description for command in bn.PluginCommand.registered)
    assert plugin.register() is False
    assert len(bn.PluginCommand.registered) == len(plugin.COMMANDS)


def test_settings_registration_failures_are_logged(monkeypatch):
    monkeypatch.setattr(bn.Settings, "register_setting", lambda self, key, properties: False)
    plugin._register_settings()
    assert sum("could not register setting" in text for level, text in bn.LOG if level == "warn") == len(
        plugin.SETTINGS)


def test_setting_descriptions_tell_the_truth():
    settings = dict(plugin.SETTINGS)
    assert "MSVC" in settings["symbol_exporter.useRawNames"]["description"]
    assert "cannot demangle" in settings["symbol_exporter.useRawNames"]["description"]
    assert "__elf_header" in settings["symbol_exporter.includeAutoNames"]["description"]
    assert settings["symbol_exporter.includeLocalLabels"]["default"] is False
    assert settings["symbol_exporter.includeImportStubs"]["default"] is True


def test_load_options_follow_settings(registered, view):
    assert plugin.load_options(view) == bn_adapter.ExportOptions()
    settings = bn.Settings()
    settings.set_bool("symbol_exporter.includeDwarf", False)
    settings.set_bool("symbol_exporter.includeDataSymbols", False)
    settings.set_bool("symbol_exporter.includeAutoNames", False)
    settings.set_bool("symbol_exporter.useRawNames", False)
    settings.set_bool("symbol_exporter.includeImportStubs", False)
    settings.set_bool("symbol_exporter.includeLocalLabels", True)
    settings.set_integer("symbol_exporter.verifyLimit", 5000)
    options = plugin.load_options(view)
    assert options == bn_adapter.ExportOptions(include_data=False, include_auto_names=False, use_raw_names=False,
                                               include_dwarf=False, verify_limit=1000, include_import_stubs=False,
                                               include_local_labels=True)
    settings.set_integer("symbol_exporter.verifyLimit", -3)
    assert plugin.load_options(view).verify_limit == 0


def test_load_options_without_registered_settings(view):
    assert plugin.load_options(view) == bn_adapter.ExportOptions()


def test_settings_follow_the_package_naming_rule():
    """One group named after the package; each key aliases the key earlier releases used."""
    assert plugin.SETTINGS_GROUP == "symbol_exporter" == plugin.__name__.split(".")[-2]
    assert plugin.LEGACY_SETTINGS_GROUP == "symbolExporter"
    for key, properties in plugin.SETTINGS:
        group, _, name = key.partition(".")
        assert group == plugin.SETTINGS_GROUP and name and "." not in name, key
        assert properties["aliases"] == [f"symbolExporter.{name}"], key
    assert len({key for key, _ in plugin.SETTINGS}) == len(plugin.SETTINGS)


def test_values_saved_under_the_earlier_keys_carry_over(monkeypatch, view):
    """A user who changed settings in an earlier release keeps them after the keys were renamed."""
    bn.Settings.values.update({
        "symbolExporter.includeDwarf": False,
        "symbolExporter.includeLocalLabels": True,
        "symbolExporter.verifyLimit": 5,
        "symbolExporter.useRawNames": False,
        "symbol_exporter.useRawNames": True,  # already set under the new key: that value wins
    })
    monkeypatch.setattr(plugin, "_REGISTERED", False)
    assert plugin.register() is True
    assert bn.Settings.rejected == []
    settings = bn.Settings()
    assert settings.get_bool("symbol_exporter.includeDwarf") is False
    assert settings.get_bool("symbol_exporter.includeLocalLabels") is True
    assert settings.get_integer("symbol_exporter.verifyLimit") == 5
    assert plugin.load_options(view) == bn_adapter.ExportOptions(include_dwarf=False, include_local_labels=True,
                                                                 verify_limit=5, use_raw_names=True)
    assert not any(key.startswith("symbolExporter.") for key in bn.Settings.values)  # moved to the new keys
    assert settings.get_bool("symbolExporter.includeDwarf") is False  # the earlier key resolves to the new one
    # Registering again (a second install in the same process) keeps the carried-over values and warns nothing.
    plugin._register_settings()
    assert settings.get_bool("symbol_exporter.includeDwarf") is False
    assert not any("could not register setting" in text for _, text in bn.LOG)


def test_is_valid():
    assert plugin._is_valid(bn.BinaryView(b"", arch=bn.Architecture["x86"])) is True
    assert plugin._is_valid(bn.BinaryView(b"")) is False
    assert plugin._is_valid(None) is False

    class Broken:
        @property
        def arch(self):
            raise RuntimeError("closed")

    assert plugin._is_valid(Broken()) is False


def test_export_symbol_file_command(registered, view, tmp_path):
    target = tmp_path / "demo.sym.elf"
    bn.queue_response("save_filename", str(target))
    task = plugin.export_symbol_file_command(view)
    assert task is not None and task.finished and task.error is None and task.outcome == "done"
    assert bn.BackgroundTaskThread.started == [task]
    assert bn.PROMPTS == [("save_filename", "Export ELF symbol file")]
    result = read_symbol_file(target.read_bytes(), 0x10000)
    assert [s.name for s in result.symbols] == ["main", "sub_11020", "counter"]
    assert result.has_dwarf
    assert any(level == "info" and "exported 2 functions, 1 data symbol and 1 type" in text
               for level, text in bn.LOG)
    ((title, contents, plaintext),) = bn.REPORTS
    assert title == "Symbol Exporter: ELF Symbol File" and str(target) in contents
    assert "add-symbol-file" in contents and "target modules add" in contents and plaintext == contents
    assert bn.MESSAGES == []


def test_export_commands_cancelled(registered, view):
    assert plugin.export_symbol_file_command(view) is None
    assert plugin.export_linker_map_command(view) is None
    assert plugin.export_bundle_command(view) is None
    bn.queue_response("directory", "/tmp")
    assert plugin.export_bundle_command(view) is None  # runtime-address prompt cancelled
    assert bn.BackgroundTaskThread.started == []
    bn.queue_response("save_filename", "   ")
    assert plugin.export_symbol_file_command(view) is None


def test_export_linker_map_command(registered, view, tmp_path):
    target = tmp_path / "demo.map"
    bn.queue_response("save_filename", str(target))
    task = plugin.export_linker_map_command(view)
    assert task.error is None and target.read_text(encoding="utf-8").startswith(" demo\n")
    assert any("exported 2 functions and 1 data symbol to" in text for _, text in bn.LOG)
    assert "types" not in bn.REPORTS[0][1].splitlines()[0]


@pytest.mark.parametrize("answer, runtime", [("", 0x10000), (b"  ", 0x10000), ("0x7ff600000000", 0x7FF600000000),
                                             (b"00007ff6`00000000", 0x7FF600000000)])
def test_export_bundle_command(registered, view, tmp_path, answer, runtime):
    bn.queue_response("directory", str(tmp_path))
    bn.queue_response("text_line", answer)
    task = plugin.export_bundle_command(view)
    assert task.error is None and task.report is not None
    assert sorted(os.listdir(tmp_path)) == ["demo.elf.gdb", "demo.elf.lldb", "demo.elf.map", "demo.elf.sym.elf"]
    gdb = check_script((tmp_path / "demo.elf.gdb").read_text(encoding="utf-8"), "gdb")
    assert gdb.variables == (("$sym_base", runtime),) and gdb.addresses[1] == runtime + 0x1000
    assert "0x10000" in bn.PROMPTS[1][1] and "info proc mappings" in bn.PROMPTS[1][1]
    assert "demo.elf.sym.elf" in bn.PROMPTS[0][1] and "demo.elf.lldb" in bn.PROMPTS[0][1]
    assert bn.MESSAGES == [] and "source " in bn.REPORTS[0][1]


def test_export_bundle_command_rejects_bad_addresses(registered, view, tmp_path):
    bn.queue_response("directory", str(tmp_path))
    bn.queue_response("text_line", "not-an-address")
    assert plugin.export_bundle_command(view) is None
    assert bn.MESSAGES and bn.MESSAGES[0][2] == bn.MessageBoxIcon.ErrorIcon
    assert any(level == "error" for level, _ in bn.LOG)
    assert os.listdir(tmp_path) == []


@pytest.mark.parametrize("confirm, written", [(NO, False), (YES, True)])
def test_export_bundle_command_asks_before_replacing_files(registered, view, tmp_path, confirm, written):
    (tmp_path / "demo.elf.gdb").write_text("# my edits", encoding="utf-8")
    bn.queue_response("directory", str(tmp_path))
    bn.queue_response("text_line", "")
    bn.queue_response("message_box", confirm)
    task = plugin.export_bundle_command(view)
    (_, text, icon), = bn.MESSAGES
    assert "demo.elf.gdb" in text and "Replace them?" in text and icon == bn.MessageBoxIcon.WarningIcon
    assert "demo.elf.map" not in text
    assert (task is not None) is written
    edited = (tmp_path / "demo.elf.gdb").read_text(encoding="utf-8")
    assert (edited == "# my edits") is not written


class AnalysisClock:
    """Stands in for ``time.sleep`` while a task waits: analysis finishes after ``busy`` polls."""

    def __init__(self, bv, busy: int) -> None:
        self.bv = bv
        self.busy = busy
        self.sleeps = 0
        self.on_sleep = None

    def __call__(self, seconds: float) -> None:
        assert seconds == plugin.ANALYSIS_POLL_SECONDS
        self.sleeps += 1
        if self.on_sleep is not None:
            self.on_sleep(self.sleeps)
        if self.sleeps >= self.busy:
            self.bv.analysis_progress = bn.AnalysisProgress(bn.AnalysisState.IdleState)


@pytest.mark.parametrize("answer, sleeps, started", [(YES, 3 + 1, True), (NO, 0, True), (CANCEL, 0, False)])
def test_commands_offer_to_wait_for_analysis(registered, tmp_path, monkeypatch, answer, sleeps, started):
    bv = bn.BinaryView(b"\x00" * 0x4000, 0x10000, arch=bn.Architecture["x86_64"],
                       analysis_state=bn.AnalysisState.AnalyzeState)
    bv.add_function(0x11000, "main", size=4)
    clock = AnalysisClock(bv, busy=3)
    monkeypatch.setattr(plugin, "_sleep", clock)
    bn.queue_response("message_box", answer)
    bn.queue_response("save_filename", str(tmp_path / "out.map"))
    task = plugin.export_linker_map_command(bv)
    assert "still analysing" in bn.MESSAGES[0][1] and bn.MESSAGES[0][2] == bn.MessageBoxIcon.QuestionIcon
    # Waiting polls (it never blocks in update_analysis_and_wait) and needs one extra idle poll to finish.
    assert (task is not None) is started and clock.sleeps == sleeps and bv.analysis_waits == 0
    assert (tmp_path / "out.map").exists() is started


@pytest.mark.parametrize("state", [bn.AnalysisState.HoldState, bn.AnalysisState.InitialState])
def test_held_analysis_does_not_offer_to_wait(registered, tmp_path, monkeypatch, state):
    bv = bn.BinaryView(b"\x00" * 0x4000, 0x10000, arch=bn.Architecture["x86_64"], analysis_state=state)
    bv.add_function(0x11000, "main", size=4)
    clock = AnalysisClock(bv, busy=10 ** 9)  # a held analysis never becomes idle by itself
    monkeypatch.setattr(plugin, "_sleep", clock)
    bn.queue_response("save_filename", str(tmp_path / "out.map"))
    task = plugin.export_linker_map_command(bv)
    assert task is not None and clock.sleeps == 0
    assert not any("still analysing" in message[1] for message in bn.MESSAGES)
    assert (tmp_path / "out.map").exists()


def test_waiting_for_analysis_can_be_cancelled(registered, tmp_path, monkeypatch):
    bv = bn.BinaryView(b"\x00" * 0x4000, 0x10000, arch=bn.Architecture["x86_64"],
                       analysis_state=bn.AnalysisState.AnalyzeState)
    bv.add_function(0x11000, "main", size=4)
    started = []
    task = plugin.ExportTask("exporting linker map", lambda progress: started.append(progress), bv=bv,
                             wait_for_analysis=True)
    clock = AnalysisClock(bv, busy=10 ** 9)  # analysis never finishes
    progress_seen = []

    def cancel_on_third(count):
        progress_seen.append(task.progress)
        if count == 3:
            task.cancel()  # the user cancels the task in the task list while it waits

    clock.on_sleep = cancel_on_third
    monkeypatch.setattr(plugin, "_sleep", clock)
    task.start()
    assert task.outcome == "cancelled" and started == [] and clock.sleeps == 3
    assert progress_seen[0] == "Symbol Exporter: waiting for analysis to finish (cancel to stop waiting)..."
    assert bn.MESSAGES == [] and bn.REPORTS == [] and os.listdir(tmp_path) == []


def test_waiting_resets_when_analysis_resumes(monkeypatch):
    """A single idle poll between analysis phases does not end the wait."""
    states = iter([bn.AnalysisState.AnalyzeState, bn.AnalysisState.IdleState, bn.AnalysisState.AnalyzeState,
                   bn.AnalysisState.IdleState, bn.AnalysisState.IdleState])
    bv = bn.BinaryView(b"\x00" * 0x100, 0x10000, arch=bn.Architecture["x86_64"])
    polls = []

    def running(view):
        polls.append(next(states))
        return polls[-1] != bn.AnalysisState.IdleState

    monkeypatch.setattr(bn_adapter, "analysis_running", running)
    monkeypatch.setattr(plugin, "_sleep", lambda seconds: None)
    done = []
    task = plugin.ExportTask("exporting", lambda progress: done.append(True) or bn_adapter.ExportReport(
        ("x",), 1, 0, 0, 0), bv=bv, wait_for_analysis=True)
    task.start()
    assert len(polls) == 5 and done == [True] and task.outcome == "done"


def test_empty_exports_warn_and_write_nothing(registered, tmp_path):
    bv = bn.BinaryView(b"\x00" * 0x100, 0x10000, arch=bn.Architecture["x86"])
    bv.add_function(0x10010, None, size=4)
    bn.Settings().set_bool("symbol_exporter.includeAutoNames", False)
    bn.queue_response("save_filename", str(tmp_path / "out.elf"))
    task = plugin.export_symbol_file_command(bv)
    assert task.outcome == "empty" and task.report is None
    ((_, text, icon),) = bn.MESSAGES
    assert icon == bn.MessageBoxIcon.WarningIcon and "Export Generated Names" in text
    assert os.listdir(tmp_path) == [] and bn.REPORTS == []
    assert any(level == "warn" and "Nothing was exported" in text for level, text in bn.LOG)


def test_failed_export_is_reported_not_raised(registered, view, tmp_path):
    bn.queue_response("save_filename", str(tmp_path / "missing" / "out.elf"))
    task = plugin.export_symbol_file_command(view)
    assert task.finished and task.report is None and task.error and task.outcome == "failed"
    assert any(level == "error" and "failed" in text for level, text in bn.LOG)
    ((_, text, icon),) = bn.MESSAGES
    assert icon == bn.MessageBoxIcon.ErrorIcon and "No files were written or changed." in text
    assert text.startswith("Exporting ELF symbol file failed")


def test_export_task_error_paths():
    def export_error(progress):
        raise ExportError("unsupported architecture")

    def crash(progress):
        raise RuntimeError("boom")

    failing = plugin.ExportTask("exporting", export_error)
    failing.start()
    assert failing.error == "unsupported architecture" and failing.finished
    crashing = plugin.ExportTask("exporting", crash)
    crashing.start()
    assert crashing.error == "RuntimeError: boom"
    assert [level for level, _ in bn.LOG] == ["error", "error"]
    assert [icon for _, _, icon in bn.MESSAGES] == [bn.MessageBoxIcon.ErrorIcon] * 2
    skipped = plugin.ExportTask("exporting", lambda progress: bn_adapter.ExportReport(
        ("x",), 1, 0, 0, 3, skipped_details=("a at 0x1: why",)))
    skipped.start()
    assert skipped.error is None and skipped.outcome == "done"
    assert [level for level, _ in bn.LOG][-2:] == ["info", "warn"]
    assert "3 entries could not be exported: a at 0x1: why" in bn.LOG[-1][1]
    assert skipped.can_cancel and skipped.progress == "Symbol Exporter: exporting: starting"


def test_export_task_progress_and_cancellation():
    seen = []

    def job(progress):
        progress("collecting functions (0/10)")
        seen.append(task.progress)
        task.cancel()
        progress("collecting functions (5/10)")
        raise AssertionError("not reached")

    task = plugin.ExportTask("exporting", job)
    task.start()
    assert seen == ["Symbol Exporter: exporting: collecting functions (0/10)"]
    assert task.outcome == "cancelled" and task.report is None and task.error is None
    assert bn.MESSAGES == [] and bn.REPORTS == []
    assert any("cancelled; no files were written" in text for _, text in bn.LOG)


def test_decorated_map_names_setting_is_off_by_default_and_loaded(registered, view):
    settings = dict(plugin.SETTINGS)
    assert settings["symbol_exporter.mapDecoratedNames"]["default"] is False
    assert "link.exe /MAP" in settings["symbol_exporter.mapDecoratedNames"]["description"]
    assert plugin.load_options(view).map_decorated_names is False
    bn.Settings().set_bool("symbol_exporter.mapDecoratedNames", True)
    assert plugin.load_options(view) == bn_adapter.ExportOptions(map_decorated_names=True)


def test_export_task_warns_about_details_cut_by_limits():
    task = plugin.ExportTask("exporting", lambda progress: bn_adapter.ExportReport(
        ("x",), 1, 0, 0, 0, incomplete=(("ranges", 2), ("params", 1))))
    task.start()
    assert task.outcome == "done"
    assert [level for level, _ in bn.LOG] == ["info", "warn"]
    text = bn.LOG[-1][1]
    assert text.startswith("Symbol Exporter: described incompletely (format or work limits): ")
    assert "separate address ranges, described by their entry chunk only: 2" in text
    assert "parameters, exported without a prototype: 1" in text
    clean = plugin.ExportTask("exporting", lambda progress: bn_adapter.ExportReport(("x",), 1, 0, 0, 0))
    clean.start()
    assert [level for level, _ in bn.LOG] == ["info", "warn", "info"]
