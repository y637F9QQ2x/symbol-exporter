"""The fake Binary Ninja package itself behaves like the parts of the API it stands in for."""

from __future__ import annotations

import sys

import binaryninja as bn
import pytest


def test_bytearray_backed_view():
    bv = bn.BinaryView(b"\x00" * 8, 0x1000, arch=bn.Architecture["x86"])
    assert (bv.start, bv.end, bv.length, bv.image_base) == (0x1000, 0x1008, 8, 0x1000)
    assert bv.write(0x1002, b"\xaa\xbb") == 2
    assert bv.read(0x1000, 4) == b"\x00\x00\xaa\xbb"
    assert bv.write(0x1007, b"\x01\x02\x03") == 1  # writes stop at the end of the view
    assert bv.read(0x1007, 10) == b"\x01"
    assert bv.read(0x2000, 4) == b"" and bv.read(0x1000, 0) == b"" and bv.write(0x5000, b"x") == 0
    assert bv.is_valid_offset(0x1007) and not bv.is_valid_offset(0x1008)
    assert [(s.start, s.end, s.readable, s.writable, s.executable) for s in bv.segments] == [
        (0x1000, 0x1008, True, False, True)]
    assert bv.get_segment_at(0x1004) is bv.segments[0] or bv.get_segment_at(0x1004).start == 0x1000
    assert bv.get_segment_at(0x3000) is None
    text = bv.add_section(".text", 0x1000, 4, bn.SectionSemantics.ReadOnlyCodeSectionSemantics)
    assert bv.sections == {".text": text} and text.end == 0x1004
    assert bv.get_sections_at(0x1002) == [text] and bv.get_sections_at(0x1006) == []
    assert bn.BinaryView(b"").segments == []


def test_symbols_functions_and_data_variables():
    bv = bn.BinaryView(b"", 0, arch=bn.Architecture["x86_64"])
    main = bv.add_function(0x10, "_Z4mainv", full_name="main()", short_name="main", size=8,
                           return_type=bn.Type.int(4))
    unnamed = bv.add_function(0x40)
    assert (main.name, main.symbol.raw_name, main.symbol.full_name, main.symbol.short_name) == (
        "_Z4mainv", "_Z4mainv", "main()", "main")
    assert unnamed.name == "sub_40" and unnamed.symbol.auto and not main.symbol.auto
    assert (main.total_bytes, main.lowest_address, main.highest_address) == (8, 0x10, 0x17)
    assert (unnamed.lowest_address, unnamed.highest_address, unnamed.total_bytes) == (0x40, 0x40, 0)
    assert main.arch.name == "x86_64" and str(main.return_type) == "int32_t" and main.view is bv
    assert bv.get_function_at(0x10) is main and bv.get_function_at(0x11) is None
    assert bv.get_symbol_at(0x10) is main.symbol and bv.get_symbol_at(0x40) is None
    variable = bv.define_user_data_var(0x100, bn.Type.int(8, False), "counter")
    assert bv.get_data_var_at(0x100) is variable and bv.data_vars == {0x100: variable}
    assert (variable.name, variable.address, variable.auto_discovered) == ("counter", 0x100, False)
    assert bv.define_user_data_var(0x200, bn.Type.bool()).name is None
    data_symbols = bv.get_symbols_of_type(bn.SymbolType.DataSymbol)
    assert [s.name for s in data_symbols] == ["counter"]
    assert [s.name for s in bv.get_symbols(0x100, 1)] == ["counter"]
    assert set(bv.symbols) == {"_Z4mainv", "counter"}
    bv.define_user_symbol(bn.Symbol("DataSymbol", 0x100, "renamed"))
    assert [s.name for s in bv.get_symbols_of_type(bn.SymbolType.DataSymbol)] == ["renamed"]
    assert bn.Symbol(bn.SymbolType.FunctionSymbol, 0, "f").binding == bn.SymbolBinding.NoBinding
    assert "renamed" in repr(bv.get_symbol_at(0x100))
    bv.define_user_type("size_t", bn.Type.int(8, False))
    assert bv.types == {"size_t": bv.get_type_by_name("size_t")}
    assert bn.Type.named_type_reference("size_t").target(bv) is bv.get_type_by_name("size_t")


def test_types_render_like_binary_ninja():
    arch = bn.Architecture["aarch64"]
    assert str(bn.Type.int(2, False)) == "uint16_t" and bool(bn.Type.int(2, False).signed) is False
    assert str(bn.Type.char()) == "char" and bool(bn.Type.char().signed)
    assert str(bn.Type.pointer(arch, bn.Type.void())) == "void*" and bn.Type.pointer(arch, bn.Type.void()).width == 8
    assert bn.Type.pointer(arch, bn.Type.char(), width=4).width == 4
    assert [str(bn.Type.float(width)) for width in (2, 4, 8, 10, 16)] == [
        "float16", "float", "double", "long double", "float128"]
    assert str(bn.Type.wide_char(4)) == "wchar32" and str(bn.Type.array(bn.Type.char(), 3)) == "char[3]"
    assert bn.Type.void().type_class == bn.TypeClass.VoidTypeClass and bn.Type.void().get_string() == "void"
    assert bn.Type.enumeration_type("enum E", 4).type_class == bn.TypeClass.EnumerationTypeClass
    assert bn.Type.structure_type("struct S", 12).width == 12
    assert repr(bn.Type.bool()) == "<type: bool>"
    with pytest.raises(KeyError):
        bn.Architecture["z80"]
    assert repr(arch) == "<arch: aarch64>"


def test_metadata_comments_and_undo():
    bv = bn.BinaryView(b"\x00")
    bv.store_metadata("key", {"a": 1})
    assert bv.query_metadata("key") == {"a": 1}
    bv.remove_metadata("key")
    with pytest.raises(KeyError):
        bv.query_metadata("key")
    bv.set_comment_at(0, "note")
    assert bv.get_comment_at(0) == "note"
    bv.set_comment_at(0, "")
    assert bv.get_comment_at(0) == ""
    func = bv.add_function(0, "f")
    func.set_comment_at(0, "inside")
    assert func.get_comment_at(0) == "inside"
    func.set_comment_at(0, "")
    assert func.get_comment_at(0) == ""
    with bv.undoable_transaction():
        bv.write(0, b"\x01")
    assert bv.transactions == 1 and bv.read(0, 1) == b"\x01"


def test_settings_validation_and_storage():
    settings = bn.Settings()
    assert settings.register_group("demo", "Demo")
    assert settings.register_setting("demo.flag", '{"title": "T", "type": "boolean", "default": true, '
                                                  '"description": "D"}')
    assert settings.contains("demo.flag") and settings.get_bool("demo.flag") is True
    assert settings.set_bool("demo.flag", False) and settings.get_bool("demo.flag") is False
    # A key is registered once, as in Binary Ninja: a second registration returns False and changes nothing.
    assert settings.register_setting("demo.flag", '{"title": "Other", "type": "boolean", "default": false, '
                                                  '"description": "D"}') is False
    assert bn.Settings.schema["demo.flag"]["title"] == "T" and bn.Settings.rejected == []
    assert settings.register_setting("demo.count", '{"title": "T", "type": "number", "default": 3, '
                                                   '"minValue": 0, "maxValue": 5, "description": "D"}')
    assert settings.set_integer("demo.count", 4) and settings.get_integer("demo.count") == 4
    assert settings.register_setting("demo.text", '{"title": "T", "type": "string", "default": "x", '
                                                  '"description": "D"}')
    assert settings.set_string("demo.text", "y") and settings.get_string("demo.text") == "y"
    assert not settings.set_bool("demo.missing", True)
    with pytest.raises(KeyError):
        settings.get_bool("demo.missing")
    rejected = {
        "nojson": "not json",
        "array": "[]",
        "other.group": '{"title": "T", "type": "boolean", "default": true, "description": "D"}',
        "notitle": '{"type": "boolean", "default": true, "description": "D"}',
        "badtype": '{"title": "T", "type": "float", "default": 1, "description": "D"}',
        "unknown": '{"title": "T", "type": "boolean", "default": true, "description": "D", "colour": 1}',
        "nodefault": '{"title": "T", "type": "boolean", "description": "D"}',
        "wrongdefault": '{"title": "T", "type": "number", "default": true, "description": "D"}',
        "outofrange": '{"title": "T", "type": "number", "default": 9, "maxValue": 5, "description": "D"}',
        "badscope": '{"title": "T", "type": "boolean", "default": true, "description": "D", "ignore": ["Nope"]}',
        "badalias": '{"title": "T", "type": "boolean", "default": true, "description": "D", "aliases": "old.x"}',
        "selfalias": '{"title": "T", "type": "boolean", "default": true, "description": "D", '
                     '"aliases": ["demo.selfalias"]}',
    }
    for name, properties in rejected.items():
        key = name if "." in name else f"demo.{name}"
        assert settings.register_setting(key, properties) is False, name
    assert len(bn.Settings.rejected) == len(rejected)


def test_settings_aliases_carry_stored_values_over():
    """Values saved under a deprecated key (listed in "aliases") become the new key's values."""
    settings = bn.Settings()
    bn.Settings.values.update({"oldGroup.flag": False, "oldGroup.count": 7, "oldGroup.kept": False, "demo.kept": True})
    assert settings.register_group("demo", "Demo")
    assert settings.register_setting("demo.flag", '{"title": "T", "type": "boolean", "default": true, '
                                                  '"description": "D", "aliases": ["oldGroup.flag"]}')
    assert settings.register_setting("demo.count", '{"title": "T", "type": "number", "default": 3, '
                                                   '"description": "D", "aliases": ["oldGroup.count"]}')
    assert settings.register_setting("demo.kept", '{"title": "T", "type": "boolean", "default": false, '
                                                  '"description": "D", "aliases": ["oldGroup.kept"]}')
    assert settings.register_setting("demo.fresh", '{"title": "T", "type": "boolean", "default": true, '
                                                   '"description": "D", "aliases": ["oldGroup.fresh"]}')
    assert settings.get_bool("demo.flag") is False and settings.get_integer("demo.count") == 7
    assert settings.get_bool("demo.kept") is True  # a value of the new key wins over the deprecated one
    assert settings.get_bool("demo.fresh") is True  # nothing saved: the default
    assert "oldGroup.flag" not in bn.Settings.values  # moved to the new key
    # The deprecated key resolves to the new one (as Binary Ninja 6.0's settings core does).
    assert settings.contains("oldGroup.flag") and settings.get_bool("oldGroup.flag") is False
    assert settings.set_integer("oldGroup.count", 9) and settings.get_integer("demo.count") == 9
    assert not settings.contains("oldGroup.unknown")


def test_commands_tasks_interaction_and_logging():
    bn.PluginCommand.register_for_address("A", "address command", lambda bv, addr: None)
    bn.PluginCommand.register_for_function("F", "function command", lambda bv, func: None, lambda bv, func: True)
    assert [(c.kind, c.name) for c in bn.PluginCommand.registered] == [("address", "A"), ("function", "F")]
    with pytest.raises(TypeError):
        bn.PluginCommand.register("X", "bad", "not callable")

    class Task(bn.BackgroundTaskThread):
        def run(self):
            self.progress = "working"

    task = Task("start", True)
    task.start()
    task.join()
    assert task.finished and task.progress == "working" and task.can_cancel and not task.cancelled
    task.cancel()
    assert task.cancelled and bn.BackgroundTaskThread.started == [task]
    bn.BackgroundTaskThread("plain").run()
    bn.queue_response("int", 5)
    bn.queue_response("address", 0x10)
    bn.queue_response("open_filename", "in.bin")
    assert bn.get_int_input("n", "t") == 5 and bn.get_address_input("a", "t") == 0x10
    assert bn.get_open_filename_input("open") == "in.bin" and bn.get_int_input("n", "t") is None
    bn.queue_response("text_line", b"raw")
    assert bn.interaction.get_text_line_input("p", "t") == b"raw"
    assert bn.show_message_box("T", "body") == bn.MessageBoxButtonResult.OKButton
    assert sys.modules["binaryninja.interaction"] is bn.interaction
    assert sys.modules["binaryninja.enums"].SymbolType is bn.SymbolType
    bn.log_debug("d")
    bn.log_info("i")
    bn.log_warn("w")
    bn.log_error("e")
    assert bn.LOG == [("debug", "d"), ("info", "i"), ("warn", "w"), ("error", "e")]
    assert bn.HighlightStandardColor.OrangeHighlightColor == 7 and bn.IS_FAKE
