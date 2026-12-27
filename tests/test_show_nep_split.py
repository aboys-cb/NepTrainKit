#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Guardrail tests for the ShowNepWidget modular split."""
from __future__ import annotations

import ast
import importlib
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch
import xml.etree.ElementTree as ET

import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QTranslator
from PySide6.QtWidgets import QApplication

import NepTrainKit.ui.pages.show_nep as show_nep
from NepTrainKit.ui.pages.show_nep import ShowNepWidget


ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = ROOT / "src"
SHOW_NEP_PAGE_PATH = SRC_ROOT / "NepTrainKit" / "ui" / "pages" / "show_nep.py"
SHOW_NEP_VIEWS_DIR = SRC_ROOT / "NepTrainKit" / "ui" / "views" / "show_nep"
ZH_TS_PATH = SRC_ROOT / "NepTrainKit" / "translations" / "neptrainkit_zh_CN.ts"
ZH_QM_PATH = SRC_ROOT / "NepTrainKit" / "translations" / "neptrainkit_zh_CN.qm"


def _app() -> QApplication:
    return QApplication.instance() or QApplication([])


def _dispose(widget) -> None:
    app = QApplication.instance()
    if app is not None:
        app.processEvents()
    widget.close()
    widget.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    if app is not None:
        app.processEvents()


def _load_update_translations():
    spec = importlib.util.spec_from_file_location(
        "update_translations_show_nep_split_check",
        ROOT / "tools" / "update_translations.py",
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_show_nep_page_line_count_converged():
    line_count = len(SHOW_NEP_PAGE_PATH.read_text(encoding="utf-8").splitlines())
    assert line_count < 1400, (
        f"Expected show_nep.py to stay slim (< 1400 lines), got {line_count}"
    )


@pytest.mark.parametrize(
    ("module_name", "expected_symbols"),
    [
        (
            "NepTrainKit.ui.views.show_nep",
            (
                "_LoadCompletionRelay",
                "_OUTPUTS_ONLY",
                "RESULT_DATA_FILE_FILTER",
                "set_work_path",
                "set_dataset",
                "check_nep_result",
                "refresh_validation_chip",
                "update_nep_model_combo",
                "export_structures",
                "open_training_set_audit",
                "update_dataset_info",
            ),
        ),
        (
            "NepTrainKit.ui.views.show_nep.loader",
            (
                "_tr",
                "RESULT_DATA_FILE_FILTER",
                "_LoadCompletionRelay",
                "_set_loading_tip_content",
                "set_work_path",
                "set_dataset",
                "check_nep_result",
                "reload_with_nep_file",
                "start_result_load",
                "finish_result_load",
                "stop_loading",
            ),
        ),
        (
            "NepTrainKit.ui.views.show_nep.validation_bridge",
            (
                "_tr",
                "resolve_tr",
                "resolve_show_nep_symbol",
                "_OUTPUTS_ONLY",
                "_model_file_digest",
                "_display_model_name",
                "_result_cache_key",
                "_can_store_result_in_cache",
                "_format_provenance_status",
                "_provenance_tooltip_lines",
                "on_nep_model_changed",
                "update_nep_model_combo",
                "associate_model_version",
                "refresh_validation_chip",
                "save_validation_model",
                "toggle_validation_star",
                "open_validation_scorecard",
            ),
        ),
        (
            "NepTrainKit.ui.views.show_nep.actions",
            (
                "_tr",
                "_ARROW_DFT_FORCE",
                "_ARROW_ML_FORCE",
                "_ARROW_FORCE_ERROR",
                "export_structures",
                "export_current_structure",
                "refresh_export_actions",
                "navigation_indices",
                "start_play",
                "inject_ml_arrow_vectors",
                "show_current_structure",
                "start_structure_analysis",
                "drop_all_reject",
                "apply_structure_filter_result",
                "open_training_set_audit",
                "select_structure_indices",
                "update_dataset_info",
            ),
        ),
    ],
)
def test_show_nep_submodules_import_independently(
    module_name: str,
    expected_symbols: tuple[str, ...],
):
    module = importlib.import_module(module_name)
    for symbol in expected_symbols:
        assert hasattr(module, symbol), f"{module_name} missing expected symbol {symbol}"


@pytest.mark.parametrize(
    "module_name",
    (
        "NepTrainKit.ui.views.show_nep.validation_bridge",
        "NepTrainKit.ui.views.show_nep.loader",
        "NepTrainKit.ui.views.show_nep.actions",
    ),
)
def test_show_nep_submodules_import_without_loading_show_nep_page(
    module_name: str,
    tmp_path: Path,
):
    env = os.environ.copy()
    env.update(
        {
            "PYTHONPATH": str(SRC_ROOT),
            "QT_QPA_PLATFORM": "offscreen",
            "HOME": str(tmp_path / "home"),
            "XDG_CONFIG_HOME": str(tmp_path / "config"),
            "LOCALAPPDATA": str(tmp_path / "localappdata"),
            "NEPTRAINKIT_LIBRARY": str(tmp_path / "library"),
            "NEPTRAINKIT_RUNTIME_ROOT": str(tmp_path / "runtime"),
        }
    )
    script = (
        "import importlib, sys\n"
        f"importlib.import_module({module_name!r})\n"
        "assert 'NepTrainKit.ui.pages.show_nep' not in sys.modules\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, (
        f"Independent import failed for {module_name}:\n"
        f"stderr:\n{result.stderr}\nstdout:\n{result.stdout}"
    )


def test_show_nep_submodules_pin_translation_context_to_show_nep_widget():
    root = ET.parse(ZH_TS_PATH).getroot()
    widget_catalog: dict[str, str] = {}
    for ctx in root.findall("context"):
        if (ctx.findtext("name") or "") != "ShowNepWidget":
            continue
        for message in ctx.findall("message"):
            translation = message.find("translation")
            if translation is None or translation.get("type") in {
                "obsolete",
                "vanished",
                "unfinished",
            }:
                continue
            source = message.findtext("source") or ""
            text = (translation.text or "").strip()
            if text:
                widget_catalog[source] = text

    update_mod = _load_update_translations()
    helper_contexts = update_mod._helper_contexts()

    checked = 0
    for path in sorted(SHOW_NEP_VIEWS_DIR.glob("*.py")):
        if path.name == "__init__.py":
            continue
        rel = path.relative_to(SRC_ROOT / "NepTrainKit").as_posix()
        assert helper_contexts.get(rel) == "ShowNepWidget", (
            f"{rel} must register _tr with ShowNepWidget context"
        )
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            if (
                isinstance(node.func, ast.Name)
                and node.func.id == "_tr"
                and node.args
            ):
                arg = node.args[0]
                assert isinstance(arg, ast.Constant) and isinstance(arg.value, str), (
                    f"{path.name}:{node.lineno}: _tr() must take a string literal"
                )
                checked += 1
                assert arg.value in widget_catalog, (
                    f"{path.name}:{node.lineno}: {arg.value!r} missing from ShowNepWidget catalog"
                )
            elif (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "translate"
                and getattr(node.func.value, "id", "") == "QCoreApplication"
                and len(node.args) >= 2
                and isinstance(node.args[0], ast.Constant)
                and node.args[0].value == "ShowNepWidget"
                and isinstance(node.args[1], ast.Constant)
                and isinstance(node.args[1].value, str)
            ):
                checked += 1
                assert node.args[1].value in widget_catalog, (
                    f"{path.name}:{node.lineno}: {node.args[1].value!r} missing from ShowNepWidget catalog"
                )

    assert checked >= 50


def test_show_nep_contracts_and_reexports_preserved():
    for symbol in (
        "ShowNepWidget",
        "_LoadCompletionRelay",
        "_OUTPUTS_ONLY",
        "_DEFAULT_NEP_MODEL",
        "RESULT_DATA_FILE_FILTER",
        "_ARROW_DFT_FORCE",
        "_ARROW_ML_FORCE",
        "_ARROW_FORCE_ERROR",
        "_ARROW_DFT_MFORCE",
        "_ARROW_ML_MFORCE",
        "_ARROW_MFORCE_ERROR",
        "_model_file_digest",
        "_display_model_name",
        "_result_cache_key",
        "_can_store_result_in_cache",
        "_format_provenance_status",
        "_provenance_tooltip_lines",
        "_set_loading_tip_content",
        "MessageManager",
        "BackgroundTask",
        "run_in_thread",
        "call_path_dialog",
        "load_result_data",
        "StateToolTip",
        "supports_structure_arrows",
    ):
        assert hasattr(show_nep, symbol), f"show_nep missing re-exported symbol {symbol}"

    for attr in (
        "modelRegistryChanged",
        "showEvent",
        "hideEvent",
        "set_work_path",
        "set_dataset",
        "check_nep_result",
        "stop_loading",
        "_start_result_load",
        "_finish_result_load",
        "_queue_after_load",
        "_reload_with_nep_file",
        "_on_nep_model_changed",
        "_update_nep_model_combo",
        "_select_loaded_model",
        "_associate_model_version",
        "refresh_validation_chip",
        "save_validation_model",
        "toggle_validation_star",
        "open_validation_scorecard",
        "export_all_structures",
        "export_active_structures",
        "export_selected_structures",
        "export_removed_structures",
        "export_current_structure",
        "show_arrow_dialog",
        "show_current_structure",
        "_start_structure_analysis",
        "_drop_all_reject",
        "open_training_set_audit",
        "open_training_set_distribution",
        "select_structure_indices",
        "update_dataset_info",
    ):
        assert hasattr(ShowNepWidget, attr), f"ShowNepWidget missing expected attribute {attr}"

    assert not hasattr(ShowNepWidget, "import_validation_benchmark")


def test_show_nep_module_patches_propagate_into_split_modules(tmp_path: Path):
    # 1. loader: load_result_data + MessageManager patches on show_nep
    xyz = tmp_path / "train.xyz"
    xyz.touch()
    loader_probe = SimpleNamespace(
        _nep_result_cache={},
        _invalidate_background_jobs=Mock(),
        _refresh_export_actions=Mock(),
        _stop_playback=Mock(),
        _nep_options_for_open=Mock(return_value={}),
        tr=lambda text: text,
    )
    with (
        patch("NepTrainKit.ui.pages.show_nep.load_result_data", return_value=None) as load_mock,
        patch("NepTrainKit.ui.pages.show_nep.MessageManager") as msg_mock,
    ):
        ShowNepWidget.check_nep_result(loader_probe, str(xyz))
    load_mock.assert_called_once()
    msg_mock.send_warning_message.assert_called_once_with("unsupported file format")

    # 2. validation_bridge: MessageManager patch on show_nep
    val_probe = SimpleNamespace(
        _validation_service=Mock(side_effect=RuntimeError("boom")),
        _validation_model_id=1,
        _validation_starred=False,
        _validation_hash="abc",
        refresh_validation_chip=Mock(),
        modelRegistryChanged=Mock(),
        tr=lambda text: text,
    )
    with patch("NepTrainKit.ui.pages.show_nep.MessageManager") as msg_mock:
        ShowNepWidget.toggle_validation_star(val_probe)
    msg_mock.send_error_message.assert_called_once_with("boom")

    # 3. actions: call_path_dialog + BackgroundTask patches on show_nep
    export_fn = Mock()
    export_probe = SimpleNamespace(
        nep_result_data=SimpleNamespace(
            structure=SimpleNamespace(now_data=[object()], remove_data=[object()]),
            select_index={0},
            prepare_export=Mock(return_value=export_fn),
        ),
        _dataset_ready=lambda: True,
        _choose_export_format=lambda: ("xyz", True, None),
    )
    worker = Mock()
    with (
        patch("NepTrainKit.ui.pages.show_nep.call_path_dialog", return_value=str(tmp_path / "out.xyz")) as dlg_mock,
        patch("NepTrainKit.ui.pages.show_nep.BackgroundTask", return_value=worker) as task_mock,
    ):
        ShowNepWidget._export_structures(export_probe, "active")
    dlg_mock.assert_called_once()
    task_mock.assert_called_once()
    worker.start_work.assert_called_once_with(export_fn, str(tmp_path / "out.xyz"))

    # 4. actions: run_in_thread patch on show_nep
    analysis_probe = ShowNepWidget.__new__(ShowNepWidget)
    dataset = object()
    analysis_probe.nep_result_data = dataset
    analysis_probe._structure_analysis_job_id = 1
    analysis_probe._structure_analysis_cache = {}
    analysis_probe._phase_evidence_dataset_id = None
    analysis_probe._phase_evidence_lookup = {}
    analysis_probe._track_worker_thread = MagicMock()
    with patch("NepTrainKit.ui.pages.show_nep.run_in_thread", return_value="thread-token") as thread_mock:
        analysis_probe._start_structure_analysis(object(), 0, id(dataset), 1)
    thread_mock.assert_called_once()
    analysis_probe._track_worker_thread.assert_called_once_with("thread-token")


def test_show_nep_bilingual_rendering_across_split_modules(monkeypatch, tmp_path: Path):
    from NepTrainKit.core.validation import library as library_module
    from NepTrainKit.ui.views.show_nep import actions, loader, validation_bridge

    monkeypatch.setenv(library_module.ENV_VAR, str(tmp_path / "lib"))
    app = _app()

    # English (default without translator)
    en_widget = ShowNepWidget()
    try:
        assert en_widget.open_file_action.text() == "Open File…"
        assert en_widget.struct_index_label.text() == "Original index"
        assert en_widget.validation_status_action.text() == "Validation: no NEP model open"
        assert en_widget.validation_save_action.text() == "Save to project…"
        assert en_widget.validation_star_action.text() == "Star this version"
        assert en_widget.validation_scorecard_action.text() == "Open scorecard"
        assert en_widget.default_model_button.toolTip() == "Set as default potential"
        assert en_widget.auto_switch_button.toolTip() == "Play structures"
        combo_items = [en_widget.nep_model_combo.itemText(i) for i in range(en_widget.nep_model_combo.count())]
        assert "Automatic potential" in combo_items
        assert "View data only" in combo_items
        assert "Built-in nep89" in combo_items
    finally:
        _dispose(en_widget)

    # Chinese (compiled .qm loaded)
    translator = QTranslator(app)
    assert translator.load(str(ZH_QM_PATH))
    app.installTranslator(translator)
    zh_widget = None
    try:
        zh_widget = ShowNepWidget()
        assert zh_widget.open_file_action.text() == "打开文件…"
        assert zh_widget.struct_index_label.text() == "原始索引"
        # validation_bridge strings
        assert zh_widget.validation_status_action.text() == "验证：未打开 NEP 模型"
        assert zh_widget.validation_save_action.text() == "保存到项目…"
        assert zh_widget.validation_star_action.text() == "为此版本加星标"
        assert zh_widget.validation_scorecard_action.text() == "打开打分表"
        assert zh_widget.default_model_button.toolTip() == "设为默认势函数"
        combo_items = [zh_widget.nep_model_combo.itemText(i) for i in range(zh_widget.nep_model_combo.count())]
        assert "自动匹配势函数" in combo_items
        assert "仅查看数据" in combo_items
        assert "内置 nep89" in combo_items
        # actions strings
        assert zh_widget.auto_switch_button.toolTip() == "连续播放结构"
        with patch("NepTrainKit.ui.pages.show_nep.MessageManager") as msg_mock:
            zh_widget.open_training_set_audit()
        msg_mock.send_info_message.assert_called_once_with(
            "请先加载数据集，再运行训练集评估。"
        )
        # Direct submodule _tr() lookups hit ShowNepWidget context
        assert loader._tr("Loading") == "正在加载"
        assert loader._tr("Switching NEP model") == "正在切换 NEP 模型"
        assert validation_bridge._tr("Built-in nep89") == "内置 nep89"
        assert actions._tr("NEP data has not been loaded yet!") == "尚未加载 NEP 数据！"
        assert actions._tr("No bad structures tagged.") == "没有标记为异常的结构。"
    finally:
        if zh_widget is not None:
            _dispose(zh_widget)
        app.removeTranslator(translator)
