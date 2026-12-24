"""Tests for pure-Python validation state, hidden-widget removal, detail split, and peer pages."""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from PySide6.QtCore import QCoreApplication, Qt
from PySide6.QtWidgets import QApplication, QWidget
from qfluentwidgets import ComboBox

from NepTrainKit import i18n
from NepTrainKit.core.validation import Library, ValidationService
from NepTrainKit.core.validation.service import ModelDraft
from NepTrainKit.ui.pages import data_manager as data_manager_module
from NepTrainKit.ui.views import model_library as model_library_module
from NepTrainKit.ui.views import validation_detail_panel as detail_panel_module
from NepTrainKit.ui.views.model_library import ModelLibraryWidget
from NepTrainKit.ui.views.validation_state import (
    StateSelectorProxy,
    StateToggleProxy,
    ValidationWorkspaceState,
)
from NepTrainKit.ui.views.validation_workspace import ValidationWorkspace
from test_validation_framework import MODEL_HEADER
from test_validation_ui import make_service as make_service
from test_validation_ui import scored as scored

ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = ROOT / "src"
VIEWS_ROOT = SRC_ROOT / "NepTrainKit" / "ui" / "views"


def _imported_modules(file_path: Path) -> list[str]:
    tree = ast.parse(file_path.read_text(encoding="utf-8-sig"), filename=str(file_path))
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imported.append(node.module)
    return imported


# -- pure-Python ValidationWorkspaceState ---------------------------------------

def test_validation_state_module_has_zero_qt_imports():
    state_path = VIEWS_ROOT / "validation_state.py"
    imports = _imported_modules(state_path)
    forbidden = [
        name
        for name in imports
        if name.startswith(("PySide6", "qfluentwidgets", "pyqtgraph", "NepTrainKit.ui"))
    ]
    assert forbidden == []


def test_validation_state_imports_in_headless_subprocess(tmp_path):
    state_path = VIEWS_ROOT / "validation_state.py"
    script = (
        "import importlib.util, json, sys\n"
        f"spec = importlib.util.spec_from_file_location('validation_state', {str(state_path)!r})\n"
        "module = importlib.util.module_from_spec(spec)\n"
        "sys.modules['validation_state'] = module\n"
        "spec.loader.exec_module(module)\n"
        "state = module.ValidationWorkspaceState(suite_id=3, current_model_id=10)\n"
        "state.set_comparison_models([11, 10, 12, 11])\n"
        "payload = {\n"
        "    'pyside': any(m == 'PySide6' or m.startswith('PySide6.') for m in sys.modules),\n"
        "    'fluent': any(m == 'qfluentwidgets' or m.startswith('qfluentwidgets.') for m in sys.modules),\n"
        "    'pyqtgraph': any(m == 'pyqtgraph' or m.startswith('pyqtgraph.') for m in sys.modules),\n"
        "    'selected': state.selected_model_ids(),\n"
        "}\n"
        "print(json.dumps(payload))\n"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC_ROOT)
    env["HOME"] = str(tmp_path / "home")
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, f"stderr:\n{result.stderr}\nstdout:\n{result.stdout}"
    payload = json.loads(result.stdout.strip().splitlines()[-1])
    assert payload == {
        "pyside": False,
        "fluent": False,
        "pyqtgraph": False,
        "selected": [10, 11, 12],
    }


def test_validation_workspace_state_transitions_and_visibility():
    state = ValidationWorkspaceState()
    assert state.set_suite(7) is True
    assert state.set_suite(7) is False

    state.sync_scorecard_metadata(
        suite_id=7,
        available_model_ids=(1, 2, 3),
        model_labels={1: "m1", 2: "m2", 3: "m3"},
        baseline_model_id=1,
        baseline_note="v1 baseline",
        tolerance=0.05,
        current_model_id=2,
        comparison_model_ids=[1, 2, 3, 999],
    )
    assert state.selected_model_ids() == [2, 1, 3]
    assert state.baseline_model_id == 1
    assert state.tolerance == pytest.approx(0.05)
    assert state.active_curve_model_ids(include_baseline=True, preferred_order=[3, 2]) == [3, 2, 1]

    assert state.remove_comparison_model(3) is True
    assert state.remove_comparison_model(3) is False
    assert state.set_current_model(None) is True
    assert state.was_current_model_explicitly_empty(7) is True
    assert state.was_current_model_explicitly_empty(8) is False

    assert state.set_available_properties(["eos", "efv", "eos"]) == "eos"
    assert state.set_property_kind("efv") is True
    assert state.set_available_properties(["eos", "efv"]) == "efv"
    assert state.set_available_properties(["diagnostic"]) == "diagnostic"

    assert state.set_accuracy_property("energy") is True
    assert state.set_accuracy_property("virial") is True
    with pytest.raises(ValueError):
        state.set_accuracy_property("invalid")

    assert state.set_run_scope("selected") is True
    assert state.normalized_run_scope == "selection"
    assert state.set_run_scope("all") is True
    assert state.normalized_run_scope == "suite"
    assert state.set_run_scope("current") is True
    assert state.normalized_run_scope == "property"
    with pytest.raises(ValueError):
        state.set_run_scope("bogus")

    state.check_items(["s1", "s2"])
    assert state.set_item_checked("s2", False) is True
    state.retain_checked_items(["s1", "s3"])
    assert state.checked_item_ids == {"s1"}
    state.set_selected_groups(["g1", "g2", "g1"])
    assert state.selected_group_ids == ["g1", "g2"]
    state.set_focused_reference("s1")
    state.set_search_filter("  EOS ")
    assert state.search_filter == "eos"

    assert state.visible_curves() == {None, 1}
    assert state.set_curve_visible(1, False) is True
    assert state.is_curve_visible(1) is False
    assert state.visible_curves() == {None}
    assert state.set_curve_visible(1, True) is True

    snap = state.snapshot()
    assert snap["suite_id"] == 7
    assert snap["visible_curves"] == {None, 1}

    state.reset_for_suite_switch(9)
    assert state.suite_id == 9
    assert state.checked_item_ids == set()
    assert state.focused_reference_id is None
    assert state.topic_id == "all"

    state.reset_for_library_switch()
    assert state.suite_id is None
    assert state.available_model_ids == ()
    assert state.hidden_curves == set()


def test_state_proxies_read_and_write_without_qt():
    state = ValidationWorkspaceState(current_model_id=2, curves_expanded=False)
    selected_events: list[int | None] = []
    proxy = StateSelectorProxy(
        lambda: [("Model A", 1), ("Model B", 2)],
        lambda: state.current_model_id,
        lambda value: (state.set_current_model(value), selected_events.append(value)),
        on_clear=lambda: state.set_current_model(None),
    )
    assert proxy.count() == 2
    assert proxy.findData(2) == 1
    assert proxy.currentData() == 2
    assert proxy.currentText() == "Model B"
    proxy.setCurrentIndex(0)
    assert state.current_model_id == 1
    assert selected_events == [1]
    proxy.clear()
    assert proxy.count() == 0
    assert proxy.currentData() is None
    proxy.reset_cleared()
    assert proxy.count() == 2

    toggle = StateToggleProxy(
        lambda: state.curves_expanded,
        lambda checked, _trigger: state.set_curves_expanded(checked),
    )
    assert toggle.isChecked() is False
    toggle.click()
    assert state.curves_expanded is True and toggle.isChecked() is True


# -- static PyQtGraph removal & re-export / i18n guardrails ---------------------

def test_model_library_and_detail_panel_have_zero_pyqtgraph_imports():
    for filename in ("model_library.py", "validation_detail_panel.py"):
        imports = _imported_modules(VIEWS_ROOT / filename)
        bad = [
            name
            for name in imports
            if name == "pyqtgraph"
            or name.startswith("pyqtgraph.")
            or name.startswith("NepTrainKit.ui.canvas.pyqtgraph")
        ]
        assert bad == [], f"{filename} must not import pyqtgraph: {bad}"


def test_model_library_reexports_split_detail_panel_symbols():
    for name in (
        "ScorecardTableModel",
        "GroupMetricsTableModel",
        "RunDetailPanel",
        "format_metric",
        "summarize_model_status",
        "VERDICT_COLORS",
        "SERIES_COLORS",
    ):
        assert getattr(model_library_module, name) is getattr(detail_panel_module, name)


def test_split_classes_preserve_qt_i18n_contexts(scored):
    app = QApplication.instance() or QApplication([])
    i18n.install_translator(app, "zh_CN")
    try:
        model = detail_panel_module.ScorecardTableModel()
        assert model.headerData(0, Qt.Orientation.Horizontal) == "势版本"

        group_model = detail_panel_module.GroupMetricsTableModel(model)
        assert group_model.headerData(0, Qt.Orientation.Horizontal) == "参考组"

        panel = detail_panel_module.RunDetailPanel()
        assert panel.inspector_title.text() == "定量指标"
        assert panel.verdict_heading.text() == "分层诊断与比较结论"
        assert panel.inspector_sample_button.text() == "送入卡片工作流补采样"
        panel.close()
        panel.deleteLater()

        workspace = ValidationWorkspace(service=scored.service)
        assert workspace.tr("Overview") == "套件总览"
        assert workspace.tr("Validate selected models") == "验证所选势"
        workspace.close()
        workspace.deleteLater()

        message = data_manager_module._library_open_error_message("boom")
        assert "无法打开模型库" in message
    finally:
        i18n.install_translator(app, "en_US")


# -- hidden selectors container removal -----------------------------------------

def test_validation_workspace_has_no_hidden_selectors_container(scored):
    w = ValidationWorkspace(service=scored.service)
    w.open_scorecard(scored.suite["id"], scored.new["id"])
    w.show()
    QApplication.processEvents()

    # No hidden legacy selector QWidgets inside controls_panel.
    assert w.controls_panel.findChildren(ComboBox) == []
    assert not isinstance(w.model_combo, QWidget)
    assert not isinstance(w.scope_combo, QWidget)
    assert not isinstance(w.property_combo, QWidget)
    assert not isinstance(w.curves_button, QWidget)
    assert not hasattr(w, "baseline_button")
    assert not hasattr(w, "baseline_label")
    assert not hasattr(w, "tolerance_label")
    assert not hasattr(w, "scope_hint")

    # ValidationWorkspaceState is the single source of truth.
    assert isinstance(w.state, ValidationWorkspaceState)
    assert w.state.suite_id == scored.suite["id"]
    assert w.state.current_model_id == scored.new["id"]
    assert w.state.baseline_model_id == scored.old["id"]
    assert w.state.curves_expanded is True
    assert w.state.focused_reference_id == scored.eos["id"]
    assert w.model_combo.currentData() == scored.new["id"]

    # Toggling curve visibility updates state.
    w.detail.set_series_visible(scored.old["id"], False)
    assert w.state.is_curve_visible(scored.old["id"]) is False
    w.detail.set_series_visible(scored.old["id"], True)
    assert w.state.is_curve_visible(scored.old["id"]) is True

    # Switching model via legacy proxy updates state and workspace cards cleanly.
    w.model_combo.setCurrentIndex(w.model_combo.findData(scored.fresh["id"]))
    assert w.state.current_model_id == scored.fresh["id"]
    assert w.current_model_row()["model_id"] == scored.fresh["id"]

    w.close()
    w.deleteLater()


def test_model_library_widget_syncs_visible_selectors_with_state(scored):
    widget = ModelLibraryWidget(service=scored.service)
    widget.open_scorecard(scored.suite["id"], scored.new["id"])
    assert widget.state.suite_id == scored.suite["id"]
    assert widget.state.current_model_id == scored.new["id"]
    assert widget.state.baseline_model_id == scored.old["id"]
    assert widget.state.curves_expanded is True

    widget.scope_combo.setCurrentIndex(widget.scope_combo.findData("suite"))
    assert widget.state.run_scope == "suite"

    widget.property_combo.setCurrentIndex(widget.property_combo.findData("efv"))
    assert widget.state.property_kind == "efv"
    assert widget.detail.plot is not None
    assert len(widget.detail.plot.listDataItems()) >= 1

    widget.curves_button.click()
    assert widget.state.curves_expanded is False

    widget.close()
    widget.deleteLater()


# -- ValidationPage / DataManagerWidget peer decoupling -------------------------

def test_validation_page_runs_independently_without_data_manager(tmp_path, monkeypatch):
    bad = tmp_path / "broken-lib"
    bad.mkdir()
    manifest = bad / "library.json"
    manifest.write_text("[]", encoding="utf-8")
    monkeypatch.setenv("NEPTRAINKIT_LIBRARY", str(bad))

    page = data_manager_module.ValidationPage()
    navigated = []
    page.navigateRequested.connect(navigated.append)
    page.show()
    QApplication.processEvents()
    assert page.library_error.isVisible()
    assert str(manifest) in page.library_error.text()
    assert not page.acceptDrops()
    assert page.toolbar_actions() == {}

    good = tmp_path / "good-lib"
    service = ValidationService(Library(good))
    monkeypatch.setenv("NEPTRAINKIT_LIBRARY", str(good))
    page.hide()
    page.show()
    QApplication.processEvents()
    assert page.library_error.isHidden()
    assert page.acceptDrops()
    assert page.library_widget.is_suite_loaded(None)

    page.open_scorecard(None)
    assert navigated == [page]
    assert service.library.root == good
    page.close()
    page.deleteLater()


def test_data_manager_and_validation_page_coordinate_as_peers(scored, tmp_path, monkeypatch):
    monkeypatch.setenv("NEPTRAINKIT_LIBRARY", str(scored.service.library.root))
    monkeypatch.setattr(data_manager_module, "seed_nep_data_git", lambda *_: None)

    host = QWidget()
    validation_page = data_manager_module.ValidationPage(host, service=scored.service)
    data_manager = data_manager_module.DataManagerWidget(host, validation_page=validation_page)

    # Peer ownership: ValidationPage belongs to host, not DataManagerWidget.
    assert validation_page.parentWidget() is host
    assert data_manager.parentWidget() is host
    assert data_manager.validation_page is validation_page
    assert data_manager.library_widget is validation_page.library_widget
    assert data_manager._owns_validation_page is False

    navigated: list[QWidget] = []
    data_manager.navigateRequested.connect(navigated.append)
    validation_page.navigateRequested.connect(navigated.append)

    host.show()
    data_manager.show()
    QApplication.processEvents()
    assert data_manager.data_item_widget.role(scored.old["id"]) == "baseline"

    # Model registration in DataManagerWidget propagates to peer ValidationPage via signal.
    added_path = tmp_path / "peer_model.txt"
    added_path.write_text(MODEL_HEADER + "peer_variant", encoding="utf-8")
    saved = scored.service.save_model(
        ModelDraft.from_file(added_path), project_name="PeerProject", name="peer-v1"
    )
    registry_events: list[object] = []
    data_manager.modelRegistryChanged.connect(registry_events.append)
    data_manager.registry_changed(saved["id"])
    assert registry_events == [saved["id"]]
    assert validation_page.library_widget.model.row_of_model(saved["id"]) >= 0

    # Role change & navigation request hand off cleanly to peer ValidationPage without evaluation.
    with patch.object(scored.service, "evaluate") as evaluate:
        data_manager.validate_registered_model(saved["id"])
        assert navigated[-1] is validation_page
        assert validation_page.library_widget.state.current_model_id == saved["id"]
        evaluate.assert_not_called()

    # Standalone DataManagerWidget() stays lazy until validation_page is requested.
    standalone = data_manager_module.DataManagerWidget()
    assert standalone._validation_page is None
    fallback = standalone.validation_page
    assert isinstance(fallback, data_manager_module.ValidationPage)
    assert standalone._owns_validation_page is True

    standalone.close()
    standalone.deleteLater()
    host.close()
    host.deleteLater()


def test_main_window_open_model_scorecard_prefers_peer_validation_page():
    from types import SimpleNamespace
    from NepTrainKit.main import NepTrainKitMainWindow

    calls = []
    peer_host = SimpleNamespace(
        validation_page=SimpleNamespace(
            open_scorecard=lambda suite_id, model_id=None, **kwargs: calls.append(("peer", suite_id, model_id, kwargs))
        ),
        data_manager_interface=SimpleNamespace(
            open_scorecard=lambda *args, **kwargs: calls.append(("dm", args, kwargs))
        ),
    )
    NepTrainKitMainWindow.open_model_scorecard(peer_host, 5, 9, expected_hash="abc")
    assert calls == [("peer", 5, 9, {"draft": None, "expected_hash": "abc"})]

    legacy_calls = []
    legacy_host = SimpleNamespace(
        data_manager_interface=SimpleNamespace(
            open_scorecard=lambda suite_id, model_id=None, **kwargs: legacy_calls.append(("dm", suite_id, model_id, kwargs))
        )
    )
    NepTrainKitMainWindow.open_model_scorecard(legacy_host, 5, 9, expected_hash="abc")
    assert legacy_calls == [("dm", 5, 9, {"draft": None, "expected_hash": "abc"})]
