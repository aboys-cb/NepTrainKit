#!/usr/bin/env python
"""Regression tests for Wave 5 dead-code hygiene and software OpenGL setting."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication
from qfluentwidgets import SwitchSettingCard

import NepTrainKit.core.audit.pair_contacts as pair_contacts_module
import NepTrainKit.ui.canvas.gl_probe as gl_probe
import NepTrainKit.ui.pages.settings as settings_module
from NepTrainKit.config import Config
from NepTrainKit.core.audit.pair_contacts import PairContactCollector
from NepTrainKit.ui.pages.settings import SettingsWidget
from NepTrainKit.ui.views.nep import NepResultPlotWidget
from NepTrainKit.ui.widgets import DistributionInspectorMessageBox, IdNameTableModel
from NepTrainKit.ui.widgets.dialog import (
    DistributionInspectorMessageBox as DialogDistributionInspectorMessageBox,
)
from NepTrainKit.ui.widgets.distribution import (
    DistributionInspectorMessageBox as SourceDistributionInspectorMessageBox,
)

ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = ROOT / "src" / "NepTrainKit"


def _ensure_app() -> QApplication:
    return QApplication.instance() or QApplication([])


def _fake_runtime_health() -> SimpleNamespace:
    return SimpleNamespace(
        native=(),
        native_available_count=0,
        native_complete=True,
        adapters_version="1.0.3",
        cpu=SimpleNamespace(available=True),
        cuda=SimpleNamespace(available=False),
    )


def _has_main_guard(file_path: Path) -> bool:
    tree = ast.parse(file_path.read_text(encoding="utf-8-sig"), filename=str(file_path))
    for node in tree.body:
        if not isinstance(node, ast.If):
            continue
        test = node.test
        if (
            isinstance(test, ast.Compare)
            and isinstance(test.left, ast.Name)
            and test.left.id == "__name__"
            and len(test.ops) == 1
            and isinstance(test.ops[0], ast.Eq)
            and len(test.comparators) == 1
            and isinstance(test.comparators[0], ast.Constant)
            and test.comparators[0].value == "__main__"
        ):
            return True
    return False


def test_dead_code_symbols_removed_and_active_counterparts_preserved():
    # 1. NepResultPlotWidget.show_distribution_inspector removed; dialog class preserved.
    assert not hasattr(NepResultPlotWidget, "show_distribution_inspector")
    assert callable(getattr(NepResultPlotWidget, "_run_distribution_analysis_task", None))
    assert callable(getattr(NepResultPlotWidget, "_apply_distribution_selection", None))
    assert DistributionInspectorMessageBox is DialogDistributionInspectorMessageBox
    assert DistributionInspectorMessageBox is SourceDistributionInspectorMessageBox

    nep_tree = ast.parse(
        (SRC_ROOT / "ui" / "views" / "nep.py").read_text(encoding="utf-8-sig")
    )
    imported_names = {
        alias.name
        for node in ast.walk(nep_tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    }
    assert "DistributionInspectorMessageBox" not in imported_names

    # 2. IdNameTableModel legacy bulk/stream loaders removed; lazy fetch API preserved.
    assert not hasattr(IdNameTableModel, "load_records_fast")
    assert not hasattr(IdNameTableModel, "load_records_stream")
    assert callable(getattr(IdNameTableModel, "set_fetch_supplier", None))
    assert callable(getattr(IdNameTableModel, "fetchMore", None))

    # 3. PairContactCollector.observe removed; observe_batch preserved.
    assert not hasattr(PairContactCollector, "observe")
    assert not hasattr(pair_contacts_module, "_pair_probability")
    assert callable(getattr(PairContactCollector, "observe_batch", None))

    # 4. Broken __main__ debug block removed from ui/pages/makedata.py.
    makedata_path = SRC_ROOT / "ui" / "pages" / "makedata.py"
    assert not _has_main_guard(makedata_path)


def test_settings_widget_opengl_software_switch_persists_and_links_with_gl_probe(monkeypatch):
    _ensure_app()
    monkeypatch.delenv("QT_OPENGL", raising=False)
    monkeypatch.delenv("NEPTRAINKIT_OPENGL_SOFTWARE", raising=False)

    had_previous = Config.has_option("widget", "opengl_software")
    previous_value = Config.get("widget", "opengl_software") if had_previous else None

    try:
        Config.delete("widget", "opengl_software")
        assert gl_probe._resolve_software_opengl_preference() is False

        with patch.object(
            settings_module, "inspect_runtime_health", return_value=_fake_runtime_health()
        ):
            widget = SettingsWidget(None)
        try:
            card = widget.opengl_software_card
            assert isinstance(card, SwitchSettingCard)
            assert card.titleLabel.text() == "Software OpenGL rendering"
            assert (
                card.contentLabel.text()
                == "Use software OpenGL fallback for remote desktop or unsupported GPUs (restart required)"
            )
            assert card.isChecked() is False
            assert Config.getboolean("widget", "opengl_software", False) is False
            assert gl_probe._resolve_software_opengl_preference() is False

            # Confirm placement in the Plot/Canvas group and removal of legacy PyQtGraph cards.
            assert card.parent() is widget.plot_group
            assert not hasattr(widget, "canvas_card")
            assert not hasattr(widget, "pg_size_card")
            plot_cards = getattr(widget.plot_group.cardLayout, "_ExpandLayout__widgets", [])
            assert card in plot_cards
            assert plot_cards.index(card) == 0

            # Toggle ON via switch button and verify persistence + gl_probe linkage.
            card.switchButton.toggleChecked()
            assert card.isChecked() is True
            assert Config.getboolean("widget", "opengl_software", False) is True
            assert gl_probe._resolve_software_opengl_preference() is True
        finally:
            widget.close()
            widget.deleteLater()

        # Re-open settings page and verify persisted True state is restored,
        # and startup hook applies AA_UseSoftwareOpenGL accordingly.
        with patch.object(
            settings_module, "inspect_runtime_health", return_value=_fake_runtime_health()
        ):
            reopened = SettingsWidget(None)
        try:
            assert reopened.opengl_software_card.isChecked() is True
            assert gl_probe._resolve_software_opengl_preference() is True

            monkeypatch.setenv("QT_QPA_PLATFORM", "windows")
            monkeypatch.delenv("QT_OPENGL", raising=False)
            with (
                patch.object(gl_probe.QCoreApplication, "instance", return_value=None),
                patch.object(gl_probe.QCoreApplication, "setAttribute") as set_attr,
            ):
                enabled = gl_probe.apply_startup_opengl_preference()
            assert enabled is True
            assert (
                Qt.ApplicationAttribute.AA_UseSoftwareOpenGL,
                True,
            ) in [call.args for call in set_attr.call_args_list]

            # Toggle back OFF and verify persistence + gl_probe linkage return False.
            monkeypatch.delenv("QT_OPENGL", raising=False)
            reopened.opengl_software_card.switchButton.toggleChecked()
            assert reopened.opengl_software_card.isChecked() is False
            assert Config.getboolean("widget", "opengl_software", True) is False
            assert gl_probe._resolve_software_opengl_preference() is False
        finally:
            reopened.close()
            reopened.deleteLater()
    finally:
        if had_previous:
            Config.set("widget", "opengl_software", previous_value)
        else:
            Config.delete("widget", "opengl_software")


def test_settings_opengl_card_shows_detected_probe_summary_when_available():
    _ensure_app()
    probe = gl_probe.GLProbeResult(
        available=True,
        version="3.3 (Core Profile) Mesa 24.0",
        renderer="llvmpipe (LLVM 15.0)",
        is_software=True,
        fbo_ok=True,
        reason="Software OpenGL renderer active.",
    )
    with (
        patch.object(
            settings_module, "inspect_runtime_health", return_value=_fake_runtime_health()
        ),
        patch.object(gl_probe, "probe_opengl", return_value=probe),
    ):
        widget = SettingsWidget(None)
    try:
        content = widget.opengl_software_card.contentLabel.text()
        assert (
            "Use software OpenGL fallback for remote desktop or unsupported GPUs (restart required)"
            in content
        )
        assert "llvmpipe (LLVM 15.0)" in content
        assert "3.3 (Core Profile) Mesa 24.0" in content
        assert "software fallback" in content.lower()
    finally:
        widget.close()
        widget.deleteLater()
