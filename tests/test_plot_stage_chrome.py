#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Unit and widget tests for native Qt Plot Stage Header HUD & Outlier Callout Pill."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QApplication, QLabel, QPushButton, QWidget

os.environ["LOCALAPPDATA"] = str(Path(__file__).resolve().parent / "_localappdata")

from NepTrainKit.core.io.base import NepPlotData
from NepTrainKit.core.types import CanvasMode
import NepTrainKit.ui.canvas.canvas_factory as canvas_factory
import NepTrainKit.ui.views.nep as nep_view_module
from NepTrainKit.ui.views.nep import NepResultPlotWidget
from NepTrainKit.ui.views.toolbar import NepDisplayGraphicsToolBar
from NepTrainKit.ui.widgets.plot_stage_chrome import (
    OutlierCalloutPill,
    PlotStageHeaderBar,
    compute_fallback_dataset_metrics,
)


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


class _ContractMockCanvas(QWidget):
    """Canvas stub implementing the exact Task A VispyCanvas HUD interface contract."""

    structureIndexChanged = Signal(int)
    CurrentAxesChanged = Signal()
    viewMetaChanged = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.axes_list: list[object] = []
        self.current_axes = None
        self.nep_result_data = None
        self.structure_index = 0
        self.draw_mode = False
        self.tool_bar = None
        self._search_highlight_indices: set[int] = set()
        self.range_mode = "smart"
        self.thumbnail_dock = "bottom"
        self.external_chrome_enabled = False
        self.range_mode_calls: list[tuple[str, bool]] = []
        self.thumbnail_dock_calls: list[tuple[str, bool]] = []
        self._active_index = 0
        self._metrics_by_title: dict[str, dict] = {}
        self._outlier_summary: dict = {
            "mode": "smart",
            "smart_active": False,
            "outside_points": 0,
            "smart_outside_points": 0,
            "outside_structures": 0,
            "direction": "",
        }

    def init_axes(self, axes_num: int = 1, **_kwargs) -> None:
        self.axes_list = [SimpleNamespace(index=i) for i in range(axes_num)]
        self.current_axes = self.axes_list[0] if self.axes_list else None
        self._active_index = 0

    def set_nep_result_data(self, dataset) -> None:
        self.nep_result_data = dataset

    def plot_nep_result(self, **_kwargs) -> None:
        self.viewMetaChanged.emit()

    def get_axes_dataset(self, axes):
        if axes is None or self.nep_result_data is None:
            return None
        datasets = getattr(self.nep_result_data, "datasets", []) or []
        idx = getattr(axes, "index", self._active_index)
        if 0 <= idx < len(datasets):
            return datasets[idx]
        return None

    def set_current_axes(self, axes) -> None:
        self.current_axes = axes
        if axes is not None and hasattr(axes, "index"):
            self._active_index = int(axes.index)
        self.CurrentAxesChanged.emit()

    def get_active_dataset_index(self) -> int | None:
        if self.nep_result_data is None or not getattr(self.nep_result_data, "datasets", None):
            return None
        return self._active_index

    def activate_dataset_by_index(self, dataset_index: int) -> bool:
        datasets = getattr(self.nep_result_data, "datasets", []) or []
        if 0 <= dataset_index < len(datasets):
            self._active_index = int(dataset_index)
            if dataset_index < len(self.axes_list):
                self.current_axes = self.axes_list[dataset_index]
            self.viewMetaChanged.emit()
            return True
        return False

    def set_external_chrome_enabled(self, enabled: bool) -> None:
        self.external_chrome_enabled = bool(enabled)

    def set_range_mode(self, mode: str, persist: bool = True) -> None:
        normalized = "full" if str(mode).lower() == "full" else "smart"
        self.range_mode = normalized
        self.range_mode_calls.append((normalized, bool(persist)))
        self._outlier_summary["mode"] = normalized
        if normalized == "full":
            self._outlier_summary["outside_points"] = 0
        else:
            self._outlier_summary["outside_points"] = int(
                self._outlier_summary.get("smart_outside_points", 0)
            )
        self.viewMetaChanged.emit()

    def set_thumbnail_dock(self, dock: str, persist: bool = True) -> None:
        normalized = "side" if str(dock).lower() in {"side", "right"} else "bottom"
        self.thumbnail_dock = normalized
        self.thumbnail_dock_calls.append((normalized, bool(persist)))
        self.viewMetaChanged.emit()

    def get_dataset_metrics(self, dataset=None) -> dict:
        if dataset is None:
            dataset = self.get_axes_dataset(self.current_axes)
        title = str(getattr(dataset, "title", "") or "")
        if title in self._metrics_by_title:
            return dict(self._metrics_by_title[title])
        return compute_fallback_dataset_metrics(dataset)

    def get_active_outlier_summary(self) -> dict:
        return dict(self._outlier_summary)

    def pan(self, *_args, **_kwargs) -> None:
        pass

    def auto_range(self, *_args, **_kwargs) -> None:
        pass

    def delete(self, *_args, **_kwargs) -> None:
        pass

    def revoke(self, *_args, **_kwargs) -> None:
        pass

    def undo_selection(self, *_args, **_kwargs) -> None:
        pass

    def pen(self, *_args, **_kwargs) -> None:
        pass

    def plot_current_point(self, structure_index: int = 0) -> None:
        self.structure_index = int(structure_index)

    def set_search_highlight(self, indices) -> None:
        self._search_highlight_indices = set(indices or ())


def test_header_bar_displays_parity_metrics_and_no_duplicate_controls(qapp):
    header = PlotStageHeaderBar()
    try:
        header.update_metrics(
            {
                "title": "energy",
                "display_title": "energy",
                "unit": "eV/atom",
                "parity": True,
                "has_metrics": True,
                "rmse": 0.00142,
                "rmse_text": "1.42 meV/atom",
                "mae": 0.00095,
                "mae_text": "0.95 meV/atom",
                "r2": 0.9998,
                "r2_text": "0.9998",
            },
            range_mode="smart",
            thumbnail_dock="bottom",
        )

        assert header.title_label.text() == "Energy Parity"
        assert header.unit_label.text() == "eV/atom"
        assert not header.unit_label.isHidden()
        assert header.has_visible_metrics()
        assert not header.metrics_container.isHidden()
        assert header.rmse_chip.text() == "RMSE: 1.42 meV/atom"
        assert header.mae_chip.text() == "MAE: 0.95 meV/atom"
        assert header.r2_chip.text() == "R²: 0.9998"
        assert not header.rmse_chip.isHidden()
        assert not header.mae_chip.isHidden()
        assert not header.r2_chip.isHidden()

        # Verify ZERO duplicate frame counts and ZERO max-error jump buttons.
        all_labels = [lbl.text() for lbl in header.findChildren(QLabel)]
        joined_labels = " ".join(all_labels).lower()
        for forbidden in ("orig", "removed", "selected", "frame", "max |", "max error"):
            assert forbidden not in joined_labels

        buttons = header.findChildren(QPushButton)
        button_texts = [btn.text() for btn in buttons]
        assert button_texts == ["Smart Focus", "Full Range", "Bottom", "Right"]
        for text in button_texts:
            assert "max" not in text.lower()
            assert "Δ" not in text
    finally:
        header.deleteLater()


@pytest.mark.parametrize(
    ("raw_title", "expected_title", "expected_unit"),
    [
        ("descriptor", "Descriptor Space (PCA)", "2D structural projection"),
        ("energy", "Energy Parity", "eV/atom"),
        ("force", "Force Parity", "eV/Å"),
        ("virial", "Virial Parity", "eV/atom"),
        ("stress", "Stress Parity", "GPa"),
        ("mforce", "Magnetic Force Parity", "eV/μB"),
        ("custom_metric", "Custom Metric", ""),
    ],
)
def test_header_bar_normalizes_scientific_titles_and_units(
    qapp, raw_title, expected_title, expected_unit
):
    header = PlotStageHeaderBar()
    try:
        header.update_metrics(
            {
                "title": raw_title,
                "display_title": raw_title,
                "unit": "",
                "parity": raw_title not in {"descriptor", "custom_metric"},
                "has_metrics": False,
            }
        )
        assert header.title_label.text() == expected_title
        assert header.unit_label.text() == expected_unit
        assert header.unit_label.isHidden() == (not bool(expected_unit))
    finally:
        header.deleteLater()


def test_header_bar_hides_metrics_on_descriptor_and_prediction_only_datasets(qapp):
    header = PlotStageHeaderBar()
    try:
        # Descriptor dataset
        descriptor = NepPlotData(
            np.array([[0.1, 0.2], [0.5, 0.6]], dtype=np.float32),
            title="descriptor",
            parity_mode=False,
        )
        desc_metrics = compute_fallback_dataset_metrics(descriptor)
        assert desc_metrics["has_metrics"] is False
        header.update_metrics(desc_metrics)
        assert header.title_label.text() == "Descriptor Space (PCA)"
        assert header.unit_label.text() == "2D structural projection"
        assert not header.has_visible_metrics()
        assert header.metrics_container.isHidden()
        assert header.controls_divider.isHidden()

        # Prediction-only parity dataset (all-NaN DFT references)
        pred_only = NepPlotData(
            np.array([[1.0, np.nan], [2.0, np.nan], [3.0, np.nan]], dtype=np.float32),
            title="energy",
        )
        assert pred_only.prediction_only is True
        pred_metrics = compute_fallback_dataset_metrics(pred_only)
        assert pred_metrics["has_metrics"] is False
        header.update_metrics(pred_metrics)
        assert header.title_label.text() == "Energy Parity"
        assert header.unit_label.text() == "eV/atom"
        assert not header.has_visible_metrics()
        assert header.metrics_container.isHidden()
    finally:
        header.deleteLater()


def test_fallback_metrics_computes_rmse_mae_r2_on_parity_dataset():
    # Column layout in NepPlotData: col 0 = predicted (y), col 1 = reference (x)
    data = np.array(
        [
            [1.01, 1.00],
            [2.02, 2.00],
            [2.99, 3.00],
            [4.01, 4.00],
        ],
        dtype=np.float64,
    )
    energy = NepPlotData(data, title="energy")
    metrics = compute_fallback_dataset_metrics(energy)

    assert metrics["title"] == "energy"
    assert metrics["unit"] == "eV/atom"
    assert metrics["parity"] is True
    assert metrics["has_metrics"] is True
    assert "meV/atom" in metrics["rmse_text"]
    assert "meV/atom" in metrics["mae_text"]
    assert metrics["r2"] > 0.999
    assert metrics["r2_text"].startswith("0.999")


def test_header_bar_segmented_controls_emit_requested_modes(qapp):
    header = PlotStageHeaderBar()
    range_events: list[str] = []
    dock_events: list[str] = []
    header.rangeModeRequested.connect(range_events.append)
    header.thumbnailDockRequested.connect(dock_events.append)
    try:
        assert header.range_mode == "smart"
        assert header.thumbnail_dock == "bottom"

        # Programmatic setters must not emit signals.
        header.set_range_mode("full")
        header.set_thumbnail_dock("side")
        assert range_events == []
        assert dock_events == []
        assert header.full_range_button.isChecked()
        assert header.dock_side_button.isChecked()

        # User clicks emit signals.
        header.smart_focus_button.click()
        header.full_range_button.click()
        header.dock_bottom_button.click()
        header.dock_side_button.click()

        assert range_events == ["smart", "full"]
        assert dock_events == ["bottom", "side"]
    finally:
        header.deleteLater()


def test_outlier_callout_pill_visibility_directions_and_toggle(qapp):
    host = QWidget()
    host.resize(720, 480)
    pill = OutlierCalloutPill(host)
    toggled: list[str] = []
    pill.rangeModeToggleRequested.connect(toggled.append)
    try:
        # Hidden when no dataset or smart_active is False.
        pill.update_summary(None, has_dataset=False)
        assert pill.isHidden()

        pill.update_summary(
            {
                "mode": "smart",
                "smart_active": False,
                "outside_points": 0,
                "smart_outside_points": 0,
                "outside_structures": 0,
                "direction": "",
            },
            has_dataset=True,
        )
        assert pill.isHidden()

        # Visible with structure count and directional arrow when Smart Focus clips frames.
        pill.update_summary(
            {
                "mode": "smart",
                "smart_active": True,
                "outside_points": 18,
                "smart_outside_points": 18,
                "outside_structures": 4,
                "direction": "ne",
            },
            has_dataset=True,
        )
        assert not pill.isHidden()
        assert pill.text().startswith("↗ ")
        assert "4" in pill.text()
        assert "outlier frames" in pill.text()
        assert pill.target_mode == "full"
        assert pill.x() >= 68

        pill.click()
        assert toggled == ["full"]

        # Point count fallback when outside_structures == 0 and raw glyph arrow is passed.
        pill.update_summary(
            {
                "mode": "smart",
                "smart_active": True,
                "outside_points": 9,
                "smart_outside_points": 9,
                "outside_structures": 0,
                "direction": "↙",
            },
            has_dataset=True,
        )
        assert not pill.isHidden()
        assert pill.text().startswith("↙ ")
        assert "9" in pill.text()
        assert "outlier points" in pill.text()

        # In Full Range while Smart Focus would clip outliers -> 1-click snap-back pill.
        pill.update_summary(
            {
                "mode": "full",
                "smart_active": True,
                "outside_points": 0,
                "smart_outside_points": 9,
                "outside_structures": 0,
                "direction": "",
            },
            has_dataset=True,
        )
        assert not pill.isHidden()
        assert "100% full range" in pill.text()
        assert "Focus core cluster" in pill.text()
        assert pill.target_mode == "smart"

        pill.click()
        assert toggled == ["full", "smart"]
    finally:
        host.deleteLater()


def test_nep_result_plot_widget_wires_header_outlier_pill_and_external_chrome(qapp):
    mock_canvas = _ContractMockCanvas()
    mock_canvas._metrics_by_title["energy"] = {
        "title": "energy",
        "display_title": "energy",
        "unit": "eV/atom",
        "parity": True,
        "has_metrics": True,
        "rmse": 0.0021,
        "rmse_text": "2.10 meV/atom",
        "mae": 0.0013,
        "mae_text": "1.30 meV/atom",
        "r2": 0.9994,
        "r2_text": "0.9994",
    }
    mock_canvas._metrics_by_title["descriptor"] = {
        "title": "descriptor",
        "display_title": "descriptor",
        "unit": "",
        "parity": False,
        "has_metrics": False,
        "rmse": float("nan"),
        "rmse_text": "",
        "mae": float("nan"),
        "mae_text": "",
        "r2": float("nan"),
        "r2_text": "",
    }
    mock_canvas._outlier_summary = {
        "mode": "smart",
        "smart_active": True,
        "outside_points": 6,
        "smart_outside_points": 6,
        "outside_structures": 2,
        "direction": "↗",
    }

    with patch.object(
        nep_view_module,
        "create_result_canvas",
        return_value=(mock_canvas, False),
    ):
        widget = NepResultPlotWidget()

    try:
        # Before data load: header & pill hidden, external chrome enabled on canvas.
        assert widget.stage_header.isHidden()
        assert widget.outlier_pill.isHidden()
        assert mock_canvas.external_chrome_enabled is True

        # Load dataset with descriptor + energy subplots.
        desc_ds = SimpleNamespace(title="descriptor", display_title="descriptor")
        energy_ds = SimpleNamespace(title="energy", display_title="energy")
        result_data = SimpleNamespace(datasets=[energy_ds, desc_ds])
        widget.set_dataset(result_data)

        assert not widget.stage_header.isHidden()
        assert widget.stage_header.title_label.text() == "Energy Parity"
        assert widget.stage_header.rmse_chip.text() == "RMSE: 2.10 meV/atom"
        assert widget.stage_header.mae_chip.text() == "MAE: 1.30 meV/atom"
        assert widget.stage_header.r2_chip.text() == "R²: 0.9994"
        assert not widget.outlier_pill.isHidden()
        assert "↗ 2 outlier frames" in widget.outlier_pill.text()

        # Clicking Full Range and Right dock invokes canvas setters.
        widget.stage_header.full_range_button.click()
        assert mock_canvas.range_mode == "full"
        assert mock_canvas.range_mode_calls[-1] == ("full", True)
        assert not widget.outlier_pill.isHidden()
        assert "100% full range" in widget.outlier_pill.text()

        # Clicking the pill toggles back to Smart Focus.
        widget.outlier_pill.click()
        assert mock_canvas.range_mode == "smart"
        assert mock_canvas.range_mode_calls[-1] == ("smart", True)
        assert widget.stage_header.smart_focus_button.isChecked()
        assert "↗ 2 outlier frames" in widget.outlier_pill.text()

        # Clicking Right / Bottom thumbnail dock switches invokes canvas.set_thumbnail_dock.
        widget.stage_header.dock_side_button.click()
        assert mock_canvas.thumbnail_dock == "side"
        assert mock_canvas.thumbnail_dock_calls[-1] == ("side", True)
        widget.stage_header.dock_bottom_button.click()
        assert mock_canvas.thumbnail_dock == "bottom"
        assert mock_canvas.thumbnail_dock_calls[-1] == ("bottom", True)

        # Switching active plot to descriptor updates header & hides fit chips.
        mock_canvas._outlier_summary = {
            "mode": "smart",
            "smart_active": False,
            "outside_points": 0,
            "smart_outside_points": 0,
            "outside_structures": 0,
            "direction": "",
        }
        mock_canvas.activate_dataset_by_index(1)
        assert widget.stage_header.title_label.text() == "Descriptor Space (PCA)"
        assert widget.stage_header.unit_label.text() == "2D structural projection"
        assert not widget.stage_header.has_visible_metrics()
        assert widget.outlier_pill.isHidden()
    finally:
        widget.close()
        widget.deleteLater()


def test_nep_result_plot_widget_preserves_range_mode_and_thumbnail_dock_state():
    dataset = SimpleNamespace(datasets=[SimpleNamespace(title="energy")])
    old_canvas = SimpleNamespace(
        current_axes=None,
        axes_list=[],
        _search_highlight_indices=set(),
        structure_index=3,
        draw_mode=False,
        range_mode="full",
        thumbnail_dock="side",
        get_axes_dataset=lambda _axes: None,
    )
    state = NepResultPlotWidget._capture_canvas_state(old_canvas, dataset)
    assert state["range_mode"] == "full"
    assert state["thumbnail_dock"] == "side"

    new_canvas = SimpleNamespace(
        structure_index=0,
        draw_mode=False,
        axes_list=[],
        set_range_mode=MagicMock(),
        set_thumbnail_dock=MagicMock(),
        plot_current_point=MagicMock(),
        set_search_highlight=MagicMock(),
    )
    NepResultPlotWidget._restore_canvas_state(new_canvas, dataset, state)
    new_canvas.set_range_mode.assert_called_once_with("full", persist=False)
    new_canvas.set_thumbnail_dock.assert_called_once_with("side", persist=False)


def test_nep_result_plot_widget_new_pattern_remains_completely_safe():
    widget = NepResultPlotWidget.__new__(NepResultPlotWidget)
    widget.last_figure_num = 1
    widget.canvas = SimpleNamespace(
        init_axes=MagicMock(),
        set_nep_result_data=MagicMock(),
        plot_nep_result=MagicMock(),
    )
    dataset = SimpleNamespace(datasets=[SimpleNamespace(title="energy")])

    # Must not raise AttributeError when stage_header / outlier_pill / canvas_stage do not exist.
    NepResultPlotWidget.set_dataset(widget, dataset)
    NepResultPlotWidget.refresh_stage_chrome(widget)
    NepResultPlotWidget._reposition_outlier_pill(widget)
    NepResultPlotWidget._on_range_mode_requested(widget, "full")
    NepResultPlotWidget._on_thumbnail_dock_requested(widget, "side")

    widget.canvas.set_nep_result_data.assert_called_once_with(dataset)
    widget.canvas.plot_nep_result.assert_called_once_with()


def test_result_canvas_placeholder_exposes_hud_compatibility_contract(qapp):
    placeholder = canvas_factory.ResultCanvasPlaceholder(reason="No OpenGL")
    try:
        assert placeholder.range_mode == "smart"
        assert placeholder.thumbnail_dock == "bottom"

        placeholder.set_external_chrome_enabled(True)
        assert placeholder.external_chrome_enabled is True

        placeholder.set_range_mode("full", persist=True)
        assert placeholder.range_mode == "full"

        placeholder.set_thumbnail_dock("side", persist=True)
        assert placeholder.thumbnail_dock == "side"

        assert placeholder.get_active_dataset_index() is None
        assert placeholder.activate_dataset_by_index(0) is False

        metrics = placeholder.get_dataset_metrics()
        assert set(metrics.keys()) == {
            "title",
            "display_title",
            "unit",
            "parity",
            "has_metrics",
            "rmse",
            "rmse_text",
            "mae",
            "mae_text",
            "r2",
            "r2_text",
        }
        assert metrics["has_metrics"] is False

        summary = placeholder.get_active_outlier_summary()
        assert summary == {
            "mode": "full",
            "smart_active": False,
            "outside_points": 0,
            "smart_outside_points": 0,
            "outside_structures": 0,
            "direction": "",
        }
    finally:
        placeholder.deleteLater()


def test_toolbar_preserves_existing_actions_and_signals(qapp):
    toolbar = NepDisplayGraphicsToolBar()
    try:
        assert "find_max_error" in toolbar._actions
        assert "sparse_samples" in toolbar._actions
        assert "training_set_check" in toolbar._actions
        for signal_name in ("panSignal", "resetSignal", "findMaxSignal", "penSignal", "deleteSignal"):
            assert hasattr(toolbar, signal_name)
    finally:
        toolbar.deleteLater()


def test_header_bar_responsive_compaction_and_real_vispy_integration(qapp):
    header = PlotStageHeaderBar()
    try:
        header.update_metrics(
            {
                "title": "energy",
                "display_title": "energy",
                "unit": "eV/atom",
                "parity": True,
                "has_metrics": True,
                "rmse_text": "1.42 meV/atom",
                "mae_text": "0.95 meV/atom",
                "r2_text": "0.9998",
            }
        )
        header.resize(1000, 36)
        header.show()
        qapp.processEvents()
        assert not header.unit_label.isHidden()
        assert not header.rmse_chip.isHidden()
        assert not header.mae_chip.isHidden()
        assert not header.r2_chip.isHidden()

        # Narrow pane compacts secondary chips while keeping primary RMSE + controls intact.
        header.resize(620, 36)
        qapp.processEvents()
        assert not header.title_label.isHidden()
        assert not header.rmse_chip.isHidden()
        assert "MAE: 0.95 meV/atom" in header.rmse_chip.toolTip()
        assert header.layout().sizeHint().width() <= 620

        # Expanding restores every secondary chip.
        header.resize(1000, 36)
        qapp.processEvents()
        assert not header.unit_label.isHidden()
        assert not header.mae_chip.isHidden()
        assert not header.r2_chip.isHidden()
    finally:
        header.close()
        header.deleteLater()


def test_nep_result_plot_widget_real_vispy_fallback_metrics_and_resize(qapp):
    widget = NepResultPlotWidget()
    try:
        assert widget.stage_header.isHidden()
        assert widget.outlier_pill.isHidden()

        energy = NepPlotData(
            np.array([[1.01, 1.00], [2.02, 2.00], [2.98, 3.00]], dtype=np.float32),
            title="energy",
        )
        descriptor = NepPlotData(
            np.array([[0.1, 0.2], [0.4, 0.5], [0.8, 0.9]], dtype=np.float32),
            title="descriptor",
            parity_mode=False,
        )
        result_data = SimpleNamespace(
            datasets=[energy, descriptor],
            select_index=set(),
            reject_index=set(),
            clear_selection=MagicMock(),
            clear_selection_history=MagicMock(),
        )
        widget.resize(800, 520)
        widget.set_dataset(result_data)
        qapp.processEvents()

        assert not widget.stage_header.isHidden()
        assert widget.stage_header.title_label.text() == "Energy Parity"
        assert widget.stage_header.has_visible_metrics()
        assert widget.stage_header.rmse_chip.text().startswith("RMSE: ")
        assert widget.stage_header.mae_chip.text().startswith("MAE: ")
        assert widget.stage_header.r2_chip.text().startswith("R²: ")
    finally:
        widget.close()
        widget.deleteLater()


def test_header_bar_polish_proportions_and_narrow_compaction(qapp):
    header = PlotStageHeaderBar()
    try:
        assert header.height() == 40
        assert header.minimumHeight() == 40
        assert header.maximumHeight() == 40
        assert header.minimumSizeHint().height() == 40

        margins = header.layout().contentsMargins()
        assert (margins.left(), margins.top(), margins.right(), margins.bottom()) == (14, 0, 12, 0)
        assert header.layout().spacing() == 8
        assert header.metrics_container.layout().spacing() == 6

        for chip in (header.rmse_chip, header.mae_chip, header.r2_chip):
            assert "padding: 2px 8px;" in chip.styleSheet()
            assert "border-radius: 11px;" in chip.styleSheet()

        for pill in (header.range_mode_control, header.thumbnail_dock_control):
            assert pill.height() == 28
            assert not pill.is_compact()
            pill_margins = pill.layout().contentsMargins()
            assert (
                pill_margins.left(),
                pill_margins.top(),
                pill_margins.right(),
                pill_margins.bottom(),
            ) == (3, 2, 3, 2)
            assert pill.layout().spacing() == 3
            assert "padding: 0 10px;" in pill.styleSheet()
            assert "border-radius: 7px;" in pill.styleSheet()
            assert "border-radius: 5px;" in pill.styleSheet()
            assert "font-size: 11.5px;" in pill.styleSheet()
            for btn in pill.findChildren(QPushButton):
                assert btn.height() == 22

        header.update_metrics(
            {
                "title": "energy",
                "display_title": "energy",
                "unit": "eV/atom",
                "parity": True,
                "has_metrics": True,
                "rmse_text": "1.42 meV/atom",
                "mae_text": "0.95 meV/atom",
                "r2_text": "0.9998",
            }
        )
        header.resize(400, 40)
        header.show()
        qapp.processEvents()
        assert header.range_mode_control.is_compact()
        assert header.thumbnail_dock_control.is_compact()
        assert header.layout().sizeHint().width() <= 400

        header.resize(1000, 40)
        qapp.processEvents()
        assert not header.range_mode_control.is_compact()
        assert not header.thumbnail_dock_control.is_compact()
        assert not header.unit_label.isHidden()
        assert not header.rmse_chip.isHidden()
        assert not header.mae_chip.isHidden()
        assert not header.r2_chip.isHidden()
    finally:
        header.close()
        header.deleteLater()


def test_outlier_callout_pill_default_inset_and_height(qapp):
    host = QWidget()
    host.resize(720, 480)
    pill = OutlierCalloutPill(host)
    try:
        assert pill.minimumHeight() == 26
        assert pill.height() == 26
        assert "border-radius: 13px;" in pill.styleSheet()
        assert "padding: 0 12px;" in pill.styleSheet()

        pill.update_summary(
            {
                "mode": "smart",
                "smart_active": True,
                "outside_points": 12,
                "smart_outside_points": 12,
                "outside_structures": 3,
                "direction": "ne",
            },
            has_dataset=True,
        )
        assert not pill.isHidden()
        assert pill.x() == 86
        assert pill.y() == 26
        assert pill.height() == 26
    finally:
        host.deleteLater()


@pytest.mark.parametrize(
    ("title", "expected_promoted_unit", "expected_small_unit"),
    [
        ("energy", "eV/atom", "meV/atom"),
        ("force", "eV/Å", "meV/Å"),
        ("virial", "eV/atom", "meV/atom"),
        ("stress", "GPa", "MPa"),
        ("mforce", "eV/μB", "meV/μB"),
        ("spin", "eV/μB", "meV/μB"),
        ("dipole", "a.u./atom", "m.a.u./atom"),
    ],
)
def test_fallback_metrics_auto_promotes_units_above_one_base_unit(
    title, expected_promoted_unit, expected_small_unit
):
    # Large error (|err| = 2.5 >= 1.0 raw base unit) promotes out of milli-units.
    large_data = np.array(
        [[3.5, 1.0], [4.5, 2.0], [5.5, 3.0], [6.5, 4.0]],
        dtype=np.float64,
    )
    large_ds = NepPlotData(large_data, title=title)
    large_metrics = compute_fallback_dataset_metrics(large_ds)
    assert large_metrics["has_metrics"] is True
    assert large_metrics["rmse_text"] == f"2.50 {expected_promoted_unit}"
    assert large_metrics["mae_text"] == f"2.50 {expected_promoted_unit}"

    # Small error (|err| = 0.025 < 1.0 raw base unit) keeps milli-units.
    small_data = np.array(
        [[1.025, 1.0], [2.025, 2.0], [3.025, 3.0], [4.025, 4.0]],
        dtype=np.float64,
    )
    small_ds = NepPlotData(small_data, title=title)
    small_metrics = compute_fallback_dataset_metrics(small_ds)
    assert small_metrics["has_metrics"] is True
    assert expected_small_unit in small_metrics["rmse_text"]
    assert expected_small_unit in small_metrics["mae_text"]


def test_fallback_metrics_avoids_seven_digit_mev_and_handles_mixed_rmse_mae_scales():
    # Huge energy outlier (~1500 eV/atom would be 1,500,000 meV/atom without promotion).
    huge_energy = NepPlotData(
        np.array([[1501.0, 1.0], [1502.0, 2.0], [1503.0, 3.0]], dtype=np.float64),
        title="energy",
    )
    huge_metrics = compute_fallback_dataset_metrics(huge_energy)
    assert huge_metrics["rmse_text"] == "1500.00 eV/atom"
    assert huge_metrics["mae_text"] == "1500.00 eV/atom"
    assert "meV" not in huge_metrics["rmse_text"]
    assert "meV" not in huge_metrics["mae_text"]

    # Mixed scale: one 2.0 GPa spike pushes RMSE >= 1.0 GPa while MAE stays < 1.0 GPa.
    mixed_stress = NepPlotData(
        np.array(
            [
                [1.0, 1.0],
                [2.0, 2.0],
                [3.0, 3.0],
                [6.0, 4.0],
            ],
            dtype=np.float64,
        ),
        title="stress",
    )
    mixed_metrics = compute_fallback_dataset_metrics(mixed_stress)
    assert mixed_metrics["rmse_text"] == "1.00 GPa"
    assert mixed_metrics["mae_text"] == "500.00 MPa"
