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
from PySide6.QtCore import QPoint, Qt, Signal
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QBoxLayout, QLabel, QPushButton, QWidget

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
    PropertySparkCard,
    PropertySparkCardStrip,
    _build_fallback_spark_payloads,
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
        self._plot_dataset_indices: list[int] = []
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
        self._plot_dataset_indices = list(range(axes_num))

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
        idx = int(dataset_index)
        if 0 <= idx < len(datasets):
            if self._plot_dataset_indices and idx in self._plot_dataset_indices:
                slot = self._plot_dataset_indices.index(idx)
                if slot != 0:
                    self._plot_dataset_indices[0], self._plot_dataset_indices[slot] = (
                        self._plot_dataset_indices[slot],
                        self._plot_dataset_indices[0],
                    )
            elif self._plot_dataset_indices:
                self._plot_dataset_indices[0] = idx
            self._active_index = idx
            if idx < len(self.axes_list):
                self.current_axes = self.axes_list[idx]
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


def test_header_keeps_axis_units_when_vispy_scales_metric_badges(qapp):
    from NepTrainKit.ui.canvas.vispy.canvas import DatasetGpuCache

    cache = DatasetGpuCache()
    header = PlotStageHeaderBar()
    try:
        for title, axis, badge in (("energy", "eV/atom", "meV/atom"), ("stress", "GPa", "MPa")):
            ds = NepPlotData(np.array([[1.01, 1.0], [2.01, 2.0]]), title=title)
            header.update_metrics(cache.metrics(ds, allow_dataset_formatter=True))
            assert header.unit_label.text() == axis
            assert header.rmse_chip.text() == f"RMSE: 10.00 {badge}"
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
        assert pred_metrics["parity"] is False
        header.update_metrics(pred_metrics)
        assert header.title_label.text() == "Energy · Prediction only (no reference)"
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
        result_data.prediction_source = "nep_external"
        widget.refresh_stage_chrome()
        assert widget.stage_header.title_label.text() == "Energy Parity · Unverified .out"
        result_data.prediction_source = "nep"
        widget.refresh_stage_chrome()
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
            assert chip.minimumHeight() == 24
            assert chip.maximumHeight() == 24
            assert chip.height() == 24
            assert chip.testAttribute(Qt.WidgetAttribute.WA_StyledBackground) is True
            assert "padding: 0 8px;" in chip.styleSheet()
            assert "border-radius: 6px;" in chip.styleSheet()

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
        assert pill.maximumHeight() == 26
        assert pill.height() == 26
        assert pill.testAttribute(Qt.WidgetAttribute.WA_StyledBackground) is True
        assert "border-radius: 8px;" in pill.styleSheet()
        assert "padding: 0 11px;" in pill.styleSheet()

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
        assert pill.x() == 76
        assert pill.y() == 16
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


class _SparkContractMockCanvas(_ContractMockCanvas):
    """Canvas stub implementing Wave 7 Task A main-only + spark-card contract."""

    overlaysChanged = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.main_only_mode = False
        self.pick_calls: list[tuple[int, float, float, float, float]] = []
        self.pick_return_value: int | None = None
        self.overlay_resolver_calls = 0

    def set_main_only_mode(self, enabled: bool) -> None:
        self.main_only_mode = bool(enabled)

    def pick_structure_in_dataset(
        self,
        dataset_index: int,
        x0: float,
        y0: float,
        dx: float,
        dy: float,
    ) -> int | None:
        self.pick_calls.append((int(dataset_index), float(x0), float(y0), float(dx), float(dy)))
        if self.pick_return_value is not None:
            self.structure_index = int(self.pick_return_value)
            self.structureIndexChanged.emit(self.structure_index)
            self.overlaysChanged.emit()
            return self.structure_index
        return None

    def get_spark_card_payloads(self) -> list[dict]:
        payloads = _build_fallback_spark_payloads(self)
        for item in payloads:
            orig_selected = item["selected_pos"]

            def _tracked_selected(fn=orig_selected):
                self.overlay_resolver_calls += 1
                return fn() if callable(fn) else fn

            item["selected_pos"] = _tracked_selected
            item["overlay_signature"] = (
                len(getattr(self.nep_result_data, "select_index", set()) or ()),
                len(self._search_highlight_indices),
                0,
                len(getattr(self.nep_result_data, "reject_index", set()) or ()),
                int(self.structure_index),
            )
            item.pop("selection_signature", None)
        return payloads


def test_spark_rasters_keep_interleaved_components(qapp):
    from NepTrainKit.ui.widgets import plot_stage_chrome as chrome

    values = np.tile([0.0, 3.0, -3.0], chrome._SPARK_RASTER_SAMPLE_LIMIT)
    bounds = (-4.0, 4.0)
    for active in (None, np.arange(values.size, dtype=np.uint32)):
        image = chrome._render_base_scatter_qimage(values, values, active, bounds, bounds, 101, 101, 1)
        assert all(image.pixelColor(i, 100 - i).alpha() for i in (13, 50, 88))
    positions = np.column_stack((values, values))
    overlay = chrome._render_overlay_qimage([(positions, "#ff0000")], bounds, bounds, 101, 101, 1)
    assert all(overlay.pixelColor(i, 100 - i).alpha() for i in (13, 50, 88))


def test_spark_overlay_refreshes_when_equal_size_search_hits_change(qapp):
    from NepTrainKit.ui.canvas.vispy.canvas import VispyCanvas

    canvas = VispyCanvas()
    card = PropertySparkCard(0)
    try:
        data = np.column_stack((np.arange(6), np.arange(6))).astype(float)
        datasets = [NepPlotData(data, title=title) for title in ("energy", "force")]
        canvas.init_axes(2)
        canvas.set_nep_result_data(SimpleNamespace(datasets=datasets, select_index=set(), reject_index=set()))
        canvas.set_main_only_mode(True)
        canvas.plot_nep_result()
        for payloads in (canvas.get_spark_card_payloads, lambda: _build_fallback_spark_payloads(canvas)):
            images = []
            for ids in ([0, 1, 4, 5], [0, 2, 3, 5]):
                canvas.set_search_highlight(ids)
                card.set_payload(payloads()[0])
                images.append(card.scatter_view.render_overlay_image(108, 108, 1))
            assert images[0] != images[1]
    finally:
        card.deleteLater()
        canvas.close()


def _make_five_property_payloads(active_index: int = 1) -> list[dict]:
    rng = np.random.default_rng(7)
    specs = [
        ("descriptor", "Descriptor", False, False, "", 200),
        ("energy", "Energy", True, True, "3401.3 eV/atom", 180),
        ("force", "Force", True, True, "231.8 meV/Å", 2400),
        ("virial", "Virial", True, True, "14.25 meV/atom", 180),
        ("stress", "Stress", True, True, "8.68 GPa", 180),
    ]
    payloads = []
    for idx, (title, display_title, parity, has_metrics, rmse_text, count) in enumerate(specs):
        x = rng.uniform(-10.0, 10.0, size=count).astype(np.float32)
        y = (x + rng.normal(0.0, 0.35, size=count)).astype(np.float32)
        payloads.append(
            {
                "dataset_index": idx,
                "active": idx == active_index,
                "metrics": {
                    "title": title,
                    "display_title": display_title,
                    "unit": "",
                    "parity": parity,
                    "has_metrics": has_metrics,
                    "rmse": 0.1 if has_metrics else float("nan"),
                    "rmse_text": rmse_text,
                    "mae": 0.08 if has_metrics else float("nan"),
                    "mae_text": rmse_text,
                    "r2": 0.999 if has_metrics else float("nan"),
                    "r2_text": "0.9990" if has_metrics else "",
                },
                "x": x,
                "y": y,
                "active_indices": None,
                "x_range": [-10.5, 10.5],
                "y_range": [-10.5, 10.5],
                "parity_mode": parity,
                "version_key": ("v1", idx, count),
                "selected_pos": np.column_stack([x[:12], y[:12]]),
                "search_pos": np.empty((0, 2), dtype=np.float32),
                "loaded_pos": np.empty((0, 2), dtype=np.float32),
                "reject_pos": np.empty((0, 2), dtype=np.float32),
                "current_pos": (x[:1], y[:1]) if title != "force" else (x[:60], y[:60]),
                "overlay_signature": (12, 0, 0, 0, 0),
            }
        )
    return payloads


def test_spark_card_strip_rotates_inactive_cards_badges_and_dock_switching(qapp):
    strip = PropertySparkCardStrip(dock="bottom")
    try:
        # Passing all 5 payloads (with active_index=0) defensively filters out the active main plot
        # and displays only the N - 1 = 4 inactive subplots in incoming slot order.
        payloads_active_0 = _make_five_property_payloads(active_index=0)
        strip.update_payloads(payloads_active_0)

        assert len(strip.cards) == 4
        assert strip.card_for_dataset(0) is None
        assert [c.dataset_index for c in strip.cards] == [1, 2, 3, 4]
        assert [c.title_label.text() for c in strip.cards] == [
            "Energy",
            "Force",
            "Virial",
            "Stress",
        ]
        assert [c.metric_badge.text() for c in strip.cards] == [
            "3401.3 eV/at",
            "231.8 meV/Å",
            "14.25 meV/at",
            "8.68 GPa",
        ]
        assert [c.is_active for c in strip.cards] == [False, False, False, False]

        # Metric badges stay guaranteed-rounded under Qt QSS (2 * 5 <= 19).
        for card in strip.cards:
            badge = card.metric_badge
            assert badge.minimumHeight() == 19
            assert badge.maximumHeight() == 19
            assert badge.testAttribute(Qt.WidgetAttribute.WA_StyledBackground) is True
            assert "border-radius: 5px;" in badge.styleSheet()
            assert card.scatter_view.minimumHeight() == 58

        # Bottom dock vs side dock geometry and orientation.
        assert strip.dock == "bottom"
        assert strip.minimumHeight() == 104
        assert strip.maximumHeight() == 104
        assert strip._layout.direction() == QBoxLayout.Direction.LeftToRight

        strip.set_dock("side")
        assert strip.dock == "side"
        assert strip.minimumWidth() == 204
        assert strip.maximumWidth() == 204
        assert strip.maximumHeight() == 16777215
        assert strip._layout.direction() == QBoxLayout.Direction.TopToBottom
        assert all(c.scatter_view.minimumHeight() == 48 for c in strip.cards)

        strip.set_dock("bottom")
        assert strip.dock == "bottom"
        assert strip.minimumHeight() == 104
        assert strip.maximumWidth() == 16777215
        assert strip._layout.direction() == QBoxLayout.Direction.LeftToRight
        assert all(c.scatter_view.minimumHeight() == 58 for c in strip.cards)

        # Rotating Descriptor (0) into Force's (2) exact slot preserves slot order [1, 0, 3, 4]
        # and reuses the exact same 4 PropertySparkCard widget instances in-place.
        original_ids = [id(c) for c in strip.cards]
        payloads_active_2 = _make_five_property_payloads(active_index=2)
        rotated_inactive = [
            payloads_active_2[1],
            payloads_active_2[0],
            payloads_active_2[3],
            payloads_active_2[4],
        ]
        strip.update_payloads(rotated_inactive)
        assert [id(c) for c in strip.cards] == original_ids
        assert [c.dataset_index for c in strip.cards] == [1, 0, 3, 4]
        assert [c.title_label.text() for c in strip.cards] == [
            "Energy",
            "Descriptor",
            "Virial",
            "Stress",
        ]
        assert [c.metric_badge.text() for c in strip.cards] == [
            "3401.3 eV/at",
            "PCA",
            "14.25 meV/at",
            "8.68 GPa",
        ]
        assert all(not c.is_active for c in strip.cards)
    finally:
        strip.close()
        strip.deleteLater()


def test_spark_card_single_click_picks_without_switching_and_double_click_switches(qapp):
    strip = PropertySparkCardStrip(dock="bottom")
    picked: list[tuple[int, float, float, float, float]] = []
    activated: list[int] = []
    strip.pointPickRequested.connect(lambda idx, x0, y0, dx, dy: picked.append((idx, x0, y0, dx, dy)))
    strip.datasetActivated.connect(activated.append)
    try:
        strip.update_payloads(_make_five_property_payloads(active_index=0))
        strip.resize(900, 104)
        strip.show()
        qapp.processEvents()

        assert len(strip.cards) == 4
        assert strip.card_for_dataset(0) is None
        force_card = strip.card_for_dataset(2)
        assert force_card is not None
        scatter = force_card.scatter_view
        center = scatter.rect().center()

        # Single-click inside mini-plot emits pointPickRequested only, NEVER datasetActivated.
        QTest.mouseClick(scatter, Qt.MouseButton.LeftButton, pos=center)
        qapp.processEvents()
        assert len(picked) == 1
        assert picked[0][0] == 2
        assert abs(picked[0][1]) < 0.6
        assert abs(picked[0][2]) < 0.6
        assert picked[0][3] > 0.0
        assert picked[0][4] > 0.0
        assert activated == []

        # The header and keyboard switch plots without picking a frame.
        QTest.mouseClick(force_card, Qt.MouseButton.LeftButton, pos=QPoint(12, 10))
        qapp.processEvents()
        assert activated == [2]
        assert force_card.focusPolicy() == Qt.FocusPolicy.StrongFocus
        assert "Force" in force_card.accessibleName()
        for key in (Qt.Key.Key_Return, Qt.Key.Key_Space, Qt.Key.Key_Enter):
            QTest.keyClick(force_card, key)
        assert activated == [2] * 4
        assert len(picked) == 1
        activated.clear()

        # Double-click on mini-plot activates/switches that dataset into the main plot.
        QTest.mouseDClick(scatter, Qt.MouseButton.LeftButton, pos=center)
        qapp.processEvents()
        assert activated == [2]

        # A double click sends a press before the double-click event. Only switch once.
        energy_card = strip.card_for_dataset(1)
        assert energy_card is not None
        QTest.mouseClick(energy_card, Qt.MouseButton.LeftButton, pos=QPoint(12, 10))
        QTest.mouseDClick(energy_card, Qt.MouseButton.LeftButton, pos=QPoint(12, 10))
        qapp.processEvents()
        assert activated == [2, 1]
    finally:
        strip.close()
        strip.deleteLater()


def test_spark_scatter_vector_and_circular_raster_hidpi_images_and_overlay_caching(qapp):
    card = PropertySparkCard(dataset_index=0)
    try:
        card.resize(180, 92)
        card.show()
        qapp.processEvents()

        # 1. Vector path (<= 1500 points) at 2x HiDPI
        vec_x = np.linspace(-5.0, 5.0, 320, dtype=np.float32)
        vec_y = (vec_x * 0.95).astype(np.float32)
        lazy_calls = 0

        def _lazy_selected():
            nonlocal lazy_calls
            lazy_calls += 1
            return np.column_stack([vec_x[:25], vec_y[:25]])

        vec_payload = {
            "dataset_index": 0,
            "active": True,
            "metrics": {"title": "energy", "has_metrics": True, "rmse_text": "1.20 meV/atom"},
            "x": vec_x,
            "y": vec_y,
            "active_indices": None,
            "x_range": [-5.5, 5.5],
            "y_range": [-5.5, 5.5],
            "parity_mode": True,
            "version_key": ("vec", 1),
            "selected_pos": _lazy_selected,
            "search_pos": None,
            "loaded_pos": None,
            "reject_pos": None,
            "current_pos": (np.array([0.0], dtype=np.float32), np.array([0.0], dtype=np.float32)),
            "overlay_signature": (25, 0, 0, 0, 0),
        }
        card.set_payload(vec_payload)
        vec_img = card.scatter_view.render_base_image(width=160, height=60, dpr=2.0)
        assert vec_img is not None and not vec_img.isNull()
        assert vec_img.devicePixelRatio() == pytest.approx(2.0)
        assert vec_img.width() > 250 and vec_img.height() > 80

        ov_img_1 = card.scatter_view.render_overlay_image(width=160, height=60, dpr=2.0)
        assert ov_img_1 is not None and not ov_img_1.isNull()
        assert lazy_calls == 1

        # Changing only structure_index in overlay_signature must hit cache and NOT invoke lazy callable.
        vec_payload_next = dict(vec_payload)
        vec_payload_next["current_pos"] = (
            np.array([1.0], dtype=np.float32),
            np.array([0.95], dtype=np.float32),
        )
        vec_payload_next["overlay_signature"] = (25, 0, 0, 0, 7)
        card.set_payload(vec_payload_next)
        ov_img_2 = card.scatter_view.render_overlay_image(width=160, height=60, dpr=2.0)
        assert ov_img_2 is ov_img_1
        assert lazy_calls == 1

        # 2. Circular-kernel raster path (> 1500 points) + dense overlay (>= 1000 points) at 2x HiDPI
        # Put a single isolated cluster center plus > 1500 points to verify circular 5x5 falloff.
        n_pts = 4000
        rx = np.zeros(n_pts, dtype=np.float32)
        ry = np.zeros(n_pts, dtype=np.float32)
        raster_payload = {
            "dataset_index": 2,
            "active": False,
            "metrics": {"title": "force", "has_metrics": True, "rmse_text": "180.5 meV/Å"},
            "x": rx,
            "y": ry,
            "active_indices": None,
            "x_range": [-10.0, 10.0],
            "y_range": [-10.0, 10.0],
            "parity_mode": True,
            "version_key": ("raster", 1),
            "selected_pos": np.column_stack([rx[:1500], ry[:1500]]),
            "search_pos": None,
            "loaded_pos": None,
            "reject_pos": None,
            "current_pos": (np.linspace(-4, 4, 60, dtype=np.float32), np.linspace(-4, 4, 60, dtype=np.float32)),
            "overlay_signature": (1500, 0, 0, 0, 3),
        }
        card.set_payload(raster_payload)
        raster_img = card.scatter_view.render_base_image(width=160, height=60, dpr=2.0)
        assert raster_img is not None and not raster_img.isNull()
        assert raster_img.devicePixelRatio() == pytest.approx(2.0)

        # Verify circular 5x5 kernel shape: center opaque, axial-2 non-zero, (2,2) corner transparent.
        cx = int(np.floor(0.5 * (raster_img.width() - 1) + 0.5))
        cy = int(np.floor(0.5 * (raster_img.height() - 1) + 0.5))
        center_a = raster_img.pixelColor(cx, cy).alpha()
        axial1_a = raster_img.pixelColor(cx + 1, cy).alpha()
        diag1_a = raster_img.pixelColor(cx + 1, cy + 1).alpha()
        axial2_a = raster_img.pixelColor(cx + 2, cy).alpha()
        corner22_a = raster_img.pixelColor(cx + 2, cy + 2).alpha()
        assert center_a > axial1_a > diag1_a > axial2_a > 0
        assert corner22_a == 0

        # Dense overlay (>= 1000 points) renders valid HiDPI 3x3 circular dot kernel image.
        dense_ov = card.scatter_view.render_overlay_image(width=160, height=60, dpr=2.0)
        assert dense_ov is not None and not dense_ov.isNull()
        assert dense_ov.pixelColor(cx, cy).alpha() > 0

        # Full card paintEvent (active + inactive + >3 current dots) paints cleanly without errors.
        pixmap_inactive = card.grab()
        assert not pixmap_inactive.isNull()
        card.set_active(True)
        pixmap_active = card.grab()
        assert not pixmap_active.isNull()
    finally:
        card.close()
        card.deleteLater()


def test_nep_result_plot_widget_wires_spark_strip_gestures_dock_and_main_only_mode(qapp):
    mock_canvas = _SparkContractMockCanvas()
    mock_canvas.pick_return_value = 2

    with patch.object(
        nep_view_module,
        "create_result_canvas",
        return_value=(mock_canvas, False),
    ):
        widget = NepResultPlotWidget()

    emitted_structures: list[int] = []
    widget.structureIndexChanged.connect(emitted_structures.append)
    try:
        assert mock_canvas.main_only_mode is True
        stage_margins = widget._stage_layout.contentsMargins()
        assert (
            stage_margins.left(),
            stage_margins.top(),
            stage_margins.right(),
            stage_margins.bottom(),
        ) == (1, 1, 1, 1)
        margins = widget._layout.contentsMargins()
        assert (margins.left(), margins.top(), margins.right(), margins.bottom()) == (0, 0, 0, 0)
        assert widget.spark_strip.isHidden()

        # Single dataset hides the spark strip.
        single_ds = NepPlotData(
            np.array([[1.0, 1.0], [2.0, 2.0]], dtype=np.float32),
            title="energy",
        )
        widget.set_dataset(SimpleNamespace(datasets=[single_ds], select_index=set(), reject_index=set()))
        assert widget.spark_strip.isHidden()

        # Two datasets display N - 1 = 1 inactive card in the spark strip.
        pair_desc = NepPlotData(
            np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float32),
            title="descriptor",
            parity_mode=False,
        )
        widget.set_dataset(
            SimpleNamespace(datasets=[pair_desc, single_ds], select_index=set(), reject_index=set())
        )
        assert not widget.spark_strip.isHidden()
        assert [c.dataset_index for c in widget.spark_strip.cards] == [1]
        assert [c.title_label.text() for c in widget.spark_strip.cards] == ["Energy"]

        # Five datasets populate spark strip with the N - 1 = 4 inactive subplots (excluding active main).
        datasets = [
            NepPlotData(np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]], dtype=np.float32), title="descriptor", parity_mode=False),
            NepPlotData(np.array([[1.01, 1.0], [2.02, 2.0], [3.01, 3.0]], dtype=np.float32), title="energy"),
            NepPlotData(np.array([[0.1, 0.0], [1.1, 1.0], [2.1, 2.0]], dtype=np.float32), title="force"),
            NepPlotData(np.array([[0.5, 0.5], [1.5, 1.5], [2.5, 2.5]], dtype=np.float32), title="virial"),
            NepPlotData(np.array([[0.2, 0.2], [1.2, 1.2], [2.2, 2.2]], dtype=np.float32), title="stress"),
        ]
        result_data = SimpleNamespace(datasets=datasets, select_index={1}, reject_index=set())
        widget.resize(960, 620)
        widget.set_dataset(result_data)
        widget.show()
        qapp.processEvents()

        assert not widget.spark_strip.isHidden()
        assert len(widget.spark_strip.cards) == 4
        assert widget.spark_strip.card_for_dataset(0) is None
        assert [c.dataset_index for c in widget.spark_strip.cards] == [1, 2, 3, 4]
        assert [c.title_label.text() for c in widget.spark_strip.cards] == [
            "Energy",
            "Force",
            "Virial",
            "Stress",
        ]
        assert all(not c.is_active for c in widget.spark_strip.cards)
        assert mock_canvas.get_active_dataset_index() == 0
        original_card_ids = [id(c) for c in widget.spark_strip.cards]

        # Single-click on Force spark card picks structure WITHOUT switching active main dataset,
        # and emits structureIndexChanged exactly once (no double emission).
        force_card = widget.spark_strip.card_for_dataset(2)
        assert force_card is not None
        QTest.mouseClick(
            force_card.scatter_view,
            Qt.MouseButton.LeftButton,
            pos=force_card.scatter_view.rect().center(),
        )
        qapp.processEvents()
        assert len(mock_canvas.pick_calls) == 1
        assert mock_canvas.pick_calls[0][0] == 2
        assert mock_canvas.get_active_dataset_index() == 0
        assert [c.dataset_index for c in widget.spark_strip.cards] == [1, 2, 3, 4]
        assert emitted_structures == [2]

        # Double-click on Force spark card (slot 1) promotes Force to main plot and rotates
        # Descriptor (0) into Force's exact card slot while reusing all 4 card widgets in-place.
        QTest.mouseDClick(
            force_card.scatter_view,
            Qt.MouseButton.LeftButton,
            pos=force_card.scatter_view.rect().center(),
        )
        qapp.processEvents()
        assert mock_canvas.get_active_dataset_index() == 2
        assert widget.stage_header.title_label.text() == "Force Parity"
        assert len(widget.spark_strip.cards) == 4
        assert widget.spark_strip.card_for_dataset(2) is None
        assert [c.dataset_index for c in widget.spark_strip.cards] == [1, 0, 3, 4]
        assert [c.title_label.text() for c in widget.spark_strip.cards] == [
            "Energy",
            "Descriptor",
            "Virial",
            "Stress",
        ]
        assert [id(c) for c in widget.spark_strip.cards] == original_card_ids
        assert all(not c.is_active for c in widget.spark_strip.cards)

        # Double-clicking Virial (slot 2) rotates Force (2) into Virial's exact slot.
        virial_card = widget.spark_strip.card_for_dataset(3)
        assert virial_card is not None
        QTest.mouseDClick(
            virial_card.scatter_view,
            Qt.MouseButton.LeftButton,
            pos=virial_card.scatter_view.rect().center(),
        )
        qapp.processEvents()
        assert mock_canvas.get_active_dataset_index() == 3
        assert widget.stage_header.title_label.text() == "Virial Parity"
        assert [c.dataset_index for c in widget.spark_strip.cards] == [1, 0, 2, 4]
        assert [c.title_label.text() for c in widget.spark_strip.cards] == [
            "Energy",
            "Descriptor",
            "Force",
            "Stress",
        ]
        assert [id(c) for c in widget.spark_strip.cards] == original_card_ids

        # Switching dock Bottom <-> Right repositions spark_strip in _body_grid.
        widget.stage_header.dock_side_button.click()
        qapp.processEvents()
        assert widget.spark_strip.dock == "side"
        idx_in_grid = widget._body_grid.indexOf(widget.spark_strip)
        row, col, _rs, _cs = widget._body_grid.getItemPosition(idx_in_grid)
        assert (row, col) == (0, 1)

        widget.stage_header.dock_bottom_button.click()
        qapp.processEvents()
        assert widget.spark_strip.dock == "bottom"
        idx_in_grid = widget._body_grid.indexOf(widget.spark_strip)
        row, col, _rs, _cs = widget._body_grid.getItemPosition(idx_in_grid)
        assert (row, col) == (1, 0)

        # overlaysChanged coalesces via 16ms QTimer and refreshes spark strip.
        result_data.select_index = {0, 1, 2}
        mock_canvas.overlaysChanged.emit()
        mock_canvas.overlaysChanged.emit()
        assert widget._spark_refresh_timer.isActive()
        QTest.qWait(40)
        qapp.processEvents()
        assert not widget._spark_refresh_timer.isActive()
    finally:
        widget.close()
        widget.deleteLater()


def test_nep_result_plot_widget_spark_pick_fallback_without_canvas_picker(qapp):
    """When pick_structure_in_dataset is absent on a canvas stub, fallback picks nearest point."""
    stub_canvas = _ContractMockCanvas()
    assert not hasattr(stub_canvas, "pick_structure_in_dataset")

    with patch.object(
        nep_view_module,
        "create_result_canvas",
        return_value=(stub_canvas, False),
    ):
        widget = NepResultPlotWidget()

    emitted: list[int] = []
    widget.structureIndexChanged.connect(emitted.append)
    try:
        ds0 = NepPlotData(
            np.array([[0.0, 0.0], [5.0, 5.0], [10.0, 10.0]], dtype=np.float32),
            title="descriptor",
            parity_mode=False,
        )
        ds1 = NepPlotData(
            np.array([[0.0, 0.0], [5.0, 5.0], [10.0, 10.0]], dtype=np.float32),
            title="energy",
        )
        widget.set_dataset(SimpleNamespace(datasets=[ds0, ds1], select_index=set(), reject_index=set()))
        widget.resize(800, 540)
        widget.show()
        qapp.processEvents()

        # Trigger point pick right on structure 1 at (5.0, 5.0) in energy subplot.
        widget.spark_strip.pointPickRequested.emit(1, 5.05, 4.95, 0.5, 0.5)
        qapp.processEvents()
        assert emitted == [1]
        # Active main plot did NOT switch away from dataset 0.
        assert stub_canvas.get_active_dataset_index() == 0
    finally:
        widget.close()
        widget.deleteLater()


def test_nep_result_plot_widget_new_pattern_spark_methods_safe():
    widget = NepResultPlotWidget.__new__(NepResultPlotWidget)
    widget.canvas = SimpleNamespace()
    NepResultPlotWidget._apply_spark_strip_dock(widget, "side")
    NepResultPlotWidget._refresh_spark_strip(widget)
    NepResultPlotWidget._schedule_spark_strip_refresh(widget)
    NepResultPlotWidget._on_spark_card_activated(widget, 0)
    NepResultPlotWidget._on_spark_point_pick_requested(widget, 0, 0.0, 0.0, 1.0, 1.0)


def test_fallback_spark_payloads_excludes_active_and_follows_slot_order():
    datasets = [
        NepPlotData(np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float32), title="descriptor", parity_mode=False),
        NepPlotData(np.array([[1.0, 1.0], [2.0, 2.0]], dtype=np.float32), title="energy"),
        NepPlotData(np.array([[0.1, 0.0], [1.1, 1.0]], dtype=np.float32), title="force"),
        NepPlotData(np.array([[0.5, 0.5], [1.5, 1.5]], dtype=np.float32), title="virial"),
        NepPlotData(np.array([[0.2, 0.2], [1.2, 1.2]], dtype=np.float32), title="stress"),
    ]

    # Empty or single dataset returns [].
    assert _build_fallback_spark_payloads(None) == []
    assert _build_fallback_spark_payloads(SimpleNamespace(nep_result_data=SimpleNamespace(datasets=[]))) == []
    assert (
        _build_fallback_spark_payloads(
            SimpleNamespace(nep_result_data=SimpleNamespace(datasets=[datasets[0]]))
        )
        == []
    )

    # Follows _plot_dataset_indices[1:] slot order when present.
    slotted_canvas = SimpleNamespace(
        nep_result_data=SimpleNamespace(datasets=datasets, select_index=set(), reject_index=set()),
        _plot_dataset_indices=[2, 1, 0, 3, 4],
        get_active_dataset_index=lambda: 2,
    )
    slotted_payloads = _build_fallback_spark_payloads(slotted_canvas)
    assert [p["dataset_index"] for p in slotted_payloads] == [1, 0, 3, 4]
    assert all(p["active"] is False for p in slotted_payloads)

    # Falls back to [i for i in range(len(datasets)) if i != active_idx] without _plot_dataset_indices.
    plain_canvas = SimpleNamespace(
        nep_result_data=SimpleNamespace(datasets=datasets, select_index=set(), reject_index=set()),
        get_active_dataset_index=lambda: 2,
    )
    plain_payloads = _build_fallback_spark_payloads(plain_canvas)
    assert [p["dataset_index"] for p in plain_payloads] == [0, 1, 3, 4]
    assert all(p["active"] is False for p in plain_payloads)


def test_nep_result_plot_widget_real_vispy_spark_rotation_and_stage_margins(qapp):
    widget = NepResultPlotWidget()
    try:
        stage_margins = widget._stage_layout.contentsMargins()
        assert (
            stage_margins.left(),
            stage_margins.top(),
            stage_margins.right(),
            stage_margins.bottom(),
        ) == (1, 1, 1, 1)

        datasets = [
            NepPlotData(np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]], dtype=np.float32), title="descriptor", parity_mode=False),
            NepPlotData(np.array([[1.01, 1.0], [2.02, 2.0], [3.01, 3.0]], dtype=np.float32), title="energy"),
            NepPlotData(np.array([[0.1, 0.0], [1.1, 1.0], [2.1, 2.0]], dtype=np.float32), title="force"),
            NepPlotData(np.array([[0.5, 0.5], [1.5, 1.5], [2.5, 2.5]], dtype=np.float32), title="virial"),
            NepPlotData(np.array([[0.2, 0.2], [1.2, 1.2], [2.2, 2.2]], dtype=np.float32), title="stress"),
        ]
        result_data = SimpleNamespace(
            datasets=datasets,
            select_index=set(),
            reject_index=set(),
            clear_selection=MagicMock(),
            clear_selection_history=MagicMock(),
        )
        widget.resize(960, 620)
        widget.set_dataset(result_data)
        widget.show()
        qapp.processEvents()

        assert not widget.spark_strip.isHidden()
        assert [c.dataset_index for c in widget.spark_strip.cards] == [1, 2, 3, 4]
        assert [c.title_label.text() for c in widget.spark_strip.cards] == [
            "Energy",
            "Force",
            "Virial",
            "Stress",
        ]
        card_ids = [id(c) for c in widget.spark_strip.cards]

        # Double-clicking Force rotates Descriptor into Force's exact card slot.
        force_card = widget.spark_strip.card_for_dataset(2)
        assert force_card is not None
        QTest.mouseDClick(
            force_card.scatter_view,
            Qt.MouseButton.LeftButton,
            pos=force_card.scatter_view.rect().center(),
        )
        qapp.processEvents()

        assert widget.stage_header.title_label.text() == "Force Parity"
        assert [c.dataset_index for c in widget.spark_strip.cards] == [1, 0, 3, 4]
        assert [c.title_label.text() for c in widget.spark_strip.cards] == [
            "Energy",
            "Descriptor",
            "Virial",
            "Stress",
        ]
        assert [id(c) for c in widget.spark_strip.cards] == card_ids
    finally:
        widget.close()
        widget.deleteLater()
