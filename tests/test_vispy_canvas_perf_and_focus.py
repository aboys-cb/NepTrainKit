#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Comprehensive tests for VisPy 2D publication styling, smart outlier focus, and large-dataset perf."""

from __future__ import annotations

import os
import gc
import weakref
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from PySide6.QtGui import QBrush, QColor, QPen
from PySide6.QtWidgets import QApplication

os.environ["LOCALAPPDATA"] = str(Path(__file__).resolve().parent / "_localappdata")

from NepTrainKit import palette
from NepTrainKit.config import Config
from NepTrainKit.core.io.base import NepPlotData
from NepTrainKit.ui.canvas.base.canvas import CanvasBase, dataset_axis_labels
from NepTrainKit.ui.canvas.vispy import canvas as vispy_canvas
from NepTrainKit.ui.canvas.vispy.fast_scatter import FastScatterVisual
from NepTrainKit.ui.plot_style import Brushes, Pens, mkPen, resolve_default_scatter_style


@pytest.fixture(scope="module", autouse=True)
def _qt_app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def restore_plot_prefs():
    prev_range = Config.get("plot", "range_mode")
    prev_dock = Config.get("plot", "thumbnail_dock")
    Config.set("plot", "range_mode", "smart")
    Config.set("plot", "thumbnail_dock", "bottom")
    yield
    if prev_range is None:
        Config.delete("plot", "range_mode")
    else:
        Config.set("plot", "range_mode", prev_range)
    if prev_dock is None:
        Config.delete("plot", "thumbnail_dock")
    else:
        Config.set("plot", "thumbnail_dock", prev_dock)


def _make_result_data(datasets):
    return SimpleNamespace(
        datasets=datasets,
        select_index=set(),
        reject_index=set(),
    )


# ---------------------------------------------------------------------------
# 1. Smart Quantile Auto-Focus & Outlier Summary
# ---------------------------------------------------------------------------


def test_smart_range_clips_extreme_energy_outliers_and_reports_summary():
    rng = np.random.default_rng(123)
    n_core = 500
    core_ref = rng.normal(-7.8, 0.25, n_core)
    core_pred = core_ref + rng.normal(0.0, 0.015, n_core)
    # Append two extreme outliers: -3400 eV broken frame and 0 eV isolated-atom ref.
    x = np.concatenate([core_ref, [-3400.0, 0.0]])
    y = np.concatenate([core_pred, [-3395.0, 0.02]])
    sidx = np.arange(x.size, dtype=np.int64)

    sx, sy, summary = vispy_canvas.compute_smart_data_range(
        x, y, parity_mode=True, range_mode="smart", structure_index=sidx, include_summary=True
    )
    fx, fy, full_summary = vispy_canvas.compute_smart_data_range(
        x, y, parity_mode=True, range_mode="full", structure_index=sidx, include_summary=True
    )

    assert sx == sy
    assert sx[0] > -20.0 and sx[1] < -5.0
    assert summary["mode"] == "smart"
    assert summary["smart_active"] is True
    assert summary["outside_points"] == 2
    assert summary["smart_outside_points"] == 2
    assert summary["outside_structures"] == 2
    assert summary["direction"] == "mixed"

    assert fx[0] < -3400.0 and fx[1] > 0.0
    assert full_summary["mode"] == "full"
    assert full_summary["smart_active"] is True
    assert full_summary["smart_outside_points"] == 2
    assert full_summary["outside_points"] == 2
    assert full_summary["outside_structures"] == 2


def test_smart_range_direction_classification_for_single_quadrant_and_pca_outliers():
    rng = np.random.default_rng(7)
    core_x = rng.normal(0.0, 1.0, 400)
    core_y = rng.normal(0.0, 1.0, 400)

    # Bottom-left parity outliers
    x_bl = np.concatenate([core_x, [-80.0, -85.0]])
    y_bl = np.concatenate([core_y, [-79.0, -86.0]])
    _, _, sum_bl = vispy_canvas.compute_smart_data_range(
        x_bl, y_bl, parity_mode=True, range_mode="smart", include_summary=True
    )
    assert sum_bl["smart_active"] is True
    assert sum_bl["direction"] == "bottom-left"
    assert sum_bl["outside_points"] == 2

    # Non-parity descriptor PCA top-right outlier
    x_tr = np.concatenate([core_x, [60.0, 62.0]])
    y_tr = np.concatenate([core_y, [55.0, 58.0]])
    sx, sy, sum_tr = vispy_canvas.compute_smart_data_range(
        x_tr, y_tr, parity_mode=False, range_mode="smart", include_summary=True
    )
    assert sum_tr["smart_active"] is True
    assert sum_tr["direction"] == "top-right"
    assert sx[1] < 10.0 and sy[1] < 10.0

    # Purely vertical (top) outlier on non-parity plot
    x_top = np.concatenate([core_x, [0.1, -0.2]])
    y_top = np.concatenate([core_y, [90.0, 95.0]])
    _, _, sum_top = vispy_canvas.compute_smart_data_range(
        x_top, y_top, parity_mode=False, range_mode="smart", include_summary=True
    )
    assert sum_top["smart_active"] is True
    assert sum_top["direction"] == "top"


def test_smart_range_keeps_interleaved_force_components():
    fx = np.linspace(-0.1, 0.1, vispy_canvas.VISPY_SMART_QUANTILE_SAMPLE_LIMIT)
    force = np.column_stack((fx, fx + 3, fx - 3))
    for values in (force.ravel(), force.T.ravel()):
        _, _, summary = vispy_canvas.compute_smart_data_range(
            values, values, parity_mode=True, include_summary=True
        )
        assert summary["outside_points"] == 0


def test_smart_range_does_not_clip_clean_gaussian_uniform_or_discrete_clouds():
    rng = np.random.default_rng(99)
    for n in (50, 10_000, 200_000):
        gx = rng.normal(-5.0, 0.4, n).astype(np.float32)
        gy = gx + rng.normal(0.0, 0.02, n).astype(np.float32)
        _, _, summary = vispy_canvas.compute_smart_data_range(
            gx, gy, parity_mode=True, range_mode="smart", include_summary=True
        )
        assert summary["smart_active"] is False
        assert summary["outside_points"] == 0
        assert summary["direction"] == ""

    ux = rng.uniform(-10.0, 10.0, 5000).astype(np.float32)
    uy = rng.uniform(-10.0, 10.0, 5000).astype(np.float32)
    _, _, u_sum = vispy_canvas.compute_smart_data_range(
        ux, uy, parity_mode=False, range_mode="smart", include_summary=True
    )
    assert u_sum["smart_active"] is False

    # Tight discrete clusters should not collapse.
    dx = np.repeat(np.array([0.0, 1.0, 2.0]), 50)
    dy = dx.copy()
    _, _, d_sum = vispy_canvas.compute_smart_data_range(
        dx, dy, parity_mode=True, range_mode="smart", include_summary=True
    )
    assert d_sum["smart_active"] is False


def test_canvas_set_range_mode_persists_updates_ranges_and_emits_signal(restore_plot_prefs):
    rng = np.random.default_rng(11)
    core = rng.normal(-8.0, 0.2, 200).astype(np.float32)
    ref = np.concatenate([core, np.array([-3400.0], dtype=np.float32)])
    pred = np.concatenate([core + 0.01, np.array([-3399.0], dtype=np.float32)])
    energy = NepPlotData(np.column_stack([pred, ref]), title="energy")
    desc = NepPlotData(
        np.column_stack(
            [
                np.concatenate([rng.normal(0.0, 1.0, 200), [80.0]]),
                np.concatenate([rng.normal(0.0, 1.0, 200), [80.0]]),
            ]
        ),
        title="descriptor",
        parity_mode=False,
    )

    canvas = vispy_canvas.VispyCanvas()
    try:
        meta_events = []
        canvas.viewMetaChanged.connect(lambda: meta_events.append(canvas.range_mode))
        canvas.init_axes(2)
        canvas.set_nep_result_data(_make_result_data([energy, desc]))
        canvas.plot_nep_result()

        assert canvas.range_mode == "smart"
        summary = canvas.get_active_outlier_summary()
        assert summary["mode"] == "smart"
        assert summary["smart_active"] is True
        assert summary["outside_points"] == 1
        assert summary["outside_structures"] == 1
        assert summary["direction"] == "bottom-left"
        smart_rect = canvas.axes_list[0].view.camera.rect
        assert smart_rect.left > -20.0
        # Thumbnail preview range should also reflect smart mode.
        thumb_smart_x = canvas.axes_list[1]._preview_image_range[0]
        assert thumb_smart_x[1] < 20.0

        # Pan away, then auto_range() must restore smart bounds.
        canvas.axes_list[0].view.camera.set_range(x=(-500, 500), y=(-500, 500), z=(0, 0), margin=0.0)
        canvas.auto_range()
        assert canvas.axes_list[0].view.camera.rect.left > -20.0

        # Switch to Full Range
        before = len(meta_events)
        canvas.set_range_mode("full", persist=True)
        assert canvas.range_mode == "full"
        assert Config.get("plot", "range_mode") == "full"
        assert len(meta_events) > before
        full_rect = canvas.axes_list[0].view.camera.rect
        assert full_rect.left < -3400.0
        thumb_full_x = canvas.axes_list[1]._preview_image_range[0]
        assert thumb_full_x[1] > 79.0

        full_summary = canvas.get_active_outlier_summary()
        assert full_summary["mode"] == "full"
        assert full_summary["smart_active"] is True
        assert full_summary["smart_outside_points"] == 1

        # Backwards-compat invariant: direct cache.preview() without range_mode defaults to "full"
        _, def_x, _, _ = canvas._dataset_cache.preview(energy, (0.2, 0.4, 0.7, 1.0), True)
        assert def_x[0] < -3400.0
    finally:
        canvas.close()


# ---------------------------------------------------------------------------
# 2. Publication Styling, Tickers, Grid, Dashed Diagonal, Dock, Chrome, Metrics
# ---------------------------------------------------------------------------


def test_tickers_suppress_protruding_minor_whiskers():
    canvas = vispy_canvas.VispyCanvas()
    try:
        canvas.init_axes(2)
        main_ax = canvas.axes_list[0].xaxis.axis
        thumb_ax = canvas.axes_list[1].xaxis.axis

        # Give realistic pixel lengths and wide domains that normally generate dozens of minors.
        main_ax.pos = np.array([[0.0, 0.0], [320.0, 0.0]])
        main_ax.domain = (-100.0, 100.0)
        thumb_ax.pos = np.array([[0.0, 0.0], [180.0, 0.0]])
        thumb_ax.domain = (-100.0, 100.0)

        m_maj, m_min, m_lbl = main_ax.ticker._get_tick_frac_labels()
        t_maj, t_min, t_lbl = thumb_ax.ticker._get_tick_frac_labels()

        assert isinstance(main_ax.ticker, vispy_canvas._ReadableAxisTicker)
        assert isinstance(thumb_ax.ticker, vispy_canvas._CompactAxisTicker)
        assert t_min.size == 0
        assert len(t_lbl) == len(t_maj)
        assert len(m_lbl) == len(m_maj)
        assert m_min.size == max(0, m_maj.size - 1)
        if m_min.size > 0:
            expected_mids = 0.5 * (np.sort(m_maj)[:-1] + np.sort(m_maj)[1:])
            np.testing.assert_allclose(m_min, expected_mids)
            assert np.all((m_min >= 0.0) & (m_min <= 1.0))
    finally:
        canvas.close()


def test_axis_labels_cover_descriptor_dipole_polarizability_and_explicit_override():
    assert dataset_axis_labels(SimpleNamespace(title="descriptor")) == ("Descriptor PC1", "Descriptor PC2")
    assert dataset_axis_labels(SimpleNamespace(title="dipole")) == (
        "Reference dipole (a.u./atom)",
        "Predicted dipole (a.u./atom)",
    )
    assert dataset_axis_labels(SimpleNamespace(title="Polar Diag")) == (
        "Reference polarizability (a.u./atom)",
        "Predicted polarizability (a.u./atom)",
    )
    assert dataset_axis_labels(SimpleNamespace(title="polarizability")) == (
        "Reference polarizability (a.u./atom)",
        "Predicted polarizability (a.u./atom)",
    )
    assert dataset_axis_labels(
        SimpleNamespace(title="descriptor", x_label="Custom X", y_label="Custom Y")
    ) == ("Custom X", "Custom Y")


def test_publication_frame_grid_dashed_diagonal_and_depth_test_states(restore_plot_prefs):
    canvas = vispy_canvas.VispyCanvas()
    try:
        assert palette.PLOT_CARD_BG == palette.SURFACE
        assert canvas.bgcolor.hex.upper() == palette.SURFACE.upper()
        assert canvas.grid.spacing == 8
        assert canvas.grid.margin == 6
        canvas.init_axes(2)
        main_plot = canvas.axes_list[0]
        thumb_plot = canvas.axes_list[1]

        # White inner view + 1px strong border
        assert main_plot.view.bgcolor.hex.upper() == palette.PLOT_BACKGROUND.upper()
        assert main_plot.view.border_color.hex.upper() == palette.PLOT_BORDER.upper()
        assert main_plot.right_padding.width_max == 6

        energy = NepPlotData(
            np.column_stack([np.linspace(-5, -4, 30), np.linspace(-5, -4, 30) + 0.002]),
            title="energy",
        )
        force = NepPlotData(
            np.column_stack([np.linspace(-2, 2, 30), np.linspace(-2, 2, 30) - 0.01]),
            title="force",
        )
        canvas.set_nep_result_data(_make_result_data([energy, force]))
        canvas.plot_nep_result()

        # Subtle major grid visible on main plot, hidden on thumbnail
        assert main_plot._grid_lines.visible is True
        assert main_plot._grid_lines.order == 0
        assert main_plot._grid_lines._line_visual._vshare.gl_state["depth_test"] is False
        assert thumb_plot._grid_lines.visible is False

        # Preview image + overlay image explicitly disable depth_test and enable alpha blend
        assert thumb_plot._preview_image._vshare.gl_state["depth_test"] is False
        assert thumb_plot._preview_image._vshare.gl_state["blend"] is True
        canvas.update_scatter_color(list(range(30)), Brushes.Selected)
        assert "selected" in thumb_plot._overlay_images
        assert thumb_plot._overlay_images["selected"]._vshare.gl_state["depth_test"] is False
        assert thumb_plot._overlay_images["selected"]._vshare.gl_state["blend"] is True

        # Dashed diagonal on both main and zero-gutter thumbnail (even when thumb xaxis is hidden)
        for plot in (main_plot, thumb_plot):
            assert plot._diagonal is not None
            assert plot._diagonal.visible is True
            assert plot._diagonal.order == 3
            assert plot._diagonal._connect == "segments"
            assert plot._diagonal._line_visual._vshare.gl_state["depth_test"] is False
            assert plot._diagonal.pos.shape[0] == 2 * vispy_canvas.DIAGONAL_DASH_COUNT

        # Zero-gutter thumbnail axes & compact KPI card header
        assert thumb_plot.xaxis.visible is False
        assert thumb_plot.yaxis.visible is False
        assert thumb_plot.xaxis.height_max == 0
        assert thumb_plot.yaxis.width_max == 0
        assert thumb_plot.right_padding.width_max == 0
        assert thumb_plot.title_label.height_min == 24
        assert thumb_plot.title_label.height_max == 24
        assert thumb_plot.title_label._text_visual.font_size == 9
        assert thumb_plot.title_label._text_visual.text.startswith("Force  ·  ")
        assert "meV/Å" in thumb_plot.title_label._text_visual.text
    finally:
        canvas.close()


def test_single_click_subplot_pick_double_click_switch_dock_and_external_chrome(restore_plot_prefs):
    canvas = vispy_canvas.VispyCanvas()
    try:
        canvas.init_axes(3)
        energy = NepPlotData(np.column_stack([np.linspace(0, 1, 12), np.linspace(0, 1, 12)]), title="energy")
        force = NepPlotData(np.column_stack([np.linspace(0, 2, 12), np.linspace(0, 2, 12) + 0.05]), title="force")
        desc = NepPlotData(
            np.column_stack([np.linspace(-1, 1, 12), np.linspace(1, -1, 12)]),
            title="descriptor",
            parity_mode=False,
        )
        canvas.set_nep_result_data(_make_result_data([energy, force, desc]))
        canvas.plot_nep_result()

        assert canvas.get_active_dataset_index() == 0
        assert canvas.axes_list[2].title_label._text_visual.text == "Descriptor"

        # Single left-click on inactive subplot picks a structure WITHOUT swapping plots
        picked_ids = []
        canvas.structureIndexChanged.connect(picked_ids.append)
        with patch.object(canvas, "_get_clicked_axes", return_value=canvas.axes_list[1]), patch.object(
            canvas, "structure_at", return_value=7
        ) as pick_spy:
            result = canvas.on_mouse_press(SimpleNamespace(button=1, pos=(50, 50)))
        assert result is False
        pick_spy.assert_called_once_with((50, 50), canvas.axes_list[1])
        assert picked_ids == [7]
        assert canvas.get_active_dataset_index() == 0
        assert canvas.get_axes_dataset(canvas.axes_list[0]) is energy

        # Double-click (switch_view_box) on inactive subplot promotes it to the main plot
        with patch.object(canvas, "_get_clicked_axes", return_value=canvas.axes_list[1]):
            canvas.switch_view_box(SimpleNamespace(pos=(50, 50)))
        assert canvas.get_active_dataset_index() == 1
        assert canvas.get_axes_dataset(canvas.axes_list[0]) is force

        # Double-clicking the thumbnail title_label resolves to the ViewBoxWidget and swaps
        with patch.object(canvas, "visual_at", return_value=canvas.axes_list[2].title_label):
            assert canvas._get_clicked_axes((10, 10)) is canvas.axes_list[2]
            canvas.switch_view_box(SimpleNamespace(pos=(10, 10)))
        assert canvas.get_active_dataset_index() == 2
        assert canvas.get_axes_dataset(canvas.axes_list[0]) is desc
        # Switch back to force for subsequent checks
        assert canvas.activate_dataset_by_index(1) is True

        # Programmatic activation by dataset index
        meta_count = 0
        axes_count = 0

        def _inc_meta():
            nonlocal meta_count
            meta_count += 1

        def _inc_axes():
            nonlocal axes_count
            axes_count += 1

        canvas.viewMetaChanged.connect(_inc_meta)
        canvas.CurrentAxesChanged.connect(_inc_axes)
        assert canvas.activate_dataset_by_index(2) is True
        assert canvas.get_active_dataset_index() == 2
        assert canvas.get_axes_dataset(canvas.axes_list[0]) is desc
        assert meta_count >= 1 and axes_count >= 1
        # Activating already-active index is a no-op
        assert canvas.activate_dataset_by_index(2) is False

        # External chrome hides main OpenGL title & floating RMSE with tight 8px top spacer and 4px grid margin
        canvas.activate_dataset_by_index(1)
        canvas.set_external_chrome_enabled(True)
        assert canvas.grid.margin == 4
        assert canvas.grid.spacing == 8
        assert canvas.axes_list[0].title_label.visible is False
        assert canvas.axes_list[0].title_label._text_visual.text == ""
        assert canvas.axes_list[0].title_label.height_min == 8
        assert canvas.axes_list[0].title_label.height_max == 8
        assert canvas.axes_list[0].text.visible is False
        assert canvas.axes_list[1].title_label.visible is True
        assert canvas.axes_list[1].title_label.height_min == 24
        assert canvas.axes_list[1].title_label.height_max == 24

        canvas.set_external_chrome_enabled(False)
        assert canvas.grid.margin == 6
        assert canvas.grid.spacing == 8
        assert canvas.axes_list[0].title_label.visible is True
        assert canvas.axes_list[0].title_label.height_min == 0
        assert canvas.axes_list[0].title_label.height_max == 30
        assert canvas.axes_list[0].text.visible is True

        # Bottom <-> Side dock layout transitions cleanly and solver stays valid
        assert canvas.thumbnail_dock == "bottom"
        assert canvas.axes_list[0]._layout_position == (0, 0, 7, 2)
        assert canvas.axes_list[1]._layout_position == (7, 0, 2, 1)
        assert canvas.axes_list[2]._layout_position == (7, 1, 2, 1)

        canvas.set_thumbnail_dock("side", persist=True)
        assert canvas.thumbnail_dock == "side"
        assert Config.get("plot", "thumbnail_dock") == "side"
        assert canvas.axes_list[0]._layout_position == (0, 0, 2, 4)
        assert canvas.axes_list[1]._layout_position == (0, 4, 1, 1)
        assert canvas.axes_list[2]._layout_position == (1, 4, 1, 1)
        canvas.grid._recreate_solver()

        canvas.set_thumbnail_dock("bottom", persist=True)
        assert canvas.axes_list[0]._layout_position == (0, 0, 7, 2)
        canvas.grid._recreate_solver()
    finally:
        canvas.close()


def test_translucent_default_scatter_style_and_dual_ring_current_point(restore_plot_prefs):
    # Untouched transparent white default brush gets translucent fill derived from edge + 0.9px edge
    default_brush = QBrush(QColor(palette.PLOT_MARKER_FACE))
    default_brush_color = default_brush.color()
    default_brush_color.setAlpha(0)
    default_brush = QBrush(default_brush_color)
    resolved_brush, resolved_pen = resolve_default_scatter_style(default_brush, Pens.Default)
    assert resolved_brush.color().red() == Pens.Default.color().red()
    assert resolved_brush.color().green() == Pens.Default.color().green()
    assert resolved_brush.color().blue() == Pens.Default.color().blue()
    assert pytest.approx(resolved_brush.color().alphaF(), abs=0.02) == palette.PLOT_DEFAULT_FACE_ALPHA
    assert pytest.approx(resolved_pen.widthF(), abs=1e-6) == 0.9

    # Explicit user face alpha or non-white face color is preserved untouched
    custom_brush = QBrush(QColor("#123456"))
    custom_pen = mkPen(color="#654321", width=2.0)
    kept_brush, kept_pen = resolve_default_scatter_style(custom_brush, custom_pen)
    assert kept_brush is custom_brush
    assert kept_pen is custom_pen

    # Dual-ring current marker keeps current_point._data['a_position'] shape (1, 3)
    plot = vispy_canvas.ViewBoxWidget("energy", full_detail=True)
    plot.set_current_point(np.array([1.5], dtype=np.float32), np.array([1.6], dtype=np.float32))
    assert plot.current_point._data["a_position"].shape == (1, 3)
    np.testing.assert_allclose(plot.current_point._data["a_position"][:, :2], [[1.5, 1.6]])
    assert plot._current_point_halo is not None
    assert plot._current_point_halo.visible is True
    assert plot._current_point_halo.order == 99
    assert plot.current_point.order == 100
    assert plot._current_point_halo._data["a_size"][0] > plot.current_point._data["a_size"][0]

    # Per-atom multi-point mode hides the halo
    plot.set_current_point(np.array([1.0, 2.0], dtype=np.float32), np.array([1.1, 2.1], dtype=np.float32))
    assert plot._current_point_halo.visible is False
    assert plot.current_point._data["a_position"].shape == (2, 3)


def test_get_dataset_metrics_computes_rmse_mae_r2_and_caches(restore_plot_prefs):
    ref = np.array([0.0, 1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    pred = ref + np.array([0.01, -0.01, 0.02, -0.02, 0.0], dtype=np.float64)
    energy = NepPlotData(np.column_stack([pred, ref]), title="energy")
    desc = NepPlotData(np.column_stack([ref, pred]), title="descriptor", parity_mode=False)

    canvas = vispy_canvas.VispyCanvas()
    try:
        canvas.init_axes(2)
        canvas.set_nep_result_data(_make_result_data([energy, desc]))
        canvas.plot_nep_result()

        m = canvas.get_dataset_metrics()
        expected_rmse = float(np.sqrt(np.mean((pred - ref) ** 2)))
        expected_mae = float(np.mean(np.abs(pred - ref)))
        expected_r2 = float(1.0 - np.sum((pred - ref) ** 2) / np.sum((ref - np.mean(ref)) ** 2))

        assert m["title"] == "energy"
        assert m["display_title"] == "Energy"
        assert m["unit"] == "meV/atom"
        assert m["parity"] is True
        assert m["has_metrics"] is True
        assert m["rmse"] == pytest.approx(expected_rmse, rel=1e-6)
        assert m["mae"] == pytest.approx(expected_mae, rel=1e-6)
        assert m["r2"] == pytest.approx(expected_r2, rel=1e-6)
        assert "meV/atom" in m["rmse_text"]
        assert "meV/atom" in m["mae_text"]
        assert m["r2_text"] == f"{expected_r2:.4f}"

        dm = canvas.get_dataset_metrics(desc)
        assert dm["display_title"] == "Descriptor"
        assert dm["has_metrics"] is False
        assert dm["rmse"] is None
        assert dm["rmse_text"] == ""
    finally:
        canvas.close()


# ---------------------------------------------------------------------------
# 3. Large-Dataset Performance Optimizations
# ---------------------------------------------------------------------------


def test_spatial_bin_index_picking_matches_bruteforce_with_outliers(restore_plot_prefs):
    rng = np.random.default_rng(2026)
    n_core = 15_000
    x = np.concatenate([rng.normal(0.0, 2.0, n_core), np.array([-3400.0, 500.0])]).astype(np.float32)
    y = np.concatenate([x[:n_core] + rng.normal(0.0, 0.3, n_core), np.array([-3399.0, 498.0])]).astype(np.float32)
    all_data = np.column_stack([y, x])
    dataset = NepPlotData(all_data, title="energy")

    canvas = vispy_canvas.VispyCanvas()
    try:
        canvas.init_axes(1)
        canvas.set_nep_result_data(_make_result_data([dataset]))
        canvas.plot_nep_result()
        plot = canvas.axes_list[0]

        # Test 30 queries including core hits, misses, and outlier hits
        probe_indices = list(rng.choice(n_core, size=25, replace=False)) + [n_core, n_core + 1]
        dx = 0.08
        dy = 0.08

        def brute_force(x0, y0):
            mask = (x > -10000) & (np.abs(x - x0) <= dx) & (np.abs(y - y0) <= dy)
            if not np.any(mask):
                return None
            cand = np.nonzero(mask)[0]
            dist2 = ((x[cand] - x0) / dx) ** 2 + ((y[cand] - y0) / dy) ** 2
            best = int(np.argmin(dist2))
            return int(cand[best]) if float(dist2[best]) <= 1.0 else None

        for idx in probe_indices:
            x0 = float(x[idx]) + 0.01
            y0 = float(y[idx]) - 0.01

            def _map(_axes, pos, _x0=x0, _y0=y0):
                if pos == (16, 10):
                    return _x0 + dx, _y0
                if pos == (10, 16):
                    return _x0, _y0 + dy
                return _x0, _y0

            with patch.object(canvas, "_get_clicked_axes", return_value=plot), patch.object(
                canvas, "_canvas_to_data_pos", side_effect=_map
            ):
                got_pt = canvas.point_at((10, 10))
                got_struct = canvas.structure_at((10, 10))
            expected = brute_force(x0, y0)
            assert got_pt == expected
            assert got_struct == expected

        # Verify SpatialBinIndex was built and cached on lookup, and structure_at doesn't re-enter _interaction_lookup_for_axes twice
        lookup = canvas._overlay_position_lookup(dataset)
        assert isinstance(lookup["spatial_index"], vispy_canvas.SpatialBinIndex)

        with patch.object(canvas, "_get_clicked_axes", return_value=plot), patch.object(
            canvas,
            "_canvas_to_data_pos",
            side_effect=lambda _ax, pos: (
                float(x[0]) + (dx if pos[0] > 10 else 0.0),
                float(y[0]) + (dy if pos[1] > 10 else 0.0),
            ),
        ), patch.object(
            canvas, "_interaction_lookup_for_axes", wraps=canvas._interaction_lookup_for_axes
        ) as lookup_spy:
            assert canvas.structure_at((10, 10)) is not None
            assert lookup_spy.call_count == 1
    finally:
        canvas.close()


def test_overlay_position_lookup_skips_np_unique_on_monotonic_datasets():
    canvas = vispy_canvas.VispyCanvas()
    try:
        # Strictly increasing (energy-like)
        strict_ds = SimpleNamespace(
            title="energy",
            x=np.arange(1000, dtype=np.float32),
            y=np.arange(1000, dtype=np.float32) * 2,
            structure_index=np.arange(1000, dtype=np.int64),
        )
        # Non-decreasing with variable runs (force-like)
        row_groups = np.repeat(np.arange(200, dtype=np.int64), np.tile([2, 5, 1, 4], 50))
        nondec_ds = SimpleNamespace(
            title="force",
            x=np.arange(row_groups.size * 3, dtype=np.float32),
            y=np.arange(row_groups.size * 3, dtype=np.float32) + 1.0,
            cols=3,
            group_array=SimpleNamespace(now_data=row_groups, all_data=row_groups),
        )

        with patch("NepTrainKit.ui.canvas.vispy.canvas.np.unique", side_effect=AssertionError("np.unique should not be called")):
            l_strict = canvas._overlay_position_lookup(strict_ds)
            l_nondec = canvas._overlay_position_lookup(nondec_ds)

        assert l_strict["order"] is None
        np.testing.assert_array_equal(l_strict["unique"], np.arange(1000))
        np.testing.assert_array_equal(l_strict["starts"], np.arange(1000))
        np.testing.assert_array_equal(l_strict["counts"], np.ones(1000, dtype=np.int64))

        assert l_nondec["order"] is None
        np.testing.assert_array_equal(l_nondec["unique"], np.arange(200))
        np.testing.assert_array_equal(l_nondec["counts"], np.tile([2, 5, 1, 4], 50))
        assert l_nondec["scale"] == 3
    finally:
        canvas.close()


def test_lasso_overlay_incremental_path_and_jitter_filtering():
    canvas = vispy_canvas.VispyCanvas()
    try:
        canvas.init_axes(1)
        canvas.current_axes = canvas.axes_list[0]
        canvas.draw_mode = True

        class _Tr:
            def map(self, pos):
                return float(pos[0]), float(pos[1]), 0.0, 1.0

        with patch.object(canvas.scene, "node_transform", return_value=_Tr()):
            canvas.on_mouse_press(SimpleNamespace(button=1, pos=(10.0, 10.0)))
            # Sub-1.5px jitter should be filtered out
            canvas.on_mouse_move(SimpleNamespace(button=1, pos=(10.5, 10.5)))
            canvas.on_mouse_move(SimpleNamespace(button=1, pos=(11.0, 10.8)))
            assert len(canvas._lasso_overlay._points) == 1
            # Real moves >= 1.5px are appended
            canvas.on_mouse_move(SimpleNamespace(button=1, pos=(20.0, 10.0)))
            canvas.on_mouse_move(SimpleNamespace(button=1, pos=(20.0, 20.0)))
            assert len(canvas._lasso_overlay._points) == 3
            assert canvas._lasso_overlay._path.elementCount() == 3

            canvas._lasso_overlay.clear_points()
            assert canvas._lasso_overlay._points == []
            assert canvas._lasso_overlay._path.elementCount() == 0
    finally:
        canvas.close()


def test_grid_accelerated_polygon_selection_matches_bruteforce(restore_plot_prefs):
    rng = np.random.default_rng(77)
    n_atoms = 10_000  # 30,000 force points (> 8192 grid-cull threshold)
    ref = rng.uniform(-5.0, 5.0, (n_atoms, 3)).astype(np.float32)
    pred = ref + rng.normal(0.0, 0.5, (n_atoms, 3)).astype(np.float32)
    # Inject extreme outliers so SpatialBinIndex exercises core + overflow bins
    ref[0] = -120.0
    pred[0] = -119.0
    group_list = np.full(1000, 10, dtype=np.int64)
    force_ds = NepPlotData(np.hstack([pred, ref]), group_list=group_list, title="force")

    # Non-convex L-shaped polygon with exact vertices (tests grid bulk-accept + boundary PIP)
    l_poly = np.array(
        [
            [-2.5, -2.5],
            [2.5, -2.5],
            [2.5, -0.5],
            [-0.5, -0.5],
            [-0.5, 2.5],
            [-2.5, 2.5],
        ],
        dtype=np.float64,
    )

    canvas = vispy_canvas.VispyCanvas()
    try:
        canvas.init_axes(1)
        canvas.set_nep_result_data(_make_result_data([force_ds]))
        canvas.plot_nep_result()
        canvas.select_index = MagicMock()

        canvas.select_point_from_polygon(l_poly, False)
        got_ids = canvas.select_index.call_args.args[0]

        # Exact brute-force reference
        x = force_ds.x
        y = force_ds.y
        sidx = force_ds.structure_index
        inside_ref = CanvasBase.is_point_in_polygon(np.column_stack([x, y]), l_poly)
        expected_ids = np.unique(sidx[inside_ref]).astype(np.int64).tolist()
        assert got_ids == expected_ids

    finally:
        canvas.close()


@pytest.mark.parametrize("extra_points", [0, 9000])
def test_lasso_uses_original_boundary_for_near_edge_points(extra_points):
    angles = np.linspace(0, 2 * np.pi, 300, endpoint=False)
    polygon = np.column_stack((np.cos(angles), np.sin(angles)))
    points = np.vstack((polygon * 0.996, [0, 0], polygon * 1.004,
                        np.random.default_rng(42).uniform(-1, 1, (extra_points, 2))))
    dataset = NepPlotData(points[:, ::-1], title="energy")
    expected = np.flatnonzero(CanvasBase.is_point_in_polygon(points, polygon)).tolist()
    canvas = vispy_canvas.VispyCanvas()
    try:
        canvas.init_axes(1)
        canvas.set_nep_result_data(_make_result_data([dataset]))
        canvas.select_index = MagicMock()
        canvas.select_point_from_polygon(polygon, False)
        canvas.select_index.assert_called_once_with(expected, False)
    finally:
        canvas.close()


def test_preserved_selection_stays_visible_after_replot():
    data = np.arange(12, dtype=float).reshape(-1, 2)
    result = _make_result_data([NepPlotData(data, title=t) for t in ("energy", "force")])
    canvas = vispy_canvas.VispyCanvas()
    try:
        canvas.set_main_only_mode(True)
        canvas.init_axes(2)
        canvas.set_nep_result_data(result)
        canvas.plot_nep_result()
        result.select_index = {2, 3}
        canvas.plot_nep_result(preserve_selection=True)
        selected = canvas.current_axes._overlays["selected"]
        assert selected.visible
        np.testing.assert_array_equal(selected.positions, data[[2, 3], ::-1])
        np.testing.assert_array_equal(canvas.get_spark_card_payloads()[0]["selected_pos"](), selected.positions)
    finally:
        canvas.close()


def test_switching_models_keeps_active_property_when_layout_changes():
    canvas = vispy_canvas.VispyCanvas()
    try:
        canvas.set_main_only_mode(True)
        canvas.init_axes(5)
        standard = ("energy", "force", "stress", "virial", "descriptor")
        spin = ("energy", "force", "virial", "mforce", "descriptor")
        for titles in (standard, spin, standard[:4], spin):
            datasets = [NepPlotData(np.arange(8.).reshape(4, 2), title=t) for t in titles]
            canvas.set_nep_result_data(_make_result_data(datasets))
            canvas.plot_nep_result()
            if titles == standard:
                canvas.activate_dataset_by_index(3)
            assert canvas.get_axes_dataset(canvas.current_axes).title == "virial"
            assert len(canvas.axes_list) == len(titles)
    finally:
        canvas.close()


def test_unlabelled_force_uses_original_indices_in_plot_and_highlights():
    rows = np.column_stack((np.arange(12.).reshape(4, 3), np.full((4, 3), np.nan)))
    dataset = NepPlotData(rows, title="force", group_list=[1, 1, 2])
    dataset.remove([1])
    np.testing.assert_array_equal(dataset.x, [0] * 3 + [2] * 6)
    assert dataset_axis_labels(dataset)[0] == "Original frame index"
    canvas = vispy_canvas.VispyCanvas()
    try:
        canvas.init_axes(1)
        canvas.set_nep_result_data(_make_result_data([dataset]))
        canvas.plot_nep_result()
        assert not canvas.current_axes.parity_mode
        assert canvas.get_dataset_metrics(dataset)["prediction_only"]
        px, py, _ = canvas._dataset_cache.arrays(dataset)
        np.testing.assert_array_equal(px, [0] * 3 + [1] * 3 + [2] * 6)
        np.testing.assert_array_equal(py, np.arange(12.))
        x, y = canvas._current_point_coords_for_dataset(dataset, 2)
        np.testing.assert_array_equal(x, [2] * 6)
        np.testing.assert_array_equal(y, np.arange(6., 12.))
        np.testing.assert_array_equal(
            canvas._overlay_positions_for_indices(dataset, {2}), np.column_stack((x, y))
        )
    finally:
        canvas.close()


def test_switching_results_releases_old_scatter_and_dataset_caches():
    canvas = vispy_canvas.VispyCanvas()
    try:
        canvas.set_main_only_mode(True)
        canvas.init_axes(2)
        old_layers = []
        for i in range(3):
            data = np.arange(12, dtype=float).reshape(-1, 2) + i
            result = _make_result_data([NepPlotData(data, title=t) for t in ("energy", "force")])
            canvas.set_nep_result_data(result)
            canvas.plot_nep_result()
            canvas.get_spark_card_payloads()
            assert len(canvas.current_axes._scatter_layers) == 1
            assert len(canvas._overlay_position_cache) == len(canvas._dataset_cache._arrays) == 2
            assert len(canvas._dataset_cache._ranges) == 2
            old_layers.append(weakref.ref(canvas.current_axes._scatter))
            canvas.set_nep_result_data(result)
            assert canvas.current_axes._scatter is old_layers[-1]()
        gc.collect()
        assert all(ref() is None for ref in old_layers[:-1])
    finally:
        canvas.close()


def test_large_cloud_subpixel_lod_preserves_outliers_and_full_picking():
    rng = np.random.default_rng(42)
    n_core = 2_050_000
    # Dense core concentrated in [-1, 1] + 5 distinct distant outliers
    core_x = rng.normal(0.0, 0.25, n_core).astype(np.float32)
    core_y = (core_x + rng.normal(0.0, 0.05, n_core)).astype(np.float32)
    out_x = np.array([-50.0, -40.0, 45.0, 60.0, 75.0], dtype=np.float32)
    out_y = np.array([-49.0, -41.0, 44.0, 61.0, 74.0], dtype=np.float32)
    x = np.concatenate([core_x, out_x])
    y = np.concatenate([core_y, out_y])
    n_total = x.size
    assert n_total > vispy_canvas.VISPY_MAIN_LOD_THRESHOLD

    # Place a hidden duplicate at exact same pixel as point 0
    x[1] = x[0]
    y[1] = y[0]
    all_data = np.column_stack([y, x])
    dataset = SimpleNamespace(
        title="force",
        display_title="force",
        parity_mode=True,
        show_rmse=False,
        all_data=all_data,
        x_cols=slice(1, None),
        y_cols=slice(None, 1),
        data=SimpleNamespace(version=0, num=n_total, all_data=all_data, mask_array=None),
        group_array=SimpleNamespace(version=0, num=n_total, all_data=np.arange(n_total, dtype=np.int32)),
    )

    cache = vispy_canvas.DatasetGpuCache()
    lod_indices = cache.main_display_indices(dataset, parity_mode=True, range_mode="smart")
    assert lod_indices is not None
    assert lod_indices.dtype == np.uint32
    assert lod_indices.size < n_total * 0.25

    # All 5 distant outliers must be preserved in the LOD IndexBuffer
    lod_set = set(lod_indices.tolist())
    for outlier_idx in range(n_core, n_total):
        assert outlier_idx in lod_set

    # Verify FastScatterVisual handles LOD IndexBuffer and empty IndexBuffer safely
    visual = FastScatterVisual()
    visual.set_data(np.column_stack([x[:10], y[:10]]))
    visual.set_indices(np.array([0, 2, 4], dtype=np.uint32))
    assert visual.index_count == 3
    visual.set_indices(np.empty(0, dtype=np.uint32))
    assert visual.index_count == 0
    assert visual._prepare_draw() is False

    # Verify full-dataset picking & polygon selection still reach omitted LOD duplicates on a live canvas
    omitted_idx = 0 if 0 not in lod_set else 1
    assert omitted_idx not in lod_set
    rng2 = np.random.default_rng(13)
    cx = rng2.normal(0.0, 0.2, 500).astype(np.float32)
    cy = (cx + rng2.normal(0.0, 0.02, 500)).astype(np.float32)
    # Co-locate structure 0 and structure 1 at exact same coordinates
    cx[0], cy[0] = 0.05, 0.05
    cx[1], cy[1] = 0.05, 0.05
    cx[-1], cy[-1] = 25.0, 25.0
    small_ds = NepPlotData(np.column_stack([cy, cx]), title="energy")

    canvas = vispy_canvas.VispyCanvas()
    try:
        with patch.object(vispy_canvas, "VISPY_MAIN_LOD_THRESHOLD", 100):
            canvas.init_axes(1)
            canvas.set_nep_result_data(_make_result_data([small_ds]))
            canvas.plot_nep_result()
            scatter = canvas.axes_list[0]._scatter
            assert scatter.index_count is not None
            assert scatter.index_count < 500
            # Even though only one of {0, 1} is drawn by LOD, polygon selection selects BOTH structures.
            canvas.select_index = MagicMock()
            tiny_box = np.array([[0.0499, 0.0499], [0.0501, 0.0499], [0.0501, 0.0501], [0.0499, 0.0501]])
            canvas.select_point_from_polygon(tiny_box, False)
            selected = set(canvas.select_index.call_args.args[0])
            assert {0, 1}.issubset(selected)
    finally:
        canvas.close()


def test_deleting_outlier_updates_smart_focus_summary(restore_plot_prefs):
    rng = np.random.default_rng(5)
    ref = np.concatenate([rng.normal(-6.0, 0.15, 100), [-2000.0]]).astype(np.float32)
    pred = np.concatenate([ref[:100] + 0.005, [-1999.0]]).astype(np.float32)
    energy = NepPlotData(np.column_stack([pred, ref]), title="energy")
    canvas = vispy_canvas.VispyCanvas()
    try:
        canvas.init_axes(1)
        canvas.set_nep_result_data(_make_result_data([energy]))
        canvas.plot_nep_result()
        assert canvas.get_active_outlier_summary()["smart_active"] is True
        assert canvas.get_active_outlier_summary()["outside_points"] == 1

        # Remove outlier structure 100 and replot
        energy.remove([100])
        canvas.plot_nep_result()
        summary = canvas.get_active_outlier_summary()
        assert summary["smart_active"] is False
        assert summary["outside_points"] == 0
    finally:
        canvas.close()


# ---------------------------------------------------------------------------
# 4. Wave 6: Top Y-Axis Tick Clearance, Breathing Space & Smart Metric Units
# ---------------------------------------------------------------------------


def test_readable_axis_ticker_drops_near_boundary_ticks_to_prevent_clipping():
    canvas = vispy_canvas.VispyCanvas()
    try:
        canvas.init_axes(1)
        plot = canvas.axes_list[0]
        y_ax = plot.yaxis.axis
        x_ax = plot.xaxis.axis

        # Vertical axis where Talbot produces "0.15" right on the top border (frac == 1.0).
        y_ax.pos = np.array([[50.0, 300.0], [50.0, 0.0]])
        y_ax.domain = (-0.15, 0.15)
        y_maj, y_min, y_lbl = y_ax.ticker._get_tick_frac_labels()
        y_edge = min(0.08, 8.0 / 300.0)
        assert len(y_lbl) >= 2
        assert "0.15" not in y_lbl
        assert np.all((y_maj >= y_edge) & (y_maj <= 1.0 - y_edge))
        assert y_min.size == len(y_maj) - 1

        # Horizontal axis drops near-left / near-right spine ticks (edge_pad_px = 12.0).
        x_ax.pos = np.array([[0.0, 0.0], [320.0, 0.0]])
        x_ax.domain = (-100.0, 100.0)
        x_maj, _x_min, x_lbl = x_ax.ticker._get_tick_frac_labels()
        x_edge = min(0.08, 12.0 / 320.0)
        assert len(x_lbl) >= 2
        assert np.all((x_maj >= x_edge) & (x_maj <= 1.0 - x_edge))

        # Guard must keep endpoint ticks if removing them would leave fewer than 2 interior ticks.
        with patch.object(
            vispy_canvas.Ticker,
            "_get_tick_frac_labels",
            return_value=(np.array([0.0, 0.5, 1.0]), np.empty(0), ["-1", "0", "1"]),
        ):
            kept_maj, _kept_min, kept_lbl = y_ax.ticker._get_tick_frac_labels()
        assert kept_lbl == ["-1", "0", "1"]
        np.testing.assert_allclose(kept_maj, [0.0, 0.5, 1.0])
    finally:
        canvas.close()


def test_viewbox_external_chrome_reserves_top_spacer_and_right_padding_in_solver(restore_plot_prefs):
    canvas = vispy_canvas.VispyCanvas()
    try:
        canvas.init_axes(2)
        canvas.set_external_chrome_enabled(True)
        main_plot = canvas.axes_list[0]
        thumb_plot = canvas.axes_list[1]

        main_plot.set_axis_labels("Reference energy (eV/atom)", "Predicted energy (eV/atom)")
        main_plot.size = (640, 420)
        main_plot.grid._update_child_widget_dim()

        assert canvas.grid.margin == 4
        assert canvas.grid.spacing == 8
        assert main_plot.title_label.visible is False
        assert main_plot.title_label._text_visual.text == ""
        assert main_plot.title_label.height_min == 8
        assert main_plot.title_label.height_max == 8
        assert main_plot.title_label.size[1] == pytest.approx(8.0, abs=0.5)
        assert main_plot.yaxis.pos[1] >= 8.0 - 1e-3
        assert main_plot.view.pos[1] >= 8.0 - 1e-3
        assert main_plot.right_padding.width_max == 6
        assert main_plot.right_padding.size[0] == pytest.approx(6.0, abs=0.5)
        assert main_plot.xaxis.axis.major_tick_length == 5
        assert main_plot.xaxis.axis.minor_tick_length == 3
        assert main_plot.yaxis.axis.major_tick_length == 5
        assert main_plot.yaxis.axis.minor_tick_length == 3
        assert main_plot.xaxis.axis.tick_label_margin == 6
        assert main_plot.xaxis.axis.axis_label_margin == 22
        assert main_plot.yaxis.axis.tick_label_margin == 5
        assert main_plot.yaxis.axis.axis_label_margin == 40
        assert main_plot.xaxis.height_max == 38
        assert main_plot.xaxis.size[1] == pytest.approx(38.0, abs=0.5)
        assert main_plot.yaxis.width_max == 64
        assert main_plot.yaxis.size[0] == pytest.approx(64.0, abs=0.5)

        main_plot.set_axis_labels("", "")
        assert main_plot.xaxis.height_max == 22
        assert main_plot.yaxis.width_max == 44

        thumb_plot.size = (220, 140)
        thumb_plot.grid._update_child_widget_dim()
        assert thumb_plot.title_label.visible is True
        assert thumb_plot.title_label.height_min == 24
        assert thumb_plot.title_label.height_max == 24
        assert thumb_plot.title_label.size[1] == pytest.approx(24.0, abs=0.5)
        assert thumb_plot.view.pos[1] >= 24.0 - 1e-3
        assert thumb_plot.right_padding.width_max == 0
    finally:
        canvas.close()


def test_format_smart_metric_value_and_canvas_metrics_auto_scale(restore_plot_prefs):
    # Direct helper checks across magnitudes and dataset types.
    assert vispy_canvas.format_smart_metric_value(3401.32087, "energy") == ("3401.3 eV/atom", "eV/atom")
    assert vispy_canvas.format_smart_metric_value(8.67528, "stress") == ("8.68 GPa", "GPa")
    assert vispy_canvas.format_smart_metric_value(0.00142, "energy") == ("1.42 meV/atom", "meV/atom")
    assert vispy_canvas.format_smart_metric_value(0.23182, "force") == ("231.82 meV/Å", "meV/Å")
    assert vispy_canvas.format_smart_metric_value(1.25, "force") == ("1.25 eV/Å", "eV/Å")
    assert vispy_canvas.format_smart_metric_value(2.5, "virial") == ("2.50 eV/atom", "eV/atom")
    assert vispy_canvas.format_smart_metric_value(1.5, "mforce") == ("1.50 eV/μB", "eV/μB")
    assert vispy_canvas.format_smart_metric_value(0.05, "spin") == ("50.00 meV/μB", "meV/μB")
    assert vispy_canvas.format_smart_metric_value(1.2, "dipole") == ("1.20 (a.u./atom)", "(a.u./atom)")
    assert vispy_canvas.format_smart_metric_value(0.12, "Polar Diag") == ("120.00 (m.a.u./atom)", "(m.a.u./atom)")
    assert vispy_canvas.format_smart_metric_value(2.0, "bec") == ("2.00 e", "e")
    assert vispy_canvas.format_smart_metric_value(float("nan"), "energy") == ("—", "meV/atom")

    # End-to-end check on VispyCanvas: large residuals auto-promote on BOTH header metrics and thumbnails,
    # while small residuals remain in meV/atom and meV/Å.
    ref = np.linspace(0.0, 10.0, 20, dtype=np.float64)
    big_energy = NepPlotData(np.column_stack([ref + 3401.32087, ref]), title="energy")
    big_stress = NepPlotData(np.column_stack([ref + 8.67528, ref]), title="stress")
    small_energy = NepPlotData(np.column_stack([ref + 0.00142, ref]), title="energy")
    small_force = NepPlotData(np.column_stack([ref + 0.23182, ref]), title="force")

    canvas = vispy_canvas.VispyCanvas()
    try:
        canvas.init_axes(4)
        canvas.set_nep_result_data(_make_result_data([big_energy, big_stress, small_energy, small_force]))
        canvas.plot_nep_result()

        # Header HUD metrics (allow_dataset_formatter=True) auto-scale large RMSE & MAE.
        m_big_e = canvas.get_dataset_metrics(big_energy)
        assert m_big_e["rmse_text"] == "3401.3 eV/atom"
        assert m_big_e["mae_text"] == "3401.3 eV/atom"
        assert m_big_e["unit"] == "eV/atom"

        m_big_s = canvas.get_dataset_metrics(big_stress)
        assert m_big_s["rmse_text"] == "8.68 GPa"
        assert m_big_s["mae_text"] == "8.68 GPa"
        assert m_big_s["unit"] == "GPa"

        m_small_e = canvas.get_dataset_metrics(small_energy)
        assert m_small_e["rmse_text"] == "1.42 meV/atom"
        assert m_small_e["mae_text"] == "1.42 meV/atom"
        assert m_small_e["unit"] == "meV/atom"

        m_small_f = canvas.get_dataset_metrics(small_force)
        assert m_small_f["rmse_text"] == "231.82 meV/Å"
        assert m_small_f["mae_text"] == "231.82 meV/Å"
        assert m_small_f["unit"] == "meV/Å"

        # Thumbnail titles (allow_dataset_formatter=False) also auto-scale cleanly.
        assert canvas.axes_list[1].title_label._text_visual.text == "Stress  ·  8.68 GPa"
        assert canvas.axes_list[2].title_label._text_visual.text == "Energy  ·  1.42 meV/atom"
        assert canvas.axes_list[3].title_label._text_visual.text == "Force  ·  231.82 meV/Å"

        # Swap big_energy to a thumbnail slot and confirm its thumbnail header uses eV/atom.
        canvas.activate_dataset_by_index(1)
        assert canvas.axes_list[1].title_label._text_visual.text == "Energy  ·  3401.3 eV/atom"
    finally:
        canvas.close()


# ---------------------------------------------------------------------------
# 5. Wave 7: Dataset Picking Helper, main_only_mode, Overlays & Spark Payloads
# ---------------------------------------------------------------------------


def test_pick_structure_in_dataset_uses_spatial_bin_index_and_emits_signal(restore_plot_prefs):
    rng = np.random.default_rng(2027)
    n_core = 5000
    ref_e = np.concatenate([rng.normal(-7.0, 0.5, n_core), [-500.0, np.nan]]).astype(np.float32)
    pred_e = np.concatenate([ref_e[:n_core] + rng.normal(0.0, 0.05, n_core), [-499.0, 0.0]]).astype(
        np.float32
    )
    energy = NepPlotData(np.column_stack([pred_e, ref_e]), title="energy")
    # Remove structure 10 to ensure deleted points cannot be picked.
    energy.remove([10])

    # Multi-atom force dataset (2 atoms * 3 components = 6 points per structure)
    force_ref = np.array(
        [
            [0.0, 1.0, 2.0],
            [3.0, 4.0, 5.0],
            [10.0, 11.0, 12.0],
            [13.0, 14.0, 15.0],
        ],
        dtype=np.float32,
    )
    force_pred = force_ref + 0.1
    force = NepPlotData(np.hstack([force_pred, force_ref]), group_list=[2, 2], title="force")

    canvas = vispy_canvas.VispyCanvas()
    try:
        emitted = []
        canvas.structureIndexChanged.connect(emitted.append)
        canvas.init_axes(2)
        canvas.set_nep_result_data(_make_result_data([energy, force]))
        canvas.plot_nep_result()

        # Pick the distant outlier (structure n_core) in dataset 0
        got = canvas.pick_structure_in_dataset(0, -500.05, -498.95, 0.2, 0.2)
        assert got == n_core
        assert emitted == [n_core]
        lookup = canvas._overlay_position_lookup(energy)
        assert isinstance(lookup["spatial_index"], vispy_canvas.SpatialBinIndex)

        # Pick nearest core point inside ellipse
        target_sidx = 42
        tx, ty = float(ref_e[target_sidx]), float(pred_e[target_sidx])
        got_core = canvas.pick_structure_in_dataset(0, tx, ty, 0.0005, 0.0005)
        assert got_core == target_sidx
        assert emitted[-1] == target_sidx

        # Removed structure 10 cannot be picked at its old coordinates
        del_x, del_y = float(ref_e[10]), float(pred_e[10])
        got_deleted = canvas.pick_structure_in_dataset(0, del_x, del_y, 1e-6, 1e-6)
        assert got_deleted != 10

        # Miss outside ellipse emits nothing and returns None
        count_before = len(emitted)
        assert canvas.pick_structure_in_dataset(0, 999.0, 999.0, 0.1, 0.1) is None
        assert canvas.pick_structure_in_dataset(-1, tx, ty, 1.0, 1.0) is None
        assert canvas.pick_structure_in_dataset(99, tx, ty, 1.0, 1.0) is None
        assert canvas.pick_structure_in_dataset(0, float("nan"), 0.0, 1.0, 1.0) is None
        assert len(emitted) == count_before

        # Multi-atom force dataset maps component point back to structure index 1
        got_force = canvas.pick_structure_in_dataset(1, 14.0, 14.1, 0.25, 0.25)
        assert got_force == 1
        assert emitted[-1] == 1
    finally:
        canvas.close()


def test_main_only_mode_detaches_thumbnails_skips_uploads_and_restores_cleanly(restore_plot_prefs):
    energy = NepPlotData(np.column_stack([np.linspace(0, 1, 16), np.linspace(0, 1, 16) + 0.01]), title="energy")
    force = NepPlotData(np.column_stack([np.linspace(-2, 2, 16), np.linspace(-2, 2, 16) - 0.02]), title="force")
    desc = NepPlotData(
        np.column_stack([np.linspace(-1, 1, 16), np.linspace(1, -1, 16)]),
        title="descriptor",
        parity_mode=False,
    )

    canvas = vispy_canvas.VispyCanvas()
    try:
        assert canvas.main_only_mode is False
        canvas.init_axes(3)
        canvas.set_nep_result_data(_make_result_data([energy, force, desc]))
        canvas.set_main_only_mode(True)

        assert canvas.main_only_mode is True
        assert canvas.grid.margin == 4
        assert canvas.grid.spacing == 0
        assert canvas.axes_list[0]._layout_attached is True
        assert canvas.axes_list[0]._layout_position == (0, 0, 1, 1)
        assert canvas.axes_list[0]._full_detail is True
        for thumb in canvas.axes_list[1:]:
            assert thumb._layout_attached is False
            assert thumb._layout_position is None
            assert thumb.visible is False
        canvas.grid._recreate_solver()

        canvas.plot_nep_result()
        assert canvas.axes_list[0]._scatter is not None
        assert canvas.axes_list[1]._preview_image is None
        assert canvas.axes_list[2]._preview_image is None
        assert canvas.axes_list[1].current_point is None

        # Overlay updates & dataset activation must not upload visuals to detached thumbnails
        with patch.object(
            canvas.axes_list[1], "set_overlay_positions", side_effect=AssertionError("detached thumb upload")
        ), patch.object(
            canvas.axes_list[1], "set_overlay_image", side_effect=AssertionError("detached thumb image upload")
        ), patch.object(
            canvas.axes_list[1], "set_preview_image", side_effect=AssertionError("detached thumb preview upload")
        ), patch.object(
            canvas.axes_list[1], "set_current_point", side_effect=AssertionError("detached thumb current point")
        ):
            canvas.nep_result_data.select_index.update({1, 2})
            canvas.update_scatter_color([1, 2], Brushes.Selected)
            canvas.set_search_highlight([3])
            canvas.set_reject_highlight([4], True)
            canvas.plot_current_point(5)
            assert canvas.activate_dataset_by_index(1) is True

        assert canvas.get_active_dataset_index() == 1
        assert canvas.get_axes_dataset(canvas.axes_list[0]) is force
        assert canvas.axes_list[1]._preview_image is None
        assert canvas.axes_list[0]._layout_position == (0, 0, 1, 1)

        # Switching back to multi-axes mode reattaches thumbnails and renders previews/overlays
        canvas.set_main_only_mode(False)
        assert canvas.main_only_mode is False
        assert canvas.grid.spacing == 8
        assert canvas.axes_list[1]._layout_attached is True
        assert canvas.axes_list[2]._layout_attached is True
        assert canvas.axes_list[1]._preview_image is not None
        assert canvas.axes_list[2]._preview_image is not None
        assert canvas.axes_list[1].current_point is not None
        canvas.grid._recreate_solver()

        # Setting main_only_mode before init_axes also attaches only axes_list[0]
        canvas.set_main_only_mode(True)
        canvas.init_axes(3)
        assert canvas.grid.margin == 4
        assert canvas.grid.spacing == 0
        assert canvas.axes_list[0]._layout_position == (0, 0, 1, 1)
        assert canvas.axes_list[1]._layout_attached is False
        assert canvas.axes_list[2]._layout_attached is False
        canvas.grid._recreate_solver()
    finally:
        canvas.close()


def test_overlays_changed_signal_and_spark_card_payloads_contract(restore_plot_prefs):
    from NepTrainKit.ui.canvas.canvas_factory import ResultCanvasPlaceholder

    energy = NepPlotData(np.column_stack([np.linspace(-5, -4, 12), np.linspace(-5, -4, 12) + 0.01]), title="energy")
    force_rows = np.hstack(
        [
            np.arange(24, dtype=np.float32).reshape(8, 3) + 0.05,
            np.arange(24, dtype=np.float32).reshape(8, 3),
        ]
    )
    force = NepPlotData(force_rows, group_list=[2, 2, 2, 2], title="force")
    desc = NepPlotData(
        np.column_stack([np.linspace(-1, 1, 12), np.linspace(1, -1, 12)]),
        title="descriptor",
        parity_mode=False,
    )

    canvas = vispy_canvas.VispyCanvas()
    try:
        overlay_events = []
        canvas.overlaysChanged.connect(lambda: overlay_events.append(1))
        canvas.init_axes(3)
        canvas.set_nep_result_data(_make_result_data([energy, force, desc]))
        canvas.set_main_only_mode(True)

        def _assert_emits(fn):
            before = len(overlay_events)
            fn()
            assert len(overlay_events) > before

        _assert_emits(canvas.plot_nep_result)
        _assert_emits(lambda: canvas.plot_current_point(1))
        canvas.nep_result_data.select_index = {0, 2}
        _assert_emits(lambda: canvas.update_scatter_color([0, 2], Brushes.Selected))
        _assert_emits(canvas.rebuild_selection_display)
        _assert_emits(lambda: canvas.set_search_highlight([3]))
        _assert_emits(canvas.clear_search_highlight)
        _assert_emits(lambda: canvas.set_search_highlight([3]))
        canvas.nep_result_data.reject_index = {1}
        _assert_emits(lambda: canvas.set_reject_highlight([1], True))
        _assert_emits(lambda: canvas.set_range_mode("full", persist=False))
        _assert_emits(lambda: canvas.activate_dataset_by_index(1))

        # Check spark card payloads return the N - 1 inactive datasets in live _plot_dataset_indices[1:] order
        with patch.object(
            canvas,
            "_overlay_positions_for_indices",
            wraps=canvas._overlay_positions_for_indices,
        ) as overlay_spy:
            payloads = canvas.get_spark_card_payloads()
            # Lazy callables must NOT compute overlay positions during snapshot construction
            assert overlay_spy.call_count == 0

            assert canvas._plot_dataset_indices == [1, 0, 2]
            assert [p["dataset_index"] for p in payloads] == [0, 2]
            assert [p["slot_index"] for p in payloads] == [1, 2]
            assert [p["dataset"] for p in payloads] == [energy, desc]
            assert [p["active"] for p in payloads] == [False, False]

            expected_keys = {
                "dataset_index",
                "slot_index",
                "dataset",
                "active",
                "metrics",
                "x",
                "y",
                "active_indices",
                "x_range",
                "y_range",
                "parity_mode",
                "version_key",
                "selected_pos",
                "search_pos",
                "loaded_pos",
                "reject_pos",
                "current_pos",
                "overlay_signature",
            }
            for payload, ds in zip(payloads, (energy, desc)):
                assert set(payload.keys()) == expected_keys
                cached_x, cached_y, _ = canvas._dataset_cache.arrays(ds)
                assert payload["x"] is cached_x
                assert payload["y"] is cached_y
                assert payload["overlay_signature"] == ({0, 2}, {3}, set(), {1}, 1)

            # Energy current_pos has 1 point; switch Energy back to main so Force (6 points) is an inactive card
            e_cx, e_cy = payloads[0]["current_pos"]
            assert e_cx.shape == (1,) and e_cy.shape == (1,)

            # Invoking lazy callables returns accurate overlay coordinates
            sel_e = payloads[0]["selected_pos"]()
            assert sel_e.shape == (2, 2)
            assert overlay_spy.call_count == 1
            search_e = payloads[0]["search_pos"]()
            assert search_e.shape == (1, 2)
            reject_e = payloads[0]["reject_pos"]()
            assert reject_e.shape == (1, 2)
            loaded_e = payloads[0]["loaded_pos"]()
            assert loaded_e.shape == (0, 2)

        # Swap Energy (0) back into slot 0 -> Force (1) rotates into slot 1 with 6 current_pos coordinates
        assert canvas.activate_dataset_by_index(0) is True
        force_payload = canvas.get_spark_card_payloads()[0]
        assert force_payload["dataset_index"] == 1
        assert force_payload["slot_index"] == 1
        f_cx, f_cy = force_payload["current_pos"]
        assert f_cx.shape == (6,) and f_cy.shape == (6,)

        # apply_overlay_groups emits overlaysChanged and populates loaded_pos & selected_pos
        _assert_emits(lambda: canvas.apply_overlay_groups([1], [2]))
        grp_payloads = canvas.get_spark_card_payloads()
        assert grp_payloads[0]["dataset_index"] == 1
        assert grp_payloads[0]["loaded_pos"]().shape == (6, 2)
        assert grp_payloads[0]["selected_pos"]().shape == (6, 2)
        assert grp_payloads[0]["overlay_signature"] == ({2}, set(), {1}, {1}, 1)

        # Range mode change invalidates version_key
        v_full = grp_payloads[0]["version_key"]
        canvas.set_range_mode("smart", persist=False)
        v_smart = canvas.get_spark_card_payloads()[0]["version_key"]
        assert v_smart != v_full
    finally:
        canvas.close()

    # ResultCanvasPlaceholder stub parity
    placeholder = ResultCanvasPlaceholder()
    try:
        ph_events = []
        placeholder.overlaysChanged.connect(lambda: ph_events.append(1))
        assert placeholder.main_only_mode is False
        placeholder.set_main_only_mode(True)
        assert placeholder.main_only_mode is True
        assert placeholder.get_spark_card_payloads() == []
        assert placeholder.pick_structure_in_dataset(0, 0.0, 0.0, 1.0, 1.0) is None
        placeholder.plot_nep_result()
        assert len(ph_events) >= 1
    finally:
        placeholder.close()


def test_preview_circular_disc_footprint_and_scaled_thumbnail_multiatom_current_point(restore_plot_prefs):
    fp = vispy_canvas._PREVIEW_DISC_FOOTPRINT
    assert fp.shape == (5, 5)
    assert fp.dtype == np.bool_
    # Corners are excluded (circular disc, not rectangle) while center and cardinal radius-2 are True
    assert not fp[0, 0] and not fp[0, 4] and not fp[4, 0] and not fp[4, 4]
    assert fp[2, 2] and fp[0, 2] and fp[4, 2] and fp[2, 0] and fp[2, 4]
    np.testing.assert_array_equal(fp, fp.T)
    assert vispy_canvas.VISPY_PREVIEW_WIDTH == 256
    assert vispy_canvas.VISPY_PREVIEW_HEIGHT == 192

    # Single-pixel impulse dilates to the exact circular footprint
    impulse = np.zeros((11, 11), dtype=np.int32)
    impulse[5, 5] = 1
    dilated = vispy_canvas.DatasetGpuCache.preview_alpha(impulse, 1.0)
    np.testing.assert_array_equal(dilated[3:8, 3:8] > 0, fp)

    # Multi-atom current_point marker scales down on thumbnails vs full-detail main plots
    marker_size = Config.getint("widget", "vispy_marker_size", 6) or 6
    main_plot = vispy_canvas.ViewBoxWidget("force", full_detail=True)
    thumb_plot = vispy_canvas.ViewBoxWidget("force", full_detail=False)
    xs = np.array([0.0, 1.0, 2.0], dtype=np.float32)
    ys = np.array([0.1, 1.1, 2.1], dtype=np.float32)
    main_plot.set_current_point(xs, ys)
    thumb_plot.set_current_point(xs, ys)

    main_size = float(main_plot.current_point._data["a_size"][0])
    thumb_size = float(thumb_plot.current_point._data["a_size"][0])
    assert main_size == pytest.approx(float(marker_size + 1), abs=1e-4)
    assert thumb_size == pytest.approx(max(2.5, marker_size * 0.45), abs=1e-4)
    assert thumb_size < main_size


# ---------------------------------------------------------------------------
# 6. Wave 8: Y-Axis Chinese Label Clearance & N - 1 Rotating Spark Payloads
# ---------------------------------------------------------------------------


def test_yaxis_cjk_label_clearance_and_crisp_ticks(restore_plot_prefs):
    canvas = vispy_canvas.VispyCanvas(size=(640, 420))
    try:
        canvas.init_axes(1)
        canvas.set_external_chrome_enabled(True)
        plot = canvas.axes_list[0]
        plot.set_axis_labels("参考应力 (GPa)", "预测应力 (GPa)")
        plot.size = (640, 420)
        plot.grid._update_child_widget_dim()
        plot.yaxis._update_axis()
        plot.xaxis._update_axis()

        assert plot.yaxis.axis.major_tick_length == 5
        assert plot.yaxis.axis.minor_tick_length == 3
        assert plot.xaxis.axis.major_tick_length == 5
        assert plot.xaxis.axis.minor_tick_length == 3
        assert plot.yaxis.axis.tick_label_margin == 5
        assert plot.yaxis.axis.axis_label_margin == 40
        assert plot.yaxis.width_max == 64
        assert plot.xaxis.axis.tick_label_margin == 6
        assert plot.xaxis.axis.axis_label_margin == 22
        assert plot.xaxis.height_max == 38
        assert plot.yaxis.axis._axis_label_vis.face == vispy_canvas._CJK_FONT_FACE

        _y_ticks, _y_labels, y_tick_label_pos, _y_anchors, y_axis_label_pos = (
            plot.yaxis.axis.ticker.get_update()
        )
        # 64 - (5 + 40) = 19 px inside AxisWidget left edge (x = 0), well above 18 px
        assert float(y_axis_label_pos[0]) >= 18.0
        assert float(y_axis_label_pos[0]) == pytest.approx(19.0, abs=0.5)
        # Tick labels anchor right at 64 - (5 + 5) = 54 px, clear of rotated CJK label
        assert float(y_tick_label_pos[0][0]) == pytest.approx(54.0, abs=0.5)

        _x_ticks, _x_labels, _x_tick_label_pos, _x_anchors, x_axis_label_pos = (
            plot.xaxis.axis.ticker.get_update()
        )
        # 5 + 22 = 27 px below bottom spine inside 38 px height (11 px bottom clearance)
        assert float(x_axis_label_pos[1]) == pytest.approx(27.0, abs=0.5)
        assert float(plot.xaxis.size[1]) - float(x_axis_label_pos[1]) >= 10.0
    finally:
        canvas.close()


def test_spark_card_payloads_rotate_n_minus_1_inactive_subplots_in_place(restore_plot_prefs):
    datasets = [
        NepPlotData(np.column_stack([np.linspace(0, 1, 10), np.linspace(0, 1, 10)]), title="energy"),
        NepPlotData(np.column_stack([np.linspace(-2, 2, 10), np.linspace(-2, 2, 10)]), title="force"),
        NepPlotData(np.column_stack([np.linspace(-3, 3, 10), np.linspace(-3, 3, 10)]), title="virial"),
        NepPlotData(np.column_stack([np.linspace(-4, 4, 10), np.linspace(-4, 4, 10)]), title="stress"),
        NepPlotData(
            np.column_stack([np.linspace(-1, 1, 10), np.linspace(1, -1, 10)]),
            title="descriptor",
            parity_mode=False,
        ),
    ]

    canvas = vispy_canvas.VispyCanvas()
    try:
        # Single dataset produces no inactive spark cards.
        canvas.init_axes(1)
        canvas.set_nep_result_data(_make_result_data([datasets[0]]))
        canvas.plot_nep_result()
        assert canvas.get_spark_card_payloads() == []

        # Five datasets in main_only_mode: 1 active main + 4 inactive cards in _plot_dataset_indices[1:] order.
        canvas.set_main_only_mode(True)
        canvas.init_axes(5)
        canvas.set_nep_result_data(_make_result_data(datasets))
        canvas.plot_nep_result()

        assert canvas._plot_dataset_indices == [0, 1, 2, 3, 4]
        p0 = canvas.get_spark_card_payloads()
        assert len(p0) == 4
        assert [p["dataset_index"] for p in p0] == [1, 2, 3, 4]
        assert [p["slot_index"] for p in p0] == [1, 2, 3, 4]
        assert all(p["active"] is False for p in p0)

        # Activate Force (dataset 1 at slot 1): Energy (0) swaps into slot 1.
        assert canvas.activate_dataset_by_index(1) is True
        assert canvas.get_active_dataset_index() == 1
        assert canvas._plot_dataset_indices == [1, 0, 2, 3, 4]
        p1 = canvas.get_spark_card_payloads()
        assert [p["dataset_index"] for p in p1] == [0, 2, 3, 4]
        assert [p["slot_index"] for p in p1] == [1, 2, 3, 4]
        assert all(p["active"] is False for p in p1)

        # Activate Stress (dataset 3 at slot 3): Force (1) swaps into slot 3.
        assert canvas.activate_dataset_by_index(3) is True
        assert canvas.get_active_dataset_index() == 3
        assert canvas._plot_dataset_indices == [3, 0, 2, 1, 4]
        p2 = canvas.get_spark_card_payloads()
        assert [p["dataset_index"] for p in p2] == [0, 2, 1, 4]
        assert [p["slot_index"] for p in p2] == [1, 2, 3, 4]

        # Activate Descriptor (dataset 4 at slot 4): Stress (3) swaps into slot 4.
        assert canvas.activate_dataset_by_index(4) is True
        assert canvas.get_active_dataset_index() == 4
        assert canvas._plot_dataset_indices == [4, 0, 2, 1, 3]
        p3 = canvas.get_spark_card_payloads()
        assert [p["dataset_index"] for p in p3] == [0, 2, 1, 3]
        assert [p["slot_index"] for p in p3] == [1, 2, 3, 4]

        # Full permutation and exact in-place slot swap also hold when len(axes_list) < len(datasets).
        canvas.init_axes(1)
        canvas.set_nep_result_data(_make_result_data(datasets))
        canvas.plot_nep_result()
        assert canvas._plot_dataset_indices == [0, 1, 2, 3, 4]
        assert [p["dataset_index"] for p in canvas.get_spark_card_payloads()] == [1, 2, 3, 4]
        assert canvas.activate_dataset_by_index(2) is True
        assert canvas.get_active_dataset_index() == 2
        assert canvas._plot_dataset_indices == [2, 1, 0, 3, 4]
        p_short_axes = canvas.get_spark_card_payloads()
        assert [p["dataset_index"] for p in p_short_axes] == [1, 0, 3, 4]
        assert [p["slot_index"] for p in p_short_axes] == [1, 2, 3, 4]
    finally:
        canvas.close()
