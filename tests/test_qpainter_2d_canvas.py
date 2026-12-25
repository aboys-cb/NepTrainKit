"""Unit and architecture tests for the unified pure-Qt QPainter 2D canvas backend."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QBrush, QColor, QImage, QMouseEvent, QPen, QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from NepTrainKit import i18n
from NepTrainKit.config import Config
from NepTrainKit.core.types import CanvasMode
from NepTrainKit.ui.canvas.curve_factory import create_curve_plot
from NepTrainKit.ui.canvas.distribution_factory import create_distribution_plot_adapter
from NepTrainKit.ui.canvas.qpainter import (
    DraggableRegionBand,
    QPainterCurvePlot,
    QPainterDistributionPlot,
)
from NepTrainKit.ui.canvas.qpainter.distribution import _tr as dist_tr

ROOT = Path(__file__).resolve().parents[1]
SRC_CANVAS = ROOT / "src" / "NepTrainKit" / "ui" / "canvas"


@pytest.fixture(scope="module", autouse=True)
def qt_app():
    return QApplication.instance() or QApplication([])


def _non_background_pixel_count(widget, bg_hex: str = "#ffffff") -> int:
    image = QImage(widget.size(), QImage.Format.Format_ARGB32)
    bg = QColor(bg_hex)
    image.fill(bg)
    widget.render(image)
    bg_rgba = bg.rgba()
    count = 0
    # Sample every second pixel in both dimensions for fast, deterministic non-empty verification.
    for y in range(0, image.height(), 2):
        for x in range(0, image.width(), 2):
            if image.pixel(x, y) != bg_rgba:
                count += 1
    return count


def _collect_imports(file_path: Path) -> set[str]:
    tree = ast.parse(file_path.read_text(encoding="utf-8-sig"), filename=str(file_path))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod:
                names.add(mod)
            for alias in node.names:
                if alias.name != "*":
                    names.add(f"{mod}.{alias.name}" if mod else alias.name)
    return names


def test_legacy_2d_backend_files_removed_and_no_forbidden_imports():
    removed = [
        SRC_CANVAS / "pyqtgraph",
        SRC_CANVAS / "pyqtgraph" / "canvas.py",
        SRC_CANVAS / "pyqtgraph" / "curve.py",
        SRC_CANVAS / "pyqtgraph" / "distribution.py",
        SRC_CANVAS / "vispy" / "curve.py",
        SRC_CANVAS / "vispy" / "distribution.py",
    ]
    for path in removed:
        assert not path.exists(), f"Legacy backend path should be deleted: {path}"

    preserved = [
        SRC_CANVAS / "vispy" / "canvas.py",
        SRC_CANVAS / "vispy" / "structure.py",
        SRC_CANVAS / "vispy" / "fast_scatter.py",
    ]
    for path in preserved:
        assert path.is_file(), f"Required scatter/3D backend file must stay intact: {path}"

    pure_qt_files = [
        SRC_CANVAS / "qpainter" / "__init__.py",
        SRC_CANVAS / "qpainter" / "curve.py",
        SRC_CANVAS / "qpainter" / "distribution.py",
        SRC_CANVAS / "curve_factory.py",
        SRC_CANVAS / "distribution_factory.py",
        ROOT / "src" / "NepTrainKit" / "ui" / "widgets" / "eos_sampling.py",
    ]
    forbidden_prefixes = ("pyqtgraph", "vispy", "OpenGL", "PySide6.QtOpenGL")
    for path in pure_qt_files:
        imports = _collect_imports(path)
        for imp in imports:
            assert not any(imp == p or imp.startswith(p + ".") for p in forbidden_prefixes), (
                f"{path.name} must not import {imp}"
            )
            assert "QOpenGL" not in imp, f"{path.name} must not import OpenGL symbol {imp}"


def test_factories_always_return_qpainter_backends():
    previous = Config.get("widget", "canvas_type", "auto")
    try:
        for mode in ("auto", "vispy", "pyqtgraph"):
            Config.set("widget", "canvas_type", mode)
            curve = create_curve_plot(None)
            assert isinstance(curve, QPainterCurvePlot)
            curve.close()
            curve.deleteLater()
    finally:
        Config.set("widget", "canvas_type", previous)

    for mode in (CanvasMode.VISPY, "auto", "pyqtgraph", "unknown"):
        adapter, fallback = create_distribution_plot_adapter(mode, None)
        assert isinstance(adapter, QPainterDistributionPlot)
        assert fallback is False
        adapter.widget().close()
        adapter.widget().deleteLater()


def test_curve_plot_renders_lines_dashes_all_markers_and_exports(tmp_path):
    plot = QPainterCurvePlot()
    plot.resize(480, 320)
    plot.configure("Volume (Å³/atom)", "Energy (eV/atom)", True, QPen(QColor("#888888"), 1.0, Qt.PenStyle.DashLine))

    symbols = ("o", "s", "t", "t1", "d", "+", "x", "star", "h", "p")
    xs = np.linspace(1.0, 10.0, len(symbols))
    pen_dash = QPen(QColor("#2563eb"), 2.0, Qt.PenStyle.DashLine)
    pen_dash.setCosmetic(True)
    main = plot.plot(
        xs,
        np.sin(xs),
        pen=pen_dash,
        symbol="o",
        symbolSize=7,
        symbolBrush=QColor("#2563eb"),
        symbolPen=pen_dash,
        name="Model A",
    )
    for idx, sym in enumerate(symbols):
        color = QColor.fromHsv((idx * 35) % 360, 200, 180)
        aux = plot.plot(
            [xs[idx]],
            [0.2 * idx - 1.0],
            pen=None,
            symbol=sym,
            symbolSize=9,
            symbolBrush=color,
            symbolPen=color,
            auxiliary=True,
        )
        assert aux.property("auxiliary") is True

    plot.finish()
    assert plot.listDataItems() == [main]
    assert main.opts["pen"].style() == Qt.PenStyle.DashLine
    assert main.opts["pen"].isCosmetic()
    assert main.name() == "Model A"
    assert main.label == "Model A"

    drawn = _non_background_pixel_count(plot)
    assert drawn > 200

    out_png = tmp_path / "curve.png"
    assert plot.save(str(out_png), width=400, height=260)
    saved = QImage(str(out_png))
    assert not saved.isNull()
    assert saved.width() == 400 and saved.height() == 260
    plot.close()
    plot.deleteLater()


def test_curve_item_property_and_mutation_contract():
    plot = QPainterCurvePlot()
    plot.resize(400, 260)
    curve = plot.plot([0.0, 1.0, 2.0], [1.0, 3.0, 2.0], pen=QPen(QColor("#112233"), 2.0), symbol="s", name="S1")

    curve.setProperty("modelId", 42)
    curve.setProperty("groupId", "G1")
    assert curve.property("modelId") == 42
    assert curve.property("groupId") == "G1"

    curve.setData([10.0, 20.0], [5.0, 15.0])
    x, y = curve.getData()
    np.testing.assert_allclose(x, [10.0, 20.0])
    np.testing.assert_allclose(y, [5.0, 15.0])

    dot_pen = QPen(QColor("#cc3366"), 1.8, Qt.PenStyle.DotLine)
    curve.setPen(dot_pen)
    assert curve.opts["pen"].color() == QColor("#cc3366")
    assert curve.opts["pen"].style() == Qt.PenStyle.DotLine

    curve.setSymbol("d")
    curve.setSymbolBrush(QColor("#00aa88"))
    curve.setSymbolPen(QColor("#005544"))
    assert curve.opts["symbol"] == "d"
    assert curve.opts["symbolBrush"] == QColor("#00aa88")
    assert curve.opts["symbolPen"].color() == QColor("#005544")

    curve.setZValue(9.5)
    assert curve.zValue() == 9.5

    curve.setVisible(False)
    assert not curve.isVisible()
    curve.setVisible(True)
    assert curve.isVisible()

    curve.clear()
    assert len(curve.xData) == 0 and len(curve.yData) == 0
    plot.close()
    plot.deleteLater()


def test_curve_plot_viewbox_coordinates_zoom_pan_reset_and_categories():
    plot = QPainterCurvePlot()
    plot.resize(480, 300)
    plot.configure("State", "ΔE (meV)", False)
    plot.add_zero_line(QPen(QColor("#666666"), 1.0, Qt.PenStyle.DashLine))
    plot.plot([1.0, 2.0, 3.0], [2.0, 4.0, 6.0], pen=QPen(QColor("#2266aa"), 2.0))
    plot.set_category_ticks([(1.0, "Alpha"), (2.0, "Beta"), (3.0, "Gamma")])
    plot.finish()

    assert plot.x_ticks.categories == [(1.0, "Alpha"), (2.0, "Beta"), (3.0, "Gamma")]
    assert plot.getAxis("bottom").categories == [(1.0, "Alpha"), (2.0, "Beta"), (3.0, "Gamma")]

    # Zero line must be enclosed by fit().
    y_lo, y_hi = plot.getViewBox().viewRange()[1]
    assert y_lo <= 0.0 <= y_hi

    # comparison_y_range overrides fitted Y range.
    plot.comparison_y_range = (-10.0, 10.0)
    plot.fit()
    cy_lo, cy_hi = plot.viewRange()[1]
    assert cy_lo == pytest.approx(-11.6) and cy_hi == pytest.approx(11.6)
    del plot.comparison_y_range

    # Explicit setRange + sigRangeChanged + cursor_coordinates round-trip.
    range_events = []
    plot.getViewBox().sigRangeChanged.connect(lambda vb, rng: range_events.append(rng))
    plot.setRange(xRange=(0.0, 10.0), yRange=(-5.0, 5.0), padding=0.0)
    assert plot.viewRange() == [[0.0, 10.0], [-5.0, 5.0]]
    assert len(range_events) == 1

    pt_scene = plot.getViewBox().mapViewToScene(QPointF(5.0, 0.0))
    pt_px = plot.mapFromScene(pt_scene)
    coords = plot.cursor_coordinates(pt_px)
    assert coords is not None
    cx, cy, dx, dy = coords
    assert cx == pytest.approx(5.0, abs=dx * 1.5)
    assert cy == pytest.approx(0.0, abs=dy * 1.5)
    assert plot.cursor_coordinates(QPoint(1, 1)) is None

    # Wheel zoom respects wheel_zoom switch.
    plot.wheel_zoom = False
    before = plot.viewRange()
    wheel_ev = QWheelEvent(
        QPointF(pt_px),
        QPointF(plot.mapToGlobal(pt_px)),
        QPoint(),
        QPoint(0, -120),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    QApplication.sendEvent(plot.viewport(), wheel_ev)
    assert plot.viewRange() == before

    plot.wheel_zoom = True
    QApplication.sendEvent(plot.viewport(), wheel_ev)
    after = plot.viewRange()
    assert (after[0][1] - after[0][0]) > (before[0][1] - before[0][0])
    assert (after[1][1] - after[1][0]) > (before[1][1] - before[1][0])

    # Left-drag pans the view.
    panned_before = plot.viewRange()
    start = pt_px
    end = QPoint(pt_px.x() + 40, pt_px.y() - 20)
    QTest.mousePress(plot.viewport(), Qt.MouseButton.LeftButton, pos=start)
    QApplication.sendEvent(
        plot.viewport(),
        QMouseEvent(
            QEvent.Type.MouseMove,
            QPointF(end),
            QPointF(plot.mapToGlobal(end)),
            Qt.MouseButton.NoButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        ),
    )
    QTest.mouseRelease(plot.viewport(), Qt.MouseButton.LeftButton, pos=end)
    panned_after = plot.viewRange()
    assert panned_after[0][0] < panned_before[0][0]
    assert panned_after[1][0] < panned_before[1][0]

    # Double-click resets via fit().
    plot.setXRange(100.0, 200.0)
    QTest.mouseDClick(plot.viewport(), Qt.MouseButton.LeftButton, pos=pt_px)
    assert plot.viewRange()[0][0] < 10.0

    # Right-click also auto-fits.
    plot.setXRange(100.0, 200.0)
    QTest.mouseClick(plot.viewport(), Qt.MouseButton.RightButton, pos=pt_px)
    assert plot.viewRange()[0][0] < 10.0

    assert _non_background_pixel_count(plot) > 100
    plot.close()
    plot.deleteLater()


def test_draggable_region_band_bounds_signals_and_mouse_drag():
    plot = QPainterCurvePlot()
    plot.resize(500, 300)
    plot.plot([0.0, 10.0], [0.0, 10.0], pen=QPen(QColor("#2266aa"), 1.5))
    plot.setRange(xRange=(0.0, 10.0), yRange=(0.0, 10.0), padding=0.0)

    band = DraggableRegionBand(
        values=(2.0, 4.0),
        bounds=(0.5, 9.5),
        brush=QBrush(QColor(0, 160, 160, 40)),
        pen=QPen(QColor("#009faa"), 1.5),
    )
    plot.addItem(band)
    changed = []
    finished = []
    band.sigRegionChanged.connect(lambda b: changed.append(b.getRegion()))
    band.sigRegionChangeFinished.connect(lambda b: finished.append(b.getRegion()))

    # Bounds clamp programmatic updates.
    band.setRegion((-2.0, 12.0))
    assert band.getRegion() == (0.5, 9.5)
    assert changed[-1] == (0.5, 9.5)

    band.setRegion((3.0, 5.0))
    changed.clear()

    def px_at(x: float) -> QPoint:
        return plot.mapFromScene(plot.getViewBox().mapViewToScene(QPointF(x, 5.0)))

    # Drag band interior to translate while preserving width.
    a, b = px_at(4.0), px_at(6.0)
    QTest.mousePress(plot.viewport(), Qt.MouseButton.LeftButton, pos=a)
    QApplication.sendEvent(
        plot.viewport(),
        QMouseEvent(
            QEvent.Type.MouseMove,
            QPointF(b),
            QPointF(plot.mapToGlobal(b)),
            Qt.MouseButton.NoButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        ),
    )
    QTest.mouseRelease(plot.viewport(), Qt.MouseButton.LeftButton, pos=b)
    lo, hi = band.getRegion()
    assert lo == pytest.approx(5.0, abs=0.15)
    assert hi - lo == pytest.approx(2.0, abs=0.05)
    assert len(changed) >= 1 and len(finished) == 1

    # Drag right edge to resize only high bound.
    a_edge, b_edge = px_at(hi), px_at(hi + 1.5)
    QTest.mousePress(plot.viewport(), Qt.MouseButton.LeftButton, pos=a_edge)
    QApplication.sendEvent(
        plot.viewport(),
        QMouseEvent(
            QEvent.Type.MouseMove,
            QPointF(b_edge),
            QPointF(plot.mapToGlobal(b_edge)),
            Qt.MouseButton.NoButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        ),
    )
    QTest.mouseRelease(plot.viewport(), Qt.MouseButton.LeftButton, pos=b_edge)
    new_lo, new_hi = band.getRegion()
    assert new_lo == pytest.approx(lo, abs=0.05)
    assert new_hi == pytest.approx(hi + 1.5, abs=0.15)
    assert len(finished) == 2

    # Non-movable band ignores drag.
    band.setMovable(False)
    frozen = band.getRegion()
    QTest.mousePress(plot.viewport(), Qt.MouseButton.LeftButton, pos=px_at((new_lo + new_hi) * 0.5))
    QTest.mouseRelease(plot.viewport(), Qt.MouseButton.LeftButton, pos=px_at(1.0))
    assert band.getRegion() == frozen
    plot.close()
    plot.deleteLater()


def test_distribution_plot_histogram_curves_modes_selection_hover_and_export(tmp_path):
    plot = QPainterDistributionPlot()
    widget = plot.widget()
    widget.resize(560, 320)

    metric = {
        "metric_key": "force|x",
        "field_key": "force",
        "field_label": "Force",
        "component": "x",
        "unit": "eV/Å",
        "hist_left": 0.0,
        "hist_right": 4.0,
        "bins": 4,
        "series": [
            {
                "series_key": "ref",
                "name": "Reference",
                "hist": [4, 10, 6, 2],
                "curve_x": [0.0, 1.0, 2.0, 3.0, 4.0],
                "curve_y": [2.0, 9.5, 7.0, 3.0, 1.0],
                "total": 22,
                "mean": 1.6,
                "std": 0.85,
            },
            {
                "series_key": "pred",
                "name": "Prediction",
                "hist": [3, 8, 7, 4],
                "curve_x": [0.0, 1.0, 2.0, 3.0, 4.0],
                "curve_y": [1.8, 8.2, 6.8, 4.0, 1.5],
                "total": 22,
                "mean": 1.8,
                "std": 0.9,
            },
        ],
    }

    clicks = []
    ranges = []
    plot.set_bin_click_callback(lambda idx: clicks.append(idx))
    plot.set_range_select_callback(lambda lo, hi, bins: ranges.append((lo, hi, bins)))

    # Single-series histogram + smooth curve.
    plot.set_payload(metric, metric["series"][0])
    assert _non_background_pixel_count(widget) > 300

    # Click inside bin 1 (x ≈ 1.5).
    layout = widget._compute_layout()
    rect = layout["plot_rect"]
    pt_bin1 = widget._data_to_pixel(1.5, 5.0, rect).toPoint()
    QTest.mouseClick(widget, Qt.MouseButton.LeftButton, pos=pt_bin1)
    assert clicks == [1]
    assert plot.selected_bins == {1}

    # Hover updates tooltip state and paints cleanly.
    QApplication.sendEvent(
        widget,
        QMouseEvent(
            QEvent.Type.MouseMove,
            QPointF(pt_bin1),
            QPointF(widget.mapToGlobal(pt_bin1)),
            Qt.MouseButton.NoButton,
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
        ),
    )
    assert widget._hover_bin == 1
    assert _non_background_pixel_count(widget) > 300

    # Shift-drag selects a range of bins.
    # Use direct QMouseEvent delivery so QTest does not leave ShiftModifier
    # latched in Qt's global keyboard-modifier state for subsequent tests.
    p_start = widget._data_to_pixel(0.6, 5.0, rect).toPoint()
    p_end = widget._data_to_pixel(2.6, 5.0, rect).toPoint()
    QApplication.sendEvent(
        widget,
        QMouseEvent(
            QEvent.Type.MouseButtonPress,
            QPointF(p_start),
            QPointF(widget.mapToGlobal(p_start)),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.ShiftModifier,
        ),
    )
    QApplication.sendEvent(
        widget,
        QMouseEvent(
            QEvent.Type.MouseMove,
            QPointF(p_end),
            QPointF(widget.mapToGlobal(p_end)),
            Qt.MouseButton.NoButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.ShiftModifier,
        ),
    )
    QApplication.sendEvent(
        widget,
        QMouseEvent(
            QEvent.Type.MouseButtonRelease,
            QPointF(p_end),
            QPointF(widget.mapToGlobal(p_end)),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.ShiftModifier,
        ),
    )
    assert len(ranges) == 1
    assert ranges[0][2] == [0, 1, 2]
    assert plot.selected_bins == {0, 1, 2}

    # Multi-series modes: overlay, grouped, stacked.
    plot.set_payload(metric, {"series_key": plot.ALL_SERIES_KEY, "name": "All"})
    for mode in ("overlay", "grouped", "stacked"):
        plot.set_bar_mode(mode)
        assert plot.bar_mode == mode
        assert _non_background_pixel_count(widget) > 300

    # grab() & save() export.
    pixmap = plot.grab()
    assert not pixmap.isNull() and pixmap.width() == 560 and pixmap.height() == 320

    out_png = tmp_path / "distribution.png"
    assert plot.save(out_png, width=480, height=280)
    saved = QImage(str(out_png))
    assert not saved.isNull() and saved.width() == 480 and saved.height() == 280

    # Clear resets cleanly.
    plot.clear()
    assert plot.selected_bins == set()
    assert plot.selected_range is None

    widget.close()
    widget.deleteLater()


def test_qpainter_distribution_labels_use_chinese_catalog(qt_app):
    try:
        i18n.install_translator(qt_app, "zh_CN")
        assert dist_tr("Count") == "数量"
        assert dist_tr("value") == "数值"
        assert dist_tr("Groups: {count}").format(count=3) == "组数：3"
    finally:
        i18n.install_translator(qt_app, "en_US")


def test_curve_plot_save_respects_hidpi_dpr_without_resizing_live_widget(tmp_path, monkeypatch):
    plot = QPainterCurvePlot()
    plot.resize(480, 320)
    plot.configure("Volume", "Energy", True)
    plot.plot(
        np.linspace(0.0, 10.0, 50),
        np.sin(np.linspace(0.0, 10.0, 50)),
        pen=QPen(QColor("#2563eb"), 2.0),
        name="HiDPI Curve",
    )
    plot.finish()

    original_size = plot.size()
    resize_calls: list[object] = []
    monkeypatch.setattr(plot, "devicePixelRatioF", lambda: 2.0)
    monkeypatch.setattr(
        plot,
        "resize",
        lambda *args, **kwargs: resize_calls.append((args, kwargs)),
    )

    out_png = tmp_path / "curve_hidpi.png"
    assert plot.save(str(out_png), width=400, height=260)

    # Live widget must never be resized during offscreen export.
    assert resize_calls == []
    assert plot.size() == original_size

    saved = QImage(str(out_png))
    assert not saved.isNull()
    assert saved.width() == 800
    assert saved.height() == 520

    # Verify content is rendered into the HiDPI lower-right quadrant (not clipped to 1x corner).
    bg_rgba = QColor("#ffffff").rgba()
    bottom_right_non_bg = sum(
        1
        for y in range(260, 520, 4)
        for x in range(400, 800, 4)
        if saved.pixel(x, y) != bg_rgba
    )
    assert bottom_right_non_bg > 50
    plot.close()
    plot.deleteLater()
