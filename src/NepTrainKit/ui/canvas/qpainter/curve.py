#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Pure-Qt QPainter 2D curve/scatter plot with interactive pan, zoom and regions."""

from __future__ import annotations

from html import unescape
from math import ceil, cos, floor, isfinite, pi, sin
from typing import Any

import numpy as np
from PySide6.QtCore import QObject, QPoint, QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontMetrics,
    QImage,
    QPainter,
    QPainterPath,
    QPalette,
    QPen,
    QPolygonF,
)
from PySide6.QtWidgets import QWidget

from NepTrainKit import palette
from NepTrainKit.ui.canvas.curve_factory import category_ticks, tick_spacing

_UNSET = object()
_EDGE_HIT_PX = 6.0
_DEFAULT_WHEEL_FACTOR = -0.03


def _coerce_color(value: Any, fallback: str = palette.PLOT_AXIS) -> QColor:
    if isinstance(value, QColor):
        return QColor(value)
    if isinstance(value, QPen):
        return QColor(value.color())
    if isinstance(value, QBrush):
        return QColor(value.color())
    if isinstance(value, str):
        color = QColor(value)
        if color.isValid():
            return color
    if isinstance(value, (tuple, list)) and len(value) in (3, 4):
        nums = [float(v) for v in value]
        if all(0.0 <= v <= 1.0 for v in nums) and any(0.0 < v < 1.0 for v in nums):
            rgba = [int(round(v * 255)) for v in nums]
        else:
            rgba = [int(round(v)) for v in nums]
        if len(rgba) == 3:
            return QColor(rgba[0], rgba[1], rgba[2])
        return QColor(rgba[0], rgba[1], rgba[2], rgba[3])
    return QColor(fallback)


def _coerce_pen(pen: Any) -> QPen | None:
    if pen is None:
        return None
    if isinstance(pen, QPen):
        copied = QPen(pen)
        return copied
    result = QPen(_coerce_color(pen), 1.5)
    result.setCosmetic(True)
    return result


def _coerce_brush_opt(brush: Any) -> QColor | QBrush | None:
    if brush is None:
        return None
    if isinstance(brush, QBrush):
        return QBrush(brush)
    if isinstance(brush, QColor):
        return QColor(brush)
    return _coerce_color(brush)


def _to_qbrush(brush: Any) -> QBrush | None:
    if brush is None:
        return None
    if isinstance(brush, QBrush):
        return brush
    return QBrush(_coerce_color(brush))


def _to_1d_float_array(values: Any) -> np.ndarray:
    if values is None:
        return np.empty(0, dtype=np.float64)
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    return arr


def _format_tick(value: float, step: float) -> str:
    if abs(value) < max(step * 1e-9, 1e-15):
        value = 0.0
    return f"{value:.6g}"


def _numeric_ticks(lo: float, hi: float, pixels: float, gap: float) -> list[tuple[float, str]]:
    if not (isfinite(lo) and isfinite(hi)) or hi <= lo or pixels <= 0:
        return []
    span = hi - lo
    step = tick_spacing(span, pixels, gap)
    if not isfinite(step) or step <= 0:
        return []
    first = int(ceil(lo / step - 1e-12))
    last = int(floor(hi / step + 1e-12))
    if last - first > 32:
        step = span / 6.0
        first = int(ceil(lo / step - 1e-12))
        last = int(floor(hi / step + 1e-12))
    ticks: list[tuple[float, str]] = []
    for n in range(first, last + 1):
        val = n * step
        if lo - step * 1e-6 <= val <= hi + step * 1e-6:
            ticks.append((val, _format_tick(val, step)))
    if not ticks:
        mid = 0.5 * (lo + hi)
        ticks.append((mid, _format_tick(mid, span)))
    return ticks


def _clip_segment(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    left: float,
    top: float,
    right: float,
    bottom: float,
) -> tuple[float, float, float, float] | None:
    """Liang-Barsky segment clipping in screen space to prevent painter overflow."""
    dx = x1 - x0
    dy = y1 - y0
    t0, t1 = 0.0, 1.0
    for p, q in (
        (-dx, x0 - left),
        (dx, right - x0),
        (-dy, y0 - top),
        (dy, bottom - y0),
    ):
        if p == 0.0:
            if q < 0.0:
                return None
        else:
            r = q / p
            if p < 0.0:
                if r > t1:
                    return None
                if r > t0:
                    t0 = r
            else:
                if r < t0:
                    return None
                if r < t1:
                    t1 = r
    return (x0 + t0 * dx, y0 + t0 * dy, x0 + t1 * dx, y0 + t1 * dy)


def _draw_symbol(
    painter: QPainter,
    symbol: str,
    cx: float,
    cy: float,
    size: float,
    brush: QBrush | None,
    pen: QPen | None,
) -> None:
    r = max(1.0, float(size) * 0.5)
    if symbol in ("+", "x"):
        stroke = QPen(pen) if pen is not None else QPen(brush.color() if brush is not None else QColor(palette.PLOT_AXIS))
        stroke.setWidthF(max(1.8, stroke.widthF()))
        stroke.setCosmetic(True)
        painter.setPen(stroke)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        if symbol == "+":
            painter.drawLine(QPointF(cx - r, cy), QPointF(cx + r, cy))
            painter.drawLine(QPointF(cx, cy - r), QPointF(cx, cy + r))
        else:
            d = r * 0.75
            painter.drawLine(QPointF(cx - d, cy - d), QPointF(cx + d, cy + d))
            painter.drawLine(QPointF(cx - d, cy + d), QPointF(cx + d, cy - d))
        return

    painter.setBrush(brush if brush is not None else Qt.BrushStyle.NoBrush)
    if pen is not None:
        stroke = QPen(pen)
        stroke.setWidthF(max(1.0, min(stroke.widthF(), 1.6)))
        stroke.setCosmetic(True)
        painter.setPen(stroke)
    else:
        painter.setPen(Qt.PenStyle.NoPen)

    if symbol == "o":
        painter.drawEllipse(QPointF(cx, cy), r, r)
    elif symbol == "s":
        painter.drawRect(QRectF(cx - r, cy - r, 2.0 * r, 2.0 * r))
    elif symbol == "t1":
        poly = QPolygonF(
            [
                QPointF(cx, cy - r),
                QPointF(cx - r * 0.9, cy + r * 0.78),
                QPointF(cx + r * 0.9, cy + r * 0.78),
            ]
        )
        painter.drawPolygon(poly)
    elif symbol == "t":
        poly = QPolygonF(
            [
                QPointF(cx, cy + r),
                QPointF(cx - r * 0.9, cy - r * 0.78),
                QPointF(cx + r * 0.9, cy - r * 0.78),
            ]
        )
        painter.drawPolygon(poly)
    elif symbol == "d":
        poly = QPolygonF(
            [
                QPointF(cx, cy - r),
                QPointF(cx + r * 0.85, cy),
                QPointF(cx, cy + r),
                QPointF(cx - r * 0.85, cy),
            ]
        )
        painter.drawPolygon(poly)
    elif symbol == "star":
        pts: list[QPointF] = []
        inner = r * 0.42
        for i in range(10):
            angle = -pi / 2.0 + i * (pi / 5.0)
            rad = r if i % 2 == 0 else inner
            pts.append(QPointF(cx + rad * cos(angle), cy + rad * sin(angle)))
        painter.drawPolygon(QPolygonF(pts))
    elif symbol in ("h", "p"):
        sides = 6 if symbol == "h" else 5
        pts = [
            QPointF(cx + r * cos(-pi / 2.0 + i * (2.0 * pi / sides)), cy + r * sin(-pi / 2.0 + i * (2.0 * pi / sides)))
            for i in range(sides)
        ]
        painter.drawPolygon(QPolygonF(pts))
    else:
        painter.drawEllipse(QPointF(cx, cy), r, r)


class QPainterCurveItem(QObject):
    """Curve / scatter series drawn by :class:`QPainterCurvePlot`."""

    def __init__(
        self,
        plot: QPainterCurvePlot | None,
        xs: Any = None,
        ys: Any = None,
        *,
        pen: Any = _UNSET,
        symbol: str | None = None,
        symbolSize: float = 6.0,
        symbolBrush: Any = _UNSET,
        symbolPen: Any = _UNSET,
        name: str = "",
        antialias: bool = True,
        auxiliary: bool = False,
    ) -> None:
        super().__init__(plot)
        self._plot: QPainterCurvePlot | None = plot
        self.xData: np.ndarray = np.empty(0, dtype=np.float64)
        self.yData: np.ndarray = np.empty(0, dtype=np.float64)

        resolved_pen = _coerce_pen(palette.PLOT_AXIS) if pen is _UNSET else _coerce_pen(pen)
        if symbolPen is _UNSET:
            if resolved_pen is not None:
                resolved_symbol_pen = QPen(resolved_pen)
            elif symbolBrush not in (None, _UNSET):
                resolved_symbol_pen = _coerce_pen(symbolBrush)
            else:
                resolved_symbol_pen = None
        else:
            resolved_symbol_pen = _coerce_pen(symbolPen)

        if symbolBrush is _UNSET:
            if resolved_pen is not None:
                resolved_symbol_brush: QColor | QBrush | None = QColor(resolved_pen.color())
            elif resolved_symbol_pen is not None:
                resolved_symbol_brush = QColor(resolved_symbol_pen.color())
            else:
                resolved_symbol_brush = None
        else:
            resolved_symbol_brush = _coerce_brush_opt(symbolBrush)

        self.label: str = str(name or "")
        self.opts: dict[str, Any] = {
            "pen": resolved_pen,
            "symbol": symbol,
            "symbolSize": float(symbolSize),
            "symbolBrush": resolved_symbol_brush,
            "symbolPen": resolved_symbol_pen,
            "name": self.label,
            "antialias": bool(antialias),
        }
        self._visible: bool = True
        self._z_value: float = 0.0
        self.setProperty("auxiliary", bool(auxiliary))
        self.setData(xs, ys)

    def _notify_plot(self) -> None:
        if self._plot is not None:
            self._plot.update()

    def name(self) -> str:
        return self.label

    def setData(self, x: Any = None, y: Any = None, *_args: Any, **_kwargs: Any) -> None:
        if x is None and y is None:
            self.xData = np.empty(0, dtype=np.float64)
            self.yData = np.empty(0, dtype=np.float64)
        elif y is None:
            ys = _to_1d_float_array(x)
            self.xData = np.arange(ys.size, dtype=np.float64)
            self.yData = ys
        else:
            xs = _to_1d_float_array(x)
            ys = _to_1d_float_array(y)
            n = min(xs.size, ys.size)
            self.xData = xs[:n]
            self.yData = ys[:n]
        self._notify_plot()

    def clear(self) -> None:
        self.xData = np.empty(0, dtype=np.float64)
        self.yData = np.empty(0, dtype=np.float64)
        self._notify_plot()

    def getData(self) -> tuple[np.ndarray, np.ndarray]:
        return self.xData, self.yData

    def setPen(self, pen: Any) -> None:
        self.opts["pen"] = _coerce_pen(pen)
        self._notify_plot()

    def setSymbol(self, symbol: str | None) -> None:
        self.opts["symbol"] = symbol
        self._notify_plot()

    def setSymbolSize(self, size: float) -> None:
        self.opts["symbolSize"] = float(size)
        self._notify_plot()

    def setSymbolBrush(self, brush: Any) -> None:
        self.opts["symbolBrush"] = _coerce_brush_opt(brush)
        self._notify_plot()

    def setSymbolPen(self, pen: Any) -> None:
        self.opts["symbolPen"] = _coerce_pen(pen)
        self._notify_plot()

    def setVisible(self, visible: bool) -> None:
        self._visible = bool(visible)
        self._notify_plot()

    def isVisible(self) -> bool:
        return self._visible

    def setZValue(self, z: float) -> None:
        self._z_value = float(z)
        self._notify_plot()

    def zValue(self) -> float:
        return self._z_value


class DraggableRegionBand(QObject):
    """Lightweight draggable horizontal interval band for :class:`QPainterCurvePlot`."""

    sigRegionChanged = Signal(object)
    sigRegionChangeFinished = Signal(object)

    def __init__(
        self,
        values: tuple[float, float] = (0.0, 1.0),
        *,
        movable: bool = True,
        bounds: tuple[float | None, float | None] | None = None,
        brush: Any = None,
        pen: Any = None,
        hover_pen: Any = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._plot: QPainterCurvePlot | None = None
        a, b = float(values[0]), float(values[1])
        self._region: tuple[float, float] = (min(a, b), max(a, b))
        self._movable: bool = bool(movable)
        self._bounds: tuple[float | None, float | None] | None = None
        self._brush: QBrush = _to_qbrush(brush) if brush is not None else QBrush(QColor(0, 160, 160, 28))
        if pen is not None:
            self._pen: QPen = _coerce_pen(pen) or QPen(QColor(palette.ACCENT), 1.5)
        else:
            self._pen = QPen(QColor(palette.ACCENT), 1.5)
            self._pen.setCosmetic(True)
        if hover_pen is not None:
            self._hover_pen: QPen = _coerce_pen(hover_pen) or QPen(self._pen)
        else:
            self._hover_pen = QPen(self._pen)
            self._hover_pen.setWidthF(max(2.2, self._pen.widthF() + 0.7))
        self._z_value: float = 5.0
        self._visible: bool = True
        self._hovered_part: str | None = None
        if bounds is not None:
            self.setBounds(bounds)

    def _clamp(self, low: float, high: float, *, preserve_span: bool = False) -> tuple[float, float]:
        low, high = (low, high) if low <= high else (high, low)
        if self._bounds is None:
            return low, high
        b_lo, b_hi = self._bounds
        span = high - low
        if preserve_span:
            if b_lo is not None and b_hi is not None and span >= b_hi - b_lo:
                return float(b_lo), float(b_hi)
            if b_lo is not None and low < b_lo:
                low = float(b_lo)
                high = low + span
            if b_hi is not None and high > b_hi:
                high = float(b_hi)
                low = high - span
        if b_lo is not None:
            low = max(float(b_lo), low)
            high = max(float(b_lo), high)
        if b_hi is not None:
            low = min(float(b_hi), low)
            high = min(float(b_hi), high)
        return low, high

    def getRegion(self) -> tuple[float, float]:
        return self._region

    def setRegion(self, rgn: tuple[float, float], *, _preserve_span: bool = False) -> None:
        a, b = float(rgn[0]), float(rgn[1])
        new_region = self._clamp(a, b, preserve_span=_preserve_span)
        changed = new_region != self._region
        self._region = new_region
        if self._plot is not None:
            self._plot.update()
        if changed:
            self.sigRegionChanged.emit(self)

    def setBounds(self, bounds: tuple[float | None, float | None] | None) -> None:
        if bounds is None:
            self._bounds = None
            return
        lo, hi = bounds
        lo_f = None if lo is None else float(lo)
        hi_f = None if hi is None else float(hi)
        if lo_f is not None and hi_f is not None and lo_f > hi_f:
            lo_f, hi_f = hi_f, lo_f
        self._bounds = (lo_f, hi_f)
        self.setRegion(self._region)

    def setMovable(self, movable: bool) -> None:
        self._movable = bool(movable)
        if not self._movable:
            self._hovered_part = None
        if self._plot is not None:
            self._plot.update()

    def isMovable(self) -> bool:
        return self._movable

    def setBrush(self, brush: Any) -> None:
        self._brush = _to_qbrush(brush) or QBrush(Qt.BrushStyle.NoBrush)
        if self._plot is not None:
            self._plot.update()

    def setPen(self, pen: Any) -> None:
        coerced = _coerce_pen(pen)
        if coerced is not None:
            self._pen = coerced
            self._hover_pen = QPen(coerced)
            self._hover_pen.setWidthF(max(2.2, coerced.widthF() + 0.7))
        if self._plot is not None:
            self._plot.update()

    def setZValue(self, z: float) -> None:
        self._z_value = float(z)
        if self._plot is not None:
            self._plot.update()

    def zValue(self) -> float:
        return self._z_value

    def setVisible(self, visible: bool) -> None:
        self._visible = bool(visible)
        if self._plot is not None:
            self._plot.update()

    def isVisible(self) -> bool:
        return self._visible


class _AxisLabelHandle:
    """Minimal axis-title handle exposing Qt label methods for compatibility."""

    def __init__(self, plot: QPainterCurvePlot, side: str) -> None:
        self._plot = plot
        self._side = side
        self._text = ""
        self._visible = True

    def text(self) -> str:
        return self._text

    def setText(self, text: str) -> None:
        self._text = str(text or "")
        self._plot.update()

    def show(self) -> None:
        self._visible = True
        self._plot.update()

    def hide(self) -> None:
        self._visible = False
        self._plot.update()

    def setVisible(self, visible: bool) -> None:
        self._visible = bool(visible)
        self._plot.update()

    def isVisible(self) -> bool:
        return self._visible


class _AxisAdapter:
    """Compatibility adapter returned by :meth:`QPainterCurvePlot.getAxis`."""

    def __init__(self, plot: QPainterCurvePlot, side: str, label_handle: _AxisLabelHandle) -> None:
        self._plot = plot
        self.orientation = side
        self._label = label_handle
        self.categories: list[tuple[float, str]] | None = None
        self.labelUnits: str = ""

    @property
    def labelText(self) -> str:
        return self._label.text()

    @labelText.setter
    def labelText(self, value: str) -> None:
        self._label.setText(value)

    def showLabel(self, show: bool = True) -> None:
        self._label.setVisible(bool(show))

    def sceneBoundingRect(self) -> QRectF:
        layout = self._plot._compute_layout()
        if self.orientation == "left":
            return layout["left_axis_rect"]
        return layout["bottom_axis_rect"]

    def update(self) -> None:
        self._plot.update()


class _TickProxy:
    """Compatibility proxy for ``plot.x_ticks.categories`` checks."""

    def __init__(self, axis: _AxisAdapter) -> None:
        self._axis = axis

    @property
    def categories(self) -> list[tuple[float, str]] | None:
        return self._axis.categories

    @categories.setter
    def categories(self, value: list[tuple[float, str]] | None) -> None:
        self._axis.categories = value
        self._axis.update()

    def update(self) -> None:
        self._axis.update()


class _ViewBoxAdapter(QObject):
    """Minimal ViewBox compatibility adapter for zooming, range queries and mapping."""

    sigRangeChanged = Signal(object, object)

    def __init__(self, plot: QPainterCurvePlot) -> None:
        super().__init__(plot)
        self._plot = plot
        self.state: dict[str, Any] = {"wheelScaleFactor": _DEFAULT_WHEEL_FACTOR}
        self._mouse_enabled_x = True
        self._mouse_enabled_y = True
        self._auto_x = True
        self._auto_y = True

    def viewRange(self) -> list[list[float]]:
        return self._plot.viewRange()

    def setRange(
        self,
        rect: QRectF | None = None,
        xRange: tuple[float, float] | None = None,
        yRange: tuple[float, float] | None = None,
        padding: float | None = None,
        **_kwargs: Any,
    ) -> None:
        if rect is not None:
            xRange = (rect.left(), rect.right())
            yRange = (rect.top(), rect.bottom())
        self._plot.setRange(xRange=xRange, yRange=yRange, padding=padding)

    def setXRange(self, lo: float, hi: float, padding: float | None = None) -> None:
        self._plot.setXRange(lo, hi, padding=padding)

    def setYRange(self, lo: float, hi: float, padding: float | None = None) -> None:
        self._plot.setYRange(lo, hi, padding=padding)

    def enableAutoRange(
        self,
        axis: str | None = None,
        enable: bool = True,
        x: bool | None = None,
        y: bool | None = None,
    ) -> None:
        if x is not None or y is not None:
            if x is not None:
                self._auto_x = bool(x)
            if y is not None:
                self._auto_y = bool(y)
        elif axis == "x":
            self._auto_x = bool(enable)
        elif axis == "y":
            self._auto_y = bool(enable)
        else:
            self._auto_x = bool(enable)
            self._auto_y = bool(enable)
        if self._auto_x or self._auto_y:
            self._plot.fit(fit_x=self._auto_x, fit_y=self._auto_y)

    def updateAutoRange(self) -> None:
        if self._auto_x or self._auto_y:
            self._plot.fit(fit_x=self._auto_x, fit_y=self._auto_y)

    def setMouseEnabled(self, x: bool = True, y: bool = True) -> None:
        self._mouse_enabled_x = bool(x)
        self._mouse_enabled_y = bool(y)

    def sceneBoundingRect(self) -> QRectF:
        return self._plot._compute_layout()["plot_rect"]

    def mapViewToScene(self, point: QPointF | tuple[float, float]) -> QPointF:
        if isinstance(point, QPointF):
            x, y = point.x(), point.y()
        else:
            x, y = float(point[0]), float(point[1])
        return self._plot._data_to_pixel(x, y)

    def mapSceneToView(self, point: QPointF | QPoint | tuple[float, float]) -> QPointF:
        if isinstance(point, (QPointF, QPoint)):
            px, py = float(point.x()), float(point.y())
        else:
            px, py = float(point[0]), float(point[1])
        return self._plot._pixel_to_data(px, py)

    def viewPixelSize(self) -> tuple[float, float]:
        rect = self._plot._compute_layout()["plot_rect"]
        w = max(1.0, rect.width())
        h = max(1.0, rect.height())
        return (
            abs(self._plot._x_max - self._plot._x_min) / w,
            abs(self._plot._y_max - self._plot._y_min) / h,
        )


class QPainterCurvePlot(QWidget):
    """Pure-Qt QPainter 2D curve/scatter widget replacing VisPy and PyQtGraph curves."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._background = QColor(palette.PLOT_BACKGROUND)
        colors = self.palette()
        colors.setColor(QPalette.ColorRole.Window, self._background)
        self.setPalette(colors)
        self.setAutoFillBackground(True)
        self.setMouseTracking(True)

        self._curves: list[QPainterCurveItem] = []
        self._regions: list[DraggableRegionBand] = []
        self._guide_lines: list[tuple[str, float, QPen]] = []
        self._has_zero_line: bool = False

        self._x_min: float = 0.0
        self._x_max: float = 1.0
        self._y_min: float = 0.0
        self._y_max: float = 1.0

        self._grid_x: bool = True
        self._grid_y: bool = True
        self._grid_alpha: float = 0.12
        self._legend_visible: bool = False
        self.wheel_zoom: bool = True

        self.x_label = _AxisLabelHandle(self, "bottom")
        self.y_label = _AxisLabelHandle(self, "left")
        self._axes: dict[str, _AxisAdapter] = {
            "bottom": _AxisAdapter(self, "bottom", self.x_label),
            "left": _AxisAdapter(self, "left", self.y_label),
        }
        self.x_ticks = _TickProxy(self._axes["bottom"])
        self._view_box = _ViewBoxAdapter(self)

        # Interaction state
        self._panning: bool = False
        self._pan_start_px: QPointF | None = None
        self._pan_start_range: tuple[float, float, float, float] | None = None
        self._drag_band: DraggableRegionBand | None = None
        self._drag_mode: str | None = None
        self._drag_start_x: float = 0.0
        self._drag_orig_region: tuple[float, float] = (0.0, 0.0)
        self._right_press_pos: QPointF | None = None

    def sizeHint(self) -> QSize:
        return QSize(360, 220)

    def minimumSizeHint(self) -> QSize:
        return QSize(120, 100)

    def viewport(self) -> QWidget:
        return self

    def getViewBox(self) -> _ViewBoxAdapter:
        return self._view_box

    def getAxis(self, side: str) -> _AxisAdapter:
        if side in self._axes:
            return self._axes[side]
        return self._axes["bottom"]

    def mapToScene(self, pos: QPoint | QPointF) -> QPointF:
        return QPointF(pos)

    def mapFromScene(self, point: QPointF | QPoint) -> QPoint:
        return QPoint(int(round(point.x())), int(round(point.y())))

    def setBackground(self, color: Any) -> None:
        self._background = _coerce_color(color, palette.PLOT_BACKGROUND)
        colors = self.palette()
        colors.setColor(QPalette.ColorRole.Window, self._background)
        self.setPalette(colors)
        self.update()

    def showGrid(self, x: bool = True, y: bool = True, alpha: float = 0.12) -> None:
        self._grid_x = bool(x)
        self._grid_y = bool(y)
        self._grid_alpha = max(0.0, min(1.0, float(alpha)))
        self.update()

    def addLegend(self, **_kwargs: Any) -> None:
        self._legend_visible = True
        self.update()

    def setLabel(self, side: str, text: str = "", **_kwargs: Any) -> None:
        if side in ("bottom", "x"):
            self.x_label.setText(text)
        elif side in ("left", "y"):
            self.y_label.setText(text)

    def configure(self, xlabel: str, ylabel: str, legend: bool, zero_pen: Any = None) -> None:
        self._axes["bottom"].categories = None
        self.x_label.setText(xlabel)
        self.y_label.setText(ylabel)
        self.x_label.setVisible(bool(xlabel))
        self.y_label.setVisible(bool(ylabel))
        self._legend_visible = bool(legend)
        if zero_pen is not None:
            self.add_zero_line(zero_pen)
        self.update()

    def add_zero_line(self, pen: Any) -> None:
        coerced = _coerce_pen(pen) or _coerce_pen(palette.PLOT_AXIS)
        assert coerced is not None
        self._guide_lines = [entry for entry in self._guide_lines if not (entry[0] == "h" and entry[1] == 0.0)]
        self._guide_lines.append(("h", 0.0, coerced))
        self._has_zero_line = True
        self.update()

    def addLine(self, x: float | None = None, y: float | None = None, pen: Any = None) -> None:
        coerced = _coerce_pen(pen) or _coerce_pen(palette.PLOT_AXIS)
        assert coerced is not None
        if y is not None:
            val = float(y)
            self._guide_lines.append(("h", val, coerced))
            if val == 0.0:
                self._has_zero_line = True
        if x is not None:
            self._guide_lines.append(("v", float(x), coerced))
        self.update()

    def set_category_ticks(self, ticks: list[tuple[float, str]] | None) -> None:
        self._axes["bottom"].categories = list(ticks) if ticks is not None else None
        self.update()

    def plot(
        self,
        *args: Any,
        pen: Any = _UNSET,
        symbol: str | None = None,
        symbolSize: float = 6.0,
        symbolBrush: Any = _UNSET,
        symbolPen: Any = _UNSET,
        name: str = "",
        antialias: bool = True,
        auxiliary: bool = False,
        **kwargs: Any,
    ) -> QPainterCurveItem:
        xs: Any = kwargs.get("x")
        ys: Any = kwargs.get("y")
        if len(args) == 1:
            ys = args[0]
        elif len(args) >= 2:
            xs, ys = args[0], args[1]

        curve = QPainterCurveItem(
            self,
            xs,
            ys,
            pen=pen,
            symbol=symbol,
            symbolSize=symbolSize,
            symbolBrush=symbolBrush,
            symbolPen=symbolPen,
            name=name,
            antialias=antialias,
            auxiliary=auxiliary,
        )
        self._curves.append(curve)
        self.update()
        return curve

    def addItem(self, item: Any) -> None:
        if isinstance(item, DraggableRegionBand):
            item._plot = self
            item.setParent(self)
            if item not in self._regions:
                self._regions.append(item)
        elif isinstance(item, QPainterCurveItem):
            item._plot = self
            item.setParent(self)
            if item not in self._curves:
                self._curves.append(item)
        self.update()

    def removeItem(self, item: Any) -> None:
        if isinstance(item, DraggableRegionBand) and item in self._regions:
            self._regions.remove(item)
            item._plot = None
        elif isinstance(item, QPainterCurveItem) and item in self._curves:
            self._curves.remove(item)
            item._plot = None
        self.update()

    def listDataItems(self) -> list[QPainterCurveItem]:
        return [curve for curve in self._curves if not curve.property("auxiliary")]

    def clear(self) -> None:
        self._axes["bottom"].categories = None
        for curve in self._curves:
            curve._plot = None
            curve.deleteLater()
        self._curves.clear()
        for region in self._regions:
            region._plot = None
            region.deleteLater()
        self._regions.clear()
        self._guide_lines.clear()
        self._has_zero_line = False
        self.update()

    def viewRange(self) -> list[list[float]]:
        return [[self._x_min, self._x_max], [self._y_min, self._y_max]]

    def _apply_range(
        self,
        x_range: tuple[float, float] | None,
        y_range: tuple[float, float] | None,
        padding: float,
    ) -> None:
        old = (self._x_min, self._x_max, self._y_min, self._y_max)
        if x_range is not None:
            lo, hi = float(x_range[0]), float(x_range[1])
            if lo > hi:
                lo, hi = hi, lo
            if isfinite(lo) and isfinite(hi):
                if hi == lo:
                    pad = max(0.5, abs(lo) * 0.05) if padding > 0 else 0.5
                    lo, hi = lo - pad, hi + pad
                elif padding > 0:
                    pad = (hi - lo) * padding
                    lo, hi = lo - pad, hi + pad
                self._x_min, self._x_max = lo, hi
        if y_range is not None:
            lo, hi = float(y_range[0]), float(y_range[1])
            if lo > hi:
                lo, hi = hi, lo
            if isfinite(lo) and isfinite(hi):
                if hi == lo:
                    pad = max(0.5, abs(lo) * 0.05) if padding > 0 else 0.5
                    lo, hi = lo - pad, hi + pad
                elif padding > 0:
                    pad = (hi - lo) * padding
                    lo, hi = lo - pad, hi + pad
                self._y_min, self._y_max = lo, hi
        new = (self._x_min, self._x_max, self._y_min, self._y_max)
        if new != old:
            self._view_box.sigRangeChanged.emit(self._view_box, self.viewRange())
        self.update()

    def setXRange(self, lo: float, hi: float, padding: float | None = None) -> None:
        self._view_box._auto_x = False
        self._apply_range((lo, hi), None, 0.0 if padding is None else float(padding))

    def setYRange(self, lo: float, hi: float, padding: float | None = None) -> None:
        self._view_box._auto_y = False
        self._apply_range(None, (lo, hi), 0.0 if padding is None else float(padding))

    def setRange(
        self,
        rect: QRectF | None = None,
        xRange: tuple[float, float] | None = None,
        yRange: tuple[float, float] | None = None,
        padding: float | None = None,
        **_kwargs: Any,
    ) -> None:
        if rect is not None:
            xRange = (rect.left(), rect.right())
            yRange = (rect.top(), rect.bottom())
        if xRange is not None:
            self._view_box._auto_x = False
        if yRange is not None:
            self._view_box._auto_y = False
        self._apply_range(xRange, yRange, 0.0 if padding is None else float(padding))

    def finish(self) -> None:
        self.fit()
        self.update()

    def fit(self, *, fit_x: bool = True, fit_y: bool = True) -> None:
        xs_min: list[float] = []
        xs_max: list[float] = []
        ys_min: list[float] = []
        ys_max: list[float] = []
        for curve in self._curves:
            if not curve.isVisible() or curve.xData.size == 0:
                continue
            mask = np.isfinite(curve.xData) & np.isfinite(curve.yData)
            if not np.any(mask):
                continue
            vx = curve.xData[mask]
            vy = curve.yData[mask]
            xs_min.append(float(np.min(vx)))
            xs_max.append(float(np.max(vx)))
            ys_min.append(float(np.min(vy)))
            ys_max.append(float(np.max(vy)))

        x_bounds: tuple[float, float] | None = None
        y_bounds: tuple[float, float] | None = None
        if xs_min and fit_x:
            x_bounds = (min(xs_min), max(xs_max))
        if ys_min and fit_y:
            y_lo, y_hi = min(ys_min), max(ys_max)
            if self._has_zero_line:
                y_lo = min(0.0, y_lo)
                y_hi = max(0.0, y_hi)
            y_bounds = (y_lo, y_hi)
        if fit_y and hasattr(self, "comparison_y_range"):
            comp_lo, comp_hi = getattr(self, "comparison_y_range")
            y_bounds = (float(comp_lo), float(comp_hi))

        if x_bounds is None and y_bounds is None:
            return
        self._apply_range(x_bounds, y_bounds, padding=0.08)

    # -- Coordinate mapping & layout -----------------------------------------

    def _tick_font(self) -> QFont:
        font = QFont(self.font())
        font.setPixelSize(13)
        return font

    def _axis_label_font(self) -> QFont:
        font = QFont(self.font())
        font.setPixelSize(14)
        return font

    def _legend_font(self) -> QFont:
        font = QFont(self.font())
        font.setPixelSize(12)
        return font

    def _legend_entries(self) -> list[QPainterCurveItem]:
        if not self._legend_visible:
            return []
        return [c for c in self._curves if c.isVisible() and c.label]

    def _layout_legend_rows(self, width: float, font: QFont) -> list[list[tuple[QPainterCurveItem, float]]]:
        entries = self._legend_entries()
        if not entries or width <= 0:
            return []
        fm = QFontMetrics(font)
        max_w = max(80.0, width - 16.0)
        rows: list[list[tuple[QPainterCurveItem, float]]] = []
        current_row: list[tuple[QPainterCurveItem, float]] = []
        row_w = 0.0
        gap = 14.0
        for curve in entries:
            text = unescape(curve.label)
            item_w = 24.0 + fm.horizontalAdvance(text)
            if current_row and row_w + gap + item_w > max_w:
                rows.append(current_row)
                current_row = [(curve, item_w)]
                row_w = item_w
            else:
                if current_row:
                    row_w += gap
                current_row.append((curve, item_w))
                row_w += item_w
        if current_row:
            rows.append(current_row)
        return rows

    def _compute_layout(
        self,
        *,
        width: float | None = None,
        height: float | None = None,
    ) -> dict[str, Any]:
        w = float(max(1, self.width() if width is None else width))
        h = float(max(1, self.height() if height is None else height))
        tick_font = self._tick_font()
        label_font = self._axis_label_font()
        legend_font = self._legend_font()
        tick_fm = QFontMetrics(tick_font)
        label_fm = QFontMetrics(label_font)
        legend_fm = QFontMetrics(legend_font)

        legend_rows = self._layout_legend_rows(w, legend_font)
        legend_h = (len(legend_rows) * (legend_fm.height() + 4) + 6.0) if legend_rows else 0.0
        top_margin = max(8.0, legend_h + 2.0)

        has_x_label = self.x_label.isVisible() and bool(self.x_label.text())
        has_y_label = self.y_label.isVisible() and bool(self.y_label.text())

        x_tick_h = float(tick_fm.height() + 8)
        x_label_h = float(label_fm.height() + 4) if has_x_label else 0.0
        bottom_margin = x_tick_h + x_label_h + 4.0

        plot_h = max(12.0, h - top_margin - bottom_margin)
        y_ticks = _numeric_ticks(self._y_min, self._y_max, plot_h, 48.0)
        max_y_tick_w = max((tick_fm.horizontalAdvance(text) for _, text in y_ticks), default=24)
        y_tick_w = float(max(34, max_y_tick_w + 10))
        y_label_w = float(label_fm.height() + 6) if has_y_label else 0.0
        left_margin = min(w * 0.45, y_label_w + y_tick_w + 4.0)
        right_margin = 12.0

        plot_w = max(12.0, w - left_margin - right_margin)
        plot_rect = QRectF(left_margin, top_margin, plot_w, plot_h)

        if self._axes["bottom"].categories is not None:
            x_ticks = category_ticks(
                self._axes["bottom"].categories, self._x_min, self._x_max, plot_w, tick_fm
            )
        else:
            x_gap = max(
                64.0,
                float(tick_fm.horizontalAdvance(_format_tick(self._x_min, self._x_max - self._x_min)) + 20),
                float(tick_fm.horizontalAdvance(_format_tick(self._x_max, self._x_max - self._x_min)) + 20),
            )
            x_ticks = _numeric_ticks(self._x_min, self._x_max, plot_w, x_gap)

        return {
            "plot_rect": plot_rect,
            "left_axis_rect": QRectF(0.0, plot_rect.top(), plot_rect.left(), plot_rect.height()),
            "bottom_axis_rect": QRectF(plot_rect.left(), plot_rect.bottom(), plot_rect.width(), h - plot_rect.bottom()),
            "legend_rows": legend_rows,
            "legend_height": legend_h,
            "y_label_w": y_label_w,
            "x_tick_h": x_tick_h,
            "x_label_h": x_label_h,
            "x_ticks": x_ticks,
            "y_ticks": y_ticks,
            "tick_font": tick_font,
            "label_font": label_font,
            "legend_font": legend_font,
        }

    def _data_to_pixel(self, x: float, y: float, plot_rect: QRectF | None = None) -> QPointF:
        rect = plot_rect if plot_rect is not None else self._compute_layout()["plot_rect"]
        x_span = self._x_max - self._x_min
        y_span = self._y_max - self._y_min
        if x_span == 0.0:
            x_span = 1.0
        if y_span == 0.0:
            y_span = 1.0
        px = rect.left() + (x - self._x_min) / x_span * rect.width()
        py = rect.bottom() - (y - self._y_min) / y_span * rect.height()
        return QPointF(px, py)

    def _pixel_to_data(self, px: float, py: float, plot_rect: QRectF | None = None) -> QPointF:
        rect = plot_rect if plot_rect is not None else self._compute_layout()["plot_rect"]
        w = max(1.0, rect.width())
        h = max(1.0, rect.height())
        x = self._x_min + (px - rect.left()) / w * (self._x_max - self._x_min)
        y = self._y_min + (rect.bottom() - py) / h * (self._y_max - self._y_min)
        return QPointF(x, y)

    def cursor_coordinates(self, pos: QPoint | QPointF) -> tuple[float, float, float, float] | None:
        rect = self._compute_layout()["plot_rect"]
        if rect.width() <= 0 or rect.height() <= 0:
            return None
        px, py = float(pos.x()), float(pos.y())
        if not (rect.left() - 1.0 <= px <= rect.right() + 1.0 and rect.top() - 1.0 <= py <= rect.bottom() + 1.0):
            return None
        data_pt = self._pixel_to_data(px, py, rect)
        dx = abs(self._x_max - self._x_min) / rect.width()
        dy = abs(self._y_max - self._y_min) / rect.height()
        return data_pt.x(), data_pt.y(), dx, dy

    # -- Painting ------------------------------------------------------------

    def paintEvent(self, _event: Any) -> None:
        painter = QPainter(self)
        try:
            self._paint_to_painter(painter, max(1, self.width()), max(1, self.height()))
        finally:
            painter.end()

    def _paint_to_painter(self, painter: QPainter, width: int, height: int) -> None:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        painter.fillRect(QRectF(0.0, 0.0, float(width), float(height)), self._background)

        layout = self._compute_layout(width=width, height=height)
        plot_rect: QRectF = layout["plot_rect"]
        x_ticks: list[tuple[float, str]] = layout["x_ticks"]
        y_ticks: list[tuple[float, str]] = layout["y_ticks"]

        # 1. Grid
        if (self._grid_x or self._grid_y) and self._grid_alpha > 0:
            grid_color = QColor(palette.PLOT_AXIS)
            grid_color.setAlpha(max(10, int(round(255 * self._grid_alpha))))
            grid_pen = QPen(grid_color, 1.0)
            grid_pen.setCosmetic(True)
            painter.save()
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
            painter.setPen(grid_pen)
            if self._grid_x:
                for val, _ in x_ticks:
                    px = self._data_to_pixel(val, self._y_min, plot_rect).x()
                    if plot_rect.left() <= px <= plot_rect.right():
                        painter.drawLine(QPointF(px, plot_rect.top()), QPointF(px, plot_rect.bottom()))
            if self._grid_y:
                for val, _ in y_ticks:
                    py = self._data_to_pixel(self._x_min, val, plot_rect).y()
                    if plot_rect.top() <= py <= plot_rect.bottom():
                        painter.drawLine(QPointF(plot_rect.left(), py), QPointF(plot_rect.right(), py))
            painter.restore()

        # 2. Clipped plot content (guides, regions, curves sorted by Z)
        painter.save()
        painter.setClipRect(plot_rect)

        for orient, val, gpen in self._guide_lines:
            painter.setPen(gpen)
            if orient == "h":
                py = self._data_to_pixel(self._x_min, val, plot_rect).y()
                if plot_rect.top() - 4 <= py <= plot_rect.bottom() + 4:
                    painter.drawLine(QPointF(plot_rect.left(), py), QPointF(plot_rect.right(), py))
            else:
                px = self._data_to_pixel(val, self._y_min, plot_rect).x()
                if plot_rect.left() - 4 <= px <= plot_rect.right() + 4:
                    painter.drawLine(QPointF(px, plot_rect.top()), QPointF(px, plot_rect.bottom()))

        drawables: list[tuple[float, int, Any]] = []
        order = 0
        for curve in self._curves:
            if curve.isVisible():
                drawables.append((curve.zValue(), order, curve))
                order += 1
        for region in self._regions:
            if region.isVisible():
                drawables.append((region.zValue(), order, region))
                order += 1
        drawables.sort(key=lambda item: (item[0], item[1]))

        for _, _, item in drawables:
            if isinstance(item, DraggableRegionBand):
                self._paint_region(painter, item, plot_rect)
            else:
                self._paint_curve(painter, item, plot_rect)

        painter.restore()

        # 3. Axes & ticks
        axis_pen = QPen(QColor(palette.BORDER_STRONG), 1.0)
        axis_pen.setCosmetic(True)
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        painter.setPen(axis_pen)
        painter.drawLine(QPointF(plot_rect.left(), plot_rect.top()), QPointF(plot_rect.left(), plot_rect.bottom()))
        painter.drawLine(QPointF(plot_rect.left(), plot_rect.bottom()), QPointF(plot_rect.right(), plot_rect.bottom()))
        painter.restore()

        tick_font: QFont = layout["tick_font"]
        tick_fm = QFontMetrics(tick_font)
        painter.setFont(tick_font)

        # Y ticks
        for val, text in y_ticks:
            py = self._data_to_pixel(self._x_min, val, plot_rect).y()
            if not (plot_rect.top() - 1 <= py <= plot_rect.bottom() + 1):
                continue
            painter.setPen(axis_pen)
            painter.drawLine(QPointF(plot_rect.left() - 4.0, py), QPointF(plot_rect.left(), py))
            painter.setPen(QColor(palette.TEXT_PRIMARY))
            th = float(tick_fm.height())
            y_top = min(max(plot_rect.top(), py - th * 0.5), plot_rect.bottom() - th)
            text_rect = QRectF(layout["y_label_w"] + 2.0, y_top, max(8.0, plot_rect.left() - layout["y_label_w"] - 8.0), th)
            painter.drawText(text_rect, int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter), text)

        # X ticks
        for val, text in x_ticks:
            px = self._data_to_pixel(val, self._y_min, plot_rect).x()
            if not (plot_rect.left() - 1 <= px <= plot_rect.right() + 1):
                continue
            painter.setPen(axis_pen)
            painter.drawLine(QPointF(px, plot_rect.bottom()), QPointF(px, plot_rect.bottom() + 4.0))
            painter.setPen(QColor(palette.TEXT_PRIMARY))
            tw = float(tick_fm.horizontalAdvance(text) + 4)
            x_left = min(max(0.0, px - tw * 0.5), max(0.0, float(width) - tw))
            text_rect = QRectF(x_left, plot_rect.bottom() + 5.0, tw, float(tick_fm.height()))
            painter.drawText(text_rect, int(Qt.AlignmentFlag.AlignCenter), text)

        # 4. Axis titles
        label_font: QFont = layout["label_font"]
        painter.setFont(label_font)
        painter.setPen(QColor(palette.TEXT_PRIMARY))
        if self.x_label.isVisible() and self.x_label.text():
            x_lbl_rect = QRectF(
                plot_rect.left(),
                plot_rect.bottom() + layout["x_tick_h"],
                plot_rect.width(),
                layout["x_label_h"],
            )
            painter.drawText(x_lbl_rect, int(Qt.AlignmentFlag.AlignCenter), self.x_label.text())

        if self.y_label.isVisible() and self.y_label.text():
            painter.save()
            cx = layout["y_label_w"] * 0.5 + 1.0
            cy = plot_rect.center().y()
            painter.translate(cx, cy)
            painter.rotate(-90.0)
            y_lbl_rect = QRectF(-plot_rect.height() * 0.5, -layout["y_label_w"] * 0.5, plot_rect.height(), layout["y_label_w"])
            painter.drawText(y_lbl_rect, int(Qt.AlignmentFlag.AlignCenter), self.y_label.text())
            painter.restore()

        # 5. Legend
        legend_rows = layout["legend_rows"]
        if legend_rows:
            self._paint_legend(painter, legend_rows, layout["legend_font"], float(width))

    def _paint_region(self, painter: QPainter, region: DraggableRegionBand, plot_rect: QRectF) -> None:
        lo, hi = region.getRegion()
        px0 = self._data_to_pixel(lo, self._y_min, plot_rect).x()
        px1 = self._data_to_pixel(hi, self._y_min, plot_rect).x()
        left_x, right_x = (px0, px1) if px0 <= px1 else (px1, px0)
        band_rect = QRectF(left_x, plot_rect.top(), max(0.0, right_x - left_x), plot_rect.height())
        painter.fillRect(band_rect, region._brush)

        left_pen = region._hover_pen if region._hovered_part == "left" else region._pen
        right_pen = region._hover_pen if region._hovered_part == "right" else region._pen
        painter.setPen(left_pen)
        painter.drawLine(QPointF(left_x, plot_rect.top()), QPointF(left_x, plot_rect.bottom()))
        painter.setPen(right_pen)
        painter.drawLine(QPointF(right_x, plot_rect.top()), QPointF(right_x, plot_rect.bottom()))

    def _paint_curve(self, painter: QPainter, curve: QPainterCurveItem, plot_rect: QRectF) -> None:
        xs, ys = curve.xData, curve.yData
        if xs.size == 0:
            return
        x_span = self._x_max - self._x_min
        y_span = self._y_max - self._y_min
        if x_span == 0.0 or y_span == 0.0:
            return

        pxs = plot_rect.left() + (xs - self._x_min) / x_span * plot_rect.width()
        pys = plot_rect.bottom() - (ys - self._y_min) / y_span * plot_rect.height()
        finite = np.isfinite(pxs) & np.isfinite(pys)

        pen = curve.opts.get("pen")
        if pen is not None and xs.size >= 2:
            painter.save()
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, bool(curve.opts.get("antialias", True)))
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            clip_l = plot_rect.left() - 16.0
            clip_r = plot_rect.right() + 16.0
            clip_t = plot_rect.top() - 16.0
            clip_b = plot_rect.bottom() + 16.0
            path = QPainterPath()
            has_last = False
            last_x = 0.0
            last_y = 0.0
            for i in range(xs.size - 1):
                if not (finite[i] and finite[i + 1]):
                    has_last = False
                    continue
                seg = _clip_segment(
                    float(pxs[i]),
                    float(pys[i]),
                    float(pxs[i + 1]),
                    float(pys[i + 1]),
                    clip_l,
                    clip_t,
                    clip_r,
                    clip_b,
                )
                if seg is None:
                    has_last = False
                    continue
                ax, ay, bx, by = seg
                if not has_last or abs(ax - last_x) > 1e-6 or abs(ay - last_y) > 1e-6:
                    path.moveTo(ax, ay)
                path.lineTo(bx, by)
                last_x, last_y = bx, by
                has_last = True
            painter.drawPath(path)
            painter.restore()

        symbol = curve.opts.get("symbol")
        symbol_size = float(curve.opts.get("symbolSize", 0.0) or 0.0)
        if symbol and symbol_size > 0:
            sym_brush = _to_qbrush(curve.opts.get("symbolBrush"))
            sym_pen = curve.opts.get("symbolPen")
            if sym_brush is None and sym_pen is None and pen is not None:
                sym_brush = QBrush(pen.color())
                sym_pen = pen
            pad = symbol_size + 4.0
            min_x, max_x = plot_rect.left() - pad, plot_rect.right() + pad
            min_y, max_y = plot_rect.top() - pad, plot_rect.bottom() + pad
            painter.save()
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            for i in range(xs.size):
                if not finite[i]:
                    continue
                px, py = float(pxs[i]), float(pys[i])
                if min_x <= px <= max_x and min_y <= py <= max_y:
                    _draw_symbol(painter, symbol, px, py, symbol_size, sym_brush, sym_pen)
            painter.restore()

    def _paint_legend(
        self,
        painter: QPainter,
        rows: list[list[tuple[QPainterCurveItem, float]]],
        font: QFont,
        canvas_width: float | None = None,
    ) -> None:
        painter.save()
        painter.setFont(font)
        fm = QFontMetrics(font)
        row_h = fm.height() + 4.0
        gap = 14.0
        y = 3.0
        total_canvas_w = float(self.width()) if canvas_width is None else float(canvas_width)
        for row in rows:
            total_w = sum(w for _, w in row) + gap * max(0, len(row) - 1)
            x = max(8.0, (total_canvas_w - total_w) * 0.5)
            cy = y + row_h * 0.5
            for curve, item_w in row:
                pen = curve.opts.get("pen")
                sym_pen = curve.opts.get("symbolPen")
                sym_brush = _to_qbrush(curve.opts.get("symbolBrush"))
                symbol = curve.opts.get("symbol")
                if pen is not None:
                    swatch_pen = QPen(pen)
                    swatch_pen.setWidthF(min(2.4, max(1.5, swatch_pen.widthF())))
                    painter.setPen(swatch_pen)
                    painter.drawLine(QPointF(x + 1.0, cy), QPointF(x + 17.0, cy))
                if symbol:
                    _draw_symbol(
                        painter,
                        symbol,
                        x + 9.0,
                        cy,
                        7.0,
                        sym_brush if sym_brush is not None else (QBrush(pen.color()) if pen is not None else None),
                        sym_pen if sym_pen is not None else pen,
                    )
                elif pen is None:
                    color = _coerce_color(sym_pen or sym_brush)
                    painter.setPen(Qt.PenStyle.NoPen)
                    painter.setBrush(color)
                    painter.drawEllipse(QPointF(x + 9.0, cy), 3.5, 3.5)
                painter.setPen(QColor(palette.TEXT_SECONDARY))
                text = unescape(curve.label)
                painter.drawText(
                    QRectF(x + 21.0, y, item_w - 21.0, row_h),
                    int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
                    text,
                )
                x += item_w + gap
            y += row_h
        painter.restore()

    # -- Mouse & wheel interaction -------------------------------------------

    def _hit_test_region(self, pos: QPointF, plot_rect: QRectF) -> tuple[DraggableRegionBand | None, str | None]:
        if not plot_rect.contains(pos):
            return None, None
        candidates = [r for r in self._regions if r.isVisible() and r.isMovable()]
        candidates.sort(key=lambda r: r.zValue(), reverse=True)
        for region in candidates:
            lo, hi = region.getRegion()
            px0 = self._data_to_pixel(lo, self._y_min, plot_rect).x()
            px1 = self._data_to_pixel(hi, self._y_min, plot_rect).x()
            left_x, right_x = (px0, px1) if px0 <= px1 else (px1, px0)
            dl = abs(pos.x() - left_x)
            dr = abs(pos.x() - right_x)
            if dl <= _EDGE_HIT_PX or dr <= _EDGE_HIT_PX:
                return region, ("left" if dl <= dr else "right")
            if left_x < pos.x() < right_x:
                return region, "move"
        return None, None

    def mousePressEvent(self, event: Any) -> None:
        pos = event.position()
        layout = self._compute_layout()
        plot_rect: QRectF = layout["plot_rect"]
        if event.button() == Qt.MouseButton.LeftButton:
            band, part = self._hit_test_region(pos, plot_rect)
            if band is not None and part is not None:
                self._drag_band = band
                self._drag_mode = part
                self._drag_start_x = self._pixel_to_data(pos.x(), pos.y(), plot_rect).x()
                self._drag_orig_region = band.getRegion()
                event.accept()
                return
            if plot_rect.contains(pos) and (self._view_box._mouse_enabled_x or self._view_box._mouse_enabled_y):
                self._panning = True
                self._pan_start_px = QPointF(pos)
                self._pan_start_range = (self._x_min, self._x_max, self._y_min, self._y_max)
                event.accept()
                return
        elif event.button() == Qt.MouseButton.RightButton and plot_rect.contains(pos):
            self._right_press_pos = QPointF(pos)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: Any) -> None:
        pos = event.position()
        layout = self._compute_layout()
        plot_rect: QRectF = layout["plot_rect"]
        if self._drag_band is not None and self._drag_mode is not None:
            cur_x = self._pixel_to_data(pos.x(), pos.y(), plot_rect).x()
            dx = cur_x - self._drag_start_x
            orig_lo, orig_hi = self._drag_orig_region
            if self._drag_mode == "move":
                self._drag_band.setRegion((orig_lo + dx, orig_hi + dx), _preserve_span=True)
            elif self._drag_mode == "left":
                self._drag_band.setRegion((orig_lo + dx, orig_hi))
            elif self._drag_mode == "right":
                self._drag_band.setRegion((orig_lo, orig_hi + dx))
            event.accept()
            return

        if self._panning and self._pan_start_px is not None and self._pan_start_range is not None:
            x0, x1, y0, y1 = self._pan_start_range
            w = max(1.0, plot_rect.width())
            h = max(1.0, plot_rect.height())
            dx_px = pos.x() - self._pan_start_px.x()
            dy_px = pos.y() - self._pan_start_px.y()
            new_x = (x0 - dx_px / w * (x1 - x0), x1 - dx_px / w * (x1 - x0)) if self._view_box._mouse_enabled_x else None
            new_y = (y0 + dy_px / h * (y1 - y0), y1 + dy_px / h * (y1 - y0)) if self._view_box._mouse_enabled_y else None
            self.setRange(xRange=new_x, yRange=new_y, padding=0.0)
            event.accept()
            return

        # Hover cursor update for draggable region bands
        hovered_band, part = self._hit_test_region(pos, plot_rect)
        changed = False
        for region in self._regions:
            target = part if region is hovered_band else None
            if region._hovered_part != target:
                region._hovered_part = target
                changed = True
        if part in ("left", "right"):
            self.setCursor(Qt.CursorShape.SizeHorCursor)
        elif part == "move":
            self.setCursor(Qt.CursorShape.OpenHandCursor)
        else:
            self.unsetCursor()
        if changed:
            self.update()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: Any) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            if self._drag_band is not None:
                band = self._drag_band
                self._drag_band = None
                self._drag_mode = None
                band.sigRegionChangeFinished.emit(band)
                event.accept()
                return
            if self._panning:
                self._panning = False
                self._pan_start_px = None
                self._pan_start_range = None
                event.accept()
                return
        elif event.button() == Qt.MouseButton.RightButton and self._right_press_pos is not None:
            delta = event.position() - self._right_press_pos
            self._right_press_pos = None
            if delta.manhattanLength() <= 6.0:
                self.fit()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event: Any) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            plot_rect = self._compute_layout()["plot_rect"]
            if plot_rect.contains(event.position()):
                self.fit()
                event.accept()
                return
        super().mouseDoubleClickEvent(event)

    def wheelEvent(self, event: Any) -> None:
        if not self.wheel_zoom or not (self._view_box._mouse_enabled_x or self._view_box._mouse_enabled_y):
            event.ignore()
            return
        delta = event.angleDelta().y()
        if delta == 0:
            delta = event.pixelDelta().y()
        if delta == 0:
            event.ignore()
            return
        factor = float(self._view_box.state.get("wheelScaleFactor", _DEFAULT_WHEEL_FACTOR))
        scale = max(0.2, min(5.0, 1.02 ** (delta * factor)))

        layout = self._compute_layout()
        plot_rect: QRectF = layout["plot_rect"]
        left_rect: QRectF = layout["left_axis_rect"]
        bottom_rect: QRectF = layout["bottom_axis_rect"]
        pos = event.position()

        zoom_x = self._view_box._mouse_enabled_x
        zoom_y = self._view_box._mouse_enabled_y
        if left_rect.contains(pos) and not plot_rect.contains(pos):
            zoom_x = False
        elif bottom_rect.contains(pos) and not plot_rect.contains(pos):
            zoom_y = False

        clamped_x = min(max(pos.x(), plot_rect.left()), plot_rect.right())
        clamped_y = min(max(pos.y(), plot_rect.top()), plot_rect.bottom())
        anchor = self._pixel_to_data(clamped_x, clamped_y, plot_rect)

        new_x: tuple[float, float] | None = None
        new_y: tuple[float, float] | None = None
        if zoom_x:
            new_x = (
                anchor.x() - (anchor.x() - self._x_min) * scale,
                anchor.x() + (self._x_max - anchor.x()) * scale,
            )
        if zoom_y:
            new_y = (
                anchor.y() - (anchor.y() - self._y_min) * scale,
                anchor.y() + (self._y_max - anchor.y()) * scale,
            )
        self.setRange(xRange=new_x, yRange=new_y, padding=0.0)
        event.accept()

    def save(self, path: str, width: int | None = None, height: int | None = None) -> bool:
        """Render the chart directly onto a HiDPI QImage without resizing the live widget."""
        target_w = int(width) if width else max(1, self.width())
        target_h = int(height) if height else max(1, self.height())
        dpr = max(1.0, float(self.devicePixelRatioF()))
        pixel_w = max(1, int(round(target_w * dpr)))
        pixel_h = max(1, int(round(target_h * dpr)))
        image = QImage(pixel_w, pixel_h, QImage.Format.Format_ARGB32)
        image.setDevicePixelRatio(dpr)
        image.fill(self._background)
        painter = QPainter(image)
        try:
            self._paint_to_painter(painter, target_w, target_h)
        finally:
            painter.end()
        return image.save(str(path))
