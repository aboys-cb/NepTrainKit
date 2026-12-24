#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Pure-Qt QPainter backend for distribution inspector plotting."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PySide6.QtCore import QCoreApplication, QPointF, QRectF, QSize, Qt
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
    QPixmap,
)
from PySide6.QtWidgets import QWidget

from NepTrainKit import palette
from NepTrainKit.ui.canvas.base.distribution import DistributionPlotBase
from NepTrainKit.ui.canvas.qpainter.curve import _format_tick, _numeric_ticks


def _tr(text: str) -> str:
    return QCoreApplication.translate("DistributionPlot", text)


@dataclass
class _SeriesRenderData:
    key: str
    name: str
    color: tuple[int, int, int]
    hist: np.ndarray
    curve_x: np.ndarray
    curve_y: np.ndarray


class _DistributionCanvas(QWidget):
    """Pure QPainter widget for histograms, curves, selection highlights and hover."""

    def __init__(self, adapter: QPainterDistributionPlot, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._adapter = adapter
        self._background = QColor(palette.PLOT_BACKGROUND)
        colors = self.palette()
        colors.setColor(QPalette.ColorRole.Window, self._background)
        self.setPalette(colors)
        self.setAutoFillBackground(True)
        self.setMinimumHeight(220)
        self.setMouseTracking(True)

        self._title: str = ""
        self._xlabel: str = ""
        self._ylabel: str = ""
        self._lo: float = 0.0
        self._hi: float = 1.0
        self._bins: int = 0
        self._series_list: list[_SeriesRenderData] = []
        self._multi_series: bool = False
        self._bar_mode: str = "overlay"  # "overlay" | "grouped" | "stacked"

        self._x_min: float = 0.0
        self._x_max: float = 1.0
        self._y_min: float = 0.0
        self._y_max: float = 1.0
        self._default_x: tuple[float, float] = (0.0, 1.0)
        self._default_y: tuple[float, float] = (0.0, 1.0)

        self._selected_bins: set[int] = set()
        self._selected_range: tuple[float, float] | None = None
        self._hover_bin: int | None = None
        self._hover_pos: QPointF | None = None

        # Drag state
        self._press_pos: QPointF | None = None
        self._drag_kind: str | None = None  # "pan" | "range"
        self._pan_start_range: tuple[float, float, float, float] | None = None
        self._range_anchor_x: float = 0.0
        self._right_press_pos: QPointF | None = None

    def sizeHint(self) -> QSize:
        return QSize(560, 280)

    def clear_content(self) -> None:
        self._title = ""
        self._xlabel = ""
        self._ylabel = ""
        self._lo = 0.0
        self._hi = 1.0
        self._bins = 0
        self._series_list = []
        self._multi_series = False
        self._selected_bins.clear()
        self._selected_range = None
        self._hover_bin = None
        self._hover_pos = None
        self._x_min, self._x_max = 0.0, 1.0
        self._y_min, self._y_max = 0.0, 1.0
        self._default_x = (0.0, 1.0)
        self._default_y = (0.0, 1.0)
        self.update()

    def set_content(
        self,
        *,
        title: str,
        xlabel: str,
        ylabel: str,
        lo: float,
        hi: float,
        bins: int,
        series_list: list[_SeriesRenderData],
        multi_series: bool,
    ) -> None:
        self._title = title
        self._xlabel = xlabel
        self._ylabel = ylabel
        self._lo = lo
        self._hi = hi
        self._bins = bins
        self._series_list = series_list
        self._multi_series = multi_series
        self._selected_bins.clear()
        self._selected_range = None
        self._hover_bin = None
        self._hover_pos = None
        self._recompute_default_range()
        self.reset_view()

    def set_bar_mode(self, mode: str) -> None:
        normalized = str(mode or "overlay").strip().lower()
        if normalized not in ("overlay", "grouped", "stacked"):
            normalized = "overlay"
        self._bar_mode = normalized
        if self._series_list:
            self._recompute_default_range()
            self.reset_view()
        else:
            self.update()

    def _recompute_default_range(self) -> None:
        if self._bins <= 0 or not self._series_list or self._hi <= self._lo:
            self._default_x = (0.0, 1.0)
            self._default_y = (0.0, 1.0)
            return
        span = self._hi - self._lo
        pad = span * 0.02
        self._default_x = (self._lo - pad, self._hi + pad)

        ymax = 0.0
        if self._multi_series and self._bar_mode == "stacked":
            stacked = np.zeros(self._bins, dtype=np.float64)
            for item in self._series_list:
                stacked += np.maximum(0.0, np.nan_to_num(item.hist, nan=0.0))
            ymax = float(np.max(stacked)) if stacked.size else 0.0
            for item in self._series_list:
                if item.curve_y.size:
                    finite_cy = item.curve_y[np.isfinite(item.curve_y)]
                    if finite_cy.size:
                        ymax = max(ymax, float(np.max(finite_cy)))
        else:
            for item in self._series_list:
                if item.hist.size:
                    finite_h = item.hist[np.isfinite(item.hist)]
                    if finite_h.size:
                        ymax = max(ymax, float(np.max(finite_h)))
                if item.curve_y.size:
                    finite_cy = item.curve_y[np.isfinite(item.curve_y)]
                    if finite_cy.size:
                        ymax = max(ymax, float(np.max(finite_cy)))
        self._default_y = (0.0, max(1.0, ymax * 1.12))

    def reset_view(self) -> None:
        self._x_min, self._x_max = self._default_x
        self._y_min, self._y_max = self._default_y
        self.update()

    def set_selected_bins(self, indices: set[int]) -> None:
        if self._bins > 0:
            self._selected_bins = {int(i) for i in indices if 0 <= int(i) < self._bins}
        else:
            self._selected_bins = set()
        self.update()

    def set_selected_range(self, span: tuple[float, float] | None) -> list[int]:
        if span is None:
            self._selected_range = None
            self._selected_bins.clear()
            self.update()
            return []
        lo, hi = float(span[0]), float(span[1])
        if lo > hi:
            lo, hi = hi, lo
        self._selected_range = (lo, hi)
        selected = self._bins_in_range(lo, hi)
        self._selected_bins = set(selected)
        self.update()
        return selected

    def _bins_in_range(self, r_lo: float, r_hi: float) -> list[int]:
        if self._bins <= 0 or self._hi <= self._lo:
            return []
        edges = np.linspace(self._lo, self._hi, self._bins + 1, dtype=np.float64)
        lefts = edges[:-1]
        rights = edges[1:]
        mask = (rights >= r_lo) & (lefts <= r_hi)
        return [int(i) for i in np.flatnonzero(mask)]

    # -- Layout & coordinate helpers -----------------------------------------

    def _title_font(self) -> QFont:
        font = QFont(self.font())
        font.setPixelSize(12)
        font.setWeight(QFont.Weight.DemiBold)
        return font

    def _legend_font(self) -> QFont:
        font = QFont(self.font())
        font.setPixelSize(11)
        font.setBold(True)
        return font

    def _tick_font(self) -> QFont:
        font = QFont(self.font())
        font.setPixelSize(12)
        return font

    def _label_font(self) -> QFont:
        font = QFont(self.font())
        font.setPixelSize(13)
        return font

    def _compute_layout(self) -> dict[str, Any]:
        w = float(max(1, self.width()))
        h = float(max(1, self.height()))
        title_font = self._title_font()
        legend_font = self._legend_font()
        tick_font = self._tick_font()
        label_font = self._label_font()
        title_fm = QFontMetrics(title_font)
        legend_fm = QFontMetrics(legend_font)
        tick_fm = QFontMetrics(tick_font)
        label_fm = QFontMetrics(label_font)

        legend_h = float(legend_fm.height() + 6) if (self._multi_series and self._series_list) else 0.0
        title_h = float(title_fm.height() + 6) if self._title else 0.0
        top_margin = max(10.0, legend_h + title_h + 4.0)

        x_tick_h = float(tick_fm.height() + 8)
        x_label_h = float(label_fm.height() + 4) if self._xlabel else 0.0
        bottom_margin = x_tick_h + x_label_h + 4.0

        plot_h = max(16.0, h - top_margin - bottom_margin)
        y_ticks = _numeric_ticks(self._y_min, self._y_max, plot_h, 42.0)
        max_y_tick_w = max((tick_fm.horizontalAdvance(text) for _, text in y_ticks), default=28)
        y_label_w = float(label_fm.height() + 6) if self._ylabel else 0.0
        left_margin = min(w * 0.45, max(54.0, y_label_w + max_y_tick_w + 12.0))
        right_margin = 14.0

        plot_w = max(16.0, w - left_margin - right_margin)
        plot_rect = QRectF(left_margin, top_margin, plot_w, plot_h)

        x_gap = max(
            60.0,
            float(tick_fm.horizontalAdvance(_format_tick(self._x_min, self._x_max - self._x_min)) + 18),
            float(tick_fm.horizontalAdvance(_format_tick(self._x_max, self._x_max - self._x_min)) + 18),
        )
        x_ticks = _numeric_ticks(self._x_min, self._x_max, plot_w, x_gap)
        return {
            "plot_rect": plot_rect,
            "legend_h": legend_h,
            "title_h": title_h,
            "y_label_w": y_label_w,
            "x_tick_h": x_tick_h,
            "x_label_h": x_label_h,
            "x_ticks": x_ticks,
            "y_ticks": y_ticks,
            "title_font": title_font,
            "legend_font": legend_font,
            "tick_font": tick_font,
            "label_font": label_font,
        }

    def _data_to_pixel(self, x: float, y: float, plot_rect: QRectF) -> QPointF:
        x_span = self._x_max - self._x_min or 1.0
        y_span = self._y_max - self._y_min or 1.0
        px = plot_rect.left() + (x - self._x_min) / x_span * plot_rect.width()
        py = plot_rect.bottom() - (y - self._y_min) / y_span * plot_rect.height()
        return QPointF(px, py)

    def _pixel_to_data(self, px: float, py: float, plot_rect: QRectF) -> QPointF:
        w = max(1.0, plot_rect.width())
        h = max(1.0, plot_rect.height())
        x = self._x_min + (px - plot_rect.left()) / w * (self._x_max - self._x_min)
        y = self._y_min + (plot_rect.bottom() - py) / h * (self._y_max - self._y_min)
        return QPointF(x, y)

    def _bin_at_x(self, x: float) -> int | None:
        if self._bins <= 0 or self._hi <= self._lo:
            return None
        width = (self._hi - self._lo) / float(self._bins)
        if x < self._lo - 0.5 * width or x > self._hi + 0.5 * width:
            return None
        edges = np.linspace(self._lo, self._hi, self._bins + 1, dtype=np.float64)
        idx = int(np.searchsorted(edges, x, side="right") - 1)
        return int(np.clip(idx, 0, self._bins - 1))

    # -- Painting ------------------------------------------------------------

    def paintEvent(self, _event: Any) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        painter.fillRect(self.rect(), self._background)

        layout = self._compute_layout()
        plot_rect: QRectF = layout["plot_rect"]
        x_ticks: list[tuple[float, str]] = layout["x_ticks"]
        y_ticks: list[tuple[float, str]] = layout["y_ticks"]

        # Legend row (multi-series)
        y_cursor = 2.0
        if self._multi_series and self._series_list:
            painter.save()
            painter.setFont(layout["legend_font"])
            fm = QFontMetrics(layout["legend_font"])
            x = 8.0
            for item in self._series_list:
                r, g, b = item.color
                painter.setPen(QColor(r, g, b))
                text = f"■ {item.name}"
                tw = fm.horizontalAdvance(text) + 12.0
                if x + tw > self.width() - 8.0 and x > 8.0:
                    break
                painter.drawText(
                    QRectF(x, y_cursor, tw, layout["legend_h"]),
                    int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
                    text,
                )
                x += tw
            painter.restore()
            y_cursor += layout["legend_h"]

        # Title
        if self._title:
            painter.save()
            painter.setFont(layout["title_font"])
            painter.setPen(QColor(palette.PLOT_TITLE))
            title_rect = QRectF(plot_rect.left(), y_cursor, plot_rect.width(), layout["title_h"])
            fm = QFontMetrics(layout["title_font"])
            elided = fm.elidedText(self._title, Qt.TextElideMode.ElideRight, int(max(20.0, plot_rect.width())))
            painter.drawText(title_rect, int(Qt.AlignmentFlag.AlignCenter), elided)
            painter.restore()

        # Grid
        grid_color = QColor(palette.PLOT_AXIS)
        grid_color.setAlpha(45)
        grid_pen = QPen(grid_color, 1.0)
        grid_pen.setCosmetic(True)
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        painter.setPen(grid_pen)
        for val, _ in x_ticks:
            px = self._data_to_pixel(val, self._y_min, plot_rect).x()
            if plot_rect.left() <= px <= plot_rect.right():
                painter.drawLine(QPointF(px, plot_rect.top()), QPointF(px, plot_rect.bottom()))
        for val, _ in y_ticks:
            py = self._data_to_pixel(self._x_min, val, plot_rect).y()
            if plot_rect.top() <= py <= plot_rect.bottom():
                painter.drawLine(QPointF(plot_rect.left(), py), QPointF(plot_rect.right(), py))
        painter.restore()

        # Clipped histogram & curve region
        painter.save()
        painter.setClipRect(plot_rect)
        if self._bins > 0 and self._series_list and self._hi > self._lo:
            self._paint_range_overlay(painter, plot_rect)
            self._paint_bars(painter, plot_rect)
            self._paint_curves(painter, plot_rect)
        painter.restore()

        # Axes & ticks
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
        for val, text in y_ticks:
            py = self._data_to_pixel(self._x_min, val, plot_rect).y()
            if not (plot_rect.top() - 1 <= py <= plot_rect.bottom() + 1):
                continue
            painter.setPen(axis_pen)
            painter.drawLine(QPointF(plot_rect.left() - 4.0, py), QPointF(plot_rect.left(), py))
            painter.setPen(QColor(palette.TEXT_PRIMARY))
            th = float(tick_fm.height())
            y_top = min(max(plot_rect.top(), py - th * 0.5), plot_rect.bottom() - th)
            rect = QRectF(layout["y_label_w"] + 2.0, y_top, max(8.0, plot_rect.left() - layout["y_label_w"] - 8.0), th)
            painter.drawText(rect, int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter), text)

        for val, text in x_ticks:
            px = self._data_to_pixel(val, self._y_min, plot_rect).x()
            if not (plot_rect.left() - 1 <= px <= plot_rect.right() + 1):
                continue
            painter.setPen(axis_pen)
            painter.drawLine(QPointF(px, plot_rect.bottom()), QPointF(px, plot_rect.bottom() + 4.0))
            painter.setPen(QColor(palette.TEXT_PRIMARY))
            tw = float(tick_fm.horizontalAdvance(text) + 4)
            x_left = min(max(0.0, px - tw * 0.5), max(0.0, float(self.width()) - tw))
            rect = QRectF(x_left, plot_rect.bottom() + 5.0, tw, float(tick_fm.height()))
            painter.drawText(rect, int(Qt.AlignmentFlag.AlignCenter), text)

        # Axis labels
        painter.setFont(layout["label_font"])
        painter.setPen(QColor(palette.TEXT_PRIMARY))
        if self._xlabel:
            x_rect = QRectF(plot_rect.left(), plot_rect.bottom() + layout["x_tick_h"], plot_rect.width(), layout["x_label_h"])
            painter.drawText(x_rect, int(Qt.AlignmentFlag.AlignCenter), self._xlabel)
        if self._ylabel:
            painter.save()
            painter.translate(layout["y_label_w"] * 0.5 + 1.0, plot_rect.center().y())
            painter.rotate(-90.0)
            y_rect = QRectF(-plot_rect.height() * 0.5, -layout["y_label_w"] * 0.5, plot_rect.height(), layout["y_label_w"])
            painter.drawText(y_rect, int(Qt.AlignmentFlag.AlignCenter), self._ylabel)
            painter.restore()

        # Hover readout overlay
        if self._hover_bin is not None and self._hover_pos is not None and self._bins > 0 and self._series_list:
            self._paint_hover_tooltip(painter, plot_rect)

        painter.end()

    def _paint_range_overlay(self, painter: QPainter, plot_rect: QRectF) -> None:
        if self._selected_range is None:
            return
        r_lo, r_hi = self._selected_range
        px0 = self._data_to_pixel(r_lo, self._y_min, plot_rect).x()
        px1 = self._data_to_pixel(r_hi, self._y_min, plot_rect).x()
        left_x, right_x = (px0, px1) if px0 <= px1 else (px1, px0)
        band = QRectF(left_x, plot_rect.top(), max(1.0, right_x - left_x), plot_rect.height())
        fill = QColor(palette.PLOT_SELECTED)
        fill.setAlpha(36)
        painter.fillRect(band, fill)
        edge_pen = QPen(QColor(palette.PLOT_SELECTED), 1.4, Qt.PenStyle.DashLine)
        edge_pen.setCosmetic(True)
        painter.setPen(edge_pen)
        painter.drawLine(QPointF(left_x, plot_rect.top()), QPointF(left_x, plot_rect.bottom()))
        painter.drawLine(QPointF(right_x, plot_rect.top()), QPointF(right_x, plot_rect.bottom()))

    def _paint_bars(self, painter: QPainter, plot_rect: QRectF) -> None:
        bin_w = (self._hi - self._lo) / float(self._bins)
        y_zero_px = self._data_to_pixel(self._lo, 0.0, plot_rect).y()
        sel_color = QColor(palette.PLOT_SELECTED)

        n_series = len(self._series_list)
        if self._multi_series and self._bar_mode == "stacked" and n_series > 1:
            cumulative = np.zeros(self._bins, dtype=np.float64)
            for item in self._series_list:
                r, g, b = item.color
                base_fill = QColor(r, g, b, 130)
                base_pen = QPen(QColor(r, g, b), 0.8)
                base_pen.setCosmetic(True)
                for idx in range(self._bins):
                    val = float(item.hist[idx]) if idx < item.hist.size and isfinite(item.hist[idx]) else 0.0
                    if val <= 0.0:
                        continue
                    y0 = cumulative[idx]
                    y1 = y0 + val
                    cumulative[idx] = y1
                    x0 = self._lo + (idx + 0.06) * bin_w
                    x1 = self._lo + (idx + 0.94) * bin_w
                    p0 = self._data_to_pixel(x0, y1, plot_rect)
                    p1 = self._data_to_pixel(x1, y0, plot_rect)
                    rect = QRectF(p0.x(), p0.y(), max(1.0, p1.x() - p0.x()), max(0.0, p1.y() - p0.y()))
                    self._draw_bar_rect(painter, rect, idx, base_fill, base_pen, sel_color)
            return

        if self._multi_series and self._bar_mode == "grouped" and n_series > 1:
            inner_w = bin_w * 0.86
            sub_w = inner_w / float(n_series)
            offset_start = bin_w * 0.07
            for s_idx, item in enumerate(self._series_list):
                r, g, b = item.color
                base_fill = QColor(r, g, b, 150)
                base_pen = QPen(QColor(r, g, b), 0.8)
                base_pen.setCosmetic(True)
                for idx in range(self._bins):
                    val = float(item.hist[idx]) if idx < item.hist.size and isfinite(item.hist[idx]) else 0.0
                    if val <= 0.0:
                        continue
                    x0 = self._lo + idx * bin_w + offset_start + s_idx * sub_w
                    x1 = x0 + sub_w * 0.92
                    p0 = self._data_to_pixel(x0, val, plot_rect)
                    p1 = self._data_to_pixel(x1, 0.0, plot_rect)
                    rect = QRectF(p0.x(), p0.y(), max(1.0, p1.x() - p0.x()), max(0.0, y_zero_px - p0.y()))
                    self._draw_bar_rect(painter, rect, idx, base_fill, base_pen, sel_color)
            return

        # Single series or multi-series overlay
        alpha = 65 if self._multi_series else 120
        width_ratio = 0.85 if self._multi_series else 0.90
        half_gap = 0.5 * (1.0 - width_ratio)
        for item in self._series_list:
            r, g, b = item.color
            base_fill = QColor(r, g, b, alpha)
            base_pen = QPen(QColor(r, g, b), 0.7 if self._multi_series else 1.0)
            base_pen.setCosmetic(True)
            for idx in range(self._bins):
                val = float(item.hist[idx]) if idx < item.hist.size and isfinite(item.hist[idx]) else 0.0
                if val <= 0.0:
                    continue
                x0 = self._lo + (idx + half_gap) * bin_w
                x1 = self._lo + (idx + 1.0 - half_gap) * bin_w
                p0 = self._data_to_pixel(x0, val, plot_rect)
                p1 = self._data_to_pixel(x1, 0.0, plot_rect)
                rect = QRectF(p0.x(), p0.y(), max(1.0, p1.x() - p0.x()), max(0.0, y_zero_px - p0.y()))
                self._draw_bar_rect(painter, rect, idx, base_fill, base_pen, sel_color)

    def _draw_bar_rect(
        self,
        painter: QPainter,
        rect: QRectF,
        bin_index: int,
        base_fill: QColor,
        base_pen: QPen,
        sel_color: QColor,
    ) -> None:
        if bin_index in self._selected_bins:
            fill = QColor(sel_color)
            fill.setAlpha(155)
            pen = QPen(sel_color, 1.5)
            pen.setCosmetic(True)
        elif bin_index == self._hover_bin:
            fill = QColor(base_fill)
            fill.setAlpha(min(220, fill.alpha() + 65))
            pen = QPen(base_pen.color(), 1.4)
            pen.setCosmetic(True)
        else:
            fill = base_fill
            pen = base_pen
        painter.setBrush(QBrush(fill))
        painter.setPen(pen)
        painter.drawRect(rect)

    def _paint_curves(self, painter: QPainter, plot_rect: QRectF) -> None:
        bin_w = (self._hi - self._lo) / float(self._bins)
        centers = self._lo + (np.arange(self._bins, dtype=np.float64) + 0.5) * bin_w
        for item in self._series_list:
            if item.curve_x.size >= 2 and item.curve_x.size == item.curve_y.size:
                xs, ys = item.curve_x, item.curve_y
                color = QColor(*item.color) if self._multi_series else QColor(220, 20, 60)
                width = 2.0
            elif self._multi_series and item.hist.size == self._bins and self._bar_mode == "overlay":
                xs, ys = centers, item.hist
                color = QColor(*item.color)
                width = 1.5
            else:
                continue

            pen = QPen(color, width)
            pen.setCosmetic(True)
            painter.save()
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            path = QPainterPath()
            started = False
            for x_val, y_val in zip(xs, ys):
                if not (isfinite(x_val) and isfinite(y_val)):
                    started = False
                    continue
                pt = self._data_to_pixel(float(x_val), float(y_val), plot_rect)
                if not started:
                    path.moveTo(pt)
                    started = True
                else:
                    path.lineTo(pt)
            painter.drawPath(path)
            painter.restore()

    def _paint_hover_tooltip(self, painter: QPainter, plot_rect: QRectF) -> None:
        idx = self._hover_bin
        if idx is None or not (0 <= idx < self._bins):
            return
        bin_w = (self._hi - self._lo) / float(self._bins)
        edge_lo = self._lo + idx * bin_w
        edge_hi = edge_lo + bin_w
        lines = [f"[{edge_lo:.4g}, {edge_hi:.4g}]"]
        for item in self._series_list[:6]:
            count = float(item.hist[idx]) if idx < item.hist.size else 0.0
            if self._multi_series:
                lines.append(f"{item.name}: {count:.4g}")
            else:
                lines.append(f"{_tr('Count')}: {count:.4g}")
        font = QFont(self.font())
        font.setPixelSize(11)
        fm = QFontMetrics(font)
        pad_x, pad_y = 8.0, 5.0
        line_h = float(fm.height() + 2)
        box_w = max(fm.horizontalAdvance(line) for line in lines) + pad_x * 2
        box_h = line_h * len(lines) + pad_y * 2
        pos = self._hover_pos or plot_rect.center()
        x = pos.x() + 12.0
        y = pos.y() - box_h - 8.0
        if x + box_w > plot_rect.right():
            x = pos.x() - box_w - 12.0
        if y < plot_rect.top():
            y = pos.y() + 14.0
        x = max(4.0, min(x, float(self.width()) - box_w - 4.0))
        y = max(4.0, min(y, float(self.height()) - box_h - 4.0))
        box = QRectF(x, y, box_w, box_h)

        painter.save()
        painter.setFont(font)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(38, 50, 68, 232))
        painter.drawRoundedRect(box, 6.0, 6.0)
        painter.setPen(QColor(255, 255, 255))
        ty = y + pad_y
        for line in lines:
            painter.drawText(
                QRectF(x + pad_x, ty, box_w - pad_x * 2, line_h),
                int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
                line,
            )
            ty += line_h
        painter.restore()

    # -- Mouse & wheel interaction -------------------------------------------

    def mousePressEvent(self, event: Any) -> None:
        pos = event.position()
        plot_rect = self._compute_layout()["plot_rect"]
        if event.button() == Qt.MouseButton.LeftButton and plot_rect.contains(pos):
            self._press_pos = QPointF(pos)
            if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                self._drag_kind = "range"
                self._range_anchor_x = self._pixel_to_data(pos.x(), pos.y(), plot_rect).x()
                self._selected_range = (self._range_anchor_x, self._range_anchor_x)
            else:
                self._drag_kind = None
                self._pan_start_range = (self._x_min, self._x_max, self._y_min, self._y_max)
            event.accept()
            return
        if event.button() == Qt.MouseButton.RightButton and plot_rect.contains(pos):
            self._right_press_pos = QPointF(pos)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: Any) -> None:
        pos = event.position()
        plot_rect = self._compute_layout()["plot_rect"]
        if self._press_pos is not None and (event.buttons() & Qt.MouseButton.LeftButton):
            if self._drag_kind == "range":
                cur_x = self._pixel_to_data(pos.x(), pos.y(), plot_rect).x()
                self.set_selected_range((self._range_anchor_x, cur_x))
                event.accept()
                return
            if self._drag_kind is None and (pos - self._press_pos).manhattanLength() > 4.0:
                self._drag_kind = "pan"
            if self._drag_kind == "pan" and self._pan_start_range is not None:
                x0, x1, y0, y1 = self._pan_start_range
                dx = (pos.x() - self._press_pos.x()) / max(1.0, plot_rect.width()) * (x1 - x0)
                dy = (pos.y() - self._press_pos.y()) / max(1.0, plot_rect.height()) * (y1 - y0)
                self._x_min, self._x_max = x0 - dx, x1 - dx
                self._y_min, self._y_max = y0 + dy, y1 + dy
                self.update()
                event.accept()
                return

        # Hover readout
        if plot_rect.contains(pos) and self._bins > 0 and self._series_list:
            data_pt = self._pixel_to_data(pos.x(), pos.y(), plot_rect)
            new_bin = self._bin_at_x(data_pt.x())
            self._hover_bin = new_bin
            self._hover_pos = QPointF(pos) if new_bin is not None else None
            self.update()
        elif self._hover_bin is not None:
            self._hover_bin = None
            self._hover_pos = None
            self.update()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: Any) -> None:
        pos = event.position()
        plot_rect = self._compute_layout()["plot_rect"]
        if event.button() == Qt.MouseButton.LeftButton and self._press_pos is not None:
            drag_kind = self._drag_kind
            self._press_pos = None
            self._drag_kind = None
            self._pan_start_range = None
            if drag_kind == "range" and self._selected_range is not None:
                lo, hi = self._selected_range
                selected = self.set_selected_range((lo, hi))
                self._adapter._notify_range_selected(lo, hi, selected)
            elif drag_kind is None and plot_rect.contains(pos):
                data_pt = self._pixel_to_data(pos.x(), pos.y(), plot_rect)
                self._adapter._handle_canvas_click(float(data_pt.x()))
            event.accept()
            return
        if event.button() == Qt.MouseButton.RightButton and self._right_press_pos is not None:
            delta = pos - self._right_press_pos
            self._right_press_pos = None
            if delta.manhattanLength() <= 6.0:
                self.reset_view()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event: Any) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.reset_view()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def leaveEvent(self, event: Any) -> None:
        if self._hover_bin is not None:
            self._hover_bin = None
            self._hover_pos = None
            self.update()
        super().leaveEvent(event)

    def wheelEvent(self, event: Any) -> None:
        delta = event.angleDelta().y() or event.pixelDelta().y()
        if delta == 0:
            event.ignore()
            return
        plot_rect = self._compute_layout()["plot_rect"]
        pos = event.position()
        scale = max(0.25, min(4.0, 1.02 ** (delta * -0.03)))
        cx = min(max(pos.x(), plot_rect.left()), plot_rect.right())
        cy = min(max(pos.y(), plot_rect.top()), plot_rect.bottom())
        anchor = self._pixel_to_data(cx, cy, plot_rect)
        self._x_min = anchor.x() - (anchor.x() - self._x_min) * scale
        self._x_max = anchor.x() + (self._x_max - anchor.x()) * scale
        self._y_min = max(0.0, anchor.y() - (anchor.y() - self._y_min) * scale)
        self._y_max = max(self._y_min + 1e-6, anchor.y() + (self._y_max - anchor.y()) * scale)
        self.update()
        event.accept()


class QPainterDistributionPlot(DistributionPlotBase):
    """Pure QPainter implementation of :class:`DistributionPlotBase`."""

    ALL_SERIES_KEY = "__all__"

    _SERIES_COLORS: list[tuple[int, int, int]] = [
        (37, 99, 235),   # blue - reference
        (22, 163, 74),   # green - prediction
        (220, 38, 38),   # red - error
        (147, 51, 234),  # purple
        (234, 179, 8),   # amber
        (20, 184, 166),  # teal
    ]

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__()
        self._canvas = _DistributionCanvas(self, parent)
        self._metric: dict[str, Any] | None = None
        self._series: dict[str, Any] | None = None
        self._range_select_callback: Callable[[float, float, list[int]], None] | None = None

    def widget(self) -> QWidget:
        return self._canvas

    def clear(self) -> None:
        self._metric = None
        self._series = None
        self._canvas.clear_content()

    def set_bar_mode(self, mode: str) -> None:
        """Set multi-series bar rendering mode: ``'overlay'``, ``'grouped'``, or ``'stacked'``."""
        self._canvas.set_bar_mode(mode)

    @property
    def bar_mode(self) -> str:
        return self._canvas._bar_mode

    def set_selected_bins(self, indices: list[int] | set[int] | tuple[int, ...]) -> None:
        self._canvas.set_selected_bins(set(indices))

    @property
    def selected_bins(self) -> set[int]:
        return set(self._canvas._selected_bins)

    def set_selected_range(self, span: tuple[float, float] | None) -> list[int]:
        return self._canvas.set_selected_range(span)

    @property
    def selected_range(self) -> tuple[float, float] | None:
        return self._canvas._selected_range

    def set_range_select_callback(self, callback: Callable[[float, float, list[int]], None] | None) -> None:
        self._range_select_callback = callback

    def set_payload(self, metric: dict[str, Any] | None, series: dict[str, Any] | None) -> None:
        self.clear()
        self._metric = metric
        self._series = series
        if not metric or not series:
            return

        series_key = str(series.get("series_key", "") or "")
        if series_key == self.ALL_SERIES_KEY:
            self._render_all_series(metric)
            return

        hist = np.asarray(series.get("hist", []) or [], dtype=np.float64).reshape(-1)
        bins = int(metric.get("bins", hist.size) or hist.size or 0)
        lo = float(metric.get("hist_left", 0.0) or 0.0)
        hi = float(metric.get("hist_right", 0.0) or 0.0)
        if bins <= 0 or hist.size == 0 or not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            return
        if hist.size != bins:
            hist = hist[:bins] if hist.size > bins else np.pad(hist, (0, bins - hist.size))

        curve_x = np.asarray(series.get("curve_x", []) or [], dtype=np.float64).reshape(-1)
        curve_y = np.asarray(series.get("curve_y", []) or [], dtype=np.float64).reshape(-1)
        if curve_x.size != curve_y.size or curve_x.size < 2:
            curve_x = np.empty(0, dtype=np.float64)
            curve_y = np.empty(0, dtype=np.float64)

        series_name = str(series.get("name", series.get("series_key", "")) or "")
        total = int(series.get("total", 0) or 0)
        mean = float(series.get("mean", 0.0) or 0.0)
        std = float(series.get("std", 0.0) or 0.0)
        title = _tr("{series} | N={total}, mean={mean:.4g}, std={std:.4g}").format(
            series=series_name, total=total, mean=mean, std=std
        )
        xlabel = self._format_xlabel(metric)
        ylabel = _tr("Count")

        render_item = _SeriesRenderData(
            key=series_key,
            name=series_name,
            color=self._SERIES_COLORS[0],
            hist=hist,
            curve_x=curve_x,
            curve_y=curve_y,
        )
        self._canvas.set_content(
            title=title,
            xlabel=xlabel,
            ylabel=ylabel,
            lo=lo,
            hi=hi,
            bins=bins,
            series_list=[render_item],
            multi_series=False,
        )

    def _render_all_series(self, metric: dict[str, Any]) -> None:
        series_items = list(metric.get("series", []) or [])
        if not series_items:
            return
        bins = int(metric.get("bins", 0) or 0)
        lo = float(metric.get("hist_left", 0.0) or 0.0)
        hi = float(metric.get("hist_right", 0.0) or 0.0)
        if bins <= 0 or not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            return

        rendered: list[_SeriesRenderData] = []
        total_n = 0
        for i, item in enumerate(series_items):
            s_key = str(item.get("series_key", f"s{i + 1}") or f"s{i + 1}")
            name = str(item.get("name", s_key) or s_key)
            rgb = self._SERIES_COLORS[i % len(self._SERIES_COLORS)]
            hist = np.asarray(item.get("hist", []) or [], dtype=np.float64).reshape(-1)
            if hist.size != bins:
                hist = hist[:bins] if hist.size > bins else np.pad(hist, (0, bins - hist.size))
            total_n += int(item.get("total", 0) or 0)
            curve_x = np.asarray(item.get("curve_x", []) or [], dtype=np.float64).reshape(-1)
            curve_y = np.asarray(item.get("curve_y", []) or [], dtype=np.float64).reshape(-1)
            if curve_x.size != curve_y.size or curve_x.size < 2:
                curve_x = np.empty(0, dtype=np.float64)
                curve_y = np.empty(0, dtype=np.float64)
            rendered.append(
                _SeriesRenderData(
                    key=s_key,
                    name=name,
                    color=rgb,
                    hist=hist,
                    curve_x=curve_x,
                    curve_y=curve_y,
                )
            )

        field = str(metric.get("field_label", metric.get("field_key", "")) or "")
        title_parts = []
        if field:
            title_parts.append(field)
        title_parts.append(_tr("Groups: {count}").format(count=len(series_items)))
        title_parts.append(f"N={total_n}")
        title = "  |  ".join(title_parts)

        self._canvas.set_content(
            title=title,
            xlabel=self._format_xlabel(metric),
            ylabel=_tr("Count"),
            lo=lo,
            hi=hi,
            bins=bins,
            series_list=rendered,
            multi_series=True,
        )

    @staticmethod
    def _format_xlabel(metric: dict[str, Any]) -> str:
        unit = str(metric.get("unit", "unknown") or "unknown")
        component = str(metric.get("component", "") or "")
        xlabel = component if component else _tr("value")
        if unit and unit != "unknown":
            xlabel = f"{xlabel} ({unit})"
        return xlabel

    def _handle_canvas_click(self, x: float) -> None:
        if self._metric is None or self._series is None:
            return
        clicked_bin = self._canvas._bin_at_x(x)
        if clicked_bin is not None:
            self._canvas._selected_range = None
            self._canvas.set_selected_bins({clicked_bin})
        self._emit_bin_click(self._metric, x)

    def _notify_range_selected(self, lo: float, hi: float, bin_indices: list[int]) -> None:
        if self._range_select_callback is not None:
            self._range_select_callback(lo, hi, list(bin_indices))

    def grab(self) -> QPixmap:
        """Capture the rendered distribution chart as a QPixmap."""
        return self._canvas.grab()

    def save(self, path: str | Path, width: int | None = None, height: int | None = None) -> bool:
        """Render the distribution chart onto a QImage and save it to *path*."""
        target_w = int(width) if width else max(1, self._canvas.width())
        target_h = int(height) if height else max(1, self._canvas.height())
        image = QImage(target_w, target_h, QImage.Format.Format_ARGB32)
        image.fill(self._canvas._background)
        if target_w != self._canvas.width() or target_h != self._canvas.height():
            old_size = self._canvas.size()
            self._canvas.resize(target_w, target_h)
            try:
                self._canvas.render(image)
            finally:
                self._canvas.resize(old_size)
        else:
            self._canvas.render(image)
        return image.save(str(path))
