"""Deterministic QPainter charts for Training Set Audit plot payloads."""
from __future__ import annotations

import csv
from collections.abc import Mapping, Sequence
from math import ceil, expm1, floor, isfinite, log10, log1p, sqrt
from numbers import Integral
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import QCoreApplication, QPoint, QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QImage, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import QWidget
from qfluentwidgets import (
    Action,
    FluentIcon,
    RoundMenu,
    TransparentDropDownToolButton,
)

from NepTrainKit import palette as _palette


_BACKGROUND = QColor(_palette.SURFACE)
_GRID = QColor("#EEF2F6")
_AXIS = QColor("#CBD5E1")
_TEXT = QColor(_palette.TEXT_PRIMARY)
_MUTED = QColor(_palette.TEXT_SECONDARY)
_TEAL = QColor(_palette.ACCENT)
_TEAL_DARK = QColor(_palette.ACCENT_PRESSED)
_ORANGE = QColor("#F59E0B")
_ORANGE_BORDER = QColor("#D97706")
_SELECTED_RING = QColor(_palette.PLOT_SELECTED)
_LIGHT_SEGMENT_IDS = frozenset({"low_moment", "no_spin", "sro_single_element", "unresolved"})


def _nice_int_ticks(max_value: float, max_steps: int = 4) -> tuple[float, tuple[int, ...]]:
    """Return ``(axis_max, unique_integer_ticks)`` with headroom so top labels never collide."""
    top = max(1, int(ceil(max_value)))
    if top <= max_steps:
        return float(top), tuple(range(top + 1))
    # Add ~15% headroom so the tallest bar leaves room for its numeric label above it.
    padded = max(top + 1, int(ceil(top * 1.15)))
    raw_step = max(1, int(ceil(padded / max_steps)))
    # Round step up to a clean 1/2/5 × 10^k multiple.
    mag = 1
    while raw_step > mag * 10:
        mag *= 10
    for mult in (1, 2, 5, 10):
        if mult * mag >= raw_step:
            step = mult * mag
            break
    else:
        step = raw_step
    axis_max = step * int(ceil(padded / step))
    ticks = tuple(range(0, axis_max + 1, step))
    return float(axis_max), ticks


SCATTER_PALETTE = (
    "#009FAA",  # primary teal
    "#3B6FB6",  # steel blue
    "#EA580C",  # vivid orange
    "#7C3AED",  # violet
    "#16A34A",  # emerald
    "#DB2777",  # rose
    "#CA8A04",  # ochre
    "#0891B2",  # cyan
    "#64748B",  # slate (overflow / Other)
)


def _nice_float_ticks(
    lo: float, hi: float, max_ticks: int = 5
) -> tuple[float, float, tuple[float, ...]]:
    """Return ``(axis_min, axis_max, nice_ticks)`` with clean padding for 2D scatter axes."""
    if not (isfinite(lo) and isfinite(hi)):
        return 0.0, 1.0, (0.0, 0.5, 1.0)
    if hi <= lo:
        pad = max(abs(lo) * 0.1, 0.5)
        lo, hi = lo - pad, hi + pad
    span = hi - lo
    raw_step = span / max(2, max_ticks - 1)
    if raw_step <= 0 or not isfinite(raw_step):
        return lo, hi, (lo, hi)
    mag = 10.0 ** floor(log10(raw_step))
    step = raw_step
    for mult in (1.0, 2.0, 2.5, 5.0, 10.0):
        if mult * mag >= raw_step:
            step = mult * mag
            break
    axis_min = floor((lo - 0.05 * span) / step) * step
    axis_max = ceil((hi + 0.05 * span) / step) * step
    if axis_max <= axis_min:
        axis_max = axis_min + step
    n_steps = max(1, min(10, int(round((axis_max - axis_min) / step))))
    ticks = tuple(axis_min + i * step for i in range(n_steps + 1))
    return axis_min, axis_max, ticks


def _format_float_tick(value: float, *, span: float | None = None) -> str:
    if abs(value) < 1.0e-12:
        return "0"
    if abs(value) >= 1000 or abs(value) < 0.01:
        return f"{value:.3g}"
    if span is not None and isfinite(span) and 0.5 <= span <= 20.0:
        return f"{value:.1f}".rstrip("0").rstrip(".")
    return f"{value:.3g}"
_PHASE_COLORS = {
    "fcc": QColor("#159A9C"),
    "bcc": QColor("#3B6FB6"),
    "hcp": QColor("#E8871E"),
    "diamond": QColor("#546E7A"),
    "l10": QColor("#9C6ADE"),
    "l12": QColor("#775DA6"),
    "b1": QColor("#00897B"),
    "b2": QColor("#4169A1"),
    "b3": QColor("#26A69A"),
    "b4": QColor("#D9822B"),
    "fluorite": QColor("#00ACC1"),
    "nias": QColor("#8D6E63"),
    "d03": QColor("#5C6BC0"),
    "l21": QColor("#AB47BC"),
    "c1b": QColor("#EC407A"),
    "d019": QColor("#FF7043"),
    "c14": QColor("#2E8B57"),
    "c15": QColor("#B44C6C"),
    "mixed": QColor("#C08A3E"),
    "unresolved": QColor("#89969A"),
    "fm": QColor("#D1495B"),
    "afm": QColor("#3B6FB6"),
    "afm_layered": QColor("#5B8CD0"),
    "afm_double_layered": QColor("#244B7E"),
    "ferrimagnetic": QColor("#A15C9B"),
    "spin_spiral": QColor("#E8871E"),
    "noncollinear": QColor("#159A9C"),
    "collinear_mixed": QColor("#7B6D3D"),
    "spin_disordered": QColor("#89969A"),
    "pm_like": QColor("#8A6A16"),
    "low_moment": QColor("#C8D0D2"),
    "no_spin": QColor("#E2E8EA"),
    "sro_ordered": QColor("#2A7B88"),
    "sro_random": QColor("#7D8E95"),
    "sro_clustered": QColor("#D1663E"),
    "sro_single_element": QColor("#DCE4E6"),
}
_EVIDENCE_COLORS = {
    "strong": QColor("#159A9C"),
    "mixed": QColor("#E8871E"),
    "unresolved": QColor("#89969A"),
}


class AuditChartWidget(QWidget):
    """Render one normalized audit plot and emit clicked structure groups."""

    selectedGroupSignal = Signal(list)
    plotChangedSignal = Signal(bool)
    exportImageRequested = Signal()
    exportDataRequested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._plot: dict[str, Any] | None = None
        self._raw_plot: Mapping[str, Any] | None = None
        self._normalized_plot_cache: dict[int, tuple[Mapping[str, Any], dict[str, Any]]] = {}
        self._bar_rects: list[tuple[QRectF, list[int] | None]] = []
        self._bar_tooltips: list[str] = []
        self._focused_bar_index = 0
        self._selected_bar_index: int | None = None
        self._hovered_bar_index: int | None = None
        self._export_rendering = False
        self._hide_inline_title = False
        self._highlight_group_id = ""
        self._scatter_plot_rect = QRectF()
        self._scatter_bounds: tuple[float, float, float, float, bool] = (0.0, 1.0, 0.0, 1.0, False)
        self._brush_origin: QPointF | None = None
        self._brush_rect = QRectF()
        self._selected_brush_rect = QRectF()
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName(self.tr("Training-set audit chart"))
        self.setMinimumHeight(180)
        self.export_button = TransparentDropDownToolButton(
            FluentIcon.IMAGE_EXPORT, self
        )
        self.export_button.setFixedSize(32, 32)
        self.export_button.setToolTip(
            QCoreApplication.translate(
                "TrainingSetAuditWidget",
                "Export the current chart or its plotting data",
            )
        )
        self.export_button.setAccessibleName(
            QCoreApplication.translate(
                "TrainingSetAuditWidget", "Export current chart"
            )
        )
        export_menu = RoundMenu(parent=self.export_button)
        export_image_action = Action(
            FluentIcon.IMAGE_EXPORT,
            QCoreApplication.translate(
                "TrainingSetAuditWidget", "Export image…"
            ),
            self.export_button,
        )
        export_image_action.triggered.connect(self.exportImageRequested)
        export_data_action = Action(
            FluentIcon.DOCUMENT,
            QCoreApplication.translate(
                "TrainingSetAuditWidget", "Export plotting data…"
            ),
            self.export_button,
        )
        export_data_action.triggered.connect(self.exportDataRequested)
        export_menu.addAction(export_image_action)
        export_menu.addAction(export_data_action)
        self.export_button.setMenu(export_menu)
        self.export_button.setEnabled(False)
        self.plotChangedSignal.connect(self.export_button.setEnabled)
        self._position_export_button()

    @property
    def plot_id(self) -> str:
        return "" if self._plot is None else self._plot["id"]

    @property
    def has_data(self) -> bool:
        return self._plot is not None

    @property
    def empty_state_text(self) -> str:
        return self.tr("No numeric distribution available")

    def set_hide_inline_title(self, hidden: bool) -> None:
        """Hide on-screen chart title when parent card already shows it (PNG export still draws it)."""
        flag = bool(hidden)
        if flag != self._hide_inline_title:
            self._hide_inline_title = flag
            self.update()

    def sizeHint(self) -> QSize:
        return QSize(640, 260)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._position_export_button()

    def _position_export_button(self) -> None:
        self.export_button.move(max(0, self.width() - 40), 4)
        self.export_button.raise_()

    def set_plot(self, plot: Mapping[str, Any] | None) -> None:
        """Normalize and render one plot payload emitted by an audit dimension."""
        cached = self._normalized_plot_cache.get(id(plot)) if isinstance(plot, Mapping) else None
        if cached is not None and cached[0] is plot:
            self._plot = cached[1]
        else:
            self._plot = self._normalize_plot(plot)
            if self._plot is not None and isinstance(plot, Mapping):
                if len(self._normalized_plot_cache) >= 32:
                    self._normalized_plot_cache.clear()
                self._normalized_plot_cache[id(plot)] = (plot, self._plot)
        self._raw_plot = plot
        self._bar_rects = []
        self._bar_tooltips = []
        self._focused_bar_index = 0
        self._selected_bar_index = None
        self._hovered_bar_index = None
        self._brush_origin = None
        self._brush_rect = QRectF()
        self._selected_brush_rect = QRectF()
        self.update()
        self.plotChangedSignal.emit(self.has_data)

    def clear(self) -> None:
        """Discard the current plot and render the empty state."""
        self._plot = None
        self._raw_plot = None
        self._normalized_plot_cache.clear()
        self._bar_rects = []
        self._bar_tooltips = []
        self._focused_bar_index = 0
        self._selected_bar_index = None
        self._hovered_bar_index = None
        self._highlight_group_id = ""
        self._brush_origin = None
        self._brush_rect = QRectF()
        self._selected_brush_rect = QRectF()
        self.update()
        self.plotChangedSignal.emit(False)

    def set_highlight_group(self, group_id: str) -> None:
        """Visually spotlight one group in a 2D scatter plot (empty string restores all)."""
        normalized = str(group_id or "")
        if normalized == self._highlight_group_id:
            return
        self._highlight_group_id = normalized
        if self._plot is not None and self._plot.get("kind") == "scatter_2d":
            self.update()

    def save_png(self, path: str | Path, *, scale: float = 2.0) -> None:
        """Render the current chart to a high-resolution PNG file."""
        if self._plot is None:
            raise ValueError("No audit chart data is available for export.")
        if not isfinite(scale) or scale <= 0:
            raise ValueError("PNG export scale must be a positive finite number.")
        pixel_width = max(1, int(round(self.width() * scale)))
        pixel_height = max(1, int(round(self.height() * scale)))
        image = QImage(
            pixel_width,
            pixel_height,
            QImage.Format.Format_ARGB32_Premultiplied,
        )
        image.setDevicePixelRatio(scale)
        image.fill(_BACKGROUND)
        painter = QPainter(image)
        export_button_visible = self.export_button.isVisible()
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            self._export_rendering = True
            self.export_button.hide()
            self.render(painter, QPoint())
        finally:
            self.export_button.setVisible(export_button_visible)
            self._export_rendering = False
            painter.end()
        target = Path(path)
        if not image.save(str(target), "PNG"):
            raise OSError(f"Failed to save audit chart image to {target}")

    def write_csv(self, path: str | Path) -> None:
        """Write the current chart's plotting values as a tidy UTF-8 CSV file."""
        if self._plot is None:
            raise ValueError("No audit chart data is available for export.")
        columns, rows = self._csv_table()
        with Path(path).open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(columns)
            writer.writerows(rows)

    @staticmethod
    def _export_number(value: float) -> str:
        return str(int(value)) if float(value).is_integer() else f"{value:.17g}"

    def _csv_table(self) -> tuple[tuple[str, ...], tuple[tuple[str, ...], ...]]:
        plot = self._plot
        if plot is None:
            raise ValueError("No audit chart data is available for export.")
        kind = plot["kind"]
        common_columns = ("plot_id", "plot_kind", "title", "x_axis", "y_axis")
        common = (
            plot["id"],
            kind,
            plot["title"],
            plot["x_label"],
            plot["y_label"],
        )
        rows: list[tuple[str, ...]] = []

        if kind == "histogram":
            columns = common_columns + (
                "bin_index", "bin_left", "bin_right", "bin_label", "count", "low_frequency"
            )
            labels = plot.get("bin_labels", ())
            for index, count in enumerate(plot["counts"]):
                left = plot["bin_edges"][index]
                right = plot["bin_edges"][index + 1]
                label = labels[index] if index < len(labels) else f"{left:g}–{right:g}"
                rows.append(
                    common
                    + (
                        str(index),
                        self._export_number(left),
                        self._export_number(right),
                        label,
                        self._export_number(count),
                        "true" if index in plot["highlighted_bins"] else "false",
                    )
                )
        elif kind == "categorical_bars":
            columns = common_columns + (
                "category_index", "category_id", "category", "count", "low_frequency"
            )
            bar_ids = plot.get("bar_ids", ())
            for index, (label, count) in enumerate(zip(plot["labels"], plot["counts"])):
                rows.append(
                    common
                    + (
                        str(index),
                        bar_ids[index] if index < len(bar_ids) else "",
                        label,
                        self._export_number(count),
                        "true" if index in plot["highlighted_bins"] else "false",
                    )
                )
        elif kind == "composition_stems":
            columns = common_columns + (
                "point_index", "x_value", "label", "count", "target_point", "low_frequency"
            )
            targets = plot["target_points"]
            for index, (x_value, label, count) in enumerate(
                zip(plot["x_values"], plot["labels"], plot["counts"])
            ):
                rows.append(
                    common
                    + (
                        str(index),
                        self._export_number(x_value),
                        label,
                        self._export_number(count),
                        "true" if any(abs(x_value - target) <= 1.0e-12 for target in targets) else "false",
                        "true" if index in plot["highlighted_bins"] else "false",
                    )
                )
        elif kind == "composition_phase_stacks":
            columns = common_columns + (
                "point_index", "x_value", "label", "series_id", "series_label", "count", "total", "share"
            )
            for series in plot["series"]:
                for index, (x_value, label, count, total) in enumerate(
                    zip(plot["x_values"], plot["labels"], series["counts"], plot["counts"])
                ):
                    rows.append(
                        common
                        + (
                            str(index),
                            self._export_number(x_value),
                            label,
                            series["id"],
                            series["label"],
                            self._export_number(count),
                            self._export_number(total),
                            self._export_number(count / total if total else 0.0),
                        )
                    )
        elif kind == "scatter_2d":
            columns = common_columns + ("group_id", "group_label", "frame_index", "x", "y")
            for grp in plot["groups"]:
                for idx, x_val, y_val in zip(grp["indices"].tolist(), grp["x"].tolist(), grp["y"].tolist()):
                    rows.append(
                        common
                        + (
                            grp["id"],
                            grp["label"],
                            str(int(idx)),
                            self._export_number(float(x_val)),
                            self._export_number(float(y_val)),
                        )
                    )
        elif kind == "ternary_composition":
            el_a, el_b, el_c = plot["elements"]
            columns = common_columns + ("label", f"frac_{el_a}", f"frac_{el_b}", f"frac_{el_c}", "count")
            for pt in plot["points"]:
                fa, fb, fc = pt["fractions"]
                rows.append(
                    common
                    + (
                        pt["label"],
                        self._export_number(fa),
                        self._export_number(fb),
                        self._export_number(fc),
                        str(int(pt["count"])),
                    )
                )
        else:
            columns = common_columns + (
                "row_index", "row_id", "row_label", "series_id", "series_label", "count", "total", "share"
            )
            for series in plot["series"]:
                for index, (row_id, label, count, total) in enumerate(
                    zip(plot["row_ids"], plot["row_labels"], series["counts"], plot["counts"])
                ):
                    rows.append(
                        common
                        + (
                            str(index),
                            row_id,
                            label,
                            series["id"],
                            series["label"],
                            self._export_number(count),
                            self._export_number(total),
                            self._export_number(count / total if total else 0.0),
                        )
                    )
        return columns, tuple(rows)

    @staticmethod
    def _normalize_plot(plot: Mapping[str, Any] | None) -> dict[str, Any] | None:
        if not isinstance(plot, Mapping):
            return None

        kind = plot.get("kind")
        plot_id = plot.get("id")
        if kind not in {
            "histogram",
            "categorical_bars",
            "composition_stems",
            "composition_phase_stacks",
            "category_share_stacks",
            "scatter_2d",
            "ternary_composition",
        } or not isinstance(plot_id, str) or not plot_id:
            return None
        if kind == "scatter_2d":
            raw_groups = plot.get("groups")
            if not isinstance(raw_groups, Sequence) or isinstance(raw_groups, (str, bytes)):
                return None
            norm_groups: list[dict[str, Any]] = []
            for g_idx, grp in enumerate(raw_groups):
                if not isinstance(grp, Mapping):
                    continue
                xs = np.asarray(grp.get("x", ()), dtype=np.float64).reshape(-1)
                ys = np.asarray(grp.get("y", ()), dtype=np.float64).reshape(-1)
                idxs = np.asarray(grp.get("indices", ()), dtype=np.int64).reshape(-1)
                n = min(xs.size, ys.size, idxs.size)
                if n <= 0:
                    continue
                xs, ys, idxs = xs[:n], ys[:n], idxs[:n]
                finite_mask = np.isfinite(xs) & np.isfinite(ys)
                if not np.any(finite_mask):
                    continue
                xs = xs[finite_mask]
                ys = ys[finite_mask]
                idxs = idxs[finite_mask]
                color_val = grp.get("color") or SCATTER_PALETTE[g_idx % len(SCATTER_PALETTE)]
                norm_groups.append(
                    {
                        "id": str(grp.get("id", f"group_{g_idx}")),
                        "label": str(grp.get("label", f"Group {g_idx + 1}")),
                        "color": QColor(color_val),
                        "x": xs,
                        "y": ys,
                        "indices": idxs,
                    }
                )
            if not norm_groups:
                return None
            return {
                "kind": "scatter_2d",
                "id": plot_id,
                "title": str(plot.get("title", "")),
                "x_label": str(plot.get("x_label", "")),
                "y_label": str(plot.get("y_label", "")),
                "y_log": bool(plot.get("y_log", False)),
                "groups": tuple(norm_groups),
                "highlighted_bins": frozenset(),
            }
        if kind == "ternary_composition":
            elements = plot.get("elements")
            raw_points = plot.get("points")
            if (
                not isinstance(elements, Sequence)
                or isinstance(elements, (str, bytes))
                or len(elements) != 3
                or not isinstance(raw_points, Sequence)
                or isinstance(raw_points, (str, bytes))
            ):
                return None
            norm_points: list[dict[str, Any]] = []
            for pt in raw_points:
                if not isinstance(pt, Mapping):
                    continue
                fracs = pt.get("fractions")
                if not isinstance(fracs, Sequence) or len(fracs) != 3:
                    continue
                fa, fb, fc = (float(fracs[0]), float(fracs[1]), float(fracs[2]))
                total_f = fa + fb + fc
                if not (isfinite(total_f) and total_f > 0):
                    continue
                fa, fb, fc = fa / total_f, fb / total_f, fc / total_f
                cnt = int(pt.get("count", 0) or 0)
                if cnt <= 0:
                    continue
                idxs = [int(i) for i in pt.get("indices", ())]
                norm_points.append(
                    {
                        "label": str(pt.get("label", "")),
                        "fractions": (fa, fb, fc),
                        "count": cnt,
                        "indices": idxs,
                    }
                )
            if not norm_points:
                return None
            return {
                "kind": "ternary_composition",
                "id": plot_id,
                "title": str(plot.get("title", "")),
                "x_label": "",
                "y_label": "",
                "elements": tuple(str(e) for e in elements),
                "points": tuple(norm_points),
                "highlighted_bins": frozenset(),
            }

        if kind == "composition_phase_stacks":
            return AuditChartWidget._normalize_composition_phase_stacks(plot)
        if kind == "category_share_stacks":
            return AuditChartWidget._normalize_category_share_stacks(plot)

        series_items = plot.get("series")
        if not isinstance(series_items, Sequence) or isinstance(series_items, (str, bytes)) or not series_items:
            return None
        series = series_items[0]
        if not isinstance(series, Mapping):
            return None

        counts = AuditChartWidget._numeric_values(series.get("counts"))
        if not counts:
            return None
        index_groups = AuditChartWidget._structure_groups(series.get("structure_indices"), len(counts))
        if index_groups is None:
            return None
        highlighted_bins = AuditChartWidget._highlighted_bins(series.get("highlighted_bins"), len(counts))

        normalized: dict[str, Any] = {
            "kind": kind,
            "id": plot_id,
            "title": str(plot.get("title", "")),
            "x_label": str(plot.get("x_label", "")),
            "y_label": str(plot.get("y_label", "")),
            "counts": counts,
            "highlighted_bins": highlighted_bins,
            "structure_indices": index_groups,
        }
        if kind == "histogram":
            edges = AuditChartWidget._numeric_values(series.get("bin_edges"), nonnegative=False)
            if len(edges) != len(counts) + 1 or any(right <= left for left, right in zip(edges, edges[1:])):
                return None
            normalized["bin_edges"] = edges
            labels = series.get("bin_labels")
            if (
                isinstance(labels, Sequence)
                and not isinstance(labels, (str, bytes))
                and len(labels) == len(counts)
            ):
                normalized["bin_labels"] = tuple(str(label) for label in labels)
        elif kind == "categorical_bars":
            labels = series.get("labels")
            if not isinstance(labels, Sequence) or isinstance(labels, (str, bytes)) or len(labels) != len(counts):
                return None
            normalized["labels"] = tuple(str(label) for label in labels)
            bar_ids = series.get("bar_ids")
            if (
                isinstance(bar_ids, Sequence)
                and not isinstance(bar_ids, (str, bytes))
                and len(bar_ids) == len(counts)
            ):
                normalized["bar_ids"] = tuple(str(bar_id) for bar_id in bar_ids)
        else:
            x_values = AuditChartWidget._numeric_values(
                series.get("x_values"), nonnegative=False
            )
            if len(x_values) != len(counts) or any(
                value < 0.0 or value > 1.0 for value in x_values
            ):
                return None
            labels = series.get("labels")
            if not isinstance(labels, Sequence) or isinstance(labels, (str, bytes)) or len(labels) != len(counts):
                labels = tuple(f"{value:.4g}" for value in x_values)
            target_points = AuditChartWidget._numeric_values(
                plot.get("target_points", ()), nonnegative=False
            )
            try:
                x_min = float(plot.get("x_min", 0.0))
                x_max = float(plot.get("x_max", 1.0))
            except (TypeError, ValueError):
                return None
            if (
                not isfinite(x_min)
                or not isfinite(x_max)
                or x_min >= x_max
                or any(value < x_min or value > x_max for value in x_values)
            ):
                return None
            normalized["x_values"] = x_values
            normalized["x_min"] = x_min
            normalized["x_max"] = x_max
            normalized["labels"] = tuple(str(label) for label in labels)
            normalized["log_scale"] = bool(plot.get("log_scale", False))
            normalized["target_points"] = tuple(
                value for value in target_points if 0.0 <= value <= 1.0
            )
        return normalized

    @staticmethod
    def _normalize_composition_phase_stacks(
        plot: Mapping[str, Any],
    ) -> dict[str, Any] | None:
        plot_id = plot.get("id")
        x_values = AuditChartWidget._numeric_values(
            plot.get("x_values"), nonnegative=False
        )
        if not isinstance(plot_id, str) or not plot_id or not x_values:
            return None
        if any(value < 0.0 or value > 1.0 for value in x_values):
            return None
        labels = plot.get("labels")
        if (
            not isinstance(labels, Sequence)
            or isinstance(labels, (str, bytes))
            or len(labels) != len(x_values)
        ):
            return None
        series_items = plot.get("series")
        if (
            not isinstance(series_items, Sequence)
            or isinstance(series_items, (str, bytes))
            or not series_items
        ):
            return None
        normalized_series = []
        totals = [0.0] * len(x_values)
        for item in series_items:
            if not isinstance(item, Mapping):
                return None
            counts = AuditChartWidget._numeric_values(item.get("counts"))
            if len(counts) != len(x_values):
                return None
            structure_indices = AuditChartWidget._structure_groups(
                item.get("structure_indices"), len(counts)
            )
            if structure_indices is None:
                return None
            for index, count in enumerate(counts):
                totals[index] += count
            normalized_series.append(
                {
                    "id": str(item.get("id", "")),
                    "label": str(item.get("label", item.get("id", ""))),
                    "counts": counts,
                    "structure_indices": structure_indices,
                }
            )
        try:
            x_min = float(plot.get("x_min", 0.0))
            x_max = float(plot.get("x_max", 1.0))
        except (TypeError, ValueError):
            return None
        if not isfinite(x_min) or not isfinite(x_max) or x_min >= x_max:
            return None
        return {
            "kind": "composition_phase_stacks",
            "id": plot_id,
            "title": str(plot.get("title", "")),
            "x_label": str(plot.get("x_label", "")),
            "y_label": str(plot.get("y_label", "")),
            "x_values": x_values,
            "x_min": x_min,
            "x_max": x_max,
            "labels": tuple(str(label) for label in labels),
            "counts": tuple(totals),
            "series": tuple(normalized_series),
            "target_points": tuple(
                value
                for value in AuditChartWidget._numeric_values(
                    plot.get("target_points", ()), nonnegative=False
                )
                if 0.0 <= value <= 1.0
            ),
            "highlighted_bins": frozenset(),
            "structure_indices": tuple(None for _ in x_values),
        }

    @staticmethod
    def _normalize_category_share_stacks(
        plot: Mapping[str, Any],
    ) -> dict[str, Any] | None:
        plot_id = plot.get("id")
        row_labels = plot.get("row_labels")
        row_ids = plot.get("row_ids")
        if (
            not isinstance(plot_id, str)
            or not plot_id
            or not isinstance(row_labels, Sequence)
            or isinstance(row_labels, (str, bytes))
            or not row_labels
            or not isinstance(row_ids, Sequence)
            or isinstance(row_ids, (str, bytes))
            or len(row_ids) != len(row_labels)
        ):
            return None
        series_items = plot.get("series")
        if (
            not isinstance(series_items, Sequence)
            or isinstance(series_items, (str, bytes))
            or not series_items
        ):
            return None
        normalized_series = []
        totals = [0.0] * len(row_labels)
        for item in series_items:
            if not isinstance(item, Mapping):
                return None
            counts = AuditChartWidget._numeric_values(item.get("counts"))
            if len(counts) != len(row_labels):
                return None
            structure_indices = AuditChartWidget._structure_groups(
                item.get("structure_indices"), len(counts)
            )
            if structure_indices is None:
                return None
            for index, count in enumerate(counts):
                totals[index] += count
            normalized_series.append(
                {
                    "id": str(item.get("id", "")),
                    "label": str(item.get("label", item.get("id", ""))),
                    "counts": counts,
                    "structure_indices": structure_indices,
                }
            )
        if not any(totals):
            return None
        return {
            "kind": "category_share_stacks",
            "id": plot_id,
            "title": str(plot.get("title", "")),
            "x_label": str(plot.get("x_label", "")),
            "y_label": str(plot.get("y_label", "")),
            "row_labels": tuple(str(label) for label in row_labels),
            "row_ids": tuple(str(row_id) for row_id in row_ids),
            "counts": tuple(totals),
            "series": tuple(normalized_series),
            "highlighted_bins": frozenset(),
            "structure_indices": tuple(None for _ in row_labels),
        }

    @staticmethod
    def _numeric_values(values: Any, *, nonnegative: bool = True) -> tuple[float, ...]:
        if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
            return ()
        result: list[float] = []
        for value in values:
            if isinstance(value, bool):
                return ()
            try:
                number = float(value)
            except (TypeError, ValueError):
                return ()
            if not isfinite(number) or (nonnegative and number < 0):
                return ()
            result.append(number)
        return tuple(result)

    @staticmethod
    def _structure_groups(values: Any, count: int) -> tuple[list[int] | None, ...] | None:
        if values is None:
            return tuple(None for _ in range(count))
        if not isinstance(values, Sequence) or isinstance(values, (str, bytes)) or len(values) != count:
            return None

        groups: list[list[int] | None] = []
        for group in values:
            if not isinstance(group, Sequence) or isinstance(group, (str, bytes)):
                return None
            if all(type(index) is int for index in group):
                groups.append(list(group))
                continue
            if any(isinstance(index, bool) or not isinstance(index, Integral) for index in group):
                return None
            groups.append([int(index) for index in group])
        return tuple(groups)

    @staticmethod
    def _highlighted_bins(values: Any, count: int) -> frozenset[int]:
        if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
            return frozenset()
        highlighted: set[int] = set()
        for value in values:
            if isinstance(value, bool):
                continue
            try:
                index = int(value)
            except (TypeError, ValueError):
                continue
            if 0 <= index < count:
                highlighted.add(index)
        return frozenset(highlighted)

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt hook
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), _BACKGROUND)
        self._bar_rects = []
        self._bar_tooltips = []
        if self._plot is None:
            painter.setPen(_TEXT)
            painter.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter,
                self.empty_state_text,
            )
            return

        self._draw_title(painter)
        if self._plot["kind"] == "histogram":
            self._draw_histogram(painter)
        elif self._plot["kind"] == "categorical_bars":
            self._draw_categorical_bars(painter)
        elif self._plot["kind"] == "composition_phase_stacks":
            self._draw_composition_phase_stacks(painter)
        elif self._plot["kind"] == "category_share_stacks":
            self._draw_category_share_stacks(painter)
        elif self._plot["kind"] == "scatter_2d":
            self._draw_scatter_2d(painter)
        elif self._plot["kind"] == "ternary_composition":
            self._draw_ternary_composition(painter)
        else:
            self._draw_composition_stems(painter)
        if self._selected_bar_index is not None and not self._export_rendering and self._bar_rects:
            if 0 <= self._selected_bar_index < len(self._bar_rects):
                sel_rect = self._bar_rects[self._selected_bar_index][0]
                painter.setPen(QPen(_SELECTED_RING, 2.0))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawRoundedRect(sel_rect.adjusted(-2, -2, 2, 2), 4.0, 4.0)
        if self.hasFocus() and not self._export_rendering and self._bar_rects:
            self._focused_bar_index = min(
                self._focused_bar_index, len(self._bar_rects) - 1
            )
            painter.setPen(QPen(_TEXT, 1.5, Qt.PenStyle.DashLine))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(
                self._bar_rects[self._focused_bar_index][0].adjusted(-2, -2, 2, 2),
                4.0,
                4.0,
            )

    def _draw_title(self, painter: QPainter) -> None:
        hide_text = bool(getattr(self, "_hide_inline_title", False)) and not self._export_rendering
        title_font = QFont(painter.font())
        title_font.setPointSize(max(9, title_font.pointSize()))
        title_font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(title_font)
        painter.setPen(_TEXT)
        right_reserved = 46
        if self._plot["highlighted_bins"]:
            legend = self.tr("Orange = highlighted range")
            leg_font = QFont(painter.font())
            leg_font.setPointSize(max(8, leg_font.pointSize() - 1))
            leg_font.setWeight(QFont.Weight.Normal)
            painter.setFont(leg_font)
            metrics = QFontMetrics(leg_font)
            width = metrics.horizontalAdvance(legend)
            lx = self.width() - width - 64
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(_ORANGE)
            painter.drawRoundedRect(QRectF(lx, 11, 10, 10), 2.5, 2.5)
            painter.setPen(_MUTED)
            painter.drawText(
                QRectF(lx + 14, 5, width + 8, 22),
                Qt.AlignmentFlag.AlignVCenter,
                legend,
            )
            right_reserved = int(width + 76)
            painter.setFont(title_font)
            painter.setPen(_TEXT)
        if hide_text:
            return
        title_text = str(self._plot["title"] or "")
        if title_text:
            fm = QFontMetrics(title_font)
            avail = max(40, self.width() - right_reserved - 14)
            painter.drawText(
                QRectF(10, 6, avail, 22),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                fm.elidedText(title_text, Qt.TextElideMode.ElideRight, avail),
            )

    def _draw_histogram(self, painter: QPainter) -> None:
        top_pad = 34 if (getattr(self, "_hide_inline_title", False) and not self._export_rendering) else 52
        chart = QRectF(56, top_pad, max(1, self.width() - 80), max(1, self.height() - top_pad - 42))
        counts = self._plot["counts"]
        raw_max = max(counts) if counts and max(counts) > 0 else 1.0
        axis_max, ticks = _nice_int_ticks(raw_max)
        self._draw_grid(painter, chart, horizontal=True, axis_max=axis_max, ticks=ticks)
        slot_width = chart.width() / len(counts)
        bar_margin = min(8.0, slot_width * 0.16)
        for index, count in enumerate(counts):
            x = chart.left() + index * slot_width + bar_margin
            w = max(2.0, slot_width - 2 * bar_margin)
            if count <= 0:
                zero_rect = QRectF(x, chart.bottom() - 3.0, w, 3.0)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor("#E2E8F0"))
                painter.drawRoundedRect(zero_rect, 1.5, 1.5)
                self._bar_rects.append((QRectF(x, chart.bottom() - 12.0, w, 12.0), None))
                label = (
                    self._plot["bin_labels"][index]
                    if "bin_labels" in self._plot
                    else f"{self._plot['bin_edges'][index]:g}–{self._plot['bin_edges'][index + 1]:g}"
                )
                self._bar_tooltips.append(f"{label}: 0")
                continue
            height = max(3.0, chart.height() * count / axis_max)
            rect = QRectF(x, chart.bottom() - height, w, height)
            is_hi = index in self._plot["highlighted_bins"]
            is_hov = self._hovered_bar_index == index
            fill = _ORANGE if is_hi else _TEAL
            if is_hov:
                fill = fill.darker(108)
            painter.setPen(QPen(_ORANGE_BORDER, 1.0) if is_hi else Qt.PenStyle.NoPen)
            painter.setBrush(fill)
            painter.drawRoundedRect(rect, 3.0, 3.0)
            self._bar_rects.append((rect, self._plot["structure_indices"][index]))
            if "bin_labels" in self._plot:
                label = self._plot["bin_labels"][index]
            else:
                label = f"{self._plot['bin_edges'][index]:g}–{self._plot['bin_edges'][index + 1]:g}"
            self._bar_tooltips.append(f"{label}: {count:g}")
            if rect.width() >= 20:
                painter.setPen(_ORANGE_BORDER if is_hi else _TEXT)
                painter.drawText(
                    QRectF(rect.left() - 4, rect.top() - 17, rect.width() + 8, 15),
                    Qt.AlignmentFlag.AlignCenter,
                    f"{count:g}",
                )

        self._draw_axis_labels(painter, chart, y_label_above=True)
        metrics = QFontMetrics(painter.font())
        painter.setPen(_MUTED)
        if "bin_labels" in self._plot:
            labels = self._plot["bin_labels"]
            step = max(1, ceil(len(labels) / max(1, self.width() // 98)))
            for index, label in enumerate(labels):
                if index % step and index != len(labels) - 1:
                    continue
                x = chart.left() + slot_width * (index + 0.5)
                width = min(slot_width * step, metrics.horizontalAdvance(label) + 6)
                painter.drawText(
                    QRectF(x - width / 2, chart.bottom() + 4, width, 16),
                    Qt.AlignmentFlag.AlignCenter,
                    label,
                )
        else:
            edges = self._plot["bin_edges"]
            n_edges = len(edges)
            span = float(edges[-1]) - float(edges[0]) if n_edges >= 2 else None
            step = max(1, ceil((n_edges - 1) / max(1, self.width() // 104)))
            candidate_indices = [
                idx for idx in range(n_edges) if idx % step == 0 or idx == n_edges - 1
            ]
            # Reserve space for the final right-edge tick so the penultimate tick never collides with it
            placed: list[tuple[float, float, str]] = []
            for idx in candidate_indices:
                x = chart.left() + chart.width() * idx / max(1, n_edges - 1)
                label = _format_float_tick(float(edges[idx]), span=span)
                width = metrics.horizontalAdvance(label) + 8
                left = min(max(chart.left() - 4, x - width / 2), self.width() - width - 8)
                right = left + width
                if placed and left < placed[-1][1] + 6:
                    if idx == n_edges - 1:
                        placed.pop()
                    else:
                        continue
                placed.append((left, right, label))
            for left, right, label in placed:
                painter.drawText(
                    QRectF(left, chart.bottom() + 4, right - left, 16),
                    Qt.AlignmentFlag.AlignCenter,
                    label,
                )

    def _draw_categorical_bars(self, painter: QPainter) -> None:
        left_margin = min(180.0, max(96.0, self.width() * 0.28))
        top_pad = 30.0 if (getattr(self, "_hide_inline_title", False) and not self._export_rendering) else 48.0
        counts = self._plot["counts"]
        avail_h = max(1.0, self.height() - top_pad - 40.0)
        chart_h = min(avail_h, max(120.0, len(counts) * 42.0 + 12.0))
        chart = QRectF(left_margin, top_pad, max(1, self.width() - left_margin - 72), chart_h)
        raw_max = max(counts) if counts and max(counts) > 0 else 1.0
        axis_max, ticks = _nice_int_ticks(raw_max)
        self._draw_grid(painter, chart, horizontal=False, axis_max=axis_max, ticks=ticks)
        row_height = min(40.0, chart.height() / max(1, len(counts)))
        bar_height = max(10.0, min(22.0, row_height * 0.58))
        metrics = QFontMetrics(painter.font())
        for index, (label, count) in enumerate(zip(self._plot["labels"], counts)):
            y = chart.top() + index * row_height + (row_height - bar_height) / 2
            exact_width = chart.width() * count / axis_max
            visible_width = max(3.0, exact_width) if count > 0 else 0.0
            rect = QRectF(chart.left(), y, visible_width, bar_height)
            if index in self._plot["highlighted_bins"]:
                color = _ORANGE
            else:
                bar_ids = self._plot.get("bar_ids", ())
                bar_id = bar_ids[index] if index < len(bar_ids) else ""
                color = _PHASE_COLORS.get(
                    bar_id,
                    _EVIDENCE_COLORS.get(bar_id, _TEAL),
                )
            if self._hovered_bar_index == index:
                color = color.darker(108)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(color)
            if visible_width > 0:
                painter.drawRoundedRect(rect, 3.0, 3.0)
            elided = metrics.elidedText(label, Qt.TextElideMode.ElideRight, int(left_margin - 14))
            painter.setPen(_TEXT)
            painter.drawText(
                QRectF(6, y, left_margin - 14, bar_height),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                elided,
            )
            hit_rect = QRectF(
                rect.left(),
                rect.top(),
                max(22.0, rect.width()),
                rect.height(),
            )
            self._bar_rects.append(
                (hit_rect, self._plot["structure_indices"][index] if count > 0 else None)
            )
            self._bar_tooltips.append(f"{label}: {count:g}")
            painter.setPen(_MUTED)
            painter.drawText(
                QRectF(rect.right() + 6, y, 64, bar_height),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                f"{count:g}",
            )

        self._draw_axis_labels(painter, chart, y_label_above=True)

    def _draw_composition_stems(self, painter: QPainter) -> None:
        chart = QRectF(56, 54, max(1, self.width() - 74), max(1, self.height() - 96))
        in_left = chart.left() + 14.0
        in_right = max(in_left + 1.0, chart.right() - 14.0)
        counts = self._plot["counts"]
        x_min = self._plot["x_min"]
        x_max = self._plot["x_max"]
        x_span = x_max - x_min

        def chart_x(value: float) -> float:
            return in_left + (in_right - in_left) * (value - x_min) / x_span

        log_scale = self._plot["log_scale"]
        display_counts = tuple(log1p(value) for value in counts) if log_scale else counts
        raw_max = max(display_counts) if display_counts and max(display_counts) > 0 else 1.0
        if log_scale:
            max_display = raw_max * 1.12
            tick_positions = tuple(i / 4 for i in range(5))
            tick_labels = tuple(f"{int(round(expm1(max_display * f))):,}" for f in tick_positions)
        else:
            max_display, int_ticks = _nice_int_ticks(raw_max)
            tick_positions = tuple(t / max_display for t in int_ticks)
            tick_labels = tuple(f"{t:,}" for t in int_ticks)

        metrics = QFontMetrics(painter.font())
        for fraction, label in zip(tick_positions, tick_labels):
            y = chart.bottom() - chart.height() * fraction
            painter.setPen(QPen(_GRID, 1))
            painter.drawLine(chart.left(), y, chart.right(), y)
            painter.setPen(_MUTED)
            painter.drawText(
                QRectF(2, y - 8, chart.left() - 8, 16),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                label,
            )

        painter.setPen(QPen(_AXIS, 1))
        painter.drawLine(chart.left(), chart.bottom(), chart.right(), chart.bottom())
        painter.drawLine(chart.left(), chart.top(), chart.left(), chart.bottom())

        point_width = max(10.0, min(18.0, (in_right - in_left) / max(1, len(counts)) * 0.35))
        if len(counts) <= 12:
            labeled_indices = set(range(len(counts)))
        else:
            labeled_indices = set(
                sorted(range(len(counts)), key=lambda index: counts[index], reverse=True)[:4]
            )
            labeled_indices.update(
                index
                for index, value in enumerate(self._plot["x_values"])
                if value <= 1.0e-8 or value >= 1.0 - 1.0e-8
            )
            labeled_indices.update(
                index
                for index, value in enumerate(self._plot["x_values"])
                if any(abs(value - target) <= 1.0e-8 for target in self._plot["target_points"])
            )
        occupied_labels: list[QRectF] = []
        for index, (x_value, count, display_count) in enumerate(
            zip(self._plot["x_values"], counts, display_counts)
        ):
            x = chart_x(x_value)
            height = chart.height() * display_count / max_display
            top = chart.bottom() - height
            color = _ORANGE if index in self._plot["highlighted_bins"] else _TEAL
            is_sel = self._selected_bar_index == index
            painter.setPen(QPen(_SELECTED_RING if is_sel else color, 3.0 if is_sel else 2.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.drawLine(QPointF(x, chart.bottom()), QPointF(x, top))
            painter.setPen(QPen(_BACKGROUND, 1.5))
            painter.setBrush(_SELECTED_RING if is_sel else color)
            r = 5.0 if is_sel else 4.2
            painter.drawEllipse(QPointF(x, top), r, r)
            hit_rect = QRectF(
                x - point_width / 2,
                max(chart.top(), top - 10),
                point_width,
                max(18.0, chart.bottom() - top + 10),
            )
            self._bar_rects.append((hit_rect, self._plot["structure_indices"][index]))
            self._bar_tooltips.append(
                f"{self._plot['labels'][index]}: {count:g}"
            )
            if index in labeled_indices and count > 0:
                label = f"{count:,.0f}"
                width = metrics.horizontalAdvance(label) + 8
                left = min(
                    max(chart.left() + 2, x - width / 2),
                    chart.right() - width,
                )
                candidates = (
                    top - 22,
                    top - 38,
                    top + 7,
                )
                label_rect = next(
                    (
                        QRectF(left, max(chart.top() - 16, candidate), width, 15)
                        for candidate in candidates
                        if not any(
                            existing.intersects(
                                QRectF(left, max(chart.top() - 16, candidate), width, 15)
                            )
                            for existing in occupied_labels
                        )
                    ),
                    None,
                )
                if label_rect is not None:
                    occupied_labels.append(label_rect.adjusted(-2, -1, 2, 1))
                    painter.setPen(_TEXT)
                    painter.drawText(
                        label_rect,
                        Qt.AlignmentFlag.AlignCenter,
                        label,
                    )

        # Draw target markers ON TOP of stems with hollow orange top triangles so they stay clearly visible.
        for target in self._plot["target_points"]:
            tx = chart_x(target)
            painter.setPen(QPen(_SELECTED_RING, 1.2, Qt.PenStyle.DashLine))
            painter.drawLine(QPointF(tx, chart.top()), QPointF(tx, chart.bottom()))
            tri = QPolygonF([QPointF(tx - 4.5, chart.top() - 1), QPointF(tx + 4.5, chart.top() - 1), QPointF(tx, chart.top() + 6)])
            painter.setPen(QPen(_SELECTED_RING, 1.3))
            painter.setBrush(_BACKGROUND)
            painter.drawPolygon(tri)

        for index in range(5):
            fraction = index / 4
            x = chart_x(fraction)
            label = f"{fraction:.0%}"
            width = metrics.horizontalAdvance(label) + 4
            painter.setPen(_MUTED)
            painter.drawText(
                QRectF(x - width / 2, chart.bottom() + 4, width, 16),
                Qt.AlignmentFlag.AlignCenter,
                label,
            )
        self._draw_axis_labels(painter, chart, y_label_above=True)

    def _draw_composition_phase_stacks(self, painter: QPainter) -> None:
        legend_y = 30.0
        metrics = QFontMetrics(painter.font())
        legend_x = 10.0
        for series in self._plot["series"]:
            label = series["label"]
            width = metrics.horizontalAdvance(label) + 32
            if legend_x + width > self.width() - 8:
                legend_x = 10.0
                legend_y += 20.0
            color = _PHASE_COLORS.get(series["id"], _TEAL)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(color)
            painter.drawRoundedRect(QRectF(legend_x, legend_y + 3, 10, 10), 2.5, 2.5)
            painter.setPen(_TEXT)
            painter.drawText(
                QRectF(legend_x + 15, legend_y, width - 15, 17),
                Qt.AlignmentFlag.AlignVCenter,
                label,
            )
            legend_x += width

        chart_top = legend_y + 42.0
        chart = QRectF(
            56,
            chart_top,
            max(1, self.width() - 74),
            max(1, self.height() - chart_top - 42),
        )
        in_left = chart.left() + 14.0
        in_right = max(in_left + 1.0, chart.right() - 14.0)
        counts = self._plot["counts"]
        raw_max = max(counts) if counts and max(counts) > 0 else 1.0
        axis_max, int_ticks = _nice_int_ticks(raw_max)
        x_min = self._plot["x_min"]
        x_span = self._plot["x_max"] - x_min

        def chart_x(value: float) -> float:
            return in_left + (in_right - in_left) * (value - x_min) / x_span

        for tick in int_ticks:
            fraction = tick / axis_max
            y = chart.bottom() - chart.height() * fraction
            painter.setPen(QPen(_GRID, 1))
            painter.drawLine(chart.left(), y, chart.right(), y)
            painter.setPen(_MUTED)
            painter.drawText(
                QRectF(2, y - 8, chart.left() - 8, 16),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                f"{tick:,}",
            )
        painter.setPen(QPen(_AXIS, 1))
        painter.drawLine(chart.left(), chart.bottom(), chart.right(), chart.bottom())
        painter.drawLine(chart.left(), chart.top(), chart.left(), chart.bottom())

        bar_width = max(6.0, min(24.0, (in_right - in_left) / max(1, len(counts)) * 0.54))
        if len(counts) <= 12:
            labeled_indices = set(range(len(counts)))
        else:
            labeled_indices = set(
                sorted(range(len(counts)), key=lambda index: counts[index], reverse=True)[:4]
            )
            labeled_indices.update(
                index
                for index, value in enumerate(self._plot["x_values"])
                if value <= 1.0e-8 or value >= 1.0 - 1.0e-8
            )
        for group_index, (x_value, total) in enumerate(
            zip(self._plot["x_values"], counts)
        ):
            x = chart_x(x_value)
            bottom = chart.bottom()
            for series in self._plot["series"]:
                count = series["counts"][group_index]
                if count <= 0:
                    continue
                height = max(2.0, chart.height() * count / axis_max)
                rect = QRectF(x - bar_width / 2, bottom - height, bar_width, height)
                seg_color = _PHASE_COLORS.get(series["id"], _TEAL)
                painter.setBrush(seg_color)
                painter.setPen(QPen(_BACKGROUND, 0.8))
                painter.drawRect(rect)
                self._bar_rects.append(
                    (rect, series["structure_indices"][group_index])
                )
                share = 0.0 if total <= 0 else count / total
                self._bar_tooltips.append(
                    f"{self._plot['labels'][group_index]} · "
                    f"{series['label']}: {count:,.0f} ({share:.1%})"
                )
                bottom -= height
            if group_index in labeled_indices and total > 0:
                label = f"{total:,.0f}"
                width = metrics.horizontalAdvance(label) + 6
                painter.setPen(_TEXT)
                painter.drawText(
                    QRectF(x - width / 2, bottom - 17, width, 15),
                    Qt.AlignmentFlag.AlignCenter,
                    label,
                )

        # Draw target lines & hollow triangles on top of stacks.
        for target in self._plot["target_points"]:
            tx = chart_x(target)
            painter.setPen(QPen(_SELECTED_RING, 1.2, Qt.PenStyle.DashLine))
            painter.drawLine(QPointF(tx, chart.top()), QPointF(tx, chart.bottom()))
            tri = QPolygonF([QPointF(tx - 4.5, chart.top() - 1), QPointF(tx + 4.5, chart.top() - 1), QPointF(tx, chart.top() + 6)])
            painter.setPen(QPen(_SELECTED_RING, 1.3))
            painter.setBrush(_BACKGROUND)
            painter.drawPolygon(tri)

        for index in range(5):
            fraction = index / 4
            x = chart_x(fraction)
            label = f"{fraction:.0%}"
            width = metrics.horizontalAdvance(label) + 4
            painter.setPen(_MUTED)
            painter.drawText(
                QRectF(x - width / 2, chart.bottom() + 4, width, 16),
                Qt.AlignmentFlag.AlignCenter,
                label,
            )
        self._draw_axis_labels(painter, chart, y_label_above=True)

    def _draw_category_share_stacks(self, painter: QPainter) -> None:
        legend_y = 10.0 if (getattr(self, "_hide_inline_title", False) and not self._export_rendering) else 30.0
        metrics = QFontMetrics(painter.font())
        legend_x = 10.0
        for series in self._plot["series"]:
            label = series["label"]
            width = metrics.horizontalAdvance(label) + 32
            if legend_x + width > self.width() - 8:
                legend_x = 10.0
                legend_y += 20.0
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(_PHASE_COLORS.get(series["id"], _TEAL))
            painter.drawRoundedRect(QRectF(legend_x, legend_y + 3, 10, 10), 2.5, 2.5)
            painter.setPen(_TEXT)
            painter.drawText(
                QRectF(legend_x + 15, legend_y, width - 15, 17),
                Qt.AlignmentFlag.AlignVCenter,
                label,
            )
            legend_x += width

        left_margin = min(190.0, max(110.0, self.width() * 0.24))
        chart_top = legend_y + 42.0
        row_count = max(1, len(self._plot["row_labels"]))
        avail_h = max(1.0, self.height() - chart_top - 44.0)
        chart_h = min(avail_h, max(110.0, row_count * 44.0 + 12.0))
        chart = QRectF(
            left_margin,
            chart_top,
            max(1.0, self.width() - left_margin - 78.0),
            chart_h,
        )
        row_height = chart.height() / row_count
        bar_height = max(14.0, min(24.0, row_height * 0.58))
        for tick in range(5):
            fraction = tick / 4
            x = chart.left() + chart.width() * fraction
            painter.setPen(QPen(_GRID, 1))
            painter.drawLine(x, chart.top(), x, chart.bottom())
            label = f"{fraction:.0%}"
            width = metrics.horizontalAdvance(label) + 4
            painter.setPen(_MUTED)
            painter.drawText(
                QRectF(x - width / 2, chart.bottom() + 4, width, 16),
                Qt.AlignmentFlag.AlignCenter,
                label,
            )

        for row, (label, total) in enumerate(
            zip(self._plot["row_labels"], self._plot["counts"])
        ):
            y = chart.top() + row * row_height + (row_height - bar_height) / 2
            elided = metrics.elidedText(
                label, Qt.TextElideMode.ElideRight, int(left_margin - 18)
            )
            painter.setPen(_TEXT)
            painter.drawText(
                QRectF(6, y, left_margin - 14, bar_height),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                elided,
            )
            left = chart.left()
            for series in self._plot["series"]:
                count = series["counts"][row]
                if count <= 0 or total <= 0:
                    continue
                share = count / total
                width = chart.width() * share
                rect = QRectF(left, y, width, bar_height)
                seg_color = _PHASE_COLORS.get(series["id"], _TEAL)
                painter.setBrush(seg_color)
                painter.setPen(QPen(_BACKGROUND, 0.8))
                painter.drawRect(rect)
                self._bar_rects.append(
                    (rect, series["structure_indices"][row])
                )
                self._bar_tooltips.append(
                    f"{label} · {series['label']}: {count:,.0f} ({share:.1%})"
                )
                if width >= 48:
                    lum = 0.2126 * seg_color.red() + 0.7152 * seg_color.green() + 0.0722 * seg_color.blue()
                    use_dark = series["id"] in _LIGHT_SEGMENT_IDS or lum >= 150
                    painter.setPen(_TEXT if use_dark else _BACKGROUND)
                    painter.drawText(
                        rect.adjusted(3, 0, -3, 0),
                        Qt.AlignmentFlag.AlignCenter,
                        f"{share:.0%}",
                    )
                left += width
            painter.setPen(_MUTED)
            painter.drawText(
                QRectF(chart.right() + 6, y, 68, bar_height),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                f"n={total:,.0f}",
            )
        self._draw_axis_labels(painter, chart, y_label_above=True)

    @staticmethod
    def _sample_scatter_indices(xs: np.ndarray, ys: np.ndarray, budget: int) -> np.ndarray:
        """Deterministic extreme-preserving stratified subsample for fast 20k+ point rendering."""
        n = xs.size
        if n <= budget:
            return np.arange(n, dtype=np.int64)
        stride_idx = np.linspace(0, n - 1, max(2, budget - 4), dtype=np.int64)
        extremes = np.array(
            [int(np.argmin(xs)), int(np.argmax(xs)), int(np.argmin(ys)), int(np.argmax(ys))],
            dtype=np.int64,
        )
        return np.unique(np.concatenate([stride_idx, extremes]))

    def _draw_scatter_2d(self, painter: QPainter) -> None:
        groups = self._plot["groups"]
        y_log = bool(self._plot.get("y_log", False))
        highlight_id = self._highlight_group_id
        metrics = QFontMetrics(painter.font())

        # Compact legend above chart (top 7 groups; always include highlighted group)
        legend_groups = list(groups[:7])
        if highlight_id and all(g["id"] != highlight_id for g in legend_groups):
            hi_grp = next((g for g in groups if g["id"] == highlight_id), None)
            if hi_grp is not None:
                legend_groups = legend_groups[:6] + [hi_grp]
        legend_y = 28.0
        legend_x = 12.0
        for grp in legend_groups:
            count = int(grp["x"].size)
            label = f"{grp['label']} ({count:,})"
            width = metrics.horizontalAdvance(label) + 26
            if legend_x + width > self.width() - 44 and legend_x > 14.0:
                legend_x = 12.0
                legend_y += 18.0
            dimmed = bool(highlight_id and grp["id"] != highlight_id)
            dot_col = QColor("#CBD5E1") if dimmed else grp["color"]
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(dot_col)
            painter.drawEllipse(QPointF(legend_x + 5, legend_y + 8), 4.0, 4.0)
            painter.setPen(_MUTED if dimmed else _TEXT)
            painter.drawText(
                QRectF(legend_x + 13, legend_y, width - 13, 17),
                Qt.AlignmentFlag.AlignVCenter,
                label,
            )
            legend_x += width
        if len(groups) > 7:
            more_txt = f"+{len(groups) - 7}"
            painter.setPen(_MUTED)
            painter.drawText(
                QRectF(legend_x + 4, legend_y, 36, 17),
                Qt.AlignmentFlag.AlignVCenter,
                more_txt,
            )

        chart_top = legend_y + 42.0
        chart = QRectF(
            62.0,
            chart_top,
            max(1.0, self.width() - 80.0),
            max(1.0, self.height() - chart_top - 42.0),
        )
        self._scatter_plot_rect = chart

        all_x = np.concatenate([g["x"] for g in groups])
        all_y_raw = np.concatenate([g["y"] for g in groups])
        x_min, x_max, x_ticks = _nice_float_ticks(float(np.min(all_x)), float(np.max(all_x)), 5)

        if y_log:
            pos_y = all_y_raw[all_y_raw > 1.0e-6]
            floor_y = min(1.0e-2, float(np.min(pos_y)) * 0.5) if pos_y.size else 1.0e-2
            y_trans_all = np.log10(np.maximum(all_y_raw, floor_y))
            lo_exp = int(floor(float(np.min(y_trans_all))))
            hi_exp = int(ceil(float(np.max(y_trans_all))))
            if hi_exp <= lo_exp:
                hi_exp = lo_exp + 1
            y_min, y_max = float(lo_exp), float(hi_exp)
            y_ticks = tuple(float(e) for e in range(lo_exp, hi_exp + 1))
        else:
            floor_y = 0.0
            y_min, y_max, y_ticks = _nice_float_ticks(float(np.min(all_y_raw)), float(np.max(all_y_raw)), 5)

        self._scatter_bounds = (x_min, x_max, y_min, y_max, y_log)
        x_span = max(1.0e-12, x_max - x_min)
        y_span = max(1.0e-12, y_max - y_min)

        def map_x(val: float) -> float:
            return chart.left() + chart.width() * (val - x_min) / x_span

        def map_y_val(raw_val: float) -> float:
            v = log10(max(raw_val, floor_y)) if y_log else raw_val
            return chart.bottom() - chart.height() * (v - y_min) / y_span

        # Draw grid & ticks
        for tick in y_ticks:
            py = chart.bottom() - chart.height() * (tick - y_min) / y_span
            if py < chart.top() - 1 or py > chart.bottom() + 1:
                continue
            painter.setPen(QPen(_GRID, 1))
            painter.drawLine(chart.left(), py, chart.right(), py)
            lbl = _format_float_tick(10.0 ** tick) if y_log else _format_float_tick(tick)
            painter.setPen(_MUTED)
            painter.drawText(
                QRectF(2, py - 8, chart.left() - 8, 16),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                lbl,
            )
        for tick in x_ticks:
            px = map_x(tick)
            if px < chart.left() - 1 or px > chart.right() + 1:
                continue
            painter.setPen(QPen(_GRID, 1))
            painter.drawLine(px, chart.top(), px, chart.bottom())
            lbl = _format_float_tick(tick)
            w = metrics.horizontalAdvance(lbl) + 6
            left = min(max(chart.left() - 4, px - w / 2), self.width() - w - 6)
            painter.setPen(_MUTED)
            painter.drawText(QRectF(left, chart.bottom() + 4, w, 16), Qt.AlignmentFlag.AlignCenter, lbl)

        painter.setPen(QPen(_AXIS, 1))
        painter.drawLine(chart.left(), chart.bottom(), chart.right(), chart.bottom())
        painter.drawLine(chart.left(), chart.top(), chart.left(), chart.bottom())

        # Draw largest groups first, smallest & highlighted group LAST so minority/outlier sets pop!
        total_pts = sum(int(g["x"].size) for g in groups)
        draw_order = sorted(
            groups,
            key=lambda g: (
                1 if (highlight_id and g["id"] == highlight_id) else 0,
                -int(g["x"].size),
            ),
        )
        painter.save()
        painter.setClipRect(chart.adjusted(-4, -4, 4, 4))
        for grp in draw_order:
            xs = grp["x"]
            ys = grp["y"]
            cnt = int(xs.size)
            is_hi = bool(highlight_id and grp["id"] == highlight_id)
            dimmed = bool(highlight_id and not is_hi)
            if cnt <= 300:
                budget = cnt
            else:
                budget = max(300, int(3400 * cnt / max(1, total_pts)))
            sample = self._sample_scatter_indices(xs, ys, budget)
            sx = xs[sample]
            sy = ys[sample]
            pxs = chart.left() + chart.width() * (sx - x_min) / x_span
            if y_log:
                pys = chart.bottom() - chart.height() * (np.log10(np.maximum(sy, floor_y)) - y_min) / y_span
            else:
                pys = chart.bottom() - chart.height() * (sy - y_min) / y_span

            base_col = QColor("#CBD5E1") if dimmed else QColor(grp["color"])
            if dimmed:
                base_col.setAlpha(65)
                radius = 2.4
                pen = Qt.PenStyle.NoPen
            elif cnt <= 60 or is_hi:
                base_col.setAlpha(235)
                radius = 4.0 if cnt <= 30 else 3.2
                pen = QPen(_BACKGROUND, 0.8)
            else:
                base_col.setAlpha(155 if total_pts > 800 else 195)
                radius = 2.6 if total_pts > 2000 else 3.2
                pen = Qt.PenStyle.NoPen

            painter.setPen(pen)
            painter.setBrush(base_col)
            for px, py in zip(pxs.tolist(), pys.tolist()):
                painter.drawEllipse(QPointF(px, py), radius, radius)

        # Draw active drag-brush or settled selection rectangle
        active_box = self._brush_rect if self._brush_origin is not None else self._selected_brush_rect
        if not active_box.isNull() and active_box.width() >= 3 and active_box.height() >= 3 and not self._export_rendering:
            painter.setPen(QPen(_TEAL, 1.4, Qt.PenStyle.DashLine))
            painter.setBrush(QColor(0, 159, 170, 34))
            painter.drawRect(active_box)
        painter.restore()
        self._draw_axis_labels(painter, chart, y_label_above=True)

    def _draw_ternary_composition(self, painter: QPainter) -> None:
        from NepTrainKit.ui.pages.training_set_audit_overview import (
            overview_count_text,
            overview_heat_color,
            overview_text_color,
        )

        el_a, el_b, el_c = self._plot["elements"]
        points = self._plot["points"]

        top_pad = 56.0
        bot_pad = 40.0
        side_pad = 48.0
        avail_w = max(80.0, self.width() - 2 * side_pad)
        avail_h = max(80.0, self.height() - top_pad - bot_pad)
        h_ratio = sqrt(3.0) / 2.0
        side = min(avail_w, avail_h / h_ratio)
        tri_h = side * h_ratio
        cx = self.width() / 2.0
        top_y = top_pad + (avail_h - tri_h) / 2.0
        v_top = QPointF(cx, top_y)
        v_left = QPointF(cx - side / 2.0, top_y + tri_h)
        v_right = QPointF(cx + side / 2.0, top_y + tri_h)

        def bary(fa: float, fb: float, fc: float) -> QPointF:
            return QPointF(
                fa * v_top.x() + fb * v_left.x() + fc * v_right.x(),
                fa * v_top.y() + fb * v_left.y() + fc * v_right.y(),
            )

        # Triangle backdrop
        tri = QPolygonF([v_top, v_left, v_right])
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#F8FAFC"))
        painter.drawPolygon(tri)

        # 20% / 40% / 60% / 80% ternary gridlines
        painter.setPen(QPen(QColor("#E2E8F0"), 1.0))
        for k in range(1, 5):
            f = k * 0.2
            painter.drawLine(bary(f, 1.0 - f, 0.0), bary(f, 0.0, 1.0 - f))
            painter.drawLine(bary(0.0, f, 1.0 - f), bary(1.0 - f, f, 0.0))
            painter.drawLine(bary(0.0, 1.0 - f, f), bary(1.0 - f, 0.0, f))

        # Crisp triangle border
        painter.setPen(QPen(_AXIS, 1.5))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPolygon(tri)

        # Vertex element labels placed cleanly outside max corner dot radius (zero overlap!)
        v_font = QFont(painter.font())
        v_font.setWeight(QFont.Weight.Bold)
        v_font.setPointSize(max(10, v_font.pointSize() + 1))
        painter.setFont(v_font)
        painter.setPen(_TEXT)
        painter.drawText(QRectF(v_top.x() - 32, v_top.y() - 33, 64, 17), Qt.AlignmentFlag.AlignCenter, el_a)
        painter.drawText(QRectF(v_left.x() - 40, v_left.y() + 16, 68, 17), Qt.AlignmentFlag.AlignCenter, el_b)
        painter.drawText(QRectF(v_right.x() - 28, v_right.y() + 16, 68, 17), Qt.AlignmentFlag.AlignCenter, el_c)

        # Plot composition dots sized and colored by frame count
        max_cnt = max((pt["count"] for pt in points), default=1)
        lbl_font = QFont(painter.font())
        lbl_font.setWeight(QFont.Weight.DemiBold)
        lbl_font.setPointSize(max(8, lbl_font.pointSize() - 2))
        painter.setFont(lbl_font)
        for pt in sorted(points, key=lambda p: p["count"]):
            fa, fb, fc = pt["fractions"]
            pos = bary(fa, fb, fc)
            cnt = int(pt["count"])
            scale = sqrt(log1p(cnt) / max(1.0e-9, log1p(max_cnt)))
            radius = 6.5 + 6.0 * scale
            fill = overview_heat_color(cnt, max_cnt)
            painter.setPen(QPen(_BACKGROUND, 1.5))
            painter.setBrush(fill)
            painter.drawEllipse(pos, radius, radius)
            txt = overview_count_text(cnt)
            if radius >= 8.5:
                painter.setPen(overview_text_color(fill))
                painter.drawText(
                    QRectF(pos.x() - radius, pos.y() - radius, 2 * radius, 2 * radius),
                    Qt.AlignmentFlag.AlignCenter,
                    txt,
                )
            hit_r = max(10.5, radius + 3.0)
            self._bar_rects.append((QRectF(pos.x() - hit_r, pos.y() - hit_r, 2 * hit_r, 2 * hit_r), pt["indices"]))
            self._bar_tooltips.append(f"{pt['label']}: {cnt:,}")

    def _scatter_indices_in_rect(self, box: QRectF) -> list[int]:
        if self._plot is None or self._plot.get("kind") != "scatter_2d":
            return []
        chart = self._scatter_plot_rect
        if chart.width() <= 0 or chart.height() <= 0:
            return []
        x_min, x_max, y_min, y_max, y_log = self._scatter_bounds
        x_span = max(1.0e-12, x_max - x_min)
        y_span = max(1.0e-12, y_max - y_min)
        x0 = x_min + (box.left() - chart.left()) / chart.width() * x_span
        x1 = x_min + (box.right() - chart.left()) / chart.width() * x_span
        yv0 = y_max - (box.bottom() - chart.top()) / chart.height() * y_span
        yv1 = y_max - (box.top() - chart.top()) / chart.height() * y_span
        lo_x, hi_x = min(x0, x1), max(x0, x1)
        lo_y, hi_y = min(yv0, yv1), max(yv0, yv1)
        if y_log:
            lo_y, hi_y = 10.0 ** lo_y, 10.0 ** hi_y
        selected: list[int] = []
        hi_id = self._highlight_group_id
        for grp in self._plot["groups"]:
            if hi_id and grp["id"] != hi_id:
                continue
            xs = grp["x"]
            ys = grp["y"]
            mask = (xs >= lo_x) & (xs <= hi_x) & (ys >= lo_y) & (ys <= hi_y)
            if np.any(mask):
                selected.extend(int(i) for i in grp["indices"][mask].tolist())
        return sorted(set(selected))

    def _scatter_nearest_info(self, pos: QPointF, max_px: float = 12.0) -> tuple[str, list[int]] | None:
        if self._plot is None or self._plot.get("kind") != "scatter_2d":
            return None
        chart = self._scatter_plot_rect
        if not chart.adjusted(-10, -10, 10, 10).contains(pos) or chart.width() <= 0 or chart.height() <= 0:
            return None
        x_min, x_max, y_min, y_max, y_log = self._scatter_bounds
        x_span = max(1.0e-12, x_max - x_min)
        y_span = max(1.0e-12, y_max - y_min)
        best_d2 = max_px * max_px
        best_tip = ""
        best_indices: list[int] = []
        hi_id = self._highlight_group_id
        for grp in self._plot["groups"]:
            if hi_id and grp["id"] != hi_id:
                continue
            xs = grp["x"]
            ys = grp["y"]
            pxs = chart.left() + chart.width() * (xs - x_min) / x_span
            if y_log:
                floor_y = 10.0 ** y_min
                pys = chart.bottom() - chart.height() * (np.log10(np.maximum(ys, floor_y)) - y_min) / y_span
            else:
                pys = chart.bottom() - chart.height() * (ys - y_min) / y_span
            d2 = (pxs - pos.x()) ** 2 + (pys - pos.y()) ** 2
            idx_min = int(np.argmin(d2))
            if float(d2[idx_min]) <= best_d2:
                best_d2 = float(d2[idx_min])
                near_mask = d2 <= (max_px * max_px)
                near_idxs = [int(i) for i in grp["indices"][near_mask].tolist()]
                best_indices = near_idxs
                xv = float(xs[idx_min])
                yv = float(ys[idx_min])
                fid = int(grp["indices"][idx_min])
                if len(near_idxs) > 1:
                    best_tip = f"{grp['label']} · ({xv:.4g}, {yv:.4g}) · #{fid} (+{len(near_idxs) - 1})"
                else:
                    best_tip = f"{grp['label']} · ({xv:.4g}, {yv:.4g}) · #{fid}"
        if best_indices:
            return best_tip, sorted(set(best_indices))
        return None

    def _draw_grid(
        self,
        painter: QPainter,
        chart: QRectF,
        *,
        horizontal: bool,
        axis_max: float | None = None,
        ticks: tuple[int, ...] | None = None,
    ) -> None:
        raw_max = max(self._plot["counts"]) if self._plot["counts"] and max(self._plot["counts"]) > 0 else 1.0
        if axis_max is None or ticks is None:
            axis_max, ticks = _nice_int_ticks(raw_max)
        metrics = QFontMetrics(painter.font())
        for tick in ticks:
            fraction = tick / axis_max if axis_max > 0 else 0.0
            label = f"{tick:,}"
            if horizontal:
                y = chart.bottom() - chart.height() * fraction
                painter.setPen(QPen(_GRID, 1))
                painter.drawLine(chart.left(), y, chart.right(), y)
                painter.setPen(_MUTED)
                painter.drawText(
                    QRectF(2, y - 8, chart.left() - 8, 16),
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                    label,
                )
            else:
                x = chart.left() + chart.width() * fraction
                painter.setPen(QPen(_GRID, 1))
                painter.drawLine(x, chart.top(), x, chart.bottom())
                width = metrics.horizontalAdvance(label) + 4
                painter.setPen(_MUTED)
                painter.drawText(
                    QRectF(x - width / 2, chart.bottom() + 3, width, 16),
                    Qt.AlignmentFlag.AlignCenter,
                    label,
                )
        painter.setPen(QPen(_AXIS, 1))
        painter.drawLine(chart.left(), chart.bottom(), chart.right(), chart.bottom())
        painter.drawLine(chart.left(), chart.top(), chart.left(), chart.bottom())

    def _draw_axis_labels(
        self,
        painter: QPainter,
        chart: QRectF,
        *,
        y_label_above: bool = False,
    ) -> None:
        axis_font = QFont(painter.font())
        axis_font.setPointSize(max(7, axis_font.pointSize() - 1))
        painter.setFont(axis_font)
        painter.setPen(_MUTED)
        x_label_y = min(float(self.height() - 17), float(chart.bottom() + 21.0))
        painter.drawText(
            QRectF(chart.left(), x_label_y, chart.width(), 15),
            Qt.AlignmentFlag.AlignCenter,
            self._plot["x_label"],
        )
        if y_label_above:
            y_label_rect = QRectF(chart.left(), chart.top() - 21, chart.width(), 15)
        else:
            y_label_rect = QRectF(8, 28, max(1, chart.left() - 12), 14)
        painter.drawText(y_label_rect, Qt.AlignmentFlag.AlignLeft, self._plot["y_label"])

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt hook
        if (
            event.button() == Qt.MouseButton.LeftButton
            and self._plot is not None
            and self._plot.get("kind") == "scatter_2d"
            and self._scatter_plot_rect.contains(event.position())
        ):
            self._brush_origin = event.position()
            self._brush_rect = QRectF(self._brush_origin, self._brush_origin)
            self.update()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 - Qt hook
        if event.button() == Qt.MouseButton.LeftButton:
            if self._plot is not None and self._plot.get("kind") == "scatter_2d":
                point = event.position()
                origin = self._brush_origin
                self._brush_origin = None
                if origin is not None:
                    box = QRectF(origin, point).normalized().intersected(self._scatter_plot_rect)
                    self._brush_rect = QRectF()
                    if box.width() >= 6 and box.height() >= 6:
                        self._selected_brush_rect = box
                        indices = self._scatter_indices_in_rect(box)
                        self.update()
                        self.selectedGroupSignal.emit(indices)
                        super().mouseReleaseEvent(event)
                        return
                    self._selected_brush_rect = QRectF()
                    hit = self._scatter_nearest_info(point)
                    self.update()
                    self.selectedGroupSignal.emit(hit[1] if hit is not None else [])
                    super().mouseReleaseEvent(event)
                    return
            point = event.position()
            for index, (rect, structure_indices) in enumerate(self._bar_rects):
                if rect.contains(point):
                    if structure_indices is not None:
                        self._focused_bar_index = index
                        self._selected_bar_index = index
                        self.setFocus(Qt.FocusReason.MouseFocusReason)
                        self.update()
                        self.selectedGroupSignal.emit(list(structure_indices))
                    break
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt hook
        if self._bar_rects and event.key() in {
            Qt.Key.Key_Left,
            Qt.Key.Key_Up,
            Qt.Key.Key_Right,
            Qt.Key.Key_Down,
        }:
            step = -1 if event.key() in {Qt.Key.Key_Left, Qt.Key.Key_Up} else 1
            self._focused_bar_index = (
                self._focused_bar_index + step
            ) % len(self._bar_rects)
            self.update()
            event.accept()
            return
        if self._bar_rects and event.key() in {
            Qt.Key.Key_Return,
            Qt.Key.Key_Enter,
            Qt.Key.Key_Space,
        }:
            indices = self._bar_rects[self._focused_bar_index][1]
            if indices is not None:
                self._selected_bar_index = self._focused_bar_index
                self.update()
                self.selectedGroupSignal.emit(list(indices))
            event.accept()
            return
        super().keyPressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt hook
        point = event.position()
        if self._plot is not None and self._plot.get("kind") == "scatter_2d":
            if self._brush_origin is not None:
                self._brush_rect = QRectF(self._brush_origin, point).normalized().intersected(
                    self._scatter_plot_rect
                )
                self.setCursor(Qt.CursorShape.CrossCursor)
                self.update()
                return
            in_plot = self._scatter_plot_rect.contains(point)
            self.setCursor(
                Qt.CursorShape.CrossCursor if in_plot else Qt.CursorShape.ArrowCursor
            )
            hit = self._scatter_nearest_info(point) if in_plot else None
            self.setToolTip(hit[0] if hit is not None else "")
            return
        tooltip = ""
        hovered: int | None = None
        clickable = False
        for index, (rect, structure_indices) in enumerate(self._bar_rects):
            if rect.contains(point):
                tooltip = self._bar_tooltips[index]
                hovered = index
                clickable = structure_indices is not None
                break
        if hovered != self._hovered_bar_index:
            self._hovered_bar_index = hovered
            self.update()
        self.setCursor(
            Qt.CursorShape.PointingHandCursor
            if clickable
            else Qt.CursorShape.ArrowCursor
        )
        self.setToolTip(tooltip)
        super().mouseMoveEvent(event)
