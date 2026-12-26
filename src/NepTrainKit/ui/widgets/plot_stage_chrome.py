"""Native Qt plot stage header HUD and floating outlier callout pill.

Provides lightweight, palette-aligned Qt chrome that wraps ``VispyCanvas`` inside
:class:`~NepTrainKit.ui.views.nep.NepResultPlotWidget` without duplicating
status-bar frame counts or toolbar max-error actions.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import re
from typing import Any

import numpy as np
from PySide6.QtCore import QCoreApplication, QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFontDatabase,
    QImage,
    QPainter,
    QPainterPath,
    QPen,
)
from PySide6.QtWidgets import (
    QBoxLayout,
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLayout,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from NepTrainKit import palette
from NepTrainKit.core.io.selection import is_parity_plot, plot_x_coordinates
from NepTrainKit.ui.canvas.sampling import plot_sample_indices


def _monospace_font_family() -> str:
    """Return the platform's native fixed-width font family without alias warnings."""
    family = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont).family()
    return f'"{family}", monospace' if family else "monospace"

_CANONICAL_UNITS: dict[str, tuple[str, str, float]] = {
    # key -> (display_unit, metric_unit, scale)
    "energy": ("eV/atom", "meV/atom", 1000.0),
    "force": ("eV/Å", "meV/Å", 1000.0),
    "virial": ("eV/atom", "meV/atom", 1000.0),
    "stress": ("GPa", "MPa", 1000.0),
    "mforce": ("eV/μB", "meV/μB", 1000.0),
    "spin": ("eV/μB", "meV/μB", 1000.0),
    "dipole": ("a.u./atom", "m.a.u./atom", 1000.0),
    "polar diag": ("a.u./atom", "m.a.u./atom", 1000.0),
    "polar nodiag": ("a.u./atom", "m.a.u./atom", 1000.0),
    "bec": ("e", "e", 1.0),
}

_DIRECTION_ARROWS: dict[str, str] = {
    "↙": "↙",
    "↗": "↗",
    "↖": "↖",
    "↘": "↘",
    "←": "←",
    "→": "→",
    "↑": "↑",
    "↓": "↓",
    "⚠": "⚠",
    "sw": "↙",
    "low": "↙",
    "bottom-left": "↙",
    "bottom_left": "↙",
    "lower-left": "↙",
    "lower_left": "↙",
    "down-left": "↙",
    "down_left": "↙",
    "left-down": "↙",
    "left_down": "↙",
    "ne": "↗",
    "high": "↗",
    "top-right": "↗",
    "top_right": "↗",
    "upper-right": "↗",
    "upper_right": "↗",
    "up-right": "↗",
    "up_right": "↗",
    "right-up": "↗",
    "right_up": "↗",
    "nw": "↖",
    "top-left": "↖",
    "top_left": "↖",
    "upper-left": "↖",
    "upper_left": "↖",
    "up-left": "↖",
    "up_left": "↖",
    "left-up": "↖",
    "left_up": "↖",
    "se": "↘",
    "bottom-right": "↘",
    "bottom_right": "↘",
    "lower-right": "↘",
    "lower_right": "↘",
    "down-right": "↘",
    "down_right": "↘",
    "right-down": "↘",
    "right_down": "↘",
    "w": "←",
    "left": "←",
    "e": "→",
    "right": "→",
    "n": "↑",
    "up": "↑",
    "top": "↑",
    "above": "↑",
    "s": "↓",
    "down": "↓",
    "bottom": "↓",
    "below": "↓",
}

_METRIC_PREFIX_RE = re.compile(r"^(?:rmse|mae|r\^?2|r²)\s*[:=]\s*", re.IGNORECASE)


def normalize_range_mode(mode: object) -> str:
    """Normalize a plot range mode token to ``'smart'`` or ``'full'``."""
    return "full" if str(mode or "").strip().lower() == "full" else "smart"


def normalize_thumbnail_dock(dock: object) -> str:
    """Normalize a thumbnail dock token to ``'bottom'`` or ``'side'``."""
    return "side" if str(dock or "").strip().lower() in {"side", "right"} else "bottom"


def resolve_direction_arrow(direction: object) -> str:
    """Map a direction hint or unicode arrow to a crisp directional glyph."""
    token = str(direction or "").strip()
    if not token:
        return "⚠"
    direct = _DIRECTION_ARROWS.get(token)
    if direct is not None:
        return direct
    lowered = token.lower()
    return _DIRECTION_ARROWS.get(lowered, "⚠")


def _clean_metric_value(text: object) -> str:
    """Strip redundant labels and empty placeholders from formatted metric values."""
    cleaned = str(text or "").strip()
    if not cleaned or cleaned in {"—", "-", "nan", "NaN", "None"}:
        return ""
    cleaned = _METRIC_PREFIX_RE.sub("", cleaned).strip()
    if not cleaned or cleaned in {"—", "-", "nan", "NaN"}:
        return ""
    return cleaned


def _humanize_plot_title(title: str, display_title: str) -> str:
    """Return a clean human-readable fallback title for non-canonical plots."""
    candidate = (display_title or title or "").strip()
    if not candidate:
        return ""
    if "_" in candidate and " " not in candidate:
        words = [word for word in candidate.split("_") if word]
        if words and all(word.islower() for word in words):
            return " ".join(word.capitalize() for word in words)
        return " ".join(words)
    if candidate.islower():
        return candidate.capitalize()
    return candidate


def _extract_xy_arrays(dataset: Any) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Use the same axes as the main plot, including DeepMD and unlabelled frames."""
    if dataset is None:
        return None, None
    try:
        cols = int(getattr(dataset, "cols", 0) or 0)
        now_data = getattr(dataset, "now_data", None)
        if cols > 0 and now_data is not None:
            arr = np.asarray(now_data, dtype=np.float64)
            if arr.ndim == 2 and arr.shape[0] > 0 and arr.shape[1] >= 2 * cols:
                y_vals = arr[:, getattr(dataset, "y_cols", slice(None, cols))].ravel()
                if hasattr(dataset, "x_cols"):
                    x_vals = plot_x_coordinates(dataset, arr)
                else:
                    x_vals = arr[:, cols : 2 * cols].ravel()
                return x_vals, y_vals
    except Exception:
        pass

    try:
        raw_x = getattr(dataset, "x", None)
        raw_y = getattr(dataset, "y", None)
        if raw_x is not None and raw_y is not None:
            x_vals = np.asarray(raw_x, dtype=np.float64).ravel()
            y_vals = np.asarray(raw_y, dtype=np.float64).ravel()
            count = min(x_vals.size, y_vals.size)
            if count > 0:
                return x_vals[:count], y_vals[:count]
    except Exception:
        pass
    return None, None


def _format_metric_value(
    value: float,
    display_unit: str,
    metric_unit: str,
    metric_scale: float,
) -> str:
    """Format an error metric, promoting milli-units to base units when ``|value| >= 1.0``."""
    if not np.isfinite(value):
        return ""
    if metric_scale > 1.0 and display_unit and abs(value) >= 1.0:
        if abs(value) >= 10000.0:
            return f"{value:.2e} {display_unit}".strip()
        return f"{value:.2f} {display_unit}".strip()
    scaled = value * metric_scale
    if abs(scaled) >= 10000.0:
        return f"{scaled:.2e} {metric_unit}".strip()
    return f"{scaled:.2f} {metric_unit}".strip()


def compute_fallback_dataset_metrics(dataset: Any) -> dict[str, Any]:
    """Compute a ``get_dataset_metrics``-compatible payload for mock or legacy canvases."""
    if dataset is None:
        return {
            "title": "",
            "display_title": "",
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

    title = str(getattr(dataset, "title", "") or "").strip()
    display_title = str(getattr(dataset, "display_title", title) or title).strip()
    key = title.lower()
    is_descriptor = key == "descriptor"
    prediction_only = bool(getattr(dataset, "prediction_only", False))
    parity = is_parity_plot(dataset) and not is_descriptor
    show_rmse = bool(getattr(dataset, "show_rmse", parity))

    unit_info = _CANONICAL_UNITS.get(key)
    if unit_info is None and "polar" in key:
        unit_info = ("a.u./atom", "m.a.u./atom", 1000.0)
    display_unit = unit_info[0] if unit_info is not None else ""
    metric_unit = unit_info[1] if unit_info is not None else display_unit
    metric_scale = unit_info[2] if unit_info is not None else 1.0

    if not parity or not show_rmse:
        return {
            "title": title,
            "display_title": display_title,
            "unit": display_unit,
            "parity": parity,
            "prediction_only": prediction_only,
            "has_metrics": False,
            "rmse": float("nan"),
            "rmse_text": "",
            "mae": float("nan"),
            "mae_text": "",
            "r2": float("nan"),
            "r2_text": "",
        }

    rmse = float("nan")
    rmse_text = ""
    mae = float("nan")
    mae_text = ""
    r2 = float("nan")
    r2_text = ""

    get_formatted_rmse = getattr(dataset, "get_formart_rmse", None)
    if callable(get_formatted_rmse):
        try:
            rmse_text = _clean_metric_value(get_formatted_rmse())
        except Exception:
            rmse_text = ""

    get_rmse_fn = getattr(dataset, "get_rmse", None)
    if callable(get_rmse_fn):
        try:
            val = float(get_rmse_fn())
            if np.isfinite(val):
                rmse = val
        except Exception:
            pass

    x_vals, y_vals = _extract_xy_arrays(dataset)
    if x_vals is not None and y_vals is not None:
        mask = np.isfinite(x_vals) & np.isfinite(y_vals)
        if np.any(mask):
            x_f = x_vals[mask]
            y_f = y_vals[mask]
            diff = y_f - x_f
            if not np.isfinite(rmse):
                rmse = float(np.sqrt(np.mean(diff * diff)))
            mae = float(np.mean(np.abs(diff)))
            ss_res = float(np.sum(diff * diff))
            x_mean = float(np.mean(x_f))
            ss_tot = float(np.sum((x_f - x_mean) ** 2))
            if ss_tot > 0.0:
                r2 = float(1.0 - ss_res / ss_tot)

    should_promote_rmse = (
        np.isfinite(rmse)
        and metric_scale > 1.0
        and bool(display_unit)
        and abs(rmse) >= 1.0
    )
    if np.isfinite(rmse) and (should_promote_rmse or not rmse_text):
        rmse_text = _format_metric_value(rmse, display_unit, metric_unit, metric_scale)
    if np.isfinite(mae):
        mae_text = _format_metric_value(mae, display_unit, metric_unit, metric_scale)
    if np.isfinite(r2):
        r2_text = f"{r2:.4f}"

    has_metrics = bool(rmse_text or mae_text or r2_text)
    return {
        "title": title,
        "display_title": display_title,
        "unit": display_unit,
        "parity": parity,
        "has_metrics": has_metrics,
        "rmse": rmse,
        "rmse_text": rmse_text,
        "mae": mae,
        "mae_text": mae_text,
        "r2": r2,
        "r2_text": r2_text,
    }


class _CompactSegmentedPill(QFrame):
    """Lightweight 2-option segmented toggle pill styled with palette tokens."""

    valueRequested = Signal(str)

    def __init__(
        self,
        options: tuple[tuple[str, str, str], ...],
        *,
        object_name: str,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._object_name = object_name
        self._compact = False
        self.setObjectName(object_name)
        self.setFixedHeight(28)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self._value = options[0][0] if options else ""
        self._buttons: dict[str, QPushButton] = {}
        self._group = QButtonGroup(self)
        self._group.setExclusive(True)

        self._layout = QHBoxLayout(self)
        self._layout.setContentsMargins(3, 2, 3, 2)
        self._layout.setSpacing(3)

        for index, (value, label, tooltip) in enumerate(options):
            button = QPushButton(label, self)
            button.setObjectName(f"{object_name}_{value}")
            button.setCheckable(True)
            button.setFlat(True)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            button.setToolTip(tooltip)
            button.setFixedHeight(22)
            button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
            button.clicked.connect(lambda _checked=False, v=value: self._handle_click(v))
            self._group.addButton(button, index)
            self._buttons[value] = button
            self._layout.addWidget(button)

        self._apply_style()
        if self._value:
            self.set_value(self._value)

    def is_compact(self) -> bool:
        """Return whether tighter padding is active for narrow widths."""
        return self._compact

    def set_compact(self, compact: bool) -> None:
        """Toggle tighter padding/spacing when the parent header is narrow."""
        target = bool(compact)
        if target == self._compact:
            return
        self._compact = target
        self._apply_style()

    def _apply_style(self) -> None:
        object_name = self._object_name
        if self._compact:
            self._layout.setContentsMargins(2, 2, 2, 2)
            self._layout.setSpacing(2)
            outer_radius = 6
            inner_radius = 4
            font_size = "11px"
            h_padding = 6
        else:
            self._layout.setContentsMargins(3, 2, 3, 2)
            self._layout.setSpacing(3)
            outer_radius = 7
            inner_radius = 5
            font_size = "11.5px"
            h_padding = 10

        self.setStyleSheet(
            f"QFrame#{object_name} {{"
            f" background-color: {palette.SURFACE_SUBTLE};"
            f" border: 1px solid {palette.BORDER};"
            f" border-radius: {outer_radius}px;"
            f"}}"
            f"QFrame#{object_name} QPushButton {{"
            f" background-color: transparent;"
            f" border: 1px solid transparent;"
            f" border-radius: {inner_radius}px;"
            f" color: {palette.TEXT_SECONDARY};"
            f" font-size: {font_size};"
            f" font-weight: 500;"
            f" min-width: 0px;"
            f" padding: 0 {h_padding}px;"
            f"}}"
            f"QFrame#{object_name} QPushButton:hover:!checked {{"
            f" background-color: {palette.SURFACE_HOVER};"
            f" color: {palette.TEXT_PRIMARY};"
            f"}}"
            f"QFrame#{object_name} QPushButton:checked {{"
            f" background-color: {palette.ACCENT_SOFT};"
            f" border: 1px solid {palette.ACCENT_BORDER};"
            f" color: {palette.ACCENT_PRESSED};"
            f" font-weight: 600;"
            f"}}"
        )
        for button in self._buttons.values():
            button.ensurePolished()
            button.updateGeometry()
        self._layout.invalidate()
        self._layout.activate()
        self.updateGeometry()

    def value(self) -> str:
        """Return the currently selected option value."""
        return self._value

    def button_for(self, value: str) -> QPushButton | None:
        """Return the QPushButton corresponding to ``value``."""
        return self._buttons.get(value)

    def set_value(self, value: str) -> None:
        """Select ``value`` programmatically without emitting ``valueRequested``."""
        button = self._buttons.get(value)
        if button is None:
            return
        self._value = value
        blocked = self._group.blockSignals(True)
        try:
            button.setChecked(True)
        finally:
            self._group.blockSignals(blocked)

    def _handle_click(self, value: str) -> None:
        self.set_value(value)
        self.valueRequested.emit(value)


class PlotStageHeaderBar(QFrame):
    """Single-row scientific HUD header for the active NEP result plot."""

    rangeModeRequested = Signal(str)
    thumbnailDockRequested = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("plotStageHeaderBar")
        self.setFixedHeight(40)
        self.setMinimumWidth(0)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self._has_metrics = False
        self._unit_text = ""
        self._rmse_text = ""
        self._mae_text = ""
        self._r2_text = ""

        self.setStyleSheet(
            f"QFrame#plotStageHeaderBar {{"
            f" background-color: {palette.SURFACE};"
            f" border: none;"
            f" border-bottom: 1px solid {palette.BORDER};"
            f" border-top-left-radius: 7px;"
            f" border-top-right-radius: 7px;"
            f"}}"
        )

        layout = QHBoxLayout(self)
        layout.setSizeConstraint(QLayout.SizeConstraint.SetNoConstraint)
        layout.setContentsMargins(14, 0, 12, 0)
        layout.setSpacing(8)

        # Left zone: normalized scientific title + unit / subtitle caption
        self.title_label = QLabel(self)
        self.title_label.setObjectName("PlotTitleLabel")
        self.title_label.setMinimumWidth(0)
        self.title_label.setStyleSheet(
            f"QLabel#PlotTitleLabel {{"
            f" background: transparent;"
            f" border: none;"
            f" color: {palette.TEXT_PRIMARY};"
            f" font-size: 13px;"
            f" font-weight: 700;"
            f"}}"
        )
        layout.addWidget(self.title_label, 0, Qt.AlignmentFlag.AlignVCenter)

        self.unit_label = QLabel(self)
        self.unit_label.setObjectName("plotUnitLabel")
        self.unit_label.setMinimumWidth(0)
        self.unit_label.setStyleSheet(
            f"QLabel#plotUnitLabel {{"
            f" background: transparent;"
            f" border: none;"
            f" color: {palette.TEXT_SECONDARY};"
            f" font-size: 11.5px;"
            f" font-weight: 500;"
            f" padding-left: 3px;"
            f"}}"
        )
        self.unit_label.hide()
        layout.addWidget(self.unit_label, 0, Qt.AlignmentFlag.AlignVCenter)

        layout.addStretch(1)

        # Right zone: read-only parity fit chips (RMSE / MAE / R²)
        self.metrics_container = QWidget(self)
        self.metrics_container.setObjectName("plotMetricsContainer")
        self.metrics_container.setStyleSheet("background: transparent; border: none;")
        metrics_layout = QHBoxLayout(self.metrics_container)
        metrics_layout.setContentsMargins(0, 0, 0, 0)
        metrics_layout.setSpacing(6)

        mono_family = _monospace_font_family()
        self.rmse_chip = QLabel(self.metrics_container)
        self.rmse_chip.setObjectName("plotRmseChip")
        self.rmse_chip.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.rmse_chip.setFixedHeight(24)
        self.rmse_chip.setStyleSheet(
            f"QLabel#plotRmseChip {{"
            f" background-color: {palette.ACCENT_SOFT};"
            f" border: 1px solid {palette.ACCENT_BORDER};"
            f" border-radius: 6px;"
            f" color: {palette.ACCENT_PRESSED};"
            f" font-family: {mono_family};"
            f" font-size: 11px;"
            f" font-weight: 700;"
            f" padding: 0 8px;"
            f"}}"
        )
        metrics_layout.addWidget(self.rmse_chip)

        neutral_chip_style = (
            f" background-color: {palette.SURFACE_SUBTLE};"
            f" border: 1px solid {palette.BORDER};"
            f" border-radius: 6px;"
            f" color: {palette.TEXT_PRIMARY};"
            f" font-family: {mono_family};"
            f" font-size: 11px;"
            f" font-weight: 500;"
            f" padding: 0 8px;"
        )
        self.mae_chip = QLabel(self.metrics_container)
        self.mae_chip.setObjectName("plotMaeChip")
        self.mae_chip.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.mae_chip.setFixedHeight(24)
        self.mae_chip.setStyleSheet(f"QLabel#plotMaeChip {{{neutral_chip_style}}}")
        metrics_layout.addWidget(self.mae_chip)

        self.r2_chip = QLabel(self.metrics_container)
        self.r2_chip.setObjectName("plotR2Chip")
        self.r2_chip.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.r2_chip.setFixedHeight(24)
        self.r2_chip.setStyleSheet(f"QLabel#plotR2Chip {{{neutral_chip_style}}}")
        metrics_layout.addWidget(self.r2_chip)

        self.metrics_container.hide()
        layout.addWidget(self.metrics_container, 0, Qt.AlignmentFlag.AlignVCenter)

        self.controls_divider = QFrame(self)
        self.controls_divider.setObjectName("plotHeaderDivider")
        self.controls_divider.setFixedSize(1, 18)
        self.controls_divider.setStyleSheet(
            f"QFrame#plotHeaderDivider {{ background-color: {palette.BORDER}; border: none; }}"
        )
        self.controls_divider.hide()
        layout.addWidget(self.controls_divider, 0, Qt.AlignmentFlag.AlignVCenter)

        # Compact segmented controls: Focus Mode + Thumbnail Dock
        self._controls_container = QWidget(self)
        self._controls_container.setObjectName("plotHeaderControls")
        self._controls_container.setStyleSheet("background: transparent; border: none;")
        self._controls_layout = QHBoxLayout(self._controls_container)
        self._controls_layout.setContentsMargins(0, 0, 0, 0)
        self._controls_layout.setSpacing(10)

        self.range_mode_control = _CompactSegmentedPill(
            (
                (
                    "smart",
                    self.tr("Smart Focus"),
                    self.tr(
                        "Auto-focus the 99.5% core cluster and show a callout pill when extreme outliers sit outside view."
                    ),
                ),
                (
                    "full",
                    self.tr("Full Range"),
                    self.tr(
                        "Show 100% of the full min-max data range, including extreme outliers."
                    ),
                ),
            ),
            object_name="plotRangeModeControl",
            parent=self._controls_container,
        )
        self.range_mode_control.valueRequested.connect(self.rangeModeRequested.emit)
        self.smart_focus_button = self.range_mode_control.button_for("smart")
        self.full_range_button = self.range_mode_control.button_for("full")
        self._controls_layout.addWidget(self.range_mode_control, 0, Qt.AlignmentFlag.AlignVCenter)

        self.thumbnail_dock_control = _CompactSegmentedPill(
            (
                (
                    "bottom",
                    self.tr("Bottom"),
                    self.tr("Dock thumbnail plots in a bottom horizontal strip."),
                ),
                (
                    "side",
                    self.tr("Right"),
                    self.tr(
                        "Dock thumbnail plots in a right vertical column for a ~1:1 parity aspect ratio."
                    ),
                ),
            ),
            object_name="plotThumbnailDockControl",
            parent=self._controls_container,
        )
        self.thumbnail_dock_control.valueRequested.connect(self.thumbnailDockRequested.emit)
        self.dock_bottom_button = self.thumbnail_dock_control.button_for("bottom")
        self.dock_side_button = self.thumbnail_dock_control.button_for("side")
        self._controls_layout.addWidget(
            self.thumbnail_dock_control, 0, Qt.AlignmentFlag.AlignVCenter
        )
        layout.addWidget(self._controls_container, 0, Qt.AlignmentFlag.AlignVCenter)

    @property
    def range_mode(self) -> str:
        """Current range focus mode shown by the segmented switch."""
        return self.range_mode_control.value()

    @property
    def thumbnail_dock(self) -> str:
        """Current thumbnail dock position shown by the segmented switch."""
        return self.thumbnail_dock_control.value()

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt override
        return QSize(0, self.height() or 40)

    def has_visible_metrics(self) -> bool:
        """Return whether parity fit metric chips are currently displayed."""
        return bool(self._has_metrics and not self.metrics_container.isHidden())

    def set_range_mode(self, mode: str) -> None:
        """Synchronize the Smart Focus / Full Range segmented control."""
        self.range_mode_control.set_value(normalize_range_mode(mode))

    def set_thumbnail_dock(self, dock: str) -> None:
        """Synchronize the Bottom / Right thumbnail dock segmented control."""
        self.thumbnail_dock_control.set_value(normalize_thumbnail_dock(dock))

    def _resolve_title_and_unit(
        self,
        raw_title: str,
        raw_display_title: str,
        raw_unit: str,
    ) -> tuple[str, str]:
        key = raw_title.strip().lower()
        display_key = raw_display_title.strip().lower()
        canonical_titles: dict[str, tuple[str, str, set[str]]] = {
            "descriptor": (
                self.tr("Descriptor Space (PCA)"),
                self.tr("2D structural projection"),
                {"descriptor", "descriptor space", "descriptor (pca)", "descriptor space (pca)"},
            ),
            "phase_space": (
                self.tr("Phase Space"),
                "",
                {"phase_space", "phase space"},
            ),
            "energy": (self.tr("Energy Parity"), "eV/atom", {"energy", "energy parity"}),
            "force": (self.tr("Force Parity"), "eV/Å", {"force", "force parity"}),
            "virial": (self.tr("Virial Parity"), "eV/atom", {"virial", "virial parity"}),
            "stress": (self.tr("Stress Parity"), "GPa", {"stress", "stress parity"}),
            "mforce": (
                self.tr("Magnetic Force Parity"),
                "eV/μB",
                {"mforce", "magnetic force", "magnetic force parity"},
            ),
            "spin": (
                self.tr("Magnetic Force Parity"),
                "eV/μB",
                {"spin", "magnetic force", "magnetic force parity"},
            ),
            "dipole": (self.tr("Dipole Parity"), "a.u./atom", {"dipole", "dipole parity"}),
            "polar diag": (
                self.tr("Polarizability Parity (Diag)"),
                "a.u./atom",
                {"polar diag", "polarizability diag", "polarizability (diag)", "polarizability parity (diag)"},
            ),
            "polar nodiag": (
                self.tr("Polarizability Parity (Off-Diag)"),
                "a.u./atom",
                {
                    "polar nodiag",
                    "polarizability nodiag",
                    "polarizability (off-diag)",
                    "polarizability parity (off-diag)",
                },
            ),
            "bec": (
                self.tr("Born Effective Charge Parity"),
                "e",
                {"bec", "born effective charge", "born effective charge parity"},
            ),
        }

        canonical = canonical_titles.get(key)
        if canonical is not None:
            default_title, default_unit, aliases = canonical
            # Use canonical localized scientific title unless a distinct custom title was supplied.
            if not display_key or display_key in aliases or display_key == default_title.lower():
                title_text = default_title
            else:
                title_text = raw_display_title.strip()
            # The error badges can use milli-units while the axes stay in base units.
            return title_text, (default_unit or raw_unit.strip())

        title_text = _humanize_plot_title(raw_title, raw_display_title)
        return title_text, raw_unit.strip()

    def clear(self) -> None:
        """Clear displayed plot metadata and hide parity metric chips."""
        self._has_metrics = False
        self._unit_text = ""
        self._rmse_text = ""
        self._mae_text = ""
        self._r2_text = ""
        self.title_label.setText("")
        self.unit_label.setText("")
        self.unit_label.hide()
        self.rmse_chip.setText("")
        self.rmse_chip.hide()
        self.mae_chip.setText("")
        self.mae_chip.hide()
        self.r2_chip.setText("")
        self.r2_chip.hide()
        self.metrics_container.hide()
        self.controls_divider.hide()

    def _required_row_width(self) -> int:
        """Compute the exact row width from currently visible header widgets."""
        layout = self.layout()
        margins = layout.contentsMargins() if layout is not None else None
        spacing = layout.spacing() if layout is not None else 8
        width = (margins.left() + margins.right()) if margins is not None else 26

        visible_widths = [
            widget.sizeHint().width()
            for widget in (
                self.title_label,
                self.unit_label,
                self.controls_divider,
            )
            if not widget.isHidden()
        ]

        if not self.metrics_container.isHidden():
            m_layout = self.metrics_container.layout()
            m_spacing = m_layout.spacing() if m_layout is not None else 6
            chip_widths = [
                chip.sizeHint().width()
                for chip in (self.rmse_chip, self.mae_chip, self.r2_chip)
                if not chip.isHidden()
            ]
            if chip_widths:
                visible_widths.append(
                    sum(chip_widths) + m_spacing * (len(chip_widths) - 1)
                )

        if not self._controls_container.isHidden():
            c_spacing = self._controls_layout.spacing()
            control_widths = [
                control.sizeHint().width()
                for control in (self.range_mode_control, self.thumbnail_dock_control)
                if not control.isHidden()
            ]
            if control_widths:
                visible_widths.append(
                    sum(control_widths) + c_spacing * (len(control_widths) - 1)
                )

        if not visible_widths:
            return width
        # Include the stretch item between the left and right zones in gap count.
        return width + sum(visible_widths) + spacing * len(visible_widths)

    def _sync_responsive_visibility(self) -> None:
        """Progressively compact secondary captions/chips when the plot pane is narrow."""
        layout = self.layout()
        if layout is not None:
            layout.setContentsMargins(14, 0, 12, 0)
            layout.setSpacing(8)
        self.range_mode_control.set_compact(False)
        self.thumbnail_dock_control.set_compact(False)
        self._controls_layout.setSpacing(10)

        self.unit_label.setVisible(bool(self._unit_text))
        self.rmse_chip.setVisible(bool(self._has_metrics and self._rmse_text))
        self.mae_chip.setVisible(bool(self._has_metrics and self._mae_text))
        self.r2_chip.setVisible(bool(self._has_metrics and self._r2_text))
        self.metrics_container.setVisible(self._has_metrics)
        self.controls_divider.setVisible(self._has_metrics)

        if self.isVisible() and self.width() > 0:
            available = self.width()
            for secondary in (self.unit_label, self.mae_chip, self.r2_chip):
                if self._required_row_width() <= available:
                    break
                if not secondary.isHidden():
                    secondary.hide()

            if available < 420 or self._required_row_width() > available:
                self.range_mode_control.set_compact(True)
                self.thumbnail_dock_control.set_compact(True)
                self._controls_layout.setSpacing(6)
                if layout is not None:
                    layout.setContentsMargins(8, 0, 8, 0)
                    layout.setSpacing(4)

            if self._required_row_width() > available and self._has_metrics:
                self.rmse_chip.hide()
                self.metrics_container.hide()
                self.controls_divider.hide()

        if self.metrics_container.layout() is not None:
            self.metrics_container.layout().invalidate()
        self._controls_layout.invalidate()
        if layout is not None:
            layout.invalidate()

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt override
        super().resizeEvent(event)
        self._sync_responsive_visibility()

    def showEvent(self, event) -> None:  # noqa: N802 - Qt override
        super().showEvent(event)
        self._sync_responsive_visibility()

    def update_metrics(
        self,
        metrics: Mapping[str, Any] | None,
        *,
        range_mode: str | None = None,
        thumbnail_dock: str | None = None,
    ) -> None:
        """Refresh the header title, unit, parity metric chips, and mode toggles."""
        if range_mode is not None:
            self.set_range_mode(range_mode)
        if thumbnail_dock is not None:
            self.set_thumbnail_dock(thumbnail_dock)

        if not isinstance(metrics, Mapping):
            self.clear()
            return

        raw_title = str(metrics.get("title") or "").strip()
        raw_display = str(metrics.get("display_title") or raw_title).strip()
        raw_unit = str(metrics.get("unit") or "").strip()

        title_text, unit_text = self._resolve_title_and_unit(raw_title, raw_display, raw_unit)
        if metrics.get("prediction_only"):
            title_text = self.tr("{property} · Prediction only (no reference)").format(
                property=_spark_card_title(metrics, raw_title)
            )
        if metrics.get("unverified_output"):
            title_text += " · " + QCoreApplication.translate("ShowNepWidget", "Unverified .out")
        self._unit_text = unit_text
        self.title_label.setText(title_text)
        self.title_label.setToolTip(f"{title_text} ({unit_text})" if unit_text else title_text)
        self.unit_label.setText(unit_text)

        has_metrics = bool(metrics.get("has_metrics", False))
        rmse_val = _clean_metric_value(metrics.get("rmse_text")) if has_metrics else ""
        mae_val = _clean_metric_value(metrics.get("mae_text")) if has_metrics else ""
        r2_val = _clean_metric_value(metrics.get("r2_text")) if has_metrics else ""
        self._rmse_text = rmse_val
        self._mae_text = mae_val
        self._r2_text = r2_val

        summary_parts = []
        if rmse_val:
            rmse_label = f"RMSE: {rmse_val}"
            self.rmse_chip.setText(rmse_label)
            summary_parts.append(rmse_label)
        else:
            self.rmse_chip.setText("")

        if mae_val:
            mae_label = f"MAE: {mae_val}"
            self.mae_chip.setText(mae_label)
            summary_parts.append(mae_label)
        else:
            self.mae_chip.setText("")

        if r2_val:
            r2_label = f"R²: {r2_val}"
            self.r2_chip.setText(r2_label)
            summary_parts.append(r2_label)
        else:
            self.r2_chip.setText("")

        metrics_tooltip = " · ".join(summary_parts)
        for chip in (self.rmse_chip, self.mae_chip, self.r2_chip):
            chip.setToolTip(metrics_tooltip)

        any_metric = bool(has_metrics and (rmse_val or mae_val or r2_val))
        self._has_metrics = any_metric
        self.metrics_container.setVisible(any_metric)
        self.controls_divider.setVisible(any_metric)
        self._sync_responsive_visibility()


class OutlierCalloutPill(QPushButton):
    """Floating interactive pill notifying when Smart Focus clips extreme outliers."""

    rangeModeToggleRequested = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("outlierCalloutPill")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setFixedHeight(26)
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        self._current_mode = "smart"
        self._target_mode: str | None = None
        self._style_variant: str | None = None
        self.clicked.connect(self._on_clicked)
        self._apply_style("warning")
        self.hide()

    @property
    def target_mode(self) -> str | None:
        """Range mode that clicking this pill will request (``'full'`` or ``'smart'``)."""
        return self._target_mode

    def _apply_style(self, variant: str) -> None:
        if variant == self._style_variant:
            return
        self._style_variant = variant
        if variant == "full_return":
            self.setStyleSheet(
                f"QPushButton#outlierCalloutPill {{"
                f" background-color: {palette.ACCENT_SOFT};"
                f" border: 1px solid {palette.ACCENT_BORDER};"
                f" border-radius: 8px;"
                f" color: {palette.ACCENT_PRESSED};"
                f" font-size: 11.5px;"
                f" font-weight: 600;"
                f" padding: 0 11px;"
                f"}}"
                f"QPushButton#outlierCalloutPill:hover {{"
                f" background-color: {palette.SURFACE_ACTIVE};"
                f" border: 1px solid {palette.ACCENT};"
                f"}}"
                f"QPushButton#outlierCalloutPill:pressed {{"
                f" background-color: {palette.ACCENT_BORDER};"
                f" border: 1px solid {palette.ACCENT_PRESSED};"
                f" color: {palette.TEXT_PRIMARY};"
                f"}}"
            )
            return

        self.setStyleSheet(
            f"QPushButton#outlierCalloutPill {{"
            f" background-color: {palette.WARNING_SOFT};"
            f" border: 1px solid {palette.WARNING_BORDER};"
            f" border-radius: 8px;"
            f" color: {palette.WARNING_STRONG};"
            f" font-size: 11.5px;"
            f" font-weight: 700;"
            f" padding: 0 11px;"
            f"}}"
            f"QPushButton#outlierCalloutPill:hover {{"
            f" background-color: {palette.WARNING_SOFT};"
            f" border: 1px solid {palette.WARNING};"
            f"}}"
            f"QPushButton#outlierCalloutPill:pressed {{"
            f" background-color: {palette.WARNING_BORDER};"
            f" border: 1px solid {palette.WARNING};"
            f"}}"
        )

    def _on_clicked(self) -> None:
        if self._target_mode is not None:
            self.rangeModeToggleRequested.emit(self._target_mode)

    def update_summary(
        self,
        summary: Mapping[str, Any] | None,
        *,
        has_dataset: bool = True,
    ) -> None:
        """Update visibility, styling, and text from ``canvas.get_active_outlier_summary()``."""
        if not has_dataset or not isinstance(summary, Mapping):
            self._current_mode = "smart"
            self._target_mode = None
            self.hide()
            return

        mode = normalize_range_mode(summary.get("mode", "smart"))
        self._current_mode = mode
        smart_active = bool(summary.get("smart_active", False))
        outside_points = int(summary.get("outside_points", 0) or 0)
        if "smart_outside_points" in summary:
            smart_outside_points = int(summary.get("smart_outside_points", 0) or 0)
        else:
            smart_outside_points = outside_points
        outside_structures = int(summary.get("outside_structures", 0) or 0)

        if not smart_active or smart_outside_points <= 0:
            self._target_mode = None
            self.hide()
            return

        if mode == "smart":
            if outside_points <= 0:
                self._target_mode = None
                self.hide()
                return
            arrow = resolve_direction_arrow(summary.get("direction"))
            if outside_structures > 0:
                text = self.tr(
                    "{arrow} {count} outlier frames outside view · Show all"
                ).format(arrow=arrow, count=outside_structures)
            else:
                text = self.tr(
                    "{arrow} {count} outlier points outside view · Show all"
                ).format(arrow=arrow, count=outside_points)
            self._target_mode = "full"
            self._apply_style("warning")
            self.setText(text)
            self.setToolTip(
                self.tr(
                    "Smart Focus is zoomed into the 99.5% core cluster. Click to expand to 100% Full Range."
                )
            )
            self.adjustSize()
            self.show()
            self.position_in_parent()
            return

        # Full range while Smart Focus would clip outliers: provide 1-click snap-back pill.
        self._target_mode = "smart"
        self._apply_style("full_return")
        self.setText(self.tr("100% full range · Focus core cluster"))
        self.setToolTip(
            self.tr("Click to return to Smart Focus (99.5% core data cluster).")
        )
        self.adjustSize()
        self.show()
        self.position_in_parent()

    def position_in_parent(self, inset_x: int = 76, inset_y: int = 16) -> None:
        """Anchor the pill inside the top-left of the main plot, clear of axis labels."""
        parent = self.parentWidget()
        if parent is None:
            return
        self.adjustSize()
        hint = self.sizeHint()
        width = max(hint.width(), self.minimumWidth())
        height = max(hint.height(), self.minimumHeight(), 26)
        parent_w = parent.width()
        parent_h = parent.height()
        if parent_w > 0:
            max_w = max(48, parent_w - 16)
            width = min(width, max_w)
        x = inset_x
        if parent_w > 0 and x + width + 12 > parent_w:
            x = max(8, parent_w - width - 12)
        y = inset_y
        if parent_h > 0 and y + height + 8 > parent_h:
            y = max(8, parent_h - height - 8)
        self.setGeometry(x, y, width, height)
        self.raise_()


# ---------------------------------------------------------------------------
# Native HiDPI Qt KPI Spark-Cards (PropertySparkCard & PropertySparkCardStrip)
# ---------------------------------------------------------------------------

_SPARK_VECTOR_LIMIT = 1500
_SPARK_RASTER_SAMPLE_LIMIT = 262144
_SPARK_OVERLAY_VECTOR_LIMIT = 1000
_SPARK_OVERLAY_SAMPLE_LIMIT = 131072
_SPARK_CURRENT_DOT_LIMIT = 48

_BASE_CIRCULAR_KERNEL_5X5: tuple[tuple[int, int, float], ...] = (
    (0, 0, 1.0),
    (-1, 0, 0.76),
    (1, 0, 0.76),
    (0, -1, 0.76),
    (0, 1, 0.76),
    (-1, -1, 0.45),
    (-1, 1, 0.45),
    (1, -1, 0.45),
    (1, 1, 0.45),
    (-2, 0, 0.22),
    (2, 0, 0.22),
    (0, -2, 0.22),
    (0, 2, 0.22),
)

_OVERLAY_CIRCULAR_KERNEL_3X3: tuple[tuple[int, int, float], ...] = (
    (0, 0, 1.0),
    (-1, 0, 0.62),
    (1, 0, 0.62),
    (0, -1, 0.62),
    (0, 1, 0.62),
    (-1, -1, 0.24),
    (-1, 1, 0.24),
    (1, -1, 0.24),
    (1, 1, 0.24),
)

_SPARK_CARD_TITLES: dict[str, str] = {
    "descriptor": "Descriptor",
    "energy": "Energy",
    "force": "Force",
    "virial": "Virial",
    "stress": "Stress",
    "mforce": "MForce",
    "spin": "Spin",
    "bec": "BEC",
    "dipole": "Dipole",
    "polar diag": "Polar Diag",
    "polar nodiag": "Polar NoDiag",
    "polarizability": "Polar",
}

_EMPTY_POS_2D = np.empty((0, 2), dtype=np.float32)
_EMPTY_1D = np.empty(0, dtype=np.float32)


def _spark_card_title(metrics: Mapping[str, Any] | None, raw_title: str) -> str:
    """Resolve the concise left-aligned card title for a spark card."""
    title = str(raw_title or (metrics.get("title") if isinstance(metrics, Mapping) else "") or "").strip()
    display = str((metrics.get("display_title") if isinstance(metrics, Mapping) else "") or "").strip()
    key = title.lower()
    if key == "phase_space":
        return QCoreApplication.translate("PropertySparkCard", "Phase Space")
    canonical = _SPARK_CARD_TITLES.get(key)
    if canonical is not None:
        if not display or display.lower() in {key, canonical.lower()}:
            return QCoreApplication.translate("PropertySparkCard", canonical)
        return display
    return _humanize_plot_title(title, display)


def _compact_spark_badge_text(metrics: Mapping[str, Any] | None, raw_title: str) -> str:
    """Format the compact right-aligned badge string on a KPI spark card."""
    title = str(raw_title or (metrics.get("title") if isinstance(metrics, Mapping) else "") or "").strip()
    if title.lower() == "descriptor":
        return "PCA"
    if title.lower() == "phase_space":
        if isinstance(metrics, Mapping):
            return str(metrics.get("unit") or "").strip()
        return ""
    if not isinstance(metrics, Mapping):
        return ""
    if not bool(metrics.get("has_metrics", False)):
        return ""
    cleaned = _clean_metric_value(metrics.get("rmse_text"))
    if not cleaned:
        return ""
    compact = re.sub(r"/atom\b", "/at", cleaned)
    compact = compact.replace("(m.a.u./at)", "m.a.u./at").replace("(a.u./at)", "a.u./at")
    return compact.strip()


def _normalize_range_pair(rng: Any) -> tuple[float, float]:
    """Normalize a 2-element axis range into finite ordered ``(lo, hi)`` bounds."""
    try:
        lo = float(rng[0])
        hi = float(rng[1])
    except Exception:
        return (0.0, 1.0)
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return (0.0, 1.0)
    if hi < lo:
        lo, hi = hi, lo
    if hi - lo <= 1e-12:
        pad = max(abs(lo) * 0.05, 0.5)
        return (lo - pad, hi + pad)
    return (lo, hi)


def _fallback_data_range(
    x: np.ndarray,
    y: np.ndarray,
    parity_mode: bool,
    range_mode: str = "smart",
    *,
    filter_negative_sentinel: bool = True,
) -> tuple[list[float], list[float]]:
    """Compute finite view bounds for fallback spark payloads when canvas cache is absent."""
    del range_mode
    n = min(int(x.size), int(y.size))
    if n == 0:
        return [0.0, 1.0], [0.0, 1.0]
    xv = x[:n]
    yv = y[:n]
    mask = np.isfinite(xv) & np.isfinite(yv)
    if filter_negative_sentinel:
        mask &= xv > -10000
    if not np.any(mask):
        return [0.0, 1.0], [0.0, 1.0]
    vx = xv[mask]
    vy = yv[mask]
    xmin, xmax = float(np.min(vx)), float(np.max(vx))
    ymin, ymax = float(np.min(vy)), float(np.max(vy))
    if parity_mode:
        lo = min(xmin, ymin)
        hi = max(xmax, ymax)
        span = hi - lo
        pad = span * 0.03 if (np.isfinite(span) and span > 0.0) else max(abs(lo) * 0.03, 0.5)
        bounds = [lo - pad, hi + pad]
        return bounds, list(bounds)
    xspan = xmax - xmin
    yspan = ymax - ymin
    xpad = xspan * 0.03 if (np.isfinite(xspan) and xspan > 0.0) else max(abs(xmin) * 0.03, 0.5)
    ypad = yspan * 0.03 if (np.isfinite(yspan) and yspan > 0.0) else max(abs(ymin) * 0.03, 0.5)
    return [xmin - xpad, xmax + xpad], [ymin - ypad, ymax + ypad]


def _extract_positions_for_structure_indices(dataset: Any, indices: set[int]) -> np.ndarray:
    """Extract ``(M, 2)`` coordinates for ``indices`` from a dataset without VisPy cache."""
    if dataset is None or not indices:
        return _EMPTY_POS_2D
    try:
        idx_arr = np.fromiter(indices, dtype=np.int64)
        convert = getattr(dataset, "convert_index", None)
        all_data = getattr(dataset, "all_data", None)
        x_cols = getattr(dataset, "x_cols", None)
        y_cols = getattr(dataset, "y_cols", None)
        if callable(convert) and all_data is not None and x_cols is not None and y_cols is not None:
            row_idx = np.asarray(convert(idx_arr), dtype=np.int64).ravel()
            if row_idx.size == 0:
                return _EMPTY_POS_2D
            data_obj = getattr(dataset, "data", None)
            mask_arr = getattr(data_obj, "mask_array", None)
            if mask_arr is not None:
                mask = np.asarray(mask_arr, dtype=bool).ravel()
                valid = (row_idx >= 0) & (row_idx < mask.size)
                row_idx = row_idx[valid]
                row_idx = row_idx[mask[row_idx]]
            if row_idx.size == 0:
                return _EMPTY_POS_2D
            rows = np.asarray(all_data)[row_idx]
            px = plot_x_coordinates(dataset, rows, row_idx)
            py = rows[:, y_cols].ravel()
            return np.column_stack([px, py]).astype(np.float32, copy=False)
    except Exception:
        pass

    try:
        x_vals, y_vals = _extract_xy_arrays(dataset)
        if x_vals is None or y_vals is None or x_vals.size == 0:
            return _EMPTY_POS_2D
        sidx = getattr(dataset, "structure_index", None)
        if sidx is None:
            group_arr = getattr(dataset, "group_array", None)
            sidx = getattr(group_arr, "now_data", None) if group_arr is not None else None
        if sidx is None:
            return _EMPTY_POS_2D
        sidx_arr = np.asarray(sidx, dtype=np.int64).ravel()
        cols = int(getattr(dataset, "cols", 0) or 0)
        if cols > 1 and sidx_arr.size * cols == x_vals.size:
            sidx_arr = np.repeat(sidx_arr, cols)
        count = min(x_vals.size, y_vals.size, sidx_arr.size)
        if count == 0:
            return _EMPTY_POS_2D
        mask = np.isin(sidx_arr[:count], np.fromiter(indices, dtype=np.int64))
        if not np.any(mask):
            return _EMPTY_POS_2D
        return np.column_stack([x_vals[:count][mask], y_vals[:count][mask]]).astype(np.float32, copy=False)
    except Exception:
        return _EMPTY_POS_2D


def _extract_current_positions_fallback(dataset: Any, structure_index: int | None) -> tuple[np.ndarray, np.ndarray]:
    """Extract ``(cx, cy)`` arrays for the active structure index without VisPy cache."""
    if dataset is None or structure_index is None:
        return (_EMPTY_1D, _EMPTY_1D)
    pos = _extract_positions_for_structure_indices(dataset, {int(structure_index)})
    if pos.size == 0:
        return (_EMPTY_1D, _EMPTY_1D)
    return (pos[:, 0], pos[:, 1])


def _build_fallback_spark_payloads(canvas: Any) -> list[dict[str, Any]]:
    """Build ``get_spark_card_payloads()``-compatible dicts for the ``N - 1`` inactive subplots.

    Follows ``canvas._plot_dataset_indices[1:]`` slot order when available so
    double-clicking a card rotates the previous main plot into that exact slot.
    Returns ``[]`` when ``len(datasets) <= 1``.
    """
    if canvas is None:
        return []
    result_data = getattr(canvas, "nep_result_data", None)
    datasets = list(getattr(result_data, "datasets", None) or [])
    n_datasets = len(datasets)
    if n_datasets <= 1:
        return []

    raw_plot_indices = getattr(canvas, "_plot_dataset_indices", None)
    valid_plot_indices: list[int] | None = None
    if isinstance(raw_plot_indices, Sequence) and not isinstance(raw_plot_indices, (str, bytes)):
        parsed: list[int] = []
        for raw_idx in raw_plot_indices:
            try:
                parsed.append(int(raw_idx))
            except (TypeError, ValueError):
                parsed = []
                break
        if parsed and all(0 <= idx < n_datasets for idx in parsed):
            valid_plot_indices = parsed

    active_index: int | None = None
    get_active = getattr(canvas, "get_active_dataset_index", None)
    if callable(get_active):
        try:
            raw_idx = get_active()
            if raw_idx is not None:
                active_index = int(raw_idx)
        except Exception:
            active_index = None
    if active_index is None:
        current_axes = getattr(canvas, "current_axes", None)
        get_axes_ds = getattr(canvas, "get_axes_dataset", None)
        if current_axes is not None and callable(get_axes_ds):
            try:
                active_ds = get_axes_ds(current_axes)
                for i, ds in enumerate(datasets):
                    if ds is active_ds:
                        active_index = i
                        break
            except Exception:
                pass
    if active_index is None and valid_plot_indices:
        active_index = valid_plot_indices[0]
    if active_index is None or not (0 <= active_index < n_datasets):
        active_index = 0

    slot_indices: list[int] = []
    seen: set[int] = {active_index}
    if valid_plot_indices and valid_plot_indices[0] == active_index:
        for idx in valid_plot_indices[1:]:
            if idx not in seen:
                slot_indices.append(idx)
                seen.add(idx)
    for idx in range(n_datasets):
        if idx not in seen:
            slot_indices.append(idx)
            seen.add(idx)

    range_mode = normalize_range_mode(getattr(canvas, "range_mode", "smart"))
    selected = {int(i) for i in (getattr(result_data, "select_index", None) or ())}
    reject_raw = {int(i) for i in (getattr(result_data, "reject_index", None) or ())}
    display_reject = reject_raw - selected if selected else reject_raw
    search = {int(i) for i in (getattr(canvas, "_search_highlight_indices", None) or ())}
    loaded: set[int] = set()
    loaded_by_plot = getattr(canvas, "_loaded_by_plot", None)
    if isinstance(loaded_by_plot, Mapping):
        for bucket in loaded_by_plot.values():
            if bucket:
                loaded.update(int(i) for i in bucket)

    raw_struct_idx = getattr(canvas, "structure_index", None)
    structure_index = int(raw_struct_idx) if raw_struct_idx is not None else None
    selection_sig = (
        frozenset(selected),
        frozenset(search),
        frozenset(loaded),
        frozenset(display_reject),
    )
    overlay_sig = (*selection_sig, structure_index)

    gpu_cache = getattr(canvas, "_dataset_cache", None)
    has_gpu_cache = (
        gpu_cache is not None
        and callable(getattr(gpu_cache, "arrays", None))
        and callable(getattr(gpu_cache, "active_indices", None))
        and callable(getattr(gpu_cache, "dataset_range", None))
    )
    overlay_lookup_fn = getattr(canvas, "_overlay_positions_for_indices", None)
    get_metrics_fn = getattr(canvas, "get_dataset_metrics", None)

    payloads: list[dict[str, Any]] = []
    for idx in slot_indices:
        ds = datasets[idx]
        raw_title = str(getattr(ds, "title", "") or "").strip()
        parity_mode = is_parity_plot(ds)

        metrics = None
        if callable(get_metrics_fn):
            try:
                metrics = get_metrics_fn(ds)
            except TypeError:
                metrics = None
            except Exception:
                metrics = None
        if not isinstance(metrics, Mapping) or (
            not metrics.get("title") and not metrics.get("display_title")
        ):
            metrics = compute_fallback_dataset_metrics(ds)
        else:
            metrics = dict(metrics)

        use_sentinel = not bool(getattr(ds, "disable_negative_sentinel", False))
        active_indices: np.ndarray | None = None
        if has_gpu_cache:
            try:
                x_arr, y_arr, _sidx = gpu_cache.arrays(ds)
                active_indices = gpu_cache.active_indices(ds)
                x_range, y_range = gpu_cache.dataset_range(ds, parity_mode, range_mode)
            except Exception:
                x_arr, y_arr = _extract_xy_arrays(ds)
                x_arr = _EMPTY_1D if x_arr is None else x_arr
                y_arr = _EMPTY_1D if y_arr is None else y_arr
                x_range, y_range = _fallback_data_range(
                    x_arr,
                    y_arr,
                    parity_mode,
                    range_mode,
                    filter_negative_sentinel=use_sentinel,
                )
        else:
            x_arr, y_arr = _extract_xy_arrays(ds)
            x_arr = _EMPTY_1D if x_arr is None else x_arr
            y_arr = _EMPTY_1D if y_arr is None else y_arr
            x_range, y_range = _fallback_data_range(
                x_arr,
                y_arr,
                parity_mode,
                range_mode,
                filter_negative_sentinel=use_sentinel,
            )

        data_obj = getattr(ds, "data", None)
        version_key = (
            id(ds),
            getattr(data_obj, "version", 0),
            int(getattr(ds, "_plot_coord_version", getattr(ds, "_content_version", 0)) or 0),
            range_mode,
            tuple(float(v) for v in x_range),
            tuple(float(v) for v in y_range),
            int(x_arr.size),
            0 if active_indices is None else int(len(active_indices)),
        )

        if callable(overlay_lookup_fn):
            def _make_lazy(target_ds: Any, target_set: set[int]):
                if not target_set:
                    return _EMPTY_POS_2D
                return lambda d=target_ds, s=frozenset(target_set): overlay_lookup_fn(d, set(s))
        else:
            def _make_lazy(target_ds: Any, target_set: set[int]):
                if not target_set:
                    return _EMPTY_POS_2D
                return lambda d=target_ds, s=frozenset(target_set): _extract_positions_for_structure_indices(d, set(s))

        if structure_index is not None:
            if callable(overlay_lookup_fn):
                try:
                    cpos = overlay_lookup_fn(ds, {structure_index})
                    current_pos = (cpos[:, 0], cpos[:, 1]) if cpos.size else (_EMPTY_1D, _EMPTY_1D)
                except Exception:
                    current_pos = _extract_current_positions_fallback(ds, structure_index)
            else:
                current_pos = _extract_current_positions_fallback(ds, structure_index)
        else:
            current_pos = (_EMPTY_1D, _EMPTY_1D)

        payloads.append(
            {
                "dataset_index": idx,
                "dataset": ds,
                "active": False,
                "metrics": metrics,
                "x": x_arr,
                "y": y_arr,
                "active_indices": active_indices,
                "x_range": list(x_range),
                "y_range": list(y_range),
                "parity_mode": parity_mode,
                "version_key": version_key,
                "selected_pos": _make_lazy(ds, selected),
                "search_pos": _make_lazy(ds, search),
                "loaded_pos": _make_lazy(ds, loaded),
                "reject_pos": _make_lazy(ds, display_reject),
                "current_pos": current_pos,
                "selection_signature": selection_sig,
                "overlay_signature": overlay_sig,
            }
        )
    return payloads


def _resolve_overlay_positions(value: Any) -> np.ndarray:
    """Resolve a lazy callable or ndarray overlay field into an ``(M, 2)`` float32 array."""
    if value is None:
        return _EMPTY_POS_2D
    if callable(value):
        try:
            value = value()
        except Exception:
            return _EMPTY_POS_2D
    if value is None:
        return _EMPTY_POS_2D
    if isinstance(value, tuple) and len(value) == 2:
        ax = np.asarray(value[0], dtype=np.float32).ravel()
        ay = np.asarray(value[1], dtype=np.float32).ravel()
        n = min(ax.size, ay.size)
        if n == 0:
            return _EMPTY_POS_2D
        return np.column_stack([ax[:n], ay[:n]]).astype(np.float32, copy=False)
    arr = np.asarray(value, dtype=np.float32)
    if arr.ndim == 2 and arr.shape[0] > 0 and arr.shape[1] >= 2:
        return arr[:, :2]
    return _EMPTY_POS_2D


def _resolve_current_positions(value: Any) -> tuple[np.ndarray, np.ndarray]:
    """Resolve ``current_pos`` from ``(cx, cy)`` tuple or ``(M, 2)`` ndarray defensively."""
    if value is None:
        return (_EMPTY_1D, _EMPTY_1D)
    if callable(value):
        try:
            value = value()
        except Exception:
            return (_EMPTY_1D, _EMPTY_1D)
    if value is None:
        return (_EMPTY_1D, _EMPTY_1D)
    if isinstance(value, np.ndarray):
        if value.ndim == 2 and value.shape[0] > 0 and value.shape[1] >= 2:
            return (
                np.asarray(value[:, 0], dtype=np.float64).ravel(),
                np.asarray(value[:, 1], dtype=np.float64).ravel(),
            )
        return (_EMPTY_1D, _EMPTY_1D)
    if isinstance(value, tuple) and len(value) == 2:
        cx = np.asarray(value[0], dtype=np.float64).ravel()
        cy = np.asarray(value[1], dtype=np.float64).ravel()
        n = min(cx.size, cy.size)
        if n == 0:
            return (_EMPTY_1D, _EMPTY_1D)
        return (cx[:n], cy[:n])
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim == 2 and arr.shape[0] > 0 and arr.shape[1] >= 2:
        return (arr[:, 0].ravel(), arr[:, 1].ravel())
    return (_EMPTY_1D, _EMPTY_1D)


def _overlay_signature_without_current(payload: Mapping[str, Any]) -> Any:
    """Derive a cache key for static overlays that ignores ``structure_index`` changes."""
    sel_sig = payload.get("selection_signature")
    if sel_sig is not None:
        return sel_sig
    ov_sig = payload.get("overlay_signature")
    if ov_sig is not None:
        if isinstance(ov_sig, tuple):
            if len(ov_sig) >= 5:
                return ov_sig[:-1]
            if len(ov_sig) == 2 and isinstance(ov_sig[0], tuple):
                return ov_sig[0]
        return ov_sig

    # Minimal dict fallback without explicit signature: fingerprint non-callable arrays.
    parts = []
    for key in ("selected_pos", "search_pos", "loaded_pos", "reject_pos"):
        val = payload.get(key)
        if val is None:
            parts.append(0)
        elif callable(val):
            parts.append(("callable", id(val)))
        else:
            arr = np.asarray(val)
            parts.append(
                (
                    arr.shape,
                    int(arr.ctypes.data) if arr.size else 0,
                    float(arr.flat[0]) if arr.size else 0.0,
                    float(arr.flat[-1]) if arr.size else 0.0,
                )
            )
    return tuple(parts)


def _splat_circular_kernel(
    alpha_grid: np.ndarray,
    kernel: tuple[tuple[int, int, float], ...],
    pad: int,
) -> np.ndarray:
    """Splat a 2D float32 alpha grid with a circular radial weight kernel via max-blend."""
    h, w = alpha_grid.shape
    padded = np.pad(alpha_grid, pad, mode="constant")
    out = alpha_grid.copy()
    for dr, dc, weight in kernel:
        if dr == 0 and dc == 0:
            continue
        r0 = pad + dr
        c0 = pad + dc
        np.maximum(out, padded[r0 : r0 + h, c0 : c0 + w] * weight, out=out)
    return out


def _render_base_scatter_qimage(
    x: np.ndarray,
    y: np.ndarray,
    active_indices: np.ndarray | None,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    logical_w: int,
    logical_h: int,
    dpr: float,
    *,
    filter_negative_sentinel: bool = True,
) -> QImage:
    """Render cached HiDPI base scatter QImage (vector <= 1500 pts, 5x5 circular kernel > 1500)."""
    pw = max(1, int(logical_w))
    ph = max(1, int(logical_h))
    scale = max(1.0, float(dpr))
    img_w = max(1, int(round(pw * scale)))
    img_h = max(1, int(round(ph * scale)))

    x_min, x_max = x_range
    y_min, y_max = y_range
    x_span = x_max - x_min
    y_span = y_max - y_min

    x_arr = np.asarray(x).reshape(-1)
    y_arr = np.asarray(y).reshape(-1)
    if active_indices is None:
        n_active = min(int(x_arr.size), int(y_arr.size))
    else:
        act_arr = np.asarray(active_indices, dtype=np.int64).reshape(-1)
        n_active = int(act_arr.size)

    if n_active == 0 or not (np.isfinite(x_span) and np.isfinite(y_span) and x_span > 0.0 and y_span > 0.0):
        empty = QImage(img_w, img_h, QImage.Format.Format_RGBA8888)
        empty.setDevicePixelRatio(scale)
        empty.fill(Qt.GlobalColor.transparent)
        return empty

    if n_active <= _SPARK_VECTOR_LIMIT:
        if active_indices is None:
            ax = x_arr[:n_active]
            ay = y_arr[:n_active]
        else:
            ax = x_arr[act_arr]
            ay = y_arr[act_arr]
        mask = np.isfinite(ax) & np.isfinite(ay)
        if filter_negative_sentinel:
            mask &= ax > -10000
        img = QImage(img_w, img_h, QImage.Format.Format_ARGB32_Premultiplied)
        img.setDevicePixelRatio(scale)
        img.fill(Qt.GlobalColor.transparent)
        if not np.any(mask):
            return img

        vx = np.asarray(ax[mask], dtype=np.float64)
        vy = np.asarray(ay[mask], dtype=np.float64)
        u = ((vx - x_min) / x_span) * pw
        v = ((y_max - vy) / y_span) * ph
        in_view = (u >= -2.5) & (u <= pw + 2.5) & (v >= -2.5) & (v <= ph + 2.5)
        if not np.any(in_view):
            return img

        painter = QPainter(img)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            painter.setBrush(QBrush(QColor(2, 132, 199, int(round(0.32 * 255)))))
            painter.setPen(QPen(QColor(3, 105, 161, int(round(0.58 * 255))), 0.6))
            for px, py in zip(u[in_view], v[in_view]):
                painter.drawEllipse(QPointF(float(px), float(py)), 1.8, 1.8)
        finally:
            painter.end()
        return img

    sampled = plot_sample_indices(n_active, _SPARK_RASTER_SAMPLE_LIMIT)
    if active_indices is not None:
        sampled = act_arr[sampled]
    sx = x_arr[sampled]
    sy = y_arr[sampled]

    mask = np.isfinite(sx) & np.isfinite(sy)
    if filter_negative_sentinel:
        mask &= sx > -10000
    if not np.any(mask):
        empty = QImage(img_w, img_h, QImage.Format.Format_RGBA8888)
        empty.setDevicePixelRatio(scale)
        empty.fill(Qt.GlobalColor.transparent)
        return empty

    vx = np.asarray(sx[mask], dtype=np.float64)
    vy = np.asarray(sy[mask], dtype=np.float64)
    px = np.floor(((vx - x_min) / x_span) * (img_w - 1) + 0.5).astype(np.int64)
    py = np.floor(((y_max - vy) / y_span) * (img_h - 1) + 0.5).astype(np.int64)
    in_bounds = (px >= 0) & (px < img_w) & (py >= 0) & (py < img_h)
    if not np.any(in_bounds):
        empty = QImage(img_w, img_h, QImage.Format.Format_RGBA8888)
        empty.setDevicePixelRatio(scale)
        empty.fill(Qt.GlobalColor.transparent)
        return empty

    flat = py[in_bounds] * img_w + px[in_bounds]
    counts = np.bincount(flat, minlength=img_w * img_h).reshape(img_h, img_w)
    occ = counts > 0
    alpha = np.zeros((img_h, img_w), dtype=np.float32)
    occ_counts = counts[occ].astype(np.float32)
    log_counts = np.log1p(occ_counts)
    denom = max(4.5, float(np.max(log_counts)))
    alpha[occ] = np.clip(0.28 + 0.52 * (log_counts / denom), 0.28, 0.80)

    splatted = _splat_circular_kernel(alpha, _BASE_CIRCULAR_KERNEL_5X5, pad=2)
    rgba = np.zeros((img_h, img_w, 4), dtype=np.uint8)
    rgba[..., 0] = 2
    rgba[..., 1] = 132
    rgba[..., 2] = 199
    rgba[..., 3] = np.clip(splatted * 255.0 + 0.5, 0, 255).astype(np.uint8)
    img = QImage(rgba.data, img_w, img_h, img_w * 4, QImage.Format.Format_RGBA8888).copy()
    img.setDevicePixelRatio(scale)
    return img


def _render_overlay_qimage(
    layers: Sequence[tuple[np.ndarray, str]],
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    logical_w: int,
    logical_h: int,
    dpr: float,
    *,
    filter_negative_sentinel: bool = True,
) -> QImage | None:
    """Render cached HiDPI overlay QImage (1.8px circles < 1000 pts, 3x3 circular kernel >= 1000)."""
    non_empty = [(pos, color) for pos, color in layers if pos is not None and pos.size > 0]
    if not non_empty:
        return None

    pw = max(1, int(logical_w))
    ph = max(1, int(logical_h))
    scale = max(1.0, float(dpr))
    img_w = max(1, int(round(pw * scale)))
    img_h = max(1, int(round(ph * scale)))

    x_min, x_max = x_range
    y_min, y_max = y_range
    x_span = x_max - x_min
    y_span = y_max - y_min
    if not (np.isfinite(x_span) and np.isfinite(y_span) and x_span > 0.0 and y_span > 0.0):
        return None

    canvas_img = QImage(img_w, img_h, QImage.Format.Format_ARGB32_Premultiplied)
    canvas_img.setDevicePixelRatio(scale)
    canvas_img.fill(Qt.GlobalColor.transparent)
    drew_any = False

    painter = QPainter(canvas_img)
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        for pos, hex_color in non_empty:
            n_pts = int(pos.shape[0])
            qcolor = QColor(hex_color)
            if n_pts < _SPARK_OVERLAY_VECTOR_LIMIT:
                ox = np.asarray(pos[:, 0], dtype=np.float64)
                oy = np.asarray(pos[:, 1], dtype=np.float64)
                mask = np.isfinite(ox) & np.isfinite(oy)
                if filter_negative_sentinel:
                    mask &= ox > -10000
                if not np.any(mask):
                    continue
                u = ((ox[mask] - x_min) / x_span) * pw
                v = ((y_max - oy[mask]) / y_span) * ph
                in_view = (u >= -2.5) & (u <= pw + 2.5) & (v >= -2.5) & (v <= ph + 2.5)
                if not np.any(in_view):
                    continue
                fill_color = QColor(qcolor)
                fill_color.setAlpha(232)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QBrush(fill_color))
                for px, py in zip(u[in_view], v[in_view]):
                    painter.drawEllipse(QPointF(float(px), float(py)), 1.8, 1.8)
                drew_any = True
            else:
                sampled = plot_sample_indices(n_pts, _SPARK_OVERLAY_SAMPLE_LIMIT)
                ox = np.asarray(pos[sampled, 0], dtype=np.float64)
                oy = np.asarray(pos[sampled, 1], dtype=np.float64)
                mask = np.isfinite(ox) & np.isfinite(oy)
                if filter_negative_sentinel:
                    mask &= ox > -10000
                if not np.any(mask):
                    continue
                px = np.floor(((ox[mask] - x_min) / x_span) * (img_w - 1) + 0.5).astype(np.int64)
                py = np.floor(((y_max - oy[mask]) / y_span) * (img_h - 1) + 0.5).astype(np.int64)
                in_bounds = (px >= 0) & (px < img_w) & (py >= 0) & (py < img_h)
                if not np.any(in_bounds):
                    continue
                flat = py[in_bounds] * img_w + px[in_bounds]
                counts = np.bincount(flat, minlength=img_w * img_h).reshape(img_h, img_w)
                occ = counts > 0
                alpha = np.zeros((img_h, img_w), dtype=np.float32)
                occ_counts = counts[occ].astype(np.float32)
                log_counts = np.log1p(occ_counts)
                denom = max(3.5, float(np.max(log_counts)))
                alpha[occ] = np.clip(0.54 + 0.36 * (log_counts / denom), 0.54, 0.90)
                splatted = _splat_circular_kernel(alpha, _OVERLAY_CIRCULAR_KERNEL_3X3, pad=1)
                rgba = np.zeros((img_h, img_w, 4), dtype=np.uint8)
                rgba[..., 0] = qcolor.red()
                rgba[..., 1] = qcolor.green()
                rgba[..., 2] = qcolor.blue()
                rgba[..., 3] = np.clip(splatted * 255.0 + 0.5, 0, 255).astype(np.uint8)
                layer_img = QImage(
                    rgba.data, img_w, img_h, img_w * 4, QImage.Format.Format_RGBA8888
                ).copy()
                layer_img.setDevicePixelRatio(scale)
                painter.drawImage(QRectF(0.0, 0.0, float(pw), float(ph)), layer_img)
                drew_any = True
    finally:
        painter.end()

    return canvas_img if drew_any else None


class _SparkScatterView(QWidget):
    """Framed anti-aliased HiDPI mini-plot inside a :class:`PropertySparkCard`."""

    pointPickRequested = Signal(int, float, float, float, float)
    doubleClicked = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("sparkScatterView")
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumHeight(58)
        self._payload: Mapping[str, Any] | None = None
        self._dataset_index: int = -1
        self._raw_title: str = ""
        self._parity_mode: bool = True
        self._x_range: tuple[float, float] = (0.0, 1.0)
        self._y_range: tuple[float, float] = (0.0, 1.0)
        self._current_xy: tuple[np.ndarray, np.ndarray] = (_EMPTY_1D, _EMPTY_1D)
        self._base_cache_key: tuple[Any, ...] | None = None
        self._base_image: QImage | None = None
        self._overlay_cache_key: tuple[Any, ...] | None = None
        self._overlay_image: QImage | None = None

    def set_dock(self, dock: str) -> None:
        """Adjust minimum mini-plot height for bottom strip vs right side dock."""
        normalized = normalize_thumbnail_dock(dock)
        self.setMinimumHeight(48 if normalized == "side" else 58)

    def clear(self) -> None:
        """Clear payload state and cached raster images."""
        self._payload = None
        self._dataset_index = -1
        self._raw_title = ""
        self._current_xy = (_EMPTY_1D, _EMPTY_1D)
        self._base_cache_key = None
        self._base_image = None
        self._overlay_cache_key = None
        self._overlay_image = None
        self.update()

    def set_payload(self, payload: Mapping[str, Any]) -> None:
        """Bind a new dataset snapshot and repaint while preserving valid caches."""
        self._payload = payload
        self._dataset_index = int(payload.get("dataset_index", -1))
        metrics = payload.get("metrics")
        self._raw_title = str(
            payload.get("title")
            or (metrics.get("title") if isinstance(metrics, Mapping) else "")
            or ""
        ).strip()
        self._parity_mode = bool(
            payload.get("parity_mode", self._raw_title.lower() != "descriptor")
        )
        self._x_range = _normalize_range_pair(payload.get("x_range"))
        self._y_range = _normalize_range_pair(payload.get("y_range"))
        self._current_xy = _resolve_current_positions(payload.get("current_pos"))
        self.update()

    def _plot_rect(self, width: float | None = None, height: float | None = None) -> QRectF:
        w = float(self.width() if width is None else width)
        h = float(self.height() if height is None else height)
        pad = 4.0  # 1px inner frame stroke + 3px plot padding
        if w <= 2.0 * pad + 1.0:
            pad_x = max(0.0, (w - 1.0) * 0.5)
        else:
            pad_x = pad
        if h <= 2.0 * pad + 1.0:
            pad_y = max(0.0, (h - 1.0) * 0.5)
        else:
            pad_y = pad
        return QRectF(pad_x, pad_y, max(1.0, w - 2.0 * pad_x), max(1.0, h - 2.0 * pad_y))

    def _ensure_base_image(self, pw: int, ph: int, dpr: float) -> QImage | None:
        if self._payload is None:
            return None
        version_key = self._payload.get("version_key")
        dpr_key = round(max(1.0, float(dpr)), 2)
        key = (self._dataset_index, version_key, self._x_range, self._y_range, pw, ph, dpr_key)
        if key == self._base_cache_key and self._base_image is not None:
            return self._base_image

        x_arr = self._payload.get("x", _EMPTY_1D)
        y_arr = self._payload.get("y", _EMPTY_1D)
        active_indices = self._payload.get("active_indices")
        use_sentinel = not bool(
            getattr(self._payload.get("dataset"), "disable_negative_sentinel", False)
        )
        img = _render_base_scatter_qimage(
            x_arr,
            y_arr,
            active_indices,
            self._x_range,
            self._y_range,
            pw,
            ph,
            dpr_key,
            filter_negative_sentinel=use_sentinel,
        )
        self._base_cache_key = key
        self._base_image = img
        return img

    def _ensure_overlay_image(self, pw: int, ph: int, dpr: float) -> QImage | None:
        if self._payload is None:
            return None
        version_key = self._payload.get("version_key")
        ov_sig = _overlay_signature_without_current(self._payload)
        dpr_key = round(max(1.0, float(dpr)), 2)
        key = (self._dataset_index, version_key, ov_sig, self._x_range, self._y_range, pw, ph, dpr_key)
        if key == self._overlay_cache_key:
            return self._overlay_image

        layers = (
            (_resolve_overlay_positions(self._payload.get("loaded_pos")), palette.PLOT_LOADED_OVERLAY),
            (_resolve_overlay_positions(self._payload.get("search_pos")), palette.PLOT_SHOW),
            (_resolve_overlay_positions(self._payload.get("reject_pos")), palette.PLOT_REJECT),
            (_resolve_overlay_positions(self._payload.get("selected_pos")), palette.PLOT_SELECTED),
        )
        use_sentinel = not bool(
            getattr(self._payload.get("dataset"), "disable_negative_sentinel", False)
        )
        img = _render_overlay_qimage(
            layers,
            self._x_range,
            self._y_range,
            pw,
            ph,
            dpr_key,
            filter_negative_sentinel=use_sentinel,
        )
        self._overlay_cache_key = key
        self._overlay_image = img
        return img

    def render_base_image(
        self,
        width: int | None = None,
        height: int | None = None,
        dpr: float | None = None,
    ) -> QImage | None:
        """Return the cached or freshly rasterized HiDPI base scatter QImage."""
        rect = self._plot_rect(width, height)
        pw = max(1, int(round(rect.width())))
        ph = max(1, int(round(rect.height())))
        scale = float(self.devicePixelRatioF() or 1.0) if dpr is None else float(dpr)
        return self._ensure_base_image(pw, ph, scale)

    def render_overlay_image(
        self,
        width: int | None = None,
        height: int | None = None,
        dpr: float | None = None,
    ) -> QImage | None:
        """Return the cached or freshly rendered HiDPI overlay QImage."""
        rect = self._plot_rect(width, height)
        pw = max(1, int(round(rect.width())))
        ph = max(1, int(round(rect.height())))
        scale = float(self.devicePixelRatioF() or 1.0) if dpr is None else float(dpr)
        return self._ensure_overlay_image(pw, ph, scale)

    def pixel_to_data(
        self,
        px: float,
        py: float,
        hit_radius_px: float = 6.0,
    ) -> tuple[float, float, float, float] | None:
        """Convert widget pixel coordinates and hit radius into ``(x0, y0, dx, dy)``."""
        plot_rect = self._plot_rect()
        pw = plot_rect.width()
        ph = plot_rect.height()
        if pw <= 0.0 or ph <= 0.0:
            return None
        x_min, x_max = self._x_range
        y_min, y_max = self._y_range
        x_span = x_max - x_min
        y_span = y_max - y_min
        if not (np.isfinite(x_span) and np.isfinite(y_span) and x_span > 0.0 and y_span > 0.0):
            return None
        fx = (float(px) - plot_rect.left()) / pw
        fy = (plot_rect.bottom() - float(py)) / ph
        x0 = x_min + fx * x_span
        y0 = y_min + fy * y_span
        dx = max((float(hit_radius_px) / pw) * x_span, 1e-12)
        dy = max((float(hit_radius_px) / ph) * y_span, 1e-12)
        return (float(x0), float(y0), float(dx), float(dy))

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt override
        if event.button() == Qt.MouseButton.LeftButton:
            if self._payload is not None and self._dataset_index >= 0:
                pos = event.position()
                coords = self.pixel_to_data(pos.x(), pos.y(), hit_radius_px=6.0)
                if coords is not None:
                    x0, y0, dx, dy = coords
                    self.pointPickRequested.emit(self._dataset_index, x0, y0, dx, dy)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802 - Qt override
        if event.button() == Qt.MouseButton.LeftButton:
            self.doubleClicked.emit()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt override
        w = self.width()
        h = self.height()
        if w <= 2 or h <= 2:
            return

        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            frame_rect = QRectF(0.5, 0.5, float(w) - 1.0, float(h) - 1.0)
            frame_path = QPainterPath()
            frame_path.addRoundedRect(frame_rect, 4.0, 4.0)

            # Inner framed plot backdrop
            painter.fillPath(frame_path, QColor("#FCFDFF"))

            painter.save()
            painter.setClipPath(frame_path)

            plot_rect = self._plot_rect(float(w), float(h))
            pw = max(1, int(round(plot_rect.width())))
            ph = max(1, int(round(plot_rect.height())))

            # Subtle 3x2 reference grid lines inside inner frame
            grid_pen = QPen(QColor("#EEF2F6"), 1.0)
            painter.setPen(grid_pen)
            for frac in (0.25, 0.50, 0.75):
                gx = frame_rect.left() + frac * frame_rect.width()
                painter.drawLine(QPointF(gx, frame_rect.top()), QPointF(gx, frame_rect.bottom()))
            for frac in (1.0 / 3.0, 2.0 / 3.0):
                gy = frame_rect.top() + frac * frame_rect.height()
                painter.drawLine(QPointF(frame_rect.left(), gy), QPointF(frame_rect.right(), gy))

            if self._payload is not None:
                dpr = max(1.0, float(self.devicePixelRatioF() or 1.0))
                base_img = self._ensure_base_image(pw, ph, dpr)
                if base_img is not None:
                    painter.drawImage(plot_rect, base_img)

                # Un-occluded 45-degree y = x parity diagonal
                x_min, x_max = self._x_range
                y_min, y_max = self._y_range
                x_span = x_max - x_min
                y_span = y_max - y_min
                if (
                    self._parity_mode
                    and self._raw_title.lower() != "descriptor"
                    and x_span > 0.0
                    and y_span > 0.0
                ):
                    d0 = max(x_min, y_min)
                    d1 = min(x_max, y_max)
                    if d1 > d0:
                        px0 = plot_rect.left() + ((d0 - x_min) / x_span) * plot_rect.width()
                        py0 = plot_rect.bottom() - ((d0 - y_min) / y_span) * plot_rect.height()
                        px1 = plot_rect.left() + ((d1 - x_min) / x_span) * plot_rect.width()
                        py1 = plot_rect.bottom() - ((d1 - y_min) / y_span) * plot_rect.height()
                        diag_pen = QPen(QColor("#475569"), 1.15)
                        diag_pen.setDashPattern([3.0, 3.0])
                        diag_pen.setCapStyle(Qt.PenCapStyle.FlatCap)
                        painter.setPen(diag_pen)
                        painter.drawLine(QPointF(px0, py0), QPointF(px1, py1))

                # Cached selection / search / loaded / reject overlay image
                overlay_img = self._ensure_overlay_image(pw, ph, dpr)
                if overlay_img is not None:
                    painter.drawImage(plot_rect, overlay_img)

                # Current-frame target marker (drawn directly so scrubbing never busts overlay cache)
                cx, cy = self._current_xy
                if cx.size > 0 and x_span > 0.0 and y_span > 0.0:
                    use_sentinel = not bool(
                        getattr(
                            self._payload.get("dataset") if isinstance(self._payload, Mapping) else None,
                            "disable_negative_sentinel",
                            False,
                        )
                    )
                    valid = np.isfinite(cx) & np.isfinite(cy)
                    if use_sentinel:
                        valid &= cx > -10000
                    if np.any(valid):
                        vx = cx[valid]
                        vy = cy[valid]
                        px_arr = plot_rect.left() + ((vx - x_min) / x_span) * plot_rect.width()
                        py_arr = plot_rect.bottom() - ((vy - y_min) / y_span) * plot_rect.height()
                        in_box = (
                            (px_arr >= plot_rect.left() - 5.0)
                            & (px_arr <= plot_rect.right() + 5.0)
                            & (py_arr >= plot_rect.top() - 5.0)
                            & (py_arr <= plot_rect.bottom() + 5.0)
                        )
                        if np.any(in_box):
                            px_arr = px_arr[in_box]
                            py_arr = py_arr[in_box]
                            n_cur = int(px_arr.size)
                            current_color = QColor(palette.PLOT_CURRENT)
                            halo_color = QColor(palette.PLOT_CURRENT_HALO)
                            if n_cur <= 3:
                                painter.setBrush(Qt.BrushStyle.NoBrush)
                                halo_pen = QPen(halo_color, 2.6)
                                ring_pen = QPen(current_color, 1.6)
                                for mx, my in zip(px_arr, py_arr):
                                    center = QPointF(float(mx), float(my))
                                    painter.setPen(halo_pen)
                                    painter.drawEllipse(center, 3.8, 3.8)
                                    painter.setPen(ring_pen)
                                    painter.drawEllipse(center, 3.8, 3.8)
                            else:
                                if n_cur > _SPARK_CURRENT_DOT_LIMIT:
                                    idx = plot_sample_indices(n_cur, _SPARK_CURRENT_DOT_LIMIT)
                                    px_arr = px_arr[idx]
                                    py_arr = py_arr[idx]
                                painter.setBrush(QBrush(current_color))
                                painter.setPen(QPen(halo_color, 0.5))
                                for mx, my in zip(px_arr, py_arr):
                                    painter.drawEllipse(QPointF(float(mx), float(my)), 1.6, 1.6)

            painter.restore()
            painter.setPen(QPen(QColor("#E2E8F0"), 1.0))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(frame_path)
        finally:
            painter.end()


class PropertySparkCard(QFrame):
    """Use the heading or keyboard to switch plots and the scatter area to pick frames."""

    activated = Signal(int)
    pointPickRequested = Signal(int, float, float, float, float)

    def __init__(self, dataset_index: int = 0, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("propertySparkCard")
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMinimumWidth(0)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setStyleSheet("QFrame#propertySparkCard { background: transparent; border: none; }")

        self._dataset_index = int(dataset_index)
        self._active = False
        self._hovered = False
        self._badge_active_style: bool | None = None

        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        header_row = QHBoxLayout()
        header_row.setContentsMargins(8, 6, 8, 3)
        header_row.setSpacing(4)

        self.title_label = QLabel(self)
        self.title_label.setObjectName("sparkCardTitleLabel")
        self.title_label.setMinimumWidth(0)
        self.title_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.title_label.setStyleSheet(
            f"QLabel#sparkCardTitleLabel {{"
            f" background: transparent;"
            f" border: none;"
            f" color: {palette.TEXT_PRIMARY};"
            f" font-size: 11.5px;"
            f" font-weight: 700;"
            f"}}"
        )
        header_row.addWidget(self.title_label, 0, Qt.AlignmentFlag.AlignVCenter)
        header_row.addStretch(1)

        self.metric_badge = QLabel(self)
        self.metric_badge.setObjectName("sparkCardMetricBadge")
        self.metric_badge.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.metric_badge.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.metric_badge.setFixedHeight(19)
        self.metric_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.metric_badge.hide()
        header_row.addWidget(self.metric_badge, 0, Qt.AlignmentFlag.AlignVCenter)

        root_layout.addLayout(header_row)

        plot_wrap = QWidget(self)
        plot_wrap.setStyleSheet("background: transparent; border: none;")
        plot_layout = QVBoxLayout(plot_wrap)
        plot_layout.setContentsMargins(7, 0, 7, 6)
        plot_layout.setSpacing(0)

        self.scatter_view = _SparkScatterView(plot_wrap)
        self.scatter_view.pointPickRequested.connect(self.pointPickRequested.emit)
        self.scatter_view.doubleClicked.connect(self._emit_activated)
        plot_layout.addWidget(self.scatter_view, 1)
        root_layout.addWidget(plot_wrap, 1)

        self._apply_badge_style(False)

    @property
    def dataset_index(self) -> int:
        """Canonical dataset index represented by this card."""
        return self._dataset_index

    @property
    def is_active(self) -> bool:
        """Whether this card's dataset is currently shown in the main plot."""
        return self._active

    def _emit_activated(self) -> None:
        if self._dataset_index >= 0:
            self.activated.emit(self._dataset_index)

    def _apply_badge_style(self, active: bool) -> None:
        if self._badge_active_style is active:
            return
        self._badge_active_style = active
        mono_family = _monospace_font_family()
        if active:
            bg = palette.ACCENT_SOFT
            fg = palette.ACCENT_PRESSED
        else:
            bg = "#F1F5F9"
            fg = "#334155"
        self.metric_badge.setStyleSheet(
            f"QLabel#sparkCardMetricBadge {{"
            f" background-color: {bg};"
            f" border: none;"
            f" border-radius: 5px;"
            f" color: {fg};"
            f" font-family: {mono_family};"
            f" font-size: 10px;"
            f" font-weight: 600;"
            f" padding: 0 5px;"
            f"}}"
        )

    def set_dock(self, dock: str) -> None:
        """Adjust inner plot minimum height for bottom vs right dock layout."""
        self.scatter_view.set_dock(dock)

    def set_active(self, active: bool) -> None:
        """Toggle active accent border, top accent bar, and metric badge highlight."""
        flag = bool(active)
        if flag == self._active:
            return
        self._active = flag
        self._apply_badge_style(flag)
        self.update()

    def set_payload(self, payload: Mapping[str, Any]) -> None:
        """Update title, metric badge, active state, and mini-plot payload."""
        self._dataset_index = int(payload.get("dataset_index", self._dataset_index))
        metrics = payload.get("metrics") if isinstance(payload.get("metrics"), Mapping) else {}
        raw_title = str(payload.get("title") or metrics.get("title") or "").strip()

        title_text = _spark_card_title(metrics, raw_title)
        badge_text = (
            self.tr("Prediction only") if metrics.get("prediction_only")
            else _compact_spark_badge_text(metrics, raw_title)
        )
        self.title_label.setText(title_text)
        if badge_text:
            self.metric_badge.setText(badge_text)
            self.metric_badge.show()
        else:
            self.metric_badge.setText("")
            self.metric_badge.hide()

        tooltip = f"{title_text} · {badge_text}" if badge_text else title_text
        hint = self.tr("Click the title to open this plot. Click a point to inspect its frame.")
        self.setToolTip(f"{tooltip}\n{hint}")
        self.setAccessibleName(tooltip)
        self.setAccessibleDescription(hint)

        self.set_active(bool(payload.get("active", False)))
        self.scatter_view.set_payload(payload)

    def enterEvent(self, event) -> None:  # noqa: N802 - Qt override
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802 - Qt override
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt override
        if event.key() in (Qt.Key.Key_Enter, Qt.Key.Key_Return, Qt.Key.Key_Space):
            if not event.isAutoRepeat():
                self._emit_activated()
            event.accept()
            return
        super().keyPressEvent(event)

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt override
        if event.button() == Qt.MouseButton.LeftButton and event.position().y() < self.scatter_view.parentWidget().y():
            self._emit_activated()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802 - Qt override
        if event.button() == Qt.MouseButton.LeftButton:
            # The first press already switched the header's slot to the previous plot.
            if event.position().y() >= self.scatter_view.parentWidget().y():
                self._emit_activated()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt override
        w = self.width()
        h = self.height()
        if w <= 2 or h <= 2:
            return

        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            if self._active:
                rect = QRectF(0.75, 0.75, float(w) - 1.5, float(h) - 1.5)
                card_path = QPainterPath()
                card_path.addRoundedRect(rect, 8.0, 8.0)

                painter.fillPath(card_path, QColor("#FFFFFF"))
                painter.save()
                painter.setClipPath(card_path)
                painter.fillRect(QRectF(0.0, 0.0, float(w), 28.0), QColor("#F2FBFB"))
                painter.fillRect(QRectF(0.0, 0.0, float(w), 3.0), QColor(palette.ACCENT))
                painter.restore()

                painter.setPen(QPen(QColor(palette.ACCENT), 1.5))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawPath(card_path)
            else:
                rect = QRectF(0.5, 0.5, float(w) - 1.0, float(h) - 1.0)
                card_path = QPainterPath()
                card_path.addRoundedRect(rect, 8.0, 8.0)

                painter.fillPath(card_path, QColor("#FFFFFF"))
                border_color = palette.ACCENT_BORDER if self._hovered else palette.BORDER_STRONG
                painter.setPen(QPen(QColor(palette.ACCENT), 2.0) if self.hasFocus() else QPen(QColor(border_color), 1.0))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawPath(card_path)
        finally:
            painter.end()


class PropertySparkCardStrip(QFrame):
    """Docked horizontal strip or vertical side column of :class:`PropertySparkCard` items."""

    datasetActivated = Signal(int)
    pointPickRequested = Signal(int, float, float, float, float)

    def __init__(self, parent: QWidget | None = None, *, dock: str = "bottom") -> None:
        super().__init__(parent)
        self.setObjectName("propertySparkCardStrip")
        self._dock: str = ""
        self._cards: list[PropertySparkCard] = []
        self._layout = QBoxLayout(QBoxLayout.Direction.LeftToRight, self)
        self.set_dock(dock)

    @property
    def dock(self) -> str:
        """Current dock placement: ``'bottom'`` or ``'side'``."""
        return self._dock

    @property
    def cards(self) -> list[PropertySparkCard]:
        """Ordered list of spark cards currently displayed in slot order."""
        return list(self._cards)

    def card_for_dataset(self, dataset_index: int) -> PropertySparkCard | None:
        """Return the spark card displaying ``dataset_index``, if present."""
        target = int(dataset_index)
        for card in self._cards:
            if card.dataset_index == target:
                return card
        return None

    def set_dock(self, dock: str) -> None:
        """Switch layout orientation, spacing, dimensions, and chrome for bottom vs side dock."""
        normalized = normalize_thumbnail_dock(dock)
        if normalized == self._dock:
            return
        self._dock = normalized
        if normalized == "side":
            self._layout.setDirection(QBoxLayout.Direction.TopToBottom)
            self._layout.setContentsMargins(6, 8, 8, 8)
            self._layout.setSpacing(7)
            self.setMinimumHeight(0)
            self.setMaximumHeight(16777215)
            self.setFixedWidth(204)
            self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Expanding)
            self.setStyleSheet(
                f"QFrame#propertySparkCardStrip {{"
                f" background-color: {palette.SURFACE_SUBTLE};"
                f" border: none;"
                f" border-left: 1px solid {palette.BORDER};"
                f" border-bottom-right-radius: 7px;"
                f"}}"
            )
        else:
            self._layout.setDirection(QBoxLayout.Direction.LeftToRight)
            self._layout.setContentsMargins(8, 6, 8, 7)
            self._layout.setSpacing(8)
            self.setMinimumWidth(0)
            self.setMaximumWidth(16777215)
            self.setFixedHeight(104)
            self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            self.setStyleSheet(
                f"QFrame#propertySparkCardStrip {{"
                f" background-color: {palette.SURFACE_SUBTLE};"
                f" border: none;"
                f" border-top: 1px solid {palette.BORDER};"
                f" border-bottom-left-radius: 7px;"
                f" border-bottom-right-radius: 7px;"
                f"}}"
            )
        for card in self._cards:
            card.set_dock(normalized)
        self._layout.invalidate()
        self.updateGeometry()

    def clear(self) -> None:
        """Remove and dispose all spark cards."""
        while self._cards:
            card = self._cards.pop()
            self._layout.removeWidget(card)
            card.setParent(None)
            card.deleteLater()

    def update_payloads(self, payloads: Sequence[Mapping[str, Any]]) -> None:
        """Synchronize inactive subplot cards in incoming slot order, reusing card instances."""
        items = list(payloads)
        if len(items) > 1 and any(bool(item.get("active", False)) for item in items):
            items = [item for item in items if not bool(item.get("active", False))]

        wanted = len(items)
        while len(self._cards) > wanted:
            card = self._cards.pop()
            self._layout.removeWidget(card)
            card.setParent(None)
            card.deleteLater()

        while len(self._cards) < wanted:
            card = PropertySparkCard(len(self._cards), self)
            card.set_dock(self._dock)
            card.activated.connect(self.datasetActivated.emit)
            card.pointPickRequested.connect(self.pointPickRequested.emit)
            self._layout.addWidget(card, 1)
            self._cards.append(card)

        for card, payload in zip(self._cards, items):
            card.set_payload(payload)
