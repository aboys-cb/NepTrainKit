"""Native Qt plot stage header HUD and floating outlier callout pill.

Provides lightweight, palette-aligned Qt chrome that wraps ``VispyCanvas`` inside
:class:`~NepTrainKit.ui.views.nep.NepResultPlotWidget` without duplicating
status-bar frame counts or toolbar max-error actions.
"""

from __future__ import annotations

from collections.abc import Mapping
import re
from typing import Any

import numpy as np
from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLayout,
    QPushButton,
    QSizePolicy,
    QWidget,
)

from NepTrainKit import palette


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
    """Extract reference (x) and predicted (y) arrays safely from a dataset."""
    if dataset is None:
        return None, None
    try:
        cols = int(getattr(dataset, "cols", 0) or 0)
        now_data = getattr(dataset, "now_data", None)
        if cols > 0 and now_data is not None:
            arr = np.asarray(now_data, dtype=np.float64)
            if arr.ndim == 2 and arr.shape[0] > 0 and arr.shape[1] >= 2 * cols:
                y_vals = arr[:, :cols].ravel()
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
    parity_mode = bool(getattr(dataset, "parity_mode", not is_descriptor))
    show_rmse = bool(getattr(dataset, "show_rmse", parity_mode and not is_descriptor))
    parity = bool(parity_mode and not is_descriptor)

    unit_info = _CANONICAL_UNITS.get(key)
    if unit_info is None and "polar" in key:
        unit_info = ("a.u./atom", "m.a.u./atom", 1000.0)
    display_unit = unit_info[0] if unit_info is not None else ""
    metric_unit = unit_info[1] if unit_info is not None else display_unit
    metric_scale = unit_info[2] if unit_info is not None else 1.0

    if not parity or not show_rmse or prediction_only:
        return {
            "title": title,
            "display_title": display_title,
            "unit": display_unit,
            "parity": parity,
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
        self.rmse_chip.setStyleSheet(
            f"QLabel#plotRmseChip {{"
            f" background-color: {palette.ACCENT_SOFT};"
            f" border: 1px solid {palette.ACCENT_BORDER};"
            f" border-radius: 11px;"
            f" color: {palette.ACCENT_PRESSED};"
            f" font-family: {mono_family};"
            f" font-size: 11px;"
            f" font-weight: 700;"
            f" padding: 2px 8px;"
            f"}}"
        )
        metrics_layout.addWidget(self.rmse_chip)

        neutral_chip_style = (
            f" background-color: {palette.SURFACE_SUBTLE};"
            f" border: 1px solid {palette.BORDER};"
            f" border-radius: 11px;"
            f" color: {palette.TEXT_PRIMARY};"
            f" font-family: {mono_family};"
            f" font-size: 11px;"
            f" font-weight: 500;"
            f" padding: 2px 8px;"
        )
        self.mae_chip = QLabel(self.metrics_container)
        self.mae_chip.setObjectName("plotMaeChip")
        self.mae_chip.setStyleSheet(f"QLabel#plotMaeChip {{{neutral_chip_style}}}")
        metrics_layout.addWidget(self.mae_chip)

        self.r2_chip = QLabel(self.metrics_container)
        self.r2_chip.setObjectName("plotR2Chip")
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
            unit_text = raw_unit.strip() or default_unit
            return title_text, unit_text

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
                if available < 420 and layout is not None:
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
                f" border-radius: 13px;"
                f" color: {palette.ACCENT_PRESSED};"
                f" font-size: 11.5px;"
                f" font-weight: 600;"
                f" padding: 0 12px;"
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
            f" border-radius: 13px;"
            f" color: {palette.WARNING_STRONG};"
            f" font-size: 11.5px;"
            f" font-weight: 700;"
            f" padding: 0 12px;"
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

    def position_in_parent(self, inset_x: int = 86, inset_y: int = 26) -> None:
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
