#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Compact phase-space controls, clickable group legend, and continuous colorbar for Show NEP."""
from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtCore import QCoreApplication, QPoint, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFontDatabase, QIcon, QLinearGradient, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import ComboBox

from NepTrainKit import palette
from NepTrainKit.ui.views.show_nep.phase_space import (
    AXIS_SPEC_MAP,
    AxisSpec,
    CONTINUOUS_STOPS,
    ColorSpec,
    ColorbarInfo,
    LegendEntry,
    PHASE_SPACE_PRESETS,
    PresetSpec,
    matching_preset_key,
)


def _tr(text: str) -> str:
    return QCoreApplication.translate("ShowNepWidget", text)


def _fmt_tick(value: float) -> str:
    abs_v = abs(value)
    if abs_v == 0.0:
        return "0"
    if abs_v >= 1000.0 or abs_v < 1.0e-2:
        return f"{value:.2g}"
    if abs_v >= 100.0:
        return f"{value:.1f}"
    return f"{value:.3g}"


def _dot_icon(color_hex: str) -> QIcon:
    pix = QPixmap(12, 12)
    pix.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pix)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(color_hex))
    painter.drawEllipse(QRectF(2.0, 2.0, 8.0, 8.0))
    painter.end()
    return QIcon(pix)


class _MiniPillToggle(QPushButton):
    """Subtle rounded checkable pill toggle matching Show NEP's chrome."""

    def __init__(self, text: str, parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self.setCheckable(True)
        self.setFixedHeight(26)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setStyleSheet(
            f"QPushButton {{"
            f" background: {palette.SURFACE};"
            f" border: 1px solid {palette.BORDER};"
            f" border-radius: 5px;"
            f" color: {palette.TEXT_SECONDARY};"
            f" font-size: 11px;"
            f" font-weight: 600;"
            f" padding: 0 9px;"
            f"}}"
            f"QPushButton:hover {{"
            f" background: #F1F5F9;"
            f" color: {palette.TEXT_PRIMARY};"
            f"}}"
            f"QPushButton:checked {{"
            f" background: {palette.ACCENT_SOFT};"
            f" border-color: {palette.ACCENT};"
            f" color: {palette.ACCENT_PRESSED};"
            f"}}"
            f"QPushButton:disabled {{"
            f" color: #CBD5E1;"
            f" background: #F8FAFC;"
            f" border-color: #E2E8F0;"
            f"}}"
        )


class _LegendChip(QPushButton):
    """Clickable color-dot group pill (click: isolate group, double-click: select group)."""

    doubleClicked = Signal(str)

    def __init__(self, entry: LegendEntry, active_highlight: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.entry = entry
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedHeight(23)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

        is_selected = bool(active_highlight and active_highlight == entry.group_id)
        is_dimmed = bool(active_highlight and active_highlight != entry.group_id)

        dot_color = "#CBD5E1" if is_dimmed else entry.color_hex
        self._label_text = f"{entry.label} ({entry.count:,})"
        self.setAccessibleName(self._label_text)
        self.setToolTip(
            _tr(
                "Click to isolate '{label}' ({count:,} frames, restricts selection to this group); "
                "double-click to select all frames."
            ).format(
                label=entry.label,
                count=entry.count,
            )
        )
        if is_selected:
            bg = palette.ACCENT_SOFT
            border = palette.ACCENT
            fg = palette.TEXT_PRIMARY
            weight = "700"
        elif is_dimmed:
            bg = "#F8FAFC"
            border = "#E2E8F0"
            fg = "#64748B"
            weight = "500"
        else:
            bg = palette.SURFACE
            border = palette.BORDER
            fg = palette.TEXT_PRIMARY
            weight = "600"

        self.setStyleSheet(
            f"QPushButton {{"
            f" background: {bg};"
            f" border: 1px solid {border};"
            f" border-radius: 11px;"
            f" color: {fg};"
            f" font-size: 11.5px;"
            f" font-weight: {weight};"
            f" padding: 0 8px;"
            f"}}"
            f"QPushButton:hover {{"
            f" border-color: {palette.ACCENT};"
            f" background: {palette.ACCENT_SOFT};"
            f"}}"
            f"QPushButton:focus {{"
            f" border: 1.5px solid {palette.ACCENT};"
            f"}}"
        )
        self._dot_color = QColor(dot_color)
        self._text_color = QColor(fg)
        self.setText("")
        fm = self.fontMetrics()
        self.setFixedWidth(fm.horizontalAdvance(self._label_text) + 28)

    def paintEvent(self, event) -> None:  # noqa: N802
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(self._dot_color)
        cy = self.height() / 2.0
        painter.drawEllipse(QRectF(8.0, cy - 3.8, 7.6, 7.6))
        painter.setPen(self._text_color)
        painter.drawText(
            QRectF(20.0, 0.0, self.width() - 26.0, float(self.height())),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            self._label_text,
        )
        painter.end()

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self.doubleClicked.emit(self.entry.group_id)
            event.accept()
            return
        super().mouseDoubleClickEvent(event)


class _GroupPickerDialog(QDialog):
    """Searchable popup listing all categorical groups (click: isolate, double-click: select)."""

    groupIsolated = Signal(str)
    groupSelected = Signal(str)

    def __init__(
        self,
        entries: Sequence[LegendEntry],
        active_highlight: str,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent, Qt.WindowType.Popup | Qt.WindowType.FramelessWindowHint)
        self._entries = list(entries)
        self._active_highlight = active_highlight
        self.setObjectName("phaseSpaceGroupPicker")
        self.setFixedSize(290, 300)
        self.setStyleSheet(
            f"QDialog#phaseSpaceGroupPicker {{"
            f" background-color: {palette.SURFACE};"
            f" border: 1px solid {palette.BORDER_STRONG};"
            f" border-radius: 8px;"
            f"}}"
        )
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        self.search_edit = QLineEdit(self)
        self.search_edit.setPlaceholderText(_tr("Filter groups..."))
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.setFixedHeight(28)
        self.search_edit.textChanged.connect(self._populate_list)
        layout.addWidget(self.search_edit)

        self.list_widget = QListWidget(self)
        self.list_widget.setIconSize(QSize(12, 12))
        self.list_widget.setStyleSheet(
            f"QListWidget {{ border: 1px solid {palette.BORDER}; border-radius: 6px; "
            f"background: {palette.SURFACE}; font-size: 11.5px; }}"
            f"QListWidget::item {{ padding: 4px 6px; }}"
            f"QListWidget::item:selected {{ background: {palette.ACCENT_SOFT}; color: {palette.TEXT_PRIMARY}; }}"
        )
        self.list_widget.itemClicked.connect(self._on_item_clicked)
        self.list_widget.itemDoubleClicked.connect(self._on_item_double_clicked)
        layout.addWidget(self.list_widget, 1)

        hint = QLabel(_tr("Click to isolate · double-click to select"), self)
        hint.setStyleSheet(f"color: {palette.TEXT_SECONDARY}; font-size: 10.5px;")
        layout.addWidget(hint)

        self._populate_list("")

    def _populate_list(self, text: str) -> None:
        query = text.strip().lower()
        self.list_widget.clear()
        for entry in self._entries:
            if query and query not in entry.label.lower() and query not in entry.group_id.lower():
                continue
            suffix = f" ({entry.count:,})"
            if self._active_highlight and entry.group_id == self._active_highlight:
                suffix += " ★"
            item = QListWidgetItem(_dot_icon(entry.color_hex), f"{entry.label}{suffix}")
            item.setData(Qt.ItemDataRole.UserRole, entry.group_id)
            self.list_widget.addItem(item)

    def _on_item_clicked(self, item: QListWidgetItem) -> None:
        gid = str(item.data(Qt.ItemDataRole.UserRole) or "")
        self.groupIsolated.emit("" if self._active_highlight == gid else gid)
        self.accept()

    def _on_item_double_clicked(self, item: QListWidgetItem) -> None:
        gid = str(item.data(Qt.ItemDataRole.UserRole) or "")
        if gid:
            self.groupSelected.emit(gid)
        self.accept()


class _ContinuousColorbarWidget(QWidget):
    """Crisp horizontal luminance-monotonic colorbar with proportional median tick and stats."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._info: ColorbarInfo | None = None
        self.setFixedHeight(24)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._mono_font = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        self._mono_font.setPointSize(9)

    def set_colorbar(self, info: ColorbarInfo | None) -> None:
        self._info = info
        if info is None:
            self.setToolTip("")
        else:
            unit_part = f" ({info.unit})" if info.unit else ""
            lines = [
                f"{info.label}{unit_part}",
                _tr("Active finite frames: n={valid:,}").format(valid=info.valid_count),
                f"min {_fmt_tick(info.vmin)} · med {_fmt_tick(info.vmed)} · max {_fmt_tick(info.raw_max)}",
            ]
            if info.clipped_p99 and info.clipped_count > 0:
                lines.append(
                    _tr("P99 scale cap: {cap} ({clipped:,} frames above cap)").format(
                        cap=_fmt_tick(info.vmax),
                        clipped=info.clipped_count,
                    )
                )
            if info.missing_count > 0:
                lines.append(
                    _tr("Missing color value (grey): {missing:,} frames").format(
                        missing=info.missing_count
                    )
                )
            self.setToolTip("\n".join(lines))
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        del event
        info = self._info
        if info is None:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        h = float(self.height())
        w = float(self.width())

        # Left title label
        title = f"{info.label} ({info.unit})" if info.unit else info.label
        title_font = self.font()
        title_font.setPointSize(9)
        title_font.setBold(True)
        painter.setFont(title_font)
        painter.setPen(QColor(palette.TEXT_SECONDARY))
        title_w = min(210.0, float(painter.fontMetrics().horizontalAdvance(title)) + 8.0)
        elided_title = painter.fontMetrics().elidedText(
            title, Qt.TextElideMode.ElideRight, int(title_w)
        )
        painter.drawText(
            QRectF(0.0, 0.0, title_w, h),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            elided_title,
        )

        painter.setFont(self._mono_font)
        fm = painter.fontMetrics()

        # Constant-value series: render a single solid swatch (never a fake gradient!)
        if info.is_constant:
            swatch_rect = QRectF(title_w + 6.0, (h - 10.0) / 2.0, 14.0, 10.0)
            painter.setPen(QPen(QColor(palette.BORDER), 0.8))
            painter.setBrush(QColor("#009FAA"))
            painter.drawRoundedRect(swatch_rect, 3.0, 3.0)
            const_txt = _tr("const {val} · n={valid:,}").format(
                val=_fmt_tick(info.vmin),
                valid=info.valid_count,
            )
            if info.missing_count > 0:
                const_txt += _tr(" · {missing:,} missing").format(missing=info.missing_count)
            painter.setPen(QColor(palette.TEXT_PRIMARY))
            painter.drawText(
                QRectF(swatch_rect.right() + 8.0, 0.0, max(40.0, w - swatch_rect.right() - 10.0), h),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                const_txt,
            )
            painter.end()
            return

        # Normal gradient bar with proportional median tick mark and concise stats
        min_txt = _fmt_tick(info.vmin)
        max_prefix = "P99 " if info.clipped_p99 else ""
        max_txt = f"{max_prefix}{_fmt_tick(info.vmax)}"
        if info.clipped_p99 and info.clipped_count > 0:
            max_txt += f" ({info.clipped_count} >P99, max {_fmt_tick(info.raw_max)})"

        meta_parts = [
            _tr("med {val}").format(val=_fmt_tick(info.vmed)),
            f"n={info.valid_count:,}",
        ]
        if info.missing_count > 0:
            meta_parts.append(_tr("{missing:,} missing").format(missing=info.missing_count))
        meta_txt = " · ".join(meta_parts)

        min_w = float(fm.horizontalAdvance(min_txt)) + 8.0
        max_w = float(fm.horizontalAdvance(max_txt)) + 8.0
        meta_w = float(fm.horizontalAdvance(meta_txt)) + 10.0

        bar_left = title_w + 6.0 + min_w
        bar_right = w - max_w - meta_w - 8.0
        if bar_right - bar_left < 72.0:
            bar_right = max(bar_left + 72.0, w - max_w - 4.0)
            show_meta = False
        else:
            show_meta = True
        bar_w = max(44.0, min(220.0, bar_right - bar_left))
        bar_rect = QRectF(bar_left, (h - 10.0) / 2.0, bar_w, 10.0)

        painter.setPen(QColor(palette.TEXT_PRIMARY))
        painter.drawText(
            QRectF(title_w + 4.0, 0.0, min_w, h),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
            min_txt,
        )

        grad = QLinearGradient(bar_rect.left(), 0.0, bar_rect.right(), 0.0)
        for pos, (r, g, b) in CONTINUOUS_STOPS:
            grad.setColorAt(pos, QColor.fromRgbF(r, g, b))
        painter.setPen(QPen(QColor(palette.BORDER), 0.8))
        painter.setBrush(grad)
        painter.drawRoundedRect(bar_rect, 4.0, 4.0)

        # Proportional median tick mark directly on the gradient bar
        span = max(1.0e-12, info.vmax - info.vmin)
        med_frac = max(0.0, min(1.0, (info.vmed - info.vmin) / span))
        tick_x = bar_rect.left() + med_frac * bar_rect.width()
        painter.setPen(QPen(QColor("#0F172A"), 1.6))
        painter.drawLine(
            QPoint(int(round(tick_x)), int(round(bar_rect.top() - 2.0))),
            QPoint(int(round(tick_x)), int(round(bar_rect.bottom() + 2.0))),
        )

        max_x = bar_rect.right() + 6.0
        painter.setPen(QColor(palette.TEXT_PRIMARY))
        painter.drawText(
            QRectF(max_x, 0.0, max_w, h),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            max_txt,
        )
        if show_meta:
            painter.setPen(QColor(palette.TEXT_SECONDARY))
            painter.drawText(
                QRectF(max_x + max_w + 6.0, 0.0, meta_w + 16.0, h),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                meta_txt,
            )
        painter.end()


class PhaseSpaceControlBar(QFrame):
    """Responsive controls + interactive legend / colorbar docked above the phase-space plot."""

    configChanged = Signal()
    groupHighlightToggled = Signal(str)
    groupSelectRequested = Signal(str)
    resetAxesRequested = Signal()
    keepVisibleSelectionRequested = Signal()

    _WRAP_THRESHOLD_PX = 640

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("phaseSpaceControlBar")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setStyleSheet(
            f"QFrame#phaseSpaceControlBar {{"
            f" background-color: {palette.SURFACE_SUBTLE};"
            f" border: none;"
            f" border-bottom: 1px solid {palette.BORDER};"
            f"}}"
        )
        self._syncing = False
        self._active_highlight = ""
        self._last_changed_field = "all"
        self._all_entries: list[LegendEntry] = []
        self._wrapped_controls: bool | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 5, 8, 5)
        root.setSpacing(4)

        lbl_style = (
            f"color: {palette.TEXT_SECONDARY}; font-size: 11px; font-weight: 600; "
            f"background: transparent; border: none;"
        )
        combo_style = (
            f"ComboBox {{"
            f" background-color: {palette.SURFACE};"
            f" border: 1px solid {palette.BORDER};"
            f" border-radius: 5px;"
            f" color: {palette.TEXT_PRIMARY};"
            f" font-size: 12px;"
            f" padding: 2px 26px 2px 9px;"
            f"}}"
            f"ComboBox:hover {{ background-color: #F8FAFC; border-color: {palette.BORDER_STRONG}; }}"
            f"ComboBox:pressed {{ background-color: #F1F5F9; }}"
        )

        # Group 1A: Preset + X + Y (crisp vertical text centering, single-row fit on desktop splits)
        self._axes_group = QWidget(self)
        self._axes_group.setStyleSheet("background: transparent; border: none;")
        axes_row = QHBoxLayout(self._axes_group)
        axes_row.setContentsMargins(0, 0, 0, 0)
        axes_row.setSpacing(5)

        self.preset_combo = ComboBox(self._axes_group)
        self.preset_combo.setFixedHeight(28)
        self.preset_combo.setMinimumWidth(96)
        self.preset_combo.setMaximumWidth(164)
        self.preset_combo.setStyleSheet(combo_style)
        self.preset_combo.currentIndexChanged.connect(self._on_preset_changed)
        axes_row.addWidget(self.preset_combo)

        axes_row.addWidget(self._make_divider(self._axes_group))

        x_lbl = QLabel("X", self._axes_group)
        x_lbl.setStyleSheet(lbl_style)
        self.x_combo = ComboBox(self._axes_group)
        self.x_combo.setFixedHeight(28)
        self.x_combo.setMinimumWidth(88)
        self.x_combo.setMaximumWidth(136)
        self.x_combo.setStyleSheet(combo_style)
        self.x_combo.currentIndexChanged.connect(self._on_x_changed)
        axes_row.addWidget(x_lbl)
        axes_row.addWidget(self.x_combo)

        y_lbl = QLabel("Y", self._axes_group)
        y_lbl.setStyleSheet(lbl_style)
        self.y_combo = ComboBox(self._axes_group)
        self.y_combo.setFixedHeight(28)
        self.y_combo.setMinimumWidth(88)
        self.y_combo.setMaximumWidth(136)
        self.y_combo.setStyleSheet(combo_style)
        self.y_combo.currentIndexChanged.connect(self._on_y_changed)
        axes_row.addWidget(y_lbl)
        axes_row.addWidget(self.y_combo)

        # Group 1B: Color + Log Y + P99
        self._style_group = QWidget(self)
        self._style_group.setStyleSheet("background: transparent; border: none;")
        style_row = QHBoxLayout(self._style_group)
        style_row.setContentsMargins(0, 0, 0, 0)
        style_row.setSpacing(5)

        self._style_divider = self._make_divider(self._style_group)
        style_row.addWidget(self._style_divider)

        c_lbl = QLabel(_tr("Color"), self._style_group)
        c_lbl.setStyleSheet(lbl_style)
        self.color_combo = ComboBox(self._style_group)
        self.color_combo.setFixedHeight(28)
        self.color_combo.setMinimumWidth(88)
        self.color_combo.setMaximumWidth(138)
        self.color_combo.setStyleSheet(combo_style)
        self.color_combo.currentIndexChanged.connect(self._on_color_changed)
        style_row.addWidget(c_lbl)
        style_row.addWidget(self.color_combo)

        style_row.addStretch(1)

        self.log_y_toggle = _MiniPillToggle(_tr("Log Y"), self._style_group)
        self.log_y_toggle.setToolTip(_tr("Use logarithmic Y axis for non-negative quantities"))
        self.log_y_toggle.toggled.connect(self._on_log_y_toggled)
        style_row.addWidget(self.log_y_toggle)

        self.clip_p99_toggle = _MiniPillToggle(_tr("P99 scale"), self._style_group)
        self.clip_p99_toggle.setToolTip(
            _tr("Clip color scale at the 99th percentile so extreme outliers do not wash out normal contrast")
        )
        self.clip_p99_toggle.toggled.connect(self._on_p99_toggled)
        self.clip_p99_toggle.hide()
        style_row.addWidget(self.clip_p99_toggle)

        self._controls_grid = QGridLayout()
        self._controls_grid.setContentsMargins(0, 0, 0, 0)
        self._controls_grid.setHorizontalSpacing(4)
        self._controls_grid.setVerticalSpacing(3)
        root.addLayout(self._controls_grid)
        self._apply_responsive_layout(wrapped=False)

        # Row 2: Clickable discrete group chips OR continuous gradient colorbar
        row2 = QHBoxLayout()
        row2.setContentsMargins(0, 0, 0, 0)
        row2.setSpacing(5)

        self.legend_scroll = QScrollArea(self)
        self.legend_scroll.setObjectName("phaseSpaceLegendScroll")
        self.legend_scroll.setWidgetResizable(True)
        self.legend_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.legend_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.legend_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.legend_scroll.setFixedHeight(25)
        self.legend_scroll.setStyleSheet(
            "QScrollArea#phaseSpaceLegendScroll { background: transparent; border: none; }"
            "QScrollBar:horizontal { height: 4px; background: transparent; }"
            "QScrollBar::handle:horizontal { background: #CBD5E1; border-radius: 2px; min-width: 24px; }"
            "QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0px; }"
        )
        self._legend_host = QWidget(self.legend_scroll)
        self._legend_host.setStyleSheet("background: transparent; border: none;")
        self._legend_layout = QHBoxLayout(self._legend_host)
        self._legend_layout.setContentsMargins(0, 0, 0, 0)
        self._legend_layout.setSpacing(5)
        self._legend_layout.addStretch(1)
        self.legend_scroll.setWidget(self._legend_host)
        row2.addWidget(self.legend_scroll, 1)

        self.more_groups_btn = _MiniPillToggle("", self)
        self.more_groups_btn.setCheckable(False)
        self.more_groups_btn.setFixedHeight(23)
        self.more_groups_btn.setStyleSheet(
            f"QPushButton {{"
            f" background: {palette.SURFACE};"
            f" border: 1px dashed {palette.BORDER_STRONG};"
            f" border-radius: 11px;"
            f" color: {palette.ACCENT_PRESSED};"
            f" font-size: 11px;"
            f" font-weight: 600;"
            f" padding: 0 9px;"
            f"}}"
            f"QPushButton:hover {{ background: {palette.ACCENT_SOFT}; border-color: {palette.ACCENT}; }}"
        )
        self.more_groups_btn.clicked.connect(self._open_group_picker)
        self.more_groups_btn.hide()
        row2.addWidget(self.more_groups_btn)

        self.clear_highlight_btn = _MiniPillToggle(_tr("Clear isolate"), self)
        self.clear_highlight_btn.setCheckable(False)
        self.clear_highlight_btn.setFixedHeight(23)
        self.clear_highlight_btn.clicked.connect(lambda: self.groupHighlightToggled.emit(""))
        self.clear_highlight_btn.hide()
        row2.addWidget(self.clear_highlight_btn)

        self.colorbar_widget = _ContinuousColorbarWidget(self)
        self.colorbar_widget.hide()
        row2.addWidget(self.colorbar_widget, 1)

        root.addLayout(row2)

        # Row 3 (auto-hidden when clean): empty-state / isolation / log-zero / off-plot selection cue
        self.status_row_widget = QWidget(self)
        self.status_row_widget.setObjectName("phaseSpaceStatusRow")
        self.status_row_widget.setStyleSheet("background: transparent; border: none;")
        status_layout = QHBoxLayout(self.status_row_widget)
        status_layout.setContentsMargins(0, 0, 0, 0)
        status_layout.setSpacing(8)

        self.status_label = QLabel("", self.status_row_widget)
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet(
            f"color: {palette.TEXT_SECONDARY}; font-size: 11px; background: transparent;"
        )
        status_layout.addWidget(self.status_label, 1)

        self.reset_axes_btn = _MiniPillToggle(_tr("Reset to V–Index"), self.status_row_widget)
        self.reset_axes_btn.setCheckable(False)
        self.reset_axes_btn.setFixedHeight(22)
        self.reset_axes_btn.clicked.connect(self.resetAxesRequested.emit)
        self.reset_axes_btn.hide()
        status_layout.addWidget(self.reset_axes_btn)

        self.keep_visible_btn = _MiniPillToggle(_tr("Keep visible only"), self.status_row_widget)
        self.keep_visible_btn.setCheckable(False)
        self.keep_visible_btn.setFixedHeight(22)
        self.keep_visible_btn.clicked.connect(self.keepVisibleSelectionRequested.emit)
        self.keep_visible_btn.hide()
        status_layout.addWidget(self.keep_visible_btn)

        self.status_row_widget.hide()
        root.addWidget(self.status_row_widget)

        self._legend_chips: list[_LegendChip] = []
        self._more_groups_btn: QPushButton | None = None

    def _make_divider(self, parent: QWidget | None = None) -> QFrame:
        line = QFrame(parent or self)
        line.setFrameShape(QFrame.Shape.NoFrame)
        line.setFixedSize(1, 16)
        line.setStyleSheet(f"background-color: {palette.BORDER}; border: none;")
        return line

    def _apply_responsive_layout(self, *, wrapped: bool) -> None:
        if self._wrapped_controls is wrapped:
            return
        self._wrapped_controls = wrapped
        self._controls_grid.removeWidget(self._axes_group)
        self._controls_grid.removeWidget(self._style_group)
        self._style_divider.setVisible(not wrapped)
        if wrapped:
            self._controls_grid.addWidget(self._axes_group, 0, 0)
            self._controls_grid.addWidget(self._style_group, 1, 0)
            self._controls_grid.setColumnStretch(0, 1)
            self._controls_grid.setColumnStretch(1, 0)
        else:
            self._controls_grid.addWidget(self._axes_group, 0, 0)
            self._controls_grid.addWidget(self._style_group, 0, 1)
            self._controls_grid.setColumnStretch(0, 0)
            self._controls_grid.setColumnStretch(1, 1)
        self.updateGeometry()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        need_wrap = self.width() < self._WRAP_THRESHOLD_PX
        self._apply_responsive_layout(wrapped=need_wrap)

    def populate_options(
        self,
        *,
        presets: Sequence[PresetSpec],
        axes: Sequence[AxisSpec],
        colors: Sequence[ColorSpec],
        x_key: str,
        y_key: str,
        color_key: str,
        y_log: bool,
        clip_p99: bool,
    ) -> None:
        """Refresh dropdown choices and synchronize active values without emitting spurious signals."""
        self._syncing = True
        try:
            self.preset_combo.clear()
            for preset in presets:
                self.preset_combo.addItem(preset.display_label(), userData=preset.key)
            self.preset_combo.addItem(_tr("Custom axes"), userData="custom")

            self.x_combo.clear()
            self.y_combo.clear()
            for spec in axes:
                compact = spec.compact_label()
                self.x_combo.addItem(compact, userData=spec.key)
                self.y_combo.addItem(compact, userData=spec.key)

            self.color_combo.clear()
            for spec in colors:
                self.color_combo.addItem(spec.display_label(), userData=spec.key)

            self._select_combo_data(self.x_combo, x_key)
            self._select_combo_data(self.y_combo, y_key)
            self._select_combo_data(self.color_combo, color_key)
            self._select_combo_data(self.preset_combo, matching_preset_key(x_key, y_key))

            x_spec = AXIS_SPEC_MAP.get(x_key)
            y_spec = AXIS_SPEC_MAP.get(y_key)
            self.x_combo.setToolTip(x_spec.display_label() if x_spec is not None else "")
            self.y_combo.setToolTip(y_spec.display_label() if y_spec is not None else "")
            self.preset_combo.setToolTip(self.preset_combo.currentText())
            self.color_combo.setToolTip(self.color_combo.currentText())

            can_log = bool(y_spec is not None and y_spec.allow_log)
            self.log_y_toggle.setEnabled(can_log)
            self.log_y_toggle.setChecked(bool(y_log and can_log))
            self.clip_p99_toggle.setChecked(bool(clip_p99))
        finally:
            self._syncing = False

    def update_legend(
        self,
        *,
        entries: Sequence[LegendEntry],
        colorbar: ColorbarInfo | None,
        highlight_group_id: str = "",
    ) -> None:
        """Display either clickable discrete group chips or the continuous colorbar."""
        self._active_highlight = highlight_group_id
        self._all_entries = list(entries)
        if colorbar is not None:
            self.legend_scroll.hide()
            self.more_groups_btn.hide()
            self.clear_highlight_btn.hide()
            self.clip_p99_toggle.show()
            self.colorbar_widget.set_colorbar(colorbar)
            self.colorbar_widget.show()
            return

        self.colorbar_widget.hide()
        self.clip_p99_toggle.hide()
        self.legend_scroll.show()
        self.clear_highlight_btn.setVisible(bool(highlight_group_id))

        while self._legend_layout.count():
            item = self._legend_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.setParent(None)
                w.deleteLater()
        self._legend_chips.clear()

        max_inline = 12
        shown = list(entries[:max_inline])
        if highlight_group_id and all(e.group_id != highlight_group_id for e in shown):
            hi = next((e for e in entries if e.group_id == highlight_group_id), None)
            if hi is not None:
                shown = shown[: max_inline - 1] + [hi]

        for entry in shown:
            chip = _LegendChip(entry, highlight_group_id, self._legend_host)
            gid = entry.group_id
            chip.clicked.connect(
                lambda _checked=False, g=gid: self.groupHighlightToggled.emit(
                    "" if self._active_highlight == g else g
                )
            )
            chip.doubleClicked.connect(self.groupSelectRequested.emit)
            self._legend_layout.addWidget(chip)
            self._legend_chips.append(chip)

        if len(entries) > len(shown):
            overflow = len(entries) - len(shown)
            self.more_groups_btn.setText(_tr("+{count} more ▾").format(count=overflow))
            self.more_groups_btn.setToolTip(
                _tr("Search and isolate from all {total:,} groups").format(total=len(entries))
            )
            self.more_groups_btn.show()
            self._more_groups_btn = self.more_groups_btn
        else:
            self.more_groups_btn.hide()
            self._more_groups_btn = None
        self._legend_layout.addStretch(1)

    def update_status(
        self,
        *,
        plottable_count: int = 0,
        active_structure_count: int = 0,
        empty_reason: str = "",
        y_log_zero_count: int = 0,
        isolated_label: str = "",
        total_selected: int = 0,
        visible_selected: int = 0,
        off_plot_selected: int = 0,
    ) -> None:
        """Show contextual status/recovery hints only when an edge state is active."""
        del plottable_count, active_structure_count
        notes: list[str] = []
        if empty_reason:
            notes.append(empty_reason)
        if isolated_label:
            notes.append(
                _tr("Isolated '{label}' (selection, range, and Top-N restricted to this group)").format(
                    label=isolated_label
                )
            )
        if y_log_zero_count > 0:
            notes.append(
                _tr("{count:,} zero/tiny Y values clamped at log₁₀ floor").format(
                    count=y_log_zero_count
                )
            )
        if off_plot_selected > 0:
            notes.append(
                _tr("Selected {total:,} ({visible:,} visible, {hidden:,} off-plot)").format(
                    total=total_selected,
                    visible=visible_selected,
                    hidden=off_plot_selected,
                )
            )

        if not notes:
            self.status_label.setText("")
            self.reset_axes_btn.hide()
            self.keep_visible_btn.hide()
            self.status_row_widget.hide()
            return

        self.status_label.setText(" · ".join(notes))
        self.reset_axes_btn.setVisible(bool(empty_reason))
        self.keep_visible_btn.setVisible(off_plot_selected > 0)
        self.status_row_widget.show()

    def _open_group_picker(self) -> None:
        if not self._all_entries:
            return
        dlg = _GroupPickerDialog(self._all_entries, self._active_highlight, self)
        dlg.groupIsolated.connect(self.groupHighlightToggled.emit)
        dlg.groupSelected.connect(self.groupSelectRequested.emit)
        anchor = self._more_groups_btn or self
        pos = anchor.mapToGlobal(QPoint(0, anchor.height() + 2))
        dlg.move(pos)
        dlg.exec()

    @property
    def last_changed_field(self) -> str:
        return self._last_changed_field

    @property
    def current_x_key(self) -> str:
        return str(self.x_combo.currentData() or "volume_per_atom")

    @property
    def current_y_key(self) -> str:
        return str(self.y_combo.currentData() or "energy_per_atom")

    @property
    def current_color_key(self) -> str:
        return str(self.color_combo.currentData() or "config_type")

    @property
    def is_y_log(self) -> bool:
        return bool(self.log_y_toggle.isEnabled() and self.log_y_toggle.isChecked())

    @property
    def is_clip_p99(self) -> bool:
        return bool(self.clip_p99_toggle.isChecked())

    @staticmethod
    def _select_combo_data(combo: ComboBox, target: str) -> None:
        for i in range(combo.count()):
            if combo.itemData(i) == target:
                combo.setCurrentIndex(i)
                return

    def _on_preset_changed(self) -> None:
        if self._syncing:
            return
        preset_key = str(self.preset_combo.currentData() or "custom")
        if preset_key == "custom":
            return
        preset = next((p for p in PHASE_SPACE_PRESETS if p.key == preset_key), None)
        if preset is None:
            return
        self._syncing = True
        try:
            self._select_combo_data(self.x_combo, preset.x_key)
            self._select_combo_data(self.y_combo, preset.y_key)
            y_spec = AXIS_SPEC_MAP.get(preset.y_key)
            can_log = bool(y_spec is not None and y_spec.allow_log)
            self.log_y_toggle.setEnabled(can_log)
            if not can_log:
                self.log_y_toggle.setChecked(False)
        finally:
            self._syncing = False
        self._last_changed_field = "preset"
        self.configChanged.emit()

    def _emit_field_change(self, field: str) -> None:
        if self._syncing:
            return
        self._syncing = True
        try:
            x_key = self.current_x_key
            y_key = self.current_y_key
            self._select_combo_data(self.preset_combo, matching_preset_key(x_key, y_key))
            y_spec = AXIS_SPEC_MAP.get(y_key)
            can_log = bool(y_spec is not None and y_spec.allow_log)
            self.log_y_toggle.setEnabled(can_log)
            if not can_log and self.log_y_toggle.isChecked():
                self.log_y_toggle.setChecked(False)
        finally:
            self._syncing = False
        self._last_changed_field = field
        self.configChanged.emit()

    def _on_x_changed(self) -> None:
        self._emit_field_change("x_axis")

    def _on_y_changed(self) -> None:
        self._emit_field_change("y_axis")

    def _on_color_changed(self) -> None:
        self._emit_field_change("color_by")

    def _on_log_y_toggled(self) -> None:
        self._emit_field_change("y_log")

    def _on_p99_toggled(self) -> None:
        self._emit_field_change("clip_p99")
