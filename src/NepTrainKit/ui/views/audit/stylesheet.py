#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Palette-aligned stylesheet, delegates, and translation helpers for Training Set Audit."""
from __future__ import annotations

from collections.abc import Callable
from types import BuiltinMethodType
from typing import Any

from PySide6.QtCore import QCoreApplication, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter
from PySide6.QtWidgets import QStyle, QStyledItemDelegate, QWidget
from qfluentwidgets import ComboBox, PushButton

from NepTrainKit import palette


OVERVIEW_KEY = "__audit_overview__"
OVERVIEW_COUNT_TEXT_ROLE = Qt.ItemDataRole.UserRole + 1
OVERVIEW_COUNT_MIN_CELL = 30
OVERVIEW_MAX_CELL = 56
DIMENSION_COLUMN_MIN_WIDTH = 840

TOPIC_CATEGORY_COLORS = {
    "blocker": (QColor(palette.DANGER), QColor(palette.DANGER_SOFT)),
    "review": (QColor(palette.WARNING_STRONG), QColor(palette.WARNING_SOFT)),
    "thin": (QColor(palette.INFO), QColor(palette.INFO_SOFT)),
    "imbalance": (QColor(palette.INFO), QColor(palette.INFO_SOFT)),
    "redundancy": (QColor("#6D28D9"), QColor("#F3EFFE")),
    "info": (QColor(palette.TEXT_SECONDARY), QColor(palette.SURFACE_SUBTLE)),
}

PILL_FG_ROLE = Qt.ItemDataRole.UserRole + 11
PILL_BG_ROLE = Qt.ItemDataRole.UserRole + 12


class AuditPillDelegate(QStyledItemDelegate):
    """Paint crisp rounded semantic pill badges inside table cells (never full-cell floods)."""

    def paint(self, painter: QPainter, option, index) -> None:
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if option.state & QStyle.StateFlag.State_Selected:
            painter.fillRect(option.rect, QColor("#EBF9FA"))
        elif option.state & QStyle.StateFlag.State_MouseOver:
            painter.fillRect(option.rect, QColor("#F8FAFC"))
        painter.setPen(QColor("#F1F5F9"))
        painter.drawLine(option.rect.bottomLeft(), option.rect.bottomRight())

        text = str(index.data(Qt.ItemDataRole.DisplayRole) or "")
        if text:
            fg = index.data(PILL_FG_ROLE)
            bg = index.data(PILL_BG_ROLE)
            fg_color = fg if isinstance(fg, QColor) else QColor(palette.TEXT_SECONDARY)
            bg_color = bg if isinstance(bg, QColor) else QColor(palette.SURFACE_SUBTLE)
            font = QFont(option.font)
            font.setPixelSize(11)
            font.setWeight(QFont.Weight.DemiBold)
            painter.setFont(font)
            fm = painter.fontMetrics()
            pill_w = min(option.rect.width() - 10, fm.horizontalAdvance(text) + 14)
            pill_h = 20.0
            x = option.rect.left() + 6.0
            y = option.rect.center().y() - pill_h / 2.0
            pill_rect = QRectF(x, y, max(24.0, float(pill_w)), pill_h)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(bg_color)
            painter.drawRoundedRect(pill_rect, 5.0, 5.0)
            painter.setPen(fg_color)
            elided = fm.elidedText(text, Qt.TextElideMode.ElideRight, max(12, int(pill_w) - 8))
            painter.drawText(pill_rect, Qt.AlignmentFlag.AlignCenter, elided)
        painter.restore()


class AuditShareBarDelegate(QStyledItemDelegate):
    """Paint a right-aligned share percentage with a subtle accent sparkbar underneath."""

    def paint(self, painter: QPainter, option, index) -> None:
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if option.state & QStyle.StateFlag.State_Selected:
            painter.fillRect(option.rect, QColor("#EBF9FA"))
        elif option.state & QStyle.StateFlag.State_MouseOver:
            painter.fillRect(option.rect, QColor("#F8FAFC"))
        painter.setPen(QColor("#F1F5F9"))
        painter.drawLine(option.rect.bottomLeft(), option.rect.bottomRight())

        text = str(index.data(Qt.ItemDataRole.DisplayRole) or "")
        raw_share = index.data(Qt.ItemDataRole.UserRole)
        share = float(raw_share) if isinstance(raw_share, (int, float)) else 0.0
        share = max(0.0, min(1.0, share))

        bar_w = min(40.0, max(24.0, option.rect.width() * 0.36))
        bar_h = 5.0
        bar_x = option.rect.right() - bar_w - 8.0
        bar_y = option.rect.center().y() - bar_h / 2.0
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#EEF2F6"))
        painter.drawRoundedRect(QRectF(bar_x, bar_y, bar_w, bar_h), 2.5, 2.5)
        if share > 0.0:
            fill_w = max(3.0, bar_w * share)
            painter.setBrush(QColor(palette.ACCENT))
            painter.drawRoundedRect(QRectF(bar_x, bar_y, fill_w, bar_h), 2.5, 2.5)

        text_rect = QRectF(option.rect.left() + 4.0, option.rect.top(), max(20.0, bar_x - option.rect.left() - 10.0), option.rect.height())
        painter.setPen(QColor(palette.TEXT_PRIMARY))
        painter.setFont(option.font)
        painter.drawText(text_rect, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, text)
        painter.restore()


AUDIT_STYLESHEET = f"""
QWidget#TrainingSetAuditWidget {{
    background: #F6F8FB;
    color: {palette.TEXT_PRIMARY};
}}
QScrollArea#auditScrollArea,
QWidget#auditScrollContent {{
    background: transparent;
    border: none;
}}
QFrame#auditNoDatasetPanel {{
    min-width: 440px;
    max-width: 560px;
    background: {palette.SURFACE};
    border: 1px solid {palette.BORDER};
    border-radius: 12px;
}}
QLabel#auditNoDatasetState {{
    color: {palette.TEXT_PRIMARY};
    font-size: 17px;
    font-weight: 700;
}}
QLabel#auditNoDatasetHint {{
    color: {palette.TEXT_SECONDARY};
    font-size: 12.5px;
}}
QFrame#auditHeader,
QFrame#auditDimensionRail,
QFrame#auditMetricBand,
QFrame#auditAnalysisPanel,
QFrame#auditFindingsPanel,
QFrame#auditEvidencePanel,
QFrame#auditCooccurrencePanel,
QFrame#auditPhaseSpacePanel,
QFrame#auditConfigPanel,
QFrame#auditSnapshotPanel,
QFrame#auditElementSetsPanel,
QFrame#auditCompositionPanel,
QFrame#auditCompositionHeader,
QFrame#auditReviewBanner,
QFrame#auditTargetDefinitionPanel,
QFrame#auditModelPanel {{
    background: {palette.SURFACE};
    border: 1px solid {palette.BORDER};
    border-radius: 10px;
}}
QFrame#auditModelPanel[compact="true"] {{
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 8px;
}}
QWidget#auditHealthCell {{
    border-radius: 7px;
}}
QWidget#auditHealthCell:hover {{
    background: #F8FAFC;
}}
QFrame#auditTargetDefinitionPanel {{
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 8px;
}}
QFrame#auditExplainCard {{
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 8px;
}}
QFrame#overviewOrderCard {{
    background: #F8FAFC;
    border: 1px solid #EEF2F6;
    border-radius: 6px;
}}
QFrame#overviewHeatLegend {{
    background: transparent;
    border: 1px solid #CBD5E1;
    border-radius: 3px;
}}
QLabel#auditTitle {{
    color: {palette.TEXT_PRIMARY};
    font-size: 16px;
    font-weight: 700;
}}
QLabel#auditDataset {{
    color: #334155;
    background: #F1F5F9;
    border: 1px solid #E2E8F0;
    border-radius: 6px;
    padding: 2px 9px;
    font-size: 12px;
    font-weight: 500;
}}
QLabel#auditScopePill {{
    color: {palette.ACCENT_PRESSED};
    background: {palette.ACCENT_SOFT};
    border: 1px solid {palette.ACCENT_BORDER};
    border-radius: 6px;
    padding: 2px 8px;
    font-size: 11.5px;
    font-weight: 600;
}}
QLabel#auditModelBadge {{
    color: #0F766E;
    background: #ECFDF5;
    border: 1px solid #A7F3D0;
    border-radius: 6px;
    padding: 2px 8px;
    font-size: 11.5px;
    font-weight: 600;
}}
QLabel#auditGeneratedAt,
QLabel#metricLabel,
QLabel#auditChartSelection,
QLabel#panelHint {{
    color: {palette.TEXT_SECONDARY};
    font-size: 11.5px;
}}
QLabel#metricSub {{
    color: #64748B;
    font-size: 11px;
}}
QLabel#panelTitle,
QLabel#evidenceHeading,
QLabel#railMetaTitle {{
    color: {palette.TEXT_PRIMARY};
    font-size: 13.5px;
    font-weight: 700;
}}
QLabel#reviewSummary {{
    color: {palette.TEXT_PRIMARY};
    font-size: 12.5px;
    font-weight: 600;
}}
QLabel#coverageBadge {{
    color: {palette.ACCENT_PRESSED};
    background: {palette.ACCENT_SOFT};
    border: 1px solid {palette.ACCENT_BORDER};
    border-radius: 6px;
    padding: 2px 8px;
    font-size: 11px;
    font-weight: 600;
}}
QLabel#overviewOrderValue {{
    color: {palette.TEXT_PRIMARY};
    font-size: 12.5px;
    font-weight: 600;
}}
QLabel#overviewOrderLabel {{
    color: {palette.TEXT_SECONDARY};
    font-size: 10.5px;
}}
QLabel#matrixSelectionStatus {{
    color: {palette.TEXT_SECONDARY};
    background: #F8FAFC;
    border: 1px solid #EEF2F6;
    border-radius: 6px;
    padding: 4px 10px;
    font-size: 11.5px;
}}
QLabel#matrixSelectionStatus[active="true"] {{
    color: #9A3412;
    background: #FFF7ED;
    border-color: #FDBA74;
    font-weight: 600;
}}
QLabel#targetResultSummary {{
    color: #334155;
    background: #F0FDFA;
    border: 1px solid #99F6E4;
    border-radius: 7px;
    padding: 6px 10px;
    font-size: 12px;
}}
QLabel#selectedTopicTitle {{
    color: {palette.TEXT_PRIMARY};
    font-size: 14px;
    font-weight: 700;
}}
QLabel#railMetaValue {{
    color: {palette.TEXT_SECONDARY};
    font-size: 11.5px;
}}
QLabel#metricValue {{
    color: {palette.TEXT_PRIMARY};
    font-size: 15.5px;
    font-weight: 700;
}}
QFrame#metricDivider {{
    background: #EEF2F6;
    border: none;
    max-width: 1px;
    margin: 4px 0;
}}
QTableWidget#elementCooccurrenceTable {{
    background: {palette.SURFACE};
    alternate-background-color: {palette.SURFACE};
    gridline-color: {palette.SURFACE};
    border: none;
    outline: 0;
}}
QTableWidget#elementCooccurrenceTable::item {{
    padding: 0;
    border: 2px solid {palette.SURFACE};
    border-radius: 5px;
}}
QTableWidget#elementCooccurrenceTable::item:selected {{
    border: 2px solid {palette.PLOT_SELECTED};
}}
QTableWidget#overviewElementSetsTable,
QTableWidget#overviewConfigTable,
QTableWidget#auditFindingsTable,
QTableWidget#auditCompositionTable,
QTableWidget#auditSroEvidenceTable,
QTableWidget#auditModelErrorTable,
QTableWidget#auditTargetTable {{
    background: {palette.SURFACE};
    border: 1px solid #EEF2F6;
    border-radius: 8px;
    outline: 0;
    font-size: 12px;
    selection-background-color: #EBF9FA;
    selection-color: {palette.TEXT_PRIMARY};
}}
QTableWidget#overviewElementSetsTable::item,
QTableWidget#overviewConfigTable::item,
QTableWidget#auditFindingsTable::item,
QTableWidget#auditCompositionTable::item,
QTableWidget#auditSroEvidenceTable::item,
QTableWidget#auditModelErrorTable::item,
QTableWidget#auditTargetTable::item {{
    border-bottom: 1px solid #F1F5F9;
    padding: 0 8px;
}}
QTableWidget#overviewElementSetsTable QHeaderView::section,
QTableWidget#overviewConfigTable QHeaderView::section,
QTableWidget#auditFindingsTable QHeaderView::section,
QTableWidget#auditCompositionTable QHeaderView::section,
QTableWidget#auditSroEvidenceTable QHeaderView::section,
QTableWidget#auditModelErrorTable QHeaderView::section,
QTableWidget#auditTargetTable QHeaderView::section {{
    background: #F8FAFC;
    color: #475569;
    font-size: 11.5px;
    font-weight: 600;
    border: none;
    border-bottom: 1px solid #E2E8F0;
    padding: 0 8px;
    height: 32px;
}}
QListWidget#auditDimensionList {{
    background: transparent;
    border: 0;
    outline: 0;
}}
QListWidget#auditDimensionList::item {{
    color: #334155;
    min-height: 40px;
    padding: 5px 9px;
    border-radius: 6px;
    border-left: 3px solid transparent;
    font-size: 12.5px;
}}
QListWidget#auditDimensionList::item:hover {{
    background: #F8FAFC;
}}
QListWidget#auditDimensionList::item:selected {{
    color: {palette.ACCENT_PRESSED};
    background: {palette.ACCENT_SOFT};
    border-left: 3px solid {palette.ACCENT};
    font-weight: 600;
}}
QTabWidget#auditPageTabs::pane {{
    border: 0;
    background: transparent;
}}
QSplitter::handle {{
    background: transparent;
}}
QLabel#auditAnalysisStatus {{
    color: {palette.TEXT_SECONDARY};
    font-size: 12px;
    padding-left: 2px;
}}
QLabel#explainBody {{
    color: #334155;
    font-size: 12.5px;
}}
QLabel#auditFindingsEmpty {{
    color: {palette.TEXT_SECONDARY};
    font-size: 13px;
    padding: 20px 8px;
}}
QLabel#inventoryDetails {{
    color: #334155;
    background: #F8FAFC;
    border: 1px solid #EEF2F6;
    border-radius: 8px;
    padding: 8px 10px;
    font-size: 12px;
}}
"""


def _tr(text: str) -> str:
    return QCoreApplication.translate("TrainingSetAuditWidget", text)


def resolve_tr(owner: Any) -> Callable[[str], str]:
    """Return a translator pinned to ``TrainingSetAuditWidget`` while honoring test overrides."""
    if owner is not None:
        if "tr" in getattr(owner, "__dict__", {}):
            return owner.tr
        tr = getattr(owner, "tr", None)
        if callable(tr) and not isinstance(tr, BuiltinMethodType):
            owner_cls = type(owner)
            if owner_cls is not QWidget and "tr" in owner_cls.__dict__:
                return tr
    return _tr


def apply_audit_stylesheet(owner: Any) -> None:
    """Apply the unified palette-aligned stylesheet."""
    owner.setStyleSheet(AUDIT_STYLESHEET)


def set_fitted_button_text(
    button: PushButton, text: str, minimum_width: int = 0
) -> None:
    """Set button text and ensure width accommodates Chinese or English labels cleanly."""
    button.setText(text)
    metrics = button.fontMetrics()
    icon_space = 22 if not button.icon().isNull() else 0
    needed = max(minimum_width, metrics.horizontalAdvance(text) + icon_space + 26)
    button.setMinimumWidth(needed)


def fit_combo_to_contents(combo: ComboBox, minimum_width: int = 0) -> None:
    """Size a ``ComboBox`` to its widest item without clipping."""
    metrics = combo.fontMetrics()
    widest = max(
        (metrics.horizontalAdvance(combo.itemText(i)) for i in range(combo.count())),
        default=0,
    )
    combo.setMinimumWidth(max(minimum_width, min(320, widest + 42)))
