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
OVERVIEW_COUNT_MIN_CELL = 28
OVERVIEW_MAX_CELL = 42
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
PAIR_TILE_BG_ROLE = Qt.ItemDataRole.UserRole + 13
PAIR_TILE_FG_ROLE = Qt.ItemDataRole.UserRole + 14
PAIR_TILE_BORDER_ROLE = Qt.ItemDataRole.UserRole + 15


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


class AuditMetricBadgeDelegate(QStyledItemDelegate):
    """Paint right-aligned tabular RMSE metrics with optional subtle severity badge."""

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
            font = QFont(option.font)
            font.setPixelSize(11.5)
            if isinstance(bg, QColor) and bg.alpha() > 0:
                font.setWeight(QFont.Weight.DemiBold)
                painter.setFont(font)
                fm = painter.fontMetrics()
                pill_w = min(option.rect.width() - 10, fm.horizontalAdvance(text) + 14)
                pill_h = 21.0
                x = option.rect.right() - pill_w - 6.0
                y = option.rect.center().y() - pill_h / 2.0
                pill_rect = QRectF(x, y, max(32.0, float(pill_w)), pill_h)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(bg)
                painter.drawRoundedRect(pill_rect, 5.0, 5.0)
                painter.setPen(fg if isinstance(fg, QColor) else QColor(palette.TEXT_PRIMARY))
                painter.drawText(pill_rect, Qt.AlignmentFlag.AlignCenter, text)
            else:
                painter.setFont(font)
                painter.setPen(fg if isinstance(fg, QColor) else QColor(palette.TEXT_SECONDARY))
                text_rect = QRectF(option.rect.left() + 6.0, option.rect.top(), max(16.0, option.rect.width() - 14.0), option.rect.height())
                painter.drawText(text_rect, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, text)
        painter.restore()


class AuditPairRminDelegate(QStyledItemDelegate):
    """Paint crisp rounded collision-coded distance tiles for the pair r_min matrix."""

    def paint(self, painter: QPainter, option, index) -> None:
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        bg = index.data(PAIR_TILE_BG_ROLE)
        if not isinstance(bg, QColor) or bg.alpha() == 0:
            painter.restore()
            return
        fg = index.data(PAIR_TILE_FG_ROLE)
        border = index.data(PAIR_TILE_BORDER_ROLE)
        tile_rect = QRectF(option.rect).adjusted(2.5, 2.5, -2.5, -2.5)
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        hovered = bool(option.state & QStyle.StateFlag.State_MouseOver)
        painter.setBrush(bg)
        if selected:
            pen = painter.pen()
            pen.setColor(QColor(palette.ACCENT))
            pen.setWidthF(2.0)
            painter.setPen(pen)
        elif hovered and (index.flags() & Qt.ItemFlag.ItemIsSelectable):
            pen = painter.pen()
            pen.setColor(QColor(palette.ACCENT_PRESSED))
            pen.setWidthF(1.3)
            painter.setPen(pen)
        elif isinstance(border, QColor) and border.alpha() > 0:
            pen = painter.pen()
            pen.setColor(border)
            pen.setWidthF(1.0)
            painter.setPen(pen)
        else:
            painter.setPen(Qt.PenStyle.NoPen)
        painter.drawRoundedRect(tile_rect, 6.0, 6.0)

        text = str(index.data(Qt.ItemDataRole.DisplayRole) or "")
        if text:
            font = QFont(option.font)
            font.setPixelSize(11.5)
            font.setWeight(QFont.Weight.DemiBold)
            painter.setFont(font)
            painter.setPen(fg if isinstance(fg, QColor) else QColor(palette.TEXT_PRIMARY))
            painter.drawText(tile_rect, Qt.AlignmentFlag.AlignCenter, text)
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
QFrame#auditMetricBand,
QFrame#auditCoverageStageCard,
QFrame#auditFindingsPanel,
QFrame#auditEvidencePanel,
QFrame#auditModelPanel {{
    background: {palette.SURFACE};
    border: 1px solid {palette.BORDER};
    border-radius: 10px;
}}
QFrame#auditCooccurrencePanel,
QFrame#auditCompositionPanel,
QFrame#auditPairMatrixSubPanel,
QFrame#auditPairChartSubPanel {{
    background: #F8FAFC;
    border: 1px solid #EEF2F6;
    border-radius: 8px;
}}
QFrame#auditConfigPanel,
QFrame#auditAnalysisPanel,
QFrame#auditDistributionPanel {{
    background: transparent;
    border: none;
}}
QFrame#auditEvidencePromptBanner {{
    background: #F0FDFA;
    border: 1px solid #99F6E4;
    border-radius: 8px;
}}
QFrame#auditDuplicateBar {{
    background: #FFFBEB;
    border: 1px solid #FDE68A;
    border-radius: 8px;
}}
QFrame#pairRminStatCard {{
    background: {palette.SURFACE};
    border: 1px solid #E2E8F0;
    border-radius: 7px;
}}
QLabel#pairRminStatValue {{
    color: {palette.TEXT_PRIMARY};
    font-size: 14px;
    font-weight: 700;
}}
QLabel#pairRminStatLabel {{
    color: {palette.TEXT_SECONDARY};
    font-size: 11px;
}}
QTableWidget#pairRminTable {{
    background: transparent;
    border: none;
    gridline-color: transparent;
    outline: 0;
}}
QTableWidget#pairRminTable QHeaderView,
QTableWidget#pairRminTable QTableCornerButton::section {{
    background: transparent;
    border: none;
}}
QTableWidget#pairRminTable QHeaderView::section {{
    background: transparent;
    color: #334155;
    font-size: 11.5px;
    font-weight: 700;
    border: none;
    padding: 2px;
}}
QFrame#auditCoveragePillTray {{
    background: #F1F5F9;
    border: 1px solid #E2E8F0;
    border-radius: 8px;
}}
QPushButton#auditCoveragePill {{
    background: transparent;
    border: 1px solid transparent;
    border-radius: 6px;
    color: #475569;
    font-size: 12px;
    font-weight: 500;
    padding: 0 11px;
}}
QPushButton#auditCoveragePill:hover {{
    background: rgba(255, 255, 255, 0.7);
    color: #0F172A;
}}
QPushButton#auditCoveragePill:checked {{
    background: {palette.SURFACE};
    border-color: #CBD5E1;
    color: {palette.ACCENT_PRESSED};
    font-weight: 700;
}}
QLabel#auditModelInlineBadge {{
    color: #0F766E;
    background: #ECFDF5;
    border: 1px solid #A7F3D0;
    border-radius: 6px;
    padding: 2px 8px;
    font-size: 11px;
    font-weight: 600;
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
    background: {palette.SURFACE};
    border: 1px solid #E2E8F0;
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
    background: transparent;
    border: none;
    padding: 0 2px;
    font-size: 11.5px;
}}
QLabel#matrixSelectionStatus[active="true"] {{
    color: #9A3412;
    background: #FFF7ED;
    border: 1px solid #FDBA74;
    border-radius: 5px;
    padding: 2px 8px;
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
    background: transparent;
    alternate-background-color: transparent;
    gridline-color: transparent;
    border: none;
    outline: 0;
}}
QTableWidget#elementCooccurrenceTable QHeaderView,
QTableWidget#elementCooccurrenceTable QTableCornerButton::section {{
    background: transparent;
    border: none;
}}
QTableWidget#elementCooccurrenceTable QHeaderView::section {{
    background: transparent;
    color: #334155;
    font-size: 11.5px;
    font-weight: 700;
    border: none;
    padding: 2px;
}}
QTableWidget#elementCooccurrenceTable::item {{
    padding: 0;
    border: 2px solid #F8FAFC;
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
QTableWidget#auditEvidenceDetailTable,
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
QTableWidget#overviewConfigTable::item {{
    border-bottom: 1px solid #F1F5F9;
    padding: 0 5px;
}}
QTableWidget#overviewConfigTable QHeaderView::section {{
    background: #F8FAFC;
    color: #475569;
    font-size: 11px;
    font-weight: 600;
    border: none;
    border-bottom: 1px solid #E2E8F0;
    padding: 0 5px;
    height: 30px;
}}
QTableWidget#overviewElementSetsTable::item,
QTableWidget#auditFindingsTable::item,
QTableWidget#auditCompositionTable::item,
QTableWidget#auditSroEvidenceTable::item,
QTableWidget#auditEvidenceDetailTable::item,
QTableWidget#auditModelErrorTable::item,
QTableWidget#auditTargetTable::item {{
    border-bottom: 1px solid #F1F5F9;
    padding: 0 8px;
}}
QTableWidget#overviewElementSetsTable QHeaderView::section,
QTableWidget#auditFindingsTable QHeaderView::section,
QTableWidget#auditCompositionTable QHeaderView::section,
QTableWidget#auditSroEvidenceTable QHeaderView::section,
QTableWidget#auditEvidenceDetailTable QHeaderView::section,
QTableWidget#auditModelErrorTable QHeaderView::section,
QTableWidget#auditTargetTable QHeaderView::section {{
    background: #F8FAFC;
    color: #475569;
    font-size: 11px;
    font-weight: 600;
    border: none;
    border-bottom: 1px solid #E2E8F0;
    padding: 0 8px;
    height: 29px;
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
QLabel#auditDetailSubtitle {{
    color: #475569;
    font-size: 12px;
    font-weight: 600;
}}
QPushButton#auditGhostLinkBtn {{
    color: {palette.ACCENT};
    background: #F0FDFA;
    border: 1px solid #CCFBF1;
    border-radius: 5px;
    font-size: 11px;
    font-weight: 600;
    padding: 0 9px;
}}
QPushButton#auditGhostLinkBtn:hover {{
    background: #CCFBF1;
    border-color: #99F6E4;
}}
QTableWidget#auditReviewDetailTable {{
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 8px;
    gridline-color: #F1F5F9;
    font-size: 12px;
}}
QTableWidget#auditReviewDetailTable::item {{
    padding: 2px 8px;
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


def set_audit_cta_emphasis(button: Any, *, primary: bool) -> None:
    """Toggle crisp solid-teal primary vs outline secondary CTA styling on QPushButton."""
    if primary:
        button.setStyleSheet(
            f"QPushButton {{ background: {palette.ACCENT}; color: #FFFFFF; "
            f"border: 1px solid {palette.ACCENT_PRESSED}; border-radius: 6px; "
            f"font-size: 12px; font-weight: 600; padding: 0 13px; }}"
            f"QPushButton:hover {{ background: {palette.ACCENT_PRESSED}; }}"
            "QPushButton:disabled { background: #B2DFDB; border-color: #B2DFDB; color: #FFFFFF; }"
        )
    else:
        button.setStyleSheet(
            "QPushButton { background: #FFFFFF; color: #334155; "
            "border: 1px solid #DDE3EC; border-radius: 6px; "
            "font-size: 12px; font-weight: 500; padding: 0 11px; }"
            "QPushButton:hover { background: #F8FAFC; border-color: #CBD5E1; color: #0F172A; }"
            "QPushButton:disabled { background: #F8FAFC; border-color: #EEF2F6; color: #CBD5E1; }"
        )


def set_fitted_button_text(
    button: PushButton, text: str, minimum_width: int = 0
) -> None:
    """Set button text and ensure width accommodates Chinese or English labels cleanly."""
    button.setText(text)
    metrics = button.fontMetrics()
    icon_space = 22 if not button.icon().isNull() else 0
    needed = max(minimum_width, button.sizeHint().width(), metrics.horizontalAdvance(text) + icon_space + 26)
    button.setMinimumWidth(needed)


def fit_combo_to_contents(combo: ComboBox, minimum_width: int = 0) -> None:
    """Size a ``ComboBox`` to its widest item without clipping."""
    metrics = combo.fontMetrics()
    widest = max(
        (metrics.horizontalAdvance(combo.itemText(i)) for i in range(combo.count())),
        default=0,
    )
    combo.setMinimumWidth(max(minimum_width, min(320, widest + 42)))
