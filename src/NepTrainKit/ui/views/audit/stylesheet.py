#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Stylesheet, layout constants, and translation helpers for Training Set Audit."""
from __future__ import annotations

from collections.abc import Callable
from types import BuiltinMethodType
from typing import Any

from PySide6.QtCore import QCoreApplication, Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QWidget
from qfluentwidgets import ComboBox, PushButton


OVERVIEW_KEY = "__audit_overview__"
OVERVIEW_COUNT_TEXT_ROLE = Qt.ItemDataRole.UserRole + 1
# Cells narrower than this keep colour only; numbers would be elided.
OVERVIEW_COUNT_MIN_CELL = 30
OVERVIEW_MAX_CELL = 64
DIMENSION_COLUMN_MIN_WIDTH = 840
TOPIC_CATEGORY_COLORS = {
    "blocker": (QColor("#a61b1b"), QColor("#fdecec")),
    "review": (QColor("#a14d16"), QColor("#fff1df")),
    "thin": (QColor("#087f78"), QColor("#e7f5f3")),
    "imbalance": (QColor("#7b5a14"), QColor("#fff6dc")),
    "redundancy": (QColor("#5c4aa3"), QColor("#f0edff")),
    "info": (QColor("#526267"), QColor("#eef2f3")),
}


AUDIT_STYLESHEET = """
QWidget#TrainingSetAuditWidget {
    background: #f5f7f8;
    color: #243135;
}
QLabel#auditNoDatasetState {
    color: #243135;
    font-size: 18px;
    font-weight: 600;
}
QFrame#auditNoDatasetPanel {
    min-width: 430px;
    max-width: 560px;
    background: #ffffff;
    border: 1px solid #dfe6e8;
    border-radius: 10px;
}
QLabel#auditNoDatasetHint {
    color: #657579;
    font-size: 13px;
}
QFrame#auditHeader,
QFrame#auditDimensionRail,
QFrame#auditMetricBand,
QFrame#auditAnalysisPanel,
QFrame#auditFindingsPanel,
QFrame#auditEvidencePanel,
QFrame#auditCooccurrencePanel,
QFrame#auditElementSetsPanel,
QFrame#auditCompositionHeader,
QFrame#auditReviewBanner,
QFrame#auditTargetDefinitionPanel,
QFrame#auditModelPanel {
    background: #ffffff;
    border: 1px solid #d9e1e3;
    border-radius: 5px;
}
QFrame#auditReviewBanner {
    background: #eef8f6;
    border-color: #b9dcd7;
}
QFrame#overviewOrderCard {
    background: #f7f9fa;
    border: 1px solid #e1e7e9;
    border-radius: 4px;
}
QFrame#overviewHeatLegend {
    background: transparent;
    border: 1px solid #cbd5e1;
}
QLabel#auditTitle {
    color: #18272b;
    font-size: 17px;
    font-weight: 600;
}
QLabel#auditDataset,
QLabel#auditGeneratedAt,
QLabel#metricLabel,
QLabel#auditChartSelection,
QLabel#panelHint {
    color: #657579;
    font-size: 11px;
}
QLabel#panelTitle,
QLabel#evidenceHeading,
QLabel#railMetaTitle {
    color: #243135;
    font-size: 12px;
    font-weight: 600;
}
QLabel#reviewSummary {
    color: #183b38;
    font-size: 13px;
    font-weight: 600;
}
QLabel#coverageBadge {
    color: #4338ca;
    background: #eef2ff;
    border: 1px solid #c7d2fe;
    border-radius: 9px;
    padding: 4px 8px;
    font-size: 10px;
    font-weight: 600;
}
QLabel#overviewOrderValue {
    color: #243135;
    font-size: 13px;
    font-weight: 600;
}
QLabel#overviewOrderLabel {
    color: #657579;
    font-size: 10px;
}
QLabel#matrixSelectionStatus {
    color: #526267;
    background: #f8fafc;
    border: 1px solid #dbe3e6;
    border-radius: 4px;
    padding: 4px 8px;
    font-size: 11px;
}
QLabel#matrixSelectionStatus[active="true"] {
    color: #9a3412;
    background: #fff7ed;
    border-color: #fb923c;
    font-weight: 600;
}
QLabel#targetResultSummary {
    color: #315b57;
    background: #eef8f6;
    border: 1px solid #b9dcd7;
    border-radius: 4px;
    padding: 7px 10px;
    font-size: 12px;
}
QLabel#selectedTopicTitle {
    color: #243135;
    font-size: 13px;
    font-weight: 600;
}
QLabel#railMetaValue {
    color: #526267;
    font-size: 11px;
}
QLabel#metricValue {
    color: #087f78;
    font-size: 14px;
    font-weight: 600;
}
QFrame#metricDivider {
    color: #d9e1e3;
    max-width: 1px;
}
QTableWidget#elementCooccurrenceTable {
    background: #ffffff;
    alternate-background-color: #ffffff;
    gridline-color: #ffffff;
    border: 1px solid #e1e7e9;
    border-radius: 4px;
    outline: 0;
}
QTableWidget#elementCooccurrenceTable::item {
    padding: 0;
    border: 1px solid #ffffff;
}
QTableWidget#elementCooccurrenceTable::item:selected {
    border: 3px solid #f97316;
}
QTableWidget#overviewElementSetsTable {
    background: #ffffff;
    alternate-background-color: #f7f9fa;
    border: 1px solid #e1e7e9;
    border-radius: 4px;
    outline: 0;
}
QListWidget#auditDimensionList {
    background: transparent;
    border: 0;
    outline: 0;
}
QListWidget#auditDimensionList::item {
    color: #425257;
    min-height: 38px;
    padding: 4px 8px;
    border-left: 3px solid transparent;
}
QListWidget#auditDimensionList::item:selected {
    color: #075f5a;
    background: #eaf5f4;
    border-left: 3px solid #087f78;
}
QTabWidget#auditPageTabs::pane {
    border: 0;
    background: transparent;
}
QTabBar::tab {
    color: #657579;
    background: transparent;
    min-width: 72px;
    padding: 6px 10px;
    border: 0;
    border-bottom: 2px solid transparent;
}
QTabBar::tab:selected {
    color: #087f78;
    border-bottom: 2px solid #087f78;
}
QSplitter#auditCompositionSplitter::handle {
    background: #e5ebed;
    margin: 6px 3px;
    border-radius: 1px;
}
QLabel#auditAnalysisStatus {
    color: #657579;
    padding-left: 6px;
}
QTextEdit#evidenceText {
    color: #334247;
    background: #f8fafb;
    border: 1px solid #d9e1e3;
    border-radius: 4px;
    padding: 5px;
}
QLabel#auditFindingsEmpty {
    color: #657579;
    padding: 10px 4px;
}
"""


def _tr(text: str) -> str:
    return QCoreApplication.translate("TrainingSetAuditWidget", text)


def resolve_tr(owner: Any) -> Callable[[str], str]:
    """Return a translator pinned to ``TrainingSetAuditWidget`` while honoring test overrides."""
    if owner is not None:
        if "tr" in getattr(owner, "__dict__", {}):
            return owner.tr
        cls_tr = getattr(type(owner), "tr", None)
        if cls_tr is not None and not isinstance(cls_tr, BuiltinMethodType):
            return owner.tr
    return _tr


def apply_audit_stylesheet(widget: QWidget) -> None:
    """Apply the Training Set Audit dashboard QSS."""
    widget.setStyleSheet(AUDIT_STYLESHEET)


def set_fitted_button_text(button: PushButton, text: str) -> None:
    """Update dynamic button text without retaining a stale narrow geometry."""
    button.setText(text)
    button.ensurePolished()
    button.setMinimumWidth(button.sizeHint().width())
    button.updateGeometry()


def fit_combo_to_contents(combo: ComboBox, minimum_width: int) -> None:
    """Reserve enough width for the longest localized item."""
    metrics = combo.fontMetrics()
    text_width = max(
        (
            metrics.horizontalAdvance(combo.itemText(index))
            for index in range(combo.count())
        ),
        default=0,
    )
    combo.setMinimumWidth(max(minimum_width, text_width + 48))
    combo.updateGeometry()
