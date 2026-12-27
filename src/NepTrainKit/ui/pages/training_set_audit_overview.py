#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Presentation model for the Training Set Audit composition overview."""
from __future__ import annotations

from dataclasses import dataclass
from math import log1p

from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor, QPen
from PySide6.QtWidgets import QStyle
from qfluentwidgets import TableItemDelegate

from NepTrainKit.core.audit.result import DatasetInventory


# Single-hue sequential scale aligned to NepTrainKit.palette.ACCENT (#009FAA → #006A71).
OVERVIEW_HEAT_COLORS = (
    "#EAF8F9",
    "#CDEEEF",
    "#A8E0E4",
    "#7CCFD5",
    "#4BBAC2",
    "#1EA3AD",
    "#008B95",
    "#00757D",
    "#005A61",
)


@dataclass(frozen=True)
class ElementSetSummary:
    """One exact set of present elements, aggregated across stoichiometries."""

    elements: tuple[str, ...]
    structure_count: int
    structure_indices: tuple[int, ...]


class MatrixItemDelegate(TableItemDelegate):
    """Paint compact heatmap tiles with centered counts and zero Fluent padding elision."""

    def setSelectedRows(self, indexes) -> None:
        del indexes
        self.selectedRows.clear()

    def paint(self, painter, option, index) -> None:
        painter.save()
        rect = option.rect.adjusted(1, 1, -1, -1)
        bg = index.data(Qt.ItemDataRole.BackgroundRole)
        if isinstance(bg, QBrush):
            bg_color = bg.color()
        elif isinstance(bg, QColor):
            bg_color = bg
        else:
            bg_color = QColor("#ffffff")
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(bg_color)
        painter.drawRoundedRect(rect, 3, 3)

        if option.state & QStyle.StateFlag.State_Selected:
            painter.setPen(QPen(QColor("#0F172A"), 1.6))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(rect.adjusted(1, 1, -1, -1), 3, 3)

        text = index.data(Qt.ItemDataRole.DisplayRole)
        if text:
            fg = index.data(Qt.ItemDataRole.ForegroundRole)
            if isinstance(fg, QBrush):
                fg_color = fg.color()
            elif isinstance(fg, QColor):
                fg_color = fg
            else:
                fg_color = overview_text_color(bg_color)
            font = index.data(Qt.ItemDataRole.FontRole) or option.font
            painter.setFont(font)
            painter.setPen(fg_color)
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, str(text))
        painter.restore()


def overview_heat_color(value: int, maximum: int) -> QColor:
    """Map a positive count to the discrete overview color scale."""
    if value <= 0 or maximum <= 0:
        return QColor("#f8fafc")
    strength = log1p(value) / log1p(maximum)
    palette_index = min(
        len(OVERVIEW_HEAT_COLORS) - 1,
        round(strength * (len(OVERVIEW_HEAT_COLORS) - 1)),
    )
    return QColor(OVERVIEW_HEAT_COLORS[palette_index])


def overview_count_text(value: int) -> str:
    """Return a compact cell label such as ``87``, ``1.2k`` or ``35k``."""
    if value < 1000:
        return str(value)
    if value < 10000:
        return f"{value / 1000:.1f}k"
    return f"{round(value / 1000)}k"


def overview_text_color(background: QColor) -> QColor:
    """Pick dark or light text that stays readable on ``background``."""
    luminance = (
        0.2126 * background.red()
        + 0.7152 * background.green()
        + 0.0722 * background.blue()
    )
    return QColor("#ffffff" if luminance < 145 else "#111827")


def element_set_summaries(
    inventory: DatasetInventory,
) -> tuple[ElementSetSummary, ...]:
    """Aggregate exact compositions into element-presence sets."""
    grouped_counts: dict[tuple[str, ...], int] = {}
    grouped_indices: dict[tuple[str, ...], set[int]] = {}
    for point in inventory.composition_points:
        element_set = tuple(
            element
            for element, count in zip(inventory.elements, point.reduced_counts)
            if int(count) > 0
        )
        if not element_set:
            continue
        grouped_counts[element_set] = (
            grouped_counts.get(element_set, 0) + int(point.structure_count)
        )
        grouped_indices.setdefault(element_set, set()).update(
            int(index) for index in point.structure_indices
        )
    return tuple(
        sorted(
            (
                ElementSetSummary(
                    elements=elements,
                    structure_count=grouped_counts[elements],
                    structure_indices=tuple(sorted(grouped_indices[elements])),
                )
                for elements in grouped_counts
            ),
            key=lambda item: (-item.structure_count, item.elements),
        )
    )
