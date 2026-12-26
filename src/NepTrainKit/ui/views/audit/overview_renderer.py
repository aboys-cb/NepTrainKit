#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Overview matrix, element-set table, and KPI summary rendering for Training Set Audit."""
from __future__ import annotations

from collections.abc import Mapping
from itertools import combinations
from typing import Any

from PySide6.QtCore import QCoreApplication, Qt, QTimer
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QTableWidgetItem

from NepTrainKit.core.audit.result import DatasetInventory
from NepTrainKit.ui.pages.training_set_audit_overview import (
    overview_count_text,
    overview_text_color,
)
from NepTrainKit.ui.views.audit.stylesheet import (
    OVERVIEW_COUNT_MIN_CELL,
    OVERVIEW_COUNT_TEXT_ROLE,
    OVERVIEW_MAX_CELL,
    resolve_tr,
)


def _tr(text: str) -> str:
    return QCoreApplication.translate("TrainingSetAuditWidget", text)


def pair_key(first: str, second: str) -> tuple[str, str]:
    """Return a canonical sorted element-pair key."""
    return tuple(sorted((first, second)))


def overview_label_counts(owner: Any) -> dict[str, int]:
    """Read labeled structure counts for energy, force, and virial."""
    if owner._result is None:
        return {"energy": 0, "force": 0, "virial": 0}
    metrics = owner._result.overview_metrics
    label_counts = metrics.get("label_counts", {})
    if not isinstance(label_counts, Mapping):
        label_counts = {}
    label_overview = metrics.get("label_ranges", {})
    if not isinstance(label_overview, Mapping):
        label_overview = {}
    return {
        label: int(
            label_counts.get(
                label,
                label_overview.get(f"{label}_labeled_count", 0),
            )
            or 0
        )
        for label in ("energy", "force", "virial")
    }


def update_label_availability(owner: Any) -> None:
    """Update the rail label-availability summary."""
    _tr = resolve_tr(owner)
    if owner._result is None:
        owner.label_availability_value.clear()
        return
    counts = owner._overview_label_counts()
    total = int(
        owner._result.overview_metrics.get(
            "structures", owner._result.inputs.get("structure_count", 0)
        )
        or 0
    )
    owner.label_availability_value.setText(
        "\n".join(
            (
                _tr("Energy {count}/{total}").format(
                    count=counts["energy"], total=total
                ),
                _tr("Force {count}/{total}").format(
                    count=counts["force"], total=total
                ),
                _tr("Virial {count}/{total}").format(
                    count=counts["virial"], total=total
                ),
            )
        )
    )


def resize_overview_matrix(owner: Any) -> None:
    """Fill the matrix viewport while retaining usable cells for large systems."""
    table = owner.cooccurrence_table
    count = table.columnCount()
    if count <= 0 or table.rowCount() != count:
        return

    available_width = max(1, table.viewport().width())
    available_height = max(1, table.viewport().height())
    minimum_cell = 18
    fits_width = available_width >= count * minimum_cell
    fits_height = available_height >= count * minimum_cell
    table.setHorizontalScrollBarPolicy(
        Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        if fits_width
        else Qt.ScrollBarPolicy.ScrollBarAsNeeded
    )
    table.setVerticalScrollBarPolicy(
        Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        if fits_height
        else Qt.ScrollBarPolicy.ScrollBarAsNeeded
    )

    column_base, column_extra = divmod(available_width, count)
    row_base, row_extra = divmod(available_height, count)
    # Few elements would otherwise stretch into huge blocks; keep cells
    # square and bounded so the colour reads as a matrix, not a banner.
    column_base = max(minimum_cell, min(column_base, OVERVIEW_MAX_CELL))
    row_base = max(minimum_cell, min(row_base, OVERVIEW_MAX_CELL))
    if column_base == OVERVIEW_MAX_CELL or row_base == OVERVIEW_MAX_CELL:
        column_base = row_base = min(column_base, row_base)
        column_extra = row_extra = 0
    show_counts = min(column_base, row_base) >= OVERVIEW_COUNT_MIN_CELL
    table.setUpdatesEnabled(False)
    for row in range(count):
        for column in range(count):
            item = table.item(row, column)
            label = (
                item.data(OVERVIEW_COUNT_TEXT_ROLE)
                if item is not None
                else None
            )
            if label:
                item.setText(label if show_counts else "")
    for index in range(count):
        table.setColumnWidth(
            index,
            column_base + (1 if fits_width and index < column_extra else 0),
        )
        table.setRowHeight(
            index,
            row_base + (1 if fits_height and index < row_extra else 0),
        )
    table.setUpdatesEnabled(True)


def update_dataset_facts(
    owner: Any, inventory: DatasetInventory | None
) -> None:
    """Populate atom-count summary facts from the dataset inventory."""
    if inventory is None:
        for label in (
            owner.fact_total_atoms_value,
            owner.fact_atom_range_value,
            owner.fact_atom_center_value,
        ):
            label.setText("—")
        return

    atom_counts = sorted(
        (int(atom_count), int(structure_count))
        for atom_count, structure_count in inventory.atom_counts
        if int(structure_count) > 0
    )
    structure_count = sum(count for _, count in atom_counts)
    total_atoms = sum(atom_count * count for atom_count, count in atom_counts)
    owner.fact_total_atoms_value.setText(f"{total_atoms:,}")
    if not atom_counts or structure_count <= 0:
        owner.fact_atom_range_value.setText("—")
        owner.fact_atom_center_value.setText("—")
    else:
        minimum = atom_counts[0][0]
        maximum = atom_counts[-1][0]
        owner.fact_atom_range_value.setText(
            f"{minimum:,}" if minimum == maximum else f"{minimum:,}–{maximum:,}"
        )
        mean = total_atoms / structure_count
        middle_positions = ((structure_count - 1) // 2, structure_count // 2)
        middle_values: list[int] = []
        cumulative = 0
        for atom_count, count in atom_counts:
            next_cumulative = cumulative + count
            for position in middle_positions[len(middle_values) :]:
                if position < next_cumulative:
                    middle_values.append(atom_count)
            cumulative = next_cumulative
            if len(middle_values) == 2:
                break
        median = sum(middle_values) / len(middle_values)
        owner.fact_atom_center_value.setText(f"{mean:.1f} / {median:.1f}")


def update_summary(owner: Any) -> None:
    """Refresh top-level KPI metrics, dataset facts, and element overview."""
    _tr = resolve_tr(owner)
    total = owner._structure_count()
    inventory = owner._inventory()
    owner.metric_structure_value.setText(f"{total:,}")
    owner.metric_findings_value.setText(
        str(len(inventory.composition_points)) if inventory is not None else "—"
    )
    owner.metric_dimension_value.setText(
        " · ".join(inventory.elements) if inventory is not None else "—"
    )
    owner.metric_dimension_value.setToolTip(
        " · ".join(inventory.elements) if inventory is not None else ""
    )
    counts = owner._overview_label_counts()
    if total > 0:
        coverage = " · ".join(
            f"{label[0].upper()} {counts[label] / total:.0%}"
            for label in ("energy", "force", "virial")
        )
    else:
        coverage = "E 0% · F 0% · V 0%"
    owner.metric_context_value.setText(coverage)
    owner.metric_context_value.setToolTip(coverage)
    metrics = owner._result.overview_metrics
    scope = owner._result.scope
    owner._label_gaps = dict(metrics.get("label_ranges", {}).get("missing_indices", {}))
    for label, button in owner.label_gap_buttons.items():
        if not counts[label] and scope:
            owner._label_gaps[label] = scope.indices
        missing = total - counts[label]
        button.setVisible(missing > 0 and len(owner._label_gaps.get(label, ())) == missing)
        button.setText(_tr("View missing {label} ({count:,})").format(label=label[0].upper(), count=missing))
    owner._update_dataset_facts(inventory)
    owner._update_element_overview(inventory)
    compact = len(owner._overview_element_sets) == 1 and len(owner._overview_elements) <= 2
    owner.matrix_toggle.setVisible(compact)
    owner.matrix_toggle.setChecked(not compact)
    owner.cooccurrence_panel.setVisible(not compact)
    owner.element_sets_panel.setVisible(not compact)
    owner.simple_overview.setVisible(compact)
    if compact:
        owner.single_set_label.setText(_tr("{elements} · {count:,} structures · 1 element set").format(
            elements="–".join(owner._overview_elements), count=total,
        ))
        for i, button in enumerate(owner.review_shortcuts):
            button.setVisible(i < len(owner._topics))
            if i < len(owner._topics):
                topic = owner._topics[i]
                button.setText(f"{owner._topic_category_text(topic.category)}  ·  {topic.title}  ({len(topic.structure_indices)})")
                button.setToolTip(topic.observed)


def update_element_overview(
    owner: Any, inventory: DatasetInventory | None
) -> None:
    """Recompute element counts, co-occurrence pairs, order shares, and matrix."""
    _tr = resolve_tr(owner)
    if inventory is None:
        owner._overview_element_sets = ()
        owner._overview_elements = ()
        owner._overview_structure_count = 0
        owner._overview_element_counts = {}
        owner._overview_pair_counts = {}
        owner._overview_exact_pair_counts = {}
        owner._overview_pure_counts = {}
        owner._overview_basis_elements = ()
        owner._selected_overview_elements = ()
        owner._selected_overview_cell = None
        owner._selected_overview_mode = ""
        owner.cooccurrence_table.setRowCount(0)
        owner.cooccurrence_table.setColumnCount(0)
        owner.element_sets_table.setRowCount(0)
        owner.element_sets_summary_label.setText(
            _tr("No exact element-set inventory is available.")
        )
        owner.pair_coverage_label.setText("—")
        owner._update_overview_selection_status()
        for value in owner.order_summary_values.values():
            value.setText("—")
        return

    owner._overview_element_sets = owner._element_set_summaries(inventory)
    owner._overview_elements = tuple(inventory.elements)
    owner._overview_structure_count = int(inventory.structure_count)
    owner._overview_basis_elements = ()
    owner._selected_overview_elements = ()
    owner._selected_overview_cell = None
    owner._selected_overview_mode = ""
    owner._selected_overview_indices = []
    owner._update_overview_selection_status()
    owner._overview_element_counts = {
        element: sum(
            item.structure_count
            for item in owner._overview_element_sets
            if element in item.elements
        )
        for element in owner._overview_elements
    }
    owner._overview_pure_counts = {
        item.elements[0]: item.structure_count
        for item in owner._overview_element_sets
        if len(item.elements) == 1
    }
    pair_counts: dict[tuple[str, str], int] = {}
    exact_pair_counts: dict[tuple[str, str], int] = {}
    for row, first in enumerate(owner._overview_elements):
        for second in owner._overview_elements[row + 1 :]:
            key = owner._pair_key(first, second)
            pair_counts[key] = sum(
                item.structure_count
                for item in owner._overview_element_sets
                if first in item.elements and second in item.elements
            )
            exact_pair_counts[key] = sum(
                item.structure_count
                for item in owner._overview_element_sets
                if len(item.elements) == 2 and set(item.elements) == set(key)
            )
    owner._overview_pair_counts = pair_counts
    owner._overview_exact_pair_counts = exact_pair_counts

    order_counts = {"1": 0, "2": 0, "3": 0, "4+": 0}
    for item in owner._overview_element_sets:
        key = "4+" if len(item.elements) >= 4 else str(len(item.elements))
        order_counts[key] += item.structure_count
    for key, value in owner.order_summary_values.items():
        count = order_counts[key]
        share = (
            0.0
            if owner._overview_structure_count <= 0
            else count / owner._overview_structure_count
        )
        value.setText(
            _tr("{share:.1%} · {count:,}").format(
                share=share,
                count=count,
            )
        )

    possible_pairs = len(pair_counts)
    covered_pairs = sum(count > 0 for count in pair_counts.values())
    exact_pairs = sum(count > 0 for count in exact_pair_counts.values())
    owner.pair_coverage_label.setText(
        _tr(
            "{covered}/{possible} pairs co-occur · "
            "{exact}/{possible} have exact binary structures"
        ).format(
            covered=covered_pairs,
            exact=exact_pairs,
            possible=possible_pairs,
        )
    )
    owner._populate_overview_matrix()
    owner._populate_overview_element_sets()


def populate_overview_matrix(owner: Any) -> None:
    """Populate the interactive element co-occurrence matrix table."""
    _tr = resolve_tr(owner)
    elements = owner._overview_elements
    table = owner.cooccurrence_table
    table.blockSignals(True)
    table.clear()
    table.clearSelection()
    table.setRowCount(len(elements))
    table.setColumnCount(len(elements))
    table.setHorizontalHeaderLabels(elements)
    table.setVerticalHeaderLabels(elements)
    max_element_count = max(owner._overview_element_counts.values(), default=1)
    max_pair_count = max(owner._overview_pair_counts.values(), default=1)
    selected = set(owner._selected_overview_elements)
    basis = set(owner._overview_basis_elements)
    basis_count = (
        owner._overview_pair_counts.get(
            owner._pair_key(*owner._overview_basis_elements),
            0,
        )
        if len(owner._overview_basis_elements) == 2
        else 0
    )
    related_element_counts: dict[str, int] = {}
    related_pair_counts: dict[tuple[str, str], int] = {}
    if basis:
        for summary in owner._overview_element_sets:
            if not basis.issubset(summary.elements):
                continue
            extras = sorted(set(summary.elements).difference(basis))
            for element in extras:
                related_element_counts[element] = (
                    related_element_counts.get(element, 0)
                    + summary.structure_count
                )
            for first, second in combinations(extras, 2):
                pair = owner._pair_key(first, second)
                related_pair_counts[pair] = (
                    related_pair_counts.get(pair, 0) + summary.structure_count
                )
    max_related_element_count = max(related_element_counts.values(), default=1)
    max_related_pair_count = max(related_pair_counts.values(), default=1)

    for index, element in enumerate(elements):
        horizontal = table.horizontalHeaderItem(index)
        vertical = table.verticalHeaderItem(index)
        if element in selected:
            horizontal.setForeground(QColor("#c2410c"))
            vertical.setForeground(QColor("#c2410c"))
        horizontal.setToolTip(element)
        vertical.setToolTip(element)

    for row, first in enumerate(elements):
        for column, second in enumerate(elements):
            diagonal = row == column
            upper = column > row
            pair = owner._pair_key(first, second)
            visible = True
            if diagonal:
                if basis:
                    if first in basis:
                        value = 0
                        maximum = 1
                        cell_elements = ()
                        tooltip = _tr(
                            "{element} is part of the selected basis {basis}."
                        ).format(
                            element=first,
                            basis=" + ".join(owner._overview_basis_elements),
                        )
                    else:
                        value = related_element_counts.get(first, 0)
                        maximum = max_related_element_count
                        cell_elements = tuple(sorted((*basis, first)))
                        tooltip = _tr(
                            "{basis} + {element}: {count:,} structures "
                            "({share:.1%} of the selected pair)."
                        ).format(
                            basis=" + ".join(owner._overview_basis_elements),
                            element=first,
                            count=value,
                            share=(
                                0.0
                                if basis_count <= 0
                                else value / basis_count
                            ),
                        )
                else:
                    value = owner._overview_element_counts.get(first, 0)
                    maximum = max_element_count
                    pure = owner._overview_pure_counts.get(first, 0)
                    tooltip = _tr(
                        "{element}: {count:,} related structures ({share:.1%}); "
                        "pure-element structures: {pure:,}."
                    ).format(
                        element=first,
                        count=value,
                        share=(
                            0.0
                            if owner._overview_structure_count <= 0
                            else value / owner._overview_structure_count
                        ),
                        pure=pure,
                    )
                    cell_elements = (first,)
            elif upper:
                value = owner._overview_pair_counts.get(pair, 0)
                maximum = max_pair_count
                tooltip = _tr(
                    "{first} + {second}: {count:,} co-occurring structures "
                    "across binary and higher-order sets."
                ).format(first=first, second=second, count=value)
                cell_elements = pair
                if basis and set(pair) != basis:
                    visible = False
                elif (
                    not basis
                    and owner._selected_overview_mode == "element"
                    and not selected.intersection(pair)
                ):
                    visible = False
            else:
                if basis and not basis.intersection(pair):
                    value = related_pair_counts.get(pair, 0)
                    maximum = max_related_pair_count
                    cell_elements = tuple(sorted((*basis, *pair)))
                    tooltip = _tr(
                        "{basis} + {first} + {second}: {count:,} structures "
                        "({share:.1%} of the selected pair)."
                    ).format(
                        basis=" + ".join(owner._overview_basis_elements),
                        first=first,
                        second=second,
                        count=value,
                        share=(
                            0.0 if basis_count <= 0 else value / basis_count
                        ),
                    )
                else:
                    value = 0
                    maximum = 1
                    cell_elements = ()
                    tooltip = (
                        _tr(
                            "Select an upper-triangle element pair to show "
                            "its related third and fourth elements."
                        )
                        if not basis
                        else _tr("This cell repeats a selected basis element.")
                    )

            if value <= 0 or not visible:
                cell_elements = ()
            item = QTableWidgetItem()
            item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            item.setData(Qt.ItemDataRole.UserRole, cell_elements)
            item.setToolTip(tooltip)
            background = (
                owner._overview_heat_color(value, maximum)
                if cell_elements
                else QColor(Qt.GlobalColor.transparent)
            )
            item.setBackground(background)
            if cell_elements and value > 0:
                # Shown by _resize_overview_matrix once cells are large
                # enough to hold the number.
                item.setData(
                    OVERVIEW_COUNT_TEXT_ROLE, overview_count_text(value)
                )
                item.setForeground(overview_text_color(background))
            item.setFlags(
                Qt.ItemFlag.ItemIsEnabled
                | (
                    Qt.ItemFlag.ItemIsSelectable
                    if cell_elements and value > 0
                    else Qt.ItemFlag.NoItemFlags
                )
            )
            if (
                diagonal
                and not basis
                and owner._overview_pure_counts.get(first, 0) <= 0
            ):
                item.setData(OVERVIEW_COUNT_TEXT_ROLE, None)
                item.setText("—")
                item.setForeground(overview_text_color(background))
            table.setItem(row, column, item)

    for index in range(len(elements)):
        table.setColumnWidth(index, 26)
        table.setRowHeight(index, 26)
    if owner._selected_overview_cell is not None:
        selected_row, selected_column = owner._selected_overview_cell
        if (
            0 <= selected_row < len(elements)
            and 0 <= selected_column < len(elements)
        ):
            table.setCurrentCell(selected_row, selected_column)
            selected_item = table.item(selected_row, selected_column)
            if selected_item is not None:
                selected_item.setText("✓")
                selected_item.setData(OVERVIEW_COUNT_TEXT_ROLE, None)
                selected_item.setForeground(
                    overview_text_color(selected_item.background().color())
                )
                font = selected_item.font()
                font.setBold(True)
                selected_item.setFont(font)
                selected_item.setSelected(True)
    table.blockSignals(False)
    QTimer.singleShot(0, owner._resize_overview_matrix)


def on_overview_matrix_cell_clicked(
    owner: Any, row: int, column: int
) -> None:
    """Handle clicks in the element co-occurrence matrix."""
    item = owner.cooccurrence_table.item(row, column)
    value = item.data(Qt.ItemDataRole.UserRole) if item is not None else ()
    elements = tuple(value) if isinstance(value, tuple) else ()
    if not elements:
        return
    if owner._selected_overview_cell == (row, column):
        owner._clear_overview_element_filter()
        return
    owner._selected_overview_elements = elements
    owner._selected_overview_cell = (row, column)
    if column > row:
        owner._overview_basis_elements = elements
        owner._selected_overview_mode = "cooccurrence"
    elif owner._overview_basis_elements:
        owner._selected_overview_mode = "conditional"
    else:
        owner._selected_overview_mode = "element"
    owner._selected_overview_indices = []
    owner.view_element_set_button.setEnabled(False)
    owner.clear_element_filter_button.show()
    owner._update_overview_selection_status()
    owner._populate_overview_matrix()
    owner._populate_overview_element_sets()


def clear_overview_element_filter(owner: Any) -> None:
    """Reset the active overview matrix filter."""
    owner._overview_basis_elements = ()
    owner._selected_overview_elements = ()
    owner._selected_overview_cell = None
    owner._selected_overview_mode = ""
    owner._selected_overview_indices = []
    owner.clear_element_filter_button.hide()
    owner.view_element_set_button.setEnabled(False)
    owner._update_overview_selection_status()
    owner._populate_overview_matrix()
    owner._populate_overview_element_sets()


def update_overview_selection_status(owner: Any) -> None:
    """Update the selection badge above the co-occurrence matrix."""
    _tr = resolve_tr(owner)
    elements = " + ".join(owner._selected_overview_elements)
    if owner._selected_overview_mode == "conditional":
        text = _tr("Selected: {elements} · based on {basis}").format(
            elements=elements,
            basis=" + ".join(owner._overview_basis_elements),
        )
    elif owner._selected_overview_mode == "cooccurrence":
        text = _tr("Basis: {elements} · related-element view").format(
            elements=elements
        )
    elif owner._selected_overview_mode == "element":
        text = _tr("Selected element: {elements} · element presence").format(
            elements=elements,
        )
    else:
        text = _tr("Filter: none · Click a cell")
    owner.matrix_selection_label.setText(text)
    owner.matrix_selection_label.setProperty(
        "active", bool(elements and owner._selected_overview_mode)
    )
    owner.matrix_selection_label.style().unpolish(owner.matrix_selection_label)
    owner.matrix_selection_label.style().polish(owner.matrix_selection_label)


def populate_overview_element_sets(owner: Any) -> None:
    """Populate the filtered exact element-sets table."""
    _tr = resolve_tr(owner)
    selected = set(owner._selected_overview_elements)
    items = [
        item
        for item in owner._overview_element_sets
        if selected.issubset(item.elements)
    ]
    total = sum(item.structure_count for item in items)
    if not selected:
        owner.element_sets_summary_label.setText(
            _tr("{count} exact element sets, sorted by structure count.").format(
                count=len(items)
            )
        )
    elif owner._selected_overview_mode == "element":
        element = owner._selected_overview_elements[0]
        owner.element_sets_summary_label.setText(
            _tr(
                "{count} sets · {structures:,} related structures · "
                "{pure:,} pure-element structures"
            ).format(
                count=len(items),
                structures=total,
                pure=owner._overview_pure_counts.get(element, 0),
            )
        )
    elif owner._selected_overview_mode == "conditional":
        owner.element_sets_summary_label.setText(
            _tr(
                "{count} sets · {structures:,} structures · based on {basis}"
            ).format(
                count=len(items),
                structures=total,
                basis=" + ".join(owner._overview_basis_elements),
            )
        )
    else:
        pair = owner._pair_key(*owner._selected_overview_elements)
        owner.element_sets_summary_label.setText(
            _tr(
                "{count} sets · {structures:,} co-occurring structures · "
                "{binary:,} exact binary structures"
            ).format(
                count=len(items),
                structures=total,
                binary=owner._overview_exact_pair_counts.get(pair, 0),
            )
        )

    table = owner.element_sets_table
    table.blockSignals(True)
    table.setUpdatesEnabled(False)
    table.setRowCount(len(items))
    count_texts: list[str] = []
    share_texts: list[str] = []
    for row, item in enumerate(items):
        formula = "–".join(item.elements)
        formula_item = QTableWidgetItem(formula)
        formula_item.setData(Qt.ItemDataRole.UserRole, item.structure_indices)
        formula_item.setToolTip(formula)
        count_text = f"{item.structure_count:,}"
        count_texts.append(count_text)
        count_item = QTableWidgetItem(count_text)
        share = (
            0.0
            if owner._overview_structure_count <= 0
            else item.structure_count / owner._overview_structure_count
        )
        share_text = f"{share:.2%}"
        share_texts.append(share_text)
        share_item = QTableWidgetItem(share_text)
        count_item.setTextAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        share_item.setTextAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        table.setItem(row, 0, formula_item)
        table.setItem(row, 1, count_item)
        table.setItem(row, 2, share_item)
    metrics = table.fontMetrics()
    count_header = table.horizontalHeaderItem(1).text()
    share_header = table.horizontalHeaderItem(2).text()
    table.setColumnWidth(
        1,
        max(
            [
                metrics.horizontalAdvance(count_header),
                *(metrics.horizontalAdvance(text) for text in count_texts),
            ]
        )
        + 24,
    )
    table.setColumnWidth(
        2,
        max(
            [
                metrics.horizontalAdvance(share_header),
                *(metrics.horizontalAdvance(text) for text in share_texts),
            ]
        )
        + 40,
    )
    table.clearSelection()
    table.setUpdatesEnabled(True)
    table.blockSignals(False)
    owner._selected_overview_indices = []
    owner.view_element_set_button.setEnabled(False)


def on_overview_element_set_selected(owner: Any) -> None:
    """Enable the direct structure handoff button for the selected element set."""
    _tr = resolve_tr(owner)
    row = owner.element_sets_table.currentRow()
    item = owner.element_sets_table.item(row, 0) if row >= 0 else None
    indices = item.data(Qt.ItemDataRole.UserRole) if item is not None else ()
    owner._selected_overview_indices = (
        [int(index) for index in indices]
        if isinstance(indices, (tuple, list))
        else []
    )
    count = len(owner._selected_overview_indices)
    owner.view_element_set_button.setEnabled(count > 0)
    owner.view_element_set_button.setToolTip(
        "" if count else _tr("Select an element set or a matrix cell first")
    )
    owner._set_fitted_button_text(
        owner.view_element_set_button,
        _tr("View {count:,} structures").format(count=count)
        if count
        else _tr("View selected structures"),
    )
