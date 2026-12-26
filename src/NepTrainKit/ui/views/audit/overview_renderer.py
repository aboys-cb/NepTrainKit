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
    """Keep small matrices compact and well-proportioned while scaling cleanly for large systems."""
    table = owner.cooccurrence_table
    count = table.columnCount()
    if count <= 0 or table.rowCount() != count:
        return

    available_width = max(1, table.viewport().width())
    available_height = max(1, table.viewport().height())
    minimum_cell = 20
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

    if count <= 6:
        stack_w = (
            owner.overview_left_stack.width() - 40
            if hasattr(owner, "overview_left_stack")
            else 0
        )
        panel_w = max(
            table.viewport().width(),
            (owner.cooccurrence_panel.width() - 40)
            if hasattr(owner, "cooccurrence_panel")
            else 0,
            stack_w,
            280,
        )
        header_h = max(24, table.horizontalHeader().sizeHint().height())
        header_w = max(28, table.verticalHeader().sizeHint().width())
        cell_size = max(
            48,
            min(OVERVIEW_MAX_CELL, max(0, panel_w - header_w - 8) // max(1, count)),
        )
        column_base = row_base = cell_size
        column_extra = row_extra = 0
        exact_w = header_w + count * cell_size + 8
        exact_h = header_h + count * cell_size + 8
        table.setMinimumHeight(exact_h)
        table.setMaximumHeight(exact_h)
        table.setMinimumWidth(exact_w)
        table.setMaximumWidth(exact_w)
    else:
        table.setMinimumWidth(0)
        table.setMaximumHeight(16777215)
        table.setMaximumWidth(16777215)
        table.setMinimumHeight(220)
        column_base, column_extra = divmod(available_width, count)
        row_base, row_extra = divmod(available_height, count)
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
    """Populate compact atom-count summary facts from the dataset inventory."""
    _tr = resolve_tr(owner)
    if inventory is None:
        for label in (
            owner.fact_total_atoms_value,
            owner.fact_atom_range_value,
            owner.fact_atom_center_value,
        ):
            label.setText("—")
        if hasattr(owner, "metric_structure_sub"):
            owner.metric_structure_sub.setText("")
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
        if hasattr(owner, "metric_structure_sub"):
            owner.metric_structure_sub.setText("")
    else:
        minimum = atom_counts[0][0]
        maximum = atom_counts[-1][0]
        range_text = f"{minimum:,}" if minimum == maximum else f"{minimum:,}–{maximum:,}"
        owner.fact_atom_range_value.setText(range_text)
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
        if hasattr(owner, "metric_structure_sub"):
            owner.metric_structure_sub.setText(
                _tr("{atoms:,} atoms · {range}/frame").format(
                    atoms=total_atoms, range=range_text
                )
            )


def _label_range_hint(owner: Any) -> str:
    """Extract a compact E/F value-range string from already-computed label histograms."""
    parts: list[str] = []
    e_plot = owner._plot_by_id("label_ranges:energy_per_atom") if hasattr(owner, "_plot_by_id") else None
    if isinstance(e_plot, Mapping):
        series = e_plot.get("series")
        if isinstance(series, (tuple, list)) and series and isinstance(series[0], Mapping):
            edges = series[0].get("bin_edges")
            if isinstance(edges, (tuple, list)) and len(edges) >= 2:
                parts.append(f"E {float(edges[0]):.3g} ~ {float(edges[-1]):.3g}")
    f_plot = owner._plot_by_id("label_ranges:max_force") if hasattr(owner, "_plot_by_id") else None
    if isinstance(f_plot, Mapping):
        series = f_plot.get("series")
        if isinstance(series, (tuple, list)) and series and isinstance(series[0], Mapping):
            edges = series[0].get("bin_edges")
            if isinstance(edges, (tuple, list)) and len(edges) >= 2:
                parts.append(f"|F| ≤ {float(edges[-1]):.3g}")
    return " · ".join(parts)


def update_summary(owner: Any) -> None:
    """Refresh top-level KPI metrics, dataset facts, and adaptive View 0 overview cards."""
    _tr = resolve_tr(owner)
    total = owner._structure_count()
    inventory = owner._inventory()
    owner.metric_structure_value.setText(f"{total:,}")

    counts = owner._overview_label_counts()
    telemetry = getattr(owner._result, "physics_telemetry", None)
    spin_count = (
        sum(1 for v in telemetry.mean_moment if v is not None)
        if telemetry is not None
        else 0
    )
    mforce_count = (
        sum(1 for v in telemetry.max_mforce if v is not None)
        if telemetry is not None
        else 0
    )
    if total > 0:
        efv_line = " · ".join(
            f"{label[0].upper()} {counts[label] / total:.0%}"
            for label in ("energy", "force", "virial")
        )
        spin_parts: list[str] = []
        if spin_count > 0:
            spin_parts.append(f"S {spin_count / total:.0%}")
        if mforce_count > 0:
            spin_parts.append(f"MF {mforce_count / total:.0%}")
        coverage = f"{efv_line}\n{' · '.join(spin_parts)}" if spin_parts else efv_line
        coverage_tip = " · ".join([efv_line, *spin_parts]) if spin_parts else efv_line
    else:
        coverage = "E 0% · F 0% · V 0%"
        coverage_tip = coverage
    owner.metric_context_value.setText(coverage)
    owner.metric_context_value.setToolTip(coverage_tip)
    if hasattr(owner, "metric_context_sub"):
        missing_parts = [
            f"{label[0].upper()} {total - counts[label]:,}"
            for label in ("energy", "force", "virial")
            if total > 0 and counts[label] < total
        ]
        range_hint = _label_range_hint(owner)
        if missing_parts:
            sub = _tr("Missing: {items}").format(items=" · ".join(missing_parts))
            if range_hint:
                sub = f"{sub} · {range_hint}"
            owner.metric_context_sub.setText(sub)
        elif range_hint:
            owner.metric_context_sub.setText(range_hint)
        else:
            owner.metric_context_sub.setText(_tr("All E/F/V complete") if total > 0 else "")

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

    # Slot 3: System & composition summary (smartly tailored to pure vs multi-element datasets)
    if inventory is None:
        owner.metric_dimension_value.setText("—")
        owner.metric_dimension_value.setToolTip("")
        if hasattr(owner, "metric_dimension_sub"):
            owner.metric_dimension_sub.setText("")
    else:
        el_count = len(inventory.elements)
        pt_count = len(inventory.composition_points)
        cfg_count = len(inventory.config_types)
        size_count = len(inventory.atom_counts)
        if el_count == 1:
            el_name = inventory.elements[0]
            owner.metric_dimension_value.setText(_tr("Pure {element}").format(element=el_name))
            owner.metric_dimension_value.setToolTip(el_name)
            if hasattr(owner, "metric_dimension_sub"):
                if cfg_count > 0:
                    owner.metric_dimension_sub.setText(
                        _tr("{configs} Config_types · {sizes} cell sizes").format(
                            configs=cfg_count, sizes=size_count
                        )
                    )
                else:
                    owner.metric_dimension_sub.setText(
                        _tr("No Config_type · {sizes} cell sizes").format(sizes=size_count)
                    )
        else:
            shown_els = " · ".join(inventory.elements[:6])
            if el_count > 6:
                shown_els += f" · +{el_count - 6}"
            owner.metric_dimension_value.setText(shown_els)
            owner.metric_dimension_value.setToolTip(" · ".join(inventory.elements))
            if hasattr(owner, "metric_dimension_sub"):
                if pt_count <= 1:
                    owner.metric_dimension_sub.setText(
                        _tr("1 stoichiometry · {configs} Config_types").format(
                            configs=cfg_count
                        )
                    )
                else:
                    owner.metric_dimension_sub.setText(
                        _tr("{elements} elements · {ratios} ratios").format(
                            elements=el_count, ratios=pt_count
                        )
                    )

    # Plan B complementary View 0 layout (zero overlap with Show NEP's GPU Phase Space):
    # - Multi-composition: Row 2 Left = Element co-occurrence + Exact element sets;
    #   Row 2 Right = Ternary Gibbs map (for 3 elements) / 1D exact composition & target guides;
    #   Row 3 Full-width = Grouped Physics Profile table (with 1-click jump to Show NEP Phase Space).
    # - Single-element / single-stoichiometry: Row 2 = 1D Distribution & phase snapshot (histograms + phases);
    #   Row 3 Full-width = Grouped Physics Profile table (Config_type / Formula / Cell sizes + V/E/|F| ranges).
    has_telemetry = (
        hasattr(owner, "_has_phase_space_data") and owner._has_phase_space_data()
    )
    has_multi_comp = inventory is not None and len(inventory.composition_points) >= 2
    has_cooccurrence = (
        inventory is not None
        and len(owner._overview_element_sets) >= 2
        and len(inventory.elements) >= 2
    )
    if hasattr(owner, "phase_space_cooccurrence_toggle"):
        owner.phase_space_cooccurrence_toggle.setVisible(False)
    if hasattr(owner, "switch_to_config_view_button"):
        owner.switch_to_config_view_button.setVisible(False)
    if hasattr(owner, "overview_left_stack"):
        if has_cooccurrence:
            owner.overview_left_stack.setVisible(True)
            owner.overview_left_stack.setCurrentWidget(owner.cooccurrence_panel)
        else:
            owner.overview_left_stack.setVisible(False)
    if hasattr(owner, "composition_ternary_toggle"):
        is_ternary = (
            has_multi_comp
            and inventory is not None
            and len(inventory.elements) == 3
        )
        owner.composition_ternary_toggle.setVisible(is_ternary)
        owner.composition_ternary_toggle.setToolTip(
            _tr("Sample composition coverage simplex (not an equilibrium phase diagram).")
        )
        owner.composition_ternary_toggle.blockSignals(True)
        owner.composition_ternary_toggle.setChecked(bool(is_ternary))
        owner.composition_ternary_toggle.blockSignals(False)
    if hasattr(owner, "overview_right_stack"):
        owner.overview_right_stack.setCurrentWidget(
            owner.composition_card if has_multi_comp else owner.snapshot_card
        )
    if hasattr(owner, "_populate_overview_snapshots"):
        owner._populate_overview_snapshots()
    if hasattr(owner, "_populate_config_overview_table"):
        if has_multi_comp and (
            inventory is None or not inventory.config_types
        ):
            owner._set_config_overview_mode("formula")
        elif (
            inventory is not None
            and not inventory.config_types
            and not has_multi_comp
        ):
            owner._set_config_overview_mode("atom_count")
        else:
            owner._set_config_overview_mode("formula" if has_multi_comp else "config_type")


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
            "{exact}/{possible} binary"
        ).format(
            covered=covered_pairs,
            exact=exact_pairs,
            possible=possible_pairs,
        )
    )
    if hasattr(owner, "element_pure_summary_label"):
        pure_parts = []
        for el in owner._overview_elements[:8]:
            tot = owner._overview_element_counts.get(el, 0)
            pure = owner._overview_pure_counts.get(el, 0)
            pure_parts.append(
                _tr("{el}: {total:,} (pure {pure:,})").format(
                    el=el, total=tot, pure=pure
                )
            )
        if len(owner._overview_elements) > 8:
            pure_parts.append(f"+{len(owner._overview_elements) - 8}")
        owner.element_pure_summary_label.setText(" · ".join(pure_parts))
    owner._populate_overview_matrix()
    owner._populate_overview_element_sets()


def populate_overview_matrix(owner: Any) -> None:
    """Populate the interactive element co-occurrence matrix with consistent global encoding."""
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
    global_max = max(
        max(owner._overview_element_counts.values(), default=0),
        max(owner._overview_pair_counts.values(), default=0),
        1,
    )
    selected = set(owner._selected_overview_elements)

    for index, element in enumerate(elements):
        horizontal = table.horizontalHeaderItem(index)
        vertical = table.verticalHeaderItem(index)
        if element in selected:
            horizontal.setForeground(QColor("#C2410C"))
            vertical.setForeground(QColor("#C2410C"))
        horizontal.setToolTip(element)
        vertical.setToolTip(element)

    for row, first in enumerate(elements):
        for column, second in enumerate(elements):
            diagonal = row == column
            upper = column > row
            pair = owner._pair_key(first, second)
            if diagonal:
                value = owner._overview_element_counts.get(first, 0)
                pure = owner._overview_pure_counts.get(first, 0)
                tooltip = _tr(
                    "{element}: {count:,} structures containing {element} ({share:.1%}); "
                    "pure {element}: {pure:,}."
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
                cell_elements = (first,) if value > 0 else ()
            elif upper:
                value = owner._overview_pair_counts.get(pair, 0)
                exact_bin = owner._overview_exact_pair_counts.get(pair, 0)
                tooltip = _tr(
                    "{first} + {second}: {count:,} co-occurring structures "
                    "(exact binary: {binary:,})."
                ).format(first=first, second=second, count=value, binary=exact_bin)
                cell_elements = pair if value > 0 else ()
            else:
                value = 0
                cell_elements = ()
                tooltip = ""

            item = QTableWidgetItem()
            item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            item.setData(Qt.ItemDataRole.UserRole, cell_elements)
            item.setToolTip(tooltip)
            background = (
                owner._overview_heat_color(value, global_max)
                if cell_elements
                else (QColor("#F8FAFC") if (diagonal or upper) else QColor(Qt.GlobalColor.transparent))
            )
            item.setBackground(background)
            if cell_elements and value > 0:
                label_txt = overview_count_text(value)
                item.setData(OVERVIEW_COUNT_TEXT_ROLE, label_txt)
                item.setText(label_txt)
                item.setForeground(overview_text_color(background))
            elif upper:
                item.setText("0")
                item.setForeground(QColor("#CBD5E1"))
            item.setFlags(
                Qt.ItemFlag.ItemIsEnabled
                | (
                    Qt.ItemFlag.ItemIsSelectable
                    if cell_elements and value > 0
                    else Qt.ItemFlag.NoItemFlags
                )
            )
            table.setItem(row, column, item)

    for index in range(len(elements)):
        table.setColumnWidth(index, 40)
        table.setRowHeight(index, 38)
    if owner._selected_overview_cell is not None:
        selected_row, selected_column = owner._selected_overview_cell
        if (
            0 <= selected_row < len(elements)
            and 0 <= selected_column < len(elements)
        ):
            table.setCurrentCell(selected_row, selected_column)
            selected_item = table.item(selected_row, selected_column)
            if selected_item is not None:
                font = selected_item.font()
                font.setBold(True)
                selected_item.setFont(font)
                selected_item.setSelected(True)
    table.blockSignals(False)
    QTimer.singleShot(0, owner._resize_overview_matrix)


def on_overview_matrix_cell_clicked(
    owner: Any, row: int, column: int
) -> None:
    """Handle clicks in the element co-occurrence matrix and enable direct structure viewing."""
    _tr = resolve_tr(owner)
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
    owner._overview_basis_elements = ()
    owner._selected_overview_mode = "cooccurrence" if column > row else "element"
    owner.clear_element_filter_button.show()
    owner._update_overview_selection_status()
    owner._populate_overview_matrix()
    owner._populate_overview_element_sets()
    # Immediately bind matching structure indices so users can click View right away!
    selected_set = set(elements)
    matched_indices = sorted(
        {
            int(idx)
            for summary in owner._overview_element_sets
            if selected_set.issubset(summary.elements)
            for idx in summary.structure_indices
        }
    )
    owner._selected_overview_indices = matched_indices
    count = len(matched_indices)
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


def clear_overview_element_filter(owner: Any) -> None:
    """Reset the active overview matrix filter."""
    _tr = resolve_tr(owner)
    owner._overview_basis_elements = ()
    owner._selected_overview_elements = ()
    owner._selected_overview_cell = None
    owner._selected_overview_mode = ""
    owner._selected_overview_indices = []
    owner.clear_element_filter_button.hide()
    owner.view_element_set_button.setEnabled(False)
    owner._set_fitted_button_text(
        owner.view_element_set_button, _tr("View selected structures")
    )
    owner._update_overview_selection_status()
    owner._populate_overview_matrix()
    owner._populate_overview_element_sets()


def update_overview_selection_status(owner: Any) -> None:
    """Update the selection badge above the co-occurrence matrix."""
    _tr = resolve_tr(owner)
    elements = " + ".join(owner._selected_overview_elements)
    if owner._selected_overview_mode == "cooccurrence":
        text = _tr("Selected pair: {elements} (all containing sets)").format(
            elements=elements
        )
    elif owner._selected_overview_mode == "element":
        text = _tr("Selected element: {elements}").format(
            elements=elements,
        )
    else:
        text = _tr("Click any cell to filter and view matching structures")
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
            74,
            max(
                [
                    metrics.horizontalAdvance(count_header),
                    *(metrics.horizontalAdvance(text) for text in count_texts),
                ]
            )
            + 40,
        ),
    )
    table.setColumnWidth(
        2,
        max(
            82,
            max(
                [
                    metrics.horizontalAdvance(share_header),
                    *(metrics.horizontalAdvance(text) for text in share_texts),
                ]
            )
            + 44,
        ),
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
