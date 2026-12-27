#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Overview matrix, element-set table, and KPI summary rendering for Training Set Audit."""
from __future__ import annotations

from collections.abc import Mapping
from itertools import combinations
from typing import Any

import numpy as np
from PySide6.QtCore import QCoreApplication, Qt, QTimer
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QTableWidgetItem

from NepTrainKit.core.audit.magnetic_inventory import magnetic_partition_label
from NepTrainKit.core.audit.phase_inventory import phase_partition_label
from NepTrainKit.core.audit.result import AuditStatus, DatasetInventory
from NepTrainKit.ui.pages.training_set_audit_overview import (
    overview_count_text,
    overview_text_color,
)
from NepTrainKit.ui.views.audit.evidence_renderer import (
    _aggregate_group_mae_rmse,
    per_sid_model_errors,
)
from NepTrainKit.ui.views.audit.stylesheet import (
    OVERVIEW_COUNT_MIN_CELL,
    OVERVIEW_COUNT_TEXT_ROLE,
    OVERVIEW_MAX_CELL,
    PAIR_TILE_BG_ROLE,
    PAIR_TILE_BORDER_ROLE,
    PAIR_TILE_FG_ROLE,
    PILL_BG_ROLE,
    PILL_FG_ROLE,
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
        panel_w = max(
            table.viewport().width(),
            (owner.cooccurrence_panel.width() - 40)
            if hasattr(owner, "cooccurrence_panel")
            else 0,
            260,
        )
        header_h = max(22, table.horizontalHeader().sizeHint().height())
        header_w = max(26, table.verticalHeader().sizeHint().width())
        cell_size = max(
            36,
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
        dq = owner._result.overview_metrics.get("data_quality", {})
        missing_mf_spin = (
            int(dq.get("missing_mforce_on_spin_count", 0) or 0)
            if isinstance(dq, Mapping)
            else 0
        )
        if missing_mf_spin > 0:
            missing_parts.append(f"MF {missing_mf_spin:,}")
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

    # Plan A Adaptive Coverage Stage & Grouped Physics Profile
    has_multi_comp = inventory is not None and len(inventory.composition_points) >= 2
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

    populate_pair_rmin_stage(owner)
    sync_coverage_pills(owner)

    # Sync Phase / Formula×Phase / Magnetic grouping buttons in Band 3 profile card
    if hasattr(owner, "config_mode_buttons"):
        phase_ready = owner._result is not None and owner._result.phase_inventory is not None
        mag_ready = (
            owner._result is not None
            and owner._result.magnetic_inventory is not None
            and owner._result.magnetic_inventory.analyzed_structure_count > 0
        )
        if "phase" in owner.config_mode_buttons:
            owner.config_mode_buttons["phase"].setVisible(phase_ready)
        if "formula_phase" in owner.config_mode_buttons:
            owner.config_mode_buttons["formula_phase"].setVisible(phase_ready and has_multi_comp)
        if "magnetic" in owner.config_mode_buttons:
            owner.config_mode_buttons["magnetic"].setVisible(mag_ready)

    if hasattr(owner, "_populate_config_overview_table"):
        current_mode = getattr(owner, "_config_overview_mode", "config_type")
        if current_mode not in {"config_type", "formula", "atom_count", "phase", "formula_phase", "magnetic"}:
            current_mode = "config_type"
        if current_mode in {"phase", "formula_phase"} and (owner._result is None or owner._result.phase_inventory is None):
            current_mode = "config_type"
        if current_mode == "formula_phase" and not has_multi_comp:
            current_mode = "phase"
        if current_mode == "magnetic" and (
            owner._result is None
            or owner._result.magnetic_inventory is None
            or owner._result.magnetic_inventory.analyzed_structure_count <= 0
        ):
            current_mode = "config_type"
        if not getattr(owner, "_config_mode_user_selected", False):
            if has_multi_comp and (inventory is None or not inventory.config_types):
                current_mode = "formula"
            elif inventory is not None and not inventory.config_types and not has_multi_comp:
                current_mode = "atom_count"
            else:
                current_mode = "formula" if has_multi_comp else "config_type"
        owner._set_config_overview_mode(current_mode, user_triggered=False)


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
    el_total = len(owner._overview_elements)
    order_cards = getattr(owner, "order_summary_cards", {})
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
        card = order_cards.get(key)
        if card is not None:
            min_el = 4 if key == "4+" else int(key)
            card.setVisible(count > 0 or el_total >= min_el)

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


def _pair_rmin_tile_colors(ratio: float | None) -> tuple[QColor, QColor, QColor]:
    """Return ``(bg, fg, border)`` colors for a pair r_min collision ratio."""
    if ratio is None or not np.isfinite(ratio):
        return QColor("#F8FAFC"), QColor("#94A3B8"), QColor("#E2E8F0")
    if ratio < 0.65:
        return QColor("#FEE2E2"), QColor("#991B1B"), QColor("#FCA5A5")
    if ratio < 0.85:
        return QColor("#FEF3C7"), QColor("#92400E"), QColor("#FCD34D")
    return QColor("#E0F2FE"), QColor("#075985"), QColor("#7DD3FC")


def resize_pair_rmin_table(owner: Any) -> None:
    """Keep the Pair r_min matrix compact and crisp across small and large element sets."""
    table = getattr(owner, "pair_rmin_table", None)
    if table is None:
        return
    count = table.columnCount()
    if count <= 0 or table.rowCount() != count:
        return
    panel_w = max(
        (owner.pair_rmin_matrix_panel.width() - 36)
        if hasattr(owner, "pair_rmin_matrix_panel")
        else 0,
        320,
    )
    header_h = max(26, table.horizontalHeader().sizeHint().height())
    header_w = max(30, table.verticalHeader().sizeHint().width())
    if count <= 5:
        cell_w = max(56, min(74, max(0, panel_w - header_w - 8) // max(1, count)))
        cell_h = max(38, min(46, int(cell_w * 0.64)))
        exact_w = header_w + count * cell_w + 8
        exact_h = header_h + count * cell_h + 8
        table.setMinimumWidth(exact_w)
        table.setMaximumWidth(exact_w)
        table.setMinimumHeight(exact_h)
        table.setMaximumHeight(exact_h)
        table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    else:
        cell_w = max(56, min(70, max(0, panel_w - header_w - 8) // max(1, count)))
        cell_h = 40
        table.setMinimumWidth(0)
        table.setMaximumWidth(16777215)
        table.setMinimumHeight(210)
        table.setMaximumHeight(290)
        table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
    for i in range(count):
        table.setColumnWidth(i, cell_w)
        table.setRowHeight(i, cell_h)


def populate_pair_rmin_stage(owner: Any) -> None:
    """Populate the model-free Pair r_min matrix, single-element stat strip, and distance histogram."""
    _tr = resolve_tr(owner)
    table = getattr(owner, "pair_rmin_table", None)
    chart = getattr(owner, "pair_rmin_chart", None)
    if table is None or chart is None:
        return

    owner._selected_pair_rmin_frame = None
    owner._selected_pair_rmin_chart_indices = []
    owner.pair_rmin_inspect_button.setEnabled(False)
    owner.pair_rmin_chart_show_button.setEnabled(False)
    owner.pair_rmin_chart_selection_label.clear()
    owner._set_fitted_button_text(
        owner.pair_rmin_chart_show_button, _tr("Show selected structures")
    )

    dq = (
        owner._result.overview_metrics.get("data_quality", {})
        if owner._result is not None
        else {}
    )
    pair_summary = dq.get("pair_r_min", {}) if isinstance(dq, Mapping) else {}
    elements = tuple(pair_summary.get("elements", ())) if isinstance(pair_summary, Mapping) else ()
    pairs_map = pair_summary.get("pairs", {}) if isinstance(pair_summary, Mapping) else {}
    if not elements and owner._result is not None and owner._result.inventory is not None:
        elements = tuple(owner._result.inventory.elements)

    owner._pair_rmin_records = {}
    table.blockSignals(True)
    table.clear()
    table.clearSelection()
    table.setRowCount(len(elements))
    table.setColumnCount(len(elements))
    table.setHorizontalHeaderLabels(elements)
    table.setVerticalHeaderLabels(elements)

    closest_global: tuple[float, str, dict[str, Any]] | None = None
    collision_count = 0
    repulsion_count = 0
    populated_pairs = 0
    for r, ea in enumerate(elements):
        for c, eb in enumerate(elements):
            item = QTableWidgetItem()
            item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            if c < r:
                item.setFlags(Qt.ItemFlag.NoItemFlags)
                item.setData(PAIR_TILE_BG_ROLE, QColor(0, 0, 0, 0))
                table.setItem(r, c, item)
                continue
            pkey_a = f"{ea}-{eb}"
            pkey_b = f"{eb}-{ea}"
            rec = pairs_map.get(pkey_a) or pairs_map.get(pkey_b)
            if isinstance(rec, Mapping) and rec.get("r_min") is not None:
                r_min = float(rec["r_min"])
                ratio = rec.get("collision_ratio")
                ratio_f = float(ratio) if isinstance(ratio, (int, float)) else None
                cov_sum = rec.get("covalent_sum")
                min_frame = int(rec.get("min_frame_index", 0))
                p_cnt = int(rec.get("pair_count", 0))
                populated_pairs += 1
                if ratio_f is not None:
                    if ratio_f < 0.65:
                        collision_count += 1
                    elif ratio_f < 0.85:
                        repulsion_count += 1
                bg, fg, border = _pair_rmin_tile_colors(ratio_f)
                item.setText(f"{r_min:.2f} Å")
                item.setData(PAIR_TILE_BG_ROLE, bg)
                item.setData(PAIR_TILE_FG_ROLE, fg)
                item.setData(PAIR_TILE_BORDER_ROLE, border)
                payload = {
                    "pair": f"{ea}–{eb}",
                    "r_min": r_min,
                    "collision_ratio": ratio_f,
                    "covalent_sum": float(cov_sum) if isinstance(cov_sum, (int, float)) else None,
                    "min_frame_index": min_frame,
                    "pair_count": p_cnt,
                }
                item.setData(Qt.ItemDataRole.UserRole, payload)
                owner._pair_rmin_records[(r, c)] = payload
                tip_parts = [f"{ea}–{eb}: r_min = {r_min:.3f} Å"]
                if ratio_f is not None and cov_sum is not None:
                    tip_parts.append(
                        _tr("{ratio:.2f}× covalent sum ({cov:.2f} Å)").format(
                            ratio=ratio_f, cov=float(cov_sum)
                        )
                    )
                tip_parts.append(
                    _tr("Closest frame #{frame} · {count:,} pairs ≤ 4.2 Å").format(
                        frame=min_frame, count=p_cnt
                    )
                )
                item.setToolTip("\n".join(tip_parts))
                item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                if closest_global is None or r_min < closest_global[0]:
                    closest_global = (r_min, f"{ea}–{eb}", payload)
            else:
                bg, fg, border = _pair_rmin_tile_colors(None)
                item.setText("—")
                item.setData(PAIR_TILE_BG_ROLE, bg)
                item.setData(PAIR_TILE_FG_ROLE, fg)
                item.setData(PAIR_TILE_BORDER_ROLE, border)
                item.setToolTip(_tr("No {a}–{b} pair found within 4.2 Å.").format(a=ea, b=eb))
                item.setFlags(Qt.ItemFlag.ItemIsEnabled)
            table.setItem(r, c, item)
    table.blockSignals(False)

    # Single-element stat cards make pure-element datasets look crisp & hide the redundant 1x1 matrix!
    is_single_el = len(elements) == 1 and (0, 0) in owner._pair_rmin_records
    if hasattr(owner, "pair_rmin_single_strip"):
        if is_single_el:
            rec = owner._pair_rmin_records[(0, 0)]
            owner.pair_rmin_single_values["r_min"].setText(f"{rec['r_min']:.3f} Å")
            ratio_f = rec.get("collision_ratio")
            owner.pair_rmin_single_values["ratio"].setText(
                f"{ratio_f:.2f}×" if isinstance(ratio_f, float) else "—"
            )
            owner.pair_rmin_single_values["pairs"].setText(f"{rec['pair_count']:,}")
            owner.pair_rmin_single_strip.show()
        else:
            owner.pair_rmin_single_strip.hide()
    table.setVisible(not is_single_el and len(elements) > 0)
    if hasattr(owner, "pair_rmin_hint"):
        if is_single_el:
            owner.pair_rmin_hint.setText(
                _tr(
                    "Model-free shortest interatomic distance (≤ 4.2 Å), compared against the covalent sum to flag collisions."
                )
            )
        else:
            owner.pair_rmin_hint.setText(
                _tr(
                    "Model-free shortest distance per element pair (≤ 4.2 Å). Colored by ratio to covalent sum; click a cell to inspect the closest frame."
                )
            )
    if hasattr(owner, "pair_rmin_columns"):
        owner.pair_rmin_columns.setStretch(0, 36 if is_single_el else 42)
        owner.pair_rmin_columns.setStretch(1, 64 if is_single_el else 58)

    # Header badge + auto-select tightest pair for instant 1-click inspection
    if hasattr(owner, "pair_rmin_badge"):
        if collision_count > 0:
            owner.pair_rmin_badge.setText(
                _tr("{count} collision pairs").format(count=collision_count)
            )
        elif repulsion_count > 0:
            owner.pair_rmin_badge.setText(
                _tr("{count} repulsion pairs").format(count=repulsion_count)
            )
        elif closest_global is not None:
            owner.pair_rmin_badge.setText(
                _tr("Min {dist:.2f} Å ({pair})").format(
                    dist=closest_global[0], pair=closest_global[1]
                )
            )
        else:
            owner.pair_rmin_badge.setText("—")

    if closest_global is not None:
        tight_pos = next(
            (pos for pos, rec in owner._pair_rmin_records.items() if rec is closest_global[2]),
            None,
        )
        if tight_pos is not None:
            on_pair_rmin_cell_clicked(owner, tight_pos[0], tight_pos[1])
    else:
        owner.pair_rmin_selection_label.setText(
            _tr("No interatomic pairs within 4.2 Å in the current scope.")
        )
        owner.pair_rmin_selection_label.setProperty("active", False)
        owner.pair_rmin_selection_label.style().unpolish(owner.pair_rmin_selection_label)
        owner.pair_rmin_selection_label.style().polish(owner.pair_rmin_selection_label)

    hist_plot = owner._plot_by_id("data_quality:pair_r_min_hist") if hasattr(owner, "_plot_by_id") else None
    if hist_plot is not None:
        chart.set_plot(owner._localized_plot(hist_plot))
    else:
        chart.clear()
    QTimer.singleShot(0, lambda: resize_pair_rmin_table(owner))


def on_pair_rmin_cell_clicked(owner: Any, row: int, column: int) -> None:
    """Highlight the selected pair tile and bind its closest-contact frame."""
    _tr = resolve_tr(owner)
    table = getattr(owner, "pair_rmin_table", None)
    item = table.item(row, column) if table is not None else None
    payload = item.data(Qt.ItemDataRole.UserRole) if item is not None else None
    if not isinstance(payload, Mapping):
        return
    table.blockSignals(True)
    table.setCurrentCell(row, column)
    table.blockSignals(False)
    frame_idx = int(payload["min_frame_index"])
    owner._selected_pair_rmin_frame = frame_idx
    ratio = payload.get("collision_ratio")
    ratio_str = f" ({ratio:.2f}×)" if isinstance(ratio, (int, float)) else ""
    owner.pair_rmin_selection_label.setText(
        _tr("{pair}: r_min = {dist:.3f} Å{ratio} · frame #{frame}").format(
            pair=payload["pair"],
            dist=float(payload["r_min"]),
            ratio=ratio_str,
            frame=frame_idx,
        )
    )
    owner.pair_rmin_selection_label.setProperty(
        "active", bool(isinstance(ratio, (int, float)) and ratio < 0.85)
    )
    owner.pair_rmin_selection_label.style().unpolish(owner.pair_rmin_selection_label)
    owner.pair_rmin_selection_label.style().polish(owner.pair_rmin_selection_label)
    owner.pair_rmin_inspect_button.setEnabled(True)
    owner._set_fitted_button_text(
        owner.pair_rmin_inspect_button,
        _tr("Inspect frame #{frame}").format(frame=frame_idx),
    )


def _available_coverage_tabs(owner: Any) -> list[str]:
    """Compute which Coverage Stage pills apply to the current dataset (ZERO empty tabs!)."""
    if owner._result is None:
        return ["profile", "quality", "pair"]
    inventory = owner._inventory()
    available: list[str] = ["profile", "quality"]

    has_multi_comp = inventory is not None and len(inventory.composition_points) >= 2
    if has_multi_comp:
        available.append("comp")

    # Pair r_min is ALWAYS available (model-free universal MLIP check!)
    available.append("pair")

    # Crystal phases: always available on-demand or analyzed
    available.append("phase")

    # Magnetic order: show ONLY when spin telemetry or magnetic inventory exists (not no-spin!)
    telemetry = getattr(owner._result, "physics_telemetry", None)
    has_spin_telemetry = bool(
        telemetry is not None and any(v is not None for v in telemetry.mean_moment)
    )
    mag_inv = owner._result.magnetic_inventory
    mag_meta = owner._result.overview_metrics.get("magnetic_inventory", {})
    mag_status = mag_meta.get("status") if isinstance(mag_meta, Mapping) else None
    if (
        has_spin_telemetry
        or (mag_inv is not None and mag_inv.analyzed_structure_count > 0)
        or mag_status == "pending"
    ):
        available.append("magnetic")

    # Chemical SRO: show ONLY for multi-element datasets (>= 2 elements)
    if inventory is not None and len(inventory.elements) >= 2:
        available.append("sro")

    # NEP cutoffs (local_chemistry + pair_contacts): show ONLY when active model has plots
    local_dim = owner._dimensions.get("local_chemistry")
    pair_dim = owner._dimensions.get("pair_contacts")
    has_local = bool(
        (local_dim is not None and local_dim.status != AuditStatus.UNAVAILABLE and local_dim.plots)
        or (pair_dim is not None and pair_dim.status != AuditStatus.UNAVAILABLE and pair_dim.plots)
    )
    if has_local:
        available.append("local")

    # Ward consistency: show ONLY when at least 1 frame has a calculable Ward residual!
    if hasattr(owner, "_plot_by_id"):
        ward_plot = owner._plot_by_id("label_ranges:ward_residual")
        if isinstance(ward_plot, Mapping):
            lr_meta = owner._result.overview_metrics.get("label_ranges", {})
            calc_count = (
                lr_meta.get("ward_calculable_count")
                if isinstance(lr_meta, Mapping)
                else None
            )
            if calc_count is None:
                rows = ward_plot.get("rows", ())
                calc_count = sum(
                    1 for _idx, _cfg, w in rows if getattr(w, "norm", None) is not None
                )
            if int(calc_count or 0) > 0:
                available.append("ward")

    # Field explorer: show when ResultData has numeric fields or explicitly requested
    explorer = getattr(owner, "distribution_explorer", None)
    if (
        (explorer is not None and explorer.fieldCombo.count() > 0 and owner._result_data is not None)
        or getattr(owner, "_active_coverage_tab", "") == "distribution"
    ):
        available.append("distribution")

    return available


def sync_coverage_pills(owner: Any) -> None:
    """Show only applicable coverage pills and preserve or pick the smartest default pill."""
    pills = getattr(owner, "coverage_pill_buttons", None)
    if not isinstance(pills, Mapping):
        return
    available = _available_coverage_tabs(owner)
    for key, btn in pills.items():
        btn.setVisible(key in available)

    current = getattr(owner, "_active_coverage_tab", "")
    user_chosen = bool(getattr(owner, "_coverage_tab_user_selected", False))
    if user_chosen and current in available:
        target = current
    else:
        target = "profile" if "profile" in available else available[0]
    select_coverage_tab(owner, target, user_triggered=False)


def select_coverage_tab(
    owner: Any,
    key: str,
    *,
    user_triggered: bool = False,
) -> None:
    """Switch Tab 0's Coverage Stage smoothly and keep backing dimension_list synchronized."""
    pills = getattr(owner, "coverage_pill_buttons", None)
    stack = getattr(owner, "coverage_stage_stack", None)
    if not isinstance(pills, Mapping) or stack is None:
        return
    if key not in pills:
        return
    already_active = (
        getattr(owner, "_active_coverage_tab", "") == key
        and user_triggered
    )
    owner._active_coverage_tab = key
    if user_triggered:
        owner._coverage_tab_user_selected = True
    for k, btn in pills.items():
        btn.blockSignals(True)
        btn.setChecked(k == key)
        btn.blockSignals(False)
    if already_active:
        return
    if key == "distribution":
        pills["distribution"].setVisible(True)

    if key == "profile":
        if hasattr(owner, "config_overview_panel"):
            stack.setCurrentWidget(owner.config_overview_panel)
    elif key == "quality":
        if hasattr(owner, "quality_stage_page"):
            stack.setCurrentWidget(owner.quality_stage_page)
    elif key == "comp":
        stack.setCurrentWidget(owner.comp_stage_page)
        if hasattr(owner, "cooccurrence_panel"):
            has_cooc = (
                owner._result is not None
                and owner._result.inventory is not None
                and len(owner._result.inventory.elements) >= 2
                and len(owner._overview_element_sets) >= 2
            )
            owner.cooccurrence_panel.setVisible(has_cooc)
        QTimer.singleShot(0, owner._resize_overview_matrix)
    elif key == "pair":
        stack.setCurrentWidget(owner.pair_rmin_card)
        QTimer.singleShot(0, lambda: resize_pair_rmin_table(owner))
    elif key == "distribution":
        stack.setCurrentWidget(owner.distribution_tab)
        _sync_hidden_dimension_row(owner, "distribution_explorer")
    else:
        dim_map = {
            "phase": "phase_evidence",
            "magnetic": "magnetic_evidence",
            "sro": "chemical_sro_evidence",
            "local": "local_chemistry",
            "ward": "ward_residual",
        }
        dim_id = dim_map.get(key, "phase_evidence")
        stack.setCurrentWidget(owner.analysis_panel)
        _sync_hidden_dimension_row(owner, dim_id)
        owner._update_analysis(dim_id)


def _sync_hidden_dimension_row(owner: Any, dim_id: str) -> None:
    dlist = getattr(owner, "dimension_list", None)
    if dlist is None:
        return
    for row in range(dlist.count()):
        if dlist.item(row).data(Qt.ItemDataRole.UserRole) == dim_id:
            dlist.blockSignals(True)
            dlist.setCurrentRow(row)
            dlist.blockSignals(False)
            return


def _error_badge_colors(
    value: float,
    values: list[float],
    prop: str,
) -> tuple[QColor | None, QColor | None]:
    """Return subtle semantic ``(fg, bg)`` for RMSE cells without garish rainbow noise."""
    # Domain-grounded MLIP thresholds (meV/atom, meV/Å, meV/atom, meV/μB)
    warn_floor = {"energy": 8.0, "force": 120.0, "virial": 40.0, "mforce": 80.0}.get(prop, 50.0)
    high_floor = {"energy": 25.0, "force": 300.0, "virial": 100.0, "mforce": 200.0}.get(prop, 150.0)
    if len(values) >= 2:
        med = float(np.median(values))
        if value >= high_floor or (value >= warn_floor and med > 0 and value >= med * 2.0):
            return QColor("#991B1B"), QColor("#FEE2E2")
        if value >= warn_floor or (med > 0 and value >= med * 1.45 and value >= warn_floor * 0.5):
            return QColor("#92400E"), QColor("#FEF3C7")
    else:
        if value >= high_floor:
            return QColor("#991B1B"), QColor("#FEE2E2")
        if value >= warn_floor:
            return QColor("#92400E"), QColor("#FEF3C7")
    return QColor("#0F766E"), None


def populate_config_overview_table(owner: Any) -> None:
    """Populate Band 3's unified Grouped Physics Profile + Merged Model RMSE table."""
    _tr = resolve_tr(owner)
    table = getattr(owner, "config_overview_table", None)
    if table is None:
        return
    inventory = owner._inventory()
    telemetry = (
        getattr(owner._result, "physics_telemetry", None)
        if owner._result is not None
        else None
    )
    owner._selected_config_indices = []
    owner.view_config_group_button.setEnabled(False)
    if hasattr(owner, "profile_send_make_button"):
        owner.profile_send_make_button.setEnabled(False)
    owner.config_selection_label.clear()
    if hasattr(owner, "clear_profile_highlight_button"):
        owner.clear_profile_highlight_button.hide()

    if inventory is None or inventory.structure_count <= 0:
        table.setRowCount(0)
        owner.config_filter_edit.hide()
        owner.config_overview_summary_label.setText("")
        if hasattr(owner, "config_model_badge"):
            owner.config_model_badge.hide()
        if hasattr(owner, "config_sort_error_button"):
            owner.config_sort_error_button.hide()
        return

    total = inventory.structure_count
    mode = getattr(owner, "_config_overview_mode", "config_type")
    tel_by_idx: dict[
        int, tuple[int, float | None, float | None, float | None, float | None, float | None]
    ] = {}
    if telemetry is not None:
        moments = telemetry.mean_moment or (None,) * len(telemetry.indices)
        mforces = telemetry.max_mforce or (None,) * len(telemetry.indices)
        for sid, na, va, ea, fa, ma, mfa in zip(
            telemetry.indices,
            telemetry.num_atoms,
            telemetry.volume_per_atom,
            telemetry.energy_per_atom,
            telemetry.max_force,
            moments,
            mforces,
        ):
            tel_by_idx[int(sid)] = (int(na), va, ea, fa, ma, mfa)

    def _range_text(vals: list[float], *, prefix_max_med: bool = False, compact: bool = False) -> tuple[str, str]:
        if not vals:
            return "—", ""
        arr = np.asarray(vals, dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            return "—", ""
        if prefix_max_med:
            mx = float(np.max(arr))
            med = float(np.median(arr))
            full = _tr("≤ {max:.3g} (med {med:.3g})").format(max=mx, med=med)
            return (f"≤ {mx:.3g}", full) if compact else (full, full)
        lo = float(np.min(arr))
        hi = float(np.max(arr))
        if abs(hi - lo) <= 1.0e-9:
            txt = f"{lo:.4g}"
            return txt, txt
        txt = f"{lo:.4g} ~ {hi:.4g}"
        return txt, txt

    # Build grouped rows: (group_id, display_label, count, indices)
    rows: list[tuple[str, str, int, tuple[int, ...]]] = []
    if mode == "config_type":
        table.horizontalHeaderItem(0).setText(_tr("Config_type"))
        idx_by_name: dict[str, list[int]] = {}
        for pt in inventory.composition_points:
            for cname, idxs in pt.config_type_indices:
                idx_by_name.setdefault(cname, []).extend(int(i) for i in idxs)
        for cname, cnt in inventory.config_types:
            rows.append((cname, cname, int(cnt), tuple(sorted(set(idx_by_name.get(cname, ()))))))
        if inventory.missing_config_type_count > 0:
            rows.append(
                (
                    "__unlabeled__",
                    _tr("(Unlabeled)"),
                    int(inventory.missing_config_type_count),
                    tuple(int(i) for i in inventory.missing_config_type_indices),
                )
            )
        summary = _tr(
            "{count} configuration groups with physical ranges. Double-click to inspect in Dataset Display."
        ).format(count=len(rows))
    elif mode == "formula":
        table.horizontalHeaderItem(0).setText(_tr("Formula"))
        if telemetry is not None and telemetry.indices:
            f_groups: dict[str, list[int]] = {}
            for sid, form in zip(telemetry.indices, telemetry.formulas):
                f_groups.setdefault(form, []).append(int(sid))
            for form, idxs in sorted(f_groups.items(), key=lambda kv: (-len(kv[1]), kv[0])):
                rows.append((form, form, len(idxs), tuple(sorted(set(idxs)))))
        else:
            for pt in sorted(inventory.composition_points, key=lambda p: -p.structure_count):
                stoich = "".join(
                    f"{el}{'' if int(c) == 1 else int(c)}"
                    for el, c in zip(inventory.elements, pt.reduced_counts)
                    if int(c) > 0
                ) or "—"
                rows.append((stoich, stoich, int(pt.structure_count), tuple(int(i) for i in pt.structure_indices)))
        summary = _tr(
            "{count} chemical formulas with physical ranges. Double-click to inspect in Dataset Display."
        ).format(count=len(rows))
    elif mode == "phase" and owner._result is not None and owner._result.phase_inventory is not None:
        table.horizontalHeaderItem(0).setText(_tr("Crystal phase"))
        p_groups: dict[str, list[int]] = {}
        for pt in owner._result.phase_inventory.composition_points:
            for st in pt.structures:
                lbl = phase_partition_label(st)
                p_groups.setdefault(lbl, []).append(int(st.source_index))
        for lbl, idxs in sorted(p_groups.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            clean = tuple(sorted(set(idxs)))
            rows.append((lbl, owner._phase_display_name(lbl), len(clean), clean))
        summary = _tr(
            "{count} structural phase groups across {total:,} structures."
        ).format(count=len(rows), total=total)
    elif mode == "formula_phase" and owner._result is not None and owner._result.phase_inventory is not None:
        table.horizontalHeaderItem(0).setText(_tr("Formula × Phase"))
        form_by_idx: dict[int, str] = {}
        if telemetry is not None and telemetry.indices:
            for sid, form in zip(telemetry.indices, telemetry.formulas):
                form_by_idx[int(sid)] = str(form or "—")
        else:
            for pt in inventory.composition_points:
                stoich = "".join(
                    f"{el}{'' if int(c) == 1 else int(c)}"
                    for el, c in zip(inventory.elements, pt.reduced_counts)
                    if int(c) > 0
                ) or "—"
                for sid in pt.structure_indices:
                    form_by_idx[int(sid)] = stoich
        fp_groups: dict[tuple[str, str], list[int]] = {}
        for pt in owner._result.phase_inventory.composition_points:
            for st in pt.structures:
                sid = int(st.source_index)
                form = form_by_idx.get(sid, "—")
                plbl = phase_partition_label(st)
                fp_groups.setdefault((form, plbl), []).append(sid)
        for (form, plbl), idxs in sorted(fp_groups.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            clean = tuple(sorted(set(idxs)))
            disp = f"{form} · {owner._phase_display_name(plbl)}"
            rows.append((f"{form}:{plbl}", disp, len(clean), clean))
        summary = _tr(
            "{count} formula × crystal-phase combinations across {total:,} structures."
        ).format(count=len(rows), total=total)
    elif (
        mode == "magnetic"
        and owner._result is not None
        and owner._result.magnetic_inventory is not None
    ):
        table.horizontalHeaderItem(0).setText(_tr("Magnetic order"))
        m_groups: dict[str, list[int]] = {}
        for pt in owner._result.magnetic_inventory.composition_points:
            for st in pt.structures:
                lbl = magnetic_partition_label(st)
                m_groups.setdefault(lbl, []).append(int(st.source_index))
        for lbl, idxs in sorted(m_groups.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            clean = tuple(sorted(set(idxs)))
            rows.append((lbl, owner._magnetic_display_name(lbl), len(clean), clean))
        summary = _tr(
            "{count} magnetic-order groups across {total:,} structures."
        ).format(count=len(rows), total=total)
    else:
        table.horizontalHeaderItem(0).setText(_tr("Atoms per frame"))
        idx_by_size = {
            int(n): tuple(int(i) for i in idxs)
            for n, idxs in inventory.atom_count_indices
        }
        for n_atoms, cnt in sorted(inventory.atom_counts, key=lambda kv: (-kv[1], kv[0])):
            label = _tr("{count} atoms").format(count=int(n_atoms))
            rows.append((str(int(n_atoms)), label, int(cnt), idx_by_size.get(int(n_atoms), ())))
        summary = _tr(
            "{count} supercell sizes across {total:,} structures."
        ).format(count=len(inventory.atom_counts), total=total)

    show_filter = mode in {"config_type", "formula", "formula_phase"} and len(rows) > 8
    owner.config_filter_edit.setVisible(show_filter)
    needle = owner.config_filter_edit.text().strip().lower() if show_filter else ""
    if needle:
        rows = [r for r in rows if needle in r[1].lower()]

    # Live model error enrichment (always from RAW vector datasets!)
    model_stats = per_sid_model_errors(getattr(owner, "_result_data", None), owner._result)
    per_prop_sid = model_stats[0] if model_stats is not None else {}
    overall_err = model_stats[1] if model_stats is not None else {}
    evaluated_count = model_stats[2] if model_stats is not None else 0
    has_e_err = bool(overall_err.get("energy") is not None)
    has_f_err = bool(overall_err.get("force") is not None)
    has_v_err = bool(overall_err.get("virial") is not None)
    has_mf_err = bool(overall_err.get("mforce") is not None)
    has_any_err = has_e_err or has_f_err or has_v_err or has_mf_err

    if hasattr(owner, "config_sort_error_button"):
        owner.config_sort_error_button.setVisible(has_any_err)
    if hasattr(owner, "config_model_badge"):
        if has_any_err:
            badge_parts: list[str] = []
            if has_e_err:
                badge_parts.append(f"E {overall_err['energy'][1]:.1f}")
            if has_f_err:
                badge_parts.append(f"F {overall_err['force'][1]:.1f}")
            if has_mf_err:
                badge_parts.append(f"Fm {overall_err['mforce'][1]:.1f}")
            owner.config_model_badge.setText(
                _tr("Live RMSE ({count:,} frames): {metrics}").format(
                    count=evaluated_count, metrics=" · ".join(badge_parts)
                )
            )
            owner.config_model_badge.show()
        else:
            owner.config_model_badge.hide()

    # Precompute per-row errors for optional error sorting and relative badge coloring
    row_errors: list[dict[str, tuple[float, float] | None]] = []
    for _gid, _label, _cnt, indices in rows:
        if has_any_err:
            row_errors.append(
                {
                    "energy": _aggregate_group_mae_rmse(per_prop_sid["energy"], indices) if has_e_err else None,
                    "force": _aggregate_group_mae_rmse(per_prop_sid["force"], indices) if has_f_err else None,
                    "virial": _aggregate_group_mae_rmse(per_prop_sid["virial"], indices) if has_v_err else None,
                    "mforce": _aggregate_group_mae_rmse(per_prop_sid["mforce"], indices) if has_mf_err else None,
                }
            )
        else:
            row_errors.append({"energy": None, "force": None, "virial": None, "mforce": None})

    paired = list(zip(rows, row_errors))
    if (
        has_any_err
        and hasattr(owner, "config_sort_error_button")
        and owner.config_sort_error_button.isChecked()
    ):
        paired.sort(
            key=lambda item: (
                -(item[1]["force"][1] if item[1]["force"] is not None else -1.0),
                -(item[1]["mforce"][1] if item[1]["mforce"] is not None else -1.0),
                -(item[1]["energy"][1] if item[1]["energy"] is not None else -1.0),
                -(item[1]["virial"][1] if item[1]["virial"] is not None else -1.0),
                -item[0][2],
                item[0][1],
            )
        )

    all_rmses = {
        prop: [err[prop][1] for _r, err in paired if err[prop] is not None]
        for prop in ("energy", "force", "virial", "mforce")
    }

    has_any_v = bool(telemetry is not None and any(v is not None for v in telemetry.volume_per_atom))
    has_any_e = bool(telemetry is not None and any(v is not None for v in telemetry.energy_per_atom))
    has_any_f = bool(telemetry is not None and any(v is not None for v in telemetry.max_force))
    has_any_m = bool(telemetry is not None and any(v is not None for v in telemetry.mean_moment))
    has_any_mf = bool(telemetry is not None and any(v is not None for v in telemetry.max_mforce))
    table.setColumnHidden(3, mode == "atom_count" or not tel_by_idx)
    table.setColumnHidden(4, not has_any_v)
    table.setColumnHidden(5, not has_any_e)
    table.setColumnHidden(6, not has_any_f)
    table.setColumnHidden(7, not has_any_m)
    table.setColumnHidden(8, not has_any_mf)
    table.setColumnHidden(9, not has_e_err)
    table.setColumnHidden(10, not has_f_err)
    table.setColumnHidden(11, not has_v_err)
    table.setColumnHidden(12, not has_mf_err)

    owner.config_overview_summary_label.setText(summary)
    table.blockSignals(True)
    table.setUpdatesEnabled(False)
    try:
        table.clearContents()
        table.setRowCount(len(paired))
        for row_idx, ((gid, label, cnt, indices), errs) in enumerate(paired):
            share = 0.0 if total <= 0 else cnt / total
            name_item = QTableWidgetItem(label)
            name_item.setData(Qt.ItemDataRole.UserRole, indices)
            name_item.setData(Qt.ItemDataRole.UserRole + 1, gid)
            name_item.setToolTip(f"{label} · {cnt:,} ({share:.1%})")
            cnt_item = QTableWidgetItem(f"{cnt:,}")
            cnt_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            share_item = QTableWidgetItem(f"{share:.1%}")
            share_item.setData(Qt.ItemDataRole.UserRole, float(share))
            share_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

            atoms_vals: list[int] = []
            v_vals: list[float] = []
            e_vals: list[float] = []
            f_vals: list[float] = []
            m_vals: list[float] = []
            mf_vals: list[float] = []
            for sid in indices:
                rec = tel_by_idx.get(sid)
                if rec is None:
                    continue
                atoms_vals.append(rec[0])
                if rec[1] is not None:
                    v_vals.append(float(rec[1]))
                if rec[2] is not None:
                    e_vals.append(float(rec[2]))
                if rec[3] is not None:
                    f_vals.append(float(rec[3]))
                if rec[4] is not None:
                    m_vals.append(float(rec[4]))
                if rec[5] is not None:
                    mf_vals.append(float(rec[5]))
            if atoms_vals:
                lo_a, hi_a = min(atoms_vals), max(atoms_vals)
                atom_txt = f"{lo_a:,}" if lo_a == hi_a else f"{lo_a:,}–{hi_a:,}"
            else:
                atom_txt = "—"
            atom_item = QTableWidgetItem(atom_txt)
            atom_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            compact_max = has_any_err and (has_any_m or has_any_mf or sum((has_e_err, has_f_err, has_v_err, has_mf_err)) >= 3)
            v_txt, v_tip = _range_text(v_vals)
            v_item = QTableWidgetItem(v_txt)
            v_item.setToolTip(v_tip)
            v_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            e_txt, e_tip = _range_text(e_vals)
            e_item = QTableWidgetItem(e_txt)
            e_item.setToolTip(e_tip)
            e_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            f_txt, f_tip = _range_text(f_vals, prefix_max_med=True, compact=compact_max)
            f_item = QTableWidgetItem(f_txt)
            f_item.setToolTip(f_tip)
            f_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            m_txt, m_tip = _range_text(m_vals)
            m_item = QTableWidgetItem(m_txt)
            m_item.setToolTip(m_tip)
            m_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            mf_txt, mf_tip = _range_text(mf_vals, prefix_max_med=True, compact=compact_max)
            mf_item = QTableWidgetItem(mf_txt)
            mf_item.setToolTip(mf_tip)
            mf_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

            table.setItem(row_idx, 0, name_item)
            table.setItem(row_idx, 1, cnt_item)
            table.setItem(row_idx, 2, share_item)
            table.setItem(row_idx, 3, atom_item)
            table.setItem(row_idx, 4, v_item)
            table.setItem(row_idx, 5, e_item)
            table.setItem(row_idx, 6, f_item)
            table.setItem(row_idx, 7, m_item)
            table.setItem(row_idx, 8, mf_item)

            for col_idx, (prop, unit) in (
                (9, ("energy", "meV/atom")),
                (10, ("force", "meV/Å")),
                (11, ("virial", "meV/atom")),
                (12, ("mforce", "meV/μB")),
            ):
                metric = errs[prop]
                if metric is None:
                    cell = QTableWidgetItem("—")
                    cell.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                else:
                    mae, rmse = metric
                    cell = QTableWidgetItem(f"{rmse:.2f}")
                    cell.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                    cell.setToolTip(f"MAE {mae:.2f} / RMSE {rmse:.2f} {unit}")
                    fg, bg = _error_badge_colors(rmse, all_rmses[prop], prop)
                    if fg is not None:
                        cell.setData(PILL_FG_ROLE, fg)
                    if bg is not None:
                        cell.setData(PILL_BG_ROLE, bg)
                table.setItem(row_idx, col_idx, cell)
        table.clearSelection()
    finally:
        table.setUpdatesEnabled(True)
        table.blockSignals(False)
