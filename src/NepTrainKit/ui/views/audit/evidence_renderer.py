#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Composition, phase, magnetic evidence, target comparison, and model scope renderers."""
from __future__ import annotations

import re
from collections.abc import Mapping
from html import escape
from typing import Any

from PySide6.QtCore import QCoreApplication, Qt
from PySide6.QtWidgets import QHeaderView, QListWidgetItem, QTableWidgetItem

from NepTrainKit.core.audit.inventory import compare_composition_target
from NepTrainKit.core.audit.magnetic_inventory import (
    MAGNETIC_PARTITION_LABELS,
    magnetic_partition_label,
    summarize_magnetic_inventory,
)
from NepTrainKit.core.audit.phase_inventory import (
    PHASE_PARTITION_LABELS,
    phase_partition_label,
    summarize_phase_inventory,
)
from NepTrainKit.core.audit.result import (
    CompositionTarget,
    DatasetInventory,
    TargetSupportStatus,
)
from NepTrainKit.ui.views.audit.stylesheet import resolve_tr


def _tr(text: str) -> str:
    return QCoreApplication.translate("TrainingSetAuditWidget", text)


def composition_formula(
    elements: tuple[str, ...], fractions: tuple[float, ...]
) -> str:
    """Format a normalized composition point as ``El xx.xx% · ...``."""
    populated = [
        f"{element} {fraction:.2%}"
        for element, fraction in zip(elements, fractions)
        if fraction > 1.0e-10
    ]
    return " · ".join(populated) or "—"


def element_fraction_groups(
    inventory: DatasetInventory, element: str
) -> tuple[tuple[float, tuple[Any, ...]], ...]:
    """Group exact composition points by one element's rounded atomic fraction."""
    element_index = inventory.elements.index(element)
    grouped: dict[float, list[Any]] = {}
    for point in inventory.composition_points:
        fraction = round(point.fractions[element_index], 12)
        grouped.setdefault(fraction, []).append(point)
    return tuple(
        (fraction, tuple(grouped[fraction])) for fraction in sorted(grouped)
    )


def parse_target_points(owner: Any) -> tuple[float, ...]:
    """Parse percentage key points from the target definition input."""
    values: list[float] = []
    for token in re.split(r"[,，;；\s]+", owner.target_points_edit.text().strip()):
        if not token:
            continue
        try:
            value = float(token) / 100.0
        except ValueError:
            continue
        if 0.0 <= value <= 1.0 and value not in values:
            values.append(value)
    return tuple(sorted(values))


def parse_target_config_types(owner: Any) -> tuple[str, ...]:
    """Parse exact configuration family filters from the target input."""
    return tuple(
        dict.fromkeys(
            token.strip()
            for token in re.split(
                r"[,，;；]", owner.target_config_types_edit.text()
            )
            if token.strip()
        )
    )


def phase_display_name(owner: Any, label: str) -> str:
    """Return the localized structural-phase display name."""
    _tr = resolve_tr(owner)
    return {
        "fcc": "FCC",
        "hcp": "HCP",
        "bcc": "BCC",
        "diamond": _tr("Diamond (A4)"),
        "l10": "L1₀",
        "l12": "L1₂",
        "b1": _tr("B1 (rock-salt)"),
        "b2": "B2 (CsCl)",
        "b3": _tr("B3 (zinc blende)"),
        "b4": _tr("B4 (wurtzite)"),
        "fluorite": _tr("C1 (fluorite)"),
        "nias": "B8₁ (NiAs)",
        "d03": "D0₃",
        "l21": _tr("L2₁ (full-Heusler)"),
        "c1b": _tr("C1ᵦ (half-Heusler)"),
        "d019": "D0₁₉",
        "c14": "C14 Laves",
        "c15": "C15 Laves",
        "mixed": _tr("Mixed local structure"),
        "unresolved": _tr("Unresolved"),
    }.get(label, label)


def magnetic_display_name(owner: Any, label: str) -> str:
    """Return the localized magnetic-order display name."""
    _tr = resolve_tr(owner)
    return {
        "fm": _tr("FM"),
        "afm": _tr("AFM"),
        "afm_layered": _tr("Layered AFM (↑↓)"),
        "afm_double_layered": _tr("Double-layer AFM (↑↑↓↓)"),
        "ferrimagnetic": _tr("FiM"),
        "pm_like": _tr("PM-like (spin-disordered)"),
        "noncollinear": _tr("Other noncollinear"),
        "unresolved": _tr("Unresolved magnetic type"),
        "low_moment": _tr("Low / zero moment"),
        "no_spin": _tr("No valid spin field"),
    }.get(label, label)


def element_order_display_name(owner: Any, label: str) -> str:
    """Return the localized element-sublattice magnetic-order label."""
    _tr = resolve_tr(owner)
    return {
        "aligned": _tr("Aligned (FM-like)"),
        "compensated": _tr("Compensated (AFM-like)"),
        "modulated": _tr("Modulated / spiral-like"),
        "noncollinear": _tr("Noncollinear"),
        "collinear_mixed": _tr("Mixed collinear"),
        "disordered": _tr("Disordered-like"),
        "low_moment": _tr("Low / zero moment"),
        "insufficient": _tr("Insufficient local evidence"),
    }.get(label, label)


def coupling_display_name(owner: Any, label: str) -> str:
    """Return the localized element-pair magnetic-coupling label."""
    _tr = resolve_tr(owner)
    return {
        "parallel": _tr("Parallel coupling"),
        "antiparallel": _tr("Antiparallel coupling"),
        "mixed": _tr("Mixed coupling"),
    }.get(label, label)


def composition_plot(
    owner: Any,
    element: str,
    *,
    target_points: tuple[float, ...] = (),
) -> dict[str, Any] | None:
    """Assemble composition-support stems or phase/magnetic stacked chart payload."""
    _tr = resolve_tr(owner)
    inventory = owner._inventory()
    if inventory is None or element not in inventory.elements:
        return None
    groups = owner._element_fraction_groups(inventory, element)
    mode = owner.composition_view_selector.currentData() or "count"
    labels_by_index: dict[int, str] = {}
    if mode == "structural" and owner._result is not None:
        phase_inventory = owner._result.phase_inventory
        if phase_inventory is not None:
            labels_by_index = {
                structure.source_index: phase_partition_label(structure)
                for point in phase_inventory.composition_points
                for structure in point.structures
            }
        ordered_labels = PHASE_PARTITION_LABELS
        display_name = owner._phase_display_name
        title = _tr(
            "Sample counts by {element} concentration, colored by structural phase"
        ).format(element=element)
        plot_id = f"inventory:composition-phase:{element}"
    elif mode == "magnetic" and owner._result is not None:
        magnetic_inventory = owner._result.magnetic_inventory
        if magnetic_inventory is not None:
            labels_by_index = {
                structure.source_index: magnetic_partition_label(structure)
                for point in magnetic_inventory.composition_points
                for structure in point.structures
            }
        ordered_labels = MAGNETIC_PARTITION_LABELS
        display_name = owner._magnetic_display_name
        title = _tr(
            "Sample counts by {element} concentration, colored by magnetic order"
        ).format(element=element)
        plot_id = f"inventory:composition-magnetism:{element}"
    else:
        ordered_labels = ()
        display_name = str
        title = ""
        plot_id = ""
    if ordered_labels and labels_by_index:
        stacked_series = []
        for label in ordered_labels:
            index_groups = tuple(
                tuple(
                    sorted(
                        index
                        for point in points
                        for index in point.structure_indices
                        if (
                            labels_by_index.get(index) == label
                            or (
                                label == "no_spin"
                                and index not in labels_by_index
                            )
                        )
                    )
                )
                for _, points in groups
            )
            counts = tuple(len(indices) for indices in index_groups)
            if any(counts):
                stacked_series.append(
                    {
                        "id": label,
                        "label": display_name(label),
                        "counts": counts,
                        "structure_indices": index_groups,
                    }
                )
        return {
            "kind": "composition_phase_stacks",
            "id": plot_id,
            "title": title,
            "x_label": _tr("{element} atomic fraction").format(element=element),
            "y_label": _tr("Structures"),
            "x_min": -0.01,
            "x_max": 1.0,
            "target_points": target_points,
            "x_values": tuple(fraction for fraction, _ in groups),
            "labels": tuple(
                _tr("{element} {fraction:.2%} · {count} exact compositions").format(
                    element=element,
                    fraction=fraction,
                    count=len(points),
                )
                for fraction, points in groups
            ),
            "series": tuple(stacked_series),
        }
    return {
        "kind": "composition_stems",
        "id": f"inventory:composition:{element}",
        "title": _tr("Exact composition support for {element}").format(
            element=element
        ),
        "x_label": _tr("{element} atomic fraction").format(element=element),
        "y_label": _tr("Structures"),
        "x_min": -0.01,
        "x_max": 1.0,
        "log_scale": False,
        "target_points": target_points,
        "series": (
            {
                "counts": tuple(
                    sum(point.structure_count for point in points)
                    for _, points in groups
                ),
                "x_values": tuple(fraction for fraction, _ in groups),
                "labels": tuple(
                    _tr(
                        "{element} {fraction:.2%} · {count} exact compositions"
                    ).format(
                        element=element,
                        fraction=fraction,
                        count=len(points),
                    )
                    for fraction, points in groups
                ),
                "structure_indices": tuple(
                    tuple(
                        sorted(
                            index
                            for point in points
                            for index in point.structure_indices
                        )
                    )
                    for _, points in groups
                ),
            },
        ),
    }


def refresh_composition_map(
    owner: Any,
    index: int = -1,
    *,
    refresh_table: bool = True,
) -> None:
    """Refresh the composition chart, summary caption, and optionally the table."""
    del index
    _tr = resolve_tr(owner)
    inventory = owner._inventory()
    element = owner.composition_element_selector.currentData()
    if inventory is None or not isinstance(element, str):
        owner.composition_map_hint.setText(
            _tr("No exact composition inventory is available.")
        )
        owner.composition_chart.clear()
        owner.composition_phase_summary_label.clear()
        owner.composition_phase_summary_label.hide()
        owner.composition_table.setRowCount(0)
        return
    hint = _tr(
        "{points} exact normalized composition points across {structures:,} structures. "
        "Supercells with the same atomic fractions are merged."
    ).format(
        points=len(inventory.composition_points),
        structures=inventory.structure_count,
    )
    if len(inventory.elements) > 2:
        hint += " " + _tr(
            "This chart is a one-element projection; one plotted concentration may contain multiple exact multicomponent compositions."
        )
    mode = owner.composition_view_selector.currentData() or "count"
    if mode == "structural":
        owner.composition_phase_summary_label.setText(
            _tr(
                "Bar height is the sample count. Colored segments show the snapshot structural-phase shares within that concentration; click a segment to open those structures."
            )
        )
        owner.composition_phase_summary_label.show()
    elif mode == "magnetic":
        owner.composition_phase_summary_label.setText(
            _tr(
                "Bar height is the sample count. Colored segments show the snapshot magnetic-order shares within that concentration; structures without a valid spin field remain a separate group. Click a segment to open those structures."
            )
        )
        owner.composition_phase_summary_label.show()
    else:
        owner.composition_phase_summary_label.hide()
    owner.composition_map_hint.setText(hint)
    owner.composition_chart.set_plot(owner._composition_plot(element))
    if refresh_table:
        owner._populate_composition_table(element)


def render_phase_summary(
    owner: Any,
    structure_indices: tuple[int, ...] = (),
) -> None:
    """Render rich-text structural-order and magnetic-order summaries."""
    _tr = resolve_tr(owner)
    if owner._result is None:
        owner.composition_phase_summary_label.hide()
        return
    inventory = owner._inventory()
    selected = set(structure_indices)
    allowed_keys = None
    if selected and inventory is not None:
        allowed_keys = {
            point.reduced_counts
            for point in inventory.composition_points
            if selected.intersection(point.structure_indices)
        }
    scope_text = (
        _tr("Selected composition group")
        if selected
        else _tr("Current audited scope")
    )
    sections: list[str] = []
    phase_inventory = owner._result.phase_inventory
    if phase_inventory is not None:
        summary = summarize_phase_inventory(phase_inventory, allowed_keys)
        if summary is not None:
            local_fractions = dict(summary.local_phase_fractions)
            confidence_totals = dict(summary.confidence_counts)
            confirmed_totals = dict(summary.confirmed_candidates)
            phase_text = " &nbsp;·&nbsp; ".join(
                f"<b>{escape(owner._phase_display_name(label))} "
                f"{local_fractions[label]:.1%}</b>"
                for label in ("fcc", "hcp", "bcc", "unresolved")
            )
            confirmed_text = ""
            if confirmed_totals:
                confirmed_text = _tr(" Confirmed prototypes: {values}.").format(
                    values=", ".join(
                        f"{escape(owner._phase_display_name(label))} × {count:,}"
                        for label, count in sorted(confirmed_totals.items())
                    )
                )
            sections.append(
                _tr(
                    "<b>{scope}: structural order</b> &nbsp; {phases}<br>"
                    "Analyzed all {analyzed:,} structures; {strong:,} have strong evidence.{confirmed} "
                    "This classifies local structure; it does not predict thermodynamic stability."
                ).format(
                    scope=escape(scope_text),
                    phases=phase_text,
                    analyzed=summary.analyzed_structure_count,
                    strong=confidence_totals.get("strong", 0),
                    confirmed=confirmed_text,
                )
            )
    else:
        phase_meta = owner._result.overview_metrics.get("phase_inventory", {})
        sections.append(
            _tr("Structural-order analysis is running for every structure.")
            if isinstance(phase_meta, Mapping)
            and phase_meta.get("status") == "pending"
            else _tr("Structural-order evidence is unavailable.")
        )

    magnetic_inventory = owner._result.magnetic_inventory
    if magnetic_inventory is not None:
        magnetic = summarize_magnetic_inventory(magnetic_inventory, allowed_keys)
        if magnetic is not None:
            order_text = " &nbsp;·&nbsp; ".join(
                f"<b>{escape(owner._magnetic_display_name(label))} {fraction:.1%}</b>"
                for label, fraction in magnetic.order_fractions[:5]
            )
            sections.append(
                _tr(
                    "<b>{scope}: magnetic order</b> &nbsp; {orders}<br>"
                    "Analyzed {analyzed:,} spin structures; {missing:,} lack a valid spin:R:3 field. "
                    "Pattern evidence: net moment ratio {net:.2f}, collinearity {col:.2f}, q-peak {q:.2f}. "
                    "This is a snapshot-pattern classification, not a thermodynamic FM/AFM/PM claim."
                ).format(
                    scope=escape(scope_text),
                    orders=order_text,
                    analyzed=magnetic.analyzed_structure_count,
                    missing=magnetic.missing_spin_count,
                    net=magnetic.mean_net_moment_ratio,
                    col=magnetic.mean_collinearity,
                    q=magnetic.mean_q_peak_strength,
                )
            )
            element_rows = "".join(
                "<tr>"
                f"<td style='padding:2px 12px 2px 0'><b>{escape(item.element)}</b></td>"
                f"<td style='padding:2px 12px 2px 0'>{escape(owner._element_order_display_name(item.order_fractions[0][0]))} {item.order_fractions[0][1]:.0%}</td>"
                f"<td style='padding:2px 12px 2px 0'>{escape(_tr('moment'))} {item.mean_moment:.2f}</td>"
                f"<td style='padding:2px 12px 2px 0'>{escape(_tr('net'))} {item.mean_net_moment_ratio:.2f}</td>"
                f"<td style='padding:2px 0'>{escape(_tr('same-element correlation'))} {item.mean_intra_element_correlation:+.2f}</td>"
                "</tr>"
                for item in magnetic.element_summaries
                if item.order_fractions
            )
            if element_rows:
                sections.append(
                    _tr(
                        "<b>Element-local spin patterns</b><br>"
                        "{rows}"
                        "These labels describe each element's spin sublattice inside the selected structures."
                    ).format(rows=f"<table cellspacing='0'>{element_rows}</table>")
                )
            pair_text = " &nbsp;·&nbsp; ".join(
                f"<b>{escape(item.element_a)}–{escape(item.element_b)}</b> "
                f"{escape(owner._coupling_display_name(item.coupling_fractions[0][0]))} "
                f"{item.coupling_fractions[0][1]:.0%} ({item.mean_correlation:+.2f})"
                for item in magnetic.element_pair_summaries
                if item.coupling_fractions
            )
            if pair_text:
                sections.append(
                    _tr(
                        "<b>Element-pair coupling</b><br>{pairs}<br>"
                        "Correlation compares neighboring spin directions; it is not a chemical-bond label."
                    ).format(pairs=pair_text)
                )
        else:
            sections.append(
                _tr(
                    "<b>Magnetic order</b><br>No valid per-atom spin:R:3 field is available in this scope. "
                    "mforce and force_mag are force labels and are not used as spin states."
                )
            )
    else:
        magnetic_meta = owner._result.overview_metrics.get(
            "magnetic_inventory", {}
        )
        if (
            isinstance(magnetic_meta, Mapping)
            and magnetic_meta.get("status") == "pending"
        ):
            sections.append(
                _tr(
                    "Magnetic-order analysis is running for every spin structure."
                )
            )
    owner.composition_phase_summary_label.setText(
        "<div>"
        + "<hr style='border:0;border-top:1px solid #d9e3e3;margin:7px 0'>".join(
            sections
        )
        + "</div>"
    )
    owner.composition_phase_summary_label.show()


def populate_composition_table(owner: Any, element: str) -> None:
    """Populate the exact-composition groups table sorted by structure count."""
    _tr = resolve_tr(owner)
    inventory = owner._inventory()
    if inventory is None or element not in inventory.elements:
        owner.composition_table.setRowCount(0)
        return
    element_index = inventory.elements.index(element)
    points = sorted(
        inventory.composition_points,
        key=lambda point: (
            -point.structure_count,
            point.fractions[element_index],
        ),
    )
    table = owner.composition_table
    header = table.horizontalHeader()
    resize_columns = (1, 2)
    resize_modes = {
        column: header.sectionResizeMode(column) for column in resize_columns
    }
    signals_were_blocked = table.blockSignals(True)
    updates_were_enabled = table.updatesEnabled()
    table.setUpdatesEnabled(False)
    for column in resize_columns:
        header.setSectionResizeMode(column, QHeaderView.ResizeMode.Interactive)
    try:
        table.clearContents()
        table.setRowCount(len(points))
        for row, point in enumerate(points):
            formula = owner._composition_formula(
                inventory.elements, point.fractions
            )
            formula_item = QTableWidgetItem(formula)
            formula_item.setData(
                Qt.ItemDataRole.UserRole, point.structure_indices
            )
            formula_item.setData(
                Qt.ItemDataRole.UserRole + 1,
                point.reduced_counts,
            )
            table.setItem(row, 0, formula_item)
            count_item = QTableWidgetItem(f"{point.structure_count:,}")
            count_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            table.setItem(row, 1, count_item)
            share_item = QTableWidgetItem(f"{point.share:.2%}")
            share_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            table.setItem(row, 2, share_item)
            atom_counts = (
                ", ".join(
                    f"{count} atoms × {structures:,}"
                    for count, structures in point.atom_counts
                )
                or "—"
            )
            table.setItem(row, 3, QTableWidgetItem(atom_counts))
            all_config_types = ", ".join(
                f"{name} × {count:,}" for name, count in point.config_types
            )
            visible_config_types = ", ".join(
                f"{name} × {count:,}" for name, count in point.config_types[:4]
            )
            if len(point.config_types) > 4:
                visible_config_types += _tr(" · +{count} more").format(
                    count=len(point.config_types) - 4
                )
            config_item = QTableWidgetItem(
                visible_config_types or _tr("Not labeled")
            )
            config_item.setToolTip(all_config_types)
            table.setItem(row, 4, config_item)
            formula_item.setToolTip(
                f"{_tr('Atom counts')}: {atom_counts}\n"
                f"{_tr('Configuration types')}: "
                f"{all_config_types or _tr('Not labeled')}"
            )
    finally:
        for column, mode in resize_modes.items():
            header.setSectionResizeMode(column, mode)
        table.setUpdatesEnabled(updates_were_enabled)
        table.blockSignals(signals_were_blocked)
    if points:
        table.selectRow(0)


def refresh_phase_drilldown(owner: Any, index: int = -1) -> None:
    """Sync structural-phase and magnetic-order filters for the selected composition group."""
    del index
    _tr = resolve_tr(owner)
    phase_previous = owner.composition_phase_selector.currentData()
    magnetic_previous = owner.composition_magnetic_selector.currentData()
    phase_evidence = owner._selected_phase_evidence()
    magnetic_evidence = owner._selected_magnetic_evidence()

    def populate(selector, evidence, value_getter, display, previous, all_text):
        counts: dict[str, int] = {}
        for structure in evidence:
            label = value_getter(structure)
            counts[label] = counts.get(label, 0) + 1
        selector.blockSignals(True)
        selector.clear()
        selector.addItem(all_text, userData="")
        selected_index = 0
        for label, count in sorted(
            counts.items(), key=lambda item: (-item[1], item[0])
        ):
            selector.addItem(
                _tr("{label} · {count} structures").format(
                    label=display(label), count=count
                ),
                userData=label,
            )
            if label == previous:
                selected_index = selector.count() - 1
        selector.setCurrentIndex(selected_index)
        selector.setEnabled(bool(evidence))
        selector.blockSignals(False)

    populate(
        owner.composition_phase_selector,
        phase_evidence,
        phase_partition_label,
        owner._phase_display_name,
        phase_previous,
        _tr("All structural phases"),
    )
    populate(
        owner.composition_magnetic_selector,
        magnetic_evidence,
        magnetic_partition_label,
        owner._magnetic_display_name,
        magnetic_previous,
        _tr("All magnetic orders"),
    )
    selected_phase = owner.composition_phase_selector.currentData() or ""
    selected_magnetic = owner.composition_magnetic_selector.currentData() or ""
    selected_indices = set(owner._selected_composition_indices)
    if selected_phase:
        selected_indices.intersection_update(
            structure.source_index
            for structure in phase_evidence
            if phase_partition_label(structure) == selected_phase
        )
    if selected_magnetic:
        selected_indices.intersection_update(
            structure.source_index
            for structure in magnetic_evidence
            if magnetic_partition_label(structure) == selected_magnetic
        )
    owner._selected_phase_indices = sorted(selected_indices)
    owner._selected_magnetic_indices = sorted(selected_indices)
    if selected_phase and not selected_magnetic:
        button_text = _tr("Show {count:,} {phase} structures").format(
            count=len(selected_indices),
            phase=owner._phase_display_name(selected_phase),
        )
    else:
        button_text = _tr("Show {count:,} matching structures").format(
            count=len(selected_indices)
        )
    owner._set_fitted_button_text(owner.composition_show_button, button_text)
    owner.composition_show_button.setEnabled(bool(selected_indices))


def apply_composition_target(owner: Any) -> None:
    """Compare the user's target composition specification against the dataset inventory."""
    _tr = resolve_tr(owner)
    inventory = owner._inventory()
    element = owner.target_element_selector.currentData()
    if inventory is None or not isinstance(element, str):
        owner.target_table.setRowCount(0)
        owner.target_chart.clear()
        owner.target_result_summary_label.setText(
            _tr("Load a dataset before comparing a target.")
        )
        return
    owner._target_configured = True
    owner._target_dataset_fingerprint = owner._dataset_state_key(owner._result)
    minimum = owner.target_minimum_spin.value() / 100.0
    maximum = owner.target_maximum_spin.value() / 100.0
    if maximum < minimum:
        minimum, maximum = maximum, minimum
    explicit_points = owner._parse_target_points()
    if explicit_points:
        points = explicit_points
        chart_target_points = explicit_points
        mode_summary = _tr(
            "Comparing {count} explicit {element} composition points."
        ).format(count=len(points), element=element)
    else:
        points = tuple(
            fraction
            for fraction, _ in owner._element_fraction_groups(inventory, element)
            if minimum - 1.0e-8 <= fraction <= maximum + 1.0e-8
        )
        chart_target_points = tuple(dict.fromkeys((minimum, maximum)))
        mode_summary = _tr(
            "No key points were entered. Showing {count} existing {element} fraction points "
            "inside the selected range. This is an inventory view and cannot reveal missing "
            "points between existing samples."
        ).format(count=len(points), element=element)
    owner.target_chart.set_plot(
        owner._composition_plot(element, target_points=chart_target_points)
    )
    if not points:
        owner.target_table.clearContents()
        owner.target_table.setRowCount(1)
        owner.target_table.setItem(
            0,
            0,
            QTableWidgetItem(f"{minimum:.2%}–{maximum:.2%}"),
        )
        owner.target_table.setItem(
            0, 2, QTableWidgetItem(_tr("No sample in range"))
        )
        owner.target_table.setItem(
            0, 1, QTableWidgetItem(_tr("All structures"))
        )
        owner.target_table.setItem(0, 3, QTableWidgetItem("0"))
        owner.target_table.setItem(0, 4, QTableWidgetItem("—"))
        owner.target_table.setItem(
            0, 5, QTableWidgetItem(_tr("Review nearby compositions"))
        )
        owner.target_result_summary_label.setText(mode_summary)
        owner._selected_target_indices = []
        owner.target_selection_label.clear()
        owner.target_show_button.setEnabled(False)
        return
    config_types = owner._parse_target_config_types()
    minimum_structure_count = (
        owner.target_minimum_count_spin.value()
        if owner.target_quantity_rule_check.isChecked()
        else None
    )
    target = CompositionTarget(
        element=element,
        minimum=minimum,
        maximum=maximum,
        key_points=points,
        minimum_structure_count=minimum_structure_count,
        config_types=config_types,
    )
    cells = compare_composition_target(inventory, target)
    status_counts = {
        status: sum(cell.status == status for cell in cells)
        for status in TargetSupportStatus
    }
    if minimum_structure_count is None:
        rule_summary = _tr(
            "Minimum support rule is off. Exact samples: {supported} · no matching sample: {missing} · metadata incomplete: {unknown}."
        ).format(
            supported=status_counts[TargetSupportStatus.SUPPORTED],
            missing=status_counts[TargetSupportStatus.NO_SAMPLE]
            + status_counts[TargetSupportStatus.NO_CONFIG_TYPE],
            unknown=status_counts[TargetSupportStatus.UNJUDGEABLE],
        )
    else:
        rule_summary = _tr(
            "Using your rule of at least {minimum:,} structures per point: met {supported} · below rule {thin} · no matching sample {missing} · cannot fully evaluate {unknown}."
        ).format(
            minimum=minimum_structure_count,
            supported=status_counts[TargetSupportStatus.SUPPORTED],
            thin=status_counts[TargetSupportStatus.THIN],
            missing=status_counts[TargetSupportStatus.NO_SAMPLE]
            + status_counts[TargetSupportStatus.NO_CONFIG_TYPE],
            unknown=status_counts[TargetSupportStatus.UNJUDGEABLE],
        )
    owner.target_result_summary_label.setText(mode_summary + " " + rule_summary)
    owner.target_table.clearContents()
    owner.target_table.setRowCount(len(cells))
    status_text = {
        TargetSupportStatus.SUPPORTED: (
            _tr("Meets your quantity rule")
            if minimum_structure_count is not None
            else _tr("Exact samples available")
        ),
        TargetSupportStatus.THIN: _tr("Below your quantity rule"),
        TargetSupportStatus.NO_SAMPLE: _tr("No exact composition sample"),
        TargetSupportStatus.NO_CONFIG_TYPE: _tr("No matching structure family"),
        TargetSupportStatus.UNJUDGEABLE: _tr(
            "Metadata incomplete; cannot fully evaluate"
        ),
    }
    for row, cell in enumerate(cells):
        owner.target_table.setItem(
            row, 0, QTableWidgetItem(f"{cell.target_fraction:.2%}")
        )
        owner.target_table.setItem(
            row, 1, QTableWidgetItem(cell.config_type or _tr("All structures"))
        )
        status_item = QTableWidgetItem(status_text[cell.status])
        if cell.missing_config_type_count:
            status_item.setToolTip(
                _tr(
                    "{count:,} structures at this composition have no usable config_type."
                ).format(count=cell.missing_config_type_count)
            )
        owner.target_table.setItem(row, 2, status_item)
        owner.target_table.setItem(
            row, 3, QTableWidgetItem(f"{cell.observed_count:,}")
        )
        nearest = (
            "—"
            if cell.nearest_fraction is None
            else f"{cell.nearest_fraction:.2%}"
        )
        owner.target_table.setItem(row, 4, QTableWidgetItem(nearest))
        action = {
            TargetSupportStatus.SUPPORTED: _tr("View structures"),
            TargetSupportStatus.THIN: _tr("Review sources before deciding"),
            TargetSupportStatus.NO_SAMPLE: _tr("Review nearby compositions"),
            TargetSupportStatus.NO_CONFIG_TYPE: _tr(
                "Review structure-family plan"
            ),
            TargetSupportStatus.UNJUDGEABLE: _tr("Inspect missing metadata"),
        }[cell.status]
        action_item = QTableWidgetItem(action)
        action_item.setData(Qt.ItemDataRole.UserRole, cell.structure_indices)
        owner.target_table.setItem(row, 5, action_item)
    if cells:
        owner.target_table.selectRow(0)
    owner._update_summary()


def update_model_scope_summary(owner: Any) -> None:
    """Update the model-comparison panel text from declared/present model elements."""
    _tr = resolve_tr(owner)
    local_overview = (
        owner._result.overview_metrics.get("local_chemistry", {})
        if owner._result is not None
        else {}
    )
    declared = tuple(
        str(element)
        for element in (
            local_overview.get("declared_model_elements", ())
            if isinstance(local_overview, Mapping)
            else ()
        )
    )
    analyzed = tuple(
        str(element)
        for element in (
            local_overview.get("analyzed_model_elements", ())
            if isinstance(local_overview, Mapping)
            else ()
        )
    )
    absent = tuple(
        str(element)
        for element in (
            local_overview.get("absent_model_elements", ())
            if isinstance(local_overview, Mapping)
            else ()
        )
    )
    if not declared:
        owner.model_empty_label.setText(
            _tr(
                "No independent model evidence is attached. There are no reference and prediction values "
                "that have passed structure mapping and unit checks. Show NEP predictions on the current "
                "training data may be used for error browsing, but are not automatically treated as "
                "independent model validation evidence."
            )
        )
        owner.model_empty_label.setToolTip("")
        return
    present_text = " · ".join(analyzed) or "—"
    if absent:
        owner.model_empty_label.setText(
            _tr(
                "The model declares {declared} elements; this dataset contains {present}: {elements}. "
                "The other {absent} model elements are absent, so their compositions and local environments "
                "cannot be audited here. Neighbor analysis computes only present elements. This is informational "
                "and may be intentional for a subsystem or universal model. Independent reference and prediction "
                "evidence has not been attached."
            ).format(
                declared=len(declared),
                present=len(analyzed),
                elements=present_text,
                absent=len(absent),
            )
        )
        owner.model_empty_label.setToolTip(
            _tr("Absent model elements: {elements}").format(
                elements=", ".join(absent)
            )
        )
        return
    owner.model_empty_label.setText(
        _tr(
            "All {count} model-declared elements occur in this dataset: {elements}. "
            "Independent reference and prediction evidence has not been attached."
        ).format(count=len(declared), elements=present_text)
    )
    owner.model_empty_label.setToolTip("")


def phase_evidence_status_text(owner: Any) -> str:
    """Return status prose for the structural-phase evidence check area."""
    _tr = resolve_tr(owner)
    if owner._result is None:
        return _tr("No audit result is loaded.")
    phase_inventory = owner._result.phase_inventory
    if phase_inventory is None:
        phase_meta = owner._result.overview_metrics.get("phase_inventory", {})
        if (
            isinstance(phase_meta, Mapping)
            and phase_meta.get("status") == "pending"
        ):
            return _tr(
                "Analyzing every structure in the audited scope. Results will appear automatically."
            )
        return _tr("Phase evidence is unavailable for the current data.")
    return _tr(
        "All {count:,} structures were analyzed. Structure labels summarize local geometry; "
        "they do not establish thermodynamic phase stability."
    ).format(count=phase_inventory.analyzed_structure_count)


def phase_evidence_plots(owner: Any) -> list[dict[str, Any]]:
    """Build categorical bar-chart payloads for structural-phase evidence."""
    _tr = resolve_tr(owner)
    if owner._result is None or owner._result.phase_inventory is None:
        return []
    structures = tuple(
        structure
        for point in owner._result.phase_inventory.composition_points
        for structure in point.structures
    )
    phase_order = PHASE_PARTITION_LABELS
    phase_groups = tuple(
        tuple(
            structure.source_index
            for structure in structures
            if phase_partition_label(structure) == label
        )
        for label in phase_order
    )
    phase_labels = tuple(
        label for label, indices in zip(phase_order, phase_groups) if indices
    )
    phase_groups = tuple(indices for indices in phase_groups if indices)
    confidence_order = ("strong", "mixed", "unresolved")
    confidence_groups = tuple(
        tuple(
            structure.source_index
            for structure in structures
            if structure.confidence_state == state
        )
        for state in confidence_order
    )
    confidence_labels = {
        "strong": _tr("Strong evidence"),
        "mixed": _tr("Mixed local structure"),
        "unresolved": _tr("Unresolved"),
    }
    return [
        {
            "kind": "categorical_bars",
            "id": "phase_evidence:structure_labels",
            "title": _tr("Structure-level phase labels"),
            "x_label": _tr("Structures"),
            "y_label": _tr("Phase label"),
            "series": (
                {
                    "labels": tuple(
                        owner._phase_display_name(label)
                        for label in phase_labels
                    ),
                    "bar_ids": phase_labels,
                    "counts": tuple(len(indices) for indices in phase_groups),
                    "structure_indices": phase_groups,
                },
            ),
        },
        {
            "kind": "categorical_bars",
            "id": "phase_evidence:confidence",
            "title": _tr("Phase-evidence confidence"),
            "x_label": _tr("Structures"),
            "y_label": _tr("Evidence state"),
            "series": (
                {
                    "labels": tuple(
                        confidence_labels[state] for state in confidence_order
                    ),
                    "bar_ids": confidence_order,
                    "counts": tuple(
                        len(indices) for indices in confidence_groups
                    ),
                    "structure_indices": confidence_groups,
                },
            ),
        },
    ]


def magnetic_evidence_status_text(owner: Any) -> str:
    """Return status prose for the magnetic-order evidence check area."""
    _tr = resolve_tr(owner)
    if owner._result is None:
        return _tr("No audit result is loaded.")
    inventory = owner._result.magnetic_inventory
    if inventory is None:
        meta = owner._result.overview_metrics.get("magnetic_inventory", {})
        if isinstance(meta, Mapping) and meta.get("status") == "pending":
            return _tr("Analyzing every structure carrying spin:R:3.")
        return _tr("Magnetic-order evidence is unavailable.")
    if inventory.analyzed_structure_count <= 0:
        return _tr(
            "No valid per-atom spin:R:3 field was found. mforce and force_mag are not spin states."
        )
    return _tr(
        "All {count:,} structures carrying spin:R:3 were analyzed; {missing:,} structures lack spin. "
        "Labels describe snapshot patterns, not thermodynamic magnetic stability."
    ).format(
        count=inventory.analyzed_structure_count,
        missing=inventory.missing_spin_count,
    )


def magnetic_evidence_plots(owner: Any) -> list[dict[str, Any]]:
    """Build frame-share stacked plots crossing structural phase and magnetic order."""
    _tr = resolve_tr(owner)
    if (
        owner._result is None
        or owner._result.inventory is None
        or owner._result.magnetic_inventory is None
    ):
        return []
    magnetic_structures = tuple(
        structure
        for point in owner._result.magnetic_inventory.composition_points
        for structure in point.structures
    )
    magnetic_by_index = {
        structure.source_index: magnetic_partition_label(structure)
        for structure in magnetic_structures
    }
    all_indices = tuple(
        sorted(
            {
                index
                for point in owner._result.inventory.composition_points
                for index in point.structure_indices
            }
        )
    )
    magnetic_by_index.update(
        (index, "no_spin")
        for index in all_indices
        if index not in magnetic_by_index
    )

    def ordered_present(values, preferred):
        present = set(values)
        return tuple(label for label in preferred if label in present) + tuple(
            sorted(present.difference(preferred))
        )

    def partition_plot(
        *,
        plot_id: str,
        title: str,
        row_by_index: Mapping[int, str],
        segment_by_index: Mapping[int, str],
        row_order: tuple[str, ...],
        segment_order: tuple[str, ...],
        row_display,
        segment_display,
        y_label: str,
    ) -> dict[str, Any] | None:
        row_ids = ordered_present(row_by_index.values(), row_order)
        segment_ids = ordered_present(segment_by_index.values(), segment_order)
        if not row_ids or not segment_ids:
            return None
        series = []
        for segment in segment_ids:
            groups = tuple(
                tuple(
                    index
                    for index in all_indices
                    if row_by_index.get(index) == row
                    and segment_by_index.get(index) == segment
                )
                for row in row_ids
            )
            if any(groups):
                series.append(
                    {
                        "id": segment,
                        "label": segment_display(segment),
                        "counts": tuple(len(group) for group in groups),
                        "structure_indices": groups,
                    }
                )
        if not series:
            return None
        return {
            "kind": "category_share_stacks",
            "id": plot_id,
            "title": title,
            "x_label": _tr("Share of structure frames"),
            "y_label": y_label,
            "row_ids": row_ids,
            "row_labels": tuple(row_display(row) for row in row_ids),
            "series": tuple(series),
        }

    plots: list[dict[str, Any]] = []
    phase_inventory = owner._result.phase_inventory
    if phase_inventory is not None:
        phase_by_index = {
            structure.source_index: phase_partition_label(structure)
            for point in phase_inventory.composition_points
            for structure in point.structures
        }
        phase_by_index.update(
            (index, "unresolved")
            for index in all_indices
            if index not in phase_by_index
        )
        phase_order = PHASE_PARTITION_LABELS
        phase_to_magnetic = partition_plot(
            plot_id="magnetic_evidence:phase_to_order",
            title=_tr("Magnetic types inside each structural phase"),
            row_by_index=phase_by_index,
            segment_by_index=magnetic_by_index,
            row_order=phase_order,
            segment_order=MAGNETIC_PARTITION_LABELS,
            row_display=owner._phase_display_name,
            segment_display=owner._magnetic_display_name,
            y_label=_tr("Structural phase"),
        )
        if phase_to_magnetic is not None:
            plots.append(phase_to_magnetic)
        magnetic_to_phase = partition_plot(
            plot_id="magnetic_evidence:order_to_phase",
            title=_tr("Structural phases inside each magnetic type"),
            row_by_index=magnetic_by_index,
            segment_by_index=phase_by_index,
            row_order=MAGNETIC_PARTITION_LABELS,
            segment_order=phase_order,
            row_display=owner._magnetic_display_name,
            segment_display=owner._phase_display_name,
            y_label=_tr("Magnetic type"),
        )
        if magnetic_to_phase is not None:
            plots.append(magnetic_to_phase)

    overall = partition_plot(
        plot_id="magnetic_evidence:overall",
        title=_tr("Magnetic-type shares in the audited dataset"),
        row_by_index={index: "all" for index in all_indices},
        segment_by_index=magnetic_by_index,
        row_order=("all",),
        segment_order=MAGNETIC_PARTITION_LABELS,
        row_display=lambda _label: _tr("All structures"),
        segment_display=owner._magnetic_display_name,
        y_label=_tr("Audited scope"),
    )
    if overall is not None:
        plots.append(overall)
    return plots


def sync_phase_dimension_item(owner: Any) -> None:
    """Create or update the phase-evidence entry in the dimension rail."""
    _tr = resolve_tr(owner)
    if not hasattr(owner, "dimension_list") or owner._result is None:
        return
    item = next(
        (
            owner.dimension_list.item(row)
            for row in range(owner.dimension_list.count())
            if owner.dimension_list.item(row).data(Qt.ItemDataRole.UserRole)
            == "phase_evidence"
        ),
        None,
    )
    if item is None:
        item = QListWidgetItem()
        item.setData(Qt.ItemDataRole.UserRole, "phase_evidence")
        owner.dimension_list.insertItem(1, item)
    phase_inventory = owner._result.phase_inventory
    phase_meta = owner._result.overview_metrics.get("phase_inventory", {})
    status = (
        phase_meta.get("status") if isinstance(phase_meta, Mapping) else None
    )
    if phase_inventory is not None:
        detail = _tr("Calculated · {count:,} structures").format(
            count=phase_inventory.analyzed_structure_count
        )
    elif status == "pending":
        detail = _tr("Calculating all structures")
    else:
        detail = _tr("Not calculated")
    item.setText(f"{owner._dimension_title('phase_evidence')}\n{detail}")
    item.setToolTip(owner._phase_evidence_status_text())


def sync_magnetic_dimension_item(owner: Any) -> None:
    """Create or update the magnetic-evidence entry in the dimension rail."""
    _tr = resolve_tr(owner)
    if not hasattr(owner, "dimension_list") or owner._result is None:
        return
    if (
        owner._result.magnetic_inventory is None
        and "magnetic_inventory" not in owner._result.overview_metrics
    ):
        return
    item = next(
        (
            owner.dimension_list.item(row)
            for row in range(owner.dimension_list.count())
            if owner.dimension_list.item(row).data(Qt.ItemDataRole.UserRole)
            == "magnetic_evidence"
        ),
        None,
    )
    if item is None:
        item = QListWidgetItem()
        item.setData(Qt.ItemDataRole.UserRole, "magnetic_evidence")
        owner.dimension_list.insertItem(2, item)
    inventory = owner._result.magnetic_inventory
    meta = owner._result.overview_metrics.get("magnetic_inventory", {})
    status = meta.get("status") if isinstance(meta, Mapping) else None
    if inventory is not None and inventory.analyzed_structure_count > 0:
        detail = _tr("Calculated · {count:,} spin structures").format(
            count=inventory.analyzed_structure_count
        )
    elif status == "pending":
        detail = _tr("Calculating all spin structures")
    elif status == "no-spin" or inventory is not None:
        detail = _tr("No spin:R:3 data")
    else:
        detail = _tr("Not calculated")
    item.setText(f"{owner._dimension_title('magnetic_evidence')}\n{detail}")
    item.setToolTip(owner._magnetic_evidence_status_text())
