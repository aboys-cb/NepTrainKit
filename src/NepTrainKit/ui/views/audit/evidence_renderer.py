#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Composition, phase, magnetic evidence, target comparison, and model scope renderers."""
from __future__ import annotations

import re
from collections.abc import Mapping
from html import escape
from typing import Any

import numpy as np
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
from NepTrainKit.core.audit.sro_inventory import (
    CHEMICAL_SRO_PARTITION_LABELS,
    chemical_sro_partition_label,
    summarize_chemical_sro_inventory,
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
    elements: tuple[str, ...],
    fractions: tuple[float, ...],
    *,
    primary_element: str | None = None,
    precision: int = 2,
) -> str:
    """Format a normalized composition point, optionally pinning ``primary_element`` first."""
    pairs = [
        (element, fraction)
        for element, fraction in zip(elements, fractions)
        if fraction > 1.0e-10
    ]
    if primary_element and primary_element in elements:
        idx = elements.index(primary_element)
        primary_val = fractions[idx] if idx < len(fractions) else 0.0
        rest = [(el, fr) for el, fr in pairs if el != primary_element]
        if primary_val > 1.0e-10 or not rest:
            pairs = [(primary_element, primary_val)] + rest
        else:
            pairs = rest
    prec = max(2, int(precision))
    populated = []
    for element, fraction in pairs:
        pct = f"{fraction * 100.0:.{prec}f}"
        if prec == 2:
            pct = pct.rstrip("0").rstrip(".")
        populated.append(f"{element} {pct}%")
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


def _parse_target_points_detailed(owner: Any) -> tuple[tuple[float, ...], list[str]]:
    """Parse percentage key points (accepting optional %/％) and collect invalid tokens."""
    values: list[float] = []
    invalid: list[str] = []
    raw_text = owner.target_points_edit.text().strip()
    if not raw_text:
        return (), []
    for raw_token in re.split(r"[,，;；\s]+", raw_text):
        token = raw_token.strip()
        if not token:
            continue
        cleaned = token.rstrip("%％").strip()
        try:
            value = float(cleaned) / 100.0
        except ValueError:
            invalid.append(token)
            continue
        if not (0.0 <= value <= 1.0):
            invalid.append(token)
            continue
        if not any(abs(value - existing) <= 1.0e-9 for existing in values):
            values.append(value)
    return tuple(sorted(values)), invalid


def parse_target_points(owner: Any) -> tuple[float, ...]:
    """Parse percentage key points from the target definition input."""
    values, _invalid = _parse_target_points_detailed(owner)
    return values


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


def chemical_sro_display_name(owner: Any, label: str) -> str:
    """Return the localized 1NN Warren-Cowley chemical SRO regime label."""
    _tr = resolve_tr(owner)
    return {
        "sro_ordered": _tr("Ordered (α₁ ≤ -0.10)"),
        "sro_random": _tr("Near-random (|α₁| < 0.10)"),
        "sro_clustered": _tr("Clustered (α₁ ≥ +0.10)"),
        "sro_single_element": _tr("Single-element"),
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
    elif mode == "chemical_sro" and owner._result is not None:
        sro_inventory = owner._result.chemical_sro_inventory
        if sro_inventory is not None:
            labels_by_index = {
                structure.source_index: chemical_sro_partition_label(structure)
                for point in sro_inventory.composition_points
                for structure in point.structures
            }
        ordered_labels = CHEMICAL_SRO_PARTITION_LABELS
        display_name = owner._chemical_sro_display_name
        title = _tr(
            "Sample counts by {element} concentration, colored by chemical SRO"
        ).format(element=element)
        plot_id = f"inventory:composition-chemical-sro:{element}"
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
                                label in {"no_spin", "sro_single_element"}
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


def ternary_composition_plot(owner: Any) -> dict[str, Any] | None:
    """Build a ternary Gibbs triangle payload for 3-element datasets."""
    _tr = resolve_tr(owner)
    inventory = owner._inventory()
    if inventory is None or len(inventory.elements) != 3 or not inventory.composition_points:
        return None
    el_a, el_b, el_c = inventory.elements
    points = tuple(
        {
            "label": composition_formula(inventory.elements, pt.fractions),
            "fractions": tuple(float(f) for f in pt.fractions[:3]),
            "count": int(pt.structure_count),
            "indices": tuple(int(i) for i in pt.structure_indices),
        }
        for pt in inventory.composition_points
    )
    return {
        "kind": "ternary_composition",
        "id": f"inventory:ternary:{el_a}-{el_b}-{el_c}",
        "title": _tr("Ternary composition space ({a}–{b}–{c})").format(
            a=el_a, b=el_b, c=el_c
        ),
        "elements": (el_a, el_b, el_c),
        "points": points,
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

    ternary_btn = getattr(owner, "composition_ternary_toggle", None)
    use_ternary = bool(
        ternary_btn is not None
        and ternary_btn.isChecked()
        and len(inventory.elements) == 3
    )
    if hasattr(owner, "composition_1d_controls"):
        owner.composition_1d_controls.setVisible(not use_ternary)
    owner.composition_element_selector.setVisible(not use_ternary)
    owner.composition_view_selector.setVisible(not use_ternary)
    if hasattr(owner, "target_drawer_toggle"):
        owner.target_drawer_toggle.setVisible(not use_ternary)
        if use_ternary and owner.target_drawer_toggle.isChecked():
            owner.target_drawer_toggle.setChecked(False)
    owner.composition_chart.setMinimumHeight(216 if use_ternary else 176)
    if use_ternary:
        owner.composition_phase_summary_label.hide()
        el_a, el_b, el_c = inventory.elements
        owner.composition_map_hint.setText(
            _tr(
                "{points} exact compositions in {a}–{b}–{c} ternary space. Dot size and color show frame count; click any point to inspect."
            ).format(points=len(inventory.composition_points), a=el_a, b=el_b, c=el_c)
        )
        owner.composition_chart.set_plot(ternary_composition_plot(owner))
        if refresh_table:
            owner._populate_composition_table(element)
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
    elif mode == "chemical_sro":
        owner.composition_phase_summary_label.setText(
            _tr(
                "Bar height is the sample count. Colored segments show 1NN Warren-Cowley chemical SRO regimes (ordered, near-random, clustered); single-element structures remain separate. Click a segment to open those structures."
            )
        )
        owner.composition_phase_summary_label.show()
    else:
        owner.composition_phase_summary_label.hide()
    owner.composition_map_hint.setText(hint)
    active_target_pts = (
        getattr(owner, "_active_target_points", ())
        if getattr(owner, "_active_target_element", "") == element
        else ()
    )
    owner.composition_chart.set_plot(
        owner._composition_plot(element, target_points=active_target_pts)
    )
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

    chemical_sro_rendered = False
    chemical_sro_inventory = owner._result.chemical_sro_inventory
    if chemical_sro_inventory is not None:
        chem_summary = summarize_chemical_sro_inventory(
            chemical_sro_inventory, allowed_keys
        )
        if chem_summary is not None:
            hetero_chemical = tuple(
                item for item in chem_summary.shell_chemical_pairs
                if item.element_a != item.element_b
            )
            if hetero_chemical:
                shell_chem_rows = "".join(
                    "<tr>"
                    f"<td style='padding:2px 10px 2px 0'><b>{item.shell}NN</b></td>"
                    f"<td style='padding:2px 10px 2px 0'><b>{escape(item.element_a)} → {escape(item.element_b)}</b></td>"
                    f"<td style='padding:2px 10px 2px 0'>α = {item.alpha:+.3f}</td>"
                    f"<td style='padding:2px 10px 2px 0'>P(B|A) {item.pair_probability:.2f} / c_B {item.concentration_b:.2f}</td>"
                    f"<td style='padding:2px 0'>{item.mean_distance:.2f} Å</td>"
                    "</tr>"
                    for item in hetero_chemical[:8]
                )
                sections.append(
                    _tr(
                        "<b>Shell-resolved chemical SRO (Warren-Cowley α)</b><br>{rows}"
                    ).format(rows=f"<table cellspacing='0'>{shell_chem_rows}</table>")
                )
                chemical_sro_rendered = True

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
            if magnetic.shell_magnetic_pairs:
                shell_mag_rows = "".join(
                    "<tr>"
                    f"<td style='padding:2px 10px 2px 0'><b>{item.shell}NN</b></td>"
                    f"<td style='padding:2px 10px 2px 0'><b>{escape(item.element_a)}–{escape(item.element_b)}</b></td>"
                    f"<td style='padding:2px 10px 2px 0'>{escape(owner._coupling_display_name(item.coupling_label))} ({item.correlation:+.2f})</td>"
                    f"<td style='padding:2px 10px 2px 0'>{escape(_tr('parallel'))} {item.parallel_fraction:.0%} / {escape(_tr('antiparallel'))} {item.antiparallel_fraction:.0%}</td>"
                    f"<td style='padding:2px 0'>{escape(_tr('chirality'))} {item.mean_chirality:.2f}</td>"
                    "</tr>"
                    for item in magnetic.shell_magnetic_pairs[:8]
                )
                sections.append(
                    _tr(
                        "<b>Shell-resolved magnetic SRO (1NN / 2NN)</b><br>{rows}"
                    ).format(rows=f"<table cellspacing='0'>{shell_mag_rows}</table>")
                )
            hetero_chemical = (
                ()
                if chemical_sro_rendered
                else tuple(
                    item for item in magnetic.shell_chemical_pairs
                    if item.element_a != item.element_b
                )
            )
            if hetero_chemical:
                shell_chem_rows = "".join(
                    "<tr>"
                    f"<td style='padding:2px 10px 2px 0'><b>{item.shell}NN</b></td>"
                    f"<td style='padding:2px 10px 2px 0'><b>{escape(item.element_a)} → {escape(item.element_b)}</b></td>"
                    f"<td style='padding:2px 10px 2px 0'>α = {item.alpha:+.3f}</td>"
                    f"<td style='padding:2px 10px 2px 0'>P(B|A) {item.pair_probability:.2f} / c_B {item.concentration_b:.2f}</td>"
                    f"<td style='padding:2px 0'>{item.mean_distance:.2f} Å</td>"
                    "</tr>"
                    for item in hetero_chemical[:8]
                )
                sections.append(
                    _tr(
                        "<b>Shell-resolved chemical SRO (Warren-Cowley α)</b><br>{rows}"
                    ).format(rows=f"<table cellspacing='0'>{shell_chem_rows}</table>")
                )
            if magnetic.chem_mag_coupling and (
                len(magnetic.element_summaries) > 1
                or any(item.unlike_neighbor_count > 0 for item in magnetic.chem_mag_coupling)
            ):
                coupling_rows = "".join(
                    "<tr>"
                    f"<td style='padding:2px 10px 2px 0'><b>{escape(item.element)}</b></td>"
                    f"<td style='padding:2px 10px 2px 0'>{escape(_tr('{count} unlike ({ligand})').format(count=item.unlike_neighbor_count, ligand=item.dominant_ligand) if item.dominant_ligand else _tr('{count} unlike').format(count=item.unlike_neighbor_count))}</td>"
                    f"<td style='padding:2px 10px 2px 0'>{item.atom_count:,} {escape(_tr('atoms'))}</td>"
                    f"<td style='padding:2px 10px 2px 0'>|m| = {item.mean_moment:.2f} ± {item.moment_std:.2f}</td>"
                    f"<td style='padding:2px 0'>{escape(_tr('local corr.'))} {item.mean_local_correlation:+.2f}</td>"
                    "</tr>"
                    for item in magnetic.chem_mag_coupling[:8]
                )
                sections.append(
                    _tr(
                        "<b>1NN chemical-environment magnetic coupling</b><br>{rows}"
                    ).format(rows=f"<table cellspacing='0'>{coupling_rows}</table>")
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
            formula = composition_formula(
                inventory.elements, point.fractions, primary_element=element
            )
            full_formula = composition_formula(
                inventory.elements, point.fractions, primary_element=element, precision=4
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
            count_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            table.setItem(row, 1, count_item)
            share_item = QTableWidgetItem(f"{point.share:.1%}")
            share_item.setData(Qt.ItemDataRole.UserRole, float(point.share))
            share_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            table.setItem(row, 2, share_item)
            atom_counts = (
                ", ".join(
                    _tr("{count} atoms × {structures:,}").format(
                        count=count, structures=structures
                    )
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
                f"{full_formula}\n"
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
        owner.target_table.setRowCount(0)
        owner.target_table.hide()
        owner.target_result_summary_label.setText(
            _tr("Invalid range: minimum ({min:.1%}) is greater than maximum ({max:.1%}).").format(
                min=minimum, max=maximum
            )
        )
        owner.target_result_summary_label.show()
        owner._selected_target_indices = []
        owner.target_selection_label.clear()
        owner.target_show_button.setEnabled(False)
        owner.target_show_button.hide()
        return
    explicit_points, invalid_tokens = _parse_target_points_detailed(owner)
    if invalid_tokens:
        owner.target_table.setRowCount(0)
        owner.target_table.hide()
        owner.target_result_summary_label.setText(
            _tr("Invalid target point(s): {tokens}. Enter percentages between 0 and 100.").format(
                tokens=", ".join(invalid_tokens)
            )
        )
        owner.target_result_summary_label.show()
        owner._selected_target_indices = []
        owner.target_selection_label.clear()
        owner.target_show_button.setEnabled(False)
        owner.target_show_button.hide()
        return
    out_of_range = tuple(
        p for p in explicit_points if p < minimum - 1.0e-8 or p > maximum + 1.0e-8
    )
    if out_of_range:
        owner.target_table.setRowCount(0)
        owner.target_table.hide()
        owner.target_result_summary_label.setText(
            _tr("Key point(s) {pts} fall outside the selected range {min:.1%}–{max:.1%}.").format(
                pts=", ".join(f"{p:.1%}" for p in out_of_range),
                min=minimum,
                max=maximum,
            )
        )
        owner.target_result_summary_label.show()
        owner._selected_target_indices = []
        owner.target_selection_label.clear()
        owner.target_show_button.setEnabled(False)
        owner.target_show_button.hide()
        return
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
            "No key points entered. Showing {count} existing {element} points in range."
        ).format(count=len(points), element=element)
    # Sync composition chart to target element and overlay target guides directly!
    owner._active_target_element = element
    owner._active_target_points = chart_target_points
    if hasattr(owner, "composition_element_selector"):
        comp_idx = owner.composition_element_selector.findData(element)
        if comp_idx >= 0 and owner.composition_element_selector.currentData() != element:
            owner.composition_element_selector.blockSignals(True)
            owner.composition_element_selector.setCurrentIndex(comp_idx)
            owner.composition_element_selector.blockSignals(False)
            owner._populate_composition_table(element)
    if hasattr(owner, "composition_chart"):
        owner.composition_chart.set_plot(
            owner._composition_plot(element, target_points=chart_target_points)
        )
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
        owner.target_table.show()
        owner.target_result_summary_label.setText(mode_summary)
        owner.target_result_summary_label.show()
        owner._selected_target_indices = []
        owner.target_selection_label.clear()
        owner.target_show_button.setEnabled(False)
        owner.target_show_button.show()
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
    owner.target_result_summary_label.show()
    owner.target_table.show()
    owner.target_show_button.show()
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


def _property_error_stats_by_sid(
    result_data: Any,
    prop_name: str,
    scope_indices: np.ndarray | None,
) -> tuple[dict[int, tuple[float, float, int]], tuple[float, float] | None]:
    """Return ``(per_sid_abs_sq_count, overall_mae_rmse)`` in meV units (always from raw vectors)."""
    sub = None
    if prop_name == "force":
        candidate = getattr(result_data, "_force_vector_dataset", None)
        if candidate is not None and int(getattr(candidate, "cols", 0) or 0) > 0:
            sub = candidate
    elif prop_name == "mforce":
        for attr in (
            "_spin_force_vector_dataset",
            "_mforce_vector_dataset",
            "spin_force",
            "mforce",
        ):
            candidate = getattr(result_data, attr, None)
            if candidate is not None and int(getattr(candidate, "cols", 0) or 0) > 0:
                sub = candidate
                break
    if sub is None and prop_name != "mforce":
        sub = getattr(result_data, prop_name, None)
    if sub is None:
        return {}, None
    cols = int(getattr(sub, "cols", 0) or 0)
    if cols <= 0 or getattr(sub, "prediction_only", False):
        return {}, None
    try:
        rows = np.asarray(sub.now_data, dtype=np.float64)
        sids = np.asarray(sub.group_array.now_data, dtype=np.int64).reshape(-1)
    except Exception:
        return {}, None
    if rows.ndim != 2 or rows.size == 0 or sids.size == 0:
        return {}, None
    limit = min(rows.shape[0], sids.shape[0])
    rows = rows[:limit]
    sids = sids[:limit]
    if scope_indices is not None:
        if scope_indices.size == 0:
            return {}, None
        in_scope = np.isin(sids, scope_indices)
        if not np.any(in_scope):
            return {}, None
        rows = rows[in_scope]
        sids = sids[in_scope]
    try:
        ref = np.asarray(rows[:, sub.x_cols], dtype=np.float64)
        pred = np.asarray(rows[:, sub.y_cols], dtype=np.float64)
    except Exception:
        return {}, None
    if ref.ndim == 1:
        ref = ref.reshape(-1, 1)
    if pred.ndim == 1:
        pred = pred.reshape(-1, 1)
    if ref.shape != pred.shape or ref.size == 0:
        return {}, None
    valid = np.isfinite(ref) & np.isfinite(pred)
    if not np.any(valid):
        return {}, None
    diff = np.where(valid, pred - ref, 0.0)
    abs_row = np.sum(np.abs(diff), axis=1)
    sq_row = np.sum(diff * diff, axis=1)
    cnt_row = np.sum(valid, axis=1)

    total_count = int(np.sum(cnt_row))
    if total_count <= 0:
        return {}, None
    scale = 1000.0
    overall = (
        float(np.sum(abs_row) / total_count) * scale,
        float(np.sqrt(np.sum(sq_row) / total_count)) * scale,
    )

    unique_sids, inverse = np.unique(sids, return_inverse=True)
    abs_by_u = np.bincount(inverse, weights=abs_row, minlength=unique_sids.size)
    sq_by_u = np.bincount(inverse, weights=sq_row, minlength=unique_sids.size)
    cnt_by_u = np.bincount(inverse, weights=cnt_row, minlength=unique_sids.size)
    per_sid = {
        int(sid): (float(a), float(q), int(c))
        for sid, a, q, c in zip(unique_sids.tolist(), abs_by_u.tolist(), sq_by_u.tolist(), cnt_by_u.tolist())
        if int(c) > 0
    }
    return per_sid, overall


def per_sid_model_errors(
    result_data: Any,
    audit_result: Any,
) -> tuple[
    dict[str, dict[int, tuple[float, float, int]]],
    dict[str, tuple[float, float] | None],
    int,
] | None:
    """Compute per-structure raw-vector error accumulators for E, F, V, and Fm."""
    if result_data is None:
        return None
    scope_indices: np.ndarray | None = None
    scope = getattr(audit_result, "scope", None) if audit_result is not None else None
    if scope is not None and getattr(scope, "indices", None) is not None:
        scope_indices = np.asarray(scope.indices, dtype=np.int64).reshape(-1)
    else:
        structure = getattr(result_data, "structure", None)
        raw_now = getattr(structure, "now_indices", None)
        if raw_now is not None:
            scope_indices = np.asarray(raw_now, dtype=np.int64).reshape(-1)

    per_prop_sid: dict[str, dict[int, tuple[float, float, int]]] = {}
    overall: dict[str, tuple[float, float] | None] = {}
    for prop in ("energy", "force", "virial", "mforce"):
        by_sid, ov = _property_error_stats_by_sid(result_data, prop, scope_indices)
        per_prop_sid[prop] = by_sid
        overall[prop] = ov

    if not any(overall.values()):
        return None
    evaluated_count = len(
        set(per_prop_sid["energy"])
        | set(per_prop_sid["force"])
        | set(per_prop_sid["virial"])
        | set(per_prop_sid["mforce"])
    )
    return per_prop_sid, overall, evaluated_count


def _aggregate_group_mae_rmse(
    per_sid: Mapping[int, tuple[float, float, int]],
    indices: tuple[int, ...],
    *,
    scale: float = 1000.0,
) -> tuple[float, float] | None:
    total_abs = 0.0
    total_sq = 0.0
    total_cnt = 0
    for idx in indices:
        entry = per_sid.get(int(idx))
        if entry is None:
            continue
        total_abs += entry[0]
        total_sq += entry[1]
        total_cnt += entry[2]
    if total_cnt <= 0:
        return None
    return (
        (total_abs / total_cnt) * scale,
        float(np.sqrt(total_sq / total_cnt)) * scale,
    )


def compute_live_model_error_breakdown(
    result_data: Any,
    audit_result: Any,
    *,
    group_by: str = "config_type",
) -> dict[str, Any] | None:
    """Compute overall and per-group MAE/RMSE from live ``ResultData`` predictions."""
    if result_data is None:
        return None
    scope_indices: np.ndarray | None = None
    scope = getattr(audit_result, "scope", None) if audit_result is not None else None
    if scope is not None and getattr(scope, "indices", None) is not None:
        scope_indices = np.asarray(scope.indices, dtype=np.int64).reshape(-1)
    else:
        structure = getattr(result_data, "structure", None)
        raw_now = getattr(structure, "now_indices", None)
        if raw_now is not None:
            scope_indices = np.asarray(raw_now, dtype=np.int64).reshape(-1)

    per_prop_sid: dict[str, dict[int, tuple[float, float, int]]] = {}
    overall: dict[str, tuple[float, float] | None] = {}
    for prop in ("energy", "force", "virial"):
        by_sid, ov = _property_error_stats_by_sid(result_data, prop, scope_indices)
        per_prop_sid[prop] = by_sid
        overall[prop] = ov

    if not any(overall.values()):
        return None

    evaluated_sids = sorted(
        set(per_prop_sid["energy"])
        | set(per_prop_sid["force"])
        | set(per_prop_sid["virial"])
    )
    all_structures = getattr(getattr(result_data, "structure", None), "all_data", ())
    groups: dict[Any, tuple[str, list[int]]] = {}
    inventory = getattr(audit_result, "inventory", None) if audit_result is not None else None
    if group_by == "composition" and inventory is not None:
        eval_set = set(evaluated_sids)
        active_points = [
            (point, [int(i) for i in point.structure_indices if int(i) in eval_set])
            for point in inventory.composition_points
        ]
        active_points = [(pt, m) for pt, m in active_points if m]
        # Disambiguate distinct reduced_counts whose 2-decimal percentages collide (e.g. Fe200Ni vs Fe201Ni).
        label_counts: dict[str, int] = {}
        for pt, _m in active_points:
            lbl = composition_formula(inventory.elements, pt.fractions)
            label_counts[lbl] = label_counts.get(lbl, 0) + 1
        for pt, matched in active_points:
            base_lbl = composition_formula(inventory.elements, pt.fractions)
            if label_counts.get(base_lbl, 0) > 1:
                stoich = "".join(
                    f"{el}{'' if cnt == 1 else cnt}"
                    for el, cnt in zip(inventory.elements, pt.reduced_counts)
                    if int(cnt) > 0
                )
                label = f"{composition_formula(inventory.elements, pt.fractions, precision=4)} ({stoich})"
            else:
                label = base_lbl
            key = tuple(int(c) for c in pt.reduced_counts)
            if key not in groups:
                groups[key] = (label, [])
            groups[key][1].extend(matched)
    elif group_by == "composition":
        for sid in evaluated_sids:
            if 0 <= sid < len(all_structures):
                label = str(getattr(all_structures[sid], "formula", "") or "—")
            else:
                label = "—"
            if label not in groups:
                groups[label] = (label, [])
            groups[label][1].append(sid)
    else:
        for sid in evaluated_sids:
            if 0 <= sid < len(all_structures):
                tag = str(getattr(all_structures[sid], "tag", "") or "").strip()
            else:
                tag = ""
            label = tag or _tr("Not labeled")
            if label not in groups:
                groups[label] = (label, [])
            groups[label][1].append(sid)

    rows = []
    for _key, (label, idxs) in groups.items():
        clean = tuple(sorted(set(idxs)))
        e_metrics = _aggregate_group_mae_rmse(per_prop_sid["energy"], clean)
        f_metrics = _aggregate_group_mae_rmse(per_prop_sid["force"], clean)
        v_metrics = _aggregate_group_mae_rmse(per_prop_sid["virial"], clean)
        rows.append(
            {
                "label": label,
                "count": len(clean),
                "structure_indices": clean,
                "energy": e_metrics,
                "force": f_metrics,
                "virial": v_metrics,
            }
        )
    rows.sort(
        key=lambda item: (
            -(item["force"][1] if item["force"] is not None else -1.0),
            -(item["energy"][1] if item["energy"] is not None else -1.0),
            -(item["virial"][1] if item["virial"] is not None else -1.0),
            -item["count"],
            item["label"],
        )
    )
    return {
        "evaluated_count": len(evaluated_sids),
        "overall": overall,
        "rows": rows,
        "group_by": group_by,
    }


def _format_mae_rmse_cell(metrics: tuple[float, float] | None) -> str:
    if metrics is None:
        return "—"
    return f"{metrics[0]:.2f} / {metrics[1]:.2f}"


def update_model_scope_summary(owner: Any, _index: int = -1) -> None:
    """Update the model-comparison panel with element scope and live error breakdown."""
    del _index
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
    group_selector = getattr(owner, "model_group_selector", None)
    error_table = getattr(owner, "model_error_table", None)
    group_by = (
        str(group_selector.currentData() or "config_type")
        if group_selector is not None
        else "config_type"
    )
    breakdown = compute_live_model_error_breakdown(
        getattr(owner, "_result_data", None),
        owner._result,
        group_by=group_by,
    )

    if hasattr(owner, "model_badge_label"):
        if declared:
            owner.model_badge_label.setText(
                _tr("Model: {present}/{declared} elements").format(
                    present=len(analyzed), declared=len(declared)
                )
            )
            tip = _tr("Present: {present}").format(
                present=", ".join(analyzed) or "—"
            )
            if absent:
                tip += "\n" + _tr("Absent model elements: {elements}").format(
                    elements=", ".join(absent)
                )
            owner.model_badge_label.setToolTip(tip)
            owner.model_badge_label.show()
        else:
            owner.model_badge_label.hide()

    def _set_model_panel_compact(compact: bool) -> None:
        if not hasattr(owner, "model_panel"):
            return
        owner.model_panel.setProperty("compact", compact)
        if hasattr(owner, "model_header_widget"):
            owner.model_header_widget.setVisible(not compact)
        if hasattr(owner, "_model_panel_layout"):
            if compact:
                owner._model_panel_layout.setContentsMargins(12, 7, 12, 7)
            else:
                owner._model_panel_layout.setContentsMargins(14, 10, 14, 10)
        owner.model_panel.style().unpolish(owner.model_panel)
        owner.model_panel.style().polish(owner.model_panel)

    if breakdown is None:
        _set_model_panel_compact(True)
        if group_selector is not None:
            group_selector.hide()
        if error_table is not None:
            error_table.setRowCount(0)
            error_table.hide()
        if hasattr(owner, "_populate_config_overview_table"):
            owner._populate_config_overview_table()
        if not declared:
            owner.model_empty_label.setText(
                _tr(
                    "No active predictions attached yet. Run predictions in Dataset Display to browse errors by group here."
                )
            )
            owner.model_empty_label.setToolTip("")
            return
        present_text = " · ".join(analyzed) or "—"
        if absent:
            owner.model_empty_label.setText(
                _tr(
                    "Model covers {present}/{declared} dataset elements ({elements}); {absent} model elements are not in this dataset. "
                    "Run predictions in Dataset Display to view group errors."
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
                "All {count} model elements are present ({elements}). Run predictions in Dataset Display to view group errors."
            ).format(count=len(declared), elements=present_text)
        )
        owner.model_empty_label.setToolTip("")
        return

    _set_model_panel_compact(False)
    overall = breakdown["overall"]
    summary_parts: list[str] = []
    if overall.get("energy") is not None:
        e_mae, e_rmse = overall["energy"]
        summary_parts.append(f"E MAE {e_mae:.2f} / RMSE {e_rmse:.2f} meV/atom")
    if overall.get("force") is not None:
        f_mae, f_rmse = overall["force"]
        summary_parts.append(f"F MAE {f_mae:.2f} / RMSE {f_rmse:.2f} meV/Å")
    if overall.get("virial") is not None:
        v_mae, v_rmse = overall["virial"]
        summary_parts.append(f"V MAE {v_mae:.2f} / RMSE {v_rmse:.2f} meV/atom")

    translate = resolve_tr(owner)
    lines: list[str] = []
    if declared:
        present_text = " · ".join(analyzed) or "—"
        if absent:
            lines.append(
                translate(
                    "Model declares {declared} elements ({present} present: {elements}; {absent} absent)."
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
        else:
            lines.append(
                translate(
                    "All {count} model-declared elements occur in this dataset: {elements}."
                ).format(count=len(declared), elements=present_text)
            )
            owner.model_empty_label.setToolTip("")
    else:
        owner.model_empty_label.setToolTip("")

    lines.append(
        translate(
            "Active model predictions across {count:,} structures ({metrics}). "
            "Double-click a group row to inspect those structures in Dataset Display."
        ).format(
            count=breakdown["evaluated_count"],
            metrics=" · ".join(summary_parts),
        )
    )
    owner.model_empty_label.setText("\n".join(lines))

    if group_selector is not None:
        group_selector.show()
    if error_table is not None:
        rows = breakdown["rows"]
        error_table.blockSignals(True)
        error_table.setUpdatesEnabled(False)
        try:
            error_table.clearContents()
            error_table.setRowCount(len(rows))
            for row_idx, item in enumerate(rows):
                label_item = QTableWidgetItem(item["label"])
                label_item.setData(Qt.ItemDataRole.UserRole, item["structure_indices"])
                label_item.setToolTip(item["label"])
                count_item = QTableWidgetItem(f"{item['count']:,}")
                count_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                e_item = QTableWidgetItem(_format_mae_rmse_cell(item["energy"]))
                e_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                f_item = QTableWidgetItem(_format_mae_rmse_cell(item["force"]))
                f_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                v_item = QTableWidgetItem(_format_mae_rmse_cell(item["virial"]))
                v_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                error_table.setItem(row_idx, 0, label_item)
                error_table.setItem(row_idx, 1, count_item)
                error_table.setItem(row_idx, 2, e_item)
                error_table.setItem(row_idx, 3, f_item)
                error_table.setItem(row_idx, 4, v_item)
        finally:
            error_table.setUpdatesEnabled(True)
            error_table.blockSignals(False)
        error_table.show()
    if hasattr(owner, "_populate_config_overview_table"):
        owner._populate_config_overview_table()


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


def _cached_magnetic_summary(owner: Any, mag_inv: Any) -> Any:
    if mag_inv is None:
        return None
    cache = getattr(owner, "_audit_summary_cache", None)
    if not isinstance(cache, dict):
        cache = {}
        owner._audit_summary_cache = cache
    key = ("magnetic", id(mag_inv))
    if key not in cache:
        cache[key] = summarize_magnetic_inventory(mag_inv)
    return cache[key]


def _cached_chemical_sro_summary(owner: Any, chem_inv: Any) -> Any:
    if chem_inv is None:
        return None
    cache = getattr(owner, "_audit_summary_cache", None)
    if not isinstance(cache, dict):
        cache = {}
        owner._audit_summary_cache = cache
    key = ("chemical_sro", id(chem_inv))
    if key not in cache:
        cache[key] = summarize_chemical_sro_inventory(chem_inv)
    return cache[key]


def phase_evidence_plots(owner: Any) -> list[dict[str, Any]]:
    """Build clickable phase-breakdown and Formula × Phase stacked charts in O(N)."""
    _tr = resolve_tr(owner)
    if owner._result is None or owner._result.phase_inventory is None:
        return []
    phase_buckets: dict[str, list[int]] = {}
    phase_by_idx: dict[int, str] = {}
    for point in owner._result.phase_inventory.composition_points:
        for structure in point.structures:
            sid = int(structure.source_index)
            label = phase_partition_label(structure)
            phase_by_idx[sid] = label
            phase_buckets.setdefault(label, []).append(sid)

    phase_labels = tuple(
        label for label in PHASE_PARTITION_LABELS if phase_buckets.get(label)
    )
    phase_groups = tuple(tuple(phase_buckets[label]) for label in phase_labels)

    plots: list[dict[str, Any]] = [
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
        }
    ]

    # Formula × Phase breakdown when >= 2 chemical formulas exist (single O(N) pass)
    inventory = owner._inventory()
    telemetry = getattr(owner._result, "physics_telemetry", None)
    formula_by_idx: dict[int, str] = {}
    if telemetry is not None and telemetry.indices:
        for sid, form in zip(telemetry.indices, telemetry.formulas):
            formula_by_idx[int(sid)] = str(form or "—")
    elif inventory is not None:
        for pt in inventory.composition_points:
            stoich = "".join(
                f"{el}{'' if int(c) == 1 else int(c)}"
                for el, c in zip(inventory.elements, pt.reduced_counts)
                if int(c) > 0
            ) or "—"
            for sid in pt.structure_indices:
                formula_by_idx[int(sid)] = stoich

    formula_counts: dict[str, int] = {}
    pair_buckets: dict[tuple[str, str], list[int]] = {}
    for sid, pl in phase_by_idx.items():
        form = formula_by_idx.get(sid, "—")
        formula_counts[form] = formula_counts.get(form, 0) + 1
        pair_buckets.setdefault((pl, form), []).append(sid)

    ranked_formulas = [
        form for form, _cnt in sorted(formula_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:16]
    ]
    if len(ranked_formulas) >= 2 and phase_labels:
        series = []
        for p_label in phase_labels:
            groups = tuple(
                tuple(sorted(pair_buckets.get((p_label, form), ())))
                for form in ranked_formulas
            )
            if any(groups):
                series.append(
                    {
                        "id": p_label,
                        "label": owner._phase_display_name(p_label),
                        "counts": tuple(len(g) for g in groups),
                        "structure_indices": groups,
                    }
                )
        if series:
            plots.append(
                {
                    "kind": "category_share_stacks",
                    "id": "phase_evidence:formula_to_phase",
                    "title": _tr("Crystal phases by chemical formula"),
                    "x_label": _tr("Share of structure frames"),
                    "y_label": _tr("Formula"),
                    "row_ids": tuple(ranked_formulas),
                    "row_labels": tuple(
                        f"{form} ({formula_counts[form]:,})" for form in ranked_formulas
                    ),
                    "series": tuple(series),
                }
            )

    # Config_type × Phase breakdown when >= 2 Config_types exist (hugely useful for single-element sets too!)
    cfg_by_idx: dict[int, str] = {}
    if telemetry is not None and telemetry.indices:
        for sid, cfg in zip(telemetry.indices, telemetry.config_types):
            cfg_by_idx[int(sid)] = str(cfg or "").strip() or _tr("(unlabeled)")
    elif inventory is not None:
        for pt in inventory.composition_points:
            for cfg_name, idxs in pt.config_type_indices:
                label = str(cfg_name or "").strip() or _tr("(unlabeled)")
                for sid in idxs:
                    cfg_by_idx[int(sid)] = label
    if cfg_by_idx and phase_labels:
        cfg_counts: dict[str, int] = {}
        cfg_pair_buckets: dict[tuple[str, str], list[int]] = {}
        for sid, pl in phase_by_idx.items():
            cfg = cfg_by_idx.get(sid, _tr("(unlabeled)"))
            cfg_counts[cfg] = cfg_counts.get(cfg, 0) + 1
            cfg_pair_buckets.setdefault((pl, cfg), []).append(sid)
        ranked_cfgs = [
            cfg for cfg, _cnt in sorted(cfg_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:16]
        ]
        if len(ranked_cfgs) >= 2:
            cfg_series = []
            for p_label in phase_labels:
                groups = tuple(
                    tuple(sorted(cfg_pair_buckets.get((p_label, cfg), ())))
                    for cfg in ranked_cfgs
                )
                if any(groups):
                    cfg_series.append(
                        {
                            "id": p_label,
                            "label": owner._phase_display_name(p_label),
                            "counts": tuple(len(g) for g in groups),
                            "structure_indices": groups,
                        }
                    )
            if cfg_series:
                plots.append(
                    {
                        "kind": "category_share_stacks",
                        "id": "phase_evidence:config_to_phase",
                        "title": _tr("Crystal phases by Config_type"),
                        "x_label": _tr("Share of structure frames"),
                        "y_label": _tr("Config_type"),
                        "row_ids": tuple(ranked_cfgs),
                        "row_labels": tuple(
                            f"{cfg} ({cfg_counts[cfg]:,})" for cfg in ranked_cfgs
                        ),
                        "series": tuple(cfg_series),
                    }
                )
    return plots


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
        buckets: dict[tuple[str, str], list[int]] = {}
        for index in all_indices:
            r_val = row_by_index.get(index)
            s_val = segment_by_index.get(index)
            if r_val is not None and s_val is not None:
                buckets.setdefault((r_val, s_val), []).append(index)
        series = []
        for segment in segment_ids:
            groups = tuple(
                tuple(buckets.get((row, segment), ()))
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

    summary = _cached_magnetic_summary(owner, owner._result.magnetic_inventory)
    if (
        summary is not None
        and len(summary.chem_mag_coupling) >= 2
        and any(item.unlike_neighbor_count > 0 for item in summary.chem_mag_coupling)
    ):
        bin_indices: dict[tuple[str, int, str], list[int]] = {}
        for structure in magnetic_structures:
            for item in structure.chem_mag_coupling:
                key = (item.element, item.unlike_neighbor_count, item.dominant_ligand)
                bin_indices.setdefault(key, []).append(structure.source_index)
        labels: list[str] = []
        bar_ids: list[str] = []
        counts: list[int] = []
        groups: list[tuple[int, ...]] = []
        for item in summary.chem_mag_coupling:
            key = (item.element, item.unlike_neighbor_count, item.dominant_ligand)
            matched = tuple(sorted(set(bin_indices.get(key, ()))))
            if not matched:
                continue
            env_label = (
                f"{item.element} · {item.unlike_neighbor_count} ({item.dominant_ligand})"
                if item.dominant_ligand
                else f"{item.element} · {item.unlike_neighbor_count}"
            )
            labels.append(env_label)
            bar_ids.append(f"{item.element}:{item.unlike_neighbor_count}:{item.dominant_ligand}")
            counts.append(int(item.atom_count))
            groups.append(matched)
        if len(counts) >= 2:
            plots.append(
                {
                    "kind": "categorical_bars",
                    "id": "magnetic_evidence:chem_mag_coupling",
                    "title": _tr("1NN chemical-environment magnetic coupling (atom counts)"),
                    "x_label": _tr("Atom environments"),
                    "y_label": _tr("Chemical environment (element · unlike 1NN)"),
                    "series": (
                        {
                            "id": "chem_mag_coupling",
                            "labels": tuple(labels),
                            "bar_ids": tuple(bar_ids),
                            "counts": tuple(counts),
                            "structure_indices": tuple(groups),
                        },
                    ),
                }
            )
    return plots


def _chemical_sro_source(
    owner: Any,
) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
    """Return ``(summary_pairs, structures)`` preferring standalone chemical SRO."""
    if owner._result is None:
        return (), ()
    chem_inv = owner._result.chemical_sro_inventory
    if chem_inv is not None:
        chem_summary = _cached_chemical_sro_summary(owner, chem_inv)
        if chem_summary is not None:
            hetero = tuple(
                item for item in chem_summary.shell_chemical_pairs
                if item.element_a != item.element_b
            )
            if hetero:
                structures = tuple(
                    structure
                    for point in chem_inv.composition_points
                    for structure in point.structures
                )
                return hetero, structures
    mag_inv = owner._result.magnetic_inventory
    if mag_inv is not None:
        mag_summary = _cached_magnetic_summary(owner, mag_inv)
        if mag_summary is not None:
            hetero = tuple(
                item for item in mag_summary.shell_chemical_pairs
                if item.element_a != item.element_b
            )
            if hetero:
                structures = tuple(
                    structure
                    for point in mag_inv.composition_points
                    for structure in point.structures
                )
                return hetero, structures
    return (), ()


def _magnetic_sro_modes(
    owner: Any,
    *,
    chemical_only: bool = False,
) -> list[tuple[str, str]]:
    _tr = resolve_tr(owner)
    if owner._result is None:
        return []
    chem_pairs, _ = _chemical_sro_source(owner)
    if chemical_only:
        return (
            [("chemical_sro", _tr("Chemical SRO (Warren-Cowley α)"))]
            if chem_pairs
            else []
        )
    modes: list[tuple[str, str]] = []
    mag_inv = owner._result.magnetic_inventory
    summary = _cached_magnetic_summary(owner, mag_inv)
    if summary is not None and summary.shell_magnetic_pairs:
        modes.append(("magnetic_sro", _tr("Shell magnetic SRO (1NN / 2NN)")))
    if chem_pairs:
        modes.append(("chemical_sro", _tr("Chemical SRO (Warren-Cowley α)")))
    if summary is not None and summary.chem_mag_coupling and (
        len(summary.element_summaries) > 1
        or any(item.unlike_neighbor_count > 0 for item in summary.chem_mag_coupling)
    ):
        modes.append(("chem_mag_coupling", _tr("1NN chemical-magnetic coupling")))
    return modes


def update_magnetic_sro_panel(
    owner: Any,
    *,
    visible: bool,
    chemical_only: bool = False,
) -> None:
    """Sync visibility and mode selector for the magnetic or chemical SRO panel."""
    if not hasattr(owner, "sro_evidence_panel"):
        return
    if not visible:
        owner.sro_evidence_panel.hide()
        if hasattr(owner, "evidence_lower_box"):
            owner.evidence_lower_box.setVisible(
                (hasattr(owner, "ward_table") and not owner.ward_table.isHidden())
                or (
                    hasattr(owner, "evidence_detail_panel")
                    and not owner.evidence_detail_panel.isHidden()
                )
            )
        return
    modes = _magnetic_sro_modes(owner, chemical_only=chemical_only)
    if not modes:
        owner.sro_evidence_table.setRowCount(0)
        owner.sro_evidence_panel.hide()
        if hasattr(owner, "evidence_lower_box"):
            owner.evidence_lower_box.setVisible(
                (hasattr(owner, "ward_table") and not owner.ward_table.isHidden())
                or (
                    hasattr(owner, "evidence_detail_panel")
                    and not owner.evidence_detail_panel.isHidden()
                )
            )
        return
    previous = owner.sro_mode_selector.currentData()
    owner.sro_mode_selector.blockSignals(True)
    owner.sro_mode_selector.clear()
    for mode_id, label in modes:
        owner.sro_mode_selector.addItem(label, userData=mode_id)
    target = owner.sro_mode_selector.findData(previous)
    owner.sro_mode_selector.setCurrentIndex(target if target >= 0 else 0)
    owner.sro_mode_selector.blockSignals(False)
    owner.sro_mode_selector.setVisible(len(modes) > 1)
    owner.sro_evidence_panel.show()
    if hasattr(owner, "evidence_lower_box"):
        owner.evidence_lower_box.show()
    active_mode = owner.sro_mode_selector.currentData() or "magnetic_sro"
    cache_key = (id(owner._result), bool(chemical_only), active_mode)
    if (
        getattr(owner, "_sro_table_cache_key", None) == cache_key
        and owner.sro_evidence_table.rowCount() > 0
    ):
        owner.sro_evidence_table.blockSignals(True)
        owner.sro_evidence_table.clearSelection()
        owner.sro_evidence_table.setCurrentCell(-1, -1)
        owner.sro_evidence_table.blockSignals(False)
        return
    refresh_magnetic_sro_table(owner)
    owner._sro_table_cache_key = cache_key


def refresh_magnetic_sro_table(owner: Any) -> None:
    """Populate the active shell SRO or chem-mag coupling table with drilldown links."""
    _tr = resolve_tr(owner)
    if not hasattr(owner, "sro_evidence_table"):
        return
    table = owner.sro_evidence_table
    # Always invalidate previous selection when switching SRO modes so stale structures are never emitted.
    owner._selected_chart_indices = []
    if hasattr(owner, "chart_selection_label"):
        owner.chart_selection_label.clear()
    if hasattr(owner, "chart_send_button"):
        owner.chart_send_button.setEnabled(False)
    if owner._result is None:
        table.clearSelection()
        table.setRowCount(0)
        return
    mode = owner.sro_mode_selector.currentData() or "magnetic_sro"
    if hasattr(owner, "sro_evidence_title"):
        mode_titles = {
            "magnetic_sro": _tr("Shell magnetic SRO (1NN / 2NN)"),
            "chemical_sro": _tr("Chemical SRO (Warren-Cowley α)"),
            "chem_mag_coupling": _tr("1NN chemical-magnetic coupling"),
        }
        owner.sro_evidence_title.setText(mode_titles.get(mode, _tr("Short-range order & coupling")))
    mag_inv = owner._result.magnetic_inventory
    summary = _cached_magnetic_summary(owner, mag_inv)
    all_structures = (
        tuple(
            structure
            for point in mag_inv.composition_points
            for structure in point.structures
        )
        if mag_inv is not None
        else ()
    )
    if mode != "chemical_sro" and summary is None:
        table.clearSelection()
        table.setRowCount(0)
        return
    owner.sro_evidence_hint.setText(
        _tr(
            "Click a row to select matching structures; double-click to open in Dataset Display."
        )
    )

    table.blockSignals(True)
    table.setUpdatesEnabled(False)
    table.clearSelection()
    table.setCurrentCell(-1, -1)
    try:
        if mode == "magnetic_sro":
            indices_by_key: dict[tuple[int, str, str], list[int]] = {}
            for structure in all_structures:
                for pair in structure.shell_magnetic_pairs:
                    indices_by_key.setdefault(
                        (pair.shell, pair.element_a, pair.element_b), []
                    ).append(structure.source_index)
            headers = [
                _tr("Shell"),
                _tr("Element pair"),
                _tr("Pairs"),
                _tr("Correlation"),
                _tr("Parallel"),
                _tr("Antiparallel"),
                _tr("Chirality"),
                _tr("Coupling"),
            ]
            rows_data = [
                (
                    (
                        f"{item.shell}NN",
                        f"{item.element_a}–{item.element_b}",
                        f"{item.pair_count:,}",
                        f"{item.correlation:+.3f}",
                        f"{item.parallel_fraction:.1%}",
                        f"{item.antiparallel_fraction:.1%}",
                        f"{item.mean_chirality:.3f}",
                        owner._coupling_display_name(item.coupling_label),
                    ),
                    tuple(
                        sorted(
                            set(
                                indices_by_key.get(
                                    (item.shell, item.element_a, item.element_b), ()
                                )
                            )
                        )
                    ),
                )
                for item in summary.shell_magnetic_pairs
            ]
        elif mode == "chemical_sro":
            chem_pairs, chem_structures = _chemical_sro_source(owner)
            indices_by_key_chem: dict[tuple[int, str, str], list[int]] = {}
            for structure in chem_structures:
                for pair in structure.shell_chemical_pairs:
                    if pair.element_a == pair.element_b:
                        continue
                    indices_by_key_chem.setdefault(
                        (pair.shell, pair.element_a, pair.element_b), []
                    ).append(structure.source_index)
            headers = [
                _tr("Shell"),
                _tr("Center → Neighbor"),
                _tr("Centers"),
                _tr("Mean Z"),
                "P(B|A)",
                "c_B",
                _tr("Warren-Cowley α"),
                _tr("Mean d (Å)"),
            ]
            rows_data = [
                (
                    (
                        f"{item.shell}NN",
                        f"{item.element_a} → {item.element_b}",
                        f"{item.center_count:,}",
                        f"{item.mean_coordination:.2f}",
                        f"{item.pair_probability:.3f}",
                        f"{item.concentration_b:.3f}",
                        f"{item.alpha:+.3f}",
                        f"{item.mean_distance:.3f}",
                    ),
                    tuple(
                        sorted(
                            set(
                                indices_by_key_chem.get(
                                    (item.shell, item.element_a, item.element_b), ()
                                )
                            )
                        )
                    ),
                )
                for item in chem_pairs
            ]
        else:
            indices_by_bin: dict[tuple[str, int, str], list[int]] = {}
            for structure in all_structures:
                for item in structure.chem_mag_coupling:
                    indices_by_bin.setdefault(
                        (item.element, item.unlike_neighbor_count, item.dominant_ligand), []
                    ).append(structure.source_index)
            headers = [
                _tr("Element"),
                _tr("Unlike 1NN"),
                _tr("Dominant ligand"),
                _tr("Atoms"),
                _tr("Mean Z"),
                _tr("Mean |m|"),
                _tr("Moment σ"),
                _tr("Local correlation"),
            ]
            rows_data = [
                (
                    (
                        item.element,
                        str(item.unlike_neighbor_count),
                        item.dominant_ligand or "—",
                        f"{item.atom_count:,}",
                        f"{item.mean_coordination:.2f}",
                        f"{item.mean_moment:.3f}",
                        f"{item.moment_std:.3f}",
                        f"{item.mean_local_correlation:+.3f}",
                    ),
                    tuple(
                        sorted(
                            set(
                                indices_by_bin.get(
                                    (item.element, item.unlike_neighbor_count, item.dominant_ligand),
                                    (),
                                )
                            )
                        )
                    ),
                )
                for item in summary.chem_mag_coupling
            ]

        table.setColumnCount(len(headers))
        table.setHorizontalHeaderLabels(headers)
        table.setRowCount(len(rows_data))
        for row_idx, (values, source_indices) in enumerate(rows_data):
            for col_idx, text in enumerate(values):
                cell = QTableWidgetItem(text)
                if col_idx == 0:
                    cell.setData(Qt.ItemDataRole.UserRole, source_indices)
                table.setItem(row_idx, col_idx, cell)
        table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents
        )
        if len(headers) > 1:
            table.horizontalHeader().setSectionResizeMode(
                len(headers) - 1, QHeaderView.ResizeMode.Stretch
            )
    finally:
        table.setUpdatesEnabled(True)
        table.blockSignals(False)


def on_magnetic_sro_row_selected(owner: Any) -> None:
    """Select the structures matching the currently highlighted SRO table row."""
    _tr = resolve_tr(owner)
    if not hasattr(owner, "sro_evidence_table"):
        return
    row = owner.sro_evidence_table.currentRow()
    item = owner.sro_evidence_table.item(row, 0) if row >= 0 else None
    if item is None:
        return
    indices = item.data(Qt.ItemDataRole.UserRole) or ()
    selected = [int(index) for index in indices]
    owner._selected_chart_indices = selected
    count = len(selected)
    owner.chart_selection_label.setText(
        _tr("SRO selection: {count} structures").format(count=count)
    )
    owner._set_fitted_button_text(
        owner.chart_send_button,
        _tr("Show {count} structures").format(count=count),
    )
    owner.chart_send_button.setEnabled(bool(selected))


def _compact_range_summary(values: list[float], *, max_med: bool = False) -> str:
    if not values:
        return "—"
    arr = np.asarray(values, dtype=np.float64)
    if max_med:
        mx = float(np.max(arr))
        med = float(np.median(arr))
        return f"≤ {mx:.3g} ({med:.2g})"
    lo = float(np.min(arr))
    hi = float(np.max(arr))
    if abs(hi - lo) <= 1.0e-6:
        return f"{lo:.4g}"
    return f"{lo:.4g} ~ {hi:.4g}"


def update_evidence_detail_panel(owner: Any, dimension_id: str) -> None:
    """Populate the phase/magnetic physical summary breakdown below the chart."""
    _tr = resolve_tr(owner)
    panel = getattr(owner, "evidence_detail_panel", None)
    table = getattr(owner, "evidence_detail_table", None)
    if panel is None or table is None:
        return
    if owner._result is None or dimension_id not in {"phase_evidence", "magnetic_evidence"}:
        panel.hide()
        return
    # On magnetic_evidence, let the SRO table own the lower half whenever SRO pairs are shown
    if (
        dimension_id == "magnetic_evidence"
        and hasattr(owner, "sro_evidence_panel")
        and not owner.sro_evidence_panel.isHidden()
    ):
        panel.hide()
        return

    groups: list[tuple[str, str, tuple[int, ...]]] = []
    if dimension_id == "phase_evidence":
        phase_inv = owner._result.phase_inventory
        if phase_inv is None or phase_inv.analyzed_structure_count <= 0:
            panel.hide()
            return
        buckets: dict[str, list[int]] = {}
        for pt in phase_inv.composition_points:
            for st in pt.structures:
                lbl = phase_partition_label(st)
                buckets.setdefault(lbl, []).append(int(st.source_index))
        for lbl in PHASE_PARTITION_LABELS:
            idxs = buckets.get(lbl)
            if idxs:
                groups.append((lbl, owner._phase_display_name(lbl), tuple(idxs)))
        owner.evidence_detail_title.setText(_tr("Phase breakdown & physics summary"))
        table.horizontalHeaderItem(0).setText(_tr("Phase"))
    else:
        mag_inv = owner._result.magnetic_inventory
        if mag_inv is None or mag_inv.analyzed_structure_count <= 0:
            panel.hide()
            return
        buckets = {}
        for pt in mag_inv.composition_points:
            for st in pt.structures:
                lbl = magnetic_partition_label(st)
                buckets.setdefault(lbl, []).append(int(st.source_index))
        for lbl in MAGNETIC_PARTITION_LABELS:
            idxs = buckets.get(lbl)
            if idxs:
                groups.append((lbl, owner._magnetic_display_name(lbl), tuple(idxs)))
        owner.evidence_detail_title.setText(_tr("Magnetic breakdown & physics summary"))
        table.horizontalHeaderItem(0).setText(_tr("Magnetic order"))

    if not groups:
        panel.hide()
        return

    cache_key = (id(owner._result), dimension_id)
    if (
        getattr(owner, "_evidence_detail_cache_key", None) == cache_key
        and table.rowCount() == len(groups)
    ):
        table.blockSignals(True)
        table.clearSelection()
        table.setCurrentCell(-1, -1)
        table.blockSignals(False)
        panel.show()
        return

    groups.sort(key=lambda g: (-len(g[2]), g[1]))
    total = sum(len(g[2]) for g in groups)

    telemetry = getattr(owner._result, "physics_telemetry", None)
    tel_map: dict[int, int] = {}
    if telemetry is not None and telemetry.indices:
        tel_map = {int(sid): pos for pos, sid in enumerate(telemetry.indices)}
    has_v = bool(telemetry is not None and any(v is not None for v in telemetry.volume_per_atom))
    has_e = bool(telemetry is not None and any(v is not None for v in telemetry.energy_per_atom))
    has_f = bool(telemetry is not None and any(v is not None for v in telemetry.max_force))
    has_m = bool(telemetry is not None and any(v is not None for v in telemetry.mean_moment))

    table.setColumnHidden(3, not has_v)
    table.setColumnHidden(4, not has_e)
    table.setColumnHidden(5, not has_f)
    table.setColumnHidden(6, not has_m)

    table.blockSignals(True)
    table.setUpdatesEnabled(False)
    try:
        table.clearContents()
        table.setRowCount(len(groups))
        for r_idx, (_gid, display_name, idxs) in enumerate(groups):
            cnt = len(idxs)
            share = 0.0 if total <= 0 else cnt / total
            v_vals: list[float] = []
            e_vals: list[float] = []
            f_vals: list[float] = []
            m_vals: list[float] = []
            cfg_counts: dict[str, int] = {}
            if telemetry is not None and tel_map:
                v_arr = telemetry.volume_per_atom
                e_arr = telemetry.energy_per_atom
                f_arr = telemetry.max_force
                m_arr = telemetry.mean_moment
                c_arr = telemetry.config_types
                for sid in idxs:
                    pos = tel_map.get(sid)
                    if pos is None:
                        continue
                    v = v_arr[pos]
                    if v is not None:
                        v_vals.append(float(v))
                    e = e_arr[pos]
                    if e is not None:
                        e_vals.append(float(e))
                    f = f_arr[pos]
                    if f is not None:
                        f_vals.append(float(f))
                    m = m_arr[pos]
                    if m is not None:
                        m_vals.append(float(m))
                    cfg = str(c_arr[pos] or "").strip() or _tr("(unlabeled)")
                    cfg_counts[cfg] = cfg_counts.get(cfg, 0) + 1

            top_cfgs = sorted(cfg_counts.items(), key=lambda kv: (-kv[1], kv[0]))
            cfg_text = " · ".join(f"{c} ({n:,})" for c, n in top_cfgs[:3])
            if len(top_cfgs) > 3:
                cfg_text += f" · +{len(top_cfgs) - 3}"
            cfg_full = "\n".join(f"{c}: {n:,}" for c, n in top_cfgs)

            name_item = QTableWidgetItem(display_name)
            name_item.setData(Qt.ItemDataRole.UserRole, idxs)
            name_item.setToolTip(f"{display_name} · {cnt:,} ({share:.1%})")
            cnt_item = QTableWidgetItem(f"{cnt:,}")
            cnt_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            share_item = QTableWidgetItem(f"{share:.1%}")
            share_item.setData(Qt.ItemDataRole.UserRole, float(share))
            share_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            v_item = QTableWidgetItem(_compact_range_summary(v_vals))
            v_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            e_item = QTableWidgetItem(_compact_range_summary(e_vals))
            e_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            f_item = QTableWidgetItem(_compact_range_summary(f_vals, max_med=True))
            f_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            m_item = QTableWidgetItem(_compact_range_summary(m_vals))
            m_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            cfg_item = QTableWidgetItem(cfg_text or "—")
            if cfg_full:
                cfg_item.setToolTip(cfg_full)

            for col_i, cell in enumerate(
                (name_item, cnt_item, share_item, v_item, e_item, f_item, m_item, cfg_item)
            ):
                table.setItem(r_idx, col_i, cell)
        table.clearSelection()
    finally:
        table.setUpdatesEnabled(True)
        table.blockSignals(False)
    owner._evidence_detail_cache_key = cache_key
    panel.show()


def on_evidence_detail_row_selected(owner: Any) -> None:
    """Select the structures matching the currently highlighted phase/magnetic detail row."""
    _tr = resolve_tr(owner)
    table = getattr(owner, "evidence_detail_table", None)
    if table is None:
        return
    row = table.currentRow()
    item = table.item(row, 0) if row >= 0 else None
    if item is None:
        return
    indices = item.data(Qt.ItemDataRole.UserRole) or ()
    selected = [int(index) for index in indices]
    owner._selected_chart_indices = selected
    count = len(selected)
    owner.chart_selection_label.setText(
        _tr("Selected: {label} ({count:,} structures)").format(
            label=item.text(), count=count
        )
    )
    owner._set_fitted_button_text(
        owner.chart_send_button,
        _tr("Show {count} structures").format(count=count),
    )
    owner.chart_send_button.setEnabled(bool(selected))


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
        owner.dimension_list.insertItem(0, item)
    phase_inventory = owner._result.phase_inventory
    phase_meta = owner._result.overview_metrics.get("phase_inventory", {})
    status = (
        phase_meta.get("status") if isinstance(phase_meta, Mapping) else None
    )
    if phase_inventory is not None:
        counts: dict[str, int] = {}
        for pt in phase_inventory.composition_points:
            for st in pt.structures:
                lbl = phase_partition_label(st)
                counts[lbl] = counts.get(lbl, 0) + 1
        top_parts = [
            f"{owner._phase_display_name(lbl)} {cnt:,}"
            for lbl, cnt in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:2]
        ]
        detail = (
            " · ".join(top_parts)
            if top_parts
            else _tr("{count:,} frames").format(
                count=phase_inventory.analyzed_structure_count
            )
        )
    elif status == "pending":
        detail = _tr("Analyzing...")
    else:
        detail = _tr("Not analyzed")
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
        insert_row = 1 if owner.dimension_list.count() >= 1 else 0
        owner.dimension_list.insertItem(insert_row, item)
    inventory = owner._result.magnetic_inventory
    meta = owner._result.overview_metrics.get("magnetic_inventory", {})
    status = meta.get("status") if isinstance(meta, Mapping) else None
    if inventory is not None and inventory.analyzed_structure_count > 0:
        detail = _tr("{count:,} spin frames").format(
            count=inventory.analyzed_structure_count
        )
    elif status == "pending":
        detail = _tr("Analyzing...")
    elif status == "no-spin" or inventory is not None:
        detail = _tr("No spin data")
    else:
        detail = _tr("Not analyzed")
    item.setText(f"{owner._dimension_title('magnetic_evidence')}\n{detail}")
    item.setToolTip(owner._magnetic_evidence_status_text())


def chemical_sro_evidence_status_text(owner: Any) -> str:
    """Return status prose for the standalone chemical SRO check area."""
    _tr = resolve_tr(owner)
    if owner._result is None:
        return _tr("No audit result is loaded.")
    inventory = owner._result.chemical_sro_inventory
    if inventory is None:
        meta = owner._result.overview_metrics.get("chemical_sro_inventory", {})
        if isinstance(meta, Mapping) and meta.get("status") == "pending":
            return _tr("Analyzing Warren-Cowley chemical SRO for multi-element structures.")
        return _tr("Chemical SRO evidence is unavailable.")
    if inventory.analyzed_structure_count <= 0:
        return _tr(
            "Only single-element structures are present; Warren-Cowley chemical SRO requires at least two elements."
        )
    return _tr(
        "Analyzed {count:,} multi-element structures ({skipped:,} single-element skipped). "
        "Warren-Cowley α < 0 indicates chemical ordering; α > 0 indicates clustering."
    ).format(
        count=inventory.analyzed_structure_count,
        skipped=inventory.skipped_single_element_count,
    )


def chemical_sro_evidence_plots(owner: Any) -> list[dict[str, Any]]:
    """Build clickable frame-share stacked plots for 1NN chemical SRO regimes."""
    _tr = resolve_tr(owner)
    if (
        owner._result is None
        or owner._result.inventory is None
        or owner._result.chemical_sro_inventory is None
        or owner._result.chemical_sro_inventory.analyzed_structure_count <= 0
    ):
        return []
    sro_structures = tuple(
        structure
        for point in owner._result.chemical_sro_inventory.composition_points
        for structure in point.structures
    )
    sro_by_index = {
        structure.source_index: chemical_sro_partition_label(structure)
        for structure in sro_structures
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
    sro_by_index.update(
        (index, "sro_single_element")
        for index in all_indices
        if index not in sro_by_index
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
        buckets: dict[tuple[str, str], list[int]] = {}
        for index in all_indices:
            r_val = row_by_index.get(index)
            s_val = segment_by_index.get(index)
            if r_val is not None and s_val is not None:
                buckets.setdefault((r_val, s_val), []).append(index)
        series = []
        for segment in segment_ids:
            groups = tuple(
                tuple(buckets.get((row, segment), ()))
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
        phase_to_sro = partition_plot(
            plot_id="chemical_sro_evidence:phase_to_sro",
            title=_tr("Chemical SRO regimes inside each structural phase"),
            row_by_index=phase_by_index,
            segment_by_index=sro_by_index,
            row_order=PHASE_PARTITION_LABELS,
            segment_order=CHEMICAL_SRO_PARTITION_LABELS,
            row_display=owner._phase_display_name,
            segment_display=owner._chemical_sro_display_name,
            y_label=_tr("Structural phase"),
        )
        if phase_to_sro is not None:
            plots.append(phase_to_sro)
        sro_to_phase = partition_plot(
            plot_id="chemical_sro_evidence:sro_to_phase",
            title=_tr("Structural phases inside each chemical SRO regime"),
            row_by_index=sro_by_index,
            segment_by_index=phase_by_index,
            row_order=CHEMICAL_SRO_PARTITION_LABELS,
            segment_order=PHASE_PARTITION_LABELS,
            row_display=owner._chemical_sro_display_name,
            segment_display=owner._phase_display_name,
            y_label=_tr("Chemical SRO regime"),
        )
        if sro_to_phase is not None:
            plots.append(sro_to_phase)

    overall = partition_plot(
        plot_id="chemical_sro_evidence:overall",
        title=_tr("1NN chemical SRO regime shares in the audited dataset"),
        row_by_index={index: "all" for index in all_indices},
        segment_by_index=sro_by_index,
        row_order=("all",),
        segment_order=CHEMICAL_SRO_PARTITION_LABELS,
        row_display=lambda _label: _tr("All structures"),
        segment_display=owner._chemical_sro_display_name,
        y_label=_tr("Audited scope"),
    )
    if overall is not None:
        plots.append(overall)
    return plots


def sync_chemical_sro_dimension_item(owner: Any) -> None:
    """Create or update the standalone chemical SRO entry in the dimension rail."""
    _tr = resolve_tr(owner)
    if not hasattr(owner, "dimension_list") or owner._result is None:
        return
    inventory = owner._result.chemical_sro_inventory
    meta = owner._result.overview_metrics.get("chemical_sro_inventory", {})
    status = meta.get("status") if isinstance(meta, Mapping) else None
    has_multi_element_dataset = (
        owner._result.inventory is not None
        and len(owner._result.inventory.elements) >= 2
    )
    should_show = (
        (inventory is not None and inventory.analyzed_structure_count > 0)
        or (status == "pending" and has_multi_element_dataset)
    )
    existing_row = next(
        (
            row
            for row in range(owner.dimension_list.count())
            if owner.dimension_list.item(row).data(Qt.ItemDataRole.UserRole)
            == "chemical_sro_evidence"
        ),
        -1,
    )
    if not should_show:
        if existing_row >= 0:
            owner.dimension_list.takeItem(existing_row)
        return
    if existing_row >= 0:
        item = owner.dimension_list.item(existing_row)
    else:
        item = QListWidgetItem()
        item.setData(Qt.ItemDataRole.UserRole, "chemical_sro_evidence")
        insert_row = 0
        for row in range(owner.dimension_list.count()):
            key = owner.dimension_list.item(row).data(Qt.ItemDataRole.UserRole)
            if key in {"phase_evidence", "magnetic_evidence"}:
                insert_row = max(insert_row, row + 1)
        owner.dimension_list.insertItem(insert_row, item)
    if inventory is not None and inventory.analyzed_structure_count > 0:
        detail = _tr("{count:,} alloy frames").format(
            count=inventory.analyzed_structure_count
        )
    else:
        detail = _tr("Analyzing...")
    item.setText(f"{owner._dimension_title('chemical_sro_evidence')}\n{detail}")
    item.setToolTip(owner._chemical_sro_evidence_status_text())
