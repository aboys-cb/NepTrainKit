#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Findings localization, local-chemistry controls, and review-queue rendering."""
from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

from PySide6.QtCore import QCoreApplication, Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QTableWidgetItem

from NepTrainKit.core.audit.findings import canonical_findings
from NepTrainKit.core.audit.result import (
    AuditBiasType,
    AuditDimension,
    AuditFindingKind,
    AuditSlice,
    AuditStatus,
)
from NepTrainKit.ui.messages import translate_runtime_error
from NepTrainKit.ui.views.audit.stylesheet import (
    OVERVIEW_KEY,
    PILL_BG_ROLE,
    PILL_FG_ROLE,
    TOPIC_CATEGORY_COLORS,
    resolve_tr,
)


def _tr(text: str) -> str:
    return QCoreApplication.translate("TrainingSetAuditWidget", text)


@dataclass(frozen=True)
class AuditTopic:
    """One user-facing review topic, possibly consolidated from many bins."""

    id: str
    category: str
    title: str
    dimension_id: str
    structure_indices: tuple[int, ...]
    observed: str
    interpretation: str
    limit: str
    plot_id: str = ""
    source_slices: tuple[AuditSlice, ...] = ()


def compact_bin_labels(owner: Any, labels: list[str]) -> str:
    """Summarize populated bin ranges into a compact localized string."""
    _tr = resolve_tr(owner)
    if not labels:
        return _tr("No populated low-frequency range")
    if len(labels) <= 4:
        return ", ".join(labels)
    return _tr("{first} to {last} ({count} ranges)").format(
        first=labels[0], last=labels[-1], count=len(labels)
    )


def build_topics(owner: Any) -> list[AuditTopic]:
    """Consolidate canonical audit findings into ordered user-facing topics."""
    if owner._result is None:
        return []
    topics: list[AuditTopic] = []
    evidence_by_id = {
        audit_slice.id: audit_slice for audit_slice in owner._all_slices
    }

    for finding in canonical_findings(owner._result):
        source_slices = [
            evidence_by_id[evidence_id]
            for evidence_id in finding.evidence_ids
            if evidence_id in evidence_by_id
        ]
        first = source_slices[0] if source_slices else None
        if first is None:
            topics.append(owner._topic_from_finding(finding))
            continue
        if first.dimension_id == "label_ranges":
            topics.append(owner._label_range_topic(first))
        elif first.dimension_id == "composition":
            topics.append(owner._composition_topic(finding.id, source_slices))
        elif first.dimension_id == "local_chemistry":
            topics.append(
                owner._local_chemistry_topic(finding.id, source_slices)
            )
        elif first.dimension_id == "pair_contacts":
            topics.append(owner._pair_contact_topic(first))
        else:
            topics.append(
                owner._topic_from_finding(finding, tuple(source_slices))
            )

    priority = {
        "blocker": 0,
        "review": 1,
        "imbalance": 2,
        "thin": 3,
        "redundancy": 4,
        "info": 5,
    }
    topics.sort(key=lambda topic: priority.get(topic.category, 9))
    return topics


def build_review_topics(owner: Any, topics: list[AuditTopic]) -> list[AuditTopic]:
    """Return actionable errors, anomalies, and coverage gaps, expanding repeated geometry per group."""
    _tr = resolve_tr(owner)
    actionable = [
        topic
        for topic in topics
        if topic.category in {"blocker", "review", "thin", "imbalance", "redundancy"}
    ]
    duplicate_topic = next(
        (
            topic
            for topic in actionable
            if topic.id == "data_quality:exact_duplicates"
        ),
        None,
    )
    if duplicate_topic is None or owner._result is None:
        return actionable
    data_quality = owner._result.overview_metrics.get("data_quality", {})
    duplicate_groups = (
        data_quality.get("duplicate_groups", ())
        if isinstance(data_quality, Mapping)
        else ()
    )
    expanded: list[AuditTopic] = []
    for topic in actionable:
        if topic is not duplicate_topic:
            expanded.append(topic)
            continue
        for group_number, group in enumerate(duplicate_groups, start=1):
            indices = tuple(sorted(int(index) for index in group))
            expanded.append(
                replace(
                    topic,
                    id=f"{topic.id}:group:{group_number}",
                    title=_tr("Repeated geometry group {group}").format(
                        group=group_number
                    ),
                    structure_indices=indices,
                    observed=_tr(
                        "This repeated-geometry group contains {count} structures."
                    ).format(count=len(indices)),
                )
            )
    return expanded


def review_state_options(
    owner: Any, topic: AuditTopic
) -> tuple[tuple[str, str], ...]:
    """Return the simplified 2-state review choices (To review / Ignored)."""
    del topic
    _tr = resolve_tr(owner)
    return (
        (_tr("To review"), "pending"),
        (_tr("Ignored"), "ignored"),
    )


def topic_from_finding(
    owner: Any, finding: Any, source_slices: tuple[AuditSlice, ...] = ()
) -> AuditTopic:
    """Convert a canonical finding into a localized ``AuditTopic``."""
    category = {
        AuditFindingKind.BLOCKER: "blocker",
        AuditFindingKind.REVIEW: "review",
    }.get(finding.kind, "info")
    if finding.kind == AuditFindingKind.EVIDENCE:
        category = {
            AuditBiasType.SPARSITY: "thin",
            AuditBiasType.IMBALANCE: "imbalance",
            AuditBiasType.REDUNDANCY: "redundancy",
        }.get(finding.signal_type, "info")
    title, observed, conclusion, limit = owner._localized_core_finding(finding)
    return AuditTopic(
        id=finding.id,
        category=category,
        title=title,
        dimension_id=finding.dimension_id,
        structure_indices=finding.structure_indices,
        observed=observed,
        interpretation=conclusion,
        limit=limit,
        plot_id=finding.plot_id,
        source_slices=source_slices,
    )


def localized_core_finding(
    owner: Any, finding: Any
) -> tuple[str, str, str, str]:
    """Localize core data-quality finding title, observation, conclusion, and limit."""
    _tr = resolve_tr(owner)
    if finding.dimension_id != "data_quality":
        return finding.title, finding.observed, finding.conclusion, finding.limit

    count = len(finding.structure_indices)
    data_quality = (
        owner._result.overview_metrics.get("data_quality", {})
        if owner._result is not None
        else {}
    )
    duplicate_group_count = (
        int(data_quality.get("duplicate_group_count", 0) or 0)
        if isinstance(data_quality, Mapping)
        else 0
    )
    translations = {
        "data_quality:empty_structure": (
            _tr("Empty structures"),
            _tr("{count} structures contain no atoms.").format(count=count),
            _tr("A zero-atom frame cannot provide an atomic training example."),
            _tr("This check does not impose a minimum cell size or composition."),
        ),
        "data_quality:nonfinite_geometry": (
            _tr("Non-finite geometry values"),
            _tr(
                "{count} structures have an invalid position shape or NaN/Inf positions or cell values."
            ).format(count=count),
            _tr(
                "Training and neighbor calculations cannot safely consume these geometries."
            ),
            _tr(
                "This check does not judge whether a finite geometry is physically meaningful."
            ),
        ),
        "data_quality:invalid_pbc": (
            _tr("Invalid periodic-boundary metadata"),
            _tr(
                "{count} structures do not provide three readable PBC directions."
            ).format(count=count),
            _tr(
                "Periodic geometry operations need an unambiguous PBC definition."
            ),
            _tr(
                "Missing PBC uses the existing NepTrainKit default and is not flagged."
            ),
        ),
        "data_quality:invalid_cell": (
            _tr("Invalid periodic cell"),
            _tr(
                "{count} structures have invalid lattice vectors for their periodic directions."
            ).format(count=count),
            _tr(
                "Minimum-image geometry is undefined for the declared periodic directions."
            ),
            _tr(
                "Non-periodic directions are not required to span a three-dimensional volume."
            ),
        ),
        "data_quality:unknown_elements": (
            _tr("Invalid element information"),
            _tr(
                "{count} structures contain unknown element symbols or a symbol-count mismatch."
            ).format(count=count),
            _tr(
                "A training backend cannot map these atoms to a valid element type."
            ),
            _tr(
                "This does not check whether the attached model supports every valid element."
            ),
        ),
        "data_quality:invalid_label_shape": (
            _tr("Invalid label shape"),
            _tr(
                "{count} structures have energy, force, or virial labels with an invalid shape."
            ).format(count=count),
            _tr(
                "Mismatched labels can be assigned to the wrong atoms or rejected by training."
            ),
            _tr(
                "Missing labels are handled separately and are not automatically invalid."
            ),
        ),
        "data_quality:nonfinite_labels": (
            _tr("Non-finite label values"),
            _tr(
                "{count} structures contain NaN/Inf energy, force, or virial labels."
            ).format(count=count),
            _tr("Non-finite targets make common training losses non-finite."),
            _tr(
                "The check does not require every supported label type to be present."
            ),
        ),
        "data_quality:short_distance": (
            _tr("Overlapping atoms"),
            _tr(
                "{count} structures contain an atom pair closer than 0.5 Å."
            ).format(count=count),
            _tr(
                "This is a conservative collision signal and should be checked before training."
            ),
            _tr(
                "Specialized collision datasets may intentionally contain very short distances."
            ),
        ),
        "data_quality:label_conflicts": (
            _tr("Duplicate geometries with conflicting labels"),
            _tr(
                "{count} structures share geometry but disagree in common training labels."
            ).format(count=count),
            _tr(
                "The same input geometry maps to inconsistent targets and needs provenance review."
            ),
            _tr("The check cannot decide which repeated calculation is correct."),
        ),
        "data_quality:exact_duplicates": (
            _tr("Repeated geometries"),
            (
                _tr(
                    "{count} structures belong to {groups} repeated-geometry groups."
                ).format(count=count, groups=duplicate_group_count)
                if duplicate_group_count
                else _tr(
                    "{count} structures repeat geometry already present in the current scope."
                ).format(count=count)
            ),
            _tr(
                "Repeated geometries may unintentionally overweight one configuration."
            ),
            _tr(
                "They may be intentional for weighting or independent-label studies; do not delete automatically."
            ),
        ),
    }
    return translations.get(
        finding.id,
        (finding.title, finding.observed, finding.conclusion, finding.limit),
    )


def label_range_topic(owner: Any, audit_slice: AuditSlice) -> AuditTopic:
    """Format a localized high-tail review topic for force or energy labels."""
    _tr = resolve_tr(owner)
    count = len(audit_slice.structure_indices)
    labeled = int(owner._metric_value(audit_slice, "labeled_count") or 0)
    threshold = owner._metric_value(audit_slice, "threshold")
    if audit_slice.id == "label_ranges:force_high_tail":
        title = _tr("Maximum-force review group (top 10%)")
        plot_id = "label_ranges:max_force"
        if isinstance(threshold, (int, float)):
            observed = _tr(
                "{count} structures have maximum force above {threshold} eV/Å "
                "within {labeled} labeled structures."
            ).format(
                count=count,
                threshold=f"{float(threshold):.4g}",
                labeled=labeled,
            )
        else:
            observed = _tr(
                "{count} structures are in the highest 10% of maximum force values."
            ).format(count=count)
        interpretation = _tr(
            "These structures often carry disproportionate training pressure and are "
            "worth checking for difficult environments or bad geometries."
        )
        limit = _tr(
            "High force can be physically intended. This is a review group, not a delete recommendation."
        )
    elif audit_slice.id == "label_ranges:energy_high_tail":
        title = _tr("Energy-per-atom review group (top 5%)")
        plot_id = "label_ranges:energy_per_atom"
        if isinstance(threshold, (int, float)):
            observed = _tr(
                "{count} structures have energy per atom above {threshold} eV/atom "
                "within {labeled} labeled structures."
            ).format(
                count=count,
                threshold=f"{float(threshold):.6g}",
                labeled=labeled,
            )
        else:
            observed = _tr(
                "{count} structures are in the highest 5% of energy-per-atom values."
            ).format(count=count)
        interpretation = _tr(
            "This group may contain strained, defective, hot, or otherwise unusual structures."
        )
        limit = _tr(
            "Absolute energy per atom may not be comparable across compositions. "
            "This ranking is not an anomaly verdict."
        )
    else:
        return owner._fallback_topic(audit_slice)
    return AuditTopic(
        id=audit_slice.id,
        category="review",
        title=title,
        dimension_id=audit_slice.dimension_id,
        structure_indices=tuple(audit_slice.structure_indices),
        observed=observed,
        interpretation=interpretation,
        limit=limit,
        plot_id=plot_id,
        source_slices=(audit_slice,),
    )


def composition_topic(
    owner: Any, plot_id: str, source_slices: list[AuditSlice]
) -> AuditTopic:
    """Group sparse composition bins for one element into one localized topic."""
    _tr = resolve_tr(owner)
    element = plot_id.split(":", 1)[1] if ":" in plot_id else ""
    indices = owner._unique_indices(source_slices)
    total = owner._structure_count()
    fraction = 0.0 if total <= 0 else len(indices) / total
    plot = owner._plot_by_id(plot_id) or {}
    series_items = plot.get("series", ())
    series = series_items[0] if series_items else {}
    labels = list(series.get("bin_labels", ()))
    highlighted = list(series.get("highlighted_bins", ()))
    selected_labels = [
        labels[index] for index in highlighted if 0 <= index < len(labels)
    ]
    ranges = owner._compact_bin_labels(selected_labels)
    return AuditTopic(
        id=plot_id,
        category="thin",
        title=_tr("{element} composition has {count} low-frequency ranges").format(
            element=element, count=len(source_slices)
        ),
        dimension_id="composition",
        structure_indices=indices,
        observed=_tr(
            "These composition ranges contain {count} of {total} structures ({fraction}): {ranges}."
        ).format(
            count=len(indices),
            total=total,
            fraction=f"{fraction:.1%}",
            ranges=ranges,
        ),
        interpretation=_tr(
            "They are less common than other composition regions inside the current dataset."
        ),
        limit=_tr(
            "Relative sparsity matters only when the range belongs to the intended model scope."
        ),
        plot_id=plot_id,
        source_slices=tuple(source_slices),
    )


def local_chemistry_topic(
    owner: Any, group_id: str, source_slices: list[AuditSlice]
) -> AuditTopic:
    """Consolidate sparse local-chemistry metrics for a scope/center pair."""
    _tr = resolve_tr(owner)
    plot_ids = list(
        dict.fromkeys(
            audit_slice.id.rsplit(":", 1)[0] for audit_slice in source_slices
        )
    )
    plots = [owner._plot_by_id(plot_id) or {} for plot_id in plot_ids]
    first_plot = plots[0] if plots else {}
    scope = str(first_plot.get("scope", ""))
    center = str(first_plot.get("center_element", ""))
    scope_text = (
        _tr("angular-neighbor environment")
        if scope == "angular"
        else _tr("radial-neighbor environment")
    )
    indices = owner._unique_indices(source_slices)
    evidence_lines: list[str] = []
    for plot in plots:
        series_items = plot.get("series", ())
        series = series_items[0] if series_items else {}
        labels = list(series.get("bin_labels", ()))
        counts = list(series.get("counts", ()))
        highlighted = list(series.get("highlighted_bins", ()))
        selected_labels = [
            labels[index] for index in highlighted if 0 <= index < len(labels)
        ]
        thin_count = sum(
            int(counts[index])
            for index in highlighted
            if 0 <= index < len(counts)
        )
        environment_count = int(plot.get("environment_count", 0) or 0)
        fraction = (
            0.0 if environment_count <= 0 else thin_count / environment_count
        )
        evidence_lines.append(
            _tr(
                "{metric}: {ranges}; {thin} of {total} environments ({fraction})."
            ).format(
                metric=owner._local_metric_label(plot),
                ranges=owner._compact_bin_labels(selected_labels),
                thin=thin_count,
                total=environment_count,
                fraction=f"{fraction:.1%}",
            )
        )
    representative_plot_id = next(
        (
            plot_id
            for plot_id in plot_ids
            if plot_id.endswith(":neighbor_count")
        ),
        plot_ids[0] if plot_ids else "",
    )
    return AuditTopic(
        id=group_id,
        category="thin",
        title=_tr("{center} {scope} has {count} low-frequency signals").format(
            center=center,
            scope=scope_text,
            count=len(plots),
        ),
        dimension_id="local_chemistry",
        structure_indices=indices,
        observed="\n".join(evidence_lines)
        + "\n"
        + _tr("These ranges occur in {structures} structures.").format(
            structures=len(indices)
        ),
        interpretation=_tr(
            "These environments are less common than other comparable environments in this dataset."
        ),
        limit=_tr(
            "Relative sparsity is not a model error and is actionable only for environments relevant to use."
        ),
        plot_id=representative_plot_id,
        source_slices=tuple(source_slices),
    )


def pair_contact_topic(owner: Any, audit_slice: AuditSlice) -> AuditTopic:
    """Format an informational topic for an element-pair contact support slice."""
    _tr = resolve_tr(owner)
    parts = audit_slice.id.split(":")
    scope = parts[1] if len(parts) > 1 else ""
    scope_text = (
        _tr("Angular neighbors")
        if scope == "angular"
        else _tr("Radial neighbors")
    )
    pair = "-".join(parts[2:4]) if len(parts) >= 4 else audit_slice.title
    contacts = int(owner._metric_value(audit_slice, "contact_edges") or 0)
    contact_structures = int(
        owner._metric_value(audit_slice, "contact_structures") or 0
    )
    co_occurring = int(
        owner._metric_value(audit_slice, "co_occurring_structures") or 0
    )
    return AuditTopic(
        id=audit_slice.id,
        category="info",
        title=_tr("{pair} contact support ({scope})").format(
            pair=pair, scope=scope_text
        ),
        dimension_id="pair_contacts",
        structure_indices=tuple(audit_slice.structure_indices),
        observed=_tr(
            "{contacts} directed cutoff contacts occur in {contact_structures} of "
            "{co_occurring} co-occurring structures."
        ).format(
            contacts=contacts,
            contact_structures=contact_structures,
            co_occurring=co_occurring,
        ),
        interpretation=_tr(
            "This describes pair support in the current data; it is not a sampling recommendation."
        ),
        limit=_tr(
            "Raw contact counts depend on structure size and composition, so compare them cautiously."
        ),
        plot_id=f"pair_contacts:{scope}",
        source_slices=(audit_slice,),
    )


def fallback_topic(audit_slice: AuditSlice) -> AuditTopic:
    """Build a direct topic from an audit slice without custom grouping."""
    category = {
        AuditBiasType.RISK_CONCENTRATION: "review",
        AuditBiasType.SPARSITY: "thin",
        AuditBiasType.IMBALANCE: "imbalance",
        AuditBiasType.REDUNDANCY: "redundancy",
        AuditBiasType.INFORMATIONAL: "info",
    }[audit_slice.bias_type]
    return AuditTopic(
        id=audit_slice.id,
        category=category,
        title=audit_slice.title,
        dimension_id=audit_slice.dimension_id,
        structure_indices=tuple(audit_slice.structure_indices),
        observed=audit_slice.observed,
        interpretation=audit_slice.interpretation,
        limit=audit_slice.limit,
        source_slices=(audit_slice,),
    )


def _style_health_pill(
    button: Any,
    *,
    fg: str,
    bg: str,
    border: str,
    hover_bg: str,
) -> None:
    button.setStyleSheet(
        f"QPushButton {{ background: {bg}; color: {fg}; border: 1px solid {border}; "
        f"border-radius: 6px; padding: 0 9px; font-size: 11.5px; font-weight: 600; }}"
        f"QPushButton:hover {{ background: {hover_bg}; }}"
    )


def update_review_summary(owner: Any) -> None:
    """Refresh header health pills, View 1 filter pill counts, and plain-language summary."""
    _tr = resolve_tr(owner)
    is_ignored = lambda t: owner._review_states.get(owner._review_state_key(t), "pending") == "ignored"
    active_topics = [topic for topic in owner._topics if not is_ignored(topic)]
    ignored_topics = [topic for topic in owner._topics if is_ignored(topic)]

    blocker_count = sum(topic.category == "blocker" for topic in active_topics)
    review_count = sum(topic.category == "review" for topic in active_topics)
    gap_count = sum(
        topic.category in {"thin", "imbalance", "redundancy"}
        for topic in active_topics
    )
    affected = len(
        {
            index
            for topic in active_topics
            for index in topic.structure_indices
        }
    )

    if hasattr(owner, "health_blocker_pill"):
        owner.health_blocker_pill.setText(
            _tr("Severe {count}").format(count=blocker_count)
        )
        if blocker_count > 0:
            _style_health_pill(
                owner.health_blocker_pill,
                fg="#B91C1C", bg="#FEE2E2", border="#FECACA", hover_bg="#FCA5A5",
            )
        else:
            _style_health_pill(
                owner.health_blocker_pill,
                fg="#0F766E", bg="#ECFDF5", border="#A7F3D0", hover_bg="#D1FAE5",
            )
    if hasattr(owner, "health_anomaly_pill"):
        owner.health_anomaly_pill.setText(
            _tr("Anomalies {count}").format(count=review_count)
        )
        if review_count > 0:
            _style_health_pill(
                owner.health_anomaly_pill,
                fg="#B45309", bg="#FEF3C7", border="#FDE68A", hover_bg="#FCD34D",
            )
        else:
            _style_health_pill(
                owner.health_anomaly_pill,
                fg="#64748B", bg="#F8FAFC", border="#E2E8F0", hover_bg="#EEF2F6",
            )
    if hasattr(owner, "health_gap_pill"):
        owner.health_gap_pill.setText(
            _tr("Sparse {count}").format(count=gap_count)
        )
        if gap_count > 0:
            _style_health_pill(
                owner.health_gap_pill,
                fg="#1971C2", bg="#E7F5FF", border="#BFDBFE", hover_bg="#DBEAFE",
            )
        else:
            _style_health_pill(
                owner.health_gap_pill,
                fg="#64748B", bg="#F8FAFC", border="#E2E8F0", hover_bg="#EEF2F6",
            )

    filter_buttons = getattr(owner, "issue_filter_buttons", None)
    if isinstance(filter_buttons, Mapping):
        counts_map = {
            "all": (_tr("All ({count})"), len(owner._topics)),
            "blocker": (_tr("Severe errors ({count})"), blocker_count),
            "review": (_tr("Likely anomalies ({count})"), review_count),
            "gap": (_tr("Sparse coverage ({count})"), gap_count),
            "ignored": (_tr("Ignored ({count})"), len(ignored_topics)),
        }
        for key, (tmpl, cnt) in counts_map.items():
            btn = filter_buttons.get(key)
            if btn is not None:
                btn.setText(tmpl.format(count=cnt))

    summary = _tr(
        "{pending} to review · {affected:,} affected frames · {ignored} ignored"
    ).format(
        pending=len(active_topics),
        affected=affected,
        ignored=len(ignored_topics),
    )
    owner.review_summary_label.setText(summary)
    if hasattr(owner, "overview_review_button"):
        owner.overview_review_button.setText(
            _tr("Issues & gaps ({count})").format(count=len(active_topics))
        )
        owner.overview_review_button.setToolTip(summary)

    # Keep KPI Slot 4 (Audit health) live and clickable
    if hasattr(owner, "metric_findings_value"):
        if blocker_count > 0:
            if review_count > 0:
                val = _tr("{blockers} severe · {anomalies} anomalies").format(
                    blockers=blocker_count, anomalies=review_count
                )
            else:
                val = _tr("{blockers} severe errors").format(blockers=blocker_count)
            color = "#B91C1C"
            sub = _tr("{affected:,} frames · click to inspect →").format(affected=affected)
        elif review_count > 0 or gap_count > 0:
            parts = []
            if review_count > 0:
                parts.append(_tr("{count} anomalies").format(count=review_count))
            if gap_count > 0:
                parts.append(_tr("{count} sparse").format(count=gap_count))
            val = " · ".join(parts)
            color = "#B45309"
            sub = _tr("No severe errors · click to review →")
        else:
            val = _tr("Healthy")
            color = "#0F766E"
            sub = _tr("No severe errors or anomalies")
        owner.metric_findings_value.setText(val)
        owner.metric_findings_value.setStyleSheet(
            f"color: {color}; font-size: 15.5px; font-weight: 700;"
        )
        if hasattr(owner, "metric_findings_sub"):
            owner.metric_findings_sub.setText(sub)


def update_analysis(owner: Any, dimension_id: str) -> None:
    """Load plots and status message for the active dimension rail selection."""
    _tr = resolve_tr(owner)
    if hasattr(owner, "evidence_stack"):
        if dimension_id == "distribution_explorer":
            owner.evidence_stack.setCurrentWidget(owner.distribution_tab)
            return
        owner.evidence_stack.setCurrentWidget(owner.analysis_panel)
    if hasattr(owner, "evidence_heading_label"):
        owner.evidence_heading_label.setText(owner._dimension_title(dimension_id))

    owner.plot_selector.blockSignals(True)
    owner.plot_selector.clear()
    owner._local_chemistry_plots = []
    owner._set_local_chemistry_controls_visible(False)
    is_local_chemistry = dimension_id == "local_chemistry"
    is_phase_evidence = dimension_id == "phase_evidence"
    is_magnetic_evidence = dimension_id == "magnetic_evidence"
    is_chemical_sro_evidence = dimension_id == "chemical_sro_evidence"
    if owner._result is None:
        owner._active_plots = []
        status_text = _tr("No audit result is loaded.")
    elif dimension_id == OVERVIEW_KEY:
        owner._active_plots = [
            owner._localized_plot(plot)
            for dimension in owner._result.dimensions
            if dimension.status != AuditStatus.UNAVAILABLE
            for plot in dimension.plots
        ]
        status_text = ""
        if not owner._active_plots:
            status_text = _tr("No numeric distribution available.")
    elif is_phase_evidence:
        owner._active_plots = owner._phase_evidence_plots()
        status_text = owner._phase_evidence_status_text()
    elif is_magnetic_evidence:
        owner._active_plots = owner._magnetic_evidence_plots()
        status_text = owner._magnetic_evidence_status_text()
    elif is_chemical_sro_evidence:
        owner._active_plots = owner._chemical_sro_evidence_plots()
        status_text = owner._chemical_sro_evidence_status_text()
    else:
        dimension = owner._dimensions.get(dimension_id)
        if dimension is not None and dimension.status == AuditStatus.UNAVAILABLE:
            owner._active_plots = []
        else:
            owner._active_plots = (
                [owner._localized_plot(plot) for plot in dimension.plots]
                if dimension is not None
                else []
            )
        if is_local_chemistry and owner._active_plots:
            owner._local_chemistry_plots = owner._active_plots
            owner._configure_local_chemistry_selectors()
            owner._active_plots = owner._selected_local_chemistry_plots()
            status_text = owner._local_chemistry_status_text()
        elif dimension is not None and dimension.reason:
            status_text = owner._localized_dimension_reason(dimension)
        elif not owner._active_plots:
            status_text = _tr("No numeric distribution available.")
        else:
            status_text = ""

    for plot in owner._active_plots:
        owner.plot_selector.addItem(owner._plot_selector_text(plot))
    owner.plot_selector.setCurrentIndex(0 if owner._active_plots else -1)
    owner.plot_selector.blockSignals(False)
    has_plot = bool(owner._active_plots)
    show_selector = has_plot and len(owner._active_plots) > 1
    owner.plot_selector_label.setVisible(show_selector)
    owner.plot_selector.setVisible(show_selector)
    owner.analysis_status_label.setText(status_text)
    owner.analysis_status_label.setVisible(bool(status_text))
    owner.chart_widget.setVisible(has_plot)
    owner.chart_selection_label.setVisible(has_plot)
    owner.chart_selection_label.clear()
    owner._show_selected_plot()
    if hasattr(owner, "_update_magnetic_sro_panel"):
        owner._update_magnetic_sro_panel(
            visible=is_magnetic_evidence or is_chemical_sro_evidence,
            chemical_only=is_chemical_sro_evidence,
        )
    if hasattr(owner, "evidence_lower_box"):
        show_lower = (
            (hasattr(owner, "sro_evidence_panel") and owner.sro_evidence_panel.isVisible())
            or (hasattr(owner, "ward_table") and owner.ward_table.isVisible())
        )
        owner.evidence_lower_box.setVisible(show_lower)
        owner.chart_send_button.setVisible(has_plot or show_lower)
    else:
        owner.chart_send_button.setVisible(has_plot)


def configure_local_chemistry_selectors(owner: Any) -> None:
    """Populate scope and center-element dropdowns for local-chemistry plots."""
    _tr = resolve_tr(owner)
    available_scopes = [
        scope
        for scope in ("angular", "radial")
        if any(
            plot.get("scope") == scope for plot in owner._local_chemistry_plots
        )
    ]
    owner.local_scope_selector.blockSignals(True)
    owner.local_scope_selector.clear()
    for scope in available_scopes:
        label = (
            _tr("Angular neighbors")
            if scope == "angular"
            else _tr("Radial neighbors")
        )
        owner.local_scope_selector.addItem(label, userData=scope)
    default_index = owner.local_scope_selector.findData("angular")
    owner.local_scope_selector.setCurrentIndex(
        default_index if default_index >= 0 else (0 if available_scopes else -1)
    )
    owner.local_scope_selector.blockSignals(False)
    owner._fit_combo_to_contents(owner.local_scope_selector, 116)
    owner._populate_local_center_selector()
    owner._set_local_chemistry_controls_visible(bool(available_scopes))


def populate_local_center_selector(
    owner: Any, preferred: str | None = None
) -> None:
    """Populate center-element choices for the currently active cutoff scope."""
    scope = owner.local_scope_selector.currentData()
    centers: list[str] = []
    for plot in owner._local_chemistry_plots:
        center = plot.get("center_element")
        if (
            plot.get("scope") == scope
            and isinstance(center, str)
            and center not in centers
        ):
            centers.append(center)

    owner.local_center_selector.blockSignals(True)
    owner.local_center_selector.clear()
    for center in centers:
        owner.local_center_selector.addItem(center, userData=center)
    preferred_index = owner.local_center_selector.findData(preferred)
    owner.local_center_selector.setCurrentIndex(
        preferred_index if preferred_index >= 0 else (0 if centers else -1)
    )
    owner.local_center_selector.blockSignals(False)
    owner._fit_combo_to_contents(owner.local_center_selector, 72)


def refresh_local_chemistry_analysis(owner: Any) -> None:
    """Refresh metric dropdown and active plot after local-chemistry selection changes."""
    if owner._selected_dimension_id() != "local_chemistry":
        return
    owner._active_plots = owner._selected_local_chemistry_plots()
    owner.plot_selector.blockSignals(True)
    owner.plot_selector.clear()
    for plot in owner._active_plots:
        owner.plot_selector.addItem(owner._plot_selector_text(plot))
    owner.plot_selector.setCurrentIndex(0 if owner._active_plots else -1)
    owner.plot_selector.blockSignals(False)
    has_plot = bool(owner._active_plots)
    show_selector = has_plot and len(owner._active_plots) > 1
    owner.plot_selector_label.setVisible(show_selector)
    owner.plot_selector.setVisible(show_selector)
    status_text = owner._local_chemistry_status_text()
    owner.analysis_status_label.setText(status_text)
    owner.analysis_status_label.setVisible(bool(status_text))
    owner.chart_widget.setVisible(has_plot)
    owner.chart_selection_label.setVisible(has_plot)
    owner.chart_selection_label.clear()
    owner._show_selected_plot()


def local_chemistry_status_text(owner: Any) -> str:
    """Return status prose for the active local-chemistry scope and center element."""
    _tr = resolve_tr(owner)
    scope = owner.local_scope_selector.currentText()
    center = owner.local_center_selector.currentData()
    if not scope or not isinstance(center, str):
        return _tr("No numeric distribution available.")
    return _tr(
        "Scope from the active NEP cutoffs · {scope} · center {element}. "
        "Orange marks low-frequency ranges inside the current data."
    ).format(scope=scope, element=center)


def local_metric_kind(plot: Mapping[str, Any]) -> str:
    """Extract normalized local-chemistry metric identifier from a plot payload."""
    return str(plot.get("metric_kind", plot.get("metric", "")))


def local_neighbor_element(plot: Mapping[str, Any]) -> str:
    """Extract neighbor element symbol from a local-chemistry fraction plot."""
    value = plot.get("neighbor_element")
    if isinstance(value, str) and value:
        return value
    metric = str(plot.get("metric", ""))
    if metric.startswith("neighbor_fraction_"):
        return metric.removeprefix("neighbor_fraction_")
    plot_id = str(plot.get("id", ""))
    marker = ":neighbor_fraction_"
    if marker in plot_id:
        return plot_id.rsplit(marker, 1)[1]
    center = plot.get("center_element")
    return center if isinstance(center, str) else ""


def local_metric_label(owner: Any, plot: Mapping[str, Any]) -> str:
    """Return localized label for a local-chemistry metric."""
    _tr = resolve_tr(owner)
    metric_kind = owner._local_metric_kind(plot)
    if metric_kind == "neighbor_count":
        return _tr("Neighbor count")
    if metric_kind == "neighbor_fraction" or metric_kind.startswith(
        "neighbor_fraction_"
    ):
        return _tr("{element} neighbor fraction").format(
            element=owner._local_neighbor_element(plot)
        )
    return str(plot.get("title") or plot.get("id") or _tr("Distribution"))


def plot_selector_text(owner: Any, plot: Mapping[str, Any]) -> str:
    """Return the dropdown label for a distribution plot."""
    _tr = resolve_tr(owner)
    if str(plot.get("id", "")).startswith("local_chemistry:"):
        return owner._local_metric_label(plot)
    return str(plot.get("title") or plot.get("id") or _tr("Distribution"))


def localized_dimension_reason(owner: Any, dimension: AuditDimension) -> str:
    """Localize dimension unavailability or partial-availability explanations."""
    _tr = resolve_tr(owner)
    reason = dimension.reason
    if reason == "No structures are loaded.":
        return _tr("No structures are loaded.")
    if reason == "No element information found.":
        return _tr("No element information found.")
    if reason == "No energy, force, or virial labels found.":
        return _tr("No energy, force, or virial labels found.")

    direct_translations = {
        "No active NEP model file is available.": _tr(
            "No active NEP model file is available."
        ),
        "The active NEP model file could not be read.": _tr(
            "The active NEP model file could not be read."
        ),
        "Local chemistry could not be audited from the active data.": _tr(
            "Local chemistry could not be audited from the active data."
        ),
        "Pair contacts could not be audited from the active data.": _tr(
            "Pair contacts could not be audited from the active data."
        ),
    }
    if reason in direct_translations:
        return direct_translations[reason]

    prefix = "Available on labeled subsets only: "
    if reason.startswith(prefix) and reason.endswith("."):
        labels = reason[len(prefix) : -1]
        labels = re.sub(r"\benergy\b", _tr("energy"), labels)
        labels = re.sub(r"\bforce\b", _tr("force"), labels)
        labels = re.sub(r"\bvirial\b", _tr("virial"), labels)
        return _tr("Available on labeled subsets only: {labels}.").format(
            labels=labels
        )
    return translate_runtime_error(reason)


def localized_plot_text(owner: Any, text: str, plot_id: str) -> str:
    """Localize standard plot title and axis labels without mutating core payloads."""
    _tr = resolve_tr(owner)
    if plot_id.startswith("composition:"):
        element = plot_id.split(":", 1)[1]
        if text == f"{element} concentration distribution":
            return _tr("{element} concentration distribution").format(
                element=element
            )
    if plot_id.startswith("pair_contacts:"):
        scope_key = plot_id.split(":", 1)[1]
        scope = (
            _tr("Angular neighbors")
            if scope_key == "angular"
            else _tr("Radial neighbors")
        )
        if text == f"{scope_key.title()} element-pair contact edges":
            return _tr("{scope}: element-pair contact edges").format(
                scope=scope
            )
        if text == scope_key:
            return scope

    translations = {
        "Energy per atom distribution": _tr("Energy per atom distribution"),
        "Maximum force distribution": _tr("Maximum force distribution"),
        "Virial norm distribution": _tr("Virial norm distribution"),
        "Ward residual distribution": _tr("Ward residual distribution"),
        "Ward residual (μeV/atom)": _tr("Ward residual (μeV/atom)"),
        "Atomic fraction": _tr("Atomic fraction"),
        "Structures": _tr("Structures"),
        "Energy per atom": _tr("Energy per atom"),
        "Maximum force": _tr("Maximum force"),
        "Virial norm": _tr("Virial norm"),
        "Directed NEP-cutoff contact edges": _tr(
            "Directed NEP-cutoff contact edges"
        ),
        "Element pair": _tr("Element pair"),
    }
    return translations.get(text, text)


def localized_plot(owner: Any, plot: Mapping[str, Any]) -> dict[str, Any]:
    """Return a shallow localized copy of ``plot`` for UI rendering."""
    _tr = resolve_tr(owner)
    localized = dict(plot)
    plot_id = str(plot.get("id", ""))
    is_local_chemistry = plot_id.startswith("local_chemistry:")
    if is_local_chemistry:
        scope = (
            _tr("Angular neighbors")
            if plot.get("scope") == "angular"
            else _tr("Radial neighbors")
        )
        center = str(plot.get("center_element", ""))
        metric = owner._local_metric_label(plot)
        localized["title"] = _tr("{scope}: {center} {metric}").format(
            scope=scope,
            center=center,
            metric=metric,
        )
        localized["x_label"] = metric
        localized["y_label"] = _tr("Local environments")
    else:
        for key in ("title", "x_label", "y_label"):
            value = plot.get(key)
            if isinstance(value, str):
                localized[key] = owner._localized_plot_text(value, plot_id)

    series_items = plot.get("series")
    if isinstance(series_items, (tuple, list)):
        localized_series = []
        for series in series_items:
            if not isinstance(series, Mapping):
                localized_series.append(series)
                continue
            localized_item = dict(series)
            label = series.get("label")
            if is_local_chemistry:
                localized_item["label"] = owner._local_metric_label(plot)
            elif isinstance(label, str):
                localized_item["label"] = owner._localized_plot_text(
                    label, plot_id
                )
            localized_series.append(localized_item)
        localized["series"] = tuple(localized_series)
    return localized


def populate_ward_table(owner: Any, plot: Mapping[str, Any]) -> None:
    """Populate the per-structure Ward residual table."""
    _tr = resolve_tr(owner)
    rows = [
        (index, config, ward, ward.norm)
        for index, config, ward in plot["rows"]
    ]
    rows.sort(key=lambda row: (row[3] is None, -(row[3] or 0), row[0]))
    valid = sum(norm is not None for _, _, _, norm in rows)
    owner.ward_summary_label.setText(
        _tr(
            "Ward (μeV/atom): {valid}/{total} calculable. Small residuals at weak A and P give limited evidence about SOC response."
        ).format(valid=valid, total=plot["total_count"])
    )
    owner.ward_table.blockSignals(True)
    owner.ward_table.clearContents()
    owner.ward_table.setRowCount(len(rows))
    for row, (index, config, ward, norm) in enumerate(rows):
        issue_text = "\n".join(
            QCoreApplication.translate("WardLabels", issue)
            for issue in ward.issues
        )
        values = [str(index), config, f"{norm:.4g}" if norm is not None else "—"]
        values.extend(
            ", ".join(
                f"{value:+.4g}" if value else "0" for value in vector
            )
            if vector is not None
            else "—"
            for vector in (ward.residual, ward.virial, ward.magnetic)
        )
        for column, value in enumerate(values):
            item = QTableWidgetItem(value)
            if column == 0:
                item.setData(Qt.ItemDataRole.UserRole, index)
            if issue_text:
                item.setToolTip(issue_text)
            owner.ward_table.setItem(row, column, item)
    owner.ward_table.blockSignals(False)


def populate_slice_table(owner: Any) -> None:
    """Populate the Issues & Gaps table using crisp pill badges and active filter pills."""
    _tr = resolve_tr(owner)
    active_filter = str(getattr(owner, "_issue_filter", "all") or "all")
    is_ignored = lambda t: owner._review_states.get(owner._review_state_key(t), "pending") == "ignored"
    if active_filter == "ignored":
        filtered = [t for t in owner._topics if is_ignored(t)]
    elif active_filter == "blocker":
        filtered = [t for t in owner._topics if not is_ignored(t) and t.category == "blocker"]
    elif active_filter == "review":
        filtered = [t for t in owner._topics if not is_ignored(t) and t.category == "review"]
    elif active_filter == "gap":
        filtered = [
            t
            for t in owner._topics
            if not is_ignored(t) and t.category in {"thin", "imbalance", "redundancy"}
        ]
    else:
        filtered = [t for t in owner._topics if not is_ignored(t)] + [
            t for t in owner._topics if is_ignored(t)
        ]

    previous_topic = owner._selected_topic() if hasattr(owner, "_selected_topic") else None
    previous_key = owner._review_state_key(previous_topic) if previous_topic is not None else None

    owner.slice_table.blockSignals(True)
    owner.slice_table.clearContents()
    owner.slice_table.setRowCount(len(filtered))
    restore_row = 0
    for row, topic in enumerate(filtered):
        state = owner._review_states.get(
            owner._review_state_key(topic), "pending"
        )
        ignored = state == "ignored"
        if previous_key is not None and owner._review_state_key(topic) == previous_key:
            restore_row = row

        category_item = QTableWidgetItem(
            owner._topic_category_text(topic.category)
        )
        category_item.setData(Qt.ItemDataRole.UserRole, topic)
        foreground, background = TOPIC_CATEGORY_COLORS.get(
            topic.category, TOPIC_CATEGORY_COLORS["info"]
        )
        if ignored:
            category_item.setData(PILL_FG_ROLE, QColor("#64748B"))
            category_item.setData(PILL_BG_ROLE, QColor("#F1F5F9"))
        else:
            category_item.setData(PILL_FG_ROLE, foreground)
            category_item.setData(PILL_BG_ROLE, background)
        owner.slice_table.setItem(row, 0, category_item)

        title_item = QTableWidgetItem(topic.title)
        title_item.setToolTip(topic.title)
        if ignored:
            title_item.setForeground(QColor("#94A3B8"))
        owner.slice_table.setItem(row, 1, title_item)

        count_item = QTableWidgetItem(f"{len(topic.structure_indices):,}")
        count_item.setTextAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        if ignored:
            count_item.setForeground(QColor("#94A3B8"))
        owner.slice_table.setItem(row, 2, count_item)

        evidence_item = QTableWidgetItem(topic.observed)
        evidence_item.setToolTip(topic.observed)
        owner.slice_table.setItem(row, 3, evidence_item)

        status_label = _tr("Ignored") if ignored else _tr("To review")
        status_item = QTableWidgetItem(status_label)
        if ignored:
            status_item.setData(PILL_FG_ROLE, QColor("#64748B"))
            status_item.setData(PILL_BG_ROLE, QColor("#F1F5F9"))
        else:
            status_item.setData(PILL_FG_ROLE, QColor("#00757D"))
            status_item.setData(PILL_BG_ROLE, QColor("#EAF8F9"))
        owner.slice_table.setItem(row, 4, status_item)
    owner.slice_table.blockSignals(False)

    has_findings = bool(filtered)
    if has_findings:
        empty_msg = ""
    elif not owner._topics:
        empty_msg = _tr("No errors, anomalies, or coverage gaps detected in this dataset.")
    else:
        empty_msg = _tr("No items match the current filter.")
    owner.findings_empty_label.setText(empty_msg)
    owner.findings_empty_label.setVisible(not has_findings)
    owner.slice_table.setVisible(has_findings)
    if has_findings:
        owner.slice_table.selectRow(restore_row)
        owner._on_slice_selection_changed()
    else:
        owner._clear_evidence()


def dimension_title(owner: Any, dimension_id: str) -> str:
    """Return the localized display title for an audit dimension."""
    _tr = resolve_tr(owner)
    display_names = {
        "phase_evidence": _tr("Phases and local structure"),
        "magnetic_evidence": _tr("Magnetic order"),
        "chemical_sro_evidence": _tr("Chemical SRO"),
        "data_quality": _tr("Data quality"),
        "composition": _tr("Composition balance"),
        "config_types": _tr("Configuration types"),
        "label_ranges": _tr("Labels and extremes"),
        "local_chemistry": _tr("Local-environment support"),
        "pair_contacts": _tr("Element-pair support"),
        "distribution_explorer": _tr("Numeric fields"),
    }
    if dimension_id in display_names:
        return display_names[dimension_id]
    dimension = owner._dimensions.get(dimension_id)
    if dimension is not None:
        return dimension.title
    return dimension_id.replace("_", " ").capitalize()


def topic_category_text(owner: Any, category: str) -> str:
    """Return the plain-language badge text for an issue/gap category."""
    _tr = resolve_tr(owner)
    return {
        "blocker": _tr("Severe error"),
        "review": _tr("Likely anomaly"),
        "thin": _tr("Sparse"),
        "imbalance": _tr("Imbalanced"),
        "redundancy": _tr("Duplicate"),
        "info": _tr("Info"),
    }.get(category, category)


def status_text(owner: Any, status: AuditStatus) -> str:
    """Return the localized label for a dimension computation status."""
    _tr = resolve_tr(owner)
    return {
        AuditStatus.AVAILABLE: _tr("Ready"),
        AuditStatus.PARTIAL: _tr("Partial"),
        AuditStatus.UNAVAILABLE: _tr("Unavailable"),
    }[status]
