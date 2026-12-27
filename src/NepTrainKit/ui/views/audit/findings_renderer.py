#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Findings localization, local-chemistry controls, and review-queue rendering."""
from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, replace
from statistics import median
from typing import Any

from PySide6.QtCore import QCoreApplication, Qt
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import QHeaderView, QLabel, QTableWidgetItem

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
    set_audit_cta_emphasis,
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


_EXCLUDED_QUALITY_TOPIC_IDS = frozenset(
    {
        "data_quality:exact_duplicates",
        "label_ranges:force_high_tail",
        "label_ranges:energy_high_tail",
    }
)


def build_review_topics(owner: Any, topics: list[AuditTopic]) -> list[AuditTopic]:
    """Return genuine pre-training data-quality defects (no duplicate-group spam or quantile false alarms)."""
    del owner
    return [
        topic
        for topic in topics
        if topic.category in {"blocker", "review"}
        and topic.id not in _EXCLUDED_QUALITY_TOPIC_IDS
    ]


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
            _tr("Duplicate structures with conflicting labels"),
            _tr(
                "{count} structures share identical geometry (and spin, if present) but disagree in training labels."
            ).format(count=count),
            _tr(
                "The same physical configuration maps to inconsistent targets and needs provenance review."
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
        "data_quality:energy_baseline_split": (
            _tr("Possible energy baseline split (same formula)"),
            _tr(
                "{count} structures share identical reduced stoichiometries with a ≥ 1.5 eV/atom energy gap between clusters ({formulas})."
            ).format(
                count=count,
                formulas=", ".join(
                    f"{item.get('formula', '?')} ({float(item.get('gap_ev', item.get('gap_ev_per_atom', 0.0))):.2f} eV/at)"
                    for item in (
                        data_quality.get("energy_baseline_splits", ())
                        if isinstance(data_quality, Mapping)
                        else ()
                    )[:3]
                )
                or "—",
            ),
            _tr(
                "Mixing DFT runs with different pseudopotentials, functionals, Hubbard U, or spin-polarization settings creates contradictory energy baselines that corrupt NEP fitting."
            ),
            _tr(
                "Extreme compression or radical dissociation can also span wide energies; verify calculation provenance before removing frames."
            ),
        ),
        "data_quality:net_force_imbalance": (
            _tr("Non-zero net force (momentum drift)"),
            _tr(
                "{count} structures have a net force magnitude |ΣF| above 0.05 eV/Å."
            ).format(count=count),
            _tr(
                "Physical isolated/periodic DFT forces obey Newton's third law (ΣF ≈ 0). Large net force indicates unconverged SCF, FFT wrap-around noise, or an external field."
            ),
            _tr(
                "Verify SCF convergence and k-point/grid settings in the source DFT calculations before training."
            ),
        ),
        "data_quality:missing_mforce_on_spin": (
            _tr("Spin structures missing magnetic force labels"),
            _tr(
                "{count} structures carry valid atomic spins (spin:R:3) but lack magnetic force (mforce / force_mag) labels, while {present} spin structures include them."
            ).format(
                count=count,
                present=int(
                    data_quality.get("mforce_complete_count", 0) or 0
                )
                if isinstance(data_quality, Mapping)
                else 0,
            ),
            _tr(
                "For Spin-NEP training, mixing spin frames with and without magnetic forces can bias torque fitting across configurations."
            ),
            _tr(
                "Acceptable if intentionally training energy/force-only spin frames; otherwise recompute or filter incomplete frames."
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


def _duplicate_summary_info(owner: Any) -> tuple[int, tuple[int, ...], tuple[int, ...]]:
    """Return ``(group_count, all_duplicate_indices, redundant_copy_indices)`` for non-conflicting exact duplicates."""
    if owner._result is None:
        return 0, (), ()
    dq = owner._result.overview_metrics.get("data_quality", {})
    if isinstance(dq, Mapping):
        groups = dq.get("clean_duplicate_groups")
        if groups is None:
            groups = dq.get("duplicate_groups", ())
        if isinstance(groups, (tuple, list)) and groups:
            all_idxs = tuple(sorted({int(i) for g in groups for i in g}))
            raw_red = dq.get("redundant_duplicate_indices")
            if isinstance(raw_red, (tuple, list)) and raw_red:
                red_idxs = tuple(sorted(int(i) for i in raw_red))
            else:
                red_idxs = tuple(
                    sorted(int(i) for g in groups for i in sorted(g)[1:])
                )
            return len(groups), all_idxs, red_idxs
        if dq.get("clean_duplicate_groups") is not None:
            return 0, (), ()
    dup_slice = next(
        (s for s in owner._all_slices if s.id == "data_quality:exact_duplicates"),
        None,
    )
    if dup_slice is not None and dup_slice.structure_indices:
        idxs = tuple(sorted(int(i) for i in dup_slice.structure_indices))
        return 1, idxs, idxs[1:]
    return 0, (), ()


def update_review_summary(owner: Any) -> None:
    """Refresh KPI health pills, Quality Check tab badge, duplicate summary bar, and filter counts."""
    _tr = resolve_tr(owner)
    is_ignored = lambda t: owner._review_states.get(owner._review_state_key(t), "pending") == "ignored"
    active_topics = [topic for topic in owner._topics if not is_ignored(topic)]
    ignored_topics = [topic for topic in owner._topics if is_ignored(topic)]

    blocker_count = sum(topic.category == "blocker" for topic in active_topics)
    review_count = sum(topic.category == "review" for topic in active_topics)
    affected = len(
        {
            index
            for topic in active_topics
            for index in topic.structure_indices
        }
    )
    dup_group_count, all_dup_indices, redundant_dup_indices = _duplicate_summary_info(owner)
    owner._all_duplicate_indices = list(all_dup_indices)
    owner._redundant_duplicate_indices = list(redundant_dup_indices)

    if hasattr(owner, "duplicate_summary_bar"):
        has_dups = dup_group_count > 0 and len(all_dup_indices) > 0
        owner.duplicate_summary_bar.setVisible(has_dups)
        if has_dups:
            owner.duplicate_summary_label.setText(
                _tr(
                    "Exact duplicates (matching geometry & spin): {groups} groups · {total:,} frames ({redundant:,} redundant copies)."
                ).format(
                    groups=dup_group_count,
                    total=len(all_dup_indices),
                    redundant=len(redundant_dup_indices),
                )
            )
            owner._set_fitted_button_text(
                owner.select_redundant_duplicates_button,
                _tr("Select {count:,} redundant copies").format(
                    count=len(redundant_dup_indices)
                ),
            )
            owner.select_redundant_duplicates_button.setEnabled(bool(redundant_dup_indices))
            owner._set_fitted_button_text(
                owner.select_all_duplicates_button,
                _tr("View all {count:,} frames").format(count=len(all_dup_indices)),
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
            _tr("Needs check {count}").format(count=review_count)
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
        owner.health_gap_pill.setVisible(dup_group_count > 0)
        owner.health_gap_pill.setText(
            _tr("Duplicates {count}").format(count=dup_group_count)
        )
        if dup_group_count > 0:
            _style_health_pill(
                owner.health_gap_pill,
                fg="#6D28D9", bg="#F3EFFE", border="#DDD6FE", hover_bg="#EDE9FE",
            )

    filter_buttons = getattr(owner, "issue_filter_buttons", None)
    if isinstance(filter_buttons, Mapping):
        counts_map = {
            "all": (_tr("All ({count})"), len(owner._topics)),
            "blocker": (_tr("Severe errors ({count})"), blocker_count),
            "review": (_tr("Needs check ({count})"), review_count),
            "ignored": (_tr("Ignored ({count})"), len(ignored_topics)),
        }
        for key, (tmpl, cnt) in counts_map.items():
            btn = filter_buttons.get(key)
            if btn is not None:
                btn.setText(tmpl.format(count=cnt))

    summary_parts = [
        _tr("{pending} to check · {affected:,} affected frames").format(
            pending=len(active_topics),
            affected=affected,
        )
    ]
    if dup_group_count > 0:
        summary_parts.append(
            _tr("{count:,} redundant duplicates").format(count=len(redundant_dup_indices))
        )
    if ignored_topics:
        summary_parts.append(_tr("{count} ignored").format(count=len(ignored_topics)))
    summary = " · ".join(summary_parts)
    owner.review_summary_label.setText(summary)

    quality_pill = getattr(owner, "coverage_pill_buttons", {}).get("quality")
    if quality_pill is not None:
        badge_count = len(active_topics)
        if badge_count > 0:
            quality_pill.setText(_tr("Quality check ({count})").format(count=badge_count))
        elif dup_group_count > 0:
            quality_pill.setText(_tr("Quality check · {count} dup").format(count=dup_group_count))
        else:
            quality_pill.setText(_tr("Quality check"))

    if hasattr(owner, "overview_review_button"):
        owner.overview_review_button.setText(
            _tr("Quality check ({count})").format(count=len(active_topics))
        )
        owner.overview_review_button.setToolTip(summary)

    # Keep KPI Slot 4 (Audit health) crisp, truthful, and clickable
    if hasattr(owner, "metric_findings_value"):
        if blocker_count > 0:
            if review_count > 0:
                val = _tr("{blockers} severe · {anomalies} to check").format(
                    blockers=blocker_count, anomalies=review_count
                )
            else:
                val = _tr("{blockers} severe errors").format(blockers=blocker_count)
            color = "#B91C1C"
            sub = _tr("{affected:,} frames · click to inspect →").format(affected=affected)
        elif review_count > 0:
            val = _tr("{count} items to check").format(count=review_count)
            color = "#B45309"
            sub = _tr("No severe errors · click to review →")
        elif dup_group_count > 0:
            val = _tr("Healthy · {count} duplicate groups").format(count=dup_group_count)
            color = "#0F766E"
            sub = _tr("No severe errors · click to deduplicate →")
        else:
            val = _tr("Healthy")
            color = "#0F766E"
            sub = _tr("Ready for training")
        owner.metric_findings_value.setText(val)
        owner.metric_findings_value.setStyleSheet(
            f"color: {color}; font-size: 15.5px; font-weight: 700;"
        )
        if hasattr(owner, "metric_findings_sub"):
            owner.metric_findings_sub.setText(sub)


def update_analysis(owner: Any, dimension_id: str) -> None:
    """Load plots and status message for the active embedded evidence dimension (with per-result caching)."""
    _tr = resolve_tr(owner)
    if dimension_id == "distribution_explorer":
        if hasattr(owner, "coverage_stage_stack") and hasattr(owner, "distribution_tab"):
            owner.coverage_stage_stack.setCurrentWidget(owner.distribution_tab)
        return
    if hasattr(owner, "evidence_heading_label"):
        owner.evidence_heading_label.setText(owner._dimension_title(dimension_id))

    is_local_chemistry = dimension_id == "local_chemistry"
    is_phase_evidence = dimension_id == "phase_evidence"
    is_magnetic_evidence = dimension_id == "magnetic_evidence"
    is_chemical_sro_evidence = dimension_id == "chemical_sro_evidence"
    is_ward_only = dimension_id == "ward_residual"

    cache = getattr(owner, "_analysis_plots_cache", None)
    if not isinstance(cache, dict):
        cache = {}
        owner._analysis_plots_cache = cache
    result_key = id(owner._result) if owner._result is not None else 0
    dim_cache_key = (result_key, dimension_id)

    # Fast path: returning to the exact same rendered dimension for the same AuditResult
    if (
        owner._result is not None
        and not is_local_chemistry
        and getattr(owner, "_last_rendered_analysis_key", None) == dim_cache_key
        and owner._active_plots
    ):
        if (
            hasattr(owner, "evidence_lower_box")
            and not owner.evidence_lower_box.isHidden()
            and hasattr(owner, "evidence_vsplit")
        ):
            avail = owner.evidence_vsplit.height()
            if avail > 200:
                chart_h = max(180, min(255, int(avail * 0.48)))
                owner.evidence_vsplit.setSizes([chart_h, max(110, avail - chart_h)])
        return

    owner.plot_selector.blockSignals(True)
    owner.plot_selector.clear()
    owner._local_chemistry_plots = []
    owner._set_local_chemistry_controls_visible(False)

    if owner._result is None:
        owner._active_plots = []
        status_text = _tr("No audit result is loaded.")
    elif not is_local_chemistry and dim_cache_key in cache:
        cached_plots, status_text = cache[dim_cache_key]
        owner._active_plots = list(cached_plots)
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
        cache[dim_cache_key] = (tuple(owner._active_plots), status_text)
    elif is_phase_evidence:
        owner._active_plots = owner._phase_evidence_plots()
        status_text = owner._phase_evidence_status_text()
        cache[dim_cache_key] = (tuple(owner._active_plots), status_text)
    elif is_magnetic_evidence:
        owner._active_plots = owner._magnetic_evidence_plots()
        status_text = owner._magnetic_evidence_status_text()
        cache[dim_cache_key] = (tuple(owner._active_plots), status_text)
    elif is_chemical_sro_evidence:
        owner._active_plots = owner._chemical_sro_evidence_plots()
        status_text = owner._chemical_sro_evidence_status_text()
        cache[dim_cache_key] = (tuple(owner._active_plots), status_text)
    elif is_ward_only:
        ward_plot = owner._plot_by_id("label_ranges:ward_residual") if hasattr(owner, "_plot_by_id") else None
        if ward_plot is not None:
            owner._active_plots = [owner._localized_plot(ward_plot)]
            scatter = _ward_r_vs_p_scatter(owner, ward_plot)
            if scatter is not None:
                owner._active_plots.append(scatter)
            status_text = ""
        else:
            owner._active_plots = []
            status_text = _tr("Ward residual data is unavailable.")
        cache[dim_cache_key] = (tuple(owner._active_plots), status_text)
    else:
        dimension = owner._dimensions.get(dimension_id)
        if is_local_chemistry:
            raw_key = (result_key, "local_chemistry_localized")
            if raw_key in cache:
                base_plots, extra_pair_plots = cache[raw_key]
            else:
                if dimension is not None and dimension.status == AuditStatus.UNAVAILABLE:
                    base_plots = ()
                else:
                    base_plots = tuple(
                        owner._localized_plot(plot) for plot in dimension.plots
                    ) if dimension is not None else ()
                pair_dim = owner._dimensions.get("pair_contacts")
                extra_pair_plots = tuple(
                    owner._localized_plot(p) for p in pair_dim.plots
                ) if (pair_dim is not None and pair_dim.status != AuditStatus.UNAVAILABLE) else ()
                cache[raw_key] = (base_plots, extra_pair_plots)
            if base_plots:
                owner._local_chemistry_plots = list(base_plots)
                owner._configure_local_chemistry_selectors()
                owner._active_plots = owner._selected_local_chemistry_plots() + list(extra_pair_plots)
                status_text = owner._local_chemistry_status_text()
            elif extra_pair_plots:
                owner._active_plots = list(extra_pair_plots)
                status_text = ""
            elif dimension is not None and dimension.reason:
                owner._active_plots = []
                status_text = owner._localized_dimension_reason(dimension)
            else:
                owner._active_plots = []
                status_text = _tr("No numeric distribution available.")
        else:
            if dimension is not None and dimension.status == AuditStatus.UNAVAILABLE:
                owner._active_plots = []
            else:
                owner._active_plots = (
                    [owner._localized_plot(plot) for plot in dimension.plots]
                    if dimension is not None
                    else []
                )
            if dimension is not None and dimension.reason:
                status_text = owner._localized_dimension_reason(dimension)
            elif not owner._active_plots:
                status_text = _tr("No numeric distribution available.")
            else:
                status_text = ""
            cache[dim_cache_key] = (tuple(owner._active_plots), status_text)

    owner._last_rendered_analysis_key = dim_cache_key if owner._result is not None else None

    for plot in owner._active_plots:
        owner.plot_selector.addItem(owner._plot_selector_text(plot))
    owner.plot_selector.setCurrentIndex(0 if owner._active_plots else -1)
    owner.plot_selector.blockSignals(False)
    has_plot = bool(owner._active_plots)
    show_selector = has_plot and len(owner._active_plots) > 1
    owner.plot_selector_label.setVisible(show_selector)
    owner.plot_selector.setVisible(show_selector)
    if hasattr(owner.chart_widget, "set_hide_inline_title"):
        owner.chart_widget.set_hide_inline_title(show_selector)
    owner.analysis_status_label.setText(status_text)
    owner.analysis_status_label.setVisible(bool(status_text))

    # Show crisp inline CTA banner when Phase / Magnetic / SRO hasn't been analyzed yet
    if hasattr(owner, "evidence_prompt_banner"):
        is_analyzable_dim = is_phase_evidence or is_magnetic_evidence or is_chemical_sro_evidence
        meta_key = (
            "phase_inventory"
            if is_phase_evidence
            else ("magnetic_inventory" if is_magnetic_evidence else "chemical_sro_inventory")
        )
        meta = (
            owner._result.overview_metrics.get(meta_key, {})
            if owner._result is not None
            else {}
        )
        is_pending = isinstance(meta, Mapping) and meta.get("status") == "pending"
        is_unavailable_no_data = isinstance(meta, Mapping) and meta.get("status") in {
            "no-spin",
            "single-element",
        }
        show_prompt = (
            owner._result is not None
            and is_analyzable_dim
            and not has_plot
            and not is_pending
            and not is_unavailable_no_data
        )
        owner.evidence_prompt_banner.setVisible(show_prompt)
        if show_prompt:
            owner.analysis_status_label.setVisible(False)

    owner.chart_widget.setVisible(has_plot)
    owner.chart_selection_label.setVisible(has_plot)
    owner.chart_selection_label.clear()
    owner._show_selected_plot()
    if hasattr(owner, "_update_magnetic_sro_panel"):
        owner._update_magnetic_sro_panel(
            visible=is_magnetic_evidence or is_chemical_sro_evidence,
            chemical_only=is_chemical_sro_evidence,
        )
    if hasattr(owner, "_update_evidence_detail_panel"):
        owner._update_evidence_detail_panel(dimension_id)
    if hasattr(owner, "evidence_lower_box"):
        show_lower = (
            (hasattr(owner, "sro_evidence_panel") and not owner.sro_evidence_panel.isHidden())
            or (hasattr(owner, "ward_table") and not owner.ward_table.isHidden())
            or (
                hasattr(owner, "evidence_detail_panel")
                and not owner.evidence_detail_panel.isHidden()
            )
        )
        owner.evidence_lower_box.setVisible(show_lower)
        if hasattr(owner, "evidence_vsplit"):
            if show_lower:
                avail = owner.evidence_vsplit.height()
                if avail > 200:
                    chart_h = max(180, min(255, int(avail * 0.48)))
                    owner.evidence_vsplit.setSizes([chart_h, max(110, avail - chart_h)])
            owner.evidence_vsplit.updateGeometry()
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
    if hasattr(owner.chart_widget, "set_hide_inline_title"):
        owner.chart_widget.set_hide_inline_title(show_selector)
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
        "Short-range interatomic pair distances": _tr(
            "Short-range interatomic pair distances"
        ),
        "Pair distance (Å)": _tr("Pair distance (Å)"),
        "Pair occurrences": _tr("Pair occurrences"),
        "Interatomic pair distance distribution (≤ 4.2 Å)": _tr(
            "Interatomic pair distance distribution (≤ 4.2 Å)"
        ),
        "Interatomic distance (Å)": _tr("Interatomic distance (Å)"),
        "Pair count": _tr("Pair count"),
        "Net force magnitude |ΣF| distribution": _tr(
            "Net force magnitude |ΣF| distribution"
        ),
        "Net force |ΣF| (eV/Å)": _tr("Net force |ΣF| (eV/Å)"),
        "|ΣF| (eV/Å)": _tr("Net force |ΣF| (eV/Å)"),
        "Energy per atom (eV/atom)": _tr("Energy per atom (eV/atom)"),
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
    if plot_id == "data_quality:energy_baseline_split":
        m = re.match(r"^Energy baseline split in (.+?) \(gap ([0-9.]+) eV/atom\)$", text)
        if m:
            return _tr("Energy baseline split in {formula} (gap {gap} eV/atom)").format(
                formula=m.group(1), gap=m.group(2)
            )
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


def _ward_r_vs_p_scatter(
    owner: Any, ward_plot: Mapping[str, Any]
) -> dict[str, Any] | None:
    """Build an intuitive |r| vs |P| scatter plot showing SOC signal strength vs Ward residual."""
    import numpy as np
    from NepTrainKit.ui.widgets.audit_chart import SCATTER_PALETTE

    _tr = resolve_tr(owner)
    rows = ward_plot.get("rows", ())
    grouped: dict[str, tuple[str, list[float], list[float], list[int]]] = {}
    unlabeled = _tr("(Unlabeled)")
    for idx, cfg, ward in rows:
        norm_r = getattr(ward, "norm", None)
        mag_vec = getattr(ward, "magnetic", None)
        if norm_r is None or mag_vec is None:
            continue
        p_norm = float(np.linalg.norm(np.asarray(mag_vec, dtype=np.float64)))
        r_val = float(norm_r)
        if not (np.isfinite(p_norm) and np.isfinite(r_val)):
            continue
        gid = str(cfg or "").strip() or "__unlabeled__"
        disp = unlabeled if gid == "__unlabeled__" else gid
        if gid not in grouped:
            grouped[gid] = (disp, [], [], [])
        grouped[gid][1].append(p_norm)
        grouped[gid][2].append(r_val)
        grouped[gid][3].append(int(idx))
    if not grouped:
        return None
    sorted_groups = sorted(grouped.items(), key=lambda kv: (-len(kv[1][1]), kv[0]))
    return {
        "kind": "scatter_2d",
        "id": "label_ranges:ward_r_vs_p",
        "title": _tr("Ward residual |r| vs magnetic torque |P|"),
        "x_label": _tr("Magnetic torque |P| (μeV/atom)"),
        "y_label": _tr("Ward residual |r| (μeV/atom)"),
        "rows": rows,
        "total_count": ward_plot.get("total_count", len(rows)),
        "groups": tuple(
            {
                "id": gid,
                "label": disp,
                "color": SCATTER_PALETTE[i % len(SCATTER_PALETTE)],
                "x": xs,
                "y": ys,
                "indices": idxs,
            }
            for i, (gid, (disp, xs, ys, idxs)) in enumerate(sorted_groups)
        ),
    }


def populate_ward_table(owner: Any, plot: Mapping[str, Any]) -> None:
    """Populate the Ward KPI strip and top-worst residual table (capped to 100 rows on huge datasets)."""
    import numpy as np

    _tr = resolve_tr(owner)
    rows = [
        (index, config, ward, ward.norm)
        for index, config, ward in plot["rows"]
    ]
    rows.sort(key=lambda row: (row[3] is None, -(row[3] or 0), row[0]))
    valid_norms = [float(norm) for _, _, _, norm in rows if norm is not None]
    valid = len(valid_norms)
    total = int(plot.get("total_count", len(rows)))

    if hasattr(owner, "ward_kpi_values"):
        owner.ward_kpi_values["calculable"].setText(f"{valid:,} / {total:,}")
        if valid_norms:
            arr = np.asarray(valid_norms, dtype=np.float64)
            med = float(np.median(arr))
            p95 = float(np.percentile(arr, 95))
            mx = float(np.max(arr))
            high_cnt = int(np.count_nonzero(arr > 1.0))
            owner.ward_kpi_values["median"].setText(f"{med:.3g}")
            owner.ward_kpi_values["p95_max"].setText(f"{p95:.3g} / {mx:.3g}")
            owner.ward_kpi_values["high"].setText(f"{high_cnt:,}")
        else:
            owner.ward_kpi_values["median"].setText("—")
            owner.ward_kpi_values["p95_max"].setText("—")
            owner.ward_kpi_values["high"].setText("0")

    max_rows = 100
    display_rows = rows[:max_rows] if len(rows) > max_rows else rows
    if len(rows) > max_rows:
        owner.ward_summary_label.setText(
            _tr(
                "Showing top {shown} highest-residual frames out of {total:,} ({valid:,} calculable). "
                "Double-click any row to inspect in Dataset Display."
            ).format(shown=len(display_rows), total=total, valid=valid)
        )
    else:
        owner.ward_summary_label.setText(
            _tr(
                "Ward (μeV/atom): {valid}/{total} calculable. Small residuals at weak A and P give limited evidence about SOC response."
            ).format(valid=valid, total=total)
        )
    owner.ward_table.blockSignals(True)
    owner.ward_table.setUpdatesEnabled(False)
    try:
        owner.ward_table.clearContents()
        owner.ward_table.setRowCount(len(display_rows))
        for row, (index, config, ward, norm) in enumerate(display_rows):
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
                if column in {0, 2}:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                if issue_text:
                    item.setToolTip(issue_text)
                owner.ward_table.setItem(row, column, item)
    finally:
        owner.ward_table.setUpdatesEnabled(True)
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
        empty_msg = _tr("No pre-training data-quality defects detected. Ready for training.")
    else:
        empty_msg = _tr("No items match the current filter.")
    owner.findings_empty_label.setText(empty_msg)
    owner.findings_empty_label.setVisible(not has_findings)
    owner.slice_table.setVisible(has_findings)
    if hasattr(owner, "evidence_panel"):
        owner.evidence_panel.setVisible(bool(owner._topics))
    if has_findings:
        owner.slice_table.selectRow(restore_row)
        owner._on_slice_selection_changed()
    else:
        owner._clear_evidence()


def apply_review_topic_cta_hierarchy(
    owner: Any, topic: AuditTopic | None, count: int
) -> None:
    """Promote Make Dataset CTA for coverage gaps and Dataset Display cleaning CTA for anomalies."""
    _tr = resolve_tr(owner)
    is_gap = topic is not None and topic.category in {"thin", "imbalance"}
    make_btn = getattr(owner, "send_to_make_dataset_button", None)
    inspect_btn = getattr(owner, "send_button", None)
    if inspect_btn is not None:
        if is_gap:
            inspect_text = _tr("Inspect existing {count} frames").format(count=count)
        else:
            inspect_text = _tr("Inspect {count} frames in Dataset Display").format(
                count=count
            )
        owner._set_fitted_button_text(inspect_btn, inspect_text)
        set_audit_cta_emphasis(inspect_btn, primary=not is_gap)
    if make_btn is not None:
        make_text = (
            _tr("Sample in Make Dataset") if is_gap else _tr("Send to Make Dataset")
        )
        owner._set_fitted_button_text(make_btn, make_text)
        set_audit_cta_emphasis(make_btn, primary=is_gap)


def dimension_title(owner: Any, dimension_id: str) -> str:
    """Return the localized display title for an audit dimension."""
    _tr = resolve_tr(owner)
    display_names = {
        "phase_evidence": _tr("Phases and local structure"),
        "magnetic_evidence": _tr("Magnetic order"),
        "chemical_sro_evidence": _tr("Chemical SRO"),
        "ward_residual": _tr("Ward consistency"),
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


_STAT_CHIP_STYLES: dict[str, tuple[str, str, str]] = {
    "danger": ("#B91C1C", "#FEF2F2", "#FECACA"),
    "warn": ("#B45309", "#FFFBEB", "#FDE68A"),
    "teal": ("#0F766E", "#F0FDFA", "#99F6E4"),
    "neutral": ("#334155", "#F8FAFC", "#E2E8F0"),
}


def _fmt_delta(value: Any, *, digits: int = 2) -> str:
    if value is None:
        return "—"
    try:
        num = float(value)
    except Exception:
        return "—"
    if num >= 100.0:
        return f"{num:.1f}"
    if num >= 1.0:
        return f"{num:.{digits}f}"
    if num >= 0.01:
        return f"{num:.3f}"
    return f"{num:.2e}"


def _fmt_frame_ids(indices: Any, *, limit: int = 4) -> str:
    items = [int(i) for i in (indices or ())]
    if not items:
        return "—"
    shown = ", ".join(f"#{i}" for i in items[:limit])
    extra = len(items) - limit
    return f"{shown} +{extra}" if extra > 0 else shown


def _clear_review_stats(owner: Any) -> None:
    flow = getattr(owner, "review_stats_flow", None)
    bar = getattr(owner, "review_stats_bar", None)
    if flow is not None:
        while flow.count():
            item = flow.takeAt(0)
            widget = item.widget() if item is not None else None
            if widget is not None:
                widget.hide()
                widget.setParent(None)
                widget.deleteLater()
    if bar is not None:
        bar.hide()


def _set_review_stats(owner: Any, chips: list[tuple[str, str]]) -> None:
    _clear_review_stats(owner)
    flow = getattr(owner, "review_stats_flow", None)
    bar = getattr(owner, "review_stats_bar", None)
    if flow is None or bar is None or not chips:
        return
    for text, tone in chips:
        fg, bg, border = _STAT_CHIP_STYLES.get(tone, _STAT_CHIP_STYLES["neutral"])
        pill = QLabel(text, bar)
        pill.setStyleSheet(
            f"QLabel {{ color: {fg}; background: {bg}; border: 1px solid {border}; "
            "border-radius: 5px; font-size: 11px; font-weight: 600; padding: 2px 7px; }"
        )
        flow.addWidget(pill)
    bar.show()
    flow.invalidate()
    bar.updateGeometry()


def clear_review_evidence_details(owner: Any) -> None:
    """Clear the right-side quantitative stats strip and detail table."""
    _clear_review_stats(owner)
    container = getattr(owner, "review_detail_container", None)
    table = getattr(owner, "review_detail_table", None)
    reset_btn = getattr(owner, "reset_review_selection_button", None)
    if table is not None:
        table.blockSignals(True)
        table.clearSelection()
        table.setRowCount(0)
        table.setColumnCount(0)
        table.blockSignals(False)
    if reset_btn is not None:
        reset_btn.hide()
    if container is not None:
        container.hide()


def _fallback_config_breakdown(
    owner: Any, topic: AuditTopic
) -> tuple[list[tuple[str, str]], str, list[str], list[QHeaderView.ResizeMode], list[Qt.AlignmentFlag], list[tuple[tuple[str, ...], tuple[int, ...], str, dict[int, QColor]]]]:
    _tr = resolve_tr(owner)
    indices = tuple(int(i) for i in topic.structure_indices)
    if not indices:
        return [], "", [], [], [], []
    index_set = set(indices)
    tag_map: dict[int, str] = {}
    inv = getattr(owner._result, "inventory", None) if owner._result is not None else None
    if inv is not None:
        for point in getattr(inv, "composition_points", ()) or ():
            for tag, sids in getattr(point, "config_type_indices", ()) or ():
                for sid in sids:
                    if int(sid) in index_set:
                        tag_map[int(sid)] = str(tag)
    if len(tag_map) < len(indices):
        data = getattr(owner, "_distribution_data", None)
        all_structs = getattr(getattr(data, "structure", None), "all_data", None)
        if all_structs is not None:
            total_len = len(all_structs)
            for sid in indices:
                if sid not in tag_map and 0 <= sid < total_len:
                    tag_map[sid] = str(getattr(all_structs[sid], "tag", "") or "")

    groups: dict[str, list[int]] = {}
    for sid in indices:
        raw_tag = tag_map.get(sid, "").strip()
        label = raw_tag if raw_tag else _tr("(unlabeled)")
        groups.setdefault(label, []).append(sid)

    ordered = sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    total = len(indices)
    chips = [
        (_tr("{count} affected frames").format(count=total), "danger" if topic.category == "blocker" else "warn"),
        (_tr("{count} Config_types").format(count=len(ordered)), "neutral"),
    ]
    rows = []
    for label, sids in ordered:
        pct = 100.0 * len(sids) / float(max(1, total))
        rows.append(
            (
                (label, f"{len(sids):,}", f"{pct:.1f}%", _fmt_frame_ids(sids, limit=5)),
                tuple(sids),
                f"{label}: {_fmt_frame_ids(sids, limit=20)}",
                {},
            )
        )
    return (
        chips,
        _tr("Affected breakdown by Config_type (click to select, double-click to inspect)"),
        [_tr("Config_type"), _tr("Frames"), _tr("Share"), _tr("Sample frames")],
        [
            QHeaderView.ResizeMode.Stretch,
            QHeaderView.ResizeMode.ResizeToContents,
            QHeaderView.ResizeMode.ResizeToContents,
            QHeaderView.ResizeMode.Stretch,
        ],
        [
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
        ],
        rows,
    )


def populate_review_evidence_details(owner: Any, topic: AuditTopic | None) -> bool:
    """Populate quantitative summary chips and interactive difference/breakdown table.

    Returns ``True`` when the detail table is visible and populated.
    """
    clear_review_evidence_details(owner)
    if topic is None or owner._result is None:
        return False
    container = getattr(owner, "review_detail_container", None)
    table = getattr(owner, "review_detail_table", None)
    title_lbl = getattr(owner, "review_detail_title", None)
    if container is None or table is None or title_lbl is None:
        return False

    _tr = resolve_tr(owner)
    dq = owner._result.overview_metrics.get("data_quality", {})
    dq = dq if isinstance(dq, Mapping) else {}

    chips: list[tuple[str, str]] = []
    subtitle = ""
    headers: list[str] = []
    modes: list[QHeaderView.ResizeMode] = []
    aligns: list[Qt.AlignmentFlag] = []
    rows: list[tuple[tuple[str, ...], tuple[int, ...], str, dict[int, QColor]]] = []

    if topic.id == "data_quality:label_conflicts":
        groups = dq.get("label_conflict_groups", ())
        summary = dq.get("label_conflict_summary", {})
        if isinstance(groups, (list, tuple)) and groups:
            summary = summary if isinstance(summary, Mapping) else {}
            field_counts = summary.get("field_counts", {})
            field_counts = field_counts if isinstance(field_counts, Mapping) else {}
            chips.append((_tr("{groups} conflict groups").format(groups=len(groups)), "danger"))
            cross_n = int(summary.get("cross_tag_group_count", 0) or 0)
            if cross_n > 0:
                chips.append((_tr("{count} cross-tag").format(count=cross_n), "warn"))
            if int(field_counts.get("energy", 0) or 0) > 0:
                chips.append(
                    (
                        _tr("E: {count} (max {val} meV/at)").format(
                            count=int(field_counts["energy"]),
                            val=_fmt_delta(summary.get("max_delta_e_mev_per_atom")),
                        ),
                        "danger",
                    )
                )
            if int(field_counts.get("forces", 0) or 0) > 0:
                chips.append(
                    (
                        _tr("F: {count} (max {val} eV/Å)").format(
                            count=int(field_counts["forces"]),
                            val=_fmt_delta(summary.get("max_delta_f")),
                        ),
                        "warn",
                    )
                )
            if int(field_counts.get("virial", 0) or 0) > 0:
                chips.append(
                    (
                        _tr("V: {count} (max {val})").format(
                            count=int(field_counts["virial"]),
                            val=_fmt_delta(summary.get("max_delta_v")),
                        ),
                        "neutral",
                    )
                )
            if int(field_counts.get("mforce", 0) or 0) > 0:
                chips.append(
                    (
                        _tr("Fm: {count} (max {val})").format(
                            count=int(field_counts["mforce"]),
                            val=_fmt_delta(summary.get("max_delta_mf")),
                        ),
                        "teal",
                    )
                )
            subtitle = _tr("Conflict groups (worst first · click to filter, double-click to inspect)")
            headers = [
                _tr("Frame IDs"),
                _tr("Config_type"),
                _tr("Fields"),
                _tr("ΔE (meV/at)"),
                _tr("ΔF (eV/Å)"),
                _tr("ΔV / ΔFm"),
            ]
            modes = [
                QHeaderView.ResizeMode.ResizeToContents,
                QHeaderView.ResizeMode.Stretch,
                QHeaderView.ResizeMode.ResizeToContents,
                QHeaderView.ResizeMode.ResizeToContents,
                QHeaderView.ResizeMode.ResizeToContents,
                QHeaderView.ResizeMode.ResizeToContents,
            ]
            aligns = [
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                Qt.AlignmentFlag.AlignCenter,
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
            ]
            short_field = {"energy": "E", "forces": "F", "virial": "V", "mforce": "Fm"}
            for grp in groups[:100]:
                if not isinstance(grp, Mapping):
                    continue
                g_indices = tuple(int(i) for i in grp.get("indices", ()))
                raw_tags = [str(t).strip() or _tr("(unlabeled)") for t in grp.get("config_types", ())]
                tag_str = " ↔ ".join(raw_tags[:3]) if raw_tags else _tr("(unlabeled)")
                if len(raw_tags) > 3:
                    tag_str += f" +{len(raw_tags) - 3}"
                f_tokens = [short_field.get(str(f), str(f)) for f in grp.get("fields", ())]
                fields_str = " · ".join(f_tokens) if f_tokens else "—"
                de = grp.get("delta_e_mev_per_atom")
                df = grp.get("delta_f_max")
                dv = grp.get("delta_v_max")
                dmf = grp.get("delta_mf_max")
                extra_parts = []
                if dv is not None:
                    extra_parts.append(f"V {_fmt_delta(dv)}")
                if dmf is not None:
                    extra_parts.append(f"Fm {_fmt_delta(dmf)}")
                extra_str = " · ".join(extra_parts) if extra_parts else "—"
                colors: dict[int, QColor] = {}
                if de is not None:
                    de_f = float(de)
                    colors[3] = QColor("#B91C1C") if de_f >= 10.0 else (QColor("#B45309") if de_f >= 1.0 else QColor("#64748B"))
                if df is not None:
                    df_f = float(df)
                    colors[4] = QColor("#B91C1C") if df_f >= 0.1 else (QColor("#B45309") if df_f >= 0.01 else QColor("#64748B"))
                if len(raw_tags) > 1:
                    colors[1] = QColor("#B45309")
                tip_lines = [
                    f"{grp.get('formula', '—')} · {_fmt_frame_ids(g_indices, limit=12)}",
                    f"Config_type: {', '.join(raw_tags) if raw_tags else '—'}",
                ]
                if de is not None:
                    tip_lines.append(f"ΔE = {_fmt_delta(de)} meV/atom ({_fmt_delta(grp.get('delta_e_ev'), digits=5)} eV)")
                if df is not None:
                    tip_lines.append(f"max ΔF = {_fmt_delta(df, digits=4)} eV/Å")
                if dv is not None:
                    tip_lines.append(f"max ΔV = {_fmt_delta(dv, digits=4)}")
                if dmf is not None:
                    tip_lines.append(f"max ΔFm = {_fmt_delta(dmf, digits=4)}")
                rows.append(
                    (
                        (
                            _fmt_frame_ids(g_indices, limit=3),
                            tag_str,
                            fields_str,
                            _fmt_delta(de),
                            _fmt_delta(df),
                            extra_str,
                        ),
                        g_indices,
                        "\n".join(tip_lines),
                        colors,
                    )
                )

    elif topic.id == "data_quality:short_distance":
        sd_rows = dq.get("short_distance_rows", ())
        if isinstance(sd_rows, (list, tuple)) and sd_rows:
            rmins = [float(r["r_min"]) for r in sd_rows if isinstance(r, Mapping) and r.get("r_min") is not None]
            pairs = Counter(str(r.get("pair", "—")) for r in sd_rows if isinstance(r, Mapping) and r.get("pair") not in {None, "—"})
            chips.append((_tr("{count} colliding frames").format(count=len(topic.structure_indices)), "danger"))
            if rmins:
                chips.append((_tr("Min r_min: {val} Å").format(val=f"{min(rmins):.3f}"), "danger"))
            if pairs:
                top_pair = pairs.most_common(1)[0][0]
                chips.append((_tr("Top pair: {pair}").format(pair=top_pair), "warn"))
            subtitle = _tr("Shortest-distance frames (ascending · click to select, double-click to inspect)")
            headers = [_tr("Frame"), _tr("Config_type"), _tr("Formula"), _tr("Pair"), _tr("r_min (Å)")]
            modes = [
                QHeaderView.ResizeMode.ResizeToContents,
                QHeaderView.ResizeMode.Stretch,
                QHeaderView.ResizeMode.ResizeToContents,
                QHeaderView.ResizeMode.ResizeToContents,
                QHeaderView.ResizeMode.ResizeToContents,
            ]
            aligns = [
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                Qt.AlignmentFlag.AlignCenter,
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
            ]
            for item in sd_rows:
                if not isinstance(item, Mapping):
                    continue
                sid = int(item.get("index", 0))
                tag = str(item.get("config_type", "") or "").strip() or _tr("(unlabeled)")
                r_val = item.get("r_min")
                rows.append(
                    (
                        (f"#{sid}", tag, str(item.get("formula", "—")), str(item.get("pair", "—")), _fmt_delta(r_val, digits=3)),
                        (sid,),
                        f"#{sid} · {tag} · {item.get('pair', '—')} = {_fmt_delta(r_val, digits=4)} Å",
                        {4: QColor("#B91C1C")},
                    )
                )

    elif topic.id == "data_quality:net_force_imbalance":
        nf_rows = dq.get("net_force_imbalance_rows", ())
        if isinstance(nf_rows, (list, tuple)) and nf_rows:
            vals = [float(r["net_force"]) for r in nf_rows if isinstance(r, Mapping) and r.get("net_force") is not None]
            chips.append((_tr("{count} affected frames").format(count=len(topic.structure_indices)), "warn"))
            if vals:
                chips.append((_tr("Max |ΣF|: {val} eV/Å").format(val=_fmt_delta(max(vals), digits=3)), "danger"))
                chips.append((_tr("Median |ΣF|: {val} eV/Å").format(val=_fmt_delta(median(vals), digits=3)), "neutral"))
            subtitle = _tr("Net-force drift frames (worst first · click to select, double-click to inspect)")
            headers = [_tr("Frame"), _tr("Config_type"), _tr("Formula"), _tr("Atoms"), _tr("|ΣF| (eV/Å)")]
            modes = [
                QHeaderView.ResizeMode.ResizeToContents,
                QHeaderView.ResizeMode.Stretch,
                QHeaderView.ResizeMode.ResizeToContents,
                QHeaderView.ResizeMode.ResizeToContents,
                QHeaderView.ResizeMode.ResizeToContents,
            ]
            aligns = [
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
            ]
            for item in nf_rows:
                if not isinstance(item, Mapping):
                    continue
                sid = int(item.get("index", 0))
                tag = str(item.get("config_type", "") or "").strip() or _tr("(unlabeled)")
                nf_val = item.get("net_force")
                color = QColor("#B91C1C") if nf_val is not None and float(nf_val) >= 0.5 else QColor("#B45309")
                rows.append(
                    (
                        (f"#{sid}", tag, str(item.get("formula", "—")), str(item.get("atom_count", "—")), _fmt_delta(nf_val, digits=3)),
                        (sid,),
                        f"#{sid} · {tag} · |ΣF| = {_fmt_delta(nf_val, digits=4)} eV/Å",
                        {4: color},
                    )
                )

    elif topic.id == "data_quality:energy_baseline_split":
        splits = dq.get("energy_baseline_splits", ())
        if isinstance(splits, (list, tuple)) and splits:
            gaps = [float(s.get("gap_ev", 0.0) or 0.0) for s in splits if isinstance(s, Mapping)]
            chips.append((_tr("{count} stoichiometries").format(count=len(splits)), "warn"))
            if gaps:
                chips.append((_tr("Max gap: {val} eV/at").format(val=f"{max(gaps):.2f}"), "danger"))
            chips.append((_tr("{count} affected frames").format(count=len(topic.structure_indices)), "neutral"))
            subtitle = _tr("Baseline splits by formula (click to select split frames, double-click to inspect)")
            headers = [_tr("Formula"), _tr("Gap (eV/at)"), _tr("Main median"), _tr("Split median"), _tr("Split frames")]
            modes = [
                QHeaderView.ResizeMode.Stretch,
                QHeaderView.ResizeMode.ResizeToContents,
                QHeaderView.ResizeMode.ResizeToContents,
                QHeaderView.ResizeMode.ResizeToContents,
                QHeaderView.ResizeMode.ResizeToContents,
            ]
            aligns = [
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
            ]
            for item in sorted(splits, key=lambda s: -float(s.get("gap_ev", 0.0) or 0.0)):
                if not isinstance(item, Mapping):
                    continue
                sids = tuple(int(i) for i in item.get("split_indices", ())) or tuple(topic.structure_indices)
                rows.append(
                    (
                        (
                            str(item.get("formula", "—")),
                            f"{float(item.get('gap_ev', 0.0)):.2f}",
                            f"{float(item.get('main_median', 0.0)):.3f}",
                            f"{float(item.get('split_median', 0.0)):.3f}",
                            f"{int(item.get('split_count', len(sids))):,} / {int(item.get('total_count', 0)):,}",
                        ),
                        sids,
                        f"{item.get('formula', '—')}: {_fmt_frame_ids(sids, limit=12)}",
                        {1: QColor("#B91C1C")},
                    )
                )

    elif topic.id == "data_quality:missing_mforce_on_spin":
        mf_groups = dq.get("missing_mforce_groups", ())
        if isinstance(mf_groups, (list, tuple)) and mf_groups:
            chips.append((_tr("{count} missing mforce").format(count=len(topic.structure_indices)), "warn"))
            present_n = int(dq.get("mforce_complete_count", 0) or 0)
            if present_n > 0:
                chips.append((_tr("{count} with mforce").format(count=present_n), "teal"))
            chips.append((_tr("{count} Config_types").format(count=len(mf_groups)), "neutral"))
            subtitle = _tr("Missing magnetic-force breakdown by Config_type")
            headers = [_tr("Config_type"), _tr("Missing frames"), _tr("Sample frames")]
            modes = [
                QHeaderView.ResizeMode.Stretch,
                QHeaderView.ResizeMode.ResizeToContents,
                QHeaderView.ResizeMode.Stretch,
            ]
            aligns = [
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            ]
            for item in mf_groups:
                if not isinstance(item, Mapping):
                    continue
                tag = str(item.get("config_type", "") or "").strip() or _tr("(unlabeled)")
                sids = tuple(int(i) for i in item.get("indices", ()))
                rows.append(
                    (
                        (tag, f"{int(item.get('count', len(sids))):,}", _fmt_frame_ids(sids, limit=5)),
                        sids,
                        f"{tag}: {_fmt_frame_ids(sids, limit=15)}",
                        {},
                    )
                )

    else:
        frame_map = dq.get("issue_frame_details", {})
        frame_rows = frame_map.get(topic.id, ()) if isinstance(frame_map, Mapping) else ()
        if isinstance(frame_rows, (list, tuple)) and frame_rows:
            tag_set = {str(r.get("config_type", "") or "").strip() or _tr("(unlabeled)") for r in frame_rows if isinstance(r, Mapping)}
            chips.append((_tr("{count} affected frames").format(count=len(topic.structure_indices)), "danger" if topic.category == "blocker" else "warn"))
            chips.append((_tr("{count} Config_types").format(count=len(tag_set)), "neutral"))
            subtitle = _tr("Affected frames (click to select, double-click to inspect)")
            headers = [_tr("Frame"), _tr("Config_type"), _tr("Formula"), _tr("Detail")]
            modes = [
                QHeaderView.ResizeMode.ResizeToContents,
                QHeaderView.ResizeMode.Stretch,
                QHeaderView.ResizeMode.ResizeToContents,
                QHeaderView.ResizeMode.Stretch,
            ]
            aligns = [
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            ]
            for item in frame_rows:
                if not isinstance(item, Mapping):
                    continue
                sid = int(item.get("index", 0))
                tag = str(item.get("config_type", "") or "").strip() or _tr("(unlabeled)")
                detail = str(item.get("detail", "") or "—")
                rows.append(
                    (
                        (f"#{sid}", tag, str(item.get("formula", "—")), detail),
                        (sid,),
                        f"#{sid} · {tag} · {detail}",
                        {3: QColor("#B91C1C")},
                    )
                )

    if not rows:
        chips, subtitle, headers, modes, aligns, rows = _fallback_config_breakdown(owner, topic)

    _set_review_stats(owner, chips)
    if not rows:
        return False

    title_lbl.setText(subtitle)
    table.blockSignals(True)
    table.clearSelection()
    table.setColumnCount(len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.setRowCount(len(rows))
    header = table.horizontalHeader()
    header.setMinimumSectionSize(56)
    for col, mode in enumerate(modes):
        header.setSectionResizeMode(col, mode)

    bold_font = QFont(table.font())
    bold_font.setWeight(QFont.Weight.DemiBold)
    for r_idx, (cells, sids, tip, col_colors) in enumerate(rows):
        for c_idx, text in enumerate(cells):
            cell_item = QTableWidgetItem(text)
            cell_item.setTextAlignment(aligns[c_idx])
            cell_item.setToolTip(tip)
            if c_idx == 0:
                cell_item.setData(Qt.ItemDataRole.UserRole, tuple(sids))
            if c_idx in col_colors:
                cell_item.setForeground(col_colors[c_idx])
                cell_item.setFont(bold_font)
            table.setItem(r_idx, c_idx, cell_item)
        table.setRowHeight(r_idx, 30)
    table.blockSignals(False)
    container.show()
    return True
