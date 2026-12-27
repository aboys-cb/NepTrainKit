"""Structured, privacy-redacted JSON audit summary and headless loader.

This module is pure Python with zero Qt dependencies. It supports:

1. Loading EXTXYZ/XYZ datasets into a minimal read-only adapter compatible with
   :func:`NepTrainKit.core.audit.engine.build_audit` without instantiating
   ``ResultData`` or importing ``PySide6``.
2. Converting an :class:`~NepTrainKit.core.audit.result.AuditRun` into a
   versioned, JSON-serializable summary payload suitable for CLI pipelines and
   downstream AI assistants, with local paths, project names, and raw atomic
   coordinates stripped by default.
"""

from __future__ import annotations

import errno
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Any

import numpy as np

from NepTrainKit.core.geometry_cache import GeometrySnapshot, StructureGeometryCache
from NepTrainKit.core.structure import Structure

from .engine import build_audit
from .findings import canonical_findings
from .magnetic_inventory import (
    MAGNETIC_PARTITION_LABELS,
    magnetic_partition_label,
    summarize_magnetic_inventory,
)
from .sro_inventory import (
    CHEMICAL_SRO_PARTITION_LABELS,
    chemical_sro_partition_label,
    summarize_chemical_sro_inventory,
)
from .phase_inventory import (
    PHASE_PARTITION_LABELS,
    phase_partition_label,
    summarize_phase_inventory,
)
from .report import DISCLAIMER
from .result import (
    AuditContext,
    AuditDimension,
    AuditFinding,
    AuditFindingKind,
    AuditRun,
    AuditScopeKind,
    AuditSeverity,
    AuditSlice,
)

__all__ = [
    "AUDIT_SUMMARY_SCHEMA_VERSION",
    "DEFAULT_MAX_INDEX_SAMPLES",
    "HeadlessAuditDataset",
    "HeadlessStructureAdapter",
    "build_audit_summary_payload",
    "format_audit_summary_text",
    "load_headless_audit_dataset",
    "run_headless_audit",
]

AUDIT_SUMMARY_SCHEMA_VERSION = 1
DEFAULT_MAX_INDEX_SAMPLES = 20
_MAX_CONFIG_TYPE_SUMMARY_ITEMS = 50

_SEVERITY_RANK = {
    AuditSeverity.HIGH: 0,
    AuditSeverity.MEDIUM: 1,
    AuditSeverity.LOW: 2,
    AuditSeverity.INFO: 3,
}

_FALLBACK_SEVERITY_BY_KIND = {
    AuditFindingKind.BLOCKER: AuditSeverity.HIGH,
    AuditFindingKind.REVIEW: AuditSeverity.MEDIUM,
    AuditFindingKind.EVIDENCE: AuditSeverity.INFO,
    AuditFindingKind.UNAVAILABLE: AuditSeverity.INFO,
}


@dataclass(frozen=True)
class _VersionToken:
    """Minimal version holder compatible with ``context._fingerprint_versioned_source``."""

    version: int = 0


class HeadlessStructureAdapter:
    """Minimal read-only structure container accepted by ``build_audit``."""

    def __init__(self, structures: Sequence[Structure]) -> None:
        self.all_data: tuple[Structure, ...] = tuple(structures)
        self.now_indices: tuple[int, ...] = tuple(range(len(self.all_data)))
        self.data = _VersionToken(version=0)
        self._geometry_cache = StructureGeometryCache(self.all_data)

    @property
    def now_data(self) -> tuple[Structure, ...]:
        return self.all_data

    def geometry_snapshot(
        self,
        source_indices: Sequence[int] | np.ndarray | None = None,
    ) -> GeometrySnapshot:
        return self._geometry_cache.snapshot(source_indices)

    def cached_geometry_analysis(self, namespace: str, key: Any, build: Any) -> tuple[Any, bool]:
        return self._geometry_cache.analysis_result(namespace, key, build)


class HeadlessAuditDataset:
    """Lightweight read-only dataset adapter for headless ``build_audit`` runs."""

    def __init__(
        self,
        structures: Sequence[Structure],
        *,
        data_xyz_path: str | Path = "",
        nep_txt_path: str | Path | None = None,
    ) -> None:
        self.structure = HeadlessStructureAdapter(structures)
        self.data_xyz_path = str(data_xyz_path) if data_xyz_path else ""
        self.nep_txt_path = str(nep_txt_path) if nep_txt_path else None
        self.select_index: tuple[int, ...] = ()


def _looks_like_plain_xyz(path: Path) -> bool:
    """Return True when the second line lacks EXTXYZ ``Lattice=`` and ``Properties=``."""
    with path.open("r", encoding="utf-8") as handle:
        first = ""
        for line in handle:
            if line.strip():
                first = line.strip()
                break
        if not first:
            return False
        try:
            int(first)
        except ValueError:
            return False
        header = handle.readline()
    lowered = header.lower()
    return "lattice=" not in lowered and "properties=" not in lowered


def _read_plain_xyz_structures(path: Path) -> list[Structure]:
    """Read non-EXTXYZ plain ``.xyz`` frames into ``Structure`` objects."""
    from ase.io import read as ase_read

    frames = list(ase_read(str(path), index=":", format="xyz"))
    structures: list[Structure] = []
    for atoms in frames:
        positions = np.asarray(atoms.get_positions(), dtype=np.float64)
        species = np.asarray(atoms.get_chemical_symbols(), dtype=np.str_)
        cell = np.asarray(atoms.cell.array, dtype=np.float64).reshape(3, 3)
        pbc_flags = tuple(bool(flag) for flag in atoms.pbc)
        pbc_text = " ".join("T" if flag else "F" for flag in pbc_flags)
        properties = [
            {"name": "species", "type": "S", "count": 1},
            {"name": "pos", "type": "R", "count": 3},
        ]
        atomic_properties: dict[str, Any] = {
            "species": species,
            "pos": positions,
        }
        additional_fields: dict[str, Any] = {"pbc": pbc_text}
        if "config_type" in atoms.info or "Config_type" in atoms.info:
            additional_fields["Config_type"] = str(
                atoms.info.get("Config_type", atoms.info.get("config_type", ""))
            )
        structures.append(Structure(cell, atomic_properties, properties, additional_fields))
    return structures


def load_headless_audit_dataset(
    dataset_path: str | Path,
    *,
    model_path: str | Path | None = None,
) -> HeadlessAuditDataset:
    """Load an EXTXYZ/XYZ file (and optional NEP model path) without Qt."""
    source = Path(dataset_path)
    if not source.is_file():
        raise FileNotFoundError(errno.ENOENT, "Dataset file not found", str(source))

    resolved_model: Path | None = None
    if model_path is not None and str(model_path).strip() != "":
        resolved_model = Path(model_path)
        if not resolved_model.is_file():
            raise FileNotFoundError(errno.ENOENT, "NEP model file not found", str(resolved_model))

    try:
        structures = Structure.read_multiple(str(source))
    except ValueError:
        if source.suffix.lower() == ".xyz" and _looks_like_plain_xyz(source):
            structures = _read_plain_xyz_structures(source)
        else:
            raise

    return HeadlessAuditDataset(
        structures,
        data_xyz_path=source,
        nep_txt_path=resolved_model,
    )


def run_headless_audit(
    dataset_path: str | Path,
    *,
    model_path: str | Path | None = None,
    scope: str | AuditScopeKind = AuditScopeKind.ACTIVE,
    include_phase: bool = True,
    include_magnetism: bool = True,
    dataset_id: str = "current",
) -> AuditRun:
    """Load an EXTXYZ/XYZ file headlessly and run ``build_audit``."""
    scope_kind = AuditScopeKind(scope)
    if scope_kind not in {AuditScopeKind.ACTIVE, AuditScopeKind.ALL}:
        raise ValueError(
            f"headless audit supports scope 'active' or 'all', got {scope_kind.value!r}"
        )
    dataset = load_headless_audit_dataset(dataset_path, model_path=model_path)
    context = AuditContext(
        dataset=dataset,
        dataset_id=dataset_id,
        scope_kind=scope_kind,
        include_phase_inventory=bool(include_phase),
        include_magnetic_inventory=bool(include_magnetism),
    )
    return build_audit(context)


def _round_float(value: float | None, digits: int = 4) -> float | None:
    if value is None:
        return None
    numeric = float(value)
    if not isfinite(numeric):
        return None
    return round(numeric, digits)


def _json_scalar(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if isfinite(value) else None
    if isinstance(value, np.generic):
        return _json_scalar(value.item())
    if isinstance(value, (tuple, list)):
        return [_json_scalar(item) for item in value]
    if isinstance(value, Mapping):
        return {str(k): _json_scalar(v) for k, v in value.items()}
    return str(value)


def _metric_value(audit_slice: AuditSlice, name: str) -> Any:
    for metric in audit_slice.metrics:
        if metric.name == name:
            return metric.value
    return None


def _phase_distribution_summary(audit_run: AuditRun) -> dict[str, Any]:
    meta = audit_run.overview_metrics.get("phase_inventory", {})
    meta = meta if isinstance(meta, Mapping) else {}
    phase_inv = audit_run.phase_inventory
    if phase_inv is None:
        return {
            "status": str(meta.get("status", "unavailable")),
            "source_structure_count": int(
                audit_run.overview_metrics.get(
                    "structures", audit_run.inputs.get("structure_count", 0)
                )
                or 0
            ),
            "analyzed_structure_count": 0,
            "analyzed_atom_count": 0,
            "structure_phases": {},
            "structure_phase_fractions": {},
            "local_phase_fractions": {},
            "confidence_counts": {},
            "confirmed_candidates": {},
        }

    phase_counts: Counter[str] = Counter()
    for point in phase_inv.composition_points:
        if point.structures:
            phase_counts.update(phase_partition_label(item) for item in point.structures)
        elif point.structure_phase_fractions:
            for label, fraction in point.structure_phase_fractions:
                estimated = int(round(fraction * point.analyzed_structure_count))
                if estimated > 0:
                    phase_counts[label] += estimated

    order_rank = {label: index for index, label in enumerate(PHASE_PARTITION_LABELS)}
    ordered_phases = sorted(
        phase_counts.items(),
        key=lambda item: (-item[1], order_rank.get(item[0], len(order_rank)), item[0]),
    )
    total_phase_structures = sum(count for _, count in ordered_phases)
    structure_phases = {label: int(count) for label, count in ordered_phases}
    structure_phase_fractions = (
        {
            label: round(count / total_phase_structures, 4)
            for label, count in ordered_phases
        }
        if total_phase_structures > 0
        else {}
    )

    summary = summarize_phase_inventory(phase_inv)
    local_phase_fractions = (
        {label: round(float(fraction), 4) for label, fraction in summary.local_phase_fractions}
        if summary is not None
        else {}
    )
    confidence_counts = (
        {label: int(count) for label, count in summary.confidence_counts}
        if summary is not None
        else {}
    )
    confirmed_candidates = (
        {label: int(count) for label, count in summary.confirmed_candidates}
        if summary is not None
        else {}
    )

    return {
        "status": str(meta.get("status", "complete")),
        "source_structure_count": int(phase_inv.source_structure_count),
        "analyzed_structure_count": int(phase_inv.analyzed_structure_count),
        "analyzed_atom_count": int(phase_inv.analyzed_atom_count),
        "structure_phases": structure_phases,
        "structure_phase_fractions": structure_phase_fractions,
        "local_phase_fractions": local_phase_fractions,
        "confidence_counts": confidence_counts,
        "confirmed_candidates": confirmed_candidates,
    }


def _magnetic_distribution_summary(audit_run: AuditRun) -> dict[str, Any]:
    meta = audit_run.overview_metrics.get("magnetic_inventory", {})
    meta = meta if isinstance(meta, Mapping) else {}
    mag_inv = audit_run.magnetic_inventory
    if mag_inv is None:
        source_count = int(
            audit_run.overview_metrics.get(
                "structures", audit_run.inputs.get("structure_count", 0)
            )
            or 0
        )
        return {
            "status": str(meta.get("status", "unavailable")),
            "source_structure_count": source_count,
            "analyzed_structure_count": 0,
            "missing_spin_count": int(meta.get("missing_spin_structures", source_count) or 0),
            "orders": {},
            "order_fractions": {},
            "confidence_counts": {},
            "mean_net_moment_ratio": None,
            "mean_collinearity": None,
            "mean_q_peak_strength": None,
            "element_summaries": [],
            "element_pair_summaries": [],
            "shell_magnetic_pairs": [],
            "shell_chemical_pairs": [],
            "chem_mag_coupling": [],
        }

    order_counts: Counter[str] = Counter()
    for point in mag_inv.composition_points:
        if point.structures:
            order_counts.update(magnetic_partition_label(item) for item in point.structures)
        elif point.order_fractions:
            for label, fraction in point.order_fractions:
                estimated = int(round(fraction * point.analyzed_structure_count))
                if estimated > 0:
                    order_counts[label] += estimated
    if mag_inv.missing_spin_count > 0:
        order_counts["no_spin"] += int(mag_inv.missing_spin_count)

    order_rank = {label: index for index, label in enumerate(MAGNETIC_PARTITION_LABELS)}
    ordered_labels = sorted(
        order_counts.items(),
        key=lambda item: (-item[1], order_rank.get(item[0], len(order_rank)), item[0]),
    )
    orders = {label: int(count) for label, count in ordered_labels}

    summary = summarize_magnetic_inventory(mag_inv)
    if summary is None:
        return {
            "status": str(meta.get("status", "no-spin")),
            "source_structure_count": int(mag_inv.source_structure_count),
            "analyzed_structure_count": int(mag_inv.analyzed_structure_count),
            "missing_spin_count": int(mag_inv.missing_spin_count),
            "orders": orders,
            "order_fractions": {},
            "confidence_counts": {},
            "mean_net_moment_ratio": None,
            "mean_collinearity": None,
            "mean_q_peak_strength": None,
            "element_summaries": [],
            "element_pair_summaries": [],
            "shell_magnetic_pairs": [],
            "shell_chemical_pairs": [],
            "chem_mag_coupling": [],
        }

    element_summaries = [
        {
            "element": item.element,
            "structure_count": int(item.structure_count),
            "dominant_order": item.order_fractions[0][0] if item.order_fractions else "",
            "order_fractions": {
                label: round(float(frac), 4) for label, frac in item.order_fractions
            },
            "mean_moment": _round_float(item.mean_moment),
            "mean_net_moment_ratio": _round_float(item.mean_net_moment_ratio),
            "mean_collinearity": _round_float(item.mean_collinearity),
            "mean_intra_element_correlation": _round_float(item.mean_intra_element_correlation),
        }
        for item in summary.element_summaries
    ]
    element_pair_summaries = [
        {
            "pair": f"{item.element_a}-{item.element_b}",
            "structure_count": int(item.structure_count),
            "dominant_coupling": (
                item.coupling_fractions[0][0] if item.coupling_fractions else ""
            ),
            "coupling_fractions": {
                label: round(float(frac), 4) for label, frac in item.coupling_fractions
            },
            "mean_correlation": _round_float(item.mean_correlation),
        }
        for item in summary.element_pair_summaries
    ]
    shell_magnetic_pairs = [
        {
            "shell": int(item.shell),
            "pair": f"{item.element_a}-{item.element_b}",
            "pair_count": int(item.pair_count),
            "correlation": _round_float(item.correlation),
            "parallel_fraction": _round_float(item.parallel_fraction),
            "antiparallel_fraction": _round_float(item.antiparallel_fraction),
            "mean_chirality": _round_float(item.mean_chirality),
            "coupling_label": item.coupling_label,
        }
        for item in summary.shell_magnetic_pairs
    ]
    shell_chemical_pairs = [
        {
            "shell": int(item.shell),
            "pair": f"{item.element_a}-{item.element_b}",
            "center_count": int(item.center_count),
            "mean_coordination": _round_float(item.mean_coordination),
            "pair_probability": _round_float(item.pair_probability),
            "concentration_b": _round_float(item.concentration_b),
            "alpha": _round_float(item.alpha),
            "mean_distance": _round_float(item.mean_distance),
        }
        for item in summary.shell_chemical_pairs
        if item.element_a != item.element_b
    ]
    chem_mag_coupling = [
        {
            "element": item.element,
            "unlike_neighbor_count": int(item.unlike_neighbor_count),
            "dominant_ligand": item.dominant_ligand,
            "atom_count": int(item.atom_count),
            "mean_coordination": _round_float(item.mean_coordination),
            "mean_moment": _round_float(item.mean_moment),
            "moment_std": _round_float(item.moment_std),
            "mean_local_correlation": _round_float(item.mean_local_correlation),
        }
        for item in summary.chem_mag_coupling
    ]

    return {
        "status": str(meta.get("status", "complete")),
        "source_structure_count": int(mag_inv.source_structure_count),
        "analyzed_structure_count": int(mag_inv.analyzed_structure_count),
        "missing_spin_count": int(mag_inv.missing_spin_count),
        "orders": orders,
        "order_fractions": {
            label: round(float(fraction), 4) for label, fraction in summary.order_fractions
        },
        "confidence_counts": {
            label: int(count) for label, count in summary.confidence_counts
        },
        "mean_net_moment_ratio": _round_float(summary.mean_net_moment_ratio),
        "mean_collinearity": _round_float(summary.mean_collinearity),
        "mean_q_peak_strength": _round_float(summary.mean_q_peak_strength),
        "element_summaries": element_summaries,
        "element_pair_summaries": element_pair_summaries,
        "shell_magnetic_pairs": shell_magnetic_pairs,
        "shell_chemical_pairs": shell_chemical_pairs,
        "chem_mag_coupling": chem_mag_coupling,
    }


def _chemical_sro_summary(audit_run: AuditRun) -> dict[str, Any]:
    meta = audit_run.overview_metrics.get("chemical_sro_inventory", {})
    meta = meta if isinstance(meta, Mapping) else {}
    sro_inv = audit_run.chemical_sro_inventory
    if sro_inv is None:
        source_count = int(
            audit_run.overview_metrics.get(
                "structures", audit_run.inputs.get("structure_count", 0)
            )
            or 0
        )
        return {
            "status": str(meta.get("status", "unavailable")),
            "source_structure_count": source_count,
            "analyzed_structure_count": 0,
            "skipped_single_element_count": int(
                meta.get("skipped_single_element_structures", source_count) or 0
            ),
            "regimes": {},
            "shell_chemical_pairs": [],
        }

    regime_counts: Counter[str] = Counter()
    for point in sro_inv.composition_points:
        regime_counts.update(
            chemical_sro_partition_label(structure) for structure in point.structures
        )
    if sro_inv.skipped_single_element_count > 0:
        regime_counts["sro_single_element"] += int(sro_inv.skipped_single_element_count)
    regime_rank = {
        label: index for index, label in enumerate(CHEMICAL_SRO_PARTITION_LABELS)
    }
    ordered_regimes = sorted(
        regime_counts.items(),
        key=lambda item: (-item[1], regime_rank.get(item[0], len(regime_rank)), item[0]),
    )
    regimes = {label: int(count) for label, count in ordered_regimes}

    summary = summarize_chemical_sro_inventory(sro_inv)
    if summary is None:
        return {
            "status": str(meta.get("status", "single-element")),
            "source_structure_count": int(sro_inv.source_structure_count),
            "analyzed_structure_count": int(sro_inv.analyzed_structure_count),
            "skipped_single_element_count": int(sro_inv.skipped_single_element_count),
            "regimes": regimes,
            "shell_chemical_pairs": [],
        }

    shell_chemical_pairs = [
        {
            "shell": int(item.shell),
            "pair": f"{item.element_a}-{item.element_b}",
            "center_count": int(item.center_count),
            "mean_coordination": _round_float(item.mean_coordination),
            "pair_probability": _round_float(item.pair_probability),
            "concentration_b": _round_float(item.concentration_b),
            "alpha": _round_float(item.alpha),
            "mean_distance": _round_float(item.mean_distance),
        }
        for item in summary.shell_chemical_pairs
        if item.element_a != item.element_b
    ]
    return {
        "status": str(meta.get("status", "complete")),
        "source_structure_count": int(sro_inv.source_structure_count),
        "analyzed_structure_count": int(sro_inv.analyzed_structure_count),
        "skipped_single_element_count": int(sro_inv.skipped_single_element_count),
        "regimes": regimes,
        "shell_chemical_pairs": shell_chemical_pairs,
    }


def _compact_dimension_stats(dimension_id: str, raw_stats: Any) -> dict[str, Any]:
    if not isinstance(raw_stats, Mapping):
        return {}
    if dimension_id == "data_quality":
        return {
            "blocker_count": int(raw_stats.get("blocker_count", 0) or 0),
            "review_count": int(raw_stats.get("review_count", 0) or 0),
            "duplicate_group_count": int(raw_stats.get("duplicate_group_count", 0) or 0),
            "duplicate_structure_count": int(raw_stats.get("duplicate_structure_count", 0) or 0),
            "affected_structure_count": int(raw_stats.get("affected_structure_count", 0) or 0),
        }
    if dimension_id == "config_types":
        groups = raw_stats.get("groups", {})
        compact_groups: dict[str, int] = {}
        truncated = False
        if isinstance(groups, Mapping):
            items = list(groups.items())
            if len(items) > _MAX_CONFIG_TYPE_SUMMARY_ITEMS:
                truncated = True
                items = items[:_MAX_CONFIG_TYPE_SUMMARY_ITEMS]
            compact_groups = {str(key): int(val) for key, val in items}
        result: dict[str, Any] = {
            "group_count": int(raw_stats.get("group_count", 0) or 0),
            "labeled_count": int(raw_stats.get("labeled_count", 0) or 0),
            "missing_count": int(raw_stats.get("missing_count", 0) or 0),
            "groups": compact_groups,
        }
        if truncated:
            result["groups_truncated"] = True
        return result

    compact: dict[str, Any] = {}
    for key, value in raw_stats.items():
        if key in {"timings_ms", "duplicate_groups"}:
            continue
        compact[str(key)] = _json_scalar(value)
    return compact


def _local_chemistry_and_pairs_summary(audit_run: AuditRun) -> dict[str, Any]:
    dims_by_id: dict[str, AuditDimension] = {
        dim.id: dim for dim in audit_run.dimensions
    }
    local_dim = dims_by_id.get("local_chemistry")
    pair_dim = dims_by_id.get("pair_contacts")
    local_raw = audit_run.overview_metrics.get("local_chemistry", {})
    local_raw = local_raw if isinstance(local_raw, Mapping) else {}
    pair_raw = audit_run.overview_metrics.get("pair_contacts", {})
    pair_raw = pair_raw if isinstance(pair_raw, Mapping) else {}

    scope_pair_edges: dict[str, dict[str, int]] = {}
    if pair_dim is not None:
        for plot in pair_dim.plots:
            plot_id = str(plot.get("id", ""))
            scope_name = plot_id.split(":", 1)[1] if ":" in plot_id else plot_id
            series_items = plot.get("series", ())
            if not series_items:
                continue
            series = series_items[0]
            labels = series.get("labels", ())
            counts = series.get("counts", ())
            scope_pair_edges[scope_name] = {
                str(label): int(count) for label, count in zip(labels, counts)
            }

    zero_contact_pairs: list[dict[str, Any]] = []
    low_support_pairs: list[dict[str, Any]] = []
    not_co_occurring_pairs: list[dict[str, Any]] = []
    for audit_slice in audit_run.slices:
        if audit_slice.dimension_id != "pair_contacts":
            continue
        parts = audit_slice.id.split(":")
        scope_name = parts[1] if len(parts) > 1 else ""
        pair_label = f"{parts[2]}-{parts[3]}" if len(parts) >= 4 else audit_slice.title
        co_occurring = int(_metric_value(audit_slice, "co_occurring_structures") or 0)
        contact_structures = int(_metric_value(audit_slice, "contact_structures") or 0)
        contact_edges = int(_metric_value(audit_slice, "contact_edges") or 0)
        oe_ratio = _round_float(_metric_value(audit_slice, "observed_expected_ratio"))

        if co_occurring == 0:
            not_co_occurring_pairs.append({"scope": scope_name, "pair": pair_label})
        elif contact_edges == 0:
            zero_contact_pairs.append(
                {
                    "scope": scope_name,
                    "pair": pair_label,
                    "co_occurring_structures": co_occurring,
                    "contact_edges": 0,
                }
            )
        else:
            low_support_pairs.append(
                {
                    "scope": scope_name,
                    "pair": pair_label,
                    "co_occurring_structures": co_occurring,
                    "contact_structures": contact_structures,
                    "contact_edges": contact_edges,
                    "observed_expected_ratio": oe_ratio,
                }
            )

    environment_counts: dict[str, dict[str, int]] = {}
    if local_dim is not None:
        for plot in local_dim.plots:
            if str(plot.get("metric", "")) != "neighbor_count":
                continue
            scope_name = str(plot.get("scope", ""))
            center = str(plot.get("center_element", ""))
            if scope_name and center:
                environment_counts.setdefault(scope_name, {})[center] = int(
                    plot.get("environment_count", 0) or 0
                )

    return {
        "status": local_dim.status.value if local_dim is not None else "unavailable",
        "reason": local_dim.reason if local_dim is not None else "",
        "available_scopes": [str(item) for item in local_raw.get("available_scopes", ())],
        "center_element_count": int(local_raw.get("center_element_count", 0) or 0),
        "sparse_bin_count": int(local_raw.get("sparse_bin_count", 0) or 0),
        "declared_model_elements": [
            str(item) for item in local_raw.get("declared_model_elements", ())
        ],
        "analyzed_model_elements": [
            str(item) for item in local_raw.get("analyzed_model_elements", ())
        ],
        "absent_model_elements": [
            str(item) for item in local_raw.get("absent_model_elements", ())
        ],
        "environment_counts": environment_counts,
        "pair_contacts": {
            "status": pair_dim.status.value if pair_dim is not None else "unavailable",
            "reason": pair_dim.reason if pair_dim is not None else "",
            "pair_count": int(pair_raw.get("pair_count", 0) or 0),
            "co_occurring_pair_count": int(pair_raw.get("co_occurring_pair_count", 0) or 0),
            "zero_contact_pair_count": int(pair_raw.get("zero_contact_pair_count", 0) or 0),
            "zero_contact_pairs": zero_contact_pairs,
            "low_support_pairs": low_support_pairs,
            "not_co_occurring_pairs": not_co_occurring_pairs,
            "scope_pair_edges": scope_pair_edges,
        },
    }


def _finding_severity(
    finding: AuditFinding,
    slices_by_id: Mapping[str, AuditSlice],
) -> AuditSeverity:
    matched = [
        slices_by_id[evidence_id].severity
        for evidence_id in finding.evidence_ids
        if evidence_id in slices_by_id
    ]
    if matched:
        return min(matched, key=lambda sev: _SEVERITY_RANK[sev])
    return _FALLBACK_SEVERITY_BY_KIND.get(finding.kind, AuditSeverity.INFO)


def build_audit_summary_payload(
    audit_run: AuditRun,
    *,
    include_paths: bool = False,
    include_structure_indices: bool = True,
    max_index_samples: int = DEFAULT_MAX_INDEX_SAMPLES,
    model_path: str | Path | None = None,
) -> dict[str, Any]:
    """Convert an ``AuditRun`` into a privacy-safe, versioned JSON dictionary.

    Parameters
    ----------
    audit_run : AuditRun
        Completed audit run produced by :func:`build_audit`.
    include_paths : bool, default=False
        When ``False`` (default), strips dataset path, model path, and dataset
        identifier/project name from the output so diagnostic payloads can be
        shared safely without leaking local filesystem paths or project names.
        Raw atomic coordinates are always omitted.
    include_structure_indices : bool, default=True
        Include bounded sample structure indices on each canonical finding.
    max_index_samples : int, default=20
        Maximum number of structure indices attached to any single finding when
        ``include_structure_indices`` is ``True``.
    model_path : str | Path | None, optional
        Optional model file path to include in ``source`` only when
        ``include_paths`` is ``True``.
    """
    sample_limit = max(0, int(max_index_samples))
    inventory = audit_run.inventory
    scope = audit_run.scope
    structure_count = (
        int(inventory.structure_count)
        if inventory is not None
        else int(
            audit_run.overview_metrics.get(
                "structures", audit_run.inputs.get("structure_count", 0)
            )
            or 0
        )
    )
    source_structure_count = (
        int(scope.source_count)
        if scope is not None
        else int(audit_run.inputs.get("source_structure_count", structure_count) or 0)
    )
    scope_kind = (
        scope.kind.value
        if scope is not None
        else str(audit_run.inputs.get("scope", AuditScopeKind.ACTIVE.value))
    )

    atom_count_range: dict[str, int] | None = None
    if inventory is not None and inventory.atom_counts:
        counts = [int(atom_count) for atom_count, _ in inventory.atom_counts]
        atom_count_range = {"min": min(counts), "max": max(counts)}

    raw_label_counts = audit_run.overview_metrics.get("label_counts", {})
    raw_label_counts = raw_label_counts if isinstance(raw_label_counts, Mapping) else {}
    label_counts = {
        "energy": int(raw_label_counts.get("energy", 0) or 0),
        "force": int(raw_label_counts.get("force", 0) or 0),
        "virial": int(raw_label_counts.get("virial", 0) or 0),
    }

    data_quality_stats = _compact_dimension_stats(
        "data_quality",
        audit_run.overview_metrics.get("data_quality", {}),
    )
    if not data_quality_stats:
        data_quality_stats = {
            "blocker_count": 0,
            "review_count": 0,
            "duplicate_group_count": 0,
            "duplicate_structure_count": 0,
            "affected_structure_count": 0,
        }

    slices_by_id = {item.id: item for item in audit_run.slices}
    findings = canonical_findings(audit_run)
    kind_counts = Counter(finding.kind.value for finding in findings)
    finding_items: list[dict[str, Any]] = []
    severity_counts: Counter[str] = Counter()
    for finding in findings:
        severity = _finding_severity(finding, slices_by_id)
        severity_counts[severity.value] += 1
        entry: dict[str, Any] = {
            "id": finding.id,
            "code": finding.id,
            "title": finding.title,
            "dimension": finding.dimension_id,
            "kind": finding.kind.value,
            "severity": severity.value,
            "signal_type": finding.signal_type.value,
            "confidence": finding.confidence.value,
            "summary": finding.conclusion,
            "observed": finding.observed,
            "rule": finding.rule,
            "limit": finding.limit,
            "affected_structure_count": len(finding.structure_indices),
        }
        if include_structure_indices:
            entry["sample_structure_indices"] = [
                int(index) for index in finding.structure_indices[:sample_limit]
            ]
            entry["structure_indices_truncated"] = (
                len(finding.structure_indices) > sample_limit
            )
        finding_items.append(entry)

    if kind_counts.get("blocker", 0) > 0:
        readiness = "action_required"
    elif kind_counts.get("review", 0) > 0:
        readiness = "review_recommended"
    else:
        readiness = "clear"

    dimensions_payload = [
        {
            "id": dim.id,
            "title": dim.title,
            "status": dim.status.value,
            "reason": dim.reason,
            "stats": _compact_dimension_stats(
                dim.id, audit_run.overview_metrics.get(dim.id, {})
            ),
        }
        for dim in audit_run.dimensions
    ]

    payload: dict[str, Any] = {
        "schema_version": AUDIT_SUMMARY_SCHEMA_VERSION,
        "generated_at": str(audit_run.generated_at),
        "ruleset_version": str(audit_run.ruleset_version),
        "privacy": {
            "include_paths": bool(include_paths),
            "include_structure_indices": bool(include_structure_indices),
            "raw_coordinates_omitted": True,
            **(
                {"max_index_samples": sample_limit}
                if include_structure_indices
                else {}
            ),
        },
        "fingerprints": {
            "dataset": str(audit_run.fingerprints.dataset or ""),
            "scope": str(audit_run.fingerprints.scope or ""),
            "model": str(audit_run.fingerprints.model or ""),
        },
        "scope": {
            "kind": scope_kind,
            "structure_count": structure_count,
            "source_structure_count": source_structure_count,
        },
        "overview": {
            "structure_count": structure_count,
            "source_structure_count": source_structure_count,
            "elements": list(inventory.elements) if inventory is not None else [],
            "composition_point_count": (
                len(inventory.composition_points) if inventory is not None else 0
            ),
            "atom_count_range": atom_count_range,
            "config_type_count": (
                len(inventory.config_types) if inventory is not None else 0
            ),
            "missing_config_type_count": (
                int(inventory.missing_config_type_count) if inventory is not None else 0
            ),
            "label_counts": label_counts,
            "data_quality": data_quality_stats,
            "finding_counts": {
                "total": len(finding_items),
                "by_kind": {
                    "blocker": int(kind_counts.get("blocker", 0)),
                    "review": int(kind_counts.get("review", 0)),
                    "evidence": int(kind_counts.get("evidence", 0)),
                    "unavailable": int(kind_counts.get("unavailable", 0)),
                },
                "by_severity": {
                    "high": int(severity_counts.get("high", 0)),
                    "medium": int(severity_counts.get("medium", 0)),
                    "low": int(severity_counts.get("low", 0)),
                    "info": int(severity_counts.get("info", 0)),
                },
                "readiness": readiness,
            },
            "phase_distribution": _phase_distribution_summary(audit_run),
            "magnetic_distribution": _magnetic_distribution_summary(audit_run),
            "chemical_sro": _chemical_sro_summary(audit_run),
        },
        "dimensions": dimensions_payload,
        "local_chemistry": _local_chemistry_and_pairs_summary(audit_run),
        "findings": finding_items,
        "disclaimer": DISCLAIMER,
    }

    if include_paths:
        source_meta: dict[str, Any] = {}
        if audit_run.dataset_id:
            source_meta["dataset_id"] = str(audit_run.dataset_id)
        source_path = audit_run.inputs.get("source_path")
        if source_path:
            source_meta["source_path"] = str(source_path)
        if model_path is not None and str(model_path).strip() != "":
            source_meta["model_path"] = str(model_path)
        payload["source"] = source_meta

    return payload


def _ascii_safe(text: str) -> str:
    return (
        str(text)
        .replace("Å", "A")
        .replace("μB", "uB")
        .replace("°", " deg")
        .replace("–", "-")
        .replace("—", "-")
        .encode("ascii", errors="replace")
        .decode("ascii")
    )


def _style_text(text: str, code: str, *, color: bool) -> str:
    if not color or not code:
        return text
    return f"\033[{code}m{text}\033[0m"


def _format_label_coverage(count: int, total: int) -> str:
    if total <= 0:
        return f"{count}/{total}"
    pct = int(round((count / total) * 100.0))
    return f"{count}/{total} ({pct}%)"


def _format_indices_preview(
    indices: Sequence[int],
    *,
    affected_total: int,
    truncated: bool,
    limit: int,
) -> str:
    if not indices:
        return ""
    shown = list(indices[:limit])
    text = ", ".join(str(idx) for idx in shown)
    hidden = max(0, int(affected_total) - len(shown))
    if hidden > 0 or truncated:
        if hidden > 0:
            text += f" (+{hidden} more)"
        else:
            text += " (+more)"
    return text


def format_audit_summary_text(
    payload: Mapping[str, Any],
    *,
    verbose: bool = False,
    color: bool = False,
) -> str:
    """Render an ASCII-safe human-readable summary from ``build_audit_summary_payload``."""
    scope = payload.get("scope", {})
    overview = payload.get("overview", {})
    elements = overview.get("elements", [])
    finding_counts = overview.get("finding_counts", {})
    by_kind = finding_counts.get("by_kind", {})
    dq = overview.get("data_quality", {})
    labels = overview.get("label_counts", {})
    phase = overview.get("phase_distribution", {})
    magnetic = overview.get("magnetic_distribution", {})
    chem_sro = overview.get("chemical_sro", {})
    atom_range = overview.get("atom_count_range")

    n_struct = int(overview.get("structure_count", 0) or 0)
    n_source = int(overview.get("source_structure_count", n_struct) or 0)
    n_blockers = int(by_kind.get("blocker", 0) or 0)
    n_reviews = int(by_kind.get("review", 0) or 0)
    n_evidence = int(by_kind.get("evidence", 0) or 0)
    readiness = str(finding_counts.get("readiness", "clear") or "clear")

    readiness_map = {
        "clear": ("READY", "1;32"),
        "review_recommended": ("REVIEW RECOMMENDED", "1;33"),
        "action_required": ("ACTION REQUIRED", "1;31"),
    }
    badge_label, badge_code = readiness_map.get(readiness, (readiness.upper(), "1"))
    badge = _style_text(badge_label, badge_code, color=color)

    if n_blockers == 0 and n_reviews == 0:
        counts_note = "no blockers, no reviews"
    else:
        b_word = "blocker" if n_blockers == 1 else "blockers"
        r_word = "review" if n_reviews == 1 else "reviews"
        counts_note = f"{n_blockers} {b_word}, {n_reviews} {r_word}"

    lines: list[str] = [f"Training Set Audit: {badge} ({counts_note})", ""]

    # Overview block
    overview_rows: list[tuple[str, str]] = []
    source = payload.get("source")
    if isinstance(source, Mapping):
        if source.get("source_path"):
            overview_rows.append(("dataset", _ascii_safe(source["source_path"])))
        if source.get("model_path"):
            overview_rows.append(("model", _ascii_safe(source["model_path"])))

    struct_text = f"{n_struct:,}"
    if n_struct != n_source:
        struct_text += f" / {n_source:,} (scope: {scope.get('kind', 'active')})"
    if isinstance(atom_range, Mapping) and atom_range.get("min") is not None:
        a_min = int(atom_range["min"])
        a_max = int(atom_range.get("max", a_min))
        if a_min == a_max:
            struct_text += f" ({a_min} atoms each)"
        else:
            struct_text += f" ({a_min}..{a_max} atoms)"
    overview_rows.append(("structures", struct_text))

    comp_n = int(overview.get("composition_point_count", 0) or 0)
    comp_word = "exact composition" if comp_n == 1 else "exact compositions"
    el_text = (", ".join(elements) if elements else "(none)") + f" ({comp_n} {comp_word})"
    overview_rows.append(("elements", el_text))

    lbl_text = (
        f"energy {_format_label_coverage(int(labels.get('energy', 0) or 0), n_struct)}, "
        f"force {_format_label_coverage(int(labels.get('force', 0) or 0), n_struct)}, "
        f"virial {_format_label_coverage(int(labels.get('virial', 0) or 0), n_struct)}"
    )
    overview_rows.append(("labels", lbl_text))

    overview_rows.append(
        (
            "quality",
            f"blockers={dq.get('blocker_count', 0)}, "
            f"reviews={dq.get('review_count', 0)}, "
            f"duplicates={dq.get('duplicate_structure_count', 0)}",
        )
    )

    phase_status = str(phase.get("status", "unavailable"))
    phase_parts = [
        f"{_ascii_safe(str(label))}={count}"
        for label, count in phase.get("structure_phases", {}).items()
    ]
    if phase_status == "pending":
        overview_rows.append(("phases", "skipped"))
    elif phase_parts:
        overview_rows.append(
            (
                "phases",
                f"{', '.join(phase_parts)} "
                f"({phase.get('analyzed_structure_count', 0)}/{phase.get('source_structure_count', 0)} analyzed)",
            )
        )
    else:
        overview_rows.append(
            (
                "phases",
                f"{phase_status} ({phase.get('analyzed_structure_count', 0)}/{phase.get('source_structure_count', 0)})",
            )
        )

    mag_status = str(magnetic.get("status", "unavailable"))
    mag_parts = [
        f"{_ascii_safe(str(label))}={count}"
        for label, count in magnetic.get("orders", {}).items()
    ]
    if mag_status == "pending":
        overview_rows.append(("magnetism", "skipped"))
    elif mag_status == "no-spin":
        overview_rows.append(("magnetism", f"no-spin (0/{magnetic.get('source_structure_count', n_struct)} magnetic)"))
    elif mag_parts:
        overview_rows.append(
            (
                "magnetism",
                f"{', '.join(mag_parts)} "
                f"({magnetic.get('analyzed_structure_count', 0)}/{magnetic.get('source_structure_count', 0)} analyzed)",
            )
        )
    else:
        mag_analyzed = magnetic.get("analyzed_structure_count", 0)
        mag_total = magnetic.get("source_structure_count", 0)
        overview_rows.append(("magnetism", f"{mag_status} ({mag_analyzed}/{mag_total})"))

    if isinstance(chem_sro, Mapping) and chem_sro.get("status") == "complete":
        sro_parts = [
            f"{_ascii_safe(str(label))}={count}"
            for label, count in (chem_sro.get("regimes") or {}).items()
        ]
        if sro_parts:
            sro_analyzed = chem_sro.get("analyzed_structure_count", 0)
            sro_total = chem_sro.get("source_structure_count", 0)
            overview_rows.append(
                ("chem sro", f"{', '.join(sro_parts)} ({sro_analyzed}/{sro_total} analyzed)")
            )

    local_chem = payload.get("local_chemistry", {})
    pair_contacts = local_chem.get("pair_contacts", {})
    if local_chem.get("status") == "available":
        scopes_str = ", ".join(local_chem.get("available_scopes", ())) or "none"
        overview_rows.append(
            (
                "local chem",
                f"scopes={scopes_str} | "
                f"sparse_bins={local_chem.get('sparse_bin_count', 0)} | "
                f"zero_contact_pairs={pair_contacts.get('zero_contact_pair_count', 0)}",
            )
        )

    lines.append(_style_text("Overview", "1", color=color))
    key_w = max(len(k) for k, _ in overview_rows)
    for key, val in overview_rows:
        lines.append(f"  {key:<{key_w}} : {val}")

    # Findings block
    findings_list = list(payload.get("findings", ()))
    lines.append("")
    if not findings_list:
        lines.append(_style_text("Findings (0)", "1", color=color))
        lines.append("  none - dataset passed all enabled checks")
    else:
        summary_suffix = f", {n_evidence} evidence" if n_evidence else ""
        lines.append(_style_text(f"Findings ({len(findings_list)}{summary_suffix})", "1", color=color))
        kind_styles = {
            "blocker": "1;31",
            "review": "33",
            "evidence": "36",
            "unavailable": "2",
        }
        idx_limit = 20 if verbose else 8
        for item in findings_list:
            kind = str(item.get("kind", "review"))
            sev = str(item.get("severity", "info"))
            tag_raw = f"[{kind.upper()} / {sev}]"
            tag = _style_text(tag_raw, kind_styles.get(kind, ""), color=color)
            title = _ascii_safe(str(item.get("title", item.get("id", ""))))
            lines.append(f"  {tag} {title}")

            affected = int(item.get("affected_structure_count", 0) or 0)
            s_word = "structure" if affected == 1 else "structures"
            meta_parts = [f"{affected:,} {s_word}", f"id: {item.get('id', '')}"]
            sample_indices = item.get("sample_structure_indices")
            if isinstance(sample_indices, Sequence) and sample_indices:
                idx_str = _format_indices_preview(
                    sample_indices,
                    affected_total=affected,
                    truncated=bool(item.get("structure_indices_truncated")),
                    limit=idx_limit,
                )
                if idx_str:
                    meta_parts.append(f"indices: {idx_str}")
            lines.append("    " + _style_text(" | ".join(meta_parts), "2", color=color))

            summary_text = _ascii_safe(str(item.get("summary", "") or "")).strip()
            if summary_text and summary_text.lower() != title.lower() and (kind == "blocker" or verbose):
                lines.append(f"    {summary_text}")

    # Verbose-only dimension availability table
    if verbose:
        dims = list(payload.get("dimensions", ()))
        if dims:
            lines.append("")
            lines.append(_style_text("Dimensions", "1", color=color))
            dim_w = max(len(str(dim["id"])) for dim in dims)
            for dim in dims:
                reason = f" - {_ascii_safe(dim['reason'])}" if dim.get("reason") else ""
                lines.append(f"  {dim['id']:<{dim_w}} : {dim['status']}{reason}")

    lines.append("")
    lines.append(f"Note: {_ascii_safe(payload.get('disclaimer', DISCLAIMER))}")
    return "\n".join(lines)
