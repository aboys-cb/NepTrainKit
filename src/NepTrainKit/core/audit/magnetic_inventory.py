"""Complete magnetic-order evidence for Training Set Audit.

Only the canonical per-atom ``spin`` vector is interpreted as magnetic state.
Magnetic-force labels such as ``mforce`` and ``force_mag`` are deliberately
outside this module's input contract.
"""
from __future__ import annotations

import hashlib
import importlib
import struct
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from ase.data import chemical_symbols
import numpy as np

from NepTrainKit.core.geometry_cache import (
    GeometrySnapshot,
    StructureGeometryCache,
    structure_cell_array,
    structure_pbc_flags,
)

from .result import (
    ChemMagCouplingBin,
    ChemicalSroPair,
    CompositionMagneticEvidence,
    CompositionPoint,
    DatasetInventory,
    ElementMagneticEvidence,
    ElementMagneticSummary,
    ElementPairMagneticEvidence,
    ElementPairMagneticSummary,
    MagneticEvidenceSummary,
    MagneticInventory,
    MagneticSroPair,
    StructureMagneticEvidence,
)
from .sro import (
    _payload_to_chemical_pairs,
    _payload_to_coupling_bins,
    _payload_to_magnetic_pairs,
    aggregate_chem_mag_coupling,
    aggregate_chemical_sro_pairs,
    aggregate_magnetic_sro_pairs,
)


MAGNETIC_SCHEMA_VERSION = "magnetic-inventory-v3"
MAGNETIC_METHOD_ID = "spin-order-layer-afm-v3"
MAGNETIC_ANALYSIS_STRATEGY = "all-spin-structures-v1"

_ORDER_LABELS = (
    "fm",
    "afm",
    "ferrimagnetic",
    "pm_like",
    "noncollinear",
    "unresolved",
    "low_moment",
)
MAGNETIC_PARTITION_LABELS = (
    "fm",
    "afm_layered",
    "afm_double_layered",
    "afm",
    "ferrimagnetic",
    "pm_like",
    "noncollinear",
    "unresolved",
    "low_moment",
    "no_spin",
)
_ELEMENT_ORDER_LABELS = (
    "aligned",
    "compensated",
    "modulated",
    "noncollinear",
    "collinear_mixed",
    "disordered",
    "low_moment",
    "insufficient",
)
_COUPLING_LABELS = ("parallel", "antiparallel", "mixed")


def _ranked_fractions(
    counts: Counter[str], total: int, label_order: Sequence[str]
) -> tuple[tuple[str, float], ...]:
    rank = {label: index for index, label in enumerate(label_order)}
    return tuple(
        (label, count / total)
        for label, count in sorted(
            ((label, counts[label]) for label in label_order if counts[label]),
            key=lambda item: (-item[1], rank[item[0]]),
        )
    )


def _native_module() -> Any:
    try:
        return importlib.import_module("NepTrainKit._native._magnetism")
    except ImportError as exc:
        raise RuntimeError("The native magnetic-order module is unavailable.") from exc


def _frame_geometry(
    geometry: GeometrySnapshot,
    row: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    start = int(geometry.atom_offsets[row])
    stop = int(geometry.atom_offsets[row + 1])
    return (
        geometry.positions[start:stop],
        geometry.cells[row],
        geometry.pbc[row].astype(bool, copy=False),
        geometry.atomic_numbers[start:stop],
    )


def _spin_array(structure: Any, atom_count: int) -> np.ndarray | None:
    properties = getattr(structure, "atomic_properties", None)
    if properties is None:
        properties = getattr(structure, "arrays", {})
    properties = properties or {}
    if "spin" not in properties:
        return None
    spins = np.asarray(properties["spin"])
    if spins.shape != (atom_count, 3) or not np.issubdtype(spins.dtype, np.number):
        return None
    spins = np.ascontiguousarray(spins, dtype=np.float32)
    if not np.isfinite(spins).all():
        return None
    return spins


def analyze_structure_magnetism(
    structure: Any,
    *,
    source_index: int = 0,
) -> StructureMagneticEvidence | None:
    """Return conservative magnetic-order evidence for one structure frame.

    Only a valid canonical per-atom ``spin`` vector is accepted.  ``mforce`` and
    ``force_mag`` remain labels and are never substituted for magnetic state.
    ``None`` therefore has one unambiguous meaning: usable spin input is absent.
    """
    positions = np.ascontiguousarray(structure.positions, dtype=np.float32)
    cell = structure_cell_array(structure, dtype=np.float32)
    pbc = np.ascontiguousarray(structure_pbc_flags(structure), dtype=bool)
    atomic_numbers = np.ascontiguousarray(structure.numbers, dtype=np.int16)
    if positions.shape != (len(atomic_numbers), 3) or cell.shape != (3, 3):
        raise ValueError("A structure has invalid positions or cell data.")
    spins = _spin_array(structure, len(atomic_numbers))
    if spins is None:
        return None
    return _analyze_structure(
        _native_module(),
        int(source_index),
        positions,
        cell,
        pbc,
        spins,
        atomic_numbers,
    )


def _periodic_layer_groups(
    fractional_coordinate: np.ndarray,
    *,
    tolerance: float = 0.025,
) -> tuple[np.ndarray, ...]:
    """Group atoms into conservative periodic planes along one cell axis."""
    values = np.mod(np.asarray(fractional_coordinate, dtype=float), 1.0)
    if values.size < 2:
        return ()
    order = np.argsort(values, kind="stable")
    sorted_values = values[order]
    cyclic_gaps = np.diff(np.concatenate((sorted_values, sorted_values[:1] + 1.0)))
    start = (int(np.argmax(cyclic_gaps)) + 1) % len(order)
    cyclic_order = np.concatenate((order[start:], order[:start]))
    unwrapped = values[cyclic_order].copy()
    unwrapped[unwrapped < values[cyclic_order[0]] - tolerance] += 1.0

    groups: list[list[int]] = [[int(cyclic_order[0])]]
    previous = float(unwrapped[0])
    for atom, coordinate in zip(cyclic_order[1:], unwrapped[1:]):
        if float(coordinate) - previous > tolerance:
            groups.append([])
        groups[-1].append(int(atom))
        previous = float(coordinate)
    return tuple(np.asarray(group, dtype=np.int64) for group in groups)


def _matches_periodic_sign_pattern(
    signs: Sequence[int],
    pattern: Sequence[int],
    *,
    minimum_repeats: int = 1,
) -> bool:
    count = len(signs)
    period = len(pattern)
    if count < period * minimum_repeats or count % period:
        return False
    return any(
        all(signs[index] == pattern[(index + shift) % period] for index in range(count))
        for shift in range(period)
    )


def _layer_afm_subtype(
    positions: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    spins: np.ndarray,
) -> str:
    """Recognize repeated collinear AFM layer sequences without guessing from q."""
    magnitudes = np.linalg.norm(spins, axis=1)
    active = magnitudes > 1.0e-7
    active_indices = np.flatnonzero(active)
    if active_indices.size < 4:
        return ""
    reference_atom = int(active_indices[0])
    reference = spins[reference_atom] / magnitudes[reference_atom]
    projections = spins @ reference
    try:
        fractional = positions @ np.linalg.inv(cell)
    except np.linalg.LinAlgError:
        return ""

    candidates: list[tuple[float, int, str]] = []
    for axis in range(3):
        if not bool(pbc[axis]):
            continue
        groups = _periodic_layer_groups(fractional[:, axis])
        layer_signs: list[int] = []
        layer_polarizations: list[float] = []
        for group in groups:
            group = group[active[group]]
            if group.size == 0:
                layer_signs = []
                break
            denominator = float(np.sum(np.abs(projections[group])))
            if denominator <= 1.0e-12:
                layer_signs = []
                break
            polarization = float(np.sum(projections[group]) / denominator)
            if abs(polarization) < 0.80:
                layer_signs = []
                break
            layer_signs.append(1 if polarization > 0.0 else -1)
            layer_polarizations.append(abs(polarization))
        if not layer_signs:
            continue
        score = float(np.mean(layer_polarizations))
        if _matches_periodic_sign_pattern(layer_signs, (1, 1, -1, -1)):
            candidates.append((score, 1, "double_layered"))
        elif _matches_periodic_sign_pattern(layer_signs, (1, -1)):
            candidates.append((score, 0, "layered"))
    return max(candidates, default=(0.0, -1, ""))[2]


def magnetic_partition_label(structure: StructureMagneticEvidence) -> str:
    """Return the user-facing partition key, preserving confirmed AFM subtypes."""
    if structure.order_label == "afm":
        if structure.order_subtype == "layered":
            return "afm_layered"
        if structure.order_subtype == "double_layered":
            return "afm_double_layered"
    return structure.order_label


def _analyze_structure(
    native: Any,
    source_index: int,
    positions: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    spins: np.ndarray,
    atomic_numbers: np.ndarray,
) -> StructureMagneticEvidence:
    numbers_i16 = np.ascontiguousarray(atomic_numbers, dtype=np.int16)
    shell_fn = getattr(native, "analyze_shell_sro_and_magnetism", None)
    shell_chemical_pairs: tuple[ChemicalSroPair, ...] = ()
    shell_magnetic_pairs: tuple[MagneticSroPair, ...] = ()
    chem_mag_coupling: tuple[ChemMagCouplingBin, ...] = ()
    if callable(shell_fn):
        payload = shell_fn(
            positions,
            cell,
            pbc,
            spins,
            numbers_i16,
            2,
            1.18,
            3,
        )
        values = payload["global_magnetism"]
        element_rows = payload["element_magnetism"]
        pair_rows = payload["element_pair_magnetism"]
        shell_chemical_pairs = _payload_to_chemical_pairs(payload["chemical_sro"])
        shell_magnetic_pairs = _payload_to_magnetic_pairs(payload["magnetic_sro"])
        chem_mag_coupling = _payload_to_coupling_bins(payload["chem_mag_coupling"])
    else:
        values = native.magnetic_order_evidence(
            positions, cell, pbc, spins, 12, 3
        )
        element_rows, pair_rows = native.element_magnetic_evidence(
            positions,
            cell,
            pbc,
            spins,
            numbers_i16,
            12,
            3,
        )
    element_evidence = tuple(
        ElementMagneticEvidence(
            element=chemical_symbols[int(row[0])],
            atom_count=int(row[1]),
            spin_atom_count=int(row[2]),
            mean_moment=float(row[3]),
            net_moment_ratio=float(row[4]),
            collinearity=float(row[5]),
            intra_element_correlation=float(row[6]),
            intra_element_pair_count=int(row[7]),
            q_peak_strength=float(row[8]),
            q_vector=(int(row[9]), int(row[10]), int(row[11])),
            order_label=str(row[12]),
        )
        for row in element_rows
    )
    pair_evidence = tuple(
        ElementPairMagneticEvidence(
            element_a=chemical_symbols[int(row[0])],
            element_b=chemical_symbols[int(row[1])],
            pair_count=int(row[2]),
            correlation=float(row[3]),
            coupling_label=str(row[4]),
        )
        for row in pair_rows
    )
    order_label = str(values[14])
    order_subtype = (
        _layer_afm_subtype(positions, cell, pbc, spins)
        if order_label == "afm"
        else ""
    )
    return StructureMagneticEvidence(
        source_index=int(source_index),
        atom_count=len(positions),
        spin_atom_count=int(values[0]),
        mean_moment=float(values[1]),
        moment_std=float(values[2]),
        net_moment_ratio=float(values[3]),
        collinearity=float(values[4]),
        coplanarity=float(values[5]),
        neighbor_correlation=float(values[6]),
        neighbor_abs_correlation=float(values[7]),
        parallel_fraction=float(values[8]),
        antiparallel_fraction=float(values[9]),
        q_peak_strength=float(values[10]),
        q_vector=(int(values[11]), int(values[12]), int(values[13])),
        order_label=order_label,
        confidence_state=str(values[15]),
        element_evidence=element_evidence,
        element_pair_evidence=pair_evidence,
        order_subtype=order_subtype,
        shell_chemical_pairs=shell_chemical_pairs,
        shell_magnetic_pairs=shell_magnetic_pairs,
        chem_mag_coupling=chem_mag_coupling,
    )


def _summarize_elements(
    structures: Sequence[StructureMagneticEvidence],
) -> tuple[ElementMagneticSummary, ...]:
    grouped: dict[str, list[ElementMagneticEvidence]] = {}
    for structure in structures:
        for evidence in structure.element_evidence:
            grouped.setdefault(evidence.element, []).append(evidence)
    summaries: list[ElementMagneticSummary] = []
    for element in sorted(grouped):
        evidence = grouped[element]
        labels = Counter(item.order_label for item in evidence)
        total = len(evidence)
        mean = lambda name: float(np.mean([getattr(item, name) for item in evidence]))
        summaries.append(
            ElementMagneticSummary(
                element=element,
                structure_count=total,
                order_fractions=_ranked_fractions(
                    labels, total, _ELEMENT_ORDER_LABELS
                ),
                mean_moment=mean("mean_moment"),
                mean_net_moment_ratio=mean("net_moment_ratio"),
                mean_collinearity=mean("collinearity"),
                mean_intra_element_correlation=mean("intra_element_correlation"),
                mean_q_peak_strength=mean("q_peak_strength"),
            )
        )
    return tuple(summaries)


def _summarize_element_pairs(
    structures: Sequence[StructureMagneticEvidence],
) -> tuple[ElementPairMagneticSummary, ...]:
    grouped: dict[tuple[str, str], list[ElementPairMagneticEvidence]] = {}
    for structure in structures:
        for evidence in structure.element_pair_evidence:
            key = (evidence.element_a, evidence.element_b)
            grouped.setdefault(key, []).append(evidence)
    summaries: list[ElementPairMagneticSummary] = []
    for element_a, element_b in sorted(grouped):
        evidence = grouped[(element_a, element_b)]
        labels = Counter(item.coupling_label for item in evidence)
        total = len(evidence)
        summaries.append(
            ElementPairMagneticSummary(
                element_a=element_a,
                element_b=element_b,
                structure_count=total,
                coupling_fractions=_ranked_fractions(
                    labels, total, _COUPLING_LABELS
                ),
                mean_correlation=float(np.mean([item.correlation for item in evidence])),
            )
        )
    return tuple(summaries)


def _resolve_geometry_cache(cache_owner: Any | None) -> StructureGeometryCache | None:
    if cache_owner is None:
        return None
    if isinstance(cache_owner, StructureGeometryCache) or (
        callable(getattr(cache_owner, "get_structure_evidence", None))
        and callable(getattr(cache_owner, "put_structure_evidence", None))
    ):
        return cache_owner
    geom_cache = getattr(cache_owner, "_geometry_cache", None)
    if geom_cache is not None and (
        callable(getattr(geom_cache, "get_structure_evidence", None))
        and callable(getattr(geom_cache, "put_structure_evidence", None))
    ):
        return geom_cache
    return None


def _frame_spin_digest(spins: np.ndarray | None) -> str:
    if spins is None:
        return ""
    normalized = np.where(spins == 0.0, np.float32(0.0), spins)
    return hashlib.blake2b(
        memoryview(np.ascontiguousarray(normalized, dtype="<f4")),
        digest_size=16,
    ).hexdigest()


def compute_frame_spin_digests(
    geometry: GeometrySnapshot,
    structures: Sequence[Any],
) -> dict[int, str]:
    """Return per-``source_index`` canonical spin digests for ``geometry``."""
    digests: dict[int, str] = {}
    offsets = geometry.atom_offsets
    structure_count = len(structures)
    for row, raw_index in enumerate(geometry.source_indices):
        source_index = int(raw_index)
        atom_count = int(offsets[row + 1] - offsets[row])
        if source_index < 0 or source_index >= structure_count:
            digests[source_index] = ""
            continue
        spins = _spin_array(structures[source_index], atom_count)
        digests[source_index] = _frame_spin_digest(spins)
    return digests


def _aggregate_composition_magnetic(
    point: CompositionPoint,
    evidence: Sequence[StructureMagneticEvidence],
    missing: int,
) -> CompositionMagneticEvidence:
    labels: Counter[str] = Counter(item.order_label for item in evidence)
    confidence: Counter[str] = Counter(item.confidence_state for item in evidence)
    analyzed = len(evidence)
    mean = lambda name: (
        float(np.mean([getattr(item, name) for item in evidence])) if evidence else 0.0
    )
    return CompositionMagneticEvidence(
        reduced_counts=point.reduced_counts,
        source_structure_count=point.structure_count,
        analyzed_structure_count=analyzed,
        missing_spin_count=missing,
        order_fractions=_ranked_fractions(labels, analyzed, _ORDER_LABELS),
        confidence_counts=tuple(
            (label, confidence[label])
            for label in ("strong", "mixed", "unresolved")
            if confidence[label]
        ),
        mean_net_moment_ratio=mean("net_moment_ratio"),
        mean_collinearity=mean("collinearity"),
        mean_q_peak_strength=mean("q_peak_strength"),
        element_summaries=_summarize_elements(evidence),
        element_pair_summaries=_summarize_element_pairs(evidence),
        structures=tuple(evidence),
        shell_chemical_pairs=aggregate_chemical_sro_pairs(
            item.shell_chemical_pairs for item in evidence
        ),
        shell_magnetic_pairs=aggregate_magnetic_sro_pairs(
            item.shell_magnetic_pairs for item in evidence
        ),
        chem_mag_coupling=aggregate_chem_mag_coupling(
            item.chem_mag_coupling for item in evidence
        ),
    )


def _analyze_composition_point(
    native_getter: Callable[[], Any],
    geometry: GeometrySnapshot,
    source_rows: dict[int, int],
    structures: Sequence[Any],
    point: CompositionPoint,
    *,
    mem_records: Mapping[int, StructureMagneticEvidence] | None = None,
    mem_digests: Mapping[int, str] | None = None,
    disk_records: Mapping[int, StructureMagneticEvidence] | None = None,
    store_records: dict[int, StructureMagneticEvidence] | None = None,
    store_digests: dict[int, str] | None = None,
) -> tuple[CompositionMagneticEvidence, int, int]:
    evidence: list[StructureMagneticEvidence] = []
    missing = 0
    reused_count = 0
    computed_count = 0
    for source_index in point.structure_indices:
        src = int(source_index)
        row = source_rows.get(src)
        if row is None or src < 0 or src >= len(structures):
            missing += 1
            continue
        positions, cell, pbc, atomic_numbers = _frame_geometry(geometry, row)
        spins = _spin_array(structures[src], len(positions))
        if spins is None:
            missing += 1
            continue
        digest = _frame_spin_digest(spins)
        cached = (
            mem_records.get(src)
            if mem_records is not None
            and mem_digests is not None
            and mem_digests.get(src) == digest
            else None
        )
        if cached is not None:
            evidence.append(cached)
            reused_count += 1
            continue
        disk_cached = disk_records.get(src) if disk_records is not None else None
        if disk_cached is not None:
            evidence.append(disk_cached)
            reused_count += 1
            if store_records is not None:
                store_records[src] = disk_cached
            if store_digests is not None:
                store_digests[src] = digest
            continue
        current = _analyze_structure(
            native_getter(), src, positions, cell, pbc, spins, atomic_numbers
        )
        evidence.append(current)
        computed_count += 1
        if store_records is not None:
            store_records[src] = current
        if store_digests is not None:
            store_digests[src] = digest
    return (
        _aggregate_composition_magnetic(point, evidence, missing),
        reused_count,
        computed_count,
    )


def _spin_content_fingerprint(
    geometry: GeometrySnapshot,
    structures: Sequence[Any],
) -> str:
    """Hash canonical ``spin`` arrays aligned with ``geometry.source_indices``."""
    hasher = hashlib.blake2b(digest_size=16)
    offsets = geometry.atom_offsets
    structure_count = len(structures)
    for row, raw_index in enumerate(geometry.source_indices):
        source_index = int(raw_index)
        atom_count = int(offsets[row + 1] - offsets[row])
        hasher.update(struct.pack("<qi", source_index, atom_count))
        if source_index < 0 or source_index >= structure_count:
            hasher.update(b"\x00")
            continue
        spins = _spin_array(structures[source_index], atom_count)
        if spins is None:
            hasher.update(b"\x00")
            continue
        hasher.update(b"\x01")
        normalized = np.where(spins == 0.0, np.float32(0.0), spins)
        hasher.update(memoryview(np.ascontiguousarray(normalized, dtype="<f4")))
    return hasher.hexdigest()


def _build_uncached(
    geometry: GeometrySnapshot,
    inventory: DatasetInventory,
    structures: Sequence[Any],
    progress: Callable[[int, int], None] | None,
    *,
    mem_records: Mapping[int, StructureMagneticEvidence] | None = None,
    mem_digests: Mapping[int, str] | None = None,
    disk_records: Mapping[int, StructureMagneticEvidence] | None = None,
    store_records: dict[int, StructureMagneticEvidence] | None = None,
    store_digests: dict[int, str] | None = None,
) -> tuple[MagneticInventory, int, int]:
    native_box: list[Any] = []

    def native_getter() -> Any:
        if not native_box:
            native_box.append(_native_module())
        return native_box[0]

    source_rows = {
        int(source_index): row
        for row, source_index in enumerate(geometry.source_indices)
    }
    completed = 0
    points: list[CompositionMagneticEvidence] = []
    total_reused = 0
    total_computed = 0
    for point in inventory.composition_points:
        point_evidence, reused, computed = _analyze_composition_point(
            native_getter,
            geometry,
            source_rows,
            structures,
            point,
            mem_records=mem_records,
            mem_digests=mem_digests,
            disk_records=disk_records,
            store_records=store_records,
            store_digests=store_digests,
        )
        points.append(point_evidence)
        total_reused += reused
        total_computed += computed
        completed += point.structure_count
        if progress is not None:
            progress(completed, inventory.structure_count)
    result = MagneticInventory(
        schema_version=MAGNETIC_SCHEMA_VERSION,
        method_id=MAGNETIC_METHOD_ID,
        analysis_strategy=MAGNETIC_ANALYSIS_STRATEGY,
        source_structure_count=inventory.structure_count,
        analyzed_structure_count=sum(point.analyzed_structure_count for point in points),
        missing_spin_count=sum(point.missing_spin_count for point in points),
        composition_points=tuple(points),
    )
    return result, total_reused, total_computed


def build_magnetic_inventory(
    geometry: GeometrySnapshot,
    inventory: DatasetInventory,
    structures: Sequence[Any],
    *,
    cache_owner: Any | None = None,
    progress: Callable[[int, int], None] | None = None,
    cached_structures: Mapping[int, StructureMagneticEvidence] | None = None,
) -> tuple[MagneticInventory, bool]:
    """Analyze every in-scope structure carrying a valid ``spin:R:3`` field."""
    version_key = (
        MAGNETIC_SCHEMA_VERSION,
        MAGNETIC_METHOD_ID,
        MAGNETIC_ANALYSIS_STRATEGY,
    )
    cache_key = (
        *version_key,
        tuple(int(index) for index in geometry.source_indices),
        _spin_content_fingerprint(geometry, structures),
    )
    geom_cache = _resolve_geometry_cache(cache_owner)
    reused_all_box = [False]

    def build() -> MagneticInventory:
        mem_records = (
            geom_cache.get_structure_evidence(
                "training-set-audit-magnetism",
                version_key,
                geometry.source_indices,
            )
            if geom_cache is not None
            else {}
        )
        mem_digests = (
            geom_cache.get_structure_evidence(
                "training-set-audit-magnetism:spin-digests",
                version_key,
                geometry.source_indices,
            )
            if geom_cache is not None
            else {}
        )
        store_records: dict[int, StructureMagneticEvidence] = {}
        store_digests: dict[int, str] = {}
        built, reused_count, computed_count = _build_uncached(
            geometry,
            inventory,
            structures,
            progress,
            mem_records=mem_records,
            mem_digests=mem_digests,
            disk_records=cached_structures,
            store_records=store_records,
            store_digests=store_digests,
        )
        if geom_cache is not None and store_records:
            geom_cache.put_structure_evidence(
                "training-set-audit-magnetism",
                version_key,
                store_records,
            )
            geom_cache.put_structure_evidence(
                "training-set-audit-magnetism:spin-digests",
                version_key,
                store_digests,
            )
        reused_all_box[0] = computed_count == 0 and reused_count > 0
        return built

    cached_analysis = getattr(cache_owner, "cached_geometry_analysis", None)
    if callable(cached_analysis):
        result, scope_hit = cached_analysis(
            "training-set-audit-magnetism", cache_key, build
        )
    else:
        result, scope_hit = build(), False
    if scope_hit and progress is not None:
        progress(result.source_structure_count, result.source_structure_count)
    return result, bool(scope_hit or reused_all_box[0])


def summarize_magnetic_inventory(
    inventory: MagneticInventory,
    reduced_counts: set[tuple[int, ...]] | None = None,
) -> MagneticEvidenceSummary | None:
    """Aggregate magnetic-order evidence for selected composition points."""
    points = tuple(
        point
        for point in inventory.composition_points
        if reduced_counts is None or point.reduced_counts in reduced_counts
    )
    analyzed = sum(point.analyzed_structure_count for point in points)
    if analyzed <= 0:
        return None
    labels: Counter[str] = Counter()
    confidence: Counter[str] = Counter()
    for point in points:
        for label, fraction in point.order_fractions:
            labels[label] += point.analyzed_structure_count * fraction
        confidence.update(dict(point.confidence_counts))
    weighted = lambda name: sum(
        point.analyzed_structure_count * getattr(point, name) for point in points
    ) / analyzed
    all_structures = tuple(
        structure for point in points for structure in point.structures
    )
    return MagneticEvidenceSummary(
        source_structure_count=sum(point.source_structure_count for point in points),
        analyzed_structure_count=analyzed,
        missing_spin_count=sum(point.missing_spin_count for point in points),
        order_fractions=_ranked_fractions(labels, analyzed, _ORDER_LABELS),
        confidence_counts=tuple(
            (label, confidence[label])
            for label in ("strong", "mixed", "unresolved")
            if confidence[label]
        ),
        mean_net_moment_ratio=weighted("mean_net_moment_ratio"),
        mean_collinearity=weighted("mean_collinearity"),
        mean_q_peak_strength=weighted("mean_q_peak_strength"),
        element_summaries=_summarize_elements(all_structures),
        element_pair_summaries=_summarize_element_pairs(all_structures),
        shell_chemical_pairs=aggregate_chemical_sro_pairs(
            item.shell_chemical_pairs for item in all_structures
        ),
        shell_magnetic_pairs=aggregate_magnetic_sro_pairs(
            item.shell_magnetic_pairs for item in all_structures
        ),
        chem_mag_coupling=aggregate_chem_mag_coupling(
            item.chem_mag_coupling for item in all_structures
        ),
    )
