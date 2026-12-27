"""Complete shell-resolved chemical SRO inventory for Training Set Audit.

Computes Warren-Cowley chemical short-range order (1NN / 2NN) for every
multi-element structure regardless of whether the dataset carries magnetic
``spin`` vectors. Single-element structures and single-element datasets are
skipped in O(1), and structures already analyzed by ``MagneticInventory`` reuse
their single-pass shell chemical SRO directly without repeating the C++ pass.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import importlib
from typing import Any

from ase.data import chemical_symbols
import numpy as np

from NepTrainKit.core.geometry_cache import GeometrySnapshot, StructureGeometryCache

from .result import (
    ChemicalSroInventory,
    ChemicalSroPair,
    ChemicalSroSummary,
    CompositionChemicalSroEvidence,
    CompositionPoint,
    DatasetInventory,
    MagneticInventory,
    StructureChemicalSroEvidence,
)
from .sro import (
    _payload_to_chemical_pairs,
    aggregate_chemical_sro_pairs,
    analyze_arrays_sro,
)


CHEMICAL_SRO_SCHEMA_VERSION = "chemical-sro-inventory-v1"
CHEMICAL_SRO_METHOD_ID = "warren-cowley-shell-sro-v1"
CHEMICAL_SRO_ANALYSIS_STRATEGY = "all-multi-element-structures-v1"

CHEMICAL_SRO_PARTITION_LABELS = (
    "sro_ordered",
    "sro_random",
    "sro_clustered",
    "sro_single_element",
)

_SRO_ORDERING_THRESHOLD = -0.10
_SRO_CLUSTERING_THRESHOLD = 0.10


def _native_module() -> Any | None:
    try:
        return importlib.import_module("NepTrainKit._native._magnetism")
    except ImportError:
        return None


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


def structure_first_shell_alpha(
    structure: StructureChemicalSroEvidence,
) -> float | None:
    """Return the contact-weighted 1NN hetero-pair Warren-Cowley alpha."""
    hetero_1nn = [
        pair
        for pair in structure.shell_chemical_pairs
        if pair.shell == 1 and pair.element_a != pair.element_b and pair.center_count > 0
    ]
    if not hetero_1nn:
        return None
    weights = [float(pair.center_count) * max(pair.mean_coordination, 1.0e-12) for pair in hetero_1nn]
    total_weight = sum(weights)
    if total_weight <= 0.0:
        return float(np.mean([pair.alpha for pair in hetero_1nn]))
    return sum(pair.alpha * w for pair, w in zip(hetero_1nn, weights)) / total_weight


def chemical_sro_partition_label(
    structure: StructureChemicalSroEvidence,
) -> str:
    """Classify one multi-element structure's 1NN chemical SRO regime."""
    if len(structure.elements) < 2:
        return "sro_single_element"
    alpha_1nn = structure_first_shell_alpha(structure)
    if alpha_1nn is None:
        return "sro_random"
    if alpha_1nn <= _SRO_ORDERING_THRESHOLD:
        return "sro_ordered"
    if alpha_1nn >= _SRO_CLUSTERING_THRESHOLD:
        return "sro_clustered"
    return "sro_random"


def _analyze_structure_chemical_sro(
    native: Any | None,
    source_index: int,
    positions: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    atomic_numbers: np.ndarray,
    *,
    max_shells: int = 2,
    shell_gap_ratio: float = 1.18,
) -> StructureChemicalSroEvidence:
    unique_z = sorted({int(z) for z in atomic_numbers.tolist() if 0 < int(z) < len(chemical_symbols)})
    elements = tuple(chemical_symbols[z] for z in unique_z)
    if len(elements) < 2 or len(positions) < 2:
        return StructureChemicalSroEvidence(
            source_index=int(source_index),
            atom_count=len(positions),
            elements=elements,
            shell_chemical_pairs=(),
        )
    numbers_i16 = np.ascontiguousarray(atomic_numbers, dtype=np.int16)
    shell_fn = getattr(native, "analyze_shell_sro_and_magnetism", None) if native is not None else None
    if callable(shell_fn):
        payload = shell_fn(
            positions,
            cell,
            pbc,
            None,
            numbers_i16,
            int(max_shells),
            float(shell_gap_ratio),
            1,
        )
        pairs = _payload_to_chemical_pairs(payload["chemical_sro"])
    else:
        evidence = analyze_arrays_sro(
            positions,
            cell,
            pbc,
            None,
            numbers_i16,
            source_index=int(source_index),
            max_shells=max_shells,
            shell_gap_ratio=shell_gap_ratio,
            q_max=1,
            use_native=False,
        )
        pairs = evidence.chemical_pairs
    return StructureChemicalSroEvidence(
        source_index=int(source_index),
        atom_count=len(positions),
        elements=elements,
        shell_chemical_pairs=pairs,
    )


def _reused_chemical_pairs_map(
    magnetic_inventory: MagneticInventory | None,
) -> dict[int, tuple[ChemicalSroPair, ...]]:
    if magnetic_inventory is None:
        return {}
    reused: dict[int, tuple[ChemicalSroPair, ...]] = {}
    for point in magnetic_inventory.composition_points:
        for structure in point.structures:
            if structure.shell_chemical_pairs:
                reused[int(structure.source_index)] = structure.shell_chemical_pairs
    return reused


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


def _analyze_composition_point(
    native: Any | None,
    geometry: GeometrySnapshot,
    source_rows: dict[int, int],
    point: CompositionPoint,
    inventory_elements: tuple[str, ...],
    reused_by_source: dict[int, tuple[ChemicalSroPair, ...]],
    *,
    cached_by_source: Mapping[int, StructureChemicalSroEvidence] | None = None,
    computed_out: dict[int, StructureChemicalSroEvidence] | None = None,
) -> tuple[CompositionChemicalSroEvidence, int, int]:
    present_elements = tuple(
        element
        for element, count in zip(inventory_elements, point.reduced_counts)
        if count > 0
    )
    if len(present_elements) < 2:
        return (
            CompositionChemicalSroEvidence(
                reduced_counts=point.reduced_counts,
                source_structure_count=point.structure_count,
                analyzed_structure_count=0,
                skipped_single_element_count=point.structure_count,
                shell_chemical_pairs=(),
                structures=(),
            ),
            0,
            0,
        )

    evidence: list[StructureChemicalSroEvidence] = []
    skipped = 0
    reused_count = 0
    computed_count = 0
    for source_index in point.structure_indices:
        src = int(source_index)
        row = source_rows.get(src)
        if row is None:
            skipped += 1
            continue
        cached = cached_by_source.get(src) if cached_by_source is not None else None
        if cached is not None:
            if len(cached.elements) < 2:
                skipped += 1
            else:
                evidence.append(cached)
                reused_count += 1
            continue
        positions, cell, pbc, atomic_numbers = _frame_geometry(geometry, row)
        reused_pairs = reused_by_source.get(src)
        if reused_pairs is not None:
            unique_z = sorted(
                {int(z) for z in atomic_numbers.tolist() if 0 < int(z) < len(chemical_symbols)}
            )
            current = StructureChemicalSroEvidence(
                source_index=src,
                atom_count=len(positions),
                elements=tuple(chemical_symbols[z] for z in unique_z),
                shell_chemical_pairs=reused_pairs,
            )
        else:
            current = _analyze_structure_chemical_sro(
                native,
                src,
                positions,
                cell,
                pbc,
                atomic_numbers,
            )
        if computed_out is not None:
            computed_out[src] = current
        if len(current.elements) < 2:
            skipped += 1
            continue
        evidence.append(current)
        computed_count += 1

    return (
        CompositionChemicalSroEvidence(
            reduced_counts=point.reduced_counts,
            source_structure_count=point.structure_count,
            analyzed_structure_count=len(evidence),
            skipped_single_element_count=skipped,
            shell_chemical_pairs=aggregate_chemical_sro_pairs(
                item.shell_chemical_pairs for item in evidence
            ),
            structures=tuple(evidence),
        ),
        reused_count,
        computed_count,
    )


def _build_uncached(
    geometry: GeometrySnapshot,
    inventory: DatasetInventory,
    magnetic_inventory: MagneticInventory | None,
    progress: Callable[[int, int], None] | None,
    *,
    cached_by_source: Mapping[int, StructureChemicalSroEvidence] | None = None,
    computed_out: dict[int, StructureChemicalSroEvidence] | None = None,
) -> tuple[ChemicalSroInventory, int, int]:
    native = _native_module()
    source_rows = {
        int(source_index): row
        for row, source_index in enumerate(geometry.source_indices)
    }
    reused_by_source = _reused_chemical_pairs_map(magnetic_inventory)
    completed = 0
    points: list[CompositionChemicalSroEvidence] = []
    total_reused = 0
    total_computed = 0
    for point in inventory.composition_points:
        point_evidence, reused, computed = _analyze_composition_point(
            native,
            geometry,
            source_rows,
            point,
            inventory.elements,
            reused_by_source,
            cached_by_source=cached_by_source,
            computed_out=computed_out,
        )
        points.append(point_evidence)
        total_reused += reused
        total_computed += computed
        completed += point.structure_count
        if progress is not None:
            progress(completed, inventory.structure_count)
    result = ChemicalSroInventory(
        schema_version=CHEMICAL_SRO_SCHEMA_VERSION,
        method_id=CHEMICAL_SRO_METHOD_ID,
        analysis_strategy=CHEMICAL_SRO_ANALYSIS_STRATEGY,
        source_structure_count=inventory.structure_count,
        analyzed_structure_count=sum(point.analyzed_structure_count for point in points),
        skipped_single_element_count=sum(
            point.skipped_single_element_count for point in points
        ),
        composition_points=tuple(points),
    )
    return result, total_reused, total_computed


def build_chemical_sro_inventory(
    geometry: GeometrySnapshot,
    inventory: DatasetInventory,
    *,
    magnetic_inventory: MagneticInventory | None = None,
    cache_owner: Any | None = None,
    progress: Callable[[int, int], None] | None = None,
    cached_structures: Mapping[int, StructureChemicalSroEvidence] | None = None,
) -> tuple[ChemicalSroInventory, bool]:
    """Analyze shell-resolved Warren-Cowley chemical SRO for all multi-element frames."""
    version_key = (
        CHEMICAL_SRO_SCHEMA_VERSION,
        CHEMICAL_SRO_METHOD_ID,
        CHEMICAL_SRO_ANALYSIS_STRATEGY,
    )
    cache_key = (
        *version_key,
        tuple(int(index) for index in geometry.source_indices),
    )
    geom_cache = _resolve_geometry_cache(cache_owner)
    reused_all_box = [False]

    def build() -> ChemicalSroInventory:
        available: dict[int, StructureChemicalSroEvidence] = {}
        if cached_structures:
            for source_index, item in cached_structures.items():
                available[int(source_index)] = item
        if geom_cache is not None:
            available.update(
                geom_cache.get_structure_evidence(
                    "training-set-audit-chemical-sro",
                    version_key,
                    geometry.source_indices,
                )
            )
        newly_computed: dict[int, StructureChemicalSroEvidence] = {}
        built, reused_count, computed_count = _build_uncached(
            geometry,
            inventory,
            magnetic_inventory,
            progress,
            cached_by_source=available,
            computed_out=newly_computed,
        )
        if geom_cache is not None:
            to_store: dict[int, StructureChemicalSroEvidence] = {}
            if cached_structures:
                to_store.update({int(k): v for k, v in cached_structures.items()})
            to_store.update(newly_computed)
            if to_store:
                geom_cache.put_structure_evidence(
                    "training-set-audit-chemical-sro",
                    version_key,
                    to_store,
                )
        reused_all_box[0] = computed_count == 0 and reused_count > 0
        return built

    cached_analysis = getattr(cache_owner, "cached_geometry_analysis", None)
    if callable(cached_analysis):
        result, scope_hit = cached_analysis(
            "training-set-audit-chemical-sro", cache_key, build
        )
    else:
        result, scope_hit = build(), False
    if scope_hit and progress is not None:
        progress(result.source_structure_count, result.source_structure_count)
    return result, bool(scope_hit or reused_all_box[0])


def summarize_chemical_sro_inventory(
    inventory: ChemicalSroInventory,
    reduced_counts: set[tuple[int, ...]] | None = None,
) -> ChemicalSroSummary | None:
    """Aggregate shell-resolved chemical SRO for selected composition points."""
    points = tuple(
        point
        for point in inventory.composition_points
        if reduced_counts is None or point.reduced_counts in reduced_counts
    )
    analyzed = sum(point.analyzed_structure_count for point in points)
    if analyzed <= 0:
        return None
    all_structures = tuple(
        structure for point in points for structure in point.structures
    )
    return ChemicalSroSummary(
        source_structure_count=sum(point.source_structure_count for point in points),
        analyzed_structure_count=analyzed,
        skipped_single_element_count=sum(
            point.skipped_single_element_count for point in points
        ),
        shell_chemical_pairs=aggregate_chemical_sro_pairs(
            item.shell_chemical_pairs for item in all_structures
        ),
    )


__all__ = [
    "CHEMICAL_SRO_SCHEMA_VERSION",
    "CHEMICAL_SRO_METHOD_ID",
    "CHEMICAL_SRO_ANALYSIS_STRATEGY",
    "CHEMICAL_SRO_PARTITION_LABELS",
    "structure_first_shell_alpha",
    "chemical_sro_partition_label",
    "build_chemical_sro_inventory",
    "summarize_chemical_sro_inventory",
]
