"""Feature construction for representative whole-dataset sampling.

Preserve whole-structure features and the actual atomic environments. The
coverage engine fits shared scales and evaluates each view without allowing
one high-variance view to hide another.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from ase.data import atomic_numbers as _ase_atomic_numbers

from NepTrainKit.core.audit.magnetic_inventory import _spin_array, analyze_structure_magnetism
from NepTrainKit.core.geometry_cache import structure_cell_array, structure_pbc_flags
from NepTrainKit.core.sro_sampling import _pair_counts_from_species, _warren_cowley_alpha_value, detect_neighbor_shells

try:
    from NepTrainKit._native import _magnetism as _native_magnetism
except ImportError:
    _native_magnetism = None

_SCALE_EPS = 1.0e-12


def _input_environment_reference(positions, cell, pbc, spins):
    """ASE fallback for the native, model-independent input fingerprint."""
    from ase import Atoms
    from ase.neighborlist import neighbor_list

    atoms = Atoms(positions=positions, cell=cell, pbc=pbc)
    n = len(atoms)
    cutoff = max(abs(np.linalg.det(cell)) / max(1, n), 1.0) ** (1 / 3) * 2
    for _ in range(16):
        centers, sources, vectors = neighbor_list("ijD", atoms, cutoff)
        distances = np.linalg.norm(vectors, axis=1)
        nonzero = distances > 1e-12
        centers, sources, vectors, distances = (
            value[nonzero] for value in (centers, sources, vectors, distances))
        counts = np.bincount(centers, minlength=n)
        required = 12 if np.any(pbc) else min(12, max(0, n - 1))
        if np.all(counts >= required):
            break
        cutoff *= 1.7
    output = np.zeros((n, 17 if spins is not None else 12))
    magnitudes = None if spins is None else np.linalg.norm(spins, axis=1)
    for i in range(n):
        edges = np.flatnonzero(centers == i)
        edges = edges[np.argsort(distances[edges])]
        if len(edges):
            boundary = distances[edges[min(11, len(edges) - 1)]]
            edges = edges[distances[edges] <= boundary + max(1.0, boundary) * 1e-7]
            output[i, :12] = distances[edges[np.minimum(np.arange(12), len(edges) - 1)]]
        if spins is None:
            continue
        output[i, 12] = magnitudes[i]
        if magnitudes[i] <= 1e-8 or not len(edges):
            continue
        direction = spins[i] / magnitudes[i]
        projection = (vectors[edges] @ direction) / distances[edges]
        output[i, 14:] = [np.mean(projection ** power) for power in (2, 4, 6)]
        other = sources[edges]
        unit = spins[other] / np.maximum(magnitudes[other, None], 1e-8)
        unit[magnitudes[other] <= 1e-8] = 0.0
        output[i, 13] = np.mean(unit @ direction)
    return output


def _input_environment(structure, spin_model):
    """Read only coordinates, cell/PBC, and canonical spin inputs."""
    from ase.cell import Cell

    positions = np.asarray(structure.positions, dtype=np.float64)
    pbc = np.asarray(structure_pbc_flags(structure), dtype=bool)
    cell = structure_cell_array(structure)
    if not np.all(pbc):
        # Vacuum vectors are not part of the periodic geometry and must not
        # determine the neighbor-search radius (or make a slab singular).
        cell = cell.copy()
        cell[~pbc] = 0.0
        cell = Cell(cell).complete().array
    spins = _spin_array(structure, len(structure)) if spin_model else None
    try:
        from NepTrainKit._native import _sampling
    except ImportError:
        _sampling = None
    if _sampling is not None and hasattr(_sampling, "input_environment_features"):
        return _sampling.input_environment_features(positions, cell, pbc, spins)
    return _input_environment_reference(positions, cell, pbc, spins)


def _finite_or_zero(value: Any) -> float:
    val = float(value)
    return val if np.isfinite(val) else 0.0


def _chemical_sro_feature_row_native(
    structure: Any,
    symbols: np.ndarray,
    unique_symbols: list[str],
    native_fn: Any,
) -> dict[str, np.ndarray] | None:
    """Fast C++ 1st/2nd-shell chemical SRO extraction for periodic structures."""
    try:
        pbc = np.asarray(structure_pbc_flags(structure), dtype=bool).reshape(3)
    except ValueError:
        return None
    if not np.all(pbc):
        return None

    cell_f64 = np.asarray(structure_cell_array(structure, dtype=np.float64), dtype=np.float64).reshape(3, 3)
    if not np.isfinite(cell_f64).all() or abs(float(np.linalg.det(cell_f64))) <= 1.0e-8:
        return None

    positions = np.ascontiguousarray(structure.positions, dtype=np.float32)
    n_atoms = len(symbols)
    if positions.shape != (n_atoms, 3) or not np.isfinite(positions).all():
        return None

    try:
        sym_to_z = {sym: int(_ase_atomic_numbers[sym]) for sym in unique_symbols}
    except KeyError:
        return None

    atomic_numbers_view = getattr(structure, "atomic_numbers_view", None)
    if callable(atomic_numbers_view):
        z_arr = np.ascontiguousarray(atomic_numbers_view(np.int16), dtype=np.int16).reshape(-1)
    elif hasattr(structure, "numbers"):
        z_arr = np.ascontiguousarray(structure.numbers, dtype=np.int16).reshape(-1)
    else:
        z_arr = np.asarray([sym_to_z[str(s)] for s in symbols], dtype=np.int16)
    if z_arr.shape != (n_atoms,):
        return None

    try:
        payload = native_fn(
            positions,
            np.ascontiguousarray(cell_f64, dtype=np.float32),
            np.ascontiguousarray(pbc, dtype=bool),
            None,
            z_arr,
            2,
            1.18,
            1,
        )
    except (RuntimeError, ValueError):
        return None

    chem_rows = payload.get("chemical_sro") or ()
    if not chem_rows:
        return None

    lookup = {
        (int(entry[0]), int(entry[1]), int(entry[2])): entry
        for entry in chem_rows
    }

    def _pair_shell_stats(shell: int, z_a: int, z_b: int) -> tuple[float, float, float]:
        row_ab = lookup.get((shell, z_a, z_b))
        row_ba = lookup.get((shell, z_b, z_a))
        p_ba = float(row_ab[6]) if row_ab is not None else 0.0
        p_ab = float(row_ba[6]) if row_ba is not None else 0.0
        terms: list[float] = []
        if row_ab is not None and float(row_ab[7]) > 1.0e-12:
            terms.append(float(row_ab[8]))
        if row_ba is not None and float(row_ba[7]) > 1.0e-12:
            terms.append(float(row_ba[8]))
        alpha = float(sum(terms) / len(terms)) if terms else 0.0
        return alpha, p_ba, p_ab

    row: dict[str, np.ndarray] = {}
    n_species = len(unique_symbols)
    for a_id, sym_a in enumerate(unique_symbols):
        z_a = sym_to_z[sym_a]
        for b_id in range(a_id + 1, n_species):
            sym_b = unique_symbols[b_id]
            z_b = sym_to_z[sym_b]
            alpha1, p_b_given_a1, p_a_given_b1 = _pair_shell_stats(1, z_a, z_b)
            alpha2, p_b_given_a2, p_a_given_b2 = _pair_shell_stats(2, z_a, z_b)
            row[f"input_chemical_sro:{sym_a}-{sym_b}"] = np.asarray(
                (
                    alpha1,
                    p_b_given_a1,
                    p_a_given_b1,
                    p_b_given_a1,
                    p_b_given_a1,
                    p_b_given_a1,
                    p_a_given_b1,
                    p_a_given_b1,
                    p_a_given_b1,
                    alpha2,
                    p_b_given_a2,
                    p_a_given_b2,
                ),
                dtype=np.float64,
            )
    return row


def _chemical_sro_feature_row(
    structure: Any,
    symbols: np.ndarray,
    unique_symbols: list[str],
) -> dict[str, np.ndarray]:
    """Model-free 1st/2nd shell chemical composition and Warren-Cowley SRO."""
    if len(unique_symbols) < 2 or len(symbols) < 2:
        return {}
    native_fn = getattr(_native_magnetism, "analyze_shell_sro_and_magnetism", None)
    if callable(native_fn):
        native_row = _chemical_sro_feature_row_native(
            structure,
            symbols,
            unique_symbols,
            native_fn,
        )
        if native_row is not None:
            return native_row
    shells = detect_neighbor_shells(structure, max_shells=2)
    if not shells:
        return {}

    n_atoms = len(symbols)
    n_species = len(unique_symbols)
    sp_to_id = {sym: idx for idx, sym in enumerate(unique_symbols)}
    species_ids = np.asarray([sp_to_id[str(sym)] for sym in symbols], dtype=np.int64)
    counts = np.bincount(species_ids, minlength=n_species)
    fractions = counts.astype(np.float64) / float(n_atoms)
    pair_counts, coord_sums = _pair_counts_from_species(species_ids, n_species, shells)

    shell1 = shells[0]
    local_frac = np.zeros((n_atoms, n_species), dtype=np.float64)
    sp_list = species_ids.tolist()
    for i in range(n_atoms):
        z_i = shell1.coordination[i]
        if z_i <= 0:
            continue
        inv_z = 1.0 / float(z_i)
        sm = shell1.self_multiplicity[i]
        if sm:
            local_frac[i, sp_list[i]] += float(sm) * inv_z
        for j, mult in shell1.neighbors[i]:
            local_frac[i, sp_list[j]] += float(mult) * inv_z

    has_shell2 = len(shells) >= 2
    row: dict[str, np.ndarray] = {}
    for a_id, sym_a in enumerate(unique_symbols):
        mask_a = species_ids == a_id
        for b_id in range(a_id + 1, n_species):
            sym_b = unique_symbols[b_id]
            mask_b = species_ids == b_id

            z_a1 = int(coord_sums[0, a_id])
            z_b1 = int(coord_sums[0, b_id])
            n_ab1 = int(pair_counts[0, a_id, b_id])
            alpha1 = _warren_cowley_alpha_value(
                n_ab1,
                z_a1,
                z_b1,
                float(fractions[a_id]),
                float(fractions[b_id]),
                same_species=False,
            )
            p_b_given_a1 = float(n_ab1) / float(z_a1) if z_a1 > 0 else 0.0
            p_a_given_b1 = float(n_ab1) / float(z_b1) if z_b1 > 0 else 0.0
            q_b_around_a = np.quantile(local_frac[mask_a, b_id], (0.0, 0.5, 1.0))
            q_a_around_b = np.quantile(local_frac[mask_b, a_id], (0.0, 0.5, 1.0))

            if has_shell2:
                z_a2 = int(coord_sums[1, a_id])
                z_b2 = int(coord_sums[1, b_id])
                n_ab2 = int(pair_counts[1, a_id, b_id])
                alpha2 = _warren_cowley_alpha_value(
                    n_ab2,
                    z_a2,
                    z_b2,
                    float(fractions[a_id]),
                    float(fractions[b_id]),
                    same_species=False,
                )
                p_b_given_a2 = float(n_ab2) / float(z_a2) if z_a2 > 0 else 0.0
                p_a_given_b2 = float(n_ab2) / float(z_b2) if z_b2 > 0 else 0.0
            else:
                alpha2 = 0.0
                p_b_given_a2 = 0.0
                p_a_given_b2 = 0.0

            row[f"input_chemical_sro:{sym_a}-{sym_b}"] = np.asarray(
                (
                    alpha1,
                    p_b_given_a1,
                    p_a_given_b1,
                    float(q_b_around_a[0]),
                    float(q_b_around_a[1]),
                    float(q_b_around_a[2]),
                    float(q_a_around_b[0]),
                    float(q_a_around_b[1]),
                    float(q_a_around_b[2]),
                    alpha2,
                    p_b_given_a2,
                    p_a_given_b2,
                ),
                dtype=np.float64,
            )
    return row


def _input_feature_blocks(structures, spin_model):
    """Element-resolved distributions retain small sublattice/scan changes.

    Geometry uses the first twelve neighbor radii; multi-element structures
    additionally capture 1st/2nd-shell chemical composition and Warren-Cowley
    SRO; spin inputs retain magnitudes, relative alignment and orientation
    relative to bonds. Min/median/max summaries are atom-order and supercell
    invariant. Completing the outer neighbor shell avoids breaking spatial
    rotation invariance.
    """
    rows = []
    for structure in structures:
        symbols = np.asarray(structure.get_chemical_symbols()
                             if hasattr(structure, "get_chemical_symbols") else structure.elements)
        local = _input_environment(structure, spin_model)
        views = {"geometry": local[:, :12]}
        if spin_model:
            views["moment"] = local[:, 12:13] if local.shape[1] == 17 else np.zeros((len(local), 1))
            views["orientation"] = local[:, 13:] if local.shape[1] == 17 else np.zeros((len(local), 4))
        row = {}
        unique_symbols = sorted(set(str(s) for s in symbols))
        for symbol in unique_symbols:
            for name, values in views.items():
                row[f"input_{name}:{symbol}"] = np.quantile(
                    values[symbols == symbol], (0, .5, 1), axis=0).ravel()
        row.update(_chemical_sro_feature_row(structure, symbols, unique_symbols))
        rows.append(row)
    names = sorted({name for row in rows for name in row})
    values = []
    for name in names:
        width = next(len(row[name]) for row in rows if name in row)
        values.append(np.vstack([row.get(name, np.zeros(width)) for row in rows]))
    return names, values


@dataclass(frozen=True)
class SamplingFeatureBlocks:
    """Named continuous feature blocks aligned one-to-one with structures."""

    names: tuple[str, ...]
    values: tuple[np.ndarray, ...]
    atomic_values: np.ndarray | None = None
    atom_counts: tuple[int, ...] = ()
    atom_species: tuple[str, ...] = ()

    @property
    def row_count(self) -> int:
        return 0 if not self.values else int(self.values[0].shape[0])



def _validated_structure_descriptors(
    descriptors: np.ndarray,
    structure_count: int,
) -> np.ndarray:
    values = np.ascontiguousarray(descriptors, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] != int(structure_count) or values.shape[1] < 1:
        raise ValueError("structure descriptors must align with structures")
    if not np.isfinite(values).all():
        raise ValueError("structure descriptors must be finite")
    return values


def _cell_feature_row(structure: Any) -> np.ndarray:
    cell = np.asarray(structure_cell_array(structure), dtype=np.float64).reshape(3, 3)
    pbc = np.asarray(structure_pbc_flags(structure), dtype=np.float64).reshape(3)
    atom_count = max(1, len(structure))
    volume = abs(float(np.linalg.det(cell)))
    volume_per_atom = np.log(max(volume / atom_count, _SCALE_EPS)) if np.all(pbc) else 0.0

    # Cell angles/shape depend on the chosen periodic basis and supercell.
    # Local descriptors carry strain; retain the basis-independent density here.
    return np.concatenate(([volume_per_atom], np.sort(pbc)))


def _magnetic_evidence_by_source(magnetic_inventory: Any | None) -> dict[int, Any]:
    if magnetic_inventory is None:
        return {}
    if isinstance(magnetic_inventory, Mapping):
        return {int(index): evidence for index, evidence in magnetic_inventory.items()}
    plan_getter = getattr(magnetic_inventory, "magnetic_evidence_map", None)
    if callable(plan_getter):
        return {int(index): evidence for index, evidence in plan_getter().items()}
    points = getattr(magnetic_inventory, "composition_points", None)
    if points is not None:
        return {
            int(evidence.source_index): evidence
            for point in points
            for evidence in point.structures
        }
    return {}


def _resolve_magnetic_evidences(
    structures: Sequence[Any],
    *,
    magnetic_inventory: Any | None = None,
    source_indices: Sequence[int] | None = None,
) -> list[Any]:
    if source_indices is None:
        resolved_sources = tuple(range(len(structures)))
    else:
        resolved_sources = tuple(int(index) for index in source_indices)
        if len(resolved_sources) != len(structures):
            raise ValueError("source_indices length mismatch")
    cached = _magnetic_evidence_by_source(magnetic_inventory)
    evidences: list[Any] = []
    for src_index, structure in zip(resolved_sources, structures):
        if src_index in cached:
            evidences.append(cached[src_index])
        elif magnetic_inventory is not None and _spin_array(structure, len(structure)) is None:
            evidences.append(None)
        else:
            evidences.append(analyze_structure_magnetism(structure, source_index=src_index))
    return evidences


def _magnetic_row_from_evidence(evidence: Any | None) -> np.ndarray:
    if evidence is None:
        return np.zeros(9, dtype=np.float64)

    # A peak direction is undefined for uniform/weakly modulated spins and
    # depends on the reciprocal-cell convention. Do not treat that categorical
    # estimate as a continuous Euclidean coordinate. Spin-model descriptors
    # retain model-resolved directional (including SOC) information.
    return np.asarray((
        _finite_or_zero(evidence.mean_moment),
        _finite_or_zero(evidence.moment_std),
        _finite_or_zero(evidence.net_moment_ratio),
        _finite_or_zero(evidence.collinearity),
        _finite_or_zero(evidence.coplanarity),
        _finite_or_zero(evidence.neighbor_correlation),
        _finite_or_zero(evidence.neighbor_abs_correlation),
        _finite_or_zero(evidence.parallel_fraction),
        _finite_or_zero(evidence.antiparallel_fraction),
    ), dtype=np.float64)


def _magnetic_feature_row(structure: Any) -> np.ndarray:
    return _magnetic_row_from_evidence(
        analyze_structure_magnetism(structure, source_index=0)
    )


def _magnetic_element_feature_blocks(
    evidences: Sequence[Any],
) -> tuple[list[str], list[np.ndarray]]:
    """Build element-resolved and element-pair magnetic SRO feature blocks."""
    rows: list[dict[str, np.ndarray]] = []
    for evidence in evidences:
        row: dict[str, np.ndarray] = {}
        if evidence is not None:
            for item in getattr(evidence, "element_evidence", ()) or ():
                row[f"input_magnetic_element:{item.element}"] = np.asarray(
                    (
                        _finite_or_zero(item.mean_moment),
                        _finite_or_zero(item.net_moment_ratio),
                        _finite_or_zero(item.collinearity),
                        _finite_or_zero(item.intra_element_correlation),
                    ),
                    dtype=np.float64,
                )
            for pair in getattr(evidence, "element_pair_evidence", ()) or ():
                elem_a, elem_b = sorted((str(pair.element_a), str(pair.element_b)))
                row[f"input_magnetic_pair:{elem_a}-{elem_b}"] = np.asarray(
                    (_finite_or_zero(pair.correlation),),
                    dtype=np.float64,
                )
        rows.append(row)
    names = sorted({name for row in rows for name in row})
    values: list[np.ndarray] = []
    for name in names:
        width = next(len(row[name]) for row in rows if name in row)
        values.append(
            np.vstack([row.get(name, np.zeros(width, dtype=np.float64)) for row in rows])
        )
    return names, values


def build_sampling_feature_blocks(
    structures: Sequence[Any],
    structure_descriptors: np.ndarray,
    *,
    per_atom_descriptors: np.ndarray | None = None,
    spin_model: bool,
    magnetic_inventory: Any | None = None,
    source_indices: Sequence[int] | None = None,
) -> SamplingFeatureBlocks:
    """Keep structure views plus aligned atomic descriptors and central species."""
    structure_list = tuple(structures)
    mean = _validated_structure_descriptors(
        structure_descriptors,
        len(structure_list),
    )
    names: list[str] = ["descriptor_mean"]
    blocks: list[np.ndarray] = [mean]
    if per_atom_descriptors is not None:
        atomic = np.asarray(per_atom_descriptors, dtype=np.float64)
        if atomic.shape != (sum(len(s) for s in structure_list), mean.shape[1]):
            raise ValueError("atomic descriptors must align with structures and model dimensions")
        if not np.isfinite(atomic).all():
            raise ValueError("atomic descriptors must be finite")
    lattice = np.vstack([_cell_feature_row(structure) for structure in structure_list])
    names.append("lattice")
    blocks.append(lattice)
    mag_extra_names: list[str] = []
    mag_extra_blocks: list[np.ndarray] = []
    if spin_model:
        evidences = _resolve_magnetic_evidences(
            structure_list,
            magnetic_inventory=magnetic_inventory,
            source_indices=source_indices,
        )
        magnetic = np.vstack(
            [_magnetic_row_from_evidence(evidence) for evidence in evidences]
        )
        names.append("magnetism")
        blocks.append(magnetic)
        mag_extra_names, mag_extra_blocks = _magnetic_element_feature_blocks(evidences)
    input_names, input_blocks = _input_feature_blocks(structure_list, spin_model)
    names.extend(input_names)
    blocks.extend(input_blocks)
    names.extend(mag_extra_names)
    blocks.extend(mag_extra_blocks)
    symbols = tuple(
        str(symbol)
        for structure in structure_list
        for symbol in (structure.get_chemical_symbols()
                       if hasattr(structure, "get_chemical_symbols") else structure.elements)
    )
    return SamplingFeatureBlocks(
        tuple(names), tuple(blocks),
        None if per_atom_descriptors is None else np.asarray(per_atom_descriptors, dtype=np.float64),
        tuple(len(s) for s in structure_list), symbols,
    )


def _normalize_block_sets(
    candidate: np.ndarray,
    existing: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray | None]:
    fit = candidate if existing is None else np.vstack((candidate, existing))
    # Duplicate trajectory frames must not redefine the metric. Fit one scale
    # across the comparable pool, never separately inside a phase/spin label.
    fit = np.unique(fit, axis=0)
    center = np.mean(fit, axis=0)
    standard = np.std(fit, axis=0)
    # Regularized standardization: bounded amplification of near-constant
    # coordinates, without dividing by a tiny IQR of a multimodal population.
    floor = max(float(np.max(standard, initial=0.0)) * 0.05, _SCALE_EPS)
    # Inputs may originate in float32. Do not turn roundoff from a rigid
    # rotation/rebased cell into an order-one coverage direction.
    active = standard > max(float(np.max(np.abs(fit), initial=0.0)) * 1e-6, _SCALE_EPS)
    scale = np.maximum(standard, floor)
    scale *= np.sqrt(max(1, int(np.count_nonzero(active))))
    candidate_normalized = (candidate - center) / scale
    candidate_normalized[:, ~active] = 0.0
    existing_normalized = None if existing is None else (existing - center) / scale
    if existing_normalized is not None:
        existing_normalized[:, ~active] = 0.0
    return candidate_normalized, existing_normalized


def _normalize_descriptor_sets(
    candidate: np.ndarray,
    existing: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Put descriptors on one RMS scale without changing their geometry.

    Unlike heterogeneous physical scalars, descriptor coordinates already
    belong to one model representation. Per-coordinate whitening changes its
    distance ordering and can amplify small directions. One scalar preserves
    all Euclidean distance ratios, including under orthogonal basis changes.
    """
    fit = candidate if existing is None else np.vstack((candidate, existing))
    fit = np.unique(fit, axis=0)
    center = np.mean(fit, axis=0)
    scale = max(float(np.sqrt(np.sum(np.var(fit, axis=0)))), _SCALE_EPS)
    return ((candidate - center) / scale,
            None if existing is None else (existing - center) / scale)
