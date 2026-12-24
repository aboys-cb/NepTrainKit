"""Pure-Python/NumPy chemical and magnetic short-range order (SRO) sampling.

This module stays completely decoupled from Qt/UI and registered card schemas:
- Automatic geometric neighbor-shell detection with PBC and non-orthogonal cells.
- Controllable chemical Warren-Cowley SRO generation via incremental simulated-
  annealing Metropolis swaps at fixed stoichiometry.
- Sign- and shell-controllable classical Heisenberg / Ising magnetic SRO sampling
  via graph-colored vectorized Metropolis MC (fast for > 500-atom supercells),
  plus local chemical environment moment initialization rules.
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from ase import Atoms
from ase.cell import Cell
from ase.neighborlist import neighbor_list

from NepTrainKit.core.cards.labels import clear_reference_labels, invalidate_changed_labels
from NepTrainKit.core.cards.operation import StructureOperation
from NepTrainKit.core.config_type import append_config_tag, stable_config_id
from NepTrainKit.core.geometry_cache import structure_cell_array, structure_pbc_flags
from NepTrainKit.core.magnetism import (
    existing_moment_vectors,
    normalize_vector,
    parse_magmom_map,
    set_initial_magmoms_safe,
)

__all__ = [
    "NeighborShell",
    "detect_neighbor_shells",
    "compute_warren_cowley_sro",
    "compute_magnetic_sro",
    "ChemicalSroParams",
    "ChemicalSroOperation",
    "LocalEnvironmentMomentRule",
    "evaluate_local_environment_moments",
    "MagneticSroParams",
    "MagneticSroOperation",
]


def _normalize_symbol(symbol: str) -> str:
    text = str(symbol or "").strip()
    if not text:
        raise ValueError("empty chemical symbol")
    return text[0].upper() + text[1:].lower()


def _structure_symbols(structure: Any) -> list[str]:
    getter = getattr(structure, "get_chemical_symbols", None)
    if callable(getter):
        return [str(sym) for sym in getter()]
    return [str(sym) for sym in getattr(structure, "elements", ())]


def _parse_pair_key(raw_key: Any) -> tuple[str, str]:
    if isinstance(raw_key, str):
        text = raw_key.strip()
        if "-" in text:
            parts = [part.strip() for part in text.split("-", 1)]
        elif "," in text:
            parts = [part.strip() for part in text.split(",", 1)]
        else:
            parts = text.split()
        if len(parts) != 2 or not parts[0] or not parts[1]:
            raise ValueError(f"bad pair key: {raw_key!r}")
        a, b = _normalize_symbol(parts[0]), _normalize_symbol(parts[1])
        return (a, b) if a <= b else (b, a)
    if isinstance(raw_key, (tuple, list)) and len(raw_key) == 2:
        a, b = _normalize_symbol(raw_key[0]), _normalize_symbol(raw_key[1])
        return (a, b) if a <= b else (b, a)
    raise ValueError(f"bad pair key: {raw_key!r}")


def _parse_shell_pair_mapping(
    raw_mapping: Mapping[Any, Any] | None,
    *,
    default_shell: int = 1,
) -> dict[int, dict[tuple[str, str], float]]:
    """Parse pair->value or shell->(pair->value) or (shell, A, B)->value maps."""
    parsed: dict[int, dict[tuple[str, str], float]] = {}
    if not raw_mapping:
        return parsed
    for key, val in raw_mapping.items():
        if isinstance(key, (int, np.integer)) and isinstance(val, Mapping):
            shell = int(key)
            if shell < 1:
                raise ValueError(f"shell index < 1: {shell}")
            bucket = parsed.setdefault(shell, {})
            for pair_key, pair_val in val.items():
                fval = float(pair_val)
                if not math.isfinite(fval):
                    raise ValueError(f"non-finite pair value for {pair_key!r}")
                bucket[_parse_pair_key(pair_key)] = fval
        elif (
            isinstance(key, (tuple, list))
            and len(key) == 3
            and isinstance(key[0], (int, np.integer))
        ):
            shell = int(key[0])
            if shell < 1:
                raise ValueError(f"shell index < 1: {shell}")
            fval = float(val)
            if not math.isfinite(fval):
                raise ValueError(f"non-finite pair value for {key!r}")
            pair = _parse_pair_key((key[1], key[2]))
            parsed.setdefault(shell, {})[pair] = fval
        else:
            fval = float(val)
            if not math.isfinite(fval):
                raise ValueError(f"non-finite pair value for {key!r}")
            pair = _parse_pair_key(key)
            parsed.setdefault(int(default_shell), {})[pair] = fval
    return parsed


# ---------------------------------------------------------------------------
# Geometric neighbor-shell detection
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NeighborShell:
    """Discrete geometric neighbor shell for a structure.

    ``neighbors[i]`` lists ``(j, multiplicity)`` for all distinct neighbors
    ``j != i`` in this shell. ``self_multiplicity[i]`` counts periodic
    self-images ``j == i`` at nonzero distance (relevant for very small cells).
    """

    shell: int
    r_min: float
    r_max: float
    neighbors: tuple[tuple[tuple[int, int], ...], ...]
    self_multiplicity: tuple[int, ...]
    coordination: tuple[int, ...]


def _build_shell_from_edges(
    shell_idx: int,
    atom_count: int,
    centers: np.ndarray,
    targets: np.ndarray,
    distances: np.ndarray,
) -> NeighborShell:
    adj: list[dict[int, int]] = [defaultdict(int) for _ in range(atom_count)]
    self_mult = [0] * atom_count
    for i, j in zip(centers.tolist(), targets.tolist()):
        if i == j:
            self_mult[i] += 1
        else:
            adj[i][j] += 1
    neighbors = tuple(tuple(sorted(mapping.items())) for mapping in adj)
    coordination = tuple(
        self_mult[i] + sum(mult for _j, mult in neighbors[i])
        for i in range(atom_count)
    )
    return NeighborShell(
        shell=int(shell_idx),
        r_min=float(np.min(distances)),
        r_max=float(np.max(distances)),
        neighbors=neighbors,
        self_multiplicity=tuple(self_mult),
        coordination=coordination,
    )


def _cluster_sorted_distances(
    d_sorted: np.ndarray,
    *,
    shell_gap_tol: float,
    max_shell_width: float,
    max_clusters: int,
) -> list[tuple[float, float]]:
    """Split ascending positive distances into discrete radial shells."""
    if d_sorted.size == 0:
        return []
    rel_steps = (d_sorted[1:] - d_sorted[:-1]) / np.maximum(d_sorted[:-1], 1.0e-8)
    gap_splits = np.flatnonzero(rel_steps > shell_gap_tol) + 1
    boundaries = [0, *gap_splits.tolist(), int(d_sorted.size)]

    clusters: list[tuple[float, float]] = []
    for seg_start, seg_end in zip(boundaries[:-1], boundaries[1:]):
        idx = seg_start
        while idx < seg_end:
            start_val = float(d_sorted[idx])
            limit = start_val * (1.0 + max_shell_width)
            next_idx = int(np.searchsorted(d_sorted, limit, side="right"))
            next_idx = max(idx + 1, min(next_idx, seg_end))
            clusters.append((start_val, float(d_sorted[next_idx - 1])))
            if len(clusters) >= max_clusters:
                return clusters
            idx = next_idx
    return clusters


def detect_neighbor_shells(
    structure: Any,
    *,
    max_shells: int = 2,
    shell_cutoffs: Sequence[float] | None = None,
    shell_gap_tol: float = 0.06,
    max_shell_width: float = 0.12,
) -> tuple[NeighborShell, ...]:
    """Identify discrete 1NN, 2NN, ... geometric neighbor shells.

    Supports periodic bulk cells, non-orthogonal cells, slabs (partial PBC),
    and isolated clusters. Works on both ASE ``Atoms`` and NepTrainKit
    ``Structure`` instances.
    """
    n_atoms = len(structure)
    if max_shells < 1:
        raise ValueError("max_shells < 1")
    if shell_gap_tol <= 0.0 or not math.isfinite(shell_gap_tol):
        raise ValueError("shell_gap_tol <= 0")
    if max_shell_width <= 0.0 or not math.isfinite(max_shell_width):
        raise ValueError("max_shell_width <= 0")
    if n_atoms == 0:
        return ()

    positions = np.asarray(structure.positions, dtype=np.float64)
    pbc = np.asarray(structure_pbc_flags(structure), dtype=bool)
    cell = np.asarray(structure_cell_array(structure), dtype=np.float64).reshape(3, 3)

    if not np.any(pbc) and n_atoms < 2:
        return ()

    if not np.all(pbc):
        geom_cell = cell.copy()
        geom_cell[~pbc] = 0.0
        geom_cell = Cell(geom_cell).complete().array
    else:
        geom_cell = cell

    geom_atoms = Atoms(
        numbers=np.ones(n_atoms, dtype=int),
        positions=positions,
        cell=geom_cell,
        pbc=pbc,
    )

    # Explicit radial shell cutoffs path.
    if shell_cutoffs is not None:
        cutoffs = [float(v) for v in shell_cutoffs]
        if not cutoffs or any(not math.isfinite(v) or v <= 0.0 for v in cutoffs):
            raise ValueError("shell_cutoffs: non-positive or non-finite cutoff")
        if any(b <= a for a, b in zip(cutoffs[:-1], cutoffs[1:])):
            raise ValueError("shell_cutoffs: not strictly increasing")
        centers, targets, distances = neighbor_list("ijd", geom_atoms, cutoffs[-1])
        nonzero = distances > 1.0e-8
        centers = centers[nonzero]
        targets = targets[nonzero]
        distances = distances[nonzero]
        shells: list[NeighborShell] = []
        lower = 0.0
        for s_idx, upper in enumerate(cutoffs[:max_shells], start=1):
            mask = (distances > lower) & (distances <= upper + 1.0e-12)
            if np.any(mask):
                shells.append(
                    _build_shell_from_edges(
                        s_idx,
                        n_atoms,
                        centers[mask],
                        targets[mask],
                        distances[mask],
                    )
                )
            else:
                shells.append(
                    NeighborShell(
                        shell=s_idx,
                        r_min=lower,
                        r_max=upper,
                        neighbors=tuple(() for _ in range(n_atoms)),
                        self_multiplicity=(0,) * n_atoms,
                        coordination=(0,) * n_atoms,
                    )
                )
            lower = upper
        return tuple(shells)

    # Automatic geometric shell discovery.
    max_nonperiodic_span = 0.0
    if not np.any(pbc):
        span = np.ptp(positions, axis=0)
        max_nonperiodic_span = float(np.linalg.norm(span)) + 1.0e-5
        if max_nonperiodic_span <= 1.0e-8:
            return ()
        cutoff = min(max(3.5, max_nonperiodic_span * 0.5), max_nonperiodic_span)
    elif np.all(pbc):
        vol = abs(float(np.linalg.det(geom_cell)))
        ell = max(vol / max(1, n_atoms), 1.0e-3) ** (1.0 / 3.0)
        scale = 2.3 if max_shells <= 2 else (1.5 + 0.55 * max_shells)
        cutoff = max(scale * ell, 3.2)
    else:
        vol = abs(float(np.linalg.det(geom_cell)))
        ell = max(vol / max(1, n_atoms), 1.0) ** (1.0 / 3.0)
        cutoff = max(2.4 * ell, 3.8)

    centers = np.empty(0, dtype=np.int64)
    targets = np.empty(0, dtype=np.int64)
    distances = np.empty(0, dtype=np.float64)
    clusters: list[tuple[float, float]] = []

    for _attempt in range(14):
        c_raw, t_raw, d_raw = neighbor_list("ijd", geom_atoms, cutoff)
        nonzero = d_raw > 1.0e-8
        centers = c_raw[nonzero]
        targets = t_raw[nonzero]
        distances = d_raw[nonzero]
        if distances.size > 0:
            d_sorted = np.sort(distances)
            clusters = _cluster_sorted_distances(
                d_sorted,
                shell_gap_tol=shell_gap_tol,
                max_shell_width=max_shell_width,
                max_clusters=max_shells + 1,
            )
            if len(clusters) > max_shells:
                break
            if len(clusters) == max_shells:
                last_max = clusters[-1][1]
                if cutoff >= last_max * (1.0 + shell_gap_tol) + 1.0e-5:
                    break
        if not np.any(pbc) and cutoff >= max_nonperiodic_span:
            break
        cutoff *= 1.6
        if not np.any(pbc):
            cutoff = min(cutoff, max_nonperiodic_span)

    if not clusters:
        return ()

    shells = []
    for s_idx, (r_min, r_max) in enumerate(clusters[:max_shells], start=1):
        eps = max(1.0e-9, r_max * 1.0e-9)
        mask = (distances >= r_min - eps) & (distances <= r_max + eps)
        shells.append(
            _build_shell_from_edges(
                s_idx,
                n_atoms,
                centers[mask],
                targets[mask],
                distances[mask],
            )
        )
    return tuple(shells)


# ---------------------------------------------------------------------------
# Chemical SRO analysis and generation
# ---------------------------------------------------------------------------


def _pair_counts_from_species(
    species_ids: np.ndarray,
    n_species: int,
    shells: Sequence[NeighborShell],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact directed pair counts and per-species coordination sums."""
    n_shells = len(shells)
    pair_counts = np.zeros((n_shells, n_species, n_species), dtype=np.int64)
    coord_sums = np.zeros((n_shells, n_species), dtype=np.int64)
    sp_list = species_ids.tolist()
    for s_idx, shell in enumerate(shells):
        pc = pair_counts[s_idx]
        cs = coord_sums[s_idx]
        for i, si in enumerate(sp_list):
            cs[si] += shell.coordination[i]
            sm = shell.self_multiplicity[i]
            if sm:
                pc[si, si] += sm
            for j, mult in shell.neighbors[i]:
                pc[si, sp_list[j]] += mult
    return pair_counts, coord_sums


def _warren_cowley_alpha_value(
    pair_count_ab: int,
    coord_sum_a: int,
    coord_sum_b: int,
    frac_a: float,
    frac_b: float,
    *,
    same_species: bool,
) -> float:
    if same_species:
        if coord_sum_a <= 0 or frac_a <= 0.0:
            return 0.0
        return 1.0 - float(pair_count_ab) / (float(coord_sum_a) * frac_a)
    terms: list[float] = []
    if coord_sum_a > 0 and frac_b > 0.0:
        terms.append(1.0 - float(pair_count_ab) / (float(coord_sum_a) * frac_b))
    if coord_sum_b > 0 and frac_a > 0.0:
        terms.append(1.0 - float(pair_count_ab) / (float(coord_sum_b) * frac_a))
    if not terms:
        return 0.0
    return float(sum(terms) / len(terms))


def compute_warren_cowley_sro(
    structure: Any,
    *,
    max_shells: int = 2,
    shells: Sequence[NeighborShell] | None = None,
    shell_cutoffs: Sequence[float] | None = None,
    shell_gap_tol: float = 0.06,
    max_shell_width: float = 0.12,
) -> dict[int, dict[tuple[str, str], float]]:
    """Compute Warren-Cowley SRO parameters ``alpha_AB^(s)`` per shell."""
    symbols = _structure_symbols(structure)
    n_atoms = len(symbols)
    if n_atoms == 0:
        return {}
    unique_species = sorted(set(symbols))
    sp_to_id = {sym: idx for idx, sym in enumerate(unique_species)}
    species_ids = np.asarray([sp_to_id[sym] for sym in symbols], dtype=np.int64)
    counts = np.bincount(species_ids, minlength=len(unique_species))
    fractions = counts.astype(np.float64) / float(n_atoms)

    detected = (
        tuple(shells)
        if shells is not None
        else detect_neighbor_shells(
            structure,
            max_shells=max_shells,
            shell_cutoffs=shell_cutoffs,
            shell_gap_tol=shell_gap_tol,
            max_shell_width=max_shell_width,
        )
    )
    if not detected:
        return {}

    pair_counts, coord_sums = _pair_counts_from_species(
        species_ids,
        len(unique_species),
        detected,
    )
    result: dict[int, dict[tuple[str, str], float]] = {}
    for s_idx, shell in enumerate(detected):
        shell_map: dict[tuple[str, str], float] = {}
        for a_idx, sym_a in enumerate(unique_species):
            for b_idx in range(a_idx, len(unique_species)):
                sym_b = unique_species[b_idx]
                shell_map[(sym_a, sym_b)] = _warren_cowley_alpha_value(
                    int(pair_counts[s_idx, a_idx, b_idx]),
                    int(coord_sums[s_idx, a_idx]),
                    int(coord_sums[s_idx, b_idx]),
                    float(fractions[a_idx]),
                    float(fractions[b_idx]),
                    same_species=(a_idx == b_idx),
                )
        result[shell.shell] = shell_map
    return result


@dataclass(frozen=True)
class ChemicalSroParams:
    """Parameters for fixed-stoichiometry Warren-Cowley SRO generation."""

    target_alpha: Mapping[Any, Any] = field(default_factory=dict)
    target_alpha_shell2: Mapping[Any, float] | None = None
    target_alpha_schedule: Sequence[Mapping[Any, Any]] | None = None
    shell_weights: Mapping[int, float] | None = None
    mc_steps: int = 8000
    tolerance: float = 1.0e-3
    initial_temp: float = 0.05
    final_temp: float = 1.0e-5
    samples: int = 1
    spin_policy: str = "clear"
    randomize_initial: bool = True
    mutable_elements: Sequence[str] | None = None
    shell_cutoffs: tuple[float, ...] | None = None
    shell_gap_tol: float = 0.06
    max_shell_width: float = 0.12
    seed: int | None = None


class ChemicalSroOperation(StructureOperation):
    """Generate alloy structures matching target 1NN/2NN Warren-Cowley SRO."""

    @staticmethod
    def _resolve_target_schedule(
        params: ChemicalSroParams,
    ) -> list[dict[int, dict[tuple[str, str], float]]]:
        shell2_default = _parse_shell_pair_mapping(
            params.target_alpha_shell2,
            default_shell=2,
        )
        schedule: list[dict[int, dict[tuple[str, str], float]]] = []
        if params.target_alpha_schedule is not None:
            if len(params.target_alpha_schedule) == 0:
                raise ValueError("ChemicalSroParams: empty target_alpha_schedule")
            for entry in params.target_alpha_schedule:
                parsed = _parse_shell_pair_mapping(entry, default_shell=1)
                if 2 not in parsed and 2 in shell2_default:
                    parsed[2] = dict(shell2_default[2])
                if not parsed:
                    raise ValueError("ChemicalSroParams: empty schedule entry")
                schedule.append(parsed)
        else:
            parsed = _parse_shell_pair_mapping(params.target_alpha, default_shell=1)
            for shell_id, pairs in shell2_default.items():
                parsed.setdefault(shell_id, {}).update(pairs)
            if not parsed:
                raise ValueError("ChemicalSroParams: empty target_alpha")
            schedule.append(parsed)
        return schedule

    @staticmethod
    def _evaluate_objective(
        pair_counts: np.ndarray,
        coord_sums: np.ndarray,
        fractions: np.ndarray,
        terms: Sequence[tuple[int, int, int, float, float]],
    ) -> tuple[float, float]:
        energy = 0.0
        max_abs_err = 0.0
        for s_idx, a_id, b_id, target, weight in terms:
            alpha = _warren_cowley_alpha_value(
                int(pair_counts[s_idx, a_id, b_id]),
                int(coord_sums[s_idx, a_id]),
                int(coord_sums[s_idx, b_id]),
                float(fractions[a_id]),
                float(fractions[b_id]),
                same_species=(a_id == b_id),
            )
            err = alpha - target
            energy += weight * err * err
            abs_err = abs(err)
            if abs_err > max_abs_err:
                max_abs_err = abs_err
        return energy, max_abs_err

    @invalidate_changed_labels
    def run_structure(self, structure: Any, params: ChemicalSroParams) -> list[Atoms]:
        if params.spin_policy not in {"clear", "swap"}:
            raise ValueError("ChemicalSroParams: spin_policy not in ('clear', 'swap')")
        samples = int(params.samples)
        if samples < 1:
            raise ValueError("ChemicalSroParams: samples < 1")
        mc_steps = int(params.mc_steps)
        if mc_steps < 0:
            raise ValueError("ChemicalSroParams: mc_steps < 0")
        tolerance = float(params.tolerance)
        if not math.isfinite(tolerance) or tolerance < 0.0:
            raise ValueError("ChemicalSroParams: bad tolerance")
        initial_temp = float(params.initial_temp)
        final_temp = float(params.final_temp)
        if (
            not math.isfinite(initial_temp)
            or not math.isfinite(final_temp)
            or initial_temp < 0.0
            or final_temp < 0.0
        ):
            raise ValueError("ChemicalSroParams: negative or non-finite temperature")
        if params.seed is not None and int(params.seed) < 0:
            raise ValueError("ChemicalSroParams: seed < 0")

        schedule = self._resolve_target_schedule(params)
        symbols = _structure_symbols(structure)
        n_atoms = len(symbols)
        if n_atoms < 2:
            raise ValueError("ChemicalSroParams: fewer than 2 atoms")

        unique_species = sorted(set(symbols))
        sp_to_id = {sym: idx for idx, sym in enumerate(unique_species)}
        n_species = len(unique_species)

        if params.mutable_elements is not None:
            mutable_set = {_normalize_symbol(el) for el in params.mutable_elements}
            mutable_indices = [
                idx for idx, sym in enumerate(symbols) if sym in mutable_set
            ]
        else:
            mutable_indices = list(range(n_atoms))

        mutable_species_present = sorted({sp_to_id[symbols[i]] for i in mutable_indices})
        if len(mutable_species_present) < 2:
            raise ValueError("ChemicalSroParams: fewer than 2 mutable species")

        max_shell_needed = max(max(target.keys()) for target in schedule)
        for target in schedule:
            for pairs in target.values():
                for sym_a, sym_b in pairs:
                    if sym_a not in sp_to_id:
                        raise ValueError(
                            f"ChemicalSroParams: unknown target species {sym_a!r}"
                        )
                    if sym_b not in sp_to_id:
                        raise ValueError(
                            f"ChemicalSroParams: unknown target species {sym_b!r}"
                        )

        shells = detect_neighbor_shells(
            structure,
            max_shells=max_shell_needed,
            shell_cutoffs=params.shell_cutoffs,
            shell_gap_tol=float(params.shell_gap_tol),
            max_shell_width=float(params.max_shell_width),
        )
        shell_by_id = {shell.shell: idx for idx, shell in enumerate(shells)}
        for target in schedule:
            for shell_id in target:
                if shell_id not in shell_by_id:
                    raise ValueError(
                        f"ChemicalSroParams: shell {shell_id} absent in geometry"
                    )

        base_species = np.asarray([sp_to_id[sym] for sym in symbols], dtype=np.int64)
        counts = np.bincount(base_species, minlength=n_species)
        fractions = counts.astype(np.float64) / float(n_atoms)

        # Precompute static weighted unlike-species pair selection distribution.
        mutable_counts = Counter(int(base_species[i]) for i in mutable_indices)
        species_pairs: list[tuple[int, int]] = []
        pair_weights: list[int] = []
        for idx_a, sp_a in enumerate(mutable_species_present):
            for sp_b in mutable_species_present[idx_a + 1 :]:
                species_pairs.append((sp_a, sp_b))
                pair_weights.append(mutable_counts[sp_a] * mutable_counts[sp_b])
        pair_cdf = np.cumsum(pair_weights, dtype=np.float64)
        pair_cdf /= pair_cdf[-1]

        weights_map: dict[int, float] = {}
        if params.shell_weights is not None:
            for k, v in params.shell_weights.items():
                fv = float(v)
                if not math.isfinite(fv) or fv <= 0.0:
                    raise ValueError("ChemicalSroParams: non-positive shell weight")
                weights_map[int(k)] = fv

        cfg_id = stable_config_id(structure)
        base_seed = None if params.seed is None else int(params.seed)
        outputs: list[Atoms] = []
        run_counter = 0

        for target_idx, target_map in enumerate(schedule):
            active_shell_ids = sorted(target_map.keys())
            active_shells = tuple(shells[shell_by_id[s_id]] for s_id in active_shell_ids)
            local_shell_pos = {s_id: pos for pos, s_id in enumerate(active_shell_ids)}
            terms: list[tuple[int, int, int, float, float]] = []
            for shell_id in active_shell_ids:
                s_pos = local_shell_pos[shell_id]
                w = weights_map.get(shell_id, 1.0)
                for (sym_a, sym_b), alpha_target in sorted(target_map[shell_id].items()):
                    terms.append(
                        (s_pos, sp_to_id[sym_a], sp_to_id[sym_b], float(alpha_target), w)
                    )

            for sample_idx in range(samples):
                if base_seed is None:
                    rng = np.random.default_rng()
                    derived_seed = None
                    seed_tag = ""
                else:
                    derived_seed = int(base_seed + cfg_id * 1000003 + run_counter)
                    rng = np.random.default_rng(derived_seed)
                    seed_tag = f",s={derived_seed}"
                run_counter += 1

                species = base_species.copy()
                atom_origin = np.arange(n_atoms, dtype=np.int64)
                if params.randomize_initial:
                    mut_arr = np.asarray(mutable_indices, dtype=np.int64)
                    perm = rng.permutation(mut_arr.size)
                    species[mut_arr] = species[mut_arr[perm]]
                    atom_origin[mut_arr] = atom_origin[mut_arr[perm]]

                # Maintain O(1) site lists per mutable species.
                species_sites: list[list[int]] = [[] for _ in range(n_species)]
                site_pos = np.full(n_atoms, -1, dtype=np.int64)
                for site in mutable_indices:
                    sp = int(species[site])
                    site_pos[site] = len(species_sites[sp])
                    species_sites[sp].append(site)

                pair_counts, coord_sums = _pair_counts_from_species(
                    species,
                    n_species,
                    active_shells,
                )
                current_energy, current_max_err = self._evaluate_objective(
                    pair_counts,
                    coord_sums,
                    fractions,
                    terms,
                )
                best_energy = current_energy
                best_species = species.copy()
                best_origin = atom_origin.copy()

                anneal_steps = int(0.8 * mc_steps)
                sp_list = species.tolist()
                n_active = len(active_shells)
                active_neighbors = [sh.neighbors for sh in active_shells]
                active_self_mult = [sh.self_multiplicity for sh in active_shells]
                active_coord = [sh.coordination for sh in active_shells]

                # Pre-allocate scratch buffers to avoid inner-loop allocations.
                delta_buf = np.zeros((n_active, n_species), dtype=np.int64)
                use_exp_cool = initial_temp > 0.0 and final_temp > 0.0 and anneal_steps > 1
                if use_exp_cool:
                    log_ratio = math.log(final_temp / initial_temp)
                else:
                    log_ratio = 0.0

                steps_run = 0
                if current_max_err > tolerance and mc_steps > 0:
                    for step in range(mc_steps):
                        steps_run = step + 1
                        if len(species_pairs) == 1:
                            sp_a, sp_b = species_pairs[0]
                        else:
                            pick = float(rng.random())
                            p_idx = int(np.searchsorted(pair_cdf, pick, side="right"))
                            if p_idx >= len(species_pairs):
                                p_idx = len(species_pairs) - 1
                            sp_a, sp_b = species_pairs[p_idx]

                        list_a = species_sites[sp_a]
                        list_b = species_sites[sp_b]
                        pos_a = int(rng.integers(len(list_a)))
                        pos_b = int(rng.integers(len(list_b)))
                        u = list_a[pos_a]
                        v = list_b[pos_b]

                        # Apply incremental delta to pair_counts & coord_sums.
                        delta_buf.fill(0)
                        for s_pos in range(n_active):
                            nbrs = active_neighbors[s_pos]
                            row = delta_buf[s_pos]
                            for w_idx, mult in nbrs[u]:
                                if w_idx != v:
                                    row[sp_list[w_idx]] -= mult
                            for w_idx, mult in nbrs[v]:
                                if w_idx != u:
                                    row[sp_list[w_idx]] += mult

                            pc = pair_counts[s_pos]
                            for c_id in range(n_species):
                                diff = int(row[c_id])
                                if diff:
                                    pc[sp_a, c_id] += diff
                                    pc[c_id, sp_a] += diff
                                    pc[sp_b, c_id] -= diff
                                    pc[c_id, sp_b] -= diff

                            sm_diff = active_self_mult[s_pos][v] - active_self_mult[s_pos][u]
                            if sm_diff:
                                pc[sp_a, sp_a] += sm_diff
                                pc[sp_b, sp_b] -= sm_diff

                            z_diff = active_coord[s_pos][v] - active_coord[s_pos][u]
                            if z_diff:
                                coord_sums[s_pos, sp_a] += z_diff
                                coord_sums[s_pos, sp_b] -= z_diff

                        new_energy, new_max_err = self._evaluate_objective(
                            pair_counts,
                            coord_sums,
                            fractions,
                            terms,
                        )
                        delta_e = new_energy - current_energy

                        if delta_e <= 0.0:
                            accept = True
                        elif step < anneal_steps and initial_temp > 0.0:
                            if use_exp_cool:
                                temp = initial_temp * math.exp(
                                    log_ratio * (step / float(anneal_steps - 1))
                                )
                            else:
                                temp = initial_temp * (1.0 - step / float(max(1, anneal_steps)))
                            if temp <= 0.0:
                                accept = False
                            else:
                                arg = -delta_e / temp
                                accept = arg > -700.0 and float(rng.random()) < math.exp(arg)
                        else:
                            accept = False

                        if accept:
                            sp_list[u] = sp_b
                            sp_list[v] = sp_a
                            species[u] = sp_b
                            species[v] = sp_a
                            atom_origin[u], atom_origin[v] = atom_origin[v], atom_origin[u]
                            list_a[pos_a] = v
                            list_b[pos_b] = u
                            site_pos[v] = pos_a
                            site_pos[u] = pos_b
                            current_energy = new_energy
                            current_max_err = new_max_err
                            if current_energy < best_energy:
                                best_energy = current_energy
                                best_species = species.copy()
                                best_origin = atom_origin.copy()
                                if current_max_err <= tolerance:
                                    break
                        else:
                            # Revert incremental changes cleanly.
                            for s_pos in range(n_active):
                                row = delta_buf[s_pos]
                                pc = pair_counts[s_pos]
                                for c_id in range(n_species):
                                    diff = int(row[c_id])
                                    if diff:
                                        pc[sp_a, c_id] -= diff
                                        pc[c_id, sp_a] -= diff
                                        pc[sp_b, c_id] += diff
                                        pc[c_id, sp_b] += diff
                                sm_diff = (
                                    active_self_mult[s_pos][v] - active_self_mult[s_pos][u]
                                )
                                if sm_diff:
                                    pc[sp_a, sp_a] -= sm_diff
                                    pc[sp_b, sp_b] += sm_diff
                                z_diff = active_coord[s_pos][v] - active_coord[s_pos][u]
                                if z_diff:
                                    coord_sums[s_pos, sp_a] -= z_diff
                                    coord_sums[s_pos, sp_b] += z_diff

                atoms = structure.copy()
                new_symbols = [unique_species[int(idx)] for idx in best_species.tolist()]
                changed = new_symbols != symbols
                atoms.set_chemical_symbols(new_symbols)

                if params.spin_policy == "clear":
                    if changed:
                        clear_reference_labels(atoms)
                        for key in ("spin", "initial_magmoms", "initial_charges"):
                            atoms.arrays.pop(key, None)
                else:
                    # "swap": co-migrate per-atom spin/charge/mass arrays with atoms.
                    if changed:
                        clear_reference_labels(atoms)
                    for key in ("spin", "initial_magmoms", "initial_charges", "masses"):
                        values = structure.arrays.get(key)
                        if values is None:
                            continue
                        atoms.arrays[key] = np.asarray(values)[best_origin].copy()

                achieved_all = compute_warren_cowley_sro(
                    atoms,
                    max_shells=max_shell_needed,
                    shells=shells,
                )
                achieved_meta = {
                    str(shell_id): {
                        f"{sym_a}-{sym_b}": round(float(achieved_all[shell_id][(sym_a, sym_b)]), 6)
                        for sym_a, sym_b in sorted(pairs)
                    }
                    for shell_id, pairs in sorted(target_map.items())
                }
                target_meta = {
                    str(shell_id): {
                        f"{sym_a}-{sym_b}": float(val)
                        for (sym_a, sym_b), val in sorted(pairs.items())
                    }
                    for shell_id, pairs in sorted(target_map.items())
                }
                atoms.info["chemical_sro"] = json.dumps(
                    {
                        "target_alpha": target_meta,
                        "achieved_alpha": achieved_meta,
                        "objective": float(best_energy),
                        "steps": int(steps_run),
                        "spin_policy": params.spin_policy,
                        "schedule_index": int(target_idx),
                        "sample_index": int(sample_idx),
                        "seed": derived_seed,
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                )
                first_shell = active_shell_ids[0]
                first_pair = sorted(target_map[first_shell])[0]
                first_alpha = achieved_all[first_shell][first_pair]
                append_config_tag(
                    atoms,
                    f"ChemSRO({first_pair[0]}-{first_pair[1]}={first_alpha:.3g}{seed_tag})",
                )
                outputs.append(atoms)

        return outputs


# ---------------------------------------------------------------------------
# Local chemical environment moment modulation & magnetic SRO generation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LocalEnvironmentMomentRule:
    """Modulate an element's local magnetic moment by its neighbor chemistry.

    Computes ``m = base_moment + sum(coeff * neighbor_count_or_frac[elem])``,
    then clamps to ``[min_moment, max_moment]``. With the default
    ``min_moment=0.0``, this implements ``max(0, m0 + slope * n_neighbor)``.
    Set ``min_moment < 0`` (or ``None``) to allow sign inversion along the axis.
    """

    element: str
    base_moment: float
    neighbor_coefficients: Mapping[str, float] = field(default_factory=dict)
    shell: int = 1
    min_moment: float | None = 0.0
    max_moment: float | None = None
    use_fraction: bool = False

    def __post_init__(self) -> None:
        _normalize_symbol(self.element)
        if not math.isfinite(float(self.base_moment)):
            raise ValueError("LocalEnvironmentMomentRule: non-finite base_moment")
        if int(self.shell) < 1:
            raise ValueError("LocalEnvironmentMomentRule: shell < 1")
        for elem, coeff in self.neighbor_coefficients.items():
            _normalize_symbol(elem)
            if not math.isfinite(float(coeff)):
                raise ValueError("LocalEnvironmentMomentRule: non-finite coefficient")
        if self.min_moment is not None and not math.isfinite(float(self.min_moment)):
            raise ValueError("LocalEnvironmentMomentRule: non-finite min_moment")
        if self.max_moment is not None and not math.isfinite(float(self.max_moment)):
            raise ValueError("LocalEnvironmentMomentRule: non-finite max_moment")
        if (
            self.min_moment is not None
            and self.max_moment is not None
            and float(self.min_moment) > float(self.max_moment)
        ):
            raise ValueError("LocalEnvironmentMomentRule: min_moment > max_moment")


def evaluate_local_environment_moments(
    structure: Any,
    rules: Sequence[LocalEnvironmentMomentRule],
    *,
    base_moments: np.ndarray | None = None,
    shells: Sequence[NeighborShell] | None = None,
    shell_cutoffs: Sequence[float] | None = None,
    shell_gap_tol: float = 0.06,
    max_shell_width: float = 0.12,
) -> np.ndarray:
    """Compute signed scalar per-atom magnetic moments from local environment rules."""
    symbols = _structure_symbols(structure)
    n_atoms = len(symbols)
    if base_moments is None:
        values = np.zeros(n_atoms, dtype=np.float64)
    else:
        values = np.asarray(base_moments, dtype=np.float64).reshape(n_atoms).copy()
    if not rules or n_atoms == 0:
        return values

    max_shell = max(int(rule.shell) for rule in rules)
    detected = (
        tuple(shells)
        if shells is not None and len(shells) >= max_shell
        else detect_neighbor_shells(
            structure,
            max_shells=max_shell,
            shell_cutoffs=shell_cutoffs,
            shell_gap_tol=shell_gap_tol,
            max_shell_width=max_shell_width,
        )
    )
    shell_by_id = {sh.shell: sh for sh in detected}

    for rule in rules:
        target_elem = _normalize_symbol(rule.element)
        shell_obj = shell_by_id.get(int(rule.shell))
        if shell_obj is None:
            raise ValueError(
                f"LocalEnvironmentMomentRule: shell {rule.shell} absent in geometry"
            )
        norm_coeffs = {
            _normalize_symbol(elem): float(coeff)
            for elem, coeff in rule.neighbor_coefficients.items()
        }
        for i, sym in enumerate(symbols):
            if sym != target_elem:
                continue
            val = float(rule.base_moment)
            total_z = shell_obj.coordination[i]
            if norm_coeffs and total_z > 0:
                nbr_counts: dict[str, int] = defaultdict(int)
                if shell_obj.self_multiplicity[i]:
                    nbr_counts[sym] += shell_obj.self_multiplicity[i]
                for j, mult in shell_obj.neighbors[i]:
                    nbr_counts[symbols[j]] += mult
                denom = float(total_z) if rule.use_fraction else 1.0
                for nbr_elem, coeff in norm_coeffs.items():
                    val += coeff * (float(nbr_counts.get(nbr_elem, 0)) / denom)
            if rule.min_moment is not None:
                val = max(val, float(rule.min_moment))
            if rule.max_moment is not None:
                val = min(val, float(rule.max_moment))
            values[i] = val
    return values


def compute_magnetic_sro(
    structure: Any,
    *,
    max_shells: int = 2,
    shells: Sequence[NeighborShell] | None = None,
    shell_cutoffs: Sequence[float] | None = None,
    shell_gap_tol: float = 0.06,
    max_shell_width: float = 0.12,
    min_moment: float = 1.0e-8,
) -> dict[int, dict[tuple[str, str], float]]:
    """Compute per-shell element-pair spin correlations ``<s_i . s_j>_AB^(s)``."""
    symbols = _structure_symbols(structure)
    n_atoms = len(symbols)
    if n_atoms == 0:
        return {}
    vectors = existing_moment_vectors(structure, lift_scalar=True)
    if vectors is None:
        return {}
    norms = np.linalg.norm(vectors, axis=1)
    active = norms > float(min_moment)
    unit = np.zeros_like(vectors, dtype=np.float64)
    unit[active] = vectors[active] / norms[active, None]

    detected = (
        tuple(shells)
        if shells is not None
        else detect_neighbor_shells(
            structure,
            max_shells=max_shells,
            shell_cutoffs=shell_cutoffs,
            shell_gap_tol=shell_gap_tol,
            max_shell_width=max_shell_width,
        )
    )
    result: dict[int, dict[tuple[str, str], float]] = {}
    for shell in detected:
        sum_dot: dict[tuple[str, str], float] = defaultdict(float)
        cnt_pair: dict[tuple[str, str], int] = defaultdict(int)
        for i in range(n_atoms):
            if not active[i]:
                continue
            si = symbols[i]
            ui = unit[i]
            for j, mult in shell.neighbors[i]:
                if not active[j]:
                    continue
                sj = symbols[j]
                pair = (si, sj) if si <= sj else (sj, si)
                sum_dot[pair] += float(mult) * float(np.dot(ui, unit[j]))
                cnt_pair[pair] += int(mult)
        result[shell.shell] = {
            pair: sum_dot[pair] / float(cnt_pair[pair])
            for pair in sorted(cnt_pair)
            if cnt_pair[pair] > 0
        }
    return result


def _greedy_graph_coloring(
    active_atoms: np.ndarray,
    weighted_adj: Sequence[list[tuple[int, float]]],
) -> list[np.ndarray]:
    """Partition active vertices into independent sets for vectorized MC sweeps."""
    n_active = int(active_atoms.size)
    if n_active == 0:
        return []
    colors: dict[int, int] = {}
    # Order by descending degree for compact color count (e.g., 2 for BCC 1NN, 4 for FCC 1NN).
    order = sorted(
        active_atoms.tolist(),
        key=lambda idx: len(weighted_adj[idx]),
        reverse=True,
    )
    color_buckets: list[list[int]] = []
    for node in order:
        used = {colors[nbr] for nbr, _w in weighted_adj[node] if nbr in colors}
        color = 0
        while color in used:
            color += 1
        colors[node] = color
        if color == len(color_buckets):
            color_buckets.append([])
        color_buckets[color].append(node)
    return [np.asarray(sorted(bucket), dtype=np.int64) for bucket in color_buckets]


@dataclass(frozen=True)
class MagneticSroParams:
    """Parameters for shell- and sign-controllable magnetic SRO Metropolis MC."""

    exchange_couplings: Mapping[Any, Any] = field(default_factory=dict)
    beta: float = 1.0
    spin_model: str = "heisenberg"
    sweeps: int = 200
    samples: int = 1
    moment_map: Mapping[str, float] | str | None = None
    default_moment: float = 0.0
    local_moment_rules: Sequence[LocalEnvironmentMomentRule] = ()
    use_existing_moments: bool = True
    collinear_axis: tuple[float, float, float] = (0.0, 0.0, 1.0)
    shell_cutoffs: tuple[float, ...] | None = None
    shell_gap_tol: float = 0.06
    max_shell_width: float = 0.12
    proposal_scale: float = 0.6
    seed: int | None = None


class MagneticSroOperation(StructureOperation):
    """Sample short-range magnetic order via classical Heisenberg/Ising MC.

    Unlike dense Cholesky Gaussian fields (which only produce positive spatial
    correlations and scale as O(N^3)), this sparse neighbor-shell Metropolis MC
    supports arbitrary ferromagnetic (J > 0) and antiferromagnetic (J < 0)
    element-pair couplings across multiple shells and scales linearly to large
    (> 500-atom) supercells.
    """

    @staticmethod
    def _normalize_spin_model(value: str) -> str:
        norm = str(value or "heisenberg").strip().lower()
        if norm in {"heisenberg", "noncollinear", "non_collinear", "3d"}:
            return "heisenberg"
        if norm in {"ising", "collinear", "1d"}:
            return "ising"
        raise ValueError("MagneticSroParams: spin_model not in ('heisenberg', 'ising')")

    @staticmethod
    def _resolve_moment_map(
        moment_map: Mapping[str, float] | str | None,
    ) -> dict[str, float]:
        if moment_map is None:
            return {}
        if isinstance(moment_map, str):
            return parse_magmom_map(moment_map)
        out: dict[str, float] = {}
        for elem, val in moment_map.items():
            fval = float(val)
            if not math.isfinite(fval):
                raise ValueError(f"MagneticSroParams: non-finite moment for {elem!r}")
            out[_normalize_symbol(elem)] = fval
        return out

    @staticmethod
    def _initialize_magnitudes_and_signs(
        structure: Any,
        params: MagneticSroParams,
        axis_hat: np.ndarray,
        shells: Sequence[NeighborShell],
    ) -> tuple[np.ndarray, np.ndarray]:
        symbols = _structure_symbols(structure)
        n_atoms = len(symbols)
        signed = np.full(n_atoms, float(params.default_moment), dtype=np.float64)

        parsed_map = MagneticSroOperation._resolve_moment_map(params.moment_map)
        if parsed_map:
            for idx, sym in enumerate(symbols):
                if sym in parsed_map:
                    signed[idx] = float(parsed_map[sym])
        elif params.use_existing_moments:
            existing = existing_moment_vectors(
                structure,
                axis=axis_hat,
                lift_scalar=True,
            )
            if existing is not None:
                norms = np.linalg.norm(existing, axis=1)
                proj = existing @ axis_hat
                signs = np.where(proj < 0.0, -1.0, 1.0)
                signed = norms * signs

        if params.local_moment_rules:
            signed = evaluate_local_environment_moments(
                structure,
                params.local_moment_rules,
                base_moments=signed,
                shells=shells,
                shell_cutoffs=params.shell_cutoffs,
                shell_gap_tol=float(params.shell_gap_tol),
                max_shell_width=float(params.max_shell_width),
            )

        magnitudes = np.abs(signed)
        init_signs = np.where(signed < 0.0, -1.0, np.where(signed > 0.0, 1.0, 0.0))
        return magnitudes, init_signs

    @staticmethod
    def _build_color_tables(
        color_classes: Sequence[np.ndarray],
        weighted_adj: Sequence[list[tuple[int, float]]],
    ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        tables: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for atoms_c in color_classes:
            max_deg = max((len(weighted_adj[int(i)]) for i in atoms_c), default=0)
            nbr_idx = np.zeros((atoms_c.size, max_deg), dtype=np.int64)
            nbr_w = np.zeros((atoms_c.size, max_deg), dtype=np.float64)
            for row, atom in enumerate(atoms_c.tolist()):
                for col, (nbr, weight) in enumerate(weighted_adj[atom]):
                    nbr_idx[row, col] = nbr
                    nbr_w[row, col] = weight
            tables.append((atoms_c, nbr_idx, nbr_w))
        return tables

    @staticmethod
    def _random_unit_vectors(rng: np.random.Generator, count: int) -> np.ndarray:
        z = rng.uniform(-1.0, 1.0, size=count)
        phi = rng.uniform(0.0, 2.0 * math.pi, size=count)
        r = np.sqrt(np.clip(1.0 - z * z, 0.0, 1.0))
        return np.column_stack((r * np.cos(phi), r * np.sin(phi), z))

    @invalidate_changed_labels
    def run_structure(self, structure: Any, params: MagneticSroParams) -> list[Atoms]:
        model = self._normalize_spin_model(params.spin_model)
        beta = float(params.beta)
        if not math.isfinite(beta) or beta < 0.0:
            raise ValueError("MagneticSroParams: beta < 0")
        sweeps = int(params.sweeps)
        if sweeps < 0:
            raise ValueError("MagneticSroParams: sweeps < 0")
        samples = int(params.samples)
        if samples < 1:
            raise ValueError("MagneticSroParams: samples < 1")
        proposal_scale = float(params.proposal_scale)
        if not math.isfinite(proposal_scale) or proposal_scale <= 0.0:
            raise ValueError("MagneticSroParams: proposal_scale <= 0")
        if params.seed is not None and int(params.seed) < 0:
            raise ValueError("MagneticSroParams: seed < 0")

        axis_arr = np.asarray(params.collinear_axis, dtype=np.float64).reshape(3)
        if not np.all(np.isfinite(axis_arr)) or float(np.linalg.norm(axis_arr)) <= 1.0e-12:
            raise ValueError("MagneticSroParams: zero collinear_axis")
        axis_hat = normalize_vector(axis_arr)

        couplings = _parse_shell_pair_mapping(
            params.exchange_couplings,
            default_shell=1,
        )
        max_shell = max(
            [1]
            + list(couplings.keys())
            + [int(rule.shell) for rule in params.local_moment_rules]
        )

        symbols = _structure_symbols(structure)
        n_atoms = len(symbols)
        if n_atoms == 0:
            raise ValueError("MagneticSroParams: empty structure")

        shells = detect_neighbor_shells(
            structure,
            max_shells=max_shell,
            shell_cutoffs=params.shell_cutoffs,
            shell_gap_tol=float(params.shell_gap_tol),
            max_shell_width=float(params.max_shell_width),
        )
        shell_by_id = {sh.shell: sh for sh in shells}
        for shell_id in couplings:
            if shell_id not in shell_by_id:
                raise ValueError(
                    f"MagneticSroParams: shell {shell_id} absent in geometry"
                )

        magnitudes, init_signs = self._initialize_magnitudes_and_signs(
            structure,
            params,
            axis_hat,
            shells,
        )
        active_mask = magnitudes > 1.0e-10
        active_atoms = np.flatnonzero(active_mask)
        if active_atoms.size == 0:
            raise ValueError("MagneticSroParams: no nonzero magnetic moments")

        # Collapse multi-shell exchange couplings into one static sparse weighted graph.
        weighted_adj_dict: list[dict[int, float]] = [
            defaultdict(float) for _ in range(n_atoms)
        ]
        for shell_id, pair_j in couplings.items():
            shell_obj = shell_by_id[shell_id]
            for i in active_atoms.tolist():
                si = symbols[i]
                for j, mult in shell_obj.neighbors[i]:
                    if not active_mask[j]:
                        continue
                    sj = symbols[j]
                    pair = (si, sj) if si <= sj else (sj, si)
                    j_val = pair_j.get(pair)
                    if j_val:
                        weighted_adj_dict[i][j] += float(j_val) * float(mult)

        weighted_adj: list[list[tuple[int, float]]] = [
            [(nbr, w) for nbr, w in sorted(mapping.items()) if abs(w) > 1.0e-15]
            for mapping in weighted_adj_dict
        ]
        color_classes = _greedy_graph_coloring(active_atoms, weighted_adj)
        color_tables = self._build_color_tables(color_classes, weighted_adj)

        cfg_id = stable_config_id(structure)
        base_seed = None if params.seed is None else int(params.seed)
        outputs: list[Atoms] = []

        for sample_idx in range(samples):
            if base_seed is None:
                rng = np.random.default_rng()
                seed_tag = ""
            else:
                derived_seed = int(base_seed + cfg_id * 1000003 + sample_idx)
                rng = np.random.default_rng(derived_seed)
                seed_tag = f",s={derived_seed}"

            if model == "ising":
                sigma = np.zeros(n_atoms, dtype=np.float64)
                if sweeps == 0:
                    sigma[active_atoms] = np.where(
                        init_signs[active_atoms] < 0.0, -1.0, 1.0
                    )
                else:
                    sigma[active_atoms] = rng.choice(
                        np.asarray([-1.0, 1.0]), size=active_atoms.size
                    )
                    for _sweep in range(sweeps):
                        for atoms_c, nbr_idx, nbr_w in color_tables:
                            if nbr_idx.shape[1] == 0:
                                h = np.zeros(atoms_c.size, dtype=np.float64)
                            else:
                                h = np.einsum("ij,ij->i", nbr_w, sigma[nbr_idx])
                            delta_e = 2.0 * sigma[atoms_c] * h
                            accept = delta_e <= 0.0
                            uphill = ~accept
                            if np.any(uphill):
                                if beta == 0.0:
                                    accept[uphill] = True
                                else:
                                    prob = np.exp(np.clip(-beta * delta_e[uphill], -700.0, 0.0))
                                    accept[uphill] = rng.random(int(np.count_nonzero(uphill))) < prob
                            if np.any(accept):
                                sigma[atoms_c[accept]] *= -1.0
                moments = (magnitudes * sigma)[:, None] * axis_hat[None, :]
                model_tag = "ising"
            else:
                spins = np.zeros((n_atoms, 3), dtype=np.float64)
                if sweeps == 0:
                    signs = np.where(init_signs[active_atoms] < 0.0, -1.0, 1.0)
                    spins[active_atoms] = signs[:, None] * axis_hat[None, :]
                else:
                    spins[active_atoms] = self._random_unit_vectors(rng, active_atoms.size)
                    for sweep in range(sweeps):
                        global_step = (sweep % 3) == 0
                        for atoms_c, nbr_idx, nbr_w in color_tables:
                            count = atoms_c.size
                            old_s = spins[atoms_c]
                            if global_step:
                                prop_s = self._random_unit_vectors(rng, count)
                            else:
                                raw = old_s + proposal_scale * rng.normal(size=(count, 3))
                                norms = np.linalg.norm(raw, axis=1)
                                valid = norms > 1.0e-12
                                prop_s = old_s.copy()
                                prop_s[valid] = raw[valid] / norms[valid, None]

                            if nbr_idx.shape[1] == 0:
                                delta_e = np.zeros(count, dtype=np.float64)
                            else:
                                h = np.einsum("ij,ijk->ik", nbr_w, spins[nbr_idx])
                                delta_e = -np.einsum("ij,ij->i", prop_s - old_s, h)

                            accept = delta_e <= 0.0
                            uphill = ~accept
                            if np.any(uphill):
                                if beta == 0.0:
                                    accept[uphill] = True
                                else:
                                    prob = np.exp(np.clip(-beta * delta_e[uphill], -700.0, 0.0))
                                    accept[uphill] = rng.random(int(np.count_nonzero(uphill))) < prob
                            if np.any(accept):
                                spins[atoms_c[accept]] = prop_s[accept]
                moments = magnitudes[:, None] * spins
                model_tag = "heis"

            atoms = structure.copy()
            set_initial_magmoms_safe(atoms, moments)
            append_config_tag(
                atoms,
                f"MagSRO(m={model_tag},b={beta:.4g},n={active_atoms.size}{seed_tag})",
            )
            outputs.append(atoms)

        return outputs
