"""Model-independent shell-resolved chemical SRO, magnetic SRO, and coupling.

This module is strictly headless (zero Qt / UI imports). It prefers the
single-pass native extension ``NepTrainKit._native._magnetism`` when available
and transparently provides an equivalent pure-Python/NumPy fallback.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
import importlib
import math
from typing import Any

from ase.data import atomic_numbers as ase_atomic_numbers
from ase.data import chemical_symbols
import numpy as np

from NepTrainKit.core.geometry_cache import (
    structure_cell_array,
    structure_pbc_flags,
)

from .result import (
    ChemMagCouplingBin,
    ChemicalSroPair,
    MagneticSroPair,
)

_MOMENT_EPS = 1.0e-7
_DIST_EPS = 1.0e-9
_TWO_PI = 2.0 * math.pi


@dataclass(frozen=True)
class StructureSroEvidence:
    """Single-structure shell-resolved chemical and magnetic SRO evidence."""

    source_index: int
    atom_count: int
    has_spins: bool
    max_shells: int
    shell_gap_ratio: float
    elements: tuple[str, ...]
    shell_coordinations: tuple[tuple[int, float], ...] = ()
    shell_mean_distances: tuple[tuple[int, float], ...] = ()
    chemical_pairs: tuple[ChemicalSroPair, ...] = ()
    magnetic_pairs: tuple[MagneticSroPair, ...] = ()
    chem_mag_coupling: tuple[ChemMagCouplingBin, ...] = ()
    q_peak_strength: float = 0.0
    q_vector: tuple[int, int, int] = (0, 0, 0)
    backend: str = "native"

    def chemical_pair(
        self,
        shell: int,
        element_a: str,
        element_b: str,
    ) -> ChemicalSroPair | None:
        """Return the matching ordered chemical SRO record, if present."""
        for pair in self.chemical_pairs:
            if (
                pair.shell == shell
                and pair.element_a == element_a
                and pair.element_b == element_b
            ):
                return pair
        return None

    def magnetic_pair(
        self,
        shell: int,
        element_a: str,
        element_b: str,
    ) -> MagneticSroPair | None:
        """Return the matching canonical magnetic SRO record, if present."""
        targets = {(element_a, element_b), (element_b, element_a)}
        for pair in self.magnetic_pairs:
            if pair.shell == shell and (pair.element_a, pair.element_b) in targets:
                return pair
        return None


@dataclass(frozen=True)
class DatasetSroSummary:
    """Dataset-level aggregated chemical SRO, magnetic SRO, and coupling."""

    structure_count: int
    spin_structure_count: int
    max_shells: int
    shell_gap_ratio: float
    elements: tuple[str, ...]
    chemical_pairs: tuple[ChemicalSroPair, ...] = ()
    magnetic_pairs: tuple[MagneticSroPair, ...] = ()
    chem_mag_coupling: tuple[ChemMagCouplingBin, ...] = ()
    structures: tuple[StructureSroEvidence, ...] = ()


def _symbol_for_z(atomic_number: int) -> str:
    z = int(atomic_number)
    if 0 < z < len(chemical_symbols):
        return chemical_symbols[z]
    return ""


def _coupling_label(correlation: float) -> str:
    if correlation >= 0.50:
        return "parallel"
    if correlation <= -0.50:
        return "antiparallel"
    return "mixed"


def _classify_order(
    active_count: int,
    net_ratio: float,
    collinearity: float,
    coplanarity: float,
    neighbor_correlation: float,
    antiparallel_fraction: float,
    q_peak: float,
) -> tuple[str, str]:
    if active_count == 0:
        return ("low_moment", "strong")
    if active_count < 2:
        return ("unresolved", "unresolved")
    if collinearity >= 0.90:
        if net_ratio >= 0.82 and neighbor_correlation >= 0.20:
            return ("fm", "strong" if net_ratio >= 0.92 else "mixed")
        if net_ratio <= 0.20 and (
            q_peak >= 0.45
            or neighbor_correlation <= -0.25
            or antiparallel_fraction >= 0.20
        ):
            strong = q_peak >= 0.45 and antiparallel_fraction >= 0.20
            return ("afm", "strong" if strong else "mixed")
        if (
            net_ratio < 0.82
            and antiparallel_fraction >= 0.20
            and (q_peak >= 0.35 or neighbor_correlation < -0.05)
        ):
            return ("ferrimagnetic", "strong")
        return ("unresolved", "unresolved")
    if q_peak >= 0.45 and coplanarity >= 0.72:
        return ("noncollinear", "strong" if q_peak >= 0.70 else "mixed")
    if q_peak >= 0.32 or abs(neighbor_correlation) >= 0.30:
        return ("noncollinear", "mixed")
    if (
        net_ratio <= 0.25
        and q_peak <= 0.22
        and abs(neighbor_correlation) <= 0.15
    ):
        return ("pm_like", "strong")
    return ("unresolved", "unresolved")


def _classify_element_order(
    active_count: int,
    net_ratio: float,
    collinearity: float,
    coplanarity: float,
    q_peak: float,
    intra_correlation: float,
    intra_pair_count: int,
) -> str:
    if active_count == 0:
        return "low_moment"
    if active_count < 2:
        return "insufficient"
    if collinearity >= 0.90:
        if net_ratio >= 0.80:
            return "aligned"
        if net_ratio <= 0.20 and (
            q_peak >= 0.45
            or (intra_pair_count > 0 and intra_correlation <= -0.25)
        ):
            return "compensated"
        return "collinear_mixed"
    if q_peak >= 0.52 and coplanarity >= 0.72:
        return "modulated"
    if q_peak >= 0.32:
        return "noncollinear"
    return "disordered"


def _native_shell_fn() -> Any | None:
    try:
        module = importlib.import_module("NepTrainKit._native._magnetism")
    except ImportError:
        return None
    return getattr(module, "analyze_shell_sro_and_magnetism", None)


def _extract_atomic_numbers(structure: Any) -> np.ndarray:
    numbers = getattr(structure, "numbers", None)
    if numbers is not None:
        return np.ascontiguousarray(numbers, dtype=np.int16).reshape(-1)
    elements = getattr(structure, "elements", None)
    if elements is not None:
        return np.asarray(
            [ase_atomic_numbers[str(symbol)] for symbol in elements],
            dtype=np.int16,
        )
    if hasattr(structure, "get_atomic_numbers"):
        return np.ascontiguousarray(
            structure.get_atomic_numbers(), dtype=np.int16
        ).reshape(-1)
    raise ValueError("structure lacks atomic numbers and element symbols")


def _extract_spin_array(structure: Any, atom_count: int) -> np.ndarray | None:
    properties = getattr(structure, "atomic_properties", None)
    if properties is None:
        properties = getattr(structure, "arrays", {})
    properties = properties or {}
    if "spin" not in properties:
        return None
    spins = np.asarray(properties["spin"])
    if spins.size == 0:
        return None
    if spins.shape != (atom_count, 3) or not np.issubdtype(spins.dtype, np.number):
        return None
    spins = np.ascontiguousarray(spins, dtype=np.float32)
    if not np.isfinite(spins).all():
        return None
    return spins


def _split_neighbor_shells(
    distances: Sequence[float],
    max_shells: int,
    shell_gap_ratio: float,
) -> list[tuple[int, int]]:
    """Adaptive geometric shell splitter matching the native C++ engine."""
    n = len(distances)
    if n == 0 or max_shells <= 0:
        return []
    delta = shell_gap_ratio - 1.0
    hard_span_cap = 1.0 + 1.35 * delta
    adaptive_dev = 1.0 + 0.55 * delta
    adaptive_step = 1.0 + 0.35 * delta

    shells: list[tuple[int, int]] = []
    shell_begin = 0
    d_start = float(distances[0])
    d_sum = d_start

    for idx in range(1, n):
        d = float(distances[idx])
        d_prev = float(distances[idx - 1])
        count = idx - shell_begin
        d_mean = d_sum / float(count)

        split = False
        if d_start > _DIST_EPS and d_prev > _DIST_EPS and d_mean > _DIST_EPS:
            step_ratio = d / d_prev
            dev_ratio = d / d_mean
            span_ratio = d / d_start
            step_frac = step_ratio - 1.0

            is_hard_break = (
                step_ratio > shell_gap_ratio
                or dev_ratio > shell_gap_ratio
                or span_ratio > hard_span_cap
            )
            is_adaptive_break = False
            if count >= 2 and dev_ratio > adaptive_dev and step_ratio > adaptive_step:
                mean_intra = ((d_prev / d_start) - 1.0) / float(count - 1)
                if step_frac > 2.5 * mean_intra:
                    is_adaptive_break = True
            split = is_hard_break or is_adaptive_break

        if split:
            shells.append((shell_begin, idx))
            if len(shells) >= max_shells:
                return shells
            shell_begin = idx
            d_start = d
            d_sum = d
        else:
            d_sum += d

    if shell_begin < n and len(shells) < max_shells:
        shells.append((shell_begin, n))
    return shells


def _query_periodic_knn_python(
    positions: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    k_fetch: int,
) -> list[list[tuple[float, int]]]:
    """Periodic kNN search with complete outer shell matching C++ semantics."""
    atom_count = int(positions.shape[0])
    if atom_count == 0 or k_fetch <= 0:
        return [[] for _ in range(atom_count)]
    any_pbc = bool(pbc[0] or pbc[1] or pbc[2])
    pos = np.asarray(positions, dtype=np.float64)
    cell_f = np.asarray(cell, dtype=np.float64)

    if any_pbc:
        det = float(np.linalg.det(cell_f))
        if abs(det) <= 1.0e-8:
            raise ValueError("periodic cell determinant near zero")
        inv_cell = np.linalg.inv(cell_f)
        frac = pos @ inv_cell
        for axis in range(3):
            if pbc[axis]:
                frac[:, axis] -= np.floor(frac[:, axis])
        wrapped = frac @ cell_f
        volume = abs(det)
        density = float(atom_count) / volume
        radius = (3.0 * float(k_fetch + 2) / (4.0 * math.pi * density)) ** (1.0 / 3.0)
        min_len = float(np.min(np.linalg.norm(cell_f, axis=1)))
        cutoff = max(radius * 1.8, min_len * 0.55)
        recip_norms = np.linalg.norm(inv_cell, axis=0)
    else:
        wrapped = pos
        span = np.max(wrapped, axis=0) - np.min(wrapped, axis=0)
        cutoff = max(float(np.linalg.norm(span)), 1.0)
        recip_norms = np.zeros(3, dtype=np.float64)

    for _attempt in range(8):
        if any_pbc:
            counts = [
                int(math.ceil(cutoff * float(recip_norms[axis]))) if pbc[axis] else 0
                for axis in range(3)
            ]
        else:
            counts = [0, 0, 0]

        shifts: list[tuple[int, int, int]] = [
            (sx, sy, sz)
            for sx in range(-counts[0], counts[0] + 1)
            for sy in range(-counts[1], counts[1] + 1)
            for sz in range(-counts[2], counts[2] + 1)
        ]
        shift_arr = np.asarray(shifts, dtype=np.float64) @ cell_f
        central_flags = np.asarray(
            [sx == 0 and sy == 0 and sz == 0 for sx, sy, sz in shifts],
            dtype=bool,
        )
        # Image positions shape: (num_shifts * atom_count, 3)
        image_positions = (
            shift_arr[:, None, :] + wrapped[None, :, :]
        ).reshape(-1, 3)
        image_sources = np.tile(np.arange(atom_count, dtype=np.int64), len(shifts))
        image_central = np.repeat(central_flags, atom_count)

        sq_limit = cutoff * cutoff * (1.0 + 1.0e-6)
        rows: list[list[tuple[float, int]]] = []
        complete = not any_pbc
        if any_pbc:
            complete = True

        for center in range(atom_count):
            diff = image_positions - wrapped[center]
            sq = np.einsum("ij,ij->i", diff, diff)
            mask = (sq <= sq_limit) & (~((image_sources == center) & image_central))
            idx = np.flatnonzero(mask)
            if idx.size == 0:
                rows.append([])
                if any_pbc:
                    complete = False
                continue
            dists = np.sqrt(sq[idx])
            order = np.lexsort(
                (
                    image_sources[idx],
                    diff[idx, 2],
                    diff[idx, 1],
                    diff[idx, 0],
                    dists,
                )
            )
            sorted_idx = idx[order]
            sorted_dists = dists[order]
            keep = min(k_fetch, int(sorted_dists.size))
            if keep > 0:
                boundary = float(sorted_dists[keep - 1])
                tol = max(1.0, boundary) * 1.0e-7
                end = int(np.searchsorted(sorted_dists, boundary + tol, side="right"))
                sorted_idx = sorted_idx[:end]
                sorted_dists = sorted_dists[:end]
            row = [
                (float(d), int(image_sources[i]))
                for d, i in zip(sorted_dists, sorted_idx)
            ]
            rows.append(row)
            if any_pbc and (len(row) < k_fetch or row[-1][0] >= cutoff * 0.9):
                complete = False

        if complete:
            return rows
        cutoff *= 1.7

    raise RuntimeError("periodic neighbor search exceeded expansion limit")


def _compute_q_peak_python(
    atom_indices: Sequence[int],
    fractional: np.ndarray,
    spins: np.ndarray,
    magnitudes: np.ndarray,
    active_count: int,
    total_magnitude: float,
    pbc: np.ndarray,
    q_max: int,
) -> tuple[float, tuple[int, int, int]]:
    q_peak = 0.0
    q_vector = (0, 0, 0)
    if (
        active_count <= 1
        or total_magnitude <= _MOMENT_EPS
        or not bool(pbc[0] or pbc[1] or pbc[2])
    ):
        return q_peak, q_vector

    idx = np.asarray(atom_indices, dtype=np.int64)
    active_mask = magnitudes[idx] > _MOMENT_EPS
    idx = idx[active_mask]
    if idx.size <= 1:
        return q_peak, q_vector

    frac_sub = fractional[idx]
    spin_sub = spins[idx].astype(np.float64, copy=False)
    mag_sub = magnitudes[idx]
    total_sq = total_magnitude * total_magnitude

    h_range = range(-q_max, q_max + 1) if pbc[0] else (0,)
    k_range = range(-q_max, q_max + 1) if pbc[1] else (0,)
    l_range = range(-q_max, q_max + 1) if pbc[2] else (0,)

    for h in h_range:
        for k in k_range:
            for l in l_range:
                if h == 0 and k == 0 and l == 0:
                    continue
                if h < 0 or (h == 0 and k < 0) or (h == 0 and k == 0 and l < 0):
                    continue
                phase = _TWO_PI * (
                    h * frac_sub[:, 0] + k * frac_sub[:, 1] + l * frac_sub[:, 2]
                )
                cosine = np.cos(phase)
                sine = np.sin(phase)
                one_q_cos = float(np.dot(mag_sub, cosine))
                one_q_sin = float(np.dot(mag_sub, sine))
                one_q_coherence = math.hypot(one_q_cos, one_q_sin) / total_magnitude
                if one_q_coherence >= 1.0 - 1.0e-5:
                    continue

                real = cosine @ spin_sub
                imag = sine @ spin_sub
                intensity_raw = float(np.dot(real, real) + np.dot(imag, imag))

                two_q_cos = float(np.dot(mag_sub, 2.0 * cosine * cosine - 1.0))
                two_q_sin = float(np.dot(mag_sub, 2.0 * sine * cosine))
                gamma = min(
                    1.0, math.hypot(two_q_cos, two_q_sin) / total_magnitude
                )
                denom = 0.5 * (1.0 + gamma) * total_sq
                intensity = min(1.0, intensity_raw / denom) if denom > 0.0 else 0.0
                q_norm_sq = h * h + k * k + l * l
                best_norm_sq = (
                    q_vector[0] * q_vector[0]
                    + q_vector[1] * q_vector[1]
                    + q_vector[2] * q_vector[2]
                )
                candidate_vec = (h, k, l)
                strictly_better = intensity > q_peak + 1.0e-9
                tied_shorter = (
                    q_peak > 0.0
                    and abs(intensity - q_peak) <= 1.0e-9
                    and (
                        q_norm_sq < best_norm_sq
                        or (q_norm_sq == best_norm_sq and candidate_vec < q_vector)
                    )
                )
                if strictly_better or tied_shorter:
                    q_peak = intensity if strictly_better else max(q_peak, intensity)
                    q_vector = candidate_vec

    return q_peak, q_vector


def _analyze_shell_sro_and_magnetism_python(
    positions: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    spins: np.ndarray | None,
    atomic_numbers: np.ndarray,
    max_shells: int = 2,
    shell_gap_ratio: float = 1.18,
    q_max: int = 3,
) -> dict[str, Any]:
    """Pure-Python/NumPy equivalent of native ``analyze_shell_sro_and_magnetism``."""
    pos = np.ascontiguousarray(positions, dtype=np.float32)
    cell_f = np.ascontiguousarray(cell, dtype=np.float32)
    pbc_b = np.ascontiguousarray(pbc, dtype=bool).reshape(-1)
    numbers = np.ascontiguousarray(atomic_numbers, dtype=np.int16).reshape(-1)

    if (
        pos.ndim != 2
        or pos.shape[1] != 3
        or numbers.shape != (pos.shape[0],)
        or cell_f.shape != (3, 3)
        or pbc_b.shape != (3,)
    ):
        raise ValueError("positions/atomic_numbers/cell/pbc shape mismatch")
    if max_shells <= 0:
        raise ValueError("max_shells <= 0")
    if not math.isfinite(shell_gap_ratio) or shell_gap_ratio <= 1.0:
        raise ValueError("shell_gap_ratio <= 1.0 or non-finite")
    if q_max <= 0:
        raise ValueError("q_max <= 0")
    if not (np.isfinite(pos).all() and np.isfinite(cell_f).all()):
        raise ValueError("non-finite positions or cell values")

    atom_count = int(pos.shape[0])
    has_spins = False
    spins_f: np.ndarray | None = None
    if spins is not None:
        arr = np.asarray(spins)
        if arr.size > 0:
            if arr.shape != (atom_count, 3) or not np.issubdtype(arr.dtype, np.number):
                raise ValueError("spins shape mismatch")
            spins_f = np.ascontiguousarray(arr, dtype=np.float32)
            if not np.isfinite(spins_f).all():
                raise ValueError("non-finite spins values")
            has_spins = True

    atoms_by_element: dict[int, list[int]] = defaultdict(list)
    for atom in range(atom_count):
        atoms_by_element[int(numbers[atom])].append(atom)
    sorted_elements = sorted(atoms_by_element)

    magnitudes = np.zeros(atom_count, dtype=np.float64)
    unit_spins = np.zeros((atom_count, 3), dtype=np.float64)
    element_active_counts: dict[int, int] = defaultdict(int)
    global_active_count = 0
    global_total_magnitude = 0.0
    global_sum_sq_magnitude = 0.0
    global_net = np.zeros(3, dtype=np.float64)
    global_orientation = np.zeros((3, 3), dtype=np.float64)

    if has_spins and spins_f is not None:
        spins_d = spins_f.astype(np.float64)
        magnitudes = np.linalg.norm(spins_d, axis=1)
        global_total_magnitude = float(np.sum(magnitudes))
        global_sum_sq_magnitude = float(np.sum(magnitudes * magnitudes))
        global_net = np.sum(spins_d, axis=0)
        active = magnitudes > _MOMENT_EPS
        global_active_count = int(np.count_nonzero(active))
        if global_active_count > 0:
            unit_spins[active] = spins_d[active] / magnitudes[active, None]
            global_orientation = unit_spins[active].T @ unit_spins[active]
            for atom in np.flatnonzero(active):
                element_active_counts[int(numbers[int(atom)])] += 1

    any_pbc = bool(pbc_b[0] or pbc_b[1] or pbc_b[2])
    if atom_count > 1 or (atom_count == 1 and any_pbc):
        base_fetch = min(256, max(24, max_shells * 20))
        k_fetch = base_fetch if any_pbc else min(base_fetch, atom_count - 1)
        neighbors = (
            _query_periodic_knn_python(pos, cell_f, pbc_b, k_fetch)
            if k_fetch > 0
            else [[] for _ in range(atom_count)]
        )
    else:
        neighbors = [[] for _ in range(atom_count)]

    fractional = np.zeros((atom_count, 3), dtype=np.float64)
    if has_spins and any_pbc and atom_count > 0:
        cell_d = cell_f.astype(np.float64)
        if abs(float(np.linalg.det(cell_d))) <= 1.0e-12:
            raise ValueError("periodic cell determinant near zero")
        frac = pos.astype(np.float64) @ np.linalg.inv(cell_d)
        fractional = frac - np.floor(frac)

    shell_aggs = [
        [0, 0, 0.0, float("inf"), 0.0] for _ in range(max_shells)
    ]
    chem_centers: dict[tuple[int, int], list[float]] = {}
    chem_contacts: dict[tuple[int, int, int], list[float]] = {}
    mag_pairs: dict[tuple[int, int, int], list[float]] = {}
    coupling_aggs: dict[tuple[int, int, int], list[float]] = {}

    global_neighbor_corr = 0.0
    global_neighbor_abs_corr = 0.0
    global_parallel_count = 0
    global_antiparallel_count = 0
    global_pair_count = 0

    for atom in range(atom_count):
        row = neighbors[atom]
        if not row:
            continue
        distances = [item[0] for item in row]
        shells = _split_neighbor_shells(distances, max_shells, shell_gap_ratio)
        z_i = int(numbers[atom])
        active_i = has_spins and magnitudes[atom] > _MOMENT_EPS
        u_i = unit_spins[atom]

        for s_idx, (begin, end) in enumerate(shells):
            shell = s_idx + 1
            z_shell = end - begin
            if z_shell <= 0:
                continue
            s_agg = shell_aggs[s_idx]
            s_agg[0] += 1
            s_agg[1] += z_shell

            c_center = chem_centers.setdefault((shell, z_i), [0, 0, 0.0])
            c_center[0] += 1
            c_center[1] += z_shell

            unlike_counts: dict[int, int] = defaultdict(int)
            unlike_total = 0
            local_active_pairs = 0
            local_corr_sum = 0.0

            for nb_idx in range(begin, end):
                dist, source = row[nb_idx]
                s_agg[2] += dist
                if dist < s_agg[3]:
                    s_agg[3] = dist
                if dist > s_agg[4]:
                    s_agg[4] = dist
                c_center[2] += dist

                if source < 0 or source >= atom_count:
                    continue
                z_j = int(numbers[source])
                c_contact = chem_contacts.setdefault((shell, z_i, z_j), [0, 0.0])
                c_contact[0] += 1
                c_contact[1] += dist

                if shell == 1 and z_j != z_i:
                    unlike_counts[z_j] += 1
                    unlike_total += 1

                if active_i and magnitudes[source] > _MOMENT_EPS:
                    u_j = unit_spins[source]
                    dot = max(-1.0, min(1.0, float(np.dot(u_i, u_j))))
                    cx = u_i[1] * u_j[2] - u_i[2] * u_j[1]
                    cy = u_i[2] * u_j[0] - u_i[0] * u_j[2]
                    cz = u_i[0] * u_j[1] - u_i[1] * u_j[0]
                    chirality = min(1.0, math.sqrt(cx * cx + cy * cy + cz * cz))

                    pair_key = (shell, min(z_i, z_j), max(z_i, z_j))
                    m_agg = mag_pairs.setdefault(pair_key, [0, 0.0, 0, 0, 0.0])
                    m_agg[0] += 1
                    m_agg[1] += dot
                    if dot >= 0.80:
                        m_agg[2] += 1
                    if dot <= -0.80:
                        m_agg[3] += 1
                    m_agg[4] += chirality

                    if shell == 1:
                        global_neighbor_corr += dot
                        global_neighbor_abs_corr += abs(dot)
                        if dot >= 0.80:
                            global_parallel_count += 1
                        if dot <= -0.80:
                            global_antiparallel_count += 1
                        global_pair_count += 1

                        local_corr_sum += dot
                        local_active_pairs += 1

            if shell == 1 and has_spins and element_active_counts.get(z_i, 0) > 0:
                dominant_ligand = 0
                best_count = 0
                for z_lig in sorted(unlike_counts):
                    cnt = unlike_counts[z_lig]
                    if cnt > best_count:
                        best_count = cnt
                        dominant_ligand = z_lig
                c_bin = coupling_aggs.setdefault(
                    (z_i, unlike_total, dominant_ligand),
                    [0, 0, 0.0, 0.0, 0, 0.0],
                )
                mag = float(magnitudes[atom])
                c_bin[0] += 1
                c_bin[1] += z_shell
                c_bin[2] += mag
                c_bin[3] += mag * mag
                c_bin[4] += local_active_pairs
                c_bin[5] += local_corr_sum

    shell_summary_rows = []
    for s_idx, agg in enumerate(shell_aggs):
        if agg[0] <= 0 or agg[1] <= 0:
            continue
        shell_summary_rows.append(
            (
                s_idx + 1,
                float(agg[1]) / float(agg[0]),
                float(agg[2]) / float(agg[1]),
                float(agg[3]),
                float(agg[4]),
            )
        )

    concentrations = {
        z: float(len(atoms_by_element[z])) / float(atom_count)
        for z in sorted_elements
    } if atom_count > 0 else {}

    chemical_sro_rows = []
    for (shell, z_a) in sorted(chem_centers):
        center_count, total_neighbors, sum_dist = chem_centers[(shell, z_a)]
        if center_count <= 0 or total_neighbors <= 0:
            continue
        mean_coord = float(total_neighbors) / float(center_count)
        shell_mean_dist = float(sum_dist) / float(total_neighbors)
        for z_b in sorted_elements:
            c_b = concentrations[z_b]
            contact_entry = chem_contacts.get((shell, z_a, z_b))
            contact_count = int(contact_entry[0]) if contact_entry is not None else 0
            pair_prob = float(contact_count) / float(total_neighbors)
            alpha = (1.0 - pair_prob / c_b) if c_b > 1.0e-12 else 0.0
            mean_dist = (
                float(contact_entry[1]) / float(contact_count)
                if contact_count > 0 and contact_entry is not None
                else shell_mean_dist
            )
            chemical_sro_rows.append(
                (
                    int(shell),
                    int(z_a),
                    int(z_b),
                    int(center_count),
                    mean_coord,
                    contact_count,
                    pair_prob,
                    c_b,
                    alpha,
                    mean_dist,
                )
            )

    magnetic_sro_rows = []
    coupling_rows = []
    element_rows = []
    pair_rows = []
    py_global = None

    if has_spins and spins_f is not None:
        for key in sorted(mag_pairs):
            shell, z_a, z_b = key
            p_cnt, sum_dot, par_cnt, anti_cnt, sum_chi = mag_pairs[key]
            if p_cnt <= 0:
                continue
            denom = float(p_cnt)
            corr = float(sum_dot) / denom
            magnetic_sro_rows.append(
                (
                    int(shell),
                    int(z_a),
                    int(z_b),
                    int(p_cnt),
                    corr,
                    float(par_cnt) / denom,
                    float(anti_cnt) / denom,
                    float(sum_chi) / denom,
                    _coupling_label(corr),
                )
            )

        for key in sorted(coupling_aggs):
            z_a, unlike_cnt, dom_lig = key
            a_cnt, tot_z, sum_m, sum_m2, lp_cnt, sum_lc = coupling_aggs[key]
            if a_cnt <= 0:
                continue
            cnt_f = float(a_cnt)
            mean_m = float(sum_m) / cnt_f
            var_m = max(0.0, float(sum_m2) / cnt_f - mean_m * mean_m)
            coupling_rows.append(
                (
                    int(z_a),
                    int(unlike_cnt),
                    int(dom_lig),
                    int(a_cnt),
                    float(tot_z) / cnt_f,
                    mean_m,
                    math.sqrt(var_m),
                    int(lp_cnt),
                    float(sum_lc) / float(lp_cnt) if lp_cnt > 0 else 0.0,
                )
            )

        mean_mag = (
            global_total_magnitude / float(atom_count) if atom_count > 0 else 0.0
        )
        variance = (
            max(0.0, global_sum_sq_magnitude / float(atom_count) - mean_mag * mean_mag)
            if atom_count > 0
            else 0.0
        )
        net_ratio = (
            float(np.linalg.norm(global_net)) / global_total_magnitude
            if global_total_magnitude > _MOMENT_EPS
            else 0.0
        )
        collinearity = 0.0
        coplanarity = 0.0
        if global_active_count > 0:
            eigvals = np.linalg.eigvalsh(
                global_orientation / float(global_active_count)
            )
            collinearity = max(0.0, min(1.0, float(eigvals[2])))
            coplanarity = max(0.0, min(1.0, 1.0 - 3.0 * float(eigvals[0])))
        n_corr = (
            global_neighbor_corr / float(global_pair_count)
            if global_pair_count > 0
            else 0.0
        )
        n_abs = (
            global_neighbor_abs_corr / float(global_pair_count)
            if global_pair_count > 0
            else 0.0
        )
        par_frac = (
            float(global_parallel_count) / float(global_pair_count)
            if global_pair_count > 0
            else 0.0
        )
        anti_frac = (
            float(global_antiparallel_count) / float(global_pair_count)
            if global_pair_count > 0
            else 0.0
        )
        q_peak, q_vec = _compute_q_peak_python(
            range(atom_count),
            fractional,
            spins_f,
            magnitudes,
            global_active_count,
            global_total_magnitude,
            pbc_b,
            q_max,
        )
        order_label, conf_state = _classify_order(
            global_active_count,
            net_ratio,
            collinearity,
            coplanarity,
            n_corr,
            anti_frac,
            q_peak,
        )
        py_global = (
            int(global_active_count),
            mean_mag,
            math.sqrt(variance),
            net_ratio,
            collinearity,
            coplanarity,
            n_corr,
            n_abs,
            par_frac,
            anti_frac,
            q_peak,
            int(q_vec[0]),
            int(q_vec[1]),
            int(q_vec[2]),
            order_label,
            conf_state,
        )

        spins_d = spins_f.astype(np.float64)
        for z_a in sorted_elements:
            atoms = atoms_by_element[z_a]
            idx = np.asarray(atoms, dtype=np.int64)
            mags = magnitudes[idx]
            tot_m = float(np.sum(mags))
            net_v = np.sum(spins_d[idx], axis=0)
            active_mask = mags > _MOMENT_EPS
            act_cnt = int(np.count_nonzero(active_mask))
            e_mean = tot_m / float(len(atoms)) if atoms else 0.0
            e_net = (
                float(np.linalg.norm(net_v)) / tot_m if tot_m > _MOMENT_EPS else 0.0
            )
            e_coll = 0.0
            e_copl = 0.0
            if act_cnt > 0:
                u_sub = unit_spins[idx[active_mask]]
                eigvals = np.linalg.eigvalsh((u_sub.T @ u_sub) / float(act_cnt))
                e_coll = max(0.0, min(1.0, float(eigvals[2])))
                e_copl = max(0.0, min(1.0, 1.0 - 3.0 * float(eigvals[0])))

            intra_corr = 0.0
            intra_cnt = 0
            for shell in range(1, max_shells + 1):
                entry = mag_pairs.get((shell, z_a, z_a))
                if entry is not None and entry[0] > 0:
                    intra_cnt = int(entry[0])
                    intra_corr = float(entry[1]) / float(intra_cnt)
                    break

            q_e, q_ev = _compute_q_peak_python(
                atoms,
                fractional,
                spins_f,
                magnitudes,
                act_cnt,
                tot_m,
                pbc_b,
                q_max,
            )
            e_label = _classify_element_order(
                act_cnt, e_net, e_coll, e_copl, q_e, intra_corr, intra_cnt
            )
            element_rows.append(
                (
                    int(z_a),
                    len(atoms),
                    act_cnt,
                    e_mean,
                    e_net,
                    e_coll,
                    intra_corr,
                    intra_cnt,
                    q_e,
                    int(q_ev[0]),
                    int(q_ev[1]),
                    int(q_ev[2]),
                    e_label,
                )
            )

        nearest_cross: dict[tuple[int, int], list[float]] = {}
        for key in sorted(mag_pairs):
            _shell, z_a, z_b = key
            if z_a == z_b or mag_pairs[key][0] <= 0:
                continue
            nearest_cross.setdefault((z_a, z_b), mag_pairs[key])
        for (z_a, z_b) in sorted(nearest_cross):
            entry = nearest_cross[(z_a, z_b)]
            corr = float(entry[1]) / float(entry[0])
            pair_rows.append(
                (int(z_a), int(z_b), int(entry[0]), corr, _coupling_label(corr))
            )

    return {
        "atom_count": atom_count,
        "has_spins": has_spins,
        "max_shells": int(max_shells),
        "shell_gap_ratio": float(shell_gap_ratio),
        "shell_summary": shell_summary_rows,
        "chemical_sro": chemical_sro_rows,
        "magnetic_sro": magnetic_sro_rows,
        "chem_mag_coupling": coupling_rows,
        "global_magnetism": py_global,
        "element_magnetism": element_rows,
        "element_pair_magnetism": pair_rows,
    }


def _payload_to_chemical_pairs(rows: Sequence[Any]) -> tuple[ChemicalSroPair, ...]:
    return tuple(
        ChemicalSroPair(
            shell=int(row[0]),
            element_a=_symbol_for_z(int(row[1])),
            element_b=_symbol_for_z(int(row[2])),
            center_count=int(row[3]),
            mean_coordination=float(row[4]),
            contact_count=int(row[5]),
            pair_probability=float(row[6]),
            concentration_b=float(row[7]),
            alpha=float(row[8]),
            mean_distance=float(row[9]),
        )
        for row in rows
    )


def _payload_to_magnetic_pairs(rows: Sequence[Any]) -> tuple[MagneticSroPair, ...]:
    return tuple(
        MagneticSroPair(
            shell=int(row[0]),
            element_a=_symbol_for_z(int(row[1])),
            element_b=_symbol_for_z(int(row[2])),
            pair_count=int(row[3]),
            correlation=float(row[4]),
            parallel_fraction=float(row[5]),
            antiparallel_fraction=float(row[6]),
            mean_chirality=float(row[7]),
            coupling_label=str(row[8]),
        )
        for row in rows
    )


def _payload_to_coupling_bins(rows: Sequence[Any]) -> tuple[ChemMagCouplingBin, ...]:
    return tuple(
        ChemMagCouplingBin(
            element=_symbol_for_z(int(row[0])),
            unlike_neighbor_count=int(row[1]),
            dominant_ligand=_symbol_for_z(int(row[2])) if int(row[2]) > 0 else "",
            atom_count=int(row[3]),
            mean_coordination=float(row[4]),
            mean_moment=float(row[5]),
            moment_std=float(row[6]),
            mean_local_correlation=float(row[8]),
            local_pair_count=int(row[7]),
        )
        for row in rows
    )


def analyze_arrays_sro(
    positions: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    spins: np.ndarray | None,
    atomic_numbers: np.ndarray,
    *,
    source_index: int = 0,
    max_shells: int = 2,
    shell_gap_ratio: float = 1.18,
    q_max: int = 3,
    use_native: bool = True,
) -> StructureSroEvidence:
    """Analyze shell-resolved chemical & magnetic SRO directly from arrays."""
    pos = np.ascontiguousarray(positions, dtype=np.float32)
    cell_f = np.ascontiguousarray(cell, dtype=np.float32)
    pbc_b = np.ascontiguousarray(pbc, dtype=bool).reshape(-1)
    numbers = np.ascontiguousarray(atomic_numbers, dtype=np.int16).reshape(-1)

    native_fn = _native_shell_fn() if use_native else None
    if native_fn is not None:
        payload = native_fn(
            pos,
            cell_f,
            pbc_b,
            spins,
            numbers,
            int(max_shells),
            float(shell_gap_ratio),
            int(q_max),
        )
        backend = "native"
    else:
        payload = _analyze_shell_sro_and_magnetism_python(
            pos,
            cell_f,
            pbc_b,
            spins,
            numbers,
            int(max_shells),
            float(shell_gap_ratio),
            int(q_max),
        )
        backend = "python"

    elements = tuple(_symbol_for_z(int(z)) for z in sorted(set(int(v) for v in numbers)))
    shell_coords = tuple(
        (int(row[0]), float(row[1])) for row in payload["shell_summary"]
    )
    shell_dists = tuple(
        (int(row[0]), float(row[2])) for row in payload["shell_summary"]
    )
    global_mag = payload["global_magnetism"]
    q_peak = float(global_mag[10]) if global_mag is not None else 0.0
    q_vec = (
        (int(global_mag[11]), int(global_mag[12]), int(global_mag[13]))
        if global_mag is not None
        else (0, 0, 0)
    )

    return StructureSroEvidence(
        source_index=int(source_index),
        atom_count=int(payload["atom_count"]),
        has_spins=bool(payload["has_spins"]),
        max_shells=int(payload["max_shells"]),
        shell_gap_ratio=float(payload["shell_gap_ratio"]),
        elements=elements,
        shell_coordinations=shell_coords,
        shell_mean_distances=shell_dists,
        chemical_pairs=_payload_to_chemical_pairs(payload["chemical_sro"]),
        magnetic_pairs=_payload_to_magnetic_pairs(payload["magnetic_sro"]),
        chem_mag_coupling=_payload_to_coupling_bins(payload["chem_mag_coupling"]),
        q_peak_strength=q_peak,
        q_vector=q_vec,
        backend=backend,
    )


def analyze_structure_sro(
    structure: Any,
    *,
    source_index: int = 0,
    max_shells: int = 2,
    shell_gap_ratio: float = 1.18,
    q_max: int = 3,
    use_native: bool = True,
) -> StructureSroEvidence:
    """Return shell-resolved chemical SRO, magnetic SRO, and chem-mag coupling.

    Works on both magnetic structures (carrying canonical ``spin:R:3``) and
    non-magnetic structures (where ``has_spins`` is ``False`` and only chemical
    Warren-Cowley SRO is populated).
    """
    positions = np.ascontiguousarray(structure.positions, dtype=np.float32)
    cell = structure_cell_array(structure, dtype=np.float32)
    pbc = np.ascontiguousarray(structure_pbc_flags(structure), dtype=bool)
    atomic_numbers = _extract_atomic_numbers(structure)
    if positions.shape != (len(atomic_numbers), 3) or cell.shape != (3, 3):
        raise ValueError("positions/cell shape mismatch")
    spins = _extract_spin_array(structure, len(atomic_numbers))
    return analyze_arrays_sro(
        positions,
        cell,
        pbc,
        spins,
        atomic_numbers,
        source_index=source_index,
        max_shells=max_shells,
        shell_gap_ratio=shell_gap_ratio,
        q_max=q_max,
        use_native=use_native,
    )


def aggregate_chemical_sro_pairs(
    pair_lists: Iterable[Sequence[ChemicalSroPair]],
) -> tuple[ChemicalSroPair, ...]:
    """Aggregate chemical SRO pairs across structures with exact contact weights."""
    grouped: dict[tuple[int, str, str], list[float]] = {}
    for pairs in pair_lists:
        for pair in pairs:
            key = (pair.shell, pair.element_a, pair.element_b)
            acc = grouped.setdefault(key, [0, 0.0, 0, 0.0, 0.0, 0.0])
            total_nb = pair.center_count * pair.mean_coordination
            acc[0] += pair.center_count
            acc[1] += total_nb
            acc[2] += pair.contact_count
            acc[3] += pair.concentration_b * total_nb
            acc[4] += pair.mean_distance * pair.contact_count
            acc[5] += pair.mean_distance * total_nb

    results: list[ChemicalSroPair] = []
    for key in sorted(grouped):
        shell, elem_a, elem_b = key
        center_count, total_nb, contact_count, weighted_cb, contact_dist, nb_dist = grouped[key]
        if center_count <= 0 or total_nb <= 0.0:
            continue
        pair_prob = float(contact_count) / total_nb
        c_b = weighted_cb / total_nb
        alpha = (1.0 - pair_prob / c_b) if c_b > 1.0e-12 else 0.0
        mean_dist = (
            contact_dist / float(contact_count)
            if contact_count > 0
            else nb_dist / total_nb
        )
        results.append(
            ChemicalSroPair(
                shell=shell,
                element_a=elem_a,
                element_b=elem_b,
                center_count=int(center_count),
                mean_coordination=total_nb / float(center_count),
                contact_count=int(contact_count),
                pair_probability=pair_prob,
                concentration_b=c_b,
                alpha=alpha,
                mean_distance=mean_dist,
            )
        )
    return tuple(results)


def aggregate_magnetic_sro_pairs(
    pair_lists: Iterable[Sequence[MagneticSroPair]],
) -> tuple[MagneticSroPair, ...]:
    """Aggregate shell magnetic SRO pairs across structures with pair weights."""
    grouped: dict[tuple[int, str, str], list[float]] = {}
    for pairs in pair_lists:
        for pair in pairs:
            key = (pair.shell, pair.element_a, pair.element_b)
            acc = grouped.setdefault(key, [0, 0.0, 0.0, 0.0, 0.0])
            w = float(pair.pair_count)
            acc[0] += pair.pair_count
            acc[1] += pair.correlation * w
            acc[2] += pair.parallel_fraction * w
            acc[3] += pair.antiparallel_fraction * w
            acc[4] += pair.mean_chirality * w

    results: list[MagneticSroPair] = []
    for key in sorted(grouped):
        shell, elem_a, elem_b = key
        pair_count, sum_corr, sum_par, sum_anti, sum_chi = grouped[key]
        if pair_count <= 0:
            continue
        denom = float(pair_count)
        corr = sum_corr / denom
        results.append(
            MagneticSroPair(
                shell=shell,
                element_a=elem_a,
                element_b=elem_b,
                pair_count=int(pair_count),
                correlation=corr,
                parallel_fraction=sum_par / denom,
                antiparallel_fraction=sum_anti / denom,
                mean_chirality=sum_chi / denom,
                coupling_label=_coupling_label(corr),
            )
        )
    return tuple(results)


def aggregate_chem_mag_coupling(
    bin_lists: Iterable[Sequence[ChemMagCouplingBin]],
) -> tuple[ChemMagCouplingBin, ...]:
    """Aggregate 1NN chemical-magnetic coupling bins with exact moment variance."""
    grouped: dict[tuple[str, int, str], list[float]] = {}
    for bins in bin_lists:
        for item in bins:
            key = (item.element, item.unlike_neighbor_count, item.dominant_ligand)
            acc = grouped.setdefault(key, [0, 0.0, 0.0, 0.0, 0, 0.0])
            n = float(item.atom_count)
            acc[0] += item.atom_count
            acc[1] += item.mean_coordination * n
            acc[2] += item.mean_moment * n
            acc[3] += (item.moment_std * item.moment_std + item.mean_moment * item.mean_moment) * n
            acc[4] += item.local_pair_count
            acc[5] += item.mean_local_correlation * float(item.local_pair_count)

    results: list[ChemMagCouplingBin] = []
    for key in sorted(grouped):
        element, unlike_count, dominant_ligand = key
        atom_count, sum_coord, sum_m, sum_m2, local_pairs, sum_lc = grouped[key]
        if atom_count <= 0:
            continue
        n = float(atom_count)
        mean_m = sum_m / n
        var_m = max(0.0, sum_m2 / n - mean_m * mean_m)
        results.append(
            ChemMagCouplingBin(
                element=element,
                unlike_neighbor_count=int(unlike_count),
                dominant_ligand=dominant_ligand,
                atom_count=int(atom_count),
                mean_coordination=sum_coord / n,
                mean_moment=mean_m,
                moment_std=math.sqrt(var_m),
                mean_local_correlation=(
                    sum_lc / float(local_pairs) if local_pairs > 0 else 0.0
                ),
                local_pair_count=int(local_pairs),
            )
        )
    return tuple(results)


def summarize_dataset_sro(
    structures: Sequence[Any],
    *,
    max_shells: int = 2,
    shell_gap_ratio: float = 1.18,
    q_max: int = 3,
    use_native: bool = True,
) -> DatasetSroSummary:
    """Compute and aggregate shell-resolved SRO across a sequence of structures."""
    evidences = tuple(
        analyze_structure_sro(
            structure,
            source_index=index,
            max_shells=max_shells,
            shell_gap_ratio=shell_gap_ratio,
            q_max=q_max,
            use_native=use_native,
        )
        for index, structure in enumerate(structures)
    )
    elements = tuple(
        sorted({symbol for item in evidences for symbol in item.elements})
    )
    spin_count = sum(1 for item in evidences if item.has_spins)
    return DatasetSroSummary(
        structure_count=len(evidences),
        spin_structure_count=spin_count,
        max_shells=int(max_shells),
        shell_gap_ratio=float(shell_gap_ratio),
        elements=elements,
        chemical_pairs=aggregate_chemical_sro_pairs(
            item.chemical_pairs for item in evidences
        ),
        magnetic_pairs=aggregate_magnetic_sro_pairs(
            item.magnetic_pairs for item in evidences
        ),
        chem_mag_coupling=aggregate_chem_mag_coupling(
            item.chem_mag_coupling for item in evidences
        ),
        structures=evidences,
    )


__all__ = [
    "ChemicalSroPair",
    "MagneticSroPair",
    "ChemMagCouplingBin",
    "StructureSroEvidence",
    "DatasetSroSummary",
    "analyze_arrays_sro",
    "analyze_structure_sro",
    "summarize_dataset_sro",
    "aggregate_chemical_sro_pairs",
    "aggregate_magnetic_sro_pairs",
    "aggregate_chem_mag_coupling",
]
