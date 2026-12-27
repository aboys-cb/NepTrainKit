"""Deterministic technical data-quality checks for training structures."""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from math import gcd
from time import perf_counter
from typing import Any

import numpy as np
from ase.data import covalent_radii
from scipy.spatial import cKDTree

from NepTrainKit.core.structure import Structure, atomic_numbers

from .neighbor_scan import (
    _NATIVE_NEIGHBOR_SUPPORTED,
    cutoff_neighbor_pairs_batch,
    find_short_distance_geometry_structure_indices,
    find_short_distance_structure_rows,
    periodic_cell_statuses,
)
from .result import (
    AuditBiasType,
    AuditConfidence,
    AuditDimension,
    AuditFindingKind,
    AuditSeverity,
    AuditSlice,
    AuditStatus,
    SliceMetric,
)


SHORT_DISTANCE_ANGSTROM = 0.5
PAIR_RMIN_CUTOFF_ANGSTROM = 4.2
NET_FORCE_IMBALANCE_THRESHOLD = 0.05
ENERGY_BASELINE_SPLIT_GAP_EV = 1.5
GEOMETRY_ROUND_DECIMALS = 8
SPIN_ROUND_DECIMALS = 4
LABEL_RTOL = 0.0
LABEL_ATOL = {
    "energy": 1.0e-5,
    "forces": 1.0e-5,
    "virial": 1.0e-4,
    "mforce": 1.0e-5,
}


def _pbc_flags(structure: Structure) -> tuple[np.ndarray, bool]:
    value = getattr(structure, "additional_fields", {}).get("pbc", "T T T")
    if isinstance(value, str):
        tokens = value.replace(",", " ").split()
        parsed: list[bool] = []
        for token in tokens:
            lowered = token.strip().lower()
            if lowered in {"t", "true", "1"}:
                parsed.append(True)
            elif lowered in {"f", "false", "0"}:
                parsed.append(False)
            else:
                return np.asarray([True, True, True]), False
        if len(parsed) == 1:
            parsed *= 3
        if len(parsed) != 3:
            return np.asarray([True, True, True]), False
        return np.asarray(parsed, dtype=bool), True
    try:
        array = np.asarray(value, dtype=bool).reshape(-1)
    except Exception:
        return np.asarray([True, True, True]), False
    if array.size == 1:
        array = np.repeat(array, 3)
    if array.size != 3:
        return np.asarray([True, True, True]), False
    return array.astype(bool, copy=False), True


def _known_elements(structure: Structure, atom_count: int) -> tuple[tuple[str, ...], bool]:
    try:
        elements = tuple(str(element) for element in structure.elements)
    except Exception:
        return (), False
    return elements, len(elements) == atom_count and all(element in atomic_numbers for element in elements)


def _label_arrays(
    structure: Structure,
    atom_count: int,
    *,
    skip_finite: set[str] | None = None,
) -> tuple[dict[str, np.ndarray], bool, bool]:
    labels: dict[str, np.ndarray] = {}
    shape_ok = True
    finite = True
    skipped = skip_finite or set()

    if bool(getattr(structure, "has_energy", False)):
        try:
            energy = np.asarray(structure.energy, dtype=np.float64)
            if energy.size != 1:
                shape_ok = False
            else:
                labels["energy"] = energy.reshape(1)
                if "energy" not in skipped:
                    finite = finite and bool(np.all(np.isfinite(energy)))
        except Exception:
            shape_ok = False

    if bool(getattr(structure, "has_forces", False)):
        try:
            forces = np.asarray(structure.forces, dtype=np.float64)
            if forces.shape != (atom_count, 3):
                shape_ok = False
            else:
                labels["forces"] = forces
                if "forces" not in skipped:
                    finite = finite and bool(np.all(np.isfinite(forces)))
        except Exception:
            shape_ok = False

    if bool(getattr(structure, "has_virial", False)):
        try:
            virial = np.asarray(structure.virial, dtype=np.float64)
            if virial.shape not in {(6,), (9,), (3, 3)}:
                shape_ok = False
            else:
                labels["virial"] = virial.reshape(-1)
                if "virial" not in skipped:
                    finite = finite and bool(np.all(np.isfinite(virial)))
        except Exception:
            shape_ok = False

    props = getattr(structure, "atomic_properties", None)
    if props is None:
        props = getattr(structure, "arrays", None)
    if isinstance(props, Mapping):
        raw_mf = props.get("force_mag") if "force_mag" in props else props.get("mforce")
        if raw_mf is not None:
            try:
                mf = np.asarray(raw_mf, dtype=np.float64)
                if mf.shape == (atom_count, 3) and bool(np.all(np.isfinite(mf))):
                    labels["mforce"] = mf
            except Exception:
                pass

    return labels, shape_ok, finite


def _validate_magnetic_fields(
    structure: Structure,
    atom_count: int,
) -> tuple[bool, bool]:
    """Validate optional ``spin``, ``mforce``, and ``force_mag`` arrays."""
    props = getattr(structure, "atomic_properties", None)
    if props is None:
        props = getattr(structure, "arrays", None)
    if not isinstance(props, Mapping):
        return True, True
    shape_ok = True
    finite = True
    for key in ("spin", "mforce", "force_mag"):
        if key not in props:
            continue
        try:
            raw = np.asarray(props[key])
        except Exception:
            shape_ok = False
            continue
        if not np.issubdtype(raw.dtype, np.number) or raw.shape != (atom_count, 3):
            shape_ok = False
            continue
        values = np.asarray(raw, dtype=np.float64)
        if not bool(np.all(np.isfinite(values))):
            finite = False
    return shape_ok, finite


def _reference_label_status(
    result_data: object | None,
    source_indices: Sequence[int],
) -> tuple[dict[str, set[int]], dict[str, set[int]]]:
    """Collect coverage and non-finite rows from materialized reference arrays."""
    covered: dict[str, set[int]] = defaultdict(set)
    nonfinite: dict[str, set[int]] = defaultdict(set)
    if result_data is None:
        return covered, nonfinite

    datasets: dict[str, object | None] = {}
    for label, attribute in (
        ("energy", "energy"),
        ("forces", "_force_vector_dataset"),
        ("virial", "virial"),
    ):
        try:
            datasets[label] = getattr(result_data, attribute, None)
        except Exception:
            datasets[label] = None
    expected_columns = {"energy": 1, "forces": 3, "virial": 6}
    scope = np.asarray(tuple(source_indices), dtype=np.int64)
    for label, dataset in datasets.items():
        if dataset is None:
            continue
        try:
            data = np.asarray(dataset.all_data)
            groups = np.asarray(dataset.group_array.all_data, dtype=np.int64).reshape(-1)
            reference = np.asarray(data[:, dataset.x_cols])
        except Exception:
            continue
        if reference.ndim == 1:
            reference = reference.reshape(-1, 1)
        if (
            reference.ndim != 2
            or reference.shape[0] != groups.size
            or reference.shape[1] != expected_columns[label]
        ):
            continue
        in_scope = np.isin(groups, scope)
        scoped_groups = groups[in_scope]
        if scoped_groups.size == 0:
            continue
        covered[label].update(int(index) for index in np.unique(scoped_groups))
        bad_rows = ~np.all(np.isfinite(reference[in_scope]), axis=1)
        if np.any(bad_rows):
            nonfinite[label].update(int(index) for index in np.unique(scoped_groups[bad_rows]))
    return covered, nonfinite


def _spin_state_key(structure: Structure, atom_count: int) -> tuple[bool, bytes]:
    """Return a canonical spin-state key when valid ``spin`` vectors are present."""
    props = getattr(structure, "atomic_properties", None)
    if props is None:
        props = getattr(structure, "arrays", None)
    if not isinstance(props, Mapping) or "spin" not in props:
        return False, b""
    try:
        spin = np.asarray(props["spin"], dtype=np.float64)
    except Exception:
        return False, b""
    if spin.shape != (atom_count, 3) or not bool(np.all(np.isfinite(spin))):
        return False, b""
    rounded_spin = np.round(spin, decimals=SPIN_ROUND_DECIMALS) + 0.0
    return True, rounded_spin.tobytes()


def _geometry_key(
    elements: tuple[str, ...],
    positions: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    spin_key: tuple[bool, bytes] = (False, b""),
) -> tuple[Any, ...]:
    rounded_positions = np.round(positions, decimals=GEOMETRY_ROUND_DECIMALS) + 0.0
    rounded_cell = np.round(cell, decimals=GEOMETRY_ROUND_DECIMALS) + 0.0
    return (
        elements,
        tuple(bool(item) for item in pbc),
        rounded_cell.tobytes(),
        rounded_positions.tobytes(),
        spin_key[0],
        spin_key[1],
    )


def _structure_tag(structure: Structure) -> str:
    additional = getattr(structure, "additional_fields", None)
    raw = getattr(structure, "tag", "")
    if not raw and isinstance(additional, Mapping):
        raw = additional.get("Config_type") or additional.get("config_type") or ""
    return str(raw).strip()


def _exact_formula_text(elements: Sequence[str]) -> str:
    counts = Counter(elements)
    if not counts:
        return "—"
    return "".join(
        f"{el}{'' if cnt == 1 else cnt}" for el, cnt in sorted(counts.items())
    )


def _analyze_conflicting_group(
    group: Sequence[int],
    labels_by_index: Mapping[int, Mapping[str, np.ndarray]],
    *,
    atom_counts_by_index: Mapping[int, int] | None = None,
    tags_by_index: Mapping[int, str] | None = None,
    formulas_by_index: Mapping[int, str] | None = None,
) -> tuple[set[int], dict[str, object] | None]:
    ordered = tuple(sorted(int(index) for index in group))
    conflicts: set[int] = set()
    conflicting_fields: list[str] = []
    field_deltas: dict[str, float] = {}

    for label in ("energy", "forces", "virial", "mforce"):
        available = [index for index in ordered if label in labels_by_index.get(index, {})]
        if len(available) < 2:
            continue
        reference = labels_by_index[available[0]][label]
        if not np.all(np.isfinite(reference)):
            continue
        comparable = [
            index
            for index in available
            if labels_by_index[index][label].shape == reference.shape
            and bool(np.all(np.isfinite(labels_by_index[index][label])))
        ]
        if len(comparable) < 2:
            continue
        stacked = np.stack([labels_by_index[index][label] for index in comparable], axis=0)
        spread = float(np.max(np.max(stacked, axis=0) - np.min(stacked, axis=0)))
        if spread > LABEL_ATOL[label]:
            conflicts.update(comparable)
            conflicting_fields.append(label)
            field_deltas[label] = spread

    if not conflicts:
        return set(), None

    first_idx = ordered[0]
    atom_count = int((atom_counts_by_index or {}).get(first_idx, 0) or 0)
    formula = str((formulas_by_index or {}).get(first_idx, "—") or "—")
    unique_tags: list[str] = []
    seen_tags: set[str] = set()
    for idx in sorted(conflicts):
        tag = str((tags_by_index or {}).get(idx, "") or "")
        if tag not in seen_tags:
            seen_tags.add(tag)
            unique_tags.append(tag)
    delta_e_ev = field_deltas.get("energy")
    delta_e_mev_per_atom = (
        round(delta_e_ev / float(max(1, atom_count)) * 1000.0, 4)
        if delta_e_ev is not None
        else None
    )
    detail: dict[str, object] = {
        "indices": tuple(sorted(conflicts)),
        "formula": formula,
        "atom_count": atom_count,
        "config_types": tuple(unique_tags),
        "fields": tuple(conflicting_fields),
        "delta_e_mev_per_atom": delta_e_mev_per_atom,
        "delta_e_ev": round(delta_e_ev, 6) if delta_e_ev is not None else None,
        "delta_f_max": round(field_deltas["forces"], 5) if "forces" in field_deltas else None,
        "delta_v_max": round(field_deltas["virial"], 5) if "virial" in field_deltas else None,
        "delta_mf_max": round(field_deltas["mforce"], 5) if "mforce" in field_deltas else None,
    }
    return conflicts, detail


def _conflicting_label_indices(
    group: Sequence[int],
    labels_by_index: Mapping[int, Mapping[str, np.ndarray]],
) -> set[int]:
    conflicts, _ = _analyze_conflicting_group(group, labels_by_index)
    return conflicts


def _compute_short_distance_frame_details(
    short_indices: set[int],
    source_indices: Sequence[int],
    elements_list: Sequence[tuple[str, ...]],
    positions_list: Sequence[np.ndarray],
    cells_list: Sequence[np.ndarray],
    pbc_list: Sequence[np.ndarray],
    cell_statuses: Sequence[int],
    tags_by_index: Mapping[int, str],
    formulas_by_index: Mapping[int, str],
) -> tuple[dict[str, object], ...]:
    if not short_indices:
        return ()
    row_by_sid = {int(sid): row for row, sid in enumerate(source_indices)}
    target_rows = [row_by_sid[sid] for sid in sorted(short_indices) if sid in row_by_sid]
    if not target_rows:
        return ()
    cutoff = float(SHORT_DISTANCE_ANGSTROM) + 0.05
    rmin_by_sid: dict[int, tuple[float, str]] = {}

    native_rows = [
        row for row in target_rows if (int(cell_statuses[row]) & int(_NATIVE_NEIGHBOR_SUPPORTED)) != 0
    ]
    fallback_rows = [
        row for row in target_rows if (int(cell_statuses[row]) & int(_NATIVE_NEIGHBOR_SUPPORTED)) == 0
    ]
    if native_rows:
        try:
            offsets, centers, neighbors, dists = cutoff_neighbor_pairs_batch(
                [positions_list[r] for r in native_rows],
                [cells_list[r] for r in native_rows],
                [pbc_list[r] for r in native_rows],
                cutoff,
            )
            for local_i, row in enumerate(native_rows):
                s0 = int(offsets[local_i])
                s1 = int(offsets[local_i + 1])
                if s1 <= s0:
                    continue
                d_slice = dists[s0:s1]
                valid = d_slice > 1.0e-12
                if not np.any(valid):
                    continue
                rel = int(np.argmin(np.where(valid, d_slice, np.inf)))
                c_i = int(centers[s0 + rel])
                n_i = int(neighbors[s0 + rel])
                els = elements_list[row]
                ea, eb = sorted((els[c_i], els[n_i]))
                rmin_by_sid[int(source_indices[row])] = (float(d_slice[rel]), f"{ea}-{eb}")
        except Exception:
            fallback_rows.extend(native_rows)

    for row in fallback_rows:
        pos = positions_list[row]
        if pos.shape[0] < 2:
            continue
        pbc = pbc_list[row]
        cell = cells_list[row]
        els = elements_list[row]
        best_d: float | None = None
        best_pair = "—"
        if not np.any(pbc):
            tree = cKDTree(pos)
            pairs = list(tree.query_pairs(cutoff))
            for i, j in pairs:
                d_val = float(np.linalg.norm(pos[j] - pos[i]))
                if best_d is None or d_val < best_d:
                    best_d = d_val
                    ea, eb = sorted((els[i], els[j]))
                    best_pair = f"{ea}-{eb}"
        else:
            off_diag = cell - np.diag(np.diag(cell))
            if np.all(pbc) and np.all(np.diag(cell) > 0.0) and np.allclose(off_diag, 0.0, atol=1e-12):
                lengths = np.diag(cell)
                wrapped = np.mod(pos, lengths)
                tree = cKDTree(wrapped, boxsize=lengths)
                for i, j in tree.query_pairs(cutoff):
                    delta = wrapped[j] - wrapped[i]
                    delta -= np.round(delta / lengths) * lengths
                    d_val = float(np.linalg.norm(delta))
                    if best_d is None or d_val < best_d:
                        best_d = d_val
                        ea, eb = sorted((els[i], els[j]))
                        best_pair = f"{ea}-{eb}"
        if best_d is not None:
            rmin_by_sid[int(source_indices[row])] = (best_d, best_pair)

    rows: list[dict[str, object]] = []
    for sid in sorted(short_indices):
        rmin_info = rmin_by_sid.get(int(sid))
        rows.append(
            {
                "index": int(sid),
                "config_type": tags_by_index.get(int(sid), ""),
                "formula": formulas_by_index.get(int(sid), "—"),
                "r_min": round(rmin_info[0], 4) if rmin_info is not None else None,
                "pair": rmin_info[1] if rmin_info is not None else "—",
            }
        )
    rows.sort(key=lambda item: (item["r_min"] is None, item["r_min"] if item["r_min"] is not None else 99.0, int(item["index"])))
    return tuple(rows[:100])


def _reduced_formula_key(elements: tuple[str, ...]) -> tuple[tuple[str, int], ...]:
    counts = Counter(elements)
    if not counts:
        return ()
    divisor = 0
    for count in counts.values():
        divisor = gcd(divisor, int(count))
    divisor = max(1, divisor)
    return tuple((el, int(cnt) // divisor) for el, cnt in sorted(counts.items()))


def _formula_text(key: tuple[tuple[str, int], ...]) -> str:
    return "".join(f"{el}{'' if cnt == 1 else cnt}" for el, cnt in key) or "—"


def _build_1d_histogram_plot(
    *,
    plot_id: str,
    title: str,
    x_label: str,
    y_label: str,
    values: Sequence[float],
    source_indices: Sequence[int],
    highlight_indices: set[int] | None = None,
    bins: int = 24,
    value_range: tuple[float, float] | None = None,
) -> dict[str, Any] | None:
    arr = np.asarray(values, dtype=np.float64)
    sids = np.asarray(source_indices, dtype=np.int64)
    valid = np.isfinite(arr)
    if not np.any(valid):
        return None
    arr = arr[valid]
    sids = sids[valid]
    lo = float(value_range[0]) if value_range is not None else float(np.min(arr))
    hi = float(value_range[1]) if value_range is not None else float(np.max(arr))
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return None
    if hi <= lo:
        pad = max(abs(lo) * 0.05, 0.1)
        lo -= pad
        hi += pad
    n_bins = max(4, min(int(bins), max(4, int(np.unique(arr).size) + 2)))
    edges = np.linspace(lo, hi, n_bins + 1, dtype=np.float64)
    bin_idx = np.clip(np.searchsorted(edges, arr, side="right") - 1, 0, n_bins - 1)
    counts = np.bincount(bin_idx, minlength=n_bins).astype(int)
    bin_groups: list[tuple[int, ...]] = []
    highlighted: list[int] = []
    hl_set = highlight_indices or set()
    for b in range(n_bins):
        members = np.unique(sids[bin_idx == b]).tolist()
        bin_groups.append(tuple(int(m) for m in members))
        if hl_set and any(int(m) in hl_set for m in members):
            highlighted.append(b)
    return {
        "id": plot_id,
        "kind": "histogram",
        "title": title,
        "x_label": x_label,
        "y_label": y_label,
        "series": (
            {
                "id": plot_id,
                "label": x_label,
                "bin_edges": tuple(round(float(e), 6) for e in edges.tolist()),
                "counts": tuple(int(c) for c in counts.tolist()),
                "structure_indices": tuple(bin_groups),
                "highlighted_bins": tuple(highlighted),
            },
        ),
    }


def _compute_pair_r_min_summary(
    source_indices: Sequence[int],
    elements_list: Sequence[tuple[str, ...]],
    positions_list: Sequence[np.ndarray],
    cells_list: Sequence[np.ndarray],
    pbc_list: Sequence[np.ndarray],
    cell_statuses: Sequence[int],
    *,
    cutoff: float = PAIR_RMIN_CUTOFF_ANGSTROM,
) -> tuple[dict[str, object], dict[str, Any] | None]:
    """Compute model-free shortest interatomic distance ``r_min`` per element pair."""
    if not source_indices:
        return {"elements": (), "pairs": {}, "cutoff": float(cutoff)}, None

    all_elements = sorted({el for els in elements_list for el in els})
    pair_rmin: dict[tuple[str, str], float] = {}
    pair_min_frame: dict[tuple[str, str], int] = {}
    pair_counts: dict[tuple[str, str], int] = defaultdict(int)

    n_bins = 24
    hist_lo = 0.4
    hist_hi = float(cutoff)
    hist_edges = np.linspace(hist_lo, hist_hi, n_bins + 1, dtype=np.float64)
    hist_counts = np.zeros(n_bins, dtype=np.int64)
    hist_frames: list[set[int]] = [set() for _ in range(n_bins)]

    def _record_pairs(
        frame_sid: int,
        els: tuple[str, ...],
        centers: np.ndarray,
        neighbors: np.ndarray,
        dists: np.ndarray,
    ) -> None:
        if dists.size == 0:
            return
        # Keep undirected distinct distances (center <= neighbor when image dist > 0)
        keep = (dists > 1.0e-8) & (dists <= cutoff) & (centers <= neighbors)
        if not np.any(keep):
            return
        c_arr = centers[keep]
        n_arr = neighbors[keep]
        d_arr = dists[keep]
        # Histogram accumulation
        b_idx = np.clip(np.searchsorted(hist_edges, d_arr, side="right") - 1, 0, n_bins - 1)
        bc = np.bincount(b_idx, minlength=n_bins)
        hist_counts[:] += bc
        for b in np.flatnonzero(bc).tolist():
            hist_frames[b].add(frame_sid)
        # Per-element-pair r_min & count
        el_idx = {el: i for i, el in enumerate(all_elements)}
        n_el = len(all_elements)
        atom_type = np.fromiter((el_idx[e] for e in els), dtype=np.int32, count=len(els))
        t1 = atom_type[c_arr]
        t2 = atom_type[n_arr]
        lo_t = np.minimum(t1, t2)
        hi_t = np.maximum(t1, t2)
        codes = lo_t * n_el + hi_t
        for code in np.unique(codes).tolist():
            mask = codes == code
            ea = all_elements[code // n_el]
            eb = all_elements[code % n_el]
            pkey = (ea, eb)
            d_min = float(np.min(d_arr[mask]))
            pair_counts[pkey] += int(np.count_nonzero(mask))
            prev = pair_rmin.get(pkey)
            if prev is None or d_min < prev:
                pair_rmin[pkey] = d_min
                pair_min_frame[pkey] = frame_sid

    # Batch native-supported periodic cells for millisecond throughput
    native_rows = [
        row for row, status in enumerate(cell_statuses)
        if (int(status) & int(_NATIVE_NEIGHBOR_SUPPORTED)) != 0 and positions_list[row].shape[0] >= 1
    ]
    fallback_rows = [
        row for row, status in enumerate(cell_statuses)
        if (int(status) & int(_NATIVE_NEIGHBOR_SUPPORTED)) == 0 and positions_list[row].shape[0] >= 2
    ]

    # Cap dense scan cleanly on huge datasets (> 4000 frames) by striding evenly while keeping exact small/medium sets
    stride = max(1, len(native_rows) // 4000) if len(native_rows) > 4000 else 1
    sampled_native = native_rows[::stride]

    batch_size = 512
    for start in range(0, len(sampled_native), batch_size):
        chunk = sampled_native[start : start + batch_size]
        try:
            offsets, centers, neighbors, dists = cutoff_neighbor_pairs_batch(
                [positions_list[r] for r in chunk],
                [cells_list[r] for r in chunk],
                [pbc_list[r] for r in chunk],
                float(cutoff),
            )
            for local_i, row in enumerate(chunk):
                s0 = int(offsets[local_i])
                s1 = int(offsets[local_i + 1])
                if s1 > s0:
                    _record_pairs(
                        int(source_indices[row]),
                        elements_list[row],
                        centers[s0:s1],
                        neighbors[s0:s1],
                        dists[s0:s1],
                    )
        except Exception:
            fallback_rows.extend(chunk)

    for row in fallback_rows[:2000]:
        pos = positions_list[row]
        if pos.shape[0] < 2:
            continue
        pbc = pbc_list[row]
        cell = cells_list[row]
        if not np.any(pbc):
            tree = cKDTree(pos)
            pairs = np.asarray(list(tree.query_pairs(float(cutoff))), dtype=np.int64)
            if pairs.size:
                c_i = pairs[:, 0]
                n_i = pairs[:, 1]
                d_v = np.linalg.norm(pos[n_i] - pos[c_i], axis=1)
                _record_pairs(int(source_indices[row]), elements_list[row], c_i, n_i, d_v)
        else:
            off_diag = cell - np.diag(np.diag(cell))
            if np.all(pbc) and np.all(np.diag(cell) > 0.0) and np.allclose(off_diag, 0.0, atol=1e-12):
                lengths = np.diag(cell)
                wrapped = np.mod(pos, lengths)
                tree = cKDTree(wrapped, boxsize=lengths)
                pairs = np.asarray(list(tree.query_pairs(float(cutoff))), dtype=np.int64)
                if pairs.size:
                    c_i = pairs[:, 0]
                    n_i = pairs[:, 1]
                    delta = wrapped[n_i] - wrapped[c_i]
                    delta -= np.round(delta / lengths) * lengths
                    d_v = np.linalg.norm(delta, axis=1)
                    _record_pairs(int(source_indices[row]), elements_list[row], c_i, n_i, d_v)

    pairs_payload: dict[str, dict[str, object]] = {}
    for (ea, eb), r_val in sorted(pair_rmin.items()):
        za = int(atomic_numbers.get(ea, 0) or 0)
        zb = int(atomic_numbers.get(eb, 0) or 0)
        rc_a = float(covalent_radii[za]) if 0 < za < len(covalent_radii) else 1.2
        rc_b = float(covalent_radii[zb]) if 0 < zb < len(covalent_radii) else 1.2
        cov_sum = max(0.5, rc_a + rc_b)
        pairs_payload[f"{ea}-{eb}"] = {
            "first": ea,
            "second": eb,
            "r_min": round(float(r_val), 4),
            "min_frame_index": int(pair_min_frame[(ea, eb)]),
            "pair_count": int(pair_counts[(ea, eb)]),
            "covalent_sum": round(cov_sum, 4),
            "collision_ratio": round(float(r_val) / cov_sum, 4),
        }

    hist_plot = None
    if int(np.sum(hist_counts)) > 0:
        # Highlight repulsion-wall bins below 1.2 Å as visual warning cue
        hl_bins = tuple(b for b in range(n_bins) if hist_edges[b + 1] <= 1.25 and hist_counts[b] > 0)
        hist_plot = {
            "id": "data_quality:pair_r_min_hist",
            "kind": "histogram",
            "title": "Short-range interatomic pair distances",
            "x_label": "Pair distance (Å)",
            "y_label": "Pair occurrences",
            "series": (
                {
                    "id": "pair_r_min_hist",
                    "label": "Pair distance (Å)",
                    "bin_edges": tuple(round(float(e), 4) for e in hist_edges.tolist()),
                    "counts": tuple(int(c) for c in hist_counts.tolist()),
                    "structure_indices": tuple(tuple(sorted(s)) for s in hist_frames),
                    "highlighted_bins": hl_bins,
                },
            ),
        }

    return (
        {
            "elements": tuple(all_elements),
            "pairs": pairs_payload,
            "cutoff": float(cutoff),
            "sampled_stride": int(stride),
        },
        hist_plot,
    )


def _detect_energy_baseline_splits(
    formula_energies: Mapping[tuple[tuple[str, int], ...], list[tuple[int, float]]],
) -> tuple[set[int], list[dict[str, object]], dict[str, Any] | None]:
    """Flag same-stoichiometry energy gaps >= 1.5 eV/atom (mixed ENCUT / pseudopotential baselines)."""
    flagged: set[int] = set()
    details: list[dict[str, object]] = []
    worst_plot_inputs: tuple[str, list[float], list[int], set[int], float] | None = None

    for fkey, entries in formula_energies.items():
        if len(entries) < 6:
            continue
        sorted_entries = sorted(entries, key=lambda item: item[1])
        vals = np.asarray([e for _, e in sorted_entries], dtype=np.float64)
        sids = [sid for sid, _ in sorted_entries]
        diffs = np.diff(vals)
        if diffs.size == 0:
            continue
        max_i = int(np.argmax(diffs))
        gap = float(diffs[max_i])
        if gap < ENERGY_BASELINE_SPLIT_GAP_EV:
            continue
        left_count = max_i + 1
        right_count = len(sorted_entries) - left_count
        if min(left_count, right_count) < 2 and gap < 2.5:
            continue
        # Flag the smaller side (or higher-energy side on exact tie)
        if left_count < right_count:
            minor_sids = set(sids[:left_count])
            main_med = float(np.median(vals[left_count:]))
            split_med = float(np.median(vals[:left_count]))
        else:
            minor_sids = set(sids[left_count:])
            main_med = float(np.median(vals[:left_count]))
            split_med = float(np.median(vals[left_count:]))
        flagged.update(minor_sids)
        fname = _formula_text(fkey)
        details.append(
            {
                "formula": fname,
                "gap_ev": round(gap, 4),
                "main_median": round(main_med, 4),
                "split_median": round(split_med, 4),
                "split_count": len(minor_sids),
                "total_count": len(sorted_entries),
                "split_indices": tuple(sorted(int(s) for s in minor_sids)),
            }
        )
        if worst_plot_inputs is None or gap > worst_plot_inputs[4]:
            worst_plot_inputs = (fname, vals.tolist(), sids, minor_sids, gap)

    plot = None
    if worst_plot_inputs is not None:
        fname, vals_list, sids_list, minor_set, gap_val = worst_plot_inputs
        plot = _build_1d_histogram_plot(
            plot_id="data_quality:energy_baseline_split",
            title=f"Energy baseline split in {fname} (gap {gap_val:.2f} eV/atom)",
            x_label="Energy per atom (eV/atom)",
            y_label="Structures",
            values=vals_list,
            source_indices=sids_list,
            highlight_indices=minor_set,
            bins=24,
        )
    return flagged, details, plot


def _finding_slice(
    *,
    id: str,
    title: str,
    indices: set[int],
    observed: str,
    interpretation: str,
    rule: str,
    limit: str,
    kind: AuditFindingKind = AuditFindingKind.BLOCKER,
    bias_type: AuditBiasType = AuditBiasType.RISK_CONCENTRATION,
) -> AuditSlice:
    ordered = tuple(sorted(indices))
    return AuditSlice(
        id=id,
        title=title,
        dimension_id="data_quality",
        severity=AuditSeverity.HIGH if kind == AuditFindingKind.BLOCKER else AuditSeverity.INFO,
        bias_type=bias_type,
        structure_indices=ordered,
        observed=observed,
        interpretation=interpretation,
        limit=limit,
        metrics=(SliceMetric("affected_structures", len(ordered), "structures"),),
        finding_kind=kind,
        rule=rule,
        confidence=AuditConfidence.DIRECT,
    )


def audit_data_quality(
    indexed_structures: Sequence[tuple[int, Structure]],
    *,
    result_data: object | None = None,
) -> tuple[AuditDimension, tuple[AuditSlice, ...], dict[str, object]]:
    """Check technical data contracts without inferring target coverage."""
    if not indexed_structures:
        return (
            AuditDimension(
                "data_quality",
                "Data quality",
                AuditStatus.UNAVAILABLE,
                "No structures are loaded.",
            ),
            (),
            {"blocker_count": 0, "review_count": 0},
        )

    audit_started = perf_counter()
    timings_ms: dict[str, float] = {}
    issues: dict[str, set[int]] = defaultdict(set)
    issue_frame_notes: dict[str, dict[int, str]] = defaultdict(dict)
    geometry_groups: dict[tuple[Any, ...], list[int]] = defaultdict(list)
    labels_by_index: dict[int, Mapping[str, np.ndarray]] = {}
    atom_counts_by_index: dict[int, int] = {}
    tags_by_index: dict[int, str] = {}
    formulas_by_index: dict[int, str] = {}
    geometry_source_indices: list[int] = []
    geometry_elements: list[tuple[str, ...]] = []
    geometry_positions: list[np.ndarray] = []
    geometry_cells: list[np.ndarray] = []
    geometry_pbc: list[np.ndarray] = []
    geometry_cell_statuses: list[int] = []
    formula_energies: dict[tuple[tuple[str, int], ...], list[tuple[int, float]]] = defaultdict(list)
    net_force_records: list[tuple[int, float]] = []
    spin_active_frames: set[int] = set()
    mforce_present_frames: set[int] = set()
    source_indices = [source_index for source_index, _ in indexed_structures]
    stage_started = perf_counter()
    label_coverage, batch_nonfinite = _reference_label_status(result_data, source_indices)
    timings_ms["reference_label_arrays"] = (perf_counter() - stage_started) * 1000.0

    stage_started = perf_counter()
    prepared_geometry: list[tuple[int, Structure, np.ndarray, bool, np.ndarray, np.ndarray, bool]] = []
    for source_index, structure in indexed_structures:
        try:
            positions = np.asarray(structure.atomic_properties.get("pos"), dtype=np.float64)
        except Exception:
            positions = np.empty((0, 3), dtype=np.float64)
        position_shape_ok = positions.ndim == 2 and positions.shape[1:] == (3,)
        try:
            cell = np.asarray(structure.lattice, dtype=np.float64)
        except Exception:
            cell = np.empty((0, 0), dtype=np.float64)
        pbc, pbc_ok = _pbc_flags(structure)
        prepared_geometry.append(
            (source_index, structure, positions, position_shape_ok, cell, pbc, pbc_ok)
        )
    timings_ms["geometry_array_prepare"] = (perf_counter() - stage_started) * 1000.0

    stage_started = perf_counter()
    cell_status = periodic_cell_statuses(
        [item[4] for item in prepared_geometry],
        [item[5] for item in prepared_geometry],
    )
    timings_ms["cell_validation"] = (perf_counter() - stage_started) * 1000.0

    stage_started = perf_counter()
    for prepared_row, prepared in enumerate(prepared_geometry):
        source_index, structure, positions, position_shape_ok, cell, pbc, pbc_ok = prepared
        atom_count = int(positions.shape[0]) if position_shape_ok else 0
        atom_counts_by_index[source_index] = atom_count
        tags_by_index[source_index] = _structure_tag(structure)
        geometry_finite = bool(
            position_shape_ok
            and np.all(np.isfinite(positions))
            and np.all(np.isfinite(cell))
        )
        cell_ok = bool(cell_status[prepared_row] & 1)

        if not geometry_finite:
            issues["nonfinite_geometry"].add(source_index)
            issue_frame_notes["nonfinite_geometry"][source_index] = (
                "positions" if not (position_shape_ok and np.all(np.isfinite(positions))) else "cell"
            )
        if atom_count <= 0:
            issues["empty_structure"].add(source_index)
            issue_frame_notes["empty_structure"][source_index] = "0 atoms"
        if not pbc_ok:
            issues["invalid_pbc"].add(source_index)
            issue_frame_notes["invalid_pbc"][source_index] = str(
                getattr(structure, "additional_fields", {}).get("pbc", "")
            )
        if not cell_ok:
            issues["invalid_cell"].add(source_index)
            issue_frame_notes["invalid_cell"][source_index] = "degenerate / non-finite lattice"

        elements, elements_ok = _known_elements(structure, atom_count)
        formulas_by_index[source_index] = _exact_formula_text(elements) if elements else "—"
        if not elements_ok:
            issues["unknown_elements"].add(source_index)
            bad_syms = sorted({el for el in elements if el not in atomic_numbers})
            issue_frame_notes["unknown_elements"][source_index] = (
                ", ".join(bad_syms[:6]) if bad_syms else "symbol/position count mismatch"
            )

        finite_from_batch = {
            label
            for label, covered_indices in label_coverage.items()
            if source_index in covered_indices
        }
        labels, label_shape_ok, labels_finite = _label_arrays(
            structure,
            atom_count,
            skip_finite=finite_from_batch,
        )
        mag_shape_ok, mag_finite = _validate_magnetic_fields(structure, atom_count)
        labels_by_index[source_index] = labels
        if not label_shape_ok or not mag_shape_ok:
            issues["invalid_label_shape"].add(source_index)
            bad_shape_fields: list[str] = []
            if not label_shape_ok:
                bad_shape_fields.append("energy/forces/virial")
            if not mag_shape_ok:
                bad_shape_fields.append("spin/mforce")
            issue_frame_notes["invalid_label_shape"][source_index] = ", ".join(bad_shape_fields)
        batch_has_nonfinite = any(
            label in labels and source_index in batch_nonfinite.get(label, ())
            for label in finite_from_batch
        )
        if not labels_finite or not mag_finite or batch_has_nonfinite:
            issues["nonfinite_labels"].add(source_index)
            bad_nf_fields: list[str] = []
            for lbl in ("energy", "forces", "virial", "mforce"):
                arr = labels.get(lbl)
                if arr is not None and (
                    not bool(np.all(np.isfinite(arr)))
                    or source_index in batch_nonfinite.get(lbl, ())
                ):
                    bad_nf_fields.append(lbl)
            if not mag_finite and "mforce" not in bad_nf_fields:
                bad_nf_fields.append("spin/mforce")
            issue_frame_notes["nonfinite_labels"][source_index] = (
                ", ".join(bad_nf_fields) if bad_nf_fields else "NaN/Inf"
            )

        # Track net force imbalance |ΣF| > threshold (catches unconverged DFT / fixed-atom drift)
        if atom_count >= 2 and "forces" in labels and labels_finite and not batch_has_nonfinite:
            f_arr = labels["forces"]
            if f_arr.shape == (atom_count, 3) and np.all(np.isfinite(f_arr)):
                net_f = float(np.linalg.norm(np.sum(f_arr, axis=0)))
                net_force_records.append((source_index, net_f))
                if net_f > NET_FORCE_IMBALANCE_THRESHOLD:
                    issues["net_force_imbalance"].add(source_index)

        # Track spin & magnetic force coverage across frames (excluding malformed/nonfinite mforce frames)
        props = getattr(structure, "atomic_properties", None)
        if isinstance(props, Mapping):
            has_mf_key = ("force_mag" in props) or ("mforce" in props)
            raw_spin = props.get("spin")
            if raw_spin is not None:
                try:
                    sp = np.asarray(raw_spin, dtype=np.float64)
                    if sp.shape == (atom_count, 3) and np.all(np.isfinite(sp)):
                        if np.any(np.linalg.norm(sp, axis=1) > 1.0e-4):
                            spin_active_frames.add(source_index)
                except Exception:
                    pass
            if has_mf_key:
                raw_mf = props.get("force_mag") if "force_mag" in props else props.get("mforce")
                try:
                    mf = np.asarray(raw_mf, dtype=np.float64)
                    if mf.shape == (atom_count, 3) and np.all(np.isfinite(mf)):
                        mforce_present_frames.add(source_index)
                except Exception:
                    pass
                # Do not double-report malformed/nonfinite mforce frames as "missing"
                spin_active_frames.discard(source_index)

        # Collect finite per-atom energies by exact stoichiometry for baseline-split detection
        if elements_ok and atom_count > 0 and "energy" in labels and labels_finite and not batch_has_nonfinite:
            e_per_atom = float(labels["energy"].reshape(-1)[0]) / float(atom_count)
            if np.isfinite(e_per_atom):
                formula_energies[_reduced_formula_key(elements)].append((source_index, e_per_atom))

        geometry_ok = (
            geometry_finite
            and cell_ok
            and pbc_ok
            and elements_ok
        )
        if not geometry_ok:
            continue
        geometry_source_indices.append(source_index)
        geometry_elements.append(elements)
        geometry_positions.append(positions)
        geometry_cells.append(cell)
        geometry_pbc.append(pbc)
        geometry_cell_statuses.append(int(cell_status[prepared_row]))
        spin_key = _spin_state_key(structure, atom_count)
        geometry_groups[
            _geometry_key(elements, positions, cell, pbc, spin_key)
        ].append(source_index)
    timings_ms["structure_contracts"] = (perf_counter() - stage_started) * 1000.0

    stage_started = perf_counter()
    try:
        structure_data = getattr(result_data, "structure", None)
        geometry_snapshot = getattr(structure_data, "geometry_snapshot", None)
        if callable(geometry_snapshot) and len(geometry_source_indices) == len(indexed_structures):
            geometry = geometry_snapshot(geometry_source_indices)
            issues["short_distance"].update(
                find_short_distance_geometry_structure_indices(
                    geometry,
                    SHORT_DISTANCE_ANGSTROM,
                )
            )
        else:
            short_distance_rows = find_short_distance_structure_rows(
                geometry_positions,
                geometry_cells,
                geometry_pbc,
                SHORT_DISTANCE_ANGSTROM,
            )
            issues["short_distance"].update(
                geometry_source_indices[row] for row in short_distance_rows
            )
    except Exception:
        issues["short_distance_unavailable"].update(geometry_source_indices)
    timings_ms["minimum_distance_scan"] = (perf_counter() - stage_started) * 1000.0

    stage_started = perf_counter()
    pair_r_min_summary, pair_r_min_plot = _compute_pair_r_min_summary(
        geometry_source_indices,
        geometry_elements,
        geometry_positions,
        geometry_cells,
        geometry_pbc,
        geometry_cell_statuses,
    )
    timings_ms["pair_r_min"] = (perf_counter() - stage_started) * 1000.0

    stage_started = perf_counter()
    baseline_split_indices, baseline_split_details, baseline_split_plot = (
        _detect_energy_baseline_splits(formula_energies)
    )
    timings_ms["energy_baseline_split"] = (perf_counter() - stage_started) * 1000.0

    stage_started = perf_counter()
    duplicate_groups = [group for group in geometry_groups.values() if len(group) > 1]
    duplicate_indices = {index for group in duplicate_groups for index in group}
    conflict_indices: set[int] = set()
    label_conflict_groups: list[dict[str, object]] = []
    clean_duplicate_groups: list[list[int]] = []
    for group in duplicate_groups:
        group_conflicts, conflict_detail = _analyze_conflicting_group(
            group,
            labels_by_index,
            atom_counts_by_index=atom_counts_by_index,
            tags_by_index=tags_by_index,
            formulas_by_index=formulas_by_index,
        )
        if group_conflicts and conflict_detail is not None:
            conflict_indices.update(group_conflicts)
            label_conflict_groups.append(conflict_detail)
        else:
            clean_duplicate_groups.append(group)

    label_conflict_groups.sort(
        key=lambda item: (
            float(item.get("delta_e_mev_per_atom") or 0.0),
            float(item.get("delta_f_max") or 0.0),
            float(item.get("delta_mf_max") or 0.0),
            float(item.get("delta_v_max") or 0.0),
            len(item.get("indices", ())),
        ),
        reverse=True,
    )
    conflict_field_counts: dict[str, int] = {}
    for item in label_conflict_groups:
        for field in item.get("fields", ()):
            conflict_field_counts[str(field)] = conflict_field_counts.get(str(field), 0) + 1
    label_conflict_summary: dict[str, object] = {
        "group_count": len(label_conflict_groups),
        "frame_count": len(conflict_indices),
        "cross_tag_group_count": sum(
            1 for item in label_conflict_groups if len(item.get("config_types", ())) > 1
        ),
        "field_counts": conflict_field_counts,
        "max_delta_e_mev_per_atom": max(
            (float(item["delta_e_mev_per_atom"]) for item in label_conflict_groups if item.get("delta_e_mev_per_atom") is not None),
            default=None,
        ),
        "max_delta_f": max(
            (float(item["delta_f_max"]) for item in label_conflict_groups if item.get("delta_f_max") is not None),
            default=None,
        ),
        "max_delta_v": max(
            (float(item["delta_v_max"]) for item in label_conflict_groups if item.get("delta_v_max") is not None),
            default=None,
        ),
        "max_delta_mf": max(
            (float(item["delta_mf_max"]) for item in label_conflict_groups if item.get("delta_mf_max") is not None),
            default=None,
        ),
    }

    short_distance_rows = _compute_short_distance_frame_details(
        issues.get("short_distance", set()),
        geometry_source_indices,
        geometry_elements,
        geometry_positions,
        geometry_cells,
        geometry_pbc,
        geometry_cell_statuses,
        tags_by_index,
        formulas_by_index,
    )
    timings_ms["duplicate_conflicts"] = (perf_counter() - stage_started) * 1000.0

    stage_started = perf_counter()
    slices: list[AuditSlice] = []
    definitions = (
        (
            "empty_structure",
            "Empty structures",
            "the structure contains no atoms",
            "A zero-atom frame cannot provide an atomic training example.",
            "Every structure in the training scope must contain at least one atom.",
            "This check does not impose a minimum cell size or composition.",
        ),
        (
            "nonfinite_geometry",
            "Non-finite geometry values",
            "position or cell arrays contain NaN/Inf or have an invalid position shape",
            "Training and neighbor calculations cannot safely consume non-finite geometry.",
            "Positions must have shape (N, 3), and positions/cell values must be finite.",
            "This check does not judge whether a finite geometry is physically meaningful.",
        ),
        (
            "invalid_pbc",
            "Invalid periodic-boundary metadata",
            "the pbc field cannot be interpreted as three boolean directions",
            "Periodic geometry operations need an unambiguous pbc definition.",
            "pbc must contain one or three boolean-like values (T/F, true/false, or 1/0).",
            "Missing pbc uses the existing NepTrainKit default and is not flagged.",
        ),
        (
            "invalid_cell",
            "Invalid periodic cell",
            "periodic lattice vectors are non-finite, zero length, or linearly dependent",
            "Minimum-image geometry is undefined for the declared periodic directions.",
            "Periodic lattice vectors must be finite, non-zero, and linearly independent.",
            "Non-periodic directions are not required to span a 3D volume.",
        ),
        (
            "unknown_elements",
            "Invalid element information",
            "element symbols are unknown or do not match the atom count",
            "A training backend cannot map these atoms to a valid element type.",
            "Every atom must have one chemical symbol recognized by NepTrainKit.",
            "This does not check whether the model itself supports the valid elements.",
        ),
        (
            "invalid_label_shape",
            "Invalid label shape",
            "energy, force, or virial labels do not match their required shape",
            "Mismatched labels can be assigned to the wrong atoms or rejected by training.",
            "Energy is scalar, forces are (N, 3), and virial/stress has 6 or 9 components.",
            "Missing labels are handled separately and are not automatically invalid.",
        ),
        (
            "nonfinite_labels",
            "Non-finite label values",
            "energy, force, or virial labels contain NaN/Inf",
            "Non-finite targets make common training losses non-finite.",
            "All present energy, force, and virial/stress labels must be finite.",
            "The check does not require every supported label type to be present.",
        ),
        (
            "short_distance",
            "Overlapping atoms",
            f"at least one atom pair is closer than {SHORT_DISTANCE_ANGSTROM:g} Å",
            "Such a distance is a conservative technical collision signal and should be inspected before training.",
            f"Flag structures with any pair distance below {SHORT_DISTANCE_ANGSTROM:g} Å using declared PBC.",
            "Some specialized collision datasets may intentionally contain very short distances; review provenance before removal.",
        ),
    )
    for key, title, fact, interpretation, rule, limit in definitions:
        indices = issues.get(key, set())
        if not indices:
            continue
        slices.append(
            _finding_slice(
                id=f"data_quality:{key}",
                title=title,
                indices=indices,
                observed=f"{len(indices)} structures fail this data contract: {fact}.",
                interpretation=interpretation,
                rule=rule,
                limit=limit,
            )
        )

    if conflict_indices:
        slices.append(
            _finding_slice(
                id="data_quality:label_conflicts",
                title="Duplicate geometries with conflicting labels",
                indices=conflict_indices,
                observed=(
                    f"{len(conflict_indices)} structures share geometry but have energy, force, "
                    "or virial labels that disagree beyond tolerance."
                ),
                interpretation=(
                    "The same input geometry maps to inconsistent training targets and needs provenance review."
                ),
                rule=(
                    f"Geometry equal after {GEOMETRY_ROUND_DECIMALS} decimal rounding; common labels compared "
                    f"with absolute tolerances {LABEL_ATOL} and rtol={LABEL_RTOL:g}."
                ),
                limit=(
                    "Legitimate repeated calculations can differ; this finding does not choose which label is correct."
                ),
            )
        )

    if duplicate_indices:
        slices.append(
            _finding_slice(
                id="data_quality:exact_duplicates",
                title="Repeated geometries",
                indices=duplicate_indices,
                observed=(
                    f"{len(duplicate_indices)} structures belong to {len(duplicate_groups)} repeated-geometry groups."
                ),
                interpretation=(
                    "Repeated geometries may overweight a configuration and deserve a provenance or weighting check."
                ),
                rule=(
                    f"Element order, PBC, cell, and Cartesian positions match after "
                    f"{GEOMETRY_ROUND_DECIMALS} decimal rounding."
                ),
                limit=(
                    "Repeated structures may be intentional for weighting or independent-label studies; this is not a delete instruction."
                ),
                kind=AuditFindingKind.REVIEW,
                bias_type=AuditBiasType.REDUNDANCY,
            )
        )

    quality_plots: list[dict[str, Any]] = []
    if pair_r_min_plot is not None:
        quality_plots.append(pair_r_min_plot)

    if baseline_split_indices:
        worst = max(baseline_split_details, key=lambda d: float(d["gap_ev"]))
        slices.append(
            _finding_slice(
                id="data_quality:energy_baseline_split",
                title="Energy baseline split within same formula",
                indices=baseline_split_indices,
                observed=(
                    f"{len(baseline_split_indices)} structures in {worst['formula']} sit across a "
                    f"{worst['gap_ev']:.2f} eV/atom energy gap (medians {worst['main_median']:.3f} vs "
                    f"{worst['split_median']:.3f} eV/atom)."
                ),
                interpretation=(
                    "Mixing incompatible DFT settings (ENCUT, pseudopotentials, or reference offsets) "
                    "corrupts relative energies; inspect in Phase Space or align baselines."
                ),
                rule=(
                    f"Within one reduced stoichiometry (>=6 frames), flag isolated energy clusters "
                    f"separated by >= {ENERGY_BASELINE_SPLIT_GAP_EV:g} eV/atom."
                ),
                limit=(
                    "Extreme compression or phase transitions can also create wide energy spreads; verify provenance."
                ),
                kind=AuditFindingKind.REVIEW,
                bias_type=AuditBiasType.RISK_CONCENTRATION,
            )
        )
        if baseline_split_plot is not None:
            quality_plots.append(baseline_split_plot)

    net_force_bad = issues.get("net_force_imbalance", set())
    if net_force_bad:
        max_nf = max(val for sid, val in net_force_records if sid in net_force_bad)
        slices.append(
            _finding_slice(
                id="data_quality:net_force_imbalance",
                title="Net force imbalance (|ΣF|)",
                indices=net_force_bad,
                observed=(
                    f"{len(net_force_bad)} multi-atom structures have |ΣF| > "
                    f"{NET_FORCE_IMBALANCE_THRESHOLD:g} eV/Å (max {max_nf:.3g} eV/Å)."
                ),
                interpretation=(
                    "Non-zero net force violates translational invariance and often indicates "
                    "unconverged DFT grids or selective-dynamics constraints."
                ),
                rule=f"Flag structures with N >= 2 and ||Σ F_i||₂ > {NET_FORCE_IMBALANCE_THRESHOLD:g} eV/Å.",
                limit="Intentionally constrained or fixed-atom slabs may carry non-zero net force.",
                kind=AuditFindingKind.REVIEW,
                bias_type=AuditBiasType.RISK_CONCENTRATION,
            )
        )
        nf_plot = _build_1d_histogram_plot(
            plot_id="data_quality:net_force_imbalance",
            title="Net force magnitude |ΣF| distribution",
            x_label="|ΣF| (eV/Å)",
            y_label="Structures",
            values=[val for _, val in net_force_records],
            source_indices=[sid for sid, _ in net_force_records],
            highlight_indices=net_force_bad,
            bins=20,
        )
        if nf_plot is not None:
            quality_plots.append(nf_plot)

    missing_mforce_on_spin = spin_active_frames - mforce_present_frames
    if mforce_present_frames and missing_mforce_on_spin:
        slices.append(
            _finding_slice(
                id="data_quality:missing_mforce_on_spin",
                title="Magnetic frames missing magnetic-force labels",
                indices=missing_mforce_on_spin,
                observed=(
                    f"{len(missing_mforce_on_spin)} spin-bearing structures lack complete "
                    f"force_mag/mforce labels while {len(mforce_present_frames)} other frames have them."
                ),
                interpretation=(
                    "Mixed magnetic-force coverage creates uneven supervision across magnetic configurations."
                ),
                rule="Flag spin-active structures missing magnetic-force labels when other frames provide them.",
                limit="Some spin-only datasets intentionally omit magnetic forces for subsets.",
                kind=AuditFindingKind.REVIEW,
                bias_type=AuditBiasType.SPARSITY,
            )
        )

    blocker_count = sum(item.finding_kind == AuditFindingKind.BLOCKER for item in slices)
    review_count = sum(item.finding_kind == AuditFindingKind.REVIEW for item in slices)
    reason = ""
    if issues.get("short_distance_unavailable"):
        reason = (
            f"Short-distance checking was unavailable for {len(issues['short_distance_unavailable'])} structures."
        )
    net_force_imbalance_rows = tuple(
        {
            "index": int(sid),
            "config_type": tags_by_index.get(int(sid), ""),
            "formula": formulas_by_index.get(int(sid), "—"),
            "atom_count": int(atom_counts_by_index.get(int(sid), 0) or 0),
            "net_force": round(float(val), 4),
        }
        for sid, val in sorted(
            ((sid, val) for sid, val in net_force_records if sid in net_force_bad),
            key=lambda pair: (-float(pair[1]), int(pair[0])),
        )[:100]
    )

    missing_mforce_groups_map: dict[str, list[int]] = defaultdict(list)
    if mforce_present_frames and missing_mforce_on_spin:
        for sid in sorted(missing_mforce_on_spin):
            missing_mforce_groups_map[tags_by_index.get(int(sid), "")].append(int(sid))
    missing_mforce_groups = tuple(
        {
            "config_type": tag,
            "count": len(sids),
            "indices": tuple(sids),
        }
        for tag, sids in sorted(
            missing_mforce_groups_map.items(),
            key=lambda kv: (-len(kv[1]), kv[0]),
        )
    )

    issue_frame_details: dict[str, tuple[dict[str, object], ...]] = {}
    for key in (
        "empty_structure",
        "nonfinite_geometry",
        "invalid_pbc",
        "invalid_cell",
        "unknown_elements",
        "invalid_label_shape",
        "nonfinite_labels",
    ):
        bad_sids = issues.get(key)
        if not bad_sids:
            continue
        notes = issue_frame_notes.get(key, {})
        issue_frame_details[f"data_quality:{key}"] = tuple(
            {
                "index": int(sid),
                "config_type": tags_by_index.get(int(sid), ""),
                "formula": formulas_by_index.get(int(sid), "—"),
                "detail": str(notes.get(int(sid), "") or ""),
            }
            for sid in sorted(bad_sids)[:100]
        )

    timings_ms["finding_assembly"] = (perf_counter() - stage_started) * 1000.0
    timings_ms["total"] = (perf_counter() - audit_started) * 1000.0
    return (
        AuditDimension(
            "data_quality",
            "Data quality",
            AuditStatus.PARTIAL if reason else AuditStatus.AVAILABLE,
            reason,
            plots=tuple(quality_plots),
        ),
        tuple(slices),
        {
            "blocker_count": blocker_count,
            "review_count": review_count,
            "duplicate_group_count": len(duplicate_groups),
            "duplicate_structure_count": len(duplicate_indices),
            "duplicate_groups": tuple(tuple(sorted(group)) for group in duplicate_groups),
            "clean_duplicate_groups": tuple(
                tuple(sorted(group)) for group in clean_duplicate_groups
            ),
            "redundant_duplicate_indices": tuple(
                sorted(
                    int(idx)
                    for group in clean_duplicate_groups
                    for idx in sorted(group)[1:]
                )
            ),
            "label_conflict_groups": tuple(label_conflict_groups),
            "label_conflict_summary": label_conflict_summary,
            "short_distance_rows": short_distance_rows,
            "net_force_imbalance_rows": net_force_imbalance_rows,
            "missing_mforce_groups": missing_mforce_groups,
            "issue_frame_details": issue_frame_details,
            "pair_r_min": pair_r_min_summary,
            "energy_baseline_splits": tuple(baseline_split_details),
            "net_force_imbalance_count": len(net_force_bad),
            "spin_active_count": len(spin_active_frames),
            "mforce_complete_count": len(mforce_present_frames),
            "missing_mforce_on_spin_count": len(missing_mforce_on_spin) if mforce_present_frames else 0,
            "affected_structure_count": len(
                {index for item in slices for index in item.structure_indices}
            ),
            "timings_ms": {
                "total": round(timings_ms["total"], 3),
                "stages": {
                    key: round(value, 3)
                    for key, value in timings_ms.items()
                    if key != "total"
                },
            },
        },
    )
