"""Physics-aware dense interpolation for 1D scan curves (EOS, shear, slip/GSFE, spin scans).

Dense interpolated curves are strictly display-only visual aids for inspecting smoothness,
trends, and spurious minima between sparse DFT anchor points. Quantitative validation metrics
(RMSE / MAE) are always computed exclusively on the original reference frames.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from ase import Atoms
from ase.geometry import find_mic

from NepTrainKit.core.validation.recognition import existing_moment_vectors


def _energy_unit_scale(unit: str) -> float:
    return 1e6 if unit == "μeV" else 1000.0 if unit == "meV" else 1.0


@dataclass
class DenseBranchSpec:
    """Interpolated structures and x-coordinates for one 1D scan branch."""

    branch_key: str
    xs: list[float]
    frames: list[Atoms]
    anchor_x: list[float]
    anchor_frame_indices: list[int]


@dataclass
class DenseScanPlan:
    """Complete display-only dense interpolation plan for a benchmark set."""

    branches: list[DenseBranchSpec]
    mode: str  # "eos" or "response_scan"
    unit: str


def _min_interatomic_distance(atoms: Atoms) -> float:
    """Return shortest pairwise MIC interatomic distance (Å), or inf for <2 atoms."""
    n = len(atoms)
    if n < 2:
        return float("inf")
    dists = atoms.get_all_distances(mic=True)
    np.fill_diagonal(dists, np.inf)
    return float(np.min(dists))


def _has_antiparallel_spins(a0: Atoms, a1: Atoms) -> bool:
    """Return True if any atom has strictly antiparallel non-zero spin vectors (180° path ambiguous)."""
    m0 = existing_moment_vectors(a0)
    m1 = existing_moment_vectors(a1)
    if m0 is None or m1 is None or m0.shape != m1.shape:
        return False
    n0 = np.linalg.norm(m0, axis=-1)
    n1 = np.linalg.norm(m1, axis=-1)
    active = (n0 > 1e-6) & (n1 > 1e-6)
    if not np.any(active):
        return False
    dots = np.sum(m0[active] * m1[active], axis=-1) / (n0[active] * n1[active])
    return bool(np.any(dots < -0.999))


def _slerp_vectors(v0: np.ndarray, v1: np.ndarray, t: float) -> np.ndarray:
    """Interpolate 3D magnetic moment vectors via linear magnitude + spherical direction (SLERP)."""
    m0 = np.linalg.norm(v0, axis=-1, keepdims=True)
    m1 = np.linalg.norm(v1, axis=-1, keepdims=True)
    mag = (1.0 - t) * m0 + t * m1
    u0 = np.divide(v0, m0, out=np.zeros_like(v0), where=m0 > 1e-12)
    u1 = np.divide(v1, m1, out=np.zeros_like(v1), where=m1 > 1e-12)
    dots = np.clip(np.sum(u0 * u1, axis=-1, keepdims=True), -1.0, 1.0)
    theta = np.arccos(dots)
    sin_theta = np.sin(theta)
    use_slerp = (sin_theta > 1e-5) & (m0 > 1e-12) & (m1 > 1e-12)
    w0 = np.where(use_slerp, np.sin((1.0 - t) * theta) / np.where(use_slerp, sin_theta, 1.0), 1.0 - t)
    w1 = np.where(use_slerp, np.sin(t * theta) / np.where(use_slerp, sin_theta, 1.0), t)
    direction = w0 * u0 + w1 * u1
    dnorm = np.linalg.norm(direction, axis=-1, keepdims=True)
    unit_dir = np.divide(direction, dnorm, out=u0, where=dnorm > 1e-12)
    return unit_dir * mag


def _interpolate_pair(a0: Atoms, a1: Atoms, t: float, df: np.ndarray) -> Atoms:
    """Interpolate cell linearly, fractional positions via MIC, and magnetic moments via SLERP."""
    h0 = np.asarray(a0.cell.array, dtype=float)
    h1 = np.asarray(a1.cell.array, dtype=float)
    h_t = (1.0 - t) * h0 + t * h1
    f_t = a0.get_scaled_positions(wrap=False) + t * df
    pos_t = f_t @ h_t
    frame = Atoms(symbols=a0.get_chemical_symbols(), positions=pos_t, cell=h_t, pbc=a0.pbc.copy())

    m0 = existing_moment_vectors(a0)
    m1 = existing_moment_vectors(a1)
    if m0 is not None and m1 is not None and m0.shape == m1.shape:
        mt = _slerp_vectors(m0, m1, t)
        if "spin" in a0.arrays:
            frame.arrays["spin"] = mt
        elif "spins" in a0.arrays:
            frame.arrays["spins"] = mt
        else:
            frame.set_initial_magnetic_moments(mt)
    elif a0.has("initial_magmoms") and a1.has("initial_magmoms"):
        im0 = np.asarray(a0.get_initial_magnetic_moments(), dtype=float)
        im1 = np.asarray(a1.get_initial_magnetic_moments(), dtype=float)
        if im0.shape == im1.shape:
            frame.set_initial_magnetic_moments((1.0 - t) * im0 + t * im1)
    return frame


def _extract_scan_branches(benchmark: dict, frames: list[Atoms]) -> tuple[str, list[tuple[str, list[int], list[float]]], str] | None:
    """Extract sorted 1D (branch_key, frame_indices, xs) tuples eligible for dense interpolation."""
    protocol = benchmark.get("protocol")
    summary = benchmark.get("summary") or {}
    if protocol == "eos":
        if len(frames) < 2:
            return None
        vols = [float(a.get_volume()) / max(1, len(a)) for a in frames]
        order = sorted(range(len(frames)), key=lambda i: vols[i])
        return "eos", [(benchmark["id"], order, [vols[i] for i in order])], "meV/atom"

    if protocol == "response":
        spec = summary.get("analysis") or {}
        if spec.get("mode") != "scan" or spec.get("second_axis") or spec.get("quantity", "energy") != "energy":
            return None
        rows = summary.get("rows") or []
        series = summary.get("series") or []
        if not rows or not series:
            return None
        branches = []
        for group in series:
            row_indices = [i for i in group.get("indices", []) if 0 <= i < len(rows)]
            if len(row_indices) < 2:
                continue
            pts = []
            for ri in row_indices:
                row = rows[ri]
                x_val = row.get("x")
                terms = row.get("terms") or []
                if not isinstance(x_val, (int, float)) or not terms:
                    continue
                # Primary frame is the positive (+1) term in the scan row.
                pos_terms = [fi for fi, coeff in terms if coeff > 0]
                if len(pos_terms) != 1:
                    continue
                fi = pos_terms[0]
                if 0 <= fi < len(frames):
                    pts.append((float(x_val), fi))
            if len(pts) < 2:
                continue
            pts.sort(key=lambda pair: pair[0])
            # Deduplicate identical x-values so interpolation segments have non-zero span.
            unique_pts = [pts[0]]
            for x_val, fi in pts[1:]:
                if abs(x_val - unique_pts[-1][0]) > 1e-12:
                    unique_pts.append((x_val, fi))
            if len(unique_pts) < 2:
                continue
            bkey = f"{benchmark['id']}::{group.get('name', len(branches))}"
            branches.append((bkey, [fi for _, fi in unique_pts], [x for x, _ in unique_pts]))
        if not branches:
            return None
        return "response_scan", branches, str(summary.get("unit") or "meV/atom")
    return None


def build_dense_scan_plan(
    benchmark: dict,
    frames: list[Atoms],
    *,
    target_points: int = 41,
    min_distance_ratio: float = 0.78,
) -> tuple[DenseScanPlan | None, str]:
    """Build a collision-checked dense interpolation plan for a 1D scan benchmark.

    Returns ``(plan, "")`` when eligible and safe, or ``(None, reason)`` otherwise.
    """
    extracted = _extract_scan_branches(benchmark, frames)
    if extracted is None:
        return None, "Dense curve interpolation is only available for 1D energy scans and EOS curves."
    mode, raw_branches, unit = extracted

    # Adapt point budget so large supercells remain responsive during interactive plotting.
    max_atoms = max((len(frames[i]) for _, idxs, _ in raw_branches for i in idxs), default=1)
    effective_target = max(13, min(int(target_points), 12000 // max(1, max_atoms)))

    dense_branches: list[DenseBranchSpec] = []
    for branch_key, frame_indices, xs in raw_branches:
        anchors = [frames[i] for i in frame_indices]
        symbols0 = anchors[0].get_chemical_symbols()
        if any(not np.array_equal(a.pbc, anchors[0].pbc) for a in anchors[1:]):
            return None, "Frames in this scan have different periodic boundary conditions."
        if any(a.get_chemical_symbols() != symbols0 or
               not np.array_equal(a.arrays.get("id"), anchors[0].arrays.get("id")) for a in anchors[1:]):
            return None, "Frames in this scan do not share the same atom ordering."
        if any(abs(float(np.linalg.det(a.cell.array))) < 1e-9 for a in anchors):
            return None, "Scan contains non-periodic or degenerate cells."

        anchor_min_d = min(_min_interatomic_distance(a) for a in anchors)
        safe_floor = min(anchor_min_d * min_distance_ratio, anchor_min_d) if np.isfinite(anchor_min_d) else 0.0
        if np.isfinite(anchor_min_d):
            safe_floor = max(min(safe_floor, 0.70), anchor_min_d * min_distance_ratio)

        segments = len(anchors) - 1
        sub_per_seg = max(2, int(np.ceil((effective_target - 1) / max(1, segments))))

        dense_frames: list[Atoms] = []
        dense_xs: list[float] = []
        for seg in range(segments):
            a0, a1 = anchors[seg], anchors[seg + 1]
            x0, x1 = xs[seg], xs[seg + 1]
            if _has_antiparallel_spins(a0, a1):
                return (
                    None,
                    "Adjacent frames contain strictly antiparallel spins (180° rotation path is ambiguous); dense curve disabled.",
                )
            # Fix the image once per segment. Only periodic lattice vectors may wrap.
            delta = a1.get_scaled_positions(wrap=False) - a0.get_scaled_positions(wrap=False)
            mic, _ = find_mic(delta @ a0.cell, a0.cell, pbc=a0.pbc)
            df = a0.cell.scaled_positions(mic)
            for step in range(sub_per_seg):
                t = step / sub_per_seg
                if t == 0.0:
                    fr = a0.copy()
                    fr.calc = None
                    x_val = float(fr.get_volume()) / len(fr) if mode == "eos" else x0
                else:
                    fr = _interpolate_pair(a0, a1, t, df)
                    if abs(float(np.linalg.det(fr.cell.array))) < 1e-9:
                        return None, "Interpolated cell became degenerate."
                    if np.isfinite(anchor_min_d) and _min_interatomic_distance(fr) < safe_floor:
                        return (
                            None,
                            "Interpolated intermediate structures have overlapping atoms; dense curve disabled.",
                        )
                    x_val = float(fr.get_volume()) / len(fr) if mode == "eos" else (1.0 - t) * x0 + t * x1
                dense_frames.append(fr)
                dense_xs.append(float(x_val))
        # Append final anchor point
        last = anchors[-1].copy()
        last.calc = None
        dense_frames.append(last)
        dense_xs.append(float(last.get_volume()) / len(last) if mode == "eos" else float(xs[-1]))

        dense_branches.append(
            DenseBranchSpec(
                branch_key=branch_key,
                xs=dense_xs,
                frames=dense_frames,
                anchor_x=list(xs),
                anchor_frame_indices=list(frame_indices),
            )
        )

    if not dense_branches:
        return None, "No eligible 1D scan branch found."
    return DenseScanPlan(branches=dense_branches, mode=mode, unit=unit), ""


def evaluate_dense_scan(
    service: Any,
    model_ids: list[int],
    benchmark: dict,
    *,
    target_points: int = 41,
) -> tuple[dict[int, dict[str, tuple[list[float], list[float]]]], str]:
    """Predict display-only dense energy curves for ``model_ids`` on ``benchmark``.

    Returns ``({model_id: {branch_key: (xs, energies_in_protocol_unit)}}, warning_or_error)``.
    For EOS, energies are in ``eV/atom`` (matching ``eos_plot``).
    For response scans, energies are normalized and scaled into ``summary['unit']`` (matching ``reference_response_plot``).
    """
    frames = service.set_frames(benchmark["id"])
    plan, reason = build_dense_scan_plan(benchmark, frames, target_points=target_points)
    if plan is None:
        return {}, reason

    all_frames: list[Atoms] = []
    slices: list[tuple[str, int, int, list[float]]] = []
    for branch in plan.branches:
        start = len(all_frames)
        all_frames.extend(branch.frames)
        slices.append((branch.branch_key, start, len(all_frames), branch.xs))

    summary = benchmark.get("summary") or {}
    spec = summary.get("analysis") or {}

    from NepTrainKit.core.validation.adapters import get_model_adapter

    results: dict[int, dict[str, tuple[list[float], list[float]]]] = {}
    failures = []
    for model_id in model_ids:
        predictor = None
        label = f"#{model_id}"
        try:
            model = service.get_model(model_id)
            label = (model or {}).get("name") or label
            if not model or not model.get("content_hash"):
                raise ValueError("Missing model snapshot.")
            model_path = service.library.open_object(model["content_hash"])
            adapter = get_model_adapter(model.get("model_type") or "NEP")
            predictor = service._create_predictor(model, model_path, adapter)
            pred = predictor.predict(all_frames)
            raw_energies = np.asarray(
                getattr(pred, "structure_energies", getattr(pred, "energy", getattr(pred, "energies", ()))),
                dtype=float,
            ).reshape(-1)
            if len(raw_energies) != len(all_frames) or not np.all(np.isfinite(raw_energies)):
                raise ValueError("Invalid predicted energies.")
        except Exception as error:
            failures.append(f"{label}: {error or type(error).__name__}")
            continue
        finally:
            if predictor is not None and callable(getattr(predictor, "close", None)):
                try:
                    predictor.close()
                except Exception:
                    pass
        branch_curves: dict[str, tuple[list[float], list[float]]] = {}
        if plan.mode == "eos":
            for bkey, start, end, xs in slices:
                n_atoms = np.array([len(f) for f in all_frames[start:end]], dtype=float)
                e_per_atom = (raw_energies[start:end] / n_atoms).tolist()
                branch_curves[bkey] = (list(xs), e_per_atom)
        else:
            norm = spec.get("normalization", "atom")
            element = spec.get("element", "")
            scale = _energy_unit_scale(spec.get("energy_unit", "meV"))
            for bkey, start, end, xs in slices:
                sub_frames = all_frames[start:end]
                sub_e = raw_energies[start:end]
                denoms = []
                for fr in sub_frames:
                    if norm == "total":
                        denoms.append(1.0)
                    elif norm == "element" and element:
                        denoms.append(float(max(1, sum(1 for s in fr.get_chemical_symbols() if s == element))))
                    else:
                        denoms.append(float(max(1, len(fr))))
                vals = (sub_e / np.asarray(denoms, dtype=float)) * scale
                branch_curves[bkey] = (list(xs), vals.tolist())
        results[model_id] = branch_curves
    return results, "\n".join(failures)
