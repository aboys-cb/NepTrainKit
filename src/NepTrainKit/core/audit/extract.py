"""Extract compact records from NepTrainKit datasets for Training Set Audit."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from NepTrainKit.core.structure import Structure
from NepTrainKit.core.ward import WardLabels, ward_labels


@dataclass(frozen=True)
class StructureAuditRecord:
    index: int
    formula: str
    num_atoms: int
    composition: dict[str, float]
    config_type: str
    energy_per_atom: float | None
    max_force: float | None
    virial_norm: float | None
    ward: WardLabels | None = None
    volume_per_atom: float | None = None
    mean_moment: float | None = None
    max_mforce: float | None = None


def _composition(elements: Sequence[str]) -> dict[str, float]:
    counts = Counter(str(element) for element in elements)
    total = sum(counts.values())
    if total == 0:
        return {}
    return {element: count / total for element, count in sorted(counts.items())}


def _flag(structure: Structure, name: str) -> bool:
    value = getattr(structure, name, False)
    return bool(value() if callable(value) else value)


def _safe_energy_per_atom(structure: Structure) -> float | None:
    try:
        if _flag(structure, "has_energy") and structure.num_atoms:
            return float(structure.energy) / float(structure.num_atoms)
    except Exception:
        return None
    return None


def _safe_max_force(structure: Structure) -> float | None:
    try:
        if _flag(structure, "has_forces"):
            forces = np.asarray(structure.forces, dtype=np.float64)
            if forces.ndim != 2 or forces.shape[1] != 3 or forces.shape[0] == 0:
                return None
            if not np.all(np.isfinite(forces)):
                return None
            return float(np.linalg.norm(forces, axis=1).max())
    except Exception:
        return None
    return None


def _safe_virial_norm(structure: Structure) -> float | None:
    try:
        if _flag(structure, "has_virial"):
            if hasattr(structure, "nep_virial"):
                virial = np.asarray(structure.nep_virial, dtype=np.float64).reshape(-1)
            else:
                num_atoms = max(1, int(getattr(structure, "num_atoms", 1) or 1))
                virial = np.asarray(structure.virial, dtype=np.float64).reshape(-1) / float(num_atoms)
            if virial.size and np.all(np.isfinite(virial)):
                return float(np.linalg.norm(virial))
    except Exception:
        return None
    return None


def _safe_volume_per_atom(structure: Structure) -> float | None:
    try:
        num_atoms = int(structure.num_atoms)
        if num_atoms <= 0:
            return None
        cell = np.asarray(structure.cell, dtype=np.float64)
        if cell.shape != (3, 3) or not np.all(np.isfinite(cell)):
            return None
        vol = abs(float(np.linalg.det(cell)))
        if vol <= 1.0e-12 or not np.isfinite(vol):
            return None
        return vol / float(num_atoms)
    except Exception:
        return None


def _safe_mean_moment(structure: Structure) -> float | None:
    try:
        props = getattr(structure, "atomic_properties", None)
        if not isinstance(props, dict) or "spin" not in props:
            return None
        spin = np.asarray(props["spin"], dtype=np.float64)
        if spin.ndim != 2 or spin.shape[1] != 3 or spin.shape[0] == 0:
            return None
        if not np.all(np.isfinite(spin)):
            return None
        norms = np.linalg.norm(spin, axis=1)
        mag = norms[norms > 1.0e-4]
        return float(mag.mean()) if mag.size else 0.0
    except Exception:
        return None


def _safe_max_mforce(structure: Structure) -> float | None:
    try:
        props = getattr(structure, "atomic_properties", None)
        if not isinstance(props, dict):
            return None
        raw = props.get("force_mag") if "force_mag" in props else props.get("mforce")
        if raw is None:
            return None
        mf = np.asarray(raw, dtype=np.float64)
        n_atoms = int(getattr(structure, "num_atoms", 0) or 0)
        spin_raw = props.get("spin")
        mag_mask: np.ndarray | None = None
        if spin_raw is not None:
            sp = np.asarray(spin_raw, dtype=np.float64)
            if sp.ndim == 2 and sp.shape[1] >= 3 and sp.shape[0] == n_atoms and np.all(np.isfinite(sp[:, :3])):
                mag_mask = np.linalg.norm(sp[:, :3], axis=1) > 1.0e-4

        if mf.ndim == 2 and mf.shape[1] >= 3:
            mf3 = mf[:, :3]
            if n_atoms > 0 and mf3.shape[0] != n_atoms:
                return None
            row_all_finite = np.all(np.isfinite(mf3), axis=1)
            row_all_nan = np.all(np.isnan(mf3), axis=1)
            # Reject partial-component NaN rows
            if np.any(~row_all_finite & ~row_all_nan):
                return None
            if mag_mask is not None:
                # Every magnetic site must have finite magnetic force
                if np.any(mag_mask & ~row_all_finite):
                    return None
                target = mf3[mag_mask] if np.any(mag_mask) else mf3[row_all_finite]
            else:
                if not np.all(row_all_finite):
                    return None
                target = mf3
            if target.shape[0] > 0:
                return float(np.linalg.norm(target, axis=1).max())
        else:
            flat = mf.ravel()
            if flat.size == 0 or not np.all(np.isfinite(flat)):
                return None
            return float(np.abs(flat).max())
    except Exception:
        return None
    return None


def _record_from_structure(index: int, structure: Structure) -> StructureAuditRecord:
    elements = [str(element) for element in structure.elements]
    return StructureAuditRecord(
        index=int(index),
        formula=structure.formula,
        num_atoms=int(structure.num_atoms),
        composition=_composition(elements),
        config_type=str(getattr(structure, "tag", "") or ""),
        energy_per_atom=_safe_energy_per_atom(structure),
        max_force=_safe_max_force(structure),
        virial_norm=_safe_virial_norm(structure),
        ward=ward_labels(structure),
        volume_per_atom=_safe_volume_per_atom(structure),
        mean_moment=_safe_mean_moment(structure),
        max_mforce=_safe_max_mforce(structure),
    )


def records_from_structures(structures: Sequence[Structure]) -> list[StructureAuditRecord]:
    return [_record_from_structure(index, structure) for index, structure in enumerate(structures)]


def records_from_indexed_structures(
    structures: Sequence[tuple[int, Structure]],
) -> list[StructureAuditRecord]:
    """Build compact records while preserving source-dataset indices."""
    return [_record_from_structure(index, structure) for index, structure in structures]


def indexed_structures_from_result_data(result_data: Any) -> list[tuple[int, Structure]]:
    """Return active structures with indices relative to the original dataset."""
    structure_data = getattr(result_data, "structure", result_data)
    if structure_data is None:
        return []

    all_data = getattr(structure_data, "all_data", None)
    now_indices = getattr(structure_data, "now_indices", None)
    now_data = getattr(structure_data, "now_data", None)

    if all_data is not None:
        if now_indices is None:
            now_indices = range(len(all_data))
        indexed: list[tuple[int, Structure]] = []
        for index in now_indices:
            idx = int(index)
            if idx < 0 or idx >= len(all_data):
                continue
            indexed.append((idx, all_data[idx]))
        return indexed

    if now_data is not None:
        return [(index, structure) for index, structure in enumerate(now_data)]

    if isinstance(structure_data, Sequence) and not isinstance(structure_data, (str, bytes)):
        return [(index, structure) for index, structure in enumerate(structure_data)]

    return []


def records_from_result_data(result_data: Any) -> list[StructureAuditRecord]:
    return records_from_indexed_structures(indexed_structures_from_result_data(result_data))
