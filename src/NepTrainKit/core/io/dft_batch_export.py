"""Pure-Python headless DFT POSCAR, CIF, and VASP batch export helpers.

This module has zero PySide6/Qt dependencies. It writes numbered VASP
calculation directories (``0000/POSCAR``, optional ``0000/MAGMOM.txt``) and
multi-file ``.vasp`` / ``.cif`` batches alongside an atomic top-level
``manifest.json``.
"""

from __future__ import annotations

import io
import json
import re
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms
from ase.io import write as ase_write

from NepTrainKit.core.io.atomic import atomic_text_output
from NepTrainKit.core.magnetism import existing_moments, structure_to_ase
from NepTrainKit.core.structure import sanitize_ase_atoms_info

__all__ = [
    "export_cif_batch",
    "export_dft_poscar_batch",
    "export_structure_batch",
    "export_vasp_batch",
]

_ZERO_MOMENT_ATOL = 1.0e-12
_COLLINEAR_XY_ATOL = 1.0e-8
_SAFE_PREFIX_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _sanitise_prefix(prefix: str) -> str:
    cleaned = _SAFE_PREFIX_RE.sub("_", str(prefix or "").strip()).strip("._-")
    return cleaned or "frame"


def _to_atoms_copy(structure: Any) -> Atoms:
    if isinstance(structure, Atoms):
        atoms = structure.copy()
    else:
        atoms = structure_to_ase(structure, copy=True)
    sanitize_ase_atoms_info(atoms)
    return atoms


def _species_order(atoms: Atoms) -> list[int]:
    """Return a stable permutation grouping atoms by first-seen chemical symbol."""
    groups: dict[str, list[int]] = {}
    for index, symbol in enumerate(atoms.get_chemical_symbols()):
        groups.setdefault(symbol, []).append(index)
    order: list[int] = []
    for indices in groups.values():
        order.extend(indices)
    return order


def _prepare_atoms_for_export(
    structure: Any,
    *,
    sort_species: bool = True,
) -> tuple[Atoms, np.ndarray | None]:
    """Convert ``structure`` to ``Atoms`` and keep moments aligned with atom order."""
    atoms = _to_atoms_copy(structure)
    moments = existing_moments(atoms)
    if sort_species and len(atoms) > 1:
        order = _species_order(atoms)
        if order != list(range(len(atoms))):
            atoms = atoms[order]
            if moments is not None:
                moments = moments[order]
    return atoms, moments


def _classify_magnetic_moments(
    moments: np.ndarray | None,
) -> tuple[str, np.ndarray | None]:
    """Classify magnetic moments as ``none``, ``collinear``, or ``noncollinear``."""
    if moments is None:
        return "none", None
    arr = np.asarray(moments, dtype=np.float64)
    if arr.size == 0 or not np.any(np.abs(arr) > _ZERO_MOMENT_ATOL):
        return "none", None
    if arr.ndim == 1:
        return "collinear", arr.reshape(-1)
    if arr.ndim == 2 and arr.shape[1] == 3:
        if np.all(np.abs(arr[:, :2]) <= _COLLINEAR_XY_ATOL):
            return "collinear", arr[:, 2].reshape(-1)
        return "noncollinear", arr
    raise ValueError(f"Unsupported magnetic moment array shape: {arr.shape}")


def _format_float(value: float) -> str:
    val = 0.0 if abs(float(value)) <= _ZERO_MOMENT_ATOL else float(value)
    return f"{val:.6g}"


def _format_magmom_text(magnetic_state: str, values: np.ndarray) -> str:
    """Format a VASP INCAR-compatible ``MAGMOM.txt`` snippet."""
    if magnetic_state == "collinear":
        tokens = [_format_float(v) for v in values.reshape(-1)]
        return (
            "# ISPIN = 2 (collinear)\n"
            f"MAGMOM = {' '.join(tokens)}\n"
        )
    if magnetic_state == "noncollinear":
        tokens = [_format_float(v) for v in values.reshape(-1)]
        return (
            "# LNONCOLLINEAR = .TRUE.\n"
            f"MAGMOM = {' '.join(tokens)}\n"
        )
    raise ValueError(f"Cannot format MAGMOM for magnetic state: {magnetic_state!r}")


def _config_type_of(atoms: Atoms) -> str:
    raw = atoms.info.get("Config_type", "")
    if raw is None:
        return ""
    return " ".join(str(raw).replace("\r", " ").replace("\n", " ").split())


def _write_poscar(
    path: Path,
    atoms: Atoms,
    *,
    label: str,
    direct: bool = True,
) -> None:
    """Write a VASP5 POSCAR atomically while preserving explicit atom ordering."""
    if len(atoms) == 0:
        raise ValueError("Cannot export an empty structure to POSCAR.")
    cell = np.asarray(atoms.cell.array, dtype=np.float64)
    if not np.all(np.isfinite(cell)) or abs(float(np.linalg.det(cell))) <= 1.0e-12:
        raise ValueError("Cannot export a structure with a singular or zero cell to POSCAR.")
    buffer = io.StringIO()
    ase_write(
        buffer,
        atoms,
        format="vasp",
        direct=direct,
        sort=False,
        vasp5=True,
    )
    lines = buffer.getvalue().splitlines(keepends=True)
    if lines and label:
        safe_label = " ".join(str(label).replace("\r", " ").replace("\n", " ").split())
        lines[0] = f"{safe_label}\n"
    with atomic_text_output(path) as handle:
        handle.write("".join(lines))


def _write_cif(path: Path, atoms: Atoms) -> None:
    """Write a CIF file atomically."""
    if len(atoms) == 0:
        raise ValueError("Cannot export an empty structure to CIF.")
    buffer = io.BytesIO()
    ase_write(buffer, atoms, format="cif")
    with atomic_text_output(path) as handle:
        handle.write(buffer.getvalue().decode("utf-8"))


def _write_manifest(destination_dir: Path, payload: dict[str, Any]) -> Path:
    manifest_path = destination_dir / "manifest.json"
    with atomic_text_output(manifest_path) as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    return manifest_path


def export_dft_poscar_batch(
    destination_dir: str | Path,
    structures: Sequence[Any] | Iterable[Any],
    *,
    prefix: str = "frame",
    sort_species: bool = True,
    direct: bool = True,
) -> dict[str, Any]:
    """Export structures into numbered VASP calculation folders with ``manifest.json``.

    Writes ``0000/POSCAR``, ``0001/POSCAR``, ... under ``destination_dir``.
    Whenever a structure carries collinear or noncollinear magnetic moments,
    also writes ``0000/MAGMOM.txt`` aligned with the exported ``POSCAR`` atom
    ordering. Finally writes an atomic top-level ``manifest.json`` recording
    ``index``, ``formula``, ``natoms``, ``Config_type``, and ``magnetic_state``.
    """
    items = list(structures)
    if not items:
        raise ValueError("No structures to export.")

    target_dir = Path(destination_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    safe_prefix = _sanitise_prefix(prefix)
    width = max(4, len(str(len(items) - 1)))

    entries: list[dict[str, Any]] = []
    for index, raw_structure in enumerate(items):
        atoms, moments = _prepare_atoms_for_export(
            raw_structure,
            sort_species=sort_species,
        )
        magnetic_state, mag_values = _classify_magnetic_moments(moments)
        subdir_name = f"{index:0{width}d}"
        subdir = target_dir / subdir_name
        subdir.mkdir(parents=True, exist_ok=True)

        config_type = _config_type_of(atoms)
        frame_id = f"{safe_prefix}_{subdir_name}"
        comment = f"{frame_id} | {config_type}" if config_type else frame_id

        poscar_path = subdir / "POSCAR"
        _write_poscar(poscar_path, atoms, label=comment, direct=direct)

        magmom_rel: str | None = None
        if magnetic_state != "none" and mag_values is not None:
            magmom_path = subdir / "MAGMOM.txt"
            with atomic_text_output(magmom_path) as handle:
                handle.write(_format_magmom_text(magnetic_state, mag_values))
            magmom_rel = f"{subdir_name}/MAGMOM.txt"

        entries.append(
            {
                "index": index,
                "id": frame_id,
                "directory": subdir_name,
                "poscar": f"{subdir_name}/POSCAR",
                "magmom_file": magmom_rel,
                "formula": atoms.get_chemical_formula(),
                "natoms": len(atoms),
                "Config_type": config_type,
                "magnetic_state": magnetic_state,
            }
        )

    manifest = {
        "format": "vasp_poscar_batch",
        "prefix": safe_prefix,
        "count": len(entries),
        "entries": entries,
    }
    manifest_path = _write_manifest(target_dir, manifest)
    return {
        **manifest,
        "destination_dir": str(target_dir),
        "manifest_path": str(manifest_path),
    }


def export_structure_batch(
    destination_dir: str | Path,
    structures: Sequence[Any] | Iterable[Any],
    *,
    fmt: str = "vasp",
    prefix: str = "frame",
    sort_species: bool = True,
    direct: bool = True,
) -> dict[str, Any]:
    """Export structures as numbered ``.vasp``, ``.cif``, or DFT ``POSCAR`` folders.

    Parameters
    ----------
    destination_dir : str | Path
        Output directory created if missing.
    structures : Sequence | Iterable
        ``ase.Atoms`` or NepTrainKit ``Structure`` objects.
    fmt : str, default="vasp"
        One of ``"vasp"``, ``"cif"``, or ``"poscar_dirs"`` / ``"dft_poscar"``.
    prefix : str, default="frame"
        Filename stem prefix for flat ``.vasp`` / ``.cif`` batch files.
    """
    normalised_fmt = str(fmt or "vasp").strip().lower().lstrip(".")
    if normalised_fmt in {"poscar_dirs", "dft_poscar", "poscar"}:
        return export_dft_poscar_batch(
            destination_dir,
            structures,
            prefix=prefix,
            sort_species=sort_species,
            direct=direct,
        )
    if normalised_fmt not in {"vasp", "cif"}:
        raise ValueError(
            f"Unsupported batch export format {fmt!r}; expected 'vasp', 'cif', or 'poscar_dirs'."
        )

    items = list(structures)
    if not items:
        raise ValueError("No structures to export.")

    target_dir = Path(destination_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    safe_prefix = _sanitise_prefix(prefix)
    width = max(4, len(str(len(items) - 1)))

    entries: list[dict[str, Any]] = []
    for index, raw_structure in enumerate(items):
        atoms, moments = _prepare_atoms_for_export(
            raw_structure,
            sort_species=sort_species if normalised_fmt == "vasp" else False,
        )
        magnetic_state, _ = _classify_magnetic_moments(moments)
        config_type = _config_type_of(atoms)
        frame_id = f"{safe_prefix}_{index:0{width}d}"
        filename = f"{frame_id}.{normalised_fmt}"
        output_path = target_dir / filename

        if normalised_fmt == "vasp":
            comment = f"{frame_id} | {config_type}" if config_type else frame_id
            _write_poscar(output_path, atoms, label=comment, direct=direct)
        else:
            _write_cif(output_path, atoms)

        entries.append(
            {
                "index": index,
                "id": frame_id,
                "file": filename,
                "formula": atoms.get_chemical_formula(),
                "natoms": len(atoms),
                "Config_type": config_type,
                "magnetic_state": magnetic_state,
            }
        )

    manifest = {
        "format": f"{normalised_fmt}_batch",
        "prefix": safe_prefix,
        "count": len(entries),
        "entries": entries,
    }
    manifest_path = _write_manifest(target_dir, manifest)
    return {
        **manifest,
        "destination_dir": str(target_dir),
        "manifest_path": str(manifest_path),
    }


def export_vasp_batch(
    destination_dir: str | Path,
    structures: Sequence[Any] | Iterable[Any],
    *,
    prefix: str = "frame",
    sort_species: bool = True,
    direct: bool = True,
) -> dict[str, Any]:
    """Convenience wrapper writing numbered ``<prefix>_0000.vasp`` files."""
    return export_structure_batch(
        destination_dir,
        structures,
        fmt="vasp",
        prefix=prefix,
        sort_species=sort_species,
        direct=direct,
    )


def export_cif_batch(
    destination_dir: str | Path,
    structures: Sequence[Any] | Iterable[Any],
    *,
    prefix: str = "frame",
) -> dict[str, Any]:
    """Convenience wrapper writing numbered ``<prefix>_0000.cif`` files."""
    return export_structure_batch(
        destination_dir,
        structures,
        fmt="cif",
        prefix=prefix,
        sort_species=False,
    )
