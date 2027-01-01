#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Pure-Python atomic EXTXYZ, DeepMD NPY, and descriptor export helpers.

This module has zero PySide6 dependencies and preserves atomic EXTXYZ write
semantics, significant-digit precision, atom ordering, and background-export
snapshot isolation.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

from NepTrainKit.core import MessageManager
from NepTrainKit.core.precision import get_export_significant_digits
from NepTrainKit.core.structure import (
    _publish_exports,
    get_type_map,
    save_npy_structure,
    write_structures_extxyz_atomic,
)

__all__ = [
    "export_type_map",
    "export_structures_extxyz",
    "export_structures_by_indices",
    "export_selected_xyz",
    "export_active_xyz",
    "export_removed_xyz",
    "export_current_xyz",
    "export_model_extxyz",
    "export_npy_subset",
    "export_selected_npy",
    "export_active_npy",
    "export_removed_npy",
    "export_current_npy",
    "export_model_npy",
    "export_descriptor_data",
    "snapshot_export_callable",
]


def export_type_map(structures: Sequence[Any]) -> list[str] | None:
    """Compute a consistent DeepMD element type map from ``structures``."""
    items = list(structures)
    return get_type_map(items) if items else None


def export_structures_extxyz(
    save_file_path: str | Path,
    structures: Sequence[Any],
    *,
    atomic_float_digits: int | None = None,
    extxyz_writer: Callable[..., Any] = write_structures_extxyz_atomic,
    notify: bool = True,
) -> None:
    """Atomically write ``structures`` to ``save_file_path`` in EXTXYZ format."""
    digits = get_export_significant_digits() if atomic_float_digits is None else int(atomic_float_digits)
    extxyz_writer(
        save_file_path,
        structures,
        atomic_float_digits=digits,
    )
    if notify:
        MessageManager.send_info_message(f"File exported to: {save_file_path}")


def export_structures_by_indices(
    structure_data: Any,
    indices: Sequence[int] | Iterable[int],
    save_file_path: str | Path,
    *,
    atomic_float_digits: int | None = None,
    extxyz_writer: Callable[..., Any] = write_structures_extxyz_atomic,
    notify: bool = True,
) -> list[Any]:
    """Resolve raw structure ``indices`` and write them atomically as EXTXYZ."""
    mapped = structure_data.convert_index(list(indices))
    structures = structure_data.all_data[mapped].tolist()
    export_structures_extxyz(
        save_file_path,
        structures,
        atomic_float_digits=atomic_float_digits,
        extxyz_writer=extxyz_writer,
        notify=notify,
    )
    return structures


def export_selected_xyz(
    structures: Sequence[Any],
    save_file_path: str | Path,
    *,
    extxyz_writer: Callable[..., Any] = write_structures_extxyz_atomic,
) -> None:
    """Write selected structures to ``save_file_path`` as EXTXYZ."""
    export_structures_extxyz(
        save_file_path,
        structures,
        extxyz_writer=extxyz_writer,
        notify=True,
    )


def export_active_xyz(
    structures: Sequence[Any],
    save_file_path: str | Path,
    *,
    extxyz_writer: Callable[..., Any] = write_structures_extxyz_atomic,
) -> None:
    """Write active structures to ``save_file_path`` as EXTXYZ."""
    atomic_float_digits = get_export_significant_digits()
    if len(structures) == 0:
        MessageManager.send_info_message("No active structures to export.")
        return
    export_structures_extxyz(
        save_file_path,
        structures,
        atomic_float_digits=atomic_float_digits,
        extxyz_writer=extxyz_writer,
        notify=True,
    )


def export_removed_xyz(
    structures: Sequence[Any],
    save_file_path: str | Path,
    *,
    extxyz_writer: Callable[..., Any] = write_structures_extxyz_atomic,
) -> None:
    """Write removed structures to ``save_file_path`` as EXTXYZ."""
    atomic_float_digits = get_export_significant_digits()
    if len(structures) == 0:
        MessageManager.send_info_message("No removed structures to export.")
        return
    export_structures_extxyz(
        save_file_path,
        structures,
        atomic_float_digits=atomic_float_digits,
        extxyz_writer=extxyz_writer,
        notify=True,
    )


def export_current_xyz(
    structure: Any,
    save_file_path: str | Path,
    *,
    extxyz_writer: Callable[..., Any] = write_structures_extxyz_atomic,
) -> None:
    """Write a single current structure to ``save_file_path`` as EXTXYZ."""
    export_structures_extxyz(
        save_file_path,
        [structure],
        extxyz_writer=extxyz_writer,
        notify=True,
    )


def export_model_extxyz(
    active: Sequence[Any],
    removed: Sequence[Any],
    save_path: str | Path,
    *,
    extxyz_writer: Callable[..., Any] = write_structures_extxyz_atomic,
) -> None:
    """Write active and removed structures atomically into ``save_path``."""
    atomic_float_digits = get_export_significant_digits()
    target_dir = Path(save_path)
    target_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target_dir, prefix=".export-") as staging:
        exports = []
        for name, structures in (("export_good_model.xyz", active), ("export_remove_model.xyz", removed)):
            path = Path(staging) / name
            extxyz_writer(path, structures, atomic_float_digits=atomic_float_digits)
            exports.append((path, target_dir / name))
        _publish_exports(exports)
    MessageManager.send_info_message(f"File exported to: {save_path}")


def export_npy_subset(
    target: str | Path,
    structures: Sequence[Any],
    type_map: Sequence[str] | None,
    npy_format: str,
    group_by_config_type: bool,
    mixed_atom_numb_pad: int | None,
    *,
    npy_writer: Callable[..., Any] = save_npy_structure,
) -> None:
    """Write one DeepMD ``deepmd/npy`` subset directory and send a status notice."""
    npy_writer(
        str(target),
        structures,
        type_map=type_map,
        format=npy_format,
        group_by_config_type=group_by_config_type,
        mixed_atom_numb_pad=mixed_atom_numb_pad,
    )
    MessageManager.send_info_message(f"File exported to: {target}")


def export_selected_npy(
    structures: Sequence[Any],
    save_path: str | Path,
    *,
    type_map: Sequence[str] | None = None,
    npy_format: str = "standard",
    group_by_config_type: bool = True,
    mixed_atom_numb_pad: int | None = None,
    npy_writer: Callable[..., Any] = save_npy_structure,
) -> None:
    """Export selected structures as a DeepMD ``deepmd/npy`` dataset."""
    if not structures:
        MessageManager.send_info_message("Please select some structures first!")
        return
    export_npy_subset(
        Path(save_path) / "export_selected_model",
        structures,
        type_map,
        npy_format,
        group_by_config_type,
        mixed_atom_numb_pad,
        npy_writer=npy_writer,
    )


def export_active_npy(
    structures: Sequence[Any],
    save_path: str | Path,
    *,
    type_map: Sequence[str] | None = None,
    npy_format: str = "standard",
    group_by_config_type: bool = True,
    mixed_atom_numb_pad: int | None = None,
    npy_writer: Callable[..., Any] = save_npy_structure,
) -> None:
    """Export active structures as a DeepMD ``deepmd/npy`` dataset."""
    if not structures:
        MessageManager.send_info_message("No active structures to export.")
        return
    export_npy_subset(
        Path(save_path) / "export_active_model",
        structures,
        type_map,
        npy_format,
        group_by_config_type,
        mixed_atom_numb_pad,
        npy_writer=npy_writer,
    )


def export_removed_npy(
    structures: Sequence[Any],
    save_path: str | Path,
    *,
    type_map: Sequence[str] | None = None,
    npy_format: str = "standard",
    group_by_config_type: bool = True,
    mixed_atom_numb_pad: int | None = None,
    npy_writer: Callable[..., Any] = save_npy_structure,
) -> None:
    """Export removed structures as a DeepMD ``deepmd/npy`` dataset."""
    if not structures:
        MessageManager.send_info_message("No removed structures to export.")
        return
    export_npy_subset(
        Path(save_path) / "export_remove_model",
        structures,
        type_map,
        npy_format,
        group_by_config_type,
        mixed_atom_numb_pad,
        npy_writer=npy_writer,
    )


def export_current_npy(
    structure: Any,
    save_path: str | Path,
    index: int,
    *,
    type_map: Sequence[str] | None = None,
    npy_format: str = "standard",
    group_by_config_type: bool = True,
    mixed_atom_numb_pad: int | None = None,
    npy_writer: Callable[..., Any] = save_npy_structure,
) -> None:
    """Export a single structure as a DeepMD ``deepmd/npy`` dataset."""
    export_npy_subset(
        Path(save_path) / f"structure_{int(index)}",
        [structure],
        type_map,
        npy_format,
        group_by_config_type,
        mixed_atom_numb_pad,
        npy_writer=npy_writer,
    )


def export_model_npy(
    active_structures: Sequence[Any],
    removed_structures: Sequence[Any],
    save_path: str | Path,
    *,
    type_map: Sequence[str] | None = None,
    npy_format: str = "standard",
    group_by_config_type: bool = True,
    mixed_atom_numb_pad: int | None = None,
    npy_writer: Callable[..., Any] = save_npy_structure,
    on_skipped_existing: Callable[[Path], None] | None = None,
) -> None:
    """Export active and removed structures into ``save_path`` as DeepMD datasets."""
    target = Path(save_path)
    good_target = target / "export_good_model"
    removed_target = target / "export_remove_model"
    if not active_structures and not removed_structures:
        MessageManager.send_info_message("No structures to export.")
        return
    exports = (
        (good_target, active_structures),
        (removed_target, removed_structures),
    )
    target.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target, prefix=".export-") as staging:
        staged = []
        for export_target, structures in exports:
            if not structures:
                if (export_target.exists() or export_target.is_symlink()) and on_skipped_existing is not None:
                    on_skipped_existing(export_target)
                continue
            path = Path(staging) / export_target.name
            npy_writer(
                str(path),
                structures,
                type_map=type_map,
                format=npy_format,
                group_by_config_type=group_by_config_type,
                mixed_atom_numb_pad=mixed_atom_numb_pad,
            )
            staged.append((path, export_target))
        _publish_exports(staged)
    MessageManager.send_info_message(f"File exported to: {target}")


def export_descriptor_data(
    select_index: Iterable[int],
    descriptor: Any,
    path: str | Path,
    *,
    energy: Any = None,
) -> None:
    """Write descriptor values (and optional energies) for selected indices to ``path``."""
    selected = list(select_index)
    if len(selected) == 0:
        MessageManager.send_info_message("No data selected!")
        return

    if descriptor is None:
        MessageManager.send_warning_message("Descriptor dataset is unavailable.")
        return

    desc_rows = descriptor.convert_index(selected)
    descriptor_data = descriptor.all_data[desc_rows, :]

    if energy is not None and getattr(energy, "num", 0) != 0 and getattr(energy, "cols", 1) != 0:
        energy_rows = energy.convert_index(selected)
        x_cols = getattr(energy, "x_cols", 1)
        energy_data = energy.all_data[energy_rows, x_cols]
        if energy_data.size != 0:
            descriptor_data = np.column_stack((descriptor_data, energy_data))

    with open(path, "w", encoding="utf8") as handle:
        np.savetxt(handle, descriptor_data, fmt="%.6g", delimiter="\t")


def snapshot_export_callable(
    owner: Any,
    scope: str,
    *,
    npy: bool = False,
    index: int | None = None,
) -> Callable[..., Any]:
    """Freeze deep copies of structures and type map for a validated export scope."""
    type_map = owner._export_type_map() if npy else None
    if scope == "all":
        groups = (
            [item.copy() for item in owner.structure.now_data],
            [item.copy() for item in owner.structure.remove_data],
        )
        writer = owner.export_model_npy if npy else owner.export_model_extxyz
        options: dict[str, Any] = {"_groups": groups}
    else:
        if scope == "selected":
            structures = owner.get_selected_structures()
        elif scope == "active":
            structures = owner.structure.now_data
        elif scope == "removed":
            structures = owner.structure.remove_data
        elif scope == "current" and npy and index is not None:
            structures = [owner.get_atoms(index)]
        else:
            raise ValueError(f"Unknown export scope: {scope}")
        writer = getattr(owner, f"export_{scope}_{'npy' if npy else 'xyz'}")
        options = {"_structures": [item.copy() for item in structures]}
        if scope == "current":
            options["index"] = index
    if npy:
        options["_type_map"] = type_map
    return partial(writer, **options)
