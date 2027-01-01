#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Parse-only loader for TACE prediction EXTXYZ files.

TACE writes predictions back into an EXTXYZ file using fields prefixed with
``TACE_``. This loader compares those predictions against the un-prefixed
reference (DFT) fields and exposes plot datasets compatible with the existing UI.

Notes
-----
- Descriptors are still handled by :class:`~NepTrainKit.core.io.base.ResultData`
  via nep89 (or a user-selected NEP model) for sampling/filtering only.
- This loader does not run any TACE calculations and does not generate NEP-style
  ``*.out`` cache files for energy/force/virial.
- Virial is shown; stress is intentionally not produced or displayed.
"""

from __future__ import annotations

import traceback
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from loguru import logger

from NepTrainKit.config import Config
from NepTrainKit.core.precision import get_storage_float_dtype
from NepTrainKit.core.structure import Structure
from NepTrainKit.core.types import ForcesMode, parse_forces_mode
from NepTrainKit.core.utils import aggregate_per_atom_to_structure, concat_nep_dft_array
from NepTrainKit.paths import as_path, get_bundled_nep89_path

from .base import (
    NepPlotData,
    ResultData,
    StructureSyncRule,
    collect_energy_sync,
    collect_force_sync,
    collect_mforce_sync,
    collect_virial_sync,
)


class TaceResultData(ResultData):
    """Result loader for TACE EXTXYZ prediction files."""

    _energy_dataset: NepPlotData
    _force_dataset: NepPlotData
    _virial_dataset: NepPlotData
    _mforce_dataset: NepPlotData | None

    STRUCTURE_SYNC_RULES = {
        'energy': StructureSyncRule('energy', 'x_cols', collect_energy_sync),
        'force': StructureSyncRule('force', 'x_cols', collect_force_sync),
        'force_vector': StructureSyncRule('_force_vector_dataset', 'x_cols', collect_force_sync),
        'mforce': StructureSyncRule('_mforce_dataset', 'x_cols', collect_mforce_sync),
        'mforce_vector': StructureSyncRule('_mforce_vector_dataset', 'x_cols', collect_mforce_sync),
        'virial': StructureSyncRule('virial', 'x_cols', collect_virial_sync),
    }

    def __init__(
        self,
        nep_txt_path: Path | str,
        data_xyz_path: Path | str,
        descriptor_path: Path | str,
        *,
        import_options: dict[str, Any] | None = None,
        explicit_descriptor_model: bool = False,
    ) -> None:
        super().__init__(Path(nep_txt_path), Path(data_xyz_path), Path(descriptor_path), import_options=import_options)
        self._mforce_dataset = None
        self._force_vector_dataset = None
        self._mforce_vector_dataset = None
        self._explicit_descriptor_model = bool(explicit_descriptor_model)

    @staticmethod
    def _model_display_name(path: Path | None) -> str | None:
        if path is None:
            return None
        try:
            if Path(path).resolve() == get_bundled_nep89_path().resolve():
                return "NEP89"
        except OSError:
            pass
        return Path(path).name

    @property
    def uses_imported_predictions(self) -> bool:
        """TACE predictions always come from the imported EXTXYZ fields."""
        return True

    @property
    def nep_switch_updates_descriptors_only(self) -> bool:
        """Switching NEP models updates only the descriptor space for TACE."""
        return True

    @property
    def prediction_source(self) -> str:
        return "tace_imported"

    @property
    def prediction_fallback_to_nep(self) -> bool:
        return False

    @property
    def prediction_model_path(self) -> Path | None:
        return None

    @property
    def prediction_model_name(self) -> str:
        return "TACE"

    @property
    def descriptor_model_path(self) -> Path | None:
        return self.nep_txt_path

    @property
    def descriptor_model_name(self) -> str | None:
        return self._model_display_name(self.nep_txt_path)

    def _cached_descriptors_are_usable(self) -> bool:
        """Force fresh descriptors when the user explicitly selects a NEP model."""
        return not self._explicit_descriptor_model

    def cache_outputs_enabled(self) -> bool:
        """Keep disk descriptor caches untouched when evaluating alternate NEP models."""
        return not self._explicit_descriptor_model and super().cache_outputs_enabled()

    @property
    def datasets(self) -> list[NepPlotData]:
        items: list[NepPlotData] = [self.energy, self.force, self.virial]
        if self._mforce_dataset is not None:
            items.append(self.mforce)
        items.append(self.descriptor)
        return items

    @property
    def energy(self) -> NepPlotData:
        return self._energy_dataset

    @property
    def force(self) -> NepPlotData:
        return self._force_dataset

    @property
    def virial(self) -> NepPlotData:
        return self._virial_dataset

    @property
    def mforce(self) -> NepPlotData:
        if self._mforce_dataset is None:
            return NepPlotData([], title="mforce")
        return self._mforce_dataset

    @classmethod
    def from_path(
        cls,
        path: str | Path,
        *,
        structures: list[Structure] | None = None,
        nep_txt_path: Path | str | None = None,
        import_options: dict[str, Any] | None = None,
    ) -> "TaceResultData":
        dataset_path = as_path(path)
        explicit_model = nep_txt_path is not None
        bundled_nep89 = get_bundled_nep89_path()
        nep_path = Path(nep_txt_path) if explicit_model else bundled_nep89
        try:
            is_bundled_nep89 = nep_path.resolve() == bundled_nep89.resolve()
        except OSError:
            is_bundled_nep89 = False
        if explicit_model and not is_bundled_nep89:
            descriptor_path = dataset_path.with_name(
                f"descriptor_tace_{dataset_path.stem}_{nep_path.stem}.out"
            )
        else:
            descriptor_path = dataset_path.with_name(f"descriptor_tace_{dataset_path.stem}.out")
        inst = cls(
            nep_path,
            dataset_path,
            descriptor_path,
            import_options=import_options,
            explicit_descriptor_model=explicit_model,
        )
        if structures is not None:
            try:
                inst.set_structures(structures)
            except Exception:
                pass
        return inst

    @staticmethod
    def _safe_float_array(value: Any, *, dtype: Any = None) -> npt.NDArray[np.floating]:
        target_dtype = get_storage_float_dtype() if dtype is None else dtype
        if value is None:
            return np.array([], dtype=target_dtype)
        if isinstance(value, np.ndarray):
            return np.asarray(value, dtype=target_dtype).ravel()
        if isinstance(value, (list, tuple)):
            try:
                return np.asarray(value, dtype=target_dtype).ravel()
            except Exception:
                return np.array([], dtype=target_dtype)
        text = str(value).strip().replace(",", " ")
        if not text:
            return np.array([], dtype=target_dtype)
        parts = [p for p in text.split() if p]
        try:
            return np.asarray(parts, dtype=target_dtype).ravel()
        except Exception:
            return np.array([], dtype=target_dtype)

    @staticmethod
    def _extract_dft_mforce(structure: Structure) -> npt.NDArray[np.floating] | None:
        """Return DFT magnetic force array from either ``force_mag`` or ``mforce``."""
        props = getattr(structure, "atomic_properties", {}) or {}
        storage_dtype = get_storage_float_dtype()
        if "force_mag" in props:
            return np.asarray(props["force_mag"], dtype=storage_dtype).reshape(-1, 3)
        if "mforce" in props:
            return np.asarray(props["mforce"], dtype=storage_dtype).reshape(-1, 3)
        return None

    @staticmethod
    def _extract_tace_mforce(structure: Structure) -> npt.NDArray[np.floating] | None:
        props = getattr(structure, "atomic_properties", {}) or {}
        key = "TACE_noncollinear_magnetic_forces"
        if key in props:
            return np.asarray(props[key], dtype=get_storage_float_dtype()).reshape(-1, 3)
        return None

    def _load_dataset(self) -> None:
        """Build plot datasets from fields inside the EXTXYZ structures."""
        try:
            structures = self.structure.now_data.tolist()
        except Exception:
            structures = []

        if not structures:
            self._energy_dataset = NepPlotData([], title="energy")
            self._force_dataset = NepPlotData([], title="force")
            self._force_vector_dataset = None
            self._virial_dataset = NepPlotData([], title="virial")
            self._mforce_dataset = None
            self._mforce_vector_dataset = None
            return

        storage_dtype = get_storage_float_dtype()
        active_atoms_num = self.atoms_num_list[self.structure.now_indices]

        # ----- energy -----
        ref_energy = np.array(
            [s.energy if getattr(s, "has_energy", False) else np.nan for s in structures],
            dtype=np.float64,
        )
        pred_energy = np.array(
            [float(getattr(s, "additional_fields", {}).get("TACE_energy", np.nan)) for s in structures],
            dtype=np.float64,
        )
        energy_array = concat_nep_dft_array(pred_energy, ref_energy)
        energy_array = np.asarray(
            energy_array / active_atoms_num.reshape(-1, 1),
            dtype=storage_dtype,
        )
        self._energy_dataset = NepPlotData(energy_array, title="energy")

        # ----- force -----
        def _force_or_nan(structure: Structure, key: str) -> npt.NDArray[np.floating]:
            props = getattr(structure, "atomic_properties", {}) or {}
            if key in props:
                return np.asarray(props[key], dtype=storage_dtype).reshape(-1, 3)
            return np.full((len(structure), 3), np.nan, dtype=storage_dtype)

        ref_forces = np.vstack(
            [
                np.asarray(s.forces, dtype=storage_dtype).reshape(-1, 3)
                if getattr(s, "has_forces", False)
                else np.full((len(s), 3), np.nan, dtype=storage_dtype)
                for s in structures
            ],
            dtype=storage_dtype,
        )
        pred_forces = np.vstack(
            [_force_or_nan(s, "TACE_forces") for s in structures],
            dtype=storage_dtype,
        )
        force_array = np.asarray(
            concat_nep_dft_array(pred_forces, ref_forces),
            dtype=storage_dtype,
        )

        default_forces = parse_forces_mode(Config.get("widget", "forces_data", ForcesMode.Raw))
        self._force_vector_dataset = (
            NepPlotData(force_array, group_list=active_atoms_num, title="force")
            if force_array.size != 0
            else None
        )
        if force_array.size != 0 and default_forces == ForcesMode.Norm:
            norm_force_array = aggregate_per_atom_to_structure(
                force_array,
                active_atoms_num,
                map_func=np.linalg.norm,
                axis=0,
            )
            self._force_dataset = NepPlotData(norm_force_array, title="force")
        elif self._force_vector_dataset is not None:
            self._force_dataset = self._force_vector_dataset
        else:
            self._force_dataset = NepPlotData(force_array, group_list=1, title="force")

        # ----- virial (no stress) -----
        ref_v6 = np.vstack(
            [
                np.asarray(s.nep_virial, dtype=np.float64).reshape(1, 6)
                if getattr(s, "has_virial", False)
                else np.full((1, 6), np.nan, dtype=np.float64)
                for s in structures
            ],
            dtype=np.float64,
        )
        pred_v6_list: list[npt.NDArray[np.float64]] = []
        for s in structures:
            raw = getattr(s, "additional_fields", {}).get("TACE_virials", None)
            arr = self._safe_float_array(raw, dtype=np.float64)
            if arr.size == 9:
                v6 = arr[[0, 4, 8, 1, 5, 6]] / float(len(s) or 1)
            elif arr.size == 6:
                v6 = arr / float(len(s) or 1)
            else:
                v6 = np.full((6,), np.nan, dtype=np.float64)
            pred_v6_list.append(np.asarray(v6, dtype=np.float64).reshape(1, 6))
        pred_v6 = np.vstack(pred_v6_list, dtype=np.float64)
        virial_array = np.asarray(
            concat_nep_dft_array(pred_v6, ref_v6),
            dtype=storage_dtype,
        )
        self._virial_dataset = NepPlotData(virial_array, title="virial")

        # ----- optional magnetic force (mforce) -----
        has_mforce_all = True
        for s in structures:
            if self._extract_tace_mforce(s) is None:
                has_mforce_all = False
                break
            if self._extract_dft_mforce(s) is None:
                has_mforce_all = False
                break

        if not has_mforce_all:
            self._mforce_vector_dataset = None
            self._mforce_dataset = None
            return

        try:
            ref_mf = np.vstack([self._extract_dft_mforce(s) for s in structures], dtype=storage_dtype)  # type: ignore[arg-type]
            pred_mf = np.vstack([self._extract_tace_mforce(s) for s in structures], dtype=storage_dtype)  # type: ignore[arg-type]
            mforce_array = np.asarray(
                concat_nep_dft_array(pred_mf, ref_mf),
                dtype=storage_dtype,
            )
            self._mforce_vector_dataset = NepPlotData(
                mforce_array,
                group_list=active_atoms_num,
                title="mforce",
            )
            if mforce_array.size != 0 and default_forces == ForcesMode.Norm:
                norm_mforce_array = aggregate_per_atom_to_structure(
                    mforce_array,
                    active_atoms_num,
                    map_func=np.linalg.norm,
                    axis=0,
                )
                self._mforce_dataset = NepPlotData(norm_mforce_array, title="mforce")
            else:
                self._mforce_dataset = self._mforce_vector_dataset
        except Exception:
            logger.debug(traceback.format_exc())
            self._mforce_vector_dataset = None
            self._mforce_dataset = None
