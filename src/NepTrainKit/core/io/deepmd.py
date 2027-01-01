#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Utilities for interacting with DeepMD-generated datasets."""
from collections import deque
import os
import traceback
from pathlib import Path
from typing import Any
import numpy as np
import numpy.typing as npt
from loguru import logger
from .base import (
    StructureData,
    ResultData,
    DPPlotData,
    StructureSyncRule,
    collect_energy_sync,
    collect_force_sync,
    collect_mforce_sync,
    collect_virial_sync,
    virial_references,
)
from .exporter import export_model_npy as _export_model_npy
from NepTrainKit.core.structure import Structure, load_npy_structure,save_npy_structure
from NepTrainKit.core.precision import get_storage_float_dtype
from NepTrainKit.core.prediction_cache import magnetic_force_reference
from NepTrainKit.paths import PathLike, as_path, get_bundled_nep89_path
from NepTrainKit.core.utils import aggregate_per_atom_to_structure, read_nep_out_file, concat_nep_dft_array
from NepTrainKit.core.types import ForcesMode, parse_forces_mode
from NepTrainKit.config import Config
from .. import   MessageManager
from ... import module_path
_DEEPMD_PROBE_MAX_DEPTH = 4
_DEEPMD_PROBE_SKIP_DIRS = frozenset({"__pycache__", "node_modules"})


def is_deepmd_path(folder: PathLike, *, max_depth: int = _DEEPMD_PROBE_MAX_DEPTH) -> bool:
    """Return ``True`` when ``folder`` looks like a DeepMD dataset directory.

    Performs a bounded breadth-first search up to ``max_depth`` levels below
    ``folder``, skipping hidden directories (e.g. ``.git``), ``__pycache__``,
    ``node_modules``, and directory symlinks to prevent unbounded tree walks.
    """
    candidate = as_path(folder)
    if not candidate.is_dir():
        return False
    if (candidate / "type.raw").is_file():
        return True
    if max_depth <= 0:
        return False

    queue: deque[tuple[Path, int]] = deque([(candidate, 0)])
    while queue:
        current, depth = queue.popleft()
        try:
            with os.scandir(current) as entries:
                subdirs: list[Path] = []
                for entry in entries:
                    name = entry.name
                    if name == "type.raw":
                        try:
                            if entry.is_file():
                                return True
                        except OSError:
                            continue
                    if depth >= max_depth:
                        continue
                    if name.startswith(".") or name in _DEEPMD_PROBE_SKIP_DIRS:
                        continue
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            subdirs.append(Path(entry.path))
                    except OSError:
                        continue
        except OSError:
            continue
        next_depth = depth + 1
        for subdir in subdirs:
            queue.append((subdir, next_depth))
    return False
class DeepmdResultData(ResultData):
    """Result loader that adapts DeepMD outputs to the ResultData interface.

    The loader reads DeepMD numpy exports, normalises them, and exposes consistent
    NEP plot datasets for downstream visualisation.
    """
    _energy_dataset:DPPlotData
    _force_dataset:DPPlotData
    _mforce_dataset:DPPlotData | None
    _spin_dataset:DPPlotData | None
    _virial_dataset:DPPlotData
    def __init__(self, nep_txt_path: Path|str,
                 data_xyz_path: Path|str,
                 energy_out_path: Path|str,
                 force_out_path: Path|str,
                 virial_out_path: Path|str,
                 descriptor_path: Path|str,
                 spin_out_path: Path|str|None=None,
                 cached_outputs_only: bool = False,
                 ):
        """Initialise DeepMD result paths and optional spin output.

        Parameters
        ----------
        nep_txt_path : Path or str
            Location of the NEP model text file.
        data_xyz_path : Path or str
            Directory containing DeepMD ``.npy`` structural data.
        energy_out_path : Path or str
            Target file for per-atom energy comparisons.
        force_out_path : Path or str
            Target file for per-atom force comparisons.
        virial_out_path : Path or str
            Target file for per-atom virial comparisons.
        descriptor_path : Path or str
            Path to the descriptor metadata produced by DeepMD.
        spin_out_path : Path or str, optional
            Optional DeepMD magnetic-force (``*.fm.out``) comparison file.
            The parameter retains its legacy ``spin_out_path`` name for
            backward compatibility; its values populate :attr:`mforce`.
        """
        super().__init__(nep_txt_path, data_xyz_path, descriptor_path)
        self.energy_out_path = Path(energy_out_path)
        self.force_out_path = Path(force_out_path)
        self.spin_out_path = Path(spin_out_path) if spin_out_path is not None else None
        self.virial_out_path = Path(virial_out_path)
        self._force_vector_dataset = None
        self._spin_dataset = None
        self._mforce_dataset = None
        self._mforce_vector_dataset = None
        self._cached_outputs_only = bool(cached_outputs_only)
        self._explicit_nep_model = False
        self._force_recalculate_outputs = False
        self._prediction_fallback_to_nep = False
        self._prediction_fallback_reason: str | None = None
        self._fallback_notified = False
        self._validated_energy_array: npt.NDArray[Any] | None = None
        self._validated_force_array: npt.NDArray[Any] | None = None

    STRUCTURE_SYNC_RULES = {
        'energy': StructureSyncRule('energy', 'x_cols', collect_energy_sync),
        'force': StructureSyncRule('force', 'x_cols', collect_force_sync),
        'force_vector': StructureSyncRule('_force_vector_dataset', 'x_cols', collect_force_sync),
        'mforce': StructureSyncRule('_mforce_dataset', 'x_cols', collect_mforce_sync),
        'mforce_vector': StructureSyncRule('_mforce_vector_dataset', 'x_cols', collect_mforce_sync),
        'virial': StructureSyncRule('virial', 'x_cols', collect_virial_sync),
    }

    @classmethod
    def from_path(cls, path, *, structures: list[Structure] | None = None, nep_txt_path: Path | str | None = None, model_type: int | None = None):
        """Create an instance from a DeepMD dataset directory.

        Parameters
        ----------
        path : Path or str
            Directory that contains DeepMD ``set.*`` data and outputs.
        structures : list[Structure], optional
            Pre-loaded structures to attach instead of reading from disk.
        nep_txt_path : Path or str, optional
            Calculate with these weights in memory instead of using existing evaluation files.
        model_type : int, optional
            Ignored. Accepted for API compatibility with NEP loaders.

        Returns
        -------
        DeepmdResultData
            Configured loader pointing at the resolved dataset.
        """
        dataset_path = as_path(path)
        explicit_model = nep_txt_path is not None
        if nep_txt_path is None:
            nep_txt_path = dataset_path.with_name("nep.txt")
            if not Path(nep_txt_path).exists():
                nep_txt_path = get_bundled_nep89_path()
        nep_txt_path = Path(nep_txt_path)

        candidate_output_dirs = [dataset_path, dataset_path.parent]
        e_path = None
        output_dir = None
        for candidate_dir in candidate_output_dirs:
            matches = sorted(candidate_dir.glob("*.e_peratom.out"))
            if matches:
                e_path = matches[0]
                output_dir = candidate_dir
                break
        cached_outputs_only = e_path is not None and output_dir is not None
        if cached_outputs_only:
            suffix = e_path.name.replace(".e_peratom.out", "")
        else:
            # Match NEP loader behaviour: default nep.txt writes alongside dataset;
            # alternate models write into dataset_path_<model> folders.
            nep_stem = nep_txt_path.stem
            if nep_stem == "nep":
                output_dir = dataset_path.parent
            else:
                output_dir = dataset_path.with_name(f"{dataset_path.name}_{nep_stem}")
                if not explicit_model:
                    output_dir.mkdir(exist_ok=True)
            suffix = "detail"
        descriptor_path = output_dir / "descriptor.out"
        energy_out_path = output_dir / f"{suffix}.e_peratom.out"
        force_out_path = output_dir / f"{suffix}.fr.out"
        if  not force_out_path.exists():
            force_out_path = output_dir / f"{suffix}.f.out"
        # stress_out_path = dataset_path.with_name(f"{suffix}.v.out")
        virial_out_path = output_dir / f"{suffix}.v_peratom.out"
        spin_out_path=  output_dir / f"{suffix}.fm.out"
        if not spin_out_path.exists():
            spin_out_path = None
        inst = cls(
            nep_txt_path,
            dataset_path,
            energy_out_path,
            force_out_path,
            virial_out_path,
            descriptor_path,
            spin_out_path=spin_out_path,
            cached_outputs_only=cached_outputs_only,
        )
        inst._explicit_nep_model = explicit_model
        inst._force_recalculate_outputs = explicit_model
        if structures is not None:
            try:
                inst.set_structures(structures)
            except Exception:
                pass
        return inst
    def load_structures(self):
        """Load structures from DeepMD numpy sets into the local dataset.

        Notes
        -----
        - Recognises DeepMD ``set.*`` partitions and aggregates per-set arrays.
        - Respects the optional ``cancel_event`` for graceful cancellation.

        Examples
        --------
        >>> # Constructed via DeepmdResultData.from_path(...)  # doctest: +SKIP
        """
        if getattr(self, "_prefetched_structures", None) is not None:
            structures = self._prefetched_structures
        else:
            structures = load_npy_structure(self.data_xyz_path,order_file=self.energy_out_path, cancel_event=self.cancel_event)
        self._atoms_dataset = StructureData(structures)
        self.atoms_num_list = np.array([len(s) for s in structures])
        self._abcs = np.array([s.abc for s in structures], dtype=np.float32)
        self._angles = np.array([s.angles for s in structures], dtype=np.float32)
    @property
    def datasets(self):
        """Return the datasets exposed to the UI in canonical order."""
        if self.mforce is None:
            return [self.energy, self.force,  self.virial, self.descriptor]
        else:
            return [self.energy, self.force, self.mforce, self.virial, self.descriptor]
    @property
    def energy(self):
        """Return the per-atom energy dataset."""
        return self._energy_dataset
    @property
    def force(self):
        """Return the per-atom force dataset."""
        return self._force_dataset
    @property
    def mforce(self):
        """Return the primary magnetic-force (``*.fm.out``) dataset."""
        return self._mforce_dataset

    @property
    def spin(self):
        """Backward-compatible alias for :attr:`mforce`.

        DeepMD ``*.fm.out`` files store per-atom magnetic forces (``mforce``),
        not atomic magnetic moments (``spin:R:3``). New callers should use
        :attr:`mforce`; this alias remains for legacy consumers.
        """
        return self.mforce
    @property
    def virial(self):
        """Return the per-atom virial dataset."""
        return self._virial_dataset

    def _result_plot_data_class(self):
        """Use DeepMD's DFT-first column adapter for reference validation."""
        return DPPlotData

    def cache_outputs_enabled(self) -> bool:
        """Keep imported results and their descriptors read-only."""
        return not (self._cached_outputs_only or self._force_recalculate_outputs) and super().cache_outputs_enabled()

    @staticmethod
    def _model_display_name(path: Path | None) -> str:
        """Return a user-facing label for the NEP model path."""
        if path is None:
            return "NEP"
        try:
            if Path(path).resolve() == get_bundled_nep89_path().resolve():
                return "NEP89"
        except OSError:
            pass
        return Path(path).name

    @property
    def has_imported_outputs(self) -> bool:
        """Return whether imported DeepMD output files were detected."""
        return bool(self._cached_outputs_only)

    @property
    def uses_imported_predictions(self) -> bool:
        return self._cached_outputs_only and not self._force_recalculate_outputs

    @property
    def prediction_source(self) -> str:
        if self.uses_imported_predictions:
            return "deepmd_imported"
        if self._prediction_fallback_to_nep:
            return "nep_fallback"
        if self._explicit_nep_model:
            return "nep"
        if not self._cached_outputs_only:
            return "nep_fallback"
        return "nep"

    @property
    def prediction_fallback_to_nep(self) -> bool:
        return bool(self._prediction_fallback_to_nep)

    @property
    def prediction_fallback_reason(self) -> str | None:
        return self._prediction_fallback_reason

    @property
    def prediction_model_path(self) -> Path | None:
        if self.uses_imported_predictions:
            return None
        return self.nep_txt_path

    @property
    def prediction_model_name(self) -> str | None:
        if self.uses_imported_predictions:
            return "DeepMD"
        return self._model_display_name(self.nep_txt_path)

    @property
    def descriptor_model_name(self) -> str | None:
        if self.nep_txt_path is None:
            return None
        return self._model_display_name(self.nep_txt_path)

    def _mark_nep_fallback(
        self,
        reason: str,
        *,
        warning_message: str | None = None,
    ) -> None:
        """Record that predictions fell back from DeepMD outputs to NEP."""
        self._prediction_fallback_to_nep = True
        if self._prediction_fallback_reason is None:
            self._prediction_fallback_reason = reason
        if self._fallback_notified:
            return
        self._fallback_notified = True
        model_name = self._model_display_name(self.nep_txt_path)
        message = warning_message or self.tr(
            "DeepMD prediction output files were unavailable ({reason}); "
            "falling back to NEP ({model}) predictions instead of DeepMD outputs."
        ).format(reason=reason, model=model_name)
        logger.warning(message)
        self.predictionStatusSignal.emit(message)
        MessageManager.send_warning_message(message)

    def _prepare_cached_output_alignment(self) -> None:
        """Validate DeepMD result rows before descriptors are attached."""
        if self._force_recalculate_outputs or self._validated_energy_array is not None:
            return
        if not self.energy_out_path.exists():
            return
        storage_dtype = get_storage_float_dtype()
        energy_array = np.array([])
        force_array = np.array([])
        alignment_error: str | None = None
        if self.force_out_path.exists():
            try:
                energy_array = read_nep_out_file(
                    self.energy_out_path, dtype=storage_dtype, ndmin=2
                )
                force_array = read_nep_out_file(
                    self.force_out_path, dtype=storage_dtype, ndmin=2
                )
                alignment_error = self._cached_output_alignment_error(
                    energy_array, force_array
                )
            except Exception as error:
                alignment_error = f"cached outputs could not be validated: {error}"
                energy_array = np.array([])
                force_array = np.array([])
            if alignment_error is None:
                self._validated_energy_array = energy_array
                self._validated_force_array = force_array
                return
        else:
            try:
                energy_array = read_nep_out_file(
                    self.energy_out_path, dtype=storage_dtype, ndmin=2
                )
                structures = self.structure.now_data.tolist()
                expected_energy = np.asarray(
                    [
                        structure.per_atom_energy
                        if getattr(structure, "has_energy", False)
                        else np.nan
                        for structure in structures
                    ],
                    dtype=np.float64,
                )
                if energy_array.shape != (len(structures), 2):
                    alignment_error = (
                        f"{self.energy_out_path.name} has shape {energy_array.shape}, "
                        f"expected ({len(structures)}, 2)"
                    )
                else:
                    energy_data = DPPlotData(energy_array, title="energy")
                    if not self._reference_columns_match(energy_data.x, expected_energy):
                        alignment_error = self.tr(
                            "the DFT x columns in {file} do not match the parsed per-atom structure energies"
                        ).format(file=self.energy_out_path.name)
            except Exception as error:
                alignment_error = f"cached outputs could not be validated: {error}"
            if alignment_error is None:
                self._validated_energy_array = energy_array
                return

        self._force_recalculate_outputs = True
        model_name = self._model_display_name(self.nep_txt_path)
        warning = self.tr(
            "Existing DeepMD outputs do not match the loaded structure order "
            "({reason}). NepTrainKit will recalculate them in memory using NEP ({model}) "
            "instead of DeepMD predictions."
        ).format(reason=alignment_error, model=model_name)
        self._mark_nep_fallback(alignment_error, warning_message=warning)

    def _cached_descriptors_are_usable(self) -> bool:
        """Reject descriptors whenever the paired DeepMD outputs are stale."""
        return not self._force_recalculate_outputs

    def _load_descriptors(self) -> None:
        """Validate cached DeepMD rows before loading paired descriptors."""
        self._prepare_cached_output_alignment()
        super()._load_descriptors()

    def _load_dataset(self) -> None:
        """Populate plot datasets from cached files or NEP recalculation."""
        recalculate = self._should_recalculate()
        if not recalculate:
            storage_dtype = get_storage_float_dtype()
            energy_array = self._validated_energy_array
            if energy_array is None:
                energy_array = read_nep_out_file(self.energy_out_path, dtype=storage_dtype, ndmin=2)
            force_array = self._validated_force_array
            if force_array is None:
                force_array = read_nep_out_file(self.force_out_path, dtype=storage_dtype, ndmin=2)
            self._validated_energy_array = None
            self._validated_force_array = None
            virial_array, _ = self._read_auxiliary_output(self.virial_out_path)
            if energy_array.shape[0] != self.atoms_num_list.shape[0]:
                self._force_recalculate_outputs = recalculate = True
                if not self._explicit_nep_model:
                    reason = (
                        f"{self.energy_out_path.name} has {energy_array.shape[0]} rows, "
                        f"expected {self.atoms_num_list.shape[0]}"
                    )
                    model_name = self._model_display_name(self.nep_txt_path)
                    warning = self.tr(
                        "DeepMD prediction outputs do not match the loaded structure count "
                        "({reason}); falling back to NEP ({model}) predictions in memory "
                        "instead of DeepMD outputs."
                    ).format(reason=reason, model=model_name)
                    self._mark_nep_fallback(reason, warning_message=warning)
            elif not self._cached_outputs_only and not self._explicit_nep_model:
                model_name = self._model_display_name(self.nep_txt_path)
                warning = self.tr(
                    "DeepMD prediction output files were not found; loaded cached NEP ({model}) "
                    "fallback predictions instead of DeepMD outputs."
                ).format(model=model_name)
                self._mark_nep_fallback(
                    "DeepMD prediction output files are missing",
                    warning_message=warning,
                )
        if recalculate:
            model_name = self._model_display_name(self.nep_txt_path)
            if self._explicit_nep_model:
                if self._cached_outputs_only:
                    status = self.tr(
                        "Calculating predictions in memory with NEP ({model}); "
                        "imported DeepMD outputs on disk are preserved."
                    ).format(model=model_name)
                else:
                    status = self.tr(
                        "Calculating predictions in memory with NEP ({model})."
                    ).format(model=model_name)
                logger.info(status)
                self.predictionStatusSignal.emit(status)
            else:
                reason = self._prediction_fallback_reason or "DeepMD prediction output files are missing"
                warning = self.tr(
                    "DeepMD prediction output files were not found; falling back to NEP ({model}) "
                    "predictions instead of DeepMD outputs."
                ).format(model=model_name)
                self._mark_nep_fallback(reason, warning_message=warning)
            energy_array, force_array, virial_array = self._recalculate_and_save()
        self._energy_dataset = DPPlotData(energy_array, title="energy")
        default_forces = parse_forces_mode(Config.get("widget", "forces_data", ForcesMode.Raw))
        self._force_vector_dataset = (
            DPPlotData(force_array, group_list=self.atoms_num_list, title="force")
            if force_array.size != 0
            else None
        )
        if force_array.size != 0 and default_forces == ForcesMode.Norm:
            norm_force_array = aggregate_per_atom_to_structure(
                force_array,
                self.atoms_num_list,
                map_func=np.linalg.norm,
                axis=0,
            )
            self._force_dataset = DPPlotData(norm_force_array, title="force")
        elif self._force_vector_dataset is not None:
            self._force_dataset = self._force_vector_dataset
        else:
            self._force_dataset = DPPlotData(force_array, group_list=1, title="force")
        self._mforce_vector_dataset = self._mforce_dataset = self._spin_dataset = None
        if self.spin_out_path is not None and not recalculate:
            spin_array, group_list = self._read_auxiliary_output(self.spin_out_path)
            if spin_array.size != 0 and group_list is not None:
                self._mforce_vector_dataset = DPPlotData(spin_array, group_list=group_list, title="mforce")
                if default_forces == ForcesMode.Norm:
                    mforce_array = aggregate_per_atom_to_structure(
                        spin_array,
                        group_list,
                        map_func=np.linalg.norm,
                        axis=0,
                    )
                    self._mforce_dataset = DPPlotData(mforce_array, title="mforce")
                else:
                    self._mforce_dataset = self._mforce_vector_dataset
                self._spin_dataset = self._mforce_dataset
        self._virial_dataset = DPPlotData(virial_array, title="virial")

    def _read_auxiliary_output(self, path):
        """Check optional DFT-first files independently of energy and force."""
        if not path.is_file():
            return np.array([]), None
        structures = self.structure.now_data
        groups = None
        try:
            values = read_nep_out_file(path, dtype=get_storage_float_dtype(), ndmin=2)
            if path == self.virial_out_path:
                width = 9 if values.shape[1] == 18 else 6
                expected = virial_references(structures, width, deepmd=True)
            else:
                groups = self.atoms_num_list[self.structure.now_indices]
                self._mforce_atom_indices = None
                blocks = [magnetic_force_reference(s) for s in structures]
                if len(values) != groups.sum():
                    # Sparse .fm.out omits atoms with zero magnetic force.
                    self._mforce_atom_indices = [
                        np.flatnonzero(np.any(b != 0, axis=1) & np.isfinite(b).all(axis=1)) for b in blocks
                    ]
                    blocks = [b[rows] for b, rows in zip(blocks, self._mforce_atom_indices)]
                    groups = np.array([len(b) for b in blocks], dtype=np.int64)
                    if not groups.any() and len(values) == len(structures):
                        self._mforce_atom_indices = [None] * len(structures)
                        groups = np.ones(len(structures), dtype=np.int64)
                        blocks = [np.full((len(structures), 3), np.nan)]
                expected = np.vstack(blocks)
            error = self._cached_single_output_alignment_error(values, expected, path)
        except (OSError, ValueError) as exc:
            error = str(exc)
        if error:
            MessageManager.send_warning_message(
                self.tr("Skipped invalid DeepMD output {file}.").format(file=path.name) + " " + error
            )
            return np.array([]), None
        return values, groups

    def _should_recalculate(self  ) -> bool:
        """Return ``True`` when cached output files are missing.

        Returns
        -------
        bool
            ``True`` if any required DeepMD output file is absent.
        """
        if self._force_recalculate_outputs:
            return True
        if self._cached_outputs_only:
            return False
        output_files_exist = any([
            self.energy_out_path.exists(),
            self.force_out_path.exists(),
            self.virial_out_path.exists()
        ])
        return   not output_files_exist
    def _save_energy_data(self, potentials: npt.NDArray[np.floating]) -> npt.NDArray[Any]:
        """Persist reference and predicted per-atom energies side by side.

        Parameters
        ----------
        potentials : numpy.ndarray
            Predicted per-structure potential energies from the NEP calculator.

        Returns
        -------
        numpy.ndarray
            Two-column array containing reference and predicted per-atom energies.
        """

        ref_energies = np.array([s.energy if s.has_energy else np.nan for s in self.structure.now_data], dtype=np.float64)
        energy_array = concat_nep_dft_array(np.asarray(potentials, dtype=np.float64), ref_energies, deepmd=True)


        active_atoms_num = self.atoms_num_list[self.structure.now_indices]
        energy_array = energy_array / active_atoms_num.reshape(-1, 1)
        energy_array = np.asarray(energy_array, dtype=get_storage_float_dtype())
        if energy_array.size != 0 and self.cache_outputs_enabled():
            np.savetxt(self.energy_out_path, energy_array, fmt='%.17g')
        return energy_array
    def _save_force_data(self, forces: npt.NDArray[np.floating]) -> npt.NDArray[Any]:
        """Persist reference and predicted forces for every atom.

        Parameters
        ----------
        forces : numpy.ndarray
            Predicted forces arranged either per-atom or per-structure.

        Returns
        -------
        numpy.ndarray
            Two-column array storing reference and predicted forces.
        """
        ref_forces = np.vstack([
            s.forces if s.has_forces else np.full((len(s), 3), np.nan, dtype=np.float64)
            for s in self.structure.now_data
        ], dtype=np.float64)

        forces_array = concat_nep_dft_array(np.asarray(forces, dtype=np.float64), ref_forces, deepmd=True)
        forces_array = np.asarray(forces_array, dtype=get_storage_float_dtype())
        if forces_array.size != 0 and self.cache_outputs_enabled():
            np.savetxt(self.force_out_path, forces_array, fmt='%.17g')
        return forces_array
    def _save_virial_and_data(self, virials: npt.NDArray[np.floating]) -> npt.NDArray[Any]:
        """Persist reference and predicted virial or stress tensors.

        Parameters
        ----------
        virials : numpy.ndarray
            Predicted virial tensors returned by the NEP calculator.

        Returns
        -------
        numpy.ndarray
            Two-column array with reference and predicted virial components.
        """
        ref_virials = np.vstack([
            s.nep_virial if s.has_virial else np.full(6, np.nan, dtype=np.float64)
            for s in self.structure.now_data
        ], dtype=np.float64)
        virials_array = concat_nep_dft_array(np.asarray(virials, dtype=np.float64), ref_virials, deepmd=True)
        virials_array = np.asarray(virials_array, dtype=get_storage_float_dtype())

        if virials_array.size != 0 and self.cache_outputs_enabled():
            np.savetxt(self.virial_out_path, virials_array, fmt='%.17g')
        return virials_array
    def _recalculate_and_save(self):
        """Recompute NEP predictions and cache them when the paths are writable."""
        if getattr(self, "nep_calc", None) is None:
            raise RuntimeError(self.tr("NEP calculator is unavailable for recalculating predictions."))
        prediction = self.nep_calc.predict(self.structure.now_data.tolist())
        energy = np.asarray(prediction.energy, dtype=np.float64)
        if not energy.size:
            raise ValueError(self.tr("NEP returned no energy predictions."))
        forces = np.asarray(prediction.forces, dtype=np.float64)
        virials = np.asarray(prediction.structure_virials, dtype=np.float64)
        return (
            self._save_energy_data(energy),
            self._save_force_data(forces),
            self._save_virial_and_data(virials[:, [0, 4, 8, 1, 5, 6]]),
        )
    def export_model_xyz(self, save_path: PathLike) -> None:
        """Export current and removed structures into dedicated directories.

        Parameters
        ----------
        save_path : Path or str
            Destination directory that will receive ``export_good_model`` and
            ``export_remove_model`` folders.
        """
        target = as_path(save_path)
        active = self.structure.now_data.tolist()
        removed = self.structure.remove_data.tolist()
        _export_model_npy(
            active,
            removed,
            target,
            type_map=self._export_type_map(),
            npy_writer=save_npy_structure,
            on_skipped_existing=lambda export_target: MessageManager.send_warning_message(
                self.tr(
                    "Skipped empty DeepMD export group. Existing files were kept: {path}"
                ).format(path=export_target)
            ),
        )
        if active or removed:
            self.mark_clean()
