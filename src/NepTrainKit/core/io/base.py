#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Base datasets, PCA helper, and the abstract result container.

This module defines the common data abstractions used by result loaders. It
includes a PCA helper, dataset containers with masking/undo support, and an
abstract :class:`ResultData` class centralising structure IO, selection, and
dataset synchronisation.


"""
import ast
import json
import sys
import threading
import traceback
from pathlib import Path
from dataclasses import dataclass
import numpy as np
from loguru import logger
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence
import numpy.typing as npt
from NepTrainKit.core.adapter_api import NepAdaptersError
from NepTrainKit.utils import timeit
from NepTrainKit.config import Config
from NepTrainKit.core import MessageManager
from NepTrainKit.core.precision import get_storage_float_dtype
from NepTrainKit.core.prediction_cache import reference_columns_match
from NepTrainKit.core.structure import (
    Structure,
    _deepmd_virial_9,
    save_npy_structure,
    write_structures_extxyz_atomic,
)
from NepTrainKit.core.utils import read_nep_out_file, aggregate_per_atom_to_structure

from .descriptor_cache import (
    DESCRIPTOR_PCA_CACHE_REQUIRED_KEYS,
    DESCRIPTOR_PCA_CACHE_VERSION,
    build_descriptor_pca_cache_metadata,
    descriptor_content_hash,
    descriptor_model_identity,
    descriptor_pca_cache_matches,
    descriptor_pca_cache_paths,
    load_descriptor_arrays,
    load_or_compute_descriptor_pca,
)
from .exporter import (
    export_active_npy as _export_active_npy,
    export_active_xyz as _export_active_xyz,
    export_current_npy as _export_current_npy,
    export_descriptor_data as _export_descriptor_data,
    export_model_extxyz as _export_model_extxyz,
    export_model_npy as _export_model_npy,
    export_npy_subset as _export_npy_subset_impl,
    export_removed_npy as _export_removed_npy,
    export_removed_xyz as _export_removed_xyz,
    export_selected_npy as _export_selected_npy,
    export_selected_xyz as _export_selected_xyz,
    export_type_map as _export_type_map_impl,
    snapshot_export_callable,
)
from .sampler import SparseSampler, farthest_point_sampling, pca
from .selection import (
    DPPlotData,
    DataBase,
    NepData,
    NepPlotData,
    StructureData,
    apply_selection_mode,
    clear_selection_state,
    filter_active_selection,
    get_selected_structures as _get_selected_structures,
    inverse_selection,
    normalize_structure_indices,
    plot_x_coordinates,
    remove_across_datasets,
    revoke_across_datasets,
    select_indices,
    select_structures_by_index as _select_structures_by_index,
    select_structures_by_lattice_range as _select_structures_by_lattice_range,
    select_structures_by_range as _select_structures_by_range,
    set_selection_state,
    sparse_descriptor_selection as _sparse_descriptor_selection,
    uncheck_indices,
    undo_selection_state,
)
from .distribution import (
    DistributionAnalysisMixin,
    DistributionRequest,
    FieldSpec,
)
from NepTrainKit.core.types import (
    SearchType,
    NepBackend,
    get_configured_nep_backend,
    FieldValueShape,
    FieldDomain,
    DistributionGroupMode,
    DistributionValueView,
    DistributionScope,
    DistributionSelectMode,
    DistributionCurveStyle,
)
from NepTrainKit.core import query_expr
from NepTrainKit.core.energy_shift import shift_dataset_energy
from NepTrainKit.core.calculator import NepCalculator


@dataclass(frozen=True)
class StructureSyncRule:
    """Declarative instruction that synchronises structure attributes into datasets."""
    dataset_attr: str
    target: str | slice | Callable[[Any], Any]
    collector: Callable[["ResultData", Any, Optional[np.ndarray]], tuple[np.ndarray, npt.NDArray[Any]]]
    precondition: Callable[["ResultData"], bool] = lambda _: True
    dtype: Any = None
    def _resolve_target(self, dataset: Any) -> Any:
        """Return the concrete column selector for ``dataset``."""
        if callable(self.target):
            return self.target(dataset)
        if isinstance(self.target, str):
            return getattr(dataset, self.target)
        return self.target
    def apply(self, result_data: "ResultData", structure_indices: Optional[np.ndarray] = None) -> bool:
        """Execute the rule on ``result_data`` if the precondition passes."""
        dataset = getattr(result_data, self.dataset_attr, None)
        if dataset is None or getattr(dataset, "num", 0) == 0:
            return False
        if not self.precondition(result_data):
            return False
        row_idx, values = self.collector(result_data, dataset, structure_indices)
        if row_idx is None or values is None:
            return False
        row_idx = np.asarray(row_idx, dtype=np.int64)
        if row_idx.size == 0:
            return False
        values = np.asarray(values, dtype=self.dtype or get_storage_float_dtype())
        if values.size == 0:
            return False
        target = self._resolve_target(dataset)
        dataset.all_data[row_idx, target] = values
        data_container = getattr(dataset, "data", None)
        if data_container is not None and hasattr(data_container, "touch"):
            data_container.touch()
        dataset._plot_coord_version = int(getattr(dataset, "_plot_coord_version", 0) or 0) + 1
        return True


def _sync_target_width(dataset: Any) -> int:
    total_cols = dataset.data.all_data.shape[1] if dataset.data.all_data.ndim > 1 else 0
    return max(total_cols - dataset.cols, 0)


def _empty_sync_result(width: int) -> tuple[np.ndarray, npt.NDArray[Any]]:
    return np.array([], dtype=np.int64), np.empty((0, width), dtype=get_storage_float_dtype())


def collect_energy_sync(result_data: "ResultData", dataset: NepPlotData, structure_indices):
    """Collect reference energies for structure-synchronised result datasets."""
    target_width = _sync_target_width(dataset)
    if target_width == 0:
        return _empty_sync_result(0)
    indices = result_data._normalize_structure_indices(structure_indices)
    if indices.size == 0:
        return _empty_sync_result(target_width)
    storage_dtype = get_storage_float_dtype()
    structures = [result_data.structure.all_data[i] for i in indices]
    values = np.array([s.per_atom_energy if s.has_energy else np.nan for s in structures], dtype=storage_dtype).reshape(-1, target_width)
    return indices, values


def collect_force_sync(result_data: "ResultData", dataset: NepPlotData, structure_indices):
    """Collect force values aligned with structure or atom rows."""
    target_width = _sync_target_width(dataset)
    if target_width == 0:
        return _empty_sync_result(0)
    indices = result_data._normalize_structure_indices(structure_indices)
    if indices.size == 0:
        return _empty_sync_result(target_width)
    storage_dtype = get_storage_float_dtype()
    per_atom = dataset._has_atom_groups
    structures = [result_data.structure.all_data[i] for i in indices]
    forces = [s.forces if s.has_forces else np.full((len(s), target_width), np.nan) for s in structures]
    if per_atom:
        row_idx = dataset.convert_index(indices)
        values = np.vstack(forces).astype(storage_dtype, copy=False)
    else:
        row_idx = indices
        values = np.array([np.linalg.norm(force, axis=0) for force in forces], dtype=storage_dtype)
    return row_idx, values


def virial_references(structures, width, *, deepmd=False):
    """Match the per-atom tensor layout of the loaded comparison file."""
    rows = np.full((len(structures), width), np.nan)
    for row, structure in zip(rows, structures):
        if not structure.has_virial:
            continue
        if width == 6:
            row[:] = structure.nep_virial
        elif deepmd:
            row[:] = _deepmd_virial_9(structure.virial) / len(structure)
        else:
            tensor = np.asarray(structure.virial).reshape(-1)
            if tensor.size == 6:
                tensor = tensor[[0, 3, 5, 3, 1, 4, 5, 4, 2]]
            row[:] = tensor / len(structure)
    return rows


def collect_virial_sync(result_data: "ResultData", dataset: NepPlotData, structure_indices):
    """Collect virial tensors for structures that provide virial information."""
    target_width = _sync_target_width(dataset)
    if target_width == 0:
        return _empty_sync_result(0)
    indices = result_data._normalize_structure_indices(structure_indices)
    if indices.size == 0:
        return _empty_sync_result(target_width)
    storage_dtype = get_storage_float_dtype()
    structures = [result_data.structure.all_data[i] for i in indices]
    values = virial_references(structures, target_width, deepmd=isinstance(dataset, DPPlotData)).astype(storage_dtype, copy=False)
    return indices, values


def stress_references(structures, *, spin=False):
    """GPUMD writes the symmetric part of the NEP-Spin tensor to stress.out."""
    if spin:
        tensor = virial_references(structures, 9)
        values = tensor[:, [0, 4, 8, 1, 5, 6]]
        values[:, 3:] = (values[:, 3:] + tensor[:, [3, 7, 2]]) / 2
    else:
        values = virial_references(structures, 6)
    volumes = np.array([s.volume for s in structures])
    scale = np.divide([len(s) for s in structures], volumes,
                      out=np.full(len(volumes), np.nan), where=volumes != 0)
    return values * scale[:, None] * 160.21766208


def collect_stress_sync(result_data: "ResultData", dataset: NepPlotData, structure_indices):
    """Collect stress tensors derived from virials for selected structures."""
    target_width = _sync_target_width(dataset)
    if target_width == 0:
        return _empty_sync_result(0)
    indices = result_data._normalize_structure_indices(structure_indices)
    if indices.size == 0:
        return _empty_sync_result(target_width)
    storage_dtype = get_storage_float_dtype()
    structures = [result_data.structure.all_data[i] for i in indices]
    stress_values = stress_references(structures, spin=getattr(result_data, "is_spin_model", False))
    return indices, stress_values.astype(storage_dtype, copy=False)


class SignalHook:
    """Lightweight, thread-safe pure-Python callback hook mimicking Qt signals."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._slots: list[Callable[..., Any]] = []

    def connect(self, slot: Callable[..., Any]) -> None:
        """Register ``slot`` if not already connected."""
        if not callable(slot):
            raise TypeError(f"SignalHook slot must be callable, got {type(slot).__name__}")
        with self._lock:
            if slot not in self._slots:
                self._slots.append(slot)

    def disconnect(self, slot: Callable[..., Any] | None = None) -> None:
        """Disconnect ``slot``, or clear all slots when ``slot`` is ``None``."""
        with self._lock:
            if slot is None:
                self._slots.clear()
            else:
                self._slots = [existing for existing in self._slots if existing != slot]

    def emit(self, *args: Any, **kwargs: Any) -> None:
        """Invoke all connected slots with ``*args`` and ``**kwargs``."""
        with self._lock:
            slots = tuple(self._slots)
        for slot in slots:
            slot(*args, **kwargs)

    def __len__(self) -> int:
        with self._lock:
            return len(self._slots)


class ResultData(DistributionAnalysisMixin):
    """Manage structures, descriptors, and plots for NEP result files.
    Subclasses implement :meth:`_load_dataset` and expose their plot datasets
    through :py:attr:`datasets`. The class also centralises selection and
    synchronisation utilities shared by the GUI.
    """
    STRUCTURE_SYNC_RULES: dict[str, StructureSyncRule] = {}
    FORCE_CPU_BACKEND = False
    atoms_num_list: npt.NDArray
    _atoms_dataset: StructureData
    _abcs: npt.NDArray[np.float32]
    _angles: npt.NDArray[np.float32]
    def __init__(self,
                 nep_txt_path: Path | None,
                 data_xyz_path: Path,
                 descriptor_path: Path,
                 calculator_factory: Optional[Callable[[str], Any]] = None,
                 import_options: Optional[dict[str, Any]] = None):
        """Initialise the result container with file locations and factories.

        Parameters
        ----------
        nep_txt_path : str or pathlib.Path
            Path to the NEP model file.
        data_xyz_path : str or pathlib.Path
            Path to the trajectory/structure file.
        descriptor_path : str or pathlib.Path
            Destination of cached descriptor values.
        calculator_factory : Callable[[str], Any], optional
            Factory returning a calculator compatible with the subclass.
            Defaults to :class:`NepCalculator`.
        import_options : dict, optional
            Extra keyword arguments forwarded to :func:`import_structures`.
        """
        super().__init__()
        self.updateInfoSignal = SignalHook()
        self.loadFinishedSignal = SignalHook()
        self.predictionStatusSignal = SignalHook()
        self.load_flag=False
        # cooperative cancel for long-running loads
        self.cancel_event = threading.Event()
        self.descriptor_path=Path(descriptor_path)
        self.data_xyz_path=Path(data_xyz_path)
        self.nep_txt_path=Path(nep_txt_path) if nep_txt_path is not None else None
        self._cache_outputs_override: bool | None = None
        self._force_recalculate_outputs = False
        self.select_index=set()
        self._selection_history: list[set[int]] = []
        # Mark structures as "bad/reject" without interfering with selection.
        # Uses original structure indices aligned with StructureData/group_array indices.
        self.reject_index: set[int] = set()
        # Optional pre-fetched structures to skip IO in load_structures
        self._prefetched_structures: Optional[list[Structure]] = None
        # Optional importer options forwarded to importers.import_structures
        self._import_options: dict[str, Any] = dict(import_options or {})
        self.calculator_factory=calculator_factory
        self._structure_sync_rules = dict(getattr(self, "STRUCTURE_SYNC_RULES", {}))
        self._pending_non_physical_indices: list[int] = []
        self._sampler = SparseSampler(self)
        self._abcs = np.empty((0, 3), dtype=np.float32)
        self._angles = np.empty((0, 3), dtype=np.float32)
        self._distribution_cache_key: tuple[Any, ...] | None = None
        self._distribution_analysis: dict[str, Any] = {}
        self._distribution_bin_lookup: dict[tuple[int, str, str, int], list[int]] = {}
        self._distribution_analysis_id: int = 0
        self._thread_affinity: Any = threading.current_thread()
        self._load_origin_thread: Any = None
        self._content_revision = 0
        self._modified_reference_fields: set[str] = set()
        self._dirty_revision = 0
        self._clean_revision = 0
        self._is_unsaved_in_memory = False

    @property
    def is_dirty(self) -> bool:
        """Return whether the dataset has unexported edits or unsaved in-memory data."""
        return bool(
            self._is_unsaved_in_memory
            or self._dirty_revision != self._clean_revision
        )

    def mark_dirty(self) -> None:
        """Mark the dataset as having unexported changes."""
        self._dirty_revision += 1

    def mark_clean(self, *, revision: int | None = None) -> None:
        """Mark the dataset as clean unless newer edits occurred after ``revision``."""
        if revision is not None and int(revision) != int(self._dirty_revision):
            return
        self._clean_revision = int(self._dirty_revision)
        self._is_unsaved_in_memory = False

    @classmethod
    def tr(cls, text: str, disambiguation: str | None = None, n: int = -1) -> str:
        """Return ``text`` translated when Qt's translator is already loaded.

        Stays 100% pure Python in headless environments: never imports ``PySide6``.
        """
        source = str(text)
        qtcore = sys.modules.get("PySide6.QtCore")
        if qtcore is not None:
            app_cls = getattr(qtcore, "QCoreApplication", None)
            if app_cls is not None:
                for klass in cls.__mro__:
                    if klass is object:
                        break
                    translated = app_cls.translate(klass.__name__, source, disambiguation, n)
                    if translated != source:
                        return translated
        return source

    def thread(self) -> Any:
        """Return the logical thread token recorded for compatibility with loader tests."""
        return self._thread_affinity

    def move_to_load_thread(self, thread: Any = None) -> None:
        """Pure-Python compatibility stub recording a loader thread token."""
        if thread is None:
            return
        self._load_origin_thread = self._thread_affinity
        self._thread_affinity = thread

    def _restore_load_thread_affinity(self) -> None:
        """Restore the recorded logical thread token after background loading."""
        origin = self._load_origin_thread
        self._load_origin_thread = None
        if origin is not None:
            self._thread_affinity = origin

    def request_cancel(self):
        """Request cooperative cancel during load. Also forward to calculator."""
        self.cancel_event.set()
        try:
            if hasattr(self, "nep_calc") and self.nep_calc is not None:
                self.nep_calc.cancel()
        except Exception:
            pass
    def reset_cancel(self):
        """Clear the cancellation flag so future operations proceed."""
        self.cancel_event.clear()
    @timeit
    def load_structures(self):
        """Populate :attr:`structure` from disk or a prefetched cache.
        The method honours :attr:`_prefetched_structures` first; otherwise it
        delegates to the importer registry and honours ``import_options``.
        """

        # If structures were provided upfront, use them; otherwise parse from file
        if self._prefetched_structures is not None:
            structures = self._prefetched_structures
        else:
            # Unified path: delegate to importers for all formats, including EXTXYZ.
            # ExtxyzImporter internally uses Structure.iter_read_multiple with cancel support.
            from NepTrainKit.core.io import importers as _imps
            opts = dict(self._import_options)
            opts.setdefault("cancel_event", self.cancel_event)
            structures = _imps.import_structures(self.data_xyz_path.as_posix(), **opts)
        self._atoms_dataset = StructureData(structures)
        self.atoms_num_list = np.array([len(struct) for struct in self.structure.now_data])
        # Cache lattice parameters for all structures to avoid repeated calculations
        self._abcs = np.array([s.abc for s in structures], dtype=np.float32)
        self._angles = np.array([s.angles for s in structures], dtype=np.float32)
    def set_structures(self, structures: list[Structure]):
        """
        Provide pre-parsed structures so load_structures can skip file IO.
        """
        self._prefetched_structures = list(structures)
    def _normalize_structure_indices(self, structure_indices: Sequence[int] | npt.NDArray[Any] | None) -> npt.NDArray[np.int64]:
        """Return indices intersected with the currently active structure set."""
        dataset = getattr(self, "_atoms_dataset", None)
        if dataset is None or dataset.num == 0:
            return np.array([], dtype=np.int64)
        return normalize_structure_indices(dataset.now_indices, structure_indices)
    def _result_completer_cache_lock(self) -> threading.Lock:
        lock = getattr(self, "_result_completer_cache_lock_obj", None)
        if lock is None:
            lock = threading.Lock()
            self._result_completer_cache_lock_obj = lock
        return lock
    def _current_structure_version(self) -> int | None:
        try:
            return int(self.structure.data.version)
        except Exception:
            return None
    def has_completer_cache(self, search_type: SearchType | str | None = None, max_items: int = 50000) -> bool:
        """Return True if a completer cache exists for ``search_type`` and ``max_items``."""
        search_type = StructureData._normalise_search_type(search_type)
        if search_type != SearchType.EXPRESSION:
            return self.structure.has_completer_cache(search_type, max_items=max_items)
        cache = getattr(self, "_expression_completer_cache", None)
        cache_max_items = getattr(self, "_expression_completer_cache_max_items", None)
        cache_version = getattr(self, "_expression_completer_cache_version", None)
        current_version = self._current_structure_version()
        return (
            cache is not None
            and cache_max_items == int(max_items)
            and cache_version is not None
            and current_version is not None
            and int(cache_version) == int(current_version)
        )
    def ensure_completer_cache(self, search_type: SearchType | str | None = None, max_items: int = 50000) -> None:
        """Build and cache completer mappings for the requested search type."""
        search_type = StructureData._normalise_search_type(search_type)
        if search_type != SearchType.EXPRESSION:
            self.structure.ensure_completer_cache(max_items=max_items)
            return
        max_items = int(max_items or 0)
        with self._result_completer_cache_lock():
            current_version = self._current_structure_version()
            if (
                getattr(self, "_expression_completer_cache", None) is not None
                and getattr(self, "_expression_completer_cache_max_items", None) == max_items
                and getattr(self, "_expression_completer_cache_version", None) is not None
                and current_version is not None
                and int(getattr(self, "_expression_completer_cache_version")) == int(current_version)
            ):
                return
            cache = self._build_expression_completer_cache(max_items=max_items)
            self._expression_completer_cache = cache
            self._expression_completer_cache_max_items = max_items
            self._expression_completer_cache_version = 0 if current_version is None else int(current_version)
    def get_completer_cache(self, search_type: SearchType | str | None = None, max_items: int = 50000) -> dict[str, int]:
        """Return cached completer mapping for ``search_type``; builds it if needed."""
        search_type = StructureData._normalise_search_type(search_type)
        if search_type != SearchType.EXPRESSION:
            return self.structure.get_completer_cache(search_type, max_items=max_items)
        try:
            self.ensure_completer_cache(search_type, max_items=max_items)
        except Exception:
            logger.debug(traceback.format_exc())
            return {}
        return dict(getattr(self, "_expression_completer_cache", None) or {})
    @staticmethod
    def _expression_alias(text: str) -> str:
        return query_expr.expression_alias(text)
    @staticmethod
    def _expression_component_aliases(components: Sequence[str]) -> tuple[str, ...]:
        return query_expr.expression_component_aliases(components)
    @staticmethod
    def _normalise_expression_text(expr: str) -> str:
        return query_expr.normalise_expression_text(expr)
    @staticmethod
    def _contains_numeric_component_reference(expr: str) -> bool:
        return query_expr.contains_numeric_component_reference(expr)
    @staticmethod
    def _expression_ast_chain(node: ast.AST) -> tuple[str, ...] | None:
        return query_expr.expression_ast_chain(node)
    @staticmethod
    def _expression_reference_chains(node: ast.AST) -> set[tuple[str, ...]]:
        """Return expression field references without counting nested attributes twice."""
        return query_expr.expression_reference_chains(node)
    @staticmethod
    def _validate_expression_element_usage(node: ast.AST, in_quantifier: bool = False) -> None:
        """Keep the element field categorical and scoped to atom predicates."""
        query_expr.validate_expression_element_usage(node, in_quantifier=in_quantifier)
    @staticmethod
    def _is_allowed_expression_node(node: ast.AST) -> bool:
        return query_expr.is_allowed_expression_node(node)
    @staticmethod
    def _is_expression_predicate(node: ast.AST) -> bool:
        """Return whether an expression node has explicit boolean semantics."""
        return query_expr.is_expression_predicate(node)
    def _discover_expression_fields(
        self,
        structure_indices: npt.NDArray[np.int64],
    ) -> tuple[dict[str, tuple[FieldSpec, Any]], dict[str, tuple[FieldSpec, str]]]:
        return query_expr.discover_expression_fields(self, structure_indices)
    def _build_expression_completer_cache(self, max_items: int = 50000) -> dict[str, int]:
        return query_expr.build_expression_completer_cache(self, max_items=max_items)
    def _build_expression_builtin_values(
        self,
        active_indices: npt.NDArray[np.int64],
        references: set[tuple[str, ...]] | None = None,
    ) -> tuple[dict[str, npt.NDArray[Any]], dict[str, dict[str, npt.NDArray[Any]]]]:
        return query_expr.build_expression_builtin_values(self, active_indices, references=references)
    @staticmethod
    def _resolve_expression_component(
        token: str | None,
        components: Sequence[str],
        label: str,
    ) -> tuple[str, int | None]:
        return query_expr.resolve_expression_component(token, components, label)
    @staticmethod
    def _expression_component_values(
        matrix: npt.NDArray[np.float64],
        selector: tuple[str, int | None],
    ) -> npt.NDArray[np.float64]:
        return query_expr.expression_component_values(matrix, selector)
    @staticmethod
    def _apply_expression_reduction(
        matrix: npt.NDArray[np.float64],
        selector: tuple[str, int | None],
        aggregate_atomwise: bool,
    ) -> float:
        return query_expr.apply_expression_reduction(matrix, selector, aggregate_atomwise)
    def _dataset_expression_values(
        self,
        dataset: Any,
        spec: FieldSpec,
        component_token: str | None,
        view: str,
        active_indices: npt.NDArray[np.int64],
        atomwise: bool = False,
    ) -> npt.NDArray[np.float64] | dict[int, npt.NDArray[np.float64]]:
        return query_expr.dataset_expression_values(
            dataset,
            spec,
            component_token,
            view,
            active_indices,
            atomwise=atomwise,
        )
    def _atomic_expression_values(
        self,
        prop_name: str,
        spec: FieldSpec,
        component_token: str | None,
        active_indices: npt.NDArray[np.int64],
        atomwise: bool = False,
    ) -> npt.NDArray[np.float64] | dict[int, npt.NDArray[np.float64]]:
        return query_expr.atomic_expression_values(
            self,
            prop_name,
            spec,
            component_token,
            active_indices,
            atomwise=atomwise,
        )
    def _resolve_expression_reference(
        self,
        chain: tuple[str, ...],
        builtin_values: Mapping[str, npt.NDArray[Any]],
        element_values: Mapping[str, Mapping[str, npt.NDArray[Any]]],
        dataset_fields: Mapping[str, tuple[FieldSpec, Any]],
        atomic_fields: Mapping[str, tuple[FieldSpec, str]],
        active_indices: npt.NDArray[np.int64],
        atomwise: bool = False,
    ) -> npt.NDArray[Any] | dict[int, npt.NDArray[Any]]:
        return query_expr.resolve_expression_reference(
            self,
            chain,
            builtin_values,
            element_values,
            dataset_fields,
            atomic_fields,
            active_indices,
            atomwise=atomwise,
        )
    def _eval_expression_quantifier(
        self,
        node: ast.Call,
        builtin_values: Mapping[str, npt.NDArray[Any]],
        element_values: Mapping[str, Mapping[str, npt.NDArray[Any]]],
        dataset_fields: Mapping[str, tuple[FieldSpec, Any]],
        atomic_fields: Mapping[str, tuple[FieldSpec, str]],
        active_indices: npt.NDArray[np.int64],
    ) -> npt.NDArray[np.bool_]:
        """Evaluate a predicate per atom before reducing it to a structure mask."""
        return query_expr.eval_expression_quantifier(
            self,
            node,
            builtin_values,
            element_values,
            dataset_fields,
            atomic_fields,
            active_indices,
        )
    def _eval_expression_ast(
        self,
        node: ast.AST,
        builtin_values: Mapping[str, npt.NDArray[Any]],
        element_values: Mapping[str, Mapping[str, npt.NDArray[Any]]],
        dataset_fields: Mapping[str, tuple[FieldSpec, Any]],
        atomic_fields: Mapping[str, tuple[FieldSpec, str]],
        active_indices: npt.NDArray[np.int64],
        reference_values: Mapping[tuple[str, ...], Any] | None = None,
    ) -> Any:
        return query_expr.eval_expression_ast(
            self,
            node,
            builtin_values,
            element_values,
            dataset_fields,
            atomic_fields,
            active_indices,
            reference_values=reference_values,
        )
    def _search_expression(self, expr: str) -> list[int]:
        return query_expr.evaluate_dataset_expression(self, expr)
    def search_config(self, config: str, search_type: SearchType) -> list[int]:
        """Return structure indices matching the selected search mode."""
        search_type = StructureData._normalise_search_type(search_type)
        if search_type == SearchType.EXPRESSION:
            return self._search_expression(config)
        return self.structure.search_config(config, search_type)

    def search_structures(self, filter_spec):
        """Evaluate a typed composite structure filter without changing selection."""
        from NepTrainKit.core.search import StructureFilterEngine

        return StructureFilterEngine.evaluate(self, filter_spec)
    def sync_structures(self, fields: Iterable[str] | None = None, structure_indices: Sequence[int] | None = None) -> None:
        """Apply registered :class:`StructureSyncRule` objects to datasets.

        Parameters
        ----------
        fields : Iterable[str] or str, optional
            Subset of rule names to apply. ``None`` means all registered rules.
        structure_indices : Sequence[int], optional
            Visible structure indices affected by the update. ``None`` uses all
            active structures.
        """

        if not getattr(self, '_structure_sync_rules', None):
            return
        dataset = getattr(self, '_atoms_dataset', None)
        if dataset is None or dataset.num == 0:
            return
        indices = self._normalize_structure_indices(structure_indices)
        if isinstance(fields, str):
            field_iter = [fields]
        elif fields is None:
            field_iter = list(self._structure_sync_rules.keys())
        else:
            field_iter = list(fields)
        if "force" in field_iter and "force_vector" not in field_iter:
            field_iter.append("force_vector")
        changed = False
        applied_targets: set[tuple[int, Any]] = set()
        for name in field_iter:
            rule = self._structure_sync_rules.get(name)
            if rule is None:
                continue
            target_dataset = getattr(self, rule.dataset_attr, None)
            dedup_key = (id(target_dataset), rule.collector) if target_dataset is not None else None
            if dedup_key is not None and dedup_key in applied_targets:
                self._modified_reference_fields.add(name)
                continue
            if rule.apply(self, indices):
                changed = True
                self._modified_reference_fields.add(name)
                if dedup_key is not None:
                    applied_targets.add(dedup_key)
        if changed:
            self._structure_content_changed()

    def _structure_content_changed(self) -> None:
        self.structure.data.touch()
        self._content_revision += 1
        self.mark_dirty()
        self.updateInfoSignal.emit()
    def write_prediction(self):
        """Create a ``nep.in`` stub when large datasets require prediction mode.
        The GUI expects a ``nep.in`` file to mark prediction runs for large
        (>1000) structure collections.
        """
        if not self.cache_outputs_enabled():
            return
        if self.atoms_num_list.shape[0] > 1000:
            #
            if not self.data_xyz_path.with_name("nep.in").exists():
                with open(self.data_xyz_path.with_name("nep.in"),
                          "w", encoding="utf8") as f:
                    f.write("prediction 1 ")

    def set_cache_outputs_override(self, enabled: bool | None) -> None:
        """Override cache persistence for this result instance only."""
        self._cache_outputs_override = (
            None if enabled is None else bool(enabled)
        )

    def cache_outputs_enabled(self) -> bool:
        """Return whether loader-generated cache files should be written."""
        if self._cache_outputs_override is not None:
            return self._cache_outputs_override
        return bool(Config.getboolean("io", "cache_outputs", True))

    def _can_load_without_calculator(self) -> bool:
        """Return whether this result can be loaded from existing outputs alone."""
        return False

    def _calculation_backend(self) -> NepBackend:
        """Resolve the backend used when this result requires calculations."""
        if self.FORCE_CPU_BACKEND:
            return NepBackend.CPU
        return get_configured_nep_backend()

    def _prepare_load(self) -> bool:
        """Resolve inputs that require reading structures before calculation."""
        return False

    def load(self):
        """Load structures, descriptors, and dataset arrays in sequence.
        The routine instantiates a calculator (optionally via ``calculator_factory``),
        parses structures, and then delegates to subclass hooks for descriptors and
        dataset-specific properties.
        """
        try:
            structures_loaded = self._prepare_load()
            if self.cancel_event.is_set() or self.nep_txt_path is None:
                self.nep_calc = None
            elif self._can_load_without_calculator():
                self.nep_calc = None
                if self.descriptor_path.exists():
                    status = (
                        "Loading existing official NEP .out files without opening "
                        "the model."
                    )
                    notify = MessageManager.send_info_message
                else:
                    status = (
                        "Loading existing official NEP .out files without opening "
                        "the model. descriptor.out is missing, so descriptor plots "
                        "and FPS are unavailable. Install a nep-adapters version that "
                        "supports this model to generate descriptors."
                    )
                    notify = MessageManager.send_warning_message
                self.predictionStatusSignal.emit(status)
                notify(status)
            else:
                calculation_backend = self._calculation_backend()
                # Calculator injection (default to NEP). Subclasses can pass in a factory for other ML potentials.
                if self.calculator_factory is None:
                    self.nep_calc = NepCalculator(
                        model_file=self.nep_txt_path.as_posix(),
                        backend=calculation_backend,
                        chunk_max_atoms=Config.getint("nep", "chunk_max_atoms", 100000),
                    )
                else:
                    # Factory is responsible for creating a calculator compatible with this ResultData subclass.
                    # Never silently fall back to NepCalculator when an explicit custom factory fails.
                    try:
                        self.nep_calc = self.calculator_factory(self.nep_txt_path.as_posix())
                    except NepAdaptersError:
                        self.nep_calc = None
                        raise
                    except Exception as error:
                        self.nep_calc = None
                        raise RuntimeError(
                            f"Failed to initialize custom calculator ({self.nep_txt_path.name}): {error}"
                        ) from error
                selection = getattr(self.nep_calc, "selection", None)
                if self.FORCE_CPU_BACKEND:
                    MessageManager.send_info_message(
                        "Dipole and polarizability models are CPU-only; "
                        "NepTrainKit will use CPU regardless of the selected NEP backend."
                    )
                elif selection is not None and selection.requested is NepBackend.AUTO:
                    if selection.resolved is NepBackend.CUDA:
                        MessageManager.send_info_message(
                            "NEP Auto selected CUDA acceleration for this model."
                        )
                    else:
                        detail = getattr(selection.cuda_status, "detail", selection.reason)
                        MessageManager.send_warning_message(
                            "NEP Auto selected CPU because CUDA is unavailable "
                            f"({detail}). The calculation will continue on CPU. "
                            "To enable CUDA, install a Linux CPU+CUDA nep-adapters wheel "
                            "with a compatible NVIDIA driver."
                        )
            if not structures_loaded:
                self.load_structures()
            # Pre-build completer caches so UI mode switching remains smooth for large datasets.
            if not self.cancel_event.is_set():
                try:
                    max_items = Config.getint("widget", "completer_max_items", 50000)
                except Exception:
                    max_items = 50000
                try:
                    self.structure.ensure_completer_cache(max_items=max_items)
                except Exception:
                    logger.debug(traceback.format_exc())
            if self._atoms_dataset.num!=0:
                if not self.cancel_event.is_set():
                    self._load_descriptors()
                if not self.cancel_event.is_set():
                    self._load_dataset()
                if not self.cancel_event.is_set():
                    try:
                        self.get_completer_cache(SearchType.EXPRESSION, max_items=max_items)
                    except Exception:
                        logger.debug(traceback.format_exc())
                if not self.cancel_event.is_set():
                    self.load_flag=True
            else:
                MessageManager.send_warning_message("No structures were loaded.")
        except NepAdaptersError as error:
            logger.error(traceback.format_exc())
            message = (
                f"NEP calculation failed [{error.code}]: {error} "
                "Check the selected backend, model type, spin fields, and chunk size."
            )
            self.predictionStatusSignal.emit(message)
            MessageManager.send_error_message(message)
        except Exception as error:
            logger.error(traceback.format_exc())
            message = f"Failed to load dataset: {error}"
            self.predictionStatusSignal.emit(message)
            MessageManager.send_error_message(message)
        try:
            self._restore_load_thread_affinity()
        except RuntimeError:
            logger.error(traceback.format_exc())
        self.loadFinishedSignal.emit()
    def _load_dataset(self):
        """Populate subclass-specific datasets (must be implemented by subclasses)."""
        raise NotImplementedError()
    @property
    def datasets(self) -> list["NepPlotData"]:
        """Return the plot datasets exposed by the subclass."""
        raise NotImplementedError()
    @property
    def descriptor(self):
        """Return the descriptor dataset prepared in :meth:`_load_descriptors`."""
        return self._descriptor_dataset
    @property
    def num(self):
        """Return the number of active structures in the dataset."""
        return self._atoms_dataset.num
    @property
    def structure(self):
        """Return the :class:`StructureData` wrapper for the active structures."""
        return self._atoms_dataset

    @property
    def abcs(self) -> npt.NDArray[np.float32]:
        """Return the cached lattice vector lengths (a, b, c) for all structures."""
        return self._abcs

    @property
    def angles(self) -> npt.NDArray[np.float32]:
        """Return the cached lattice angles (alpha, beta, gamma) for all structures."""
        return self._angles

    @staticmethod
    def _format_model_name(path: Path | None) -> str | None:
        """Return a concise display name for a model path."""
        if path is None:
            return None
        name = Path(path).name
        if name.lower() == "nep89.txt":
            return "NEP89"
        return name

    @property
    def uses_imported_predictions(self) -> bool:
        """Return whether displayed predictions come from imported offline files."""
        return False

    @property
    def nep_switch_updates_descriptors_only(self) -> bool:
        """Return whether switching NEP models updates only descriptors."""
        return False

    @property
    def prediction_source(self) -> str:
        """Identify the origin of displayed energy/force/virial predictions."""
        if getattr(self, "outputs_only", False):
            return "nep_outputs_only"
        if getattr(self, "nep_calc", None) is None and self.nep_txt_path is not None:
            return "nep_cached"
        if self.nep_txt_path is not None:
            return "nep"
        return "none"

    @property
    def prediction_fallback_to_nep(self) -> bool:
        """Return whether offline predictions fell back to NEP calculation."""
        return False

    @property
    def prediction_fallback_reason(self) -> str | None:
        """Return why NEP fallback occurred, if applicable."""
        return None

    @property
    def prediction_model_path(self) -> Path | None:
        """Return the model file responsible for predictions, if any."""
        if self.uses_imported_predictions:
            return None
        return self.nep_txt_path

    @property
    def prediction_model_name(self) -> str | None:
        """Return a display label for the prediction source model."""
        return self._format_model_name(self.prediction_model_path)

    @property
    def descriptor_source(self) -> str:
        """Return whether descriptors came from disk, NEP calculation, or are absent."""
        return str(getattr(self, "_descriptor_source", "none"))

    @property
    def descriptor_model_path(self) -> Path | None:
        """Return the NEP model file associated with descriptors."""
        return self.nep_txt_path

    @property
    def descriptor_model_name(self) -> str | None:
        """Return a display label for the descriptor model."""
        return self._format_model_name(self.descriptor_model_path)

    @property
    def provenance_summary(self) -> dict[str, Any]:
        """Return structured provenance describing prediction and descriptor sources."""
        return {
            "uses_imported_predictions": self.uses_imported_predictions,
            "prediction_source": self.prediction_source,
            "prediction_fallback_to_nep": self.prediction_fallback_to_nep,
            "prediction_fallback_reason": self.prediction_fallback_reason,
            "prediction_model_path": (
                self.prediction_model_path.as_posix()
                if self.prediction_model_path is not None
                else None
            ),
            "prediction_model_name": self.prediction_model_name,
            "descriptor_source": self.descriptor_source,
            "descriptor_model_path": (
                self.descriptor_model_path.as_posix()
                if self.descriptor_model_path is not None
                else None
            ),
            "descriptor_model_name": self.descriptor_model_name,
        }

    def get_reference_per_atom_energy_array(self, use_active: bool = False) -> npt.NDArray[np.float64]:
        """Return reference per-atom energies as a flat float64 array."""
        dataset = getattr(self, "energy", None)
        if dataset is None or getattr(dataset, "cols", 0) == 0:
            return np.array([], dtype=np.float64)
        data = dataset.now_data if use_active else dataset.all_data
        if data.size == 0:
            return np.array([], dtype=np.float64)
        return np.asarray(data[:, dataset.x_cols], dtype=np.float64).reshape(-1)

    def get_predicted_per_atom_energy_array(self, use_active: bool = False) -> npt.NDArray[np.float64]:
        """Return predicted per-atom energies as a flat float64 array."""
        dataset = getattr(self, "energy", None)
        if dataset is None or getattr(dataset, "cols", 0) == 0:
            return np.array([], dtype=np.float64)
        data = dataset.now_data if use_active else dataset.all_data
        if data.size == 0:
            return np.array([], dtype=np.float64)
        return np.asarray(data[:, dataset.y_cols], dtype=np.float64).reshape(-1)

    def _selection_bounds(self) -> tuple[npt.NDArray[np.bool_], int]:
        return self.structure.data.mask_array, len(self.structure.all_data)

    def _emit_if_changed(self, changed: bool) -> bool:
        if changed:
            self.updateInfoSignal.emit()
        return changed

    def is_select(self, i: int) -> bool:
        """Return ``True`` if the structure index is marked as selected."""
        return i in self.select_index

    def _active_selection(self, indices: Iterable[int]) -> set[int]:
        """Return valid active structure indices from ``indices``."""
        mask, total = self._selection_bounds()
        return filter_active_selection(indices, mask, total)

    def _set_selection(self, selected: set[int], *, record: bool = True) -> bool:
        """Replace the selection, optionally recording one undo step."""
        mask, total = self._selection_bounds()
        return self._emit_if_changed(
            set_selection_state(self.select_index, self._selection_history, selected, mask, total, record=record)
        )

    @property
    def can_undo_selection(self) -> bool:
        """Return whether a previous selection state is available."""
        return bool(self._selection_history)

    def clear_selection_history(self) -> None:
        """Drop stored selection undo states."""
        self._selection_history.clear()

    def clear_selection(self) -> bool:
        """Empty the selection and its undo history, notifying listeners."""
        mask, total = self._selection_bounds()
        return self._emit_if_changed(clear_selection_state(self.select_index, self._selection_history, mask, total))

    def undo_selection(self) -> bool:
        """Restore the previous selection state."""
        mask, total = self._selection_bounds()
        return self._emit_if_changed(undo_selection_state(self.select_index, self._selection_history, mask, total))

    def select(self, indices: Sequence[int] | int) -> None:
        """Mark structures denoted by ``indices`` as selected."""
        mask, total = self._selection_bounds()
        self._emit_if_changed(select_indices(self.select_index, self._selection_history, indices, mask, total))

    def uncheck(self, indices: Sequence[int] | int) -> None:
        """Remove structures denoted by ``indices`` from the selection set."""
        mask, total = self._selection_bounds()
        self._emit_if_changed(uncheck_indices(self.select_index, self._selection_history, indices, mask, total))

    def inverse_select(self) -> None:
        """Invert the current selection over the active structure set."""
        mask, total = self._selection_bounds()
        self._emit_if_changed(
            inverse_selection(self.select_index, self._selection_history, self.structure.data.now_indices, mask, total)
        )

    def apply_selection(self, indices: Iterable[int], mode: str) -> bool:
        """Apply one cached result to selection as a single undoable change."""
        mask, total = self._selection_bounds()
        return self._emit_if_changed(
            apply_selection_mode(self.select_index, self._selection_history, indices, mode, mask, total)
        )

    def select_structures_by_index(self, index_expression: str, use_origin: bool = True) -> list[int]:
        """Resolve an index expression into raw structure indices."""
        return _select_structures_by_index(getattr(self, "structure", None), index_expression, use_origin=use_origin)

    def select_structures_by_range(
        self,
        dataset: "NepPlotData",
        x_min: float,
        x_max: float,
        y_min: float,
        y_max: float,
        use_and: bool = True,
    ) -> list[int]:
        """Return structure indices whose scatter positions fall in the given bounds."""
        return _select_structures_by_range(dataset, x_min, x_max, y_min, y_max, use_and=use_and)

    def select_structures_by_lattice_range(
        self,
        a_range: tuple[float, float],
        b_range: tuple[float, float],
        c_range: tuple[float, float],
        alpha_range: tuple[float, float],
        beta_range: tuple[float, float],
        gamma_range: tuple[float, float],
    ) -> list[int]:
        """Return structure indices whose lattice parameters fall within the given ranges."""
        return _select_structures_by_lattice_range(
            self.structure.now_indices,
            self.structure.group_array.now_data,
            self._abcs,
            self._angles,
            a_range,
            b_range,
            c_range,
            alpha_range,
            beta_range,
            gamma_range,
        )

    def get_selected_structures(self) -> list[Structure]:
        """Return the selected structures in the order of their raw index."""
        return _get_selected_structures(self.structure, self.select_index)

    def prepare_export(self, scope: str, *, npy: bool = False, index: int | None = None):
        """Freeze export contents before dispatching a background writer."""
        if scope not in ("all", "selected", "active", "removed") and not (
            scope == "current" and npy and index is not None
        ):
            raise ValueError(f"Unsupported export scope: {scope}")
        return snapshot_export_callable(self, scope, npy=npy, index=index)

    def _export_type_map(self):
        return _export_type_map_impl(self.structure.all_data.tolist())

    @staticmethod
    def _export_npy_subset(target, structures, type_map, npy_format, group_by_config_type, mixed_atom_numb_pad):
        _export_npy_subset_impl(
            target,
            structures,
            type_map,
            npy_format,
            group_by_config_type,
            mixed_atom_numb_pad,
            npy_writer=save_npy_structure,
        )

    def export_selected_xyz(self, save_file_path: str | Path, *, _structures=None) -> None:
        """Write the currently selected structures to ``save_file_path``."""
        structures = self.get_selected_structures() if _structures is None else _structures
        _export_selected_xyz(structures, save_file_path, extxyz_writer=write_structures_extxyz_atomic)

    def export_selected_npy(
        self,
        save_path: str | Path,
        *,
        _structures=None,
        _type_map=None,
        npy_format: str = "standard",
        group_by_config_type: bool = True,
        mixed_atom_numb_pad: int | None = None,
    ) -> None:
        """Export selected structures as a DeepMD-style ``deepmd/npy`` dataset."""
        selected = self.get_selected_structures() if _structures is None else _structures
        type_map = self._export_type_map() if _structures is None else _type_map
        _export_selected_npy(
            selected,
            save_path,
            type_map=type_map,
            npy_format=npy_format,
            group_by_config_type=group_by_config_type,
            mixed_atom_numb_pad=mixed_atom_numb_pad,
            npy_writer=save_npy_structure,
        )

    def export_active_xyz(self, save_file_path: str | Path, *, _structures=None) -> None:
        """Write active (non-removed) structures to ``save_file_path``."""
        active = self.structure.now_data if _structures is None else _structures
        _export_active_xyz(active, save_file_path, extxyz_writer=write_structures_extxyz_atomic)
        if _structures is None and len(active) > 0:
            self.mark_clean()

    def export_active_npy(
        self,
        save_path: str | Path,
        *,
        _structures=None,
        _type_map=None,
        npy_format: str = "standard",
        group_by_config_type: bool = True,
        mixed_atom_numb_pad: int | None = None,
    ) -> None:
        """Export active (non-removed) structures as a DeepMD-style ``deepmd/npy`` dataset."""
        active = self.structure.now_data.tolist() if _structures is None else _structures
        type_map = self._export_type_map() if _structures is None else _type_map
        _export_active_npy(
            active,
            save_path,
            type_map=type_map,
            npy_format=npy_format,
            group_by_config_type=group_by_config_type,
            mixed_atom_numb_pad=mixed_atom_numb_pad,
            npy_writer=save_npy_structure,
        )
        if _structures is None and len(active) > 0:
            self.mark_clean()

    def export_removed_xyz(self, save_file_path: str | Path, *, _structures=None) -> None:
        """Write removed structures (if any) to ``save_file_path``."""
        removed = self.structure.remove_data if _structures is None else _structures
        _export_removed_xyz(removed, save_file_path, extxyz_writer=write_structures_extxyz_atomic)

    def export_removed_npy(
        self,
        save_path: str | Path,
        *,
        _structures=None,
        _type_map=None,
        npy_format: str = "standard",
        group_by_config_type: bool = True,
        mixed_atom_numb_pad: int | None = None,
    ) -> None:
        """Export removed structures as a DeepMD-style ``deepmd/npy`` dataset."""
        removed = self.structure.remove_data.tolist() if _structures is None else _structures
        type_map = self._export_type_map() if _structures is None else _type_map
        _export_removed_npy(
            removed,
            save_path,
            type_map=type_map,
            npy_format=npy_format,
            group_by_config_type=group_by_config_type,
            mixed_atom_numb_pad=mixed_atom_numb_pad,
            npy_writer=save_npy_structure,
        )

    def export_current_npy(
        self,
        save_path: str | Path,
        index: int,
        *,
        _structures=None,
        _type_map=None,
        npy_format: str = "standard",
        group_by_config_type: bool = True,
        mixed_atom_numb_pad: int | None = None,
    ) -> None:
        """Export a single structure as DeepMD-style ``deepmd/npy`` dataset."""
        structure = self.get_atoms(index) if _structures is None else _structures[0]
        type_map = self._export_type_map() if _structures is None else _type_map
        _export_current_npy(
            structure,
            save_path,
            index,
            type_map=type_map,
            npy_format=npy_format,
            group_by_config_type=group_by_config_type,
            mixed_atom_numb_pad=mixed_atom_numb_pad,
            npy_writer=save_npy_structure,
        )

    def export_model_extxyz(self, save_path: str | Path, *, _groups=None) -> None:
        """Export active and removed structures into ``save_path`` folder as extxyz."""
        active, removed = (self.structure.now_data, self.structure.remove_data) if _groups is None else _groups
        _export_model_extxyz(active, removed, save_path, extxyz_writer=write_structures_extxyz_atomic)
        if _groups is None:
            self.mark_clean()

    def export_model_npy(
        self,
        save_path: str | Path,
        *,
        _groups=None,
        _type_map=None,
        npy_format: str = "standard",
        group_by_config_type: bool = True,
        mixed_atom_numb_pad: int | None = None,
    ) -> None:
        """Export active and removed structures into ``save_path`` folder as deepmd/npy."""
        active_structures, removed_structures = (
            (self.structure.now_data.tolist(), self.structure.remove_data.tolist()) if _groups is None else _groups
        )
        type_map = self._export_type_map() if _groups is None else _type_map
        _export_model_npy(
            active_structures,
            removed_structures,
            save_path,
            type_map=type_map,
            npy_format=npy_format,
            group_by_config_type=group_by_config_type,
            mixed_atom_numb_pad=mixed_atom_numb_pad,
            npy_writer=save_npy_structure,
            on_skipped_existing=lambda export_target: MessageManager.send_warning_message(
                self.tr(
                    "Skipped empty DeepMD export group. Existing files were kept: {path}"
                ).format(path=export_target)
            ),
        )
        if _groups is None and (active_structures or removed_structures):
            self.mark_clean()

    def export_model_xyz(self, save_path: str | Path) -> None:
        """Export active and removed structures into ``save_path`` folder."""
        self.export_model_extxyz(save_path)

    def get_atoms(self, index: int):
        """Return the ASE atoms object for the original ``index``."""
        mapped = self.structure.convert_index(index)
        return self.structure.all_data[mapped][0]

    def _all_sync_datasets(self) -> list[Any]:
        """Return deduplicated visible and auxiliary datasets for mask sync."""
        datasets: list[Any] = []
        seen: set[int] = set()
        for dataset in self.datasets:
            if dataset is not None and id(dataset) not in seen:
                seen.add(id(dataset))
                datasets.append(dataset)
        for attr in (
            "_force_vector_dataset",
            "_spin_force_vector_dataset",
            "_mforce_vector_dataset",
            "_stress_dataset",
        ):
            dataset = getattr(self, attr, None)
            if dataset is not None and id(dataset) not in seen:
                seen.add(id(dataset))
                datasets.append(dataset)
        return datasets

    def remove(self, i: int) -> None:
        """Remove the structure ``i`` across all datasets."""
        if isinstance(i, (int, np.integer)):
            target: int | list[int] = int(i)
            removed_indices = [target]
        elif isinstance(i, np.ndarray):
            removed_indices = [int(idx) for idx in i.ravel().tolist()]
            target = removed_indices
        else:
            removed_indices = [int(idx) for idx in i]
            target = removed_indices
        before_version = getattr(getattr(self.structure, "data", None), "version", None)
        remove_across_datasets(self.structure, self._all_sync_datasets(), target)
        if removed_indices and getattr(self, "select_index", None):
            self.select_index.difference_update(removed_indices)
        after_version = getattr(getattr(self.structure, "data", None), "version", None)
        if before_version != after_version:
            self.mark_dirty()
        self.updateInfoSignal.emit()

    @property
    def is_revoke(self) -> bool:
        """Return ``True`` if any structures have been removed."""
        return self.structure.remove_data.size != 0

    def revoke(self) -> None:
        """Undo the most recent removal across structures and datasets."""
        before_version = getattr(getattr(self.structure, "data", None), "version", None)
        revoke_across_datasets(self.structure, self._all_sync_datasets())
        after_version = getattr(getattr(self.structure, "data", None), "version", None)
        if before_version != after_version:
            self.mark_dirty()
        self.updateInfoSignal.emit()

    @timeit
    def delete_selected(self):
        """Remove and clear all currently selected structures."""
        self.remove(list(self.select_index))
        self.select_index.clear()
        self._selection_history.clear()
        self.updateInfoSignal.emit()
    def iter_non_physical_structure_indices(self, radius_coefficient: float):
        """Yield progress increments while collecting non-physical structures."""
        from NepTrainKit.core.audit.neighbor_scan import (
            find_scaled_radii_collision_structure_indices,
        )

        active_indices = self.structure.now_indices
        geometry = self.structure.geometry_snapshot(active_indices)
        pending = list(
            find_scaled_radii_collision_structure_indices(
                geometry,
                float(radius_coefficient),
            )
        )
        for _ in active_indices:
            yield 1
        self._pending_non_physical_indices = pending

    def consume_non_physical_structure_indices(self) -> list[int]:
        """Return and clear indices collected by the non-physical scan."""
        indices = getattr(self, "_pending_non_physical_indices", [])
        self._pending_non_physical_indices = []
        return list(indices)

    def iter_unbalanced_force_indices(self, threshold: float):
        """Yield progress units while collecting structures with non-zero net force.

        Parameters
        ----------
        threshold : float
            Minimum allowed magnitude of the summed force vector |ΣF|. Structures
            whose net force exceeds this value are recorded for later selection.
        """
        structures = self.structure.now_data
        group_array = self.structure.group_array.now_data
        pending: list[int] = []
        if structures.size == 0:
            return
        thr = float(threshold)
        for structure, index in zip(structures, group_array):
            if getattr(structure, "has_forces", False):
                try:
                    forces = np.asarray(structure.forces, dtype=np.float64)
                    if forces.size != 0:
                        net = forces.sum(axis=0)
                        norm = float(np.linalg.norm(net))
                        if norm > thr:
                            pending.append(int(index))
                except Exception:
                    logger.debug(traceback.format_exc())
            yield 1
        self._pending_unbalanced_force_indices = pending

    def consume_unbalanced_force_indices(self) -> list[int]:
        """Return and clear indices collected by the net-force scan."""
        indices = getattr(self, "_pending_unbalanced_force_indices", [])
        self._pending_unbalanced_force_indices = []
        return list(indices)

    def sparse_descriptor_selection(
        self,
        n_samples: int,
        distance: float,
        restrict_to_selection: bool = False,
    ) -> tuple[list[int], bool]:
        """Return FPS-selected structure indices and whether they should be deselected."""
        return _sparse_descriptor_selection(
            getattr(self, "descriptor", None),
            self.select_index,
            n_samples,
            distance,
            restrict_to_selection=restrict_to_selection,
            fps_fn=farthest_point_sampling,
        )




    def sparse_point_selection(
        self,
        n_samples: int,
        distance: float,
        descriptor_source: str = "reduced",
        restrict_to_selection: bool = False,
        training_path: str | None = None,
        sampling_mode: str = "count",
        r2_threshold: float = 0.9,
        selection_strategy: str = "global",
        physics_count_mode: str = "limit",
        coverage_radius: float = 0.25,
    ) -> tuple[list[int], bool]:
        """Delegate sparse sampling to the sampler helper."""
        return self._sampler.sparse_point_selection(
            n_samples=n_samples,
            distance=distance,
            descriptor_source=descriptor_source,
            restrict_to_selection=restrict_to_selection,
            training_path=training_path,
            sampling_mode=sampling_mode,
            r2_threshold=r2_threshold,
            selection_strategy=selection_strategy,
            physics_count_mode=physics_count_mode,
            coverage_radius=coverage_radius,
        )

    def recommend_physics_sample_count(
        self,
        *,
        restrict_to_selection: bool = False,
        training_path: str | None = None,
        policy: str = "balanced",
    ):
        """Return a descriptor-coverage recommendation for physics-aware FPS."""
        return self._sampler.recommend_physics_sample_count(
            restrict_to_selection=restrict_to_selection,
            training_path=training_path,
            policy=policy,
        )

    def export_descriptor_data(self, path: str | Path, *, indices: Iterable[int] | None = None) -> None:
        """Write descriptor values for the captured or current selection."""
        _export_descriptor_data(
            self.select_index if indices is None else indices,
            getattr(self, "descriptor", None),
            path,
            energy=getattr(self, "energy", None),
        )

    def get_editable_structure_tags(self) -> set[str]:
        """Return the editable tags for currently selected structures."""
        selected = self.get_selected_structures()
        tags = {item for structure in selected for item in structure.get_prop_key(True, True)}
        tags.discard("species")
        tags.discard("species_id")
        tags.discard("pos")
        return tags

    def update_structure_metadata(
        self,
        remove_tags: Iterable[str],
        new_tag_info: Mapping[str, str],
        rename_map: Mapping[str, str] | None = None,
    ) -> None:
        """Apply metadata removals, additions, and key renames to the selected structures."""
        selected_structures = self.get_selected_structures()
        if not selected_structures:
            MessageManager.send_info_message("No data selected!")
            return

        remove_tags = tuple(remove_tags)

        for structure in selected_structures:
            for new_tag, value_text in new_tag_info.items():
                if value_text is None:
                    continue
                value_text = value_text.strip()
                if value_text == "":
                    continue
                try:
                    value = json.loads(value_text)
                    if isinstance(value, list):
                        value = np.array(value)
                except Exception:
                    try:
                        value = float(value_text)
                    except Exception:
                        value = value_text
                if new_tag in {"energy", "energy_original"} and isinstance(value, (float, int, np.number)):
                    value = float(np.float64(value))
                structure.additional_fields[new_tag] = value

            if rename_map:
                for old_key, new_key in rename_map.items():
                    if not new_key or old_key == new_key:
                        continue

                    if old_key in structure.additional_fields:
                        value = structure.additional_fields.pop(old_key)
                        structure.additional_fields[new_key] = value
                        continue

                    if old_key in structure.atomic_properties:
                        value = structure.atomic_properties.pop(old_key)
                        structure.atomic_properties[new_key] = value

                        old_descriptor = None
                        for prop in structure.properties:
                            if prop.get("name") == old_key:
                                old_descriptor = prop
                                break
                        if old_descriptor is not None:
                            if new_key != old_key:
                                structure.properties = [
                                    prop for prop in structure.properties if prop.get("name") != new_key
                                ]
                            old_descriptor["name"] = new_key

            for remove_tag in remove_tags:
                if remove_tag in structure.additional_fields:
                    structure.additional_fields.pop(remove_tag)
                elif remove_tag in structure.atomic_properties:
                    structure.remove_atomic_properties(remove_tag)

        fields = set(remove_tags) | set(new_tag_info) | set((rename_map or {}).keys()) | set((rename_map or {}).values())
        if "forces" in fields:
            fields.add("force")
        if "virial" in fields:
            fields.add("stress")
        revision = self._content_revision
        self.sync_structures(fields.intersection(self._structure_sync_rules), list(self.select_index))
        if self._content_revision == revision:
            self._structure_content_changed()
        MessageManager.send_info_message("Edit completed")

    def iter_shift_energy_baseline(
        self,
        group_patterns: Sequence[str],
        alignment_mode: str,
        max_generations: int,
        population_size: int,
        convergence_tol: float,
        reference_indices: Optional[Sequence[int]] = None,
        precomputed_baseline=None,
        baseline_store: Optional[dict] = None,
        source_summary: Optional[dict] = None,
    ):
        """Shift dataset energies and yield progress units for UI hooks."""
        if reference_indices is None:
            ref_index = list(self.select_index)
        else:
            ref_index = list(reference_indices)

        reference_structures = self.structure.all_data[ref_index] if ref_index else []
        nep_energy_array = self.get_predicted_per_atom_energy_array(use_active=True)

        for progress in shift_dataset_energy(
            structures=self.structure.now_data,
            reference_structures=reference_structures,
            max_generations=max_generations,
            population_size=population_size,
            convergence_tol=convergence_tol,
            group_patterns=list(group_patterns),
            alignment_mode=alignment_mode,
            nep_energy_array=nep_energy_array,
            precomputed_baseline=precomputed_baseline,
            baseline_store=baseline_store,
            source_summary=source_summary,
        ):
            yield progress

        revision = self._content_revision
        self.sync_structures(["energy"])
        if self.structure.now_data.size > 0 and self._content_revision == revision:
            self._structure_content_changed()

    def snapshot_dft_d3_targets(self) -> tuple[npt.NDArray[np.int64], list[Structure]]:
        """Capture active ``(source_indices, structure_copies)`` for thread-safe DFT-D3."""
        indices = np.asarray(self.structure.now_indices, dtype=np.int64).copy()
        structures = [self.structure.all_data[int(idx)].copy() for idx in indices]
        return indices, structures

    def compute_dft_d3_correction(
        self,
        functional: str,
        cutoff: float,
        cutoff_cn: float,
        *,
        source_indices: Sequence[int] | npt.NDArray[np.int64] | None = None,
        structures: Sequence[Structure] | None = None,
    ) -> tuple[
        npt.NDArray[np.int64],
        npt.NDArray[np.float64],
        list[npt.NDArray[np.float64]],
        npt.NDArray[np.float64],
    ]:
        """Compute pure numeric DFT-D3 outputs without mutating ``self``."""
        if source_indices is None or structures is None:
            captured_indices, captured_structures = self.snapshot_dft_d3_targets()
        else:
            captured_indices = np.asarray(source_indices, dtype=np.int64).copy()
            captured_structures = list(structures)
        if captured_indices.size == 0 or not captured_structures:
            return (
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.float64),
                [],
                np.empty((0, 9), dtype=np.float64),
            )
        if self.nep_txt_path is None:
            raise RuntimeError("NEP model path is required for DFT-D3 calculation.")
        nep_calc = NepCalculator(
            model_file=self.nep_txt_path.as_posix(),
            backend=NepBackend.CPU,
            chunk_max_atoms=Config.getint("nep", "chunk_max_atoms", 100000),
        )
        try:
            prediction = nep_calc.predict_dftd3(
                captured_structures,
                functional=functional,
                cutoff=cutoff,
                cutoff_cn=cutoff_cn,
            )
        finally:
            close_calc = getattr(nep_calc, "close", None)
            if callable(close_calc):
                try:
                    close_calc()
                except Exception:
                    pass
        potentials = np.asarray(prediction.energy, dtype=np.float64).copy()
        forces = [np.asarray(block, dtype=np.float64).copy() for block in prediction.force_blocks()]
        virials = np.asarray(prediction.structure_virials, dtype=np.float64).copy()
        return captured_indices, potentials, forces, virials

    def apply_dft_d3_results(
        self,
        mode: int,
        source_indices: Sequence[int] | npt.NDArray[np.int64],
        potentials: npt.NDArray[np.floating],
        forces: Sequence[npt.NDArray[np.floating]],
        virials: npt.NDArray[np.floating],
    ) -> npt.NDArray[np.int64]:
        """Apply precomputed DFT-D3 corrections to the captured active ``source_indices``."""
        captured = np.asarray(source_indices, dtype=np.int64).ravel()
        if captured.size == 0:
            return np.empty(0, dtype=np.int64)
        total = len(self.structure.all_data)
        active_mask = self.structure.data.mask_array
        factor = 1 if int(mode) == 0 else -1
        applied_indices: list[int] = []
        for pos, raw_idx in enumerate(captured.tolist()):
            if raw_idx < 0 or raw_idx >= total or not bool(active_mask[raw_idx]):
                continue
            structure = self.structure.all_data[raw_idx]
            if getattr(structure, "has_energy", True):
                try:
                    structure.energy = float(
                        np.float64(structure.energy) + np.float64(potentials[pos]) * factor
                    )
                except Exception:
                    pass
            if getattr(structure, "has_forces", True):
                try:
                    structure.forces = (
                        np.asarray(structure.forces, dtype=np.float64)
                        + np.asarray(forces[pos], dtype=np.float64) * factor
                    )
                except Exception:
                    pass
            if getattr(structure, "has_virial", False):
                try:
                    structure.virial = (
                        np.asarray(structure.virial, dtype=np.float64)
                        + np.asarray(virials[pos], dtype=np.float64) * len(structure) * factor
                    )
                except Exception:
                    pass
            applied_indices.append(raw_idx)

        applied = np.asarray(applied_indices, dtype=np.int64)
        if applied.size > 0:
            revision = self._content_revision
            self.sync_structures(["energy", "force", "virial", "stress"], applied)
            if self._content_revision == revision:
                self._structure_content_changed()
        return applied

    def apply_dft_d3_correction(
        self,
        mode: int,
        functional: str,
        cutoff: float,
        cutoff_cn: float,
    ) -> None:
        """Apply DFT-D3 corrections and synchronise dependent datasets."""
        MessageManager.send_info_message(
            "DFT-D3 calculations are CPU-only; NepTrainKit will use CPU "
            "regardless of the selected NEP backend."
        )
        source_indices, structures = self.snapshot_dft_d3_targets()
        if source_indices.size == 0:
            return
        captured_indices, potentials, forces, virials = self.compute_dft_d3_correction(
            functional=functional,
            cutoff=cutoff,
            cutoff_cn=cutoff_cn,
            source_indices=source_indices,
            structures=structures,
        )
        self.apply_dft_d3_results(mode, captured_indices, potentials, forces, virials)

    def _load_descriptors(self):
        """Load cached descriptors or generate them with the calculator."""
        loaded = load_descriptor_arrays(
            self.descriptor_path,
            self.atoms_num_list,
            cached_descriptors_usable=self._cached_descriptors_are_usable(),
            generate_missing_descriptors=(
                None if getattr(self, "nep_calc", None) is None else self._generate_missing_descriptors
            ),
            cache_outputs_enabled=self.cache_outputs_enabled(),
            read_out_fn=read_nep_out_file,
            aggregate_fn=aggregate_per_atom_to_structure,
            savetxt_fn=np.savetxt,
        )
        self._descriptor_source = loaded.source
        self._descriptor_origin = loaded.origin
        self._descriptor_raw_all = loaded.raw_all
        self._descriptor_atom_all = loaded.atom_all

        reduced: Any = self._descriptor_raw_all
        if reduced.size != 0 and reduced.shape[1] > 2:
            reduced = self._load_or_compute_descriptor_pca(
                reduced,
                descriptor_origin=self._descriptor_origin,
                allow_disk_read=loaded.loaded_from_disk,
                allow_disk_write=loaded.loaded_from_disk or loaded.wrote_to_disk,
            )
        self._descriptor_dataset = NepPlotData(
            [] if reduced.size == 0 else reduced,
            title="descriptor",
            parity_mode=False,
            show_rmse=False,
        )

    def _cached_descriptors_are_usable(self) -> bool:
        """Return whether an existing descriptor file belongs to this dataset."""
        return True

    def _result_plot_data_class(self):
        """Return the adapter that defines DFT/ML column semantics."""
        return NepPlotData

    _reference_columns_match = staticmethod(reference_columns_match)

    def _cached_single_output_alignment_error(self, output_array, expected, output_path):
        """Validate comparison rows in the loader's native column order."""
        rows, width = expected.shape
        if output_array.shape != (rows, 2 * width):
            return f"{output_path.name} has shape {output_array.shape}, expected ({rows}, {2 * width})"
        dft_values = output_array[:, :width] if self._result_plot_data_class() is DPPlotData else output_array[:, width:]
        if not self._reference_columns_match(dft_values, expected):
            return self.tr(
                "the DFT x columns in {file} do not match parsed structures"
            ).format(file=output_path.name)
        return None

    def _cached_output_alignment_error(
        self,
        energy_array: npt.NDArray[Any],
        force_array: npt.NDArray[Any],
    ) -> str | None:
        """Validate cached DFT columns against the loaded structure order."""
        structures = self.structure.now_data.tolist()
        structure_count = len(structures)
        atom_count = int(np.sum(self.atoms_num_list))
        if energy_array.shape != (structure_count, 2):
            return (
                f"{self.energy_out_path.name} has shape {energy_array.shape}, "
                f"expected ({structure_count}, 2)"
            )
        if force_array.shape != (atom_count, 6):
            return (
                f"{self.force_out_path.name} has shape {force_array.shape}, "
                f"expected ({atom_count}, 6)"
            )

        plot_data_class = self._result_plot_data_class()
        energy_data = plot_data_class(energy_array, title="energy")
        force_data = plot_data_class(
            force_array,
            group_list=self.atoms_num_list,
            title="force",
        )
        expected_energy = np.asarray(
            [
                structure.per_atom_energy
                if getattr(structure, "has_energy", False)
                else np.nan
                for structure in structures
            ],
            dtype=np.float64,
        )
        if not self._reference_columns_match(energy_array[:, energy_data.x_cols], expected_energy):
            return self.tr(
                "the DFT x columns in {file} do not match the parsed per-atom structure energies"
            ).format(file=self.energy_out_path.name)

        expected_forces = np.vstack(
            [
                np.asarray(structure.forces, dtype=np.float64)
                if getattr(structure, "has_forces", False)
                else np.full((len(structure), 3), np.nan, dtype=np.float64)
                for structure in structures
            ]
        )
        if not self._reference_columns_match(force_array[:, force_data.x_cols], expected_forces):
            return self.tr(
                "the DFT x columns in {file} do not match the parsed per-atom structure forces"
            ).format(file=self.force_out_path.name)
        return None

    def _generate_missing_descriptors(self) -> npt.NDArray[np.float64]:
        """Generate descriptors when no usable descriptor cache exists."""
        return self.nep_calc.descriptors(
            self.structure.now_data.tolist(),
            progress=lambda done, total: self.predictionStatusSignal.emit(
                self.tr(
                    "Generating NEP descriptors: {done}/{total} structures"
                ).format(done=done, total=total)
            ),
        )

    _DESCRIPTOR_PCA_CACHE_VERSION = DESCRIPTOR_PCA_CACHE_VERSION
    _DESCRIPTOR_PCA_CACHE_REQUIRED_KEYS = DESCRIPTOR_PCA_CACHE_REQUIRED_KEYS

    @staticmethod
    def _descriptor_content_hash(desc_array: npt.NDArray[Any]) -> str:
        """Hash descriptor values using a canonical little-endian float32 byte layout."""
        return descriptor_content_hash(desc_array)

    def _descriptor_model_identity(self) -> str:
        """Identify the model associated with the current descriptor space."""
        return descriptor_model_identity(
            nep_calc=getattr(self, "nep_calc", None),
            nep_txt_path=getattr(self, "nep_txt_path", None),
            loaded_model_hash=getattr(self, "_loaded_model_hash", None),
        )

    def _descriptor_pca_cache_paths(self) -> tuple[Path, Path]:
        return descriptor_pca_cache_paths(self.descriptor_path)

    def _descriptor_pca_cache_metadata(
        self,
        desc_array: npt.NDArray[Any],
        *,
        descriptor_origin: str = "disk",
    ) -> dict[str, Any] | None:
        return build_descriptor_pca_cache_metadata(
            self.descriptor_path,
            desc_array,
            getattr(self, "atoms_num_list", []),
            descriptor_origin=descriptor_origin,
            model_id=self._descriptor_model_identity(),
        )

    def _descriptor_pca_cache_matches(
        self,
        cached_meta: Any,
        expected_meta: dict[str, Any],
    ) -> bool:
        """Return whether a cached PCA metadata payload matches ``expected_meta``."""
        return descriptor_pca_cache_matches(cached_meta, expected_meta)

    def _load_or_compute_descriptor_pca(
        self,
        desc_array: npt.NDArray[Any],
        *,
        descriptor_origin: str = "disk",
        allow_disk_read: bool = True,
        allow_disk_write: bool = True,
    ) -> npt.NDArray[Any]:
        return load_or_compute_descriptor_pca(
            self.descriptor_path,
            desc_array,
            getattr(self, "atoms_num_list", []),
            descriptor_origin=descriptor_origin,
            allow_disk_read=allow_disk_read,
            allow_disk_write=allow_disk_write,
            cache_outputs_enabled=self.cache_outputs_enabled(),
            pca_fn=pca,
            metadata=self._descriptor_pca_cache_metadata(
                desc_array,
                descriptor_origin=descriptor_origin,
            ),
            cache_paths=self._descriptor_pca_cache_paths(),
            cache_matches_fn=self._descriptor_pca_cache_matches,
        )
    def __repr__(self):
        info = f"{self.__class__.__name__}(Orig: {self.atoms_num_list.shape[0]} Now: {self.structure.now_data.shape[0]} " \
               f"Rm: {self.structure.remove_data.shape[0]} Sel: {len(self.select_index)} Unsel: {self.structure.now_data.shape[0] - len(self.select_index)})"
        return info
