#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Pure-Python dataset masking, selection, undo, and index-mapping helpers.

This module intentionally has zero PySide6 dependencies so dataset masking,
selection state management, undo stacks, and range/index filtering can run
and be tested in headless environments.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from functools import cached_property
import re
import threading
import traceback
from typing import Any

import numpy as np
import numpy.typing as npt
from loguru import logger

from NepTrainKit.core import MessageManager
from NepTrainKit.core.geometry_cache import GeometrySnapshot, StructureGeometryCache
from NepTrainKit.core.structure import atomic_numbers
from NepTrainKit.core.types import SearchType
from NepTrainKit.core.utils import get_rmse
from NepTrainKit.utils import parse_index_string, timeit

__all__ = [
    "DataBase",
    "NepData",
    "NepPlotData",
    "DPPlotData",
    "StructureData",
    "plot_x_coordinates",
    "is_parity_plot",
    "SelectionState",
    "normalize_structure_indices",
    "filter_active_selection",
    "set_selection_state",
    "clear_selection_state",
    "undo_selection_state",
    "select_indices",
    "uncheck_indices",
    "inverse_selection",
    "apply_selection_mode",
    "select_structures_by_index",
    "select_structures_by_range",
    "select_structures_by_lattice_range",
    "get_selected_structures",
    "remove_across_datasets",
    "revoke_across_datasets",
    "delete_selected_across_datasets",
    "sparse_descriptor_selection",
]


class DataBase:
    """Container that tracks active rows and supports undo operations.

    Parameters
    ----------
    data_list : Sequence[Any] or numpy.ndarray
        Initial payload that is coerced to ``numpy.ndarray`` so masking remains ``O(1)``.
    """

    def __init__(self, data_list: Sequence[Any] | npt.NDArray[Any]):
        """Initialise the container state for masking and undo."""
        self._data = np.asarray(data_list)
        self._active_mask = np.ones(len(self._data), dtype=bool)
        self._history: list[npt.NDArray[np.int_]] = []
        self._version = 0
        self._content_version = 0

    @property
    def version(self) -> int:
        """Monotonically increasing mutation counter for masks and content."""
        return int(self._version)

    def touch(self) -> None:
        """Invalidate derived data after an in-place content edit."""
        self._version += 1
        self._content_version += 1

    @property
    def mask_array(self) -> npt.NDArray[np.bool_]:
        """Boolean mask highlighting the active rows."""
        return self._active_mask

    @property
    def num(self) -> int:
        """Number of rows currently marked as active."""
        return int(np.sum(self._active_mask))

    @property
    def all_data(self) -> npt.NDArray[Any]:
        """Return the unmanaged backing array."""
        return self._data

    @property
    def now_data(self) -> npt.NDArray[Any]:
        """Return a view that only exposes active rows."""
        return self._data[self._active_mask]

    @property
    def remove_data(self) -> npt.NDArray[Any]:
        """Return rows that were deactivated via :meth:`remove`."""
        return self._data[~self._active_mask]

    @property
    def now_indices(self) -> npt.NDArray[np.int32]:
        """Indices of the rows that remain active."""
        return np.where(self._active_mask)[0]

    @property
    def remove_indices(self) -> npt.NDArray[np.int32]:
        """Indices of rows that were marked inactive."""
        return np.where(~self._active_mask)[0]

    def remove(self, indices: Sequence[int] | int, *, record_empty: bool = False) -> None:
        """Deactivate items denoted by ``indices``."""
        if isinstance(indices, Sequence) and not isinstance(indices, (str, bytes)):
            idx = np.asarray(indices, dtype=int).ravel()
        else:
            idx = np.asarray([indices], dtype=int)
        idx = np.unique(idx)
        idx = idx[(idx >= 0) & (idx < len(self._data))]
        if idx.size > 0:
            # Only record indices that actually change state.
            try:
                idx = idx[self._active_mask[idx]]
            except Exception:
                pass
        if idx.size == 0:
            if record_empty:
                self._history.append(np.empty(0, dtype=int))
            return
        self._history.append(idx)
        self._active_mask[idx] = False
        self._version += 1

    def revoke(self) -> None:
        """Undo the most recent :meth:`remove` call, if any."""
        if self._history:
            last_indices = self._history.pop()
            if last_indices.size > 0:
                self._active_mask[last_indices] = True
                self._version += 1

    def __getitem__(self, item: Any) -> Any:
        """Return a slice or element from the active view."""
        return self.now_data[item]


class NepData:
    """Base accessor that pairs a data matrix with structure group metadata.

    Parameters
    ----------
    data_list : Sequence[Any] or numpy.ndarray
        Array-like object that stores the target/property values. The input is
        converted to ``numpy.ndarray``.
    group_list : int or Sequence[int], default=1
        Describes how property rows map onto structures. A scalar means
        one-to-one, while a sequence contains repetition counts for each
        structure.
    index_list : Sequence[int] or numpy.ndarray, optional
        Custom index map used when ``group_list`` is already expanded.
    **kwargs
        Arbitrary attributes that should be attached to the instance.
    """

    title: str

    def __init__(
        self,
        data_list: Sequence[Any] | npt.NDArray[Any],
        group_list: int | Sequence[int] = 1,
        index_list: Sequence[int] | npt.NDArray[Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialise dataset values and grouping arrays."""
        data = np.asarray(data_list)
        self.data = DataBase(data)
        self._group_identity_len: int | None = None
        self._group_offsets: npt.NDArray[np.int64] | None = None
        if index_list is None:
            if isinstance(group_list, int):
                group = np.arange(data.shape[0], dtype=np.uint32)
                self._group_identity_len = int(data.shape[0])
            else:
                counts = np.asarray(group_list, dtype=np.int64)
                if counts.ndim != 1:
                    raise ValueError("group_list must be one dimensional")
                group = np.arange(len(counts), dtype=np.uint32).repeat(counts)
                offsets = np.empty(len(counts) + 1, dtype=np.int64)
                offsets[0] = 0
                np.cumsum(counts, out=offsets[1:])
                self._group_offsets = offsets
        else:
            group = np.asarray(index_list, dtype=np.uint32)
            if not isinstance(group_list, int):
                group = group.repeat(group_list)
        self.group_array = DataBase(group)
        self._group_backing_ref = group
        self._group_content_version = self.group_array._content_version
        self._has_atom_groups = not isinstance(group_list, int)
        for key, value in kwargs.items():
            setattr(self, key, value)

    @property
    def num(self) -> int:
        """Return the number of active rows in :attr:`data`."""
        return self.data.num

    @cached_property
    def cols(self) -> int:
        """Half the number of columns, assuming NEP/DFT pairs."""
        if self.now_data.size == 0:
            return 0
        return self.now_data.shape[1] // 2

    @property
    def now_data(self) -> npt.NDArray[Any]:
        """Active slices of the underlying data matrix."""
        return self.data.now_data

    @property
    def now_indices(self) -> npt.NDArray[np.int32]:
        """Indices of active items relative to :attr:`all_data`."""
        return self.data.now_indices

    @property
    def all_data(self) -> npt.NDArray[Any]:
        """Return the full (unmasked) data matrix."""
        return self.data.all_data

    def is_visible(self, index: int) -> bool:
        """Return ``True`` if the row referenced by ``index`` is active."""
        if self.data.all_data.size == 0:
            return False
        return bool(self.data.mask_array[index].all())

    @property
    def remove_data(self) -> npt.NDArray[Any]:
        """Return rows that were removed from the active view."""
        return self.data.remove_data

    def convert_index(self, index_list: Sequence[int] | npt.NDArray[np.number] | int) -> npt.NDArray[np.int32]:
        """Translate original structure indices to positions in the dataset."""
        backing = self.group_array.all_data
        fast_valid = (
            backing is getattr(self, "_group_backing_ref", None)
            and getattr(self.group_array, "_content_version", 0)
            == getattr(self, "_group_content_version", 0)
        )
        if isinstance(index_list, (int, np.number)):
            raw_idx = int(index_list)
            if fast_valid:
                identity_len = getattr(self, "_group_identity_len", None)
                if identity_len is not None:
                    if 0 <= raw_idx < identity_len:
                        if int(backing[raw_idx]) == raw_idx:
                            return np.array([raw_idx], dtype=np.int32)
                        self._group_backing_ref = None
                    else:
                        return np.empty(0, dtype=np.int32)
                else:
                    offsets = getattr(self, "_group_offsets", None)
                    if offsets is not None:
                        n_groups = offsets.shape[0] - 1
                        if 0 <= raw_idx < n_groups:
                            start = int(offsets[raw_idx])
                            stop = int(offsets[raw_idx + 1])
                            if start == stop:
                                return np.empty(0, dtype=np.int32)
                            if int(backing[start]) == raw_idx and int(backing[stop - 1]) == raw_idx:
                                return np.arange(start, stop, dtype=np.int32)
                            self._group_backing_ref = None
                        else:
                            return np.empty(0, dtype=np.int32)
            index_array = np.array([raw_idx], dtype=np.int64)
            mask = np.isin(backing, index_array)
            return np.nonzero(mask)[0].astype(np.int32)

        index_array = np.asarray(index_list, dtype=np.int64).ravel()
        if index_array.size == 0:
            return np.empty(0, dtype=np.int32)

        if fast_valid:
            identity_len = getattr(self, "_group_identity_len", None)
            if identity_len is not None:
                valid = index_array[(index_array >= 0) & (index_array < identity_len)]
                if valid.size == 0:
                    return np.empty(0, dtype=np.int32)
                if valid.size > 1:
                    valid = np.unique(valid)
                if np.array_equal(backing[valid], valid.astype(backing.dtype, copy=False)):
                    return valid.astype(np.int32, copy=False)
                self._group_backing_ref = None
            else:
                offsets = getattr(self, "_group_offsets", None)
                if offsets is not None:
                    n_groups = offsets.shape[0] - 1
                    valid = index_array[(index_array >= 0) & (index_array < n_groups)]
                    if valid.size == 0:
                        return np.empty(0, dtype=np.int32)
                    if valid.size > 1:
                        valid = np.unique(valid)
                    starts = offsets[valid]
                    stops = offsets[valid + 1]
                    lengths = stops - starts
                    nonempty = lengths > 0
                    if not np.any(nonempty):
                        return np.empty(0, dtype=np.int32)
                    starts = starts[nonempty]
                    stops = stops[nonempty]
                    lengths = lengths[nonempty]
                    valid_ne = valid[nonempty]
                    expected_u = valid_ne.astype(backing.dtype, copy=False)
                    if (
                        np.array_equal(backing[starts], expected_u)
                        and np.array_equal(backing[stops - 1], expected_u)
                    ):
                        if starts.size == 1:
                            return np.arange(int(starts[0]), int(stops[0]), dtype=np.int32)
                        total = int(np.sum(lengths))
                        out = np.ones(total, dtype=np.int64)
                        out[0] = starts[0]
                        run_starts = np.cumsum(lengths[:-1])
                        out[run_starts] = starts[1:] - stops[:-1] + 1
                        np.cumsum(out, out=out)
                        return out.astype(np.int32, copy=False)
                    self._group_backing_ref = None

        mask = np.isin(backing, index_array)
        return np.nonzero(mask)[0].astype(np.int32)

    def remove(self, remove_index: Sequence[int] | int, *, record_empty: bool = False) -> None:
        """Remove rows associated with the provided structure indices."""
        remove_indices = self.convert_index(remove_index)
        self.data.remove(remove_indices, record_empty=record_empty)
        self.group_array.remove(remove_indices, record_empty=record_empty)

    def revoke(self) -> None:
        """Restore the last removal across data and grouping arrays."""
        self.data.revoke()
        self.group_array.revoke()

    def get_rmse(self) -> float:
        """Return the RMSE over finite NEP/reference pairs."""
        if not self.cols:
            return 0.0
        data = self.now_data
        if not data.size:
            return float("nan")
        return get_rmse(data[:, : self.cols], data[:, self.cols :])

    def get_formart_rmse(self) -> str:  # noqa: D401 - keep legacy name
        """Return the formatted RMSE string with units inferred from ``title``."""
        rmse = self.get_rmse()
        if not np.isfinite(rmse):
            return "—"
        unit = ""
        scale = 1.0
        if self.title == "energy":
            unit, scale = "meV/atom", 1000
        elif self.title == "force":
            unit, scale = "meV/Å", 1000
        elif self.title == "virial":
            unit, scale = "meV/atom", 1000
        elif self.title == "stress":
            unit, scale = "MPa", 1000
        elif "Polar" in self.title:
            unit, scale = "(m.a.u./atom)", 1000
        elif self.title == "dipole":
            unit, scale = "(m.a.u./atom)", 1000
        elif self.title in ("spin", "mforce"):
            unit, scale = "meV/μB", 1000
        elif self.title == "bec":
            unit, scale = "e", 1

        return f"{rmse * scale:.2f} {unit}"

    def get_max_error_index(self, nmax: int) -> list[int]:
        """Return the ``nmax`` structure indices with the largest absolute error."""
        if not self.cols:
            return []
        nmax = int(nmax)
        if nmax <= 0:
            return []
        data_version = (
            int(getattr(self.data, "version", 0) or 0),
            int(getattr(self, "_plot_coord_version", 0) or 0),
        )
        cache = getattr(self, "_max_error_cache", None)
        if cache is not None and cache[0] == data_version and cache[1] == self.cols:
            error = cache[2]
        else:
            error = np.sum(np.abs(self.now_data[:, : self.cols] - self.now_data[:, self.cols :]), axis=1)
            self._max_error_cache = (data_version, self.cols, error)
        if error.size == 0:
            return []
        total = int(error.shape[0])
        k = min(total, max(nmax * 4, nmax + 64))
        while True:
            if k >= total:
                sorted_idx = np.argsort(-error)
            else:
                candidate_idx = np.argpartition(-error, k - 1)[:k]
                sorted_idx = candidate_idx[np.argsort(-error[candidate_idx])]
            structure_index = self.group_array.now_data[sorted_idx[np.isfinite(error[sorted_idx])]]
            _, unique_indices = np.unique(structure_index, return_index=True)
            if unique_indices.size >= nmax or k >= total:
                return structure_index[np.sort(unique_indices)][:nmax].tolist()
            k = min(total, k * 2)


def plot_x_coordinates(dataset: Any, rows: npt.NDArray[Any], row_indices=None) -> npt.NDArray[Any]:
    """Use original frame indices instead of a self-comparison when references are absent."""
    if getattr(dataset, "prediction_only", False):
        if row_indices is None:
            return dataset.structure_index
        return dataset.group_array.all_data[row_indices].repeat(dataset.cols)
    return rows[:, dataset.x_cols].ravel()


def is_parity_plot(dataset: Any) -> bool:
    """A parity plot requires both predictions and reference values."""
    title = str(getattr(dataset, "title", "")).strip().lower()
    return bool(getattr(dataset, "parity_mode", title != "descriptor") and not getattr(dataset, "prediction_only", False))


class NepPlotData(NepData):
    """Two-column plot helper that separates NEP predictions from references."""

    def __init__(self, data_list: Sequence[Any] | npt.NDArray[Any], **kwargs: Any) -> None:
        """Initialise the plot dataset and cache column slices."""
        super().__init__(data_list, **kwargs)
        self.x_cols = slice(self.cols, None)
        self.y_cols = slice(None, self.cols)

    @property
    def prediction_only(self) -> bool:
        """Whether predictions are available without any finite reference labels."""
        if not self.cols or not getattr(self, "parity_mode", getattr(self, "title", "") != "descriptor"):
            return False
        version = getattr(self, "_plot_coord_version", 0)
        cached = getattr(self, "_prediction_only_cache", None)
        if cached is None or cached[0] != version:
            rows = self.all_data
            prediction_only = (
                not np.isfinite(rows[:, self.x_cols]).any()
                and np.isfinite(rows[:, self.y_cols]).any()
            )
            cached = self._prediction_only_cache = (version, prediction_only)
        return bool(cached[1])

    @property
    def x(self) -> npt.NDArray[Any]:
        """Flattened reference values, or original frame indices for unlabelled data."""
        if self.cols == 0:
            return self.now_data
        return plot_x_coordinates(self, self.now_data)

    @property
    def y(self) -> npt.NDArray[Any]:
        """Flattened NEP predictions."""
        if self.cols == 0:
            return self.now_data
        return self.now_data[:, self.y_cols].ravel()

    @property
    def structure_index(self) -> npt.NDArray[np.int32]:
        """Map each flattened point back to its parent structure index."""
        if self.cols == 0:
            return self.group_array.now_data.astype(np.int32)
        return self.group_array[:].repeat(self.cols).astype(np.int32)


class DPPlotData(NepData):
    """Plot helper for DP datasets where columns are ordered differently."""

    def __init__(self, data_list: Sequence[Any] | npt.NDArray[Any], **kwargs: Any) -> None:
        """Initialise slices for DP-format data (reference first)."""
        super().__init__(data_list, **kwargs)
        self.x_cols = slice(None, self.cols)
        self.y_cols = slice(self.cols, None)

    @property
    def x(self) -> npt.NDArray[Any]:
        """Flattened reference values."""
        if self.cols == 0:
            return self.now_data
        return self.now_data[:, self.x_cols].ravel()

    @property
    def y(self) -> npt.NDArray[Any]:
        """Flattened DP predictions."""
        if self.cols == 0:
            return self.now_data
        return self.now_data[:, self.y_cols].ravel()

    @property
    def structure_index(self) -> npt.NDArray[np.int32]:
        """Return structure indices replicated per column pair."""
        if self.cols == 0:
            return self.group_array.now_data.astype(np.int32)
        return self.group_array[:].repeat(self.cols).astype(np.int32)


class StructureData(NepData):
    """Utility mixin for structure-level queries and selection filtering."""

    _geometry_cache_init_lock = threading.Lock()

    def geometry_snapshot(
        self,
        source_indices: Sequence[int] | npt.NDArray[np.int64] | None = None,
    ) -> GeometrySnapshot:
        """Return cached contiguous geometry for all or selected source rows."""
        cache = getattr(self, "_geometry_cache", None)
        if cache is None:
            with self._geometry_cache_init_lock:
                cache = getattr(self, "_geometry_cache", None)
                if cache is None:
                    cache = StructureGeometryCache(self.all_data)
                    self._geometry_cache = cache
        return cache.snapshot(source_indices)

    def cached_geometry_analysis(self, namespace, key, build):
        """Cache a geometry-derived result for this immutable dataset."""
        self.geometry_snapshot()
        return self._geometry_cache.analysis_result(namespace, key, build)

    def _completer_cache_lock(self) -> threading.Lock:
        lock = getattr(self, "_completer_cache_lock_obj", None)
        if lock is None:
            lock = threading.Lock()
            self._completer_cache_lock_obj = lock
        return lock

    @staticmethod
    def _truncate_counter(data: dict[str, int], max_items: int) -> tuple[dict[str, int], bool]:
        """Return a stable top-N projection of ``data``."""
        if max_items is None or max_items <= 0:
            return {}, bool(data)
        if len(data) <= max_items:
            return data, False
        items = sorted(data.items(), key=lambda kv: (-int(kv[1]), str(kv[0])))
        return dict(items[:max_items]), True

    def has_completer_cache(self, search_type: SearchType | str | None = None, max_items: int = 50000) -> bool:
        """Return True if a completer cache exists for ``search_type`` and ``max_items``."""
        search_type = self._normalise_search_type(search_type)
        cache = getattr(self, "_completer_cache", None)
        cache_max_items = getattr(self, "_completer_cache_max_items", None)
        cache_version = getattr(self, "_completer_cache_data_version", None)
        current_version = getattr(getattr(self, "data", None), "version", None)
        if cache is None or cache_max_items != int(max_items):
            return False
        if cache_version is None or current_version is None:
            return False
        if int(cache_version) != int(current_version):
            return False
        return search_type in cache

    def ensure_completer_cache(self, max_items: int = 50000) -> None:
        """Build and cache completer mappings for tag/formula/elements."""
        max_items = int(max_items or 0)
        with self._completer_cache_lock():
            cache = getattr(self, "_completer_cache", None)
            cache_max_items = getattr(self, "_completer_cache_max_items", None)
            cache_version = getattr(self, "_completer_cache_data_version", None)
            element_cache_version = getattr(self, "_element_count_cache_data_version", None)
            current_version = getattr(getattr(self, "data", None), "version", None)
            if (
                cache is not None
                and cache_max_items == max_items
                and cache_version is not None
                and element_cache_version is not None
                and current_version is not None
                and int(cache_version) == int(current_version)
                and int(element_cache_version) == int(current_version)
            ):
                return

            try:
                start_version = int(self.data.version)
            except Exception:
                start_version = -1

            tag_counter: Counter[str] = Counter()
            formula_counter: Counter[str] = Counter()
            elem_counter: Counter[str] = Counter()
            element_counts: dict[str, npt.NDArray[np.int32]] = {}
            active_count = int(self.now_data.shape[0])

            for row, structure in enumerate(self.now_data):
                try:
                    tag = str(getattr(structure, "tag", "") or "").strip()
                    if tag:
                        tag_counter[tag] += 1
                except Exception:
                    pass
                try:
                    formula = str(getattr(structure, "formula", "") or "").strip()
                    if formula:
                        formula_counter[formula] += 1
                except Exception:
                    pass
                try:
                    element_counts_fn = getattr(structure, "element_counts_dict", None)
                    if callable(element_counts_fn):
                        counts: dict[str, int] = {}
                        for elem, cnt in element_counts_fn().items():
                            norm = self._normalise_element_symbol(str(elem))
                            if norm:
                                counts[norm] = counts.get(norm, 0) + int(cnt)
                    else:
                        counts = Counter(
                            self._normalise_element_symbol(str(elem)) for elem in getattr(structure, "elements")
                        )
                except Exception:
                    counts = {}
                for elem, count in counts.items():
                    elem = str(elem or "").strip()
                    if elem:
                        elem_counter[elem] += 1
                        values = element_counts.get(elem)
                        if values is None:
                            values = np.zeros(active_count, dtype=np.int32)
                            element_counts[elem] = values
                        values[row] = int(count)

            tag_map, trunc_tag = self._truncate_counter(dict(tag_counter), max_items)
            formula_map, trunc_formula = self._truncate_counter(dict(formula_counter), max_items)
            elem_map, trunc_elem = self._truncate_counter(dict(elem_counter), max_items)

            try:
                end_version = int(self.data.version)
            except Exception:
                end_version = start_version
            if start_version != -1 and end_version != start_version:
                # Underlying mask changed while building; skip caching stale results.
                return

            truncated = bool(trunc_tag or trunc_formula or trunc_elem)
            warned = bool(getattr(self, "_completer_cache_trunc_warned", False))
            if truncated and not warned:
                try:
                    MessageManager.send_info_message(
                        f"Search completer candidates exceed {max_items}; suggestions were truncated."
                    )
                except Exception:
                    pass
                self._completer_cache_trunc_warned = True

            self._completer_cache = {
                SearchType.TAG: tag_map,
                SearchType.FORMULA: formula_map,
                SearchType.ELEMENTS: elem_map,
            }
            self._completer_cache_max_items = max_items
            self._completer_cache_data_version = start_version if start_version != -1 else 0
            self._element_count_cache = element_counts
            self._element_count_cache_data_version = start_version if start_version != -1 else 0

    def get_element_count_cache(self, elements: set[str] | None = None) -> dict[str, npt.NDArray[np.int32]]:
        """Return element count arrays aligned with active structures."""
        current_version = getattr(getattr(self, "data", None), "version", None)
        cache_version = getattr(self, "_element_count_cache_data_version", None)
        cache = getattr(self, "_element_count_cache", None)
        if cache is None or cache_version is None or current_version is None or int(cache_version) != int(current_version):
            self.ensure_completer_cache(max_items=int(getattr(self, "_completer_cache_max_items", 50000) or 50000))
            cache = getattr(self, "_element_count_cache", None) or {}
        if elements is None:
            return {elem: values for elem, values in cache.items()}
        wanted = {self._normalise_element_symbol(elem) for elem in elements if str(elem or "").strip()}
        return {elem: values for elem, values in cache.items() if elem in wanted}

    def get_completer_cache(self, search_type: SearchType | str | None = None, max_items: int = 50000) -> dict[str, int]:
        """Return cached completer mapping for ``search_type``; builds it if needed."""
        search_type = self._normalise_search_type(search_type)
        try:
            self.ensure_completer_cache(max_items=max_items)
        except Exception:
            logger.debug(traceback.format_exc())
            return {}
        cache = getattr(self, "_completer_cache", None) or {}
        return dict(cache.get(search_type, {}))

    @staticmethod
    def _normalise_search_type(search_type: SearchType | str | None) -> SearchType:
        if search_type is None:
            return SearchType.TAG
        if isinstance(search_type, SearchType):
            return search_type
        val = str(search_type).strip()
        if val.startswith(f"{SearchType.__name__}.") and "." in val:
            name = val.split(".")[-1]
            try:
                return SearchType[name]
            except Exception:
                pass
        try:
            return SearchType(val)
        except Exception:
            MessageManager.send_warning_message(f"Unsupported search type: {search_type}")
            return SearchType.TAG

    @staticmethod
    def _normalise_element_symbol(symbol: str) -> str:
        symbol = symbol.strip()
        if not symbol:
            return ""
        if len(symbol) == 1:
            return symbol.upper()
        return symbol[0].upper() + symbol[1:].lower()

    @classmethod
    def _parse_elements_query(cls, config: str) -> tuple[set[str], set[str], set[str]]:
        """Parse an element query into (allowed, required, excluded) sets."""
        allowed: set[str] = set()
        required: set[str] = set()
        excluded: set[str] = set()

        if not config:
            return allowed, required, excluded

        raw_tokens = re.split(r"[,\s]+", config.strip())
        for raw in raw_tokens:
            if not raw:
                continue
            op = ""
            token = raw.strip()
            if token[:1] in {"+", "-", "!"}:
                op = token[0]
                token = token[1:]
            token = cls._normalise_element_symbol(token)
            if not token:
                continue
            if token not in atomic_numbers:
                MessageManager.send_warning_message(f"Unknown element symbol: {token}")
                continue
            if op == "+":
                required.add(token)
            elif op in {"-", "!"}:
                excluded.add(token)
            else:
                allowed.add(token)
        return allowed, required, excluded

    @timeit
    def get_all_config(self, search_type: SearchType | None = None) -> list[str]:
        """Return structure metadata used for filtering."""
        search_type = self._normalise_search_type(search_type)
        if search_type == SearchType.TAG:
            return [structure.tag for structure in self.now_data]
        if search_type == SearchType.FORMULA:
            return [structure.formula for structure in self.now_data]
        if search_type == SearchType.ELEMENTS:
            words: list[str] = []
            for structure in self.now_data:
                try:
                    element_counts_fn = getattr(structure, "element_counts_dict", None)
                    if callable(element_counts_fn):
                        words.extend(sorted(element_counts_fn().keys()))
                    else:
                        words.extend(sorted(set(map(str, structure.elements))))
                except Exception:
                    continue
            return words
        return []

    def search_config(self, config: str, search_type: SearchType) -> list[int]:
        """Return structure indices whose metadata match ``config``."""
        search_type = self._normalise_search_type(search_type)
        if search_type == SearchType.TAG:
            try:
                pattern = re.compile(config)
            except re.error:
                MessageManager.send_warning_message("Invalid regex pattern.")
                return []
            result_index = [i for i, structure in enumerate(self.now_data) if pattern.search(structure.tag)]
        elif search_type == SearchType.FORMULA:
            try:
                pattern = re.compile(config)
            except re.error:
                MessageManager.send_warning_message("Invalid regex pattern.")
                return []
            result_index = [i for i, structure in enumerate(self.now_data) if pattern.search(structure.formula)]
        elif search_type == SearchType.ELEMENTS:
            allowed, required, excluded = self._parse_elements_query(config)
            element_counts = self.get_element_count_cache()
            active_count = int(self.now_data.shape[0])
            mask = np.ones(active_count, dtype=bool)
            for elem in required:
                values = element_counts.get(elem)
                mask &= values > 0 if values is not None else False
            for elem in excluded:
                values = element_counts.get(elem)
                if values is not None:
                    mask &= values == 0
            if allowed:
                outside = np.zeros(active_count, dtype=bool)
                for elem, values in element_counts.items():
                    if elem not in allowed:
                        outside |= values > 0
                mask &= ~outside
            result_index = np.nonzero(mask)[0]
        return self.group_array[result_index].tolist()


def normalize_structure_indices(
    active_indices: npt.NDArray[Any] | None,
    structure_indices: Sequence[int] | npt.NDArray[Any] | None,
) -> npt.NDArray[np.int64]:
    """Return sorted ``structure_indices`` intersected with ``active_indices``."""
    if active_indices is None:
        return np.array([], dtype=np.int64)
    active = np.asarray(active_indices, dtype=np.int64)
    if active.size == 0:
        return np.array([], dtype=np.int64)
    if structure_indices is None:
        return active.copy()
    idx = np.asarray(structure_indices, dtype=np.int64).ravel()
    if idx.size == 0:
        return np.array([], dtype=np.int64)
    return np.intersect1d(active, idx, assume_unique=False)


def filter_active_selection(
    indices: Iterable[int],
    active_mask: npt.NDArray[np.bool_],
    total: int,
) -> set[int]:
    """Return valid active structure indices from ``indices``."""
    selected: set[int] = set()
    for value in indices:
        idx = int(value)
        if 0 <= idx < total and active_mask[idx]:
            selected.add(idx)
    return selected


def set_selection_state(
    select_index: set[int],
    history: list[set[int]],
    selected: Iterable[int],
    active_mask: npt.NDArray[np.bool_],
    total: int,
    *,
    record: bool = True,
) -> bool:
    """Replace ``select_index`` in place, optionally pushing one undo snapshot."""
    target = filter_active_selection(selected, active_mask, total)
    if target == select_index:
        return False
    if record:
        history.append(set(select_index))
    select_index.clear()
    select_index.update(target)
    return True


def clear_selection_state(
    select_index: set[int],
    history: list[set[int]],
    active_mask: npt.NDArray[np.bool_],
    total: int,
) -> bool:
    """Empty ``select_index`` and clear its undo stack."""
    changed = set_selection_state(select_index, history, set(), active_mask, total, record=False)
    history.clear()
    return changed


def undo_selection_state(
    select_index: set[int],
    history: list[set[int]],
    active_mask: npt.NDArray[np.bool_],
    total: int,
) -> bool:
    """Restore the most recent distinct selection snapshot from ``history``."""
    while history:
        selected = history.pop()
        if set_selection_state(select_index, history, selected, active_mask, total, record=False):
            return True
    return False


def select_indices(
    select_index: set[int],
    history: list[set[int]],
    indices: Sequence[int] | int,
    active_mask: npt.NDArray[np.bool_],
    total: int,
) -> bool:
    """Add active structure indices from ``indices`` into ``select_index``."""
    if isinstance(indices, (int, np.integer)):
        idx = np.array([int(indices)], dtype=int)
    else:
        idx = np.asarray(indices, dtype=int).ravel()
    idx = np.unique(idx)
    idx = idx[(idx >= 0) & (idx < total)]
    idx = idx[active_mask[idx]]
    selected = set(select_index)
    selected.update(idx.tolist())
    return set_selection_state(select_index, history, selected, active_mask, total)


def uncheck_indices(
    select_index: set[int],
    history: list[set[int]],
    indices: Sequence[int] | int,
    active_mask: npt.NDArray[np.bool_],
    total: int,
) -> bool:
    """Remove ``indices`` from ``select_index`` as one undoable step."""
    if isinstance(indices, (int, np.integer)):
        iter_indices: Iterable[int] = [int(indices)]
    else:
        iter_indices = (int(i) for i in np.asarray(indices).ravel())
    selected = set(select_index)
    for idx in iter_indices:
        selected.discard(idx)
    return set_selection_state(select_index, history, selected, active_mask, total)


def inverse_selection(
    select_index: set[int],
    history: list[set[int]],
    active_indices: npt.NDArray[Any],
    active_mask: npt.NDArray[np.bool_],
    total: int,
) -> bool:
    """Invert ``select_index`` over ``active_indices``."""
    active_set = set(np.asarray(active_indices, dtype=int).tolist())
    return set_selection_state(select_index, history, active_set - set(select_index), active_mask, total)


def apply_selection_mode(
    select_index: set[int],
    history: list[set[int]],
    indices: Iterable[int],
    mode: str,
    active_mask: npt.NDArray[np.bool_],
    total: int,
) -> bool:
    """Apply ``indices`` using ``replace``, ``add``, ``remove``, or ``clear``."""
    matched = filter_active_selection(indices, active_mask, total)
    current = set(select_index)
    if mode == "replace":
        target = matched
    elif mode == "add":
        target = current | matched
    elif mode == "remove":
        target = current - matched
    elif mode == "clear":
        target = set()
    else:
        raise ValueError(f"Unsupported selection mode: {mode}")
    return set_selection_state(select_index, history, target, active_mask, total)


def select_structures_by_index(
    structure: Any,
    index_expression: str,
    use_origin: bool = True,
) -> list[int]:
    """Resolve an index expression into raw structure indices."""
    if not index_expression:
        return []
    text = index_expression.strip()
    if not text or structure is None:
        return []
    total = structure.all_data.shape[0] if use_origin else structure.now_data.shape[0]
    indices = parse_index_string(text, total)
    if not indices:
        return []
    idx_array = np.asarray(indices, dtype=np.int64)
    if use_origin:
        return idx_array.tolist()
    mapped = structure.group_array.now_data[idx_array]
    return np.asarray(mapped, dtype=np.int64).tolist()


def select_structures_by_range(
    dataset: NepPlotData | DPPlotData | None,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    use_and: bool = True,
) -> list[int]:
    """Return structure indices whose scatter positions fall in the given bounds."""
    if dataset is None or dataset.now_data.size == 0:
        return []
    x_low, x_high = sorted((float(x_min), float(x_max)))
    y_low, y_high = sorted((float(y_min), float(y_max)))
    x, y = dataset.x, dataset.y
    mask_x = (x >= x_low) & (x <= x_high)
    mask_y = (y >= y_low) & (y <= y_high)
    mask = np.isfinite(x) & np.isfinite(y) & (mask_x & mask_y if use_and else mask_x | mask_y)
    if not np.any(mask):
        return []
    sids = np.unique(dataset.structure_index[mask]).astype(int)
    if getattr(dataset, "is_group_isolated", False):
        op_mask = getattr(dataset, "operational_mask", None)
        if op_mask is not None:
            op_arr = np.asarray(op_mask, dtype=bool)
            if op_arr.size > 0:
                in_bounds = (sids >= 0) & (sids < op_arr.size)
                sids = sids[in_bounds]
                sids = sids[op_arr[sids]]
    return sids.tolist()


def select_structures_by_lattice_range(
    now_indices: npt.NDArray[Any],
    group_now_data: npt.NDArray[Any],
    abcs: npt.NDArray[np.float32],
    angles: npt.NDArray[np.float32],
    a_range: tuple[float, float],
    b_range: tuple[float, float],
    c_range: tuple[float, float],
    alpha_range: tuple[float, float],
    beta_range: tuple[float, float],
    gamma_range: tuple[float, float],
    *,
    tolerance: float = 1e-4,
) -> list[int]:
    """Return active structure indices whose lattice parameters fall within the ranges.

    Uses a fixed tolerance of ``1e-4`` by default to account for float32 storage
    precision loss on cached lattice vectors.
    """
    if now_indices.size == 0:
        return []

    active_abcs = abcs[now_indices]
    active_angles = angles[now_indices]

    mask = (
        (a_range[0] - tolerance <= active_abcs[:, 0]) & (active_abcs[:, 0] <= a_range[1] + tolerance)
        & (b_range[0] - tolerance <= active_abcs[:, 1]) & (active_abcs[:, 1] <= b_range[1] + tolerance)
        & (c_range[0] - tolerance <= active_abcs[:, 2]) & (active_abcs[:, 2] <= c_range[1] + tolerance)
        & (alpha_range[0] - tolerance <= active_angles[:, 0]) & (active_angles[:, 0] <= alpha_range[1] + tolerance)
        & (beta_range[0] - tolerance <= active_angles[:, 1]) & (active_angles[:, 1] <= beta_range[1] + tolerance)
        & (gamma_range[0] - tolerance <= active_angles[:, 2]) & (active_angles[:, 2] <= gamma_range[1] + tolerance)
    )
    return group_now_data[mask].astype(int).tolist()


def get_selected_structures(structure: Any, select_index: Iterable[int]) -> list[Any]:
    """Return the selected structures in the order of their raw index."""
    mapped = structure.convert_index(list(select_index))
    return structure.all_data[mapped].tolist()


def remove_across_datasets(
    structure: Any,
    datasets: Iterable[Any],
    indices: Sequence[int] | int,
) -> None:
    """Deactivate ``indices`` across the structure container and all plot datasets."""
    struct_data = getattr(structure, "data", None)
    before_ver = getattr(struct_data, "version", None)
    structure.remove(indices)
    after_ver = getattr(struct_data, "version", None)
    if before_ver is not None and after_ver == before_ver:
        return
    for dataset in datasets:
        try:
            dataset.remove(indices, record_empty=True)
        except TypeError:
            dataset.remove(indices)


def revoke_across_datasets(structure: Any, datasets: Iterable[Any]) -> None:
    """Undo the most recent removal across structures and all plot datasets."""
    structure.revoke()
    for dataset in datasets:
        dataset.revoke()


def delete_selected_across_datasets(
    structure: Any,
    datasets: Iterable[Any],
    select_index: set[int],
    history: list[set[int]],
) -> None:
    """Remove all currently selected structures and clear selection & undo history."""
    remove_across_datasets(structure, datasets, list(select_index))
    select_index.clear()
    history.clear()


def sparse_descriptor_selection(
    dataset: Any,
    select_index: Iterable[int],
    n_samples: int,
    distance: float,
    *,
    restrict_to_selection: bool = False,
    fps_fn: Callable[..., list[int]] | None = None,
) -> tuple[list[int], bool]:
    """Return FPS-selected structure indices and whether they should be deselected."""
    if dataset is None or dataset.now_data.size == 0:
        MessageManager.send_message_box("No descriptor data available", "Error")
        return [], False

    if fps_fn is None:
        from .sampler import farthest_point_sampling

        fps_fn = farthest_point_sampling

    reverse = False
    points = dataset.now_data
    mask = np.ones(points.shape[0], dtype=bool)

    if restrict_to_selection:
        sel = np.asarray(list(select_index), dtype=np.int64)
        if sel.size == 0:
            MessageManager.send_info_message("No selection found; FPS will run on full data.")
        else:
            struct_ids = dataset.group_array.now_data
            mask = np.isin(struct_ids, sel)
            if not np.any(mask):
                MessageManager.send_info_message(
                    "Current selection has no points on this plot; FPS will run on full data."
                )
                mask = np.ones(points.shape[0], dtype=bool)
            else:
                reverse = True
                MessageManager.send_info_message(
                    "When FPS sampling is performed in the designated area, the program will automatically deselect it, just click to delete!"
                )

    if np.any(mask):
        subset = points[mask]
        idx_local = fps_fn(subset, n_samples=n_samples, min_dist=distance)
        if len(idx_local) == 0:
            global_rows = np.array([], dtype=np.int64)
        else:
            global_rows = np.where(mask)[0][np.asarray(idx_local, dtype=np.int64)]
    else:
        global_rows = np.array([], dtype=np.int64)

    structures = dataset.group_array[global_rows]
    return structures.tolist(), reverse


class SelectionState:
    """Pure-Python selection and undo state container for headless consumers."""

    def __init__(self, initial: Iterable[int] | None = None) -> None:
        self.select_index: set[int] = set(int(i) for i in initial) if initial is not None else set()
        self.history: list[set[int]] = []

    def is_selected(self, index: int) -> bool:
        return int(index) in self.select_index

    @property
    def can_undo(self) -> bool:
        return bool(self.history)

    def clear_history(self) -> None:
        self.history.clear()

    def clear(self, active_mask: npt.NDArray[np.bool_], total: int) -> bool:
        return clear_selection_state(self.select_index, self.history, active_mask, total)

    def undo(self, active_mask: npt.NDArray[np.bool_], total: int) -> bool:
        return undo_selection_state(self.select_index, self.history, active_mask, total)

    def select(self, indices: Sequence[int] | int, active_mask: npt.NDArray[np.bool_], total: int) -> bool:
        return select_indices(self.select_index, self.history, indices, active_mask, total)

    def uncheck(self, indices: Sequence[int] | int, active_mask: npt.NDArray[np.bool_], total: int) -> bool:
        return uncheck_indices(self.select_index, self.history, indices, active_mask, total)

    def inverse(
        self,
        active_indices: npt.NDArray[Any],
        active_mask: npt.NDArray[np.bool_],
        total: int,
    ) -> bool:
        return inverse_selection(self.select_index, self.history, active_indices, active_mask, total)

    def apply(
        self,
        indices: Iterable[int],
        mode: str,
        active_mask: npt.NDArray[np.bool_],
        total: int,
    ) -> bool:
        return apply_selection_mode(self.select_index, self.history, indices, mode, active_mask, total)
