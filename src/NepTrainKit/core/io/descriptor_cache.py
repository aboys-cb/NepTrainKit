#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Pure-Python descriptor loading and PCA cache v2 helpers.

This module intentionally has zero PySide6 dependencies and preserves the
Wave 1 ``p0-science-io`` descriptor cache safety contracts:
- canonical little-endian float32 content hashing (normalizing -0.0 to +0.0)
- explicit model identity resolution (SHA-256 of loaded model or path fallback)
- strict disk vs. memory descriptor origin isolation
- schema-versioned v2 metadata validation with safe fallback on legacy/corrupt files
"""

from __future__ import annotations

import hashlib
import json
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from loguru import logger

from NepTrainKit.core import MessageManager
from NepTrainKit.core.utils import aggregate_per_atom_to_structure, read_nep_out_file

from .sampler import pca

__all__ = [
    "DESCRIPTOR_PCA_CACHE_VERSION",
    "DESCRIPTOR_PCA_CACHE_REQUIRED_KEYS",
    "DescriptorLoadResult",
    "descriptor_content_hash",
    "descriptor_model_identity",
    "descriptor_pca_cache_paths",
    "build_descriptor_pca_cache_metadata",
    "descriptor_pca_cache_matches",
    "load_or_compute_descriptor_pca",
    "load_descriptor_arrays",
]

DESCRIPTOR_PCA_CACHE_VERSION = 2
DESCRIPTOR_PCA_CACHE_REQUIRED_KEYS = (
    "cache_version",
    "descriptor_origin",
    "descriptor_path",
    "descriptor_size",
    "descriptor_mtime_ns",
    "descriptor_shape",
    "descriptor_content_hash",
    "descriptor_model_id",
    "atoms_num_hash",
)

_UNSET: Any = object()


@dataclass(frozen=True)
class DescriptorLoadResult:
    """Outcome of loading or generating raw descriptor matrices."""

    source: str
    origin: str
    raw_all: npt.NDArray[np.float32]
    atom_all: npt.NDArray[np.float32]
    loaded_from_disk: bool
    wrote_to_disk: bool


def descriptor_content_hash(desc_array: npt.NDArray[Any]) -> str:
    """Hash descriptor values using a canonical little-endian float32 byte layout."""
    normalized = np.ascontiguousarray(desc_array, dtype="<f4")
    if normalized.size != 0 and np.any((normalized == 0) & np.signbit(normalized)):
        normalized = normalized.copy()
        normalized[normalized == 0] = np.float32(0.0)
    return hashlib.sha256(normalized.tobytes()).hexdigest()


def descriptor_model_identity(
    *,
    nep_calc: Any = None,
    nep_txt_path: Path | str | None = None,
    loaded_model_hash: str | None = None,
) -> str:
    """Identify the model associated with the current descriptor space."""
    model_info = getattr(nep_calc, "model_info", None)
    calc_sha = getattr(model_info, "sha256", None)
    if isinstance(calc_sha, str) and calc_sha:
        return f"sha256:{calc_sha}"

    if nep_txt_path is not None:
        path = Path(nep_txt_path)
        if path.is_file():
            try:
                hasher = hashlib.sha256()
                with path.open("rb") as handle:
                    for chunk in iter(lambda: handle.read(65536), b""):
                        hasher.update(chunk)
                return f"sha256:{hasher.hexdigest()}"
            except OSError:
                pass

    if isinstance(loaded_model_hash, str) and loaded_model_hash:
        return f"sha256:{loaded_model_hash}"

    if nep_txt_path is not None:
        return f"path:{Path(nep_txt_path).as_posix()}"
    return "none"


def descriptor_pca_cache_paths(descriptor_path: Path | str) -> tuple[Path, Path]:
    """Return the ``(.pca2.npy, .pca2.json)`` sidecar paths for ``descriptor_path``."""
    base = Path(descriptor_path)
    return base.with_suffix(".pca2.npy"), base.with_suffix(".pca2.json")


def build_descriptor_pca_cache_metadata(
    descriptor_path: Path | str,
    desc_array: npt.NDArray[Any],
    atoms_num_list: Any,
    *,
    descriptor_origin: str = "disk",
    model_id: str | None = None,
    nep_calc: Any = None,
    nep_txt_path: Path | str | None = None,
    loaded_model_hash: str | None = None,
) -> dict[str, Any] | None:
    """Build v2 PCA cache metadata for disk-backed descriptors, or ``None`` if non-disk."""
    if descriptor_origin != "disk":
        return None
    path = Path(descriptor_path)
    try:
        stat = path.stat()
    except OSError:
        return None
    arr = np.asarray(desc_array)
    atoms = np.asarray(atoms_num_list if atoms_num_list is not None else [], dtype=np.int64)
    resolved_model_id = (
        model_id
        if model_id is not None
        else descriptor_model_identity(
            nep_calc=nep_calc,
            nep_txt_path=nep_txt_path,
            loaded_model_hash=loaded_model_hash,
        )
    )
    return {
        "cache_version": DESCRIPTOR_PCA_CACHE_VERSION,
        "descriptor_origin": descriptor_origin,
        "descriptor_path": path.name,
        "descriptor_size": int(stat.st_size),
        "descriptor_mtime_ns": int(stat.st_mtime_ns),
        "descriptor_shape": [int(v) for v in arr.shape],
        "descriptor_content_hash": descriptor_content_hash(arr),
        "descriptor_model_id": resolved_model_id,
        "atoms_num_hash": hashlib.sha256(atoms.tobytes()).hexdigest(),
    }


def descriptor_pca_cache_matches(
    cached_meta: Any,
    expected_meta: dict[str, Any],
) -> bool:
    """Return whether a cached PCA metadata payload strictly matches ``expected_meta``."""
    if not isinstance(cached_meta, dict):
        return False
    if cached_meta.get("cache_version") != DESCRIPTOR_PCA_CACHE_VERSION:
        return False
    for key in DESCRIPTOR_PCA_CACHE_REQUIRED_KEYS:
        if key not in cached_meta or cached_meta.get(key) != expected_meta.get(key):
            return False
    return True


def load_or_compute_descriptor_pca(
    descriptor_path: Path | str,
    desc_array: npt.NDArray[Any],
    atoms_num_list: Any,
    *,
    descriptor_origin: str = "disk",
    allow_disk_read: bool = True,
    allow_disk_write: bool = True,
    cache_outputs_enabled: bool = True,
    model_id: str | None = None,
    nep_calc: Any = None,
    nep_txt_path: Path | str | None = None,
    loaded_model_hash: str | None = None,
    pca_fn: Callable[[npt.NDArray[Any], int], npt.NDArray[Any]] = pca,
    metadata: Any = _UNSET,
    cache_paths: tuple[Path, Path] | None = None,
    cache_matches_fn: Callable[[Any, dict[str, Any]], bool] = descriptor_pca_cache_matches,
) -> npt.NDArray[Any]:
    """Load validated 2D PCA coordinates from disk cache or compute and persist them."""
    if metadata is _UNSET:
        resolved_metadata = build_descriptor_pca_cache_metadata(
            descriptor_path,
            desc_array,
            atoms_num_list,
            descriptor_origin=descriptor_origin,
            model_id=model_id,
            nep_calc=nep_calc,
            nep_txt_path=nep_txt_path,
            loaded_model_hash=loaded_model_hash,
        )
    else:
        resolved_metadata = metadata

    cache_path, meta_path = (
        descriptor_pca_cache_paths(descriptor_path)
        if cache_paths is None
        else cache_paths
    )
    if (
        allow_disk_read
        and resolved_metadata is not None
        and cache_path.exists()
        and meta_path.exists()
    ):
        try:
            cached_meta = json.loads(meta_path.read_text(encoding="utf8"))
            if cache_matches_fn(cached_meta, resolved_metadata):
                cached = np.load(cache_path)
                if cached.ndim == 2 and cached.shape[0] == desc_array.shape[0] and cached.shape[1] == 2:
                    return np.asarray(cached, dtype=np.float32)
        except Exception:
            logger.debug(traceback.format_exc())

    try:
        reduced = pca_fn(desc_array, 2)
    except Exception:
        MessageManager.send_error_message("PCA dimensionality reduction fails")
        return np.array([], dtype=np.float32)

    if allow_disk_write and resolved_metadata is not None and cache_outputs_enabled:
        try:
            np.save(cache_path, np.asarray(reduced, dtype=np.float32))
            meta_path.write_text(json.dumps(resolved_metadata, indent=2), encoding="utf8")
        except Exception:
            logger.debug(traceback.format_exc())
    return reduced


def load_descriptor_arrays(
    descriptor_path: Path | str,
    atoms_num_list: npt.NDArray[Any],
    *,
    cached_descriptors_usable: bool = True,
    generate_missing_descriptors: Callable[[], npt.NDArray[Any]] | None = None,
    cache_outputs_enabled: bool = True,
    read_out_fn: Callable[..., npt.NDArray[Any]] = read_nep_out_file,
    aggregate_fn: Callable[..., npt.NDArray[Any]] = aggregate_per_atom_to_structure,
    savetxt_fn: Callable[..., Any] = np.savetxt,
) -> DescriptorLoadResult:
    """Load raw descriptors from disk or generate them via ``generate_missing_descriptors``."""
    path = Path(descriptor_path)
    desc_array: npt.NDArray[Any] = np.array([])
    loaded_from_disk = False
    if path.exists() and cached_descriptors_usable:
        try:
            desc_array = read_out_fn(path, dtype=np.float32, ndmin=2)
        except Exception:
            desc_array = np.array([])

    atomic_desc_array = np.array([], dtype=np.float32)
    if desc_array.size != 0:
        if desc_array.shape[0] == np.sum(atoms_num_list):
            atomic_desc_array = np.asarray(desc_array, dtype=np.float32)
            desc_array = aggregate_fn(desc_array, atoms_num_list, map_func=np.mean, axis=0)
            loaded_from_disk = True
        elif desc_array.shape[0] == atoms_num_list.shape[0]:
            loaded_from_disk = True
        else:
            desc_array = np.array([])

    wrote_to_disk = False
    if desc_array.size == 0:
        if generate_missing_descriptors is None:
            return DescriptorLoadResult(
                source="none",
                origin="none",
                raw_all=np.array([], dtype=np.float32),
                atom_all=np.array([], dtype=np.float32),
                loaded_from_disk=False,
                wrote_to_disk=False,
            )
        desc_array = generate_missing_descriptors()
        if desc_array.size != 0 and cache_outputs_enabled:
            try:
                savetxt_fn(path, desc_array, fmt="%.6g")
                wrote_to_disk = True
            except OSError:
                logger.debug(traceback.format_exc())
                wrote_to_disk = False

    if desc_array.size != 0:
        return DescriptorLoadResult(
            source="disk" if loaded_from_disk else "nep",
            origin="disk" if (loaded_from_disk or wrote_to_disk) else "memory",
            raw_all=np.asarray(desc_array, dtype=np.float32),
            atom_all=atomic_desc_array,
            loaded_from_disk=loaded_from_disk,
            wrote_to_disk=wrote_to_disk,
        )

    return DescriptorLoadResult(
        source="none",
        origin="none",
        raw_all=np.array([], dtype=np.float32),
        atom_all=np.array([], dtype=np.float32),
        loaded_from_disk=False,
        wrote_to_disk=False,
    )
