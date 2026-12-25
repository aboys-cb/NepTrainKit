"""Dataset-owned immutable geometry snapshots for repeated analysis."""
from __future__ import annotations

import hashlib
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Callable, Hashable, Sequence, TypeVar

import numpy as np
from ase.data import atomic_numbers


_T = TypeVar("_T")
_PBC_TOKEN_FLAGS = {
    "t": 1,
    "true": 1,
    "1": 1,
    "yes": 1,
    "f": 0,
    "false": 0,
    "0": 0,
    "no": 0,
}


@dataclass(frozen=True)
class GeometrySnapshot:
    """Contiguous geometry arrays aligned with ``source_indices``."""

    source_indices: np.ndarray
    positions: np.ndarray
    atom_offsets: np.ndarray
    cells: np.ndarray
    pbc: np.ndarray
    atomic_numbers: np.ndarray

    def __post_init__(self) -> None:
        for array in (
            self.source_indices,
            self.positions,
            self.atom_offsets,
            self.cells,
            self.pbc,
            self.atomic_numbers,
        ):
            array.setflags(write=False)

    @property
    def structure_count(self) -> int:
        return int(self.source_indices.size)

    @property
    def atom_count(self) -> int:
        return int(self.positions.shape[0])


def structure_cell_array(
    structure: Any,
    *,
    dtype: Any = np.float64,
) -> np.ndarray:
    """Return contiguous cell data for ASE and plain-array structures."""
    cell = structure.cell
    storage = getattr(cell, "array", cell)
    return np.ascontiguousarray(storage, dtype=dtype)


def structure_pbc_flags(structure: Any) -> np.ndarray:
    fields = getattr(structure, "additional_fields", {}) or {}
    if "pbc" in fields:
        value = fields["pbc"]
    else:
        value = getattr(structure, "pbc", "T T T")
    if isinstance(value, str):
        tokens = value.replace(",", " ").split()
        if len(tokens) == 1:
            tokens *= 3
        if len(tokens) != 3:
            raise ValueError("A structure has invalid PBC metadata.")
        try:
            return np.asarray([_PBC_TOKEN_FLAGS[token.lower()] for token in tokens], dtype=np.uint8)
        except KeyError as exc:
            raise ValueError("A structure has invalid PBC metadata.") from exc
    if isinstance(value, (list, tuple, np.ndarray)):
        raw_items = np.asarray(value, dtype=object).reshape(-1)
        if raw_items.size == 1:
            raw_items = np.repeat(raw_items, 3)
        if raw_items.size != 3:
            raise ValueError("A structure has invalid PBC metadata.")
        if any(isinstance(item, str) for item in raw_items.tolist()):
            parsed: list[int] = []
            for item in raw_items.tolist():
                if isinstance(item, (bool, np.bool_)):
                    parsed.append(int(bool(item)))
                elif isinstance(item, str):
                    token = _PBC_TOKEN_FLAGS.get(item.strip().lower())
                    if token is None:
                        raise ValueError("A structure has invalid PBC metadata.")
                    parsed.append(token)
                elif isinstance(item, (int, np.integer)):
                    if int(item) not in (0, 1):
                        raise ValueError("A structure has invalid PBC metadata.")
                    parsed.append(int(item))
                else:
                    raise ValueError("A structure has invalid PBC metadata.")
            return np.ascontiguousarray(parsed, dtype=np.uint8)
    try:
        flags = np.asarray(value, dtype=np.uint8).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise ValueError("A structure has invalid PBC metadata.") from exc
    if flags.size == 1:
        flags = np.repeat(flags, 3)
    if flags.size != 3:
        raise ValueError("A structure has invalid PBC metadata.")
    return np.ascontiguousarray(flags, dtype=np.uint8)


def spin_fingerprint(
    structures: Sequence[Any],
    source_indices: Sequence[int] | np.ndarray | None = None,
) -> str:
    """Return a deterministic SHA-256 fingerprint over per-frame ``spin`` arrays.

    This helper lets cache layers distinguish frames that share identical
    geometry/composition but carry different magnetic states without altering
    :class:`GeometrySnapshot`.
    """
    if source_indices is None:
        indices = np.arange(len(structures), dtype=np.int64)
    else:
        indices = np.asarray(source_indices, dtype=np.int64).reshape(-1)
        if np.any(indices < 0) or np.any(indices >= len(structures)):
            raise IndexError("Geometry snapshot indices are outside the dataset.")

    digest = hashlib.sha256()
    digest.update(b"ntk-spin-fp-v1\0")
    digest.update(np.int64(indices.size).astype("<i8").tobytes())
    for raw_index in indices:
        index = int(raw_index)
        structure = structures[index]
        digest.update(np.int64(index).astype("<i8").tobytes())
        props = getattr(structure, "atomic_properties", None)
        if props is None:
            props = getattr(structure, "arrays", None)
        if not isinstance(props, Mapping) or "spin" not in props:
            digest.update(b"\x00")
            continue
        raw_spin = props["spin"]
        if raw_spin is None:
            digest.update(b"\x01none\0")
            continue
        try:
            arr = np.asarray(raw_spin)
        except Exception:
            digest.update(b"\x02bad\0")
            digest.update(repr(raw_spin).encode("utf-8", errors="replace"))
            continue
        atom_count = len(structure)
        if np.issubdtype(arr.dtype, np.number) and arr.shape == (atom_count, 3):
            values = np.ascontiguousarray(arr, dtype="<f8")
            if np.all(np.isfinite(values)):
                canonical = np.where(values == 0.0, 0.0, values).astype("<f8", copy=False)
                digest.update(b"\x03")
                digest.update(np.asarray(canonical.shape, dtype="<i8").tobytes())
                digest.update(canonical.tobytes())
            else:
                digest.update(b"\x04")
                digest.update(np.asarray(values.shape, dtype="<i8").tobytes())
                finite_mask = np.isfinite(values)
                sanitized = np.where(
                    finite_mask,
                    np.where(values == 0.0, 0.0, values),
                    0.0,
                ).astype("<f8")
                kind_code = np.where(
                    np.isnan(values),
                    1,
                    np.where(np.isposinf(values), 2, np.where(np.isneginf(values), 3, 0)),
                ).astype(np.uint8)
                digest.update(kind_code.tobytes())
                digest.update(sanitized.tobytes())
        else:
            digest.update(b"\x05")
            digest.update(np.asarray(arr.shape, dtype="<i8").tobytes())
            digest.update(str(arr.dtype).encode("ascii", errors="replace"))
            digest.update(b"\0")
            digest.update(repr(arr.tolist()).encode("utf-8", errors="replace"))
    return digest.hexdigest()


class StructureGeometryCache:
    """Cache one immutable full snapshot and the most recent projection.

    Mask changes only alter the requested ``source_indices``. The underlying
    geometry snapshot remains valid for the lifetime of its ``StructureData``.
    """

    def __init__(self, structures: Sequence[Any]) -> None:
        self._structures = tuple(structures)
        self._lock = threading.Lock()
        self._all_snapshot: GeometrySnapshot | None = None
        self._full_geometry_fingerprint: str | None = None
        self._projected_key: tuple[int, ...] | None = None
        self._projected_snapshot: GeometrySnapshot | None = None
        self._analysis_lock = threading.RLock()
        self._analysis_results: dict[tuple[str, Hashable], Any] = {}
        self._structure_evidence_lock = threading.RLock()
        self._structure_evidence: dict[tuple[str, Hashable], dict[int, Any]] = {}

    def full_geometry_fingerprint(self) -> str:
        """Return a deterministic SHA-256 digest of the immutable full geometry snapshot."""
        with self._lock:
            cached = self._full_geometry_fingerprint
            if cached is not None:
                return cached
            full = self._all_snapshot
            if full is None:
                full = self._build_all()
                self._all_snapshot = full
            digest = hashlib.sha256()
            digest.update(b"ntk-geom-fp-v1\0")
            for array in (
                full.source_indices,
                full.atom_offsets,
                full.positions,
                full.cells,
                full.pbc,
                full.atomic_numbers,
            ):
                digest.update(str(array.dtype).encode("ascii"))
                digest.update(np.asarray(array.shape, dtype="<i8").tobytes())
                digest.update(memoryview(np.ascontiguousarray(array)))
            result = digest.hexdigest()
            self._full_geometry_fingerprint = result
            return result

    def snapshot(self, source_indices: Sequence[int] | np.ndarray | None = None) -> GeometrySnapshot:
        """Return a contiguous snapshot for all or selected source rows."""
        with self._lock:
            full = self._all_snapshot
            if full is None:
                full = self._build_all()
                self._all_snapshot = full
            if source_indices is None:
                return full
            indices = np.asarray(source_indices, dtype=np.int64).reshape(-1)
            if np.any(indices < 0) or np.any(indices >= len(self._structures)):
                raise IndexError("Geometry snapshot indices are outside the dataset.")
            if np.array_equal(indices, full.source_indices):
                return full
            key = tuple(int(index) for index in indices)
            if key == self._projected_key and self._projected_snapshot is not None:
                return self._projected_snapshot
            projected = self._project(full, indices)
            self._projected_key = key
            self._projected_snapshot = projected
            return projected

    def analysis_result(
        self,
        namespace: str,
        key: Hashable,
        build: Callable[[], _T],
    ) -> tuple[_T, bool]:
        """Return one dataset-owned derived result and whether it was cached."""
        cache_key = (str(namespace), key)
        with self._analysis_lock:
            if cache_key in self._analysis_results:
                return self._analysis_results[cache_key], True
            result = build()
            self._analysis_results[cache_key] = result
            return result, False

    def get_structure_evidence(
        self,
        namespace: str,
        key: Hashable,
        source_indices: Sequence[int] | np.ndarray | None = None,
    ) -> dict[int, Any]:
        """Return cached per-structure evidence records indexed by ``source_index``."""
        cache_key = (str(namespace), key)
        with self._structure_evidence_lock:
            bucket = self._structure_evidence.get(cache_key)
            if not bucket:
                return {}
            if source_indices is None:
                return dict(bucket)
            return {
                int(index): bucket[int(index)]
                for index in source_indices
                if int(index) in bucket
            }

    def put_structure_evidence(
        self,
        namespace: str,
        key: Hashable,
        records: Mapping[int, Any],
    ) -> None:
        """Store per-structure evidence records indexed by ``source_index``."""
        if not records:
            return
        cache_key = (str(namespace), key)
        with self._structure_evidence_lock:
            bucket = self._structure_evidence.setdefault(cache_key, {})
            for source_index, value in records.items():
                bucket[int(source_index)] = value

    @staticmethod
    def _structure_atomic_numbers(
        structure: Any,
        type_map_z_cache: dict[tuple[str, ...], np.ndarray],
    ) -> np.ndarray:
        ap = getattr(structure, "atomic_properties", None)
        if isinstance(ap, Mapping) and "species" not in ap and "species_id" in ap:
            fields = getattr(structure, "additional_fields", None)
            tmap = fields.get("type_map") if isinstance(fields, Mapping) else None
            if tmap is not None:
                raw_sid = ap["species_id"]
                sid = (
                    raw_sid.ravel()
                    if isinstance(raw_sid, np.ndarray) and raw_sid.dtype.kind in ("i", "u")
                    else np.asarray(raw_sid, dtype=np.int32).ravel()
                )
                if sid.size == 0:
                    return np.empty(0, dtype=np.int16)
                if (
                    len(tmap) > 0
                    and (sid.dtype.kind == "u" or int(sid.min()) >= 0)
                    and int(sid.max()) < len(tmap)
                ):
                    key = tuple(str(symbol) for symbol in tmap)
                    z_map = type_map_z_cache.get(key)
                    if z_map is None:
                        z_map = np.asarray(
                            [atomic_numbers.get(symbol, -1) for symbol in key],
                            dtype=np.int16,
                        )
                        type_map_z_cache[key] = z_map
                    frame_numbers = z_map[sid]
                    if np.any(frame_numbers < 0):
                        raise ValueError("A structure contains an unknown element.")
                    return np.ascontiguousarray(frame_numbers, dtype=np.int16)
        symbols = tuple(str(symbol) for symbol in structure.elements)
        try:
            return np.asarray(
                [atomic_numbers[symbol] for symbol in symbols], dtype=np.int16
            )
        except KeyError as exc:
            raise ValueError("A structure contains an unknown element.") from exc

    def _build_all(self) -> GeometrySnapshot:
        positions: list[np.ndarray] = []
        cells: list[np.ndarray] = []
        pbc: list[np.ndarray] = []
        numbers: list[np.ndarray] = []
        atom_counts = np.empty(len(self._structures), dtype=np.int64)
        type_map_z_cache: dict[tuple[str, ...], np.ndarray] = {}
        for row, structure in enumerate(self._structures):
            frame_numbers = self._structure_atomic_numbers(structure, type_map_z_cache)
            frame_positions = np.ascontiguousarray(structure.positions, dtype=np.float32)
            frame_cell = structure_cell_array(structure, dtype=np.float32)
            atom_count = int(frame_numbers.shape[0])
            if frame_positions.shape != (atom_count, 3) or frame_cell.shape != (3, 3):
                raise ValueError("A structure has invalid positions or cell data.")
            positions.append(frame_positions)
            cells.append(frame_cell)
            pbc.append(structure_pbc_flags(structure))
            numbers.append(frame_numbers)
            atom_counts[row] = atom_count
        atom_offsets = np.empty(len(self._structures) + 1, dtype=np.int64)
        atom_offsets[0] = 0
        np.cumsum(atom_counts, out=atom_offsets[1:])
        return GeometrySnapshot(
            source_indices=np.arange(len(self._structures), dtype=np.int64),
            positions=(
                np.concatenate(positions, axis=0)
                if positions
                else np.empty((0, 3), dtype=np.float32)
            ),
            atom_offsets=atom_offsets,
            cells=np.stack(cells) if cells else np.empty((0, 3, 3), dtype=np.float32),
            pbc=np.stack(pbc) if pbc else np.empty((0, 3), dtype=np.uint8),
            atomic_numbers=(
                np.concatenate(numbers)
                if numbers
                else np.empty(0, dtype=np.int16)
            ),
        )

    @staticmethod
    def _project(full: GeometrySnapshot, indices: np.ndarray) -> GeometrySnapshot:
        counts = full.atom_offsets[indices + 1] - full.atom_offsets[indices]
        offsets = np.empty(indices.size + 1, dtype=np.int64)
        offsets[0] = 0
        np.cumsum(counts, out=offsets[1:])
        position_parts = [
            full.positions[int(full.atom_offsets[index]) : int(full.atom_offsets[index + 1])]
            for index in indices
        ]
        number_parts = [
            full.atomic_numbers[int(full.atom_offsets[index]) : int(full.atom_offsets[index + 1])]
            for index in indices
        ]
        return GeometrySnapshot(
            source_indices=np.ascontiguousarray(indices, dtype=np.int64),
            positions=(
                np.concatenate(position_parts, axis=0)
                if position_parts
                else np.empty((0, 3), dtype=np.float32)
            ),
            atom_offsets=offsets,
            cells=np.ascontiguousarray(full.cells[indices], dtype=np.float32),
            pbc=np.ascontiguousarray(full.pbc[indices], dtype=np.uint8),
            atomic_numbers=(
                np.concatenate(number_parts)
                if number_parts
                else np.empty(0, dtype=np.int16)
            ),
        )
