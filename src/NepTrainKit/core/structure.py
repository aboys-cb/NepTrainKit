#!/usr/bin/env python 
# -*- coding: utf-8 -*-

"""High-level data structures and helpers for NEP datasets."""
# @Time    : 2024/11/21 14:45
# @email    : 1747193328@qq.com
from __future__ import annotations
import json
import os
import re
import shutil
import tempfile
import traceback
from copy import deepcopy
from pathlib import Path
from functools import cached_property
from typing import Any,IO, Literal

import numpy as np
import numpy.typing as npt
from ase import neighborlist
from ase.data import covalent_radii as ase_covalent_radii

from loguru import logger
from scipy.sparse.csgraph import connected_components
from collections import defaultdict, Counter
from NepTrainKit.utils import timeit
from NepTrainKit.config import Config
from NepTrainKit.core.precision import as_storage_float_array, get_export_significant_digits, get_storage_float_dtype
from NepTrainKit.core.geometry_cache import structure_cell_array, structure_pbc_flags
from NepTrainKit.paths import PathLike, as_path, ensure_directory

try:
    from NepTrainKit._native import _audit as _native_audit
except ImportError:
    _native_audit = None

from NepTrainKit import module_path
ptable_path = module_path / "Config/ptable.json"
with ptable_path.open("r", encoding="utf-8") as f:
    table_info = json.loads(f.read())


atomic_numbers={elem_info["symbol"]:elem_info["number"] for elem_info in table_info.values()}

_EXTXYZ_BOOLEAN_TOKENS = {
    "t": True,
    "true": True,
    "1": True,
    "yes": True,
    "f": False,
    "false": False,
    "0": False,
    "no": False,
}


def _parse_extxyz_boolean_array(values: Any) -> np.ndarray:
    """Parse EXTXYZ logical tokens without treating every non-empty string as true."""
    raw = np.asarray(values, dtype=object)
    parsed: list[bool] = []
    for value in raw.reshape(-1):
        token = str(value).strip().lower()
        if token not in _EXTXYZ_BOOLEAN_TOKENS:
            raise ValueError(f"Invalid EXTXYZ logical value: {value!r}")
        parsed.append(_EXTXYZ_BOOLEAN_TOKENS[token])
    return np.asarray(parsed, dtype=np.bool_).reshape(raw.shape)


def _normalise_extxyz_pbc(value: Any) -> tuple[np.ndarray, str]:
    """Return validated PBC flags and their canonical EXTXYZ representation."""
    if isinstance(value, str):
        tokens = value.replace(",", " ").split()
    else:
        tokens = np.asarray(value, dtype=object).reshape(-1).tolist()
    if len(tokens) == 1:
        tokens *= 3
    if len(tokens) != 3:
        raise ValueError("EXTXYZ pbc must contain exactly three logical values.")
    flags = _parse_extxyz_boolean_array(tokens).reshape(3)
    return flags, " ".join("T" if flag else "F" for flag in flags)


def _format_float64_values(values: Any) -> str:
    """Format floating-point values for loss-minimised EXTXYZ round trips."""
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    return " ".join(format(float(v), ".17g") for v in arr)


def _format_atomic_float_values(values: Any, significant_digits: int) -> str:
    """Format per-atom floating-point values for user-facing EXTXYZ exports."""
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    digits = max(6, min(17, int(significant_digits)))
    fmt = f".{digits}g"
    return " ".join(format(float(v), fmt) for v in arr)


def _parse_extxyz_key_value_pairs(line: str) -> list[tuple[str, str]]:
    """Parse EXTXYZ header pairs while honoring backslash escapes in quotes."""
    pairs: list[tuple[str, str]] = []
    index = 0
    length = len(line)

    while index < length:
        while index < length and line[index].isspace():
            index += 1
        if index >= length:
            break

        key_start = index
        while index < length and line[index] != "=" and not line[index].isspace():
            index += 1
        key = line[key_start:index]
        while index < length and line[index].isspace():
            index += 1
        if not key or index >= length or line[index] != "=":
            while index < length and not line[index].isspace():
                index += 1
            continue

        index += 1
        while index < length and line[index].isspace():
            index += 1

        if index < length and line[index] == '"':
            index += 1
            value_chars: list[str] = []
            while index < length:
                char = line[index]
                index += 1
                if char == "\\" and index < length:
                    value_chars.append(line[index])
                    index += 1
                elif char == '"':
                    break
                else:
                    value_chars.append(char)
            value = "".join(value_chars)
        else:
            value_start = index
            while index < length and not line[index].isspace():
                index += 1
            value = line[value_start:index]

        pairs.append((key, value))

    return pairs


_EXTXYZ_INTERNAL_INFO_KEYS = frozenset({"type_map", "_response_manifest_record"})
_EXTXYZ_RESERVED_HEADER_KEYS = frozenset({"lattice", "properties"})
_EXTXYZ_INVALID_KEY_CHARS_RE = re.compile(r'[\s="\'\\]+')
_PRECISE_MAGNETIC_FIELDS = frozenset({"spin", "mforce", "force_mag"})


def _flatten_single_line_text(text: str) -> str:
    """Eliminate raw line breaks so EXTXYZ header values stay strictly single-line."""
    return (
        text.replace("\r\n", "\\n")
        .replace("\r", "\\n")
        .replace("\n", "\\n")
        .replace("\u2028", "\\n")
        .replace("\u2029", "\\n")
    )


def _quote_extxyz_string(value: str) -> str:
    """Quote a string value so parsing and writing preserve its contents on one line."""
    single_line = _flatten_single_line_text(value)
    escaped = single_line.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _sanitize_extxyz_key(key: Any) -> str | None:
    """Return a valid single-token EXTXYZ header key, or ``None`` to skip it."""
    if key is None:
        return None
    raw = str(key).strip()
    if not raw:
        return None
    if raw in _EXTXYZ_INTERNAL_INFO_KEYS or raw.lower() in _EXTXYZ_RESERVED_HEADER_KEYS:
        return None
    trimmed = raw.strip(" \t\r\n=\"'\\")
    if not trimmed:
        return None
    cleaned = _EXTXYZ_INVALID_KEY_CHARS_RE.sub("_", trimmed)
    if (
        not cleaned
        or cleaned in _EXTXYZ_INTERNAL_INFO_KEYS
        or cleaned.lower() in _EXTXYZ_RESERVED_HEADER_KEYS
    ):
        return None
    return cleaned


def _extract_spacegroup_symbol(value: Any) -> str | None:
    """Return a single-line symbol string for Spacegroup-like objects."""
    if value is None or isinstance(
        value,
        (str, bytes, int, float, bool, np.generic, np.ndarray, dict, list, tuple, set, frozenset),
    ):
        return None
    symbol = getattr(value, "symbol", None)
    if not isinstance(symbol, str):
        return None
    type_name = type(value).__name__.lower()
    module_name = getattr(type(value), "__module__", "").lower()
    is_spacegroup = (
        "spacegroup" in type_name
        or "spacegroup" in module_name
        or (hasattr(value, "no") and hasattr(value, "setting"))
    )
    if not is_spacegroup:
        return None
    return " ".join(symbol.replace("\r", " ").replace("\n", " ").split())


def _to_json_compatible(value: Any) -> Any:
    """Convert nested Python, NumPy, and ASE metadata objects into JSON-safe values."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    sg_symbol = _extract_spacegroup_symbol(value)
    if sg_symbol is not None:
        return sg_symbol
    if isinstance(value, np.ndarray):
        return _to_json_compatible(value.tolist())
    if isinstance(value, dict):
        return {str(k): _to_json_compatible(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json_compatible(v) for v in value]
    if isinstance(value, (set, frozenset)):
        ordered = sorted(value, key=lambda item: (type(item).__name__, str(item)))
        return [_to_json_compatible(v) for v in ordered]
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return _flatten_single_line_text(str(value))


def _can_use_ase_json_prefix(payload: Any) -> bool:
    """Return True when ASE's ``_JSON`` decoder can safely parse ``payload`` on NumPy >=1.24."""
    try:
        np.array(payload)
    except ValueError:
        return False
    return True


def _encode_extxyz_json(value: Any) -> str:
    """Encode a container as single-line JSON, using ASE's ``_JSON`` prefix when safe."""
    payload = _to_json_compatible(value)
    compact = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    if _can_use_ase_json_prefix(payload):
        return f"_JSON {compact}"
    return compact


def _sanitize_extxyz_info_value(value: Any, *, key: str | None = None) -> Any:
    """Normalize an EXTXYZ header metadata value to a single-line serializable payload."""
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(np.float64(value))
    sg_symbol = _extract_spacegroup_symbol(value)
    if sg_symbol is not None:
        return sg_symbol
    if isinstance(value, str):
        return _flatten_single_line_text(value)
    if isinstance(value, bytes):
        return _flatten_single_line_text(value.decode("utf-8", errors="replace"))
    if isinstance(value, os.PathLike):
        return _flatten_single_line_text(os.fspath(value))
    if isinstance(value, np.ndarray):
        if key in {"virial", "stress"}:
            target_dtype = np.float64 if value.dtype == np.float64 else get_storage_float_dtype()
            return np.asarray(value, dtype=target_dtype).reshape(-1)
        if value.ndim == 0:
            return _sanitize_extxyz_info_value(value.item(), key=key)
        if value.ndim == 1 and value.size > 0 and value.dtype.kind in {"f", "i", "u", "b"}:
            return value
        return _encode_extxyz_json(value)
    if isinstance(value, dict):
        return _encode_extxyz_json(value)
    if isinstance(value, (list, tuple, set, frozenset)):
        items = (
            sorted(value, key=lambda item: (type(item).__name__, str(item)))
            if isinstance(value, (set, frozenset))
            else list(value)
        )
        if key in {"virial", "stress"}:
            try:
                return np.asarray(items, dtype=get_storage_float_dtype()).reshape(-1)
            except (TypeError, ValueError):
                pass
        if not items:
            return _encode_extxyz_json([])
        if all(isinstance(v, (bool, np.bool_)) for v in items):
            return [bool(v) for v in items]
        if all(
            isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_))
            for v in items
        ):
            return [int(v) for v in items]
        if all(
            isinstance(v, (int, float, np.integer, np.floating))
            and not isinstance(v, (bool, np.bool_))
            for v in items
        ):
            return np.asarray([float(v) for v in items], dtype=np.float64)
        return _encode_extxyz_json(items)
    return _flatten_single_line_text(str(value))


def _format_extxyz_global_pair(key: Any, value: Any) -> str | None:
    """Format a validated single-line ``key=value`` pair for an EXTXYZ header."""
    clean_key = _sanitize_extxyz_key(key)
    if clean_key is None:
        return None
    sanitized = _sanitize_extxyz_info_value(value, key=clean_key)
    if sanitized is None:
        return None
    if isinstance(sanitized, (bool, np.bool_)):
        return f"{clean_key}={'T' if bool(sanitized) else 'F'}"
    if isinstance(sanitized, (int, np.integer)):
        return f"{clean_key}={int(sanitized)}"
    if isinstance(sanitized, (float, np.floating)):
        scalar_text = format(float(np.float64(sanitized)), ".17g")
        return f"{clean_key}={scalar_text}"
    if isinstance(sanitized, np.ndarray):
        if sanitized.size == 0:
            return f"{clean_key}={_quote_extxyz_string('_JSON []')}"
        if sanitized.dtype.kind == "f":
            value_str = _format_float64_values(sanitized)
        elif sanitized.dtype.kind in {"i", "u"}:
            value_str = " ".join(str(int(v)) for v in sanitized.reshape(-1))
        elif sanitized.dtype.kind == "b":
            value_str = " ".join("T" if bool(v) else "F" for v in sanitized.reshape(-1))
        else:
            return f"{clean_key}={_quote_extxyz_string(_encode_extxyz_json(sanitized))}"
        return f'{clean_key}="{value_str}"'
    if isinstance(sanitized, list):
        if not sanitized:
            return f"{clean_key}={_quote_extxyz_string('_JSON []')}"
        if all(isinstance(v, (bool, np.bool_)) for v in sanitized):
            value_str = " ".join("T" if bool(v) else "F" for v in sanitized)
            return f'{clean_key}="{value_str}"'
        if all(
            isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_))
            for v in sanitized
        ):
            value_str = " ".join(str(int(v)) for v in sanitized)
            return f'{clean_key}="{value_str}"'
        if all(
            isinstance(v, (int, float, np.integer, np.floating))
            and not isinstance(v, (bool, np.bool_))
            for v in sanitized
        ):
            value_str = _format_float64_values(sanitized)
            return f'{clean_key}="{value_str}"'
        return f"{clean_key}={_quote_extxyz_string(_encode_extxyz_json(sanitized))}"
    return f"{clean_key}={_quote_extxyz_string(str(sanitized))}"


def sanitize_ase_atoms_info(atoms: Any) -> None:
    """Normalize ``atoms.info`` in place after ASE imports such as CIF files.

    Converts ``Spacegroup`` objects into single-line symbols, removes invalid or
    ``None`` entries, flattens multiline strings, and ensures nested containers
    are JSON-safe while preserving ``dict`` values for downstream Make Dataset
    cards.
    """
    info = getattr(atoms, "info", None)
    if not isinstance(info, dict) or not info:
        return
    preserved_exact_keys = {
        k for k in info if isinstance(k, str) and _sanitize_extxyz_key(k) == k
    }
    cleaned_info: dict[str, Any] = {}
    for raw_key, value in list(info.items()):
        if raw_key in {"Config_type", "config_type"}:
            if value is None:
                continue
            cleaned_info[raw_key] = (
                _flatten_single_line_text(value) if isinstance(value, str) else value
            )
            continue
        clean_key = _sanitize_extxyz_key(raw_key)
        if clean_key is None:
            continue
        if raw_key != clean_key and (
            clean_key in preserved_exact_keys or clean_key in cleaned_info
        ):
            continue
        if value is None:
            continue
        if clean_key in {"energy", "energy_original", "pbc"}:
            cleaned_info[clean_key] = _sanitize_extxyz_info_value(value, key=clean_key)
            continue
        if clean_key in {"virial", "stress"}:
            if isinstance(value, np.ndarray) and value.dtype.kind in {"f", "i", "u"}:
                cleaned_info[clean_key] = value
            else:
                cleaned_info[clean_key] = _sanitize_extxyz_info_value(value, key=clean_key)
            continue
        if isinstance(value, (bool, np.bool_)):
            cleaned_info[clean_key] = bool(value)
            continue
        if isinstance(value, (int, np.integer)):
            cleaned_info[clean_key] = int(value)
            continue
        if isinstance(value, (float, np.floating)):
            cleaned_info[clean_key] = float(np.float64(value))
            continue
        sg_symbol = _extract_spacegroup_symbol(value)
        if sg_symbol is not None:
            cleaned_info[clean_key] = sg_symbol
            continue
        if isinstance(value, str):
            cleaned_info[clean_key] = _flatten_single_line_text(value)
            continue
        if isinstance(value, dict):
            cleaned_info[clean_key] = _to_json_compatible(value)
            continue
        if isinstance(value, np.ndarray):
            if value.ndim == 0:
                sanitized_scalar = _sanitize_extxyz_info_value(value.item(), key=clean_key)
                if sanitized_scalar is not None:
                    cleaned_info[clean_key] = sanitized_scalar
            elif value.dtype.kind in {"f", "i", "u", "b"}:
                cleaned_info[clean_key] = value
            else:
                payload = _to_json_compatible(value)
                cleaned_info[clean_key] = (
                    payload
                    if _can_use_ase_json_prefix(payload)
                    else json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
                )
            continue
        if isinstance(value, (list, tuple, set, frozenset)):
            payload = _to_json_compatible(value)
            cleaned_info[clean_key] = (
                payload
                if _can_use_ase_json_prefix(payload)
                else json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
            )
            continue
        sanitized = _sanitize_extxyz_info_value(value, key=clean_key)
        if sanitized is not None:
            cleaned_info[clean_key] = sanitized

    info.clear()
    info.update(cleaned_info)


def _count_nonzero_atomic_vectors(values: Any) -> int:
    """Count atoms whose scalar or vector per-atom property is non-zero."""
    arr = np.asarray(values)
    if arr.size == 0:
        return 0
    if arr.ndim == 1:
        return int(np.count_nonzero(arr != 0))
    reshaped = arr.reshape(arr.shape[0], -1)
    return int(np.sum(np.any(reshaped != 0, axis=1)))


def _normalize_float_field(value: Any, float_dtype: np.dtype[Any] | None = None) -> Any:
    """Normalize floating-point payloads to the configured storage dtype."""
    dtype = float_dtype or get_storage_float_dtype()
    if isinstance(value, np.ndarray):
        if value.dtype.kind == "f":
            return np.asarray(value, dtype=dtype)
        return value
    if isinstance(value, (list, tuple)):
        try:
            arr = np.asarray(value)
        except (TypeError, ValueError):
            return value
        if arr.dtype.kind == "f":
            return np.asarray(arr, dtype=dtype)
    return value


class Structure:
    """Container for EXTXYZ frames (lattice, positions, species, and fields).

    Notes
    -----
    - Coordinates are stored in Cartesian Angstroms under ``pos``.
    - Frame-level attributes like ``energy``, ``pbc``, and ``virial`` live in ``additional_fields``.
    Examples
    ------
    >>> from NepTrainKit.core.structure import Structure
    # read structure from file by iterating over it
    >>> for structure in  Structure.iter_read_multiple(filename="train.xyz"):
    ...     print(structure)
    # read structure from file
    >>> structure_list = Structure.read_multiple(filename="train.xyz")
    """

    def __init__(self,
                 lattice: list[float]|npt.NDArray[np.float64],
                 atomic_properties:dict[str,npt.NDArray[Any]],
                 properties:list[dict[str,str]],
                 additional_fields:dict[str,Any],
                 *,
                 float_dtype: npt.DTypeLike | None = None):
        """Initialize a Structure instance.

        Parameters
        ----------
        lattice : list[float] or numpy.ndarray
            Lattice matrix in Angstroms with shape (3, 3).
        atomic_properties : dict[str, numpy.ndarray]
            Per-atom arrays. Must include "pos" of shape (N, 3).
        properties : list[dict[str, str]]
            EXTXYZ Properties descriptors for per-atom arrays.
        additional_fields : dict[str, Any]
            Frame-level attributes (e.g., "energy", "pbc", "virial").
        float_dtype : numpy.typing.DTypeLike, optional
            Storage float dtype override to avoid repeated config lookups in batch loads.
        """
        super().__init__()
        self.properties = properties
        storage_dtype = np.dtype(float_dtype) if float_dtype is not None else get_storage_float_dtype()
        self.lattice = np.asarray(lattice, dtype=storage_dtype).reshape((3, 3))
        property_types = {prop["name"]: prop.get("type") for prop in self.properties}
        self.atomic_properties = {}
        for key, value in atomic_properties.items():
            ptype = property_types.get(key)
            if ptype == "R":
                arr = np.asarray(value)
                target_dtype = (
                    np.float64
                    if key in _PRECISE_MAGNETIC_FIELDS and arr.dtype == np.float64
                    else storage_dtype
                )
                self.atomic_properties[key] = np.asarray(arr, dtype=target_dtype)
            elif ptype == "I":
                self.atomic_properties[key] = np.asarray(value, dtype=np.int32)
            elif ptype == "L":
                self.atomic_properties[key] = np.asarray(value, dtype=np.bool_)
            elif ptype == "S":
                self.atomic_properties[key] = np.asarray(value, dtype=np.str_)
            else:
                if (
                    key in _PRECISE_MAGNETIC_FIELDS
                    and isinstance(value, np.ndarray)
                    and value.dtype == np.float64
                ):
                    self.atomic_properties[key] = value
                else:
                    self.atomic_properties[key] = _normalize_float_field(value, storage_dtype)
        self.additional_fields = {}
        for key, value in additional_fields.items():
            if key in {"energy", "energy_original"} and isinstance(value, (float, int, np.number)) and not isinstance(value, (bool, np.bool_)):
                self.additional_fields[key] = float(np.float64(value))
            elif key in {"virial", "stress"} and value is not None:
                self.additional_fields[key] = np.asarray(value, dtype=storage_dtype).reshape(-1)
            else:
                self.additional_fields[key] = _normalize_float_field(value, storage_dtype)
        for energy_key in ("energy", "energy_original"):
            if (
                energy_key in self.additional_fields
                and isinstance(self.additional_fields[energy_key], (float, int, np.number))
                and not isinstance(self.additional_fields[energy_key], (bool, np.bool_))
            ):
                self.additional_fields[energy_key] = float(np.float64(self.additional_fields[energy_key]))
        self.filter_list = ["species_id"]

    @property
    def force_label(self) -> str:
        """Resolve the active force alias after atomic property edits."""
        return "force" if "force" in self.atomic_properties else "forces"

    @property
    def tag(self)->str:
        """Alias for the ``Config_type`` additional field."""
        return self.additional_fields.get("Config_type", "")

    @tag.setter
    def tag(self, value):
        self.additional_fields["Config_type"] = value
    def get_prop_key(self,additional_fields=True,atomic_properties=True)->list[str]:
        """List all property keys available on the structure.

        Parameters
        ----------
        additional_fields : bool, default=True
            Include keys from ``additional_fields``.
        atomic_properties : bool, default=True
            Include keys from ``atomic_properties``.

        Returns
        -------
        list of str
            Combined keys such as ["pos", "energy", ...].
        """
        keys=[]
        if additional_fields:
            keys.extend(self.additional_fields.keys())
        if atomic_properties:
            keys.extend(self.atomic_properties.keys())
        return keys
    def remove_atomic_properties(self,key:str):
        """Remove an atomic array property.

        Parameters
        ----------
        key : str
            Name of the property to delete.
        """
        if key in self.atomic_properties:
            self.atomic_properties.pop(key)
            for prop in self.properties:
                if prop["name"]==key:
                    self.properties.remove(prop)
                    break

    def __len__(self):
        # Delegate to num_atoms to avoid forcing symbol construction
        return self.num_atoms

    @classmethod
    def read_xyz(cls, filename:str) -> Structure:
        """Read a single EXTXYZ structure from a file path.

        Parameters
        ----------
        filename : str
            Path to an .xyz file containing a single frame.

        Returns
        -------
        Structure
            Parsed structure instance.
        """
        with open(filename, 'r',encoding="utf8") as f:
            structure = cls.parse_xyz(f.read())
        return structure

    @staticmethod
    def iter_read_multiple(filename: str, cancel_event=None):
        
        """Iterate frames in a multi-structure EXTXYZ file.

        Parameters
        ----------
        filename : str
            Path to a multi-frame .xyz file.
        cancel_event : threading.Event or None, optional
            If provided and is_set(), stop early.

        Yields
        ------
        Structure
            Parsed structures one by one.
        Examples
        ------
        >>> from NepTrainKit.core.structure import Structure
        >>> for structure in  Structure.iter_read_multiple(filename="train.xyz"):
        ...     print(structure)
        """
        storage_dtype = get_storage_float_dtype()
        with open(filename, "r",encoding="utf8") as file:
            while True:
                if cancel_event is not None and getattr(cancel_event, "is_set", None) and cancel_event.is_set():
                    return
                num_atoms_line = file.readline()
                if not num_atoms_line:
                    break
                num_atoms_line = num_atoms_line.strip()
                if not num_atoms_line:
                    continue

                num_atoms = int(num_atoms_line)

                global_line = file.readline()
                if not global_line:
                    break
                structure_lines = [num_atoms_line, global_line.rstrip()]
                for _ in range(num_atoms):
                    if cancel_event is not None and getattr(cancel_event, "is_set", None) and cancel_event.is_set():
                        return
                    line = file.readline()
                    if not line:
                        break
                    structure_lines.append(line.rstrip())

                yield Structure.parse_xyz(structure_lines, float_dtype=storage_dtype)

    @property
    def cell(self):
        """Simulation cell lattice vectors.

        Returns
        -------
        ndarray, shape (3, 3)
            Row-wise lattice vectors ``[a, b, c]``.
        """
        return self.lattice

    @property
    def volume(self):
        """Cell volume.

        Returns
        -------
        float
            Volume of the simulation cell.
        """
        return np.abs(np.linalg.det(self.lattice))

    @property
    def abc(self):
        """Lattice vector lengths (a, b, c).

        Returns
        -------
        ndarray, shape (3,), dtype float
            Lengths of the three lattice vectors in Å.
        """
        return np.linalg.norm(self.lattice, axis=1)

    @property
    def angles(self):
        """Lattice angles (alpha, beta, gamma) in degrees.

        Returns
        -------
        ndarray, shape (3,), dtype float
            Angles α, β, γ in degrees.
        """
        a_vec, b_vec, c_vec = self.lattice

        def _angle(v1, v2):
            cos_ang = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
            cos_ang = np.clip(cos_ang, -1.0, 1.0)
            return np.degrees(np.arccos(cos_ang))

        alpha = _angle(b_vec, c_vec)
        beta = _angle(a_vec, c_vec)
        gamma = _angle(a_vec, b_vec)
        return np.array([alpha, beta, gamma], dtype=np.float64)

    def element_counts_dict(self) -> dict[str, int]:
        """Return ``{symbol: count}`` without materializing string ``species`` arrays."""
        ap = self.atomic_properties
        if "species" not in ap:
            sid = ap.get("species_id")
            tmap = self.additional_fields.get("type_map") if hasattr(self, "additional_fields") else None
            if sid is not None and tmap is not None:
                sid_arr = sid.ravel() if isinstance(sid, np.ndarray) and sid.dtype.kind in ("i", "u") else np.asarray(sid, dtype=np.int64).ravel()
                if sid_arr.size == 0:
                    return {}
                if len(tmap) > 0 and (sid_arr.dtype.kind == "u" or int(sid_arr.min()) >= 0) and int(sid_arr.max()) < len(tmap):
                    counts = np.bincount(sid_arr, minlength=len(tmap))
                    result: dict[str, int] = {}
                    for idx, count in enumerate(counts):
                        if count > 0:
                            sym = str(tmap[idx])
                            result[sym] = result.get(sym, 0) + int(count)
                    return result
        elems = self.elements
        raw_counts = Counter(elems.tolist() if isinstance(elems, np.ndarray) else elems)
        return {str(sym): int(count) for sym, count in raw_counts.items()}

    def atomic_numbers_view(self, dtype: npt.DTypeLike = np.int16) -> npt.NDArray[Any]:
        """Return atomic numbers as a 1D array without materializing string ``species``."""
        target_dtype = np.dtype(dtype)
        ap = self.atomic_properties
        if "species" not in ap:
            sid = ap.get("species_id")
            tmap = self.additional_fields.get("type_map") if hasattr(self, "additional_fields") else None
            if sid is not None and tmap is not None:
                sid_arr = sid.ravel() if isinstance(sid, np.ndarray) and sid.dtype.kind in ("i", "u") else np.asarray(sid, dtype=np.int32).ravel()
                if sid_arr.size == 0:
                    return np.empty(0, dtype=target_dtype)
                if len(tmap) > 0 and (sid_arr.dtype.kind == "u" or int(sid_arr.min()) >= 0) and int(sid_arr.max()) < len(tmap):
                    map_arr = np.asarray(
                        [atomic_numbers.get(str(sym), -1) for sym in tmap],
                        dtype=np.int32,
                    )
                    nums = map_arr[sid_arr]
                    if np.any(nums < 0):
                        raise ValueError("A structure contains an unknown element.")
                    return nums.astype(target_dtype, copy=False)
        elems = self.elements
        seq = elems.tolist() if isinstance(elems, np.ndarray) else elems
        try:
            return np.asarray([atomic_numbers[str(sym)] for sym in seq], dtype=target_dtype)
        except KeyError as exc:
            raise ValueError("A structure contains an unknown element.") from exc

    @property
    def numbers(self):
        """Atomic numbers of all atoms in the cell.

        Returns
        -------
        list[int]
            List of atomic numbers in the same order as :attr:`elements`.
        """
        ap = self.atomic_properties
        # Fast path: map species_id -> atomic number using type_map
        if "species" not in ap:
            sid = ap.get("species_id")
            tmap = self.additional_fields.get("type_map") if hasattr(self, "additional_fields") else None
            if sid is not None and tmap is not None:
                try:
                    map_arr = np.array([atomic_numbers[str(sym)] for sym in tmap], dtype=np.int32)
                    return map_arr[np.asarray(sid, dtype=np.int32)].flatten().tolist()
                except Exception:
                    pass
        # Fallback: derive from string symbols
        return [atomic_numbers[element] for element in self.elements]
    @property
    def magnetic_atom_count(self) -> int:
        """Number of atoms with a non-zero magnetic moment in ``spin``.

        Returns
        -------
        int
            Count of atoms whose ``spin`` entry is non-zero. Returns 0 when
            ``spin`` is absent.
        """
        if "spin" not in self.atomic_properties:
            return 0
        return _count_nonzero_atomic_vectors(self.atomic_properties["spin"])

    @property
    def mforce_atom_count(self) -> int:
        """Number of atoms with a non-zero magnetic-force label.

        Returns
        -------
        int
            Count of atoms whose ``force_mag`` or ``mforce`` entry is **not**
            ``[0, 0, 0]``. Returns 0 if both fields are absent.
        """
        key = "force_mag" if "force_mag" in self.atomic_properties else "mforce"
        if key not in self.atomic_properties:
            return 0
        return _count_nonzero_atomic_vectors(self.atomic_properties[key])

    @property
    def spin_num(self)->int:
        """Backward-compatible alias for :attr:`mforce_atom_count`.

        Prefer :attr:`mforce_atom_count` for magnetic-force counts and
        :attr:`magnetic_atom_count` for non-zero ``spin`` moment counts.
        """
        return self.mforce_atom_count
    @cached_property
    def formula(self):
        """Chemical formula string (plain text).

        Returns
        -------
        str
            Formula like ``H2O``, ``Fe3O4`` without sub-scripts.
        """
        return self.__get_formula(sub=False)

    @cached_property
    def html_formula(self)->str:
        """Chemical formula string with HTML sub-scripts.

        Returns
        -------
        str
            Formula like ``H<sub>2</sub>O`` for direct HTML rendering.
        """
        return self.__get_formula(sub=True)

    def __get_formula(self, sub=False)->str:
        # priority = {'C': 0, 'H': 1}

        def priority(sym):
            if sym == 'C':
                return (0, 0)
            if sym == 'H':
                return (0, 1)
            z = atomic_numbers.get(sym, 999)
            return (1, z) if z != 999 else (2, sym)

        cnt = self.element_counts_dict()
        count2 = dict(sorted(cnt.items(), key=lambda kv: priority(kv[0])))
        if sub:
            formula = ''.join(symb + ("<sub>" + str(n) + "</sub>" if n > 1 else '')
                              for symb, n in count2.items())
        else:

            formula = ''.join(symb + (str(n) if n > 1 else '')
                              for symb, n in count2.items())
        return formula
    @property
    def per_atom_energy(self):
        """Energy per atom.

        Returns
        -------
        float
            Total energy divided by the number of atoms (same units as :attr:`energy`).
        """
        return self.energy/self.num_atoms
    @property
    def energy(self):
        """Total energy of the structure.

        Returns
        -------
        float
            Value stored in ``additional_fields['energy']``.
        """
        return self.additional_fields["energy"]

    @energy.setter
    def energy(self,new_energy:float):
        """Set total energy."""
        self.additional_fields["energy"] = float(np.float64(new_energy))
    @property
    def has_energy(self):
        """Check if energy or stress data is available.

        Returns
        -------
        bool
            ``True`` if ``additional_fields`` contains ``energy`` .
        """
        return "energy" in self.additional_fields.keys()

    @property
    def forces(self):
        """Per-atom force array.

        Returns
        -------
        ndarray, shape (N, 3), dtype float64
            Forces in eV/Å for each atom.
        """
        return self.atomic_properties[self.force_label]
    @forces.setter
    def forces(self,arr:npt.NDArray[np.float64]):
        """Assign per-atom forces and ensure metadata exists."""
        has_forces=[i["name"]==self.force_label for i in self.properties]
        if not any(has_forces):
            self.properties.append({'name': self.force_label, 'type': 'R', 'count': 3})
        self.atomic_properties[self.force_label] = np.asarray(arr, dtype=get_storage_float_dtype()).reshape(-1, 3)

    @property
    def has_forces(self):
        """Check if forces or stress data is available.

        Returns
        -------
        bool
            ``True`` if ``atomic_properties`` contains ``self.force_label``.
        """
        return self.force_label in self.atomic_properties.keys()

    @property
    def bec(self) -> npt.NDArray[np.float64]:
        """Per-atom Born effective charge tensor as (N, 9)."""
        return self.atomic_properties["bec"]

    @bec.setter
    def bec(self, arr: npt.NDArray[np.float64]):
        """Assign per-atom BEC and ensure metadata exists."""
        bec_arr = np.asarray(arr, dtype=get_storage_float_dtype()).reshape(-1, 9)
        has_bec = any(p.get("name") == "bec" for p in self.properties)
        if not has_bec:
            self.properties.append({"name": "bec", "type": "R", "count": 9})
        self.atomic_properties["bec"] = bec_arr

    @property
    def has_bec(self) -> bool:
        """Return True when BEC data is present."""
        return "bec" in self.atomic_properties

    @property
    def has_virial(self):
        """Check if virial or stress data is available.

        Returns
        -------
        bool
            ``True`` if ``additional_fields`` contains ``virial`` or ``stress``.
        """
        return "virial" in self.additional_fields.keys() or "stress" in self.additional_fields.keys()

    @property
    def virial(self):
        r"""Virial vector (flattened).

        If only stress is present, convert via :math:`\mathrm{virial} = -\mathrm{stress} \times V`.

        Returns
        -------
        ndarray, shape (9,), dtype float
            Flattened virial in eV; ordering: ``[xx, xy, xz, yx, yy, yz, zx, zy, zz]``.

        Raises
        ------
        ValueError
            If neither virial nor stress is available.
        """
        try:
            vir =self.additional_fields["virial"]
        except:
            try:
                vir = self.additional_fields["stress"]  * self.volume * -1
            except:
                raise ValueError("No virial or stress data")
        return vir
    @virial.setter
    def virial(self,new_virial:npt.NDArray[np.float64]):
        """Set virial array."""
        self.additional_fields["virial"] = np.asarray(new_virial, dtype=get_storage_float_dtype()).reshape(-1)

    @property
    def nep_virial(self):
        """Virial in NEP 6-component order per atom.

        Returns
        -------
        ndarray, shape (6,), dtype float
            [xx, yy, zz, xy, yz, zx] components in eV/atom.
        """
        vir = np.asarray(self.virial).reshape(-1)
        if vir.size == 6:
            return vir / self.num_atoms
        if vir.size == 9:
            return vir[[0, 4, 8, 1, 5, 6]] / self.num_atoms
        raise ValueError(f"Expected 6 or 9 virial components, got {vir.size}.")

    @property
    def nep_dipole(self):
        """Dipole moment per atom in NEP format.

        Returns
        -------
        ndarray, shape (3,), dtype float64
            Dipole vector in e·Å/atom, parsed from ``additional_fields['dipole']``.
        """
        dipole=np.array(self.dipole.split(" "),dtype=np.float64)
        return dipole/self.num_atoms

    @property
    def nep_polarizability(self):
        """Polarizability tensor per atom in NEP 6-component order.

        Returns
        -------
        ndarray, shape (6,), dtype float64
            [xx, yy, zz, xy, yz, zx] components in Å³/atom.
        """
        vir = np.array(self.pol.split(" "), dtype=np.float64)
        return vir[[0,4,8,1,5,6]] / self.num_atoms

    def get_chemical_symbols(self):
        """Return chemical symbols for all atoms.

        Returns
        -------
        list[str]
            Same as :attr:`elements`.
        """
        return self.elements

    @property
    def elements(self):
        """Chemical symbols of all atoms.

        Returns
        -------
        ndarray, shape (N,), dtype str
            Symbol for each atom.
        """
        ap = self.atomic_properties
        if 'species' in ap:
            return ap['species']
        # Lazily map numeric species_id to string symbols using type_map if available
        sid = ap.get('species_id')
        tmap = self.additional_fields.get('type_map') if hasattr(self, 'additional_fields') else None
        if sid is not None and tmap is not None:
            elems = np.asarray(tmap, dtype=object)[np.asarray(sid, dtype=np.int32)]
            # Cache for subsequent accesses and ensure metadata has species
            self.atomic_properties['species'] = elems
            if not any(p.get('name') == 'species' for p in self.properties):
                self.properties.insert(0, {'name': 'species', 'type': 'S', 'count': 1})
            return elems
        raise KeyError("'species' not found in atomic_properties and no usable 'species_id'/'type_map'")

    @property
    def positions(self):
        """Cartesian coordinates of all atoms.

        Returns
        -------
        ndarray, shape (N, 3), dtype float
            Positions in Å.
        """
        return self.atomic_properties['pos']

    @positions.setter
    def positions(self, arr: npt.NDArray[np.float64]):
        """Assign Cartesian coordinates in the configured storage dtype."""
        self.atomic_properties["pos"] = np.asarray(arr, dtype=get_storage_float_dtype()).reshape(-1, 3)

    @property
    def num_atoms(self):
        """Number of atoms in the structure.

        Returns
        -------
        int
        """
        # Avoid touching elements to skip expensive string creation on fast path
        pos = self.atomic_properties.get('pos')
        if pos is not None:
            try:
                return int(np.asarray(pos).shape[0])
            except Exception:
                pass
        # Fallback: use species array length
        return len(self.elements)

    def copy(self):
        """Return a deep copy of the structure and all its arrays.

        Returns
        -------
        Structure
            Independent duplicate of the current instance.
        """
        return deepcopy(self)

    def set_lattice(self, new_lattice: npt.NDArray[np.float64],in_place=False):
        """Scale positions to a new lattice and update pos.

        Parameters
        ----------
        new_lattice : numpy.ndarray
            New lattice matrix in Angstroms with shape (3, 3).
        in_place : bool, default=False
            If True, modify this object; otherwise return a copy.

        Returns
        -------
        Structure
            Updated structure (self if in_place=True).
        """
        target = self if in_place else self.copy()
        old_lattice = target.lattice
        old_positions = target.positions

        target_dtype = get_storage_float_dtype()
        new_lattice_arr = np.asarray(new_lattice, dtype=target_dtype).reshape((3, 3))
        M = np.linalg.solve(old_lattice, new_lattice_arr)
        new_positions = old_positions @ M

        target.lattice = new_lattice_arr
        target.atomic_properties['pos'] = np.asarray(new_positions, dtype=target_dtype).reshape(-1, 3)

        return target

    def supercell(self, scale_factor, order="atom-major", tol=1e-5)->Structure:
        
        scale_factor = np.asarray(scale_factor, dtype=np.int64)
        if scale_factor.size == 1:
            scale_factor = np.full(3, scale_factor)
        if scale_factor.size != 3:
            raise ValueError("scale_factor must be an array-like of length 3")
        if scale_factor.min() < 1:
            raise ValueError("scale_factor must be >= 1")

        new_lattice = self.lattice * scale_factor[:, None]

        inv_orig_lattice = np.linalg.inv(self.lattice)
        frac_pos = self.positions @ inv_orig_lattice
        frac_pos = frac_pos % 1.0

        n_a, n_b, n_c = scale_factor
        offsets_a = np.arange(n_a)[:, None] * np.array([1, 0, 0])
        offsets_b = np.arange(n_b)[:, None] * np.array([0, 1, 0])
        offsets_c = np.arange(n_c)[:, None] * np.array([0, 0, 1])

        full_offsets = (offsets_a[:, None, None] +
                        offsets_b[None, :, None] +
                        offsets_c[None, None, :]).reshape(-1, 3)

        expanded_frac = frac_pos[:, None, :] + full_offsets[None, :, :]
        expanded_frac = expanded_frac.reshape(-1, 3) / scale_factor

        new_positions = expanded_frac @ new_lattice

        if order == "cell-major":
            new_elements = np.tile(self.elements, int(np.prod(scale_factor)))
        elif order == "atom-major":
            new_elements = np.repeat(self.elements, np.prod(scale_factor))
        else:
            raise ValueError( )

        atomic_properties = {}
        atomic_properties['pos'] = np.asarray(new_positions, dtype=get_storage_float_dtype())
        atomic_properties['species'] = new_elements

        properties=[{'name': 'species', 'type': 'S', 'count': 1}, {'name': 'pos', 'type': 'R', 'count': 3}]
        additional_fields={}
        additional_fields['pbc'] = self.additional_fields.get('pbc', "T T T")
        additional_fields["Config_type"] =self.additional_fields.get('Config_type', "")+f" super cell({scale_factor})"

        return Structure(new_lattice, atomic_properties, properties, additional_fields)
    def adjust_reasonable(self, coefficient=0.7)->bool:
        """
        Check whether the structure is physically reasonable based on covalent radii.

        For each pair of nearest-neighbour atoms, the actual bond length is compared
        with ``coefficient * (R_cov1 + R_cov2)``. If any bond is shorter than this
        threshold, the structure is considered non-physical.

        Parameters
        ----------
        coefficient : float, optional
            Scaling factor for the sum of covalent radii. Default is 0.7.

        Returns
        -------
        bool
            ``True``  if the structure passes the check,
            ``False`` if any bond is unphysically short.
        """
        distance_info = self.get_mini_distance_info()
        for elems, bond_length in distance_info.items():
            elem0_info = table_info[str(atomic_numbers[elems[0]])]
            elem1_info = table_info[str(atomic_numbers[elems[1]])]

            if (elem0_info["radii"] + elem1_info["radii"]) * coefficient > bond_length * 100:
                return False
        return True


    def __getstate__(self):

        state = self.__dict__.copy()

        return state

    def __setstate__(self, state):
        self.__dict__.update(state)

    def __getattr__(self, item):

        if item in self.additional_fields.keys():
            return self.additional_fields[item]
        elif item in self.atomic_properties.keys():
            return self.atomic_properties[item]
        else:
            raise AttributeError


    @classmethod
    def parse_xyz(
        cls,
        lines: list[str] | str,
        *,
        float_dtype: npt.DTypeLike | None = None,
    ) -> Structure:
        """
            Parse an extended XYZ block into a Structure instance.

            Parameters
            ----------
            lines : list[str] or str
                Raw XYZ content.  If a single string is provided it is split on
                newlines internally.
            float_dtype : numpy.typing.DTypeLike, optional
                Storage float dtype override for batch parsing.

            Returns
            -------
            Structure
                New object with lattice, atomic properties and global metadata
                extracted from the comment line.

            Examples
            --------
            >>> xyz = '''2
            ... Lattice="4.0 0.0 0.0 0.0 4.0 0.0 0.0 0.0 4.0" Properties=species:S:1:pos:R:3
            ... H 0.0 0.0 0.0
            ... H 1.0 0.0 0.0'''
            >>> struct = Structure.parse_xyz(xyz)
            >>> struct.num_atoms
            2
            """
        storage_dtype = np.dtype(float_dtype) if float_dtype is not None else get_storage_float_dtype()
        if isinstance(lines, str):
            lines = lines.strip().splitlines()
        if len(lines) < 2:
            raise ValueError("Incomplete EXTXYZ frame: atom count and header are required.")
        try:
            declared_atoms = int(str(lines[0]).strip())
        except ValueError as exc:
            raise ValueError("Invalid EXTXYZ atom count.") from exc
        if declared_atoms < 0:
            raise ValueError("EXTXYZ atom count must be non-negative.")
        atom_lines = list(lines[2:])
        if len(atom_lines) != declared_atoms:
            raise ValueError(
                f"Incomplete EXTXYZ frame: declared {declared_atoms} atoms but found {len(atom_lines)} rows."
            )

        # Parse the second line (global properties)
        global_properties = lines[1].strip()
        lattice, properties, additional_fields = cls._parse_global_properties(
            global_properties,
            float_dtype=storage_dtype,
        )
        if lattice is None or len(lattice) != 9 or not np.all(np.isfinite(lattice)):
            raise ValueError("EXTXYZ Lattice must contain exactly nine finite values.")
        cls._validate_extxyz_properties(properties)
        expected_columns = sum(int(prop["count"]) for prop in properties)
        rows = [line.split() for line in atom_lines]
        for row_index, row in enumerate(rows, start=1):
            if len(row) != expected_columns:
                raise ValueError(
                    f"Malformed EXTXYZ atom row {row_index}: expected {expected_columns} columns, found {len(row)}."
                )
        array = np.asarray(rows, dtype=object).reshape((declared_atoms, expected_columns))

        atomic_properties = {}
        index = 0

        for prop in properties:

            _info = array[:, index:index + prop["count"]]
            #
            # _info =[row[index:index + prop["count"]] for row in array]

            if prop["type"] == "S":
                pass
                _info=_info.astype( np.str_)

            elif prop["type"] == "R":
                try:
                    _info = _info.astype(storage_dtype)
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"EXTXYZ property {prop['name']!r} contains a non-numeric value."
                    ) from exc
                if not np.all(np.isfinite(_info)):
                    raise ValueError(
                        f"EXTXYZ property {prop['name']!r} contains NaN or infinity."
                    )

            elif prop["type"] == "L":
                _info = _parse_extxyz_boolean_array(_info)
            elif  prop["type"] == "I":
                try:
                    _info = _info.astype(np.int32)
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"EXTXYZ property {prop['name']!r} contains a non-integer value."
                    ) from exc
            if prop["count"] == 1:
                _info = _info.flatten()
            else:
                _info = _info.reshape((-1, prop["count"]))

            atomic_properties[prop["name"]] = _info
            index += prop["count"]
        del array
        cls._validate_extxyz_payload(
            lattice,
            atomic_properties,
            properties,
            additional_fields,
        )

        # return
        return cls(
            lattice,
            atomic_properties,
            properties,
            additional_fields,
            float_dtype=storage_dtype,
        )

    @classmethod
    def _parse_global_properties(
        cls,
        line: str,
        *,
        float_dtype: npt.DTypeLike | None = None,
    ) -> tuple[list[float], list[dict[str, Any]], dict[str, Any]]:
        storage_dtype = np.dtype(float_dtype) if float_dtype is not None else get_storage_float_dtype()
        properties = []
        lattice = None
        additional_fields = {}

        for key, value in _parse_extxyz_key_value_pairs(line):

            if key.capitalize()  == "Lattice":
                lattice = list(map(float, value.split()))
            elif key.capitalize()  == "Properties":
                # Parse Properties details
                properties = cls._parse_properties(value)
            else:
                try:
                    value = float(value)
                except Exception:
                    pass
                if key == "config_type" or key == "Config_type":
                    key = "Config_type"
                    value=str(value)
                if key.lower() in ("energy", "energy_original", "pbc","virial","stress"):
                    key=key.lower()
                if key in {"energy", "energy_original"} and isinstance(value, (float, int, np.number)):
                    value = float(np.float64(value))
                if key =="virial" or key =="stress":
                    value = np.array(str(value).split(), dtype=storage_dtype)
                additional_fields[key] = value
                # print(additional_fields)
        return lattice, properties, additional_fields

    @staticmethod
    def _parse_properties(properties_str)->list[dict[str,Any]]:
        """
        Parse `Properties` attribute string to extract atom-specific fields.
        """
        tokens = properties_str.split(":")
        parsed_properties = []
        i = 0
        if not tokens or len(tokens) % 3:
            raise ValueError("Malformed EXTXYZ Properties descriptor.")
        while i < len(tokens):
            name = tokens[i]
            dtype = tokens[i + 1]
            try:
                count = int(tokens[i + 2])
            except ValueError as exc:
                raise ValueError(
                    f"Invalid EXTXYZ column count for property {name!r}."
                ) from exc
            parsed_properties.append({"name": name, "type": dtype, "count": count})
            i += 3
        return parsed_properties

    @staticmethod
    def _validate_extxyz_properties(properties: list[dict[str, Any]]) -> None:
        """Validate the declared per-atom EXTXYZ schema."""
        if not properties:
            raise ValueError("EXTXYZ Properties is required.")
        names: set[str] = set()
        for prop in properties:
            name = str(prop.get("name", "")).strip()
            dtype = str(prop.get("type", "")).strip().upper()
            count = int(prop.get("count", 0))
            if not name or name in names:
                raise ValueError("EXTXYZ property names must be non-empty and unique.")
            if dtype not in {"S", "R", "I", "L"}:
                raise ValueError(f"Unsupported EXTXYZ property type {dtype!r}.")
            if count <= 0:
                raise ValueError(f"EXTXYZ property {name!r} must have a positive column count.")
            names.add(name)
        if "species" not in names or "pos" not in names:
            raise ValueError("EXTXYZ Properties must include species and pos.")
        by_name = {str(prop["name"]): prop for prop in properties}
        if str(by_name["species"]["type"]).upper() != "S" or int(by_name["species"]["count"]) != 1:
            raise ValueError("EXTXYZ species must use species:S:1.")
        if str(by_name["pos"]["type"]).upper() != "R" or int(by_name["pos"]["count"]) != 3:
            raise ValueError("EXTXYZ pos must use pos:R:3.")

    @classmethod
    def _validate_extxyz_payload(
        cls,
        lattice: Any,
        atomic_properties: dict[str, Any],
        properties: list[dict[str, Any]],
        additional_fields: dict[str, Any],
    ) -> None:
        """Validate scientific shape and metadata contracts shared by both readers."""
        cls._validate_extxyz_properties(properties)
        cell = np.asarray(lattice, dtype=np.float64)
        if cell.size != 9 or not np.all(np.isfinite(cell)):
            raise ValueError("EXTXYZ Lattice must contain exactly nine finite values.")
        cell = cell.reshape(3, 3)

        pos = np.asarray(atomic_properties.get("pos"))
        if pos.ndim != 2 or pos.shape[1] != 3 or not np.all(np.isfinite(pos)):
            raise ValueError("EXTXYZ pos must be a finite N x 3 array.")
        atom_count = int(pos.shape[0])
        for prop in properties:
            name = str(prop["name"])
            count = int(prop["count"])
            values = atomic_properties.get(name)
            if values is None:
                if (
                    name == "species"
                    and "species_id" in atomic_properties
                    and "type_map" in additional_fields
                ):
                    continue
                raise ValueError(f"EXTXYZ property {name!r} is missing from atom rows.")
            array = np.asarray(values)
            expected_shape = (atom_count,) if count == 1 else (atom_count, count)
            if array.shape != expected_shape:
                raise ValueError(
                    f"EXTXYZ property {name!r} has shape {array.shape}, expected {expected_shape}."
                )
            if str(prop["type"]).upper() == "R" and not np.all(np.isfinite(array)):
                raise ValueError(f"EXTXYZ property {name!r} contains NaN or infinity.")

        if "species" in atomic_properties:
            species = np.asarray(atomic_properties["species"], dtype=str).reshape(-1)
        else:
            type_map = list(additional_fields.get("type_map", []))
            species_id = np.asarray(atomic_properties.get("species_id", []), dtype=np.int64).reshape(-1)
            if len(type_map) == 0 or species_id.size != atom_count:
                raise ValueError("EXTXYZ species data is missing.")
            if np.any(species_id < 0) or np.any(species_id >= len(type_map)):
                raise ValueError("EXTXYZ species_id contains an out-of-range value.")
            species = np.asarray(type_map, dtype=str)[species_id]
        invalid_species = sorted({symbol for symbol in species.tolist() if symbol not in atomic_numbers})
        if invalid_species:
            raise ValueError(
                "EXTXYZ contains unsupported element symbols: "
                + ", ".join(invalid_species)
            )

        cls._validate_reference_labels(additional_fields)

        pbc_value = additional_fields.get("pbc", "T T T")
        pbc, canonical_pbc = _normalise_extxyz_pbc(pbc_value)
        additional_fields["pbc"] = canonical_pbc
        periodic_vectors = cell[pbc]
        if periodic_vectors.size:
            if np.any(np.linalg.norm(periodic_vectors, axis=1) <= 1.0e-12):
                raise ValueError("EXTXYZ periodic cell contains a zero-length periodic vector.")
            if np.linalg.matrix_rank(periodic_vectors, tol=1.0e-12) != int(np.sum(pbc)):
                raise ValueError("EXTXYZ periodic cell vectors are linearly dependent.")

    @staticmethod
    def _validate_reference_labels(additional_fields: dict[str, Any]) -> None:
        """Check frame labels both on EXTXYZ import and before applying edits."""
        for key in ("energy", "energy_original"):
            if key not in additional_fields:
                continue
            value = additional_fields[key]
            if not isinstance(value, (float, int, np.number)) or isinstance(value, (bool, np.bool_)):
                raise ValueError(f"EXTXYZ {key} must be a finite scalar.")
            if not np.isfinite(float(value)):
                raise ValueError(f"EXTXYZ {key} must be a finite scalar.")
        for key in ("virial", "stress"):
            if key not in additional_fields:
                continue
            value = np.asarray(additional_fields[key], dtype=np.float64).reshape(-1)
            if value.size not in {6, 9} or not np.all(np.isfinite(value)):
                raise ValueError(f"EXTXYZ {key} must contain six or nine finite values.")

    @staticmethod
    def _validate_native_extxyz_species(
        atomic_properties: dict[str, Any],
        additional_fields: dict[str, Any],
    ) -> None:
        """Validate element symbols not known to the format-only native parser."""
        if "species" in atomic_properties:
            symbols = atomic_properties["species"]
        else:
            symbols = additional_fields.get("type_map", [])
        invalid_species = sorted(
            {
                str(symbol)
                for symbol in symbols
                if str(symbol) not in atomic_numbers
            }
        )
        if invalid_species:
            raise ValueError(
                "EXTXYZ contains unsupported element symbols: "
                + ", ".join(invalid_species)
            )

    @classmethod
    @timeit
    def read_multiple(cls,filename:str ):
        """
            Read a multi-structure XYZ file and return a list of Structure objects.

            Parameters
            ----------
            filename : str or os.PathLike
                Path to a multi-frame .xyz file.

            Returns
            -------
            list[Structure]
                List of `Structure` instances, one per frame.

            Examples
            --------
            >>> from NepTrainKit.core.structure import Structure
            >>> structure_list = Structure.read_multiple("train.xyz")
            >>> len(structure_list)
            42
        """
        # data_to_process = []
        structures = []
        storage_dtype = get_storage_float_dtype()

        with open(filename, "r",encoding="utf8") as file:
            while True:
                num_atoms_line = file.readline()
                if not num_atoms_line:
                    break
                num_atoms_line = num_atoms_line.strip()
                if not num_atoms_line:
                    continue
                num_atoms = int(num_atoms_line)
                structure_lines = [num_atoms_line, file.readline().rstrip()]  # global properties
                for _ in range(num_atoms):
                    line = file.readline()
                    if not line:
                        break
                    structure_lines.append(line.rstrip())

                structure = cls.parse_xyz(structure_lines, float_dtype=storage_dtype)
                structures.append(structure)
                del structure_lines

        return structures

    @classmethod
    @timeit
    def read_multiple_fast(cls, filename: str, max_workers: int | None = None,**kwargs):
        """
        High-performance multi-frame EXTXYZ reader backed by a C++ parser.

        This uses a pybind11 extension (NepTrainKit._native._io) and Python mmap
        to index and parse frames in native code, then constructs Structure objects.
        Falls back to read_multiple on error or if the extension is unavailable.
        """
        try:
            from NepTrainKit._native import _io as _fx
        except Exception:
            print(traceback.format_exc())
            logger.warning("native EXTXYZ parser is not available; falling back to Python reader")
            return Structure.read_multiple(filename)

        import mmap as _mmap
        import os as _os
        cancel_event = kwargs.get("cancel_event")
        if cancel_event is not None and getattr(cancel_event, "is_set", None) and cancel_event.is_set():
            return []
        # Allow disabling fast path at runtime for stability/debugging
        if _os.environ.get("NEPKIT_DISABLE_FASTXYZ", "0") in ("1", "true", "True"):
            logger.warning("NEPKIT_DISABLE_FASTXYZ=1 set; using Python reader")
            return Structure.read_multiple(filename)
        results = []
        workers = -1 if max_workers is None else int(max_workers)
        storage_dtype = get_storage_float_dtype()
        float64 = storage_dtype == np.float64
        # Prefer numeric species IDs to avoid constructing many Python strings up front.
        # Respect an existing env setting without mutating process-global os.environ.
        if "NEPKIT_FASTXYZ_SPECIES_MODE" in _os.environ:
            species_mode = _os.environ["NEPKIT_FASTXYZ_SPECIES_MODE"] or "str"
        else:
            species_mode = "id"
        with open(filename, "rb") as f:
            with _mmap.mmap(f.fileno(), 0, access=_mmap.ACCESS_READ) as mm:
                try:
                    frames = _fx.parse_all(
                        mm,
                        workers,
                        float64=float64,
                        species_mode=species_mode,
                    )
                except Exception as e:
                    if "Malformed EXTXYZ" in str(e):
                        raise ValueError(str(e)) from e
                    logger.warning(f"fast parse failed: {e}; falling back to Python reader")
                    return Structure.read_multiple(filename)

        default_config_type = Config.get("widget", "default_config_type", "neptrainkit")
        prop_dict_cache: dict[tuple[str, str, int], dict[str, Any]] = {}
        prop_schema_cache: dict[tuple[tuple[str, str, int], ...], tuple[dict[str, Any], ...]] = {}
        validated_type_maps: set[tuple[str, ...]] = set()
        for fr in frames:
            if cancel_event is not None and getattr(cancel_event, "is_set", None) and cancel_event.is_set():
                return []
            ap = fr.get("atomic_properties", {})
            additional_fields = fr.get("additional_fields", {})
            if "Config_type" not in additional_fields.keys():
                additional_fields["Config_type"] = default_config_type
            if "species" not in ap:
                tmap_key = tuple(str(symbol) for symbol in additional_fields.get("type_map", ()))
                if tmap_key not in validated_type_maps:
                    cls._validate_native_extxyz_species(ap, additional_fields)
                    validated_type_maps.add(tmap_key)
            else:
                cls._validate_native_extxyz_species(ap, additional_fields)

            raw_props = fr.get("properties", [])
            schema_key = tuple((p["name"], p["type"], int(p["count"])) for p in raw_props)
            interned_schema = prop_schema_cache.get(schema_key)
            if interned_schema is None:
                interned_items = []
                for item_key in schema_key:
                    prop_dict = prop_dict_cache.get(item_key)
                    if prop_dict is None:
                        prop_dict = {"name": item_key[0], "type": item_key[1], "count": item_key[2]}
                        prop_dict_cache[item_key] = prop_dict
                    interned_items.append(prop_dict)
                interned_schema = tuple(interned_items)
                prop_schema_cache[schema_key] = interned_schema

            results.append(cls(
                lattice=fr.get("lattice"),
                atomic_properties=ap,
                properties=list(interned_schema),
                additional_fields=additional_fields,
                float_dtype=storage_dtype,
            ))
        return results




    def write(self, file:IO, *, atomic_float_digits: int | None = None):
        """Write the structure as an EXTXYZ frame to a file-like object.

        Parameters
        ----------
        file : IO
            Open text stream supporting write().
        atomic_float_digits : int, optional
            Significant digits for per-atom floating-point fields.
            Double-precision spin and magnetic force fields use 17 digits.
        """

        if atomic_float_digits is None:
            atomic_float_digits = get_export_significant_digits()
        default_digits = max(6, min(17, int(atomic_float_digits)))
        default_float_fmt = f"{{:.{default_digits}g}}"
        precise_magnetic_fields = {
            key for key in ("spin", "mforce", "force_mag")
            if key in self.atomic_properties and self.atomic_properties[key].dtype == np.float64
        }

        num_atoms = self.num_atoms
        filter_set = set(self.filter_list)
        active_props = [p for p in self.properties if p["name"] not in filter_set]

        # Write number of atoms and global properties
        global_line = []
        if self.lattice.size!=0:
            lattice_text = _format_float64_values(self.cell.flatten())
            global_line.append(f'Lattice="{lattice_text}"')

        props = ":".join(f"{p['name']}:{p['type']}:{p['count']}" for p in active_props)
        global_line.append(f"Properties={props}")
        seen_keys: set[str] = set()
        raw_exact_keys = {
            k for k in self.additional_fields
            if isinstance(k, str) and _sanitize_extxyz_key(k) == k
        }
        for key, value in self.additional_fields.items():
            clean_key = _sanitize_extxyz_key(key)
            if clean_key is None or clean_key in seen_keys:
                continue
            if key != clean_key and clean_key in raw_exact_keys:
                continue
            pair = _format_extxyz_global_pair(clean_key, value)
            if pair is not None:
                global_line.append(pair)
                seen_keys.add(clean_key)
        file.write(f"{num_atoms}\n{' '.join(global_line)}\n")

        if num_atoms == 0:
            return
        if not active_props:
            file.write("\n" * num_atoms)
            return

        flat_cols: list[list[Any]] = []
        col_fmts: list[str] = []
        ap = self.atomic_properties
        for prop in active_props:
            pname = prop["name"]
            ptype = prop["type"]
            count = int(prop["count"])
            # Special-case: species may be represented as species_id for fast path
            if pname == "species" and "species" not in ap and "species_id" in ap:
                sid_list = np.asarray(ap["species_id"]).reshape(-1).tolist()
                type_map = self.additional_fields.get("type_map", [])
                tmap_str = [f"{x}" for x in type_map]
                tmap_len = len(tmap_str)
                flat_cols.append([tmap_str[s] if 0 <= s < tmap_len else "X" for s in sid_list])
                col_fmts.append("{}")
                continue

            if ptype == "R":
                arr_f64 = np.asarray(ap[pname], dtype=np.float64).reshape(num_atoms, count)
                col_fmt = "{:.17g}" if pname in precise_magnetic_fields else default_float_fmt
                if count == 1:
                    flat_cols.append(arr_f64[:, 0].tolist())
                    col_fmts.append(col_fmt)
                else:
                    flat_cols.extend(arr_f64.T.tolist())
                    col_fmts.extend([col_fmt] * count)
            else:
                arr = np.asarray(ap[pname])
                if count == 1:
                    if arr.ndim == 1:
                        vals = [f"{x}" for x in arr] if arr.dtype.kind == "f" else arr.tolist()
                    else:
                        vals = [f"{arr[r]}" for r in range(num_atoms)]
                    flat_cols.append(vals)
                    col_fmts.append("{}")
                else:
                    arr_2d = arr.reshape(num_atoms, count)
                    if arr_2d.dtype.kind == "f":
                        for col_idx in range(count):
                            flat_cols.append([f"{x}" for x in arr_2d[:, col_idx]])
                    else:
                        flat_cols.extend(arr_2d.T.tolist())
                    col_fmts.extend(["{}"] * count)

        row_fmt = " ".join(col_fmts)
        body = "\n".join(map(str.strip, map(row_fmt.format, *flat_cols))) + "\n"
        file.write(body)

    def get_all_distances(self):
        """Compute all-pairs distances using periodic minimum image.

        Returns
        -------
        numpy.ndarray
            Matrix of shape (N, N) with distances.
        """
        return  calculate_pairwise_distances(self.cell, self.positions, False)

    def get_mini_distance_info(self):
        
        """Minimum interatomic distance for each element pair.

        Returns
        -------
        dict[tuple[str, str], float]
            Map from element pair (A, B) with A <= B to the minimal distance
            across the structure.
        """
        cell = structure_cell_array(self, dtype=np.float64).reshape(3, 3)
        inv_cell = np.linalg.inv(cell)
        coords = np.asarray(self.positions, dtype=np.float64).reshape(-1, 3)
        frac = coords @ inv_cell

        symbols = np.asarray([str(s) for s in self.elements])
        uniq_elems, codes = np.unique(symbols, return_inverse=True)
        E = uniq_elems.shape[0]
        indices_by_code: list[np.ndarray] = [np.where(codes == c)[0] for c in range(E)]

        min_mat = np.full((E, E), np.inf, dtype=np.float64)

        metric = cell @ cell.T  # 3x3

        N = frac.shape[0]
        if N == 0:
            return {}
        target_bytes = 80 * 1024 * 1024
        per_pair_bytes = 8.0 * (3.0 + 1.0)  # df(3) + d(1)
        block_size = int(max(128, min(1024, target_bytes / (per_pair_bytes * N))))

        # Prepare neighbor shifts for triclinic MIC (including zero shift first)
        neighbor_shifts = np.array(
            [[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)],
            dtype=np.float64
        )
        zero_idx = 13 if (neighbor_shifts[13] == 0).all() else int(np.where((neighbor_shifts == 0).all(axis=1))[0][0])
        order = [zero_idx] + [i for i in range(27) if i != zero_idx]
        neighbor_shifts = neighbor_shifts[order]

        for i0 in range(0, N, block_size):
            i1 = min(N, i0 + block_size)
            df = frac[i0:i1, None, :] - frac[None, :, :]  # (bs, N, 3)
            df -= np.round(df)

            # Start with zero shift as initial minimum
            tmp = df @ metric
            d2 = np.einsum('ijk,ijk->ij', df, tmp, dtype=np.float64)

            for s in neighbor_shifts[1:]:  # check remaining 26 image shifts
                dfk = df + s
                tmpk = dfk @ metric
                d2k = np.einsum('ijk,ijk->ij', dfk, tmpk, dtype=np.float64)
                d2 = np.minimum(d2, d2k)
            for row, ii in enumerate(range(i0, i1)):
                d2[row, ii] = np.inf
            for row, ii in enumerate(range(i0, i1)):
                ci = int(codes[ii])
                drow = d2[row]
                for cj in range(E):
                    idxs = indices_by_code[cj]
                    if idxs.size == 0:
                        continue
                    m = float(np.min(drow[idxs]))
                    if not np.isfinite(m):
                        continue
                    a, b = (ci, cj) if ci <= cj else (cj, ci)
                    if m < min_mat[a, b]:
                        min_mat[a, b] = m

        out: dict[tuple[str, str], float] = {}
        for a in range(E):
            for b in range(a, E):
                val = float(min_mat[a, b])
                if np.isfinite(val):
                    out[(str(uniq_elems[a]), str(uniq_elems[b]))] = float(np.sqrt(np.float64(val)))
        return out

    def get_bond_pairs(self):
        """Likely bonded pairs using a covalent-radii heuristic.

        Uses periodic minimum-image distances when the structure has a valid
        periodic cell, falling back to non-periodic Euclidean distances for
        isolated or zero-cell structures.

        Returns
        -------
        list[tuple[int, int]]
            Upper-triangular pairs where distance < 1.15 * (r_i + r_j).
        """
        num_atoms = len(self)
        if num_atoms < 2:
            return []

        coefficient = 1.15
        covalent_radii = np.asarray(
            [table_info[str(n)]["radii"] / 100.0 for n in self.numbers],
            dtype=np.float64,
        )
        cell = structure_cell_array(self, dtype=np.float64).reshape(3, 3)
        try:
            pbc = structure_pbc_flags(self)
        except ValueError:
            pbc = np.zeros(3, dtype=np.uint8)
        pbc_bool = pbc.astype(bool)
        periodic_axes = [axis for axis in range(3) if pbc_bool[axis]]
        effective_cell = cell
        has_valid_periodic_cell = False
        if periodic_axes and np.all(np.isfinite(cell)):
            if abs(float(np.linalg.det(cell))) > 1.0e-12:
                has_valid_periodic_cell = True
            elif len(periodic_axes) == 2:
                a_vec, b_vec = cell[periodic_axes[0]], cell[periodic_axes[1]]
                cross = np.cross(a_vec, b_vec)
                cross_norm = float(np.linalg.norm(cross))
                if cross_norm > 1.0e-12:
                    effective_cell = cell.copy()
                    nonperiodic_axis = 3 - periodic_axes[0] - periodic_axes[1]
                    effective_cell[nonperiodic_axis] = cross / cross_norm
                    has_valid_periodic_cell = True
            elif len(periodic_axes) == 1:
                a_vec = cell[periodic_axes[0]]
                a_norm = float(np.linalg.norm(a_vec))
                if a_norm > 1.0e-12:
                    a_hat = a_vec / a_norm
                    trial = (
                        np.array([1.0, 0.0, 0.0], dtype=np.float64)
                        if abs(a_hat[0]) < 0.9
                        else np.array([0.0, 1.0, 0.0], dtype=np.float64)
                    )
                    e1 = np.cross(a_hat, trial)
                    e1 /= np.linalg.norm(e1)
                    e2 = np.cross(a_hat, e1)
                    effective_cell = cell.copy()
                    nonperiodic_axes = [axis for axis in range(3) if not pbc_bool[axis]]
                    effective_cell[nonperiodic_axes[0]] = e1
                    effective_cell[nonperiodic_axes[1]] = e2
                    has_valid_periodic_cell = True

        if _native_audit is not None and hasattr(
            _native_audit, "scaled_radii_collision_pairs"
        ):
            try:
                effective_pbc = pbc if has_valid_periodic_cell else np.zeros(3, dtype=np.uint8)
                pairs = np.asarray(
                    _native_audit.scaled_radii_collision_pairs(
                        np.ascontiguousarray(self.positions, dtype=np.float32),
                        np.ascontiguousarray(effective_cell, dtype=np.float32),
                        effective_pbc,
                        np.ascontiguousarray(covalent_radii, dtype=np.float32),
                        coefficient,
                    ),
                    dtype=np.int32,
                )
                return [tuple(map(int, pair)) for pair in pairs]
            except (RuntimeError, ValueError):
                logger.debug("Native bond pair scan failed; using Python fallback.")

        i, j = np.triu_indices(num_atoms, k=1)
        pos = np.asarray(self.positions, dtype=np.float64).reshape(-1, 3)
        if has_valid_periodic_cell:
            if np.all(pbc_bool):
                distances = self.get_all_distances()
                upper_distances = distances[i, j]
            else:
                inv_cell = np.linalg.inv(effective_cell)
                frac = pos @ inv_cell
                df = frac[i] - frac[j]
                df[:, pbc_bool] -= np.round(df[:, pbc_bool])
                shift_ranges = [(-1, 0, 1) if flag else (0,) for flag in pbc_bool]
                shifts = np.array(
                    [
                        [sx, sy, sz]
                        for sx in shift_ranges[0]
                        for sy in shift_ranges[1]
                        for sz in shift_ranges[2]
                    ],
                    dtype=np.float64,
                )
                metric = effective_cell @ effective_cell.T
                min_d2 = np.einsum("ij,ij->i", df, df @ metric)
                for shift in shifts:
                    if not np.any(shift):
                        continue
                    df_shift = df + shift
                    d2 = np.einsum("ij,ij->i", df_shift, df_shift @ metric)
                    min_d2 = np.minimum(min_d2, d2)
                upper_distances = np.sqrt(np.maximum(min_d2, 0.0))
        else:
            diff = pos[i] - pos[j]
            upper_distances = np.linalg.norm(diff, axis=1)

        radius_sum = covalent_radii[i] + covalent_radii[j]
        bond_mask = upper_distances < radius_sum * coefficient
        return [(int(i[k]), int(j[k])) for k in np.where(bond_mask)[0]]

    def get_bad_bond_pairs(self, coefficient=0.8, max_atoms: int | None = None):
        
        """Pairs that violate a short-bond threshold.

        Parameters
        ----------
        coefficient : float, default=0.8
            Threshold relative to the sum of covalent radii.
        max_atoms : int or None, default=None
            Skip the Python fallback when the structure exceeds this size.
            Native scans are not size-limited. ``None`` keeps the complete
            fallback behavior.

        Returns
        -------
        list[tuple[int, int]]
            Upper-triangular pairs shorter than the threshold.
        """
        if _native_audit is not None and hasattr(
            _native_audit, "scaled_radii_collision_pairs"
        ):
            try:
                numbers = np.asarray(self.numbers, dtype=np.int64)
                radii = np.ascontiguousarray(
                    ase_covalent_radii[numbers], dtype=np.float32
                )
                pairs = np.asarray(
                    _native_audit.scaled_radii_collision_pairs(
                        np.ascontiguousarray(self.positions, dtype=np.float32),
                        structure_cell_array(self, dtype=np.float32),
                        structure_pbc_flags(self),
                        radii,
                        float(coefficient),
                    ),
                    dtype=np.int32,
                )
                return [tuple(map(int, pair)) for pair in pairs]
            except (RuntimeError, ValueError):
                logger.debug("Native short-bond pair scan failed; using Python fallback.")

        if max_atoms is not None and len(self) > max_atoms:
            return []

        i, j = np.triu_indices(len(self), k=1)
        distances = self.get_all_distances()
        upper_distances = distances[i, j]
        covalent_radii = np.array([table_info[str(n)]["radii"] / 100 for n in self.numbers])
        radius_sum = covalent_radii[i] + covalent_radii[j]
        bond_mask = (upper_distances < radius_sum * coefficient)
        bad_bond_pairs = [(i[k], j[k]) for k in np.where(bond_mask)[0]]
        return bad_bond_pairs



def calculate_pairwise_distances(lattice_params: npt.NDArray[np.float64],
                                 atom_coords: npt.NDArray[np.float64],
                                 fractional: bool = True,
                                 block_size: int = 2048
                                 ) -> npt.NDArray[np.float64]:
    """All-pairs distances under periodic minimum-image convention.

    This implementation is robust for triclinic (skewed) cells. It first
    reduces fractional deltas into [-0.5, 0.5) and then checks the 26
    neighboring image shifts to ensure the true shortest image vector is
    selected under the lattice metric.

    Parameters
    ----------
    lattice_params : numpy.ndarray
        Lattice matrix with shape (3, 3). Row-wise lattice vectors [a, b, c].
    atom_coords : numpy.ndarray
        Coordinates with shape (N, 3).
    fractional : bool, default=True
        If True, ``atom_coords`` are fractional; otherwise Cartesian.
    block_size : int, default=2048
        Row-block size to balance memory and speed for large N.

    Returns
    -------
    numpy.ndarray
        Distance matrix of shape (N, N).
    """

    cell = np.asarray(lattice_params, dtype=np.float64).reshape(3, 3)
    coords = np.asarray(atom_coords, dtype=np.float64).reshape(-1, 3)
    if fractional:
        frac = coords.astype(np.float64, copy=False)
    else:
        inv_cell = np.linalg.inv(cell)
        frac = coords @ inv_cell

    # Lattice metric for fractional vectors: r^2 = f G f^T, with G = cell @ cell.T
    metric = cell @ cell.T

    # Precompute 26 neighbor offsets in fractional space (excluding [0,0,0]).
    neighbor_shifts = np.array(
        [[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)],
        dtype=np.float64
    )
    # Ensure [0,0,0] is first for a good initial bound, remaining are checked subsequently
    # Known index when iterating (-1..1) lexicographically is 13; fall back to search if not.
    zero_idx = 13 if (neighbor_shifts[13] == 0).all() else int(np.where((neighbor_shifts == 0).all(axis=1))[0][0])
    order = [zero_idx] + [i for i in range(27) if i != zero_idx]
    neighbor_shifts = neighbor_shifts[order]

    N = frac.shape[0]
    dmat = np.empty((N, N), dtype=np.float64)

    bs = max(1, int(block_size))
    for i0 in range(0, N, bs):
        i1 = min(N, i0 + bs)
        # Base fractional differences, wrapped into [-0.5, 0.5)
        df = frac[i0:i1, None, :] - frac[None, :, :]
        df -= np.round(df)

        # Compute squared distances using metric and check neighbor shifts to
        # capture Wigner–Seitz minimum for skewed cells.
        # Start with zero-shift (already wrapped) as initial minimum.
        tmp = df @ metric
        min_d2 = np.einsum('ijk,ijk->ij', df, tmp, dtype=np.float64)

        for s in neighbor_shifts[1:]:  # skip the [0,0,0] shift we already used
            dfk = df + s  # broadcast over (bs, N, 3)
            tmpk = dfk @ metric
            d2k = np.einsum('ijk,ijk->ij', dfk, tmpk, dtype=np.float64)
            min_d2 = np.minimum(min_d2, d2k)

        dmat[i0:i1, :] = np.sqrt(min_d2)

    np.fill_diagonal(dmat, 0.0)
    return dmat



def is_organic_cluster(symbols:list[str]) -> bool:
    """Check whether the structure represents an organic molecular cluster."""
    has_carbon = 'C' in symbols
    organic_elements = {'H', 'O', 'N', 'S', 'P'}
    has_organic_elements = any(symbol in organic_elements for symbol in symbols)
    return has_carbon and has_organic_elements



def get_vibration_modes(
    structure,
    min_frequency: float = 0.0,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Extract vibrational modes stored in per-atom arrays on an ASE ``Atoms`` object.

    Parameters
    ----------
    structure : ase.Atoms
        Atomic structure that potentially carries vibrational mode information.
    min_frequency : float, optional
        Absolute frequency threshold (in the same units as the stored data)
        used to filter out near-zero translational modes. Set to 0.0 to keep
        all provided modes. Defaults to ``0.0``.

    Returns
    -------
    tuple(ndarray, ndarray)
        Pair of ``(frequencies, modes)`` where ``modes`` has shape
        ``(n_modes, n_atoms, 3)``. Missing frequencies are returned as ``nan``.
        When no data is attached to the structure the function returns two
        empty arrays.
    """

    def _coerce_modes(raw) -> npt.NDArray[np.float64] | None:
        if raw is None:
            return None
        modes_arr = np.asarray(raw, dtype=np.float64)
        natoms = len(structure)

        if modes_arr.ndim == 3 and modes_arr.shape[1:] == (natoms, 3):
            return modes_arr
        if modes_arr.ndim == 3 and modes_arr.shape[0] == natoms and modes_arr.shape[1] == 3:
            return np.transpose(modes_arr, (2, 0, 1))
        if modes_arr.ndim == 2 and modes_arr.shape[0] == natoms and modes_arr.shape[1] % 3 == 0:
            n_modes = modes_arr.shape[1] // 3
            reshaped = modes_arr.reshape(natoms, n_modes, 3)
            return np.transpose(reshaped, (1, 0, 2))
        if modes_arr.ndim == 2 and modes_arr.shape == (natoms, 3):
            return modes_arr[np.newaxis, :, :]
        if modes_arr.ndim == 2 and modes_arr.shape[1] == natoms * 3:
            return modes_arr.reshape(modes_arr.shape[0], natoms, 3)
        if modes_arr.ndim == 2 and modes_arr.shape[0] == natoms * 3:
            return modes_arr.reshape(-1, natoms, 3)
        if modes_arr.ndim == 1 and modes_arr.size == natoms * 3:
            return modes_arr.reshape(1, natoms, 3)
        return None

    arrays = getattr(structure, "arrays", None)
    if not arrays:
        return (
            np.empty((0,), dtype=np.float64),
            np.empty((0, len(structure), 3), dtype=np.float64),
        )

    modes_source: Any | None = None
    mode_indices: list[int] | None = None

    for key in ("vibration_modes", "normal_modes", "modes"):
        if key in arrays:
            modes_source = arrays[key]
            break

    if modes_source is None:
        vector_pattern = re.compile(
            r"(?:vibration|normal)?[_-]?mode[_-]?(\d+)$",
            re.IGNORECASE,
        )
        component_pattern = re.compile(r"(?:vibration|normal)?[_-]?mode[_-]?(\d+)[_-]?([xyz])$", re.IGNORECASE)
        vector_store: dict[int, npt.NDArray[np.float64]] = {}
        component_store: dict[int, dict[str, npt.NDArray[np.float64]]] = defaultdict(dict)
        for name, values in arrays.items():
            vector_match = vector_pattern.match(name)
            if vector_match:
                array = np.asarray(values, dtype=np.float64)
                if array.shape == (len(structure), 3):
                    vector_store[int(vector_match.group(1))] = array
                continue
            match = component_pattern.match(name)
            if not match:
                continue
            mode_idx = int(match.group(1))
            axis = match.group(2).lower()
            array = np.asarray(values, dtype=np.float64)
            if array.shape[0] != len(structure):
                continue
            component_store[mode_idx][axis] = array

        ordered_modes: list[npt.NDArray[np.float64]] = []
        ordered_indices: list[int] = []
        for idx in sorted(set(vector_store) | set(component_store)):
            if idx in vector_store:
                ordered_modes.append(vector_store[idx])
                ordered_indices.append(idx)
                continue
            comp = component_store[idx]
            if not {"x", "y", "z"}.issubset(comp.keys()):
                continue
            mode = np.stack([comp["x"], comp["y"], comp["z"]], axis=1)
            ordered_modes.append(mode)
            ordered_indices.append(idx)

        if ordered_modes:
            modes_source = np.stack(ordered_modes, axis=0)
            mode_indices = ordered_indices

    coerced = _coerce_modes(modes_source)
    if coerced is None:
        return (
            np.empty((0,), dtype=np.float64),
            np.empty((0, len(structure), 3), dtype=np.float64),
        )

    modes = coerced
    if mode_indices is None:
        mode_indices = list(range(modes.shape[0]))

    freq_array: npt.NDArray[np.float64] | None = None

    for key in ("vibration_frequencies", "normal_mode_frequencies", "frequencies", "freqs"):
        if key not in arrays:
            continue
        freq_raw = np.asarray(arrays[key], dtype=np.float64)
        if freq_raw.ndim == 1:
            freq_array = freq_raw
        elif freq_raw.ndim >= 2:
            freq_array = freq_raw[0]
        break

    if freq_array is None:
        freq_pattern = re.compile(r"(?:vibration|normal)?[_-]?frequency[_-]?(\d+)$", re.IGNORECASE)
        freq_map: dict[int, float] = {}
        for name, values in arrays.items():
            match = freq_pattern.match(name)
            if not match:
                continue
            idx = int(match.group(1))
            array = np.asarray(values, dtype=np.float64)
            if array.shape[0] != len(structure):
                continue
            freq_map[idx] = float(array[0])
        if freq_map:
            freq_array = np.array([freq_map.get(idx, np.nan) for idx in mode_indices], dtype=np.float64)

    if freq_array is None:
        freq_array = np.full(modes.shape[0], np.nan, dtype=np.float64)
    else:
        freq_array = np.asarray(freq_array, dtype=np.float64).reshape(-1)
        if freq_array.size != modes.shape[0]:
            if freq_array.size > modes.shape[0]:
                freq_array = freq_array[: modes.shape[0]]
            else:
                pad = np.full(modes.shape[0] - freq_array.size, np.nan, dtype=np.float64)
                freq_array = np.concatenate([freq_array, pad])

    if min_frequency > 0.0:
        finite_mask = np.isfinite(freq_array)
        keep_mask = np.ones_like(freq_array, dtype=bool)
        keep_mask[finite_mask] = np.abs(freq_array[finite_mask]) >= min_frequency
        modes = modes[keep_mask]
        freq_array = freq_array[keep_mask]

    return freq_array, modes


def get_clusters(structure):
    """Connected-atom clusters under ASE natural cutoffs.

    Parameters
    ----------
    structure : ase.Atoms
        ASE atoms object used for neighbor analysis.

    Returns
    -------
    tuple[list[list[int]], list[bool]]
        Cluster index lists and a boolean list marking organic clusters.
    """
    cutoff = neighborlist.natural_cutoffs(structure)
    nl = neighborlist.NeighborList(cutoff, self_interaction=False, bothways=True)
    nl.update(structure)
    matrix = nl.get_connectivity_matrix()
    n_components, component_list = connected_components(matrix)

    component_array = np.array(component_list)
    all_symbols = [atom.symbol for atom in structure]

    clusters = []
    is_organic_list = []
    for i in range(n_components):
        cluster_indices = np.where(component_array == i)[0].tolist()
        cluster_symbols = [all_symbols[j] for j in cluster_indices]
        clusters.append(cluster_indices)
        is_organic_list.append(is_organic_cluster(cluster_symbols))

    return clusters, is_organic_list


def unwrap_molecule(structure, cluster_indices):
    """Unwrap atoms in a molecular cluster back into the primary simulation cell."""
    pos = structure.positions[cluster_indices]
    cell = structure.cell
    ref_pos = pos[0]

    delta = pos - ref_pos

    inv_cell = np.linalg.inv(cell.T)
    frac_delta = np.dot(delta, inv_cell)
    frac_delta -= np.round(frac_delta)
    mic_delta = np.dot(frac_delta, cell.T)

    unwrapped_pos = ref_pos + mic_delta
    return unwrapped_pos


def process_organic_clusters(structure, new_structure, clusters, is_organic_list):

    """Recenter and unwrap organic molecular clusters.

    Parameters
    ----------
    structure : ase.Atoms
        Original ASE atoms with the reference cell.
    new_structure : ase.Atoms
        Target ASE atoms whose positions will be updated.
    clusters : list[list[int]]
        Atom-index clusters from get_clusters().
    is_organic_list : list[bool]
        Flags indicating organic clusters.
    """
    for cluster_indices, is_organic in zip(clusters, is_organic_list):
        if is_organic:
            unwrapped_pos = unwrap_molecule(structure, cluster_indices)

            center_unwrapped = np.mean(unwrapped_pos, axis=0)

            scaled_center = np.dot(center_unwrapped, np.linalg.inv(structure.cell)) % 1.0
            center_original = np.dot(scaled_center, structure.cell)

            delta_pos = unwrapped_pos - center_unwrapped

            center_new = np.dot(scaled_center, new_structure.cell)

            pos_new = center_new + delta_pos

            new_structure.positions[cluster_indices] = pos_new
    new_structure.wrap()




def _load_npy_structure(folder: PathLike, base_root: Path | None = None, cancel_event=None):
    """Load a DeepMD-style dataset from numpy files into Structure objects.

    Supports both standard deepmd/npy and dpdata's mixed npy format
    (where per-frame ``real_atom_types.npy`` is present in ``set.*``).

    Parameters
    ----------
    folder : PathLike
        Root folder containing ``type.raw``, optional ``type_map.raw``, and ``set.*`` subfolders.
    cancel_event : threading.Event or None, optional
        If provided and is_set(), stop early.

    Returns
    -------
    list[Structure]
        Loaded structures labeled by Config_type from the folder hierarchy.
    """
    structures: list[Structure] = []
    folder_path = as_path(folder)
    base_root_path = as_path(base_root) if base_root is not None else None
    if base_root_path is None:
        base_root_path = folder_path.parent if (folder_path / 'type.raw').exists() else folder_path
    type_map_path = folder_path / 'type_map.raw'
    type_path = folder_path / 'type.raw'

    if not type_path.exists():
        return structures

    type_ = np.loadtxt(type_path, dtype=int, ndmin=1)
    if type_map_path.exists():
        type_map = np.loadtxt(type_map_path, dtype=str, ndmin=1)
    else:
        raise ValueError(
            f"DeepMD dataset {folder_path} is missing type_map.raw; "
            "chemical species cannot be reconstructed safely."
        )
    type_ = np.asarray(type_, dtype=np.int64).reshape(-1)
    type_map = np.asarray(type_map, dtype=np.str_).reshape(-1)
    if type_.size == 0 or type_map.size == 0:
        raise ValueError(f"DeepMD dataset {folder_path} has an empty atom-type contract.")
    if np.any(type_ < 0) or np.any(type_ >= len(type_map)):
        raise ValueError(f"DeepMD dataset {folder_path} contains out-of-range atom types.")
    invalid_symbols = [symbol for symbol in type_map.tolist() if symbol not in atomic_numbers]
    if invalid_symbols:
        raise ValueError(
            f"DeepMD dataset {folder_path} contains unsupported element symbols: "
            + ", ".join(invalid_symbols)
        )

    nopbc = (folder_path / 'nopbc').is_file()
    sets = sorted(folder_path.glob('set.*'))
    if not sets:
        raise ValueError(f"DeepMD dataset {folder_path} contains no set.* directories.")
    storage_dtype = get_storage_float_dtype()
    dataset_dict: dict[str, list[np.ndarray]] = {}
    for set_path in sets:
        if cancel_event is not None and getattr(cancel_event, 'is_set', None) and cancel_event.is_set():
            return structures
        for data_path in set_path.iterdir():
            if cancel_event is not None and getattr(cancel_event, 'is_set', None) and cancel_event.is_set():
                return structures
            key = data_path.stem
            data = np.load(data_path)
            if isinstance(data, np.ndarray) and data.dtype.kind == "f":
                data = data.astype(storage_dtype, copy=False)
            # Normalise each set before concatenation. C order keeps each atom's
            # components together: [atom0_x, atom0_y, atom0_z, atom1_x, ...],
            # including when the source .npy uses Fortran-contiguous storage.
            if data.ndim == 1:
                data = data.reshape(data.shape[0], -1)
            elif data.ndim > 2:
                data = data.reshape(data.shape[0], int(np.prod(data.shape[1:])), order="C")
            dataset_dict.setdefault(key, []).append(data)

    config_type = folder_path.name
    try:
        rel_path = folder_path.resolve().relative_to(base_root_path.resolve())
        rel_str = rel_path.as_posix()
        if rel_str and rel_str != ".":
            config_type = rel_str
    except Exception:
        # Fall back to folder name when relative path resolution fails
        pass
    for key in list(dataset_dict.keys()):
        dataset_dict[key] = np.concatenate(dataset_dict[key], axis=0)

    missing_required = sorted({"box", "coord"} - dataset_dict.keys())
    if missing_required:
        raise ValueError(
            f"DeepMD dataset {folder_path} is missing required arrays: "
            + ", ".join(f"{name}.npy" for name in missing_required)
        )

    total_frames = int(dataset_dict['box'].shape[0])
    if total_frames <= 0:
        raise ValueError(f"DeepMD dataset {folder_path} contains no frames.")
    mismatched_frames = {
        key: int(value.shape[0])
        for key, value in dataset_dict.items()
        if int(value.shape[0]) != total_frames
    }
    if mismatched_frames:
        details = ", ".join(
            f"{key}={count}" for key, count in sorted(mismatched_frames.items())
        )
        raise ValueError(
            f"DeepMD dataset {folder_path} has inconsistent frame counts "
            f"(box={total_frames}, {details})."
        )
    is_mixed = 'real_atom_types' in dataset_dict

    logger.debug(f"load {total_frames} structures from {folder_path}")
    for index in range(total_frames):
        if cancel_event is not None and getattr(cancel_event, 'is_set', None) and cancel_event.is_set():
            break

        box_values = np.asarray(dataset_dict['box'][index]).reshape(-1)
        if box_values.size != 9 or not np.all(np.isfinite(box_values)):
            raise ValueError(
                f"DeepMD dataset {folder_path}, frame {index} has an invalid box."
            )
        box = box_values.reshape(3, 3)
        coord_values = np.asarray(dataset_dict['coord'][index]).reshape(-1)
        if coord_values.size % 3 or not np.all(np.isfinite(coord_values)):
            raise ValueError(
                f"DeepMD dataset {folder_path}, frame {index} has invalid coordinates."
            )
        stored_coords = coord_values.reshape(-1, 3)
        stored_atoms_num = int(stored_coords.shape[0])
        if stored_atoms_num <= 0:
            raise ValueError(
                f"DeepMD dataset {folder_path}, frame {index} contains no atoms."
            )
        if not nopbc and abs(float(np.linalg.det(box))) <= 1.0e-12:
            raise ValueError(
                f"DeepMD periodic dataset {folder_path}, frame {index} has a singular cell."
            )

        # species per frame: dpdata mixed uses real_atom_types per frame
        if is_mixed:
            real_types = dataset_dict['real_atom_types'][index].astype(int).reshape(-1)
            if real_types.size != stored_atoms_num:
                raise ValueError(
                    f"DeepMD dataset {folder_path}, frame {index} has "
                    "real_atom_types inconsistent with its coordinates."
                )
            if np.any(real_types < -1) or np.any(real_types >= len(type_map)):
                raise ValueError(
                    f"DeepMD dataset {folder_path}, frame {index} contains "
                    "out-of-range real_atom_types."
                )
            real_atom_mask = real_types >= 0
            if not np.any(real_atom_mask):
                raise ValueError(
                    f"DeepMD dataset {folder_path}, frame {index} contains no real atoms."
                )
            species = type_map[real_types[real_atom_mask]]
            coords = stored_coords[real_atom_mask]
        else:
            if type_.size != stored_atoms_num:
                raise ValueError(
                    f"DeepMD dataset {folder_path}, frame {index} has "
                    f"{stored_atoms_num} coordinates but type.raw declares {type_.size} atoms."
                )
            species = type_map[type_]
            real_atom_mask = np.ones(stored_atoms_num, dtype=bool)
            coords = stored_coords

        properties = [
            {'name': 'species', 'type': 'S', 'count': 1},
            {'name': 'pos', 'type': 'R', 'count': 3},
        ]
        info = {'species': species, 'pos': coords}
        additional_fields = {
            'Config_type': config_type,
            'pbc': 'F F F' if nopbc else 'T T T',
            'type_map': type_map.tolist(),
        }

        for key, value in dataset_dict.items():
            if key in {'box', 'coord', 'real_atom_types'}:
                continue

            prop = value[index]
            if key == "virial" and prop.size == 9:
                prop = _transpose_virial_9(prop)
            count = int(prop.shape[0])
            if key not in {"energy", "virial", "stress"} and count >= stored_atoms_num:
                if count % stored_atoms_num:
                    raise ValueError(
                        f"DeepMD per-atom field {key!r} is not divisible by the atom count."
                    )
                col = count // stored_atoms_num
                reshaped = prop.reshape((-1, col))[real_atom_mask]
                info[key] = reshaped.reshape(-1) if col == 1 else reshaped
                kind = np.asarray(prop).dtype.kind
                if kind in {"f", "c"}:
                    prop_type = "R"
                elif kind in {"i", "u"}:
                    prop_type = "I"
                elif kind == "b":
                    prop_type = "L"
                elif kind in {"S", "U"}:
                    prop_type = "S"
                else:
                    raise ValueError(
                        f"DeepMD per-atom field {key!r} has unsupported dtype {np.asarray(prop).dtype}."
                    )
                properties.append({'name': key, 'type': prop_type, 'count': int(col)})
            else:
                if count == 1:
                    if key == "energy":
                        additional_fields[key] = float(np.float64(prop[0]))
                    else:
                        additional_fields[key] = prop[0]
                else:
                    additional_fields[key] = prop.flatten()

        structure = Structure(
            lattice=box,
            atomic_properties=info,
            properties=properties,
            additional_fields=additional_fields,
            float_dtype=storage_dtype,
        )
        structures.append(structure)
    return structures

def _normalise_comment_path_parts(raw_path: str) -> list[str]:
    """Convert DeepMD output comment paths into clean path segments."""
    normalised: list[str] = []
    for part in raw_path.replace("\\", "/").split("/"):
        part = part.strip()
        if not part or part == ".":
            continue
        if part == "..":
            if normalised:
                normalised.pop()
            continue
        normalised.append(part)
    return normalised

def _resolve_comment_path(raw_path: str, base_path: Path) -> Path | None:
    """Resolve a DeepMD comment path to a local directory containing type.raw."""
    parts = _normalise_comment_path_parts(raw_path)
    if not parts:
        return None
    candidate_bases = [base_path, *base_path.parents]
    for candidate_base in candidate_bases:
        for start in range(len(parts)):
            candidate = candidate_base.joinpath(*parts[start:])
            if candidate.is_dir():
                type_file = candidate / "type.raw"
                if type_file.exists():
                    try:
                        candidate.resolve().relative_to(base_path.resolve())
                    except ValueError:
                        continue
                    return candidate
    last_segment = parts[-1]
    if last_segment:
        for match in base_path.rglob(last_segment):
            if match.is_dir() and (match / "type.raw").exists():
                try:
                    match.resolve().relative_to(base_path.resolve())
                except ValueError:
                    continue
                return match
    return None

def _extract_ordered_type_dirs(order_file: Path, base_path: Path) -> list[Path]:
    """Parse ``*.e_peratom.out`` comments and map them to local leaf directories."""
    ordered_dirs: list[Path] = []
    seen: set[Path] = set()
    try:
        lines = order_file.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError as exc:
        logger.warning(f"failed to read {order_file}: {exc}")
        return ordered_dirs
    for line in lines:
        stripped = line.strip()
        if not stripped.startswith("#"):
            continue
        comment_path = stripped[1:].split(":", 1)[0].strip()
        if not comment_path:
            continue
        resolved = _resolve_comment_path(comment_path, base_path)
        if resolved is None:
            logger.debug(f"ignore unmatched DeepMD path '{comment_path}' for {base_path}")
            continue
        resolved_real = resolved.resolve()
        if resolved_real in seen:
            continue
        ordered_dirs.append(resolved)
        seen.add(resolved_real)
    return ordered_dirs


def _normalise_config_type_parts(config_type: str) -> list[str]:
    """Split a Config_type string into safe path parts, dropping empty/parent markers."""
    parts: list[str] = []
    for part in Path(config_type.replace("\\", "/")).parts:
        clean = part.strip()
        if not clean or clean in {".", ".."}:
            continue
        parts.append(clean)
    return parts

def load_npy_structure(folders: PathLike,order_file=None, cancel_event=None, base_root: PathLike | None = None):
    """Recursively load DeepMD datasets beneath ``folders``."""
    folder_path = as_path(folders)
    base_root_path = as_path(base_root) if base_root is not None else None
    if base_root_path is None:
        base_root_path = folder_path if not (folder_path / 'type.raw').exists() else folder_path.parent
    if (folder_path / 'type.raw').exists():
        return _load_npy_structure(folder_path, base_root_path, cancel_event=cancel_event)
    if not folder_path.is_dir():
        return []
    if order_file is not None:
        order_file = as_path(order_file)
        if not order_file.is_file():
            order_file = None

    if order_file is not None:
        structures: list[Structure] = []
        processed_dirs: set[Path] = set()
        ordered_dirs = _extract_ordered_type_dirs(order_file, folder_path)

        for target_dir in ordered_dirs:
            if cancel_event is not None and getattr(cancel_event, "is_set", None) and cancel_event.is_set():
                return structures
            resolved_target = target_dir.resolve()
            if resolved_target in processed_dirs:
                continue
            structures.extend(load_npy_structure(target_dir, cancel_event=cancel_event, base_root=base_root_path))
            processed_dirs.add(resolved_target)
        if cancel_event is not None and getattr(cancel_event, "is_set", None) and cancel_event.is_set():
            return structures
        base_resolved = folder_path.resolve()
        remaining_dirs = sorted(
            {type_file.parent.resolve() for type_file in folder_path.rglob("type.raw")},
            key=lambda p: p.relative_to(base_resolved).as_posix()
        )

        for directory in remaining_dirs:
            if directory in processed_dirs:
                continue
            if cancel_event is not None and getattr(cancel_event, "is_set", None) and cancel_event.is_set():
                break
            structures.extend(_load_npy_structure(directory, base_root_path, cancel_event=cancel_event))
            processed_dirs.add(directory)
        return structures
    structures: list[Structure] = []
    for child in sorted(folder_path.iterdir(), key=lambda p: p.name):
        if cancel_event is not None and getattr(cancel_event, "is_set", None) and cancel_event.is_set():
            break

        structures.extend(load_npy_structure(child, cancel_event=cancel_event, base_root=base_root_path))
    return structures

def get_type_map(structures: list[Structure]) -> list[str]:
    global_type_map = []
    for structure in structures:
        type_map = structure.additional_fields.get("type_map", structure.elements)
        global_type_map.extend(map(str, type_map))
    return list(dict.fromkeys(global_type_map))


def write_structures_extxyz_atomic(
    destination: PathLike,
    structures,
    *,
    atomic_float_digits: int | None = None,
) -> None:
    """Write EXTXYZ frames without exposing a partially written destination."""
    target = as_path(destination)
    resolved_digits = (
        get_export_significant_digits()
        if atomic_float_digits is None
        else atomic_float_digits
    )
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf8",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            for structure in structures:
                structure.write(
                    handle,
                    atomic_float_digits=resolved_digits,
                )
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, target)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _fsync_directory(path: Path) -> None:
    """Flush directory entries where the platform exposes directory fsync."""
    flags = os.O_RDONLY
    if hasattr(os, "O_DIRECTORY"):
        flags |= os.O_DIRECTORY
    try:
        descriptor = os.open(path, flags)
    except OSError:
        if os.name == "nt":
            return
        raise
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _fsync_tree(root: Path) -> None:
    """Flush every staged file before publishing a directory tree."""
    directories = [root]
    for path in root.rglob("*"):
        if path.is_file():
            mode = "rb+" if os.name == "nt" else "rb"
            with path.open(mode) as handle:
                os.fsync(handle.fileno())
        elif path.is_dir():
            directories.append(path)
    for directory in sorted(directories, key=lambda item: len(item.parts), reverse=True):
        _fsync_directory(directory)


def _unused_sibling_directory(target: Path, suffix: str) -> Path:
    path = Path(
        tempfile.mkdtemp(
            dir=target.parent,
            prefix=f".{target.name or 'deepmd'}.{suffix}.",
        )
    )
    path.rmdir()
    return path


def _publish_exports(exports: list[tuple[Path, Path]]) -> None:
    """Publish staged files or directories as a group, rolling back on failure."""
    for staging, target in exports:
        if not staging.exists():
            raise FileNotFoundError(f"Missing staged export: {staging}")
        if target.is_symlink() or (target.exists() and target.is_dir() != staging.is_dir()):
            raise FileExistsError(f"Cannot replace export target: {target}")

    backups = {}
    published = []
    try:
        for staging, target in exports:
            if target.exists():
                backup = _unused_sibling_directory(target, "backup")
                os.replace(target, backup)
                backups[target] = backup
                _fsync_directory(target.parent)
            os.replace(staging, target)
            published.append((staging, target))
            _fsync_directory(target.parent)
    except Exception as publish_error:
        failures = []
        for staging, target in reversed(exports):
            try:
                if (staging, target) in published:
                    os.replace(target, staging)
                if target in backups:
                    os.replace(backups[target], target)
                _fsync_directory(target.parent)
            except OSError as error:
                failures.append(f"{target} (backup: {backups.get(target)}): {error}")
        if failures:
            raise RuntimeError("Export rollback failed for " + ", ".join(failures)) from publish_error
        raise

    for backup in backups.values():
        try:
            if backup.is_dir():
                shutil.rmtree(backup)
            else:
                backup.unlink()
            _fsync_directory(backup.parent)
        except OSError:
            logger.warning("Could not remove previous export backup: {}", backup)


DeepmdNpyFormat = Literal["standard", "mixed"]


def _deepmd_property_name(name: str) -> str:
    """Return the canonical DeepMD array name for known EXTXYZ aliases."""
    return {
        "forces": "force",
        "mforce": "force_mag",
    }.get(name, name)


def _transpose_virial_9(values: np.ndarray) -> np.ndarray:
    """Switch between GPUMD's position-first and DeePMD's force-first indices."""
    return values.reshape(3, 3).T.ravel()


def _deepmd_virial_9(values: Any) -> np.ndarray:
    """Export a DeePMD virial, expanding symmetric NEP six-component inputs."""
    virial = np.asarray(values).reshape(-1)
    if virial.size == 9:
        return _transpose_virial_9(virial)
    xx, yy, zz, xy, yz, zx = virial
    return np.asarray(
        [xx, xy, zx, xy, yy, yz, zx, yz, zz],
        dtype=virial.dtype,
    )


def _deepmd_structure_contract(
    structure: Structure,
    *,
    type_map: list[str],
) -> tuple[str, tuple[tuple[str, str, int, str], ...], tuple[bool, bool]]:
    """Validate one frame and return its DeepMD compatibility contract."""
    species = [str(item) for item in structure.elements]
    missing_species = sorted(set(species) - set(type_map))
    if missing_species:
        raise ValueError(
            "DeepMD type_map is missing elements: " + ", ".join(missing_species)
        )
    if "pbc" not in structure.additional_fields:
        raise ValueError("DeepMD export requires explicit PBC metadata.")
    pbc = structure_pbc_flags(structure).astype(bool)
    if np.all(pbc):
        pbc_mode = "periodic"
    elif not np.any(pbc):
        pbc_mode = "nonperiodic"
    else:
        raise ValueError("DeepMD export cannot represent partial PBC.")

    cell = np.asarray(structure.lattice, dtype=np.float64)
    positions = np.asarray(structure.atomic_properties.get("pos"), dtype=np.float64)
    if cell.shape != (3, 3) or not np.all(np.isfinite(cell)):
        raise ValueError("DeepMD structure has an invalid cell.")
    if positions.shape != (len(species), 3) or not np.all(np.isfinite(positions)):
        raise ValueError("DeepMD structure has invalid positions.")
    if pbc_mode == "periodic" and abs(float(np.linalg.det(cell))) <= 1.0e-12:
        raise ValueError("DeepMD periodic structures require a nonsingular cell.")

    property_schema_items: list[tuple[str, str, int, str]] = []
    seen_output_names: set[str] = set()
    for prop in structure.properties:
        source_name = str(prop["name"])
        if source_name in {"species", "pos"}:
            continue
        output_name = _deepmd_property_name(source_name)
        if output_name in seen_output_names:
            raise ValueError(
                f"DeepMD fields map to the duplicate output name {output_name!r}."
            )
        seen_output_names.add(output_name)
        prop_type = str(prop["type"]).upper()
        count = int(prop["count"])
        values = np.asarray(structure.atomic_properties[source_name])
        expected_shape = (len(species),) if count == 1 else (len(species), count)
        if values.shape != expected_shape:
            raise ValueError(
                f"DeepMD per-atom field {source_name!r} has shape {values.shape}, "
                f"expected {expected_shape}."
            )
        if prop_type == "R" and not np.all(np.isfinite(values)):
            raise ValueError(
                f"DeepMD per-atom field {source_name!r} contains NaN or infinity."
            )
        property_schema_items.append(
            (output_name, prop_type, count, values.dtype.kind)
        )

    label_schema = (
        "energy" in structure.additional_fields,
        structure.has_virial,
    )
    if label_schema[0] and not np.isfinite(float(structure.energy)):
        raise ValueError("DeepMD structure has non-finite energy.")
    if label_schema[1]:
        virial = np.asarray(
            structure.virial, dtype=np.float64
        ).reshape(-1)
        if virial.size not in {6, 9} or not np.all(np.isfinite(virial)):
            raise ValueError("DeepMD structure has an invalid virial.")
    return pbc_mode, tuple(sorted(property_schema_items)), label_schema


def _save_mixed_npy_structure(
    target_root: Path,
    structures: list[Structure],
    *,
    type_map: list[str],
    atom_numb_pad: int | None = None,
    set_size: int = 2000,
) -> None:
    """Write native ``deepmd/npy/mixed`` output compatible with dpdata."""
    if set_size <= 0:
        raise ValueError("DeepMD set_size must be positive.")
    if atom_numb_pad is not None and atom_numb_pad <= 0:
        raise ValueError("DeepMD mixed atom_numb_pad must be positive or None.")

    grouped: dict[int, list[Structure]] = defaultdict(list)
    contracts: dict[int, tuple[str, tuple[tuple[str, str, int, str], ...], tuple[bool, bool]]] = {}
    for structure in structures:
        natoms = len(structure)
        if natoms <= 0:
            raise ValueError("DeepMD mixed export cannot contain empty structures.")
        stored_natoms = (
            ((natoms + atom_numb_pad - 1) // atom_numb_pad) * atom_numb_pad
            if atom_numb_pad is not None
            else natoms
        )
        contract = _deepmd_structure_contract(structure, type_map=type_map)
        previous = contracts.get(stored_natoms)
        if previous is not None and previous != contract:
            raise ValueError(
                "DeepMD NPY (Mixed) structures in the same padded atom-count group must "
                "share PBC mode, per-atom fields, and label coverage."
            )
        contracts[stored_natoms] = contract
        grouped[stored_natoms].append(structure)

    ensure_directory(target_root.parent)
    staging_root = Path(
        tempfile.mkdtemp(
            dir=target_root.parent,
            prefix=f".{target_root.name or 'deepmd'}.staging.",
        )
    )
    type_index = {symbol: index for index, symbol in enumerate(type_map)}
    try:
        for stored_natoms, frames in sorted(grouped.items()):
            system_dir = ensure_directory(staging_root / str(stored_natoms))
            pbc_mode, _, label_schema = contracts[stored_natoms]
            if pbc_mode == "nonperiodic":
                (system_dir / "nopbc").touch()
            np.savetxt(system_dir / "type_map.raw", type_map, fmt="%s")
            np.savetxt(
                system_dir / "type.raw",
                np.zeros(stored_natoms, dtype=np.int32),
                fmt="%d",
            )

            arrays: dict[str, list[np.ndarray]] = defaultdict(list)
            for structure in frames:
                species = [str(item) for item in structure.elements]
                natoms = len(species)
                virtual_atoms = stored_natoms - natoms
                arrays["box"].append(np.asarray(structure.lattice).reshape(-1))
                arrays["coord"].append(
                    np.pad(
                        np.asarray(structure.atomic_properties["pos"]),
                        ((0, virtual_atoms), (0, 0)),
                    ).reshape(-1)
                )
                arrays["real_atom_types"].append(
                    np.pad(
                        np.asarray(
                            [type_index[item] for item in species], dtype=np.int32
                        ),
                        (0, virtual_atoms),
                        constant_values=-1,
                    )
                )
                for prop in structure.properties:
                    source_name = str(prop["name"])
                    if source_name in {"species", "pos"}:
                        continue
                    count = int(prop["count"])
                    values = np.asarray(
                        structure.atomic_properties[source_name]
                    ).reshape(natoms, count)
                    arrays[_deepmd_property_name(source_name)].append(
                        np.pad(values, ((0, virtual_atoms), (0, 0))).reshape(-1)
                    )
                if label_schema[0]:
                    arrays["energy"].append(np.asarray([structure.energy]))
                if label_schema[1]:
                    arrays["virial"].append(
                        _deepmd_virial_9(structure.virial)
                    )

            frame_count = len(frames)
            for set_index, start in enumerate(range(0, frame_count, set_size)):
                stop = min(start + set_size, frame_count)
                set_dir = ensure_directory(system_dir / f"set.{set_index:03d}")
                for name, values in arrays.items():
                    array = np.vstack(values[start:stop])
                    if array.dtype.kind == "f":
                        array = np.asarray(array, dtype=get_storage_float_dtype())
                    np.save(set_dir / f"{name}.npy", array)

        _fsync_tree(staging_root)
        _publish_exports([(staging_root, target_root)])
    finally:
        if staging_root.exists():
            shutil.rmtree(staging_root)


@timeit
def save_npy_structure(
    folder: PathLike,
    structures: list[Structure],
    type_map: list[str] | None = None,
    *,
    format: DeepmdNpyFormat = "standard",
    group_by_config_type: bool | None = None,
    mixed_atom_numb_pad: int | None = None,
):


    """Save structures to a DeepMD-style .npy dataset layout.

    Parameters
    ----------
    folder : PathLike
        Target root folder. One subfolder per Config_type is created.
    structures : list[Structure]
        Structures to persist. Per-atom arrays are saved under set.000 and
        per-frame values under the config folder.
    type_map : list[str], optional
        Global element ordering written to ``type_map.raw``.
    format : {"standard", "mixed"}, default="standard"
        DeepMD NPY layout. Mixed output groups frames by atom count and writes
        per-frame ``real_atom_types.npy``.
    group_by_config_type : bool, optional
        Standard NPY directory grouping. ``True`` uses ``Config_type`` and
        ``False`` uses chemical formula. Ignored for mixed output. When omitted,
        the legacy saved setting is used.
    mixed_atom_numb_pad : int, optional
        Mixed-NPY virtual-atom padding interval, matching dpdata's
        ``atom_numb_pad``. Atom counts are rounded up to the next multiple;
        omitted values keep exact-atom-count groups.
    """
    target_root = as_path(folder)
    if not structures:
        raise ValueError("Cannot export an empty DeepMD dataset.")

    dataset_dict = defaultdict(lambda: defaultdict(list))
    config_parts_map: dict[str, list[str]] = {}
    config_contracts: dict[str, dict[str, Any]] = {}
    if type_map is None:
        type_map = get_type_map(structures)
    type_map = [str(item) for item in type_map]
    if not type_map or len(type_map) != len(set(type_map)):
        raise ValueError("DeepMD type_map must contain unique element symbols.")
    type_map_set = set(type_map)
    if format not in {"standard", "mixed"}:
        raise ValueError(f"Unsupported DeepMD NPY format: {format!r}")
    if format == "mixed":
        _save_mixed_npy_structure(
            target_root,
            structures,
            type_map=type_map,
            atom_numb_pad=mixed_atom_numb_pad,
        )
        return
    use_hierarchy = (
        Config.getboolean("widget", "deepmd_preserve_subfolders", True)
        if group_by_config_type is None
        else bool(group_by_config_type)
    )

    for structure in structures:
        if use_hierarchy:
            tag_parts = _normalise_config_type_parts(structure.tag)
            if not tag_parts:
                tag_parts = _normalise_config_type_parts(structure.formula)
            if not tag_parts:
                tag_parts = ["default"]
            config_key = "/".join(tag_parts)
            config_parts_map.setdefault(config_key, tag_parts)
        else:
            config_key = structure.formula or "default"
            config_parts_map.setdefault(config_key, [config_key] if config_key else ["default"])


        species = [str(item) for item in structure.elements]
        missing_species = sorted(set(species) - type_map_set)
        if missing_species:
            raise ValueError(
                "DeepMD type_map is missing elements: " + ", ".join(missing_species)
            )
        type_data = np.array([type_map.index(item) for item in species], dtype=np.int32).flatten()
        sort_index = np.argsort(type_data)
        sorted_type_data = type_data[sort_index]

        if "pbc" not in structure.additional_fields:
            raise ValueError(
                f"DeepMD export requires explicit PBC metadata for Config_type {config_key!r}."
            )
        pbc = structure_pbc_flags(structure).astype(bool)
        if np.all(pbc):
            pbc_mode = "periodic"
        elif not np.any(pbc):
            pbc_mode = "nonperiodic"
        else:
            raise ValueError(
                f"DeepMD export cannot represent partial PBC for Config_type {config_key!r}."
            )
        cell = np.asarray(structure.lattice, dtype=np.float64)
        positions = np.asarray(structure.atomic_properties.get("pos"), dtype=np.float64)
        if cell.shape != (3, 3) or not np.all(np.isfinite(cell)):
            raise ValueError(f"DeepMD Config_type {config_key!r} has an invalid cell.")
        if positions.shape != (len(species), 3) or not np.all(np.isfinite(positions)):
            raise ValueError(f"DeepMD Config_type {config_key!r} has invalid positions.")
        if pbc_mode == "periodic" and abs(float(np.linalg.det(cell))) <= 1.0e-12:
            raise ValueError(
                f"DeepMD periodic Config_type {config_key!r} requires a nonsingular cell."
            )

        property_schema_items: list[tuple[str, str, int, str]] = []
        seen_output_names: set[str] = set()
        for prop in structure.properties:
            source_name = str(prop["name"])
            if source_name in {"species", "pos"}:
                continue
            output_name = _deepmd_property_name(source_name)
            if output_name in seen_output_names:
                raise ValueError(
                    f"DeepMD fields map to the duplicate output name {output_name!r}."
                )
            seen_output_names.add(output_name)
            prop_type = str(prop["type"]).upper()
            count = int(prop["count"])
            values = np.asarray(structure.atomic_properties[source_name])
            expected_shape = (len(species),) if count == 1 else (len(species), count)
            if values.shape != expected_shape:
                raise ValueError(
                    f"DeepMD per-atom field {source_name!r} has shape {values.shape}, expected {expected_shape}."
                )
            if prop_type == "R" and not np.all(np.isfinite(values)):
                raise ValueError(f"DeepMD per-atom field {source_name!r} contains NaN or infinity.")
            property_schema_items.append((output_name, prop_type, count, values.dtype.kind))
        property_schema = tuple(sorted(property_schema_items))
        label_schema = (
            "energy" in structure.additional_fields,
            structure.has_virial,
        )
        if label_schema[0] and not np.isfinite(float(structure.energy)):
            raise ValueError(f"DeepMD Config_type {config_key!r} has non-finite energy.")
        if label_schema[1]:
            virial = np.asarray(structure.virial, dtype=np.float64).reshape(-1)
            if virial.size not in {6, 9} or not np.all(np.isfinite(virial)):
                raise ValueError(
                    f"DeepMD Config_type {config_key!r} has an invalid virial."
                )
        contract = {
            "types": tuple(int(item) for item in sorted_type_data),
            "pbc_mode": pbc_mode,
            "properties": property_schema,
            "labels": label_schema,
        }
        previous_contract = config_contracts.get(config_key)
        if previous_contract is not None and previous_contract != contract:
            raise ValueError(
                f"Structures in DeepMD Config_type {config_key!r} must share atom types, "
                "PBC mode, per-atom fields, and label coverage."
            )
        config_contracts[config_key] = contract

        dataset_dict[config_key]["type"] = sorted_type_data
        dataset_dict[config_key]["box"].append(structure.lattice.flatten())
        dataset_dict[config_key]["coord"].append(structure.atomic_properties["pos"][sort_index].flatten())


        for prop_info in structure.properties:
            name = prop_info["name"]
            if name not in ["species", "pos"]:
                output_name = _deepmd_property_name(name)
                dataset_dict[config_key][output_name].append(
                    structure.atomic_properties[name][sort_index].flatten()
                )
        if structure.has_virial:
            virial = _deepmd_virial_9(structure.virial)
            dataset_dict[config_key]["virial"].append(virial)
        if "energy" in structure.additional_fields:
            dataset_dict[config_key]["energy"].append(structure.energy)


    ensure_directory(target_root.parent)
    staging_root = Path(
        tempfile.mkdtemp(
            dir=target_root.parent,
            prefix=f".{target_root.name or 'deepmd'}.staging.",
        )
    )
    try:
        for config, data in dataset_dict.items():
            config_parts = config_parts_map.get(config, [config] if config else ["default"])
            config_dir = staging_root.joinpath(*config_parts)
            save_path = ensure_directory(config_dir / 'set.000')
            if config_contracts[config]["pbc_mode"] == "nonperiodic":
                (config_dir / "nopbc").touch()

            np.savetxt(config_dir / 'type_map.raw', type_map, fmt='%s')
            np.savetxt(config_dir / 'type.raw', data['type'], fmt='%d')
            for key, value in data.items():
                if key == 'type':
                    continue
                if key == "energy":
                    array = np.asarray(value, dtype=get_storage_float_dtype()).reshape(-1, 1)
                else:
                    array = np.vstack(value)
                    if isinstance(array, np.ndarray) and array.dtype.kind == "f":
                        array = np.asarray(array, dtype=get_storage_float_dtype())
                np.save(save_path / f'{key}.npy', array)

        _fsync_tree(staging_root)
        _publish_exports([(staging_root, target_root)])
    finally:
        if staging_root.exists():
            shutil.rmtree(staging_root)




class FastStructure(Structure):
    """Structure subclass that uses a C++-accelerated parser for EXTXYZ IO."""
    @classmethod
    def read_multiple(cls, filename: str, max_workers: int | None = None, **kwargs):
        return super(FastStructure, cls).read_multiple_fast(
            filename,
            max_workers=max_workers,
            **kwargs,
        )

    @classmethod
    def iter_read_multiple(
        cls,
        filename: str,
        cancel_event=None,
        max_workers: int | None = None,
        **kwargs,
    ):
        if cancel_event is not None and getattr(cancel_event, "is_set", None) and cancel_event.is_set():
            return
        for structure in super(FastStructure, cls).read_multiple_fast(
            filename,
            max_workers=max_workers,
            cancel_event=cancel_event,
            **kwargs,
        ):
            if cancel_event is not None and getattr(cancel_event, "is_set", None) and cancel_event.is_set():
                return
            yield structure
