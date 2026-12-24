"""Formal multi-MLIP adapter boundary for validation workflows.

This module is pure Python with zero Qt dependencies. NEP is the built-in live
adapter; external potentials such as DeepMD and TACE register as offline
read-only adapters that participate in fixed-geometry protocols via verified
cached predictions while live-only protocols are gated by explicit
:class:`~NepTrainKit.core.validation.protocols.base.ModelCapabilities`.
"""

from __future__ import annotations

import inspect
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Protocol, runtime_checkable

import numpy as np

from .library import sha256_bytes
from .protocols.base import ModelCapabilities

_MAX_MANIFEST_BYTES = 1024 * 1024


def package_version(name: str) -> str:
    """Return the installed distribution version, or an empty string if absent."""
    try:
        return version(name)
    except PackageNotFoundError:
        return ""


@dataclass(frozen=True)
class ModelArtifactInfo:
    """Immutable metadata parsed from a model artifact snapshot."""

    model_type: str
    model_kind: str
    elements: tuple[str, ...]
    content_hash: str
    source_path: str = ""
    capabilities: ModelCapabilities | None = None

    def __post_init__(self) -> None:
        normalized_elements = tuple(str(symbol) for symbol in self.elements)
        object.__setattr__(self, "elements", normalized_elements)
        if self.capabilities is None:
            object.__setattr__(
                self,
                "capabilities",
                ModelCapabilities(
                    model_kind=self.model_kind,
                    elements=normalized_elements,
                    is_spin="spin" in self.model_kind.lower(),
                    model_type=self.model_type,
                ),
            )


@runtime_checkable
class ModelAdapter(Protocol):
    """Formal contract bridging one MLIP family to validation workflows."""

    model_type: str
    supports_live_inference: bool

    def inspect_bytes(self, data: bytes) -> ModelArtifactInfo: ...

    def find_model_files(self, path: str | Path) -> list[Path]: ...

    def capabilities_for_model(self, model_record: Mapping[str, Any]) -> ModelCapabilities: ...

    def create_predictor(self, model_path: Path, backend: str) -> Any: ...

    def cache_environment_fingerprint(self) -> dict[str, Any]: ...


def parse_nep_header(data: bytes) -> tuple[str, tuple[str, ...]]:
    """Return ``(model_kind, elements)`` from the header of a NEP ``nep.txt``."""
    line = data.split(b"\n", 1)[0].decode("utf-8", "replace").split()
    if not line or not line[0].startswith("nep"):
        raise ValueError("Not a NEP model file (the first line must start with 'nep').")
    try:
        count = int(line[1])
        elements = tuple(line[2 : 2 + count])
    except (IndexError, ValueError):
        raise ValueError("The NEP model header does not list its elements.") from None
    if len(elements) != count:
        raise ValueError("The NEP model header does not list its elements.")
    kind = line[0]
    if kind == "nep":
        for header_line in data[:4096].decode("utf-8", "replace").splitlines()[1:]:
            tokens = header_line.split()
            if tokens[:1] == ["model"] and len(tokens) == 2:
                kind = tokens[1]
                break
    return kind, elements


def _normalize_elements(raw: Any, model_type: str) -> tuple[str, ...]:
    if raw is None or isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        raise ValueError(f"{model_type} model metadata must declare a non-empty list of elements.")
    elements = tuple(str(item).strip() for item in raw if isinstance(item, str) and item.strip())
    if not elements or len(elements) != len(raw):
        raise ValueError(f"{model_type} model metadata must declare valid element symbols.")
    return elements


class NepModelAdapter:
    """Official built-in live adapter for NEP potentials."""

    model_type: str = "NEP"
    supports_live_inference: bool = True
    supports_live_energy: bool = True
    supports_live_descriptors: bool = True
    supports_relaxation: bool = False
    supports_reference_free_diagnostic: bool = True

    def inspect_bytes(self, data: bytes, *, source_path: str = "") -> ModelArtifactInfo:
        kind, elements = parse_nep_header(data)
        capabilities = self.capabilities_for_model(
            {
                "model_type": self.model_type,
                "model_kind": kind,
                "elements": elements,
            }
        )
        return ModelArtifactInfo(
            model_type=self.model_type,
            model_kind=kind,
            elements=elements,
            content_hash=sha256_bytes(data),
            source_path=str(source_path) if source_path else "",
            capabilities=capabilities,
        )

    def find_model_files(self, path: str | Path) -> list[Path]:
        """Recognise local TXT model headers; prefer a folder's valid nep.txt."""
        target = Path(path).expanduser()
        try:
            candidates = sorted(
                target.iterdir() if target.is_dir() else [target],
                key=lambda item: (item.name.lower() != "nep.txt", item.name.lower()),
            )
        except OSError:
            return []
        models: list[Path] = []
        for candidate in candidates:
            if candidate.suffix.lower() != ".txt" or not candidate.is_file():
                continue
            try:
                with candidate.open("rb") as handle:
                    _, elements = parse_nep_header(handle.readline(4096))
                if not elements:
                    continue
            except (OSError, ValueError):
                continue
            models.append(candidate.resolve())
            if candidate.name.lower() == "nep.txt":
                return models
        return models

    def capabilities_for_model(self, model_record: Mapping[str, Any]) -> ModelCapabilities:
        kind = str(model_record.get("model_kind") or "")
        elements = tuple(str(symbol) for symbol in (model_record.get("elements") or ()))
        kind_lower = kind.lower()
        is_spin = "spin" in kind_lower
        is_tensor_only = "dipole" in kind_lower or "polarizability" in kind_lower
        live_energy = not is_tensor_only
        return ModelCapabilities(
            model_kind=kind,
            elements=elements,
            is_spin=is_spin,
            supports_live_energy=live_energy,
            supports_live_descriptors=True,
            supports_relaxation=False,
            supports_reference_free_diagnostic=live_energy,
            model_type=self.model_type,
        )

    def create_predictor(self, model_path: Path, backend: str) -> Any:
        from NepTrainKit.core.calculator import NepCalculator

        return NepCalculator(model_path, backend=backend)

    def cache_environment_fingerprint(self) -> dict[str, Any]:
        return {"nep_adapters": package_version("nep-adapters")}


class OfflineModelAdapter:
    """Read-only adapter for external MLIPs evaluated from offline predictions."""

    supports_live_inference: bool = False
    supports_live_energy: bool = False
    supports_live_descriptors: bool = False
    supports_relaxation: bool = False
    supports_reference_free_diagnostic: bool = False

    def __init__(
        self,
        model_type: str,
        *,
        default_model_kind: str | None = None,
        file_suffixes: Sequence[str] = (".json",),
    ) -> None:
        cleaned = str(model_type).strip()
        if not cleaned:
            raise ValueError("OfflineModelAdapter requires a non-empty model_type.")
        self.model_type = cleaned
        self.default_model_kind = (default_model_kind or cleaned.lower()).strip()
        self.file_suffixes = tuple(str(suffix).lower() for suffix in file_suffixes)

    def inspect_bytes(
        self,
        data: bytes,
        *,
        source_path: str = "",
        elements: Sequence[str] | None = None,
        model_kind: str = "",
    ) -> ModelArtifactInfo:
        if not data:
            raise ValueError(f"{self.model_type} model file is empty.")
        payload = None
        stripped = data.lstrip()
        if stripped.startswith(b"{"):
            try:
                decoded = json.loads(data.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                decoded = None
            if isinstance(decoded, dict):
                payload = decoded
        if payload is not None and "model_type" in payload:
            declared = str(payload.get("model_type") or "").strip()
            if declared.upper() != self.model_type.upper():
                raise ValueError(
                    f"Model metadata declares type {declared!r}, expected {self.model_type!r}."
                )
            raw_elements = payload.get("elements") if "elements" in payload else payload.get("type_map")
            resolved_elements = _normalize_elements(
                raw_elements if raw_elements is not None else elements,
                self.model_type,
            )
            resolved_kind = str(
                payload.get("model_kind") or model_kind or self.default_model_kind
            ).strip()
            is_spin = bool(payload.get("is_spin", "spin" in resolved_kind.lower()))
            capabilities = self.capabilities_for_model(
                {
                    "model_type": self.model_type,
                    "model_kind": resolved_kind,
                    "elements": resolved_elements,
                    "is_spin": is_spin,
                }
            )
            return ModelArtifactInfo(
                model_type=self.model_type,
                model_kind=resolved_kind,
                elements=resolved_elements,
                content_hash=sha256_bytes(data),
                source_path=str(source_path) if source_path else "",
                capabilities=capabilities,
            )
        if elements is not None:
            resolved_elements = _normalize_elements(elements, self.model_type)
            resolved_kind = str(model_kind or self.default_model_kind).strip()
            capabilities = self.capabilities_for_model(
                {
                    "model_type": self.model_type,
                    "model_kind": resolved_kind,
                    "elements": resolved_elements,
                }
            )
            return ModelArtifactInfo(
                model_type=self.model_type,
                model_kind=resolved_kind,
                elements=resolved_elements,
                content_hash=sha256_bytes(data),
                source_path=str(source_path) if source_path else "",
                capabilities=capabilities,
            )
        raise ValueError(
            f"Not a self-describing {self.model_type} model manifest; supply a JSON manifest "
            "with 'model_type' and 'elements', or specify elements explicitly when capturing an "
            "offline artifact."
        )

    def find_model_files(self, path: str | Path) -> list[Path]:
        target = Path(path).expanduser()
        try:
            candidates = sorted(
                target.iterdir() if target.is_dir() else [target],
                key=lambda item: item.name.lower(),
            )
        except OSError:
            return []
        models: list[Path] = []
        for candidate in candidates:
            if not candidate.is_file():
                continue
            if self.file_suffixes and candidate.suffix.lower() not in self.file_suffixes:
                continue
            try:
                if candidate.stat().st_size > _MAX_MANIFEST_BYTES:
                    continue
                self.inspect_bytes(candidate.read_bytes(), source_path=str(candidate))
            except (OSError, ValueError):
                continue
            models.append(candidate.resolve())
        return models

    def capabilities_for_model(self, model_record: Mapping[str, Any]) -> ModelCapabilities:
        kind = str(model_record.get("model_kind") or self.default_model_kind)
        elements = tuple(str(symbol) for symbol in (model_record.get("elements") or ()))
        is_spin = bool(model_record.get("is_spin", "spin" in kind.lower()))
        return ModelCapabilities(
            model_kind=kind,
            elements=elements,
            is_spin=is_spin,
            supports_live_energy=False,
            supports_live_descriptors=False,
            supports_relaxation=False,
            supports_reference_free_diagnostic=False,
            model_type=self.model_type,
        )

    def create_predictor(self, model_path: Path, backend: str) -> Any:
        raise ValueError(
            f"{self.model_type} models only support offline prediction results and cannot run "
            "live inference locally. Import offline predictions for fixed-geometry validation instead."
        )

    def cache_environment_fingerprint(self) -> dict[str, Any]:
        return {
            "adapter": self.model_type,
            "inference_mode": "offline",
        }


def validate_offline_prediction(
    reference_frames: Sequence[Any],
    *,
    energy: Any,
    forces: Any,
    structure_virials: Any,
    mforces: Any = None,
    frames: Sequence[Any] | None = None,
    atom_counts: Sequence[int] | np.ndarray | None = None,
    positions: Any = None,
    cells: Any = None,
    coordinate_atol: float = 1e-6,
) -> SimpleNamespace:
    """Strictly validate offline MLIP predictions against sealed reference frames."""
    ref_list = list(reference_frames)
    if not ref_list:
        raise ValueError("Reference benchmark set contains no structures.")
    n_frames = len(ref_list)
    ref_counts = np.asarray([len(atoms) for atoms in ref_list], dtype=int)
    total_atoms = int(ref_counts.sum())
    if coordinate_atol < 0 or not np.isfinite(coordinate_atol):
        raise ValueError("coordinate_atol must be a finite non-negative number.")

    if frames is not None:
        pred_frames = list(frames)
        if len(pred_frames) != n_frames:
            raise ValueError(
                f"Offline prediction frame count mismatch: expected {n_frames}, got {len(pred_frames)}."
            )
        for index, (ref_atoms, pred_atoms) in enumerate(zip(ref_list, pred_frames)):
            if len(pred_atoms) != len(ref_atoms):
                raise ValueError(
                    f"Offline prediction atom count mismatch at frame {index}: "
                    f"expected {len(ref_atoms)}, got {len(pred_atoms)}."
                )
            if pred_atoms.get_chemical_symbols() != ref_atoms.get_chemical_symbols():
                raise ValueError(f"Offline prediction species order mismatch at frame {index}.")
            pred_pos = np.asarray(pred_atoms.get_positions(), dtype=np.float64)
            ref_pos = np.asarray(ref_atoms.get_positions(), dtype=np.float64)
            if pred_pos.shape != ref_pos.shape or not np.isfinite(pred_pos).all():
                raise ValueError(f"Offline prediction coordinates are invalid at frame {index}.")
            if not np.allclose(pred_pos, ref_pos, rtol=0.0, atol=coordinate_atol):
                raise ValueError(f"Offline prediction coordinates do not match reference frame {index}.")
            ref_pbc = np.asarray(ref_atoms.pbc, dtype=bool)
            pred_pbc = np.asarray(pred_atoms.pbc, dtype=bool)
            if not np.array_equal(pred_pbc, ref_pbc):
                raise ValueError(f"Offline prediction periodic boundary mismatch at frame {index}.")
            ref_cell = np.asarray(ref_atoms.cell.array, dtype=np.float64)
            pred_cell = np.asarray(pred_atoms.cell.array, dtype=np.float64)
            if not np.isfinite(pred_cell).all():
                raise ValueError(f"Offline prediction cell is non-finite at frame {index}.")
            if (np.any(ref_pbc) or np.any(ref_cell != 0) or np.any(pred_cell != 0)) and not np.allclose(
                pred_cell, ref_cell, rtol=0.0, atol=coordinate_atol
            ):
                raise ValueError(f"Offline prediction cell does not match reference frame {index}.")

    if atom_counts is not None:
        raw_counts = np.asarray(atom_counts)
        if raw_counts.ndim != 1 or raw_counts.shape != (n_frames,) or raw_counts.dtype.kind not in ("i", "u"):
            raise ValueError(
                f"Offline prediction atom_counts must be a 1D integer array of length {n_frames}."
            )
        if not np.array_equal(raw_counts.astype(int), ref_counts):
            raise ValueError(
                f"Offline prediction atom counts mismatch: expected {ref_counts.tolist()}, "
                f"got {raw_counts.tolist()}."
            )

    if positions is not None:
        ref_positions = [np.asarray(atoms.get_positions(), dtype=np.float64) for atoms in ref_list]
        if isinstance(positions, np.ndarray) and positions.ndim == 2:
            pos_arr = np.asarray(positions, dtype=np.float64)
            if pos_arr.shape != (total_atoms, 3) or not np.isfinite(pos_arr).all():
                raise ValueError(
                    f"Offline prediction positions must be finite with shape ({total_atoms}, 3)."
                )
            ref_flat = np.vstack(ref_positions)
            if not np.allclose(pos_arr, ref_flat, rtol=0.0, atol=coordinate_atol):
                raise ValueError("Offline prediction coordinates do not match reference structures.")
        else:
            pos_blocks = list(positions)
            if len(pos_blocks) != n_frames:
                raise ValueError(
                    f"Offline prediction positions frame count mismatch: expected {n_frames}, "
                    f"got {len(pos_blocks)}."
                )
            for index, (ref_pos, block) in enumerate(zip(ref_positions, pos_blocks)):
                try:
                    arr = np.asarray(block, dtype=np.float64)
                except (ValueError, TypeError) as exc:
                    raise ValueError(f"Offline prediction coordinates are invalid at frame {index}.") from exc
                if arr.shape != ref_pos.shape or not np.isfinite(arr).all():
                    raise ValueError(
                        f"Offline prediction coordinates at frame {index} must be finite with shape {ref_pos.shape}."
                    )
                if not np.allclose(arr, ref_pos, rtol=0.0, atol=coordinate_atol):
                    raise ValueError(f"Offline prediction coordinates do not match reference frame {index}.")

    if cells is not None:
        try:
            cells_arr = np.asarray(cells, dtype=np.float64)
        except (ValueError, TypeError) as exc:
            raise ValueError("Offline prediction cells must be numeric with shape (frames, 3, 3).") from exc
        if cells_arr.shape != (n_frames, 3, 3) or not np.isfinite(cells_arr).all():
            raise ValueError(
                f"Offline prediction cells must be finite with shape ({n_frames}, 3, 3)."
            )
        ref_cells = np.asarray([atoms.cell.array for atoms in ref_list], dtype=np.float64)
        if not np.allclose(cells_arr, ref_cells, rtol=0.0, atol=coordinate_atol):
            raise ValueError("Offline prediction cells do not match reference structures.")

    if energy is None:
        raise ValueError("Offline prediction requires total energies with shape (frames,).")
    if forces is None:
        raise ValueError("Offline prediction requires forces with shape (total_atoms, 3).")
    if structure_virials is None:
        raise ValueError("Offline prediction requires 9-component structure_virials with shape (frames, 9).")

    try:
        energy_arr = np.asarray(energy, dtype=np.float64)
    except (ValueError, TypeError) as exc:
        raise ValueError("Offline prediction energy must be a numeric array.") from exc
    if energy_arr.shape != (n_frames,) or not np.isfinite(energy_arr).all():
        raise ValueError(
            f"Offline prediction energy must be finite with shape ({n_frames},), got {energy_arr.shape}."
        )

    try:
        forces_arr = np.asarray(forces, dtype=np.float64)
    except (ValueError, TypeError) as exc:
        raise ValueError("Offline prediction forces must be a numeric array.") from exc
    if forces_arr.shape != (total_atoms, 3) or not np.isfinite(forces_arr).all():
        raise ValueError(
            f"Offline prediction forces must be finite with shape ({total_atoms}, 3), got {forces_arr.shape}."
        )

    try:
        virials_arr = np.asarray(structure_virials, dtype=np.float64)
    except (ValueError, TypeError) as exc:
        raise ValueError("Offline prediction structure_virials must be a numeric array.") from exc
    if virials_arr.shape == (n_frames, 3, 3):
        virials_arr = virials_arr.reshape(n_frames, 9)
    if virials_arr.shape != (n_frames, 9) or not np.isfinite(virials_arr).all():
        raise ValueError(
            f"Offline prediction structure_virials must be finite with shape ({n_frames}, 9) or "
            f"({n_frames}, 3, 3), got {virials_arr.shape}."
        )

    mforces_arr = None
    if mforces is not None:
        try:
            mforces_arr = np.asarray(mforces, dtype=np.float64)
        except (ValueError, TypeError) as exc:
            raise ValueError("Offline prediction mforces must be a numeric array.") from exc
        if mforces_arr.shape != (total_atoms, 3) or not np.isfinite(mforces_arr).all():
            raise ValueError(
                f"Offline prediction mforces must be finite with shape ({total_atoms}, 3), got {mforces_arr.shape}."
            )

    return SimpleNamespace(
        energy=energy_arr,
        forces=forces_arr,
        structure_virials=virials_arr,
        mforces=mforces_arr,
    )


# -- Adapter Registry ---------------------------------------------------------

_ADAPTER_REGISTRY: dict[str, ModelAdapter] = {}


def _normalize_adapter_key(model_type: str) -> str:
    key = str(model_type or "").strip().upper()
    if not key:
        raise ValueError("A non-empty model_type is required.")
    return key


def register_model_adapter(adapter: ModelAdapter, *, replace: bool = True) -> ModelAdapter:
    """Register a :class:`ModelAdapter` keyed case-insensitively by ``model_type``."""
    if not isinstance(adapter, ModelAdapter):
        raise TypeError("Adapter does not satisfy the ModelAdapter protocol.")
    key = _normalize_adapter_key(adapter.model_type)
    if not replace and key in _ADAPTER_REGISTRY:
        raise ValueError(f"Model adapter already registered: {adapter.model_type}")
    _ADAPTER_REGISTRY[key] = adapter
    return adapter


def unregister_model_adapter(model_type: str) -> ModelAdapter | None:
    """Remove a registered adapter by ``model_type`` and return it if present."""
    key = _normalize_adapter_key(model_type)
    return _ADAPTER_REGISTRY.pop(key, None)


def get_model_adapter(model_type: str) -> ModelAdapter:
    """Return the registered adapter for ``model_type`` (case-insensitive)."""
    key = _normalize_adapter_key(model_type)
    try:
        return _ADAPTER_REGISTRY[key]
    except KeyError:
        raise ValueError(f"Unsupported model type: {model_type}") from None


def list_model_adapters() -> tuple[ModelAdapter, ...]:
    """Return all registered adapters in deterministic registration order."""
    return tuple(_ADAPTER_REGISTRY.values())


def _call_inspect_bytes(
    adapter: ModelAdapter,
    data: bytes,
    *,
    source_path: str = "",
    elements: Sequence[str] | None = None,
    model_kind: str = "",
) -> ModelArtifactInfo:
    sig = inspect.signature(adapter.inspect_bytes)
    params = sig.parameters
    accepts_varkw = any(param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values())
    kwargs: dict[str, Any] = {}
    if source_path and (accepts_varkw or "source_path" in params):
        kwargs["source_path"] = str(source_path)
    if elements is not None and (accepts_varkw or "elements" in params):
        kwargs["elements"] = tuple(elements)
    if model_kind and (accepts_varkw or "model_kind" in params):
        kwargs["model_kind"] = str(model_kind)
    info = adapter.inspect_bytes(data, **kwargs)
    if not isinstance(info, ModelArtifactInfo):
        raise TypeError(f"{type(adapter).__name__}.inspect_bytes must return ModelArtifactInfo.")
    if source_path and not info.source_path:
        info = replace(info, source_path=str(source_path))
    return info


def inspect_model_bytes(
    data: bytes,
    *,
    model_type: str | None = None,
    source_path: str = "",
    elements: Sequence[str] | None = None,
    model_kind: str = "",
) -> ModelArtifactInfo:
    """Inspect model bytes with an explicit or auto-detected registered adapter."""
    if model_type is not None:
        adapter = get_model_adapter(model_type)
        return _call_inspect_bytes(
            adapter,
            data,
            source_path=source_path,
            elements=elements,
            model_kind=model_kind,
        )
    errors: list[tuple[str, Exception]] = []
    for adapter in list_model_adapters():
        try:
            return _call_inspect_bytes(
                adapter,
                data,
                source_path=source_path,
                elements=elements,
                model_kind=model_kind,
            )
        except ValueError as exc:
            errors.append((adapter.model_type.upper(), exc))
    # Preserve specific NEP header errors when bytes appear to target NEP.
    first_token = data.split(b"\n", 1)[0].decode("utf-8", "replace").split()[:1]
    if first_token and first_token[0].startswith("nep"):
        for adapter_key, exc in errors:
            if adapter_key == "NEP":
                raise exc
    raise ValueError("Not a recognised model file for any registered adapter.")


def find_supported_model_files(
    path: str | Path,
    *,
    model_type: str | None = None,
) -> list[Path]:
    """Discover local model files recognized by registered adapters."""
    if model_type is not None:
        return list(get_model_adapter(model_type).find_model_files(path))
    found: list[Path] = []
    seen: set[Path] = set()
    for adapter in list_model_adapters():
        for item in adapter.find_model_files(path):
            resolved = Path(item).resolve()
            if resolved not in seen:
                seen.add(resolved)
                found.append(resolved)
    return found


# Built-in adapters: NEP is the official live implementation; DeepMD and TACE
# are registered as offline read-only adapters.
register_model_adapter(NepModelAdapter())
register_model_adapter(OfflineModelAdapter("DeepMD"))
register_model_adapter(OfflineModelAdapter("TACE"))

__all__ = [
    "ModelAdapter",
    "ModelArtifactInfo",
    "NepModelAdapter",
    "OfflineModelAdapter",
    "find_supported_model_files",
    "get_model_adapter",
    "inspect_model_bytes",
    "list_model_adapters",
    "package_version",
    "parse_nep_header",
    "register_model_adapter",
    "unregister_model_adapter",
    "validate_offline_prediction",
]
