"""Persistent, versioned cache for expensive structure-evidence inventories."""
from __future__ import annotations

import gzip
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Any

from loguru import logger

from .result import (
    ChemMagCouplingBin,
    ChemicalSroInventory,
    ChemicalSroPair,
    CompositionChemicalSroEvidence,
    CompositionMagneticEvidence,
    CompositionPhaseEvidence,
    ElementMagneticEvidence,
    ElementMagneticSummary,
    ElementPairMagneticEvidence,
    ElementPairMagneticSummary,
    MagneticInventory,
    MagneticSroPair,
    PhaseInventory,
    StructureChemicalSroEvidence,
    StructureMagneticEvidence,
    StructurePhaseEvidence,
)

EVIDENCE_CACHE_FORMAT_VERSION = 1
_LEGACY_CACHE_DIRECTORY = ".neptrainkit-cache"
PHYSICS_SAMPLING_CACHE_KIND = "phase-sampling"


def _jsonable(value: Any) -> Any:
    if is_dataclass(value):
        return {field.name: _jsonable(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, tuple):
        return [_jsonable(item) for item in value]
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    return value


def _without_structures(value: Any) -> dict[str, Any]:
    return {
        field.name: _jsonable(getattr(value, field.name))
        for field in fields(value)
        if field.name != "structures"
    }


def _pairs(value: Any, second_type: type = float) -> tuple[tuple[Any, Any], ...]:
    return tuple((item[0], second_type(item[1])) for item in value)


def _phase_structure(payload: dict[str, Any]) -> StructurePhaseEvidence:
    return StructurePhaseEvidence(
        source_index=int(payload["source_index"]),
        atom_count=int(payload["atom_count"]),
        phase_label=str(payload["phase_label"]),
        confidence_state=str(payload["confidence_state"]),
        local_phase_fractions=_pairs(payload["local_phase_fractions"]),
    )


def _phase_point(
    payload: dict[str, Any],
    structures: tuple[StructurePhaseEvidence, ...],
) -> CompositionPhaseEvidence:
    return CompositionPhaseEvidence(
        reduced_counts=tuple(int(value) for value in payload["reduced_counts"]),
        source_structure_count=int(payload["source_structure_count"]),
        analyzed_structure_count=int(payload["analyzed_structure_count"]),
        analyzed_atom_count=int(payload["analyzed_atom_count"]),
        local_phase_fractions=_pairs(payload["local_phase_fractions"]),
        structure_phase_fractions=_pairs(payload["structure_phase_fractions"]),
        confidence_counts=_pairs(payload["confidence_counts"], int),
        confirmed_candidates=_pairs(payload.get("confirmed_candidates", ()), int),
        structures=structures,
    )


def _element_evidence(payload: dict[str, Any]) -> ElementMagneticEvidence:
    return ElementMagneticEvidence(
        element=str(payload["element"]),
        atom_count=int(payload["atom_count"]),
        spin_atom_count=int(payload["spin_atom_count"]),
        order_label=str(payload["order_label"]),
        mean_moment=float(payload["mean_moment"]),
        net_moment_ratio=float(payload["net_moment_ratio"]),
        collinearity=float(payload["collinearity"]),
        intra_element_correlation=float(payload["intra_element_correlation"]),
        intra_element_pair_count=int(payload["intra_element_pair_count"]),
        q_peak_strength=float(payload["q_peak_strength"]),
        q_vector=tuple(int(value) for value in payload["q_vector"]),
    )


def _element_pair_evidence(payload: dict[str, Any]) -> ElementPairMagneticEvidence:
    return ElementPairMagneticEvidence(
        element_a=str(payload["element_a"]),
        element_b=str(payload["element_b"]),
        pair_count=int(payload["pair_count"]),
        correlation=float(payload["correlation"]),
        coupling_label=str(payload["coupling_label"]),
    )


def _element_summary(payload: dict[str, Any]) -> ElementMagneticSummary:
    return ElementMagneticSummary(
        element=str(payload["element"]),
        structure_count=int(payload["structure_count"]),
        order_fractions=_pairs(payload["order_fractions"]),
        mean_moment=float(payload["mean_moment"]),
        mean_net_moment_ratio=float(payload["mean_net_moment_ratio"]),
        mean_collinearity=float(payload["mean_collinearity"]),
        mean_intra_element_correlation=float(
            payload["mean_intra_element_correlation"]
        ),
        mean_q_peak_strength=float(payload["mean_q_peak_strength"]),
    )


def _element_pair_summary(payload: dict[str, Any]) -> ElementPairMagneticSummary:
    return ElementPairMagneticSummary(
        element_a=str(payload["element_a"]),
        element_b=str(payload["element_b"]),
        structure_count=int(payload["structure_count"]),
        coupling_fractions=_pairs(payload["coupling_fractions"]),
        mean_correlation=float(payload["mean_correlation"]),
    )


def _chemical_sro_pair(payload: dict[str, Any]) -> ChemicalSroPair:
    return ChemicalSroPair(
        shell=int(payload["shell"]),
        element_a=str(payload["element_a"]),
        element_b=str(payload["element_b"]),
        center_count=int(payload["center_count"]),
        mean_coordination=float(payload["mean_coordination"]),
        contact_count=int(payload["contact_count"]),
        pair_probability=float(payload["pair_probability"]),
        concentration_b=float(payload["concentration_b"]),
        alpha=float(payload["alpha"]),
        mean_distance=float(payload.get("mean_distance", 0.0)),
    )


def _magnetic_sro_pair(payload: dict[str, Any]) -> MagneticSroPair:
    return MagneticSroPair(
        shell=int(payload["shell"]),
        element_a=str(payload["element_a"]),
        element_b=str(payload["element_b"]),
        pair_count=int(payload["pair_count"]),
        correlation=float(payload["correlation"]),
        parallel_fraction=float(payload["parallel_fraction"]),
        antiparallel_fraction=float(payload["antiparallel_fraction"]),
        mean_chirality=float(payload["mean_chirality"]),
        coupling_label=str(payload["coupling_label"]),
    )


def _chem_mag_coupling_bin(payload: dict[str, Any]) -> ChemMagCouplingBin:
    return ChemMagCouplingBin(
        element=str(payload["element"]),
        unlike_neighbor_count=int(payload["unlike_neighbor_count"]),
        dominant_ligand=str(payload.get("dominant_ligand", "")),
        atom_count=int(payload["atom_count"]),
        mean_coordination=float(payload["mean_coordination"]),
        mean_moment=float(payload["mean_moment"]),
        moment_std=float(payload["moment_std"]),
        mean_local_correlation=float(payload["mean_local_correlation"]),
        local_pair_count=int(payload.get("local_pair_count", 0)),
    )


def _magnetic_structure(payload: dict[str, Any]) -> StructureMagneticEvidence:
    return StructureMagneticEvidence(
        source_index=int(payload["source_index"]),
        atom_count=int(payload["atom_count"]),
        spin_atom_count=int(payload["spin_atom_count"]),
        order_label=str(payload["order_label"]),
        confidence_state=str(payload["confidence_state"]),
        mean_moment=float(payload["mean_moment"]),
        moment_std=float(payload["moment_std"]),
        net_moment_ratio=float(payload["net_moment_ratio"]),
        collinearity=float(payload["collinearity"]),
        coplanarity=float(payload["coplanarity"]),
        neighbor_correlation=float(payload["neighbor_correlation"]),
        neighbor_abs_correlation=float(payload["neighbor_abs_correlation"]),
        parallel_fraction=float(payload["parallel_fraction"]),
        antiparallel_fraction=float(payload["antiparallel_fraction"]),
        q_peak_strength=float(payload["q_peak_strength"]),
        q_vector=tuple(int(value) for value in payload["q_vector"]),
        element_evidence=tuple(
            _element_evidence(item) for item in payload.get("element_evidence", ())
        ),
        element_pair_evidence=tuple(
            _element_pair_evidence(item)
            for item in payload.get("element_pair_evidence", ())
        ),
        order_subtype=str(payload.get("order_subtype", "")),
        shell_chemical_pairs=tuple(
            _chemical_sro_pair(item)
            for item in payload.get("shell_chemical_pairs", ())
        ),
        shell_magnetic_pairs=tuple(
            _magnetic_sro_pair(item)
            for item in payload.get("shell_magnetic_pairs", ())
        ),
        chem_mag_coupling=tuple(
            _chem_mag_coupling_bin(item)
            for item in payload.get("chem_mag_coupling", ())
        ),
    )


def _chemical_sro_structure(payload: dict[str, Any]) -> StructureChemicalSroEvidence:
    return StructureChemicalSroEvidence(
        source_index=int(payload["source_index"]),
        atom_count=int(payload["atom_count"]),
        elements=tuple(str(item) for item in payload.get("elements", ())),
        shell_chemical_pairs=tuple(
            _chemical_sro_pair(item)
            for item in payload.get("shell_chemical_pairs", ())
        ),
    )


def _chemical_sro_point(
    payload: dict[str, Any],
    structures: tuple[StructureChemicalSroEvidence, ...],
) -> CompositionChemicalSroEvidence:
    return CompositionChemicalSroEvidence(
        reduced_counts=tuple(int(value) for value in payload["reduced_counts"]),
        source_structure_count=int(payload["source_structure_count"]),
        analyzed_structure_count=int(payload["analyzed_structure_count"]),
        skipped_single_element_count=int(payload["skipped_single_element_count"]),
        shell_chemical_pairs=tuple(
            _chemical_sro_pair(item)
            for item in payload.get("shell_chemical_pairs", ())
        ),
        structures=structures,
    )


def _magnetic_point(
    payload: dict[str, Any],
    structures: tuple[StructureMagneticEvidence, ...],
) -> CompositionMagneticEvidence:
    return CompositionMagneticEvidence(
        reduced_counts=tuple(int(value) for value in payload["reduced_counts"]),
        source_structure_count=int(payload["source_structure_count"]),
        analyzed_structure_count=int(payload["analyzed_structure_count"]),
        missing_spin_count=int(payload["missing_spin_count"]),
        order_fractions=_pairs(payload["order_fractions"]),
        confidence_counts=_pairs(payload["confidence_counts"], int),
        mean_net_moment_ratio=float(payload["mean_net_moment_ratio"]),
        mean_collinearity=float(payload["mean_collinearity"]),
        mean_q_peak_strength=float(payload["mean_q_peak_strength"]),
        element_summaries=tuple(
            _element_summary(item) for item in payload.get("element_summaries", ())
        ),
        element_pair_summaries=tuple(
            _element_pair_summary(item)
            for item in payload.get("element_pair_summaries", ())
        ),
        structures=structures,
        shell_chemical_pairs=tuple(
            _chemical_sro_pair(item)
            for item in payload.get("shell_chemical_pairs", ())
        ),
        shell_magnetic_pairs=tuple(
            _magnetic_sro_pair(item)
            for item in payload.get("shell_magnetic_pairs", ())
        ),
        chem_mag_coupling=tuple(
            _chem_mag_coupling_bin(item)
            for item in payload.get("chem_mag_coupling", ())
        ),
    )


class TrainingSetEvidenceCache:
    """Stream large audit inventories to a safe JSONL+gzip cache."""

    def __init__(
        self,
        output_directory: Path,
        dataset_name: str,
        dataset_fingerprint: str,
        scope_fingerprint: str,
        *,
        geometry_fingerprint: str = "",
    ) -> None:
        safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", dataset_name).strip("._")
        self.directory = Path(output_directory)
        self._legacy_directory = self.directory / _LEGACY_CACHE_DIRECTORY
        self.dataset_name = safe_name or "dataset"
        self.dataset_fingerprint = dataset_fingerprint
        self.scope_fingerprint = scope_fingerprint
        self.geometry_fingerprint = str(geometry_fingerprint or "")

    @classmethod
    def _resolve_geometry_fingerprint(cls, result_data: Any) -> str:
        structure = getattr(result_data, "structure", None)
        if structure is None:
            return ""
        geom_cache = getattr(structure, "_geometry_cache", None)
        fp_fn = getattr(geom_cache, "full_geometry_fingerprint", None)
        if callable(fp_fn):
            try:
                return str(fp_fn() or "")
            except Exception:
                return ""
        return ""

    @classmethod
    def from_result_data(
        cls,
        result_data: Any,
        audit_result: Any,
    ) -> TrainingSetEvidenceCache | None:
        fingerprints = getattr(audit_result, "fingerprints", None)
        dataset_fingerprint = str(getattr(fingerprints, "dataset", "") or "")
        scope_fingerprint = str(getattr(fingerprints, "scope", "") or "")
        return cls.from_fingerprints(
            result_data,
            dataset_fingerprint=dataset_fingerprint,
            scope_fingerprint=scope_fingerprint,
            geometry_fingerprint=cls._resolve_geometry_fingerprint(result_data),
        )

    @classmethod
    def from_fingerprints(
        cls,
        result_data: Any,
        *,
        dataset_fingerprint: str,
        scope_fingerprint: str,
        geometry_fingerprint: str = "",
    ) -> TrainingSetEvidenceCache | None:
        """Resolve the persistent evidence cache for an explicit data scope."""
        dataset_fingerprint = str(dataset_fingerprint or "")
        scope_fingerprint = str(scope_fingerprint or "")
        if not dataset_fingerprint or not scope_fingerprint:
            return None
        cache_enabled = getattr(result_data, "cache_outputs_enabled", None)
        if callable(cache_enabled) and not cache_enabled():
            return None
        descriptor_path = getattr(result_data, "descriptor_path", None)
        dataset_path = getattr(result_data, "data_xyz_path", None)
        if descriptor_path is None or dataset_path is None:
            return None
        return cls(
            Path(descriptor_path).parent,
            Path(dataset_path).stem,
            dataset_fingerprint,
            scope_fingerprint,
            geometry_fingerprint=geometry_fingerprint,
        )

    def _path(self, kind: str) -> Path:
        scope_tag = self.scope_fingerprint[:16]
        return self.directory / f"{self.dataset_name}.{scope_tag}.{kind}.jsonl.gz"

    def _structure_store_path(self, kind: str) -> Path:
        identity = self.geometry_fingerprint or self.dataset_fingerprint
        identity_tag = identity[:16]
        return self.directory / f"{self.dataset_name}.{identity_tag}.structures.{kind}.jsonl.gz"

    def _load_path(self, kind: str) -> Path:
        path = self._path(kind)
        if path.is_file():
            return path
        legacy_path = self._legacy_directory / path.name
        return legacy_path if legacy_path.is_file() else path

    def _promote_legacy_path(self, path: Path, kind: str) -> None:
        target = self._path(kind)
        if path == target or target.exists():
            return
        try:
            path.replace(target)
        except OSError as error:
            logger.warning(
                "Could not move legacy {} evidence cache {} to {}: {}",
                kind,
                path,
                target,
                error,
            )
            return
        try:
            self._legacy_directory.rmdir()
        except OSError:
            pass

    def _header(self, kind: str, inventory: Any) -> dict[str, Any]:
        header = {
            "format_version": EVIDENCE_CACHE_FORMAT_VERSION,
            "kind": kind,
            "dataset_fingerprint": self.dataset_fingerprint,
            "scope_fingerprint": self.scope_fingerprint,
            "schema_version": inventory.schema_version,
            "method_id": inventory.method_id,
            "analysis_strategy": inventory.analysis_strategy,
            "source_structure_count": inventory.source_structure_count,
            "analyzed_structure_count": inventory.analyzed_structure_count,
            "composition_point_count": len(inventory.composition_points),
        }
        if self.geometry_fingerprint:
            header["geometry_fingerprint"] = self.geometry_fingerprint
        if kind == "phase":
            header.update(
                {
                    "reference_bank_id": inventory.reference_bank_id,
                    "analyzed_atom_count": inventory.analyzed_atom_count,
                }
            )
        elif kind == "chemical_sro":
            header["skipped_single_element_count"] = (
                inventory.skipped_single_element_count
            )
        else:
            header["missing_spin_count"] = inventory.missing_spin_count
        return header

    def _matches(self, header: dict[str, Any], kind: str) -> bool:
        return (
            header.get("format_version") == EVIDENCE_CACHE_FORMAT_VERSION
            and header.get("kind") == kind
            and header.get("dataset_fingerprint") == self.dataset_fingerprint
            and header.get("scope_fingerprint") == self.scope_fingerprint
        )

    def _matches_dataset_identity(self, header: dict[str, Any]) -> bool:
        if header.get("dataset_fingerprint") == self.dataset_fingerprint:
            return True
        if (
            self.geometry_fingerprint
            and header.get("geometry_fingerprint") == self.geometry_fingerprint
        ):
            return True
        return False

    @staticmethod
    def _read_line(handle: Any) -> dict[str, Any]:
        line = handle.readline()
        if not line:
            raise EOFError("The evidence cache ended before all records were read.")
        payload = json.loads(line)
        if not isinstance(payload, dict):
            raise TypeError("An evidence cache record must be a JSON object.")
        return payload

    @staticmethod
    def _write_line(handle: Any, payload: dict[str, Any]) -> None:
        handle.write(
            json.dumps(
                payload,
                ensure_ascii=False,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
        )
        handle.write(b"\n")

    def load_phase(
        self,
        *,
        schema_version: str,
        method_id: str,
        reference_bank_id: str,
        analysis_strategy: str,
    ) -> PhaseInventory | None:
        path = self._load_path("phase")
        if not path.is_file():
            return None
        try:
            with gzip.open(path, "rb") as handle:
                header = self._read_line(handle)
                if not self._matches(header, "phase") or (
                    header.get("schema_version"),
                    header.get("method_id"),
                    header.get("reference_bank_id"),
                    header.get("analysis_strategy"),
                ) != (
                    schema_version,
                    method_id,
                    reference_bank_id,
                    analysis_strategy,
                ):
                    return None
                points = []
                for _ in range(int(header["composition_point_count"])):
                    record = self._read_line(handle)
                    structure_count = int(record["structure_record_count"])
                    structures = tuple(
                        _phase_structure(self._read_line(handle))
                        for _ in range(structure_count)
                    )
                    points.append(_phase_point(record["point"], structures))
                if handle.readline().strip():
                    raise ValueError("The evidence cache contains unexpected trailing records.")
            inventory = PhaseInventory(
                schema_version=str(header["schema_version"]),
                method_id=str(header["method_id"]),
                reference_bank_id=str(header["reference_bank_id"]),
                analysis_strategy=str(header["analysis_strategy"]),
                source_structure_count=int(header["source_structure_count"]),
                analyzed_structure_count=int(header["analyzed_structure_count"]),
                analyzed_atom_count=int(header["analyzed_atom_count"]),
                composition_points=tuple(points),
            )
            if (
                inventory.analyzed_structure_count
                != sum(point.analyzed_structure_count for point in points)
            ):
                raise ValueError("The phase cache structure count is inconsistent.")
            self._promote_legacy_path(path, "phase")
            logger.info("Loaded phase evidence cache: {}", self._path("phase"))
            return inventory
        except (EOFError, OSError, TypeError, ValueError, KeyError, json.JSONDecodeError) as error:
            logger.warning("Ignoring invalid phase evidence cache {}: {}", path, error)
            return None

    def load_magnetic(
        self,
        *,
        schema_version: str,
        method_id: str,
        analysis_strategy: str,
    ) -> MagneticInventory | None:
        path = self._load_path("magnetic")
        if not path.is_file():
            return None
        try:
            with gzip.open(path, "rb") as handle:
                header = self._read_line(handle)
                if not self._matches(header, "magnetic") or (
                    header.get("schema_version"),
                    header.get("method_id"),
                    header.get("analysis_strategy"),
                ) != (schema_version, method_id, analysis_strategy):
                    return None
                points = []
                for _ in range(int(header["composition_point_count"])):
                    record = self._read_line(handle)
                    structure_count = int(record["structure_record_count"])
                    structures = tuple(
                        _magnetic_structure(self._read_line(handle))
                        for _ in range(structure_count)
                    )
                    points.append(_magnetic_point(record["point"], structures))
                if handle.readline().strip():
                    raise ValueError("The evidence cache contains unexpected trailing records.")
            inventory = MagneticInventory(
                schema_version=str(header["schema_version"]),
                method_id=str(header["method_id"]),
                analysis_strategy=str(header["analysis_strategy"]),
                source_structure_count=int(header["source_structure_count"]),
                analyzed_structure_count=int(header["analyzed_structure_count"]),
                missing_spin_count=int(header["missing_spin_count"]),
                composition_points=tuple(points),
            )
            if (
                inventory.analyzed_structure_count
                != sum(point.analyzed_structure_count for point in points)
            ):
                raise ValueError("The magnetic cache structure count is inconsistent.")
            self._promote_legacy_path(path, "magnetic")
            logger.info("Loaded magnetic evidence cache: {}", self._path("magnetic"))
            return inventory
        except (EOFError, OSError, TypeError, ValueError, KeyError, json.JSONDecodeError) as error:
            logger.warning("Ignoring invalid magnetic evidence cache {}: {}", path, error)
            return None

    def load_chemical_sro(
        self,
        *,
        schema_version: str,
        method_id: str,
        analysis_strategy: str,
    ) -> ChemicalSroInventory | None:
        path = self._load_path("chemical_sro")
        if not path.is_file():
            return None
        try:
            with gzip.open(path, "rb") as handle:
                header = self._read_line(handle)
                if not self._matches(header, "chemical_sro") or (
                    header.get("schema_version"),
                    header.get("method_id"),
                    header.get("analysis_strategy"),
                ) != (schema_version, method_id, analysis_strategy):
                    return None
                points = []
                for _ in range(int(header["composition_point_count"])):
                    record = self._read_line(handle)
                    structure_count = int(record["structure_record_count"])
                    structures = tuple(
                        _chemical_sro_structure(self._read_line(handle))
                        for _ in range(structure_count)
                    )
                    points.append(_chemical_sro_point(record["point"], structures))
                if handle.readline().strip():
                    raise ValueError("The evidence cache contains unexpected trailing records.")
            inventory = ChemicalSroInventory(
                schema_version=str(header["schema_version"]),
                method_id=str(header["method_id"]),
                analysis_strategy=str(header["analysis_strategy"]),
                source_structure_count=int(header["source_structure_count"]),
                analyzed_structure_count=int(header["analyzed_structure_count"]),
                skipped_single_element_count=int(header["skipped_single_element_count"]),
                composition_points=tuple(points),
            )
            if (
                inventory.analyzed_structure_count
                != sum(point.analyzed_structure_count for point in points)
            ):
                raise ValueError("The chemical SRO cache structure count is inconsistent.")
            self._promote_legacy_path(path, "chemical_sro")
            logger.info("Loaded chemical SRO evidence cache: {}", self._path("chemical_sro"))
            return inventory
        except (EOFError, OSError, TypeError, ValueError, KeyError, json.JSONDecodeError) as error:
            logger.warning("Ignoring invalid chemical SRO evidence cache {}: {}", path, error)
            return None

    def load_sampling_partitions(
        self,
        *,
        identity: dict[str, Any],
    ) -> tuple[dict[str, Any], ...] | None:
        """Load optional per-structure physical partitions for FPS reuse."""
        path = self._load_path(PHYSICS_SAMPLING_CACHE_KIND)
        if not path.is_file():
            return None
        try:
            with gzip.open(path, "rb") as handle:
                header = self._read_line(handle)
                if not self._matches(header, PHYSICS_SAMPLING_CACHE_KIND):
                    return None
                if any(header.get(key) != value for key, value in identity.items()):
                    return None
                records = tuple(
                    self._read_line(handle)
                    for _ in range(int(header["assignment_count"]))
                )
                if handle.readline().strip():
                    raise ValueError(
                        "The phase-sampling cache contains unexpected trailing records."
                    )
            self._promote_legacy_path(path, PHYSICS_SAMPLING_CACHE_KIND)
            logger.info(
                "Loaded phase-sampling cache: {}",
                self._path(PHYSICS_SAMPLING_CACHE_KIND),
            )
            return records
        except (
            EOFError,
            OSError,
            TypeError,
            ValueError,
            KeyError,
            json.JSONDecodeError,
        ) as error:
            logger.warning(
                "Ignoring invalid phase-sampling cache {}: {}",
                path,
                error,
            )
            return None

    def _save(self, kind: str, inventory: Any) -> bool:
        path = self._path(kind)
        temporary = path.with_name(f"{path.name}.tmp")
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            with gzip.open(temporary, "wb", compresslevel=6) as handle:
                self._write_line(handle, self._header(kind, inventory))
                for point in inventory.composition_points:
                    self._write_line(
                        handle,
                        {
                            "point": _without_structures(point),
                            "structure_record_count": len(point.structures),
                        },
                    )
                    for structure in point.structures:
                        self._write_line(handle, _jsonable(structure))
            temporary.replace(path)
            logger.info("Saved {} evidence cache: {}", kind, path)
            return True
        except (OSError, TypeError, ValueError) as error:
            logger.warning("Could not write {} evidence cache {}: {}", kind, path, error)
            return False
        finally:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass

    def save_phase(self, inventory: PhaseInventory) -> bool:
        return self._save("phase", inventory)

    def save_magnetic(self, inventory: MagneticInventory) -> bool:
        return self._save("magnetic", inventory)

    def save_chemical_sro(self, inventory: ChemicalSroInventory) -> bool:
        return self._save("chemical_sro", inventory)

    def _structure_parser(self, kind: str):
        return {
            "phase": _phase_structure,
            "magnetic": _magnetic_structure,
            "chemical_sro": _chemical_sro_structure,
        }[kind]

    def _read_structure_store_entries(
        self,
        kind: str,
        version: dict[str, str],
    ) -> dict[int, tuple[Any, str | None]]:
        path = self._structure_store_path(kind)
        if not path.is_file():
            return {}
        parser = self._structure_parser(kind)
        store_kind = f"{kind}_structures"
        try:
            with gzip.open(path, "rb") as handle:
                header = self._read_line(handle)
                if (
                    header.get("format_version") != EVIDENCE_CACHE_FORMAT_VERSION
                    or header.get("kind") != store_kind
                    or not self._matches_dataset_identity(header)
                    or any(header.get(k) != v for k, v in version.items())
                ):
                    return {}
                count = int(header["record_count"])
                entries: dict[int, tuple[Any, str | None]] = {}
                for _ in range(count):
                    row = self._read_line(handle)
                    if "structure" in row and isinstance(row["structure"], dict):
                        evidence = parser(row["structure"])
                        digest = row.get("spin_digest")
                        entries[int(evidence.source_index)] = (
                            evidence,
                            str(digest) if digest is not None else None,
                        )
                    else:
                        evidence = parser(row)
                        entries[int(evidence.source_index)] = (evidence, None)
                if handle.readline().strip():
                    raise ValueError("The structure evidence cache contains unexpected trailing records.")
            return entries
        except (EOFError, OSError, TypeError, ValueError, KeyError, json.JSONDecodeError) as error:
            logger.warning("Ignoring invalid {} structure cache {}: {}", kind, path, error)
            return {}

    def _save_structure_store(
        self,
        kind: str,
        structures: Sequence[Any],
        version: dict[str, str],
        *,
        spin_digests: Mapping[int, str] | None = None,
    ) -> bool:
        if not structures:
            return True
        path = self._structure_store_path(kind)
        temporary = path.with_name(f"{path.name}.tmp")
        merged = self._read_structure_store_entries(kind, version)
        for item in structures:
            idx = int(item.source_index)
            digest = (
                str(spin_digests[idx])
                if spin_digests is not None and idx in spin_digests
                else None
            )
            merged[idx] = (item, digest)
        header: dict[str, Any] = {
            "format_version": EVIDENCE_CACHE_FORMAT_VERSION,
            "kind": f"{kind}_structures",
            "dataset_fingerprint": self.dataset_fingerprint,
            "record_count": len(merged),
            **version,
        }
        if self.geometry_fingerprint:
            header["geometry_fingerprint"] = self.geometry_fingerprint
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            with gzip.open(temporary, "wb", compresslevel=6) as handle:
                self._write_line(handle, header)
                for source_index in sorted(merged):
                    evidence, digest = merged[source_index]
                    if kind == "magnetic":
                        payload: dict[str, Any] = {"structure": _jsonable(evidence)}
                        if digest is not None:
                            payload["spin_digest"] = digest
                        self._write_line(handle, payload)
                    else:
                        self._write_line(handle, _jsonable(evidence))
            temporary.replace(path)
            logger.info("Saved {} structure evidence cache: {}", kind, path)
            return True
        except (OSError, TypeError, ValueError) as error:
            logger.warning("Could not write {} structure cache {}: {}", kind, path, error)
            return False
        finally:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass

    def _load_structures(
        self,
        kind: str,
        version: dict[str, str],
        *,
        source_indices: Sequence[int] | None = None,
        spin_digests: Mapping[int, str] | None = None,
    ) -> dict[int, Any]:
        requested = (
            {int(index) for index in source_indices}
            if source_indices is not None
            else None
        )
        results: dict[int, Any] = {}
        store_entries = self._read_structure_store_entries(kind, version)
        for source_index, (evidence, stored_digest) in store_entries.items():
            if requested is not None and source_index not in requested:
                continue
            if kind == "magnetic" and spin_digests is not None:
                live_digest = spin_digests.get(source_index, "")
                if not live_digest or stored_digest != live_digest:
                    continue
            results[source_index] = evidence

        if requested is not None and len(results) >= len(requested):
            return results

        if not self.directory.is_dir():
            return results

        parser = self._structure_parser(kind)
        pattern = f"{self.dataset_name}.*.{kind}.jsonl.gz"
        for candidate in sorted(self.directory.glob(pattern)):
            if ".structures." in candidate.name:
                continue
            try:
                with gzip.open(candidate, "rb") as handle:
                    header = self._read_line(handle)
                    if (
                        header.get("format_version") != EVIDENCE_CACHE_FORMAT_VERSION
                        or header.get("kind") != kind
                        or any(header.get(k) != v for k, v in version.items())
                    ):
                        continue
                    exact_dataset = (
                        header.get("dataset_fingerprint") == self.dataset_fingerprint
                    )
                    if kind == "magnetic" and not exact_dataset:
                        # Scope files do not carry per-frame spin digests; fail closed
                        # unless the full dataset+version fingerprint matches.
                        continue
                    if not exact_dataset and not self._matches_dataset_identity(header):
                        continue
                    for _ in range(int(header["composition_point_count"])):
                        record = self._read_line(handle)
                        structure_count = int(record["structure_record_count"])
                        for _ in range(structure_count):
                            item_payload = self._read_line(handle)
                            source_index = int(item_payload["source_index"])
                            if source_index in results:
                                continue
                            if requested is not None and source_index not in requested:
                                continue
                            if kind == "magnetic" and spin_digests is not None:
                                if not spin_digests.get(source_index, ""):
                                    continue
                            results[source_index] = parser(item_payload)
            except (EOFError, OSError, TypeError, ValueError, KeyError, json.JSONDecodeError):
                continue
            if requested is not None and len(results) >= len(requested):
                break
        return results

    def save_phase_structures(
        self,
        structures: Sequence[StructurePhaseEvidence],
        *,
        schema_version: str,
        method_id: str,
        reference_bank_id: str,
        analysis_strategy: str,
    ) -> bool:
        return self._save_structure_store(
            "phase",
            structures,
            {
                "schema_version": schema_version,
                "method_id": method_id,
                "reference_bank_id": reference_bank_id,
                "analysis_strategy": analysis_strategy,
            },
        )

    def load_phase_structures(
        self,
        *,
        schema_version: str,
        method_id: str,
        reference_bank_id: str,
        analysis_strategy: str,
        source_indices: Sequence[int] | None = None,
    ) -> dict[int, StructurePhaseEvidence]:
        return self._load_structures(
            "phase",
            {
                "schema_version": schema_version,
                "method_id": method_id,
                "reference_bank_id": reference_bank_id,
                "analysis_strategy": analysis_strategy,
            },
            source_indices=source_indices,
        )

    def save_magnetic_structures(
        self,
        structures: Sequence[StructureMagneticEvidence],
        *,
        schema_version: str,
        method_id: str,
        analysis_strategy: str,
        spin_digests: Mapping[int, str] | None = None,
    ) -> bool:
        return self._save_structure_store(
            "magnetic",
            structures,
            {
                "schema_version": schema_version,
                "method_id": method_id,
                "analysis_strategy": analysis_strategy,
            },
            spin_digests=spin_digests,
        )

    def load_magnetic_structures(
        self,
        *,
        schema_version: str,
        method_id: str,
        analysis_strategy: str,
        source_indices: Sequence[int] | None = None,
        spin_digests: Mapping[int, str] | None = None,
    ) -> dict[int, StructureMagneticEvidence]:
        return self._load_structures(
            "magnetic",
            {
                "schema_version": schema_version,
                "method_id": method_id,
                "analysis_strategy": analysis_strategy,
            },
            source_indices=source_indices,
            spin_digests=spin_digests,
        )

    def save_chemical_sro_structures(
        self,
        structures: Sequence[StructureChemicalSroEvidence],
        *,
        schema_version: str,
        method_id: str,
        analysis_strategy: str,
    ) -> bool:
        return self._save_structure_store(
            "chemical_sro",
            structures,
            {
                "schema_version": schema_version,
                "method_id": method_id,
                "analysis_strategy": analysis_strategy,
            },
        )

    def load_chemical_sro_structures(
        self,
        *,
        schema_version: str,
        method_id: str,
        analysis_strategy: str,
        source_indices: Sequence[int] | None = None,
    ) -> dict[int, StructureChemicalSroEvidence]:
        return self._load_structures(
            "chemical_sro",
            {
                "schema_version": schema_version,
                "method_id": method_id,
                "analysis_strategy": analysis_strategy,
            },
            source_indices=source_indices,
        )

    def save_sampling_partitions(
        self,
        records: Sequence[dict[str, Any]],
        *,
        identity: dict[str, Any],
    ) -> bool:
        """Atomically persist compact physical partitions beside phase evidence."""
        path = self._path(PHYSICS_SAMPLING_CACHE_KIND)
        temporary = path.with_name(f"{path.name}.tmp")
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            header = {
                "format_version": EVIDENCE_CACHE_FORMAT_VERSION,
                "kind": PHYSICS_SAMPLING_CACHE_KIND,
                "dataset_fingerprint": self.dataset_fingerprint,
                "scope_fingerprint": self.scope_fingerprint,
                "assignment_count": len(records),
                **identity,
            }
            with gzip.open(temporary, "wb", compresslevel=6) as handle:
                self._write_line(handle, header)
                for record in records:
                    self._write_line(handle, dict(record))
            temporary.replace(path)
            logger.info("Saved phase-sampling cache: {}", path)
            return True
        except (OSError, TypeError, ValueError) as error:
            logger.warning(
                "Could not write phase-sampling cache {}: {}",
                path,
                error,
            )
            return False
        finally:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass

    def path_for(self, kind: str) -> Path:
        """Expose the resolved path for diagnostics and focused tests."""
        if kind not in {"phase", "magnetic", "chemical_sro", PHYSICS_SAMPLING_CACHE_KIND}:
            raise ValueError(f"Unknown evidence cache kind: {kind}")
        return self._path(kind)
