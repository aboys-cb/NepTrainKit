"""Tests for formal multi-MLIP ModelAdapter boundary and offline prediction imports."""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from ase.build import bulk

from NepTrainKit.core.dataset.database import SCHEMA_VERSION
from NepTrainKit.core.dataset.models import ModelVersion
from NepTrainKit.core.dataset.services import ModelService, ProjectService
from NepTrainKit.core.validation import (
    Library,
    ModelAdapter,
    ModelArtifactInfo,
    ModelCapabilities,
    NepModelAdapter,
    OfflineModelAdapter,
    ValidationService,
    find_model_files,
    find_supported_model_files,
    get_model_adapter,
    inspect_model_bytes,
    list_model_adapters,
    parse_model_header,
    register_model_adapter,
)
from NepTrainKit.core.validation.adapters import unregister_model_adapter
from NepTrainKit.core.validation.package import build_package, import_package, inspect_package
from NepTrainKit.core.validation.protocols import (
    FIXED_GEOMETRY,
    MODEL_RELAXED,
    Evaluation,
    Metric,
    ValidationProtocol,
    get_protocol,
    register as register_protocol,
)
from NepTrainKit.core.validation.protocols import _REGISTRY as PROTOCOL_REGISTRY
from NepTrainKit.core.validation.protocols.diagnostic import DiagnosticSpec
from NepTrainKit.core.validation.service import ModelDraft
from test_validation_framework import (
    MODEL_HEADER,
    FakePredictor,
    efv_frames,
    eos_frames,
    write_xyz,
)

ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = ROOT / "src"


def _deepmd_manifest(elements=("Pb", "Te"), model_kind="deepmd_se_e2_a", **extra) -> bytes:
    payload = {
        "model_type": "DeepMD",
        "model_kind": model_kind,
        "elements": list(elements),
        **extra,
    }
    return json.dumps(payload, sort_keys=True).encode("utf-8")


def _reference_arrays(frames, *, energy_scale=1.0, energy_offset=0.0, force_scale=1.0, virial_val=0.0):
    energies = np.asarray(
        [atoms.info["_ref_energy"] * energy_scale + energy_offset * len(atoms) for atoms in frames],
        dtype=np.float64,
    )
    forces = (
        np.concatenate([atoms.arrays["_ref_forces"] for atoms in frames], axis=0).astype(np.float64)
        * force_scale
    )
    virials = np.full((len(frames), 9), virial_val, dtype=np.float64)
    return energies, forces, virials


@pytest.fixture
def temp_adapter_cleanup():
    registered: list[str] = []

    def track(adapter):
        register_model_adapter(adapter)
        registered.append(adapter.model_type)
        return adapter

    yield track
    for model_type in reversed(registered):
        unregister_model_adapter(model_type)


# -- ModelCapabilities & protocol gating --------------------------------------


def test_model_capabilities_backward_compatible_defaults_and_derivation():
    legacy = ModelCapabilities("nep4", ("Pb", "Te"))
    assert legacy.model_kind == "nep4"
    assert legacy.elements == ("Pb", "Te")
    assert legacy.is_spin is False
    assert legacy.supports_live_energy is True
    assert legacy.supports_live_descriptors is False
    assert legacy.supports_relaxation is False
    assert legacy.supports_reference_free_diagnostic is True
    assert legacy.model_type == "NEP"

    legacy_spin = ModelCapabilities("nep4_spin", ("Fe",), True)
    assert legacy_spin.is_spin is True
    assert legacy_spin.supports_reference_free_diagnostic is True

    offline_derived = ModelCapabilities(
        "deepmd",
        ("Pb", "Te"),
        supports_live_energy=False,
        model_type="DeepMD",
    )
    assert offline_derived.supports_live_energy is False
    assert offline_derived.supports_reference_free_diagnostic is False
    assert offline_derived.supports_relaxation is False

    explicit_no_diag = ModelCapabilities(
        "nep4",
        ("Pb", "Te"),
        supports_live_energy=True,
        supports_reference_free_diagnostic=False,
    )
    assert explicit_no_diag.supports_live_energy is True
    assert explicit_no_diag.supports_reference_free_diagnostic is False


def test_protocol_supports_gates_diagnostic_and_model_relaxed():
    class DummyRelaxedProtocol(ValidationProtocol):
        kind = "dummy_relaxed_check"
        mode = MODEL_RELAXED
        title = "Relaxed check"
        metrics = (Metric("delta_a", "Lattice error", "%", headline=True),)

        def check(self, frames):
            return []

        def evaluate(self, predictor, frames):
            return Evaluation(metrics={"delta_a": 0.0})

    nep_caps = get_model_adapter("NEP").capabilities_for_model(
        {"model_type": "NEP", "model_kind": "nep4", "elements": ["Pb", "Te"]}
    )
    offline_caps = get_model_adapter("DeepMD").capabilities_for_model(
        {"model_type": "DeepMD", "model_kind": "deepmd", "elements": ["Pb", "Te"]}
    )
    relaxed_caps = ModelCapabilities(
        "custom_mlip",
        ("Pb", "Te"),
        supports_live_energy=True,
        supports_relaxation=True,
        supports_reference_free_diagnostic=True,
        model_type="CustomMLIP",
    )

    for fixed_kind in ("efv", "eos", "response"):
        proto = get_protocol(fixed_kind)
        assert proto.mode == FIXED_GEOMETRY
        assert proto.supports(nep_caps) is None
        assert proto.supports(offline_caps) is None

    diag = get_protocol("diagnostic")
    assert diag.supports(nep_caps) is None
    diag_reason = diag.supports(offline_caps)
    assert diag_reason is not None and "DeepMD" in diag_reason

    relaxed = DummyRelaxedProtocol()
    assert relaxed.supports(offline_caps) is not None
    assert relaxed.supports(nep_caps) is not None
    assert relaxed.supports(relaxed_caps) is None


# -- NepModelAdapter & Registry -----------------------------------------------


def test_nep_model_adapter_full_behavior(tmp_path, monkeypatch):
    adapter = get_model_adapter("nep")
    assert isinstance(adapter, NepModelAdapter)
    assert isinstance(adapter, ModelAdapter)
    assert adapter.model_type == "NEP"
    assert adapter.supports_live_inference is True
    assert adapter.supports_live_energy is True
    assert adapter.supports_live_descriptors is True
    assert adapter.supports_relaxation is False
    assert adapter.supports_reference_free_diagnostic is True

    # Standard, unified spin, and tensor-only headers
    info = adapter.inspect_bytes(b"nep4_zbl 2 Fe Ni\ncutoff 8 4\n", source_path="/run/nep.txt")
    assert isinstance(info, ModelArtifactInfo)
    assert info.model_type == "NEP"
    assert info.model_kind == "nep4_zbl"
    assert info.elements == ("Fe", "Ni")
    assert info.source_path == "/run/nep.txt"
    assert info.capabilities.is_spin is False
    assert info.capabilities.supports_live_energy is True
    assert info.capabilities.supports_live_descriptors is True
    assert info.capabilities.supports_reference_free_diagnostic is True
    with pytest.raises(AttributeError):
        info.model_type = "other"  # immutable

    spin_info = adapter.inspect_bytes(b"nep 2 Fe O\nformat_version 1\nmodel nep_spin\n")
    assert spin_info.model_kind == "nep_spin"
    assert spin_info.elements == ("Fe", "O")
    assert spin_info.capabilities.is_spin is True
    assert spin_info.capabilities.supports_live_descriptors is True

    dipole_info = adapter.inspect_bytes(b"nep4_dipole 2 H O\n")
    assert dipole_info.capabilities.supports_live_energy is False
    assert dipole_info.capabilities.supports_live_descriptors is True
    assert dipole_info.capabilities.supports_reference_free_diagnostic is False

    # Backward-compatible header helper delegates to NepModelAdapter
    assert parse_model_header(b"nep4_zbl 2 Fe Ni\n") == ("nep4_zbl", ("Fe", "Ni"))
    for bad in (b"", b"deepmd\n", b"nep4 3 Fe Ni\n"):
        with pytest.raises(ValueError):
            adapter.inspect_bytes(bad)

    # File discovery prefers valid nep.txt
    other = tmp_path / "candidate.txt"
    other.write_text("nep4 1 Fe\n")
    (tmp_path / "notes.txt").write_text("plain text")
    assert adapter.find_model_files(tmp_path) == [other.resolve()]
    nep_txt = tmp_path / "nep.txt"
    nep_txt.write_text("nep4 2 Fe Ni\n")
    assert adapter.find_model_files(tmp_path) == [nep_txt.resolve()]
    assert find_model_files(tmp_path) == [nep_txt.resolve()]

    # Fingerprint exposes nep_adapters version
    fp = adapter.cache_environment_fingerprint()
    assert "nep_adapters" in fp and isinstance(fp["nep_adapters"], str)

    # create_predictor delegates cleanly to NepCalculator
    created = []

    class FakeNepCalculator:
        def __init__(self, model_path, backend="auto"):
            created.append((Path(model_path), backend))
            self.backend = backend

    monkeypatch.setattr("NepTrainKit.core.calculator.NepCalculator", FakeNepCalculator)
    calc = adapter.create_predictor(nep_txt, "cpu")
    assert isinstance(calc, FakeNepCalculator)
    assert created == [(nep_txt, "cpu")]


def test_builtin_registry_and_custom_live_adapter(tmp_path, temp_adapter_cleanup):
    builtin_types = [adapter.model_type for adapter in list_model_adapters()]
    assert "NEP" in builtin_types
    assert "DeepMD" in builtin_types
    assert "TACE" in builtin_types
    assert get_model_adapter("deepmd").model_type == "DeepMD"
    assert get_model_adapter("tace").model_type == "TACE"

    with pytest.raises(ValueError, match="Unsupported model type"):
        get_model_adapter("NoSuchMLIP")
    with pytest.raises(TypeError):
        register_model_adapter(object())  # type: ignore[arg-type]

    # Register a minimal custom live adapter using single-arg inspect_bytes(data)
    live_calls = []

    class CustomLiveAdapter:
        model_type = "CustomLive"
        supports_live_inference = True

        def inspect_bytes(self, data: bytes) -> ModelArtifactInfo:
            text = data.decode("utf-8", "replace").strip()
            if not text.startswith("custom_live "):
                raise ValueError("Not a CustomLive model")
            parts = text.split()
            elements = tuple(parts[1:])
            caps = self.capabilities_for_model(
                {"model_type": self.model_type, "model_kind": "custom_v1", "elements": elements}
            )
            return ModelArtifactInfo(
                model_type=self.model_type,
                model_kind="custom_v1",
                elements=elements,
                content_hash=ModelDraft(data, "/custom.clive").content_hash,
                source_path="",
                capabilities=caps,
            )

        def find_model_files(self, path):
            target = Path(path)
            candidates = sorted(target.iterdir() if target.is_dir() else [target])
            return [c.resolve() for c in candidates if c.is_file() and c.suffix == ".clive"]

        def capabilities_for_model(self, model_record):
            return ModelCapabilities(
                model_kind=str(model_record.get("model_kind") or "custom_v1"),
                elements=tuple(model_record.get("elements") or ()),
                is_spin=False,
                supports_live_energy=True,
                supports_live_descriptors=True,
                supports_relaxation=True,
                supports_reference_free_diagnostic=True,
                model_type=self.model_type,
            )

        def create_predictor(self, model_path: Path, backend: str):
            live_calls.append((model_path, backend))
            predictor = FakePredictor(scale=1.0, offset=0.0)
            predictor.backend = f"custom-{backend}"
            return predictor

        def cache_environment_fingerprint(self):
            return {"custom_live_runtime": "1.2.3"}

    adapter = temp_adapter_cleanup(CustomLiveAdapter())
    with pytest.raises(ValueError, match="already registered"):
        register_model_adapter(adapter, replace=False)

    custom_path = tmp_path / "model.clive"
    custom_path.write_text("custom_live Pb Te\n")
    assert find_supported_model_files(tmp_path) == [custom_path.resolve()]
    info = inspect_model_bytes(custom_path.read_bytes(), source_path=str(custom_path))
    assert info.model_type == "CustomLive"
    assert info.elements == ("Pb", "Te")
    assert info.source_path == str(custom_path)
    assert info.capabilities.supports_relaxation is True

    service = ValidationService(Library(tmp_path / "lib"), backend="cpu")
    captured = service.capture_model(custom_path)
    assert captured["model_type"] == "CustomLive"
    assert captured["model_kind"] == "custom_v1"
    assert captured["elements"] == ["Pb", "Te"]

    efv_path = write_xyz(tmp_path / "efv.xyz", efv_frames())
    benchmark = service.import_set(efv_path, name="efv", provenance={"source_kind": "DFT"})
    run = service.evaluate(captured["id"], benchmark["id"])
    assert run["status"] == "succeeded", run["error"]
    assert run["environment"]["custom_live_runtime"] == "1.2.3"
    assert run["environment"]["backend"] == "custom-cpu"
    assert "nep_adapters" not in run["environment"]
    assert len(live_calls) == 1


# -- OfflineModelAdapter (DeepMD / TACE) & Offline Predictions ----------------


def test_offline_adapter_declarations_discovery_and_live_rejection(tmp_path):
    for model_type in ("DeepMD", "TACE"):
        adapter = get_model_adapter(model_type)
        assert isinstance(adapter, OfflineModelAdapter)
        assert adapter.supports_live_inference is False
        assert adapter.supports_live_energy is False
        assert adapter.supports_live_descriptors is False
        assert adapter.supports_relaxation is False
        assert adapter.supports_reference_free_diagnostic is False
        caps = adapter.capabilities_for_model(
            {"model_type": model_type, "model_kind": model_type.lower(), "elements": ["Pb", "Te"]}
        )
        assert caps.supports_live_energy is False
        assert caps.supports_live_descriptors is False
        assert caps.supports_relaxation is False
        assert caps.supports_reference_free_diagnostic is False
        assert caps.model_type == model_type
        with pytest.raises(ValueError, match=f"{model_type}.*offline"):
            adapter.create_predictor(tmp_path / "weights.pb", "cpu")

    # Self-describing manifest discovery ignores unrelated JSON
    (tmp_path / "library.json").write_text(json.dumps({"layout": 1}))
    manifest_path = tmp_path / "deepmd_model.json"
    manifest_path.write_text(json.dumps({"model_type": "DeepMD", "type_map": ["Pb", "Te"]}))
    assert find_supported_model_files(tmp_path) == [manifest_path.resolve()]
    info = inspect_model_bytes(manifest_path.read_bytes())
    assert info.model_type == "DeepMD" and info.elements == ("Pb", "Te")

    # Mismatched model_type and garbage bytes are rejected
    with pytest.raises(ValueError):
        get_model_adapter("TACE").inspect_bytes(manifest_path.read_bytes())
    for bad in (b"", b"deepmd\n", b"not a model"):
        with pytest.raises(ValueError):
            inspect_model_bytes(bad)


def test_snapshot_registered_models_dispatches_via_adapters(tmp_path):
    service = ValidationService(Library(tmp_path / "lib"))
    project = ProjectService(service.db).create_project("multi-mlip")
    registry = ModelService(service.db)

    nep_file = tmp_path / "nep.txt"
    nep_file.write_text(MODEL_HEADER)
    deepmd_json = tmp_path / "deepmd.json"
    deepmd_json.write_bytes(_deepmd_manifest())
    tace_ckpt = tmp_path / "tace.pt"
    tace_ckpt.write_bytes(b"\x80\x04TACE_BINARY_WEIGHTS")

    nep_row = registry.add_version(project_id=project.id, name="nep-v1", model_type="NEP", model_path=nep_file)
    dp_row = registry.add_version(project_id=project.id, name="dp-v1", model_type="DeepMD", model_path=deepmd_json)
    tace_row = registry.add_version(project_id=project.id, name="tace-v1", model_type="TACE", model_path=tace_ckpt)
    with service.db.write_session() as session:
        session.get(ModelVersion, tace_row.id).elements = ["Pb", "Te"]
    unknown_row = registry.add_version(
        project_id=project.id, name="unknown-v1", model_type="UnknownPot", model_path=nep_file
    )
    remote_dp = registry.add_version(
        project_id=project.id, name="remote-dp", model_type="DeepMD", model_path="https://example.com/dp.json"
    )

    unavailable = service.snapshot_registered_models()
    assert set(unavailable) == {unknown_row.id, remote_dp.id}
    assert "Unsupported model type" in unavailable[unknown_row.id]
    assert "local DeepMD" in unavailable[remote_dp.id]

    for row_id, expected_type in ((nep_row.id, "NEP"), (dp_row.id, "DeepMD"), (tace_row.id, "TACE")):
        record = service.get_model(row_id)
        assert record["model_type"] == expected_type
        assert record["content_hash"] is not None
        assert record["elements"] == ["Te", "Pb"] if expected_type == "NEP" else ["Pb", "Te"]


def test_offline_predictions_score_fixed_geometry_and_compare_with_nep_in_scorecard(tmp_path):
    nep_calls = []

    def nep_factory(model_path, backend):
        nep_calls.append(model_path)
        return FakePredictor(scale=1.08, offset=0.0)

    service = ValidationService(Library(tmp_path / "lib"), predictor_factory=nep_factory, backend="auto")

    # Capture NEP (live), DeepMD (JSON manifest), and TACE (opaque binary + explicit elements)
    nep_path = tmp_path / "nep_run" / "nep.txt"
    nep_path.parent.mkdir()
    nep_path.write_text(MODEL_HEADER)
    dp_path = tmp_path / "deepmd.json"
    dp_path.write_bytes(_deepmd_manifest(("Pb", "Te"), "deepmd_se_e2_a"))
    tace_path = tmp_path / "tace.pt"
    tace_path.write_bytes(b"TACE_CHECKPOINT_V1")

    nep_model = service.capture_model(nep_path, name="NEP-baseline", auto=False)
    dp_model = service.capture_model(dp_path, name="DeepMD-offline", auto=False)
    tace_model = service.capture_model(
        tace_path,
        name="TACE-offline",
        auto=False,
        model_type="TACE",
        elements=("Pb", "Te"),
        model_kind="tace_v1",
    )
    assert dp_model["model_type"] == "DeepMD" and dp_model["model_kind"] == "deepmd_se_e2_a"
    assert tace_model["model_type"] == "TACE" and tace_model["model_kind"] == "tace_v1"

    # Build EFV, EOS, and Reference Response sets (and share the EOS file with a response scan!)
    efv_list = efv_frames(4)
    eos_list = eos_frames(points=7)
    efv_xyz = write_xyz(tmp_path / "efv.xyz", efv_list)
    eos_xyz = write_xyz(tmp_path / "eos.xyz", eos_list)
    efv_set = service.import_set(efv_xyz, name="EFV", protocol="efv", provenance={"source_kind": "DFT"})
    eos_set = service.import_set(eos_xyz, name="EOS", protocol="eos", provenance={"source_kind": "DFT"})
    resp_set = service.import_set(
        eos_xyz,
        name="EOS-Response",
        protocol="response",
        analysis={"mode": "scan", "x_field": "volume_per_atom", "relative": True},
        provenance={"source_kind": "DFT"},
    )
    suite = service.create_suite("MultiMLIP", [efv_set["id"], eos_set["id"], resp_set["id"]])
    service.set_baseline(suite["id"], nep_model["id"], "NEP production baseline")

    # Run NEP live on the suite
    nep_runs = service.run_suite(nep_model["id"], suite["id"])
    assert all(run["status"] == "succeeded" for run in nep_runs)
    nep_call_count = len(nep_calls)
    assert nep_call_count == 1  # One live predictor is shared across the suite.

    # Evaluating DeepMD BEFORE importing offline predictions fails clearly without touching NEP factory
    missing_run = service.evaluate(dp_model["id"], efv_set["id"])
    assert missing_run["status"] == "failed"
    assert "DeepMD" in missing_run["error"] and "offline" in missing_run["error"].lower()
    assert len(nep_calls) == nep_call_count

    # Import DeepMD offline predictions (better than NEP: scale=1.01) for EFV and EOS
    dp_efv_e, dp_efv_f, dp_efv_v = _reference_arrays(efv_list, energy_scale=1.01, force_scale=1.01)
    dp_efv_run = service.import_offline_predictions(
        dp_model["id"],
        efv_set["id"],
        energy=dp_efv_e,
        forces=dp_efv_f,
        structure_virials=dp_efv_v,
        frames=efv_list,
        source_metadata={"tool": "dp test", "checkpoint": "frozen_model.pb"},
    )
    assert dp_efv_run["status"] == "succeeded", dp_efv_run["error"]
    assert dp_efv_run["environment"]["backend"] == "offline"
    assert dp_efv_run["environment"]["adapter"] == "DeepMD"
    assert "nep_adapters" not in dp_efv_run["environment"]
    dp_efv_details = service.run_details(dp_efv_run)["details"]
    assert dp_efv_details["prediction_source"]["kind"] == "offline_import"
    assert dp_efv_details["prediction_source"]["metadata"]["tool"] == "dp test"

    # Import DeepMD EOS offline predictions with (n, 3, 3) virial shape
    dp_eos_e, dp_eos_f, dp_eos_v = _reference_arrays(eos_list, energy_scale=1.01, force_scale=1.01)
    dp_eos_run = service.import_offline_predictions(
        dp_model["id"],
        eos_set["id"],
        energy=dp_eos_e,
        forces=dp_eos_f,
        structure_virials=dp_eos_v.reshape(len(eos_list), 3, 3),
        positions=[atoms.get_positions() for atoms in eos_list],
        cells=[atoms.cell.array for atoms in eos_list],
        atom_counts=[len(atoms) for atoms in eos_list],
    )
    assert dp_eos_run["status"] == "succeeded", dp_eos_run["error"]

    # Fresh ValidationService with a different backend reuses the CachedPrediction for EOS-Response
    # (same sealed EXTXYZ object_hash!) without re-importing or live inference.
    reopened = ValidationService(Library(tmp_path / "lib"), backend="cpu")
    dp_resp_run = reopened.evaluate(dp_model["id"], resp_set["id"])
    assert dp_resp_run["status"] == "succeeded", dp_resp_run["error"]
    assert reopened.run_details(dp_resp_run)["details"]["prediction_source"]["kind"] == "prediction_cache"
    assert reopened.evaluate(dp_model["id"], efv_set["id"])["id"] == dp_efv_run["id"]

    # accuracy_view_data (response slices) and absolute_scan_energies reuse the offline CachedPrediction cleanly
    slices_set = reopened.import_set(
        efv_xyz,
        name="EFV-Slices",
        protocol="response",
        analysis={"mode": "slices"},
        provenance={"source_kind": "DFT"},
    )
    dp_slices_run = reopened.evaluate(dp_model["id"], slices_set["id"])
    assert dp_slices_run["status"] == "succeeded", dp_slices_run["error"]
    dp_slices_details = reopened.run_details(dp_slices_run)["details"]
    stripped_details = {k: v for k, v in dp_slices_details.items() if k not in ("frame_errors", "frame_groups")}
    view = reopened.accuracy_view_data(slices_set, dp_slices_run, stripped_details)
    assert "frame_errors" in view and len(view["frame_errors"]["energy"]) == len(efv_list)
    abs_scan = reopened.absolute_scan_energies(resp_set, dp_resp_run)
    assert abs_scan is not None and len(abs_scan) == len(eos_list)

    # Forcing live recalculation on an offline model fails explicitly
    forced = reopened.evaluate(dp_model["id"], efv_set["id"], force=True)
    assert forced["status"] == "failed" and "offline" in forced["error"].lower()

    # Re-importing updated DeepMD predictions overwrites the cache and records a new run
    dp_efv_e2, dp_efv_f2, dp_efv_v2 = _reference_arrays(efv_list, energy_scale=1.02, force_scale=1.02)
    dp_efv_run2 = service.import_offline_predictions(
        dp_model["id"],
        efv_set["id"],
        energy=dp_efv_e2,
        forces=dp_efv_f2,
        structure_virials=dp_efv_v2,
    )
    assert dp_efv_run2["status"] == "succeeded" and dp_efv_run2["id"] != dp_efv_run["id"]
    assert dp_efv_run2["metrics"]["energy_rmse"] > dp_efv_run["metrics"]["energy_rmse"]

    # Import TACE offline predictions (worse than NEP: scale=1.20)
    tace_efv_e, tace_efv_f, tace_efv_v = _reference_arrays(efv_list, energy_scale=1.20, force_scale=1.20)
    tace_eos_e, tace_eos_f, tace_eos_v = _reference_arrays(eos_list, energy_scale=1.20, force_scale=1.20)
    assert service.import_offline_predictions(
        tace_model["id"], efv_set["id"], energy=tace_efv_e, forces=tace_efv_f, structure_virials=tace_efv_v
    )["status"] == "succeeded"
    assert service.import_offline_predictions(
        tace_model["id"], eos_set["id"], energy=tace_eos_e, forces=tace_eos_f, structure_virials=tace_eos_v
    )["status"] == "succeeded"
    assert service.evaluate(tace_model["id"], resp_set["id"])["status"] == "succeeded"

    # Scorecard compares NEP (baseline), DeepMD, and TACE in the same table
    card = service.scorecard(suite["id"])
    rows = {row["model_id"]: row for row in card["rows"]}
    assert set(rows) == {nep_model["id"], dp_model["id"], tace_model["id"]}
    assert rows[nep_model["id"]]["model_type"] == "NEP" and rows[nep_model["id"]]["is_baseline"] is True
    assert rows[dp_model["id"]]["model_type"] == "DeepMD"
    assert rows[tace_model["id"]]["model_type"] == "TACE"
    assert all(row["complete"] for row in rows.values())
    assert rows[dp_model["id"]]["comparison_complete"] is True
    assert rows[tace_model["id"]]["comparison_complete"] is True

    dp_verdicts = {
        (col["set_name"], col["metric"]): cell["verdict"]
        for col, cell in zip(card["columns"], rows[dp_model["id"]]["cells"])
    }
    tace_verdicts = {
        (col["set_name"], col["metric"]): cell["verdict"]
        for col, cell in zip(card["columns"], rows[tace_model["id"]]["cells"])
    }
    assert dp_verdicts[("EFV", "energy_rmse")] == "better"
    assert dp_verdicts[("EFV", "force_rmse")] == "better"
    assert dp_verdicts[("EOS-Response", "response_rmse")] == "better"
    assert tace_verdicts[("EFV", "energy_rmse")] == "worse"
    assert tace_verdicts[("EFV", "force_rmse")] == "worse"
    assert rows[tace_model["id"]]["regressions"] >= 2
    assert len(nep_calls) == nep_call_count  # NEP factory never called for DeepMD/TACE


def test_offline_adapter_blocks_diagnostic_and_model_relaxed_protocols(tmp_path):
    service = ValidationService(Library(tmp_path / "lib"), predictor_factory=lambda *_: FakePredictor())
    dp_path = tmp_path / "deepmd.json"
    dp_path.write_bytes(_deepmd_manifest(("Pb", "Te")))
    dp_model = service.capture_model(dp_path, name="DeepMD-offline", auto=False)
    nep_path = tmp_path / "nep.txt"
    nep_path.write_text(MODEL_HEADER)
    nep_model = service.capture_model(nep_path, name="NEP-live", auto=False)

    # Diagnostic protocol gating
    seed = bulk("PbTe", "rocksalt", a=6.46)
    diag_suite = service.create_diagnostic_plan(
        "PbTe diag", [(seed, DiagnosticSpec(kind="volume", low=-4.0, high=4.0, points=5))]
    )
    diag_set = service.suite_sets(diag_suite["id"])[0]
    diag_run = service.evaluate(dp_model["id"], diag_set["id"])
    assert diag_run["status"] == "unsupported"
    assert "DeepMD" in diag_run["error"] and "diagnostic" in diag_run["error"].lower()

    # Offline import also rejects diagnostic sets for both offline AND live models
    for model in (dp_model, nep_model):
        with pytest.raises(ValueError, match="diagnostic"):
            service.import_offline_predictions(
                model["id"],
                diag_set["id"],
                energy=np.zeros(1),
                forces=np.zeros((len(seed), 3)),
                structure_virials=np.zeros((1, 9)),
            )

    # Mixed suite: run_suite succeeds on cached EFV and marks diagnostic unsupported
    efv_list = efv_frames(2)
    efv_set = service.import_set(
        write_xyz(tmp_path / "efv.xyz", efv_list), name="EFV", protocol="efv", provenance={"source_kind": "DFT"}
    )
    e, f, v = _reference_arrays(efv_list)
    service.import_offline_predictions(dp_model["id"], efv_set["id"], energy=e, forces=f, structure_virials=v)
    mixed_suite = service.create_suite("Mixed", [efv_set["id"], diag_set["id"]])
    mixed_runs = service.run_suite(dp_model["id"], mixed_suite["id"])
    assert [run["status"] for run in mixed_runs] == ["succeeded", "unsupported"]

    # MODEL_RELAXED protocol gating
    class TempRelaxedProtocol(ValidationProtocol):
        kind = "test_relaxed_protocol"
        mode = MODEL_RELAXED
        title = "Temp relaxed"
        metrics = (Metric("relaxed_err", "Relaxed error", "meV/atom", headline=True),)

        def check(self, frames):
            return []

        def evaluate(self, predictor, frames):
            return Evaluation(metrics={"relaxed_err": 0.0})

    register_protocol(TempRelaxedProtocol())
    try:
        relaxed_set = service.import_set(
            write_xyz(tmp_path / "relaxed.xyz", efv_list),
            name="Relaxed",
            protocol="test_relaxed_protocol",
            provenance={"source_kind": "DFT"},
        )
        assert service.evaluate(dp_model["id"], relaxed_set["id"])["status"] == "unsupported"
        assert service.evaluate(nep_model["id"], relaxed_set["id"])["status"] == "unsupported"
        with pytest.raises(ValueError, match="relax"):
            service.import_offline_predictions(
                dp_model["id"],
                relaxed_set["id"],
                energy=e,
                forces=f,
                structure_virials=v,
            )
    finally:
        PROTOCOL_REGISTRY.pop("test_relaxed_protocol", None)


def test_offline_prediction_import_rejects_mismatched_frames_atoms_coords_and_shapes(tmp_path):
    service = ValidationService(Library(tmp_path / "lib"))
    dp_path = tmp_path / "deepmd.json"
    dp_path.write_bytes(_deepmd_manifest(("Pb", "Te")))
    dp_model = service.capture_model(dp_path, name="DeepMD", auto=False)
    fe_path = tmp_path / "deepmd_fe.json"
    fe_path.write_bytes(_deepmd_manifest(("Fe",)))
    fe_model = service.capture_model(fe_path, name="DeepMD-Fe", auto=False)

    frames = efv_frames(3)
    efv_set = service.import_set(
        write_xyz(tmp_path / "efv.xyz", frames), name="EFV", protocol="efv", provenance={"source_kind": "DFT"}
    )
    e, f, v = _reference_arrays(frames)
    total_atoms = sum(len(a) for a in frames)

    # Element coverage mismatch
    with pytest.raises(ValueError, match="element"):
        service.import_offline_predictions(fe_model["id"], efv_set["id"], energy=e, forces=f, structure_virials=v)

    # Frame count mismatches
    with pytest.raises(ValueError, match="energy"):
        service.import_offline_predictions(dp_model["id"], efv_set["id"], energy=e[:-1], forces=f, structure_virials=v)
    with pytest.raises(ValueError, match="frame count"):
        service.import_offline_predictions(
            dp_model["id"], efv_set["id"], energy=e, forces=f, structure_virials=v, frames=frames[:-1]
        )
    with pytest.raises(ValueError, match="atom_counts"):
        service.import_offline_predictions(
            dp_model["id"], efv_set["id"], energy=e, forces=f, structure_virials=v, atom_counts=[4, 4]
        )

    # Atom count mismatches
    with pytest.raises(ValueError, match="forces"):
        service.import_offline_predictions(
            dp_model["id"], efv_set["id"], energy=e, forces=f[:-1], structure_virials=v
        )
    wrong_atom_frames = [a.copy() for a in frames]
    wrong_atom_frames[1] = wrong_atom_frames[1][:-1]
    with pytest.raises(ValueError, match="atom count"):
        service.import_offline_predictions(
            dp_model["id"], efv_set["id"], energy=e, forces=f, structure_virials=v, frames=wrong_atom_frames
        )
    with pytest.raises(ValueError, match="atom counts"):
        service.import_offline_predictions(
            dp_model["id"], efv_set["id"], energy=e, forces=f, structure_virials=v, atom_counts=[4, 3, 4]
        )
    with pytest.raises(ValueError, match="mforces"):
        service.import_offline_predictions(
            dp_model["id"],
            efv_set["id"],
            energy=e,
            forces=f,
            structure_virials=v,
            mforces=np.zeros((total_atoms - 1, 3)),
        )

    # Coordinate / cell / species mismatches
    shifted_frames = [a.copy() for a in frames]
    shifted_frames[0].positions[0, 0] += 0.05
    with pytest.raises(ValueError, match="coordinates"):
        service.import_offline_predictions(
            dp_model["id"], efv_set["id"], energy=e, forces=f, structure_virials=v, frames=shifted_frames
        )
    flat_pos = np.vstack([a.get_positions() for a in frames])
    flat_pos[-1, 2] += 0.05
    with pytest.raises(ValueError, match="coordinates"):
        service.import_offline_predictions(
            dp_model["id"], efv_set["id"], energy=e, forces=f, structure_virials=v, positions=flat_pos
        )
    bad_cell_frames = [a.copy() for a in frames]
    bad_cell_frames[0].cell[0, 0] += 0.2
    with pytest.raises(ValueError, match="cell"):
        service.import_offline_predictions(
            dp_model["id"], efv_set["id"], energy=e, forces=f, structure_virials=v, frames=bad_cell_frames
        )
    swapped_species = [a.copy() for a in frames]
    symbols = swapped_species[0].get_chemical_symbols()
    symbols[0], symbols[1] = symbols[1], symbols[0]
    swapped_species[0].set_chemical_symbols(symbols)
    with pytest.raises(ValueError, match="species"):
        service.import_offline_predictions(
            dp_model["id"], efv_set["id"], energy=e, forces=f, structure_virials=v, frames=swapped_species
        )

    # Virial 9-component shape rejection (Voigt 6-component must fail)
    with pytest.raises(ValueError, match="structure_virials"):
        service.import_offline_predictions(
            dp_model["id"], efv_set["id"], energy=e, forces=f, structure_virials=np.zeros((len(frames), 6))
        )

    # Non-finite values rejected
    nan_e = e.copy()
    nan_e[0] = np.nan
    with pytest.raises(ValueError, match="energy"):
        service.import_offline_predictions(dp_model["id"], efv_set["id"], energy=nan_e, forces=f, structure_virials=v)

    # No cache files and no runs leaked after rejected imports
    cache_dir = service.library.root / "cache" / "predictions"
    assert not cache_dir.exists() or not list(cache_dir.glob("*.npz"))
    assert service.latest_run(dp_model["id"], efv_set["id"]) is None


def test_package_roundtrip_delegates_to_adapters_without_breaking_v1(tmp_path):
    source = ValidationService(Library(tmp_path / "src-lib"))
    target = ValidationService(Library(tmp_path / "dst-lib"))
    ref = source.import_set(
        write_xyz(tmp_path / "eos.xyz", eos_frames()), name="EOS", protocol="eos", provenance={"source_kind": "DFT"}
    )
    suite = source.create_suite("MultiModelPack", [ref["id"]])
    nep_path = tmp_path / "nep.txt"
    nep_path.write_text(MODEL_HEADER)
    dp_path = tmp_path / "deepmd.json"
    dp_path.write_bytes(_deepmd_manifest(("Pb", "Te"), "deepmd_se_e2_a"))
    nep_model = source.capture_model(nep_path, name="nep-base", auto=False)
    dp_model = source.capture_model(dp_path, name="dp-offline", auto=False)
    source.set_baseline(suite["id"], nep_model["id"])

    preview = build_package(source, suite["id"], [nep_model["id"], dp_model["id"]])
    assert preview.manifest["version"] == 1
    assert len(preview.manifest["models"]) == 2
    pack_path = tmp_path / "shared.ntkpack"
    pack_path.write_bytes(preview.data)
    inspected = inspect_package(pack_path)
    imported_suite = import_package(target, inspected, name="MultiModelPack", project_name="Shared")
    imported_models = {m["name"]: m for m in target.models()}
    assert imported_models["nep-base"]["model_type"] == "NEP"
    assert imported_models["dp-offline"]["model_type"] == "DeepMD"
    assert imported_models["dp-offline"]["model_kind"] == "deepmd_se_e2_a"
    assert imported_suite["baseline_model_id"] == imported_models["nep-base"]["id"]


def test_sqlite_schema_v4_unchanged_with_multi_mlip_models(tmp_path):
    service = ValidationService(Library(tmp_path / "lib"))
    dp_path = tmp_path / "deepmd.json"
    dp_path.write_bytes(_deepmd_manifest(("Pb", "Te")))
    dp_model = service.capture_model(dp_path, name="DeepMD", auto=False)
    frames = efv_frames(2)
    efv_set = service.import_set(
        write_xyz(tmp_path / "efv.xyz", frames), name="EFV", protocol="efv", provenance={"source_kind": "DFT"}
    )
    e, f, v = _reference_arrays(frames)
    assert service.import_offline_predictions(
        dp_model["id"], efv_set["id"], energy=e, forces=f, structure_virials=v
    )["status"] == "succeeded"

    assert SCHEMA_VERSION == 4
    with sqlite3.connect(service.library.db_path) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 4
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
        mv_cols = {row[1] for row in conn.execute("PRAGMA table_info(model_versions)")}
        run_cols = {row[1] for row in conn.execute("PRAGMA table_info(benchmark_runs)")}
        set_cols = {row[1] for row in conn.execute("PRAGMA table_info(benchmark_sets)")}
        suite_cols = {row[1] for row in conn.execute("PRAGMA table_info(benchmark_suites)")}

    assert mv_cols == {
        "id",
        "name",
        "project_id",
        "model_type",
        "data_size",
        "energy",
        "force",
        "virial",
        "accuracy_source",
        "model_path",
        "notes",
        "parent_id",
        "created_at",
        "content_hash",
        "model_kind",
        "elements",
        "source_path",
        "dataset_ref",
        "starred",
        "auto_captured",
        "last_seen_at",
    }
    assert run_cols == {
        "id",
        "model_id",
        "set_id",
        "protocol_version",
        "status",
        "metrics",
        "result_path",
        "error",
        "environment",
        "elapsed_seconds",
        "created_at",
    }
    assert set_cols == {
        "id",
        "name",
        "protocol",
        "protocol_version",
        "object_hash",
        "source_ref",
        "elements",
        "provenance",
        "summary",
        "archived",
        "created_at",
    }
    assert suite_cols == {
        "id",
        "name",
        "notes",
        "baseline_model_id",
        "baseline_note",
        "created_at",
    }


@pytest.mark.parametrize(
    "module_name",
    [
        "NepTrainKit.core.validation",
        "NepTrainKit.core.validation.adapters",
        "NepTrainKit.core.validation.protocols.base",
        "NepTrainKit.core.validation.service",
        "NepTrainKit.core.validation.package",
    ],
)
def test_subprocess_import_has_zero_qt_or_ui(module_name: str, tmp_path: Path):
    script = (
        "import importlib, json, sys\n"
        f"importlib.import_module({module_name!r})\n"
        "payload = {\n"
        "    'pyside6': any(m == 'PySide6' or m.startswith('PySide6.') for m in sys.modules),\n"
        "    'qtgui': 'PySide6.QtGui' in sys.modules,\n"
        "    'qtwidgets': 'PySide6.QtWidgets' in sys.modules,\n"
        "    'src_rc': 'NepTrainKit.src_rc' in sys.modules,\n"
        "    'ui': any(m == 'NepTrainKit.ui' or m.startswith('NepTrainKit.ui.') for m in sys.modules),\n"
        "}\n"
        "print(json.dumps(payload))\n"
    )
    env = os.environ.copy()
    env.update(
        {
            "PYTHONPATH": str(SRC_ROOT),
            "HOME": str(tmp_path / "home"),
            "NEPTRAINKIT_LIBRARY": str(tmp_path / "library"),
        }
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, f"stderr:\n{result.stderr}\nstdout:\n{result.stdout}"
    payload = json.loads(result.stdout.strip().splitlines()[-1])
    assert payload == {
        "pyside6": False,
        "qtgui": False,
        "qtwidgets": False,
        "src_rc": False,
        "ui": False,
    }
