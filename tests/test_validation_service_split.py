"""Tests for the Wave 5 Track 4 validation service split and unified model registry."""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from NepTrainKit.core.dataset.database import SCHEMA_VERSION
from NepTrainKit.core.dataset.services import ModelService, ProjectService
from NepTrainKit.core.validation import Library, ValidationService
from NepTrainKit.core.validation import model_registry, scorecard
from NepTrainKit.core.validation.library import sha256_bytes
from NepTrainKit.core.validation.model_registry import (
    ModelDraft,
    fingerprint_model_file,
    model_capabilities,
    resolve_local_model_path,
)
from NepTrainKit.core.validation.scorecard import (
    DEFAULT_TOLERANCE,
    build_evaluation_environment,
    build_scorecard,
    build_scorecard_columns,
    compare,
    finalize_evaluation_result,
    finite_metrics,
)

ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = ROOT / "src"
SERVICE_PATH = SRC_ROOT / "NepTrainKit" / "core" / "validation" / "service.py"
MODEL_HEADER = "nep4 2 Te Pb\ncutoff 8 4 74 10\n"


def _deepmd_manifest(elements=("Pb", "Te"), model_kind="deepmd_se_e2_a") -> bytes:
    return json.dumps(
        {
            "model_type": "DeepMD",
            "model_kind": model_kind,
            "elements": list(elements),
        }
    ).encode("utf-8")


# -- headless boundary & line-count convergence --------------------------------


@pytest.mark.parametrize(
    "module_name",
    [
        "NepTrainKit.core.validation.scorecard",
        "NepTrainKit.core.validation.model_registry",
    ],
)
def test_split_modules_import_without_ui_or_qt(module_name: str, tmp_path: Path):
    script = (
        "import importlib, json, sys\n"
        f"importlib.import_module({module_name!r})\n"
        "payload = {\n"
        "    'pyside6': any(m == 'PySide6' or m.startswith('PySide6.') for m in sys.modules),\n"
        "    'qfluentwidgets': any(m == 'qfluentwidgets' or m.startswith('qfluentwidgets.') for m in sys.modules),\n"
        "    'ui': any(m == 'NepTrainKit.ui' or m.startswith('NepTrainKit.ui.') for m in sys.modules),\n"
        "    'src_rc': 'NepTrainKit.src_rc' in sys.modules,\n"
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
        "qfluentwidgets": False,
        "ui": False,
        "src_rc": False,
    }


def test_scorecard_module_is_stateless_and_has_no_db_or_ui_imports():
    scorecard_path = SRC_ROOT / "NepTrainKit" / "core" / "validation" / "scorecard.py"
    tree = ast.parse(scorecard_path.read_text(encoding="utf-8"), filename=str(scorecard_path))
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)
    forbidden = ("PySide6", "qfluentwidgets", "NepTrainKit.ui", "sqlalchemy", "NepTrainKit.core.dataset")
    violations = [name for name in imported if any(name == p or name.startswith(p + ".") for p in forbidden)]
    assert not violations, f"Unexpected imports in scorecard.py: {violations}"


def test_validation_service_line_count_converged():
    line_count = len(SERVICE_PATH.read_text(encoding="utf-8").splitlines())
    assert line_count < 1200, f"service.py has {line_count} lines (expected < 1200)"
    assert line_count < 1100, f"service.py has {line_count} lines (target < 1100)"


# -- pure unit tests for scorecard.py ------------------------------------------


def test_scorecard_compare_and_finite_metrics():
    assert compare(0.9, 1.0, "lower", 0.05) == "better"
    assert compare(1.03, 1.0, "lower", 0.05) == "same"
    assert compare(1.2, 1.0, "lower", 0.05) == "worse"
    assert compare(1.2, 1.0, "higher", 0.05) == "better"
    assert compare(-0.02, 0.0, "closer-to-zero", 0.05, abs_tolerance=0.05) == "same"
    assert compare(0.2, 0.5, "closer-to-zero", 0.05) == "better"
    assert compare(1.0, 2.0, "none", 0.05) is None
    assert compare(float("nan"), 1.0, "lower", 0.05) is None
    assert compare(1.0, float("inf"), "lower", 0.05) is None

    assert finite_metrics({"energy_rmse": 1.0, "force_rmse": None}) is True
    assert finite_metrics({}) is False
    assert finite_metrics({"energy_rmse": None}) is False
    assert finite_metrics({"energy_rmse": float("nan")}) is False
    assert finite_metrics({"energy_rmse": float("inf")}) is False


def test_scorecard_builds_payload_with_baseline_regressions_and_draft_purely():
    sets = [
        {
            "id": "set-efv",
            "name": "EFV",
            "protocol": "efv",
            "protocol_version": 2,
            "elements": ["Pb", "Te"],
            "summary": {"has_forces": True, "has_virials": False},
        }
    ]
    columns = build_scorecard_columns(sets)
    assert [c["metric"] for c in columns] == ["energy_rmse", "force_rmse"]
    protocol_version = columns[0]["protocol_version"]

    models = {
        1: {
            "id": 1,
            "name": "baseline",
            "content_hash": "h1" * 32,
            "project_id": 10,
            "starred": True,
            "energy": 1.0,
            "force": 20.0,
            "model_type": "NEP",
            "model_kind": "nep4",
            "elements": ["Pb", "Te"],
            "data_size": 100,
        },
        2: {
            "id": 2,
            "name": "regressed",
            "content_hash": "h2" * 32,
            "project_id": 10,
            "starred": False,
            "energy": None,
            "force": None,
            "model_type": "DeepMD",
            "model_kind": "deepmd_se_e2_a",
            "elements": ["Pb", "Te"],
            "data_size": None,
        },
        3: {
            "id": 3,
            "name": "nonfinite-legacy",
            "content_hash": "h3" * 32,
            "project_id": None,
            "starred": False,
            "energy": None,
            "force": None,
            "model_type": "NEP",
            "model_kind": "nep4",
            "elements": ["Pb", "Te"],
            "data_size": None,
        },
        4: {
            "id": 4,
            "name": "stale-protocol",
            "content_hash": "h4" * 32,
            "project_id": 10,
            "starred": False,
            "energy": None,
            "force": None,
            "model_type": "NEP",
            "model_kind": "nep4",
            "elements": ["Pb", "Te"],
            "data_size": None,
        },
        5: {
            "id": 5,
            "name": "incompatible-elements",
            "content_hash": "h5" * 32,
            "project_id": 10,
            "starred": False,
            "energy": None,
            "force": None,
            "model_type": "NEP",
            "model_kind": "nep4",
            "elements": ["Fe"],
            "data_size": None,
        },
    }
    runs = [
        {
            "id": "r1",
            "model_id": 1,
            "set_id": "set-efv",
            "protocol_version": protocol_version,
            "status": "succeeded",
            "metrics": {"energy_rmse": 2.0, "force_rmse": 40.0},
            "error": "",
        },
        {
            "id": "r2",
            "model_id": 2,
            "set_id": "set-efv",
            "protocol_version": protocol_version,
            "status": "succeeded",
            "metrics": {"energy_rmse": 1.0, "force_rmse": 60.0},
            "error": "",
        },
        {
            "id": "r3",
            "model_id": 3,
            "set_id": "set-efv",
            "protocol_version": protocol_version,
            "status": "succeeded",
            "metrics": {"energy_rmse": float("nan"), "force_rmse": 30.0},
            "error": "",
        },
        {
            "id": "r4",
            "model_id": 4,
            "set_id": "set-efv",
            "protocol_version": protocol_version - 1,
            "status": "succeeded",
            "metrics": {"energy_rmse": 1.5, "force_rmse": 35.0},
            "error": "",
        },
    ]
    draft = ModelDraft(MODEL_HEADER.encode(), "/tmp/draft/nep.txt", model_type="NEP", model_kind="nep4", elements=("Te", "Pb"))
    card = build_scorecard(
        suite={"id": 7, "name": "PbTe", "baseline_model_id": 1},
        sets=sets,
        models=models,
        runs=runs,
        project_names={10: "Production"},
        run_model_ids=[1, 2, 3, 4],
        tolerance=DEFAULT_TOLERANCE,
        draft=draft,
    )
    assert card["tolerance"] == DEFAULT_TOLERANCE
    row_by_id = {row["model_id"]: row for row in card["rows"]}
    assert 5 not in row_by_id  # incompatible elements excluded when not explicitly included
    assert row_by_id[1]["is_baseline"] is True
    assert row_by_id[1]["project_name"] == "Production"
    assert row_by_id[1]["complete"] is True
    assert row_by_id[1]["comparison_complete"] is True
    assert [c["verdict"] for c in row_by_id[1]["cells"]] == [None, None]

    assert row_by_id[2]["regressions"] == 1
    assert [c["verdict"] for c in row_by_id[2]["cells"]] == ["better", "worse"]
    assert row_by_id[2]["complete"] is True and row_by_id[2]["comparison_complete"] is True

    assert row_by_id[3]["temporary"] is True
    assert row_by_id[3]["failed_sets"] == 1
    assert row_by_id[3]["complete"] is False
    assert all(cell["status"] == "failed" for cell in row_by_id[3]["cells"])

    assert all(cell["status"] == "missing" and cell["previous_version"] == protocol_version - 1 for cell in row_by_id[4]["cells"])
    assert row_by_id[0]["name"] == "draft" and row_by_id[0]["temporary"] is True

    with pytest.raises(ValueError, match="Unknown model version: 999"):
        build_scorecard(suite=None, sets=[], models=models, runs=[], project_names={}, model_ids=[999])


def test_scorecard_finalize_and_environment_helpers():
    model = {"content_hash": "a" * 64, "model_type": "UnknownPot"}
    benchmark = {"object_hash": "b" * 64, "source_ref": {}, "summary": {"label_counts": {}}}
    protocol = SimpleNamespace(kind="efv", mode="fixed_geometry")

    env = build_evaluation_environment(
        model,
        benchmark,
        protocol,
        adapter=None,
        requested_backend="cpu",
        package_version_fn=lambda name: f"v-{name}",
        offline=True,
    )
    assert env["requested_backend"] == "offline"
    assert env["backend"] == "offline"
    assert env["adapter"] == "UnknownPot"

    evaluation = SimpleNamespace(
        metrics={"energy_rmse": 1.25},
        details={"label_counts": {"energy": {"frames": 2, "evaluated_components": 2}}},
        warnings=[],
    )
    metrics, payload = finalize_evaluation_result(
        model, benchmark, protocol, [[1, 2], [1, 2]], evaluation, env, cache_warning="stale cache"
    )
    assert metrics == {"energy_rmse": 1.25}
    assert env["reference_label_counts"] == {"energy": {"frames": 2}}
    assert payload["details"]["evaluation_scope"]["atom_counts"] == [2, 2]
    assert any("stale cache" in w for w in payload["warnings"])

    bad_eval = SimpleNamespace(metrics={"energy_rmse": float("inf")}, details={}, warnings=[])
    with pytest.raises(ValueError, match="finite"):
        finalize_evaluation_result(model, benchmark, protocol, [[1]], bad_eval, env)


# -- model_registry unit tests & dual-path convergence -------------------------


def test_model_registry_fingerprinting_and_capabilities(tmp_path: Path):
    run_dir = tmp_path / "run_alpha"
    run_dir.mkdir()
    nep_path = run_dir / "nep.txt"
    nep_path.write_text(MODEL_HEADER)

    adapter, resolved = resolve_local_model_path(run_dir, model_type="NEP")
    assert adapter.model_type == "NEP"
    assert resolved == nep_path.resolve()

    info = fingerprint_model_file(run_dir, model_type="NEP")
    assert info.model_type == "NEP"
    assert info.model_kind == "nep4"
    assert info.elements == ("Te", "Pb")
    assert info.content_hash == sha256_bytes(nep_path.read_bytes())

    with pytest.raises(ValueError, match="local NEP"):
        resolve_local_model_path("https://example.com/nep.txt", model_type="NEP")

    nep_caps = model_capabilities({"model_type": "NEP", "model_kind": "nep4_spin", "elements": ["Te", "Pb"]})
    assert nep_caps.is_spin is True and nep_caps.supports_live_energy is True

    dp_caps = model_capabilities({"model_type": "DeepMD", "model_kind": "deepmd_se_e2_a", "elements": ["Pb", "Te"]})
    assert dp_caps.supports_live_energy is False and dp_caps.supports_reference_free_diagnostic is False

    unknown_caps = model_capabilities({"model_type": "CustomPot", "model_kind": "custom_spin", "elements": ["Fe"]})
    assert unknown_caps.is_spin is True and unknown_caps.supports_live_energy is False


def test_model_service_and_validation_service_share_registry_truth_and_deduplicate(tmp_path: Path):
    assert not hasattr(ModelService, "add_version_from_path")
    assert SCHEMA_VERSION == 4

    service = ValidationService(Library(tmp_path / "lib"))
    projects = ProjectService(service.db)
    models = ModelService(service.db)
    project = projects.create_project("UnifiedRegistry")
    assert project is not None

    # 1. NEP registered via ModelService (passing directory + lowercase model_type)
    run_dir = tmp_path / "nep_run"
    run_dir.mkdir()
    nep_path = run_dir / "nep.txt"
    nep_path.write_text(MODEL_HEADER + "weights-v1\n")

    added = models.add_version(
        project_id=project.id,
        name="nep-v1",
        model_type="nep",
        model_path=run_dir,
        notes="registered via ModelService",
    )
    expected_hash = sha256_bytes(nep_path.read_bytes())
    assert added.content_hash == expected_hash
    assert added.model_type == "NEP"
    assert added.model_kind == "nep4"
    assert added.elements == ["Te", "Pb"]
    assert added.source_path == str(nep_path.resolve())
    assert service.model_file(added.id).read_bytes() == nep_path.read_bytes()

    # Capturing the exact same model into the same project deduplicates onto the existing record.
    captured = service.capture_model(nep_path, project_id=project.id)
    assert captured["id"] == added.id
    assert captured["content_hash"] == added.content_hash == expected_hash
    assert captured["model_kind"] == added.model_kind == "nep4"
    assert captured["elements"] == added.elements == ["Te", "Pb"]
    assert len(service.models()) == 1
    assert service.capabilities(service.get_model(added.id)) == service.capabilities(captured)
    assert model_capabilities(service.get_model(added.id)) == service.capabilities(captured)

    # 2. DeepMD manifest registered via ModelService then captured via ValidationService
    dp_path = tmp_path / "deepmd.json"
    dp_path.write_bytes(_deepmd_manifest(("Pb", "Te"), "deepmd_se_e2_a"))
    dp_added = models.add_version(
        project_id=project.id,
        name="dp-v1",
        model_type="DeepMD",
        model_path=dp_path,
    )
    dp_captured = service.capture_model(dp_path, project_id=project.id)
    assert dp_captured["id"] == dp_added.id
    assert dp_captured["content_hash"] == dp_added.content_hash == sha256_bytes(dp_path.read_bytes())
    assert dp_captured["model_type"] == "DeepMD"
    assert dp_captured["elements"] == ["Pb", "Te"]
    assert service.capabilities(dp_captured) == service.capabilities(service.get_model(dp_added.id))
    assert service.capabilities(dp_captured).supports_live_energy is False

    # 3. Reverse order: capture_model first, then ModelService.add_version keeps hash & capabilities identical
    nep_v2 = tmp_path / "nep_v2.txt"
    nep_v2.write_text(MODEL_HEADER + "weights-v2\n")
    first = service.capture_model(nep_v2, project_id=project.id, name="captured-first", auto=False)
    second = models.add_version(
        project_id=project.id,
        name="manual-alias",
        model_type="NEP",
        model_path=nep_v2,
        parent_id=first["id"],
    )
    assert second.id != first["id"]
    assert second.content_hash == first["content_hash"]
    assert second.model_kind == first["model_kind"]
    assert second.elements == first["elements"]
    assert service.model_file(second.id) == service.model_file(first["id"])
    assert service.capabilities(service.get_model(second.id)) == service.capabilities(first)

    # 4. Offline/remote paths remain accepted by ModelService.add_version without snapshots
    remote = models.add_version(
        project_id=project.id,
        name="remote-entry",
        model_type="NEP",
        model_path="https://example.com/nep.txt",
    )
    assert remote.content_hash is None

    # 5. DeepMD modify_model with changed bytes creates a child version via shared model_registry
    dp_v2 = tmp_path / "deepmd_v2.json"
    dp_v2.write_bytes(_deepmd_manifest(("Pb", "Te", "Se"), "deepmd_dpa2"))
    dp_updated = models.modify_model(dp_added.id, model_path=str(dp_v2))
    assert dp_updated.id != dp_added.id
    assert dp_updated.parent_id == dp_added.id
    assert dp_updated.model_type == "DeepMD"
    assert dp_updated.model_kind == "deepmd_dpa2"
    assert dp_updated.elements == ["Pb", "Te", "Se"]
    assert dp_updated.content_hash == sha256_bytes(dp_v2.read_bytes())


def test_reexports_preserved_on_service_module():
    from NepTrainKit.core.validation import service as service_module

    assert service_module.ModelDraft is model_registry.ModelDraft
    assert service_module.ModelRemovedDuringValidation is model_registry.ModelRemovedDuringValidation
    assert service_module.INBOX_PROJECT == model_registry.INBOX_PROJECT
    assert service_module.parse_model_header is model_registry.parse_model_header
    assert service_module.find_model_files is model_registry.find_model_files
    assert service_module.compare is scorecard.compare
    assert service_module.DEFAULT_TOLERANCE == scorecard.DEFAULT_TOLERANCE


def test_validation_service_backend_default_none_and_controller_sync(tmp_path: Path, monkeypatch):
    from PySide6.QtWidgets import QApplication, QWidget
    from NepTrainKit.config import Config
    from NepTrainKit.core.validation import library as library_module
    from NepTrainKit.ui.views.validation_controller import ValidationController
    from NepTrainKit.ui.views.validation_state import ValidationWorkspaceState

    prev_backend = Config.get("nep", "backend")
    try:
        Config.set("nep", "backend", "cpu")
        lib = Library(tmp_path / "backend-lib")
        assert ValidationService(lib).backend == "auto"
        assert ValidationService(lib, backend=None).backend == "cpu"

        monkeypatch.setattr(library_module, "get_library", lambda: lib)
        QApplication.instance() or QApplication([])
        host = QWidget()
        controller = ValidationController(host, ValidationWorkspaceState())
        svc = controller.service()
        assert svc.backend == "cpu"

        Config.set("nep", "backend", "auto")
        assert controller.service() is svc
        assert svc.backend == "auto"
    finally:
        if prev_backend is None:
            Config.delete("nep", "backend")
        else:
            Config.set("nep", "backend", prev_backend)
