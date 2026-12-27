"""Tests for headless ``nepkit audit`` and ``nepkit cards`` CLI & core APIs."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from NepTrainKit.cli import run_cli
from NepTrainKit.core.audit.summary_json import (
    AUDIT_SUMMARY_SCHEMA_VERSION,
    build_audit_summary_payload,
    run_headless_audit,
)
from NepTrainKit.core.cards.catalog import (
    CARD_CATALOG_SCHEMA_VERSION,
    build_card_catalog,
)
from NepTrainKit.core.cards.params import has_legacy_migration
from NepTrainKit.core.workflow import CARD_REGISTRY, CONTAINER_CARDS

NEP_DATA_DIR = PROJECT_ROOT / "tests" / "data" / "nep"
TRAIN_XYZ = NEP_DATA_DIR / "train.xyz"
NEP_TXT = NEP_DATA_DIR / "nep.txt"


def _isolated_env(tmp_path: Path) -> dict[str, str]:
    env = os.environ.copy()
    env.update(
        {
            "PYTHONPATH": str(SRC_PATH),
            "HOME": str(tmp_path / "home"),
            "XDG_CONFIG_HOME": str(tmp_path / "config"),
            "LOCALAPPDATA": str(tmp_path / "localappdata"),
            "NEPTRAINKIT_LIBRARY": str(tmp_path / "library"),
            "NEPTRAINKIT_RUNTIME_ROOT": str(tmp_path / "runtime"),
        }
    )
    return env


def _write_spin_and_zero_contact_fixture(tmp_path: Path) -> tuple[Path, Path]:
    """Create a 2-frame EXTXYZ with Fe-Cu separated beyond angular cutoff and spins."""
    xyz_path = tmp_path / "spin_pair_fixture.xyz"
    # 20 A cubic cell; Fe atoms clustered near z=0, Cu atom at z=10 (> 4 A angular cutoff).
    frame_1 = "\n".join(
        [
            "4",
            'Lattice="20.0 0.0 0.0 0.0 20.0 0.0 0.0 0.0 20.0" '
            'Properties=species:S:1:pos:R:3:force:R:3:spin:R:3 '
            'energy=-16.0 Config_type="fm_separated" pbc="T T T"',
            "Fe 0.0 0.0 0.0 0.01 0.0 0.0 0.0 0.0 2.2",
            "Fe 2.4 0.0 0.0 -0.01 0.0 0.0 0.0 0.0 2.2",
            "Fe 0.0 2.4 0.0 0.0 0.01 0.0 0.0 0.0 2.2",
            "Cu 10.0 10.0 10.0 0.0 0.0 0.0 0.0 0.0 0.0",
        ]
    )
    frame_2 = "\n".join(
        [
            "4",
            'Lattice="20.0 0.0 0.0 0.0 20.0 0.0 0.0 0.0 20.0" '
            'Properties=species:S:1:pos:R:3:force:R:3:spin:R:3 '
            'energy=-15.5 Config_type="fm_separated" pbc="T T T"',
            "Fe 0.0 0.0 0.0 0.02 0.0 0.0 0.0 0.0 2.1",
            "Fe 2.45 0.0 0.0 -0.02 0.0 0.0 0.0 0.0 2.1",
            "Fe 0.0 2.45 0.0 0.0 0.02 0.0 0.0 0.0 2.1",
            "Cu 10.0 10.0 10.0 0.0 0.0 0.0 0.0 0.0 0.0",
        ]
    )
    xyz_path.write_text(frame_1 + "\n" + frame_2 + "\n", encoding="utf-8")

    nep_path = tmp_path / "fe_cu_nep.txt"
    nep_path.write_text(
        "nep4 2 Fe Cu\ncutoff 6.0 4.0 8 4\n",
        encoding="utf-8",
    )
    return xyz_path, nep_path


class TestAuditSummaryPayload:
    def test_real_dataset_summary_structure_and_metrics(self):
        audit_run = run_headless_audit(TRAIN_XYZ, model_path=NEP_TXT)
        payload = build_audit_summary_payload(audit_run, model_path=NEP_TXT)

        assert payload["schema_version"] == AUDIT_SUMMARY_SCHEMA_VERSION == 1
        assert payload["privacy"]["include_paths"] is False
        assert payload["privacy"]["include_structure_indices"] is True
        assert payload["privacy"]["raw_coordinates_omitted"] is True
        assert "source" not in payload

        overview = payload["overview"]
        assert overview["structure_count"] == 25
        assert overview["source_structure_count"] == 25
        assert overview["elements"] == ["Pb", "Te"]
        assert overview["composition_point_count"] == 1
        assert overview["atom_count_range"] == {"min": 250, "max": 250}
        assert overview["label_counts"] == {"energy": 25, "force": 25, "virial": 0}
        assert overview["data_quality"]["blocker_count"] == 0
        assert overview["phase_distribution"]["status"] == "complete"
        assert overview["phase_distribution"]["analyzed_structure_count"] == 25
        assert overview["phase_distribution"]["structure_phases"]
        assert overview["magnetic_distribution"]["status"] in {"no-spin", "unavailable"}
        assert overview["magnetic_distribution"]["analyzed_structure_count"] == 0

        dim_ids = [dim["id"] for dim in payload["dimensions"]]
        assert dim_ids == [
            "data_quality",
            "composition",
            "config_types",
            "label_ranges",
            "local_chemistry",
            "pair_contacts",
        ]
        assert payload["disclaimer"]
        assert isinstance(payload["findings"], list)
        assert len(payload["findings"]) >= 2
        for finding in payload["findings"]:
            assert {
                "id",
                "code",
                "title",
                "dimension",
                "kind",
                "severity",
                "summary",
                "affected_structure_count",
                "sample_structure_indices",
                "structure_indices_truncated",
            } <= set(finding)

    def test_privacy_redaction_default_vs_include_paths(self, tmp_path):
        secret_dir = tmp_path / "secret_project_alpha_9472"
        secret_dir.mkdir()
        ds_copy = secret_dir / "confidential_dataset_9472.xyz"
        model_copy = secret_dir / "proprietary_model_9472.txt"
        shutil.copy2(TRAIN_XYZ, ds_copy)
        shutil.copy2(NEP_TXT, model_copy)

        audit_run = run_headless_audit(
            ds_copy,
            model_path=model_copy,
            dataset_id="TopSecretProject_9472",
            include_phase=False,
            include_magnetism=False,
        )

        redacted = build_audit_summary_payload(audit_run, model_path=model_copy)
        raw_redacted = json.dumps(redacted, ensure_ascii=False)
        assert "source" not in redacted
        for sensitive in (
            str(tmp_path),
            "secret_project_alpha_9472",
            "confidential_dataset_9472.xyz",
            "proprietary_model_9472.txt",
            "TopSecretProject_9472",
        ):
            assert sensitive not in raw_redacted

        with_paths = build_audit_summary_payload(
            audit_run,
            include_paths=True,
            model_path=model_copy,
        )
        assert with_paths["privacy"]["include_paths"] is True
        assert with_paths["source"]["source_path"] == str(ds_copy)
        assert with_paths["source"]["model_path"] == str(model_copy)
        assert with_paths["source"]["dataset_id"] == "TopSecretProject_9472"

    def test_structure_index_controls(self):
        audit_run = run_headless_audit(
            TRAIN_XYZ,
            model_path=NEP_TXT,
            include_phase=False,
            include_magnetism=False,
        )
        no_idx = build_audit_summary_payload(
            audit_run,
            include_structure_indices=False,
        )
        assert no_idx["privacy"]["include_structure_indices"] is False
        assert no_idx["findings"]
        for finding in no_idx["findings"]:
            assert "sample_structure_indices" not in finding
            assert "structure_indices_truncated" not in finding

        capped = build_audit_summary_payload(
            audit_run,
            include_structure_indices=True,
            max_index_samples=1,
        )
        truncated_any = False
        for finding in capped["findings"]:
            assert len(finding["sample_structure_indices"]) <= 1
            if finding["affected_structure_count"] > 1:
                assert finding["structure_indices_truncated"] is True
                truncated_any = True
        assert truncated_any

    def test_zero_contact_pairs_and_spin_summary(self, tmp_path):
        xyz_path, nep_path = _write_spin_and_zero_contact_fixture(tmp_path)
        audit_run = run_headless_audit(xyz_path, model_path=nep_path)
        payload = build_audit_summary_payload(audit_run)

        local_chem = payload["local_chemistry"]
        if local_chem["status"] == "available":
            pair_contacts = local_chem["pair_contacts"]
            assert pair_contacts["zero_contact_pair_count"] >= 1
            zero_pairs = {(item["scope"], item["pair"]) for item in pair_contacts["zero_contact_pairs"]}
            assert ("angular", "Fe-Cu") in zero_pairs

        magnetic = payload["overview"]["magnetic_distribution"]
        assert magnetic["status"] in {"complete", "unavailable"}
        if magnetic["status"] == "complete":
            assert magnetic["analyzed_structure_count"] == 2
            assert magnetic["orders"]

    def test_plain_xyz_without_extxyz_header_is_supported(self, tmp_path):
        plain_xyz = tmp_path / "water_plain.xyz"
        plain_xyz.write_text(
            "3\nwater molecule\n"
            "O 0.0 0.0 0.0\n"
            "H 0.96 0.0 0.0\n"
            "H -0.24 0.93 0.0\n",
            encoding="utf-8",
        )
        audit_run = run_headless_audit(
            plain_xyz,
            include_phase=False,
            include_magnetism=False,
        )
        payload = build_audit_summary_payload(audit_run)
        assert payload["overview"]["structure_count"] == 1
        assert payload["overview"]["elements"] == ["H", "O"]

    def test_data_quality_blocker_and_no_model_audit(self, tmp_path):
        collision_xyz = tmp_path / "collision_and_dup.xyz"
        # Two identical frames with conflicting energy labels AND overlapping atoms (< 0.5 A)
        frame_a = "\n".join(
            [
                "2",
                'Lattice="10.0 0.0 0.0 0.0 10.0 0.0 0.0 0.0 10.0" '
                'Properties=species:S:1:pos:R:3 energy=-1.0 pbc="T T T"',
                "Si 0.0 0.0 0.0",
                "Si 0.2 0.0 0.0",
            ]
        )
        frame_b = "\n".join(
            [
                "2",
                'Lattice="10.0 0.0 0.0 0.0 10.0 0.0 0.0 0.0 10.0" '
                'Properties=species:S:1:pos:R:3 energy=-5.0 pbc="T T T"',
                "Si 0.0 0.0 0.0",
                "Si 0.2 0.0 0.0",
            ]
        )
        collision_xyz.write_text(frame_a + "\n" + frame_b + "\n", encoding="utf-8")

        audit_run = run_headless_audit(
            collision_xyz,
            include_phase=False,
            include_magnetism=False,
        )
        payload = build_audit_summary_payload(audit_run)
        assert payload["fingerprints"]["model"] == ""
        assert payload["local_chemistry"]["status"] == "unavailable"
        assert payload["local_chemistry"]["pair_contacts"]["status"] == "unavailable"
        assert payload["overview"]["data_quality"]["blocker_count"] >= 1
        assert payload["overview"]["finding_counts"]["readiness"] == "action_required"
        finding_ids = {item["id"] for item in payload["findings"]}
        assert "data_quality:label_conflicts" in finding_ids
        assert "data_quality:exact_duplicates" in finding_ids
        blockers = [item for item in payload["findings"] if item["kind"] == "blocker"]
        assert blockers
        assert all(item["severity"] == "high" for item in blockers)


class TestAuditCli:
    def test_audit_cli_text_and_json_and_output_file(self, tmp_path, capsys):
        secret_dir = tmp_path / "hidden_dir_cli_8821"
        secret_dir.mkdir()
        ds_copy = secret_dir / "dataset_cli_8821.xyz"
        model_copy = secret_dir / "model_cli_8821.txt"
        shutil.copy2(TRAIN_XYZ, ds_copy)
        shutil.copy2(NEP_TXT, model_copy)

        # Text output: ASCII-safe, human-first, and redacted by default.
        code = run_cli(["audit", str(ds_copy), "--model", str(model_copy), "--no-phase", "--no-magnetism"])
        assert code == 0
        text_out = capsys.readouterr().out
        assert text_out.isascii()
        text_out.encode("cp936")
        assert "Training Set Audit:" in text_out
        assert "Overview" in text_out
        assert "Pb, Te" in text_out
        assert "indices:" in text_out
        assert "Dimensions" not in text_out
        assert "Note:" in text_out
        assert "hidden_dir_cli_8821" not in text_out
        assert "dataset_cli_8821.xyz" not in text_out

        # Verbose text mode exposes the Dimensions breakdown.
        code = run_cli(["audit", str(ds_copy), "--no-phase", "--no-magnetism", "-v"])
        assert code == 0
        verbose_out = capsys.readouterr().out
        assert "Dimensions" in verbose_out
        assert "data_quality" in verbose_out

        # JSON output + atomic file write (-o) with default privacy redaction.
        out_json = tmp_path / "exports" / "audit_summary.json"
        code = run_cli(
            [
                "audit",
                str(ds_copy),
                "--model",
                str(model_copy),
                "--scope",
                "all",
                "--no-phase",
                "--no-magnetism",
                "--json",
                "-o",
                str(out_json),
            ]
        )
        assert code == 0
        stdout_raw = capsys.readouterr().out
        stdout_payload = json.loads(stdout_raw)
        file_raw = out_json.read_text(encoding="utf-8")
        file_payload = json.loads(file_raw)
        assert stdout_payload == file_payload
        assert list(out_json.parent.iterdir()) == [out_json]

        assert file_payload["schema_version"] == 1
        assert file_payload["scope"]["kind"] == "all"
        assert file_payload["overview"]["phase_distribution"]["status"] == "pending"
        assert file_payload["overview"]["magnetic_distribution"]["status"] == "pending"
        assert "source" not in file_payload
        for leaked in (str(tmp_path), "hidden_dir_cli_8821", "dataset_cli_8821.xyz", "model_cli_8821.txt"):
            assert leaked not in stdout_raw
            assert leaked not in file_raw

        # Explicit --include-paths retains paths.
        code = run_cli(
            [
                "audit",
                str(ds_copy),
                "--model",
                str(model_copy),
                "--no-phase",
                "--no-magnetism",
                "--include-paths",
                "--json",
            ]
        )
        assert code == 0
        with_paths = json.loads(capsys.readouterr().out)
        assert with_paths["privacy"]["include_paths"] is True
        assert with_paths["source"]["source_path"] == str(ds_copy)
        assert with_paths["source"]["model_path"] == str(model_copy)

    def test_audit_cli_fail_on_gate_exit_codes(self, tmp_path, capsys):
        collision_xyz = tmp_path / "blocker.xyz"
        collision_xyz.write_text(
            "\n".join(
                [
                    "2",
                    'Lattice="10.0 0.0 0.0 0.0 10.0 0.0 0.0 0.0 10.0" '
                    'Properties=species:S:1:pos:R:3 energy=-1.0 pbc="T T T"',
                    "Fe 0.0 0.0 0.0",
                    "Fe 0.01 0.0 0.0",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        assert run_cli(["audit", str(collision_xyz), "--no-phase", "--no-magnetism"]) == 0
        out = capsys.readouterr().out
        assert "ACTION REQUIRED" in out
        assert "[BLOCKER / high]" in out
        assert "indices: 0" in out

        assert run_cli(["audit", str(collision_xyz), "--no-phase", "--no-magnetism", "--fail-on", "blocker"]) == 1
        capsys.readouterr()
        assert run_cli(["audit", str(collision_xyz), "--no-phase", "--no-magnetism", "--fail-on", "review"]) == 1
        capsys.readouterr()

        # Review-only dataset passes --fail-on blocker but fails --fail-on review.
        assert run_cli(["audit", str(TRAIN_XYZ), "--no-phase", "--no-magnetism", "--fail-on", "blocker"]) == 0
        capsys.readouterr()
        assert run_cli(["audit", str(TRAIN_XYZ), "--no-phase", "--no-magnetism", "--fail-on", "review"]) == 1
        capsys.readouterr()

    def test_audit_cli_errors_return_exit_code_2(self, tmp_path, capsys):
        assert run_cli(["audit", str(tmp_path / "does_not_exist.xyz")]) == 2
        err = capsys.readouterr().err
        assert err.startswith("error:")
        assert "Traceback" not in err

        assert run_cli(["audit", str(TRAIN_XYZ), "--model", str(tmp_path / "missing_nep.txt")]) == 2
        err = capsys.readouterr().err
        assert err.startswith("error:")
        assert "Traceback" not in err

    def test_audit_cli_atomic_write_failure_preserves_existing_file(self, tmp_path, monkeypatch, capsys):
        target = tmp_path / "existing.json"
        target.write_text('{"preserved": true}\n', encoding="utf-8")

        def fail_replace(*_args, **_kwargs):
            raise OSError("simulated replace failure")

        monkeypatch.setattr("NepTrainKit.core.io.atomic.os.replace", fail_replace)
        code = run_cli(
            [
                "audit",
                str(TRAIN_XYZ),
                "--no-phase",
                "--no-magnetism",
                "-o",
                str(target),
            ]
        )
        assert code == 2
        assert capsys.readouterr().err.startswith("error:")
        assert target.read_text(encoding="utf-8") == '{"preserved": true}\n'
        assert list(tmp_path.iterdir()) == [target]


class TestCardCatalogAndCli:
    def test_full_catalog_covers_all_42_cards_and_containers(self, capsys):
        code = run_cli(["cards", "--json"])
        assert code == 0
        catalog = json.loads(capsys.readouterr().out)

        assert catalog["schema_version"] == CARD_CATALOG_SCHEMA_VERSION == 1
        assert catalog["workflow_schema"] == 2
        assert len(CARD_REGISTRY) == 42
        expected_classes = set(CARD_REGISTRY) | set(CONTAINER_CARDS)
        actual_classes = {item["card_class"] for item in catalog["cards"]}
        assert actual_classes == expected_classes
        assert catalog["card_count"] == len(expected_classes) == 44
        assert catalog["total_registered_cards"] == 44

        by_class = {item["card_class"]: item for item in catalog["cards"]}

        # Container cards
        assert by_class["CardGroup"]["kind"] == "group"
        assert by_class["CardGroup"]["requires_input"] is None
        assert by_class["CardGroup"]["params_class"] is None
        assert by_class["CardGroup"]["supports_legacy_migration"] is False

        assert by_class["WorkflowFork"]["kind"] == "fork"
        assert by_class["WorkflowFork"]["requires_input"] is None
        assert by_class["WorkflowFork"]["params_class"] is None
        assert by_class["WorkflowFork"]["supports_legacy_migration"] is False

        # Every registered card matches registry metadata and legacy migration contract
        for card_class, (_om, _on, _pm, params_name, kind) in CARD_REGISTRY.items():
            entry = by_class[card_class]
            assert entry["kind"] == kind
            assert entry["requires_input"] is (kind != "generator")
            assert entry["params_class"] == params_name
            assert entry["supports_legacy_migration"] is has_legacy_migration(params_name)
            assert entry["fields"], f"{card_class} should expose at least one parameter field"

        # Detailed field verification: Literal enums, defaults, bounds, units, required fields
        supercell_fields = {f["name"]: f for f in by_class["SuperCellCard"]["fields"]}
        assert supercell_fields["mode"]["choices"] == ["scale", "cell", "max_atoms"]
        assert supercell_fields["mode"]["default"] == "scale"
        assert supercell_fields["output_mode"]["choices"] == ["single", "enumerate"]
        assert supercell_fields["target_policy"]["choices"] == ["at_least", "at_most"]
        assert supercell_fields["super_scale"]["default"] == [3, 3, 3]
        assert supercell_fields["target_cell"]["unit"] == "Å"
        assert supercell_fields["max_atoms"]["bounds"] == {"min": 1}

        bain_fields = {f["name"]: f for f in by_class["BainPathCard"]["fields"]}
        assert bain_fields["axis"]["choices"] == ["x", "y", "z"]
        assert bain_fields["coordinate_mode"]["choices"] == ["relative_ca", "axis_scale"]
        assert bain_fields["mode"]["choices"] == ["constant_volume", "scale_volume", "free_c"]
        assert bain_fields["ca_range"]["bounds"]["start_gt"] == 0.0

        perturb_fields = {f["name"]: f for f in by_class["PerturbCard"]["fields"]}
        assert perturb_fields["engine_type"]["choices"] == [0, 1]
        assert perturb_fields["max_distance"]["unit"] == "Å"
        assert perturb_fields["max_distance"]["bounds"] == {"min": 0.0}

        strain_fields = {f["name"]: f for f in by_class["CellStrainCard"]["fields"]}
        assert strain_fields["x_range"]["unit"] == "%"
        assert strain_fields["x_range"]["bounds"]["kind"] == "triplet"

        shear_angle_fields = {f["name"]: f for f in by_class["ShearAngleCard"]["fields"]}
        assert shear_angle_fields["alpha_range"]["unit"] == "°"

        mag_fields = {f["name"]: f for f in by_class["SetMagneticMomentsCard"]["fields"]}
        assert mag_fields["default_moment"]["unit"] == "μB"

        fps_fields = {f["name"]: f for f in by_class["FPSFilterDataCard"]["fields"]}
        assert fps_fields["nep_path"]["required"] is True
        assert fps_fields["nep_path"]["default"] is None
        assert fps_fields["backend"]["choices"] == ["auto", "cpu", "cuda"]
        assert fps_fields["strategy"]["choices"] == ["global", "element_set", "physics"]
        assert fps_fields["min_distance"]["unit"] is None  # descriptor distance, not Angstrom

        geom_fields = {f["name"]: f for f in by_class["GeometryFilterCard"]["fields"]}
        assert geom_fields["min_pair_distance"]["unit"] == "Å"
        assert geom_fields["min_density"]["unit"] == "g/cm³"

    def test_cards_cli_filtering_and_text_output(self, capsys):
        # --kind filter
        assert run_cli(["cards", "--kind", "generator", "--json"]) == 0
        gen_payload = json.loads(capsys.readouterr().out)
        assert {item["card_class"] for item in gen_payload["cards"]} == {
            "CrystalPrototypeBuilderCard",
            "OrderedAlloyPrototypeCard",
        }

        assert run_cli(["cards", "--kind", "group", "--kind", "fork", "--json"]) == 0
        container_payload = json.loads(capsys.readouterr().out)
        assert {item["card_class"] for item in container_payload["cards"]} == {
            "CardGroup",
            "WorkflowFork",
        }

        # --card filter (space-separated and repeated)
        assert run_cli(["cards", "--card", "SuperCellCard", "PerturbCard", "--json"]) == 0
        subset = json.loads(capsys.readouterr().out)
        assert [item["card_class"] for item in subset["cards"]] == [
            "PerturbCard",
            "SuperCellCard",
        ]

        assert run_cli(["cards", "--card", "PerturbCard", "--card", "CardGroup", "--json"]) == 0
        subset2 = json.loads(capsys.readouterr().out)
        assert [item["card_class"] for item in subset2["cards"]] == [
            "CardGroup",
            "PerturbCard",
        ]

        # Human-readable text modes stay ASCII-safe
        assert run_cli(["cards", "--kind", "dataset"]) == 0
        list_text = capsys.readouterr().out
        assert list_text.isascii()
        assert "FPSFilterDataCard" in list_text
        assert "GeometryFilterCard" in list_text

        assert run_cli(["cards", "--card", "SuperCellCard"]) == 0
        detail_text = capsys.readouterr().out
        assert detail_text.isascii()
        assert "SuperCellCard" in detail_text
        assert "target_cell" in detail_text

        # Empty intersection of valid --card and --kind succeeds cleanly
        assert run_cli(["cards", "--card", "SuperCellCard", "--kind", "generator", "--json"]) == 0
        empty_payload = json.loads(capsys.readouterr().out)
        assert empty_payload["card_count"] == 0
        assert empty_payload["cards"] == []

        # Unknown card fails cleanly with exit code 2
        assert run_cli(["cards", "--card", "NonExistentCard"]) == 2
        err = capsys.readouterr().err
        assert err.startswith("error:")
        assert "NonExistentCard" in err

    def test_catalog_metadata_tables_match_real_params_fields(self):
        import dataclasses
        import importlib

        from NepTrainKit.core.cards.catalog import FIELD_UNIT_METADATA
        from NepTrainKit.core.cards.params import (
            _PARAMS_BOUNDS_METADATA,
            _PARAMS_CHOICES_METADATA,
        )

        fields_by_params: dict[str, set[str]] = {}
        for _om, _on, params_mod, params_name, _kind in CARD_REGISTRY.values():
            params_cls = getattr(importlib.import_module(params_mod), params_name)
            fields_by_params[params_name] = {f.name for f in dataclasses.fields(params_cls)}

        for params_name, field_name in FIELD_UNIT_METADATA:
            assert params_name in fields_by_params, f"Unknown params class: {params_name}"
            assert field_name in fields_by_params[params_name], f"Unknown field: {params_name}.{field_name}"

        for params_name, bounds in _PARAMS_BOUNDS_METADATA.items():
            assert params_name in fields_by_params, f"Unknown params class: {params_name}"
            for field_name in bounds:
                assert field_name in fields_by_params[params_name], f"Unknown bound field: {params_name}.{field_name}"

        for params_name, choices in _PARAMS_CHOICES_METADATA.items():
            assert params_name in fields_by_params, f"Unknown params class: {params_name}"
            for field_name in choices:
                assert field_name in fields_by_params[params_name], f"Unknown choice field: {params_name}.{field_name}"

    def test_literal_ssot_choices_and_no_duplicate_static_metadata(self):
        import dataclasses
        import importlib
        import typing

        from NepTrainKit.core.cards.params import (
            _PARAMS_CHOICES_METADATA,
            extract_literal_choices,
            get_params_choices_metadata,
        )

        catalog = build_card_catalog()
        by_class = {item["card_class"]: item for item in catalog["cards"]}

        # Static choice overrides must never duplicate fields already annotated with Literal.
        assert set(_PARAMS_CHOICES_METADATA) == {"CellStrainParams"}
        assert set(_PARAMS_CHOICES_METADATA["CellStrainParams"]) == {"axes"}

        literal_field_count = 0
        for card_class, (_om, _on, params_mod, params_name, _kind) in CARD_REGISTRY.items():
            params_cls = getattr(importlib.import_module(params_mod), params_name)
            hints = typing.get_type_hints(params_cls)
            catalog_fields = {f["name"]: f for f in by_class[card_class]["fields"]}
            resolved_choices = get_params_choices_metadata(params_cls)

            for dc_field in dataclasses.fields(params_cls):
                lit_choices = extract_literal_choices(hints.get(dc_field.name, dc_field.type))
                if lit_choices is not None:
                    literal_field_count += 1
                    assert dc_field.name not in _PARAMS_CHOICES_METADATA.get(params_name, {})
                    assert catalog_fields[dc_field.name]["choices"] == list(lit_choices)
                    assert resolved_choices[dc_field.name] == lit_choices

        assert literal_field_count >= 65

        # Spot-check Optional[Literal[...]] and newly added torsion pair bounds.
        soc_fields = {f["name"]: f for f in by_class["SOCTextureResponseCard"]["fields"]}
        assert soc_fields["q_definition"]["choices"] == [
            "Cell reciprocal vector",
            "Cartesian vector",
        ]
        assert soc_fields["q_definition"]["default"] is None

        organic_fields = {f["name"]: f for f in by_class["OrganicMolConfigPBCCard"]["fields"]}
        assert organic_fields["pbc_mode"]["choices"] == ["auto", "yes", "no"]
        assert organic_fields["torsion_range_deg"]["bounds"] == {
            "kind": "pair",
            "length": 2,
            "ordered": True,
        }

    def test_catalog_discoverability_and_curated_descriptions_match_ui(self, capsys):
        from PySide6.QtWidgets import QApplication

        QApplication.instance() or QApplication([])
        import NepTrainKit.ui.views._card  # noqa: F401
        from NepTrainKit.core import CardManager
        from NepTrainKit.core.cards.catalog import NON_DISCOVERABLE_CARDS

        assert NON_DISCOVERABLE_CARDS == frozenset(
            {"StackingFaultCard", "SpinSpiralCard", "SmallAngleSpinTiltCard"}
        )

        catalog = build_card_catalog()
        by_class = {item["card_class"]: item for item in catalog["cards"]}
        for card_class, entry in by_class.items():
            assert isinstance(entry["discoverable"], bool)
            assert entry["description"].strip(), f"{card_class} must have a description"
            if card_class in NON_DISCOVERABLE_CARDS:
                assert entry["discoverable"] is False
            else:
                assert entry["discoverable"] is True

        # Mirror UI card discoverable flags and CardMetadata.discoverable.
        for card_class, ui_cls in CardManager.card_info_dict.items():
            if card_class in by_class:
                ui_discoverable = bool(getattr(ui_cls, "discoverable", True))
                assert by_class[card_class]["discoverable"] is ui_discoverable
                meta = CardManager.get_card_metadata(card_class)
                assert meta is not None
                assert meta.discoverable is ui_discoverable

        # Key cross-card contract notes and deprecation guidance.
        assert "RandomOccupancyCard" in by_class["CompositionSweepCard"]["description"]
        assert "GroupLabelCard" in by_class["MagneticOrderCard"]["description"]
        assert "StrictGSFEPathCard" in by_class["StackingFaultCard"]["description"]

        assert run_cli(["cards", "--card", "StackingFaultCard"]) == 0
        detail_text = capsys.readouterr().out
        assert detail_text.isascii()
        assert "legacy/hidden" in detail_text
        assert "StrictGSFEPathCard" in detail_text
        assert "bounds=" not in detail_text
        assert "legacy_migration=" not in detail_text

        assert run_cli(["cards", "--card", "SuperCellCard"]) == 0
        sc_text = capsys.readouterr().out
        assert "3 ints, each >= 1" in sc_text
        assert "options: scale | cell | max_atoms" in sc_text

        assert run_cli(["cards"]) == 0
        overview_text = capsys.readouterr().out
        assert overview_text.isascii()
        assert "Generators (" in overview_text
        assert "Structure Transforms (" in overview_text
        assert "StackingFaultCard [legacy]" in overview_text

    def test_main_entry_dispatches_audit_and_cards_and_keeps_gui_default(self, monkeypatch):
        import NepTrainKit.__main__ as entry

        assert entry.CLI_SUBCOMMANDS == frozenset({"workflow", "audit", "cards", "mcp"})

        seen: list[list[str]] = []
        monkeypatch.setattr(
            "NepTrainKit.cli.run_cli",
            lambda argv: (seen.append(list(argv)) or 0),
        )
        for cmd in (["audit", "train.xyz", "--json"], ["cards", "--json"]):
            monkeypatch.setattr(sys, "argv", ["nepkit", *cmd])
            with pytest.raises(SystemExit) as excinfo:
                entry.main()
            assert excinfo.value.code == 0
        assert seen == [["audit", "train.xyz", "--json"], ["cards", "--json"]]

        gui_called = []
        monkeypatch.setattr("NepTrainKit.main.main", lambda: gui_called.append(True))
        monkeypatch.setattr(sys, "argv", ["nepkit"])
        entry.main()
        assert gui_called == [True]


class TestSubprocessHeadlessIsolation:
    def test_catalog_module_is_lazy_until_queried(self, tmp_path):
        script = (
            "import json, sys\n"
            "import NepTrainKit.core.cards.catalog as cat\n"
            "card_modules = (\n"
            "    'NepTrainKit.core.cards.alloy',\n"
            "    'NepTrainKit.core.cards.defect',\n"
            "    'NepTrainKit.core.cards.filter',\n"
            "    'NepTrainKit.core.cards.lattice',\n"
            "    'NepTrainKit.core.cards.magnetism',\n"
            "    'NepTrainKit.core.cards.solvation',\n"
            "    'NepTrainKit.core.cards.structure',\n"
            "    'NepTrainKit.core.magnetic_response',\n"
            ")\n"
            "after_import = [m for m in card_modules if m in sys.modules]\n"
            "cat.build_card_catalog(cards=['SuperCellCard'])\n"
            "after_single = [m for m in card_modules if m in sys.modules]\n"
            "print(json.dumps({'after_import': after_import, 'after_single': after_single}))\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=PROJECT_ROOT,
            env=_isolated_env(tmp_path),
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
        data = json.loads(proc.stdout.strip().splitlines()[-1])
        assert data["after_import"] == []
        assert data["after_single"] == ["NepTrainKit.core.cards.lattice"]

    def test_nepkit_audit_json_subprocess_does_not_load_qt_gui_or_src_rc(self, tmp_path):
        script = (
            "import io, json, sys\n"
            "from contextlib import redirect_stdout\n"
            "import NepTrainKit.__main__ as entry\n"
            "buf = io.StringIO()\n"
            "sys.argv = ['nepkit', 'audit', sys.argv[1], '--model', sys.argv[2], '--json']\n"
            "with redirect_stdout(buf):\n"
            "    try:\n"
            "        entry.main()\n"
            "    except SystemExit as exc:\n"
            "        exit_code = exc.code\n"
            "parsed = json.loads(buf.getvalue())\n"
            "report = {\n"
            "    'exit_code': exit_code,\n"
            "    'schema_version': parsed['schema_version'],\n"
            "    'structures': parsed['overview']['structure_count'],\n"
            "    'qtcore': 'PySide6.QtCore' in sys.modules,\n"
            "    'qtgui': 'PySide6.QtGui' in sys.modules,\n"
            "    'qtwidgets': 'PySide6.QtWidgets' in sys.modules,\n"
            "    'src_rc': 'NepTrainKit.src_rc' in sys.modules,\n"
            "    'ui': any(m == 'NepTrainKit.ui' or m.startswith('NepTrainKit.ui.') for m in sys.modules),\n"
            "}\n"
            "print(json.dumps(report))\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", script, str(TRAIN_XYZ), str(NEP_TXT)],
            cwd=PROJECT_ROOT,
            env=_isolated_env(tmp_path),
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
        report = json.loads(proc.stdout.strip().splitlines()[-1])
        assert report["exit_code"] == 0
        assert report["schema_version"] == 1
        assert report["structures"] == 25
        assert report["qtcore"] is False
        assert report["qtgui"] is False
        assert report["qtwidgets"] is False
        assert report["src_rc"] is False
        assert report["ui"] is False

    def test_nepkit_cards_json_subprocess_does_not_load_qt_gui_or_src_rc(self, tmp_path):
        script = (
            "import io, json, sys\n"
            "from contextlib import redirect_stdout\n"
            "import NepTrainKit.__main__ as entry\n"
            "buf = io.StringIO()\n"
            "sys.argv = ['nepkit', 'cards', '--json']\n"
            "with redirect_stdout(buf):\n"
            "    try:\n"
            "        entry.main()\n"
            "    except SystemExit as exc:\n"
            "        exit_code = exc.code\n"
            "parsed = json.loads(buf.getvalue())\n"
            "report = {\n"
            "    'exit_code': exit_code,\n"
            "    'schema_version': parsed['schema_version'],\n"
            "    'card_count': parsed['card_count'],\n"
            "    'qtgui': 'PySide6.QtGui' in sys.modules,\n"
            "    'qtwidgets': 'PySide6.QtWidgets' in sys.modules,\n"
            "    'src_rc': 'NepTrainKit.src_rc' in sys.modules,\n"
            "    'ui': any(m == 'NepTrainKit.ui' or m.startswith('NepTrainKit.ui.') for m in sys.modules),\n"
            "}\n"
            "print(json.dumps(report))\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=PROJECT_ROOT,
            env=_isolated_env(tmp_path),
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
        report = json.loads(proc.stdout.strip().splitlines()[-1])
        assert report["exit_code"] == 0
        assert report["schema_version"] == 1
        assert report["card_count"] == 44
        assert report["qtgui"] is False
        assert report["qtwidgets"] is False
        assert report["src_rc"] is False
        assert report["ui"] is False
