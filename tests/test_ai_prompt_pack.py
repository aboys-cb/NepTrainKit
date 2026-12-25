"""Tests for AI L1 prompt pack, reply validation/scale preview, and UI dialog."""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from ase import Atoms
from ase.io import write as ase_write
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtWidgets import QApplication
from qfluentwidgets import PrimaryPushButton

from NepTrainKit.core.ai_prompt_pack import (
    AI_L1_ORIGIN,
    AIPromptPack,
    AIWorkflowPreview,
    WorkflowScaleEstimate,
    build_workflow_prompt_pack,
    estimate_workflow_output_scale,
    extract_workflow_json_from_ai_text,
    preview_ai_workflow_proposal,
    select_relevant_cards,
)
from NepTrainKit.core.audit.summary_json import run_headless_audit
from NepTrainKit.core.workflow import CARD_REGISTRY, CONTAINER_CARDS, load_workflow, validate_workflow
from NepTrainKit.ui.pages.makedata import MakeDataWidget
from NepTrainKit.ui.pages.training_set_audit import TrainingSetAuditWidget
from NepTrainKit.ui.widgets.ai_assistant_dialog import AIPromptPackDialog

ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = ROOT / "src"


def _app() -> QApplication:
    return QApplication.instance() or QApplication([])


def _dispose(widget) -> None:
    app = QApplication.instance()
    if app is not None:
        app.processEvents()
    widget.close()
    widget.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    if app is not None:
        app.processEvents()


def _write_secret_extxyz(tmp_path: Path) -> tuple[Path, str, list[str]]:
    project_name = "secret_project_titanium_98765"
    secret_dir = tmp_path / project_name
    secret_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = secret_dir / "confidential_fe_ni_dataset.xyz"

    unique_coords = ["1.23456789", "2.34567891", "0.45678912"]
    frame1 = Atoms(
        symbols=["Fe", "Fe", "Ni", "Ni"],
        positions=[
            [0.0, 0.0, 0.0],
            [1.23456789, 2.34567891, 0.45678912],
            [1.8, 0.0, 1.8],
            [0.0, 1.8, 1.8],
        ],
        cell=[3.6, 3.6, 3.6],
        pbc=True,
    )
    frame1.info["energy"] = -20.5
    frame1.info["Config_type"] = "bulk_fm"
    frame1.set_initial_magnetic_moments([2.2, 2.2, 0.6, 0.6])

    frame2 = frame1.copy()
    frame2.positions[1] = [1.31, 2.29, 0.51]
    frame2.info["energy"] = -20.2
    frame2.info["Config_type"] = "bulk_fm"
    frame2.set_initial_magnetic_moments([2.1, 2.1, 0.5, 0.5])

    ase_write(str(dataset_path), [frame1, frame2], format="extxyz")
    return dataset_path, project_name, unique_coords


class TestHeadlessCoreAndPrivacy:
    def test_core_ai_prompt_pack_imports_zero_pyside6_in_subprocess(self, tmp_path: Path):
        source = (SRC_ROOT / "NepTrainKit" / "core" / "ai_prompt_pack.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        imported = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.append(node.module)
        assert not any(
            name == "PySide6"
            or name.startswith("PySide6.")
            or name == "qfluentwidgets"
            or name.startswith("qfluentwidgets.")
            or name == "NepTrainKit.ui"
            or name.startswith("NepTrainKit.ui.")
            for name in imported
        )

        script = (
            "import json, sys\n"
            "from NepTrainKit.core.ai_prompt_pack import (\n"
            "    select_relevant_cards,\n"
            "    build_workflow_prompt_pack,\n"
            "    preview_ai_workflow_proposal,\n"
            ")\n"
            "cards = select_relevant_cards(goal='magnetic alloy vacancy', max_cards=10)\n"
            "sample = json.dumps({'workflow_schema': 2, 'cards': [\n"
            "    {'class': 'SuperCellCard', 'check_state': True, 'params': {'super_scale': [2, 2, 2]}},\n"
            "    {'class': 'PerturbCard', 'check_state': True, 'params': {'max_num': 10}},\n"
            "]})\n"
            "preview = preview_ai_workflow_proposal(f'Here is the plan:\\n```json\\n{sample}\\n```')\n"
            "pyside_before_catalog = any(m == 'PySide6' or m.startswith('PySide6.') for m in sys.modules)\n"
            "pack = build_workflow_prompt_pack(goal='Si EOS and perturb', budget=120, language='en')\n"
            "payload = {\n"
            "    'pyside_before_catalog': pyside_before_catalog,\n"
            "    'qtgui': 'PySide6.QtGui' in sys.modules,\n"
            "    'qtwidgets': 'PySide6.QtWidgets' in sys.modules,\n"
            "    'qfluent': any(m == 'qfluentwidgets' or m.startswith('qfluentwidgets.') for m in sys.modules),\n"
            "    'ui': any(m == 'NepTrainKit.ui' or m.startswith('NepTrainKit.ui.') for m in sys.modules),\n"
            "    'src_rc': 'NepTrainKit.src_rc' in sys.modules,\n"
            "    'card_count': len(cards),\n"
            "    'redacted': pack.redacted,\n"
            "    'valid': preview.valid,\n"
            "    'ai_generated': preview.normalized_document['metadata']['ai_generated'],\n"
            "}\n"
            "print(json.dumps(payload))\n"
        )
        env = os.environ.copy()
        env["PYTHONPATH"] = str(SRC_ROOT)
        env["HOME"] = str(tmp_path / "home")
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
        data = json.loads(proc.stdout.strip().splitlines()[-1])
        assert data["pyside_before_catalog"] is False
        assert data["qtgui"] is False
        assert data["qtwidgets"] is False
        assert data["qfluent"] is False
        assert data["ui"] is False
        assert data["src_rc"] is False
        assert data["card_count"] == 10
        assert data["redacted"] is True
        assert data["valid"] is True
        assert data["ai_generated"] is True

    @pytest.mark.parametrize("language", ["zh", "en"])
    def test_prompt_pack_redacts_paths_project_names_and_atomic_coordinates(
        self, tmp_path: Path, language: str
    ):
        dataset_path, project_name, unique_coords = _write_secret_extxyz(tmp_path)
        audit_run = run_headless_audit(
            dataset_path,
            dataset_id=project_name,
            include_phase=False,
            include_magnetism=True,
        )

        pack = build_workflow_prompt_pack(
            goal="Close magnetic order and alloy gaps",
            audit_run=audit_run,
            budget=250,
            seed_hint="4-atom FeNi FCC cell",
            language=language,
        )

        assert isinstance(pack, AIPromptPack)
        assert pack.redacted is True
        assert pack.schema_version == 2
        assert pack.included_audit_summary is not None
        assert pack.has_audit_summary is True
        assert pack.privacy_notice
        assert "source" not in pack.included_audit_summary
        assert pack.included_audit_summary["privacy"]["include_paths"] is False
        assert pack.included_audit_summary["privacy"]["raw_coordinates_omitted"] is True

        serialized = pack.prompt_text + "\n" + json.dumps(pack.included_audit_summary)
        assert str(dataset_path) not in serialized
        assert dataset_path.name not in serialized
        assert project_name not in serialized
        assert str(tmp_path) not in serialized
        for coord in unique_coords:
            assert coord not in serialized

        assert "workflow_schema" in pack.prompt_text
        assert "```json" in pack.prompt_text
        assert "250" in pack.prompt_text
        assert "Fe" in pack.prompt_text and "Ni" in pack.prompt_text

    def test_manual_audit_summary_is_defensively_redacted(self):
        leaky_summary = {
            "schema_version": 1,
            "source": {
                "dataset_id": "top_secret_lab_proj",
                "source_path": "/Users/alice/top_secret_lab_proj/train.xyz",
                "model_path": "/Users/alice/top_secret_lab_proj/nep.txt",
            },
            "overview": {
                "structure_count": 12,
                "elements": ["Cu", "Au"],
                "positions": [[9.876543, 8.765432, 7.654321]],
            },
            "findings": [
                {
                    "id": "pair_contacts:zero",
                    "dimension": "pair_contacts",
                    "kind": "review",
                    "severity": "medium",
                    "title": "Zero contact pair in /Users/alice/top_secret_lab_proj/train.xyz",
                    "affected_structure_count": 4,
                }
            ],
        }
        pack = build_workflow_prompt_pack(audit_summary=leaky_summary, language="en")
        assert pack.redacted is True
        assert "source" not in pack.included_audit_summary
        assert "top_secret_lab_proj" not in pack.prompt_text
        assert "/Users/alice/" not in pack.prompt_text
        assert "9.876543" not in pack.prompt_text


class TestCardSelection:
    def test_select_relevant_cards_magnetism_from_goal_and_audit(self):
        audit_summary = {
            "overview": {
                "elements": ["Fe"],
                "magnetic_distribution": {
                    "status": "complete",
                    "analyzed_structure_count": 20,
                    "missing_spin_count": 0,
                    "orders": {"fm": 20},
                },
            },
            "findings": [
                {
                    "id": "magnetic_evidence:single_order",
                    "dimension": "magnetic_evidence",
                    "title": "Only FM magnetic order present; AFM and PM missing",
                }
            ],
        }
        cards = select_relevant_cards(
            goal="Add AFM, PM spin disorder and spin spiral states",
            audit_summary=audit_summary,
            max_cards=14,
        )
        assert len(cards) == 14
        assert set(cards).issubset(set(CARD_REGISTRY) | set(CONTAINER_CARDS))
        assert "MagneticOrderCard" in cards
        assert "SetMagneticMomentsCard" in cards
        assert "SpinSpiralCard" in cards
        assert "SpinDisorderCard" in cards

    def test_select_relevant_cards_alloy_and_zero_contact_audit(self):
        audit_summary = {
            "overview": {"elements": ["Co", "Cr", "Ni"]},
            "local_chemistry": {
                "status": "available",
                "sparse_bin_count": 4,
                "pair_contacts": {
                    "zero_contact_pair_count": 1,
                    "zero_contact_pairs": [{"scope": "radial", "pair": "Cr-Cr"}],
                },
            },
        }
        cards = select_relevant_cards(
            goal="Sample ternary solid-solution compositions and avoid close contacts",
            audit_summary=audit_summary,
            max_cards=16,
        )
        assert len(cards) == 16
        assert "CompositionSweepCard" in cards
        assert "RandomOccupancyCard" in cards
        assert "FiniteCellAlloyOccupancyCard" in cards
        assert "GeometryFilterCard" in cards
        assert "PerturbCard" in cards

    def test_select_relevant_cards_defect_and_default_scenarios(self):
        defect_cards = select_relevant_cards(
            goal="Generate vacancy defects, surface slabs, and GSFE slip paths",
            max_cards=14,
        )
        assert "VacancyDefectCard" in defect_cards
        assert "RandomSlabCard" in defect_cards
        assert "StrictGSFEPathCard" in defect_cards

        default_cards = select_relevant_cards(max_cards=12)
        assert len(default_cards) == 12
        assert "CardGroup" in default_cards
        assert "SuperCellCard" in default_cards
        assert "PerturbCard" in default_cards
        assert "GeometryFilterCard" in default_cards

        solv_cards = select_relevant_cards(focus_groups=["solvation", "filter"], max_cards=10)
        assert "LocalSolvationCard" in solv_cards
        assert "SolventBoxFillCard" in solv_cards
        assert "GeometryFilterCard" in solv_cards

    def test_deprecated_stacking_fault_replaced_by_strict_gsfe_in_recommendations(self):
        from NepTrainKit.core.ai_prompt_pack import CARD_FOCUS_GROUPS

        assert "StackingFaultCard" not in CARD_FOCUS_GROUPS["defect"]
        assert "StrictGSFEPathCard" in CARD_FOCUS_GROUPS["defect"]

        for goal in (
            "Generate FCC stacking fault structures along (111)",
            "生成金属层错结构用于评估广义层错能",
        ):
            selected = select_relevant_cards(goal=goal, max_cards=16)
            assert "StrictGSFEPathCard" in selected
            assert "StackingFaultCard" not in selected

        # Legacy workflows containing StackingFaultCard still validate and estimate scale.
        legacy_doc = {
            "workflow_schema": 2,
            "cards": [
                {
                    "class": "StackingFaultCard",
                    "check_state": True,
                    "params": {
                        "hkl": [1, 1, 1],
                        "step": [0.0, 1.0, 0.25],
                        "layers": 2,
                    },
                }
            ],
        }
        preview = preview_ai_workflow_proposal(json.dumps(legacy_doc), input_count=1)
        assert preview.valid is True
        assert preview.scale_estimate is not None
        assert preview.scale_estimate.final_max == 5


class TestExtractionValidationAndScale:
    def test_extract_workflow_json_from_markdown_pure_json_and_prose(self):
        wf = {
            "workflow_schema": 2,
            "cards": [{"class": "SuperCellCard", "check_state": True, "params": {"super_scale": [2, 2, 2]}}],
        }
        markdown_reply = (
            "Here is the flowchart:\n"
            "```text\nSeed -> SuperCellCard\n```\n"
            "And the workflow JSON:\n"
            f"```json\n{json.dumps(wf, indent=2)}\n```\n"
            "Import this into Make Dataset."
        )
        assert extract_workflow_json_from_ai_text(markdown_reply) == wf

        generic_fence = f"Plan:\n```\n{json.dumps(wf)}\n```"
        assert extract_workflow_json_from_ai_text(generic_fence) == wf

        pure_json = json.dumps(wf)
        assert extract_workflow_json_from_ai_text(pure_json) == wf

        inline_prose = f"Use this configuration: {json.dumps(wf)} Hope this helps!"
        assert extract_workflow_json_from_ai_text(inline_prose) == wf

    @pytest.mark.parametrize(
        "bad_text,expected_substr",
        [
            ("", "empty"),
            ("No JSON anywhere in this message.", "No valid workflow JSON"),
            ("```json\n[1, 2, 3]\n```", "JSON object"),
            ("[1, 2, 3]", "JSON object"),
            ("```json\n{\"workflow_schema\": 2, \"cards\": [}\n```", "Invalid JSON"),
        ],
    )
    def test_extract_workflow_json_rejects_invalid_inputs(self, bad_text: str, expected_substr: str):
        with pytest.raises(ValueError, match=expected_substr):
            extract_workflow_json_from_ai_text(bad_text)

    @pytest.mark.parametrize(
        "bad_doc",
        [
            {
                "workflow_schema": 999,
                "cards": [{"class": "SuperCellCard", "check_state": True, "params": {}}],
            },
            {
                "workflow_schema": 2,
                "cards": [{"class": "SuperCellCard", "check_state": "false", "params": {}}],
            },
            {
                "workflow_schema": 2,
                "cards": [{"class": "PerturbCard", "check_state": True, "params": {"bogus_param": 123}}],
            },
            {
                "workflow_schema": 2,
                "cards": [{"class": "InventedAICard", "check_state": True, "params": {}}],
            },
        ],
    )
    def test_preview_rejects_invalid_schema_booleans_and_unknown_params(self, bad_doc: dict):
        raw = f"```json\n{json.dumps(bad_doc)}\n```"
        preview = preview_ai_workflow_proposal(raw)
        assert isinstance(preview, AIWorkflowPreview)
        assert preview.valid is False
        assert preview.normalized_document is None
        assert len(preview.errors) >= 1
        assert "FAILED" in preview.preview_text

    def test_scale_estimation_low_high_blocked_supercell_and_hidden_fps_peak(self):
        # 1. Low-risk parallel CardGroup workflow.
        low_doc = {
            "workflow_schema": 2,
            "cards": [
                {
                    "class": "SuperCellCard",
                    "check_state": True,
                    "params": {"mode": "scale", "output_mode": "single", "super_scale": [2, 2, 2]},
                },
                {
                    "class": "CardGroup",
                    "check_state": True,
                    "card_list": [
                        {
                            "class": "CellStrainCard",
                            "check_state": True,
                            "params": {
                                "axes": "uniaxial",
                                "x_range": [-2.0, 2.0, 2.0],
                                "y_range": [-2.0, 2.0, 2.0],
                                "z_range": [-2.0, 2.0, 2.0],
                            },
                        },
                        {
                            "class": "PerturbCard",
                            "check_state": True,
                            "params": {"max_num": 15, "max_distance": 0.15},
                        },
                    ],
                    "filter_card": {
                        "class": "GeometryFilterCard",
                        "check_state": True,
                        "params": {"min_pair_distance": 1.2},
                    },
                },
            ],
        }
        low_est = estimate_workflow_output_scale(load_workflow(low_doc).plan, input_count=1)
        assert isinstance(low_est, WorkflowScaleEstimate)
        assert low_est.risk_level == "low"
        assert low_est.supercell_expansion_factor == 8
        # Uniaxial (-2, 0, 2) on 3 axes deduplicates zero -> 7; + 15 perturb = 22.
        assert low_est.peak_max == 22
        assert low_est.final_max == 22

        # 2. High-risk serial chain (> 5,000, <= 50,000).
        high_doc = {
            "workflow_schema": 2,
            "cards": [
                {
                    "class": "CellStrainCard",
                    "check_state": True,
                    "params": {
                        "axes": "uniaxial",
                        "x_range": [-5.0, 5.0, 1.0],
                        "y_range": [-5.0, 5.0, 1.0],
                        "z_range": [-5.0, 5.0, 1.0],
                    },
                },
                {
                    "class": "PerturbCard",
                    "check_state": True,
                    "params": {"max_num": 200},
                },
            ],
        }
        high_est = estimate_workflow_output_scale(load_workflow(high_doc).plan, input_count=1)
        assert high_est.final_max == 31 * 200
        assert high_est.risk_level == "high"
        assert any("5,000" in w for w in high_est.warnings)
        assert any("combinatorial explosion" in w.lower() for w in high_est.warnings)

        # 3. Blocked / critical explosion (> 50,000), even when followed by FPS filter!
        blocked_doc = {
            "workflow_schema": 2,
            "cards": [
                {
                    "class": "CellStrainCard",
                    "check_state": True,
                    "params": {
                        "axes": "triaxial",
                        "x_range": [-5.0, 5.0, 1.0],
                        "y_range": [-5.0, 5.0, 1.0],
                        "z_range": [-5.0, 5.0, 1.0],
                    },
                },
                {
                    "class": "PerturbCard",
                    "check_state": True,
                    "params": {"max_num": 50},
                },
                {
                    "class": "FPSFilterDataCard",
                    "check_state": True,
                    "params": {"nep_path": "bundled:nep89", "n_samples": 100},
                },
            ],
        }
        blocked_preview = preview_ai_workflow_proposal(f"```json\n{json.dumps(blocked_doc)}\n```")
        assert blocked_preview.valid is True
        assert blocked_preview.scale_estimate is not None
        assert blocked_preview.scale_estimate.peak_max == 1331 * 50
        assert blocked_preview.scale_estimate.final_max == 100
        assert blocked_preview.scale_estimate.risk_level == "blocked"
        assert any("50,000" in w for w in blocked_preview.warnings)
        assert any("Intermediate stage peak" in w for w in blocked_preview.warnings)

        # 4. Supercell expansion + enumerate warning.
        sc_doc = {
            "workflow_schema": 2,
            "cards": [
                {
                    "class": "SuperCellCard",
                    "check_state": True,
                    "params": {"mode": "scale", "output_mode": "enumerate", "super_scale": [5, 5, 5]},
                }
            ],
        }
        sc_est = estimate_workflow_output_scale(load_workflow(sc_doc).plan, input_count=1)
        assert sc_est.supercell_expansion_factor == 125
        assert sc_est.final_max == 125
        assert sc_est.risk_level == "medium"
        assert any("125x" in w for w in sc_est.warnings)
        assert any("enumerate" in w for w in sc_est.warnings)

    def test_valid_ai_workflow_carries_provenance_and_imports_transactionally(self):
        reply = (
            "Recommended workflow:\n"
            "```json\n"
            + json.dumps(
                {
                    "workflow_schema": 2,
                    "software_version": "ai-l1",
                    "cards": [
                        {
                            "class": "CrystalPrototypeBuilderCard",
                            "check_state": True,
                            "params": {
                                "lattice": "fcc",
                                "element": "Cu",
                                "a_range": [3.55, 3.65, 0.05],
                                "max_outputs": 10,
                            },
                        },
                        {
                            "class": "SuperCellCard",
                            "check_state": True,
                            "params": {"mode": "scale", "output_mode": "single", "super_scale": [2, 2, 2]},
                        },
                        {
                            "class": "PerturbCard",
                            "check_state": True,
                            "params": {"max_distance": 0.15, "max_num": 5, "use_seed": True, "seed": 7},
                        },
                    ],
                },
                indent=2,
            )
            + "\n```\n"
        )
        preview = preview_ai_workflow_proposal(reply, input_count=10)
        assert preview.valid is True
        assert preview.requires_input is False
        assert preview.normalized_document is not None
        meta = preview.normalized_document["metadata"]
        assert meta["origin"] == AI_L1_ORIGIN
        assert meta["ai_generated"] is True
        # Generator ignores input_count=10 -> 3 prototypes * 1 supercell * 5 perturb = 15
        assert preview.scale_estimate is not None
        assert preview.scale_estimate.final_max == 15
        assert validate_workflow(preview.normalized_document).valid is True

        _app()
        page = MakeDataWidget()
        try:
            with patch("NepTrainKit.core.MessageManager.send_success_message"), patch(
                "NepTrainKit.core.MessageManager.send_warning_message"
            ), patch("NepTrainKit.core.MessageManager.send_error_message"):
                ok = page.import_ai_workflow_document(preview.normalized_document, replace=True)
                assert ok is True
                assert [c.__class__.__name__ for c in page.workspace_card_widget.cards] == [
                    "CrystalPrototypeBuilderCard",
                    "SuperCellCard",
                    "PerturbCard",
                ]
                assert page._last_imported_ai_metadata["ai_generated"] is True
                assert page._last_imported_ai_metadata["origin"] == AI_L1_ORIGIN

                # Invalid import must leave existing workspace completely untouched.
                bad_ok = page.import_ai_workflow_document(
                    {"workflow_schema": 999, "cards": [{"class": "PerturbCard", "params": {}}]},
                    replace=True,
                )
                assert bad_ok is False
                assert len(page.workspace_card_widget.cards) == 3
        finally:
            _dispose(page)


class TestAIAssistantDialogAndEntryPoints:
    def test_dialog_source_contains_no_hardcoded_chinese(self):
        dialog_source = (
            SRC_ROOT / "NepTrainKit" / "ui" / "widgets" / "ai_assistant_dialog.py"
        ).read_text(encoding="utf-8")
        assert re.search(r"[\u4e00-\u9fff]", dialog_source) is None

    def test_dialog_prompt_copy_validation_gate_and_makedata_import(self):
        app = _app()
        page = MakeDataWidget()
        dialog = page.create_ai_assistant_dialog()
        try:
            assert page.setting_group.height() == 54
            assert page.ai_assistant_button.text() == "AI Assistant (L1)"
            assert page.ai_assistant_action.text() == "AI Assistant (L1)"

            # Tab 1: update goal, budget, focus checkbox and copy prompt.
            dialog.goal_edit.setText("Build FCC alloy and perturbation set")
            dialog.budget_spin.setValue(300)
            dialog.focus_checkboxes["alloy"].setChecked(True)
            assert dialog.current_prompt_pack is not None
            assert dialog.current_prompt_pack.redacted is True
            assert "300" in dialog.prompt_preview.toPlainText()
            assert "Privacy redacted" in dialog.privacy_badge_label.text()

            with patch("NepTrainKit.core.MessageManager.send_success_message"):
                dialog.copy_prompt_button.click()
            assert app.clipboard().text() == dialog.prompt_preview.toPlainText()

            # Tab 2: initially disabled, remains disabled on invalid JSON.
            dialog.tabs.setCurrentIndex(1)
            assert dialog.import_button.isEnabled() is False
            assert dialog.copy_validated_json_button.isEnabled() is False

            dialog.reply_input.setPlainText(
                '```json\n{"workflow_schema": 999, "cards": [{"class": "PerturbCard", "check_state": "false"}]}\n```'
            )
            dialog.validate_button.click()
            assert dialog.current_preview is not None
            assert dialog.current_preview.valid is False
            assert dialog.import_button.isEnabled() is False
            assert "Validation failed" in dialog.validation_status_label.text()

            # Paste valid Markdown + JSON reply -> validate -> enable import -> import into MakeDataWidget.
            valid_reply = (
                "Suggested workflow:\n"
                "```json\n"
                + json.dumps(
                    {
                        "workflow_schema": 2,
                        "cards": [
                            {
                                "class": "SuperCellCard",
                                "check_state": True,
                                "params": {"mode": "scale", "output_mode": "single", "super_scale": [2, 2, 2]},
                            },
                            {
                                "class": "PerturbCard",
                                "check_state": True,
                                "params": {"max_distance": 0.12, "max_num": 8},
                            },
                        ],
                    },
                    indent=2,
                )
                + "\n```"
            )
            dialog.reply_input.setPlainText(valid_reply)
            dialog.validate_button.click()
            assert dialog.current_preview is not None
            assert dialog.current_preview.valid is True
            assert dialog.import_button.isEnabled() is True
            assert dialog.copy_validated_json_button.isEnabled() is True
            assert "SuperCellCard" in dialog.preview_output.toPlainText()
            assert "PerturbCard" in dialog.preview_output.toPlainText()

            # Editing reply text invalidates previous validation until re-validated.
            dialog.reply_input.setPlainText(valid_reply + "\n# edited")
            assert dialog.import_button.isEnabled() is False
            dialog.validate_button.click()
            assert dialog.import_button.isEnabled() is True

            with patch("NepTrainKit.core.MessageManager.send_success_message"):
                dialog.import_button.click()

            assert [c.__class__.__name__ for c in page.workspace_card_widget.cards] == [
                "SuperCellCard",
                "PerturbCard",
            ]
            assert dialog.imported_workflow is not None
            assert dialog.imported_workflow["metadata"]["ai_generated"] is True
        finally:
            _dispose(dialog)
            _dispose(page)

    def test_audit_page_entry_injects_redacted_audit_and_supports_copy_validated_json(
        self, tmp_path: Path
    ):
        app = _app()
        dataset_path, project_name, unique_coords = _write_secret_extxyz(tmp_path)
        audit_run = run_headless_audit(
            dataset_path,
            dataset_id=project_name,
            include_phase=False,
            include_magnetism=True,
        )

        audit_page = TrainingSetAuditWidget()
        audit_page.set_result(audit_run)
        dialog = audit_page.create_ai_prompt_pack_dialog()
        try:
            assert audit_page.ai_prompt_pack_button.text() == "AI Workflow Prompt"
            assert not isinstance(audit_page.ai_prompt_pack_button, PrimaryPushButton)
            assert dialog.current_prompt_pack is not None
            assert dialog.current_prompt_pack.has_audit_summary is True
            assert "Audit summary attached" in dialog.privacy_badge_label.text()
            prompt_text = dialog.prompt_preview.toPlainText()
            assert project_name not in prompt_text
            assert str(dataset_path) not in prompt_text
            for coord in unique_coords:
                assert coord not in prompt_text

            # Audit entry does not mutate Make Dataset directly; offers Copy Validated Workflow JSON.
            assert dialog.import_button.isHidden() is True
            dialog.reply_input.setPlainText(
                json.dumps(
                    {
                        "workflow_schema": 2,
                        "cards": [
                            {
                                "class": "MagneticOrderCard",
                                "check_state": True,
                                "params": {"gen_fm": True, "gen_afm": True, "gen_pm": True, "pm_count": 4},
                            }
                        ],
                    }
                )
            )
            dialog.validate_button.click()
            assert dialog.copy_validated_json_button.isEnabled() is True
            with patch("NepTrainKit.core.MessageManager.send_success_message"):
                dialog.copy_validated_json_button.click()
            copied = json.loads(app.clipboard().text())
            assert copied["workflow_schema"] == 2
            assert copied["metadata"]["ai_generated"] is True
            assert copied["metadata"]["origin"] == AI_L1_ORIGIN
        finally:
            _dispose(dialog)
            _dispose(audit_page)
