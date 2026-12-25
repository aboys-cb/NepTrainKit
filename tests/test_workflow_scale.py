"""Tests for pure-Python scientific workflow output-scale estimation and JSON extraction."""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtWidgets import QApplication

import NepTrainKit.core.workflow_scale as workflow_scale_module
from NepTrainKit.core.workflow import load_workflow, validate_workflow
from NepTrainKit.core.workflow_scale import (
    DEFAULT_MAX_RECOMMENDED_OUTPUTS,
    HARD_CAP_RECOMMENDED_OUTPUTS,
    StageScaleEstimate,
    WorkflowProposalPreview,
    WorkflowScaleEstimate,
    estimate_workflow_output_scale,
    extract_workflow_json,
    preview_workflow_proposal,
)
from NepTrainKit.ui.pages.makedata import MakeDataWidget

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


class TestHeadlessCoreBoundary:
    def test_workflow_scale_imports_zero_pyside6_and_omits_prompt_pack_builders(
        self, tmp_path: Path
    ):
        source = (SRC_ROOT / "NepTrainKit" / "core" / "workflow_scale.py").read_text(
            encoding="utf-8"
        )
        tree = ast.parse(source)
        imported: list[str] = []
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

        # Prompt-pack builders and keyword tables must not live in workflow_scale.
        for forbidden in (
            "CARD_FOCUS_GROUPS",
            "_CARD_SPECIFIC_KEYWORDS",
            "build_workflow_prompt_pack",
            "AIPromptPack",
            "select_relevant_cards",
        ):
            assert not hasattr(workflow_scale_module, forbidden)

        assert DEFAULT_MAX_RECOMMENDED_OUTPUTS == 5_000
        assert HARD_CAP_RECOMMENDED_OUTPUTS == 50_000

        script = (
            "import json, sys\n"
            "from NepTrainKit.core.workflow_scale import (\n"
            "    DEFAULT_MAX_RECOMMENDED_OUTPUTS,\n"
            "    HARD_CAP_RECOMMENDED_OUTPUTS,\n"
            "    estimate_workflow_output_scale,\n"
            "    extract_workflow_json,\n"
            "    preview_workflow_proposal,\n"
            ")\n"
            "sample = json.dumps({'workflow_schema': 2, 'cards': [\n"
            "    {'class': 'SuperCellCard', 'check_state': True, 'params': {'super_scale': [2, 2, 2]}},\n"
            "    {'class': 'PerturbCard', 'check_state': True, 'params': {'max_num': 10}},\n"
            "]})\n"
            "extracted = extract_workflow_json(f'Plan:\\n```json\\n{sample}\\n```')\n"
            "preview = preview_workflow_proposal(f'Plan:\\n```json\\n{sample}\\n```', input_count=2)\n"
            "est = estimate_workflow_output_scale(preview.validation.plan, input_count=2)\n"
            "payload = {\n"
            "    'pyside': any(m == 'PySide6' or m.startswith('PySide6.') for m in sys.modules),\n"
            "    'qfluent': any(m == 'qfluentwidgets' or m.startswith('qfluentwidgets.') for m in sys.modules),\n"
            "    'ui': any(m == 'NepTrainKit.ui' or m.startswith('NepTrainKit.ui.') for m in sys.modules),\n"
            "    'src_rc': 'NepTrainKit.src_rc' in sys.modules,\n"
            "    'card_count': len(extracted['cards']),\n"
            "    'valid': preview.valid,\n"
            "    'final_max': est.final_max,\n"
            "    'risk_level': est.risk_level,\n"
            "    'defaults': [DEFAULT_MAX_RECOMMENDED_OUTPUTS, HARD_CAP_RECOMMENDED_OUTPUTS],\n"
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
        assert data["pyside"] is False
        assert data["qfluent"] is False
        assert data["ui"] is False
        assert data["src_rc"] is False
        assert data["card_count"] == 2
        assert data["valid"] is True
        assert data["final_max"] == 20
        assert data["risk_level"] == "low"
        assert data["defaults"] == [5_000, 50_000]


class TestScaleEstimation:
    def test_leaf_cards_card_group_and_risk_levels(self):
        # 1. Low-risk parallel CardGroup workflow with post-merge filter.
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
                        {
                            "class": "PerturbCard",
                            "check_state": False,
                            "params": {"max_num": 999},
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
        assert all(isinstance(st, StageScaleEstimate) for st in low_est.stages)
        assert low_est.risk_level == "low"
        assert low_est.supercell_expansion_factor == 8
        # Uniaxial (-2, 0, 2) on 3 axes deduplicates zero -> 7; + 15 perturb = 22 (disabled card ignored).
        assert low_est.peak_max == 22
        assert low_est.final_max == 22
        assert low_est.to_dict()["risk_level"] == "low"

        # 2. Medium-risk output count (> 1,000, <= 5,000).
        medium_doc = {
            "workflow_schema": 2,
            "cards": [
                {
                    "class": "PerturbCard",
                    "check_state": True,
                    "params": {"max_num": 1500},
                }
            ],
        }
        medium_est = estimate_workflow_output_scale(load_workflow(medium_doc).plan, input_count=1)
        assert medium_est.final_max == 1500
        assert medium_est.risk_level == "medium"
        assert any("Moderate-to-large" in w for w in medium_est.warnings)

        # 3. High-risk serial chain (> 5,000, <= 50,000).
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

        # 4. Blocked / critical explosion (> 50,000), even when followed by FPS filter.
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
        blocked_preview = preview_workflow_proposal(f"```json\n{json.dumps(blocked_doc)}\n```")
        assert blocked_preview.valid is True
        assert blocked_preview.scale_estimate is not None
        assert blocked_preview.scale_estimate.peak_max == 1331 * 50
        assert blocked_preview.scale_estimate.final_max == 100
        assert blocked_preview.scale_estimate.risk_level == "blocked"
        assert any("50,000" in w for w in blocked_preview.warnings)
        assert any("Intermediate stage peak" in w for w in blocked_preview.warnings)

        # 5. Supercell expansion + enumerate warning.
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

        # 6. Negative input_count rejected.
        with pytest.raises(ValueError, match="input_count"):
            estimate_workflow_output_scale(load_workflow(low_doc).plan, input_count=-1)

    def test_merged_and_unmerged_workflow_fork_scale_and_branch_explosion(self):
        # 1. Merged WorkflowFork feeds combined branch outputs to downstream PerturbCard.
        merged_doc = {
            "workflow_schema": 2,
            "cards": [
                {
                    "class": "WorkflowFork",
                    "check_state": True,
                    "merge": True,
                    "branches": [
                        {
                            "id": "A",
                            "name": "Strain",
                            "enabled": True,
                            "cards": [
                                {
                                    "class": "CellStrainCard",
                                    "check_state": True,
                                    "params": {
                                        "axes": "isotropic",
                                        "x_range": [-2.0, 2.0, 1.0],
                                    },
                                }
                            ],
                        },
                        {
                            "id": "B",
                            "name": "Scaling",
                            "enabled": True,
                            "cards": [
                                {
                                    "class": "CellScalingCard",
                                    "check_state": True,
                                    "params": {"max_num": 4},
                                }
                            ],
                        },
                    ],
                },
                {
                    "class": "PerturbCard",
                    "check_state": True,
                    "params": {"max_num": 3},
                },
            ],
        }
        merged_est = estimate_workflow_output_scale(load_workflow(merged_doc).plan, input_count=2)
        # Input 2 -> Branch A: 2*5=10, Branch B: 2*4=8 -> merged=18 -> Perturb(3)=54
        assert merged_est.final_min == 54
        assert merged_est.final_max == 54
        assert merged_est.peak_max == 54
        assert merged_est.risk_level == "low"

        # 2. Unmerged terminal WorkflowFork sets final_max=0 while tracking peak across branches.
        unmerged_doc = {
            "workflow_schema": 2,
            "cards": [
                {
                    "class": "WorkflowFork",
                    "check_state": True,
                    "merge": False,
                    "branches": [
                        {
                            "id": "A",
                            "name": "ExplosiveBranch",
                            "enabled": True,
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
                        },
                        {
                            "id": "B",
                            "name": "SmallBranch",
                            "enabled": True,
                            "cards": [
                                {
                                    "class": "PerturbCard",
                                    "check_state": True,
                                    "params": {"max_num": 5},
                                }
                            ],
                        },
                    ],
                }
            ],
        }
        unmerged_est = estimate_workflow_output_scale(
            load_workflow(unmerged_doc).plan, input_count=1
        )
        assert unmerged_est.final_min == 0
        assert unmerged_est.final_max == 0
        assert unmerged_est.peak_max == 31 * 200 + 5
        assert unmerged_est.risk_level == "high"
        assert any("combinatorial explosion" in w.lower() for w in unmerged_est.warnings)

    def test_generator_and_legacy_stacking_fault_scale(self):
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
        preview = preview_workflow_proposal(json.dumps(legacy_doc), input_count=1)
        assert preview.valid is True
        assert preview.scale_estimate is not None
        assert preview.scale_estimate.final_max == 5

        gen_doc = {
            "workflow_schema": 2,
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
        }
        # Generator ignores input_count=10 -> 3 prototypes * 1 supercell * 5 perturb = 15.
        gen_preview = preview_workflow_proposal(json.dumps(gen_doc), input_count=10)
        assert gen_preview.valid is True
        assert gen_preview.requires_input is False
        assert gen_preview.scale_estimate is not None
        assert gen_preview.scale_estimate.final_max == 15


class TestJsonExtractionAndPreview:
    def test_extract_workflow_json_from_markdown_pure_json_and_prose(self):
        wf = {
            "workflow_schema": 2,
            "cards": [
                {"class": "SuperCellCard", "check_state": True, "params": {"super_scale": [2, 2, 2]}}
            ],
        }
        markdown_reply = (
            "Here is the flowchart:\n"
            "```text\nSeed -> SuperCellCard\n```\n"
            "And the workflow JSON:\n"
            f"```json\n{json.dumps(wf, indent=2)}\n```\n"
            "Import this into Make Dataset."
        )
        assert extract_workflow_json(markdown_reply) == wf

        generic_fence = f"Plan:\n```\n{json.dumps(wf)}\n```"
        assert extract_workflow_json(generic_fence) == wf

        pure_json = "\ufeff" + json.dumps(wf)
        assert extract_workflow_json(pure_json) == wf

        inline_prose = f"Use this configuration: {json.dumps(wf)} Done."
        assert extract_workflow_json(inline_prose) == wf

    @pytest.mark.parametrize(
        "bad_text,expected_substr",
        [
            ("", "Empty"),
            ("No JSON anywhere in this message.", "No workflow JSON"),
            ("```json\n[1, 2, 3]\n```", "JSON object"),
            ("[1, 2, 3]", "JSON object"),
            ('```json\n{"workflow_schema": 2, "cards": [}\n```', "Malformed workflow JSON"),
        ],
    )
    def test_extract_workflow_json_rejects_invalid_inputs(
        self, bad_text: str, expected_substr: str
    ):
        with pytest.raises(ValueError, match=expected_substr):
            extract_workflow_json(bad_text)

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
                "cards": [{"class": "InventedCard", "check_state": True, "params": {}}],
            },
        ],
    )
    def test_preview_rejects_invalid_schema_booleans_and_unknown_params(self, bad_doc: dict):
        raw = f"```json\n{json.dumps(bad_doc)}\n```"
        preview = preview_workflow_proposal(raw)
        assert isinstance(preview, WorkflowProposalPreview)
        assert preview.valid is False
        assert preview.normalized_document is None
        assert len(preview.errors) >= 1
        assert "FAILED" in preview.preview_text

    def test_normalized_workflow_imports_transactionally_and_no_ai_gui_button(self):
        doc = {
            "workflow_schema": 2,
            "software_version": "test",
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
        }
        preview = preview_workflow_proposal(f"```json\n{json.dumps(doc, indent=2)}\n```")
        assert preview.valid is True
        assert preview.normalized_document is not None
        meta = preview.normalized_document["metadata"]
        assert meta["validated"] is True
        assert meta["estimated_risk"] == "low"
        assert "ai_generated" not in meta
        assert validate_workflow(preview.normalized_document).valid is True

        _app()
        page = MakeDataWidget()
        try:
            assert not hasattr(page, "ai_assistant_action")
            assert not hasattr(page, "ai_assistant_button")
            assert not hasattr(page, "create_ai_assistant_dialog")
            assert not hasattr(page, "open_ai_assistant_dialog")

            with patch("NepTrainKit.core.MessageManager.send_success_message"), patch(
                "NepTrainKit.core.MessageManager.send_warning_message"
            ), patch("NepTrainKit.core.MessageManager.send_error_message"):
                ok = page.import_workflow_document(preview.normalized_document, replace=True)
                assert ok is True
                assert [c.__class__.__name__ for c in page.workspace_card_widget.cards] == [
                    "CrystalPrototypeBuilderCard",
                    "SuperCellCard",
                    "PerturbCard",
                ]

                # Invalid import must leave existing workspace completely untouched.
                bad_ok = page.import_workflow_document(
                    {"workflow_schema": 999, "cards": [{"class": "PerturbCard", "params": {}}]},
                    replace=True,
                )
                assert bad_ok is False
                assert len(page.workspace_card_widget.cards) == 3
        finally:
            _dispose(page)
