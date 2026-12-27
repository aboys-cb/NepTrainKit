"""Strict workflow validation, legacy parameter migration, and safety tests."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from ase.io import read

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from NepTrainKit.core.cards.params import (  # noqa: E402
    LEGACY_MIGRATION_REGISTRY,
    UnsupportedCardFormatError,
    has_legacy_migration,
    migrate_card_params,
    params_from_dict,
)
from NepTrainKit.core.workflow import (  # noqa: E402
    CARD_REGISTRY,
    SUPPORTED_WORKFLOW_SCHEMAS,
    WorkflowError,
    WorkflowValidationResult,
    load_workflow,
    validate_workflow,
)

SI2 = PROJECT_ROOT / "tests" / "data" / "Si2.vasp"


def _wf(*cards, schema=2, **extra):
    doc = {"workflow_schema": schema, "software_version": "test", "cards": list(cards)}
    doc.update(extra)
    return doc


class TestSchemaVersionValidation:
    @pytest.mark.parametrize("bad_schema", [999, 0, -1, 3, "2", 2.0, True, False, None, []])
    def test_rejects_unsupported_or_non_integer_workflow_schema(self, bad_schema):
        doc = {
            "workflow_schema": bad_schema,
            "cards": [{"class": "SuperCellCard", "check_state": True, "params": {}}],
        }
        report = validate_workflow(doc)
        assert isinstance(report, WorkflowValidationResult)
        assert report.valid is False
        assert any(
            err.code in {"invalid-schema-version", "unsupported-schema-version"}
            for err in report.errors
        )
        with pytest.raises(WorkflowError):
            load_workflow(doc)

    @pytest.mark.parametrize("bad_lib_schema", [2, 99, "1", True, None])
    def test_rejects_unsupported_library_schema(self, bad_lib_schema):
        doc = {
            "library_schema": bad_lib_schema,
            "name": "bad",
            "workflow": _wf({"class": "SuperCellCard", "params": {}}),
        }
        report = validate_workflow(doc)
        assert report.valid is False
        assert any(
            err.code in {"invalid-library-schema", "unsupported-library-schema"}
            for err in report.errors
        )
        with pytest.raises(WorkflowError):
            load_workflow(doc)

    def test_accepts_schema_1_with_warning_and_schema_2_or_omitted(self):
        assert SUPPORTED_WORKFLOW_SCHEMAS == frozenset({1, 2})
        r1 = validate_workflow(
            {
                "workflow_schema": 1,
                "cards": [{"class": "PerturbCard", "scaling_condition": [0.2], "num_condition": [2]}],
            }
        )
        assert r1.valid is True
        assert r1.schema == 1
        assert any(w.code == "legacy-schema" for w in r1.warnings)
        assert any(w.code == "legacy-card-migrated" for w in r1.warnings)

        r2 = validate_workflow(_wf({"class": "SuperCellCard", "params": {}}))
        assert r2.valid is True
        assert r2.schema == 2

        omitted = validate_workflow({"cards": [{"class": "SuperCellCard", "params": {}}]})
        assert omitted.valid is True
        assert omitted.schema == 2

    def test_rejects_non_string_software_version(self):
        doc = {
            "workflow_schema": 2,
            "software_version": 123,
            "cards": [{"class": "SuperCellCard", "params": {}}],
        }
        report = validate_workflow(doc)
        assert report.valid is False
        assert any(err.code == "invalid-software-version" for err in report.errors)


class TestStrictBooleanValidation:
    @pytest.mark.parametrize("bad_bool", ["false", "true", "0", 0, 1, None, []])
    def test_rejects_non_bool_check_state_and_enabled(self, bad_bool):
        doc = _wf({"class": "SuperCellCard", "check_state": bad_bool, "params": {}})
        report = validate_workflow(doc)
        assert report.valid is False
        assert any(err.code == "invalid-boolean" for err in report.errors)
        with pytest.raises(WorkflowError):
            load_workflow(doc)

        doc_enabled = _wf({"class": "SuperCellCard", "enabled": bad_bool, "params": {}})
        report_enabled = validate_workflow(doc_enabled)
        assert report_enabled.valid is False
        assert any(err.code == "invalid-boolean" for err in report_enabled.errors)

    @pytest.mark.parametrize("field_name", ["merge", "merge_enabled"])
    @pytest.mark.parametrize("bad_bool", ["false", "true", 0, 1, None])
    def test_rejects_non_bool_fork_merge_flags(self, field_name, bad_bool):
        fork = {
            "class": "WorkflowFork",
            "check_state": True,
            field_name: bad_bool,
            "branches": [
                {"enabled": True, "cards": [{"class": "SuperCellCard", "params": {}}]},
            ],
        }
        report = validate_workflow(_wf(fork))
        assert report.valid is False
        assert any(err.code == "invalid-boolean" for err in report.errors)
        with pytest.raises(WorkflowError):
            load_workflow(_wf(fork))

    @pytest.mark.parametrize("bad_bool", ["false", "true", 0, 1, None])
    def test_rejects_non_bool_fork_branch_enabled(self, bad_bool):
        fork = {
            "class": "WorkflowFork",
            "check_state": True,
            "merge": True,
            "branches": [
                {"enabled": bad_bool, "cards": [{"class": "SuperCellCard", "params": {}}]},
            ],
        }
        report = validate_workflow(_wf(fork))
        assert report.valid is False
        assert any(err.code == "invalid-boolean" for err in report.errors)

    def test_rejects_non_bool_inside_card_params(self):
        doc = _wf(
            {
                "class": "PerturbCard",
                "check_state": True,
                "params": {"use_seed": "false", "max_num": 5},
            }
        )
        report = validate_workflow(doc)
        assert report.valid is False
        assert any(err.code == "invalid-card-params" for err in report.errors)
        with pytest.raises(UnsupportedCardFormatError):
            load_workflow(doc)

        doc_nested = _wf(
            {
                "class": "SuperCellCard",
                "check_state": True,
                "params": {"fixed_axis_flags": ["false", False, False]},
            }
        )
        assert validate_workflow(doc_nested).valid is False

    def test_rejects_conflicting_enabled_and_merge_aliases(self):
        conflict_card = _wf(
            {"class": "SuperCellCard", "check_state": True, "enabled": False, "params": {}}
        )
        assert any(e.code == "conflicting-enabled-state" for e in validate_workflow(conflict_card).errors)

        conflict_fork = _wf(
            {
                "class": "WorkflowFork",
                "merge": True,
                "merge_enabled": False,
                "branches": [{"cards": [{"class": "SuperCellCard", "params": {}}]}],
            }
        )
        assert any(e.code == "conflicting-merge-state" for e in validate_workflow(conflict_fork).errors)


class TestEarlyParamAndBoundsValidation:
    def test_unknown_param_key_fails_at_load_and_validate(self):
        doc = _wf(
            {"class": "SuperCellCard", "check_state": True, "params": {"super_scale": [2, 2, 2], "unknown_k": 1}}
        )
        report = validate_workflow(doc)
        assert report.valid is False
        assert any("unknown_k" in err.message for err in report.errors)
        with pytest.raises(UnsupportedCardFormatError, match="unknown_k"):
            load_workflow(doc)

    @pytest.mark.parametrize(
        "card_class,params",
        [
            ("SuperCellCard", {"max_atoms": "ten"}),
            ("SuperCellCard", {"max_atoms": 2.5}),
            ("SuperCellCard", {"max_atoms": True}),
            ("SuperCellCard", {"max_atoms": 0}),
            ("SuperCellCard", {"super_scale": [2, 2]}),
            ("SuperCellCard", {"super_scale": [0, 2, 2]}),
            ("SuperCellCard", {"mode": "invalid_mode"}),
            ("PerturbCard", {"max_distance": -0.2}),
            ("PerturbCard", {"max_distance": float("nan")}),
            ("PerturbCard", {"max_num": 0}),
            ("PerturbCard", {"engine_type": 5}),
            ("CellStrainCard", {"axes": "quadraxial"}),
            ("CellStrainCard", {"x_range": [5.0, -5.0, 1.0]}),
            ("CellStrainCard", {"x_range": [-5.0, 5.0, 0.0]}),
            ("BainPathCard", {"axis": "w"}),
            ("FPSFilterDataCard", {"n_samples": 10}),  # missing required nep_path
            ("FPSFilterDataCard", {"nep_path": "bundled:nep89", "n_samples": 0}),
            ("FPSFilterDataCard", {"nep_path": "bundled:nep89", "backend": "tpu"}),
            ("FPSFilterDataCard", {"nep_path": "bundled:nep89", "strategy": "random"}),
            ("VacancyDefectCard", {"concentration_condition": 1.5}),
            ("VacancyDefectCard", {"count_mode": "unknown"}),
            ("RandomSlabCard", {"hkl_list": [[0, 0, 0]]}),
            ("RandomSlabCard", {"layer_range": [6, 3, 1]}),
            ("CrystalPrototypeBuilderCard", {"a_range": [-1.0, 2.0, 0.5]}),
            ("CrystalPrototypeBuilderCard", {"lattice": "sc"}),
            ("MagneticOrderCard", {"axis": [0.0, 0.0, 0.0]}),
            ("MagneticOrderCard", {"afm_mode": "diagonal"}),
            ("MagneticOrderCard", {"afm_kvec": "211"}),
            ("SetMagneticMomentsCard", {"format": "tensor"}),
            ("SetMagneticMomentsCard", {"source": "magic"}),
            ("SpinSpiralCard", {"chirality": "sideways"}),
            ("SmallAngleSpinTiltCard", {"bond_filter_mode": "Diagonal"}),
            ("SpinDisorderCard", {"mode": "shuffle"}),
            ("CorrelatedRandomSpinCard", {"correlation_kernel": "matern"}),
            ("FoldedHelixCard", {"sequence_mode": "zigzag"}),
            ("LocalMagneticResponseCard", {"response_kind": "quadrupole"}),
            ("SOCTextureResponseCard", {"q_definition": "invalid_units"}),
            ("MagnetoelasticResponseCard", {"bain_axis": "w"}),
            ("CompositionSweepCard", {"method": "MonteCarlo"}),
            ("OrderedAlloyPrototypeCard", {"prototype": "D03"}),
            ("CompositionGradientCard", {"axis": "w"}),
            ("RandomOccupancyCard", {"mode": "exact"}),
            ("ConditionalReplaceCard", {"mode": 2}),
            ("InterfaceLayerMixCard", {"pair_distribution": "weighted"}),
            ("StrictGSFEPathCard", {"cut_mode": "random"}),
            ("InsertDefectCard", {"axis": "w"}),
            ("LocalSolvationCard", {"center_mode": "random"}),
            ("SolventBoxFillCard", {"count_mode": "molarity"}),
            ("LayerCopyCard", {"distance_mode": "overlap"}),
            ("VibrationModePerturbCard", {"distribution": "cauchy"}),
            ("GroupLabelCard", {"miller_index": "210"}),
            ("OrganicMolConfigPBCCard", {"pbc_mode": "maybe"}),
            ("OrganicMolConfigPBCCard", {"torsion_range_deg": [60.0, -60.0]}),
            ("RandomPackingCard", {"composition_mode": "auto"}),
            ("CellScalingCard", {"engine_type": 2}),
            ("GeometryFilterCard", {"min_density": 5.0, "max_density": 2.0}),
        ],
    )
    def test_invalid_types_and_bounds_fail_before_run(self, card_class, params):
        doc = _wf({"class": card_class, "check_state": True, "params": params})
        report = validate_workflow(doc)
        assert report.valid is False, f"expected failure for {card_class} with {params}"
        with pytest.raises((WorkflowError, UnsupportedCardFormatError)):
            load_workflow(doc)

    def test_optional_literal_accepts_none_and_choices_and_rejects_invalid(self):
        from NepTrainKit.core.cards.params import validate_params_bounds
        from NepTrainKit.core.magnetic_response import TextureMagneticResponseParams

        for q_def in (None, "Cell reciprocal vector", "Cartesian vector"):
            params = params_from_dict(
                TextureMagneticResponseParams,
                {"q_definition": q_def},
            )
            assert params.q_definition == q_def
            assert validate_params_bounds(TextureMagneticResponseParams, params) == []
            doc = _wf({"class": "SOCTextureResponseCard", "params": {"q_definition": q_def}})
            assert validate_workflow(doc).valid is True

        with pytest.raises(UnsupportedCardFormatError, match="q_definition"):
            params_from_dict(TextureMagneticResponseParams, {"q_definition": "bad_q"})

        bad_instance = TextureMagneticResponseParams(q_definition="bad_q")  # type: ignore[arg-type]
        errors = validate_params_bounds(TextureMagneticResponseParams, bad_instance)
        assert any("q_definition" in err for err in errors)

    def test_legacy_enum_aliases_normalize_before_literal_coercion(self):
        from NepTrainKit.core.cards.alloy import (
            CompositionGradientParams,
            CompositionSweepParams,
            OrderedAlloyPrototypeParams,
        )
        from NepTrainKit.core.cards.magnetism import (
            CorrelatedRandomSpinParams,
            SetMagneticMomentsParams,
            SmallAngleSpinTiltParams,
        )
        from NepTrainKit.core.cards.structure import GroupLabelParams

        assert params_from_dict(
            SetMagneticMomentsParams, {"format": "collinear"}
        ).format == "Collinear (scalar)"
        assert params_from_dict(
            SetMagneticMomentsParams, {"format": "noncollinear"}
        ).format == "Non-collinear (vector)"
        assert params_from_dict(
            OrderedAlloyPrototypeParams, {"prototype": "l12"}
        ).prototype == "L12/A3B"
        assert params_from_dict(
            SmallAngleSpinTiltParams, {"bond_filter_mode": "In plane (normal)"}
        ).bond_filter_mode == "Near plane"
        assert params_from_dict(
            CorrelatedRandomSpinParams, {"correlation_kernel": "gaussian"}
        ).correlation_kernel == "squared_exponential"
        assert params_from_dict(
            CompositionGradientParams, {"axis": "z"}
        ).axis == "c"
        assert params_from_dict(
            CompositionSweepParams,
            {"method": "sobol", "budget_mode": "balance component counts"},
        ) == CompositionSweepParams(method="Sobol", budget_mode="Equal+Reflow")
        assert params_from_dict(
            GroupLabelParams, {"miller_index": " 110 "}
        ).miller_index == "110"

    def test_fps_filter_card_from_dict_uses_strict_params_deserialization(self):
        from PySide6.QtCore import QCoreApplication, QEvent
        from PySide6.QtWidgets import QApplication

        QApplication.instance() or QApplication([])
        from NepTrainKit.ui.views._card.fps_filter_card import FPSFilterDataCard

        card = FPSFilterDataCard()
        try:
            card.from_dict(
                {
                    "class": "FPSFilterDataCard",
                    "check_state": True,
                    "params": {
                        "nep_path": "bundled:nep89",
                        "n_samples": 42,
                        "min_distance": 0.05,
                        "backend": "cpu",
                        "strategy": "physics",
                    },
                }
            )
            params = card.get_params()
            assert params.nep_path == "bundled:nep89"
            assert params.n_samples == 42
            assert params.min_distance == pytest.approx(0.05)
            assert params.backend == "cpu"
            assert params.strategy == "physics"

            with pytest.raises(UnsupportedCardFormatError, match="unknown_fps_key"):
                card.from_dict(
                    {
                        "class": "FPSFilterDataCard",
                        "check_state": True,
                        "params": {
                            "nep_path": "bundled:nep89",
                            "unknown_fps_key": 1,
                        },
                    }
                )

            with pytest.raises(UnsupportedCardFormatError, match="strategy"):
                card.from_dict(
                    {
                        "class": "FPSFilterDataCard",
                        "check_state": True,
                        "params": {
                            "nep_path": "bundled:nep89",
                            "strategy": "bogus_strategy",
                        },
                    }
                )
        finally:
            card.close()
            card.deleteLater()
            QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    def test_set_combo_value_fallback_and_warning_on_unmatched(self):
        from PySide6.QtWidgets import QApplication, QComboBox

        QApplication.instance() or QApplication([])
        from NepTrainKit.ui.views._card.i18n_utils import set_combo_value

        combo = QComboBox()
        combo.setObjectName("test_mode_combo")
        combo.addItem("First Mode", userData="first_key")
        combo.addItem("Second Mode", userData="second_key")

        with patch("NepTrainKit.ui.views._card.i18n_utils.logger.warning") as mock_warn:
            set_combo_value(combo, "second_key")
            assert combo.currentIndex() == 1
            mock_warn.assert_not_called()

            set_combo_value(combo, "First Mode")
            assert combo.currentIndex() == 0
            mock_warn.assert_not_called()

            set_combo_value(combo, "  SECOND_KEY ")
            assert combo.currentIndex() == 1
            mock_warn.assert_not_called()

            set_combo_value(combo, " first mode ")
            assert combo.currentIndex() == 0
            mock_warn.assert_not_called()

            set_combo_value(combo, "nonexistent_option")
            mock_warn.assert_called_once()
            args = mock_warn.call_args.args
            assert "nonexistent_option" in repr(args)
            assert "test_mode_combo" in repr(args)


class TestContainerStructureValidation:
    @pytest.mark.parametrize("bad_branches", ["not-a-list", {}, 123, None])
    def test_fork_rejects_non_list_branches(self, bad_branches):
        doc = _wf({"class": "WorkflowFork", "check_state": True, "branches": bad_branches})
        report = validate_workflow(doc)
        assert report.valid is False
        assert any(err.code == "invalid-branches" for err in report.errors)
        with pytest.raises(WorkflowError):
            load_workflow(doc)

    @pytest.mark.parametrize("bad_branch", ["oops", 42, None, []])
    def test_fork_rejects_non_object_branch_entries_without_skipping(self, bad_branch):
        doc = _wf(
            {
                "class": "WorkflowFork",
                "check_state": True,
                "merge": True,
                "branches": [
                    {"enabled": True, "cards": [{"class": "SuperCellCard", "params": {}}]},
                    bad_branch,
                ],
            }
        )
        report = validate_workflow(doc)
        assert report.valid is False
        assert any(err.code == "invalid-branch-entry" for err in report.errors)
        with pytest.raises(WorkflowError):
            load_workflow(doc)

    def test_fork_rejects_nested_fork_and_more_than_three_branches(self):
        nested = _wf(
            {
                "class": "WorkflowFork",
                "branches": [
                    {"cards": [{"class": "WorkflowFork", "branches": []}]},
                ],
            }
        )
        assert any(err.code == "invalid-nested-card" for err in validate_workflow(nested).errors)

        too_many = _wf(
            {
                "class": "WorkflowFork",
                "branches": [
                    {"cards": [{"class": "SuperCellCard", "params": {}}]}
                    for _ in range(4)
                ],
            }
        )
        assert any(err.code == "too-many-branches" for err in validate_workflow(too_many).errors)

    @pytest.mark.parametrize("bad_filter", ["bad", 123, [], True])
    def test_group_rejects_non_object_filter_card_without_skipping(self, bad_filter):
        doc = _wf(
            {
                "class": "CardGroup",
                "check_state": True,
                "card_list": [{"class": "SuperCellCard", "params": {}}],
                "filter_card": bad_filter,
            }
        )
        report = validate_workflow(doc)
        assert report.valid is False
        assert any(err.code == "invalid-filter-card" for err in report.errors)
        with pytest.raises(WorkflowError):
            load_workflow(doc)

    def test_group_rejects_non_dataset_filter_card_and_bad_card_list(self):
        wrong_filter = _wf(
            {
                "class": "CardGroup",
                "card_list": [{"class": "SuperCellCard", "params": {}}],
                "filter_card": {"class": "PerturbCard", "params": {}},
            }
        )
        assert any(err.code == "invalid-filter-card" for err in validate_workflow(wrong_filter).errors)

        bad_list = _wf({"class": "CardGroup", "card_list": "not-a-list"})
        assert any(err.code == "invalid-card-list" for err in validate_workflow(bad_list).errors)

        nested_fork = _wf(
            {
                "class": "CardGroup",
                "card_list": [{"class": "WorkflowFork", "branches": []}],
            }
        )
        assert any(err.code == "invalid-nested-card" for err in validate_workflow(nested_fork).errors)


class TestValidateWorkflowApiAndWarnings:
    def test_validate_workflow_collects_multiple_errors_and_never_imports_qt(self, tmp_path):
        bad_doc = {
            "workflow_schema": 999,
            "cards": [
                {"class": "SuperCellCard", "check_state": "false", "params": {"max_atoms": -5}},
                {"class": "NoSuchCard", "params": {}},
            ],
        }
        path = tmp_path / "bad.json"
        path.write_text(json.dumps(bad_doc), encoding="utf-8")

        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                """
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from NepTrainKit.core.workflow import validate_workflow

report = validate_workflow(Path(sys.argv[2]))
assert report.valid is False
assert len(report.errors) >= 3
assert "PySide6.QtWidgets" not in sys.modules
assert "NepTrainKit.ui" not in sys.modules
print(json.dumps(report.to_dict()))
""",
                str(SRC_PATH),
                str(path),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        parsed = json.loads(proc.stdout)
        assert parsed["valid"] is False
        assert len(parsed["errors"]) >= 3

    def test_validate_workflow_handles_invalid_json_and_missing_file(self, tmp_path):
        missing = validate_workflow(tmp_path / "does_not_exist.json")
        assert missing.valid is False
        assert missing.errors[0].code == "file-not-found"

        broken = validate_workflow("{not valid json")
        assert broken.valid is False
        assert broken.errors[0].code == "invalid-json"

        not_obj = validate_workflow("[1, 2, 3]")
        assert not_obj.valid is False
        assert not_obj.errors[0].code == "invalid-document"

    def test_validate_workflow_reports_safety_warnings(self, tmp_path):
        stale_model = str(tmp_path / "missing_nep.txt")
        doc = _wf(
            {"class": "PerturbCard", "params": {"max_num": 5000}},
            {"class": "RandomVacancyCard", "params": {"rules": [], "max_structures": 2}},
            {"class": "FPSFilterDataCard", "params": {"nep_path": stale_model, "n_samples": 10}},
        )
        report = validate_workflow(doc)
        assert report.valid is True
        warning_codes = {w.code for w in report.warnings}
        assert "large-output-risk" in warning_codes
        assert "empty-rules" in warning_codes
        assert "missing-external-file" in warning_codes


class TestLegacyMigrationParity:
    CORE_LEGACY_CASES = [
        (
            "PerturbCard",
            {
                "class": "PerturbCard",
                "check_state": True,
                "engine_type": 0,
                "scaling_condition": [0.18],
                "num_condition": [4],
                "organic": True,
                "use_element_scaling": True,
                "element_scalings": {"Si": 0.1},
                "use_seed": True,
                "seed": [13],
            },
        ),
        (
            "SuperCellCard",
            {
                "class": "SuperCellCard",
                "check_state": True,
                "super_cell_type": 2,
                "super_cell_radio_button": True,
                "super_scale_condition": [2, 2, 2],
                "super_cell_condition": [15.0, 16.0, 17.0],
                "max_atoms_condition": [80],
                "fixed_axis_flags": [False, False, True],
                "fixed_axis_scale": [1, 1, 2],
            },
        ),
        (
            "SuperCellCard",
            {
                "class": "SuperCellCard",
                "check_state": True,
                "params": {
                    "behavior_type": 1,
                    "mode": "cell",
                    "target_cell": [20.0, 18.0, 14.0],
                    "fixed_axis_flags": [False, False, True],
                    "fixed_axis_scale": [1, 1, 1],
                },
            },
        ),
        (
            "CellScalingCard",
            {
                "class": "CellScalingCard",
                "check_state": True,
                "engine_type": 0,
                "scaling_condition": [0.06],
                "num_condition": [8],
                "perturb_angle": False,
                "organic": True,
                "use_seed": True,
                "seed": [5],
            },
        ),
        (
            "CellStrainCard",
            {
                "class": "CellStrainCard",
                "check_state": True,
                "engine_type": "biaxial",
                "x_range": [-2.0, 2.0, 2.0],
                "y_range": [-3.0, 3.0, 3.0],
                "z_range": [0.0, 0.0, 1.0],
                "organic": True,
            },
        ),
        (
            "FPSFilterDataCard",
            {
                "class": "FPSFilterDataCard",
                "check_state": True,
                "nep_path": "/tmp/custom_nep.txt",
                "num_condition": [12],
                "min_distance_condition": [0.02],
            },
        ),
        (
            "VacancyDefectCard",
            {
                "class": "VacancyDefectCard",
                "check_state": True,
                "engine_type": [0],
                "num_condition": [2],
                "num_radio_button": False,
                "concentration_condition": [0.25],
                "max_atoms_condition": [7],
                "use_seed": True,
                "seed": [9],
            },
        ),
        (
            "RandomVacancyCard",
            {
                "class": "RandomVacancyCard",
                "check_state": True,
                "rules": '[{"element":"Si","count":[1,1],"count_mode":"fixed"}]',
                "max_atoms_condition": [5],
                "use_seed": True,
                "seed": [3],
            },
        ),
        (
            "RandomDopingCard",
            {
                "class": "RandomDopingCard",
                "check_state": True,
                "rules": '[{"target":"Si","dopants":{"Ge":1.0},"use":"count","count":[1,1]}]',
                "doping_type": "Exact",
                "max_atoms_condition": [3],
                "use_seed": True,
                "seed": [23],
            },
        ),
        (
            "RandomSlabCard",
            {
                "class": "RandomSlabCard",
                "check_state": True,
                "params": {
                    "h_range": [0, 1, 2],
                    "k_range": [0, 0, 1],
                    "l_range": [1, 2, 1],
                    "layer_range": [2, 2, 1],
                    "vacuum_range": [10.0, 11.0, 2.0],
                },
            },
        ),
        (
            "MagneticOrderCard",
            {
                "class": "MagneticOrderCard",
                "check_state": True,
                "format": "Non-collinear (vector)",
                "magmom_map": "Fe:2.0",
                "gen_fm": True,
                "gen_afm": True,
                "afm_mode": "group A/B",
                "pm_count": [6],
                "seed": [4],
                "max_outputs": [12],
            },
        ),
        (
            "ConditionalReplaceCard",
            {
                "class": "ConditionalReplaceCard",
                "check_state": True,
                "target": "Si",
                "new_atoms": "Ge,C",
                "ratios": "0.5,0.5",
                "condition": "",
                "seed": [0],
                "mode": 1,
            },
        ),
        (
            "CompositionSweepCard",
            {
                "class": "CompositionSweepCard",
                "check_state": True,
                "elements": "Co,Ni",
                "order": "Binary",
                "method": "Grid",
                "step": [0.5],
                "n_points": [20],
                "min_fraction": [0.0],
                "max_outputs": [10],
                "seed": [0],
            },
        ),
        (
            "LayerCopyCard",
            {
                "class": "LayerCopyCard",
                "check_state": True,
                "preset_index": 0,
                "dz_expr": "A + z*0",
                "params": "A=1.5",
                "apply_mode": 2,
                "elements": "Si",
                "z_range": [0.0, 2.0],
                "wrap": True,
                "extend_cell_z": False,
                "extra_vacuum": [1.0],
                "layers": [2],
                "distance": [4.0],
            },
        ),
        (
            "GroupLabelCard",
            {
                "class": "GroupLabelCard",
                "check_state": True,
                "mode": "k-vector",
                "kvec": "100",
                "group_a": "L1",
                "group_b": "L2",
            },
        ),
        (
            "CrystalPrototypeBuilderCard",
            {
                "class": "CrystalPrototypeBuilderCard",
                "check_state": True,
                "params": {
                    "lattice": "bcc",
                    "element": "Fe",
                    "a_range": [2.9, 2.9, 0.1],
                    "covera": 1.633,
                    "auto_supercell": False,
                    "max_atoms": 128,
                    "rep": [3, 3, 3],
                    "max_outputs": 1,
                },
            },
        ),
        (
            "BainPathCard",
            {
                "class": "BainPathCard",
                "check_state": True,
                "params": {
                    "axis": "z",
                    "ca_range": [1.0, 1.2, 0.2],
                    "mode": "constant_volume",
                    "volume_scale_range": [1.0, 1.0, 1.0],
                    "scale_atoms": True,
                },
            },
        ),
    ]

    @pytest.mark.parametrize("card_class,legacy_entry", CORE_LEGACY_CASES)
    def test_headless_legacy_migration_matches_ui_from_dict(self, card_class, legacy_entry):
        from PySide6.QtCore import QCoreApplication, QEvent
        from PySide6.QtWidgets import QApplication

        QApplication.instance() or QApplication([])
        import NepTrainKit.ui.views._card  # noqa: F401
        from NepTrainKit.core import CardManager

        _, _, params_module, params_name, _ = CARD_REGISTRY[card_class]
        params_type = getattr(__import__(params_module, fromlist=[params_name]), params_name)

        migrated_dict, _warnings, was_migrated = migrate_card_params(
            params_type,
            legacy_entry,
            card_name=card_class,
        )
        headless_params = params_from_dict(params_type, migrated_dict)

        widget = CardManager.card_info_dict[card_class]()
        try:
            with patch("NepTrainKit.core.MessageManager.send_warning_message"):
                widget.from_dict(legacy_entry)
            ui_params = widget.get_params()
        finally:
            widget.close()
            widget.deleteLater()
            QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

        if card_class == "FPSFilterDataCard":
            # UI preserves local Config backend/chunk_max_atoms while headless uses portable defaults.
            assert Path(headless_params.nep_path) == Path(ui_params.nep_path)
            assert headless_params.n_samples == ui_params.n_samples
            assert headless_params.min_distance == ui_params.min_distance
            assert headless_params.strategy == ui_params.strategy
            assert headless_params.existing_dataset_path == ui_params.existing_dataset_path
        elif card_class == "MagneticOrderCard":
            # UI stores list from SpinBoxUnitInputFrame while dataclass may hold tuple/list.
            assert list(headless_params.axis) == list(ui_params.axis)
            assert headless_params.format == ui_params.format
            assert headless_params.afm_mode == ui_params.afm_mode
            assert headless_params.gen_fm == ui_params.gen_fm
            assert headless_params.gen_afm == ui_params.gen_afm
            assert headless_params.pm_count == ui_params.pm_count
            assert headless_params.seed == ui_params.seed
            assert headless_params.max_outputs == ui_params.max_outputs
        elif card_class == "RandomDopingCard":
            # UI rule widget fills default keys for omitted rule fields; verify
            # exact field values and identical operation output on Si2.
            assert headless_params.doping_type == ui_params.doping_type
            assert headless_params.max_structures == ui_params.max_structures
            assert headless_params.use_seed == ui_params.use_seed
            assert headless_params.seed == ui_params.seed
            assert len(headless_params.rules) == len(ui_params.rules) == 1
            for key, value in headless_params.rules[0].items():
                assert ui_params.rules[0][key] == value
            from NepTrainKit.core.cards.alloy import RandomDopingOperation

            seed_atoms = read(SI2)
            assert RandomDopingOperation().run_structure(seed_atoms, headless_params) == (
                RandomDopingOperation().run_structure(seed_atoms, ui_params)
            )
        else:
            assert headless_params == ui_params, (card_class, headless_params, ui_params)

        # Also verify the full workflow validates cleanly headlessly.
        report = validate_workflow({"workflow_schema": 1, "cards": [legacy_entry]})
        assert report.valid is True, report.errors
        if "params" not in legacy_entry:
            assert was_migrated is True

    def test_legacy_flat_workflow_executes_end_to_end_headlessly(self):
        legacy_workflow = {
            "workflow_schema": 1,
            "cards": [
                {
                    "class": "SuperCellCard",
                    "check_state": True,
                    "super_scale_condition": [2, 2, 1],
                },
                {
                    "class": "CellStrainCard",
                    "check_state": True,
                    "engine_type": "uniaxial",
                    "x_range": [-2.0, 2.0, 2.0],
                    "y_range": [0.0, 0.0, 1.0],
                    "z_range": [0.0, 0.0, 1.0],
                    "organic": False,
                },
                {
                    "class": "PerturbCard",
                    "check_state": True,
                    "scaling_condition": [0.1],
                    "num_condition": [2],
                    "use_seed": True,
                    "seed": [1],
                },
            ],
        }
        run = load_workflow(legacy_workflow)
        result = run.run([read(SI2)])
        assert result.card_names() == ["SuperCellCard", "CellStrainCard", "PerturbCard"]
        assert [len(atoms) for atoms in result.outputs("SuperCellCard")] == [8]
        assert len(result.final()) == len(result.outputs("CellStrainCard")) * 2

    def test_direct_params_from_dict_supports_legacy_and_rejects_unknown_keys(self):
        from NepTrainKit.core.cards.filter import GeometryFilterParams
        from NepTrainKit.core.cards.lattice import PerturbParams, SuperCellParams

        assert has_legacy_migration(PerturbParams) is True
        assert has_legacy_migration(GeometryFilterParams) is False
        assert "PerturbParams" in LEGACY_MIGRATION_REGISTRY

        migrated = params_from_dict(
            PerturbParams,
            {"scaling_condition": [0.12], "num_condition": [6], "organic": True, "seed": [9]},
        )
        assert migrated == PerturbParams(
            max_distance=0.12,
            max_num=6,
            identify_organic=True,
            element_scalings={},
            seed=9,
        )

        with pytest.raises(UnsupportedCardFormatError, match="no_such_legacy_key"):
            params_from_dict(
                PerturbParams,
                {"scaling_condition": [0.12], "no_such_legacy_key": 42},
            )

        with pytest.raises(UnsupportedCardFormatError, match="no_such_key"):
            params_from_dict(SuperCellParams, {"super_scale": [2, 2, 2], "no_such_key": 1})

        with pytest.raises(UnsupportedCardFormatError, match="legacy_foo"):
            params_from_dict(GeometryFilterParams, {"legacy_foo": 1})
