"""Unit tests for the pure-Python ``NepTrainKit.core.query_expr`` engine."""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from NepTrainKit.core import query_expr
from NepTrainKit.core.query_expr import (
    DatasetExpressionEvaluator,
    QueryFieldSpec,
    build_expression_completer_cache,
    evaluate_dataset_expression,
    normalise_expression_text,
    parse_expression,
)
from NepTrainKit.core.structure import Structure
from NepTrainKit.core.types import FieldDomain, FieldValueShape

ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = ROOT / "src"
QUERY_EXPR_PATH = SRC_ROOT / "NepTrainKit" / "core" / "query_expr.py"


class _LightweightPairedDataset:
    """Pure-Python stand-in for paired prediction/reference datasets (zero Qt)."""

    def __init__(
        self,
        pred: np.ndarray,
        ref: np.ndarray,
        group_ids: list[int] | np.ndarray,
        title: str,
        has_atom_groups: bool = False,
    ) -> None:
        pred_arr = np.asarray(pred, dtype=np.float64)
        ref_arr = np.asarray(ref, dtype=np.float64)
        if pred_arr.ndim == 1:
            pred_arr = pred_arr.reshape(-1, 1)
        if ref_arr.ndim == 1:
            ref_arr = ref_arr.reshape(-1, 1)
        self.cols = int(ref_arr.shape[1])
        self.x_cols = slice(self.cols, None)
        self.y_cols = slice(None, self.cols)
        self.now_data = np.hstack([pred_arr, ref_arr])
        self.group_array = SimpleNamespace(now_data=np.asarray(group_ids, dtype=np.int64))
        self.title = title
        self._has_atom_groups = has_atom_groups


def _make_structure(
    species: list[str],
    *,
    cell_diag: tuple[float, float, float] = (3.0, 4.0, 5.0),
    energy: float | None = None,
    forces: np.ndarray | None = None,
    virial: np.ndarray | None = None,
    spin: np.ndarray | None = None,
    charge: np.ndarray | None = None,
    tensor: np.ndarray | None = None,
    tag: str = "cfg",
) -> Structure:
    n = len(species)
    lattice = np.diag(np.asarray(cell_diag, dtype=np.float32))
    pos = np.arange(n * 3, dtype=np.float32).reshape(n, 3) * 0.1
    atomic_properties: dict[str, np.ndarray] = {
        "species": np.asarray(species, dtype=object),
        "pos": pos,
    }
    properties = [
        {"name": "species", "type": "S", "count": 1},
        {"name": "pos", "type": "R", "count": 3},
    ]
    if forces is not None:
        atomic_properties["forces"] = np.asarray(forces, dtype=np.float32)
        properties.append({"name": "forces", "type": "R", "count": 3})
    if spin is not None:
        atomic_properties["spin"] = np.asarray(spin, dtype=np.float32)
        properties.append({"name": "spin", "type": "R", "count": 3})
    if charge is not None:
        atomic_properties["charge"] = np.asarray(charge, dtype=np.float32)
        properties.append({"name": "charge", "type": "R", "count": 1})
    if tensor is not None:
        atomic_properties["tensor"] = np.asarray(tensor, dtype=np.float32)
        properties.append({"name": "tensor", "type": "R", "count": int(np.prod(tensor.shape[1:]))})
    additional_fields: dict[str, object] = {"Config_type": tag}
    if energy is not None:
        additional_fields["energy"] = float(energy)
    if virial is not None:
        additional_fields["virial"] = np.asarray(virial, dtype=np.float32)
    return Structure(lattice, atomic_properties, properties, additional_fields)


def _build_pure_python_dataset():
    """Create a 4-structure pure-Python dataset with structures + paired datasets."""
    s0 = _make_structure(
        ["H", "O"],
        cell_diag=(2.0, 2.0, 2.0),
        energy=-4.0,
        forces=np.array([[0.1, 0.0, 0.0], [0.0, 0.2, 0.0]]),
        virial=np.ones(9),
        spin=np.array([[0.0, 0.0, 0.5], [0.0, 0.0, -2.0]]),
        charge=np.array([0.4, -0.4]),
        tensor=np.array([[[1.0, 0.0, 0.0], [0.0, 0.0, 0.5]], [[0.0, 0.0, 0.0], [0.0, 0.0, -1.5]]]),
        tag="water",
    )
    s1 = _make_structure(
        ["Fe", "O"],
        cell_diag=(3.0, 4.0, 5.0),
        energy=-10.0,
        forces=np.array([[0.0, 0.0, 0.5], [0.0, 0.0, 2.0]]),
        spin=np.array([[0.0, 0.0, 0.5], [0.0, 0.0, 2.0]]),
        charge=np.array([0.8, -0.8]),
        tensor=np.array([[[0.2, 0.0, 0.0], [0.0, 0.0, 0.2]], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.8]]]),
        tag="oxide",
    )
    s2 = _make_structure(
        ["Fe", "Fe", "O"],
        cell_diag=(4.0, 4.0, 4.0),
        energy=-18.0,
        forces=np.array([[0.0, 0.0, 0.4], [0.0, 0.0, 1.5], [0.0, 0.0, 0.1]]),
        spin=np.array([[0.0, 0.0, 0.4], [0.0, 0.0, 1.5], [0.0, 0.0, 0.1]]),
        charge=np.array([0.5, 0.9, -1.4]),
        tensor=np.zeros((3, 2, 3)),
        tag="oxide_fe_rich",
    )
    s3 = _make_structure(
        ["Fe", "Fe"],
        cell_diag=(2.5, 2.5, 2.5),
        energy=None,
        forces=np.array([[0.0, 0.0, 0.2], [0.0, 0.0, 0.3]]),
        spin=np.array([[0.0, 0.0, 0.2], [0.0, 0.0, 0.3]]),
        charge=np.array([0.1, 0.2]),
        tensor=np.zeros((2, 2, 3)),
        tag="metal",
    )
    structures = [s0, s1, s2, s3]

    ref_energy = np.array([[-2.0], [-5.0], [-6.0], [np.nan]])
    pred_energy = np.array([[-1.9], [-4.5], [-6.2], [0.0]])
    energy_ds = _LightweightPairedDataset(pred_energy, ref_energy, [0, 1, 2, 3], title="energy")

    ref_force = np.vstack([s.forces for s in structures])
    pred_force = ref_force + np.array([0.0, 0.0, 0.05])
    force_groups = [sid for sid, s in enumerate(structures) for _ in range(len(s))]
    force_ds = _LightweightPairedDataset(
        pred_force, ref_force, force_groups, title="force", has_atom_groups=True
    )

    ref_stress = np.array(
        [
            [1.0, 2.0, 3.0, 0.0, 0.0, 0.0],
            [4.0, 5.0, 6.0, 0.1, 0.2, 0.3],
            [0.5, 0.5, 0.5, 0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ]
    )
    pred_stress = ref_stress + 0.1
    stress_ds = _LightweightPairedDataset(pred_stress, ref_stress, [0, 1, 2, 3], title="stress")

    return SimpleNamespace(
        structure=SimpleNamespace(
            all_data=structures,
            now_indices=np.array([0, 1, 2, 3], dtype=np.int64),
        ),
        datasets=[energy_ds, force_ds, stress_ds],
    )


def test_query_expr_has_zero_qt_or_core_io_static_imports():
    tree = ast.parse(QUERY_EXPR_PATH.read_text(encoding="utf-8-sig"), filename=str(QUERY_EXPR_PATH))
    forbidden_prefixes = (
        "PySide6",
        "qfluentwidgets",
        "NepTrainKit.ui",
        "NepTrainKit.core.io",
    )
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if any(alias.name == p or alias.name.startswith(p + ".") for p in forbidden_prefixes):
                    found.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if any(mod == p or mod.startswith(p + ".") for p in forbidden_prefixes):
                found.append(mod)
    assert not found, f"Disallowed imports in core/query_expr.py: {found}"


def test_query_expr_isolated_import_loads_zero_pyside6_or_ui(tmp_path: Path):
    script = (
        "import importlib, json, sys\n"
        "importlib.import_module('NepTrainKit.core.query_expr')\n"
        "payload = {\n"
        "    'pyside6': [m for m in sys.modules if m == 'PySide6' or m.startswith('PySide6.')],\n"
        "    'ui': [m for m in sys.modules if m == 'NepTrainKit.ui' or m.startswith('NepTrainKit.ui.')],\n"
        "    'core_io': [\n"
        "        m for m in sys.modules if m == 'NepTrainKit.core.io' or m.startswith('NepTrainKit.core.io.')\n"
        "    ],\n"
        "    'src_rc': 'NepTrainKit.src_rc' in sys.modules,\n"
        "}\n"
        "print(json.dumps(payload))\n"
    )
    env = os.environ.copy()
    env.update(
        {
            "PYTHONPATH": str(SRC_ROOT),
            "HOME": str(tmp_path / "home"),
            "XDG_CONFIG_HOME": str(tmp_path / "config"),
            "LOCALAPPDATA": str(tmp_path / "localappdata"),
        }
    )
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
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["pyside6"] == []
    assert payload["ui"] == []
    assert payload["core_io"] == []
    assert payload["src_rc"] is False


def test_normalise_expression_text_supports_all_logical_operators():
    assert normalise_expression_text("natoms > 2 AND energy < 0") == "natoms > 2  and  energy < 0"
    assert normalise_expression_text("has.Fe OR has.O") == "has.Fe  or  has.O"
    assert normalise_expression_text("NOT has.H") == "not  has.H"
    assert normalise_expression_text("a > 2 && b < 5 || !has.H") == "a > 2  and  b < 5  or   not has.H"
    # '!=' must never be rewritten into ' not ='
    assert "!=" in normalise_expression_text("natoms != 2 && !has.H")


def test_pure_python_structure_level_builtins_and_logic_on_plain_list():
    dataset = _build_pure_python_dataset()
    structures = dataset.structure.all_data

    assert evaluate_dataset_expression(structures, "natoms == 3") == [2]
    assert evaluate_dataset_expression(structures, "n_atoms >= 3") == [2]
    assert evaluate_dataset_expression(structures, "volume > 50") == [1, 2]
    assert evaluate_dataset_expression(structures, "a >= 3 && b == 4 && c > 4.5") == [1]
    assert evaluate_dataset_expression(structures, "alpha == 90 AND beta == 90 AND gamma == 90") == [0, 1, 2, 3]
    assert evaluate_dataset_expression(structures, "energy < -5") == [1, 2]
    assert evaluate_dataset_expression(structures, "energy_per_atom <= -5") == [1, 2]
    assert evaluate_dataset_expression(structures, "has_energy") == [0, 1, 2]
    assert evaluate_dataset_expression(structures, "NOT has_energy") == [3]
    assert evaluate_dataset_expression(structures, "has_virial") == [0]
    assert evaluate_dataset_expression(structures, "has_forces && !has_virial") == [1, 2, 3]
    assert evaluate_dataset_expression(structures, "count.Fe >= 2") == [2, 3]
    assert evaluate_dataset_expression(structures, "count.fe >= 2") == [2, 3]
    assert evaluate_dataset_expression(structures, "frac.Fe > 0.9") == [3]
    assert evaluate_dataset_expression(structures, "has.H OR count.Fe == 2") == [0, 2, 3]
    assert evaluate_dataset_expression(structures, "count.Ti == 0 && !has.Ti") == [0, 1, 2, 3]
    assert evaluate_dataset_expression(structures, "energy / natoms < -5.5") == [2]
    assert evaluate_dataset_expression(structures, "-energy > 12") == [2]
    assert evaluate_dataset_expression(structures, "+natoms == 2") == [0, 1, 3]
    assert evaluate_dataset_expression(structures, "2 < a < 4") == [1, 3]
    assert evaluate_dataset_expression(structures, "2.8 < a < 4") == [1]


def test_pure_python_dataset_fields_views_components_and_norms():
    dataset = _build_pure_python_dataset()
    evaluator = DatasetExpressionEvaluator(dataset)

    # Energy views work standalone (including energy.pred / energy.err)
    assert evaluator.evaluate("energy.ref < -4") == [1, 2]
    assert evaluator.evaluate("energy.pred > -2") == [0, 3]
    assert evaluator.evaluate("energy.err > 0.2") == [1]

    # Force dataset (atom-domain -> reduced via max(abs(...)) when unquantified)
    assert evaluator.evaluate("force.z > 1.0") == [1, 2]
    assert evaluator.evaluate("force.norm < 0.5") == [0, 3]
    assert evaluator.evaluate("force.ref.z > 1.8") == [1]
    assert evaluator.evaluate("force.pred.z > 2.0") == [1]
    assert evaluator.evaluate("force.err.z > 0.04") == [0, 1, 2, 3]

    # Stress dataset (6-component Voigt structure-domain)
    assert evaluator.evaluate("stress.xx >= 2.0") == [1, 3]
    assert evaluator.evaluate("stress.yz > 0.1") == [1]
    assert evaluator.evaluate("stress.norm > 8.0") == [1]
    assert evaluator.evaluate("stress.err.xx > 0.05") == [0, 1, 2, 3]


def test_pure_python_atomic_fields_and_quantifiers():
    dataset = _build_pure_python_dataset()

    # Unquantified atomic reduction uses max(abs(...))
    assert evaluate_dataset_expression(dataset, "atomic.spin.norm < 1") == [3]
    assert evaluate_dataset_expression(dataset, "atomic.charge > 1.0") == [2]
    assert evaluate_dataset_expression(dataset, "atomic.tensor.zx > 1.0") == [0]
    assert evaluate_dataset_expression(dataset, "any(atomic.tensor.zx < -1.0)") == [0]

    # Quantifiers preserve per-atom identity
    assert evaluate_dataset_expression(dataset, "any(atomic.spin.norm < 1)") == [0, 1, 2, 3]
    assert evaluate_dataset_expression(dataset, "all(atomic.spin.norm < 1)") == [3]
    assert evaluate_dataset_expression(dataset, "any(atomic.spin.z < -1)") == [0]
    assert evaluate_dataset_expression(dataset, "any(atomic.spin.norm < 1 && atomic.charge < 0)") == [2]
    assert evaluate_dataset_expression(dataset, "any(atomic.spin.norm < 1) && any(atomic.charge < 0)") == [0, 1, 2]
    assert evaluate_dataset_expression(dataset, "any(force.z > 1.0 && atomic.spin.z > 1.0)") == [1, 2]
    assert evaluate_dataset_expression(dataset, "all(force.err.norm < 0.1)") == [0, 1, 2, 3]
    assert evaluate_dataset_expression(dataset, "!any(atomic.spin.norm > 1.6)") == [2, 3]

    # Element-scoped per-atom predicates
    assert evaluate_dataset_expression(dataset, 'any(atomic.element == "Fe" && atomic.spin.norm < 1)') == [1, 2, 3]
    assert evaluate_dataset_expression(dataset, "any('O' == atomic.element && atomic.spin.norm < 1)") == [2]
    assert evaluate_dataset_expression(
        dataset, 'has.Fe && all(atomic.element != "Fe" || atomic.spin.norm < 1)'
    ) == [1, 3]
    assert evaluate_dataset_expression(dataset, 'all(atomic.element == "Fe")') == [3]
    assert evaluate_dataset_expression(dataset, 'any(atomic.element == "Ti")') == []


def test_quantifier_handles_active_subset_raw_vectors_and_nonfinite_atoms():
    dataset = _build_pure_python_dataset()
    # Restrict active subset to [1, 2]
    dataset.structure.now_indices = np.array([1, 2], dtype=np.int64)
    assert evaluate_dataset_expression(dataset, "any(atomic.spin.norm < 1)") == [1, 2]
    assert evaluate_dataset_expression(dataset, "all(atomic.spin.norm < 1)") == []

    # Raw vector override in structure-norm plot mode
    raw_force = dataset.datasets[1]
    summary_force = _LightweightPairedDataset(
        np.full((4, 1), 10.0), np.full((4, 1), 10.0), [0, 1, 2, 3], title="force"
    )
    dataset._force_vector_dataset = raw_force
    dataset.datasets[1] = summary_force
    assert evaluate_dataset_expression(dataset, "force > 5") == [1, 2]
    assert evaluate_dataset_expression(dataset, "any(force.norm < 0.5)") == [2]

    # Non-finite / missing / empty atom values never satisfy either quantifier
    dataset.structure.now_indices = np.array([0, 1, 2, 3], dtype=np.int64)
    del dataset.structure.all_data[0].atomic_properties["spin"]
    dataset.structure.all_data[1].atomic_properties["spin"] = np.empty((0, 3))
    dataset.structure.all_data[2].atomic_properties["spin"][0] = np.nan
    dataset.structure.all_data[3].atomic_properties["spin"][:] = np.inf
    # s2 still has two finite atoms: 1.5 and 0.1 -> any(<1) is True, all(<1) is False
    assert evaluate_dataset_expression(dataset, "any(atomic.spin.norm < 1)") == [2]
    assert evaluate_dataset_expression(dataset, "all(atomic.spin.norm < 1)") == []


def test_quantifier_rejects_unaligned_sparse_atomic_fields():
    dataset = _build_pure_python_dataset()
    sparse = _LightweightPairedDataset(
        np.array([[0.6], [2.1]]),
        np.array([[0.5], [2.0]]),
        [0, 2],
        title="mforce",
        has_atom_groups=True,
    )
    dataset.datasets.append(sparse)
    assert evaluate_dataset_expression(dataset, "any(mforce < 1)") == [0]
    with pytest.raises(
        ValueError,
        match="Atomic fields in any/all must refer to the same atoms; row counts do not align.",
    ):
        evaluate_dataset_expression(dataset, "any(mforce < 1 && atomic.spin.norm < 1)")


@pytest.mark.parametrize(
    ("expr", "expected_message"),
    [
        ("", "Invalid expression syntax."),
        ("natoms >", "Invalid expression syntax."),
        ("force.1 > 0", "Numeric component suffixes are not supported in expressions."),
        ("atomic.spin.0 > 0", "Numeric component suffixes are not supported in expressions."),
        ("any()", "Expression contains unsupported syntax."),
        ("all()", "Expression contains unsupported syntax."),
        ("count(atomic.charge < 0) > 0", "Expression contains unsupported syntax."),
        ("min(atomic.spin.norm) < 1", "Expression contains unsupported syntax."),
        ("max(atomic.spin.norm) > 1", "Expression contains unsupported syntax."),
        ("all(any(atomic.spin.norm < 1))", "Expression contains unsupported syntax."),
        ("__import__('os')", "Expression contains unsupported syntax."),
        ("natoms ** 2 > 1", "Expression contains unsupported syntax."),
        ("natoms % 2 == 0", "Expression contains unsupported syntax."),
        ("force[0] > 1", "Expression contains unsupported syntax."),
        ("True", "Expression must reference at least one structure field."),
        ("1 < 2", "Expression must reference at least one structure field."),
        (
            "natoms",
            "Expression must be a condition. Add a comparison, for example: natoms > 100.",
        ),
        (
            "natoms + 1",
            "Expression must be a condition. Add a comparison, for example: natoms > 100.",
        ),
        (
            'atomic.element == "Fe"',
            "atomic.element requires == or != with a quoted element symbol inside any/all.",
        ),
        (
            'any(atomic.element < "Fe")',
            "atomic.element requires == or != with a quoted element symbol inside any/all.",
        ),
        (
            "any(atomic.element == 26)",
            "atomic.element must be compared with a quoted element symbol, for example 'Fe'.",
        ),
        (
            "any(atomic.element == Fe)",
            "atomic.element must be compared with a quoted element symbol, for example 'Fe'.",
        ),
        (
            'any(atomic.element == "fe")',
            "Unknown element symbol: fe. Use standard capitalization, for example 'Fe'.",
        ),
        (
            'any(atomic.element.norm == "Fe")',
            "atomic.element requires == or != with a quoted element symbol inside any/all.",
        ),
    ],
)
def test_parse_and_evaluate_reject_invalid_expressions_with_exact_messages(expr: str, expected_message: str):
    with pytest.raises(ValueError) as caught:
        parse_expression(expr)
    assert str(caught.value) == expected_message

    # Validation still fires even when evaluating on an empty dataset.
    with pytest.raises(ValueError) as empty_caught:
        evaluate_dataset_expression([], expr)
    assert str(empty_caught.value) == expected_message


def test_runtime_field_and_component_errors_preserve_exact_messages():
    dataset = _build_pure_python_dataset()

    with pytest.raises(ValueError, match=r"^any/all requires at least one atomic field\.$"):
        evaluate_dataset_expression(dataset, "any(natoms > 1)")
    with pytest.raises(ValueError, match=r"^Unknown field in expression: bogus$"):
        evaluate_dataset_expression(dataset, "bogus > 1")
    with pytest.raises(ValueError, match=r"^Unknown atomic field: nope$"):
        evaluate_dataset_expression(dataset, "atomic.nope > 1")
    with pytest.raises(ValueError, match=r"^Atomic field 'atomic\.spin' does not support value views\.$"):
        evaluate_dataset_expression(dataset, "atomic.spin.pred.x > 1")
    with pytest.raises(ValueError, match=r"^Unsupported suffix for atomic field 'atomic\.spin'\.$"):
        evaluate_dataset_expression(dataset, "atomic.spin.x.extra > 1")
    with pytest.raises(ValueError, match=r"^Field 'atomic\.spin' requires an explicit component or '\.norm'\.$"):
        evaluate_dataset_expression(dataset, "atomic.spin > 1")
    with pytest.raises(ValueError, match=r"^Unknown component 'w' for field 'atomic\.spin'\.$"):
        evaluate_dataset_expression(dataset, "atomic.spin.w > 1")
    with pytest.raises(ValueError, match=r"^Builtin field 'natoms' does not support attribute 'foo'\.$"):
        evaluate_dataset_expression(dataset, "natoms.foo > 1")
    with pytest.raises(ValueError, match=r"^Unsupported suffix for field 'force'\.$"):
        evaluate_dataset_expression(dataset, "force.ref.x.extra > 1")

    # Non-dataclass FieldSpec override fallback works without raising
    plain_spec = SimpleNamespace(
        key="dataset:force",
        source="dataset",
        shape=FieldValueShape.VECTOR3,
        components=("x", "y", "z"),
        has_prediction_pair=True,
        unit_guess="eV/A",
        domain=FieldDomain.ATOM,
        label="force",
    )
    replaced = query_expr._replace_field_spec(plain_spec, domain=FieldDomain.STRUCTURE)
    assert isinstance(replaced, QueryFieldSpec)
    assert replaced.domain == FieldDomain.STRUCTURE


def test_build_expression_completer_cache_pure_python_and_truncation():
    dataset = _build_pure_python_dataset()
    cache = build_expression_completer_cache(dataset, max_items=50000)

    assert cache["natoms"] == 4
    assert cache["energy"] == 4  # dataset table covers all 4 active structure ids
    assert cache["energy_per_atom"] == 3  # s3 has no reference energy
    assert cache["has_energy"] == 3
    assert cache["has_virial"] == 1
    assert build_expression_completer_cache(dataset.structure.all_data)["energy"] == 3
    assert cache["count.Fe"] == 3
    assert cache["frac.O"] == 3
    assert cache["has.H"] == 1
    assert cache["energy.ref"] == 4
    assert cache["energy.pred"] == 4
    assert cache["energy.err"] == 4
    assert cache["force.x"] == 4
    assert cache["force.norm"] == 4
    assert cache["force.err.norm"] == 4
    assert cache["stress.xx"] == 4
    assert cache["stress.pred.norm"] == 4
    assert cache["atomic.spin.norm"] == 4
    assert cache["atomic.charge"] == 4
    assert cache["atomic.element"] == 4

    # Truncation respects max_items deterministically
    truncated = build_expression_completer_cache(dataset, max_items=5)
    assert len(truncated) == 5

    # Active-subset changes update vocabulary counts
    dataset.structure.now_indices = np.array([3], dtype=np.int64)
    subset_cache = build_expression_completer_cache(dataset)
    assert subset_cache["atomic.element"] == 1
    assert "has.H" not in subset_cache
    assert subset_cache["has.Fe"] == 1

    # Empty dataset yields empty completer cache
    assert build_expression_completer_cache([]) == {}


def test_index_builtin_evaluates_frame_indices_and_active_subset():
    dataset = _build_pure_python_dataset()
    assert evaluate_dataset_expression(dataset, "index == 0") == [0]
    assert evaluate_dataset_expression(dataset, "1 <= index <= 2") == [1, 2]
    assert evaluate_dataset_expression(dataset, "index >= 2 && natoms == 3") == [2]

    # Active subset restricts evaluated frame indices while keeping source index values
    dataset.structure.now_indices = np.array([1, 3], dtype=np.int64)
    assert evaluate_dataset_expression(dataset, "index >= 1") == [1, 3]
    assert evaluate_dataset_expression(dataset, "index == 2") == []

    # Plain structure list also supports index
    assert evaluate_dataset_expression(dataset.structure.all_data, "index == 1 || index == 3") == [1, 3]


def test_plot_coordinate_x_y_single_and_multi_point_context():
    from NepTrainKit.core.query_expr import (
        PlotQueryContext,
        active_plot_context,
        expression_uses_plot_coordinates,
    )

    dataset = _build_pure_python_dataset()

    assert expression_uses_plot_coordinates("x > 1 && y < 2") is True
    assert expression_uses_plot_coordinates("natoms > 2") is False

    # Missing plot context raises a clear ValueError
    with pytest.raises(ValueError, match=r"Active plot coordinates \('x', 'y'\) require an active plot context\."):
        evaluate_dataset_expression(dataset, "x > 0")

    # 1. Single-point-per-structure plot (e.g. energy or descriptor scatter)
    single_ctx = PlotQueryContext(
        x=np.array([-1.0, -5.0, -6.0, 2.0], dtype=np.float64),
        y=np.array([-0.9, -4.5, -5.9, 2.5], dtype=np.float64),
        structure_index=np.array([0, 1, 2, 3], dtype=np.int64),
        plot_key=("energy", 4),
    )
    with active_plot_context(single_ctx):
        assert evaluate_dataset_expression(dataset, "x <= -5 && y < -4") == [1, 2]
        assert evaluate_dataset_expression(dataset, "y - x > 0.4") == [1, 3]
        assert evaluate_dataset_expression(dataset, "x > 0 || natoms == 3") == [2, 3]

    # 2. Multi-point-per-structure plot (e.g. force components): a structure matches if ANY point satisfies
    multi_ctx = PlotQueryContext(
        x=np.array([0.1, 0.2, 5.0, 0.1, 0.1, 9.0], dtype=np.float64),
        y=np.array([0.1, 0.2, 5.5, 0.1, 0.2, 1.0], dtype=np.float64),
        structure_index=np.array([0, 0, 1, 1, 2, 3], dtype=np.int64),
        plot_key=("force", 6),
    )
    evaluator = DatasetExpressionEvaluator(dataset, plot_context=multi_ctx)
    assert evaluator.evaluate("x >= 5 && y >= 5") == [1]
    assert evaluator.evaluate("x >= 5 && y < 2") == [3]
    assert evaluator.evaluate("x >= 5") == [1, 3]
    assert evaluator.evaluate("all(y < 1.0)") == [0, 2]
    assert evaluator.evaluate("any(x > 4 && y > 5)") == [1]

    # NaN coordinates must never match `!=`
    nan_ctx = PlotQueryContext(
        x=np.array([np.nan, 1.0], dtype=np.float64),
        y=np.array([0.0, 1.0], dtype=np.float64),
        structure_index=np.array([0, 1], dtype=np.int64),
        plot_key=("nan-test", 2),
    )
    assert evaluate_dataset_expression(dataset, "x != 2", plot_context=nan_ctx) == [1]

    # Completer cache includes index always, and x/y when plot_context is provided
    cache_no_plot = build_expression_completer_cache(dataset)
    assert cache_no_plot["index"] == 4
    assert "x" not in cache_no_plot and "y" not in cache_no_plot

    cache_with_plot = build_expression_completer_cache(dataset, plot_context=single_ctx)
    assert cache_with_plot["x"] == 4
    assert cache_with_plot["y"] == 4
