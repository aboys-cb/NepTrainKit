"""Rebuild frozen card parameters from exported JSON without Qt.

Card configuration JSON stores ``params`` as plain JSON: tuples became lists,
integers may arrive as floats, and nested rule dictionaries keep their shape.
Legacy workflows exported before schema 2 stored card fields flat on the card
object (often wrapped in single-element lists from spin-box frames) or carried
superseded keys inside ``params``.

This module centralises both strict parameter coercion and legacy card
migration so headless callers (``core.workflow``, CLI) and GUI pre-validation
share the exact same parameter contract without importing any Qt widgets.
"""

from __future__ import annotations

import collections.abc
import itertools
import json
import math
import re
import types
import typing
from collections.abc import Callable
from dataclasses import dataclass, fields, is_dataclass
from typing import Any

from .errors import CardOperationError

__all__ = [
    "CARD_ENVELOPE_KEYS",
    "LEGACY_MIGRATION_REGISTRY",
    "LegacyMigrationSpec",
    "UnsupportedCardFormatError",
    "extract_literal_choices",
    "get_params_bounds_metadata",
    "get_params_choices_metadata",
    "has_legacy_migration",
    "migrate_card_params",
    "params_from_dict",
    "validate_params_bounds",
]

_SEQUENCE_ORIGINS = (
    collections.abc.Sequence,
    collections.abc.MutableSequence,
    tuple,
)
_MAPPING_ORIGINS = (dict, collections.abc.Mapping, collections.abc.MutableMapping)

#: Non-parameter envelope keys that may appear at the top level of a card entry.
CARD_ENVELOPE_KEYS = frozenset({"class", "check_state", "enabled", "metadata", "card_name"})

_LEGACY_SWEEP_ORDERS = {
    "Binary": "2",
    "Ternary": "3",
    "Quaternary": "4",
    "Quinary": "5",
    "Quaternary+Quinary": "4,5",
    "Binary+Ternary+Quaternary+Quinary": "2,3,4,5",
}
_SWEEP_METHODS = {
    "grid": "Grid",
    "sobol": "Sobol",
}
_SWEEP_BUDGET_MODES = {
    "equal+reflow": "Equal+Reflow",
    "balance component counts": "Equal+Reflow",
    "capacity-weighted": "Capacity-weighted",
    "favor larger composition spaces": "Capacity-weighted",
    "equal (legacy)": "Equal (legacy)",
    "legacy equal split": "Equal (legacy)",
}
_ORDERED_PROTOTYPE_CANONICAL = {
    "A1": "A1/fcc",
    "FCC": "A1/fcc",
    "A1FCC": "A1/fcc",
    "A2": "A2/bcc",
    "BCC": "A2/bcc",
    "A2BCC": "A2/bcc",
    "A3": "A3/hcp",
    "HCP": "A3/hcp",
    "A3HCP": "A3/hcp",
    "L12": "L12/A3B",
    "L12A3B": "L12/A3B",
    "A3B": "L12/A3B",
    "B2": "B2/AB",
    "B2AB": "B2/AB",
    "L10": "L10/AB",
    "L10AB": "L10/AB",
}
_MAGNETIC_ORDER_FORMATS = {
    "collinear": "collinear",
    "collinear (scalar)": "collinear",
    "noncollinear": "noncollinear",
    "non-collinear (vector)": "noncollinear",
}
_MAGNETIC_ORDER_AFM_MODES = {
    "k_vector": "k_vector",
    "k-vector": "k_vector",
    "group_ab": "group_ab",
    "group a/b": "group_ab",
}
_SET_MAGMOM_FORMATS = {
    "collinear": "Collinear (scalar)",
    "collinear (scalar)": "Collinear (scalar)",
    "noncollinear": "Non-collinear (vector)",
    "non-collinear (vector)": "Non-collinear (vector)",
}
_SET_MAGMOM_SOURCES = {
    "existing initial magmoms": "Existing initial magmoms",
    "map/default magnitude": "Map/default magnitude",
    "constant magnitude": "Constant magnitude",
}
_SMALL_ANGLE_BOND_FILTER_MODES = {
    "any": "Any",
    "near axis": "Near axis",
    "near plane": "Near plane",
    "in plane (normal)": "Near plane",
}
_CORRELATED_SPIN_KERNELS = {
    "exponential": "exponential",
    "exp": "exponential",
    "squared_exponential": "squared_exponential",
    "squared exponential": "squared_exponential",
    "squared-exponential": "squared_exponential",
    "squared": "squared_exponential",
    "gaussian": "squared_exponential",
}
_CELL_STRAIN_NAMED_MODES = frozenset({"isotropic", "uniaxial", "biaxial", "triaxial"})
_FPS_BACKENDS = {"auto": "auto", "cpu": "cpu", "cuda": "cuda"}
_FPS_STRATEGIES = {
    "global": "global",
    "element_set": "element_set",
    "physics": "physics",
}
_GRADIENT_AXES = {"x": "a", "y": "b", "z": "c", "a": "a", "b": "b", "c": "c"}
_GRADIENT_TARGET_MODES = {"all": "all", "listed": "listed"}
_INTERFACE_AXES = {"auto": "auto", "a": "a", "b": "b", "c": "c"}
_INTERFACE_MODES = {"fixed": "fixed", "gradient": "gradient"}
_INTERFACE_PAIR_SELECTIONS = {"all": "all", "selected": "selected"}
_INTERFACE_PAIR_DISTRIBUTIONS = {"random": "random", "equal": "equal"}
_VACANCY_COUNT_MODES = {"fixed": "fixed", "random": "random"}
_GSFE_UNITS = {
    "fraction_of_vector": "fraction_of_vector",
    "angstrom": "angstrom",
}
_GSFE_CUT_MODES = {
    "middle": "middle",
    "fractional": "fractional",
    "layer_index": "layer_index",
}
_LOCAL_SOLVATION_SAMPLING_MODES = {
    "auto": "auto",
    "general": "general",
    "water": "water",
    "ion-water": "ion-water",
    "loose": "loose",
    "dense": "dense",
}
_LOCAL_SOLVATION_CENTER_MODES = {
    "all": "all",
    "elements": "elements",
    "indices": "indices",
    "z_range": "z_range",
}
_SOLVENT_BOX_COUNT_MODES = {"fixed": "fixed", "density": "density"}
_SOLVENT_BOX_SAMPLING_MODES = {
    "auto": "auto",
    "general": "general",
    "water": "water",
    "loose": "loose",
    "dense": "dense",
}
_ORGANIC_PBC_MODES = {"auto": "auto", "yes": "yes", "no": "no"}
_PACKING_COMPOSITION_MODES = {"input": "input", "manual": "manual"}
_CRYSTAL_LATTICES = {"fcc": "fcc", "bcc": "bcc", "hcp": "hcp", "fcc111": "fcc111"}
_BAIN_AXES = {"a": "a", "b": "b", "c": "c"}


def _normalize_str_alias(
    data: dict[str, Any],
    key: str,
    mapping: dict[str, str],
) -> None:
    raw = data.get(key)
    if not isinstance(raw, str):
        return
    mapped = mapping.get(raw.strip().lower())
    if mapped is not None:
        data[key] = mapped


class UnsupportedCardFormatError(CardOperationError):
    """Raised when a card payload uses a format only the UI can migrate."""

    def __init__(self, card: str, detail: str) -> None:
        super().__init__(
            "card-json-unsupported-format",
            "Card {card} cannot be read from this JSON: {detail}. "
            "Open it once in the Make Dataset workbench and save it again.",
            card=card,
            detail=detail,
        )


@dataclass(frozen=True)
class LegacyMigrationSpec:
    """Declarative legacy migration rules for one parameter dataclass."""

    accepted_flat_keys: frozenset[str] = frozenset()
    migrate_flat: Callable[[dict[str, Any]], tuple[dict[str, Any], tuple[str, ...]]] | None = None
    accepted_legacy_param_keys: frozenset[str] = frozenset()
    migrate_params: Callable[[dict[str, Any]], tuple[dict[str, Any], tuple[str, ...]]] | None = None


def _legacy_scalar(value: Any, default: Any, *, field_name: str) -> Any:
    """Unwrap legacy single-element spin-box lists while rejecting multi-item lists."""
    if isinstance(value, (list, tuple)):
        if len(value) == 0:
            return default
        if len(value) == 1:
            return value[0]
        raise ValueError(
            f"'{field_name}' expects a single value, got {len(value)} items"
        )
    return default if value is None else value


def _strict_bool(value: Any, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(
            f"'{field_name}' must be a boolean, got {type(value).__name__} ({value!r})"
        )
    return value


def _strict_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"'{field_name}' must be an integer, got bool ({value!r})")
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return int(value)
    raise ValueError(
        f"'{field_name}' must be an integer, got {type(value).__name__} ({value!r})"
    )


def _decode_legacy_rules(value: Any) -> list[dict[str, Any]]:
    if value is None:
        return []
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        try:
            decoded = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"legacy 'rules' string is not valid JSON: {exc.msg}") from exc
        if not isinstance(decoded, list):
            raise ValueError(
                f"legacy 'rules' JSON must decode to a list, got {type(decoded).__name__}"
            )
        return decoded
    if isinstance(value, list):
        return value
    raise ValueError(f"'rules' must be a list or JSON string, got {type(value).__name__}")


def _migrate_supercell_behavior(behavior_type: Any, field_name: str) -> tuple[str, str]:
    behavior = _strict_int(behavior_type, field_name)
    return (
        "enumerate" if behavior == 1 else "single",
        "at_least" if behavior == 2 else "at_most",
    )


def _legacy_shear_direction(axis: Any) -> tuple[float, float, float]:
    """Reproduce the hidden shear-direction choice used by legacy workflows."""
    if not isinstance(axis, (list, tuple)) or len(axis) != 3:
        raise ValueError(f"'strain_axis' must contain 3 numeric components, got {axis!r}")
    values = [_coerce(component, float, field_name="strain_axis") for component in axis]
    norm = math.sqrt(sum(component * component for component in values))
    if norm <= 1.0e-12:
        return (0.0, 1.0, 0.0)
    x, y, z = (component / norm for component in values)
    reference = (1.0, 0.0, 0.0) if abs(x) < 0.9 else (0.0, 1.0, 0.0)
    cross = (
        y * reference[2] - z * reference[1],
        z * reference[0] - x * reference[2],
        x * reference[1] - y * reference[0],
    )
    cross_norm = math.sqrt(sum(component * component for component in cross))
    return tuple(component / cross_norm for component in cross)


def _legacy_slab_planes(source: dict[str, Any]) -> tuple[tuple[int, int, int], ...]:
    """Mirror ``RandomSlabCard._legacy_planes`` using core slab range rules."""
    from .defect import RandomSlabOperation

    ranges = []
    for key, default in (("h_range", (0, 1, 1)), ("k_range", (0, 1, 1)), ("l_range", (1, 3, 1))):
        raw_range = source.get(key, default)
        if not isinstance(raw_range, (list, tuple)) or len(raw_range) != 3:
            raise ValueError(f"'{key}' must contain start, stop, and step")
        start, stop, step = (_strict_int(item, key) for item in raw_range)
        if start > stop:
            start, stop = stop, start
        ranges.append(
            RandomSlabOperation._inclusive_integer_range(
                (start, stop, step),
                code="surface-slab-legacy-range",
                label=key,
                minimum=-20,
            )
        )
    planes = [hkl for hkl in itertools.product(*ranges) if hkl != (0, 0, 0)]
    return RandomSlabOperation.canonical_hkl_list(planes)


def _migrate_perturb_flat(raw: dict[str, Any]) -> tuple[dict[str, Any], tuple[str, ...]]:
    return (
        {
            "engine_type": _legacy_scalar(raw.get("engine_type", 1), 1, field_name="engine_type"),
            "max_distance": _legacy_scalar(
                raw["max_distance"] if "max_distance" in raw else raw.get("scaling_condition", [0.25]),
                0.25,
                field_name="scaling_condition",
            ),
            "max_num": _legacy_scalar(
                raw["max_num"] if "max_num" in raw else raw.get("num_condition", [50]),
                50,
                field_name="num_condition",
            ),
            "identify_organic": _strict_bool(
                raw["identify_organic"] if "identify_organic" in raw else raw.get("organic", False),
                "organic",
            ),
            "use_element_scaling": _strict_bool(
                raw.get("use_element_scaling", False),
                "use_element_scaling",
            ),
            "element_scalings": raw.get("element_scalings", {}),
            "use_seed": _strict_bool(raw.get("use_seed", False), "use_seed"),
            "seed": _legacy_scalar(raw.get("seed", [0]), 0, field_name="seed"),
        },
        (),
    )


def _migrate_supercell_params(raw: dict[str, Any]) -> tuple[dict[str, Any], tuple[str, ...]]:
    data = dict(raw)
    warnings: list[str] = []
    if "behavior_type" in data:
        legacy_output, legacy_policy = _migrate_supercell_behavior(
            data.pop("behavior_type"),
            "behavior_type",
        )
        data.setdefault("output_mode", legacy_output)
        data.setdefault("target_policy", legacy_policy)
        warnings.append("SuperCellCard migrated legacy 'behavior_type' to output_mode/target_policy.")
    return data, tuple(warnings)


def _migrate_supercell_flat(raw: dict[str, Any]) -> tuple[dict[str, Any], tuple[str, ...]]:
    if "super_cell_type" in raw:
        behavior_field = "super_cell_type"
        behavior_value = raw["super_cell_type"]
    else:
        behavior_field = "behavior_type"
        behavior_value = raw.get("behavior_type", 0)
    legacy_output, legacy_policy = _migrate_supercell_behavior(behavior_value, behavior_field)

    if "super_scale_radio_button" in raw:
        _strict_bool(raw["super_scale_radio_button"], "super_scale_radio_button")
    cell_radio = _strict_bool(raw.get("super_cell_radio_button", False), "super_cell_radio_button")
    max_atoms_radio = _strict_bool(raw.get("max_atoms_radio_button", False), "max_atoms_radio_button")

    if "mode" in raw:
        mode = raw["mode"]
    elif cell_radio:
        mode = "cell"
    elif max_atoms_radio:
        mode = "max_atoms"
    else:
        mode = "scale"

    max_atoms_raw = (
        raw["max_atoms"]
        if "max_atoms" in raw
        else raw.get("max_atoms_condition", [100])
    )
    return (
        {
            "mode": mode,
            "output_mode": raw.get("output_mode", legacy_output),
            "target_policy": raw.get("target_policy", legacy_policy),
            "super_scale": raw.get("super_scale_condition", raw.get("super_scale", [3, 3, 3])),
            "target_cell": raw.get("super_cell_condition", raw.get("target_cell", [20.0, 20.0, 20.0])),
            "max_atoms": _legacy_scalar(max_atoms_raw, 100, field_name="max_atoms_condition"),
            "fixed_axis_flags": raw.get("fixed_axis_flags", [False, False, False]),
            "fixed_axis_scale": raw.get("fixed_axis_scale", [1, 1, 1]),
        },
        (),
    )


def _migrate_cell_scaling_flat(raw: dict[str, Any]) -> tuple[dict[str, Any], tuple[str, ...]]:
    return (
        {
            "engine_type": _legacy_scalar(raw.get("engine_type", 1), 1, field_name="engine_type"),
            "max_scaling": _legacy_scalar(
                raw["max_scaling"] if "max_scaling" in raw else raw.get("scaling_condition", [0.04]),
                0.04,
                field_name="scaling_condition",
            ),
            "max_num": _legacy_scalar(
                raw["max_num"] if "max_num" in raw else raw.get("num_condition", [50]),
                50,
                field_name="num_condition",
            ),
            "perturb_angle": _strict_bool(raw.get("perturb_angle", True), "perturb_angle"),
            "identify_organic": _strict_bool(
                raw["identify_organic"] if "identify_organic" in raw else raw.get("organic", False),
                "organic",
            ),
            "use_seed": _strict_bool(raw.get("use_seed", False), "use_seed"),
            "seed": _legacy_scalar(raw.get("seed", [0]), 0, field_name="seed"),
        },
        (),
    )


def _migrate_cell_strain_flat(raw: dict[str, Any]) -> tuple[dict[str, Any], tuple[str, ...]]:
    return (
        {
            "axes": raw["axes"] if "axes" in raw else raw.get("engine_type", "uniaxial"),
            "x_range": raw.get("x_range", [-5.0, 5.0, 1.0]),
            "y_range": raw.get("y_range", [-5.0, 5.0, 1.0]),
            "z_range": raw.get("z_range", [-5.0, 5.0, 1.0]),
            "identify_organic": _strict_bool(
                raw["identify_organic"] if "identify_organic" in raw else raw.get("organic", False),
                "organic",
            ),
        },
        (),
    )


def _migrate_fps_filter_params(raw: dict[str, Any]) -> tuple[dict[str, Any], tuple[str, ...]]:
    data = dict(raw)
    _normalize_str_alias(data, "backend", _FPS_BACKENDS)
    _normalize_str_alias(data, "strategy", _FPS_STRATEGIES)
    return data, ()


def _migrate_fps_filter_flat(raw: dict[str, Any]) -> tuple[dict[str, Any], tuple[str, ...]]:
    from NepTrainKit.paths import BUNDLED_NEP89_TOKEN

    migrated = {
        "nep_path": raw.get("nep_path", BUNDLED_NEP89_TOKEN),
        "n_samples": _legacy_scalar(
            raw["n_samples"] if "n_samples" in raw else raw.get("num_condition", [100]),
            100,
            field_name="num_condition",
        ),
        "min_distance": _legacy_scalar(
            raw["min_distance"]
            if "min_distance" in raw
            else raw.get("min_distance_condition", [0.01]),
            0.01,
            field_name="min_distance_condition",
        ),
        "backend": raw.get("backend", "auto"),
        "chunk_max_atoms": _legacy_scalar(
            raw.get("chunk_max_atoms", 100000),
            100000,
            field_name="chunk_max_atoms",
        ),
        "strategy": raw.get("strategy", "global"),
        "existing_dataset_path": raw.get("existing_dataset_path", ""),
    }
    return _migrate_fps_filter_params(migrated)


def _migrate_vacancy_defect_params(raw: dict[str, Any]) -> tuple[dict[str, Any], tuple[str, ...]]:
    data = dict(raw)
    _normalize_str_alias(data, "count_mode", _VACANCY_COUNT_MODES)
    return data, ()


def _migrate_vacancy_defect_flat(raw: dict[str, Any]) -> tuple[dict[str, Any], tuple[str, ...]]:
    if "concentration_radio_button" in raw:
        _strict_bool(raw["concentration_radio_button"], "concentration_radio_button")
    migrated = {
        "engine_type": _legacy_scalar(raw.get("engine_type", 1), 1, field_name="engine_type"),
        "num_condition": _legacy_scalar(
            raw.get("num_condition", 1),
            1,
            field_name="num_condition",
        ),
        "use_num": _strict_bool(
            raw["use_num"] if "use_num" in raw else raw.get("num_radio_button", True),
            "num_radio_button",
        ),
        "concentration_condition": _legacy_scalar(
            raw.get("concentration_condition", 0.01),
            0.01,
            field_name="concentration_condition",
        ),
        "count_mode": raw.get("count_mode", "random"),
        "max_structures": _legacy_scalar(
            raw["max_structures"]
            if "max_structures" in raw
            else raw.get("max_atoms_condition", 1),
            1,
            field_name="max_atoms_condition",
        ),
        "use_seed": _strict_bool(raw.get("use_seed", False), "use_seed"),
        "seed": _legacy_scalar(raw.get("seed", 0), 0, field_name="seed"),
    }
    return _migrate_vacancy_defect_params(migrated)


def _migrate_random_vacancy_flat(raw: dict[str, Any]) -> tuple[dict[str, Any], tuple[str, ...]]:
    return (
        {
            "rules": _decode_legacy_rules(raw.get("rules", [])),
            "max_structures": _legacy_scalar(
                raw["max_structures"]
                if "max_structures" in raw
                else raw.get("max_atoms_condition", 1),
                1,
                field_name="max_atoms_condition",
            ),
            "use_seed": _strict_bool(raw.get("use_seed", False), "use_seed"),
            "seed": _legacy_scalar(raw.get("seed", 0), 0, field_name="seed"),
        },
        (),
    )


def _migrate_random_doping_flat(raw: dict[str, Any]) -> tuple[dict[str, Any], tuple[str, ...]]:
    return (
        {
            "rules": _decode_legacy_rules(raw.get("rules", [])),
            "doping_type": raw.get("doping_type", "Exact"),
            "max_structures": _legacy_scalar(
                raw["max_structures"]
                if "max_structures" in raw
                else raw.get("max_atoms_condition", 1),
                1,
                field_name="max_atoms_condition",
            ),
            "use_seed": _strict_bool(raw.get("use_seed", False), "use_seed"),
            "seed": _legacy_scalar(raw.get("seed", 0), 0, field_name="seed"),
        },
        (),
    )


def _migrate_random_slab(raw: dict[str, Any], *, flat: bool) -> tuple[dict[str, Any], tuple[str, ...]]:
    data = dict(raw)
    warnings: list[str] = []
    has_ranges = any(key in data for key in ("h_range", "k_range", "l_range"))
    if "hkl_list" not in data and has_ranges:
        planes = _legacy_slab_planes(data)
        for key in ("h_range", "k_range", "l_range"):
            data.pop(key, None)
        data["hkl_list"] = planes
        warnings.append("RandomSlabCard migrated legacy h/k/l ranges to an explicit hkl_list.")
    elif has_ranges:
        for key in ("h_range", "k_range", "l_range"):
            data.pop(key, None)
        warnings.append("RandomSlabCard ignored legacy h/k/l ranges because hkl_list is present.")
    if flat:
        if "max_outputs" in data:
            data["max_outputs"] = _legacy_scalar(data["max_outputs"], 200, field_name="max_outputs")
        if "max_generated_atoms" in data:
            data["max_generated_atoms"] = _legacy_scalar(
                data["max_generated_atoms"],
                200_000,
                field_name="max_generated_atoms",
            )
    return data, tuple(warnings)


def _migrate_magnetic_order_params(raw: dict[str, Any]) -> tuple[dict[str, Any], tuple[str, ...]]:
    data = dict(raw)
    _normalize_str_alias(data, "format", _MAGNETIC_ORDER_FORMATS)
    _normalize_str_alias(data, "afm_mode", _MAGNETIC_ORDER_AFM_MODES)
    if "afm_kvec" in data and isinstance(data["afm_kvec"], str):
        data["afm_kvec"] = data["afm_kvec"].strip()
    if "pm_direction" in data and isinstance(data["pm_direction"], str):
        data["pm_direction"] = data["pm_direction"].strip().lower()
    return data, ()


def _migrate_magnetic_order_flat(raw: dict[str, Any]) -> tuple[dict[str, Any], tuple[str, ...]]:
    migrated = {
        "format": raw.get("format", "Collinear (scalar)"),
        "axis": raw.get("axis", [0.0, 0.0, 1.0]),
        "magmom_map": raw.get("magmom_map", ""),
        "use_element_dirs": _strict_bool(raw.get("use_element_dirs", False), "use_element_dirs"),
        "default_moment": _legacy_scalar(
            raw.get("default_moment", 0.0),
            0.0,
            field_name="default_moment",
        ),
        "apply_elements": raw.get("apply_elements", ""),
        "gen_fm": _strict_bool(raw.get("gen_fm", True), "gen_fm"),
        "gen_afm": _strict_bool(raw.get("gen_afm", True), "gen_afm"),
        "afm_mode": raw.get("afm_mode", "k-vector"),
        "afm_kvec": raw.get("afm_kvec", "111"),
        "afm_group_a": raw.get("afm_group_a", "A"),
        "afm_group_b": raw.get("afm_group_b", "B"),
        "afm_zero_unknown": _strict_bool(raw.get("afm_zero_unknown", True), "afm_zero_unknown"),
        "gen_pm": _strict_bool(raw.get("gen_pm", False), "gen_pm"),
        "pm_count": _legacy_scalar(raw.get("pm_count", 10), 10, field_name="pm_count"),
        "pm_direction": raw.get("pm_direction", "sphere"),
        "pm_cone_angle": _legacy_scalar(
            raw.get("pm_cone_angle", 30.0),
            30.0,
            field_name="pm_cone_angle",
        ),
        "pm_balanced": _strict_bool(raw.get("pm_balanced", True), "pm_balanced"),
        "use_seed": _strict_bool(raw.get("use_seed", False), "use_seed"),
        "seed": _legacy_scalar(raw.get("seed", 0), 0, field_name="seed"),
        "max_outputs": _legacy_scalar(raw.get("max_outputs", 100), 100, field_name="max_outputs"),
    }
    return _migrate_magnetic_order_params(migrated)


def _migrate_shear_angle_flat(raw: dict[str, Any]) -> tuple[dict[str, Any], tuple[str, ...]]:
    return (
        {
            "alpha_range": raw.get("alpha_range", [-2.0, 2.0, 2.0]),
            "beta_range": raw.get("beta_range", [-2.0, 2.0, 2.0]),
            "gamma_range": raw.get("gamma_range", [-2.0, 2.0, 2.0]),
            "identify_organic": _strict_bool(
                raw["identify_organic"] if "identify_organic" in raw else raw.get("organic", False),
                "organic",
            ),
        },
        (),
    )


def _migrate_shear_matrix_flat(raw: dict[str, Any]) -> tuple[dict[str, Any], tuple[str, ...]]:
    return (
        {
            "xy_range": raw.get("xy_range", [-2.0, 2.0, 2.0]),
            "yz_range": raw.get("yz_range", [-2.0, 2.0, 2.0]),
            "xz_range": raw.get("xz_range", [-2.0, 2.0, 2.0]),
            "symmetric": _strict_bool(raw.get("symmetric", True), "symmetric"),
            "identify_organic": _strict_bool(
                raw["identify_organic"] if "identify_organic" in raw else raw.get("organic", False),
                "organic",
            ),
        },
        (),
    )


def _migrate_stacking_fault_flat(raw: dict[str, Any]) -> tuple[dict[str, Any], tuple[str, ...]]:
    return (
        {
            "hkl": raw.get("hkl", [1, 1, 1]),
            "step": raw.get("step", [0.0, 1.0, 0.5]),
            "layers": _legacy_scalar(raw.get("layers", [1]), 1, field_name="layers"),
        },
        (),
    )


def _migrate_insert_defect_flat(raw: dict[str, Any]) -> tuple[dict[str, Any], tuple[str, ...]]:
    return (
        {
            "mode": _legacy_scalar(raw.get("mode", 0), 0, field_name="mode"),
            "species": raw.get("species", ""),
            "insert_count": _legacy_scalar(
                raw.get("insert_count", 1),
                1,
                field_name="insert_count",
            ),
            "structure_count": _legacy_scalar(
                raw.get("structure_count", 10),
                10,
                field_name="structure_count",
            ),
            "min_distance": _legacy_scalar(
                raw.get("min_distance", 1.4),
                1.4,
                field_name="min_distance",
            ),
            "max_attempts": _legacy_scalar(
                raw.get("max_attempts", 200),
                200,
                field_name="max_attempts",
            ),
            "use_seed": _strict_bool(raw.get("use_seed", False), "use_seed"),
            "seed": _legacy_scalar(raw.get("seed", 0), 0, field_name="seed"),
            "axis": _legacy_scalar(raw.get("axis", 2), 2, field_name="axis"),
            "offset": _legacy_scalar(raw.get("offset", 1.5), 1.5, field_name="offset"),
        },
        (),
    )


def _migrate_composition_sweep_params(raw: dict[str, Any]) -> tuple[dict[str, Any], tuple[str, ...]]:
    data = dict(raw)
    if "order" in data and isinstance(data["order"], str):
        mapped = _LEGACY_SWEEP_ORDERS.get(data["order"].strip())
        if mapped is not None:
            data["order"] = mapped
    _normalize_str_alias(data, "method", _SWEEP_METHODS)
    _normalize_str_alias(data, "budget_mode", _SWEEP_BUDGET_MODES)
    return data, ()


def _migrate_composition_sweep_flat(raw: dict[str, Any]) -> tuple[dict[str, Any], tuple[str, ...]]:
    migrated = {
        "elements": raw.get("elements", "Co,Cr,Ni"),
        "order": raw.get("order", "2,3"),
        "method": raw.get("method", "Grid"),
        "step": _legacy_scalar(raw.get("step", [0.1]), 0.1, field_name="step"),
        "n_points": _legacy_scalar(raw.get("n_points", [50]), 50, field_name="n_points"),
        "min_fraction": _legacy_scalar(
            raw.get("min_fraction", [0.0]),
            0.0,
            field_name="min_fraction",
        ),
        "include_endpoints": _strict_bool(raw.get("include_endpoints", True), "include_endpoints"),
        "use_seed": _strict_bool(raw.get("use_seed", False), "use_seed"),
        "seed": _legacy_scalar(raw.get("seed", [0]), 0, field_name="seed"),
        "max_outputs": _legacy_scalar(raw.get("max_outputs", [500]), 500, field_name="max_outputs"),
        "budget_mode": raw.get("budget_mode", "Equal+Reflow"),
    }
    return _migrate_composition_sweep_params(migrated)


def _migrate_conditional_replace_params(raw: dict[str, Any]) -> tuple[dict[str, Any], tuple[str, ...]]:
    data = dict(raw)
    if "condition" in data and isinstance(data["condition"], str) and not data["condition"].strip():
        data["condition"] = "all"
    return data, ()


def _migrate_conditional_replace_flat(raw: dict[str, Any]) -> tuple[dict[str, Any], tuple[str, ...]]:
    replacements = raw.get("replacements", "")
    if not replacements:
        new_atoms = raw.get("new_atoms", "")
        ratios = raw.get("ratios", "")
        if new_atoms and ratios:
            atom_list = [item.strip() for item in str(new_atoms).split(",") if item.strip()]
            ratio_list = [item.strip() for item in str(ratios).split(",") if item.strip()]
            replacements = ",".join(
                f"{atom}:{ratio}" for atom, ratio in zip(atom_list, ratio_list)
            )
    condition = raw.get("condition", "all")
    if isinstance(condition, str) and not condition.strip():
        condition = "all"
    return (
        {
            "target": raw.get("target", ""),
            "replacements": replacements,
            "condition": condition,
            "seed": _legacy_scalar(raw.get("seed", [0]), 0, field_name="seed"),
            "mode": _legacy_scalar(raw.get("mode", 0), 0, field_name="mode"),
        },
        (),
    )


def _migrate_random_occupancy_flat(raw: dict[str, Any]) -> tuple[dict[str, Any], tuple[str, ...]]:
    return (
        {
            "source": raw.get("source", "Auto (Comp tag)"),
            "manual": raw.get("manual", ""),
            "mode": raw.get("mode", "Exact"),
            "samples": _legacy_scalar(raw.get("samples", [1]), 1, field_name="samples"),
            "group_filter": raw.get("group_filter", ""),
            "use_seed": _strict_bool(raw.get("use_seed", False), "use_seed"),
            "seed": _legacy_scalar(raw.get("seed", [0]), 0, field_name="seed"),
        },
        (),
    )


def _migrate_magmom_rotation_flat(raw: dict[str, Any]) -> tuple[dict[str, Any], tuple[str, ...]]:
    return (
        {
            "elements": raw.get("elements", ""),
            "max_angle": _legacy_scalar(raw.get("max_angle", [10.0]), 10.0, field_name="max_angle"),
            "num_structures": _legacy_scalar(
                raw.get("num_structures", [5]),
                5,
                field_name="num_structures",
            ),
            "lift_scalar": _strict_bool(raw.get("lift_scalar", True), "lift_scalar"),
            "axis": raw.get("axis", [0.0, 0.0, 1.0]),
            "disturb_magnitude": _strict_bool(
                raw.get("disturb_magnitude", True),
                "disturb_magnitude",
            ),
            "magnitude_factor": raw.get("magnitude_factor", [0.95, 1.05]),
            "use_seed": _strict_bool(raw.get("use_seed", False), "use_seed"),
            "seed": _legacy_scalar(raw.get("seed", [0]), 0, field_name="seed"),
        },
        (),
    )


def _migrate_set_magnetic_moments_params(
    raw: dict[str, Any],
) -> tuple[dict[str, Any], tuple[str, ...]]:
    data = dict(raw)
    _normalize_str_alias(data, "source", _SET_MAGMOM_SOURCES)
    _normalize_str_alias(data, "format", _SET_MAGMOM_FORMATS)
    return data, ()


def _migrate_set_magnetic_moments_flat(raw: dict[str, Any]) -> tuple[dict[str, Any], tuple[str, ...]]:
    migrated = {
        "source": raw.get("source", "Map/default magnitude"),
        "format": raw.get("format", "Non-collinear (vector)"),
        "axis": raw.get("axis", [0.0, 0.0, 1.0]),
        "magmom_map": raw.get("magmom_map", ""),
        "use_element_dirs": _strict_bool(raw.get("use_element_dirs", False), "use_element_dirs"),
        "default_moment": _legacy_scalar(
            raw.get("default_moment", [0.0]),
            0.0,
            field_name="default_moment",
        ),
        "constant_moment": _legacy_scalar(
            raw.get("constant_moment", [2.0]),
            2.0,
            field_name="constant_moment",
        ),
        "lift_scalar": _strict_bool(raw.get("lift_scalar", True), "lift_scalar"),
        "apply_elements": raw.get("apply_elements", ""),
    }
    return _migrate_set_magnetic_moments_params(migrated)


def _migrate_small_angle_spin_tilt_params(
    raw: dict[str, Any],
) -> tuple[dict[str, Any], tuple[str, ...]]:
    data = dict(raw)
    _normalize_str_alias(data, "bond_filter_mode", _SMALL_ANGLE_BOND_FILTER_MODES)
    return data, ()


def _migrate_small_angle_spin_tilt_flat(raw: dict[str, Any]) -> tuple[dict[str, Any], tuple[str, ...]]:
    migrated = {
        "canting_mode": raw.get("canting_mode", "Single-spin tilt"),
        "target_mode": raw.get("target_mode", "First eligible atom"),
        "target_indices": raw.get("target_indices", ""),
        "pair_left_indices": raw.get("pair_left_indices", ""),
        "pair_right_indices": raw.get("pair_right_indices", ""),
        "pair_source": raw.get("pair_source", "Manual indices"),
        "pair_shell": _legacy_scalar(raw.get("pair_shell", [1]), 1, field_name="pair_shell"),
        "pair_shell_tolerance": _legacy_scalar(
            raw.get("pair_shell_tolerance", [0.05]),
            0.05,
            field_name="pair_shell_tolerance",
        ),
        "pair_element_filter": raw.get("pair_element_filter", ""),
        "pair_group_filter": raw.get("pair_group_filter", ""),
        "bond_filter_mode": raw.get("bond_filter_mode", "Any"),
        "bond_filter_axis": raw.get("bond_filter_axis", [0.0, 0.0, 1.0]),
        "bond_filter_tolerance": _legacy_scalar(
            raw.get("bond_filter_tolerance", [20.0]),
            20.0,
            field_name="bond_filter_tolerance",
        ),
        "group_a": raw.get("group_a", "A"),
        "group_b": raw.get("group_b", "B"),
        "angle_list": raw.get("angle_list", "1,2,5,10"),
        "tilt_signs": raw.get("tilt_signs", "Positive only"),
        "include_reference": _strict_bool(raw.get("include_reference", True), "include_reference"),
        "magnitude_source": raw.get("magnitude_source", "Existing initial magmoms"),
        "magmom_map": raw.get("magmom_map", ""),
        "default_moment": _legacy_scalar(
            raw.get("default_moment", [0.0]),
            0.0,
            field_name="default_moment",
        ),
        "lift_scalar": _strict_bool(raw.get("lift_scalar", True), "lift_scalar"),
        "axis": raw.get("axis", [0.0, 0.0, 1.0]),
        "reference_direction": raw.get("reference_direction", [1.0, 0.0, 0.0]),
        "apply_elements": raw.get("apply_elements", ""),
        "max_outputs": _legacy_scalar(raw.get("max_outputs", [100]), 100, field_name="max_outputs"),
    }
    return _migrate_small_angle_spin_tilt_params(migrated)


def _migrate_spin_spiral_flat(raw: dict[str, Any]) -> tuple[dict[str, Any], tuple[str, ...]]:
    from .magnetism import coerce_scan_triplet

    return (
        {
            "axis": raw.get("axis", [0.0, 0.0, 1.0]),
            "spiral_parameter_mode": raw.get("spiral_parameter_mode", "Period (L_D)"),
            "period_range": raw.get("period_range", [20.0, 40.0, 10.0]),
            "angle_gradient_range": raw.get("angle_gradient_range", [18.0, 18.0, 1.0]),
            "phase_range": raw.get("phase_range", [0.0, 0.0, 15.0]),
            "mz": list(coerce_scan_triplet(raw.get("mz", [0.0, 0.0, 0.1]), default_step=0.1)),
            "chirality": raw.get("chirality", "Both"),
            "phase_mode": raw.get("phase_mode", "Continuous by position"),
            "layer_tolerance": _legacy_scalar(
                raw.get("layer_tolerance", [0.05]),
                0.05,
                field_name="layer_tolerance",
            ),
            "only_commensurate_periods": _strict_bool(
                raw.get("only_commensurate_periods", False),
                "only_commensurate_periods",
            ),
            "magnitude_source": raw.get("magnitude_source", "Existing initial magmoms"),
            "magmom_map": raw.get("magmom_map", ""),
            "default_moment": _legacy_scalar(
                raw.get("default_moment", [0.0]),
                0.0,
                field_name="default_moment",
            ),
            "apply_elements": raw.get("apply_elements", ""),
            "max_outputs": _legacy_scalar(raw.get("max_outputs", [100]), 100, field_name="max_outputs"),
        },
        (),
    )


def _migrate_folded_helix_flat(raw: dict[str, Any]) -> tuple[dict[str, Any], tuple[str, ...]]:
    return (
        {
            "layer_axis": raw.get("layer_axis", [0.0, 0.0, 1.0]),
            "plane_normal": raw.get("plane_normal", [0.0, 0.0, 1.0]),
            "layer_tolerance": _legacy_scalar(
                raw.get("layer_tolerance", [0.05]),
                0.05,
                field_name="layer_tolerance",
            ),
            "half_period_mode": raw.get("half_period_mode", "Auto from layer count"),
            "half_period_layers": raw.get("half_period_layers", [2, 4, 1]),
            "angle_step_range": raw.get("angle_step_range", [15.0, 45.0, 15.0]),
            "phase_range": raw.get("phase_range", [0.0, 0.0, 15.0]),
            "sequence_mode": raw.get("sequence_mode", "Clockwise then counterclockwise"),
            "magnitude_source": raw.get("magnitude_source", "Existing initial magmoms"),
            "magmom_map": raw.get("magmom_map", ""),
            "default_moment": _legacy_scalar(
                raw.get("default_moment", [0.0]),
                0.0,
                field_name="default_moment",
            ),
            "apply_elements": raw.get("apply_elements", ""),
            "max_outputs": _legacy_scalar(raw.get("max_outputs", [100]), 100, field_name="max_outputs"),
        },
        (),
    )


def _migrate_vibration_flat(raw: dict[str, Any]) -> tuple[dict[str, Any], tuple[str, ...]]:
    return (
        {
            "distribution": _legacy_scalar(raw.get("distribution", 0), 0, field_name="distribution"),
            "amplitude": _legacy_scalar(raw.get("amplitude", [0.05]), 0.05, field_name="amplitude"),
            "modes_per_sample": _legacy_scalar(
                raw.get("modes_per_sample", [2]),
                2,
                field_name="modes_per_sample",
            ),
            "min_frequency": _legacy_scalar(
                raw.get("min_frequency", [10.0]),
                10.0,
                field_name="min_frequency",
            ),
            "max_num": _legacy_scalar(raw.get("max_num", [32]), 32, field_name="max_num"),
            "scale_by_frequency": _strict_bool(
                raw.get("scale_by_frequency", True),
                "scale_by_frequency",
            ),
            "exclude_near_zero": _strict_bool(
                raw.get("exclude_near_zero", True),
                "exclude_near_zero",
            ),
            "use_seed": _strict_bool(raw.get("use_seed", False), "use_seed"),
            "seed": _legacy_scalar(raw.get("seed", [0]), 0, field_name="seed"),
            "sampling_mode": raw.get("sampling_mode", "Random"),
            "coefficient_table": raw.get("coefficient_table", "[[-1], [0], [1]]"),
        },
        (),
    )


def _migrate_organic_mol_params(raw: dict[str, Any]) -> tuple[dict[str, Any], tuple[str, ...]]:
    data = dict(raw)
    _normalize_str_alias(data, "pbc_mode", _ORGANIC_PBC_MODES)
    return data, ()


def _migrate_organic_mol_flat(raw: dict[str, Any]) -> tuple[dict[str, Any], tuple[str, ...]]:
    migrated = {
        "perturb_per_frame": _legacy_scalar(
            raw.get("perturb_per_frame", [20]),
            20,
            field_name="perturb_per_frame",
        ),
        "torsion_range_deg": raw.get("torsion_range_deg", [-60.0, 60.0]),
        "max_torsions_per_conf": _legacy_scalar(
            raw.get("max_torsions_per_conf", [1]),
            1,
            field_name="max_torsions_per_conf",
        ),
        "gaussian_sigma": _legacy_scalar(
            raw.get("gaussian_sigma", [0.01]),
            0.01,
            field_name="gaussian_sigma",
        ),
        "pbc_mode": raw.get("pbc_mode", "auto"),
        "local_cutoff": _legacy_scalar(
            raw.get("local_cutoff", [200]),
            200,
            field_name="local_cutoff",
        ),
        "local_subtree": _legacy_scalar(
            raw.get("local_subtree", [100]),
            100,
            field_name="local_subtree",
        ),
        "bond_detect_factor": _legacy_scalar(
            raw.get("bond_detect_factor", [1.15]),
            1.15,
            field_name="bond_detect_factor",
        ),
        "bond_keep_min_factor": _legacy_scalar(
            raw.get("bond_keep_min_factor", [0.60]),
            0.60,
            field_name="bond_keep_min_factor",
        ),
        "bond_keep_max_factor": _legacy_scalar(
            raw.get("bond_keep_max_factor", [1.15]),
            1.15,
            field_name="bond_keep_max_factor",
        ),
        "bond_keep_max_enable": _strict_bool(
            raw.get("bond_keep_max_enable", False),
            "bond_keep_max_enable",
        ),
        "nonbond_min_factor": _legacy_scalar(
            raw.get("nonbond_min_factor", [0.80]),
            0.80,
            field_name="nonbond_min_factor",
        ),
        "max_retries": _legacy_scalar(raw.get("max_retries", [12]), 12, field_name="max_retries"),
        "mult_bond_factor": _legacy_scalar(
            raw.get("mult_bond_factor", [0.87]),
            0.87,
            field_name="mult_bond_factor",
        ),
        "nonpbc_box_size": _legacy_scalar(
            raw.get("nonpbc_box_size", [100.0]),
            100.0,
            field_name="nonpbc_box_size",
        ),
        "bo_c_const": _legacy_scalar(raw.get("bo_c_const", [0.3]), 0.3, field_name="bo_c_const"),
        "bo_threshold": _legacy_scalar(
            raw.get("bo_threshold", [0.2]),
            0.2,
            field_name="bo_threshold",
        ),
        "use_seed": _strict_bool(raw.get("use_seed", False), "use_seed"),
        "seed": _legacy_scalar(raw.get("seed", [0]), 0, field_name="seed"),
    }
    return _migrate_organic_mol_params(migrated)


def _migrate_crystal_prototype_params(raw: dict[str, Any]) -> tuple[dict[str, Any], tuple[str, ...]]:
    data = dict(raw)
    warnings: list[str] = []
    removed = [key for key in ("auto_supercell", "max_atoms", "rep") if key in data]
    for key in removed:
        data.pop(key, None)
    if removed:
        warnings.append(
            "CrystalPrototypeBuilderCard ignored removed expansion settings "
            "(auto_supercell/max_atoms/rep); add a SuperCellCard after it instead."
        )
    _normalize_str_alias(data, "lattice", _CRYSTAL_LATTICES)
    return data, tuple(warnings)


def _migrate_crystal_prototype_flat(raw: dict[str, Any]) -> tuple[dict[str, Any], tuple[str, ...]]:
    warnings: list[str] = []
    if any(key in raw for key in ("auto_supercell", "max_atoms", "rep")):
        warnings.append(
            "CrystalPrototypeBuilderCard ignored removed expansion settings "
            "(auto_supercell/max_atoms/rep); add a SuperCellCard after it instead."
        )
    migrated = {
        "lattice": raw.get("lattice", "fcc"),
        "element": raw.get("element", "Cu"),
        "a_range": raw.get("a_range", [3.6, 3.6, 0.1]),
        "covera": _legacy_scalar(raw.get("covera", [1.633]), 1.633, field_name="covera"),
        "max_outputs": _legacy_scalar(raw.get("max_outputs", [200]), 200, field_name="max_outputs"),
    }
    _normalize_str_alias(migrated, "lattice", _CRYSTAL_LATTICES)
    return migrated, tuple(warnings)


def _migrate_ordered_alloy_params(raw: dict[str, Any]) -> tuple[dict[str, Any], tuple[str, ...]]:
    data = dict(raw)
    warnings: list[str] = []
    removed = [key for key in ("auto_supercell", "max_atoms", "rep") if key in data]
    for key in removed:
        data.pop(key, None)
    if removed:
        warnings.append(
            "OrderedAlloyPrototypeCard ignored removed expansion settings "
            "(auto_supercell/max_atoms/rep); add a SuperCellCard after it instead."
        )
    if "prototype" in data and isinstance(data["prototype"], str):
        token = re.sub(r"[^A-Za-z0-9]", "", data["prototype"]).upper()
        mapped = _ORDERED_PROTOTYPE_CANONICAL.get(token)
        if mapped is not None:
            data["prototype"] = mapped
    return data, tuple(warnings)


def _migrate_group_label_params(raw: dict[str, Any]) -> tuple[dict[str, Any], tuple[str, ...]]:
    data = dict(raw)
    warnings: list[str] = []
    legacy = "mode" in data or "kvec" in data
    data.pop("mode", None)
    if "kvec" in data:
        kvec = data.pop("kvec")
        data.setdefault("miller_index", kvec)
    if "miller_index" in data and isinstance(data["miller_index"], str):
        data["miller_index"] = data["miller_index"].strip()
    if legacy:
        warnings.append("GroupLabelCard migrated legacy mode/kvec settings to miller_index.")
    return data, tuple(warnings)


def _migrate_group_label_flat(raw: dict[str, Any]) -> tuple[dict[str, Any], tuple[str, ...]]:
    warnings: list[str] = []
    if "mode" in raw or "kvec" in raw:
        warnings.append("GroupLabelCard migrated legacy mode/kvec settings to miller_index.")
    miller = raw.get("miller_index", raw.get("kvec", "001"))
    if isinstance(miller, str):
        miller = miller.strip()
    return (
        {
            "miller_index": miller,
            "layer_tolerance": _legacy_scalar(
                raw.get("layer_tolerance", 0.05),
                0.05,
                field_name="layer_tolerance",
            ),
            "group_a": raw.get("group_a", "A"),
            "group_b": raw.get("group_b", "B"),
            "overwrite": _strict_bool(raw.get("overwrite", True), "overwrite"),
        },
        tuple(warnings),
    )


def _migrate_layer_copy_params(raw: dict[str, Any]) -> tuple[dict[str, Any], tuple[str, ...]]:
    data = dict(raw)
    warnings: list[str] = []
    if data and "distance_mode" not in data:
        data["distance_mode"] = "translation"
        data.setdefault("layers", 3)
        data.setdefault("distance", 3.0)
        warnings.append("LayerCopyCard migrated legacy distance to 'translation' mode.")
    return data, tuple(warnings)


def _migrate_layer_copy_flat(raw: dict[str, Any]) -> tuple[dict[str, Any], tuple[str, ...]]:
    expression_params = raw.get("expression_params", raw.get("params", ""))
    return (
        {
            "preset_index": _legacy_scalar(raw.get("preset_index", 1), 1, field_name="preset_index"),
            "dz_expr": raw.get("dz_expr", "0"),
            "expression_params": expression_params,
            "apply_mode": _legacy_scalar(raw.get("apply_mode", 0), 0, field_name="apply_mode"),
            "elements": raw.get("elements", ""),
            "z_range": raw.get("z_range", [-1.0e6, 1.0e6]),
            "wrap": _strict_bool(raw.get("wrap", False), "wrap"),
            "extend_cell_z": _strict_bool(raw.get("extend_cell_z", True), "extend_cell_z"),
            "extra_vacuum": _legacy_scalar(
                raw.get("extra_vacuum", 0.0),
                0.0,
                field_name="extra_vacuum",
            ),
            "layers": _legacy_scalar(raw.get("layers", 3), 3, field_name="layers"),
            "distance_mode": raw.get("distance_mode", "translation"),
            "distance": _legacy_scalar(raw.get("distance", 3.0), 3.0, field_name="distance"),
            "max_output_atoms": _legacy_scalar(
                raw.get("max_output_atoms", 100_000),
                100_000,
                field_name="max_output_atoms",
            ),
        },
        ("LayerCopyCard migrated legacy flat layout using 'translation' distance mode.",),
    )


def _migrate_bain_path_params(raw: dict[str, Any]) -> tuple[dict[str, Any], tuple[str, ...]]:
    data = dict(raw)
    if data and "coordinate_mode" not in data:
        data["coordinate_mode"] = "axis_scale"
    return data, ()


def _migrate_composition_gradient_params(raw: dict[str, Any]) -> tuple[dict[str, Any], tuple[str, ...]]:
    data = dict(raw)
    _normalize_str_alias(data, "axis", _GRADIENT_AXES)
    _normalize_str_alias(data, "target_mode", _GRADIENT_TARGET_MODES)
    if data and "target_mode" not in data:
        data["target_mode"] = "listed" if data.get("target_elements") else "all"
    return data, ()


def _migrate_interface_layer_mix_params(raw: dict[str, Any]) -> tuple[dict[str, Any], tuple[str, ...]]:
    data = dict(raw)
    _normalize_str_alias(data, "axis", _INTERFACE_AXES)
    _normalize_str_alias(data, "mode", _INTERFACE_MODES)
    _normalize_str_alias(data, "pair_selection", _INTERFACE_PAIR_SELECTIONS)
    _normalize_str_alias(data, "pair_distribution", _INTERFACE_PAIR_DISTRIBUTIONS)
    return data, ()


def _migrate_strict_gsfe_params(raw: dict[str, Any]) -> tuple[dict[str, Any], tuple[str, ...]]:
    data = dict(raw)
    _normalize_str_alias(data, "displacement_unit", _GSFE_UNITS)
    _normalize_str_alias(data, "cut_mode", _GSFE_CUT_MODES)
    return data, ()


def _migrate_correlated_spin_params(raw: dict[str, Any]) -> tuple[dict[str, Any], tuple[str, ...]]:
    data = dict(raw)
    _normalize_str_alias(data, "correlation_kernel", _CORRELATED_SPIN_KERNELS)
    return data, ()


def _migrate_local_solvation_params(raw: dict[str, Any]) -> tuple[dict[str, Any], tuple[str, ...]]:
    data = dict(raw)
    _normalize_str_alias(data, "sampling_mode", _LOCAL_SOLVATION_SAMPLING_MODES)
    _normalize_str_alias(data, "center_mode", _LOCAL_SOLVATION_CENTER_MODES)
    return data, ()


def _migrate_solvent_box_params(raw: dict[str, Any]) -> tuple[dict[str, Any], tuple[str, ...]]:
    data = dict(raw)
    _normalize_str_alias(data, "count_mode", _SOLVENT_BOX_COUNT_MODES)
    _normalize_str_alias(data, "sampling_mode", _SOLVENT_BOX_SAMPLING_MODES)
    return data, ()


def _migrate_random_packing_params(raw: dict[str, Any]) -> tuple[dict[str, Any], tuple[str, ...]]:
    data = dict(raw)
    _normalize_str_alias(data, "composition_mode", _PACKING_COMPOSITION_MODES)
    if data and "composition_mode" not in data:
        comp = data.get("composition", "")
        data["composition_mode"] = (
            "manual" if isinstance(comp, str) and comp.strip() else "input"
        )
    return data, ()


def _migrate_magnetoelastic_params(raw: dict[str, Any]) -> tuple[dict[str, Any], tuple[str, ...]]:
    data = dict(raw)
    warnings: list[str] = []
    if data:
        legacy = "shear_direction" not in data or "bain_axis" not in data
        if "shear_direction" not in data:
            data["shear_direction"] = _legacy_shear_direction(
                data.get("strain_axis", (0.0, 0.0, 1.0))
            )
        data.setdefault("bain_axis", "c")
        _normalize_str_alias(data, "bain_axis", _BAIN_AXES)
        if legacy:
            warnings.append(
                "MagnetoelasticResponseCard migrated legacy workflow missing shear_direction/bain_axis."
            )
    return data, tuple(warnings)


#: Registry keyed by parameter dataclass name to preserve lazy module imports.
LEGACY_MIGRATION_REGISTRY: dict[str, LegacyMigrationSpec] = {
    "PerturbParams": LegacyMigrationSpec(
        accepted_flat_keys=frozenset({
            "engine_type",
            "scaling_condition",
            "num_condition",
            "organic",
            "use_element_scaling",
            "element_scalings",
            "use_seed",
            "seed",
            "max_distance",
            "max_num",
            "identify_organic",
        }),
        migrate_flat=_migrate_perturb_flat,
    ),
    "SuperCellParams": LegacyMigrationSpec(
        accepted_flat_keys=frozenset({
            "super_cell_type",
            "behavior_type",
            "mode",
            "output_mode",
            "target_policy",
            "super_scale_radio_button",
            "super_cell_radio_button",
            "max_atoms_radio_button",
            "super_scale_condition",
            "super_scale",
            "super_cell_condition",
            "target_cell",
            "max_atoms_condition",
            "max_atoms",
            "fixed_axis_flags",
            "fixed_axis_scale",
        }),
        migrate_flat=_migrate_supercell_flat,
        accepted_legacy_param_keys=frozenset({"behavior_type"}),
        migrate_params=_migrate_supercell_params,
    ),
    "CellScalingParams": LegacyMigrationSpec(
        accepted_flat_keys=frozenset({
            "engine_type",
            "scaling_condition",
            "num_condition",
            "perturb_angle",
            "organic",
            "use_seed",
            "seed",
            "max_scaling",
            "max_num",
            "identify_organic",
        }),
        migrate_flat=_migrate_cell_scaling_flat,
    ),
    "CellStrainParams": LegacyMigrationSpec(
        accepted_flat_keys=frozenset({
            "engine_type",
            "axes",
            "x_range",
            "y_range",
            "z_range",
            "organic",
            "identify_organic",
        }),
        migrate_flat=_migrate_cell_strain_flat,
    ),
    "FPSFilterParams": LegacyMigrationSpec(
        accepted_flat_keys=frozenset({
            "nep_path",
            "num_condition",
            "min_distance_condition",
            "n_samples",
            "min_distance",
            "backend",
            "chunk_max_atoms",
            "strategy",
            "existing_dataset_path",
        }),
        migrate_flat=_migrate_fps_filter_flat,
        migrate_params=_migrate_fps_filter_params,
    ),
    "VacancyDefectParams": LegacyMigrationSpec(
        accepted_flat_keys=frozenset({
            "engine_type",
            "num_condition",
            "num_radio_button",
            "concentration_radio_button",
            "use_num",
            "concentration_condition",
            "count_mode",
            "max_atoms_condition",
            "max_structures",
            "use_seed",
            "seed",
        }),
        migrate_flat=_migrate_vacancy_defect_flat,
        migrate_params=_migrate_vacancy_defect_params,
    ),
    "RandomVacancyParams": LegacyMigrationSpec(
        accepted_flat_keys=frozenset({
            "rules",
            "max_atoms_condition",
            "max_structures",
            "use_seed",
            "seed",
        }),
        migrate_flat=_migrate_random_vacancy_flat,
    ),
    "RandomDopingParams": LegacyMigrationSpec(
        accepted_flat_keys=frozenset({
            "rules",
            "doping_type",
            "max_atoms_condition",
            "max_structures",
            "use_seed",
            "seed",
        }),
        migrate_flat=_migrate_random_doping_flat,
    ),
    "RandomSlabParams": LegacyMigrationSpec(
        accepted_flat_keys=frozenset({
            "hkl_list",
            "h_range",
            "k_range",
            "l_range",
            "layer_range",
            "vacuum_range",
            "normal_pbc",
            "max_outputs",
            "max_generated_atoms",
        }),
        migrate_flat=lambda raw: _migrate_random_slab(raw, flat=True),
        accepted_legacy_param_keys=frozenset({"h_range", "k_range", "l_range"}),
        migrate_params=lambda raw: _migrate_random_slab(raw, flat=False),
    ),
    "MagneticOrderParams": LegacyMigrationSpec(
        accepted_flat_keys=frozenset({
            "format",
            "axis",
            "magmom_map",
            "use_element_dirs",
            "default_moment",
            "apply_elements",
            "gen_fm",
            "gen_afm",
            "afm_mode",
            "afm_kvec",
            "afm_group_a",
            "afm_group_b",
            "afm_zero_unknown",
            "gen_pm",
            "pm_count",
            "pm_direction",
            "pm_cone_angle",
            "pm_balanced",
            "use_seed",
            "seed",
            "max_outputs",
        }),
        migrate_flat=_migrate_magnetic_order_flat,
        migrate_params=_migrate_magnetic_order_params,
    ),
    "ShearAngleParams": LegacyMigrationSpec(
        accepted_flat_keys=frozenset({
            "alpha_range",
            "beta_range",
            "gamma_range",
            "organic",
            "identify_organic",
        }),
        migrate_flat=_migrate_shear_angle_flat,
    ),
    "ShearMatrixParams": LegacyMigrationSpec(
        accepted_flat_keys=frozenset({
            "xy_range",
            "yz_range",
            "xz_range",
            "symmetric",
            "organic",
            "identify_organic",
        }),
        migrate_flat=_migrate_shear_matrix_flat,
    ),
    "StackingFaultParams": LegacyMigrationSpec(
        accepted_flat_keys=frozenset({"hkl", "step", "layers"}),
        migrate_flat=_migrate_stacking_fault_flat,
    ),
    "InsertDefectParams": LegacyMigrationSpec(
        accepted_flat_keys=frozenset({
            "mode",
            "species",
            "insert_count",
            "structure_count",
            "min_distance",
            "max_attempts",
            "use_seed",
            "seed",
            "axis",
            "offset",
        }),
        migrate_flat=_migrate_insert_defect_flat,
    ),
    "CompositionSweepParams": LegacyMigrationSpec(
        accepted_flat_keys=frozenset({
            "elements",
            "order",
            "method",
            "step",
            "n_points",
            "min_fraction",
            "include_endpoints",
            "use_seed",
            "seed",
            "max_outputs",
            "budget_mode",
        }),
        migrate_flat=_migrate_composition_sweep_flat,
        migrate_params=_migrate_composition_sweep_params,
    ),
    "ConditionalReplaceParams": LegacyMigrationSpec(
        accepted_flat_keys=frozenset({
            "target",
            "replacements",
            "new_atoms",
            "ratios",
            "condition",
            "seed",
            "mode",
        }),
        migrate_flat=_migrate_conditional_replace_flat,
        migrate_params=_migrate_conditional_replace_params,
    ),
    "RandomOccupancyParams": LegacyMigrationSpec(
        accepted_flat_keys=frozenset({
            "source",
            "manual",
            "mode",
            "samples",
            "group_filter",
            "use_seed",
            "seed",
        }),
        migrate_flat=_migrate_random_occupancy_flat,
    ),
    "MagneticMomentRotationParams": LegacyMigrationSpec(
        accepted_flat_keys=frozenset({
            "elements",
            "max_angle",
            "num_structures",
            "lift_scalar",
            "axis",
            "disturb_magnitude",
            "magnitude_factor",
            "use_seed",
            "seed",
        }),
        migrate_flat=_migrate_magmom_rotation_flat,
    ),
    "SetMagneticMomentsParams": LegacyMigrationSpec(
        accepted_flat_keys=frozenset({
            "source",
            "format",
            "axis",
            "magmom_map",
            "use_element_dirs",
            "default_moment",
            "constant_moment",
            "lift_scalar",
            "apply_elements",
        }),
        migrate_flat=_migrate_set_magnetic_moments_flat,
        migrate_params=_migrate_set_magnetic_moments_params,
    ),
    "SmallAngleSpinTiltParams": LegacyMigrationSpec(
        accepted_flat_keys=frozenset({
            "canting_mode",
            "target_mode",
            "target_indices",
            "pair_left_indices",
            "pair_right_indices",
            "pair_source",
            "pair_shell",
            "pair_shell_tolerance",
            "pair_element_filter",
            "pair_group_filter",
            "bond_filter_mode",
            "bond_filter_axis",
            "bond_filter_tolerance",
            "group_a",
            "group_b",
            "angle_list",
            "tilt_signs",
            "include_reference",
            "magnitude_source",
            "magmom_map",
            "default_moment",
            "lift_scalar",
            "axis",
            "reference_direction",
            "apply_elements",
            "max_outputs",
        }),
        migrate_flat=_migrate_small_angle_spin_tilt_flat,
        migrate_params=_migrate_small_angle_spin_tilt_params,
    ),
    "SpinSpiralParams": LegacyMigrationSpec(
        accepted_flat_keys=frozenset({
            "axis",
            "spiral_parameter_mode",
            "period_range",
            "angle_gradient_range",
            "phase_range",
            "mz",
            "chirality",
            "phase_mode",
            "layer_tolerance",
            "only_commensurate_periods",
            "magnitude_source",
            "magmom_map",
            "default_moment",
            "apply_elements",
            "max_outputs",
        }),
        migrate_flat=_migrate_spin_spiral_flat,
    ),
    "FoldedHelixParams": LegacyMigrationSpec(
        accepted_flat_keys=frozenset({
            "layer_axis",
            "plane_normal",
            "layer_tolerance",
            "half_period_mode",
            "half_period_layers",
            "angle_step_range",
            "phase_range",
            "sequence_mode",
            "magnitude_source",
            "magmom_map",
            "default_moment",
            "apply_elements",
            "max_outputs",
        }),
        migrate_flat=_migrate_folded_helix_flat,
    ),
    "VibrationModePerturbParams": LegacyMigrationSpec(
        accepted_flat_keys=frozenset({
            "distribution",
            "amplitude",
            "modes_per_sample",
            "min_frequency",
            "max_num",
            "scale_by_frequency",
            "exclude_near_zero",
            "use_seed",
            "seed",
            "sampling_mode",
            "coefficient_table",
        }),
        migrate_flat=_migrate_vibration_flat,
    ),
    "OrganicMolConfigPBCParams": LegacyMigrationSpec(
        accepted_flat_keys=frozenset({
            "perturb_per_frame",
            "torsion_range_deg",
            "max_torsions_per_conf",
            "gaussian_sigma",
            "pbc_mode",
            "local_cutoff",
            "local_subtree",
            "bond_detect_factor",
            "bond_keep_min_factor",
            "bond_keep_max_factor",
            "bond_keep_max_enable",
            "nonbond_min_factor",
            "max_retries",
            "mult_bond_factor",
            "nonpbc_box_size",
            "bo_c_const",
            "bo_threshold",
            "use_seed",
            "seed",
        }),
        migrate_flat=_migrate_organic_mol_flat,
        migrate_params=_migrate_organic_mol_params,
    ),
    "CrystalPrototypeBuilderParams": LegacyMigrationSpec(
        accepted_flat_keys=frozenset({
            "lattice",
            "element",
            "a_range",
            "covera",
            "max_outputs",
            "auto_supercell",
            "max_atoms",
            "rep",
        }),
        migrate_flat=_migrate_crystal_prototype_flat,
        accepted_legacy_param_keys=frozenset({"auto_supercell", "max_atoms", "rep"}),
        migrate_params=_migrate_crystal_prototype_params,
    ),
    "OrderedAlloyPrototypeParams": LegacyMigrationSpec(
        accepted_legacy_param_keys=frozenset({"auto_supercell", "max_atoms", "rep"}),
        migrate_params=_migrate_ordered_alloy_params,
    ),
    "GroupLabelParams": LegacyMigrationSpec(
        accepted_flat_keys=frozenset({
            "miller_index",
            "kvec",
            "mode",
            "layer_tolerance",
            "group_a",
            "group_b",
            "overwrite",
        }),
        migrate_flat=_migrate_group_label_flat,
        accepted_legacy_param_keys=frozenset({"kvec", "mode"}),
        migrate_params=_migrate_group_label_params,
    ),
    "LayerCopyParams": LegacyMigrationSpec(
        accepted_flat_keys=frozenset({
            "preset_index",
            "dz_expr",
            "expression_params",
            "params",
            "apply_mode",
            "elements",
            "z_range",
            "wrap",
            "extend_cell_z",
            "extra_vacuum",
            "layers",
            "distance_mode",
            "distance",
            "max_output_atoms",
        }),
        migrate_flat=_migrate_layer_copy_flat,
        migrate_params=_migrate_layer_copy_params,
    ),
    "BainPathParams": LegacyMigrationSpec(
        migrate_params=_migrate_bain_path_params,
    ),
    "CompositionGradientParams": LegacyMigrationSpec(
        migrate_params=_migrate_composition_gradient_params,
    ),
    "InterfaceLayerMixParams": LegacyMigrationSpec(
        migrate_params=_migrate_interface_layer_mix_params,
    ),
    "StrictGSFEPathParams": LegacyMigrationSpec(
        migrate_params=_migrate_strict_gsfe_params,
    ),
    "CorrelatedRandomSpinParams": LegacyMigrationSpec(
        migrate_params=_migrate_correlated_spin_params,
    ),
    "LocalSolvationParams": LegacyMigrationSpec(
        migrate_params=_migrate_local_solvation_params,
    ),
    "SolventBoxFillParams": LegacyMigrationSpec(
        migrate_params=_migrate_solvent_box_params,
    ),
    "RandomPackingParams": LegacyMigrationSpec(
        migrate_params=_migrate_random_packing_params,
    ),
    "MagnetoelasticResponseParams": LegacyMigrationSpec(
        migrate_params=_migrate_magnetoelastic_params,
    ),
}


def has_legacy_migration(params_type: type | str) -> bool:
    """Return whether ``params_type`` has a registered legacy flat migrator."""
    name = params_type if isinstance(params_type, str) else params_type.__name__
    spec = LEGACY_MIGRATION_REGISTRY.get(name)
    return bool(spec is not None and spec.migrate_flat is not None)


def migrate_card_params(
    params_type: type,
    entry: dict[str, Any],
    *,
    card_name: str | None = None,
    allow_flat_empty: bool = False,
) -> tuple[dict[str, Any], tuple[str, ...], bool]:
    """Extract and migrate card parameters from a workflow card dictionary.

    Supports schema-2 ``{"class": ..., "params": {...}}`` entries as well as
    legacy flat card layouts registered in :data:`LEGACY_MIGRATION_REGISTRY`.
    Unrecognised keys are always rejected with :class:`UnsupportedCardFormatError`.

    Returns
    -------
    tuple[dict[str, Any], tuple[str, ...], bool]
        ``(params_dict, warnings, was_migrated)`` where ``was_migrated`` is True
        whenever legacy flat or legacy parameter migration ran.
    """
    label = card_name or params_type.__name__
    if not is_dataclass(params_type):
        raise TypeError(f"{params_type.__name__} is not a dataclass")
    if not isinstance(entry, dict):
        raise UnsupportedCardFormatError(
            label,
            f"expected a card object but found {type(entry).__name__}",
        )

    spec = LEGACY_MIGRATION_REGISTRY.get(params_type.__name__)

    # Legacy LayerCopyCard used either ``operation_params`` (dict) or a string
    # ``params`` field holding ``expression_params`` on a flat layout.
    if params_type.__name__ == "LayerCopyParams":
        if "operation_params" in entry and not isinstance(entry.get("params"), dict):
            op_params = entry["operation_params"]
            if not isinstance(op_params, dict):
                raise UnsupportedCardFormatError(
                    label,
                    f"expected 'operation_params' to be an object, got {type(op_params).__name__}",
                )
            extra = sorted(
                set(entry) - CARD_ENVELOPE_KEYS - {"operation_params"}
            )
            if extra:
                raise UnsupportedCardFormatError(
                    label,
                    "legacy parameter keys "
                    + ", ".join(repr(key) for key in extra)
                    + " are not recognised",
                )
            migrated, warnings = _apply_params_migration(params_type, op_params, label=label)
            return migrated, warnings, True
        if isinstance(entry.get("params"), str):
            flat = {
                key: value
                for key, value in entry.items()
                if key not in CARD_ENVELOPE_KEYS
            }
            return _run_flat_migration(params_type, spec, flat, label=label)

    if "params" in entry:
        raw_params = entry["params"]
        if isinstance(raw_params, dict):
            extra_top = sorted(set(entry) - CARD_ENVELOPE_KEYS - {"params"})
            if extra_top:
                raise UnsupportedCardFormatError(
                    label,
                    "unrecognised card keys "
                    + ", ".join(repr(key) for key in extra_top),
                )
            migrated, warnings = _apply_params_migration(params_type, raw_params, label=label)
            legacy_used = bool(
                warnings
                or (
                    spec is not None
                    and any(key in raw_params for key in spec.accepted_legacy_param_keys)
                )
            )
            return migrated, warnings, legacy_used
        if raw_params is not None:
            raise UnsupportedCardFormatError(
                label,
                f"'params' must be an object, got {type(raw_params).__name__}",
            )

    flat = {
        key: value
        for key, value in entry.items()
        if key not in CARD_ENVELOPE_KEYS and key != "params"
    }
    if spec is None or spec.migrate_flat is None:
        raise UnsupportedCardFormatError(
            label,
            "no 'params' object was found (legacy flat layout)",
        )
    if not flat and not allow_flat_empty:
        raise UnsupportedCardFormatError(
            label,
            "no 'params' object was found (legacy flat layout)",
        )
    return _run_flat_migration(params_type, spec, flat, label=label)


def _run_flat_migration(
    params_type: type,
    spec: LegacyMigrationSpec | None,
    flat: dict[str, Any],
    *,
    label: str,
) -> tuple[dict[str, Any], tuple[str, ...], bool]:
    if spec is None or spec.migrate_flat is None:
        raise UnsupportedCardFormatError(
            label,
            "no 'params' object was found (legacy flat layout)",
        )
    unknown = sorted(set(flat) - spec.accepted_flat_keys)
    if unknown:
        raise UnsupportedCardFormatError(
            label,
            "legacy parameter keys "
            + ", ".join(repr(key) for key in unknown)
            + " are not recognised",
        )
    try:
        migrated, warnings = spec.migrate_flat(flat)
    except (TypeError, ValueError, CardOperationError) as exc:
        raise UnsupportedCardFormatError(label, str(exc)) from exc
    return migrated, warnings, True


def _apply_params_migration(
    params_type: type,
    raw_params: dict[str, Any],
    *,
    label: str,
) -> tuple[dict[str, Any], tuple[str, ...]]:
    spec = LEGACY_MIGRATION_REGISTRY.get(params_type.__name__)
    accepted = {field.name for field in fields(params_type)}
    allowed = accepted | (spec.accepted_legacy_param_keys if spec is not None else frozenset())
    unknown = sorted(set(raw_params) - allowed)
    if unknown:
        raise UnsupportedCardFormatError(
            label,
            "parameter keys " + ", ".join(repr(key) for key in unknown) + " are not recognised",
        )
    if spec is not None and spec.migrate_params is not None:
        try:
            return spec.migrate_params(raw_params)
        except (TypeError, ValueError, CardOperationError) as exc:
            raise UnsupportedCardFormatError(label, str(exc)) from exc
    return dict(raw_params), ()


def params_from_dict(params_type: type, payload: Any) -> Any:
    """Build a parameter dataclass from its JSON form.

    Accepts both current ``params`` mappings and legacy flat parameter
    dictionaries registered in :data:`LEGACY_MIGRATION_REGISTRY`.

    Parameters
    ----------
    params_type : type
        Frozen dataclass describing the parameters.
    payload : Any
        JSON-compatible mapping as written by the card exporter.

    Returns
    -------
    Any
        An instance of ``params_type``.

    Raises
    ------
    UnsupportedCardFormatError
        If the payload is not a mapping, carries unknown keys, uses wrong value
        types, or cannot construct the dataclass.
    """
    if payload is None:
        payload = {}
    if not isinstance(payload, dict):
        raise UnsupportedCardFormatError(
            params_type.__name__,
            f"expected a parameter object but found {type(payload).__name__}",
        )
    if not is_dataclass(params_type):
        raise TypeError(f"{params_type.__name__} is not a dataclass")

    accepted = {field.name for field in fields(params_type)}
    spec = LEGACY_MIGRATION_REGISTRY.get(params_type.__name__)

    unknown_direct = set(payload) - accepted
    if unknown_direct:
        # Check whether this is a legacy flat payload (possibly including card
        # envelope keys) or contains legacy keys accepted inside ``params``.
        non_envelope = {
            key: value
            for key, value in payload.items()
            if key not in CARD_ENVELOPE_KEYS
        }
        if (
            spec is not None
            and spec.migrate_params is not None
            and set(payload) <= (accepted | spec.accepted_legacy_param_keys)
        ):
            normalized, _ = _apply_params_migration(
                params_type,
                payload,
                label=params_type.__name__,
            )
        elif (
            spec is not None
            and spec.migrate_flat is not None
            and non_envelope
            and set(non_envelope) <= spec.accepted_flat_keys
        ):
            for bool_key in ("check_state", "enabled"):
                if bool_key in payload and not isinstance(payload[bool_key], bool):
                    raw_flag = payload[bool_key]
                    raise UnsupportedCardFormatError(
                        params_type.__name__,
                        f"'{bool_key}' must be a boolean, got {type(raw_flag).__name__} ({raw_flag!r})",
                    )
            normalized, _, _ = _run_flat_migration(
                params_type,
                spec,
                non_envelope,
                label=params_type.__name__,
            )
        else:
            unknown = sorted(unknown_direct)
            raise UnsupportedCardFormatError(
                params_type.__name__,
                "parameter keys " + ", ".join(repr(key) for key in unknown) + " are not recognised",
            )
    else:
        normalized, _ = _apply_params_migration(
            params_type,
            payload,
            label=params_type.__name__,
        )

    hints = _type_hints(params_type)
    values: dict[str, Any] = {}
    try:
        for name, value in normalized.items():
            values[name] = (
                _coerce(value, hints[name], field_name=name)
                if name in hints
                else value
            )
        return params_type(**values)
    except (TypeError, ValueError) as exc:
        raise UnsupportedCardFormatError(
            params_type.__name__,
            str(exc),
        ) from exc


def _type_hints(params_type: type) -> dict[str, Any]:
    """Return resolved annotations, tolerating forward references."""
    try:
        return typing.get_type_hints(params_type)
    except Exception:  # noqa: BLE001 - annotations are optional metadata
        return {}


def extract_literal_choices(hint: Any) -> tuple[Any, ...] | None:
    """Extract closed-set options from ``Literal[...]`` or ``Optional[Literal[...]]``."""
    origin = typing.get_origin(hint)
    if origin is typing.Literal:
        return tuple(typing.get_args(hint))
    if origin in (typing.Union, types.UnionType):
        collected: list[Any] = []
        for arg in typing.get_args(hint):
            if arg is type(None):
                continue
            sub = extract_literal_choices(arg)
            if sub is None:
                return None
            collected.extend(sub)
        return tuple(collected) if collected else None
    return None


def _allows_none(hint: Any) -> bool:
    if hint is type(None):
        return True
    if _is_union(hint):
        return type(None) in typing.get_args(hint)
    return False


def _coerce(value: Any, hint: Any, *, field_name: str = "") -> Any:
    """Convert and validate one JSON value against its annotated Python type."""
    prefix = f"'{field_name}': " if field_name else ""
    if hint is None or hint is Any:
        return value

    origin = typing.get_origin(hint)
    args = typing.get_args(hint)

    if origin is typing.Literal:
        if any(type(value) is type(option) and value == option for option in args):
            return value
        if (
            isinstance(value, float)
            and math.isfinite(value)
            and value.is_integer()
            and any(type(option) is int and int(value) == option for option in args)
        ):
            return int(value)
        expected = ", ".join(repr(option) for option in args)
        raise ValueError(f"{prefix}expected one of ({expected}), got {value!r}")

    if origin is list:
        if not isinstance(value, (list, tuple)):
            raise ValueError(
                f"{prefix}expected a list, got {type(value).__name__} ({value!r})"
            )
        return (
            [_coerce(item, args[0], field_name=field_name) for item in value]
            if args
            else list(value)
        )

    if origin in _SEQUENCE_ORIGINS:
        if not isinstance(value, (list, tuple)):
            raise ValueError(
                f"{prefix}expected a sequence, got {type(value).__name__} ({value!r})"
            )
        if not args:
            return tuple(value)
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(_coerce(item, args[0], field_name=field_name) for item in value)
        if _is_homogeneous_sequence(hint):
            return tuple(_coerce(item, args[0], field_name=field_name) for item in value)
        if len(value) != len(args):
            raise ValueError(
                f"{prefix}expected {len(args)} item(s), got {len(value)}"
            )
        return tuple(
            _coerce(item, item_hint, field_name=field_name)
            for item, item_hint in zip(value, args)
        )

    if origin in _MAPPING_ORIGINS:
        if not isinstance(value, dict):
            raise ValueError(
                f"{prefix}expected an object, got {type(value).__name__} ({value!r})"
            )
        if not args:
            return dict(value)
        key_hint, value_hint = args
        return {
            _coerce(key, key_hint, field_name=field_name): _coerce(
                item, value_hint, field_name=field_name
            )
            for key, item in value.items()
        }

    if _is_union(hint):
        if value is None:
            if type(None) in args:
                return None
            raise ValueError(f"{prefix}value cannot be null")
        candidates = [item for item in args if item is not type(None)]
        matching = [
            item
            for item in candidates
            if _shape_of(item) == _shape_of_value(value)
        ]
        ordered = matching + [item for item in candidates if item not in matching]
        last_error: Exception | None = None
        for candidate in ordered:
            try:
                return _coerce(value, candidate, field_name=field_name)
            except (TypeError, ValueError) as exc:
                last_error = exc
                continue
        if last_error is not None:
            raise last_error
        raise ValueError(f"{prefix}unsupported value {value!r}")

    if isinstance(hint, type):
        if hint is bool:
            if not isinstance(value, bool):
                raise ValueError(
                    f"{prefix}expected a boolean, got {type(value).__name__} ({value!r})"
                )
            return value
        if hint is int:
            if isinstance(value, bool):
                raise ValueError(f"{prefix}expected an integer, got bool ({value!r})")
            if isinstance(value, int):
                return value
            if isinstance(value, float) and math.isfinite(value) and value.is_integer():
                return int(value)
            raise ValueError(
                f"{prefix}expected an integer, got {type(value).__name__} ({value!r})"
            )
        if hint is float:
            if isinstance(value, bool):
                raise ValueError(f"{prefix}expected a finite number, got bool ({value!r})")
            if isinstance(value, (int, float)) and math.isfinite(value):
                return float(value)
            raise ValueError(
                f"{prefix}expected a finite number, got {type(value).__name__} ({value!r})"
            )
        if hint is str:
            if not isinstance(value, str):
                raise ValueError(
                    f"{prefix}expected a string, got {type(value).__name__} ({value!r})"
                )
            return value

    return value


def _check_positive_int(errors: list[str], name: str, value: int, minimum: int = 1) -> None:
    if value < minimum:
        errors.append(f"'{name}' must be >= {minimum}, got {value}")


def _check_non_negative(errors: list[str], name: str, value: float) -> None:
    if value < 0:
        errors.append(f"'{name}' must be >= 0, got {value}")


def _check_positive_float(errors: list[str], name: str, value: float) -> None:
    if value <= 0:
        errors.append(f"'{name}' must be > 0, got {value}")


def _check_unit_interval(errors: list[str], name: str, value: float) -> None:
    if value < 0.0 or value > 1.0:
        errors.append(f"'{name}' must be between 0 and 1, got {value}")


def _check_triplet(
    errors: list[str],
    name: str,
    values: Any,
    *,
    min_start: float | None = None,
    strictly_positive_start: bool = False,
) -> None:
    if len(values) != 3:
        errors.append(f"'{name}' must have 3 items (start, stop, step), got {len(values)}")
        return
    start, stop, step = values
    if step <= 0:
        errors.append(f"'{name}' step must be > 0, got {step}")
    if start > stop:
        errors.append(f"'{name}' start ({start}) must be <= stop ({stop})")
    if strictly_positive_start and start <= 0:
        errors.append(f"'{name}' start must be > 0, got {start}")
    elif min_start is not None and start < min_start:
        errors.append(f"'{name}' start must be >= {min_start}, got {start}")


def _check_pair(
    errors: list[str],
    name: str,
    values: Any,
    *,
    min_low: float | None = None,
) -> None:
    if len(values) != 2:
        errors.append(f"'{name}' must have 2 items (low, high), got {len(values)}")
        return
    low, high = values
    if low > high:
        errors.append(f"'{name}' low ({low}) must be <= high ({high})")
    if min_low is not None and low < min_low:
        errors.append(f"'{name}' low must be >= {min_low}, got {low}")


def _check_vec3(errors: list[str], name: str, values: Any, *, nonzero: bool = True) -> None:
    if len(values) != 3:
        errors.append(f"'{name}' must have 3 components, got {len(values)}")
        return
    if nonzero and all(abs(component) <= 1.0e-12 for component in values):
        errors.append(f"'{name}' must be a non-zero 3D vector")


def validate_params_bounds(params_type: type, params: Any) -> list[str]:
    """Check static parameter bounds and enum constraints before execution.

    Returns a list of human-readable error strings (empty when valid). Only
    structure-independent invariants are enforced here so workflows fail fast
    during ``validate_workflow`` / ``load_workflow`` rather than mid-run.
    """
    errors: list[str] = []
    name = params_type.__name__

    hints = _type_hints(params_type)
    for dc_field in fields(params_type):
        hint = hints.get(dc_field.name)
        if hint is None:
            continue
        allowed = extract_literal_choices(hint)
        if allowed is None:
            continue
        value = getattr(params, dc_field.name)
        if value is None and _allows_none(hint):
            continue
        if not any(type(value) is type(option) and value == option for option in allowed):
            expected = ", ".join(repr(option) for option in allowed)
            errors.append(
                f"'{dc_field.name}' must be one of ({expected}), got {value!r}"
            )

    if name == "SuperCellParams":
        for idx, factor in enumerate(params.super_scale):
            _check_positive_int(errors, f"super_scale[{idx}]", factor)
        for idx, factor in enumerate(params.fixed_axis_scale):
            _check_positive_int(errors, f"fixed_axis_scale[{idx}]", factor)
        for idx, length in enumerate(params.target_cell):
            _check_positive_float(errors, f"target_cell[{idx}]", length)
        _check_positive_int(errors, "max_atoms", params.max_atoms)
    elif name == "PerturbParams":
        _check_non_negative(errors, "max_distance", params.max_distance)
        _check_positive_int(errors, "max_num", params.max_num)
        if params.element_scalings is not None:
            for element, dist in params.element_scalings.items():
                _check_non_negative(errors, f"element_scalings[{element!r}]", dist)
    elif name == "CellScalingParams":
        _check_non_negative(errors, "max_scaling", params.max_scaling)
        _check_positive_int(errors, "max_num", params.max_num)
    elif name == "CellStrainParams":
        axes = params.axes.strip()
        if axes not in _CELL_STRAIN_NAMED_MODES:
            upper = axes.upper()
            if not upper or any(ch not in "XYZ" for ch in upper) or len(set(upper)) != len(upper):
                errors.append(
                    "'axes' must be isotropic, uniaxial, biaxial, triaxial, "
                    f"or unique X/Y/Z letters, got {params.axes!r}"
                )
        _check_triplet(errors, "x_range", params.x_range)
        _check_triplet(errors, "y_range", params.y_range)
        _check_triplet(errors, "z_range", params.z_range)
    elif name == "BainPathParams":
        _check_triplet(errors, "ca_range", params.ca_range, strictly_positive_start=True)
        _check_triplet(errors, "volume_scale_range", params.volume_scale_range, strictly_positive_start=True)
    elif name == "ShearMatrixParams":
        _check_triplet(errors, "xy_range", params.xy_range)
        _check_triplet(errors, "yz_range", params.yz_range)
        _check_triplet(errors, "xz_range", params.xz_range)
    elif name == "ShearAngleParams":
        _check_triplet(errors, "alpha_range", params.alpha_range)
        _check_triplet(errors, "beta_range", params.beta_range)
        _check_triplet(errors, "gamma_range", params.gamma_range)
    elif name == "FPSFilterParams":
        if not params.nep_path.strip():
            errors.append("'nep_path' cannot be empty")
        _check_positive_int(errors, "n_samples", params.n_samples)
        _check_non_negative(errors, "min_distance", params.min_distance)
        _check_positive_int(errors, "chunk_max_atoms", params.chunk_max_atoms)
    elif name == "GeometryFilterParams":
        _check_non_negative(errors, "min_pair_distance", params.min_pair_distance)
        _check_non_negative(errors, "min_volume_per_atom", params.min_volume_per_atom)
        _check_non_negative(errors, "max_volume_per_atom", params.max_volume_per_atom)
        _check_non_negative(errors, "min_density", params.min_density)
        _check_non_negative(errors, "max_density", params.max_density)
        if params.max_volume_per_atom > 0 and params.min_volume_per_atom > params.max_volume_per_atom:
            errors.append("'min_volume_per_atom' must be <= 'max_volume_per_atom'")
        if params.max_density > 0 and params.min_density > params.max_density:
            errors.append("'min_density' must be <= 'max_density'")
    elif name == "VacancyDefectParams":
        _check_positive_int(errors, "num_condition", params.num_condition)
        _check_unit_interval(errors, "concentration_condition", params.concentration_condition)
        _check_positive_int(errors, "max_structures", params.max_structures)
    elif name in ("RandomVacancyParams", "RandomDopingParams"):
        _check_positive_int(errors, "max_structures", params.max_structures)
    elif name == "RandomSlabParams":
        if not params.hkl_list:
            errors.append("'hkl_list' must contain at least one Miller plane")
        for idx, plane in enumerate(params.hkl_list):
            _check_vec3(errors, f"hkl_list[{idx}]", plane, nonzero=True)
        _check_triplet(errors, "layer_range", params.layer_range, min_start=1)
        _check_triplet(errors, "vacuum_range", params.vacuum_range, min_start=0.0)
        _check_positive_int(errors, "max_outputs", params.max_outputs)
        _check_positive_int(errors, "max_generated_atoms", params.max_generated_atoms)
    elif name == "StackingFaultParams":
        _check_vec3(errors, "hkl", params.hkl, nonzero=True)
        _check_triplet(errors, "step", params.step)
        _check_positive_int(errors, "layers", params.layers)
    elif name == "StrictGSFEPathParams":
        _check_vec3(errors, "plane_hkl", params.plane_hkl, nonzero=True)
        _check_vec3(errors, "slip_uvw", params.slip_uvw, nonzero=True)
        _check_triplet(errors, "displacement_range", params.displacement_range)
    elif name == "InsertDefectParams":
        _check_positive_int(errors, "insert_count", params.insert_count)
        _check_positive_int(errors, "structure_count", params.structure_count)
        _check_non_negative(errors, "min_distance", params.min_distance)
        _check_positive_int(errors, "max_attempts", params.max_attempts)
    elif name in ("CrystalPrototypeBuilderParams", "OrderedAlloyPrototypeParams"):
        _check_triplet(errors, "a_range", params.a_range, strictly_positive_start=True)
        _check_positive_float(errors, "covera", params.covera)
        _check_positive_int(errors, "max_outputs", params.max_outputs)
    elif name == "CompositionSweepParams":
        _check_positive_float(errors, "step", params.step)
        _check_positive_int(errors, "n_points", params.n_points)
        _check_unit_interval(errors, "min_fraction", params.min_fraction)
        _check_positive_int(errors, "max_outputs", params.max_outputs)
    elif name == "CompositionGradientParams":
        _check_positive_int(errors, "bins", params.bins, minimum=2)
        _check_positive_int(errors, "samples", params.samples)
    elif name == "RandomOccupancyParams":
        _check_positive_int(errors, "samples", params.samples)
    elif name == "FiniteCellAlloyOccupancyParams":
        _check_positive_int(errors, "arrangements_per_composition", params.arrangements_per_composition)
        _check_positive_int(errors, "max_outputs", params.max_outputs)
    elif name == "InterfaceLayerMixParams":
        _check_positive_float(errors, "layer_tolerance", params.layer_tolerance)
        _check_positive_int(errors, "left_layers", params.left_layers)
        _check_positive_int(errors, "right_layers", params.right_layers)
        _check_unit_interval(errors, "concentration", params.concentration)
        _check_positive_int(errors, "num_structures", params.num_structures)
    elif name == "MagneticOrderParams":
        _check_vec3(errors, "axis", params.axis, nonzero=True)
        _check_positive_int(errors, "pm_count", params.pm_count)
        _check_positive_int(errors, "max_outputs", params.max_outputs)
    elif name == "MagneticMomentRotationParams":
        _check_non_negative(errors, "max_angle", params.max_angle)
        _check_positive_int(errors, "num_structures", params.num_structures)
        _check_vec3(errors, "axis", params.axis, nonzero=True)
        _check_pair(errors, "magnitude_factor", params.magnitude_factor, min_low=0.0)
    elif name == "SetMagneticMomentsParams":
        _check_vec3(errors, "axis", params.axis, nonzero=True)
    elif name == "SpinSpiralParams":
        _check_vec3(errors, "axis", params.axis, nonzero=True)
        _check_triplet(errors, "period_range", params.period_range)
        _check_triplet(errors, "angle_gradient_range", params.angle_gradient_range)
        _check_triplet(errors, "phase_range", params.phase_range)
        _check_triplet(errors, "mz", params.mz)
        _check_positive_float(errors, "layer_tolerance", params.layer_tolerance)
        _check_positive_int(errors, "max_outputs", params.max_outputs)
    elif name == "SmallAngleSpinTiltParams":
        _check_positive_int(errors, "pair_shell", params.pair_shell)
        _check_non_negative(errors, "pair_shell_tolerance", params.pair_shell_tolerance)
        _check_vec3(errors, "axis", params.axis, nonzero=True)
        _check_vec3(errors, "reference_direction", params.reference_direction, nonzero=True)
        _check_positive_int(errors, "max_outputs", params.max_outputs)
    elif name == "SpinDisorderParams":
        _check_positive_int(errors, "samples_per_fraction", params.samples_per_fraction)
        _check_vec3(errors, "axis", params.axis, nonzero=True)
        _check_positive_int(errors, "max_outputs", params.max_outputs)
    elif name == "CorrelatedRandomSpinParams":
        _check_positive_float(errors, "correlation_length", params.correlation_length)
        _check_positive_int(errors, "samples", params.samples)
        _check_positive_int(errors, "max_atoms_for_full", params.max_atoms_for_full)
        _check_vec3(errors, "axis", params.axis, nonzero=True)
    elif name == "FoldedHelixParams":
        _check_vec3(errors, "layer_axis", params.layer_axis, nonzero=True)
        _check_vec3(errors, "plane_normal", params.plane_normal, nonzero=True)
        _check_positive_float(errors, "layer_tolerance", params.layer_tolerance)
        _check_triplet(errors, "half_period_layers", params.half_period_layers, min_start=1)
        _check_triplet(errors, "angle_step_range", params.angle_step_range)
        _check_triplet(errors, "phase_range", params.phase_range)
        _check_positive_int(errors, "max_outputs", params.max_outputs)
    elif name == "LocalSolvationParams":
        _check_positive_int(errors, "structures", params.structures)
        _check_positive_int(errors, "solvent_count", params.solvent_count)
        _check_pair(errors, "shell", params.shell, min_low=0.0)
        _check_non_negative(errors, "min_distance", params.min_distance)
        _check_non_negative(errors, "collision_scale", params.collision_scale)
        _check_positive_int(errors, "max_attempts", params.max_attempts)
    elif name == "SolventBoxFillParams":
        _check_positive_int(errors, "structures", params.structures)
        _check_positive_int(errors, "solvent_count", params.solvent_count)
        _check_positive_float(errors, "density", params.density)
        _check_non_negative(errors, "min_distance", params.min_distance)
        _check_non_negative(errors, "collision_scale", params.collision_scale)
        _check_positive_int(errors, "max_attempts_per_solvent", params.max_attempts_per_solvent)
    elif name == "LayerCopyParams":
        _check_positive_int(errors, "layers", params.layers)
        _check_non_negative(errors, "extra_vacuum", params.extra_vacuum)
        _check_positive_int(errors, "max_output_atoms", params.max_output_atoms)
    elif name == "VibrationModePerturbParams":
        _check_non_negative(errors, "amplitude", params.amplitude)
        _check_positive_int(errors, "modes_per_sample", params.modes_per_sample)
        _check_positive_int(errors, "max_num", params.max_num)
    elif name == "GroupLabelParams":
        _check_positive_float(errors, "layer_tolerance", params.layer_tolerance)
    elif name == "OrganicMolConfigPBCParams":
        _check_positive_int(errors, "perturb_per_frame", params.perturb_per_frame)
        _check_pair(errors, "torsion_range_deg", params.torsion_range_deg)
        _check_positive_int(errors, "max_torsions_per_conf", params.max_torsions_per_conf)
        _check_non_negative(errors, "gaussian_sigma", params.gaussian_sigma)
        _check_positive_float(errors, "bond_detect_factor", params.bond_detect_factor)
        _check_positive_int(errors, "max_retries", params.max_retries)
    elif name == "RandomPackingParams":
        _check_positive_int(errors, "structures", params.structures)
        _check_non_negative(errors, "min_distance", params.min_distance)
        _check_positive_int(errors, "max_attempts_per_atom", params.max_attempts_per_atom)
        _check_positive_int(errors, "max_generated_atoms", params.max_generated_atoms)
    elif name in (
        "LocalMagneticResponseParams",
        "TextureMagneticResponseParams",
        "MagnetoelasticResponseParams",
    ):
        _check_positive_int(errors, "max_outputs", params.max_outputs)

    return errors


_TRIPLET_BOUNDS: dict[str, Any] = {
    "kind": "triplet",
    "length": 3,
    "ordered": True,
    "step_gt": 0.0,
}
_POSITIVE_TRIPLET_BOUNDS: dict[str, Any] = {
    "kind": "triplet",
    "length": 3,
    "ordered": True,
    "start_gt": 0.0,
    "step_gt": 0.0,
}
_VEC3_NONZERO_BOUNDS: dict[str, Any] = {
    "kind": "vec3",
    "length": 3,
    "nonzero": True,
}
_POSITIVE_INT_BOUNDS: dict[str, Any] = {"min": 1}
_NON_NEGATIVE_BOUNDS: dict[str, Any] = {"min": 0.0}
_POSITIVE_FLOAT_BOUNDS: dict[str, Any] = {"gt": 0.0}
_UNIT_INTERVAL_BOUNDS: dict[str, Any] = {"min": 0.0, "max": 1.0}

#: Read-only declarative mirror of static bounds enforced by :func:`validate_params_bounds`.
_PARAMS_BOUNDS_METADATA: dict[str, dict[str, dict[str, Any]]] = {
    "SuperCellParams": {
        "super_scale": {"kind": "vec3_int", "length": 3, "item_min": 1},
        "fixed_axis_scale": {"kind": "vec3_int", "length": 3, "item_min": 1},
        "target_cell": {"kind": "vec3_float", "length": 3, "item_gt": 0.0},
        "max_atoms": _POSITIVE_INT_BOUNDS,
    },
    "PerturbParams": {
        "max_distance": _NON_NEGATIVE_BOUNDS,
        "max_num": _POSITIVE_INT_BOUNDS,
        "element_scalings": {"kind": "mapping", "value_min": 0.0},
    },
    "CellScalingParams": {
        "max_scaling": _NON_NEGATIVE_BOUNDS,
        "max_num": _POSITIVE_INT_BOUNDS,
    },
    "CellStrainParams": {
        "axes": {
            "named_modes": sorted(_CELL_STRAIN_NAMED_MODES),
            "pattern": "unique X/Y/Z letters",
        },
        "x_range": _TRIPLET_BOUNDS,
        "y_range": _TRIPLET_BOUNDS,
        "z_range": _TRIPLET_BOUNDS,
    },
    "BainPathParams": {
        "ca_range": _POSITIVE_TRIPLET_BOUNDS,
        "volume_scale_range": _POSITIVE_TRIPLET_BOUNDS,
    },
    "ShearMatrixParams": {
        "xy_range": _TRIPLET_BOUNDS,
        "yz_range": _TRIPLET_BOUNDS,
        "xz_range": _TRIPLET_BOUNDS,
    },
    "ShearAngleParams": {
        "alpha_range": _TRIPLET_BOUNDS,
        "beta_range": _TRIPLET_BOUNDS,
        "gamma_range": _TRIPLET_BOUNDS,
    },
    "FPSFilterParams": {
        "nep_path": {"non_empty": True},
        "n_samples": _POSITIVE_INT_BOUNDS,
        "min_distance": _NON_NEGATIVE_BOUNDS,
        "chunk_max_atoms": _POSITIVE_INT_BOUNDS,
    },
    "GeometryFilterParams": {
        "min_pair_distance": _NON_NEGATIVE_BOUNDS,
        "min_volume_per_atom": {
            "min": 0.0,
            "lte_when_positive": "max_volume_per_atom",
        },
        "max_volume_per_atom": _NON_NEGATIVE_BOUNDS,
        "min_density": {
            "min": 0.0,
            "lte_when_positive": "max_density",
        },
        "max_density": _NON_NEGATIVE_BOUNDS,
    },
    "VacancyDefectParams": {
        "num_condition": _POSITIVE_INT_BOUNDS,
        "concentration_condition": _UNIT_INTERVAL_BOUNDS,
        "max_structures": _POSITIVE_INT_BOUNDS,
    },
    "RandomVacancyParams": {
        "max_structures": _POSITIVE_INT_BOUNDS,
    },
    "RandomDopingParams": {
        "max_structures": _POSITIVE_INT_BOUNDS,
    },
    "RandomSlabParams": {
        "hkl_list": {"min_length": 1, "item_kind": "vec3_nonzero"},
        "layer_range": {
            "kind": "triplet",
            "length": 3,
            "ordered": True,
            "start_min": 1,
            "step_gt": 0,
        },
        "vacuum_range": {
            "kind": "triplet",
            "length": 3,
            "ordered": True,
            "start_min": 0.0,
            "step_gt": 0.0,
        },
        "max_outputs": _POSITIVE_INT_BOUNDS,
        "max_generated_atoms": _POSITIVE_INT_BOUNDS,
    },
    "StackingFaultParams": {
        "hkl": _VEC3_NONZERO_BOUNDS,
        "step": _TRIPLET_BOUNDS,
        "layers": _POSITIVE_INT_BOUNDS,
    },
    "StrictGSFEPathParams": {
        "plane_hkl": _VEC3_NONZERO_BOUNDS,
        "slip_uvw": _VEC3_NONZERO_BOUNDS,
        "displacement_range": _TRIPLET_BOUNDS,
    },
    "InsertDefectParams": {
        "insert_count": _POSITIVE_INT_BOUNDS,
        "structure_count": _POSITIVE_INT_BOUNDS,
        "min_distance": _NON_NEGATIVE_BOUNDS,
        "max_attempts": _POSITIVE_INT_BOUNDS,
    },
    "CrystalPrototypeBuilderParams": {
        "a_range": _POSITIVE_TRIPLET_BOUNDS,
        "covera": _POSITIVE_FLOAT_BOUNDS,
        "max_outputs": _POSITIVE_INT_BOUNDS,
    },
    "OrderedAlloyPrototypeParams": {
        "a_range": _POSITIVE_TRIPLET_BOUNDS,
        "covera": _POSITIVE_FLOAT_BOUNDS,
        "max_outputs": _POSITIVE_INT_BOUNDS,
    },
    "CompositionSweepParams": {
        "step": _POSITIVE_FLOAT_BOUNDS,
        "n_points": _POSITIVE_INT_BOUNDS,
        "min_fraction": _UNIT_INTERVAL_BOUNDS,
        "max_outputs": _POSITIVE_INT_BOUNDS,
    },
    "CompositionGradientParams": {
        "bins": {"min": 2},
        "samples": _POSITIVE_INT_BOUNDS,
    },
    "RandomOccupancyParams": {
        "samples": _POSITIVE_INT_BOUNDS,
    },
    "FiniteCellAlloyOccupancyParams": {
        "arrangements_per_composition": _POSITIVE_INT_BOUNDS,
        "max_outputs": _POSITIVE_INT_BOUNDS,
    },
    "InterfaceLayerMixParams": {
        "layer_tolerance": _POSITIVE_FLOAT_BOUNDS,
        "left_layers": _POSITIVE_INT_BOUNDS,
        "right_layers": _POSITIVE_INT_BOUNDS,
        "concentration": _UNIT_INTERVAL_BOUNDS,
        "num_structures": _POSITIVE_INT_BOUNDS,
    },
    "MagneticOrderParams": {
        "axis": _VEC3_NONZERO_BOUNDS,
        "pm_count": _POSITIVE_INT_BOUNDS,
        "max_outputs": _POSITIVE_INT_BOUNDS,
    },
    "MagneticMomentRotationParams": {
        "max_angle": _NON_NEGATIVE_BOUNDS,
        "num_structures": _POSITIVE_INT_BOUNDS,
        "axis": _VEC3_NONZERO_BOUNDS,
        "magnitude_factor": {
            "kind": "pair",
            "length": 2,
            "ordered": True,
            "low_min": 0.0,
        },
    },
    "SetMagneticMomentsParams": {
        "axis": _VEC3_NONZERO_BOUNDS,
    },
    "SpinSpiralParams": {
        "axis": _VEC3_NONZERO_BOUNDS,
        "period_range": _TRIPLET_BOUNDS,
        "angle_gradient_range": _TRIPLET_BOUNDS,
        "phase_range": _TRIPLET_BOUNDS,
        "mz": _TRIPLET_BOUNDS,
        "layer_tolerance": _POSITIVE_FLOAT_BOUNDS,
        "max_outputs": _POSITIVE_INT_BOUNDS,
    },
    "SmallAngleSpinTiltParams": {
        "pair_shell": _POSITIVE_INT_BOUNDS,
        "pair_shell_tolerance": _NON_NEGATIVE_BOUNDS,
        "axis": _VEC3_NONZERO_BOUNDS,
        "reference_direction": _VEC3_NONZERO_BOUNDS,
        "max_outputs": _POSITIVE_INT_BOUNDS,
    },
    "SpinDisorderParams": {
        "samples_per_fraction": _POSITIVE_INT_BOUNDS,
        "axis": _VEC3_NONZERO_BOUNDS,
        "max_outputs": _POSITIVE_INT_BOUNDS,
    },
    "CorrelatedRandomSpinParams": {
        "correlation_length": _POSITIVE_FLOAT_BOUNDS,
        "samples": _POSITIVE_INT_BOUNDS,
        "max_atoms_for_full": _POSITIVE_INT_BOUNDS,
        "axis": _VEC3_NONZERO_BOUNDS,
    },
    "FoldedHelixParams": {
        "layer_axis": _VEC3_NONZERO_BOUNDS,
        "plane_normal": _VEC3_NONZERO_BOUNDS,
        "layer_tolerance": _POSITIVE_FLOAT_BOUNDS,
        "half_period_layers": {
            "kind": "triplet",
            "length": 3,
            "ordered": True,
            "start_min": 1,
            "step_gt": 0,
        },
        "angle_step_range": _TRIPLET_BOUNDS,
        "phase_range": _TRIPLET_BOUNDS,
        "max_outputs": _POSITIVE_INT_BOUNDS,
    },
    "LocalSolvationParams": {
        "structures": _POSITIVE_INT_BOUNDS,
        "solvent_count": _POSITIVE_INT_BOUNDS,
        "shell": {
            "kind": "pair",
            "length": 2,
            "ordered": True,
            "low_min": 0.0,
        },
        "min_distance": _NON_NEGATIVE_BOUNDS,
        "collision_scale": _NON_NEGATIVE_BOUNDS,
        "max_attempts": _POSITIVE_INT_BOUNDS,
    },
    "SolventBoxFillParams": {
        "structures": _POSITIVE_INT_BOUNDS,
        "solvent_count": _POSITIVE_INT_BOUNDS,
        "density": _POSITIVE_FLOAT_BOUNDS,
        "min_distance": _NON_NEGATIVE_BOUNDS,
        "collision_scale": _NON_NEGATIVE_BOUNDS,
        "max_attempts_per_solvent": _POSITIVE_INT_BOUNDS,
    },
    "LayerCopyParams": {
        "layers": _POSITIVE_INT_BOUNDS,
        "extra_vacuum": _NON_NEGATIVE_BOUNDS,
        "max_output_atoms": _POSITIVE_INT_BOUNDS,
    },
    "VibrationModePerturbParams": {
        "amplitude": _NON_NEGATIVE_BOUNDS,
        "modes_per_sample": _POSITIVE_INT_BOUNDS,
        "max_num": _POSITIVE_INT_BOUNDS,
    },
    "GroupLabelParams": {
        "layer_tolerance": _POSITIVE_FLOAT_BOUNDS,
    },
    "OrganicMolConfigPBCParams": {
        "perturb_per_frame": _POSITIVE_INT_BOUNDS,
        "torsion_range_deg": {
            "kind": "pair",
            "length": 2,
            "ordered": True,
        },
        "max_torsions_per_conf": _POSITIVE_INT_BOUNDS,
        "gaussian_sigma": _NON_NEGATIVE_BOUNDS,
        "bond_detect_factor": _POSITIVE_FLOAT_BOUNDS,
        "max_retries": _POSITIVE_INT_BOUNDS,
    },
    "RandomPackingParams": {
        "structures": _POSITIVE_INT_BOUNDS,
        "min_distance": _NON_NEGATIVE_BOUNDS,
        "max_attempts_per_atom": _POSITIVE_INT_BOUNDS,
        "max_generated_atoms": _POSITIVE_INT_BOUNDS,
    },
    "LocalMagneticResponseParams": {
        "max_outputs": _POSITIVE_INT_BOUNDS,
    },
    "TextureMagneticResponseParams": {
        "max_outputs": _POSITIVE_INT_BOUNDS,
    },
    "MagnetoelasticResponseParams": {
        "max_outputs": _POSITIVE_INT_BOUNDS,
    },
}

#: Read-only static choice hints for fields that also accept open patterns
#: beyond a closed ``typing.Literal[...]`` set (closed sets live on the
#: ``Params`` dataclass ``Literal`` annotations as the single source of truth).
_PARAMS_CHOICES_METADATA: dict[str, dict[str, tuple[Any, ...]]] = {
    "CellStrainParams": {
        "axes": ("isotropic", "uniaxial", "biaxial", "triaxial"),
    },
}


def get_params_bounds_metadata(params_type: type | str) -> dict[str, dict[str, Any]]:
    """Return read-only static bound constraints for ``params_type``."""
    name = params_type if isinstance(params_type, str) else params_type.__name__
    raw = _PARAMS_BOUNDS_METADATA.get(name, {})
    return {
        field_name: {
            key: list(val) if isinstance(val, (list, tuple)) else val
            for key, val in constraint.items()
        }
        for field_name, constraint in raw.items()
    }


def get_params_choices_metadata(params_type: type | str) -> dict[str, tuple[Any, ...]]:
    """Return static choice constraints from ``Literal`` annotations and open-mode hints."""
    name = params_type if isinstance(params_type, str) else params_type.__name__
    choices: dict[str, tuple[Any, ...]] = {}
    if isinstance(params_type, type) and is_dataclass(params_type):
        hints = _type_hints(params_type)
        for dc_field in fields(params_type):
            extracted = extract_literal_choices(hints.get(dc_field.name, dc_field.type))
            if extracted is not None:
                choices[dc_field.name] = extracted
    for field_name, options in _PARAMS_CHOICES_METADATA.get(name, {}).items():
        choices.setdefault(field_name, options)
    return choices


def _is_homogeneous_sequence(hint: Any) -> bool:
    """Report whether the annotation is a ``Sequence`` rather than a fixed tuple."""
    origin = typing.get_origin(hint)
    return origin in (collections.abc.Sequence, collections.abc.MutableSequence)


def _is_union(hint: Any) -> bool:
    """Report whether the annotation is ``Union[...]`` or PEP 604 ``X | Y``."""
    return typing.get_origin(hint) in (typing.Union, types.UnionType)


def _shape_of(hint: Any) -> str:
    """Classify a container annotation as ``list``, ``tuple``, ``dict``, or ``scalar``."""
    origin = typing.get_origin(hint)
    if origin is list:
        return "list"
    if origin is tuple or origin in (collections.abc.Sequence, collections.abc.MutableSequence):
        return "tuple"
    if origin in _MAPPING_ORIGINS:
        return "dict"
    if hint is list:
        return "list"
    if hint is tuple:
        return "tuple"
    if hint is dict:
        return "dict"
    return "scalar"


def _shape_of_value(value: Any) -> str:
    """Classify a JSON value the same way :func:`_shape_of` classifies hints."""
    if isinstance(value, list):
        return "list"
    if isinstance(value, tuple):
        return "tuple"
    if isinstance(value, dict):
        return "dict"
    return "scalar"
