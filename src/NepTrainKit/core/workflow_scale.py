"""Pure-Python scientific workflow output-scale estimator and JSON parser.

This module is 100% pure Python with zero PySide6 / UI dependencies. It
provides:

1. Static, conservative per-stage and total output structure count estimation
   (:func:`estimate_workflow_output_scale`) to detect supercell expansion and
   serial combinatorial explosion before running a Make Dataset workflow.
2. Pure JSON / Markdown fenced-JSON workflow extraction and validation preview
   (:func:`extract_workflow_json`, :func:`preview_workflow_proposal`) shared
   by headless validation tooling and the read-only MCP server.
"""

from __future__ import annotations

import copy
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib import import_module
from typing import Any

from NepTrainKit.core.cards.params import migrate_card_params, params_from_dict
from NepTrainKit.core.workflow import (
    CARD_REGISTRY,
    CardSpec,
    CardStage,
    WorkflowPlan,
    WorkflowValidationResult,
    validate_workflow,
)

__all__ = [
    "DEFAULT_HARD_LIMIT_OUTPUTS",
    "DEFAULT_MAX_RECOMMENDED_OUTPUTS",
    "DEFAULT_MEDIUM_OUTPUT_THRESHOLD",
    "HARD_CAP_RECOMMENDED_OUTPUTS",
    "WORKFLOW_SCHEMA_VERSION",
    "StageScaleEstimate",
    "WorkflowProposalPreview",
    "WorkflowScaleEstimate",
    "estimate_workflow_output_scale",
    "extract_workflow_json",
    "preview_workflow_proposal",
]

WORKFLOW_SCHEMA_VERSION = 2

DEFAULT_MEDIUM_OUTPUT_THRESHOLD = 1_000
DEFAULT_MAX_RECOMMENDED_OUTPUTS = 5_000
HARD_CAP_RECOMMENDED_OUTPUTS = 50_000
DEFAULT_HARD_LIMIT_OUTPUTS = HARD_CAP_RECOMMENDED_OUTPUTS

_SUPERCELL_MEDIUM_FACTOR = 64
_SUPERCELL_HIGH_FACTOR = 125
_SUPERCELL_MEDIUM_MAX_ATOMS = 500
_SUPERCELL_HIGH_MAX_ATOMS = 1_500
_SUPERCELL_LARGE_TARGET_CELL = 35.0
_SUPERCELL_ENUMERATE_HARD_CAP = 1_000

_FENCED_BLOCK_RE = re.compile(
    r"```([A-Za-z0-9_+-]*)[ \t]*\r?\n(.*?)```",
    re.DOTALL,
)


@dataclass(frozen=True)
class StageScaleEstimate:
    """Static conservative input/output structure count estimate for one stage."""

    index: int
    card_class: str
    kind: str
    input_min: int
    input_max: int
    output_min: int
    output_max: int
    multiplier_min: float
    multiplier_max: float
    exact: bool = True
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "card_class": self.card_class,
            "kind": self.kind,
            "input_min": self.input_min,
            "input_max": self.input_max,
            "output_min": self.output_min,
            "output_max": self.output_max,
            "multiplier_min": self.multiplier_min,
            "multiplier_max": self.multiplier_max,
            "exact": self.exact,
            "note": self.note,
        }


@dataclass(frozen=True)
class WorkflowScaleEstimate:
    """Static conservative scale and combinatorial explosion assessment."""

    input_count: int
    stages: tuple[StageScaleEstimate, ...]
    final_min: int
    final_max: int
    peak_min: int
    peak_max: int
    total_generated_min: int
    total_generated_max: int
    risk_level: str
    supercell_expansion_factor: int = 1
    warnings: tuple[str, ...] = ()
    max_recommended_outputs: int = DEFAULT_MAX_RECOMMENDED_OUTPUTS
    hard_limit_outputs: int = HARD_CAP_RECOMMENDED_OUTPUTS

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_count": self.input_count,
            "stages": [stage.to_dict() for stage in self.stages],
            "final_min": self.final_min,
            "final_max": self.final_max,
            "peak_min": self.peak_min,
            "peak_max": self.peak_max,
            "total_generated_min": self.total_generated_min,
            "total_generated_max": self.total_generated_max,
            "risk_level": self.risk_level,
            "supercell_expansion_factor": self.supercell_expansion_factor,
            "warnings": list(self.warnings),
            "max_recommended_outputs": self.max_recommended_outputs,
            "hard_limit_outputs": self.hard_limit_outputs,
        }


@dataclass(frozen=True)
class WorkflowProposalPreview:
    """Validation, scale preview, and normalized schema-2 document for workflow text."""

    valid: bool
    extracted_document: dict[str, Any] | None = None
    normalized_document: dict[str, Any] | None = None
    validation: WorkflowValidationResult | None = None
    scale_estimate: WorkflowScaleEstimate | None = None
    requires_input: bool | None = None
    stages: tuple[CardStage, ...] = ()
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    preview_text: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "requires_input": self.requires_input,
            "stages": [
                {
                    "index": stage.index,
                    "card_class": stage.card_class,
                    "label": stage.label,
                    "kind": stage.kind,
                    "enabled": stage.enabled,
                }
                for stage in self.stages
            ],
            "scale_estimate": (
                self.scale_estimate.to_dict() if self.scale_estimate is not None else None
            ),
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "normalized_document": self.normalized_document,
            "preview_text": self.preview_text,
        }


def _try_parse_json(text: str) -> tuple[Any, json.JSONDecodeError | None]:
    try:
        return json.loads(text), None
    except json.JSONDecodeError as exc:
        return None, exc


def _is_workflow_like_dict(obj: Any) -> bool:
    return isinstance(obj, dict) and ("cards" in obj or "workflow" in obj)


def extract_workflow_json(text: str) -> dict[str, Any]:
    """Extract a workflow JSON object from raw JSON text or Markdown blocks.

    Supports:
    - Markdown fenced code blocks (```` ```json ... ``` ```` or ```` ``` ... ``` ````)
    - Pure JSON text
    - Prose containing an inline JSON object

    Raises
    ------
    ValueError
        If no JSON object is located or the parsed JSON root is not an object.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Empty workflow text; supply a workflow JSON object.")

    raw = text.lstrip("\ufeff").strip()

    # 1. Inspect fenced code blocks first (json-tagged blocks prioritized).
    json_blocks: list[str] = []
    other_blocks: list[str] = []
    for match in _FENCED_BLOCK_RE.finditer(raw):
        lang = (match.group(1) or "").strip().lower()
        body = match.group(2).strip()
        if not body:
            continue
        if lang in {"json", "json5", "jsonc"}:
            json_blocks.append(body)
        else:
            other_blocks.append(body)

    first_json_error: json.JSONDecodeError | None = None
    non_dict_type: str | None = None

    def scan_blocks(blocks: Sequence[str]) -> dict[str, Any] | None:
        nonlocal first_json_error, non_dict_type
        workflow_dicts: list[dict[str, Any]] = []
        any_dicts: list[dict[str, Any]] = []
        for body in blocks:
            parsed, err = _try_parse_json(body)
            if err is not None:
                if first_json_error is None:
                    first_json_error = err
                continue
            if isinstance(parsed, dict):
                any_dicts.append(parsed)
                if _is_workflow_like_dict(parsed):
                    workflow_dicts.append(parsed)
            elif non_dict_type is None:
                non_dict_type = type(parsed).__name__
        if workflow_dicts:
            return workflow_dicts[-1]
        if any_dicts:
            return any_dicts[-1]
        return None

    picked = scan_blocks(json_blocks)
    if picked is not None:
        return picked

    picked = scan_blocks(other_blocks)
    if picked is not None:
        return picked

    # 2. Try parsing the entire text directly as JSON.
    if raw.startswith("{") or raw.startswith("[") or raw.startswith('"'):
        parsed, err = _try_parse_json(raw)
        if err is None:
            if isinstance(parsed, dict):
                return parsed
            raise ValueError(
                f"Workflow JSON root takes a JSON object, got {type(parsed).__name__}."
            )
        if first_json_error is None:
            first_json_error = err

    # 3. Fallback: scan balanced JSON objects embedded in prose using raw_decode.
    decoder = json.JSONDecoder()
    workflow_candidates: list[dict[str, Any]] = []
    dict_candidates: list[dict[str, Any]] = []
    idx = 0
    length = len(raw)
    while idx < length:
        brace_pos = raw.find("{", idx)
        if brace_pos < 0:
            break
        try:
            obj, end_pos = decoder.raw_decode(raw, brace_pos)
        except json.JSONDecodeError as exc:
            if first_json_error is None:
                first_json_error = exc
            idx = brace_pos + 1
            continue
        if isinstance(obj, dict):
            dict_candidates.append(obj)
            if _is_workflow_like_dict(obj):
                workflow_candidates.append(obj)
        idx = max(end_pos, brace_pos + 1)

    if workflow_candidates:
        return workflow_candidates[-1]
    if dict_candidates:
        return dict_candidates[-1]

    if non_dict_type is not None:
        raise ValueError(
            f"Workflow JSON root takes a JSON object, got {non_dict_type}."
        )
    if first_json_error is not None:
        raise ValueError(
            f"Malformed workflow JSON at line {first_json_error.lineno}, "
            f"column {first_json_error.colno}: {first_json_error.msg}"
        )
    raise ValueError("No workflow JSON object located in the supplied text.")


def _triplet_count(values: Any) -> int:
    try:
        start, stop, step = float(values[0]), float(values[1]), float(values[2])
    except (TypeError, ValueError, IndexError):
        return 1
    if not (math.isfinite(start) and math.isfinite(stop) and math.isfinite(step)) or step <= 0:
        return 1
    if stop < start:
        start, stop = stop, start
    return max(1, int(math.floor((stop - start) / step + 0.5)) + 1)


def _triplet_contains_zero(values: Any) -> bool:
    try:
        start, stop, step = float(values[0]), float(values[1]), float(values[2])
    except (TypeError, ValueError, IndexError):
        return False
    if step <= 0 or not (math.isfinite(start) and math.isfinite(stop) and math.isfinite(step)):
        return False
    if stop < start:
        start, stop = stop, start
    if start > 1e-9 or stop < -1e-9:
        return False
    steps_to_zero = round((0.0 - start) / step)
    candidate = start + steps_to_zero * step
    return abs(candidate) <= max(1e-8, step * 1e-6) and start - 1e-8 <= candidate <= stop + 1e-8


def _csv_item_count(raw: Any) -> int:
    text = str(raw or "").strip()
    if not text:
        return 0
    return len([tok for tok in re.split(r"[,;\s]+", text) if tok])


def _load_card_params_instance(spec: CardSpec) -> Any:
    _, _, params_module, params_name, _ = CARD_REGISTRY[spec.card_class]
    params_type = getattr(import_module(params_module), params_name)
    return params_from_dict(params_type, spec.params)


def _estimate_leaf_card(
    spec: CardSpec,
    in_min: int,
    in_max: int,
) -> tuple[int, int, float, float, bool, str, int, list[str]]:
    """Return (out_min, out_max, mult_min, mult_max, exact, note, supercell_factor, warnings)."""
    card = spec.card_class
    params = _load_card_params_instance(spec)
    warnings: list[str] = []
    sc_factor = 1

    # Generator cards ignore incoming structures.
    if spec.kind == "generator":
        if card in {"CrystalPrototypeBuilderCard", "OrderedAlloyPrototypeCard"}:
            raw_count = _triplet_count(params.a_range)
            count = min(raw_count, int(params.max_outputs))
            note = f"generator ({count} structure(s), ignores upstream input)"
            return count, count, float(count), float(count), True, note, 1, warnings
        return 1, 1, 1.0, 1.0, False, "generator", 1, warnings

    # Dataset filter cards act on the entire pool.
    if spec.kind == "dataset":
        if card == "GeometryFilterCard":
            note = "filters invalid/close-contact structures (keeps up to 100%)"
            return 0, in_max, 0.0, 1.0, False, note, 1, warnings
        if card == "FPSFilterDataCard":
            n_samples = int(params.n_samples)
            out_min = min(in_min, n_samples)
            out_max = min(in_max, n_samples)
            mult_max = (out_max / in_max) if in_max > 0 else 0.0
            mult_min = (out_min / in_min) if in_min > 0 else 0.0
            note = f"downsamples pool to <= {n_samples} structures"
            return out_min, out_max, mult_min, mult_max, False, note, 1, warnings
        return 0, in_max, 0.0, 1.0, False, "dataset operation", 1, warnings

    # Structure-level operations (per-input multipliers).
    mult_min = 1
    mult_max = 1
    exact = True
    note = ""

    if card == "SuperCellCard":
        mode = str(params.mode)
        output_mode = str(params.output_mode)
        fixed_flags = tuple(bool(x) for x in params.fixed_axis_flags)
        fixed_scale = tuple(int(x) for x in params.fixed_axis_scale)
        if mode == "scale":
            eff = tuple(
                fixed_scale[i] if fixed_flags[i] else max(1, int(params.super_scale[i]))
                for i in range(3)
            )
            sc_factor = eff[0] * eff[1] * eff[2]
            if sc_factor >= _SUPERCELL_MEDIUM_FACTOR:
                warnings.append(
                    f"SuperCellCard expands each structure by {sc_factor}x atoms/volume "
                    f"({eff[0]}x{eff[1]}x{eff[2]}); verify DFT atom-count budget."
                )
            if output_mode == "single":
                mult_min = mult_max = 1
                note = f"single supercell ({eff[0]}x{eff[1]}x{eff[2]}, {sc_factor}x volume)"
            else:
                enum_count = math.prod(1 if fixed_flags[i] else eff[i] for i in range(3))
                mult_min = mult_max = enum_count
                note = f"enumerate supercells ({enum_count} outputs/input)"
                warnings.append(
                    f"SuperCellCard uses output_mode='enumerate' ({enum_count} outputs/input); "
                    "prefer output_mode='single' unless intentionally scanning cell sizes."
                )
                if enum_count > _SUPERCELL_ENUMERATE_HARD_CAP:
                    warnings.append(
                        f"SuperCellCard enumerate count ({enum_count}) exceeds runtime cap "
                        f"({_SUPERCELL_ENUMERATE_HARD_CAP}) and will fail at runtime."
                    )
        elif mode == "cell":
            max_len = max(float(v) for v in params.target_cell)
            if max_len >= _SUPERCELL_LARGE_TARGET_CELL:
                warnings.append(
                    f"SuperCellCard target_cell reaches {max_len:g} Å; verify supercell atom count."
                )
            if output_mode == "single":
                mult_min = mult_max = 1
                note = f"single supercell to target_cell={list(params.target_cell)} Å"
            else:
                mult_min, mult_max, exact = 1, 125, False
                note = "enumerate supercells by target_cell (depends on seed lattice)"
                warnings.append(
                    "SuperCellCard uses output_mode='enumerate' in cell mode; output count depends "
                    "on seed lattice lengths and may multiply downstream stages."
                )
        else:  # max_atoms
            max_atoms = int(params.max_atoms)
            if max_atoms >= _SUPERCELL_MEDIUM_MAX_ATOMS:
                warnings.append(
                    f"SuperCellCard max_atoms={max_atoms} may create very large supercells."
                )
            if output_mode == "single":
                mult_min = mult_max = 1
                note = f"single supercell <= {max_atoms} atoms"
            else:
                mult_min, mult_max, exact = 1, min(max_atoms, _SUPERCELL_ENUMERATE_HARD_CAP), False
                note = f"enumerate supercells <= {max_atoms} atoms (depends on seed size)"
                warnings.append(
                    "SuperCellCard uses output_mode='enumerate' in max_atoms mode; "
                    "prefer output_mode='single' to avoid multiplying downstream stages."
                )

    elif card == "CellStrainCard":
        axes = str(params.axes).strip()
        nx = _triplet_count(params.x_range)
        ny = _triplet_count(params.y_range)
        nz = _triplet_count(params.z_range)
        if axes == "isotropic":
            count = nx
        elif axes == "uniaxial":
            zero_paths = sum(
                1 for r in (params.x_range, params.y_range, params.z_range) if _triplet_contains_zero(r)
            )
            count = nx + ny + nz - max(0, zero_paths - 1)
        elif axes == "biaxial":
            hz = [_triplet_contains_zero(r) for r in (params.x_range, params.y_range, params.z_range)]
            count = nx * ny + nx * nz + ny * nz
            if hz[1] and hz[2]:
                count -= nx
            if hz[0] and hz[2]:
                count -= ny
            if hz[0] and hz[1]:
                count -= nz
            if all(hz):
                count += 1
        elif axes == "triaxial":
            count = nx * ny * nz
        else:
            custom = axes.upper()
            lens = {"X": nx, "Y": ny, "Z": nz}
            count = math.prod(lens.get(ch, 1) for ch in custom)
        mult_min = mult_max = max(1, count)
        note = f"axes={axes}, {count}/input"

    elif card == "BainPathCard":
        n_ca = _triplet_count(params.ca_range)
        n_vol = _triplet_count(params.volume_scale_range) if params.mode == "scale_volume" else 1
        mult_min = mult_max = n_ca * n_vol
        note = f"{n_ca} c/a x {n_vol} vol = {mult_max}/input"

    elif card == "ShearMatrixCard":
        count = (
            _triplet_count(params.xy_range)
            * _triplet_count(params.yz_range)
            * _triplet_count(params.xz_range)
        )
        mult_min = mult_max = count
        note = f"shear grid ({count}/input)"

    elif card == "ShearAngleCard":
        count = (
            _triplet_count(params.alpha_range)
            * _triplet_count(params.beta_range)
            * _triplet_count(params.gamma_range)
        )
        mult_min = mult_max = count
        note = f"angle grid ({count}/input)"

    elif card in {"PerturbCard", "CellScalingCard", "VibrationModePerturbCard"}:
        count = int(params.max_num)
        mult_min = mult_max = count
        note = f"{count}/input"

    elif card in {"VacancyDefectCard", "RandomVacancyCard", "RandomDopingCard"}:
        cap = int(params.max_structures)
        mult_min = 1 if cap > 1 else cap
        mult_max = cap
        exact = cap == 1
        note = f"up to {cap}/input"

    elif card == "InsertDefectCard":
        count = int(params.structure_count)
        mult_min, mult_max, exact = min(1, count), count, False
        note = f"up to {count}/input"

    elif card == "RandomSlabCard":
        raw = (
            len(params.hkl_list)
            * _triplet_count(params.layer_range)
            * _triplet_count(params.vacuum_range)
        )
        capped = min(raw, int(params.max_outputs))
        mult_min, mult_max, exact = min(1, capped), capped, False
        note = f"up to {capped}/input ({len(params.hkl_list)} hkl planes)"

    elif card == "StackingFaultCard":
        count = _triplet_count(params.step)
        mult_min = mult_max = count
        note = f"{count} slip points/input"

    elif card == "StrictGSFEPathCard":
        count = _triplet_count(params.displacement_range)
        mult_min = mult_max = count
        note = f"{count} GSFE points/input"

    elif card in {"LayerCopyCard", "GroupLabelCard", "ConditionalReplaceCard", "SetMagneticMomentsCard"}:
        mult_min = mult_max = 1
        note = "1/input"

    elif card == "CompositionGradientCard":
        count = int(params.samples)
        mult_min = mult_max = count
        note = f"{count}/input"

    elif card == "CompositionSweepCard":
        cap = int(params.max_outputs)
        if str(params.method).lower() == "random":
            cap = min(cap, int(params.n_points))
        mult_min, mult_max, exact = 1, cap, False
        note = f"up to {cap} compositions/input"

    elif card == "RandomOccupancyCard":
        count = int(params.samples)
        mult_min = mult_max = count
        note = f"{count}/input"

    elif card == "FiniteCellAlloyOccupancyCard":
        cap = int(params.max_outputs)
        mult_min, mult_max, exact = 1, cap, False
        note = f"up to {cap}/input"

    elif card == "InterfaceLayerMixCard":
        count = int(params.num_structures)
        mult_min, mult_max, exact = min(1, count), count, False
        note = f"up to {count}/input"

    elif card == "OrganicMolConfigPBCCard":
        count = int(params.perturb_per_frame)
        mult_min, mult_max, exact = min(1, count), count, False
        note = f"up to {count} conformers/input"

    elif card in {"RandomPackingCard", "LocalSolvationCard", "SolventBoxFillCard"}:
        count = int(params.structures)
        mult_min, mult_max, exact = min(1, count), count, False
        note = f"up to {count}/input"

    elif card == "MagneticOrderCard":
        raw_count = (
            (1 if params.gen_fm else 0)
            + (1 if params.gen_afm else 0)
            + (int(params.pm_count) if params.gen_pm else 0)
        )
        capped = min(max(raw_count, 0), int(params.max_outputs))
        mult_min = min(1, capped) if params.gen_afm else capped
        mult_max = capped
        exact = not bool(params.gen_afm)
        note = f"{capped} magnetic states/input"

    elif card == "MagneticMomentRotationCard":
        count = int(params.num_structures)
        mult_min = mult_max = count
        note = f"{count}/input"

    elif card == "CorrelatedRandomSpinCard":
        count = int(params.samples)
        mult_min = mult_max = count
        note = f"{count}/input"

    elif card == "SpinDisorderCard":
        n_frac = max(1, _csv_item_count(params.fractions))
        raw_count = n_frac * int(params.samples_per_fraction)
        capped = min(raw_count, int(params.max_outputs))
        mult_min, mult_max, exact = min(1, capped), capped, False
        note = f"up to {capped}/input"

    elif card == "SpinSpiralCard":
        if "gradient" in str(params.spiral_parameter_mode).lower():
            n_primary = _triplet_count(params.angle_gradient_range)
        else:
            n_primary = _triplet_count(params.period_range)
        n_phase = _triplet_count(params.phase_range)
        n_mz = _triplet_count(params.mz)
        n_chir = 2 if str(params.chirality).lower() == "both" else 1
        capped = min(n_primary * n_phase * n_mz * n_chir, int(params.max_outputs))
        mult_min, mult_max, exact = min(1, capped), capped, False
        note = f"up to {capped}/input"

    elif card == "FoldedHelixCard":
        n_hp = (
            1
            if "auto" in str(params.half_period_mode).lower()
            else _triplet_count(params.half_period_layers)
        )
        n_ang = _triplet_count(params.angle_step_range)
        n_phase = _triplet_count(params.phase_range)
        capped = min(n_hp * n_ang * n_phase, int(params.max_outputs))
        mult_min, mult_max, exact = min(1, capped), capped, False
        note = f"up to {capped}/input"

    elif card == "SmallAngleSpinTiltCard":
        n_angles = max(1, _csv_item_count(params.angle_list))
        signs = 2 if "both" in str(params.tilt_signs).lower() else 1
        ref = 1 if params.include_reference else 0
        capped = min(n_angles * signs + ref, int(params.max_outputs))
        mult_min, mult_max, exact = min(1, capped), capped, False
        note = f"up to {capped}/input"

    elif card == "LocalMagneticResponseCard":
        if "scale" in str(params.response_kind).lower():
            n_scan = max(1, _csv_item_count(params.moment_scale_scan))
        else:
            n_scan = max(1, _csv_item_count(params.coordinate_scan_deg))
        capped = min(n_scan, int(params.max_outputs))
        mult_min, mult_max, exact = min(1, capped), capped, False
        note = f"up to {capped}/input"

    elif card == "SOCTextureResponseCard":
        n_scan = max(1, _csv_item_count(params.coordinate_scan))
        tr = 2 if params.include_time_reversal else 1
        capped = min(n_scan * tr, int(params.max_outputs))
        mult_min, mult_max, exact = min(1, capped), capped, False
        note = f"up to {capped}/input"

    elif card == "MagnetoelasticResponseCard":
        n_struct = max(1, _csv_item_count(params.structural_scan))
        n_spin = max(1, _csv_item_count(params.spin_scan_deg))
        capped = min(n_struct * n_spin, int(params.max_outputs))
        mult_min, mult_max, exact = min(1, capped), capped, False
        note = f"up to {capped}/input"

    else:
        exact = False
        note = "estimated ~1/input"

    out_min = in_min * mult_min
    out_max = in_max * mult_max
    return (
        out_min,
        out_max,
        float(mult_min),
        float(mult_max),
        exact,
        note,
        sc_factor,
        warnings,
    )


def estimate_workflow_output_scale(
    plan: WorkflowPlan,
    *,
    input_count: int = 1,
    max_recommended_outputs: int = DEFAULT_MAX_RECOMMENDED_OUTPUTS,
    hard_limit_outputs: int = HARD_CAP_RECOMMENDED_OUTPUTS,
) -> WorkflowScaleEstimate:
    """Conservatively estimate per-stage and total output structure scale.

    Detects supercell atom-count expansion as well as serial combinatorial
    explosion across chained cards, classifying overall risk as ``low``,
    ``medium``, ``high``, or ``blocked``.
    """
    if input_count < 0:
        raise ValueError(f"Negative input_count ({input_count}); supply a non-negative integer.")
    rec_limit = max(1, int(max_recommended_outputs))
    hard_limit = max(rec_limit, int(hard_limit_outputs))

    stage_estimates: list[StageScaleEstimate] = []
    warnings: list[str] = []
    peak_min = 0
    peak_max = 0
    total_gen_min = 0
    total_gen_max = 0
    max_sc_factor = 1
    max_sc_atoms = 0
    serial_chains: list[list[tuple[str, float]]] = []
    top_serial_multipliers: list[tuple[str, float]] = []

    def record_stage(
        spec: CardSpec,
        in_min: int,
        in_max: int,
        out_min: int,
        out_max: int,
        mult_min: float,
        mult_max: float,
        exact: bool,
        note: str,
    ) -> None:
        nonlocal peak_min, peak_max
        stage_estimates.append(
            StageScaleEstimate(
                index=len(stage_estimates) + 1,
                card_class=spec.card_class,
                kind=spec.kind,
                input_min=in_min,
                input_max=in_max,
                output_min=out_min,
                output_max=out_max,
                multiplier_min=round(mult_min, 3),
                multiplier_max=round(mult_max, 3),
                exact=exact,
                note=note,
            )
        )
        peak_min = max(peak_min, out_min)
        peak_max = max(peak_max, out_max)

    def walk_spec(
        spec: CardSpec,
        in_min: int,
        in_max: int,
        *,
        serial_bucket: list[tuple[str, float]] | None = None,
    ) -> tuple[int, int]:
        nonlocal total_gen_min, total_gen_max, max_sc_factor, max_sc_atoms, peak_min, peak_max
        if not spec.enabled:
            return in_min, in_max

        if spec.card_class == "CardGroup":
            sum_min = 0
            sum_max = 0
            all_exact = True
            for child in spec.children:
                if not child.enabled:
                    continue
                c_min, c_max = walk_spec(child, in_min, in_max, serial_bucket=None)
                sum_min += c_min
                sum_max += c_max
                if stage_estimates and not stage_estimates[-1].exact:
                    all_exact = False
            peak_min = max(peak_min, sum_min)
            peak_max = max(peak_max, sum_max)
            out_min, out_max = sum_min, sum_max
            if spec.filter_card is not None and spec.filter_card.enabled:
                out_min, out_max = walk_spec(
                    spec.filter_card, sum_min, sum_max, serial_bucket=None
                )
                all_exact = False
            m_min = (out_min / in_min) if in_min > 0 else float(out_min)
            m_max = (out_max / in_max) if in_max > 0 else float(out_max)
            record_stage(
                spec,
                in_min,
                in_max,
                out_min,
                out_max,
                m_min,
                m_max,
                all_exact,
                f"parallel merge of {sum(1 for c in spec.children if c.enabled)} child card(s)",
            )
            return out_min, out_max

        if spec.card_class == "WorkflowFork":
            branch_min_sum = 0
            branch_max_sum = 0
            all_exact = True
            for branch in spec.branches:
                enabled_children = [c for c in branch if c.enabled]
                if not enabled_children:
                    continue
                b_min, b_max = in_min, in_max
                branch_serial: list[tuple[str, float]] = []
                for child in enabled_children:
                    b_min, b_max = walk_spec(child, b_min, b_max, serial_bucket=branch_serial)
                    if stage_estimates and not stage_estimates[-1].exact:
                        all_exact = False
                if len(branch_serial) >= 2:
                    serial_chains.append(branch_serial)
                branch_min_sum += b_min
                branch_max_sum += b_max

            peak_min = max(peak_min, branch_min_sum)
            peak_max = max(peak_max, branch_max_sum)

            if spec.merge_enabled:
                out_min, out_max = branch_min_sum, branch_max_sum
                note = f"merged fork across {len(spec.branches)} branch(es)"
            else:
                out_min, out_max = 0, 0
                note = (
                    f"unmerged terminal fork (combined branch outputs: "
                    f"{branch_min_sum}..{branch_max_sum})"
                )
            m_min = (branch_min_sum / in_min) if in_min > 0 else float(branch_min_sum)
            m_max = (branch_max_sum / in_max) if in_max > 0 else float(branch_max_sum)
            record_stage(
                spec,
                in_min,
                in_max,
                out_min,
                out_max,
                m_min,
                m_max,
                all_exact,
                note,
            )
            return out_min, out_max

        out_min, out_max, m_min, m_max, exact, note, sc_factor, card_warnings = (
            _estimate_leaf_card(spec, in_min, in_max)
        )
        max_sc_factor = max(max_sc_factor, sc_factor)
        if spec.card_class == "SuperCellCard":
            sc_params = _load_card_params_instance(spec)
            if sc_params.mode == "max_atoms":
                max_sc_atoms = max(max_sc_atoms, int(sc_params.max_atoms))
        warnings.extend(card_warnings)
        if serial_bucket is not None and m_max >= 5.0 and spec.kind != "generator":
            serial_bucket.append((spec.card_class, m_max))

        if spec.kind != "dataset":
            total_gen_min += out_min
            total_gen_max += out_max

        eff_in_min = 0 if spec.kind == "generator" else in_min
        eff_in_max = 0 if spec.kind == "generator" else in_max
        record_stage(
            spec,
            eff_in_min,
            eff_in_max,
            out_min,
            out_max,
            m_min,
            m_max,
            exact,
            note,
        )
        return out_min, out_max

    cur_min = int(input_count)
    cur_max = int(input_count)
    for spec in plan.cards:
        if not spec.enabled:
            continue
        cur_min, cur_max = walk_spec(spec, cur_min, cur_max, serial_bucket=top_serial_multipliers)
    if len(top_serial_multipliers) >= 2:
        serial_chains.insert(0, top_serial_multipliers)

    effective_max = max(cur_max, peak_max, total_gen_max)

    # Detect serial combinatorial multiplication specifically.
    if serial_chains and peak_max > rec_limit:
        for chain in serial_chains:
            chain_desc = " -> ".join(f"{name} (~{mult:g}x)" for name, mult in chain)
            warnings.append(
                f"Serial combinatorial explosion detected across {chain_desc}: "
                f"estimated peak reaches {peak_max:,} structures. Consider moving independent "
                "operations into a CardGroup (parallel sum) or lowering per-card counts."
            )

    # Threshold-based scale warnings and risk classification.
    if effective_max > hard_limit:
        risk_level = "blocked"
        warnings.append(
            f"CRITICAL SCALE ALERT: estimated output reaches up to {effective_max:,} structures "
            f"(exceeds hard safety threshold of {hard_limit:,}). Reduce scan grids or serial "
            "multipliers before executing this workflow."
        )
    elif effective_max > rec_limit:
        risk_level = "high"
        warnings.append(
            f"High output scale warning: estimated output reaches up to {effective_max:,} structures "
            f"(exceeds recommended limit of {rec_limit:,}). Consider tightening counts or using CardGroup."
        )
    elif (
        effective_max > DEFAULT_MEDIUM_OUTPUT_THRESHOLD
        or max_sc_factor >= _SUPERCELL_HIGH_FACTOR
        or max_sc_atoms >= _SUPERCELL_HIGH_MAX_ATOMS
    ):
        risk_level = "medium"
        if effective_max > DEFAULT_MEDIUM_OUTPUT_THRESHOLD:
            warnings.append(
                f"Moderate-to-large output scale: up to {effective_max:,} structures estimated."
            )
    elif max_sc_factor >= _SUPERCELL_MEDIUM_FACTOR or max_sc_atoms >= _SUPERCELL_MEDIUM_MAX_ATOMS:
        risk_level = "medium"
    else:
        risk_level = "low"

    # Also catch intermediate peak explosion hidden behind a final FPS filter.
    if peak_max > rec_limit and cur_max < peak_max:
        warnings.append(
            f"Intermediate stage peak ({peak_max:,} structures) is much larger than final output "
            f"({cur_max:,}); upstream stages still materialize all {peak_max:,} structures in memory."
        )

    deduped_warnings = tuple(dict.fromkeys(warnings))
    return WorkflowScaleEstimate(
        input_count=int(input_count),
        stages=tuple(stage_estimates),
        final_min=cur_min,
        final_max=cur_max,
        peak_min=peak_min,
        peak_max=peak_max,
        total_generated_min=total_gen_min,
        total_generated_max=total_gen_max,
        risk_level=risk_level,
        supercell_expansion_factor=max_sc_factor,
        warnings=deduped_warnings,
        max_recommended_outputs=rec_limit,
        hard_limit_outputs=hard_limit,
    )


def _normalize_card_entry_for_schema2(entry: Mapping[str, Any], *, schema: int) -> dict[str, Any]:
    card_class = str(entry["class"])
    if "check_state" in entry:
        enabled = bool(entry["check_state"])
    elif "enabled" in entry:
        enabled = bool(entry["enabled"])
    else:
        enabled = True

    if card_class == "CardGroup":
        children = [
            _normalize_card_entry_for_schema2(child, schema=schema)
            for child in entry.get("card_list", [])
        ]
        raw_filter = entry.get("filter_card")
        filter_card = (
            _normalize_card_entry_for_schema2(raw_filter, schema=schema)
            if isinstance(raw_filter, Mapping)
            else None
        )
        return {
            "class": "CardGroup",
            "check_state": enabled,
            "card_list": children,
            "filter_card": filter_card,
        }

    if card_class == "WorkflowFork":
        if "merge" in entry:
            merge_enabled = bool(entry["merge"])
        elif "merge_enabled" in entry:
            merge_enabled = bool(entry["merge_enabled"])
        else:
            merge_enabled = False
        branches: list[dict[str, Any]] = []
        for idx, branch in enumerate(entry.get("branches", [])):
            branch_id = str(branch.get("id") or chr(ord("A") + idx))
            branch_name = str(branch.get("name") or f"Branch {branch_id}")
            branch_enabled = bool(branch.get("enabled", True))
            branch_cards = [
                _normalize_card_entry_for_schema2(child, schema=schema)
                for child in branch.get("cards", [])
            ]
            branches.append(
                {
                    "id": branch_id,
                    "name": branch_name,
                    "enabled": branch_enabled,
                    "cards": branch_cards,
                }
            )
        return {
            "class": "WorkflowFork",
            "check_state": enabled,
            "merge": merge_enabled,
            "branches": branches,
        }

    _, _, params_module, params_name, _ = CARD_REGISTRY[card_class]
    params_type = getattr(import_module(params_module), params_name)
    migrated_params, _warnings, _was_migrated = migrate_card_params(
        params_type,
        dict(entry),
        card_name=card_class,
        allow_flat_empty=(schema == 1),
    )
    return {
        "class": card_class,
        "check_state": enabled,
        "params": copy.deepcopy(migrated_params),
    }


def _build_normalized_workflow_document(
    extracted_doc: Mapping[str, Any],
    validation: WorkflowValidationResult,
    scale: WorkflowScaleEstimate,
) -> dict[str, Any]:
    workflow_obj = (
        extracted_doc["workflow"]
        if isinstance(extracted_doc.get("workflow"), Mapping)
        else extracted_doc
    )
    schema = validation.schema if validation.schema is not None else WORKFLOW_SCHEMA_VERSION
    software_version = str(workflow_obj.get("software_version") or "")

    existing_meta = (
        workflow_obj.get("metadata")
        if isinstance(workflow_obj.get("metadata"), Mapping)
        else {}
    )
    safe_meta: dict[str, Any] = {}
    for key, val in existing_meta.items():
        if isinstance(val, (str, int, float, bool)) or val is None:
            safe_meta[str(key)] = val
    safe_meta.update(
        {
            "validated": True,
            "estimated_risk": scale.risk_level,
        }
    )

    normalized_cards = [
        _normalize_card_entry_for_schema2(entry, schema=schema)
        for entry in workflow_obj.get("cards", [])
    ]
    return {
        "workflow_schema": WORKFLOW_SCHEMA_VERSION,
        "software_version": software_version,
        "metadata": safe_meta,
        "cards": normalized_cards,
    }


def _format_count_range(lo: int, hi: int, *, exact: bool = True) -> str:
    prefix = "" if exact else "~"
    if lo == hi:
        return f"{prefix}{hi:,}"
    return f"{lo:,}..{hi:,}"


def _format_params_brief(params: Mapping[str, Any], max_items: int = 5) -> str:
    if not params:
        return "(defaults)"
    items: list[str] = []
    for key, value in list(params.items())[:max_items]:
        rendered = json.dumps(value, ensure_ascii=False)
        if len(rendered) > 42:
            rendered = rendered[:39] + "..."
        items.append(f"{key}={rendered}")
    if len(params) > max_items:
        items.append(f"+{len(params) - max_items} more")
    return ", ".join(items)


def _format_plan_tree(specs: Sequence[CardSpec], indent: str = "") -> list[str]:
    lines: list[str] = []
    for idx, spec in enumerate(specs, start=1):
        status = "" if spec.enabled else " [DISABLED]"
        if spec.card_class == "CardGroup":
            lines.append(f"{indent}{idx}. CardGroup (parallel branch & merge){status}")
            lines.extend(_format_plan_tree(spec.children, indent=indent + "   "))
            if spec.filter_card is not None:
                f_status = "" if spec.filter_card.enabled else " [DISABLED]"
                lines.append(
                    f"{indent}   [post-merge filter] {spec.filter_card.card_class}"
                    f"{f_status}: {_format_params_brief(spec.filter_card.params)}"
                )
        elif spec.card_class == "WorkflowFork":
            merge_tag = "merge=True" if spec.merge_enabled else "merge=False (terminal)"
            lines.append(f"{indent}{idx}. WorkflowFork ({merge_tag}){status}")
            for b_idx, branch in enumerate(spec.branches, start=1):
                lines.append(f"{indent}   Branch {b_idx}:")
                lines.extend(_format_plan_tree(branch, indent=indent + "      "))
        else:
            lines.append(
                f"{indent}{idx}. {spec.card_class} ({spec.kind}){status}: "
                f"{_format_params_brief(spec.params)}"
            )
    return lines


def _format_preview_text(
    *,
    valid: bool,
    validation: WorkflowValidationResult | None,
    scale: WorkflowScaleEstimate | None,
    errors: Sequence[str],
    warnings: Sequence[str],
) -> str:
    lines: list[str] = []
    if not valid:
        lines.append(f"Status: FAILED ({len(errors)} error(s))")
        lines.append("")
        lines.append("Validation Errors:")
        for err in errors:
            lines.append(f"  - {err}")
        if warnings:
            lines.append("")
            lines.append("Warnings:")
            for warn in warnings:
                lines.append(f"  - {warn}")
        return "\n".join(lines)

    assert validation is not None and validation.plan is not None and scale is not None
    req_text = (
        "Yes (load seed structure(s) before running)"
        if validation.requires_input
        else "No (starts from generator card)"
    )
    lines.append(f"Status: VALID (workflow_schema={WORKFLOW_SCHEMA_VERSION})")
    lines.append(f"Input Requirement: {req_text}")
    lines.append(
        f"Estimated Scale (for {scale.input_count} input structure(s)): "
        f"final={_format_count_range(scale.final_min, scale.final_max)}, "
        f"peak={_format_count_range(scale.peak_min, scale.peak_max)}, "
        f"risk={scale.risk_level.upper()}"
    )
    if scale.supercell_expansion_factor > 1:
        lines.append(
            f"Max Supercell Volume/Atom Expansion: {scale.supercell_expansion_factor}x"
        )

    lines.append("")
    lines.append("Workflow Structure:")
    lines.extend(_format_plan_tree(validation.plan.cards, indent="  "))

    lines.append("")
    lines.append("Stage-by-Stage Scale Estimate:")
    for st in scale.stages:
        out_str = _format_count_range(st.output_min, st.output_max, exact=st.exact)
        in_str = _format_count_range(st.input_min, st.input_max, exact=True)
        note_str = f" — {st.note}" if st.note else ""
        lines.append(
            f"  [{st.index}] {st.card_class} ({st.kind}): {in_str} -> {out_str}{note_str}"
        )

    if warnings:
        lines.append("")
        lines.append(f"Safety Warnings ({len(warnings)}):")
        for warn in warnings:
            lines.append(f"  ! {warn}")

    return "\n".join(lines)


def preview_workflow_proposal(
    raw_text: str,
    *,
    input_count: int = 1,
    max_recommended_outputs: int = DEFAULT_MAX_RECOMMENDED_OUTPUTS,
    hard_limit_outputs: int = HARD_CAP_RECOMMENDED_OUTPUTS,
) -> WorkflowProposalPreview:
    """Extract, strictly validate, estimate scale, and normalize a workflow document.

    When validation succeeds with 0 errors, ``normalized_document`` is populated
    as a canonical ``workflow_schema: 2`` document that passes both
    :func:`NepTrainKit.core.workflow.validate_workflow` and desktop
    ``MakeDataWidget`` transactional import.
    """
    try:
        extracted = extract_workflow_json(raw_text)
    except ValueError as exc:
        err_msg = str(exc)
        return WorkflowProposalPreview(
            valid=False,
            errors=(err_msg,),
            preview_text=_format_preview_text(
                valid=False,
                validation=None,
                scale=None,
                errors=(err_msg,),
                warnings=(),
            ),
        )

    validation = validate_workflow(extracted)
    error_messages = tuple(
        (
            f"[{issue.code}] {issue.path}"
            + (f" ({issue.card})" if issue.card else "")
            + f": {issue.message}"
        )
        for issue in validation.errors
    )
    validation_warnings = tuple(
        (
            f"[{issue.code}] {issue.path}"
            + (f" ({issue.card})" if issue.card else "")
            + f": {issue.message}"
        )
        for issue in validation.warnings
    )

    if not validation.valid or validation.plan is None:
        return WorkflowProposalPreview(
            valid=False,
            extracted_document=extracted,
            validation=validation,
            requires_input=validation.requires_input,
            stages=validation.stages,
            errors=error_messages or ("Workflow validation failed.",),
            warnings=validation_warnings,
            preview_text=_format_preview_text(
                valid=False,
                validation=validation,
                scale=None,
                errors=error_messages or ("Workflow validation failed.",),
                warnings=validation_warnings,
            ),
        )

    scale = estimate_workflow_output_scale(
        validation.plan,
        input_count=input_count,
        max_recommended_outputs=max_recommended_outputs,
        hard_limit_outputs=hard_limit_outputs,
    )
    all_warnings = tuple(dict.fromkeys([*validation_warnings, *scale.warnings]))
    normalized = _build_normalized_workflow_document(extracted, validation, scale)

    # Belt-and-suspenders: ensure the normalized document still validates cleanly.
    recheck = validate_workflow(normalized)
    if not recheck.valid:
        recheck_errors = tuple(
            f"[{issue.code}] {issue.path}: {issue.message}" for issue in recheck.errors
        )
        return WorkflowProposalPreview(
            valid=False,
            extracted_document=extracted,
            validation=recheck,
            scale_estimate=scale,
            errors=recheck_errors,
            warnings=all_warnings,
            preview_text=_format_preview_text(
                valid=False,
                validation=recheck,
                scale=scale,
                errors=recheck_errors,
                warnings=all_warnings,
            ),
        )

    preview_text = _format_preview_text(
        valid=True,
        validation=validation,
        scale=scale,
        errors=(),
        warnings=all_warnings,
    )
    return WorkflowProposalPreview(
        valid=True,
        extracted_document=extracted,
        normalized_document=normalized,
        validation=validation,
        scale_estimate=scale,
        requires_input=validation.requires_input,
        stages=validation.stages,
        errors=(),
        warnings=all_warnings,
        preview_text=preview_text,
    )
