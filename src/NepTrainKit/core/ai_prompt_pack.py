"""Zero-config AI L1 prompt pack generation, reply extraction, and scale estimation.

This module is 100% pure Python with zero PySide6 / UI imports. It reuses the
headless audit summary (``core/audit/summary_json.py``), machine-readable card
catalog (``core/cards/catalog.py``), and strict workflow validator
(``core/workflow.py``) so any desktop user can collaborate safely with any
external web LLM (DeepSeek, Doubao, Kimi, ChatGPT, etc.) without API keys or
leaking local paths, project names, or atomic coordinates.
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

from NepTrainKit.core.cards.catalog import build_card_catalog
from NepTrainKit.core.cards.params import migrate_card_params
from NepTrainKit.core.workflow import (
    CARD_REGISTRY,
    CONTAINER_CARDS,
    CardSpec,
    CardStage,
    WorkflowPlan,
    WorkflowValidationResult,
    validate_workflow,
)

__all__ = [
    "AI_L1_ORIGIN",
    "AIPromptPack",
    "AIWorkflowPreview",
    "CARD_FOCUS_GROUPS",
    "DEFAULT_HARD_LIMIT_OUTPUTS",
    "DEFAULT_MAX_RECOMMENDED_OUTPUTS",
    "DEFAULT_MEDIUM_OUTPUT_THRESHOLD",
    "StageScaleEstimate",
    "WorkflowScaleEstimate",
    "build_workflow_prompt_pack",
    "estimate_workflow_output_scale",
    "extract_workflow_json_from_ai_text",
    "preview_ai_workflow_proposal",
    "select_relevant_cards",
]

AI_L1_ORIGIN = "ai_l1"
WORKFLOW_SCHEMA_VERSION = 2

DEFAULT_MEDIUM_OUTPUT_THRESHOLD = 1_000
DEFAULT_MAX_RECOMMENDED_OUTPUTS = 5_000
DEFAULT_HARD_LIMIT_OUTPUTS = 50_000

_SUPERCELL_MEDIUM_FACTOR = 64
_SUPERCELL_HIGH_FACTOR = 125
_SUPERCELL_MEDIUM_MAX_ATOMS = 500
_SUPERCELL_HIGH_MAX_ATOMS = 1_500
_SUPERCELL_LARGE_TARGET_CELL = 35.0
_SUPERCELL_ENUMERATE_HARD_CAP = 1_000

#: Canonical card focus groups covering all registered Make Dataset cards.
CARD_FOCUS_GROUPS: dict[str, tuple[str, ...]] = {
    "lattice": (
        "SuperCellCard",
        "CellStrainCard",
        "CellScalingCard",
        "ShearMatrixCard",
        "ShearAngleCard",
        "BainPathCard",
        "PerturbCard",
        "CrystalPrototypeBuilderCard",
    ),
    "defect": (
        "VacancyDefectCard",
        "RandomVacancyCard",
        "InsertDefectCard",
        "RandomSlabCard",
        "StrictGSFEPathCard",
        "LayerCopyCard",
        "GroupLabelCard",
    ),
    "alloy": (
        "OrderedAlloyPrototypeCard",
        "CompositionSweepCard",
        "RandomOccupancyCard",
        "FiniteCellAlloyOccupancyCard",
        "RandomDopingCard",
        "ConditionalReplaceCard",
        "CompositionGradientCard",
        "InterfaceLayerMixCard",
    ),
    "magnetism": (
        "SetMagneticMomentsCard",
        "MagneticOrderCard",
        "MagneticMomentRotationCard",
        "SpinDisorderCard",
        "CorrelatedRandomSpinCard",
        "SpinSpiralCard",
        "FoldedHelixCard",
        "SmallAngleSpinTiltCard",
        "LocalMagneticResponseCard",
        "SOCTextureResponseCard",
        "MagnetoelasticResponseCard",
        "GroupLabelCard",
    ),
    "solvation": (
        "LocalSolvationCard",
        "SolventBoxFillCard",
        "RandomPackingCard",
        "OrganicMolConfigPBCCard",
        "VibrationModePerturbCard",
    ),
    "filter": (
        "GeometryFilterCard",
        "FPSFilterDataCard",
    ),
}

_FOCUS_GROUP_ALIASES: dict[str, str] = {
    "lattice": "lattice",
    "strain": "lattice",
    "crystal": "lattice",
    "phase": "lattice",
    "prototype": "lattice",
    "defect": "defect",
    "defects": "defect",
    "surface": "defect",
    "slab": "defect",
    "vacancy": "defect",
    "alloy": "alloy",
    "alloys": "alloy",
    "composition": "alloy",
    "doping": "alloy",
    "magnetism": "magnetism",
    "magnetic": "magnetism",
    "spin": "magnetism",
    "solvation": "solvation",
    "solvent": "solvation",
    "organic": "solvation",
    "molecule": "solvation",
    "molecular": "solvation",
    "packing": "solvation",
    "filter": "filter",
    "filters": "filter",
    "fps": "filter",
    "selection": "filter",
}

_CONTAINER_PRIORITY: tuple[str, ...] = ("CardGroup", "WorkflowFork")

_BASELINE_CARDS: tuple[str, ...] = (
    "SuperCellCard",
    "PerturbCard",
    "CellStrainCard",
    "CellScalingCard",
    "GeometryFilterCard",
    "CrystalPrototypeBuilderCard",
    "ShearMatrixCard",
    "FPSFilterDataCard",
    "VacancyDefectCard",
    "RandomDopingCard",
    "RandomSlabCard",
    "BainPathCard",
)

_GROUP_KEYWORDS: dict[str, tuple[str, ...]] = {
    "magnetism": (
        "magnet",
        "spin",
        "magmom",
        "ferro",
        "antiferro",
        "paramag",
        "noncollinear",
        "collinear",
        "spiral",
        "helix",
        "canting",
        "tilt",
        "anisotropy",
        "magnetoelastic",
        "soc",
        "fm",
        "afm",
        "pm",
        "磁",
        "自旋",
        "铁磁",
        "反铁磁",
        "顺磁",
        "螺旋",
        "非共线",
        "磁矩",
        "磁弹",
    ),
    "alloy": (
        "alloy",
        "composition",
        "stoichiometr",
        "doping",
        "dopant",
        "occupancy",
        "solid solution",
        "hea",
        "high-entropy",
        "sublattice",
        "interface",
        "gradient",
        "binary",
        "ternary",
        "quinary",
        "ordered",
        "l12",
        "b2",
        "合金",
        "组分",
        "成分",
        "掺杂",
        "固溶",
        "占位",
        "界面",
        "高熵",
        "梯度",
        "有序",
        "二元",
        "三元",
    ),
    "defect": (
        "defect",
        "vacanc",
        "interstitial",
        "adsorb",
        "slab",
        "surface",
        "stacking",
        "fault",
        "gsfe",
        "slip",
        "layer",
        "缺陷",
        "空位",
        "间隙",
        "吸附",
        "表面",
        "层错",
        "滑移",
        "切面",
        "多层",
    ),
    "lattice": (
        "lattice",
        "strain",
        "shear",
        "bain",
        "eos",
        "supercell",
        "volume",
        "phase",
        "fcc",
        "bcc",
        "hcp",
        "prototype",
        "perturb",
        "crystal",
        "elastic",
        "晶格",
        "应变",
        "剪切",
        "超胞",
        "相变",
        "相态",
        "原型",
        "微扰",
        "状态方程",
        "弹性",
        "晶体",
    ),
    "solvation": (
        "solvent",
        "solvat",
        "water",
        "electrolyte",
        "organic",
        "molecule",
        "molecular",
        "conformer",
        "torsion",
        "pack",
        "amorphous",
        "liquid",
        "phonon",
        "vibration",
        "溶剂",
        "电解液",
        "有机",
        "分子",
        "构象",
        "堆积",
        "无定形",
        "液态",
        "声子",
        "振动",
    ),
    "filter": (
        "filter",
        "fps",
        "dedup",
        "close contact",
        "short distance",
        "collision",
        "density",
        "sanity",
        "subsample",
        "downsample",
        "筛选",
        "过滤",
        "去重",
        "近距",
        "碰撞",
        "抽样",
        "采样",
    ),
}

_CARD_SPECIFIC_KEYWORDS: dict[str, tuple[str, ...]] = {
    "BainPathCard": ("bain", "tetragonal", "c/a", "fcc-bcc", "马氏体", "四方"),
    "CrystalPrototypeBuilderCard": ("prototype", "fcc", "bcc", "hcp", "from scratch", "seed", "原型", "从零"),
    "OrderedAlloyPrototypeCard": ("ordered", "l12", "l10", "b2", "d03", "heusler", "有序合金"),
    "CompositionSweepCard": ("sweep", "composition space", "ternary", "quinary", "组分空间", "成分扫描"),
    "RandomOccupancyCard": ("occupancy", "solid solution", "random alloy", "随机占位", "固溶"),
    "FiniteCellAlloyOccupancyCard": ("finite cell", "integer", "sublattice", "有限胞", "子晶格"),
    "RandomDopingCard": ("doping", "dopant", "substitute", "掺杂", "替位"),
    "ConditionalReplaceCard": ("region", "coordinate", "replace", "区域替换"),
    "CompositionGradientCard": ("gradient", "梯度"),
    "InterfaceLayerMixCard": ("interface", "intermix", "界面", "互扩散"),
    "VacancyDefectCard": ("vacancy", "vacancies", "空位"),
    "RandomVacancyCard": ("vacancy", "vacancies", "空位"),
    "InsertDefectCard": ("interstitial", "adsorb", "adsorbate", "间隙", "吸附"),
    "RandomSlabCard": ("slab", "surface", "miller", "hkl", "表面", "切面"),
    "StrictGSFEPathCard": ("stacking fault", "gsfe", "slip", "层错", "滑移", "广义层错"),
    "LayerCopyCard": ("multilayer", "warp", "bilayer", "stack", "多层", "堆叠"),
    "GroupLabelCard": ("afm", "layer", "sublattice", "group", "分层", "反铁磁"),
    "SetMagneticMomentsCard": ("magmom", "initialize spin", "moment", "磁矩", "初始化自旋"),
    "MagneticOrderCard": ("fm", "afm", "pm", "magnetic order", "铁磁", "反铁磁", "顺磁", "磁序"),
    "MagneticMomentRotationCard": ("spin perturb", "rotate spin", "moment rotation", "自旋微扰", "磁矩旋转"),
    "SpinDisorderCard": ("spin disorder", "flip", "paramag", "自旋无序", "翻转"),
    "CorrelatedRandomSpinCard": ("correlated", "correlation length", "关联自旋"),
    "SpinSpiralCard": ("spiral", "spin wave", "螺旋", "自旋波"),
    "FoldedHelixCard": ("helix", "helical", "折叠螺旋"),
    "SmallAngleSpinTiltCard": ("canting", "tilt", "small angle", "倾角"),
    "LocalMagneticResponseCard": ("exchange", "jij", "local response", "磁响应", "交换作用"),
    "SOCTextureResponseCard": ("soc", "anisotropy", "mae", "texture", "各向异性"),
    "MagnetoelasticResponseCard": ("magnetoelastic", "magnetostriction", "磁弹", "磁致伸缩"),
    "LocalSolvationCard": ("solvation", "solvent shell", "溶剂壳", "溶剂化"),
    "SolventBoxFillCard": ("solvent box", "electrolyte", "water box", "溶剂盒", "电解液"),
    "RandomPackingCard": ("packing", "amorphous", "liquid", "随机堆积", "无定形", "液态"),
    "OrganicMolConfigPBCCard": ("organic", "torsion", "conformer", "molecule", "有机", "构象", "二面角"),
    "VibrationModePerturbCard": ("phonon", "vibration", "normal mode", "声子", "振动模式"),
    "GeometryFilterCard": ("close contact", "short distance", "collision", "sanity", "density", "近距", "碰撞", "几何过滤"),
    "FPSFilterDataCard": ("fps", "farthest", "dedup", "descriptor", "subsample", "去重", "最远点"),
}

_MAGNETIC_ELEMENTS = frozenset({"Fe", "Co", "Ni", "Mn", "Cr", "Gd", "Tb", "Dy", "Nd", "Sm", "Eu"})

_REDACT_KEY_NAMES = frozenset(
    {
        "source",
        "source_path",
        "model_path",
        "dataset_id",
        "dataset_path",
        "file_path",
        "filepath",
        "project_name",
        "project_path",
        "positions",
        "coordinates",
        "coords",
        "atomic_positions",
        "raw_positions",
        "cell",
        "lattice",
    }
)

_ABSOLUTE_PATH_RE = re.compile(
    r"(?:(?:[A-Za-z]:\\[^\s\"'<>|]+)|(?:/(?:Users|home|tmp|var|opt|Volumes|private|mnt|srv|root|data|workspace|projects)/[^\s\"'<>|]+))"
)

_FENCED_BLOCK_RE = re.compile(
    r"```([A-Za-z0-9_+-]*)[ \t]*\r?\n(.*?)```",
    re.DOTALL,
)


@dataclass(frozen=True)
class AIPromptPack:
    """Privacy-redacted prompt pack ready to paste into any external LLM."""

    prompt_text: str
    selected_cards: tuple[str, ...]
    redacted: bool = True
    schema_version: int = WORKFLOW_SCHEMA_VERSION
    included_audit_summary: dict[str, Any] | None = None
    privacy_notice: str = ""
    focus_groups: tuple[str, ...] = ()
    language: str = "zh"

    @property
    def has_audit_summary(self) -> bool:
        return self.included_audit_summary is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_text": self.prompt_text,
            "selected_cards": list(self.selected_cards),
            "redacted": self.redacted,
            "schema_version": self.schema_version,
            "included_audit_summary": self.included_audit_summary,
            "privacy_notice": self.privacy_notice,
            "focus_groups": list(self.focus_groups),
            "language": self.language,
        }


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
    hard_limit_outputs: int = DEFAULT_HARD_LIMIT_OUTPUTS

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
class AIWorkflowPreview:
    """Validation, scale preview, and normalized workflow for an AI reply."""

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


def _normalize_focus_groups(focus_groups: Sequence[str] | None) -> tuple[str, ...]:
    if not focus_groups:
        return ()
    normalized: list[str] = []
    seen: set[str] = set()
    for raw in focus_groups:
        token = str(raw or "").strip().lower()
        canonical = _FOCUS_GROUP_ALIASES.get(token)
        if canonical and canonical not in seen:
            seen.add(canonical)
            normalized.append(canonical)
    return tuple(normalized)


def _contains_keyword(text_lower: str, keyword: str) -> bool:
    if not keyword:
        return False
    if keyword.isascii() and len(keyword) <= 3 and keyword.isalpha():
        return re.search(rf"(?<![a-z0-9]){re.escape(keyword)}(?![a-z0-9])", text_lower) is not None
    return keyword in text_lower


def _redact_string(text: str) -> str:
    return _ABSOLUTE_PATH_RE.sub("<redacted-path>", text)


def _sanitize_value(value: Any) -> Any:
    if isinstance(value, str):
        return _redact_string(value)
    if isinstance(value, Mapping):
        cleaned: dict[str, Any] = {}
        for key, item in value.items():
            key_str = str(key)
            if key_str.lower() in _REDACT_KEY_NAMES:
                continue
            cleaned[key_str] = _sanitize_value(item)
        return cleaned
    if isinstance(value, (list, tuple)):
        return [_sanitize_value(item) for item in value]
    return copy.deepcopy(value)


def _sanitize_audit_summary(summary: Mapping[str, Any]) -> dict[str, Any]:
    """Return a deep privacy-redacted copy of an audit summary payload."""
    sanitized = _sanitize_value(summary)
    if not isinstance(sanitized, dict):
        return {}
    sanitized.pop("source", None)
    sanitized.pop("fingerprints", None)
    privacy = dict(sanitized.get("privacy") or {})
    privacy["include_paths"] = False
    privacy["include_structure_indices"] = False
    privacy["raw_coordinates_omitted"] = True
    sanitized["privacy"] = privacy
    return sanitized


def select_relevant_cards(
    *,
    goal: str = "",
    audit_summary: Mapping[str, Any] | None = None,
    focus_groups: Sequence[str] | None = None,
    max_cards: int = 18,
) -> list[str]:
    """Select a focused subset of Make Dataset cards for an AI prompt pack.

    Scores all registered cards and workflow containers using explicit
    ``focus_groups``, user ``goal`` keywords (English and Chinese), and
    diagnostic signals inside ``audit_summary`` so prompts stay concise while
    covering every likely prerequisite and domain card.
    """
    limit = max(1, int(max_cards))
    goal_text = str(goal or "").strip()
    goal_lower = goal_text.lower()
    all_known = set(CARD_REGISTRY) | set(CONTAINER_CARDS)
    if "stackingfaultcard" not in goal_lower:
        all_known.discard("StackingFaultCard")
    scores: dict[str, float] = {name: 0.0 for name in all_known}

    def boost(card_name: str, delta: float) -> None:
        if card_name in scores:
            scores[card_name] += delta

    def boost_group(group_name: str, delta: float, *, top_delta: float = 0.0) -> None:
        members = CARD_FOCUS_GROUPS.get(group_name, ())
        for idx, card_name in enumerate(members):
            extra = top_delta if idx < 4 else 0.0
            boost(card_name, delta + extra)

    # Structural containers and foundational workflow cards get modest base score
    # so the AI always knows how to compose parallel/merged pipelines safely.
    boost("CardGroup", 18.0)
    boost("WorkflowFork", 14.0)
    for rank, card_name in enumerate(_BASELINE_CARDS):
        boost(card_name, max(2.0, 12.0 - rank * 0.8))

    # 1. Explicit user-selected focus groups.
    canonical_groups = _normalize_focus_groups(focus_groups)
    for group_name in canonical_groups:
        boost_group(group_name, 30.0, top_delta=8.0)

    # 2. User goal text matching (direct card names + group/card keywords).
    if goal_lower:
        for card_name in all_known:
            if card_name.lower() in goal_lower:
                boost(card_name, 80.0)
        for group_name, keywords in _GROUP_KEYWORDS.items():
            hits = sum(1 for kw in keywords if _contains_keyword(goal_lower, kw))
            if hits > 0:
                boost_group(group_name, 22.0 + min(hits, 4) * 5.0, top_delta=6.0)
        for card_name, keywords in _CARD_SPECIFIC_KEYWORDS.items():
            if any(_contains_keyword(goal_lower, kw) for kw in keywords):
                boost(card_name, 20.0)

    # 3. Audit diagnostic signals.
    if isinstance(audit_summary, Mapping):
        overview = audit_summary.get("overview")
        overview = overview if isinstance(overview, Mapping) else {}
        elements = [str(el) for el in (overview.get("elements") or ()) if str(el).strip()]
        if len(elements) >= 2:
            boost_group("alloy", 20.0, top_delta=6.0)
            boost("OrderedAlloyPrototypeCard", 6.0)
            boost("FiniteCellAlloyOccupancyCard", 6.0)

        # Magnetism signals from magnetic_distribution.
        mag = overview.get("magnetic_distribution")
        mag = mag if isinstance(mag, Mapping) else {}
        mag_status = str(mag.get("status", "")).lower()
        mag_orders = mag.get("orders") if isinstance(mag.get("orders"), Mapping) else {}
        analyzed_mag = int(mag.get("analyzed_structure_count", 0) or 0)
        missing_spin = int(mag.get("missing_spin_count", 0) or 0)
        non_empty_orders = [
            key for key, val in mag_orders.items() if key != "no_spin" and int(val or 0) > 0
        ]
        has_mag_elements = any(el in _MAGNETIC_ELEMENTS for el in elements)
        if analyzed_mag > 0:
            boost_group("magnetism", 22.0, top_delta=10.0)
            if len(non_empty_orders) <= 1 or missing_spin > 0:
                boost("MagneticOrderCard", 16.0)
                boost("SetMagneticMomentsCard", 14.0)
                boost("SpinDisorderCard", 10.0)
                boost("MagneticMomentRotationCard", 10.0)
                boost("GroupLabelCard", 8.0)
        elif has_mag_elements and mag_status in {"no-spin", "partial"}:
            boost("SetMagneticMomentsCard", 14.0)
            boost("MagneticOrderCard", 14.0)
            boost("MagneticMomentRotationCard", 10.0)

        # Phase / crystal prototype signals from phase_distribution.
        phase = overview.get("phase_distribution")
        phase = phase if isinstance(phase, Mapping) else {}
        structure_phases = (
            phase.get("structure_phases")
            if isinstance(phase.get("structure_phases"), Mapping)
            else {}
        )
        phase_status = str(phase.get("status", "")).lower()
        if phase_status in {"complete", "partial"} and len(structure_phases) <= 1:
            boost("CrystalPrototypeBuilderCard", 18.0)
            boost("BainPathCard", 16.0)
            boost("SuperCellCard", 10.0)
            boost("CellStrainCard", 10.0)
            if len(elements) >= 2:
                boost("OrderedAlloyPrototypeCard", 16.0)

        # Local chemistry & pair contacts (zero-contact / low-support pairs).
        local_chem = audit_summary.get("local_chemistry")
        local_chem = local_chem if isinstance(local_chem, Mapping) else {}
        pair_contacts = (
            local_chem.get("pair_contacts")
            if isinstance(local_chem.get("pair_contacts"), Mapping)
            else {}
        )
        zero_contact_count = int(pair_contacts.get("zero_contact_pair_count", 0) or 0)
        zero_contact_pairs = pair_contacts.get("zero_contact_pairs") or ()
        low_support_pairs = pair_contacts.get("low_support_pairs") or ()
        sparse_bins = int(local_chem.get("sparse_bin_count", 0) or 0)
        if zero_contact_count > 0 or zero_contact_pairs or low_support_pairs or sparse_bins > 0:
            boost("PerturbCard", 18.0)
            boost("CellStrainCard", 16.0)
            boost("CellScalingCard", 14.0)
            boost("GeometryFilterCard", 18.0)
            boost("RandomPackingCard", 10.0)
            if len(elements) >= 2:
                boost("InterfaceLayerMixCard", 12.0)
                boost("RandomDopingCard", 12.0)
                boost("FiniteCellAlloyOccupancyCard", 12.0)

        # Data quality blockers/duplicates -> filtering & sanity cards.
        dq = overview.get("data_quality")
        dq = dq if isinstance(dq, Mapping) else {}
        if int(dq.get("blocker_count", 0) or 0) > 0 or int(dq.get("review_count", 0) or 0) > 0:
            boost("GeometryFilterCard", 18.0)
            boost("PerturbCard", 10.0)
        if int(dq.get("duplicate_structure_count", 0) or 0) > 0:
            boost("FPSFilterDataCard", 16.0)

        # Canonical findings inspection.
        for finding in audit_summary.get("findings") or ():
            if not isinstance(finding, Mapping):
                continue
            dim = str(finding.get("dimension", "")).lower()
            blob = " ".join(
                str(finding.get(k, ""))
                for k in ("id", "code", "title", "summary", "observed")
            ).lower()
            if dim == "magnetic_evidence" or any(
                kw in blob for kw in ("magnet", "spin", "afm", "fm", "moment")
            ):
                boost_group("magnetism", 24.0, top_delta=10.0)
            if dim == "phase_evidence" or any(
                kw in blob for kw in ("phase", "crystal", "fcc", "bcc", "hcp", "prototype")
            ):
                boost("CrystalPrototypeBuilderCard", 20.0)
                boost("BainPathCard", 18.0)
                boost("CellStrainCard", 12.0)
                boost("ShearMatrixCard", 10.0)
                if len(elements) >= 2:
                    boost("OrderedAlloyPrototypeCard", 16.0)
            if dim in {"pair_contacts", "local_chemistry"} or any(
                kw in blob for kw in ("zero contact", "pair contact", "close contact", "short distance", "neighbor")
            ):
                boost("PerturbCard", 18.0)
                boost("CellStrainCard", 16.0)
                boost("GeometryFilterCard", 18.0)
                boost("CellScalingCard", 12.0)
                if len(elements) >= 2:
                    boost("RandomDopingCard", 12.0)
                    boost("FiniteCellAlloyOccupancyCard", 12.0)
            if dim == "composition" or "composition" in blob:
                boost_group("alloy", 18.0, top_delta=6.0)
            if dim == "data_quality" or any(
                kw in blob for kw in ("overlap", "duplicate", "close", "short", "density", "volume")
            ):
                boost("GeometryFilterCard", 18.0)
                boost("FPSFilterDataCard", 12.0)
            if dim == "label_ranges" or any(
                kw in blob for kw in ("force", "virial", "stress", "strain", "energy")
            ):
                boost("CellStrainCard", 12.0)
                boost("CellScalingCard", 12.0)
                boost("PerturbCard", 12.0)

    # Deterministic ranking: highest score first, containers preferred among ties.
    container_rank = {name: idx for idx, name in enumerate(_CONTAINER_PRIORITY)}
    ordered = sorted(
        all_known,
        key=lambda name: (
            -scores[name],
            container_rank.get(name, len(_CONTAINER_PRIORITY)),
            name,
        ),
    )
    return ordered[:limit]


def _compact_audit_summary_for_prompt(summary: Mapping[str, Any]) -> dict[str, Any]:
    """Extract the most informative, strictly redacted audit fields for LLM context."""
    overview = summary.get("overview") if isinstance(summary.get("overview"), Mapping) else {}
    local_chem = (
        summary.get("local_chemistry")
        if isinstance(summary.get("local_chemistry"), Mapping)
        else {}
    )
    pair_contacts = (
        local_chem.get("pair_contacts")
        if isinstance(local_chem.get("pair_contacts"), Mapping)
        else {}
    )
    phase = (
        overview.get("phase_distribution")
        if isinstance(overview.get("phase_distribution"), Mapping)
        else {}
    )
    magnetic = (
        overview.get("magnetic_distribution")
        if isinstance(overview.get("magnetic_distribution"), Mapping)
        else {}
    )

    findings_compact: list[dict[str, Any]] = []
    for item in list(summary.get("findings") or ())[:15]:
        if not isinstance(item, Mapping):
            continue
        findings_compact.append(
            {
                "id": item.get("id", ""),
                "dimension": item.get("dimension", ""),
                "kind": item.get("kind", ""),
                "severity": item.get("severity", ""),
                "title": item.get("title", ""),
                "affected_structure_count": item.get("affected_structure_count", 0),
                "summary": item.get("summary", ""),
                "observed": item.get("observed", ""),
            }
        )

    compact: dict[str, Any] = {
        "schema_version": summary.get("schema_version", 1),
        "privacy": {
            "include_paths": False,
            "raw_coordinates_omitted": True,
        },
        "overview": {
            "structure_count": overview.get("structure_count", 0),
            "elements": list(overview.get("elements") or ()),
            "composition_point_count": overview.get("composition_point_count", 0),
            "atom_count_range": overview.get("atom_count_range"),
            "label_counts": overview.get("label_counts", {}),
            "data_quality": overview.get("data_quality", {}),
            "finding_counts": overview.get("finding_counts", {}),
            "phase_distribution": {
                "status": phase.get("status", "unavailable"),
                "analyzed_structure_count": phase.get("analyzed_structure_count", 0),
                "structure_phases": phase.get("structure_phases", {}),
            },
            "magnetic_distribution": {
                "status": magnetic.get("status", "unavailable"),
                "analyzed_structure_count": magnetic.get("analyzed_structure_count", 0),
                "missing_spin_count": magnetic.get("missing_spin_count", 0),
                "orders": magnetic.get("orders", {}),
            },
        },
        "local_chemistry": {
            "status": local_chem.get("status", "unavailable"),
            "sparse_bin_count": local_chem.get("sparse_bin_count", 0),
            "absent_model_elements": list(local_chem.get("absent_model_elements") or ()),
            "zero_contact_pair_count": pair_contacts.get("zero_contact_pair_count", 0),
            "zero_contact_pairs": list(pair_contacts.get("zero_contact_pairs") or ())[:12],
            "low_support_pairs": list(pair_contacts.get("low_support_pairs") or ())[:12],
        },
        "findings": findings_compact,
    }
    return _sanitize_value(compact)


def _format_catalog_for_prompt(selected_cards: Sequence[str]) -> str:
    catalog = build_card_catalog(cards=selected_cards)
    by_name = {entry["card_class"]: entry for entry in catalog.get("cards", ())}
    lines: list[str] = []
    for name in selected_cards:
        entry = by_name.get(name)
        if entry is None:
            continue
        req = entry.get("requires_input")
        req_str = "depends-on-children" if req is None else ("yes" if req else "no (generator)")
        desc = str(entry.get("description") or "").strip()
        lines.append(f"### {name} (kind={entry['kind']}, requires_input={req_str})")
        if desc:
            lines.append(f"  Description: {desc}")
        for f in entry.get("fields", ()):
            parts: list[str] = []
            if f.get("required"):
                parts.append("REQUIRED")
            else:
                parts.append(f"default={json.dumps(f.get('default'), ensure_ascii=False)}")
            if f.get("unit"):
                parts.append(f"unit={f['unit']}")
            if f.get("choices") is not None:
                parts.append(f"choices={json.dumps(f['choices'], ensure_ascii=False)}")
            if f.get("bounds") is not None:
                parts.append(f"bounds={json.dumps(f['bounds'], ensure_ascii=False)}")
            lines.append(f"  - {f['name']}: {f['type']} ({'; '.join(parts)})")
    return "\n".join(lines)


def build_workflow_prompt_pack(
    *,
    goal: str = "",
    audit_run: Any = None,
    audit_summary: Mapping[str, Any] | None = None,
    focus_groups: Sequence[str] | None = None,
    seed_hint: str = "",
    budget: int | None = None,
    language: str = "zh",
    max_cards: int = 18,
) -> AIPromptPack:
    """Build a privacy-redacted prompt pack for any external web LLM.

    When ``audit_run`` is provided, it is strictly converted through
    ``build_audit_summary_payload(audit_run, include_paths=False)`` so no local
    filesystem paths, project/dataset names, or raw atomic coordinates ever
    appear in the generated prompt text.
    """
    lang = "en" if str(language or "zh").strip().lower().startswith("en") else "zh"

    redacted_summary: dict[str, Any] | None = None
    if audit_run is not None:
        from NepTrainKit.core.audit.summary_json import build_audit_summary_payload

        raw_payload = build_audit_summary_payload(
            audit_run,
            include_paths=False,
            include_structure_indices=False,
        )
        redacted_summary = _sanitize_audit_summary(raw_payload)
    elif audit_summary is not None:
        redacted_summary = _sanitize_audit_summary(audit_summary)

    canonical_groups = _normalize_focus_groups(focus_groups)
    selected = tuple(
        select_relevant_cards(
            goal=goal,
            audit_summary=redacted_summary,
            focus_groups=canonical_groups,
            max_cards=max_cards,
        )
    )

    catalog_text = _format_catalog_for_prompt(selected)
    goal_clean = _redact_string(str(goal or "").strip())
    seed_clean = _redact_string(str(seed_hint or "").strip())
    budget_int = int(budget) if budget is not None and int(budget) > 0 else None

    compact_audit_json = (
        json.dumps(
            _compact_audit_summary_for_prompt(redacted_summary),
            ensure_ascii=False,
            indent=2,
        )
        if redacted_summary is not None
        else None
    )

    if lang == "en":
        privacy_notice = (
            "Privacy redacted: local file paths, dataset/project names, and raw atomic "
            "coordinates are excluded."
        )
        sections: list[str] = [
            "# NepTrainKit Make Dataset Workflow Assistant (AI L1)",
            "",
            "You are designing an importable **NepTrainKit Make Dataset** workflow "
            "(`workflow_schema: 2`) for machine-learning interatomic potential (NEP) training data.",
            "",
            "## User Request & Constraints",
            f"- Goal: {goal_clean or 'Design a balanced training-set expansion workflow based on the context below.'}",
            f"- Seed structure hint: {seed_clean or 'Not specified (state clearly what seed structures are required, or start with a generator card).'}",
            f"- Target structure budget: {budget_int if budget_int is not None else 'Not fixed (keep total outputs reasonable, well below 5,000 structures)'}",
            f"- Focus areas: {', '.join(canonical_groups) if canonical_groups else 'Auto-selected'}",
        ]
        if compact_audit_json is not None:
            sections.extend(
                [
                    "",
                    "## Privacy-Redacted Training Set Audit Summary",
                    "Local paths, project names, and atomic coordinates have been stripped.",
                    "First briefly interpret the key dataset gaps from this audit summary, "
                    "then design a targeted Make Dataset workflow to close those gaps:",
                    "```json",
                    compact_audit_json,
                    "```",
                ]
            )
        sections.extend(
            [
                "",
                "## Strict Output Requirements (MUST FOLLOW)",
                "1. Before the JSON block, provide a concise plain-text summary covering:",
                "   - Input prerequisites (what seed file/cell the user must load, or none if starting from a generator card);",
                "   - Stage-by-stage flow (serial vs `CardGroup` / `WorkflowFork`);",
                "   - Estimated output count per stage and total vs budget.",
                "2. Provide **exactly ONE** fenced ```json ... ``` code block containing a valid JSON object matching `workflow_schema: 2`:",
                "```json",
                json.dumps(
                    {
                        "workflow_schema": 2,
                        "software_version": "ai-l1",
                        "cards": [
                            {
                                "class": "SuperCellCard",
                                "check_state": True,
                                "params": {"mode": "scale", "output_mode": "single", "super_scale": [2, 2, 2]},
                            }
                        ],
                    },
                    indent=2,
                ),
                "```",
                "3. Strict validation rules enforced on import:",
                "   - `workflow_schema` MUST be integer `2`.",
                "   - Every `class` MUST be chosen verbatim from the Allowed Card Catalog below.",
                "   - `check_state`, `merge`, `enabled`, and all boolean parameters MUST be JSON booleans (`true`/`false`), never strings or `0`/`1`.",
                "   - Every leaf card MUST put parameters inside `\"params\": { ... }` using ONLY exact field names, types, choices, units, and valid bounds from the catalog. Do NOT invent unknown keys.",
                "   - `CardGroup` uses `\"card_list\": [...]` and optional `\"filter_card\": null | <dataset card>` (no `params`).",
                "   - `WorkflowFork` uses `\"merge\": true|false` and `\"branches\": [{\"id\": \"A\", \"name\": \"...\", \"enabled\": true, \"cards\": [...]}]` (max 3 branches; cannot nest inside another container; if `merge` is `false`, it must be the final top-level node).",
                "   - Avoid combinatorial explosion: default `SuperCellCard` to `\"output_mode\": \"single\"`; use `CardGroup` for independent deformations/paths instead of multiplying serial scan grids; keep peak & total structures well under 5,000.",
                "   - Never invent local file paths. If using `FPSFilterDataCard`, set `\"nep_path\": \"bundled:nep89\"`.",
                "",
                f"## Allowed Card Catalog ({len(selected)} cards)",
                catalog_text,
            ]
        )
    else:
        privacy_notice = (
            "已启用隐私脱敏：本提示包不含本机文件路径、项目/数据集名称或原始原子坐标。"
        )
        sections = [
            "# NepTrainKit Make Dataset 工作流编排与审计诊断提示包（AI L1）",
            "",
            "请作为材料模拟与机器学习势（NEP）训练数据专家，基于以下信息为用户生成可直接导入 "
            "**NepTrainKit Make Dataset** 的标准工作流 JSON（`workflow_schema: 2`）。",
            "",
            "## 用户需求与预算约束",
            f"- 任务目标：{goal_clean or '结合下方上下文（如有审计摘要则针对缺口）设计均衡的训练集生成/补齐工作流。'}",
            f"- 初始种子结构说明：{seed_clean or '未指定（请在方案中明确说明用户需要导入什么初始晶胞/结构，或直接以 generator 卡片起头）。'}",
            f"- 预期结构数量预算：{budget_int if budget_int is not None else '未限定（请保持总输出合理，严格控制在 5,000 结构以内，避免组合爆炸）'}",
            f"- 重点卡片方向：{', '.join(canonical_groups) if canonical_groups else '自动匹配'}",
        ]
        if compact_audit_json is not None:
            sections.extend(
                [
                    "",
                    "## 脱敏后的 Training Set Audit 诊断摘要",
                    "（已自动剥离本机路径、项目名与原始原子坐标，仅保留统计指标与缺口发现）",
                    "请先用 3-5 条要点简明解读当前训练集的主要缺口与风险，再设计针对性的补齐工作流：",
                    "```json",
                    compact_audit_json,
                    "```",
                ]
            )
        sections.extend(
            [
                "",
                "## 严格输出规范（导入校验器会逐字段强校验，务必遵守）",
                "1. 在 JSON 代码块之前，请用简洁纯文本说明：",
                "   - **输入前提**：需要用户提前准备/导入什么初始结构（若首卡为 generator 则说明无需输入）；",
                "   - **流程结构**：各阶段顺序、哪些卡片串联、哪些通过 `CardGroup` 或 `WorkflowFork` 并联；",
                "   - **数量预算**：逐阶段与总输出结构数估算，确保符合预算。",
                "2. 请输出**且仅输出一个**使用 ```` ```json ... ``` ```` 包裹的标准 JSON 对象，顶层必须符合 `workflow_schema: 2`：",
                "```json",
                json.dumps(
                    {
                        "workflow_schema": 2,
                        "software_version": "ai-l1",
                        "cards": [
                            {
                                "class": "SuperCellCard",
                                "check_state": True,
                                "params": {"mode": "scale", "output_mode": "single", "super_scale": [2, 2, 2]},
                            }
                        ],
                    },
                    indent=2,
                ),
                "```",
                "3. 强校验硬规则：",
                "   - `workflow_schema` 必须是整数 `2`。",
                "   - 每个节点的 `class` 必须逐字来自下方「允许使用的卡片目录」，严禁臆造卡片名。",
                "   - `check_state`、`merge`、`enabled` 以及所有布尔参数必须使用标准 JSON 布尔值 `true` / `false`，严禁写成字符串 `\"true\"`/`\"false\"` 或 `0`/`1`。",
                "   - 普通卡片的所有参数必须放在 `\"params\": { ... }` 中，且严格使用目录中的精确参数名、类型、单位、枚举值与合法范围，严禁添加未知字段。",
                "   - `CardGroup` 使用 `\"card_list\": [...]` 和可选 `\"filter_card\": null 或 dataset 筛选卡`（不写 `params`）。",
                "   - `WorkflowFork` 使用 `\"merge\": true|false` 和 `\"branches\": [{\"id\": \"A\", \"name\": \"...\", \"enabled\": true, \"cards\": [...]}]`（最多 3 条分支；不可嵌套在容器内；当 `merge` 为 `false` 时必须是最后一个顶层节点）。",
                "   - **严防组合爆炸**：`SuperCellCard` 默认使用 `\"output_mode\": \"single\"`；独立形变/路径应放进 `CardGroup` 并联相加而非多层串联相乘；峰值与总输出请控制在 5,000 结构以内。",
                "   - 不要编造本地文件路径；若使用 `FPSFilterDataCard`，请将 `\"nep_path\"` 设为 `\"bundled:nep89\"`。",
                "",
                f"## 允许使用的卡片目录（共 {len(selected)} 张）",
                catalog_text,
            ]
        )

    prompt_text = "\n".join(sections)
    return AIPromptPack(
        prompt_text=prompt_text,
        selected_cards=selected,
        redacted=True,
        schema_version=WORKFLOW_SCHEMA_VERSION,
        included_audit_summary=redacted_summary,
        privacy_notice=privacy_notice,
        focus_groups=canonical_groups,
        language=lang,
    )


def _try_parse_json(text: str) -> tuple[Any, json.JSONDecodeError | None]:
    try:
        return json.loads(text), None
    except json.JSONDecodeError as exc:
        return None, exc


def _is_workflow_like_dict(obj: Any) -> bool:
    return isinstance(obj, dict) and ("cards" in obj or "workflow" in obj)


def extract_workflow_json_from_ai_text(text: str) -> dict[str, Any]:
    """Extract a workflow JSON object from raw AI reply text or Markdown blocks.

    Supports:
    - Markdown fenced code blocks (```` ```json ... ``` ```` or ```` ``` ... ``` ````)
    - Pure JSON text
    - Natural language responses containing an inline JSON object

    Raises
    ------
    ValueError
        If no valid JSON object is found or the parsed JSON root is not an object.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("AI reply is empty; paste a response containing a workflow JSON object.")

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

    # 2. Try parsing the entire reply directly as JSON.
    if raw.startswith("{") or raw.startswith("[") or raw.startswith('"'):
        parsed, err = _try_parse_json(raw)
        if err is None:
            if isinstance(parsed, dict):
                return parsed
            raise ValueError(
                f"Extracted JSON must be a JSON object, got {type(parsed).__name__}."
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
            f"Extracted JSON must be a JSON object, got {non_dict_type}."
        )
    if first_json_error is not None:
        raise ValueError(
            f"Invalid JSON in AI reply at line {first_json_error.lineno}, "
            f"column {first_json_error.colno}: {first_json_error.msg}"
        )
    raise ValueError("No valid workflow JSON object found in the AI reply.")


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
    from NepTrainKit.core.cards.params import params_from_dict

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
    hard_limit_outputs: int = DEFAULT_HARD_LIMIT_OUTPUTS,
) -> WorkflowScaleEstimate:
    """Conservatively estimate per-stage and total output structure scale.

    Detects supercell atom-count expansion as well as serial combinatorial
    explosion across chained cards, classifying overall risk as ``low``,
    ``medium``, ``high``, or ``blocked``.
    """
    if input_count < 0:
        raise ValueError(f"input_count must be >= 0, got {input_count}")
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


def _build_normalized_ai_document(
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
    software_version = str(workflow_obj.get("software_version") or "ai-l1")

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
            "origin": AI_L1_ORIGIN,
            "ai_generated": True,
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
    lines.append(f"Status: VALID (workflow_schema={WORKFLOW_SCHEMA_VERSION}, origin={AI_L1_ORIGIN})")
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


def preview_ai_workflow_proposal(
    raw_text: str,
    *,
    input_count: int = 1,
    max_recommended_outputs: int = DEFAULT_MAX_RECOMMENDED_OUTPUTS,
    hard_limit_outputs: int = DEFAULT_HARD_LIMIT_OUTPUTS,
) -> AIWorkflowPreview:
    """Extract, strictly validate, estimate scale, and build a preview for an AI reply.

    When validation succeeds with 0 errors, ``normalized_document`` is populated
    as a canonical ``workflow_schema: 2`` document with top-level provenance
    ``metadata: {"origin": "ai_l1", "ai_generated": True, ...}`` that passes
    both :func:`NepTrainKit.core.workflow.validate_workflow` and desktop
    ``MakeDataWidget`` transactional import.
    """
    try:
        extracted = extract_workflow_json_from_ai_text(raw_text)
    except ValueError as exc:
        err_msg = str(exc)
        return AIWorkflowPreview(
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
        return AIWorkflowPreview(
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
    normalized = _build_normalized_ai_document(extracted, validation, scale)

    # Belt-and-suspenders: ensure the normalized AI document still validates cleanly.
    recheck = validate_workflow(normalized)
    if not recheck.valid:
        recheck_errors = tuple(
            f"[{issue.code}] {issue.path}: {issue.message}" for issue in recheck.errors
        )
        return AIWorkflowPreview(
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
    return AIWorkflowPreview(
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
