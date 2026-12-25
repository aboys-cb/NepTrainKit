"""Headless execution and validation of exported Make Dataset workflows.

This module validates and runs a workflow JSON produced by the Make Dataset
workbench without importing any Qt widget. It mirrors the desktop execution
contract:

1. cards run top to bottom; a failure stops the chain;
2. ``CardGroup`` feeds one shared input to every enabled child and merges the
   results, optionally through its post-merge filter card;
3. ``WorkflowFork`` keeps each branch separate and merges only when enabled.

Every stage keeps its own output, so callers can export one card's result
instead of only the final one.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from importlib import import_module
from pathlib import Path
from typing import Any

from .cards.errors import CardOperationError
from .cards.operation import (
    DatasetOperation,
    GeneratorOperation,
    StructureOperation,
)
from .cards.params import (
    UnsupportedCardFormatError,
    migrate_card_params,
    params_from_dict,
    validate_params_bounds,
)

__all__ = [
    "CARD_REGISTRY",
    "CONTAINER_CARDS",
    "SUPPORTED_WORKFLOW_SCHEMAS",
    "WORKFLOW_OUTPUT_SCOPES",
    "BranchOutput",
    "CardOutput",
    "CardSpec",
    "CardStage",
    "WorkflowError",
    "WorkflowPlan",
    "WorkflowResult",
    "WorkflowRun",
    "WorkflowValidationIssue",
    "WorkflowValidationResult",
    "branch_export_filename",
    "card_operation_type",
    "load_workflow",
    "run_workflow",
    "validate_workflow",
]

#: Container cards that arrange other cards instead of transforming structures.
CONTAINER_CARDS = frozenset({"CardGroup", "WorkflowFork"})

#: Accepted ``workflow_schema`` integer versions.
SUPPORTED_WORKFLOW_SCHEMAS = frozenset({1, 2})
#: Accepted output scope names for :meth:`WorkflowResult.select`.
WORKFLOW_OUTPUT_SCOPES = frozenset({"final", "all", "branches"})
_BRANCH_SLUG_RE = re.compile(r"[^\w\-]+", re.UNICODE)
_DEFAULT_WORKFLOW_SCHEMA = 2
_SUPPORTED_LIBRARY_SCHEMAS = frozenset({1})
_MAX_FORK_BRANCHES = 3
_UNMERGED_FORK_ERROR = (
    "A permanent fork without Merge must be the final workflow node. "
    "Insert an explicit Merge before adding a shared downstream card."
)
_LARGE_COUNT_THRESHOLD = 1000
_LARGE_ATOMS_THRESHOLD = 2000

#: ``card class -> (operation module, operation name, params module, params name, kind)``
#:
#: Kept as data so the headless path imports only the modules a workflow actually
#: uses. Desktop cards use the same operation mapping.
CARD_REGISTRY: dict[str, tuple[str, str, str, str, str]] = {
    "BainPathCard": (
        "NepTrainKit.core.cards.lattice", "BainPathOperation",
        "NepTrainKit.core.cards.lattice", "BainPathParams", "structure",
    ),
    "CellScalingCard": (
        "NepTrainKit.core.cards.lattice", "CellScalingOperation",
        "NepTrainKit.core.cards.lattice", "CellScalingParams", "structure",
    ),
    "CellStrainCard": (
        "NepTrainKit.core.cards.lattice", "CellStrainOperation",
        "NepTrainKit.core.cards.lattice", "CellStrainParams", "structure",
    ),
    "CompositionGradientCard": (
        "NepTrainKit.core.cards.alloy", "CompositionGradientOperation",
        "NepTrainKit.core.cards.alloy", "CompositionGradientParams", "structure",
    ),
    "CompositionSweepCard": (
        "NepTrainKit.core.cards.alloy", "CompositionSweepOperation",
        "NepTrainKit.core.cards.alloy", "CompositionSweepParams", "structure",
    ),
    "ConditionalReplaceCard": (
        "NepTrainKit.core.cards.alloy", "ConditionalReplaceOperation",
        "NepTrainKit.core.cards.alloy", "ConditionalReplaceParams", "structure",
    ),
    "CorrelatedRandomSpinCard": (
        "NepTrainKit.core.cards.magnetism", "CorrelatedRandomSpinOperation",
        "NepTrainKit.core.cards.magnetism", "CorrelatedRandomSpinParams", "structure",
    ),
    "CrystalPrototypeBuilderCard": (
        "NepTrainKit.core.cards.structure", "CrystalPrototypeBuilderOperation",
        "NepTrainKit.core.cards.structure", "CrystalPrototypeBuilderParams", "generator",
    ),
    "FPSFilterDataCard": (
        "NepTrainKit.core.cards.filter", "FPSFilterOperation",
        "NepTrainKit.core.cards.filter", "FPSFilterParams", "dataset",
    ),
    "FiniteCellAlloyOccupancyCard": (
        "NepTrainKit.core.cards.alloy", "FiniteCellAlloyOccupancyOperation",
        "NepTrainKit.core.cards.alloy", "FiniteCellAlloyOccupancyParams", "structure",
    ),
    "FoldedHelixCard": (
        "NepTrainKit.core.cards.magnetism", "FoldedHelixOperation",
        "NepTrainKit.core.cards.magnetism", "FoldedHelixParams", "structure",
    ),
    "GeometryFilterCard": (
        "NepTrainKit.core.cards.filter", "GeometryFilterOperation",
        "NepTrainKit.core.cards.filter", "GeometryFilterParams", "dataset",
    ),
    "GroupLabelCard": (
        "NepTrainKit.core.cards.structure", "GroupLabelOperation",
        "NepTrainKit.core.cards.structure", "GroupLabelParams", "structure",
    ),
    "InsertDefectCard": (
        "NepTrainKit.core.cards.defect", "InsertDefectOperation",
        "NepTrainKit.core.cards.defect", "InsertDefectParams", "structure",
    ),
    "InterfaceLayerMixCard": (
        "NepTrainKit.core.cards.alloy", "InterfaceLayerMixOperation",
        "NepTrainKit.core.cards.alloy", "InterfaceLayerMixParams", "structure",
    ),
    "LayerCopyCard": (
        "NepTrainKit.core.cards.structure", "LayerCopyOperation",
        "NepTrainKit.core.cards.structure", "LayerCopyParams", "structure",
    ),
    "LocalMagneticResponseCard": (
        "NepTrainKit.core.magnetic_response", "MagneticResponseScanOperation",
        "NepTrainKit.core.magnetic_response", "LocalMagneticResponseParams", "structure",
    ),
    "LocalSolvationCard": (
        "NepTrainKit.core.cards.solvation", "LocalSolvationOperation",
        "NepTrainKit.core.cards.solvation", "LocalSolvationParams", "structure",
    ),
    "MagneticMomentRotationCard": (
        "NepTrainKit.core.cards.magnetism", "MagneticMomentRotationOperation",
        "NepTrainKit.core.cards.magnetism", "MagneticMomentRotationParams", "structure",
    ),
    "MagneticOrderCard": (
        "NepTrainKit.core.cards.magnetism", "MagneticOrderOperation",
        "NepTrainKit.core.cards.magnetism", "MagneticOrderParams", "structure",
    ),
    "MagnetoelasticResponseCard": (
        "NepTrainKit.core.magnetic_response", "MagneticResponseScanOperation",
        "NepTrainKit.core.magnetic_response", "MagnetoelasticResponseParams", "structure",
    ),
    "OrderedAlloyPrototypeCard": (
        "NepTrainKit.core.cards.alloy", "OrderedAlloyPrototypeOperation",
        "NepTrainKit.core.cards.alloy", "OrderedAlloyPrototypeParams", "generator",
    ),
    "OrganicMolConfigPBCCard": (
        "NepTrainKit.core.cards.structure", "OrganicMolConfigPBCOperation",
        "NepTrainKit.core.cards.structure", "OrganicMolConfigPBCParams", "structure",
    ),
    "PerturbCard": (
        "NepTrainKit.core.cards.lattice", "PerturbOperation",
        "NepTrainKit.core.cards.lattice", "PerturbParams", "structure",
    ),
    "RandomDopingCard": (
        "NepTrainKit.core.cards.alloy", "RandomDopingOperation",
        "NepTrainKit.core.cards.alloy", "RandomDopingParams", "structure",
    ),
    "RandomOccupancyCard": (
        "NepTrainKit.core.cards.alloy", "RandomOccupancyOperation",
        "NepTrainKit.core.cards.alloy", "RandomOccupancyParams", "structure",
    ),
    "RandomPackingCard": (
        "NepTrainKit.core.cards.structure", "RandomPackingOperation",
        "NepTrainKit.core.cards.structure", "RandomPackingParams", "structure",
    ),
    "RandomSlabCard": (
        "NepTrainKit.core.cards.defect", "RandomSlabOperation",
        "NepTrainKit.core.cards.defect", "RandomSlabParams", "structure",
    ),
    "RandomVacancyCard": (
        "NepTrainKit.core.cards.defect", "RandomVacancyOperation",
        "NepTrainKit.core.cards.defect", "RandomVacancyParams", "structure",
    ),
    "SOCTextureResponseCard": (
        "NepTrainKit.core.magnetic_response", "MagneticResponseScanOperation",
        "NepTrainKit.core.magnetic_response", "TextureMagneticResponseParams", "structure",
    ),
    "SetMagneticMomentsCard": (
        "NepTrainKit.core.cards.magnetism", "SetMagneticMomentsOperation",
        "NepTrainKit.core.cards.magnetism", "SetMagneticMomentsParams", "structure",
    ),
    "ShearAngleCard": (
        "NepTrainKit.core.cards.lattice", "ShearAngleOperation",
        "NepTrainKit.core.cards.lattice", "ShearAngleParams", "structure",
    ),
    "ShearMatrixCard": (
        "NepTrainKit.core.cards.lattice", "ShearMatrixOperation",
        "NepTrainKit.core.cards.lattice", "ShearMatrixParams", "structure",
    ),
    "SmallAngleSpinTiltCard": (
        "NepTrainKit.core.cards.magnetism", "SmallAngleSpinTiltOperation",
        "NepTrainKit.core.cards.magnetism", "SmallAngleSpinTiltParams", "structure",
    ),
    "SolventBoxFillCard": (
        "NepTrainKit.core.cards.solvation", "SolventBoxFillOperation",
        "NepTrainKit.core.cards.solvation", "SolventBoxFillParams", "structure",
    ),
    "SpinDisorderCard": (
        "NepTrainKit.core.cards.magnetism", "SpinDisorderOperation",
        "NepTrainKit.core.cards.magnetism", "SpinDisorderParams", "structure",
    ),
    "SpinSpiralCard": (
        "NepTrainKit.core.cards.magnetism", "SpinSpiralOperation",
        "NepTrainKit.core.cards.magnetism", "SpinSpiralParams", "structure",
    ),
    "StackingFaultCard": (
        "NepTrainKit.core.cards.defect", "StackingFaultOperation",
        "NepTrainKit.core.cards.defect", "StackingFaultParams", "structure",
    ),
    "StrictGSFEPathCard": (
        "NepTrainKit.core.cards.defect", "StrictGSFEPathOperation",
        "NepTrainKit.core.cards.defect", "StrictGSFEPathParams", "structure",
    ),
    "SuperCellCard": (
        "NepTrainKit.core.cards.lattice", "SuperCellOperation",
        "NepTrainKit.core.cards.lattice", "SuperCellParams", "structure",
    ),
    "VacancyDefectCard": (
        "NepTrainKit.core.cards.defect", "VacancyDefectOperation",
        "NepTrainKit.core.cards.defect", "VacancyDefectParams", "structure",
    ),
    "VibrationModePerturbCard": (
        "NepTrainKit.core.cards.structure", "VibrationModePerturbOperation",
        "NepTrainKit.core.cards.structure", "VibrationModePerturbParams", "structure",
    ),
}


def card_operation_type(card_class: str) -> type[StructureOperation | DatasetOperation | GeneratorOperation]:
    """Resolve a registered card's operation without loading the desktop UI."""
    module_path, operation_name, *_ = CARD_REGISTRY[card_class]
    return getattr(import_module(module_path), operation_name)


def _card_params_type(card_class: str) -> type:
    """Resolve a registered card's parameter dataclass without loading Qt."""
    _, _, params_module, params_name, _ = CARD_REGISTRY[card_class]
    return getattr(import_module(params_module), params_name)


def branch_export_filename(
    name: str,
    branch_id: str,
    used: set[str] | None = None,
) -> str:
    """Build a filesystem-safe, unique ``.xyz`` filename for a fork branch."""
    raw_name = str(name or "").strip()
    raw_id = _BRANCH_SLUG_RE.sub("_", str(branch_id or "").strip()).strip("._-") or "branch"
    stem = _BRANCH_SLUG_RE.sub("_", raw_name).strip("._-")
    if not stem or stem in {".", ".."}:
        stem = f"branch_{raw_id}"
    if used is None:
        return f"{stem}.xyz"
    candidate = stem
    if candidate.lower() in used:
        candidate = f"{stem}_{raw_id}"
    suffix = 2
    while candidate.lower() in used:
        candidate = f"{stem}_{raw_id}_{suffix}"
        suffix += 1
    used.add(candidate.lower())
    return f"{candidate}.xyz"


class WorkflowError(ValueError):
    """Report a workflow that cannot be parsed, planned, or executed."""

    def __init__(self, message: str, *, card: str | None = None) -> None:
        self.card = card
        super().__init__(f"{card}: {message}" if card else message)


@dataclass(frozen=True)
class WorkflowValidationIssue:
    """One structured error or warning reported by :func:`validate_workflow`."""

    code: str
    message: str
    path: str = "$"
    card: str | None = None
    severity: str = "error"

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "severity": self.severity,
            "code": self.code,
            "path": self.path,
            "message": self.message,
        }
        if self.card is not None:
            payload["card"] = self.card
        return payload


@dataclass(frozen=True)
class CardSpec:
    """One card entry from an exported workflow document."""

    card_class: str
    enabled: bool = True
    params: dict[str, Any] = field(default_factory=dict)
    children: tuple[CardSpec, ...] = ()
    branches: tuple[tuple[CardSpec, ...], ...] = ()
    branch_metadata: tuple[tuple[str, str], ...] = ()
    filter_card: CardSpec | None = None
    merge_enabled: bool = False

    @property
    def is_container(self) -> bool:
        return self.card_class in CONTAINER_CARDS

    @property
    def kind(self) -> str:
        if self.card_class == "CardGroup":
            return "group"
        if self.card_class == "WorkflowFork":
            return "fork"
        try:
            return CARD_REGISTRY[self.card_class][4]
        except KeyError:
            raise WorkflowError(
                "unknown card class; it may come from a newer version",
                card=self.card_class,
            ) from None

    def requires_input(self) -> bool:
        """Report whether the card cannot produce output without an input set."""
        if self.is_container:
            if self.kind == "fork":
                return any(
                    next((child.requires_input() for child in branch if child.enabled), False)
                    for branch in self.branches
                )
            return any(child.requires_input() for child in self.children if child.enabled)
        return self.kind != "generator"


@dataclass(frozen=True)
class CardStage:
    """One planned execution step, flattened for preview and progress output."""

    index: int
    card_class: str
    label: str
    kind: str
    enabled: bool = True


@dataclass(frozen=True)
class WorkflowPlan:
    """Parsed workflow before execution."""

    schema: int
    software_version: str
    cards: tuple[CardSpec, ...]

    def stages(self) -> list[CardStage]:
        """Flatten enabled cards into the order they will run."""
        stages: list[CardStage] = []
        self._collect(self.cards, stages)
        return stages

    def _collect(self, specs: Sequence[CardSpec], stages: list[CardStage]) -> None:
        for spec in specs:
            if not spec.enabled:
                continue
            # A container's own output only exists after its children have run,
            # so list children first to keep preview order identical to run order
            # (and the same numbering as ``WorkflowResult.outputs(index=...)``).
            if spec.is_container:
                self._collect(spec.children, stages)
                for branch in spec.branches:
                    self._collect(branch, stages)
                if spec.filter_card is not None:
                    self._collect((spec.filter_card,), stages)
            stages.append(
                CardStage(
                    index=len(stages) + 1,
                    card_class=spec.card_class,
                    label=spec.card_class,
                    kind=spec.kind,
                )
            )


@dataclass(frozen=True)
class WorkflowValidationResult:
    """Structured report returned by :func:`validate_workflow`."""

    valid: bool
    schema: int | None = None
    software_version: str = ""
    requires_input: bool | None = None
    stages: tuple[CardStage, ...] = ()
    errors: tuple[WorkflowValidationIssue, ...] = ()
    warnings: tuple[WorkflowValidationIssue, ...] = ()
    plan: WorkflowPlan | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "schema": self.schema,
            "software_version": self.software_version,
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
            "errors": [issue.to_dict() for issue in self.errors],
            "warnings": [issue.to_dict() for issue in self.warnings],
        }


@dataclass
class CardOutput:
    """Outputs produced by one executed card."""

    index: int
    card_class: str
    structures: list[Any]
    #: How many structures reached this card. Generators start from zero.
    input_count: int = 0

    def __len__(self) -> int:
        return len(self.structures)


@dataclass
class BranchOutput:
    """Terminal output produced by one enabled branch of a ``WorkflowFork``."""

    index: int
    branch_id: str
    name: str
    stage_index: int | None
    structures: list[Any]
    input_count: int = 0

    def __len__(self) -> int:
        return len(self.structures)


class WorkflowResult:
    """Collected outputs with per-card and per-branch access.

    A workflow usually ends in a single dataset, but callers often want one
    intermediate stage or separate branch outputs from a ``WorkflowFork``.
    Every stage is retained here instead of only the last.
    """

    def __init__(
        self,
        outputs: Sequence[CardOutput],
        *,
        branch_outputs: Sequence[BranchOutput] = (),
        terminal_unmerged_fork: bool = False,
    ) -> None:
        self.card_outputs: list[CardOutput] = list(outputs)
        self.branch_outputs: list[BranchOutput] = list(branch_outputs)
        self.terminal_unmerged_fork: bool = bool(terminal_unmerged_fork)

    def all(self) -> list[Any]:
        """Return the concatenation of every stage output."""
        merged: list[Any] = []
        for output in self.card_outputs:
            merged.extend(output.structures)
        return merged

    def final(self) -> list[Any]:
        """Return the output of the last executed card."""
        if not self.card_outputs:
            return []
        return list(self.card_outputs[-1].structures)

    def branches(self) -> list[BranchOutput]:
        """Return ordered terminal branch outputs when the workflow ends in a fork."""
        return list(self.branch_outputs)

    def branch_map(self) -> dict[str, list[Any]]:
        """Return terminal branch structures keyed by branch id."""
        mapping: dict[str, list[Any]] = {}
        for branch in self.branch_outputs:
            key = branch.branch_id or str(branch.index)
            if key in mapping:
                key = f"{key}_{branch.index}"
            mapping[key] = list(branch.structures)
        return mapping

    def select(self, scope: str = "final") -> list[Any]:
        """Select structures according to ``scope`` (``final``, ``all``, ``branches``).

        - ``final`` returns the final executed top-level card's output, or when
          the workflow ends in an unmerged ``WorkflowFork(merge=False)``, the
          concatenation of each enabled branch's terminal output.
        - ``branches`` returns the concatenation of each enabled branch's
          terminal output for a workflow ending in a ``WorkflowFork``.
        - ``all`` preserves diagnostic concatenation of every executed stage.
        """
        if scope == "final":
            if self.terminal_unmerged_fork:
                return [
                    structure
                    for branch in self.branch_outputs
                    for structure in branch.structures
                ]
            return self.final()
        if scope == "all":
            return self.all()
        if scope == "branches":
            if not self.branch_outputs:
                raise WorkflowError(
                    "scope 'branches' requires a workflow ending in a WorkflowFork with enabled branches"
                )
            return [
                structure
                for branch in self.branch_outputs
                for structure in branch.structures
            ]
        valid = ", ".join(sorted(WORKFLOW_OUTPUT_SCOPES))
        raise WorkflowError(f"unknown output scope '{scope}'; expected one of: {valid}")

    def outputs(
        self,
        card: str | None = None,
        *,
        index: int | None = None,
    ) -> list[Any]:
        """Return one card's output by class name or 1-based execution index."""
        if card is None and index is None:
            return self.final()
        matches = self.card_outputs
        if card is not None:
            matches = [item for item in matches if item.card_class == card]
        if index is not None:
            matches = [item for item in matches if item.index == index]
        if not matches:
            target = card if card is not None else f"stage {index}"
            raise WorkflowError(
                f"no output for {target}; available: "
                + ", ".join(f"{item.index}:{item.card_class}" for item in self.card_outputs)
            )
        return list(matches[-1].structures)

    def card_names(self) -> list[str]:
        """Return executed card class names in order."""
        return [item.card_class for item in self.card_outputs]


class WorkflowRun:
    """A loaded workflow ready to execute."""

    def __init__(self, plan: WorkflowPlan, source: Path | None = None) -> None:
        self.plan = plan
        self.source = source

    @property
    def cards(self) -> tuple[CardSpec, ...]:
        return self.plan.cards

    def preview(self) -> list[CardStage]:
        """Return the execution plan without running anything."""
        return self.plan.stages()

    def requires_input(self) -> bool:
        """Report whether the workflow needs an input dataset."""
        return next((spec.requires_input() for spec in self.plan.cards if spec.enabled), False)

    def run(
        self,
        structures: Iterable[Any] | None = None,
        *,
        on_stage: Callable[[CardOutput, int, float], None] | None = None,
    ) -> WorkflowResult:
        """Execute the workflow and return every stage output.

        Parameters
        ----------
        structures : Iterable, optional
            Input structures. Cards that only generate ignore it.
        on_stage : callable, optional
            Optional callback invoked after each completed stage as
            ``on_stage(card_output, total_stages, elapsed_seconds)``.

        Returns
        -------
        WorkflowResult
            Per-card outputs plus scope/branch accessors.
        """
        current = list(structures or [])
        outputs: list[CardOutput] = []
        total_stages = len(self.plan.stages())
        branch_outputs: list[BranchOutput] = []
        terminal_unmerged_fork = False
        for spec in self.plan.cards:
            if not spec.enabled:
                continue
            if spec.kind == "fork":
                branch_outputs = []
                terminal_unmerged_fork = not spec.merge_enabled
                current = _run_fork(
                    spec,
                    current,
                    outputs,
                    total_stages=total_stages,
                    on_stage=on_stage,
                    branch_outputs_out=branch_outputs,
                )
            else:
                branch_outputs = []
                terminal_unmerged_fork = False
                current = _run_spec(
                    spec,
                    current,
                    outputs,
                    total_stages=total_stages,
                    on_stage=on_stage,
                )
        return WorkflowResult(
            outputs,
            branch_outputs=branch_outputs,
            terminal_unmerged_fork=terminal_unmerged_fork,
        )


def validate_workflow(payload: str | Path | dict[str, Any]) -> WorkflowValidationResult:
    """Validate a workflow JSON file, text, or mapping without importing Qt.

    Unlike :func:`load_workflow`, this function never raises on untrusted
    documents, syntax errors, or missing files; instead it returns a structured
    :class:`WorkflowValidationResult` with errors, warnings, and stage preview.
    """
    try:
        document, _ = _read_payload(payload)
    except FileNotFoundError as exc:
        target = exc.filename or str(payload)
        return WorkflowValidationResult(
            valid=False,
            errors=(
                WorkflowValidationIssue(
                    code="file-not-found",
                    message=f"workflow file not found: {target}",
                    path="$",
                ),
            ),
        )
    except OSError as exc:
        return WorkflowValidationResult(
            valid=False,
            errors=(
                WorkflowValidationIssue(
                    code="io-error",
                    message=f"cannot read workflow file: {exc.strerror or exc}",
                    path="$",
                ),
            ),
        )
    except json.JSONDecodeError as exc:
        return WorkflowValidationResult(
            valid=False,
            errors=(
                WorkflowValidationIssue(
                    code="invalid-json",
                    message=f"invalid JSON at line {exc.lineno}, column {exc.colno}: {exc.msg}",
                    path="$",
                ),
            ),
        )
    except WorkflowError as exc:
        return WorkflowValidationResult(
            valid=False,
            errors=(
                WorkflowValidationIssue(
                    code="invalid-document",
                    message=str(exc),
                    path="$",
                ),
            ),
        )

    report, _ = _validate_document(document)
    return report


def load_workflow(payload: str | Path | dict[str, Any]) -> WorkflowRun:
    """Load and strictly validate a workflow from a path, JSON text, or mapping.

    Parameters
    ----------
    payload : str | Path | dict
        A path to an exported JSON file, raw JSON text, or a parsed mapping.

    Returns
    -------
    WorkflowRun
        Ready to preview or execute.
    """
    document, source = _read_payload(payload)
    report, first_exc = _validate_document(document)
    if not report.valid:
        if first_exc is not None:
            raise first_exc
        first_error = report.errors[0]
        raise WorkflowError(first_error.message, card=first_error.card)
    assert report.plan is not None
    return WorkflowRun(report.plan, source)


def run_workflow(
    payload: str | Path | dict[str, Any],
    structures: Iterable[Any] | None = None,
) -> WorkflowResult:
    """Load and execute a workflow in one call."""
    return load_workflow(payload).run(structures)


def _read_payload(payload: str | Path | dict[str, Any]) -> tuple[Any, Path | None]:
    if isinstance(payload, Path):
        return json.loads(payload.read_text(encoding="utf-8")), payload
    if isinstance(payload, str):
        text = payload.strip()
        if text.startswith("{") or text.startswith("["):
            return json.loads(text), None
        source = Path(text)
        return json.loads(source.read_text(encoding="utf-8")), source
    if isinstance(payload, dict):
        return payload, None
    raise WorkflowError(
        f"expected a path, JSON text, or mapping, got {type(payload).__name__}"
    )


class _ValidationCollector:
    """Accumulate structured errors/warnings and track the first raised error."""

    def __init__(self) -> None:
        self.errors: list[WorkflowValidationIssue] = []
        self.warnings: list[WorkflowValidationIssue] = []
        self.first_exception: Exception | None = None

    def error(
        self,
        code: str,
        message: str,
        *,
        path: str = "$",
        card: str | None = None,
        exc: Exception | None = None,
    ) -> None:
        self.errors.append(
            WorkflowValidationIssue(
                code=code,
                message=message,
                path=path,
                card=card,
                severity="error",
            )
        )
        if self.first_exception is None:
            self.first_exception = (
                exc if exc is not None else WorkflowError(message, card=card)
            )

    def warning(
        self,
        code: str,
        message: str,
        *,
        path: str = "$",
        card: str | None = None,
    ) -> None:
        self.warnings.append(
            WorkflowValidationIssue(
                code=code,
                message=message,
                path=path,
                card=card,
                severity="warning",
            )
        )


def _validate_document(document: Any) -> tuple[WorkflowValidationResult, Exception | None]:
    collector = _ValidationCollector()

    if not isinstance(document, dict):
        collector.error("invalid-document", "workflow JSON must be a JSON object")
        return (
            WorkflowValidationResult(valid=False, errors=tuple(collector.errors)),
            collector.first_exception,
        )

    if "workflow" in document:
        if "library_schema" in document:
            lib_schema = document["library_schema"]
            if isinstance(lib_schema, bool) or not isinstance(lib_schema, int):
                collector.error(
                    "invalid-library-schema",
                    f"library_schema must be an integer, got {type(lib_schema).__name__} ({lib_schema!r})",
                    path="$.library_schema",
                )
            elif lib_schema not in _SUPPORTED_LIBRARY_SCHEMAS:
                collector.error(
                    "unsupported-library-schema",
                    f"unsupported library_schema {lib_schema}; supported versions are 1",
                    path="$.library_schema",
                )
        workflow = document["workflow"]
        base_path = "$.workflow"
        if not isinstance(workflow, dict):
            collector.error(
                "invalid-workflow-object",
                "workflow JSON does not contain a workflow object",
                path=base_path,
            )
            return (
                WorkflowValidationResult(valid=False, errors=tuple(collector.errors)),
                collector.first_exception,
            )
    else:
        workflow = document
        base_path = "$"

    schema: int | None = _DEFAULT_WORKFLOW_SCHEMA
    if "workflow_schema" in workflow:
        raw_schema = workflow["workflow_schema"]
        if isinstance(raw_schema, bool) or not isinstance(raw_schema, int):
            schema = None
            collector.error(
                "invalid-schema-version",
                f"workflow_schema must be an integer, got {type(raw_schema).__name__} ({raw_schema!r})",
                path=f"{base_path}.workflow_schema",
            )
        elif raw_schema not in SUPPORTED_WORKFLOW_SCHEMAS:
            schema = None
            supported = ", ".join(str(v) for v in sorted(SUPPORTED_WORKFLOW_SCHEMAS))
            collector.error(
                "unsupported-schema-version",
                f"unsupported workflow_schema {raw_schema}; supported versions are {supported}",
                path=f"{base_path}.workflow_schema",
            )
        else:
            schema = raw_schema
            if schema == 1:
                collector.warning(
                    "legacy-schema",
                    "workflow_schema 1 uses legacy format; cards will be migrated automatically",
                    path=f"{base_path}.workflow_schema",
                )

    software_version = ""
    if "software_version" in workflow:
        raw_version = workflow["software_version"]
        if not isinstance(raw_version, str):
            collector.error(
                "invalid-software-version",
                f"software_version must be a string, got {type(raw_version).__name__}",
                path=f"{base_path}.software_version",
            )
        else:
            software_version = raw_version

    cards = workflow.get("cards")
    parsed_cards: list[CardSpec] = []
    if not isinstance(cards, list) or not cards:
        collector.error(
            "missing-cards",
            "workflow JSON does not contain any cards",
            path=f"{base_path}.cards",
        )
    else:
        effective_schema = schema if schema is not None else _DEFAULT_WORKFLOW_SCHEMA
        for index, entry in enumerate(cards):
            spec = _parse_card_checked(
                entry,
                path=f"{base_path}.cards[{index}]",
                schema=effective_schema,
                collector=collector,
            )
            if spec is not None:
                parsed_cards.append(spec)

    enabled_top = [spec for spec in parsed_cards if spec.enabled]
    if any(spec.kind == "fork" and not spec.merge_enabled for spec in enabled_top[:-1]):
        collector.error(
            "unmerged-fork-not-terminal",
            _UNMERGED_FORK_ERROR,
            path=f"{base_path}.cards",
        )
    elif parsed_cards and not enabled_top:
        collector.warning(
            "no-enabled-cards",
            "workflow has no enabled cards and will produce no outputs",
            path=f"{base_path}.cards",
        )

    if collector.errors or schema is None:
        return (
            WorkflowValidationResult(
                valid=False,
                schema=schema,
                software_version=software_version,
                errors=tuple(collector.errors),
                warnings=tuple(collector.warnings),
            ),
            collector.first_exception,
        )

    plan = WorkflowPlan(
        schema=schema,
        software_version=software_version,
        cards=tuple(parsed_cards),
    )
    run = WorkflowRun(plan)
    return (
        WorkflowValidationResult(
            valid=True,
            schema=schema,
            software_version=software_version,
            requires_input=run.requires_input(),
            stages=tuple(run.preview()),
            errors=(),
            warnings=tuple(collector.warnings),
            plan=plan,
        ),
        None,
    )


def _parse_strict_bool(
    mapping: dict[str, Any],
    key: str,
    *,
    default: bool,
    path: str,
    card: str | None,
    collector: _ValidationCollector,
) -> bool:
    if key not in mapping:
        return default
    value = mapping[key]
    if not isinstance(value, bool):
        collector.error(
            "invalid-boolean",
            f"'{key}' must be a boolean, got {type(value).__name__} ({value!r})",
            path=f"{path}.{key}",
            card=card,
        )
        return default
    return value


def _parse_card_enabled(
    entry: dict[str, Any],
    *,
    path: str,
    card: str,
    collector: _ValidationCollector,
) -> bool:
    has_check_state = "check_state" in entry
    has_enabled = "enabled" in entry
    check_state = _parse_strict_bool(
        entry,
        "check_state",
        default=True,
        path=path,
        card=card,
        collector=collector,
    )
    enabled = _parse_strict_bool(
        entry,
        "enabled",
        default=True,
        path=path,
        card=card,
        collector=collector,
    )
    if (
        has_check_state
        and has_enabled
        and isinstance(entry["check_state"], bool)
        and isinstance(entry["enabled"], bool)
        and check_state != enabled
    ):
        collector.error(
            "conflicting-enabled-state",
            "'check_state' and 'enabled' have conflicting values",
            path=path,
            card=card,
        )
    if has_check_state:
        return check_state
    if has_enabled:
        return enabled
    return True


def _parse_fork_merge(
    entry: dict[str, Any],
    *,
    path: str,
    card: str,
    collector: _ValidationCollector,
) -> bool:
    has_merge = "merge" in entry
    has_merge_enabled = "merge_enabled" in entry
    merge = _parse_strict_bool(
        entry,
        "merge",
        default=False,
        path=path,
        card=card,
        collector=collector,
    )
    merge_enabled = _parse_strict_bool(
        entry,
        "merge_enabled",
        default=False,
        path=path,
        card=card,
        collector=collector,
    )
    if (
        has_merge
        and has_merge_enabled
        and isinstance(entry["merge"], bool)
        and isinstance(entry["merge_enabled"], bool)
        and merge != merge_enabled
    ):
        collector.error(
            "conflicting-merge-state",
            "'merge' and 'merge_enabled' have conflicting values",
            path=path,
            card=card,
        )
    if has_merge:
        return merge
    if has_merge_enabled:
        return merge_enabled
    return False


def _parse_card_checked(
    entry: Any,
    *,
    path: str,
    schema: int,
    collector: _ValidationCollector,
    in_container: str | None = None,
) -> CardSpec | None:
    if not isinstance(entry, dict):
        collector.error(
            "invalid-card-entry",
            f"each card entry must be an object, got {type(entry).__name__}",
            path=path,
        )
        return None

    card_class = entry.get("class")
    if not isinstance(card_class, str) or not card_class:
        collector.error(
            "missing-card-class",
            "a card entry is missing its class name",
            path=f"{path}.class",
            card="<unknown>",
        )
        return None

    enabled = _parse_card_enabled(entry, path=path, card=card_class, collector=collector)

    if card_class == "CardGroup":
        if in_container == "CardGroup.filter_card":
            collector.error(
                "invalid-filter-card",
                "CardGroup filter_card must be a dataset filter card, got CardGroup",
                path=path,
                card=card_class,
            )
            return None
        return _parse_group_checked(
            entry,
            enabled=enabled,
            path=path,
            schema=schema,
            collector=collector,
        )

    if card_class == "WorkflowFork":
        if in_container is not None:
            collector.error(
                "invalid-nested-card",
                f"WorkflowFork cannot be nested inside {in_container}",
                path=path,
                card=card_class,
            )
            return None
        return _parse_fork_checked(
            entry,
            enabled=enabled,
            path=path,
            schema=schema,
            collector=collector,
        )

    if card_class not in CARD_REGISTRY:
        collector.error(
            "unknown-card-class",
            "unknown card class; it may come from a newer version",
            path=f"{path}.class",
            card=card_class,
        )
        return None

    kind = CARD_REGISTRY[card_class][4]
    if in_container == "CardGroup.filter_card" and kind != "dataset":
        collector.error(
            "invalid-filter-card",
            f"CardGroup filter_card must be a dataset filter card, got {card_class}",
            path=path,
            card=card_class,
        )
        return None

    try:
        params_type = _card_params_type(card_class)
    except (ImportError, AttributeError) as exc:
        collector.error(
            "card-load-failed",
            f"cannot load its implementation: {exc}",
            path=path,
            card=card_class,
        )
        return None

    # Non-dict ``params`` (except legacy LayerCopyCard string expression_params)
    # is a structural schema error rather than a legacy format issue.
    if (
        "params" in entry
        and entry["params"] is not None
        and not isinstance(entry["params"], dict)
        and not (card_class == "LayerCopyCard" and isinstance(entry["params"], str))
    ):
        collector.error(
            "invalid-params-object",
            "'params' must be an object",
            path=f"{path}.params",
            card=card_class,
        )
        return None

    try:
        migrated_params, migration_warnings, was_migrated = migrate_card_params(
            params_type,
            entry,
            card_name=card_class,
            allow_flat_empty=(schema == 1),
        )
    except UnsupportedCardFormatError as exc:
        collector.error(
            "unsupported-card-format",
            str(exc),
            path=path,
            card=card_class,
            exc=exc,
        )
        return None

    if was_migrated:
        if migration_warnings:
            for note in migration_warnings:
                collector.warning(
                    "legacy-card-migrated",
                    note,
                    path=path,
                    card=card_class,
                )
        else:
            collector.warning(
                "legacy-card-migrated",
                f"{card_class} was migrated from legacy JSON layout; re-save in schema 2 format when convenient.",
                path=path,
                card=card_class,
            )

    try:
        parsed_params = params_from_dict(params_type, migrated_params)
    except UnsupportedCardFormatError as exc:
        collector.error(
            "invalid-card-params",
            str(exc),
            path=f"{path}.params",
            card=card_class,
            exc=exc,
        )
        return None

    bound_errors = validate_params_bounds(params_type, parsed_params)
    for message in bound_errors:
        collector.error(
            "invalid-param-value",
            message,
            path=f"{path}.params",
            card=card_class,
        )
    if bound_errors:
        return None

    _collect_card_safety_warnings(
        card_class,
        parsed_params,
        enabled=enabled,
        path=path,
        collector=collector,
    )

    return CardSpec(
        card_class=card_class,
        enabled=enabled,
        params=migrated_params,
    )


def _parse_group_checked(
    entry: dict[str, Any],
    *,
    enabled: bool,
    path: str,
    schema: int,
    collector: _ValidationCollector,
) -> CardSpec | None:
    children: list[CardSpec] = []
    if "card_list" in entry:
        raw_children = entry["card_list"]
        if not isinstance(raw_children, list):
            collector.error(
                "invalid-card-list",
                "child card list must be an array",
                path=f"{path}.card_list",
                card="CardGroup",
            )
            raw_children = []
    else:
        raw_children = []

    for index, child_entry in enumerate(raw_children):
        child = _parse_card_checked(
            child_entry,
            path=f"{path}.card_list[{index}]",
            schema=schema,
            collector=collector,
            in_container="CardGroup",
        )
        if child is not None:
            children.append(child)

    filter_spec: CardSpec | None = None
    if "filter_card" in entry and entry["filter_card"] is not None:
        filter_entry = entry["filter_card"]
        if not isinstance(filter_entry, dict):
            collector.error(
                "invalid-filter-card",
                f"'filter_card' must be an object or null, got {type(filter_entry).__name__}",
                path=f"{path}.filter_card",
                card="CardGroup",
            )
        else:
            filter_spec = _parse_card_checked(
                filter_entry,
                path=f"{path}.filter_card",
                schema=schema,
                collector=collector,
                in_container="CardGroup.filter_card",
            )

    if enabled and not any(child.enabled for child in children):
        collector.warning(
            "empty-container",
            "CardGroup has no enabled child cards",
            path=f"{path}.card_list",
            card="CardGroup",
        )

    return CardSpec(
        card_class="CardGroup",
        enabled=enabled,
        children=tuple(children),
        filter_card=filter_spec,
    )


def _parse_fork_checked(
    entry: dict[str, Any],
    *,
    enabled: bool,
    path: str,
    schema: int,
    collector: _ValidationCollector,
) -> CardSpec | None:
    merge_enabled = _parse_fork_merge(
        entry,
        path=path,
        card="WorkflowFork",
        collector=collector,
    )

    if "branches" in entry:
        raw_branches = entry["branches"]
        if not isinstance(raw_branches, list):
            collector.error(
                "invalid-branches",
                f"'branches' must be an array, got {type(raw_branches).__name__}",
                path=f"{path}.branches",
                card="WorkflowFork",
            )
            raw_branches = []
        elif len(raw_branches) > _MAX_FORK_BRANCHES:
            collector.error(
                "too-many-branches",
                f"WorkflowFork supports at most {_MAX_FORK_BRANCHES} branches, got {len(raw_branches)}",
                path=f"{path}.branches",
                card="WorkflowFork",
            )
    else:
        raw_branches = []

    parsed_branches: list[tuple[CardSpec, ...]] = []
    parsed_branch_metadata: list[tuple[str, str]] = []
    for branch_index, branch in enumerate(raw_branches):
        branch_path = f"{path}.branches[{branch_index}]"
        if not isinstance(branch, dict):
            collector.error(
                "invalid-branch-entry",
                f"each fork branch must be an object, got {type(branch).__name__}",
                path=branch_path,
                card="WorkflowFork",
            )
            continue

        branch_enabled = _parse_strict_bool(
            branch,
            "enabled",
            default=True,
            path=branch_path,
            card="WorkflowFork",
            collector=collector,
        )

        raw_id = branch.get("id")
        branch_id = (
            str(raw_id).strip()
            if isinstance(raw_id, str) and raw_id.strip()
            else chr(ord("A") + branch_index)
        )
        raw_name = branch.get("name")
        branch_name = (
            str(raw_name).strip()
            if isinstance(raw_name, str) and raw_name.strip()
            else f"Branch {branch_id}"
        )

        if "cards" in branch:
            raw_branch_cards = branch["cards"]
            if not isinstance(raw_branch_cards, list):
                collector.error(
                    "invalid-branch-cards",
                    "child card list must be an array",
                    path=f"{branch_path}.cards",
                    card="WorkflowFork",
                )
                raw_branch_cards = []
        else:
            raw_branch_cards = []

        branch_specs: list[CardSpec] = []
        for card_index, child_entry in enumerate(raw_branch_cards):
            child = _parse_card_checked(
                child_entry,
                path=f"{branch_path}.cards[{card_index}]",
                schema=schema,
                collector=collector,
                in_container="WorkflowFork",
            )
            if child is not None:
                branch_specs.append(child)

        if branch_enabled:
            parsed_branches.append(tuple(branch_specs))
            parsed_branch_metadata.append((branch_id, branch_name))
            if enabled and not any(child.enabled for child in branch_specs):
                collector.warning(
                    "empty-branch",
                    f"enabled fork branch {branch_index + 1} has no enabled cards",
                    path=branch_path,
                    card="WorkflowFork",
                )

    if enabled and not parsed_branches:
        collector.warning(
            "empty-container",
            "WorkflowFork has no enabled branches",
            path=f"{path}.branches",
            card="WorkflowFork",
        )

    return CardSpec(
        card_class="WorkflowFork",
        enabled=enabled,
        branches=tuple(parsed_branches),
        branch_metadata=tuple(parsed_branch_metadata),
        merge_enabled=merge_enabled,
    )


def _collect_card_safety_warnings(
    card_class: str,
    params: Any,
    *,
    enabled: bool,
    path: str,
    collector: _ValidationCollector,
) -> None:
    if not enabled:
        return

    if card_class == "FPSFilterDataCard":
        from ..paths import BUNDLED_NEP89_TOKEN, resolve_model_path

        nep_path = str(params.nep_path).strip()
        if nep_path and nep_path != BUNDLED_NEP89_TOKEN:
            resolved = resolve_model_path(nep_path)
            if not resolved.is_file():
                collector.warning(
                    "missing-external-file",
                    f"NEP model file does not exist locally: {nep_path}",
                    path=f"{path}.params.nep_path",
                    card=card_class,
                )
            elif Path(nep_path).is_absolute():
                collector.warning(
                    "non-portable-path",
                    f"NEP model uses a machine-local absolute path: {nep_path}",
                    path=f"{path}.params.nep_path",
                    card=card_class,
                )
        existing_path = str(params.existing_dataset_path).strip()
        if existing_path and not Path(existing_path).expanduser().is_file():
            collector.warning(
                "missing-external-file",
                f"existing dataset file does not exist locally: {existing_path}",
                path=f"{path}.params.existing_dataset_path",
                card=card_class,
            )

    if card_class in ("RandomVacancyCard", "RandomDopingCard") and not params.rules:
        collector.warning(
            "empty-rules",
            f"{card_class} has no rules configured and will fail when executed",
            path=f"{path}.params.rules",
            card=card_class,
        )

    for attr in (
        "max_num",
        "max_outputs",
        "max_structures",
        "perturb_per_frame",
        "samples",
        "structure_count",
    ):
        value = getattr(params, attr, None)
        if isinstance(value, int) and value > _LARGE_COUNT_THRESHOLD:
            collector.warning(
                "large-output-risk",
                f"{attr}={value} may generate a very large number of structures",
                path=f"{path}.params.{attr}",
                card=card_class,
            )

    max_atoms = getattr(params, "max_atoms", None)
    if isinstance(max_atoms, int) and max_atoms > _LARGE_ATOMS_THRESHOLD:
        collector.warning(
            "large-output-risk",
            f"max_atoms={max_atoms} may generate very large supercells",
            path=f"{path}.params.max_atoms",
            card=card_class,
        )


def _record_stage(
    outputs: list[CardOutput],
    card_class: str,
    structures: list[Any],
    input_count: int,
    elapsed: float,
    *,
    total_stages: int = 0,
    on_stage: Callable[[CardOutput, int, float], None] | None = None,
) -> CardOutput:
    stage = CardOutput(
        index=len(outputs) + 1,
        card_class=card_class,
        structures=structures,
        input_count=input_count,
    )
    outputs.append(stage)
    if on_stage is not None:
        on_stage(stage, total_stages, elapsed)
    return stage


def _run_spec(
    spec: CardSpec,
    incoming: list[Any],
    outputs: list[CardOutput],
    *,
    total_stages: int = 0,
    on_stage: Callable[[CardOutput, int, float], None] | None = None,
) -> list[Any]:
    """Execute one spec, appending every produced stage to ``outputs``."""
    kind = spec.kind

    if kind == "group":
        return _run_group(
            spec,
            incoming,
            outputs,
            total_stages=total_stages,
            on_stage=on_stage,
        )

    if kind == "fork":
        return _run_fork(
            spec,
            incoming,
            outputs,
            total_stages=total_stages,
            on_stage=on_stage,
        )

    start = time.perf_counter()
    produced = _execute_card(spec, incoming)
    _record_stage(
        outputs,
        spec.card_class,
        produced,
        len(incoming),
        time.perf_counter() - start,
        total_stages=total_stages,
        on_stage=on_stage,
    )
    return produced


def _execute_card(spec: CardSpec, incoming: list[Any]) -> list[Any]:
    _, _, params_module, params_name, kind = CARD_REGISTRY[spec.card_class]

    try:
        operation_type = card_operation_type(spec.card_class)
        params_type = getattr(import_module(params_module), params_name)
    except (ImportError, AttributeError) as exc:
        raise WorkflowError(f"cannot load its implementation: {exc}", card=spec.card_class) from exc

    params = params_from_dict(params_type, spec.params)
    operation = operation_type()

    if kind == "generator":
        return list(operation.generate(params))

    if kind == "dataset":
        return list(operation.run_dataset(incoming, params))

    if not isinstance(operation, StructureOperation):
        raise WorkflowError(
            f"unsupported operation type {type(operation).__name__}",
            card=spec.card_class,
        )

    produced: list[Any] = []
    for structure in incoming:
        try:
            produced.extend(operation.run_structure(structure, params))
        except CardOperationError as exc:
            raise WorkflowError(str(exc), card=spec.card_class) from exc
        except Exception as exc:  # noqa: BLE001 - report the failing card
            raise WorkflowError(
                f"{type(exc).__name__}: {exc}",
                card=spec.card_class,
            ) from exc
    return produced


def _run_group(
    spec: CardSpec,
    incoming: list[Any],
    outputs: list[CardOutput],
    *,
    total_stages: int = 0,
    on_stage: Callable[[CardOutput, int, float], None] | None = None,
) -> list[Any]:
    """Run every enabled child on the shared input and merge the results."""
    start = time.perf_counter()
    merged: list[Any] = []
    for child in spec.children:
        if not child.enabled:
            continue
        merged.extend(
            _run_spec(
                child,
                list(incoming),
                outputs,
                total_stages=total_stages,
                on_stage=on_stage,
            )
        )

    if spec.filter_card is not None and spec.filter_card.enabled:
        merged = _run_spec(
            spec.filter_card,
            merged,
            outputs,
            total_stages=total_stages,
            on_stage=on_stage,
        )

    _record_stage(
        outputs,
        spec.card_class,
        merged,
        len(incoming),
        time.perf_counter() - start,
        total_stages=total_stages,
        on_stage=on_stage,
    )
    return merged


def _run_fork(
    spec: CardSpec,
    incoming: list[Any],
    outputs: list[CardOutput],
    *,
    total_stages: int = 0,
    on_stage: Callable[[CardOutput, int, float], None] | None = None,
    branch_outputs_out: list[BranchOutput] | None = None,
) -> list[Any]:
    """Run each branch independently; merge only when the fork asks for it."""
    start = time.perf_counter()
    branch_results: list[list[Any]] = []
    for branch_pos, branch in enumerate(spec.branches):
        if branch_pos < len(spec.branch_metadata):
            branch_id, branch_name = spec.branch_metadata[branch_pos]
        else:
            branch_id = chr(ord("A") + branch_pos)
            branch_name = f"Branch {branch_id}"
        enabled = [child for child in branch if child.enabled]
        if not enabled:
            if branch_outputs_out is not None:
                branch_outputs_out.append(
                    BranchOutput(
                        index=len(branch_outputs_out) + 1,
                        branch_id=branch_id,
                        name=branch_name,
                        stage_index=None,
                        structures=[],
                        input_count=len(incoming),
                    )
                )
            continue
        terminal = list(incoming)
        for child in enabled:
            terminal = _run_spec(
                child,
                terminal,
                outputs,
                total_stages=total_stages,
                on_stage=on_stage,
            )
        terminal_stage_index = outputs[-1].index if outputs else None
        branch_results.append(terminal)
        if branch_outputs_out is not None:
            branch_outputs_out.append(
                BranchOutput(
                    index=len(branch_outputs_out) + 1,
                    branch_id=branch_id,
                    name=branch_name,
                    stage_index=terminal_stage_index,
                    structures=list(terminal),
                    input_count=len(incoming),
                )
            )

    if not spec.merge_enabled:
        # Independent terminal outputs remain accessible via branch_outputs and stage records.
        _record_stage(
            outputs,
            spec.card_class,
            [],
            len(incoming),
            time.perf_counter() - start,
            total_stages=total_stages,
            on_stage=on_stage,
        )
        return []

    merged: list[Any] = []
    for produced in branch_results:
        merged.extend(produced)
    _record_stage(
        outputs,
        spec.card_class,
        merged,
        len(incoming),
        time.perf_counter() - start,
        total_stages=total_stages,
        on_stage=on_stage,
    )
    return merged
