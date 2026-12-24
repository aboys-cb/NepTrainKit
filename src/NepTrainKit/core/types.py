#!/usr/bin/env python 
# -*- coding: utf-8 -*-
"""Common pure-Python enums, dataclasses, and parsers used across the core package.

This module intentionally stays free of Qt imports so headless CLI, audit, and
validation workflows can import it without requiring GUI libraries.

Examples
--------
>>> from NepTrainKit.core.types import NepBackend
>>> NepBackend.AUTO.value
'auto'
"""
import re
import sys
from dataclasses import dataclass
from enum import Enum

from NepTrainKit.config import Config

if sys.version_info >= (3, 11):
    from enum import StrEnum          # 3.11+
else:
    from enum import Enum
    class StrEnum(str, Enum):         # Fallback for Python 3.10-
        pass

class ForcesMode(StrEnum):
    """How to visualise forces in plots."""
    Raw = "Raw"
    Norm = "Norm"


def parse_forces_mode(value, fallback: ForcesMode = ForcesMode.Raw) -> ForcesMode:
    """Parse a config value into :class:`ForcesMode`.

    Accepts both canonical values (``"Raw"``, ``"Norm"``) and enum-like
    strings such as ``"ForcesMode.Norm"`` produced by ``str(ForcesMode.Norm)``.
    """
    if isinstance(value, ForcesMode):
        return value

    text = str(value or "").strip()
    if not text:
        return fallback

    try:
        return ForcesMode(text)
    except Exception:
        pass

    if "." in text:
        name = text.split(".")[-1].strip()
        if name:
            try:
                return ForcesMode[name]
            except Exception:
                pass

    match = re.search(r"ForcesMode\.([A-Za-z_]+)", text)
    if match:
        try:
            return ForcesMode[match.group(1)]
        except Exception:
            pass

    lower = text.lower()
    for mode in ForcesMode:
        if lower in {mode.value.lower(), mode.name.lower()}:
            return mode

    return fallback

class CanvasMode(StrEnum):
    """Preferred canvas backend for visualisation."""
    AUTO = "auto"
    VISPY = "vispy"
    PYQTGRAPH = "pyqtgraph"

class SearchType(StrEnum):
    """Structure search attribute family."""
    TAG = "Config_type"
    FORMULA = "formula"
    ELEMENTS = "elements"
    EXPRESSION = "expression"


class FilterLogic(StrEnum):
    """How enabled structure-filter conditions are combined."""

    ALL = "all"
    ANY = "any"


class FilterField(StrEnum):
    """Supported fields in the composite structure filter."""

    CONFIG_TYPE = "config_type"
    FORMULA = "formula"
    ELEMENT_REQUIRED = "element_required"
    ELEMENT_EXCLUDED = "element_excluded"
    ELEMENT_ALLOWED = "element_allowed"
    EXPRESSION = "expression"


class TextMatchMode(StrEnum):
    """Text comparison used by Config type and Formula conditions."""

    CONTAINS = "contains"
    EXACT = "exact"
    PREFIX = "prefix"
    SUFFIX = "suffix"
    REGEX = "regex"


@dataclass(frozen=True)
class StructureFilterCondition:
    """One independently editable structure-filter condition."""

    condition_id: str
    field: FilterField
    enabled: bool = True
    text_values: tuple[str, ...] = ()
    match_mode: TextMatchMode | None = None
    case_sensitive: bool = False
    negated: bool = False

    def to_dict(self) -> dict:
        return {
            "condition_id": self.condition_id,
            "field": self.field.value,
            "enabled": self.enabled,
            "text_values": list(self.text_values),
            "match_mode": self.match_mode.value if self.match_mode is not None else None,
            "case_sensitive": self.case_sensitive,
            "negated": self.negated,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "StructureFilterCondition":
        mode = data.get("match_mode")
        return cls(
            condition_id=str(data.get("condition_id", "")),
            field=FilterField(data.get("field", FilterField.CONFIG_TYPE.value)),
            enabled=bool(data.get("enabled", True)),
            text_values=tuple(str(value) for value in data.get("text_values", ())),
            match_mode=TextMatchMode(mode) if mode else None,
            case_sensitive=bool(data.get("case_sensitive", False)),
            negated=bool(data.get("negated", False)),
        )


@dataclass(frozen=True)
class StructureFilterSpec:
    """Typed composite query used as the single source of filter state."""

    conditions: tuple[StructureFilterCondition, ...] = ()
    logic: FilterLogic = FilterLogic.ALL

    def enabled_conditions(self) -> tuple[StructureFilterCondition, ...]:
        return tuple(condition for condition in self.conditions if condition.enabled)

    def is_empty(self) -> bool:
        return not any(
            condition.enabled and any(str(value).strip() for value in condition.text_values)
            for condition in self.conditions
        )

    def to_dict(self) -> dict:
        return {
            "logic": self.logic.value,
            "conditions": [condition.to_dict() for condition in self.conditions],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "StructureFilterSpec":
        return cls(
            conditions=tuple(
                StructureFilterCondition.from_dict(condition)
                for condition in data.get("conditions", ())
            ),
            logic=FilterLogic(data.get("logic", FilterLogic.ALL.value)),
        )


@dataclass(frozen=True)
class StructureFilterResult:
    """Cached result produced by evaluating one structure-filter snapshot."""

    indices: tuple[int, ...]
    active_count: int
    dataset_version: int | None
    elapsed_ms: float
    spec: StructureFilterSpec


class FieldValueShape(StrEnum):
    """Shape category for numeric fields used by distribution analysis."""
    SCALAR = "scalar"
    VECTOR3 = "vector3"
    VECTORN = "vectorn"
    TENSOR = "tensor"


class FieldDomain(StrEnum):
    """Data domain for a field."""
    STRUCTURE = "structure"
    ATOM = "atom"


class DistributionGroupMode(StrEnum):
    """Grouping mode for distribution analysis."""
    FORMULA = "formula"
    ELEMENT = "element"
    VALUE_VIEW = "value_view"
    CUSTOM = "custom"


class DistributionValueView(StrEnum):
    """Value source to visualise in distribution analysis."""
    REFERENCE = "reference"
    PREDICTION = "prediction"
    ERROR = "error"


class DistributionScope(StrEnum):
    """Structure scope for distribution analysis."""
    ACTIVE = "active"
    SELECTED = "selected"


class DistributionSelectMode(StrEnum):
    """Selection merge policy when applying a picked histogram bin."""
    REPLACE = "replace"
    ADD = "add"
    INTERSECT = "intersect"


class DistributionCurveStyle(StrEnum):
    """Curve overlay mode for histogram plots in distribution analysis."""
    NONE = "none"
    KDE = "kde"
    NORMAL = "normal"


class NepBackend(StrEnum):
    """NEP calculator backend preference."""
    AUTO = "auto"
    CPU = "cpu"
    CUDA = "cuda"


def parse_nep_backend(
    value,
    *,
    fallback: NepBackend | None = None,
) -> NepBackend:
    """Parse a backend value, preserving legacy ``gpu`` fallback behavior."""

    if isinstance(value, NepBackend):
        return value

    text = str(value or "").strip()
    if not text:
        return fallback or NepBackend.AUTO

    normalized = text.lower()
    if "." in normalized:
        normalized = normalized.rsplit(".", 1)[-1]
    if normalized == "gpu":
        normalized = NepBackend.AUTO.value

    try:
        return NepBackend(normalized)
    except ValueError:
        if fallback is not None:
            return fallback
        raise


def get_configured_nep_backend(
    fallback: NepBackend = NepBackend.AUTO,
) -> NepBackend:
    """Return the configured backend and persist its canonical spelling."""

    raw = Config.get("nep", "backend", fallback.value)
    backend = parse_nep_backend(raw, fallback=fallback)
    if str(raw).strip().lower() != backend.value:
        Config.set("nep", "backend", backend.value)
    return backend


class DataPrecision(StrEnum):
    """Storage precision preference for imported numeric dataset values."""

    FLOAT32 = "float32"
    FLOAT64 = "float64"


def parse_data_precision(value, fallback: DataPrecision = DataPrecision.FLOAT32) -> DataPrecision:
    """Parse a config value into :class:`DataPrecision`."""

    if isinstance(value, DataPrecision):
        return value

    text = str(value or "").strip()
    if not text:
        return fallback

    try:
        return DataPrecision(text)
    except Exception:
        pass

    if "." in text:
        name = text.split(".")[-1].strip()
        if name:
            try:
                return DataPrecision[name]
            except Exception:
                pass

    lower = text.lower()
    for precision in DataPrecision:
        if lower in {precision.value.lower(), precision.name.lower()}:
            return precision

    return fallback
