#!/usr/bin/env python
"""Pure-Python structure and atom query expression engine.

This module implements AST normalisation, validation, field discovery,
quantifier evaluation, and completion-vocabulary generation for NepTrainKit
query expressions without any Qt/PySide6 dependencies. It can operate on full
``ResultData`` objects as well as lightweight headless structure collections.
"""

from __future__ import annotations

import ast
from contextlib import contextmanager
import re
import threading
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, is_dataclass, replace
from typing import Any

import numpy as np
import numpy.typing as npt

from NepTrainKit.core.structure import atomic_numbers
from NepTrainKit.core.types import FieldDomain, FieldValueShape

__all__ = [
    "ALLOWED_QUANTIFIERS",
    "ALWAYS_AVAILABLE_BUILTIN_TOKENS",
    "BUILTIN_TOKENS",
    "ELEMENT_PREFIXES",
    "PLOT_COORDINATE_TOKENS",
    "VALUE_VIEWS",
    "DatasetExpressionEvaluator",
    "ParsedQueryExpression",
    "PlotQueryContext",
    "QueryFieldSpec",
    "active_plot_context",
    "active_structure_indices",
    "apply_expression_reduction",
    "atomic_expression_values",
    "build_expression_builtin_values",
    "build_expression_completer_cache",
    "classify_field_shape",
    "component_names",
    "contains_numeric_component_reference",
    "dataset_expression_values",
    "discover_expression_fields",
    "eval_expression_ast",
    "eval_expression_quantifier",
    "evaluate_dataset_expression",
    "expression_alias",
    "expression_ast_chain",
    "expression_component_aliases",
    "expression_component_values",
    "expression_reference_chains",
    "expression_uses_plot_coordinates",
    "get_active_plot_context",
    "is_allowed_expression_node",
    "is_expression_predicate",
    "normalise_element_symbol",
    "normalise_expression_text",
    "parse_expression",
    "resolve_expression_component",
    "resolve_expression_reference",
    "truncate_counter",
    "validate_expression_element_usage",
]

BUILTIN_TOKENS: tuple[str, ...] = (
    "index",
    "natoms",
    "n_atoms",
    "volume",
    "a",
    "b",
    "c",
    "alpha",
    "beta",
    "gamma",
    "spin_natoms",
    "energy",
    "energy_per_atom",
    "has_energy",
    "has_forces",
    "has_virial",
    "has_bec",
)

BUILTIN_TOKEN_SET: frozenset[str] = frozenset(BUILTIN_TOKENS)

PLOT_COORDINATE_TOKENS: frozenset[str] = frozenset({"x", "y"})

ALWAYS_AVAILABLE_BUILTIN_TOKENS: frozenset[str] = frozenset(
    {
        "index",
        "natoms",
        "n_atoms",
        "volume",
        "a",
        "b",
        "c",
        "alpha",
        "beta",
        "gamma",
        "spin_natoms",
    }
)

_STRUCTURE_LEVEL_BUILTINS: frozenset[str] = frozenset(
    {
        "volume",
        "spin_natoms",
        "energy",
        "energy_per_atom",
        "has_energy",
        "has_forces",
        "has_virial",
        "has_bec",
    }
)

ELEMENT_PREFIXES: frozenset[str] = frozenset({"count", "frac", "has"})
VALUE_VIEWS: frozenset[str] = frozenset({"ref", "pred", "err"})
ALLOWED_QUANTIFIERS: frozenset[str] = frozenset({"any", "all"})

_RAW_VECTOR_DATASET_ATTRS: Mapping[str, tuple[str, ...]] = {
    "force": ("_force_vector_dataset",),
    "mforce": ("_mforce_vector_dataset", "_spin_force_vector_dataset"),
}

_NUMERIC_COMPONENT_RE = re.compile(
    r"\b[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*\.\d+\b"
)

_ALLOWED_AST_NODES = (
    ast.Expression,
    ast.BoolOp,
    ast.Compare,
    ast.Load,
    ast.Constant,
    ast.UnaryOp,
    ast.BinOp,
    ast.And,
    ast.Or,
    ast.Not,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.UAdd,
    ast.USub,
)


@dataclass(frozen=True)
class PlotQueryContext:
    """Immutable snapshot of active-plot scatter coordinates aligned to structure indices."""

    x: npt.NDArray[np.float64]
    y: npt.NDArray[np.float64]
    structure_index: npt.NDArray[np.int64]
    plot_key: Any = None


_PLOT_CONTEXT_LOCAL = threading.local()


def get_active_plot_context() -> Any:
    """Return the thread-local active plot context, or ``None`` when unset."""
    stack = getattr(_PLOT_CONTEXT_LOCAL, "stack", None)
    if stack:
        return stack[-1]
    return None


@contextmanager
def active_plot_context(plot_context: Any) -> Iterator[None]:
    """Bind ``plot_context`` on the current thread for expression evaluation."""
    stack = getattr(_PLOT_CONTEXT_LOCAL, "stack", None)
    if stack is None:
        stack = []
        _PLOT_CONTEXT_LOCAL.stack = stack
    stack.append(plot_context)
    try:
        yield
    finally:
        stack.pop()


def expression_uses_plot_coordinates(expr: str) -> bool:
    """Return True when ``expr`` references active-plot ``x`` or ``y`` coordinates."""
    try:
        parsed = parse_expression(expr)
    except ValueError:
        return False
    return any(
        chain and chain[0].lower() in PLOT_COORDINATE_TOKENS
        for chain in parsed.references
    )


def _normalize_plot_context(
    plot_context: Any,
    active_indices: npt.NDArray[np.int64],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.int64]]:
    """Extract 1-D ``(x, y, structure_index)`` arrays filtered to ``active_indices``."""
    if isinstance(plot_context, Mapping):
        raw_x = plot_context.get("x")
        raw_y = plot_context.get("y")
        raw_sids = plot_context.get("structure_index")
    else:
        raw_x = getattr(plot_context, "x", None)
        raw_y = getattr(plot_context, "y", None)
        raw_sids = getattr(plot_context, "structure_index", None)
    if raw_x is None or raw_y is None:
        raise ValueError("Active plot context must provide 'x' and 'y' coordinate arrays.")
    x_arr = np.asarray(raw_x, dtype=np.float64).reshape(-1)
    y_arr = np.asarray(raw_y, dtype=np.float64).reshape(-1)
    if raw_sids is None:
        if x_arr.size == active_indices.size:
            sids = active_indices.copy()
        else:
            sids = np.arange(min(x_arr.size, y_arr.size), dtype=np.int64)
    else:
        sids = np.asarray(raw_sids, dtype=np.int64).reshape(-1)
    limit = min(x_arr.size, y_arr.size, sids.size)
    if limit <= 0:
        return (
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.int64),
        )
    x_arr = x_arr[:limit]
    y_arr = y_arr[:limit]
    sids = sids[:limit]
    in_scope = np.isin(sids, active_indices)
    return x_arr[in_scope], y_arr[in_scope], sids[in_scope]


@dataclass(frozen=True)
class QueryFieldSpec:
    """Pure-Python field descriptor mirroring ``FieldSpec`` for headless queries."""

    key: str
    source: str
    shape: FieldValueShape
    components: tuple[str, ...]
    has_prediction_pair: bool
    unit_guess: str = "unknown"
    domain: FieldDomain = FieldDomain.ATOM
    label: str = ""


@dataclass(frozen=True)
class ParsedQueryExpression:
    """Validated query expression AST and extracted field reference metadata."""

    raw: str
    normalized: str
    tree: ast.Expression
    body: ast.AST
    references: frozenset[tuple[str, ...]]
    dynamic_field_needed: bool


def expression_alias(text: str) -> str:
    """Normalise an arbitrary field title or property name into an expression alias."""
    return re.sub(r"[^0-9A-Za-z_]+", "_", str(text or "").strip().lower()).strip("_")


def expression_component_aliases(components: Sequence[str]) -> tuple[str, ...]:
    """Deduplicate component names case-insensitively while preserving order."""
    seen: set[str] = set()
    result: list[str] = []
    for comp in components:
        comp_text = str(comp or "").strip()
        if not comp_text:
            continue
        key = comp_text.lower()
        if key in seen:
            continue
        seen.add(key)
        result.append(comp_text)
    return tuple(result)


def normalise_element_symbol(symbol: str) -> str:
    """Return canonical element symbol casing (e.g. ``'fe'`` -> ``'Fe'``)."""
    text = str(symbol or "").strip()
    if not text:
        return ""
    if len(text) == 1:
        return text.upper()
    return text[0].upper() + text[1:].lower()


_TENSOR_COMPONENTS = ("xx", "xy", "xz", "yx", "yy", "yz", "zx", "zy", "zz")


def component_names(n_comp: int, field: str = "") -> tuple[str, ...]:
    """Return component names for flattened numeric vectors."""
    n_comp = int(max(1, n_comp))
    if n_comp == 1:
        return ("value",)
    if n_comp == 3:
        return ("x", "y", "z")
    if n_comp == 6:
        return ("xx", "yy", "zz", "xy", "yz", "zx")
    if n_comp == 9 and field.lower() in ("virial", "stress"):
        return _TENSOR_COMPONENTS
    return tuple(f"c{i}" for i in range(n_comp))


def classify_field_shape(n_comp: int, rank: int) -> FieldValueShape:
    """Classify a flattened numeric field by component count and array rank."""
    n_comp = int(max(1, n_comp))
    rank = int(max(1, rank))
    if n_comp == 1:
        return FieldValueShape.SCALAR
    if n_comp == 3:
        return FieldValueShape.VECTOR3
    if rank > 2:
        return FieldValueShape.TENSOR
    return FieldValueShape.VECTORN


def truncate_counter(data: Mapping[str, int], max_items: int) -> tuple[dict[str, int], bool]:
    """Return a stable top-N projection sorted by ``(-count, key)``."""
    if max_items is None or max_items <= 0:
        return {}, bool(data)
    if len(data) <= max_items:
        return dict(data), False
    items = sorted(data.items(), key=lambda kv: (-int(kv[1]), str(kv[0])))
    return dict(items[:max_items]), True


def normalise_expression_text(expr: str) -> str:
    """Normalise boolean operators (``AND/OR/NOT/&&/||/!``) to Python syntax."""
    text = str(expr or "").strip()
    text = re.sub(r"\bAND\b", " and ", text, flags=re.IGNORECASE)
    text = re.sub(r"\bOR\b", " or ", text, flags=re.IGNORECASE)
    text = re.sub(r"\bNOT\b", " not ", text, flags=re.IGNORECASE)
    text = text.replace("&&", " and ")
    text = text.replace("||", " or ")
    text = re.sub(r"(?<![<>=!])!(?!=)", " not ", text)
    return text.strip()


def contains_numeric_component_reference(expr: str) -> bool:
    """Return whether ``expr`` contains a forbidden numeric component suffix like ``.1``."""
    return bool(_NUMERIC_COMPONENT_RE.search(str(expr or "")))


def expression_ast_chain(node: ast.AST) -> tuple[str, ...] | None:
    """Extract a dotted identifier chain from ``ast.Name`` / ``ast.Attribute`` nodes."""
    if isinstance(node, ast.Name):
        return (node.id,)
    if isinstance(node, ast.Attribute):
        base = expression_ast_chain(node.value)
        if base is None:
            return None
        return (*base, node.attr)
    return None


def expression_reference_chains(node: ast.AST) -> set[tuple[str, ...]]:
    """Return expression field references without counting nested attributes twice."""
    chain = expression_ast_chain(node)
    if chain is not None:
        return {chain}
    refs: set[tuple[str, ...]] = set()
    children = node.args if isinstance(node, ast.Call) else ast.iter_child_nodes(node)
    for child in children:
        refs.update(expression_reference_chains(child))
    return refs


def validate_expression_element_usage(node: ast.AST, in_quantifier: bool = False) -> None:
    """Keep the element field categorical and scoped to atom predicates."""
    chain = expression_ast_chain(node)
    if chain is not None:
        if tuple(part.lower() for part in chain[:2]) == ("atomic", "element"):
            raise ValueError(
                "atomic.element requires == or != with a quoted element symbol inside any/all."
            )
        return
    if isinstance(node, ast.Compare):
        operands = [node.left, *node.comparators]
        is_element = [
            tuple(part.lower() for part in (expression_ast_chain(value) or ()))
            == ("atomic", "element")
            for value in operands
        ]
        for index, op in enumerate(node.ops):
            if not (is_element[index] or is_element[index + 1]):
                continue
            if not in_quantifier or not isinstance(op, (ast.Eq, ast.NotEq)):
                raise ValueError(
                    "atomic.element requires == or != with a quoted element symbol inside any/all."
                )
            for position in (index, index + 1):
                if is_element[position]:
                    continue
                value = operands[position]
                if not isinstance(value, ast.Constant) or not isinstance(value.value, str):
                    raise ValueError(
                        "atomic.element must be compared with a quoted element symbol, for example 'Fe'."
                    )
                if value.value not in atomic_numbers:
                    raise ValueError(
                        f"Unknown element symbol: {value.value}. Use standard capitalization, for example 'Fe'."
                    )
        for value, categorical in zip(operands, is_element):
            if not categorical:
                validate_expression_element_usage(value, in_quantifier)
        return
    children = node.args if isinstance(node, ast.Call) else ast.iter_child_nodes(node)
    for child in children:
        validate_expression_element_usage(child, in_quantifier or isinstance(node, ast.Call))


def is_allowed_expression_node(node: ast.AST) -> bool:
    """Return whether ``node`` and all descendants belong to the safe expression AST subset."""
    chain = expression_ast_chain(node)
    if chain is not None:
        return True
    if isinstance(node, ast.Call):
        return (
            isinstance(node.func, ast.Name)
            and node.func.id in ALLOWED_QUANTIFIERS
            and len(node.args) == 1
            and not node.keywords
            and not any(isinstance(child, ast.Call) for child in ast.walk(node.args[0]))
            and is_expression_predicate(node.args[0])
            and is_allowed_expression_node(node.args[0])
        )
    if not isinstance(node, _ALLOWED_AST_NODES):
        return False
    if isinstance(node, ast.BoolOp) and not isinstance(node.op, (ast.And, ast.Or)):
        return False
    if isinstance(node, ast.UnaryOp) and not isinstance(node.op, (ast.UAdd, ast.USub, ast.Not)):
        return False
    if isinstance(node, ast.BinOp) and not isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
        return False
    if isinstance(node, ast.Compare):
        if not all(isinstance(op, (ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE)) for op in node.ops):
            return False
    return all(is_allowed_expression_node(child) for child in ast.iter_child_nodes(node))


def is_expression_predicate(node: ast.AST) -> bool:
    """Return whether an expression node has explicit boolean semantics."""
    chain = expression_ast_chain(node)
    if chain is not None:
        root = chain[0].lower()
        return root in {"has_energy", "has_forces", "has_virial", "has_bec"} or (
            root == "has" and len(chain) == 2
        )
    if isinstance(node, ast.Call):
        return is_allowed_expression_node(node)
    if isinstance(node, ast.Compare):
        return True
    if isinstance(node, ast.BoolOp):
        return all(is_expression_predicate(value) for value in node.values)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return is_expression_predicate(node.operand)
    return False


def parse_expression(expr: str) -> ParsedQueryExpression:
    """Parse and validate a structure/atom query expression string."""
    raw = str(expr or "")
    text = normalise_expression_text(raw)
    if contains_numeric_component_reference(text):
        raise ValueError("Numeric component suffixes are not supported in expressions.")
    try:
        parsed = ast.parse(text, mode="eval")
    except SyntaxError as exc:
        raise ValueError("Invalid expression syntax.") from exc
    if not is_allowed_expression_node(parsed):
        raise ValueError("Expression contains unsupported syntax.")
    validate_expression_element_usage(parsed.body)
    references = expression_reference_chains(parsed.body)
    if not references:
        raise ValueError("Expression must reference at least one structure field.")
    if not is_expression_predicate(parsed.body):
        raise ValueError(
            "Expression must be a condition. Add a comparison, for example: natoms > 100."
        )
    dynamic_field_needed = any(
        chain
        and (
            (
                chain[0].lower() not in BUILTIN_TOKEN_SET
                and chain[0].lower() not in ELEMENT_PREFIXES
                and chain[0].lower() not in PLOT_COORDINATE_TOKENS
            )
            or (chain[0].lower() in BUILTIN_TOKEN_SET and len(chain) > 1)
        )
        for chain in references
    )
    return ParsedQueryExpression(
        raw=raw,
        normalized=text,
        tree=parsed,
        body=parsed.body,
        references=frozenset(references),
        dynamic_field_needed=dynamic_field_needed,
    )


def _all_structures(dataset: Any) -> Sequence[Any]:
    structure_container = getattr(dataset, "structure", None)
    if structure_container is not None:
        all_data = getattr(structure_container, "all_data", None)
        if all_data is not None:
            return all_data
    structures = getattr(dataset, "structures", None)
    if structures is not None:
        return structures
    if isinstance(dataset, Sequence) and not isinstance(dataset, (str, bytes, bytearray)):
        return dataset
    return ()


def active_structure_indices(
    dataset: Any,
    structure_indices: Sequence[int] | npt.NDArray[Any] | None = None,
) -> npt.NDArray[np.int64]:
    """Return active structure indices for a ``ResultData`` or pure-Python collection."""
    normalizer = getattr(dataset, "_normalize_structure_indices", None)
    if callable(normalizer):
        return np.asarray(normalizer(structure_indices), dtype=np.int64).reshape(-1)
    structure_container = getattr(dataset, "structure", None)
    if structure_container is not None:
        now_indices = getattr(structure_container, "now_indices", None)
        if now_indices is not None:
            active = np.asarray(now_indices, dtype=np.int64).reshape(-1).copy()
        else:
            all_data = getattr(structure_container, "all_data", None)
            active = np.arange(len(all_data) if all_data is not None else 0, dtype=np.int64)
    else:
        all_data = _all_structures(dataset)
        active = np.arange(len(all_data), dtype=np.int64)
    if active.size == 0 or structure_indices is None:
        return active
    idx = np.asarray(structure_indices, dtype=np.int64).ravel()
    if idx.size == 0:
        return np.array([], dtype=np.int64)
    return np.intersect1d(active, idx, assume_unique=False)


def _discover_dataset_field_specs(dataset: Any) -> tuple[list[Any], dict[str, Any]]:
    discover = getattr(dataset, "_discover_dataset_field_specs", None)
    if callable(discover):
        return discover()
    specs: list[QueryFieldSpec] = []
    lookup: dict[str, Any] = {}
    used_keys: set[str] = set()
    try:
        datasets_iter = getattr(dataset, "datasets", ()) or ()
    except Exception:
        datasets_iter = ()
    for sub in datasets_iter:
        try:
            title = str(getattr(sub, "title", "") or "").strip()
        except Exception:
            title = ""
        if not title or title == "descriptor":
            continue
        now_data = getattr(sub, "now_data", None)
        if now_data is None or getattr(now_data, "size", 0) == 0:
            continue
        cols = int(getattr(sub, "cols", 0) or 0)
        if cols <= 0:
            continue
        try:
            groups = np.asarray(sub.group_array.now_data, dtype=np.int64).reshape(-1)
            per_atom = bool(groups.size and np.unique(groups).size != groups.size)
        except Exception:
            per_atom = False
        base_key = f"dataset:{title}"
        key = base_key
        suffix = 2
        while key in used_keys:
            key = f"{base_key}#{suffix}"
            suffix += 1
        used_keys.add(key)
        spec = QueryFieldSpec(
            key=key,
            source="dataset",
            shape=classify_field_shape(cols, rank=2),
            components=component_names(cols, title),
            has_prediction_pair=True,
            unit_guess="unknown",
            domain=FieldDomain.ATOM if per_atom else FieldDomain.STRUCTURE,
            label=title,
        )
        specs.append(spec)
        lookup[key] = sub
    return specs, lookup


def _discover_atomic_property_specs(
    dataset: Any,
    structure_indices: npt.NDArray[np.int64],
) -> list[Any]:
    discover = getattr(dataset, "_discover_atomic_property_specs", None)
    if callable(discover):
        return discover(structure_indices)
    if structure_indices.size == 0:
        return []
    all_structures = _all_structures(dataset)
    blacklist = {"species", "species_id", "pos"}
    stats: dict[str, dict[str, Any]] = {}
    for idx in structure_indices.tolist():
        structure = all_structures[int(idx)]
        props = getattr(structure, "atomic_properties", {}) or {}
        n_atoms = int(len(structure))
        for prop_key, prop_val in props.items():
            name = str(prop_key)
            if name in blacklist:
                continue
            try:
                arr = np.asarray(prop_val)
            except Exception:
                continue
            if arr.size == 0 or not np.issubdtype(arr.dtype, np.number):
                continue
            if arr.ndim == 0:
                continue
            if int(arr.shape[0]) != n_atoms:
                continue
            n_comp = int(np.prod(arr.shape[1:])) if arr.ndim > 1 else 1
            entry = stats.setdefault(
                name,
                {"n_comp": n_comp, "max_rank": int(arr.ndim), "compatible": True},
            )
            if int(entry["n_comp"]) != n_comp:
                entry["compatible"] = False
            entry["max_rank"] = max(int(entry["max_rank"]), int(arr.ndim))
    specs: list[QueryFieldSpec] = []
    for prop_key in sorted(stats.keys()):
        entry = stats[prop_key]
        if not bool(entry.get("compatible", False)):
            continue
        n_comp = int(entry.get("n_comp", 1) or 1)
        rank = int(entry.get("max_rank", 1) or 1)
        specs.append(
            QueryFieldSpec(
                key=f"atomic:{prop_key}",
                source="atomic_property",
                shape=classify_field_shape(n_comp, rank),
                components=component_names(n_comp),
                has_prediction_pair=False,
                unit_guess="unknown",
                domain=FieldDomain.ATOM,
                label=prop_key,
            )
        )
    return specs


def discover_expression_fields(
    dataset: Any,
    structure_indices: npt.NDArray[np.int64],
) -> tuple[dict[str, tuple[Any, Any]], dict[str, tuple[Any, str]]]:
    """Discover expression aliases for dataset outputs and numeric atomic properties."""
    dataset_specs, dataset_lookup = _discover_dataset_field_specs(dataset)
    dataset_fields: dict[str, tuple[Any, Any]] = {}
    for spec in dataset_specs:
        alias = expression_alias(spec.label or spec.key.split(":", 1)[-1])
        sub_dataset = dataset_lookup.get(spec.key)
        if alias and sub_dataset is not None and alias not in dataset_fields:
            dataset_fields[alias] = (spec, sub_dataset)
    atomic_fields: dict[str, tuple[Any, str]] = {}
    for spec in _discover_atomic_property_specs(dataset, structure_indices):
        prop_name = spec.key.split(":", 1)[-1]
        alias = expression_alias(prop_name)
        if alias and alias not in atomic_fields:
            atomic_fields[alias] = (spec, prop_name)
    return dataset_fields, atomic_fields


def _discover_dataset_fields(
    dataset: Any,
    structure_indices: npt.NDArray[np.int64],
) -> tuple[dict[str, tuple[Any, Any]], dict[str, tuple[Any, str]]]:
    hook = getattr(dataset, "_discover_expression_fields", None)
    if callable(hook):
        return hook(structure_indices)
    return discover_expression_fields(dataset, structure_indices)


def build_expression_builtin_values(
    dataset: Any,
    active_indices: npt.NDArray[np.int64],
    references: set[tuple[str, ...]] | frozenset[tuple[str, ...]] | None = None,
) -> tuple[dict[str, npt.NDArray[Any]], dict[str, dict[str, npt.NDArray[Any]]]]:
    """Build built-in scalar and element-composition arrays for ``active_indices``."""
    if references is None:
        requested_builtins = set(BUILTIN_TOKEN_SET)
        requested_elements: set[str] | None = None
    else:
        requested_builtins = {
            chain[0].lower()
            for chain in references
            if chain and chain[0].lower() in BUILTIN_TOKEN_SET
        }
        requested_elements = {
            normalise_element_symbol(chain[1])
            for chain in references
            if len(chain) == 2 and chain[0].lower() in ELEMENT_PREFIXES
        }

    all_structures = _all_structures(dataset)
    needs_structures = references is None or bool(
        requested_builtins.intersection(_STRUCTURE_LEVEL_BUILTINS) or requested_elements
    )
    structures = [all_structures[int(i)] for i in active_indices.tolist()] if needs_structures else []

    if {"natoms", "n_atoms"}.intersection(requested_builtins) or requested_elements:
        try:
            natoms = np.asarray(dataset.atoms_num_list[active_indices], dtype=np.float64)
        except Exception:
            source = structures or [all_structures[int(i)] for i in active_indices.tolist()]
            natoms = np.array([int(len(s)) for s in source], dtype=np.float64)
    else:
        natoms = np.array([], dtype=np.float64)

    abcs = np.empty((0, 3), dtype=np.float64)
    if active_indices.size and {"a", "b", "c"}.intersection(requested_builtins):
        abcs_attr = getattr(dataset, "abcs", None)
        if abcs_attr is not None:
            try:
                abcs = np.asarray(abcs_attr[active_indices], dtype=np.float64)
            except Exception:
                abcs = np.empty((0, 3), dtype=np.float64)
        if abcs.size == 0:
            source = structures or [all_structures[int(i)] for i in active_indices.tolist()]
            abcs = np.asarray([s.abc for s in source], dtype=np.float64).reshape(-1, 3)

    angles = np.empty((0, 3), dtype=np.float64)
    if active_indices.size and {"alpha", "beta", "gamma"}.intersection(requested_builtins):
        angles_attr = getattr(dataset, "angles", None)
        if angles_attr is not None:
            try:
                angles = np.asarray(angles_attr[active_indices], dtype=np.float64)
            except Exception:
                angles = np.empty((0, 3), dtype=np.float64)
        if angles.size == 0:
            source = structures or [all_structures[int(i)] for i in active_indices.tolist()]
            angles = np.asarray([s.angles for s in source], dtype=np.float64).reshape(-1, 3)

    def safe_scalar(getter: Callable[[Any], float]) -> npt.NDArray[np.float64]:
        values: list[float] = []
        for structure in structures:
            try:
                values.append(float(getter(structure)))
            except Exception:
                values.append(float("nan"))
        return np.asarray(values, dtype=np.float64)

    builtin_values: dict[str, npt.NDArray[Any]] = {}
    if "index" in requested_builtins:
        builtin_values["index"] = active_indices.astype(np.float64)
    if "natoms" in requested_builtins:
        builtin_values["natoms"] = natoms
    if "n_atoms" in requested_builtins:
        builtin_values["n_atoms"] = natoms
    if "volume" in requested_builtins:
        builtin_values["volume"] = np.array(
            [float(getattr(s, "volume", np.nan)) for s in structures], dtype=np.float64
        )
    if "a" in requested_builtins:
        builtin_values["a"] = abcs[:, 0] if abcs.size else np.array([], dtype=np.float64)
    if "b" in requested_builtins:
        builtin_values["b"] = abcs[:, 1] if abcs.size else np.array([], dtype=np.float64)
    if "c" in requested_builtins:
        builtin_values["c"] = abcs[:, 2] if abcs.size else np.array([], dtype=np.float64)
    if "alpha" in requested_builtins:
        builtin_values["alpha"] = angles[:, 0] if angles.size else np.array([], dtype=np.float64)
    if "beta" in requested_builtins:
        builtin_values["beta"] = angles[:, 1] if angles.size else np.array([], dtype=np.float64)
    if "gamma" in requested_builtins:
        builtin_values["gamma"] = angles[:, 2] if angles.size else np.array([], dtype=np.float64)
    if "spin_natoms" in requested_builtins:
        builtin_values["spin_natoms"] = np.array(
            [int(getattr(s, "spin_num", 0) or 0) for s in structures], dtype=np.float64
        )
    if "energy" in requested_builtins:
        builtin_values["energy"] = safe_scalar(lambda s: s.energy)
    if "energy_per_atom" in requested_builtins:
        builtin_values["energy_per_atom"] = safe_scalar(lambda s: s.per_atom_energy)
    if "has_energy" in requested_builtins:
        builtin_values["has_energy"] = np.array(
            [bool(getattr(s, "has_energy", False)) for s in structures], dtype=bool
        )
    if "has_forces" in requested_builtins:
        builtin_values["has_forces"] = np.array(
            [bool(getattr(s, "has_forces", False)) for s in structures], dtype=bool
        )
    if "has_virial" in requested_builtins:
        builtin_values["has_virial"] = np.array(
            [bool(getattr(s, "has_virial", False)) for s in structures], dtype=bool
        )
    if "has_bec" in requested_builtins:
        builtin_values["has_bec"] = np.array(
            [bool(getattr(s, "has_bec", False)) for s in structures], dtype=bool
        )

    count_values: dict[str, npt.NDArray[np.float64]] = {}
    frac_values: dict[str, npt.NDArray[np.float64]] = {}
    has_values: dict[str, npt.NDArray[np.bool_]] = {}
    element_set: set[str] = set()
    counters: list[Counter[str]] = []
    cached_element_counts: dict[str, npt.NDArray[np.int32]] | None = None

    if requested_elements is not None and requested_elements:
        try:
            structure_container = getattr(dataset, "structure", None)
            if structure_container is not None:
                active_now = np.asarray(
                    structure_container.group_array.now_data, dtype=np.int64
                ).reshape(-1)
                if active_now.shape == active_indices.shape and np.array_equal(
                    active_now, active_indices
                ):
                    cached_element_counts = structure_container.get_element_count_cache(
                        requested_elements
                    )
        except Exception:
            cached_element_counts = None

    if cached_element_counts is not None:
        element_set = {e for e in requested_elements if e}
    elif requested_elements is None or requested_elements:
        for structure in structures:
            try:
                cnt = Counter(
                    normalise_element_symbol(str(elem)) for elem in structure.elements
                )
            except Exception:
                cnt = Counter()
            counters.append(cnt)
            element_set.update(normalise_element_symbol(e) for e in cnt.keys())

    if requested_elements is not None:
        element_set = {e for e in requested_elements if e}

    for elem in sorted(e for e in element_set if e):
        if cached_element_counts is not None:
            counts = np.asarray(
                cached_element_counts.get(
                    elem, np.zeros(active_indices.shape[0], dtype=np.int32)
                ),
                dtype=np.float64,
            )
        else:
            counts = np.asarray(
                [float(counter.get(elem, 0)) for counter in counters], dtype=np.float64
            )
        count_values[elem] = counts
        with np.errstate(divide="ignore", invalid="ignore"):
            frac_values[elem] = np.divide(
                counts,
                natoms,
                out=np.zeros_like(counts, dtype=np.float64),
                where=natoms > 0,
            )
        has_values[elem] = counts > 0

    return builtin_values, {"count": count_values, "frac": frac_values, "has": has_values}


def build_expression_completer_cache(
    dataset: Any,
    max_items: int = 50000,
    *,
    plot_context: Any = None,
) -> dict[str, int]:
    """Build expression-completion candidate tokens and structure counts."""
    active_indices = active_structure_indices(dataset, None)
    if active_indices.size == 0:
        return {}
    all_structures = _all_structures(dataset)
    structures = [all_structures[int(i)] for i in active_indices.tolist()]
    dataset_fields, atomic_fields = _discover_dataset_fields(dataset, active_indices)
    cache: dict[str, int] = {}

    def add_candidate(token: str, weight: int) -> None:
        key = str(token or "").strip()
        if not key:
            return
        cache[key] = int(weight)

    active_count = int(active_indices.shape[0])
    builtin_values, element_values = build_expression_builtin_values(dataset, active_indices)
    for token in BUILTIN_TOKENS:
        values = np.asarray(builtin_values.get(token, np.array([], dtype=np.float64)))
        if values.dtype == np.bool_:
            count = int(np.count_nonzero(values))
        else:
            count = int(np.count_nonzero(np.isfinite(values)))
        if token in ALWAYS_AVAILABLE_BUILTIN_TOKENS:
            count = active_count
        add_candidate(token, count)

    for elem, values in element_values.get("count", {}).items():
        count = int(np.count_nonzero(np.asarray(values, dtype=np.float64) > 0))
        add_candidate(f"count.{elem}", count)
        add_candidate(f"frac.{elem}", count)
        add_candidate(f"has.{elem}", count)

    for alias, (spec, sub_dataset) in dataset_fields.items():
        value_count = 0
        try:
            row_sids = np.asarray(sub_dataset.group_array.now_data, dtype=np.int64).reshape(-1)
            if row_sids.size > 0:
                value_count = int(np.unique(row_sids[np.isin(row_sids, active_indices)]).shape[0])
        except Exception:
            value_count = 0
        if value_count <= 0:
            value_count = active_count
        components = list(spec.components)
        if not components:
            components = list(component_names(1))
        if len(components) == 1:
            add_candidate(alias, value_count)
        views = ("ref", "pred", "err") if bool(spec.has_prediction_pair) else ("ref",)
        for view in views:
            if len(components) == 1:
                add_candidate(f"{alias}.{view}", value_count)
                continue
            for comp in expression_component_aliases(components):
                add_candidate(f"{alias}.{view}.{comp}", value_count)
            add_candidate(f"{alias}.{view}.norm", value_count)
        if len(components) > 1:
            for comp in expression_component_aliases(components):
                add_candidate(f"{alias}.{comp}", value_count)
            add_candidate(f"{alias}.norm", value_count)

    for alias, (spec, prop_name) in atomic_fields.items():
        value_count = 0
        for structure in structures:
            props = getattr(structure, "atomic_properties", {}) or {}
            if prop_name in props:
                value_count += 1
        if value_count <= 0:
            value_count = active_count
        components = list(spec.components)
        if not components:
            components = list(component_names(1))
        add_candidate(f"atomic.{alias}", value_count)
        if len(components) == 1:
            continue
        for comp in expression_component_aliases(components):
            add_candidate(f"atomic.{alias}.{comp}", value_count)
        add_candidate(f"atomic.{alias}.norm", value_count)

    add_candidate("atomic.element", active_count)
    effective_plot = (
        plot_context
        if plot_context is not None
        else get_active_plot_context() or getattr(dataset, "_active_plot_context", None)
    )
    if effective_plot is not None:
        add_candidate("x", active_count)
        add_candidate("y", active_count)
    return dict(truncate_counter(cache, max_items)[0])


def resolve_expression_component(
    token: str | None,
    components: Sequence[str],
    label: str,
) -> tuple[str, int | None]:
    """Resolve an optional component suffix (``None``, ``'norm'``, or component name)."""
    if token is None:
        if len(components) == 1:
            return "value", 0
        raise ValueError(f"Field '{label}' requires an explicit component or '.norm'.")
    norm_token = token.lower()
    if norm_token == "norm":
        return "norm", None
    if norm_token.isdigit():
        raise ValueError(f"Numeric component suffixes are not supported for field '{label}'.")
    if tuple(components) == _TENSOR_COMPONENTS and re.fullmatch(r"c[0-8]", norm_token):
        return "component", int(norm_token[1])
    for idx, comp in enumerate(components):
        if norm_token == str(comp).lower():
            return "component", idx
    raise ValueError(f"Unknown component '{token}' for field '{label}'.")


def expression_component_values(
    matrix: npt.NDArray[np.float64],
    selector: tuple[str, int | None],
) -> npt.NDArray[np.float64]:
    """Extract a 1-D vector of component or Euclidean-norm values from a 2-D matrix."""
    mode, comp_index = selector
    if mode == "norm":
        return np.linalg.norm(matrix, axis=1)
    assert comp_index is not None
    return matrix[:, comp_index]


def apply_expression_reduction(
    matrix: npt.NDArray[np.float64],
    selector: tuple[str, int | None],
    aggregate_atomwise: bool,
) -> float:
    """Reduce a matrix of values to a single per-structure scalar."""
    if matrix.size == 0:
        return float("nan")
    values = expression_component_values(matrix, selector)
    if values.size == 0:
        return float("nan")
    if aggregate_atomwise:
        return float(np.max(np.abs(values)))
    return float(values[0])


def dataset_expression_values(
    sub_dataset: Any,
    spec: Any,
    component_token: str | None,
    view: str,
    active_indices: npt.NDArray[np.int64],
    atomwise: bool = False,
) -> npt.NDArray[np.float64] | dict[int, npt.NDArray[np.float64]]:
    """Extract structure-reduced or per-atom values from a dataset table."""
    try:
        rows = np.asarray(sub_dataset.now_data)
        row_sids = np.asarray(sub_dataset.group_array.now_data, dtype=np.int64).reshape(-1)
    except Exception as exc:
        raise ValueError(f"Failed to read dataset '{spec.label or spec.key}'.") from exc
    if rows.size == 0 or row_sids.size == 0:
        return (
            {}
            if atomwise and spec.domain == FieldDomain.ATOM
            else np.full(active_indices.shape[0], np.nan, dtype=np.float64)
        )
    if rows.ndim == 1:
        rows = rows.reshape(-1, 1)
    limit = min(rows.shape[0], row_sids.shape[0])
    rows = rows[:limit]
    row_sids = row_sids[:limit]
    scope_mask = np.isin(row_sids, active_indices)
    if not np.any(scope_mask):
        return (
            {}
            if atomwise and spec.domain == FieldDomain.ATOM
            else np.full(active_indices.shape[0], np.nan, dtype=np.float64)
        )
    rows = rows[scope_mask]
    row_sids = row_sids[scope_mask]
    cols = int(getattr(sub_dataset, "cols", 0) or 0)
    if cols > 0:
        ref = np.asarray(rows[:, sub_dataset.x_cols], dtype=np.float64)
        pred = np.asarray(rows[:, sub_dataset.y_cols], dtype=np.float64)
        if ref.ndim == 1:
            ref = ref.reshape(-1, 1)
        if pred.ndim == 1:
            pred = pred.reshape(-1, 1)
        if view == "pred":
            values = pred
        elif view == "err":
            values = pred - ref
        else:
            values = ref
    else:
        if view != "ref":
            raise ValueError(f"Field '{spec.label or spec.key}' does not support '.{view}'.")
        values = np.asarray(rows, dtype=np.float64).reshape(rows.shape[0], -1)
    components = list(spec.components) or list(
        component_names(int(values.shape[1]) if values.ndim == 2 else 1)
    )
    selector = resolve_expression_component(component_token, components, spec.label or spec.key)
    sid_to_pos = {int(sid): pos for pos, sid in enumerate(active_indices.tolist())}
    grouped: dict[int, list[int]] = {}
    for ridx, sid_raw in enumerate(row_sids.tolist()):
        sid = int(sid_raw)
        if sid in sid_to_pos:
            grouped.setdefault(sid, []).append(ridx)
    if atomwise and spec.domain == FieldDomain.ATOM:
        return {
            sid: expression_component_values(values[indices], selector)
            for sid, indices in grouped.items()
        }
    out = np.full(active_indices.shape[0], np.nan, dtype=np.float64)
    aggregate_atomwise = spec.domain == FieldDomain.ATOM
    for sid, indices in grouped.items():
        out[sid_to_pos[sid]] = apply_expression_reduction(
            values[indices], selector, aggregate_atomwise
        )
    return out


def atomic_expression_values(
    dataset: Any,
    prop_name: str,
    spec: Any,
    component_token: str | None,
    active_indices: npt.NDArray[np.int64],
    atomwise: bool = False,
) -> npt.NDArray[np.float64] | dict[int, npt.NDArray[np.float64]]:
    """Extract structure-reduced or per-atom values from ``structure.atomic_properties``."""
    all_structures = _all_structures(dataset)
    components = list(spec.components)
    selector = resolve_expression_component(component_token, components, f"atomic.{prop_name}")
    out: Any = {} if atomwise else np.full(active_indices.shape[0], np.nan, dtype=np.float64)
    for pos, sid in enumerate(active_indices.tolist()):
        structure = all_structures[int(sid)]
        props = getattr(structure, "atomic_properties", {}) or {}
        if prop_name not in props:
            continue
        try:
            arr = np.asarray(props[prop_name], dtype=np.float64)
        except Exception:
            continue
        if arr.size == 0:
            continue
        matrix = arr.reshape(arr.shape[0], -1)
        if atomwise:
            out[int(sid)] = expression_component_values(matrix, selector)
        else:
            out[pos] = apply_expression_reduction(matrix, selector, True)
    return out


def resolve_expression_reference(
    dataset: Any,
    chain: tuple[str, ...],
    builtin_values: Mapping[str, npt.NDArray[Any]],
    element_values: Mapping[str, Mapping[str, npt.NDArray[Any]]],
    dataset_fields: Mapping[str, tuple[Any, Any]],
    atomic_fields: Mapping[str, tuple[Any, str]],
    active_indices: npt.NDArray[np.int64],
    atomwise: bool = False,
) -> npt.NDArray[Any] | dict[int, npt.NDArray[Any]]:
    """Resolve a dotted field reference chain into structure-level or per-atom arrays."""
    if not chain:
        raise ValueError("Empty expression reference.")
    parts = [str(raw) for raw in chain]
    base = parts[0].lower()
    if base in ELEMENT_PREFIXES:
        if len(parts) != 2:
            raise ValueError(f"'{base}' expects an element symbol like '{base}.Fe'.")
        symbol = normalise_element_symbol(parts[1])
        values = element_values.get(base, {}).get(symbol)
        if values is None:
            raise ValueError(f"Unknown element symbol in expression: {parts[1]}")
        return values
    if base == "atomic":
        if len(parts) < 2:
            raise ValueError("Atomic expression fields must use 'atomic.<name>'.")
        alias = expression_alias(parts[1])
        if alias == "element":
            if not atomwise or len(parts) != 2:
                raise ValueError(
                    "atomic.element is only available inside any/all and does not support suffixes."
                )
            all_structures = _all_structures(dataset)
            return {
                int(sid): np.asarray(all_structures[int(sid)].elements, dtype=str).reshape(-1)
                for sid in active_indices
            }
        entry = atomic_fields.get(alias)
        if entry is None:
            raise ValueError(f"Unknown atomic field: {parts[1]}")
        spec, prop_name = entry
        tail = parts[2:]
        if tail and tail[0].lower() in VALUE_VIEWS:
            raise ValueError(f"Atomic field 'atomic.{alias}' does not support value views.")
        component_token = tail[0] if tail else None
        if len(tail) > 1:
            raise ValueError(f"Unsupported suffix for atomic field 'atomic.{alias}'.")
        return atomic_expression_values(
            dataset, prop_name, spec, component_token, active_indices, atomwise=atomwise
        )
    if base in PLOT_COORDINATE_TOKENS:
        if len(parts) > 1:
            raise ValueError(
                f"Plot coordinate '{parts[0]}' does not support attribute '{parts[1]}'."
            )
        if base in builtin_values:
            value = builtin_values[base]
            if atomwise and isinstance(value, dict):
                return value
            if not atomwise and not isinstance(value, dict):
                return value
        raise ValueError("Active plot coordinates ('x', 'y') require an active plot context.")
    if base in builtin_values:
        if len(parts) == 1:
            return builtin_values[base]
        if base in dataset_fields and parts[1].lower() in VALUE_VIEWS:
            spec, sub_dataset = dataset_fields[base]
            tail = parts[2:]
            component_token = tail[0] if tail else None
            if len(tail) > 1:
                raise ValueError(f"Unsupported suffix for field '{base}'.")
            return dataset_expression_values(
                sub_dataset, spec, component_token, parts[1].lower(), active_indices, atomwise=atomwise
            )
        raise ValueError(f"Builtin field '{base}' does not support attribute '{parts[1]}'.")
    entry = dataset_fields.get(base)
    if entry is not None:
        spec, sub_dataset = entry
        tail = parts[1:]
        view = "ref"
        if tail and tail[0].lower() in VALUE_VIEWS:
            if not bool(spec.has_prediction_pair):
                raise ValueError(f"Field '{base}' does not support value views.")
            view = tail[0].lower()
            tail = tail[1:]
        component_token = tail[0] if tail else None
        if len(tail) > 1:
            raise ValueError(f"Unsupported suffix for field '{base}'.")
        return dataset_expression_values(
            sub_dataset, spec, component_token, view, active_indices, atomwise=atomwise
        )
    raise ValueError(f"Unknown field in expression: {parts[0]}")


def _replace_field_spec(spec: Any, **updates: Any) -> Any:
    if is_dataclass(spec):
        return replace(spec, **updates)
    return QueryFieldSpec(
        key=updates.get("key", getattr(spec, "key", "")),
        source=updates.get("source", getattr(spec, "source", "")),
        shape=updates.get("shape", getattr(spec, "shape", FieldValueShape.SCALAR)),
        components=updates.get("components", getattr(spec, "components", ("value",))),
        has_prediction_pair=updates.get(
            "has_prediction_pair", getattr(spec, "has_prediction_pair", False)
        ),
        unit_guess=updates.get("unit_guess", getattr(spec, "unit_guess", "unknown")),
        domain=updates.get("domain", getattr(spec, "domain", FieldDomain.ATOM)),
        label=updates.get("label", getattr(spec, "label", "")),
    )


def eval_expression_quantifier(
    dataset: Any,
    node: ast.Call,
    builtin_values: Mapping[str, npt.NDArray[Any]],
    element_values: Mapping[str, Mapping[str, npt.NDArray[Any]]],
    dataset_fields: Mapping[str, tuple[Any, Any]],
    atomic_fields: Mapping[str, tuple[Any, str]],
    active_indices: npt.NDArray[np.int64],
) -> npt.NDArray[np.bool_]:
    """Evaluate an ``any(...)`` / ``all(...)`` predicate per atom before structure reduction."""
    fields = dict(dataset_fields)
    # Plotting can replace vectors with structure summaries. Quantifiers
    # must use the original rows, without changing unquantified expressions.
    for alias, (spec, sub_dataset) in fields.items():
        for attr in _RAW_VECTOR_DATASET_ATTRS.get(alias, ()):
            raw = getattr(dataset, attr, None)
            if raw is not None:
                sub_dataset = raw
                spec = _replace_field_spec(spec, components=component_names(sub_dataset.cols))
                break
        if getattr(sub_dataset, "_has_atom_groups", False):
            spec = _replace_field_spec(spec, domain=FieldDomain.ATOM)
        fields[alias] = (spec, sub_dataset)

    references = expression_reference_chains(node.args[0])
    resolved = {
        chain: resolve_expression_reference(
            dataset,
            chain,
            builtin_values,
            element_values,
            fields,
            atomic_fields,
            active_indices,
            atomwise=True,
        )
        for chain in references
    }
    atomic_refs = {chain for chain, values in resolved.items() if isinstance(values, dict)}
    if not atomic_refs:
        raise ValueError("any/all requires at least one atomic field.")
    sources = {
        ("atomic", expression_alias(chain[1]))
        if chain[0].lower() == "atomic"
        else ("plot", "xy")
        if chain[0].lower() in PLOT_COORDINATE_TOKENS
        else ("dataset", id(fields[chain[0].lower()][1]))
        for chain in atomic_refs
    }
    all_structures = _all_structures(dataset)
    result = np.zeros(active_indices.size, dtype=bool)
    quantifier_name = node.func.id if isinstance(node.func, ast.Name) else ""
    for pos, sid in enumerate(active_indices.tolist()):
        values = {
            chain: field.get(sid, np.empty(0)) if isinstance(field, dict) else field[pos]
            for chain, field in resolved.items()
        }
        lengths = {values[chain].size for chain in atomic_refs}
        # Missing fields and empty atom sets never satisfy either quantifier.
        if 0 in lengths:
            continue
        if len(lengths) != 1 or (
            len(sources) > 1 and next(iter(lengths)) != len(all_structures[sid])
        ):
            raise ValueError(
                "Atomic fields in any/all must refer to the same atoms; row counts do not align."
            )
        valid = np.ones(next(iter(lengths)), dtype=bool)
        for chain, value in values.items():
            if tuple(part.lower() for part in chain) != ("atomic", "element"):
                valid &= np.isfinite(value)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            predicate = eval_expression_ast(
                dataset,
                node.args[0],
                builtin_values,
                element_values,
                fields,
                atomic_fields,
                active_indices,
                values,
            )
        matches = np.asarray(predicate, dtype=bool) & valid
        result[pos] = bool(np.any(matches) if quantifier_name == "any" else np.all(matches))
    return result


def eval_expression_ast(
    dataset: Any,
    node: ast.AST,
    builtin_values: Mapping[str, npt.NDArray[Any]],
    element_values: Mapping[str, Mapping[str, npt.NDArray[Any]]],
    dataset_fields: Mapping[str, tuple[Any, Any]],
    atomic_fields: Mapping[str, tuple[Any, str]],
    active_indices: npt.NDArray[np.int64],
    reference_values: Mapping[tuple[str, ...], Any] | None = None,
) -> Any:
    """Evaluate a validated expression AST node against resolved dataset values."""
    chain = expression_ast_chain(node)
    if chain is not None:
        if reference_values is not None:
            return reference_values[chain]
        return resolve_expression_reference(
            dataset,
            chain,
            builtin_values,
            element_values,
            dataset_fields,
            atomic_fields,
            active_indices,
        )
    if isinstance(node, ast.Call):
        return eval_expression_quantifier(
            dataset,
            node,
            builtin_values,
            element_values,
            dataset_fields,
            atomic_fields,
            active_indices,
        )
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.BoolOp):
        values = [
            eval_expression_ast(
                dataset,
                v,
                builtin_values,
                element_values,
                dataset_fields,
                atomic_fields,
                active_indices,
                reference_values,
            )
            for v in node.values
        ]
        if isinstance(node.op, ast.And):
            result = np.asarray(values[0], dtype=bool)
            for value in values[1:]:
                result = np.logical_and(result, np.asarray(value, dtype=bool))
            return result
        result = np.asarray(values[0], dtype=bool)
        for value in values[1:]:
            result = np.logical_or(result, np.asarray(value, dtype=bool))
        return result
    if isinstance(node, ast.UnaryOp):
        operand = eval_expression_ast(
            dataset,
            node.operand,
            builtin_values,
            element_values,
            dataset_fields,
            atomic_fields,
            active_indices,
            reference_values,
        )
        if isinstance(node.op, ast.Not):
            return np.logical_not(np.asarray(operand, dtype=bool))
        if isinstance(node.op, ast.UAdd):
            return +operand
        if isinstance(node.op, ast.USub):
            return -operand
    if isinstance(node, ast.BinOp):
        left = eval_expression_ast(
            dataset,
            node.left,
            builtin_values,
            element_values,
            dataset_fields,
            atomic_fields,
            active_indices,
            reference_values,
        )
        right = eval_expression_ast(
            dataset,
            node.right,
            builtin_values,
            element_values,
            dataset_fields,
            atomic_fields,
            active_indices,
            reference_values,
        )
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right
    if isinstance(node, ast.Compare):
        left = eval_expression_ast(
            dataset,
            node.left,
            builtin_values,
            element_values,
            dataset_fields,
            atomic_fields,
            active_indices,
            reference_values,
        )
        result = None
        for op, comparator in zip(node.ops, node.comparators):
            right = eval_expression_ast(
                dataset,
                comparator,
                builtin_values,
                element_values,
                dataset_fields,
                atomic_fields,
                active_indices,
                reference_values,
            )
            if isinstance(op, ast.Eq):
                current = left == right
            elif isinstance(op, ast.NotEq):
                current = left != right
                if isinstance(left, np.ndarray) and np.issubdtype(left.dtype, np.floating):
                    current = np.logical_and(current, np.isfinite(left))
                if isinstance(right, np.ndarray) and np.issubdtype(right.dtype, np.floating):
                    current = np.logical_and(current, np.isfinite(right))
            elif isinstance(op, ast.Gt):
                current = left > right
            elif isinstance(op, ast.GtE):
                current = left >= right
            elif isinstance(op, ast.Lt):
                current = left < right
            elif isinstance(op, ast.LtE):
                current = left <= right
            else:
                raise ValueError("Unsupported comparison operator.")
            result = current if result is None else np.logical_and(result, current)
            left = right
        return result
    raise ValueError("Unsupported expression syntax.")


def _eval_multipoint_plot_ast(
    dataset: Any,
    node: ast.AST,
    builtin_values: Mapping[str, npt.NDArray[Any]],
    element_values: Mapping[str, Mapping[str, npt.NDArray[Any]]],
    dataset_fields: Mapping[str, tuple[Any, Any]],
    atomic_fields: Mapping[str, tuple[Any, str]],
    active_indices: npt.NDArray[np.int64],
    point_x: npt.NDArray[np.float64],
    point_y: npt.NDArray[np.float64],
    point_to_pos: npt.NDArray[np.int64],
    quantifier_builtins: Mapping[str, Any],
) -> Any:
    """Evaluate an expression at active-plot point granularity, broadcasting structure scalars."""
    chain = expression_ast_chain(node)
    if chain is not None:
        base = chain[0].lower()
        if base in PLOT_COORDINATE_TOKENS:
            if len(chain) > 1:
                raise ValueError(
                    f"Plot coordinate '{chain[0]}' does not support attribute '{chain[1]}'."
                )
            return point_x if base == "x" else point_y
        values = resolve_expression_reference(
            dataset,
            chain,
            builtin_values,
            element_values,
            dataset_fields,
            atomic_fields,
            active_indices,
        )
        return np.asarray(values)[point_to_pos]
    if isinstance(node, ast.Call):
        struct_mask = eval_expression_quantifier(
            dataset,
            node,
            quantifier_builtins,
            element_values,
            dataset_fields,
            atomic_fields,
            active_indices,
        )
        return np.asarray(struct_mask, dtype=bool)[point_to_pos]
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.BoolOp):
        values = [
            _eval_multipoint_plot_ast(
                dataset,
                v,
                builtin_values,
                element_values,
                dataset_fields,
                atomic_fields,
                active_indices,
                point_x,
                point_y,
                point_to_pos,
                quantifier_builtins,
            )
            for v in node.values
        ]
        if isinstance(node.op, ast.And):
            result = np.asarray(values[0], dtype=bool)
            for value in values[1:]:
                result = np.logical_and(result, np.asarray(value, dtype=bool))
            return result
        result = np.asarray(values[0], dtype=bool)
        for value in values[1:]:
            result = np.logical_or(result, np.asarray(value, dtype=bool))
        return result
    if isinstance(node, ast.UnaryOp):
        operand = _eval_multipoint_plot_ast(
            dataset,
            node.operand,
            builtin_values,
            element_values,
            dataset_fields,
            atomic_fields,
            active_indices,
            point_x,
            point_y,
            point_to_pos,
            quantifier_builtins,
        )
        if isinstance(node.op, ast.Not):
            return np.logical_not(np.asarray(operand, dtype=bool))
        if isinstance(node.op, ast.UAdd):
            return +operand
        if isinstance(node.op, ast.USub):
            return -operand
    if isinstance(node, ast.BinOp):
        left = _eval_multipoint_plot_ast(
            dataset,
            node.left,
            builtin_values,
            element_values,
            dataset_fields,
            atomic_fields,
            active_indices,
            point_x,
            point_y,
            point_to_pos,
            quantifier_builtins,
        )
        right = _eval_multipoint_plot_ast(
            dataset,
            node.right,
            builtin_values,
            element_values,
            dataset_fields,
            atomic_fields,
            active_indices,
            point_x,
            point_y,
            point_to_pos,
            quantifier_builtins,
        )
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right
    if isinstance(node, ast.Compare):
        left = _eval_multipoint_plot_ast(
            dataset,
            node.left,
            builtin_values,
            element_values,
            dataset_fields,
            atomic_fields,
            active_indices,
            point_x,
            point_y,
            point_to_pos,
            quantifier_builtins,
        )
        result = None
        for op, comparator in zip(node.ops, node.comparators):
            right = _eval_multipoint_plot_ast(
                dataset,
                comparator,
                builtin_values,
                element_values,
                dataset_fields,
                atomic_fields,
                active_indices,
                point_x,
                point_y,
                point_to_pos,
                quantifier_builtins,
            )
            if isinstance(op, ast.Eq):
                current = left == right
            elif isinstance(op, ast.NotEq):
                current = left != right
                if isinstance(left, np.ndarray) and np.issubdtype(left.dtype, np.floating):
                    current = np.logical_and(current, np.isfinite(left))
                if isinstance(right, np.ndarray) and np.issubdtype(right.dtype, np.floating):
                    current = np.logical_and(current, np.isfinite(right))
            elif isinstance(op, ast.Gt):
                current = left > right
            elif isinstance(op, ast.GtE):
                current = left >= right
            elif isinstance(op, ast.Lt):
                current = left < right
            elif isinstance(op, ast.LtE):
                current = left <= right
            else:
                raise ValueError("Unsupported comparison operator.")
            result = current if result is None else np.logical_and(result, current)
            left = right
        return result
    raise ValueError("Unsupported expression syntax.")


def evaluate_dataset_expression(
    dataset: Any,
    expr: str,
    *,
    plot_context: Any = None,
) -> list[int]:
    """Evaluate a query expression against ``dataset`` and return matching structure indices."""
    parsed = parse_expression(expr)
    active_indices = active_structure_indices(dataset, None)
    if active_indices.size == 0:
        return []
    builtin_values, element_values = build_expression_builtin_values(
        dataset, active_indices, references=parsed.references
    )
    if parsed.dynamic_field_needed:
        dataset_fields, atomic_fields = _discover_dataset_fields(dataset, active_indices)
    else:
        dataset_fields, atomic_fields = {}, {}

    plot_refs = [
        chain
        for chain in parsed.references
        if chain and chain[0].lower() in PLOT_COORDINATE_TOKENS
    ]
    if plot_refs:
        for chain in plot_refs:
            if len(chain) > 1:
                raise ValueError(
                    f"Plot coordinate '{chain[0]}' does not support attribute '{chain[1]}'."
                )
        effective_plot = (
            plot_context
            if plot_context is not None
            else get_active_plot_context() or getattr(dataset, "_active_plot_context", None)
        )
        if effective_plot is None:
            raise ValueError(
                "Active plot coordinates ('x', 'y') require an active plot context."
            )
        px, py, psids = _normalize_plot_context(effective_plot, active_indices)
        sid_to_pos = {int(sid): pos for pos, sid in enumerate(active_indices.tolist())}
        unique_psids = np.unique(psids) if psids.size else np.empty(0, dtype=np.int64)
        is_multipoint = unique_psids.size < psids.size
        if not is_multipoint:
            x_struct = np.full(active_indices.shape[0], np.nan, dtype=np.float64)
            y_struct = np.full(active_indices.shape[0], np.nan, dtype=np.float64)
            for sid_raw, xv, yv in zip(psids.tolist(), px.tolist(), py.tolist()):
                pos = sid_to_pos.get(int(sid_raw))
                if pos is not None:
                    x_struct[pos] = xv
                    y_struct[pos] = yv
            builtin_values["x"] = x_struct
            builtin_values["y"] = y_struct
        else:
            x_by_sid: dict[int, list[float]] = {}
            y_by_sid: dict[int, list[float]] = {}
            for sid_raw, xv, yv in zip(psids.tolist(), px.tolist(), py.tolist()):
                sid = int(sid_raw)
                x_by_sid.setdefault(sid, []).append(float(xv))
                y_by_sid.setdefault(sid, []).append(float(yv))
            quantifier_builtins = dict(builtin_values)
            quantifier_builtins["x"] = {
                sid: np.asarray(vals, dtype=np.float64) for sid, vals in x_by_sid.items()
            }
            quantifier_builtins["y"] = {
                sid: np.asarray(vals, dtype=np.float64) for sid, vals in y_by_sid.items()
            }
            # Include one NaN placeholder per active structure with no plot points so
            # OR branches on structure-level fields (e.g. x > 5 || natoms > 100) stay valid.
            point_pos = np.asarray(
                [sid_to_pos[int(sid)] for sid in psids.tolist()], dtype=np.int64
            )
            missing_pos = np.asarray(
                [pos for pos, sid in enumerate(active_indices.tolist()) if int(sid) not in x_by_sid],
                dtype=np.int64,
            )
            if missing_pos.size:
                pad = np.full(missing_pos.size, np.nan, dtype=np.float64)
                eval_x = np.concatenate([px, pad])
                eval_y = np.concatenate([py, pad])
                eval_pos = np.concatenate([point_pos, missing_pos])
            else:
                eval_x, eval_y, eval_pos = px, py, point_pos
            point_result = _eval_multipoint_plot_ast(
                dataset,
                parsed.body,
                builtin_values,
                element_values,
                dataset_fields,
                atomic_fields,
                active_indices,
                eval_x,
                eval_y,
                eval_pos,
                quantifier_builtins,
            )
            point_mask = np.asarray(point_result, dtype=bool)
            if point_mask.ndim == 0:
                point_mask = np.full(eval_pos.shape[0], bool(point_mask.item()), dtype=bool)
            else:
                point_mask = point_mask.reshape(-1)
            struct_mask = np.zeros(active_indices.shape[0], dtype=bool)
            if eval_pos.size:
                np.logical_or.at(struct_mask, eval_pos, point_mask)
            return active_indices[struct_mask].astype(int).tolist()

    result = eval_expression_ast(
        dataset,
        parsed.body,
        builtin_values,
        element_values,
        dataset_fields,
        atomic_fields,
        active_indices,
    )
    mask = np.asarray(result, dtype=bool)
    if mask.ndim == 0:
        mask = np.full(active_indices.shape[0], bool(mask.item()), dtype=bool)
    else:
        mask = mask.reshape(-1)
    if mask.shape[0] != active_indices.shape[0]:
        raise ValueError("Expression result shape does not match active structures.")
    return active_indices[mask].astype(int).tolist()


class DatasetExpressionEvaluator:
    """Bound evaluator for running multiple query expressions against one dataset."""

    def __init__(self, dataset: Any, *, plot_context: Any = None) -> None:
        """Bind an evaluator instance to ``dataset``."""
        self.dataset = dataset
        self.plot_context = plot_context

    def evaluate(self, expr: str, *, plot_context: Any = None) -> list[int]:
        """Evaluate ``expr`` against the bound dataset and return matching structure indices."""
        return evaluate_dataset_expression(
            self.dataset,
            expr,
            plot_context=plot_context if plot_context is not None else self.plot_context,
        )

    def build_completer_cache(self, max_items: int = 50000) -> dict[str, int]:
        """Return expression completion candidates for the bound dataset."""
        return build_expression_completer_cache(
            self.dataset,
            max_items=max_items,
            plot_context=self.plot_context,
        )
