"""Pure-Python scorecard assembly, baseline comparison, and result projections.

Everything in this module is stateless and free of Qt and SQLAlchemy imports so
scorecard evaluation, regression detection, and view projections can be tested
directly in isolation.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from types import SimpleNamespace
from typing import Any

from .protocols import headline_metrics_for_set, protocol_for_set

DEFAULT_TOLERANCE = 0.05


def compare(
    value: float | None,
    baseline: float | None,
    better: str,
    tolerance: float,
    abs_tolerance: float = 0.0,
) -> str | None:
    """``better`` / ``worse`` / ``same`` relative to the baseline value.

    Differences within ``tolerance`` of the baseline, or within ``abs_tolerance``
    in the metric's own unit, are ``same``.
    """
    if (
        better == "none"
        or value is None
        or baseline is None
        or not math.isfinite(value)
        or not math.isfinite(baseline)
    ):
        return None
    if better == "closer-to-zero":
        value, baseline, better = abs(value), abs(baseline), "lower"
    scale = max(abs(baseline), 1e-12)
    if abs(value - baseline) <= max(tolerance * scale, abs_tolerance):
        return "same"
    improved = value < baseline if better == "lower" else value > baseline
    return "better" if improved else "worse"


def finite_metrics(metrics: Mapping[str, Any]) -> bool:
    """Return True when ``metrics`` has at least one value and all non-None values are finite."""
    values = [value for value in metrics.values() if value is not None]
    return bool(values) and all(math.isfinite(value) for value in values)


def item_verdict(verdicts: Sequence[str | None]) -> str | None:
    """A regression is actionable even when other headline comparisons are missing."""
    if not verdicts:
        return None
    if "worse" in verdicts:
        return "worse"
    if None in verdicts:
        return "incomplete"
    return "better" if "better" in verdicts else "same"


def strip_evaluated_components(label_counts: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Return reference label count records without per-run ``evaluated_components``."""
    return {
        key: {field: value for field, value in count.items() if field != "evaluated_components"}
        for key, count in label_counts.items()
    }


def build_evaluation_environment(
    model: Mapping[str, Any],
    benchmark: Mapping[str, Any],
    protocol: Any,
    adapter: Any | None,
    *,
    requested_backend: str,
    package_version_fn: Callable[[str], str],
    default_package_version_fn: Callable[[str], str] | None = None,
    offline: bool = False,
) -> dict[str, Any]:
    """Assemble the deterministic environment fingerprint recorded for a validation run."""
    if adapter is not None:
        adapter_env = dict(adapter.cache_environment_fingerprint())
        if (
            "nep_adapters" in adapter_env
            and default_package_version_fn is not None
            and package_version_fn is not default_package_version_fn
        ):
            adapter_env["nep_adapters"] = package_version_fn("nep-adapters")
    else:
        adapter_env = {"adapter": str(model.get("model_type") or "unknown"), "inference_mode": "offline"}
    is_offline = offline or (adapter is not None and not adapter.supports_live_inference)
    environment: dict[str, Any] = {
        "protocol": protocol.kind,
        "requested_backend": "offline" if is_offline else requested_backend,
        "mode": protocol.mode,
        "neptrainkit": package_version_fn("NepTrainKit"),
        **adapter_env,
        "ase": package_version_fn("ase"),
        "numpy": package_version_fn("numpy"),
        "model_sha256": model["content_hash"],
        "dataset_sha256": benchmark["object_hash"],
        "selection": (benchmark.get("source_ref") or {}).get("eos_group"),
        "analysis": (benchmark.get("source_ref") or {}).get("analysis"),
        "reference_label_counts": benchmark.get("summary", {}).get("label_counts", {}),
    }
    if is_offline:
        environment["backend"] = "offline"
    return environment


def finalize_evaluation_result(
    model: Mapping[str, Any],
    benchmark: Mapping[str, Any],
    protocol: Any,
    frames: Sequence[Any],
    evaluation: Any,
    environment: dict[str, Any],
    *,
    cache_warning: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate finite metrics and attach immutable scope/provenance metadata to run details."""
    if not finite_metrics(evaluation.metrics):
        raise ValueError("Validation metrics must be finite.")
    metrics = evaluation.metrics
    if protocol.kind == "efv":
        environment["reference_label_counts"] = strip_evaluated_components(evaluation.details["label_counts"])
    selection = (benchmark.get("source_ref") or {}).get("eos_group")
    evaluation.details["evaluation_scope"] = {
        "kind": "selected_dataset",
        "index_base": 0,
        "frame_indices": selection["indices"] if selection else list(range(len(frames))),
        "atom_counts": [len(frame) for frame in frames],
        "atoms": "all atoms carrying each reference quantity",
    }
    evaluation.details["model_sha256"] = model["content_hash"]
    evaluation.details["dataset_sha256"] = benchmark["object_hash"]
    warnings = list(evaluation.warnings)
    if cache_warning:
        warnings.append("Cache not used; predictions recalculated: " + cache_warning)
    return metrics, {"details": evaluation.details, "warnings": warnings}


def build_scorecard_columns(sets: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Expand benchmark sets into ordered headline scorecard column descriptors."""
    columns: list[dict[str, Any]] = []
    for benchmark in sets:
        protocol = protocol_for_set(benchmark)
        for metric in headline_metrics_for_set(benchmark, protocol):
            columns.append(
                {
                    "set_id": benchmark["id"],
                    "set_name": benchmark["name"],
                    "protocol": protocol.kind,
                    "protocol_version": protocol.version,
                    "metric": metric.key,
                    "label": metric.label,
                    "unit": metric.unit,
                    "better": metric.better,
                    "abs_tolerance": metric.abs_tolerance,
                }
            )
    return columns


def index_latest_runs(
    runs: Iterable[Mapping[str, Any]],
    models: Mapping[int, Mapping[str, Any]],
) -> tuple[dict[tuple[Any, str, int], dict[str, Any]], dict[tuple[Any, str], int]]:
    """Index the newest run per ``(model_identity, set_id, protocol_version)`` and latest versions."""
    latest: dict[tuple[Any, str, int], dict[str, Any]] = {}
    versions: dict[tuple[Any, str], int] = {}
    for run in runs:
        model = models[run["model_id"]]
        identity = model["content_hash"] or model["id"]
        latest.setdefault((identity, run["set_id"], run["protocol_version"]), dict(run))
        key = (identity, run["set_id"])
        versions[key] = max(versions.get(key, 0), run["protocol_version"])
    return latest, versions


def resolve_scorecard_model_ids(
    models: Mapping[int, Mapping[str, Any]],
    sets: Sequence[Mapping[str, Any]],
    *,
    model_ids: Iterable[int] | None = None,
    run_model_ids: Iterable[int] = (),
    baseline_id: int | None = None,
    include_model: int | str | None = None,
) -> list[int]:
    """Select and validate the ordered list of model IDs shown as scorecard rows."""
    include_compatible = model_ids is None
    selected = list(run_model_ids) if include_compatible else list(model_ids)
    if include_compatible:
        # Show compatible snapshots before their first run, including newly opened models.
        selected.extend(
            model["id"]
            for model in models.values()
            if model["content_hash"]
            and (
                include_model in (model["id"], model["content_hash"])
                or not sets
                or any(set(benchmark["elements"]) <= set(model["elements"] or ()) for benchmark in sets)
            )
        )
    ordered = list(dict.fromkeys([*selected] + ([baseline_id] if baseline_id else [])))
    for model_id in ordered:
        if model_id not in models:
            raise ValueError(f"Unknown model version: {model_id}")
    return ordered


def build_model_cells(
    model_id: int,
    models: Mapping[int, Mapping[str, Any]],
    columns: Sequence[Mapping[str, Any]],
    latest: Mapping[tuple[Any, str, int], Mapping[str, Any]],
    versions: Mapping[tuple[Any, str], int],
    *,
    temporary_sets: Collection[str] = (),
    temporary_runs: Mapping[tuple[int, str], Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Build raw (uncompared) metric cells for one model across all scorecard columns."""
    model = models[model_id]
    identity = model["content_hash"] or model_id
    temp_runs = temporary_runs or {}
    runs: dict[str, dict[str, Any] | None] = {}
    cells: list[dict[str, Any]] = []
    for column in columns:
        key = column["set_id"]
        if key not in runs:
            version = column["protocol_version"]
            if key in temporary_sets:
                run = temp_runs.get((model_id, key))
                resolved = (
                    dict(run)
                    if (
                        run
                        and run["protocol_version"] == version
                        and run["environment"]["model_sha256"] == identity
                    )
                    else None
                )
            else:
                cached = latest.get((identity, key, version))
                resolved = dict(cached) if cached is not None else None
            if resolved and resolved["status"] == "succeeded" and not finite_metrics(resolved["metrics"]):
                # Old libraries may contain successful runs with NaN/Inf metrics.
                resolved = dict(resolved, status="failed", error="Validation metrics must be finite.")
            runs[key] = resolved
        run = runs[key]
        value = run["metrics"].get(column["metric"]) if (run is not None and run["status"] == "succeeded") else None
        cells.append(
            {
                "value": value,
                "status": run["status"] if run else "missing",
                "previous_version": versions.get((identity, key)) if run is None else None,
                "error": run["error"] if run else "",
                "run_id": run["id"] if run else None,
            }
        )
    return cells


def compare_cells_against_baseline(
    cells: Sequence[Mapping[str, Any]],
    baseline_cells: Sequence[Mapping[str, Any]] | None,
    columns: Sequence[Mapping[str, Any]],
    *,
    is_baseline: bool,
    tolerance: float,
) -> list[dict[str, Any]]:
    """Attach baseline comparison ``verdict`` values to a copied list of cells."""
    compared: list[dict[str, Any]] = []
    for index, cell in enumerate(cells):
        updated = dict(cell)
        base = baseline_cells[index]["value"] if baseline_cells is not None else None
        updated["verdict"] = (
            None
            if is_baseline
            else compare(
                updated["value"],
                base,
                columns[index]["better"],
                tolerance,
                columns[index]["abs_tolerance"],
            )
        )
        compared.append(updated)
    return compared


def summarize_row_completeness(
    cells: Sequence[Mapping[str, Any]],
    baseline_cells: Sequence[Mapping[str, Any]] | None,
    columns: Sequence[Mapping[str, Any]],
    *,
    total_sets: int,
    ranked_columns: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Compute per-row completion, failure counts, regressions, and baseline comparability."""
    if ranked_columns is None:
        ranked_columns = [index for index, column in enumerate(columns) if column["better"] != "none"]
    set_statuses = {column["set_id"]: cell["status"] for column, cell in zip(columns, cells)}
    complete = (
        bool(total_sets)
        and len(set_statuses) == total_sets
        and all(status == "succeeded" for status in set_statuses.values())
    )
    comparable = (
        complete
        and baseline_cells is not None
        and bool(ranked_columns)
        and all(
            cells[index]["value"] is not None and baseline_cells[index]["value"] is not None
            for index in ranked_columns
        )
    )
    return {
        "regressions": sum(1 for cell in cells if cell.get("verdict") == "worse"),
        "total_sets": total_sets,
        "completed_sets": sum(status == "succeeded" for status in set_statuses.values()),
        "failed_sets": sum(status == "failed" for status in set_statuses.values()),
        "complete": complete,
        "comparison_complete": comparable,
    }


def build_scorecard_row(
    model_id: int,
    model: Mapping[str, Any],
    cells: Sequence[Mapping[str, Any]],
    baseline_cells: Sequence[Mapping[str, Any]] | None,
    columns: Sequence[Mapping[str, Any]],
    *,
    total_sets: int,
    baseline_id: int | None,
    project_names: Mapping[int | None, str],
    tolerance: float,
    ranked_columns: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Assemble one formatted scorecard row payload for a persisted model version."""
    is_baseline = model_id == baseline_id
    evaluated_cells = compare_cells_against_baseline(
        cells,
        baseline_cells,
        columns,
        is_baseline=is_baseline,
        tolerance=tolerance,
    )
    summary = summarize_row_completeness(
        evaluated_cells,
        baseline_cells,
        columns,
        total_sets=total_sets,
        ranked_columns=ranked_columns,
    )
    return {
        "model_id": model_id,
        "name": model["name"],
        "content_hash": model["content_hash"],
        "project_name": project_names.get(model["project_id"], ""),
        "temporary": model["project_id"] is None,
        "is_baseline": is_baseline,
        "starred": model["starred"],
        "energy": model["energy"],
        "force": model["force"],
        "model_type": model["model_type"],
        "model_kind": model["model_kind"],
        "data_size": model["data_size"],
        "cells": evaluated_cells,
        **summary,
    }


def build_draft_scorecard_row(
    draft: Any,
    columns: Sequence[Mapping[str, Any]],
    *,
    total_sets: int,
) -> dict[str, Any]:
    """Assemble the unsaved placeholder row for an in-memory ``ModelDraft``."""
    return {
        "model_id": 0,
        "name": draft.name,
        "project_name": "",
        "temporary": True,
        "content_hash": draft.content_hash,
        "model_type": draft.model_type or "NEP",
        "is_baseline": False,
        "starred": False,
        "regressions": 0,
        "cells": [
            {"value": None, "status": "missing", "error": "", "run_id": None, "verdict": None}
            for _ in columns
        ],
        "total_sets": total_sets,
        "completed_sets": 0,
        "failed_sets": 0,
        "complete": False,
        "comparison_complete": False,
    }


def build_scorecard(
    *,
    suite: dict[str, Any] | None,
    sets: Sequence[Mapping[str, Any]],
    models: Mapping[int, Mapping[str, Any]],
    runs: Iterable[Mapping[str, Any]],
    project_names: Mapping[int | None, str],
    model_ids: Iterable[int] | None = None,
    run_model_ids: Iterable[int] = (),
    tolerance: float = DEFAULT_TOLERANCE,
    draft: Any = None,
    include_model: int | str | None = None,
    temporary_sets: Collection[str] = (),
    temporary_runs: Mapping[tuple[int, str], Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build the complete scorecard payload from already-loaded records."""
    columns = build_scorecard_columns(sets)
    baseline_id = suite["baseline_model_id"] if suite else None
    latest, versions = index_latest_runs(runs, models)
    ordered_ids = resolve_scorecard_model_ids(
        models,
        sets,
        model_ids=model_ids,
        run_model_ids=run_model_ids,
        baseline_id=baseline_id,
        include_model=include_model,
    )
    baseline_cells = (
        build_model_cells(
            baseline_id,
            models,
            columns,
            latest,
            versions,
            temporary_sets=temporary_sets,
            temporary_runs=temporary_runs,
        )
        if baseline_id
        else None
    )
    ranked_columns = [index for index, column in enumerate(columns) if column["better"] != "none"]
    rows = []
    for model_id in ordered_ids:
        cells = (
            baseline_cells
            if model_id == baseline_id
            else build_model_cells(
                model_id,
                models,
                columns,
                latest,
                versions,
                temporary_sets=temporary_sets,
                temporary_runs=temporary_runs,
            )
        )
        rows.append(
            build_scorecard_row(
                model_id,
                models[model_id],
                cells,
                baseline_cells,
                columns,
                total_sets=len(sets),
                baseline_id=baseline_id,
                project_names=project_names,
                tolerance=tolerance,
                ranked_columns=ranked_columns,
            )
        )
    if draft is not None:
        rows.append(build_draft_scorecard_row(draft, columns, total_sets=len(sets)))
    return {"suite": suite, "columns": columns, "rows": rows, "tolerance": tolerance}


def restore_accuracy_view_data(
    benchmark: Mapping[str, Any],
    run: Mapping[str, Any],
    details: Mapping[str, Any],
    *,
    cache: dict[str, Any],
    load_frames: Callable[[str], Any],
    read_arrays: Callable[[dict[str, Any], dict[str, tuple[int, ...]], set[str]], dict[str, Any] | None],
) -> dict[str, Any]:
    """Restore per-frame errors and group labels from cached predictions without running inference."""
    from .accuracy import accuracy_labels, frame_error_statistics, frame_group_labels, prediction_values

    if "frame_errors" in details and "frame_groups" in details:
        return dict(details)
    if (
        run.get("set_id") != benchmark["id"]
        or run.get("environment", {}).get("dataset_sha256") != benchmark["object_hash"]
    ):
        return dict(details)
    if cache.get("benchmark") != benchmark["id"]:
        frames = protocol_for_set(benchmark)._frames(load_frames(benchmark["id"]))
        cache.clear()
        cache.update(
            benchmark=benchmark["id"],
            labels=accuracy_labels(frames),
            groups=frame_group_labels(frames),
            runs={},
        )
    cached = cache["runs"].get(run["model_id"])
    if cached and cached[0] == run["id"]:
        return dict(details, **cached[1])
    labels = cache["labels"]
    expected = dict(
        energy=(len(labels.atom_counts),),
        forces=(int(labels.atom_counts.sum()), 3),
        structure_virials=(len(labels.atom_counts), 9),
        mforces=(int(labels.atom_counts.sum()), 3),
    )
    arrays = read_arrays(run["environment"], expected, {"energy", "forces", "structure_virials"})
    restored: dict[str, Any] = {"frame_groups": cache["groups"]}
    if arrays is not None:
        predicted = prediction_values(SimpleNamespace(**{"mforces": None, **arrays}), labels)
        restored["frame_errors"] = frame_error_statistics(labels, predicted)
    elif "errors" in details:
        energy: list[float | None] = [None] * len(labels.atom_counts)
        for row, value in zip(details["rows"], details["errors"]):
            energy[row["terms"][0][0]] = None if value is None else abs(value)
        restored["frame_errors"] = {"energy": energy}
    cache["runs"][run["model_id"]] = (run["id"], restored)
    return dict(details, **restored)


def resolve_response_plot_series(
    benchmark: dict[str, Any],
    *,
    cache: dict[str, Any],
    load_frames: Callable[[str], Any],
) -> Any:
    """Populate plot coordinates on legacy response summaries using their sealed frames."""
    from .response_plot import response_plot_series

    summary = benchmark["summary"]
    if "plot_series" not in summary or (
        not summary["plot_series"] and summary["analysis"]["mode"] == "four_state"
    ):
        if benchmark["id"] in cache:
            summary["plot_series"] = cache[benchmark["id"]]
            return summary["plot_series"]
        frames = protocol_for_set(benchmark)._frames(load_frames(benchmark["id"]))
        summary["plot_series"] = response_plot_series(frames, summary)
        cache[benchmark["id"]] = summary["plot_series"]
    return summary["plot_series"]


def resolve_absolute_scan_energies(
    benchmark: Mapping[str, Any],
    run: Mapping[str, Any] | None = None,
    *,
    load_frames: Callable[[str], Any],
    read_arrays: Callable[[dict[str, Any], dict[str, tuple[int, ...]], set[str]], dict[str, Any] | None],
) -> Any:
    """Restore absolute scan energies for relative scans without re-evaluating a model."""
    protocol = protocol_for_set(benchmark)
    if run and (
        run.get("set_id") != benchmark["id"]
        or run["environment"].get("dataset_sha256") != benchmark["object_hash"]
    ):
        return None
    try:
        frames = load_frames(benchmark["id"])
    except (OSError, ValueError):
        return None
    prediction = None
    if run is not None:
        values = read_arrays(run["environment"], {"energy": (len(frames),)}, {"energy"})
        if values is None:
            return None
        prediction = SimpleNamespace(**values)
    return protocol.absolute_scan_energies(frames, benchmark["summary"]["rows"], prediction)


__all__ = [
    "DEFAULT_TOLERANCE",
    "build_draft_scorecard_row",
    "build_evaluation_environment",
    "build_model_cells",
    "build_scorecard",
    "build_scorecard_columns",
    "build_scorecard_row",
    "compare",
    "compare_cells_against_baseline",
    "finalize_evaluation_result",
    "finite_metrics",
    "index_latest_runs",
    "item_verdict",
    "resolve_absolute_scan_energies",
    "resolve_response_plot_series",
    "resolve_scorecard_model_ids",
    "restore_accuracy_view_data",
    "strip_evaluated_components",
    "summarize_row_completeness",
]
