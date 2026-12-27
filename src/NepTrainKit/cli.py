"""Command line interface for NepTrainKit headless subcommands.

The graphical application remains the default entry point. Only when the first
argument names a recognised subcommand (``workflow``, ``audit``, ``cards``, or
``mcp``) or a top-level CLI flag (``-h/--help``, ``-V/--version``) does this
module take over, so ``NepTrainKit`` and ``nepkit`` keep launching the GUI
unchanged.
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

from .core.cards.errors import CardOperationError
from .core.workflow import (
    CardSpec,
    WorkflowError,
    WorkflowPlan,
    WorkflowRun,
    branch_export_filename,
    load_workflow,
    validate_workflow,
)

__all__ = [
    "main",
    "run_audit_cli",
    "run_cards_cli",
    "run_cli",
    "run_mcp_cli",
    "run_workflow_cli",
]

PROG = "nepkit workflow"
AUDIT_PROG = "nepkit audit"
CARDS_PROG = "nepkit cards"
MCP_PROG = "nepkit mcp"
SUBCOMMANDS = frozenset({"workflow", "audit", "cards", "mcp"})
_WORKFLOW_SHORTCUTS = frozenset({"preview", "run"})
OUTPUT_FORMAT = "extxyz"
_DRY_RUN_MAX_PEAK = 1_000
_DRY_RUN_MAX_INSPECT = 50
_CLOSE_CONTACT_A = 1.0
_SEVERE_OVERLAP_A = 0.5


def _supports_color(stream: Any) -> bool:
    """Return True when ``stream`` is an interactive terminal supporting ANSI color."""
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("TERM", "").lower() == "dumb":
        return False
    isatty = getattr(stream, "isatty", None)
    if not callable(isatty) or not isatty():
        return False
    if sys.platform == "win32":
        return bool(
            os.environ.get("WT_SESSION")
            or os.environ.get("ANSICON")
            or os.environ.get("TERM_PROGRAM")
        )
    return True


def _style(text: str, code: str, *, color: bool) -> str:
    if not color or not code:
        return text
    return f"\033[{code}m{text}\033[0m"


def _ascii_safe(text: str) -> str:
    return (
        str(text)
        .replace("Å", "A")
        .replace("μB", "uB")
        .replace("°", " deg")
        .replace("³", "^3")
        .replace("⁻¹", "^-1")
        .replace("→", "->")
        .replace("–", "-")
        .replace("—", "-")
        .encode("ascii", errors="replace")
        .decode("ascii")
    )


def _format_int(value: int) -> str:
    return f"{int(value):,}"


def _format_count_range(low: int, high: int) -> str:
    if low == high:
        return _format_int(low)
    return f"{_format_int(low)}..{_format_int(high)}"


def _format_bytes(size: int) -> str:
    value = float(max(0, int(size)))
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024.0 or unit == "GB":
            if unit == "B":
                return f"{int(value)} B"
            return f"{value:.1f} {unit}"
        value /= 1024.0
    return f"{size} B"


def _format_duration(seconds: float) -> str:
    if seconds < 60.0:
        return f"{seconds:.2f}s"
    minutes, rem = divmod(seconds, 60.0)
    return f"{int(minutes)}m {rem:04.1f}s"


def _package_version() -> str:
    try:
        from .version import __version__

        return str(__version__)
    except Exception:  # noqa: BLE001
        return "0+unknown"


def _print_top_level_help(*, color: bool = False) -> None:
    title = _style(f"NepTrainKit {_package_version()}", "1", color=color)
    lines = [
        f"{title} - Headless CLI and Desktop Toolkit for NEP Datasets",
        "",
        _style("Usage:", "1", color=color),
        "  nepkit                          Launch the desktop GUI",
        "  nepkit <existing-path>          Open a dataset folder in the desktop GUI",
        "  nepkit <command> [options]      Run a headless CLI command (no Qt required)",
        "",
        _style("Commands:", "1", color=color),
        "  workflow    Preview, validate, dry-run, and execute Make Dataset workflows",
        "  audit       Inspect EXTXYZ/XYZ datasets for blockers, labels, phases, and SRO",
        "  cards       Browse Make Dataset cards and parameter specifications",
        "  mcp         Start the read-only local MCP server over stdio for AI clients",
        "",
        _style("Options:", "1", color=color),
        "  -h, --help      Show this help message and exit",
        "  -V, --version   Show version information and exit",
        "",
        "Run 'nepkit <command> --help' for command-specific options.",
    ]
    print("\n".join(lines))


def main(argv: list[str] | None = None) -> int:
    """Run the NepTrainKit CLI and return a process exit code."""
    return run_cli(argv)


def run_cli(argv: list[str] | None = None) -> int:
    """Dispatch top-level ``nepkit`` CLI subcommands.

    - ``nepkit --help`` / ``-h`` prints top-level CLI usage without importing Qt.
    - ``nepkit --version`` / ``-V`` prints the installed version.
    - ``nepkit workflow ...`` (or direct workflow shortcuts ``preview``/``run``)
      runs the headless workflow CLI.
    - ``nepkit audit ...`` runs the headless training-set audit CLI.
    - ``nepkit cards ...`` prints the Make Dataset card catalog.
    - ``nepkit mcp ...`` starts the read-only local stdio MCP Server.
    """
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in {"-h", "--help"}:
        _print_top_level_help(color=_supports_color(sys.stdout))
        return 0
    if args[0] in {"-V", "--version"}:
        print(f"NepTrainKit {_package_version()}")
        return 0

    first = args[0]
    if first == "audit":
        return run_audit_cli(args[1:])
    if first == "cards":
        return run_cards_cli(args[1:])
    if first == "mcp":
        return run_mcp_cli(args[1:])
    if first == "workflow" or first in _WORKFLOW_SHORTCUTS:
        return run_workflow_cli(args)

    suggestion = difflib.get_close_matches(first, sorted(SUBCOMMANDS), n=1, cutoff=0.6)
    hint = f" Did you mean '{suggestion[0]}'?" if suggestion else ""
    _fail(f"unknown command '{first}'.{hint}")
    print("Run 'nepkit --help' to see available commands.", file=sys.stderr)
    return 2


def run_workflow_cli(argv: list[str] | None = None) -> int:
    """Dispatch ``workflow`` subcommands.

    ``argv`` may either start at the subcommand or repeat the ``workflow``
    token, so both ``nepkit workflow run ...`` and ``run_workflow_cli(["run", ...])``
    behave the same.
    """
    args = list(sys.argv[1:] if argv is None else argv)
    while args and args[0] == "workflow":
        args.pop(0)
    parser = _build_parser()
    try:
        namespace = parser.parse_args(args)
    except SystemExit as exc:  # argparse already printed usage/help
        return int(exc.code or 0)

    _configure_logging(getattr(namespace, "verbose", False))

    try:
        if namespace.command == "preview":
            return _preview(namespace)
        if namespace.command == "validate":
            return _validate(namespace)
        if namespace.command == "run":
            return _run(namespace)
    except (WorkflowError, CardOperationError) as exc:
        _fail(str(exc))
        return 2
    except json.JSONDecodeError as exc:
        _fail(f"invalid JSON at line {exc.lineno}, column {exc.colno}: {exc.msg}")
        return 2
    except FileNotFoundError as exc:
        detail = str(exc)
        if exc.filename and str(exc.filename) not in detail:
            detail = (
                f"file not found: {exc.filename}"
                if detail.startswith("[Errno")
                else f"{detail}: {exc.filename}"
            )
        elif detail.startswith("[Errno"):
            detail = f"file not found: {detail.split(': ', 1)[-1]}"
        _fail(detail or "a required file is missing")
        return 2
    except OSError as exc:
        _fail(f"{exc.strerror or exc}")
        return 2

    parser.print_help()
    return 1


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=PROG,
        description="Preview, validate, dry-run, or execute a Make Dataset workflow JSON.",
    )
    subparsers = parser.add_subparsers(dest="command", metavar="{preview,validate,run}")

    preview = subparsers.add_parser(
        "preview",
        help="show workflow tree, estimated output scale, and risk warnings without running",
    )
    preview.add_argument("workflow", help="exported workflow JSON file")
    preview.add_argument(
        "-i",
        "--input",
        help="input structure file; used to compute exact seed count for scale estimation",
    )
    preview.add_argument(
        "--json",
        action="store_true",
        help="print machine-readable JSON preview and scale estimate",
    )

    validate = subparsers.add_parser(
        "validate",
        help="validate workflow schema, cards, parameters, and scale risk without running",
    )
    validate.add_argument("workflow", help="exported workflow JSON file")
    validate.add_argument(
        "-i",
        "--input",
        default=None,
        help="optional input structure file for seed-count-aware scale estimation",
    )
    validate.add_argument(
        "--json",
        action="store_true",
        help="print machine-readable JSON validation report",
    )

    run = subparsers.add_parser("run", help="execute a workflow and write structures")
    run.add_argument("workflow", help="exported workflow JSON file")
    run.add_argument(
        "-i",
        "--input",
        default=None,
        help="input structure file (required unless the workflow generates its own structures)",
    )
    run.add_argument("-o", "--output", help="destination EXTXYZ file")
    run.add_argument(
        "--output-dir",
        default=None,
        metavar="DIR",
        help=(
            "write one EXTXYZ file per branch into DIR "
            "(for --scope branches or a workflow ending in a WorkflowFork)"
        ),
    )
    run.add_argument(
        "--scope",
        default=None,
        choices=("final", "all", "branches"),
        help="output scope: final (default), all, or branches",
    )
    run.add_argument(
        "--card",
        action="append",
        default=None,
        metavar="CLASS",
        help="write only this card's output; repeat for several cards",
    )
    run.add_argument(
        "--stage",
        action="append",
        type=int,
        default=None,
        metavar="INDEX",
        help="write only this 1-based stage's output; repeat for several stages",
    )
    run.add_argument(
        "--format",
        default=OUTPUT_FORMAT,
        choices=[OUTPUT_FORMAT],
        help=f"output format (default: {OUTPUT_FORMAT})",
    )
    run.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "run a bounded in-memory check on the first seed structure(s) without writing "
            "output files; refuses runs whose estimated peak exceeds 1,000 structures"
        ),
    )
    run.add_argument(
        "--dry-run-seeds",
        type=int,
        default=1,
        metavar="N",
        help="number of seed structures to use with --dry-run (default: 1)",
    )
    run.add_argument(
        "--json",
        action="store_true",
        help="print machine-readable JSON execution summary to stdout",
    )
    run.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="only report errors",
    )

    for subparser in (preview, validate, run):
        subparser.add_argument(
            "-v",
            "--verbose",
            action="store_true",
            help="also print library diagnostics (card timing, backend details)",
        )
    return parser


def _configure_logging(verbose: bool) -> None:
    """Keep stderr usable in pipelines unless diagnostics were requested."""
    from .logging_config import pin_log_level

    pin_log_level("DEBUG" if verbose else "INFO")


def _plan_has_fork_branches(plan: WorkflowPlan) -> bool:
    """Return True if executing ``plan`` will produce non-empty ``branch_outputs``."""
    enabled_top = [spec for spec in plan.cards if spec.enabled]
    return bool(enabled_top and enabled_top[-1].kind == "fork" and enabled_top[-1].branches)


def _format_risk_badge(risk_level: str, *, color: bool) -> str:
    label = str(risk_level or "unknown").upper()
    palette = {
        "LOW": "32",
        "MEDIUM": "33",
        "HIGH": "31",
        "BLOCKED": "1;31",
    }
    return _style(label, palette.get(label, ""), color=color)


def _build_plan_tree_rows(
    plan: WorkflowPlan,
    scale: Any | None = None,
) -> list[tuple[str, str, str]]:
    """Build ``(left_label, est_text, note)`` rows for an indented ASCII pipeline tree."""
    stage_by_index: dict[int, Any] = {}
    if scale is not None:
        for stage in scale.stages:
            stage_by_index[int(stage.index)] = stage

    stage_counter = 0

    def _next_stage() -> tuple[int, Any | None]:
        nonlocal stage_counter
        stage_counter += 1
        return stage_counter, stage_by_index.get(stage_counter)

    def _est_for(stage_est: Any | None) -> tuple[str, str]:
        if stage_est is None:
            return "", ""
        in_str = _format_count_range(stage_est.input_min, stage_est.input_max)
        out_str = _format_count_range(stage_est.output_min, stage_est.output_max)
        note = _ascii_safe(stage_est.note) if stage_est.note else ""
        return f"{in_str} -> {out_str}", note

    def _walk(spec: CardSpec, prefix: str, *, connector: str) -> list[tuple[str, str, str]]:
        if not spec.enabled:
            return []

        if spec.card_class == "CardGroup":
            child_rows: list[tuple[str, str, str]] = []
            enabled_children = [c for c in spec.children if c.enabled]
            has_filter = spec.filter_card is not None and spec.filter_card.enabled
            total_sub = len(enabled_children) + (1 if has_filter else 0)
            child_prefix = prefix + ("   " if connector in ("`- ", "") else "|  ")

            for idx, child in enumerate(enabled_children):
                is_last = idx == total_sub - 1
                child_rows.extend(_walk(child, child_prefix, connector="`- " if is_last else "|- "))
            if has_filter and spec.filter_card is not None:
                child_rows.extend(_walk(spec.filter_card, child_prefix, connector="`- "))

            stage_idx, stage_est = _next_stage()
            est_text, note = _est_for(stage_est)
            header = f"{prefix}{connector}#{stage_idx} {spec.card_class} [group]"
            return [(header, est_text, note), *child_rows]

        if spec.card_class == "WorkflowFork":
            branch_rows: list[tuple[str, str, str]] = []
            child_prefix = prefix + ("   " if connector in ("`- ", "") else "|  ")
            for b_idx, branch in enumerate(spec.branches):
                if b_idx < len(spec.branch_metadata):
                    b_id, b_name = spec.branch_metadata[b_idx]
                else:
                    b_id = chr(ord("A") + b_idx)
                    b_name = f"Branch {b_id}"
                is_last_branch = b_idx == len(spec.branches) - 1
                b_conn = "`- " if is_last_branch else "|- "
                b_title = _ascii_safe(b_name) if b_name else f"Branch {b_id}"
                branch_rows.append((f"{child_prefix}{b_conn}Branch {b_id}: {b_title}", "", ""))
                enabled_items = [c for c in branch if c.enabled]
                sub_prefix = child_prefix + ("   " if is_last_branch else "|  ")
                if not enabled_items:
                    branch_rows.append((f"{sub_prefix}`- (pass-through)", "", ""))
                else:
                    for c_idx, child in enumerate(enabled_items):
                        c_last = c_idx == len(enabled_items) - 1
                        branch_rows.extend(_walk(child, sub_prefix, connector="`- " if c_last else "|- "))

            stage_idx, stage_est = _next_stage()
            est_text, note = _est_for(stage_est)
            merge_label = "merge=yes" if spec.merge_enabled else "merge=no"
            header = f"{prefix}{connector}#{stage_idx} {spec.card_class} [fork, {merge_label}]"
            return [(header, est_text, note), *branch_rows]

        stage_idx, stage_est = _next_stage()
        est_text, note = _est_for(stage_est)
        header = f"{prefix}{connector}#{stage_idx} {spec.card_class} [{spec.kind}]"
        return [(header, est_text, note)]

    rows: list[tuple[str, str, str]] = []
    for spec in plan.cards:
        rows.extend(_walk(spec, "  ", connector=""))
    return rows


def _render_plan_tree(plan: WorkflowPlan, scale: Any | None = None, *, color: bool = False) -> list[str]:
    rows = _build_plan_tree_rows(plan, scale)
    if not rows:
        return ["  (no enabled cards)"]
    left_w = max(len(left) for left, _, _ in rows)
    est_w = max((len(est) for _, est, _ in rows), default=0)
    lines: list[str] = []
    for left, est, note in rows:
        if est:
            parts = f"{left:<{left_w}}   {est:<{est_w}}"
            if note:
                parts += f"   {_style(f'({note})', '2', color=color)}"
            lines.append(parts.rstrip())
        else:
            lines.append(left)
    return lines


def _count_disabled_cards(specs: Any) -> int:
    count = 0
    for spec in specs:
        if not spec.enabled:
            count += 1
            continue
        count += _count_disabled_cards(spec.children)
        for branch in spec.branches:
            count += _count_disabled_cards(branch)
        if spec.filter_card is not None and not spec.filter_card.enabled:
            count += 1
    return count


def _preview(namespace: argparse.Namespace) -> int:
    from .core.workflow_scale import estimate_workflow_output_scale

    run = load_workflow(Path(namespace.workflow))
    stages = run.preview()
    requires_input = run.requires_input()
    assumed_seed = False
    input_file_count: int | None = None

    if namespace.input:
        structures = _read_structures(namespace.input)
        input_file_count = len(structures)
        input_count = input_file_count
    elif requires_input:
        input_count = 1
        assumed_seed = True
    else:
        input_count = 0

    scale = estimate_workflow_output_scale(run.plan, input_count=input_count)

    if namespace.json:
        payload = {
            "workflow": str(namespace.workflow),
            "schema": run.plan.schema,
            "software_version": run.plan.software_version,
            "requires_input": requires_input,
            "input_count": input_count,
            "assumed_seed": assumed_seed,
            "stages": [
                {
                    "index": stage.index,
                    "card_class": stage.card_class,
                    "label": stage.label,
                    "kind": stage.kind,
                    "enabled": stage.enabled,
                }
                for stage in stages
            ],
            "scale_estimate": scale.to_dict(),
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    color = _supports_color(sys.stdout)
    lines: list[str] = [_style("Workflow Preview", "1", color=color)]
    lines.append(f"  file   : {_ascii_safe(str(namespace.workflow))}")
    if run.plan.software_version:
        lines.append(f"  schema : {run.plan.schema} (saved by {_ascii_safe(run.plan.software_version)})")
    else:
        lines.append(f"  schema : {run.plan.schema}")
    if requires_input:
        if input_file_count is not None:
            noun = "structure" if input_file_count == 1 else "structures"
            src_label = _ascii_safe(str(namespace.input))
            lines.append(
                f"  input  : required ({src_label}: {_format_int(input_file_count)} {noun})"
            )
        else:
            lines.append("  input  : required (not provided; scale estimated for 1 seed)")
    else:
        lines.append("  input  : not required (this workflow generates its own structures)")

    disabled = _count_disabled_cards(run.plan.cards)
    disabled_note = f", {disabled} disabled skipped" if disabled else ""
    lines.append("")
    lines.append(_style(f"Pipeline ({len(stages)} stages{disabled_note})", "1", color=color))
    lines.extend(_render_plan_tree(run.plan, scale, color=color))

    lines.append("")
    seed_label = " (for 1 seed)" if assumed_seed else ""
    lines.append(_style(f"Estimated Scale{seed_label}", "1", color=color))
    lines.append(f"  final  : {_format_count_range(scale.final_min, scale.final_max)} structures")
    lines.append(f"  peak   : {_format_count_range(scale.peak_min, scale.peak_max)} structures")
    if scale.supercell_expansion_factor > 1:
        lines.append(f"  cell   : max supercell expansion {scale.supercell_expansion_factor}x")
    lines.append(f"  risk   : {_format_risk_badge(scale.risk_level, color=color)}")

    if scale.warnings:
        lines.append("")
        lines.append(_style(f"Warnings ({len(scale.warnings)})", "33", color=color))
        for warning in scale.warnings:
            lines.append(f"  ! {_ascii_safe(warning)}")

    lines.append("")
    lines.append("Dry preview only (no structures were produced). Use 'nepkit workflow run' to execute.")
    print("\n".join(lines))
    return 0


def _validate(namespace: argparse.Namespace) -> int:
    from .core.workflow_scale import estimate_workflow_output_scale

    report = validate_workflow(Path(namespace.workflow))
    scale = None
    assumed_seed = False
    input_file_count: int | None = None

    if report.valid and report.plan is not None:
        if getattr(namespace, "input", None):
            structures = _read_structures(namespace.input)
            input_file_count = len(structures)
            input_count = input_file_count
        elif report.requires_input:
            input_count = 1
            assumed_seed = True
        else:
            input_count = 0
        scale = estimate_workflow_output_scale(report.plan, input_count=input_count)

    if namespace.json:
        payload = {"workflow": str(namespace.workflow), **report.to_dict()}
        if scale is not None:
            payload["scale_estimate"] = scale.to_dict()
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0 if report.valid else 2

    color = _supports_color(sys.stdout)
    status_word = _style("VALID", "1;32", color=color) if report.valid else _style("INVALID", "1;31", color=color)
    lines: list[str] = [f"Workflow Validation: {status_word}"]
    lines.append(f"  file   : {_ascii_safe(str(namespace.workflow))}")
    if report.schema is not None:
        version_suffix = (
            f" (saved by {_ascii_safe(report.software_version)})"
            if report.software_version
            else ""
        )
        lines.append(f"  schema : {report.schema}{version_suffix}")
    if report.valid and report.plan is not None:
        if report.requires_input:
            if input_file_count is not None:
                noun = "structure" if input_file_count == 1 else "structures"
                src_label = _ascii_safe(str(namespace.input))
                lines.append(
                    f"  input  : required ({src_label}: {_format_int(input_file_count)} {noun})"
                )
            else:
                lines.append("  input  : required")
        else:
            lines.append("  input  : not required (this workflow generates its own structures)")

        lines.append("")
        lines.append(_style(f"Pipeline ({len(report.stages)} stages)", "1", color=color))
        lines.extend(_render_plan_tree(report.plan, scale, color=color))

        if scale is not None:
            seed_suffix = " (for 1 seed)" if assumed_seed else ""
            lines.append("")
            lines.append(
                f"Estimated Scale{seed_suffix}: "
                f"final={_format_count_range(scale.final_min, scale.final_max)}, "
                f"peak={_format_count_range(scale.peak_min, scale.peak_max)}, "
                f"risk={_format_risk_badge(scale.risk_level, color=color)}"
            )

    if report.errors:
        lines.append("")
        lines.append(_style(f"Errors ({len(report.errors)})", "1;31", color=color))
        for issue in report.errors:
            card_prefix = f" ({issue.card})" if issue.card else ""
            lines.append(f"  x [{issue.code}] {issue.path}{card_prefix}: {_ascii_safe(issue.message)}")

    all_warnings: list[str] = []
    for issue in report.warnings:
        card_prefix = f" ({issue.card})" if issue.card else ""
        all_warnings.append(f"[{issue.code}] {issue.path}{card_prefix}: {_ascii_safe(issue.message)}")
    if scale is not None:
        for warning in scale.warnings:
            all_warnings.append(_ascii_safe(warning))
    if all_warnings:
        lines.append("")
        lines.append(_style(f"Warnings ({len(all_warnings)})", "33", color=color))
        for warning in all_warnings:
            lines.append(f"  ! {warning}")

    print("\n".join(lines))
    return 0 if report.valid else 2


def _inspect_dry_run_structures(structures: list[Any]) -> dict[str, Any]:
    """Compute lightweight composition, atom-count, and min-distance checks for dry runs."""
    import numpy as np

    formula_counts: Counter[str] = Counter()
    atom_counts: list[int] = []
    elements: set[str] = set()
    for atoms in structures:
        formula_counts[str(atoms.get_chemical_formula())] += 1
        atom_counts.append(len(atoms))
        elements.update(atoms.get_chemical_symbols())

    inspected = structures[:_DRY_RUN_MAX_INSPECT]
    min_dist: float | None = None
    close_contacts = 0
    severe_overlaps = 0
    for atoms in inspected:
        if len(atoms) < 2:
            continue
        pbc_any = bool(np.any(atoms.pbc))
        cell_det = abs(float(np.linalg.det(np.asarray(atoms.cell.array, dtype=float))))
        use_mic = pbc_any and cell_det > 1e-12
        dists = atoms.get_all_distances(mic=use_mic)
        np.fill_diagonal(dists, np.inf)
        frame_min = float(np.min(dists))
        if np.isfinite(frame_min):
            if min_dist is None or frame_min < min_dist:
                min_dist = frame_min
            if frame_min < _CLOSE_CONTACT_A:
                close_contacts += 1
            if frame_min < _SEVERE_OVERLAP_A:
                severe_overlaps += 1

    return {
        "elements": sorted(elements),
        "atom_count_range": (
            {"min": min(atom_counts), "max": max(atom_counts)}
            if atom_counts
            else None
        ),
        "top_formulas": [
            {"formula": formula, "count": count}
            for formula, count in formula_counts.most_common(5)
        ],
        "inspected_count": len(inspected),
        "min_distance_A": round(min_dist, 4) if min_dist is not None else None,
        "close_contact_frames": close_contacts,
        "severe_overlap_frames": severe_overlaps,
    }


def _select_outputs(result: Any, namespace: argparse.Namespace) -> list[Any]:
    scope = namespace.scope or "final"
    if namespace.card:
        selected: list[Any] = []
        for card_class in namespace.card:
            selected.extend(result.outputs(card_class))
        return selected
    if namespace.stage:
        selected = []
        for stage_index in namespace.stage:
            selected.extend(result.outputs(index=stage_index))
        return selected
    return result.select(scope)


def _run(namespace: argparse.Namespace) -> int:
    if namespace.scope is not None and (namespace.card or namespace.stage):
        _fail("--scope cannot be combined with --card or --stage")
        return 2
    if namespace.card and namespace.stage:
        _fail("--card cannot be combined with --stage")
        return 2
    if namespace.output_dir and (namespace.card or namespace.stage):
        _fail("--output-dir cannot be combined with --card or --stage")
        return 2
    if namespace.output_dir and namespace.scope == "all":
        _fail("--output-dir cannot be combined with --scope all")
        return 2
    if namespace.stage and any(stage_index < 1 for stage_index in namespace.stage):
        _fail("--stage indices must be >= 1")
        return 2
    if namespace.dry_run and namespace.dry_run_seeds < 1:
        _fail("--dry-run-seeds must be >= 1")
        return 2

    run: WorkflowRun = load_workflow(Path(namespace.workflow))
    requires_input = run.requires_input()

    # Validate fork requirements statically BEFORE running or writing any files.
    if namespace.output_dir and not _plan_has_fork_branches(run.plan):
        raise WorkflowError(
            "--output-dir requires a workflow ending in a WorkflowFork with enabled branches"
        )
    if namespace.scope == "branches" and not _plan_has_fork_branches(run.plan):
        raise WorkflowError(
            "scope 'branches' requires a workflow ending in a WorkflowFork with enabled branches"
        )

    if namespace.input:
        structures = _read_structures(namespace.input)
        if not structures:
            _fail(f"{namespace.input} contains no structures")
            return 2
    elif requires_input:
        _fail("this workflow requires an input structure file (-i/--input)")
        return 2
    else:
        structures = []

    total_input_structures = len(structures)
    if namespace.dry_run:
        from .core.workflow_scale import estimate_workflow_output_scale

        if structures:
            structures = structures[: namespace.dry_run_seeds]
        scale = estimate_workflow_output_scale(run.plan, input_count=len(structures))
        if scale.risk_level in {"high", "blocked"} or scale.peak_max > _DRY_RUN_MAX_PEAK:
            _fail(
                f"dry-run refused before execution: estimated peak output "
                f"({_format_int(scale.peak_max)} structures, risk={scale.risk_level}) "
                f"exceeds safety limit ({_format_int(_DRY_RUN_MAX_PEAK)}). "
                "Narrow scan grids or run without --dry-run."
            )
            return 2

    # Cards pull in NepTrainKit.config, which re-applies the saved level.
    _configure_logging(getattr(namespace, "verbose", False))

    stage_timings: dict[int, float] = {}

    def _on_stage(stage: Any, total_stages: int, elapsed: float) -> None:
        stage_timings[int(stage.index)] = float(elapsed)
        if namespace.quiet or namespace.json:
            return
        if namespace.verbose or total_stages > 1 or elapsed >= 1.0:
            print(
                f"[{stage.index}/{total_stages}] {stage.card_class}: "
                f"{stage.input_count} in, {len(stage)} out ({elapsed:.2f}s)",
                file=sys.stderr,
                flush=True,
            )

    t0 = time.perf_counter()
    result = run.run(structures, on_stage=_on_stage)
    selected = _select_outputs(result, namespace)

    written_entries: list[dict[str, Any]] = []
    if not namespace.dry_run:
        if namespace.output_dir and not result.branch_outputs:
            raise WorkflowError(
                "--output-dir requires a workflow ending in a WorkflowFork with enabled branches"
            )

        if namespace.output:
            if not namespace.quiet and not namespace.json and len(selected) >= 1000:
                print(
                    f"Writing {_format_int(len(selected))} structures to {namespace.output}...",
                    file=sys.stderr,
                    flush=True,
                )
            _write_structures(namespace.output, selected)
            written_entries.append(
                {
                    "path": str(namespace.output),
                    "structures": len(selected),
                    "size_bytes": Path(namespace.output).stat().st_size,
                }
            )

        if namespace.output_dir:
            out_dir = Path(namespace.output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            used_names: set[str] = set()
            for branch in result.branch_outputs:
                filename = branch_export_filename(branch.name, branch.branch_id, used_names)
                branch_path = out_dir / filename
                _write_structures(str(branch_path), branch.structures)
                written_entries.append(
                    {
                        "path": str(branch_path),
                        "branch_id": branch.branch_id,
                        "branch_name": branch.name,
                        "structures": len(branch.structures),
                        "size_bytes": branch_path.stat().st_size,
                    }
                )

    total_elapsed = time.perf_counter() - t0
    scope_label = _describe_selection_scope(namespace)
    dry_run_stats = _inspect_dry_run_structures(selected) if namespace.dry_run else None

    if namespace.json:
        payload: dict[str, Any] = {
            "workflow": str(namespace.workflow),
            "dry_run": bool(namespace.dry_run),
            "scope": scope_label,
            "input_count": len(structures),
            "output_count": len(selected),
            "elapsed_s": round(total_elapsed, 4),
            "stages": [
                {
                    "index": output.index,
                    "card_class": output.card_class,
                    "input_count": output.input_count,
                    "output_count": len(output),
                    "elapsed_s": round(stage_timings.get(int(output.index), 0.0), 4),
                }
                for output in result.card_outputs
            ],
            "written": written_entries,
        }
        if namespace.dry_run:
            payload["input_total_available"] = total_input_structures
            payload["geometry_check"] = dry_run_stats
        if result.branch_outputs:
            payload["branches"] = [
                {
                    "index": branch.index,
                    "branch_id": branch.branch_id,
                    "name": branch.name,
                    "structures": len(branch.structures),
                }
                for branch in result.branch_outputs
            ]
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    if not namespace.quiet:
        _print_summary(
            result,
            input_count=len(structures),
            output_count=len(selected),
            stage_timings=stage_timings,
            total_elapsed=total_elapsed,
            scope_label=scope_label,
            written_entries=written_entries,
            dry_run=bool(namespace.dry_run),
            dry_run_stats=dry_run_stats,
            total_input_available=total_input_structures,
        )
    return 0


def _describe_selection_scope(namespace: argparse.Namespace) -> str:
    if namespace.card:
        return "card:" + ",".join(namespace.card)
    if namespace.stage:
        return "stage:" + ",".join(str(idx) for idx in namespace.stage)
    return namespace.scope or "final"


def _print_summary(
    result: Any,
    *,
    input_count: int,
    output_count: int,
    stage_timings: dict[int, float],
    total_elapsed: float,
    scope_label: str,
    written_entries: list[dict[str, Any]],
    dry_run: bool = False,
    dry_run_stats: dict[str, Any] | None = None,
    total_input_available: int | None = None,
) -> None:
    """Print an aligned ASCII-safe run summary table and totals."""
    color = _supports_color(sys.stdout)
    if dry_run:
        header = _style(f"Workflow Dry-Run Complete ({_format_duration(total_elapsed)})", "1;36", color=color)
    else:
        header = _style(f"Workflow Complete ({_format_duration(total_elapsed)})", "1;32", color=color)

    lines: list[str] = [header, ""]

    if result.card_outputs:
        idx_w = max(1, max(len(str(o.index)) for o in result.card_outputs))
        name_w = max(4, max(len(o.card_class) for o in result.card_outputs))
        in_w = max(2, max(len(str(o.input_count)) for o in result.card_outputs))
        out_w = max(3, max(len(str(len(o))) for o in result.card_outputs))
        time_strs = {
            int(o.index): _format_duration(stage_timings.get(int(o.index), 0.0))
            for o in result.card_outputs
        }
        time_w = max(4, max(len(s) for s in time_strs.values()))

        lines.append(
            f"  {'#':>{idx_w}}  {'Card':<{name_w}}  {'In':>{in_w}}  {'Out':>{out_w}}  {'Time':>{time_w}}"
        )
        lines.append(
            f"  {'-' * idx_w}  {'-' * name_w}  {'-' * in_w}  {'-' * out_w}  {'-' * time_w}"
        )
        for output in result.card_outputs:
            lines.append(
                f"  {output.index:>{idx_w}}  {output.card_class:<{name_w}}  "
                f"{output.input_count:>{in_w}}  {len(output):>{out_w}}  "
                f"{time_strs[int(output.index)]:>{time_w}}"
            )
        lines.append("")

    lines.append(_style("Summary", "1", color=color))
    in_noun = "structure" if input_count == 1 else "structures"
    out_noun = "structure" if output_count == 1 else "structures"
    if dry_run and total_input_available is not None and total_input_available > input_count:
        lines.append(
            f"  input   : {_format_int(input_count)} {in_noun} "
            f"(sampled from {_format_int(total_input_available)})"
        )
    else:
        lines.append(f"  input   : {_format_int(input_count)} {in_noun}")
    lines.append(f"  output  : {_format_int(output_count)} {out_noun} (scope: {scope_label})")

    if dry_run and dry_run_stats is not None:
        elements = ", ".join(dry_run_stats.get("elements") or ()) or "(none)"
        atom_range = dry_run_stats.get("atom_count_range")
        if atom_range:
            if atom_range["min"] == atom_range["max"]:
                atoms_text = f"{atom_range['min']} atoms each"
            else:
                atoms_text = f"{atom_range['min']}..{atom_range['max']} atoms"
            lines.append(f"  samples : {elements} ({atoms_text})")
        min_dist = dry_run_stats.get("min_distance_A")
        if min_dist is not None:
            warn_parts: list[str] = []
            if dry_run_stats.get("severe_overlap_frames"):
                warn_parts.append(
                    f"{dry_run_stats['severe_overlap_frames']} severe overlap (<0.5 A)"
                )
            elif dry_run_stats.get("close_contact_frames"):
                warn_parts.append(
                    f"{dry_run_stats['close_contact_frames']} close contact (<1.0 A)"
                )
            suffix = f"  [{'; '.join(warn_parts)}]" if warn_parts else "  [ok]"
            lines.append(
                f"  min dist: {min_dist:.3f} A (checked {dry_run_stats['inspected_count']} frames){suffix}"
            )
        lines.append("  written : none (dry-run mode)")
    elif written_entries:
        for entry in written_entries:
            size_text = _format_bytes(entry["size_bytes"])
            branch_tag = (
                f" [branch {entry['branch_id']}: {_ascii_safe(entry['branch_name'])}]"
                if "branch_id" in entry
                else ""
            )
            lines.append(
                f"  written : {_ascii_safe(entry['path'])} "
                f"({_format_int(entry['structures'])} structures, {size_text}){branch_tag}"
            )
    else:
        lines.append("  written : none (pass -o FILE or --output-dir DIR to save)")

    print("\n".join(lines))


def _read_structures(path: str) -> list[Any]:
    import re

    import numpy as np
    from ase import Atom
    from ase.io import read

    from .config import Config
    from .core.config_type import append_config_tag
    from .core.structure import sanitize_ase_atoms_info

    raw_atoms = list(read(path, index=":"))
    default_cfg = str(Config.get("widget", "default_config_type", "neptrainkit") or "neptrainkit")
    structures: list[Any] = []
    for atom in raw_atoms:
        if isinstance(atom, Atom):
            continue
        sanitize_ase_atoms_info(atom)
        if "config_type" in atom.info:
            atom.info["Config_type"] = atom.info["config_type"]
            del atom.info["config_type"]
        raw_cfg = atom.info.get("Config_type", default_cfg)
        if isinstance(raw_cfg, np.ndarray):
            tokens = [str(x) for x in raw_cfg.tolist() if str(x).strip()]
        elif isinstance(raw_cfg, (list, tuple, set)):
            tokens = [str(x) for x in raw_cfg if str(x).strip()]
        else:
            tokens = [t for t in re.split(r"[|\s]+", str(raw_cfg).strip()) if t]
        atom.info["Config_type"] = ""
        for token in tokens:
            append_config_tag(atom, token)
        if not atom.info.get("Config_type"):
            atom.info["Config_type"] = default_cfg
        structures.append(atom)
    return structures


def _write_structures(path: str, structures: list[Any]) -> None:
    from ase.io import write

    from .core.io.atomic import atomic_text_output
    from .core.magnetism import prepare_magnetic_extxyz_export

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with atomic_text_output(destination) as handle:
        write(
            handle,
            [prepare_magnetic_extxyz_export(atoms) for atoms in structures],
            format=OUTPUT_FORMAT,
        )


def _write_json_output(path: str, payload: Any) -> None:
    from .core.io.atomic import atomic_text_output

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    with atomic_text_output(destination) as handle:
        handle.write(rendered)


def _build_audit_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=AUDIT_PROG,
        description=(
            "Run Training Set Audit headlessly on an EXTXYZ/XYZ dataset and "
            "export a privacy-redacted summary."
        ),
    )
    parser.add_argument("dataset", help="EXTXYZ/XYZ dataset file to audit")
    parser.add_argument(
        "--model",
        default=None,
        metavar="NEP_TXT",
        help="optional NEP model file (nep.txt) for local-chemistry and pair-contact audits",
    )
    parser.add_argument(
        "--scope",
        default="active",
        choices=("active", "all"),
        help="audit scope recorded in the summary (default: active)",
    )
    parser.add_argument(
        "--no-phase",
        action="store_true",
        help="skip structural phase-inventory classification",
    )
    parser.add_argument(
        "--no-magnetism",
        action="store_true",
        help="skip magnetic-order inventory classification",
    )
    parser.add_argument(
        "--include-paths",
        action="store_true",
        help="retain dataset/model file paths and dataset identifier in output (stripped by default)",
    )
    parser.add_argument(
        "--fail-on",
        default="none",
        choices=("none", "blocker", "review"),
        help=(
            "exit with code 1 when findings reach this severity gate: "
            "none (default, always exit 0), blocker (fail on blockers), "
            "or review (fail on blockers or reviews)"
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="print machine-readable JSON audit summary to stdout",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        metavar="OUTPUT_JSON",
        help="atomically write the JSON audit summary to this file",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="also show detailed dimension breakdown and library diagnostics",
    )
    return parser


def _audit_gate_exit_code(payload: dict[str, Any], fail_on: str) -> int:
    if fail_on == "none":
        return 0
    by_kind = payload.get("overview", {}).get("finding_counts", {}).get("by_kind", {})
    blockers = int(by_kind.get("blocker", 0) or 0)
    reviews = int(by_kind.get("review", 0) or 0)
    if fail_on == "blocker":
        return 1 if blockers > 0 else 0
    if fail_on == "review":
        return 1 if (blockers > 0 or reviews > 0) else 0
    return 0


def run_audit_cli(argv: list[str] | None = None) -> int:
    """Run ``nepkit audit ...`` headlessly without importing Qt GUI modules."""
    args = list(sys.argv[1:] if argv is None else argv)
    parser = _build_audit_parser()
    try:
        namespace = parser.parse_args(args)
    except SystemExit as exc:
        return int(exc.code or 0)

    _configure_logging(getattr(namespace, "verbose", False))

    try:
        from .core.audit.summary_json import (
            build_audit_summary_payload,
            format_audit_summary_text,
            run_headless_audit,
        )

        audit_run = run_headless_audit(
            namespace.dataset,
            model_path=namespace.model,
            scope=namespace.scope,
            include_phase=not namespace.no_phase,
            include_magnetism=not namespace.no_magnetism,
        )
        payload = build_audit_summary_payload(
            audit_run,
            include_paths=namespace.include_paths,
            model_path=namespace.model,
        )
        if namespace.output:
            _write_json_output(namespace.output, payload)

        if namespace.json:
            print(json.dumps(payload, indent=2, ensure_ascii=False))
        else:
            print(
                format_audit_summary_text(
                    payload,
                    verbose=bool(namespace.verbose),
                    color=_supports_color(sys.stdout),
                )
            )
            if namespace.output:
                print(f"written: {_ascii_safe(str(namespace.output))}")
        return _audit_gate_exit_code(payload, namespace.fail_on)
    except FileNotFoundError as exc:
        detail = str(exc)
        if exc.filename and str(exc.filename) not in detail:
            detail = (
                f"file not found: {exc.filename}"
                if detail.startswith("[Errno")
                else f"{detail}: {exc.filename}"
            )
        elif detail.startswith("[Errno"):
            detail = f"file not found: {detail.split(': ', 1)[-1]}"
        _fail(detail or "a required file is missing")
        return 2
    except ValueError as exc:
        _fail(str(exc))
        return 2
    except OSError as exc:
        _fail(f"{exc.strerror or exc}")
        return 2


def _build_cards_parser() -> argparse.ArgumentParser:
    from .core.cards.catalog import VALID_CARD_KINDS

    parser = argparse.ArgumentParser(
        prog=CARDS_PROG,
        description=(
            "Browse Make Dataset cards and export their machine-readable parameter catalog."
        ),
    )
    parser.add_argument(
        "--card",
        action="extend",
        nargs="+",
        default=None,
        metavar="CLASS",
        help="filter to one or more card classes (repeatable or space-separated)",
    )
    parser.add_argument(
        "--kind",
        action="extend",
        nargs="+",
        default=None,
        choices=VALID_CARD_KINDS,
        help="filter by card kind",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="print machine-readable JSON card catalog",
    )
    return parser


def run_cards_cli(argv: list[str] | None = None) -> int:
    """Run ``nepkit cards ...`` without importing Qt GUI modules."""
    args = list(sys.argv[1:] if argv is None else argv)
    parser = _build_cards_parser()
    try:
        namespace = parser.parse_args(args)
    except SystemExit as exc:
        return int(exc.code or 0)

    selected_cards: list[str] | None = None
    if namespace.card is not None:
        selected_cards = [
            token.strip()
            for raw in namespace.card
            for token in str(raw).split(",")
            if token.strip()
        ]

    try:
        from .core.cards.catalog import (
            build_card_catalog,
            format_card_catalog_text,
        )

        catalog = build_card_catalog(cards=selected_cards, kinds=namespace.kind)
    except ValueError as exc:
        _fail(str(exc))
        return 2

    if namespace.json:
        print(json.dumps(catalog, indent=2, ensure_ascii=False))
    else:
        print(
            format_card_catalog_text(
                catalog,
                detailed=bool(selected_cards),
                color=_supports_color(sys.stdout),
            )
        )
    return 0


def _build_mcp_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=MCP_PROG,
        description=(
            "Run the read-only local NepTrainKit MCP JSON-RPC 2.0 server over stdio."
        ),
    )
    parser.add_argument(
        "--allow-root",
        action="append",
        default=None,
        metavar="DIR",
        help=(
            "allow reading local files under DIR (repeatable; defaults to current "
            "working directory)"
        ),
    )
    parser.add_argument(
        "--list-tools",
        action="store_true",
        help="print the MCP tool catalog as JSON and exit 0",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="emit library diagnostics to stderr",
    )
    return parser


def run_mcp_cli(argv: list[str] | None = None) -> int:
    """Run ``nepkit mcp ...`` without importing Qt GUI modules."""
    args = list(sys.argv[1:] if argv is None else argv)
    parser = _build_mcp_parser()
    try:
        namespace = parser.parse_args(args)
    except SystemExit as exc:
        return int(exc.code or 0)

    from .logging_config import pin_log_level
    from .mcp_server import MCPServer, _MCPToolError

    pin_log_level("DEBUG" if namespace.verbose else "WARNING")

    try:
        server = MCPServer(allow_roots=namespace.allow_root)
    except _MCPToolError as exc:
        _fail(exc.message)
        return 2

    if namespace.list_tools:
        print(
            json.dumps(
                server.describe_tools_cli_payload(),
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0

    try:
        return server.serve_stdio()
    except KeyboardInterrupt:
        return 0


def _fail(message: str) -> None:
    print(f"error: {message}", file=sys.stderr)
