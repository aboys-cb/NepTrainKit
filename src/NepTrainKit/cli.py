"""Command line interface for NepTrainKit headless subcommands.

The graphical application remains the default entry point. Only when the first
argument names a recognised subcommand (``workflow``, ``validate``, ``audit``,
``cards``, or ``mcp``) does this module take over, so ``NepTrainKit`` and
``nepkit`` keep launching the GUI exactly as before.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .core.cards.errors import CardOperationError
from .core.workflow import (
    WorkflowError,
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
    "run_validate_cli",
    "run_workflow_cli",
]

PROG = "nepkit workflow"
AUDIT_PROG = "nepkit audit"
CARDS_PROG = "nepkit cards"
MCP_PROG = "nepkit mcp"
SUBCOMMANDS = frozenset({"workflow", "validate", "audit", "cards", "mcp"})
OUTPUT_FORMAT = "extxyz"


def main(argv: list[str] | None = None) -> int:
    """Run the NepTrainKit CLI and return a process exit code."""
    return run_cli(argv)


def run_cli(argv: list[str] | None = None) -> int:
    """Dispatch top-level ``nepkit`` CLI subcommands.

    - ``nepkit validate ...`` forwards to :mod:`NepTrainKit.core.validation.cli`
      while preserving its 0/1/2 exit codes.
    - ``nepkit audit ...`` runs the headless training-set audit CLI.
    - ``nepkit cards ...`` prints the machine-readable Make Dataset card catalog.
    - ``nepkit mcp ...`` starts the read-only local stdio MCP Server.
    - ``nepkit workflow ...`` (or a direct workflow subcommand like
      ``run_cli(["run", ...])``) runs the headless workflow CLI.
    """
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "validate":
        return run_validate_cli(args[1:])
    if args and args[0] == "audit":
        return run_audit_cli(args[1:])
    if args and args[0] == "cards":
        return run_cards_cli(args[1:])
    if args and args[0] == "mcp":
        return run_mcp_cli(args[1:])
    return run_workflow_cli(args)


def run_validate_cli(argv: list[str] | None = None) -> int:
    """Forward ``nepkit validate ...`` to :mod:`NepTrainKit.core.validation.cli`."""
    from .core.validation.cli import main as validation_main

    args = list(sys.argv[1:] if argv is None else argv)
    try:
        code = validation_main(args)
    except SystemExit as exc:
        if exc.code is None:
            return 0
        if isinstance(exc.code, int):
            return exc.code
        print(exc.code, file=sys.stderr)
        return 1
    return 0 if code is None else int(code)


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
        # A card may raise this for a missing model file with its own wording and
        # no ``filename``, while a missing input surfaces as a plain errno text.
        detail = str(exc)
        if exc.filename and str(exc.filename) not in detail:
            detail = f"file not found: {exc.filename}" if detail.startswith("[Errno") else (
                f"{detail}: {exc.filename}"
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
        description="Run, validate, or inspect a workflow exported from the Make Dataset workbench.",
    )
    subparsers = parser.add_subparsers(dest="command", metavar="{preview,validate,run}")

    preview = subparsers.add_parser(
        "preview",
        help="show what a workflow would do without running it",
    )
    preview.add_argument("workflow", help="exported workflow JSON file")
    preview.add_argument(
        "-i",
        "--input",
        help="input structure file; omit to see whether it is required",
    )

    validate = subparsers.add_parser(
        "validate",
        help="validate workflow schema, cards, and parameters without running it",
    )
    validate.add_argument("workflow", help="exported workflow JSON file")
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
    run.add_argument("-o", "--output", help="destination file (default: stdout summary only)")
    run.add_argument(
        "--output-dir",
        default=None,
        metavar="DIR",
        help=(
            "write one EXTXYZ file per branch into DIR "
            "(for --scope branches or an unmerged WorkflowFork)"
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
    """Keep stderr usable in pipelines unless diagnostics were requested.

    The package initializes logging from the user's saved preference, which is
    often ``DEBUG`` while working in the GUI. A command line run should not
    inherit that: stdout carries the result summary and stderr should carry
    errors, so scripts can read both without filtering.

    ``NepTrainKit.config`` re-applies the saved level as an import side effect,
    so the first card that needs configuration would turn DEBUG back on. Pinning
    the level keeps the caller's choice in charge.
    """
    from .logging_config import pin_log_level

    pin_log_level("DEBUG" if verbose else "INFO")


def _preview(namespace: argparse.Namespace) -> int:
    run = load_workflow(Path(namespace.workflow))
    stages = run.preview()

    print(f"workflow: {namespace.workflow}")
    if run.plan.software_version:
        print(f"saved by: {run.plan.software_version} (schema {run.plan.schema})")
    print(f"cards: {len(stages)}")
    print()

    width = max((len(stage.card_class) for stage in stages), default=0)
    for stage in stages:
        print(f"  {stage.index:>2}. {stage.card_class:<{width}}  {stage.kind}")

    print()
    if run.requires_input():
        print("input: required")
        if namespace.input:
            structures = _read_structures(namespace.input)
            print(f"  {namespace.input}: {len(structures)} structure(s)")
    else:
        print("input: not required (this workflow generates its own structures)")

    print("no structures were produced; use 'run' to execute")
    return 0


def _validate(namespace: argparse.Namespace) -> int:
    report = validate_workflow(Path(namespace.workflow))

    if namespace.json:
        payload = {"workflow": str(namespace.workflow), **report.to_dict()}
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0 if report.valid else 2

    print(f"workflow: {namespace.workflow}")
    print(f"status: {'valid' if report.valid else 'invalid'}")
    if report.schema is not None:
        version_suffix = (
            f" (saved by {report.software_version})"
            if report.software_version
            else ""
        )
        print(f"schema: {report.schema}{version_suffix}")
    if report.valid:
        print(f"stages: {len(report.stages)}")
        width = max((len(stage.card_class) for stage in report.stages), default=0)
        for stage in report.stages:
            print(f"  {stage.index:>2}. {stage.card_class:<{width}}  {stage.kind}")
        if report.requires_input:
            print("input: required")
        else:
            print("input: not required (this workflow generates its own structures)")
    if report.errors:
        print(f"errors: {len(report.errors)}")
        for issue in report.errors:
            card_prefix = f" ({issue.card})" if issue.card else ""
            print(f"  - [{issue.code}] {issue.path}{card_prefix}: {issue.message}")
    if report.warnings:
        print(f"warnings: {len(report.warnings)}")
        for issue in report.warnings:
            card_prefix = f" ({issue.card})" if issue.card else ""
            print(f"  - [{issue.code}] {issue.path}{card_prefix}: {issue.message}")
    return 0 if report.valid else 2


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

    run: WorkflowRun = load_workflow(Path(namespace.workflow))
    requires_input = run.requires_input()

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

    # Cards pull in NepTrainKit.config, which re-applies the saved level.
    _configure_logging(getattr(namespace, "verbose", False))

    def _on_stage(stage: Any, total_stages: int, elapsed: float) -> None:
        if namespace.quiet:
            return
        if namespace.verbose or total_stages > 1 or elapsed >= 1.0:
            print(
                f"[{stage.index}/{total_stages}] {stage.card_class}: "
                f"{stage.input_count} in, {len(stage)} out ({elapsed:.2f}s)",
                file=sys.stderr,
                flush=True,
            )

    result = run.run(structures, on_stage=_on_stage)

    scope = namespace.scope or "final"
    if namespace.card:
        selected: list[Any] = []
        for card_class in namespace.card:
            selected.extend(result.outputs(card_class))
    elif namespace.stage:
        selected = []
        for stage_index in namespace.stage:
            selected.extend(result.outputs(index=stage_index))
    else:
        selected = result.select(scope)

    written_paths: list[str] = []
    if namespace.output:
        _write_structures(namespace.output, selected)
        written_paths.append(namespace.output)

    if namespace.output_dir:
        if not result.branch_outputs:
            raise WorkflowError(
                "--output-dir requires a workflow ending in a WorkflowFork with enabled branches"
            )
        out_dir = Path(namespace.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        used_names: set[str] = set()
        for branch in result.branch_outputs:
            filename = branch_export_filename(branch.name, branch.branch_id, used_names)
            branch_path = out_dir / filename
            _write_structures(str(branch_path), branch.structures)
            written_paths.append(str(branch_path))

    if not namespace.quiet:
        _print_summary(result, len(structures), len(selected), written_paths)
    return 0


def _print_summary(
    result: Any,
    input_count: int,
    output_count: int,
    destinations: str | list[str] | None,
) -> None:
    """Print one alignment-friendly row per card, then the totals.

    Everything here is plain ASCII on purpose: a Windows Chinese console decodes
    stdout as cp936, where an arrow character becomes mojibake and breaks both
    the terminal and any pipeline that stores the output.
    """
    width = max((len(output.card_class) for output in result.card_outputs), default=0)
    for output in result.card_outputs:
        print(
            f"{output.card_class:<{width}}  "
            f"{output.input_count:>6} in  {len(output):>6} out"
        )
    print(f"total: {input_count} in, {output_count} out")
    if isinstance(destinations, str):
        destinations = [destinations]
    for destination in destinations or []:
        print(f"written: {destination}")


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
        help="also print library diagnostics to stderr",
    )
    return parser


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
            print(format_audit_summary_text(payload))
            if namespace.output:
                print(f"written: {namespace.output}")
        return 0
    except FileNotFoundError as exc:
        detail = str(exc)
        if exc.filename and str(exc.filename) not in detail:
            detail = f"file not found: {exc.filename}" if detail.startswith("[Errno") else (
                f"{detail}: {exc.filename}"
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
            "List Make Dataset cards and export their machine-readable parameter catalog."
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
        print(format_card_catalog_text(catalog, detailed=bool(selected_cards)))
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
