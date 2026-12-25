"""Zero-dependency, read-only local MCP Server over stdio for NepTrainKit.

Implements JSON-RPC 2.0 over stdio (supporting both standard newline-delimited
JSON and LSP-style ``Content-Length`` framed messages) using only the Python
standard library together with NepTrainKit's headless ``core/`` modules.

Design invariants:

- Zero ``PySide6``, ``NepTrainKit.ui``, ``NepTrainKit.src_rc``, or new
  third-party dependencies.
- Strictly read-only: every exposed tool declares ``readOnlyHint=True`` and
  ``destructiveHint=False``; no tool writes files, runs workflows, mutates the
  validation database, or triggers model evaluation.
- Explicit path boundary: every client-supplied filesystem path is resolved via
  ``Path.resolve()`` and verified to stay inside the ``--allow-root`` allowlist
  (defaulting to the current working directory).
"""

from __future__ import annotations

import contextlib
import copy
import json
import math
import re
import sqlite3
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, BinaryIO

__all__ = [
    "DEFAULT_PROTOCOL_VERSION",
    "JSONRPC_INTERNAL_ERROR",
    "JSONRPC_INVALID_PARAMS",
    "JSONRPC_INVALID_REQUEST",
    "JSONRPC_METHOD_NOT_FOUND",
    "JSONRPC_PARSE_ERROR",
    "MCPServer",
    "SERVER_NAME",
    "SUPPORTED_PROTOCOL_VERSIONS",
    "get_tool_definitions",
    "normalize_allowed_roots",
    "read_jsonrpc_message",
    "resolve_allowed_path",
    "write_jsonrpc_message",
]

SERVER_NAME = "neptrainkit"
SUPPORTED_PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")
DEFAULT_PROTOCOL_VERSION = "2025-03-26"

JSONRPC_PARSE_ERROR = -32700
JSONRPC_INVALID_REQUEST = -32600
JSONRPC_METHOD_NOT_FOUND = -32601
JSONRPC_INVALID_PARAMS = -32602
JSONRPC_INTERNAL_ERROR = -32603

_MAX_FRAME_BYTES = 32 * 1024 * 1024
_MAX_WORKFLOW_FILE_BYTES = 10 * 1024 * 1024
_DRY_RUN_MAX_ESTIMATED_PEAK = 1_000
_CLOSE_CONTACT_THRESHOLD_A = 1.0
_SEVERE_OVERLAP_THRESHOLD_A = 0.5
_HEADER_LINE_RE = re.compile(rb"^[A-Za-z][A-Za-z0-9-]*\s*:")
_READ_ONLY_ANNOTATIONS: dict[str, Any] = {
    "readOnlyHint": True,
    "destructiveHint": False,
    "idempotentHint": True,
    "openWorldHint": False,
}

_SERVER_INSTRUCTIONS = (
    "Read-only scientific tools for NepTrainKit: privacy-redacted dataset "
    "auditing, Make Dataset card catalog inspection (compact summary or full "
    "parameter schemas), strict workflow validation and scale estimation, "
    "AI L1 prompt pack generation, read-only validation library scorecard "
    "queries, seed structure inspection, and bounded in-memory workflow "
    "dry-runs."
)

_MODEL_PATH_FIELDS = frozenset({"model_path", "source_path", "dataset_ref"})


class _JSONRPCError(Exception):
    """Protocol-level JSON-RPC 2.0 error."""

    def __init__(self, code: int, message: str, *, data: Any = None) -> None:
        self.code = int(code)
        self.message = str(message)
        self.data = data
        super().__init__(self.code, self.message)


class _MCPToolError(Exception):
    """Tool-level execution, validation, or path-boundary rejection."""

    def __init__(self, code: str, message: str) -> None:
        self.code = str(code)
        self.message = str(message)
        super().__init__(self.code, self.message)


def _server_version() -> str:
    try:
        from NepTrainKit.version import __version__

        return str(__version__)
    except Exception:  # noqa: BLE001
        return "0+unknown"


def _sanitize_json_value(value: Any) -> Any:
    """Convert nested values into strict RFC 8259 JSON-compatible Python data."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): _sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json_value(item) for item in value]
    item_fn = getattr(value, "item", None)
    if callable(item_fn):
        try:
            return _sanitize_json_value(item_fn())
        except Exception:  # noqa: BLE001
            pass
    return str(value)


def _build_tool_definitions() -> list[dict[str, Any]]:
    return [
        {
            "name": "audit_dataset",
            "description": (
                "Run NepTrainKit Training Set Audit headlessly on an EXTXYZ/XYZ "
                "dataset and return a structured, privacy-redacted JSON diagnostic "
                "summary (paths and raw atomic coordinates omitted by default)."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "dataset_path": {
                        "type": "string",
                        "description": "Path to an EXTXYZ or XYZ dataset file within --allow-root.",
                    },
                    "model_path": {
                        "type": "string",
                        "description": (
                            "Optional path to a NEP model file (nep.txt) within --allow-root "
                            "for local-chemistry and pair-contact audits."
                        ),
                    },
                    "scope": {
                        "type": "string",
                        "enum": ["active", "all"],
                        "default": "active",
                        "description": "Audit scope recorded in the summary.",
                    },
                    "include_phase": {
                        "type": "boolean",
                        "default": True,
                        "description": "Include structural phase-inventory classification.",
                    },
                    "include_magnetism": {
                        "type": "boolean",
                        "default": True,
                        "description": "Include magnetic-order inventory classification.",
                    },
                    "include_paths": {
                        "type": "boolean",
                        "default": False,
                        "description": (
                            "Retain dataset/model file paths and identifier in the payload "
                            "(false by default for privacy)."
                        ),
                    },
                    "include_structure_indices": {
                        "type": "boolean",
                        "default": True,
                        "description": "Include bounded sample structure indices on findings.",
                    },
                    "max_index_samples": {
                        "type": "integer",
                        "minimum": 0,
                        "default": 20,
                        "description": "Maximum number of sample structure indices per finding.",
                    },
                },
                "required": ["dataset_path"],
                "additionalProperties": False,
            },
            "annotations": dict(_READ_ONLY_ANNOTATIONS),
        },
        {
            "name": "list_cards",
            "description": (
                "Return the machine-readable Make Dataset card catalog covering "
                "all 44 registered cards and containers. Defaults to a compact "
                "'summary' view when unfiltered and 'full' parameter schemas "
                "(types, defaults, physical units, value bounds, enum choices) "
                "when a non-empty 'cards' filter or detail='full' is requested."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "cards": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional list of card class names to filter.",
                    },
                    "kinds": {
                        "type": "array",
                        "items": {
                            "type": "string",
                            "enum": ["structure", "dataset", "generator", "group", "fork"],
                        },
                        "description": "Optional list of card kinds to filter.",
                    },
                    "detail": {
                        "type": "string",
                        "enum": ["summary", "full"],
                        "description": (
                            "Catalog verbosity: 'summary' returns lightweight metadata and "
                            "parameter names; 'full' returns complete parameter contracts. "
                            "Defaults to 'full' when 'cards' is non-empty, otherwise 'summary'."
                        ),
                    },
                },
                "additionalProperties": False,
            },
            "annotations": dict(_READ_ONLY_ANNOTATIONS),
        },
        {
            "name": "validate_workflow",
            "description": (
                "Strictly validate a Make Dataset workflow from a JSON object, "
                "raw JSON/Markdown text, or local file path; returns validation "
                "issues, stage preview, output scale and combinatorial-explosion "
                "risk level, and a canonical schema-2 document."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "workflow": {
                        "type": "object",
                        "description": "Workflow JSON object to validate.",
                    },
                    "workflow_text": {
                        "type": "string",
                        "description": "Raw JSON text or Markdown containing a fenced workflow JSON block.",
                    },
                    "workflow_path": {
                        "type": "string",
                        "description": "Path to a workflow JSON or Markdown file within --allow-root.",
                    },
                    "input_count": {
                        "type": "integer",
                        "minimum": 0,
                        "default": 1,
                        "description": "Assumed seed structure count for output scale estimation.",
                    },
                    "max_recommended_outputs": {
                        "type": "integer",
                        "minimum": 1,
                        "default": 5000,
                        "description": "Recommended structure output ceiling before high-risk warning.",
                    },
                    "hard_limit_outputs": {
                        "type": "integer",
                        "minimum": 1,
                        "default": 50000,
                        "description": "Hard structure output threshold for blocked scale risk.",
                    },
                },
                "additionalProperties": False,
            },
            "annotations": dict(_READ_ONLY_ANNOTATIONS),
        },
        {
            "name": "build_workflow_prompt_pack",
            "description": (
                "Build a privacy-redacted Make Dataset AI workflow prompt pack "
                "for a modeling goal and optional audit summary or dataset file "
                "(local paths, project names, and atomic coordinates are always stripped)."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "goal": {
                        "type": "string",
                        "default": "",
                        "description": "Target training-set generation or gap-closing goal.",
                    },
                    "audit_summary": {
                        "type": "object",
                        "description": "Optional pre-computed audit summary JSON payload.",
                    },
                    "dataset_path": {
                        "type": "string",
                        "description": (
                            "Optional EXTXYZ/XYZ dataset path within --allow-root; "
                            "audited headlessly and privacy-redacted before embedding."
                        ),
                    },
                    "model_path": {
                        "type": "string",
                        "description": (
                            "Optional NEP model file (nep.txt) within --allow-root "
                            "(used only together with dataset_path)."
                        ),
                    },
                    "include_phase": {
                        "type": "boolean",
                        "default": True,
                        "description": "Include phase inventory when auditing dataset_path.",
                    },
                    "include_magnetism": {
                        "type": "boolean",
                        "default": True,
                        "description": "Include magnetic inventory when auditing dataset_path.",
                    },
                    "focus_groups": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": (
                            "Optional card focus groups (lattice, defect, alloy, "
                            "magnetism, solvation, filter)."
                        ),
                    },
                    "seed_hint": {
                        "type": "string",
                        "default": "",
                        "description": "Description of initial seed structure(s).",
                    },
                    "budget": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Optional target upper bound on generated structures.",
                    },
                    "language": {
                        "type": "string",
                        "enum": ["zh", "en"],
                        "default": "zh",
                        "description": "Prompt language ('zh' or 'en').",
                    },
                    "max_cards": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 44,
                        "default": 18,
                        "description": "Maximum number of relevant cards included in the prompt.",
                    },
                },
                "additionalProperties": False,
            },
            "annotations": dict(_READ_ONLY_ANNOTATIONS),
        },
        {
            "name": "validation_scorecard",
            "description": (
                "Read-only query against a NepTrainKit validation library: list "
                "benchmark suites and captured models, or inspect cached scorecard "
                "metrics for a specific suite without running inference or modifying the database."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["list", "scorecard"],
                        "description": (
                            "Operation to perform: 'list' (suites and models) or "
                            "'scorecard' (cached metrics for one suite). Defaults to "
                            "'scorecard' when 'suite' is supplied, otherwise 'list'."
                        ),
                    },
                    "library_path": {
                        "type": "string",
                        "description": (
                            "Optional path to a NepTrainKit validation library folder "
                            "within --allow-root (defaults to NEPTRAINKIT_LIBRARY or user setting)."
                        ),
                    },
                    "suite": {
                        "oneOf": [{"type": "string"}, {"type": "integer"}],
                        "description": "Benchmark suite name or numeric ID (used for action='scorecard').",
                    },
                    "model_ids": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "description": "Optional model IDs to include in the scorecard.",
                    },
                    "starred_only": {
                        "type": "boolean",
                        "default": False,
                        "description": "When listing models, include only starred versions.",
                    },
                    "tolerance": {
                        "type": "number",
                        "minimum": 0.0,
                        "default": 0.05,
                        "description": "Relative baseline comparison tolerance.",
                    },
                    "include_paths": {
                        "type": "boolean",
                        "default": False,
                        "description": "Retain local filesystem paths in listed library/model metadata.",
                    },
                },
                "additionalProperties": False,
            },
            "annotations": dict(_READ_ONLY_ANNOTATIONS),
        },
        {
            "name": "inspect_seed_structures",
            "description": (
                "Read-only structural inspection of a seed structure file "
                "(EXTXYZ, XYZ, POSCAR, CIF, etc.) within --allow-root. Returns "
                "frame count, chemical formulas, atom counts, element set, "
                "lattice parameters (a, b, c, alpha, beta, gamma), PBC flags, "
                "Config_type tags, and magnetic-moment/group array metadata "
                "without leaking raw atomic coordinates."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path to a seed structure file within --allow-root.",
                    },
                    "max_frames": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 100,
                        "default": 10,
                        "description": "Maximum number of frames to inspect in per-frame detail (default 10, max 100).",
                    },
                },
                "required": ["path"],
                "additionalProperties": False,
            },
            "annotations": dict(_READ_ONLY_ANNOTATIONS),
        },
        {
            "name": "dry_run_workflow",
            "description": (
                "Validate, pre-check scale risk, and dry-run a Make Dataset "
                "workflow strictly in memory (zero disk writes) on at most 1 seed "
                "frame (or 0 for generator workflows). Catches structure-dependent "
                "CardOperationError/WorkflowError failures and returns per-stage "
                "counts, output formulas, atom-count range, and shortest "
                "pair-distance health."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "workflow": {
                        "type": "object",
                        "description": "Workflow JSON object to dry-run.",
                    },
                    "workflow_text": {
                        "type": "string",
                        "description": "Raw JSON text or Markdown containing a fenced workflow JSON block.",
                    },
                    "workflow_path": {
                        "type": "string",
                        "description": "Path to a workflow JSON or Markdown file within --allow-root.",
                    },
                    "seed_path": {
                        "type": "string",
                        "description": (
                            "Optional path to a seed structure file within --allow-root "
                            "(required only when the workflow requires input structures)."
                        ),
                    },
                    "max_outputs": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 100,
                        "default": 20,
                        "description": "Maximum number of output structures to inspect for pair-distance health (default 20, max 100).",
                    },
                },
                "additionalProperties": False,
            },
            "annotations": dict(_READ_ONLY_ANNOTATIONS),
        },
    ]


_TOOL_DEFINITIONS = _build_tool_definitions()


def get_tool_definitions() -> list[dict[str, Any]]:
    """Return a deep copy of the MCP tool descriptor list."""
    return copy.deepcopy(_TOOL_DEFINITIONS)


def normalize_allowed_roots(allow_roots: Sequence[str | Path] | None = None) -> tuple[Path, ...]:
    """Canonicalize and deduplicate allowed filesystem root directories."""
    if not allow_roots:
        return (Path.cwd().resolve(),)

    normalized: list[Path] = []
    seen: set[Path] = set()
    for raw in allow_roots:
        text = str(raw)
        if not text.strip() or "\x00" in text:
            raise _MCPToolError("bad_root", "Allowed root directory path is empty or malformed.")
        resolved = Path(text).expanduser().resolve(strict=False)
        if resolved.exists() and not resolved.is_dir():
            raise _MCPToolError("bad_root", f"Allowed root is not a directory: {raw}")
        if resolved not in seen:
            seen.add(resolved)
            normalized.append(resolved)
    return tuple(normalized)


def resolve_allowed_path(
    raw_path: Any,
    allowed_roots: Sequence[Path],
    *,
    field_name: str,
    require_file: bool = False,
    require_dir: bool = False,
) -> Path:
    """Resolve ``raw_path`` and verify it remains within ``allowed_roots``."""
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise _MCPToolError("bad_argument", f"'{field_name}' takes a non-empty path string.")
    if "\x00" in raw_path:
        raise _MCPToolError("bad_argument", f"'{field_name}' contains a NUL byte.")

    try:
        resolved = Path(raw_path).expanduser().resolve(strict=False)
    except (OSError, RuntimeError, ValueError) as exc:
        raise _MCPToolError("bad_path", f"Unable to resolve '{field_name}': {exc}") from None

    if not any(resolved.is_relative_to(root) for root in allowed_roots):
        raise _MCPToolError(
            "path_denied",
            f"Access denied for '{field_name}': path resolves outside allowed root directories.",
        )

    if require_file:
        if not resolved.exists():
            raise _MCPToolError("file_absent", f"File for '{field_name}' was not located: {raw_path}")
        if not resolved.is_file():
            raise _MCPToolError("not_a_file", f"Path for '{field_name}' is not a file: {raw_path}")

    if require_dir:
        if not resolved.exists():
            raise _MCPToolError("dir_absent", f"Directory for '{field_name}' was not located: {raw_path}")
        if not resolved.is_dir():
            raise _MCPToolError("not_a_dir", f"Path for '{field_name}' is not a directory: {raw_path}")

    return resolved


def _reject_unknown_keys(args: Mapping[str, Any], allowed: set[str], tool_name: str) -> None:
    unknown = sorted(set(args) - allowed)
    if unknown:
        raise _MCPToolError(
            "bad_argument",
            f"Unknown argument(s) for '{tool_name}': {', '.join(unknown)}.",
        )


def _expect_bool(args: Mapping[str, Any], key: str, default: bool) -> bool:
    if key not in args or args[key] is None:
        return default
    value = args[key]
    if not isinstance(value, bool):
        raise _MCPToolError("bad_argument", f"'{key}' takes a JSON boolean.")
    return value


def _expect_int(
    args: Mapping[str, Any],
    key: str,
    default: int,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    if key not in args or args[key] is None:
        return default
    value = args[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise _MCPToolError("bad_argument", f"'{key}' takes an integer.")
    if minimum is not None and value < minimum:
        raise _MCPToolError("bad_argument", f"'{key}' is below minimum {minimum}.")
    if maximum is not None and value > maximum:
        raise _MCPToolError("bad_argument", f"'{key}' exceeds maximum {maximum}.")
    return value


def _expect_optional_int(
    args: Mapping[str, Any],
    key: str,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int | None:
    if key not in args or args[key] is None:
        return None
    return _expect_int(args, key, 0, minimum=minimum, maximum=maximum)


def _expect_float(
    args: Mapping[str, Any],
    key: str,
    default: float,
    *,
    minimum: float | None = None,
) -> float:
    if key not in args or args[key] is None:
        return default
    value = args[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _MCPToolError("bad_argument", f"'{key}' takes a finite number.")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise _MCPToolError("bad_argument", f"'{key}' takes a finite number.")
    if minimum is not None and numeric < minimum:
        raise _MCPToolError("bad_argument", f"'{key}' is below minimum {minimum}.")
    return numeric


def _expect_str(args: Mapping[str, Any], key: str, default: str = "") -> str:
    if key not in args or args[key] is None:
        return default
    value = args[key]
    if not isinstance(value, str):
        raise _MCPToolError("bad_argument", f"'{key}' takes a string.")
    return value


def _expect_optional_str(args: Mapping[str, Any], key: str) -> str | None:
    if key not in args or args[key] is None:
        return None
    value = args[key]
    if not isinstance(value, str):
        raise _MCPToolError("bad_argument", f"'{key}' takes a string.")
    return value


def _expect_optional_str_list(args: Mapping[str, Any], key: str) -> list[str] | None:
    if key not in args or args[key] is None:
        return None
    value = args[key]
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise _MCPToolError("bad_argument", f"'{key}' takes a list of strings.")
    return list(value)


def _expect_optional_int_list(args: Mapping[str, Any], key: str) -> list[int] | None:
    if key not in args or args[key] is None:
        return None
    value = args[key]
    if not isinstance(value, list) or not all(
        isinstance(item, int) and not isinstance(item, bool) for item in value
    ):
        raise _MCPToolError("bad_argument", f"'{key}' takes a list of integers.")
    return list(value)


def _forbid_live_inference(_model_path: Path, _backend: str) -> Any:
    raise _MCPToolError(
        "read_only_violation",
        "Validation scorecard queries are read-only and never run live inference.",
    )


def _read_exact_bytes(stream: BinaryIO, count: int) -> bytes:
    chunks: list[bytes] = []
    remaining = count
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            raise _JSONRPCError(JSONRPC_PARSE_ERROR, "Unexpected EOF while reading framed body.")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _parse_json_bytes(raw: bytes) -> Any:
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise _JSONRPCError(JSONRPC_PARSE_ERROR, f"UTF-8 decode error: {exc}") from None
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise _JSONRPCError(
            JSONRPC_PARSE_ERROR,
            f"JSON syntax error at line {exc.lineno}, column {exc.colno}: {exc.msg}",
        ) from None


def read_jsonrpc_message(stream: BinaryIO) -> tuple[Any, str] | None:
    """Read one JSON-RPC 2.0 message from ``stream``.

    Supports both newline-delimited JSON (MCP stdio default) and LSP-style
    ``Content-Length`` headers. Returns ``(payload, framing)`` where ``framing``
    is ``"jsonl"`` or ``"lsp"``, or ``None`` on clean EOF.
    """
    while True:
        first_line = stream.readline()
        if first_line == b"":
            return None
        stripped = first_line.strip()
        if not stripped:
            continue

        # Strip optional UTF-8 BOM when inspecting message prefix.
        inspect = stripped[3:] if stripped.startswith(b"\xef\xbb\xbf") else stripped
        if not _HEADER_LINE_RE.match(inspect):
            return _parse_json_bytes(stripped), "jsonl"

        headers: dict[str, str] = {}
        line = first_line
        while True:
            if line in (b"\r\n", b"\n"):
                break
            if line == b"":
                raise _JSONRPCError(
                    JSONRPC_PARSE_ERROR,
                    "Unexpected EOF while reading message headers.",
                )
            if b":" not in line:
                raise _JSONRPCError(
                    JSONRPC_PARSE_ERROR,
                    "Malformed header line in framed JSON-RPC message.",
                )
            key_raw, val_raw = line.split(b":", 1)
            try:
                key = key_raw.decode("ascii").strip().lower()
                val = val_raw.decode("ascii").strip()
            except UnicodeDecodeError:
                raise _JSONRPCError(
                    JSONRPC_PARSE_ERROR,
                    "Non-ASCII bytes encountered in message header.",
                ) from None
            headers[key] = val
            line = stream.readline()

        raw_length = headers.get("content-length")
        if raw_length is None:
            raise _JSONRPCError(
                JSONRPC_PARSE_ERROR,
                "Framed message header omitted Content-Length.",
            )
        try:
            length = int(raw_length)
        except ValueError:
            raise _JSONRPCError(
                JSONRPC_PARSE_ERROR,
                f"Content-Length header is not an integer: {raw_length!r}",
            ) from None
        if length < 0 or length > _MAX_FRAME_BYTES:
            raise _JSONRPCError(
                JSONRPC_PARSE_ERROR,
                f"Content-Length out of range (0..{_MAX_FRAME_BYTES}): {length}",
            )

        body = _read_exact_bytes(stream, length)
        return _parse_json_bytes(body), "lsp"


def write_jsonrpc_message(
    stream: BinaryIO,
    payload: Any,
    *,
    framing: str = "jsonl",
) -> None:
    """Serialize and write one JSON-RPC 2.0 payload to ``stream``."""
    sanitized = _sanitize_json_value(payload)
    body = json.dumps(
        sanitized,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    if framing == "lsp":
        header = f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
        stream.write(header)
        stream.write(body)
    else:
        stream.write(body)
        stream.write(b"\n")
    stream.flush()


def _jsonrpc_result(req_id: Any, result: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": _sanitize_json_value(result)}


def _jsonrpc_error(
    req_id: Any,
    code: int,
    message: str,
    *,
    data: Any = None,
) -> dict[str, Any]:
    err: dict[str, Any] = {"code": int(code), "message": str(message)}
    if data is not None:
        err["data"] = _sanitize_json_value(data)
    return {"jsonrpc": "2.0", "id": req_id, "error": err}


def _tool_success_result(payload: Any) -> dict[str, Any]:
    sanitized = _sanitize_json_value(payload)
    rendered = json.dumps(
        sanitized,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )
    result: dict[str, Any] = {
        "content": [{"type": "text", "text": rendered}],
        "isError": False,
    }
    if isinstance(sanitized, dict):
        result["structuredContent"] = sanitized
    return result


def _tool_error_result(code: str, message: str) -> dict[str, Any]:
    payload = {"error": str(message), "code": str(code)}
    rendered = json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )
    return {
        "content": [{"type": "text", "text": rendered}],
        "structuredContent": payload,
        "isError": True,
    }


def _is_valid_jsonrpc_id(value: Any) -> bool:
    return value is None or isinstance(value, str) or (isinstance(value, int) and not isinstance(value, bool))


class MCPServer:
    """Headless, strictly read-only NepTrainKit MCP JSON-RPC 2.0 server."""

    def __init__(self, allow_roots: Sequence[str | Path] | None = None) -> None:
        self.allowed_roots: tuple[Path, ...] = normalize_allowed_roots(allow_roots)
        self.initialized: bool = False
        self.protocol_version: str = DEFAULT_PROTOCOL_VERSION

    def server_info(self) -> dict[str, str]:
        return {"name": SERVER_NAME, "version": _server_version()}

    def list_tools(self) -> list[dict[str, Any]]:
        return get_tool_definitions()

    def describe_tools_cli_payload(self) -> dict[str, Any]:
        """Return the machine-readable payload printed by ``nepkit mcp --list-tools``."""
        return {
            "protocolVersion": DEFAULT_PROTOCOL_VERSION,
            "serverInfo": self.server_info(),
            "tools": self.list_tools(),
        }

    # -- MCP protocol dispatch ------------------------------------------------

    def handle_message(self, message: Any) -> dict[str, Any] | list[dict[str, Any]] | None:
        """Process one decoded JSON-RPC message (or batch) and return the reply."""
        if isinstance(message, list):
            if not message:
                return _jsonrpc_error(None, JSONRPC_INVALID_REQUEST, "Empty JSON-RPC batch.")
            responses = [
                resp
                for item in message
                if (resp := self._handle_single(item)) is not None
            ]
            return responses if responses else None
        return self._handle_single(message)

    def _handle_single(self, message: Any) -> dict[str, Any] | None:
        if not isinstance(message, Mapping):
            return _jsonrpc_error(None, JSONRPC_INVALID_REQUEST, "JSON-RPC payload is not an object.")

        has_id = "id" in message
        raw_id = message.get("id")
        req_id = raw_id if _is_valid_jsonrpc_id(raw_id) else None

        if message.get("jsonrpc") != "2.0":
            return _jsonrpc_error(req_id, JSONRPC_INVALID_REQUEST, "JSON-RPC version field is not '2.0'.")

        method = message.get("method")
        if not isinstance(method, str) or not method:
            return _jsonrpc_error(req_id, JSONRPC_INVALID_REQUEST, "JSON-RPC method is not a non-empty string.")

        if has_id and not _is_valid_jsonrpc_id(raw_id):
            return _jsonrpc_error(None, JSONRPC_INVALID_REQUEST, "JSON-RPC id has an unaccepted type.")

        params = message.get("params")
        if params is not None and not isinstance(params, Mapping):
            if not has_id:
                return None
            return _jsonrpc_error(req_id, JSONRPC_INVALID_PARAMS, "JSON-RPC params object expected.")
        params_map: Mapping[str, Any] = params if isinstance(params, Mapping) else {}

        try:
            if method == "initialize":
                result = self._handle_initialize(params_map)
                return _jsonrpc_result(req_id, result) if has_id else None

            if method == "notifications/initialized":
                self.initialized = True
                return _jsonrpc_result(req_id, {}) if has_id else None

            if method.startswith("notifications/"):
                return None

            if method == "ping":
                return _jsonrpc_result(req_id, {}) if has_id else None

            if method == "tools/list":
                result = {"tools": self.list_tools()}
                return _jsonrpc_result(req_id, result) if has_id else None

            if method == "tools/call":
                result = self._handle_tools_call(params_map)
                return _jsonrpc_result(req_id, result) if has_id else None

            if not has_id:
                return None
            raise _JSONRPCError(JSONRPC_METHOD_NOT_FOUND, f"Method unknown: {method}")
        except _JSONRPCError as exc:
            if not has_id:
                return None
            return _jsonrpc_error(req_id, exc.code, exc.message, data=exc.data)
        except Exception as exc:  # noqa: BLE001
            if not has_id:
                return None
            return _jsonrpc_error(req_id, JSONRPC_INTERNAL_ERROR, f"Internal error: {exc}")

    def _handle_initialize(self, params: Mapping[str, Any]) -> dict[str, Any]:
        requested = params.get("protocolVersion")
        if isinstance(requested, str) and requested in SUPPORTED_PROTOCOL_VERSIONS:
            negotiated = requested
        else:
            negotiated = DEFAULT_PROTOCOL_VERSION
        self.protocol_version = negotiated
        return {
            "protocolVersion": negotiated,
            "capabilities": {
                "tools": {"listChanged": False},
            },
            "serverInfo": self.server_info(),
            "instructions": _SERVER_INSTRUCTIONS,
        }

    def _handle_tools_call(self, params: Mapping[str, Any]) -> dict[str, Any]:
        name = params.get("name")
        if not isinstance(name, str) or not name.strip():
            raise _JSONRPCError(JSONRPC_INVALID_PARAMS, "tools/call parameter 'name' takes a non-empty string.")
        raw_arguments = params.get("arguments")
        if raw_arguments is None:
            arguments: Mapping[str, Any] = {}
        elif isinstance(raw_arguments, Mapping):
            arguments = raw_arguments
        else:
            raise _JSONRPCError(JSONRPC_INVALID_PARAMS, "tools/call parameter 'arguments' takes a JSON object.")
        return self.call_tool(name, arguments)

    # -- Tool dispatch --------------------------------------------------------

    def call_tool(
        self,
        name: str,
        arguments: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Execute one read-only tool by name and return an MCP ``CallToolResult``."""
        handlers = {
            "audit_dataset": self._tool_audit_dataset,
            "list_cards": self._tool_list_cards,
            "validate_workflow": self._tool_validate_workflow,
            "build_workflow_prompt_pack": self._tool_build_workflow_prompt_pack,
            "validation_scorecard": self._tool_validation_scorecard,
            "inspect_seed_structures": self._tool_inspect_seed_structures,
            "dry_run_workflow": self._tool_dry_run_workflow,
        }
        handler = handlers.get(name)
        if handler is None:
            raise _JSONRPCError(JSONRPC_INVALID_PARAMS, f"Unknown tool: {name}")

        args = arguments if arguments is not None else {}
        if not isinstance(args, Mapping):
            raise _JSONRPCError(JSONRPC_INVALID_PARAMS, "Tool arguments object expected.")

        try:
            payload = handler(args)
        except _MCPToolError as exc:
            return _tool_error_result(exc.code, exc.message)
        except FileNotFoundError as exc:
            return _tool_error_result("file_absent", str(exc))
        except ValueError as exc:
            return _tool_error_result("value_error", str(exc))
        except OSError as exc:
            return _tool_error_result("io_error", exc.strerror or str(exc))
        return _tool_success_result(payload)

    # -- 1. audit_dataset -----------------------------------------------------

    def _tool_audit_dataset(self, args: Mapping[str, Any]) -> dict[str, Any]:
        _reject_unknown_keys(
            args,
            {
                "dataset_path",
                "model_path",
                "scope",
                "include_phase",
                "include_magnetism",
                "include_paths",
                "include_structure_indices",
                "max_index_samples",
            },
            "audit_dataset",
        )
        if "dataset_path" not in args:
            raise _MCPToolError("bad_argument", "Provide 'dataset_path' for audit_dataset.")

        dataset_path = resolve_allowed_path(
            args["dataset_path"],
            self.allowed_roots,
            field_name="dataset_path",
            require_file=True,
        )
        raw_model = _expect_optional_str(args, "model_path")
        model_path: Path | None = None
        if raw_model is not None and raw_model.strip() != "":
            model_path = resolve_allowed_path(
                raw_model,
                self.allowed_roots,
                field_name="model_path",
                require_file=True,
            )

        scope = _expect_str(args, "scope", "active")
        if scope not in {"active", "all"}:
            raise _MCPToolError("bad_argument", f"scope takes 'active' or 'all', got {scope!r}.")
        include_phase = _expect_bool(args, "include_phase", True)
        include_magnetism = _expect_bool(args, "include_magnetism", True)
        include_paths = _expect_bool(args, "include_paths", False)
        include_structure_indices = _expect_bool(args, "include_structure_indices", True)
        max_index_samples = _expect_int(args, "max_index_samples", 20, minimum=0)

        from NepTrainKit.core.audit.summary_json import (
            build_audit_summary_payload,
            run_headless_audit,
        )

        audit_run = run_headless_audit(
            dataset_path,
            model_path=model_path,
            scope=scope,
            include_phase=include_phase,
            include_magnetism=include_magnetism,
        )
        return build_audit_summary_payload(
            audit_run,
            include_paths=include_paths,
            include_structure_indices=include_structure_indices,
            max_index_samples=max_index_samples,
            model_path=model_path,
        )

    # -- 2. list_cards --------------------------------------------------------

    def _tool_list_cards(self, args: Mapping[str, Any]) -> dict[str, Any]:
        _reject_unknown_keys(args, {"cards", "kinds", "detail"}, "list_cards")
        cards = _expect_optional_str_list(args, "cards")
        kinds = _expect_optional_str_list(args, "kinds")
        raw_detail = _expect_optional_str(args, "detail")
        if raw_detail is None:
            has_card_filter = bool(cards and any(str(name).strip() for name in cards))
            detail = "full" if has_card_filter else "summary"
        elif raw_detail in {"summary", "full"}:
            detail = raw_detail
        else:
            raise _MCPToolError(
                "bad_argument",
                f"detail takes 'summary' or 'full', got {raw_detail!r}.",
            )

        from NepTrainKit.core.cards.catalog import build_card_catalog

        catalog = build_card_catalog(cards=cards, kinds=kinds)
        if detail == "full":
            return {**catalog, "detail": "full"}

        from NepTrainKit.core.ai_prompt_pack import CARD_FOCUS_GROUPS

        card_to_group: dict[str, str] = {}
        for group_name, members in CARD_FOCUS_GROUPS.items():
            for member in members:
                card_to_group.setdefault(member, group_name)

        summary_cards: list[dict[str, Any]] = []
        for entry in catalog.get("cards", ()):
            card_class = str(entry["card_class"])
            params_class = entry.get("params_class")
            raw_desc = str(entry.get("description") or "").strip()
            if params_class and raw_desc.startswith(f"{params_class}("):
                raw_desc = ""
            group = card_to_group.get(card_class)
            if group is None:
                group = "container" if entry.get("is_container") else str(entry.get("kind", ""))
            summary_cards.append(
                {
                    "card_class": card_class,
                    "kind": entry["kind"],
                    "group": group,
                    "requires_input": entry["requires_input"],
                    "parameter_names": [f["name"] for f in entry.get("fields", ())],
                    "description": raw_desc,
                }
            )

        return {
            "schema_version": catalog["schema_version"],
            "workflow_schema": catalog["workflow_schema"],
            "detail": "summary",
            "card_count": catalog["card_count"],
            "total_registered_cards": catalog["total_registered_cards"],
            "filters": catalog["filters"],
            "cards": summary_cards,
        }

    # -- 3. validate_workflow -------------------------------------------------

    def _load_workflow_text_from_args(self, args: Mapping[str, Any]) -> str:
        has_obj = args.get("workflow") is not None
        has_text = args.get("workflow_text") is not None
        has_path = args.get("workflow_path") is not None
        provided_count = int(has_obj) + int(has_text) + int(has_path)
        if provided_count == 0:
            raise _MCPToolError(
                "bad_argument",
                "Provide exactly one of 'workflow', 'workflow_text', or 'workflow_path'.",
            )
        if provided_count > 1:
            raise _MCPToolError(
                "bad_argument",
                "Provide only one of 'workflow', 'workflow_text', or 'workflow_path'.",
            )

        if has_obj:
            workflow_obj = args["workflow"]
            if not isinstance(workflow_obj, Mapping):
                raise _MCPToolError("bad_argument", "'workflow' takes a JSON object.")
            return json.dumps(workflow_obj, ensure_ascii=False)
        if has_text:
            return _expect_str(args, "workflow_text")

        resolved_workflow = resolve_allowed_path(
            args["workflow_path"],
            self.allowed_roots,
            field_name="workflow_path",
            require_file=True,
        )
        size = resolved_workflow.stat().st_size
        if size > _MAX_WORKFLOW_FILE_BYTES:
            raise _MCPToolError(
                "file_too_large",
                f"Workflow file size ({size} bytes) exceeds limit ({_MAX_WORKFLOW_FILE_BYTES} bytes).",
            )
        return resolved_workflow.read_text(encoding="utf-8-sig")

    def _tool_validate_workflow(self, args: Mapping[str, Any]) -> dict[str, Any]:
        _reject_unknown_keys(
            args,
            {
                "workflow",
                "workflow_text",
                "workflow_path",
                "input_count",
                "max_recommended_outputs",
                "hard_limit_outputs",
            },
            "validate_workflow",
        )

        raw_text = self._load_workflow_text_from_args(args)
        input_count = _expect_int(args, "input_count", 1, minimum=0)
        max_recommended = _expect_int(args, "max_recommended_outputs", 5_000, minimum=1)
        hard_limit = _expect_int(args, "hard_limit_outputs", 50_000, minimum=1)

        from NepTrainKit.core.ai_prompt_pack import preview_ai_workflow_proposal

        preview = preview_ai_workflow_proposal(
            raw_text,
            input_count=input_count,
            max_recommended_outputs=max_recommended,
            hard_limit_outputs=hard_limit,
        )
        payload = preview.to_dict()
        validation = preview.validation
        payload["schema"] = validation.schema if validation is not None else None
        payload["software_version"] = (
            validation.software_version if validation is not None else ""
        )
        payload["validation_issues"] = (
            {
                "errors": [issue.to_dict() for issue in validation.errors],
                "warnings": [issue.to_dict() for issue in validation.warnings],
            }
            if validation is not None
            else {"errors": [], "warnings": []}
        )
        payload["risk_level"] = (
            preview.scale_estimate.risk_level if preview.scale_estimate is not None else None
        )
        return payload

    # -- 4. build_workflow_prompt_pack ----------------------------------------

    def _tool_build_workflow_prompt_pack(self, args: Mapping[str, Any]) -> dict[str, Any]:
        _reject_unknown_keys(
            args,
            {
                "goal",
                "audit_summary",
                "dataset_path",
                "model_path",
                "include_phase",
                "include_magnetism",
                "focus_groups",
                "seed_hint",
                "budget",
                "language",
                "max_cards",
            },
            "build_workflow_prompt_pack",
        )
        goal = _expect_str(args, "goal", "")
        seed_hint = _expect_str(args, "seed_hint", "")
        focus_groups = _expect_optional_str_list(args, "focus_groups")
        budget = _expect_optional_int(args, "budget", minimum=1)
        language = _expect_str(args, "language", "zh")
        if language not in {"zh", "en"}:
            raise _MCPToolError("bad_argument", f"language takes 'zh' or 'en', got {language!r}.")
        max_cards = _expect_int(args, "max_cards", 18, minimum=1, maximum=44)
        include_phase = _expect_bool(args, "include_phase", True)
        include_magnetism = _expect_bool(args, "include_magnetism", True)

        raw_summary = args.get("audit_summary")
        if raw_summary is not None and not isinstance(raw_summary, Mapping):
            raise _MCPToolError("bad_argument", "'audit_summary' takes a JSON object.")

        raw_dataset = _expect_optional_str(args, "dataset_path")
        raw_model = _expect_optional_str(args, "model_path")
        has_dataset = raw_dataset is not None and raw_dataset.strip() != ""
        has_model = raw_model is not None and raw_model.strip() != ""

        if raw_summary is not None and has_dataset:
            raise _MCPToolError(
                "bad_argument",
                "Provide either 'audit_summary' or 'dataset_path', not both.",
            )
        if has_model and not has_dataset:
            raise _MCPToolError(
                "bad_argument",
                "'model_path' is only applicable when 'dataset_path' is provided.",
            )

        audit_run = None
        if has_dataset:
            dataset_path = resolve_allowed_path(
                raw_dataset,
                self.allowed_roots,
                field_name="dataset_path",
                require_file=True,
            )
            model_path = (
                resolve_allowed_path(
                    raw_model,
                    self.allowed_roots,
                    field_name="model_path",
                    require_file=True,
                )
                if has_model
                else None
            )
            from NepTrainKit.core.audit.summary_json import run_headless_audit

            audit_run = run_headless_audit(
                dataset_path,
                model_path=model_path,
                include_phase=include_phase,
                include_magnetism=include_magnetism,
            )

        from NepTrainKit.core.ai_prompt_pack import build_workflow_prompt_pack

        pack = build_workflow_prompt_pack(
            goal=goal,
            audit_run=audit_run,
            audit_summary=raw_summary,
            focus_groups=focus_groups,
            seed_hint=seed_hint,
            budget=budget,
            language=language,
            max_cards=max_cards,
        )
        return pack.to_dict()

    # -- 5. validation_scorecard ----------------------------------------------

    def _tool_validation_scorecard(self, args: Mapping[str, Any]) -> dict[str, Any]:
        _reject_unknown_keys(
            args,
            {
                "action",
                "library_path",
                "suite",
                "model_ids",
                "starred_only",
                "tolerance",
                "include_paths",
            },
            "validation_scorecard",
        )
        raw_action = _expect_optional_str(args, "action")
        suite_ref = args.get("suite")
        if suite_ref is not None and (
            isinstance(suite_ref, bool) or not isinstance(suite_ref, (str, int))
        ):
            raise _MCPToolError("bad_argument", "'suite' takes a suite name string or integer ID.")

        if raw_action is None:
            action = "scorecard" if suite_ref is not None else "list"
        elif raw_action in {"list", "scorecard"}:
            action = raw_action
        else:
            raise _MCPToolError("bad_argument", f"action takes 'list' or 'scorecard', got {raw_action!r}.")

        if action == "scorecard" and (
            suite_ref is None or (isinstance(suite_ref, str) and not suite_ref.strip())
        ):
            raise _MCPToolError("bad_argument", "Provide 'suite' when action='scorecard'.")

        model_ids = _expect_optional_int_list(args, "model_ids")
        starred_only = _expect_bool(args, "starred_only", False)
        tolerance = _expect_float(args, "tolerance", 0.05, minimum=0.0)
        include_paths = _expect_bool(args, "include_paths", False)

        raw_library = _expect_optional_str(args, "library_path")
        from NepTrainKit.core.validation.library import Library, resolve_library_root

        if raw_library is not None and raw_library.strip() != "":
            library_root = resolve_allowed_path(
                raw_library,
                self.allowed_roots,
                field_name="library_path",
                require_dir=True,
            )
        else:
            resolved_default = resolve_library_root(None)
            try:
                library_root = resolve_allowed_path(
                    str(resolved_default),
                    self.allowed_roots,
                    field_name="library_path",
                    require_dir=False,
                )
            except _MCPToolError as exc:
                if exc.code == "path_denied":
                    raise _MCPToolError(
                        "path_denied",
                        "Default validation library resolves outside allowed root directories. "
                        "Pass an explicit 'library_path' within --allow-root or add the "
                        "validation library directory via --allow-root.",
                    ) from None
                raise

        try:
            library = Library(library_root, create=False)
        except FileNotFoundError:
            raise _MCPToolError(
                "library_absent",
                "Validation library marker (library.json) was not located at the target directory.",
            ) from None

        # Never create or migrate SQLite files from this strictly read-only tool.
        if not library.db_path.is_file():
            if action == "list":
                empty_payload: dict[str, Any] = {
                    "action": "list",
                    "read_only": True,
                    "suite_count": 0,
                    "model_count": 0,
                    "suites": [],
                    "models": [],
                }
                if include_paths:
                    empty_payload["library_root"] = str(library.root)
                return empty_payload
            raise _MCPToolError("suite_absent", f"Unknown benchmark suite: {suite_ref}")

        from NepTrainKit.core.dataset.database import SCHEMA_VERSION

        conn = sqlite3.connect(library.db_path.as_uri() + "?mode=ro", uri=True)
        try:
            user_version = int(conn.execute("PRAGMA user_version").fetchone()[0])
        finally:
            conn.close()
        if user_version != SCHEMA_VERSION:
            raise _MCPToolError(
                "db_schema_mismatch",
                f"Read-only scorecard inspection expects schema version {SCHEMA_VERSION}, found {user_version}.",
            )

        from NepTrainKit.core.validation.service import ValidationService

        service = ValidationService(library, predictor_factory=_forbid_live_inference)
        try:
            if action == "list":
                suites = service.suites()
                models = service.models(starred_only=starred_only)
                if not include_paths:
                    models = [
                        {k: v for k, v in item.items() if k not in _MODEL_PATH_FIELDS}
                        for item in models
                    ]
                payload: dict[str, Any] = {
                    "action": "list",
                    "read_only": True,
                    "suite_count": len(suites),
                    "model_count": len(models),
                    "suites": suites,
                    "models": models,
                }
                if include_paths:
                    payload["library_root"] = str(library.root)
                return payload

            suite_id = _resolve_suite_id(service.suites(), suite_ref)
            card = service.scorecard(suite_id, model_ids=model_ids, tolerance=tolerance)
            payload = {
                "action": "scorecard",
                "read_only": True,
                **card,
            }
            if include_paths:
                payload["library_root"] = str(library.root)
            return payload
        finally:
            db = getattr(library, "_database", None)
            if db is not None and getattr(db, "engine", None) is not None:
                db.engine.dispose()

    # -- 6. inspect_seed_structures -------------------------------------------

    def _tool_inspect_seed_structures(self, args: Mapping[str, Any]) -> dict[str, Any]:
        _reject_unknown_keys(args, {"path", "max_frames"}, "inspect_seed_structures")
        if "path" not in args:
            raise _MCPToolError("bad_argument", "Provide 'path' for inspect_seed_structures.")

        resolved_path = resolve_allowed_path(
            args["path"],
            self.allowed_roots,
            field_name="path",
            require_file=True,
        )
        max_frames = _expect_int(args, "max_frames", 10, minimum=1, maximum=100)

        from NepTrainKit.core.validation.protocols.diagnostic import read_seed_structures

        try:
            frames = list(read_seed_structures(str(resolved_path)))
        except Exception as exc:  # noqa: BLE001
            raise _MCPToolError(
                "read_failed",
                f"Failed to read structures from file: {exc}",
            ) from None

        all_elements: set[str] = set()
        formula_counts: Counter[str] = Counter()
        atom_counts: list[int] = []
        config_types: set[str] = set()
        any_mag = False
        any_group = False

        for atoms in frames:
            symbols = list(atoms.get_chemical_symbols())
            all_elements.update(symbols)
            formula_counts[str(atoms.get_chemical_formula())] += 1
            atom_counts.append(len(atoms))
            cfg_type = _extract_config_type(atoms)
            if cfg_type:
                config_types.add(cfg_type)
            if any(k in atoms.arrays for k in ("initial_magmoms", "moments", "spin")):
                any_mag = True
            if "group" in atoms.arrays:
                any_group = True

        frame_summaries = [
            _summarize_seed_frame(idx, atoms)
            for idx, atoms in enumerate(frames[:max_frames])
        ]

        return {
            "read_only": True,
            "privacy": {
                "path_omitted": True,
                "raw_coordinates_omitted": True,
            },
            "frame_count": len(frames),
            "inspected_frame_count": len(frame_summaries),
            "truncated": len(frames) > max_frames,
            "elements": sorted(all_elements),
            "chemical_formulas": sorted(formula_counts),
            "formula_counts": dict(sorted(formula_counts.items())),
            "atom_count_range": (
                {"min": min(atom_counts), "max": max(atom_counts)}
                if atom_counts
                else None
            ),
            "config_types": sorted(config_types),
            "has_magnetic_moments": any_mag,
            "has_group_array": any_group,
            "frames": frame_summaries,
        }

    # -- 7. dry_run_workflow --------------------------------------------------

    def _tool_dry_run_workflow(self, args: Mapping[str, Any]) -> dict[str, Any]:
        _reject_unknown_keys(
            args,
            {"workflow", "workflow_text", "workflow_path", "seed_path", "max_outputs"},
            "dry_run_workflow",
        )
        raw_text = self._load_workflow_text_from_args(args)
        max_outputs = _expect_int(args, "max_outputs", 20, minimum=1, maximum=100)

        raw_seed = _expect_optional_str(args, "seed_path")
        resolved_seed: Path | None = None
        if raw_seed is not None and raw_seed.strip() != "":
            resolved_seed = resolve_allowed_path(
                raw_seed,
                self.allowed_roots,
                field_name="seed_path",
                require_file=True,
            )

        from NepTrainKit.core.ai_prompt_pack import (
            estimate_workflow_output_scale,
            preview_ai_workflow_proposal,
        )
        from NepTrainKit.core.cards.errors import CardOperationError
        from NepTrainKit.core.workflow import WorkflowError, WorkflowRun

        preview = preview_ai_workflow_proposal(raw_text, input_count=1)
        validation = preview.validation
        validation_issues = (
            {
                "errors": [issue.to_dict() for issue in validation.errors],
                "warnings": [issue.to_dict() for issue in validation.warnings],
            }
            if validation is not None
            else {"errors": [], "warnings": []}
        )

        if not preview.valid or validation is None or validation.plan is None:
            return {
                "ok": False,
                "status": "validation_failed",
                "read_only": True,
                "requires_input": preview.requires_input,
                "validation_issues": validation_issues,
                "errors": list(preview.errors),
                "warnings": list(preview.warnings),
                "scale_estimate": (
                    preview.scale_estimate.to_dict()
                    if preview.scale_estimate is not None
                    else None
                ),
                "stages": [],
            }

        plan = validation.plan
        workflow_run = WorkflowRun(plan)
        requires_input = workflow_run.requires_input()

        # Verify any external file paths referenced inside card parameters stay inside --allow-root.
        _validate_workflow_card_paths(plan.cards, self.allowed_roots)

        seed_frames: list[Any] = []
        seed_total_frames = 0
        if resolved_seed is not None:
            from NepTrainKit.core.validation.protocols.diagnostic import read_seed_structures

            try:
                loaded = list(read_seed_structures(str(resolved_seed)))
            except Exception as exc:  # noqa: BLE001
                raise _MCPToolError(
                    "read_failed",
                    f"Failed to read seed structures from file: {exc}",
                ) from None
            if not loaded:
                raise _MCPToolError("empty_seed", "Seed structure file contains no structures.")
            seed_total_frames = len(loaded)
            seed_frames = [loaded[0]]
        elif requires_input:
            raise _MCPToolError(
                "seed_required",
                "This workflow requires input structures; provide 'seed_path' within --allow-root.",
            )

        scale_estimate = estimate_workflow_output_scale(
            plan,
            input_count=len(seed_frames),
        )
        if (
            scale_estimate.risk_level in {"high", "blocked"}
            or scale_estimate.peak_max > _DRY_RUN_MAX_ESTIMATED_PEAK
        ):
            return {
                "ok": False,
                "status": "scale_blocked",
                "read_only": True,
                "requires_input": requires_input,
                "seed_total_frames": seed_total_frames,
                "seed_frames_used": len(seed_frames),
                "max_outputs": max_outputs,
                "scale_estimate": scale_estimate.to_dict(),
                "error": {
                    "code": "scale_blocked",
                    "message": (
                        f"Dry run refused before execution: estimated peak output "
                        f"({scale_estimate.peak_max} structures, risk_level={scale_estimate.risk_level!r}) "
                        f"exceeds dry-run safety limit ({_DRY_RUN_MAX_ESTIMATED_PEAK}). "
                        "Reduce scan grids, bound output counts, or group independent cards with CardGroup."
                    ),
                },
                "warnings": list(preview.warnings),
                "stages": [],
            }

        try:
            result = workflow_run.run(seed_frames)
        except (CardOperationError, WorkflowError, ValueError, FileNotFoundError) as exc:
            cause = getattr(exc, "__cause__", None)
            error_code = getattr(exc, "code", None) or getattr(cause, "code", None)
            return {
                "ok": False,
                "status": "execution_failed",
                "read_only": True,
                "requires_input": requires_input,
                "seed_total_frames": seed_total_frames,
                "seed_frames_used": len(seed_frames),
                "max_outputs": max_outputs,
                "scale_estimate": scale_estimate.to_dict(),
                "error": {
                    "type": type(exc).__name__,
                    "code": error_code,
                    "card": getattr(exc, "card", None),
                    "message": str(exc),
                },
                "warnings": list(preview.warnings),
                "stages": [],
            }

        stages = [
            {
                "index": output.index,
                "card_class": output.card_class,
                "input_count": output.input_count,
                "output_count": len(output.structures),
            }
            for output in result.card_outputs
        ]

        final_structures = result.final()
        formula_counts: Counter[str] = Counter()
        atom_counts: list[int] = []
        elements: set[str] = set()
        for atoms in final_structures:
            formula_counts[str(atoms.get_chemical_formula())] += 1
            atom_counts.append(len(atoms))
            elements.update(atoms.get_chemical_symbols())

        pair_health = _inspect_pair_distance_health(final_structures[:max_outputs], len(final_structures))

        return {
            "ok": True,
            "status": "succeeded",
            "read_only": True,
            "requires_input": requires_input,
            "seed_total_frames": seed_total_frames,
            "seed_frames_used": len(seed_frames),
            "max_outputs": max_outputs,
            "stages": stages,
            "total_output_count": len(final_structures),
            "elements": sorted(elements),
            "output_formulas": sorted(formula_counts),
            "formula_counts": dict(sorted(formula_counts.items())),
            "atom_count_range": (
                {"min": min(atom_counts), "max": max(atom_counts)}
                if atom_counts
                else None
            ),
            "pair_distance_health": pair_health,
            "scale_estimate": scale_estimate.to_dict(),
            "warnings": list(preview.warnings),
        }

    # -- stdio transport loop -------------------------------------------------

    def serve_stdio(
        self,
        in_stream: BinaryIO | None = None,
        out_stream: BinaryIO | None = None,
    ) -> int:
        """Serve MCP JSON-RPC 2.0 requests over stdio until EOF."""
        reader = in_stream if in_stream is not None else sys.stdin.buffer
        writer = out_stream if out_stream is not None else sys.stdout.buffer
        last_framing = "jsonl"

        with contextlib.redirect_stdout(sys.stderr):
            while True:
                try:
                    incoming = read_jsonrpc_message(reader)
                except _JSONRPCError as exc:
                    write_jsonrpc_message(
                        writer,
                        _jsonrpc_error(None, exc.code, exc.message, data=exc.data),
                        framing=last_framing,
                    )
                    continue

                if incoming is None:
                    return 0

                message, framing = incoming
                last_framing = framing
                response = self.handle_message(message)
                if response is not None:
                    write_jsonrpc_message(writer, response, framing=framing)


def _resolve_suite_id(suites: Sequence[Mapping[str, Any]], suite_ref: str | int) -> int:
    if isinstance(suite_ref, int) and not isinstance(suite_ref, bool):
        for item in suites:
            if item.get("id") == suite_ref:
                return int(item["id"])
        raise _MCPToolError("suite_absent", f"Unknown benchmark suite: {suite_ref}")

    text = str(suite_ref).strip()
    for item in suites:
        if item.get("name") == text:
            return int(item["id"])
    for item in suites:
        if str(item.get("id")) == text:
            return int(item["id"])
    raise _MCPToolError("suite_absent", f"Unknown benchmark suite: {suite_ref}")


def _extract_config_type(atoms: Any) -> str | None:
    info = getattr(atoms, "info", {}) or {}
    raw = info.get("Config_type")
    if raw is None:
        raw = info.get("config_type")
    if raw is None:
        return None
    text = str(raw).strip()
    return text or None


def _count_nonzero_entries(arr: Any) -> int:
    raw = arr.tolist() if hasattr(arr, "tolist") else list(arr)
    count = 0
    for item in raw:
        if isinstance(item, (list, tuple)):
            if any(abs(float(x)) > 1e-12 for x in item):
                count += 1
        elif abs(float(item)) > 1e-12:
            count += 1
    return count


def _summarize_seed_frame(index: int, atoms: Any) -> dict[str, Any]:
    symbols = list(atoms.get_chemical_symbols())
    element_counts = dict(sorted(Counter(symbols).items()))
    pbc = [bool(flag) for flag in atoms.pbc]

    lengths = [float(v) for v in atoms.cell.lengths()]
    if all(math.isfinite(v) and v > 1e-12 for v in lengths):
        cellpar = [float(v) for v in atoms.cell.cellpar()]
        lattice: dict[str, float | None] = {
            "a": round(cellpar[0], 6),
            "b": round(cellpar[1], 6),
            "c": round(cellpar[2], 6),
            "alpha": round(cellpar[3], 6),
            "beta": round(cellpar[4], 6),
            "gamma": round(cellpar[5], 6),
        }
    else:
        lattice = {
            "a": round(lengths[0], 6) if math.isfinite(lengths[0]) else None,
            "b": round(lengths[1], 6) if math.isfinite(lengths[1]) else None,
            "c": round(lengths[2], 6) if math.isfinite(lengths[2]) else None,
            "alpha": None,
            "beta": None,
            "gamma": None,
        }

    mag_arrays: dict[str, dict[str, Any]] = {}
    for key in ("initial_magmoms", "moments", "spin"):
        if key in atoms.arrays:
            arr = atoms.arrays[key]
            shape = [int(dim) for dim in getattr(arr, "shape", (len(arr),))]
            dtype = str(getattr(arr, "dtype", type(arr).__name__))
            try:
                non_zero_count = _count_nonzero_entries(arr)
            except Exception:  # noqa: BLE001
                non_zero_count = None
            mag_arrays[key] = {
                "shape": shape,
                "dtype": dtype,
                "non_zero_count": non_zero_count,
            }

    if "group" in atoms.arrays:
        grp = atoms.arrays["group"]
        grp_shape = [int(dim) for dim in getattr(grp, "shape", (len(grp),))]
        grp_dtype = str(getattr(grp, "dtype", type(grp).__name__))
        raw_vals = grp.tolist() if hasattr(grp, "tolist") else list(grp)
        unique_vals: list[Any] = []
        seen_vals: set[str] = set()
        for item in raw_vals:
            token = str(item)
            if token not in seen_vals:
                seen_vals.add(token)
                unique_vals.append(_sanitize_json_value(item))
        group_info: dict[str, Any] = {
            "present": True,
            "shape": grp_shape,
            "dtype": grp_dtype,
            "unique_count": len(unique_vals),
            "unique_values": unique_vals[:20],
        }
    else:
        group_info = {"present": False}

    array_keys = sorted(
        str(k) for k in atoms.arrays if str(k) not in {"positions", "numbers"}
    )
    info_keys = sorted(str(k) for k in (getattr(atoms, "info", {}) or {}))

    return {
        "index": index,
        "formula": str(atoms.get_chemical_formula()),
        "atom_count": len(atoms),
        "elements": sorted(element_counts),
        "element_counts": element_counts,
        "lattice": lattice,
        "pbc": pbc,
        "config_type": _extract_config_type(atoms),
        "magnetic_moments": {
            "present": bool(mag_arrays),
            "arrays": mag_arrays,
        },
        "group": group_info,
        "array_keys": array_keys,
        "info_keys": info_keys,
    }


def _validate_workflow_card_paths(specs: Sequence[Any], allowed_roots: Sequence[Path]) -> None:
    from NepTrainKit.paths import BUNDLED_NEP89_TOKEN

    for spec in specs:
        if not getattr(spec, "enabled", True):
            continue
        if getattr(spec, "is_container", False):
            _validate_workflow_card_paths(getattr(spec, "children", ()), allowed_roots)
            for branch in getattr(spec, "branches", ()):
                _validate_workflow_card_paths(branch, allowed_roots)
            filter_card = getattr(spec, "filter_card", None)
            if filter_card is not None:
                _validate_workflow_card_paths((filter_card,), allowed_roots)
            continue

        if getattr(spec, "card_class", "") == "FPSFilterDataCard":
            params = getattr(spec, "params", {}) or {}
            nep_path = str(params.get("nep_path", "") or "").strip()
            if nep_path and nep_path != BUNDLED_NEP89_TOKEN:
                resolve_allowed_path(
                    nep_path,
                    allowed_roots,
                    field_name="FPSFilterDataCard.params.nep_path",
                    require_file=True,
                )
            existing_path = str(params.get("existing_dataset_path", "") or "").strip()
            if existing_path:
                resolve_allowed_path(
                    existing_path,
                    allowed_roots,
                    field_name="FPSFilterDataCard.params.existing_dataset_path",
                    require_file=True,
                )


def _shortest_pair_distance(atoms: Any) -> float | None:
    n_atoms = len(atoms)
    if n_atoms < 2:
        return None
    try:
        pbc = [bool(flag) for flag in atoms.pbc]
        use_mic = any(pbc) and abs(float(atoms.cell.volume)) > 1e-12
        distances = atoms.get_all_distances(mic=use_mic)
    except Exception:  # noqa: BLE001
        distances = atoms.get_all_distances(mic=False)
    diag_copy = distances.copy()
    for idx in range(n_atoms):
        diag_copy[idx, idx] = math.inf
    return float(diag_copy.min())


def _inspect_pair_distance_health(
    sampled_outputs: Sequence[Any],
    total_output_count: int,
) -> dict[str, Any]:
    shortest_values: list[float] = []
    close_contact_count = 0
    severe_overlap_count = 0
    nonfinite_count = 0

    for atoms in sampled_outputs:
        dist = _shortest_pair_distance(atoms)
        if dist is None:
            continue
        if not math.isfinite(dist):
            nonfinite_count += 1
            severe_overlap_count += 1
            close_contact_count += 1
            continue
        shortest_values.append(dist)
        if dist < _SEVERE_OVERLAP_THRESHOLD_A:
            severe_overlap_count += 1
        if dist < _CLOSE_CONTACT_THRESHOLD_A:
            close_contact_count += 1

    if total_output_count == 0:
        status = "warning"
    elif nonfinite_count > 0 or severe_overlap_count > 0:
        status = "critical"
    elif close_contact_count > 0:
        status = "warning"
    else:
        status = "ok"

    return {
        "status": status,
        "inspected_count": len(sampled_outputs),
        "truncated": total_output_count > len(sampled_outputs),
        "min_pair_distance_angstrom": (
            round(min(shortest_values), 4) if shortest_values else None
        ),
        "max_shortest_pair_distance_angstrom": (
            round(max(shortest_values), 4) if shortest_values else None
        ),
        "close_contact_threshold_angstrom": _CLOSE_CONTACT_THRESHOLD_A,
        "close_contact_count": close_contact_count,
        "severe_overlap_threshold_angstrom": _SEVERE_OVERLAP_THRESHOLD_A,
        "severe_overlap_count": severe_overlap_count,
        "nonfinite_count": nonfinite_count,
    }
