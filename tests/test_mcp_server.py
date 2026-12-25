"""Tests for the zero-dependency, read-only local ``nepkit mcp`` MCP Server."""

from __future__ import annotations

import ast
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write as ase_write

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from NepTrainKit.cli import run_cli
from NepTrainKit.core.validation import Library, ValidationService
from NepTrainKit.mcp_server import (
    DEFAULT_PROTOCOL_VERSION,
    JSONRPC_INVALID_PARAMS,
    JSONRPC_INVALID_REQUEST,
    JSONRPC_METHOD_NOT_FOUND,
    JSONRPC_PARSE_ERROR,
    MCPServer,
    SERVER_NAME,
    read_jsonrpc_message,
    write_jsonrpc_message,
)

NEP_DATA_DIR = PROJECT_ROOT / "tests" / "data" / "nep"
TRAIN_XYZ = NEP_DATA_DIR / "train.xyz"
NEP_TXT = NEP_DATA_DIR / "nep.txt"
EXPECTED_TOOLS = (
    "audit_dataset",
    "list_cards",
    "validate_workflow",
    "build_workflow_prompt_pack",
    "validation_scorecard",
    "inspect_seed_structures",
    "dry_run_workflow",
)


def _isolated_env(tmp_path: Path) -> dict[str, str]:
    env = os.environ.copy()
    env.update(
        {
            "PYTHONPATH": str(SRC_PATH),
            "HOME": str(tmp_path / "home"),
            "XDG_CONFIG_HOME": str(tmp_path / "config"),
            "LOCALAPPDATA": str(tmp_path / "localappdata"),
            "NEPTRAINKIT_LIBRARY": str(tmp_path / "library"),
            "NEPTRAINKIT_RUNTIME_ROOT": str(tmp_path / "runtime"),
        }
    )
    return env


def _lsp_frame(payload: dict) -> bytes:
    body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body


def _parse_tool_payload(response: dict) -> tuple[bool, dict]:
    assert "result" in response, f"expected JSON-RPC result, got: {response}"
    result = response["result"]
    is_error = bool(result.get("isError"))
    content = result["content"]
    assert len(content) == 1 and content[0]["type"] == "text"
    parsed_text = json.loads(content[0]["text"])
    assert result["structuredContent"] == parsed_text
    return is_error, parsed_text


@dataclass
class _FakePrediction:
    energy: np.ndarray
    forces: np.ndarray
    structure_virials: np.ndarray


class _FakePredictor:
    def __init__(self, scale: float = 1.0, offset: float = 0.0) -> None:
        self.scale = scale
        self.offset = offset

    def predict(self, frames):
        energy = np.asarray([atoms.info["_ref_energy"] for atoms in frames]) * self.scale
        energy += self.offset * np.asarray([len(atoms) for atoms in frames])
        forces = np.concatenate([atoms.arrays["_ref_forces"] for atoms in frames]) * self.scale
        return _FakePrediction(energy, forces, np.zeros((len(frames), 9)))

    def close(self) -> None:
        pass


def _build_populated_validation_library(root: Path) -> tuple[Path, dict]:
    """Create a small validation library with two models, an EOS set, and cached runs."""
    lib_dir = root / "val_library"
    model_a_path = root / "models" / "v1" / "nep.txt"
    model_b_path = root / "models" / "v2" / "nep.txt"
    model_a_path.parent.mkdir(parents=True, exist_ok=True)
    model_b_path.parent.mkdir(parents=True, exist_ok=True)
    model_a_path.write_text("nep4 2 Te Pb\ncutoff 8 4 74 10\n# v1\n", encoding="utf-8")
    model_b_path.write_text("nep4 2 Te Pb\ncutoff 8 4 74 10\n# v2\n", encoding="utf-8")

    eos_frames = []
    v0 = 6.46**3 / 8
    for scale in np.linspace(0.94, 1.06, 7):
        atoms = bulk("PbTe", "rocksalt", a=6.46 * scale)
        volume = atoms.get_volume() / len(atoms)
        energy = len(atoms) * (-4.0 + 0.5 * (volume - v0) ** 2 / v0)
        forces = np.zeros((len(atoms), 3))
        atoms.info["_ref_energy"] = energy
        atoms.arrays["_ref_forces"] = forces
        atoms.calc = SinglePointCalculator(atoms, energy=energy, forces=forces)
        eos_frames.append(atoms)

    eos_path = root / "pbte_eos.xyz"
    ase_write(str(eos_path), eos_frames, format="extxyz")

    distortions: dict[str, tuple[float, float]] = {}

    def predictor_factory(model_path: Path, _backend: str):
        scale, offset = distortions.get(Path(model_path).name, (1.0, 0.0))
        return _FakePredictor(scale=scale, offset=offset)

    library = Library(lib_dir)
    service = ValidationService(library, predictor_factory=predictor_factory)
    try:
        model_a = service.capture_model(model_a_path, name="pbte-v1", auto=False)
        model_b = service.capture_model(model_b_path, name="pbte-v2", auto=False)
        service.star_model(model_b["id"], starred=True)
        distortions[model_a["content_hash"]] = (1.0, 0.0)
        distortions[model_b["content_hash"]] = (1.02, 0.01)

        bench = service.import_set(
            eos_path,
            name="PbTe EOS",
            provenance={"source_kind": "DFT", "conditions": "PBE"},
            protocol="eos",
        )
        suite = service.create_suite("PbTe Validation", [bench["id"]])
        service.set_baseline(suite["id"], model_a["id"], note="reference baseline")
        service.run_suite(model_a["id"], suite["id"])
        service.run_suite(model_b["id"], suite["id"])
        meta = {
            "suite_id": suite["id"],
            "suite_name": suite["name"],
            "model_a_id": model_a["id"],
            "model_b_id": model_b["id"],
            "model_a_path": str(model_a_path),
            "model_b_path": str(model_b_path),
        }
    finally:
        if library._database is not None:
            library._database.engine.dispose()
    return lib_dir, meta


class TestMcpStaticHygiene:
    def test_mcp_server_uses_stdlib_and_zero_qt_or_third_party_imports(self):
        source = (SRC_PATH / "NepTrainKit" / "mcp_server.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        imported: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.append(node.module)

        stdlib_names = getattr(sys, "stdlib_module_names", frozenset())
        for mod in imported:
            root_pkg = mod.split(".", 1)[0]
            assert root_pkg not in {"PySide6", "qfluentwidgets"}
            assert not mod.startswith("NepTrainKit.ui")
            assert mod != "NepTrainKit.src_rc"
            assert root_pkg == "NepTrainKit" or root_pkg in stdlib_names, (
                f"Unexpected non-stdlib dependency imported in mcp_server.py: {mod}"
            )


class TestMcpProtocolAndFraming:
    def test_initialize_notifications_ping_and_tools_list(self, tmp_path: Path):
        server = MCPServer(allow_roots=[tmp_path])

        init_resp = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "pytest", "version": "1.0"},
                },
            }
        )
        assert init_resp["jsonrpc"] == "2.0"
        assert init_resp["id"] == 1
        assert init_resp["result"]["protocolVersion"] == "2024-11-05"
        assert init_resp["result"]["serverInfo"]["name"] == SERVER_NAME
        assert init_resp["result"]["capabilities"]["tools"]["listChanged"] is False
        assert init_resp["result"]["instructions"]

        # Unknown client protocol version falls back cleanly to server default.
        fallback_resp = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": "init-2",
                "method": "initialize",
                "params": {"protocolVersion": "2099-01-01"},
            }
        )
        assert fallback_resp["result"]["protocolVersion"] == DEFAULT_PROTOCOL_VERSION

        # Notification must not emit a response.
        assert (
            server.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"})
            is None
        )
        assert server.initialized is True
        assert (
            server.handle_message({"jsonrpc": "2.0", "method": "notifications/cancelled"})
            is None
        )

        # Ping with falsy id=0 must still respond with id=0.
        ping_resp = server.handle_message({"jsonrpc": "2.0", "id": 0, "method": "ping"})
        assert ping_resp == {"jsonrpc": "2.0", "id": 0, "result": {}}

        # tools/list exposes all 5 read-only tools with schemas and annotations.
        list_resp = server.handle_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        tools = list_resp["result"]["tools"]
        assert tuple(tool["name"] for tool in tools) == EXPECTED_TOOLS
        for tool in tools:
            assert tool["description"]
            assert tool["inputSchema"]["type"] == "object"
            assert tool["annotations"]["readOnlyHint"] is True
            assert tool["annotations"]["destructiveHint"] is False

    def test_jsonrpc_protocol_error_codes_and_batches(self, tmp_path: Path):
        server = MCPServer(allow_roots=[tmp_path])

        assert server.handle_message(42)["error"]["code"] == JSONRPC_INVALID_REQUEST
        assert server.handle_message([])["error"]["code"] == JSONRPC_INVALID_REQUEST
        assert (
            server.handle_message({"jsonrpc": "1.0", "id": 1, "method": "ping"})["error"]["code"]
            == JSONRPC_INVALID_REQUEST
        )
        assert (
            server.handle_message({"jsonrpc": "2.0", "id": 2, "method": "unknown/method"})[
                "error"
            ]["code"]
            == JSONRPC_METHOD_NOT_FOUND
        )
        # Unknown notification yields no response.
        assert server.handle_message({"jsonrpc": "2.0", "method": "unknown/notify"}) is None

        # Unknown tool or non-object arguments -> -32602.
        assert (
            server.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {"name": "no_such_tool", "arguments": {}},
                }
            )["error"]["code"]
            == JSONRPC_INVALID_PARAMS
        )
        assert (
            server.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {"name": "list_cards", "arguments": ["not", "object"]},
                }
            )["error"]["code"]
            == JSONRPC_INVALID_PARAMS
        )

        # Batch containing one notification and one request returns only the request reply.
        batch = server.handle_message(
            [
                {"jsonrpc": "2.0", "method": "notifications/initialized"},
                {"jsonrpc": "2.0", "id": 9, "method": "ping"},
            ]
        )
        assert batch == [{"jsonrpc": "2.0", "id": 9, "result": {}}]

    def test_stdio_supports_jsonl_and_lsp_content_length_and_recovers_from_bad_json(
        self, tmp_path: Path
    ):
        server = MCPServer(allow_roots=[tmp_path])

        # 1. Newline-delimited JSON + recovery after malformed JSON.
        raw_in = io.BytesIO(
            b'{"jsonrpc":"2.0","id":1,"method":"ping"}\n'
            b'{"jsonrpc":"2.0","method":"notifications/initialized"}\n'
            b"{broken json\n"
            b'{"jsonrpc":"2.0","id":2,"method":"ping"}\n'
        )
        raw_out = io.BytesIO()
        assert server.serve_stdio(in_stream=raw_in, out_stream=raw_out) == 0

        lines = raw_out.getvalue().decode("utf-8").splitlines()
        assert len(lines) == 3
        assert json.loads(lines[0]) == {"jsonrpc": "2.0", "id": 1, "result": {}}
        assert json.loads(lines[1])["error"]["code"] == JSONRPC_PARSE_ERROR
        assert json.loads(lines[2]) == {"jsonrpc": "2.0", "id": 2, "result": {}}

        # 2. LSP Content-Length framing with multi-byte Chinese characters.
        lsp_req = {
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {
                "name": "build_workflow_prompt_pack",
                "arguments": {"goal": "磁性合金应变与空位补齐", "language": "zh", "max_cards": 6},
            },
        }
        lsp_in = io.BytesIO(_lsp_frame(lsp_req))
        lsp_out = io.BytesIO()
        assert server.serve_stdio(in_stream=lsp_in, out_stream=lsp_out) == 0

        lsp_out.seek(0)
        decoded, framing = read_jsonrpc_message(lsp_out)
        assert framing == "lsp"
        assert decoded["id"] == 10
        is_error, payload = _parse_tool_payload(decoded)
        assert is_error is False
        assert payload["redacted"] is True
        assert "磁性合金应变与空位补齐" in payload["prompt_text"]

    def test_write_jsonrpc_message_sanitizes_non_finite_numbers(self):
        buf = io.BytesIO()
        write_jsonrpc_message(buf, {"a": float("nan"), "b": float("inf"), "c": 1.5}, framing="jsonl")
        parsed = json.loads(buf.getvalue().decode("utf-8"))
        assert parsed == {"a": None, "b": None, "c": 1.5}

    def test_serve_stdio_redirects_stray_prints_away_from_protocol_stdout(
        self, tmp_path: Path, monkeypatch
    ):
        server = MCPServer(allow_roots=[tmp_path])

        def noisy_list_cards(_args):
            print("stray debug print that must never corrupt stdout")
            return {"cards": [], "card_count": 0}

        monkeypatch.setattr(server, "_tool_list_cards", noisy_list_cards)
        in_buf = io.BytesIO(
            b'{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"list_cards","arguments":{}}}\n'
        )
        out_buf = io.BytesIO()
        assert server.serve_stdio(in_stream=in_buf, out_stream=out_buf) == 0

        lines = out_buf.getvalue().decode("utf-8").splitlines()
        assert len(lines) == 1
        decoded = json.loads(lines[0])
        assert decoded["id"] == 1
        assert decoded["result"]["isError"] is False


class TestMcpFiveToolsEndToEnd:
    def test_tool_1_audit_dataset_redacted_by_default_and_optional_paths(self, tmp_path: Path):
        secret_dir = tmp_path / "secret_project_mcp_7741"
        secret_dir.mkdir()
        ds_copy = secret_dir / "private_train_7741.xyz"
        model_copy = secret_dir / "private_nep_7741.txt"
        shutil.copy2(TRAIN_XYZ, ds_copy)
        shutil.copy2(NEP_TXT, model_copy)

        server = MCPServer(allow_roots=[tmp_path])

        # Default include_paths=False redacts local paths & identifiers.
        resp = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "audit_dataset",
                    "arguments": {
                        "dataset_path": str(ds_copy),
                        "model_path": str(model_copy),
                        "include_phase": False,
                        "include_magnetism": False,
                    },
                },
            }
        )
        is_error, payload = _parse_tool_payload(resp)
        assert is_error is False
        assert payload["schema_version"] == 1
        assert payload["privacy"]["include_paths"] is False
        assert payload["privacy"]["raw_coordinates_omitted"] is True
        assert "source" not in payload
        assert payload["overview"]["structure_count"] == 25
        assert payload["overview"]["elements"] == ["Pb", "Te"]
        serialized = json.dumps(payload, ensure_ascii=False)
        for sensitive in (
            str(tmp_path),
            "secret_project_mcp_7741",
            "private_train_7741.xyz",
            "private_nep_7741.txt",
        ):
            assert sensitive not in serialized

        # Explicit include_paths=True retains paths.
        resp_paths = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "audit_dataset",
                    "arguments": {
                        "dataset_path": str(ds_copy),
                        "model_path": str(model_copy),
                        "include_phase": False,
                        "include_magnetism": False,
                        "include_paths": True,
                    },
                },
            }
        )
        is_error, with_paths = _parse_tool_payload(resp_paths)
        assert is_error is False
        assert with_paths["privacy"]["include_paths"] is True
        assert with_paths["source"]["source_path"] == str(ds_copy.resolve())
        assert with_paths["source"]["model_path"] == str(model_copy.resolve())

    def test_tool_2_list_cards_full_and_filtered(self, tmp_path: Path):
        server = MCPServer(allow_roots=[tmp_path])

        # Default unfiltered list_cards returns lightweight summary with compact JSON.
        resp = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "list_cards", "arguments": {}},
            }
        )
        is_error, catalog = _parse_tool_payload(resp)
        assert is_error is False
        assert catalog["detail"] == "summary"
        assert catalog["card_count"] == 44
        assert catalog["total_registered_cards"] == 44
        summary_text = resp["result"]["content"][0]["text"]
        assert "\n  " not in summary_text
        for card in catalog["cards"]:
            assert set(card) == {
                "card_class",
                "kind",
                "group",
                "requires_input",
                "parameter_names",
                "description",
            }

        # Explicit detail='full' unfiltered returns full schemas and is much larger.
        resp_full = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 11,
                "method": "tools/call",
                "params": {"name": "list_cards", "arguments": {"detail": "full"}},
            }
        )
        is_error, full_catalog = _parse_tool_payload(resp_full)
        assert is_error is False
        assert full_catalog["detail"] == "full"
        assert "fields" in full_catalog["cards"][0]
        full_text = resp_full["result"]["content"][0]["text"]
        assert len(summary_text) * 4 < len(full_text)

        # Non-empty cards filter defaults to detail='full'.
        resp_sub = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "list_cards",
                    "arguments": {
                        "cards": ["SuperCellCard", "CardGroup"],
                        "kinds": ["structure", "group"],
                    },
                },
            }
        )
        is_error, subset = _parse_tool_payload(resp_sub)
        assert is_error is False
        assert subset["detail"] == "full"
        assert [c["card_class"] for c in subset["cards"]] == ["CardGroup", "SuperCellCard"]
        assert "fields" in subset["cards"][1]

        # Explicit detail='summary' with cards filter stays compact.
        resp_sub_summary = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 22,
                "method": "tools/call",
                "params": {
                    "name": "list_cards",
                    "arguments": {"cards": ["SuperCellCard"], "detail": "summary"},
                },
            }
        )
        is_error, sub_summary = _parse_tool_payload(resp_sub_summary)
        assert is_error is False
        assert sub_summary["detail"] == "summary"
        assert sub_summary["cards"][0]["card_class"] == "SuperCellCard"
        assert sub_summary["cards"][0]["group"] == "lattice"
        assert "super_scale" in sub_summary["cards"][0]["parameter_names"]

        resp_bad = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "list_cards", "arguments": {"cards": ["NoSuchCard"]}},
            }
        )
        is_error, err_payload = _parse_tool_payload(resp_bad)
        assert is_error is True
        assert "NoSuchCard" in err_payload["error"]

        resp_bad_detail = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "list_cards", "arguments": {"detail": "verbose"}},
            }
        )
        is_error, bad_detail_payload = _parse_tool_payload(resp_bad_detail)
        assert is_error is True
        assert bad_detail_payload["code"] == "bad_argument"

    def test_tool_3_validate_workflow_object_markdown_file_explosion_and_bad_schema(
        self, tmp_path: Path
    ):
        server = MCPServer(allow_roots=[tmp_path])

        valid_doc = {
            "workflow_schema": 2,
            "software_version": "test",
            "cards": [
                {
                    "class": "SuperCellCard",
                    "check_state": True,
                    "params": {"mode": "scale", "output_mode": "single", "super_scale": [2, 2, 2]},
                },
                {
                    "class": "PerturbCard",
                    "check_state": True,
                    "params": {"max_num": 5, "max_distance": 0.1},
                },
            ],
        }

        # 1. Workflow JSON object
        resp_obj = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "validate_workflow",
                    "arguments": {"workflow": valid_doc, "input_count": 2},
                },
            }
        )
        is_error, payload_obj = _parse_tool_payload(resp_obj)
        assert is_error is False
        assert payload_obj["valid"] is True
        assert payload_obj["schema"] == 2
        assert payload_obj["requires_input"] is True
        assert payload_obj["risk_level"] == "low"
        assert [s["card_class"] for s in payload_obj["stages"]] == ["SuperCellCard", "PerturbCard"]
        assert payload_obj["scale_estimate"]["final_max"] == 10
        assert payload_obj["normalized_document"]["metadata"]["origin"] == "ai_l1"

        # 2. Markdown text with fenced JSON block
        md_text = f"Proposed workflow:\n```json\n{json.dumps(valid_doc)}\n```\n"
        resp_md = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "validate_workflow",
                    "arguments": {"workflow_text": md_text},
                },
            }
        )
        is_error, payload_md = _parse_tool_payload(resp_md)
        assert is_error is False
        assert payload_md["valid"] is True
        assert payload_md["normalized_document"]["workflow_schema"] == 2

        # 3. Workflow file path inside allowed root
        wf_file = tmp_path / "sample_workflow.json"
        wf_file.write_text(json.dumps(valid_doc), encoding="utf-8")
        resp_file = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "validate_workflow",
                    "arguments": {"workflow_path": str(wf_file)},
                },
            }
        )
        is_error, payload_file = _parse_tool_payload(resp_file)
        assert is_error is False
        assert payload_file["valid"] is True

        # 4. Combinatorial explosion risk detection
        explosive_doc = {
            "workflow_schema": 2,
            "cards": [
                {
                    "class": "CellStrainCard",
                    "check_state": True,
                    "params": {
                        "axes": "triaxial",
                        "x_range": [-5.0, 5.0, 1.0],
                        "y_range": [-5.0, 5.0, 1.0],
                        "z_range": [-5.0, 5.0, 1.0],
                    },
                },
                {
                    "class": "PerturbCard",
                    "check_state": True,
                    "params": {"max_num": 50},
                },
            ],
        }
        resp_boom = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "validate_workflow",
                    "arguments": {"workflow": explosive_doc},
                },
            }
        )
        is_error, payload_boom = _parse_tool_payload(resp_boom)
        assert is_error is False
        assert payload_boom["valid"] is True
        assert payload_boom["risk_level"] == "blocked"
        assert payload_boom["scale_estimate"]["peak_max"] > 50_000
        assert payload_boom["warnings"]

        # 5. Illegal workflow_schema: 999 is intercepted with structured error code
        bad_schema = {
            "workflow_schema": 999,
            "cards": [
                {
                    "class": "SuperCellCard",
                    "check_state": True,
                    "params": {"mode": "scale", "super_scale": [2, 2, 2]},
                }
            ],
        }
        resp_bad = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "validate_workflow",
                    "arguments": {"workflow": bad_schema},
                },
            }
        )
        is_error, payload_bad = _parse_tool_payload(resp_bad)
        assert is_error is False
        assert payload_bad["valid"] is False
        assert payload_bad["normalized_document"] is None
        codes = {issue["code"] for issue in payload_bad["validation_issues"]["errors"]}
        assert "unsupported-schema-version" in codes

    def test_tool_4_build_workflow_prompt_pack_with_dataset_redacts_paths_and_coords(
        self, tmp_path: Path
    ):
        secret_dir = tmp_path / "secret_alloy_project_5512"
        secret_dir.mkdir()
        ds_path = secret_dir / "secret_fe_ni_5512.xyz"
        unique_coord = "1.23456789"
        frame = Atoms(
            symbols=["Fe", "Ni"],
            positions=[[0.0, 0.0, 0.0], [float(unique_coord), 1.8, 1.8]],
            cell=[3.6, 3.6, 3.6],
            pbc=True,
        )
        frame.info["energy"] = -10.5
        ase_write(str(ds_path), [frame], format="extxyz")

        server = MCPServer(allow_roots=[tmp_path])
        resp = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "build_workflow_prompt_pack",
                    "arguments": {
                        "goal": "Generate magnetic alloy strain and defect structures",
                        "dataset_path": str(ds_path),
                        "include_phase": False,
                        "include_magnetism": False,
                        "budget": 300,
                        "language": "en",
                        "max_cards": 10,
                    },
                },
            }
        )
        is_error, pack = _parse_tool_payload(resp)
        assert is_error is False
        assert pack["redacted"] is True
        assert pack["schema_version"] == 2
        assert pack["language"] == "en"
        assert len(pack["selected_cards"]) == 10
        assert pack["included_audit_summary"] is not None
        assert "source" not in pack["included_audit_summary"]

        blob = pack["prompt_text"] + "\n" + json.dumps(pack["included_audit_summary"])
        for leaked in (str(tmp_path), "secret_alloy_project_5512", "secret_fe_ni_5512.xyz", unique_coord):
            assert leaked not in blob

        # Also works when passing a pre-computed audit_summary dict directly.
        resp_from_summary = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "build_workflow_prompt_pack",
                    "arguments": {
                        "goal": "补齐合金组分缺口",
                        "audit_summary": pack["included_audit_summary"],
                        "focus_groups": ["alloy", "filter"],
                        "language": "zh",
                        "max_cards": 8,
                    },
                },
            }
        )
        is_error, pack_zh = _parse_tool_payload(resp_from_summary)
        assert is_error is False
        assert pack_zh["redacted"] is True
        assert pack_zh["language"] == "zh"
        assert len(pack_zh["selected_cards"]) == 8

        # Ambiguous inputs (both audit_summary and dataset_path) are rejected cleanly.
        resp_ambiguous = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "build_workflow_prompt_pack",
                    "arguments": {
                        "audit_summary": pack["included_audit_summary"],
                        "dataset_path": str(ds_path),
                    },
                },
            }
        )
        is_error, amb_err = _parse_tool_payload(resp_ambiguous)
        assert is_error is True
        assert amb_err["code"] == "bad_argument"

    def test_tool_5_validation_scorecard_read_only_list_and_scorecard(self, tmp_path: Path):
        lib_dir, meta = _build_populated_validation_library(tmp_path)
        db_path = lib_dir / "library.db"
        db_sha_before = hashlib.sha256(db_path.read_bytes()).hexdigest()

        server = MCPServer(allow_roots=[tmp_path])

        # 1. List suites & models (default redacted paths).
        resp_list = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "validation_scorecard",
                    "arguments": {"library_path": str(lib_dir)},
                },
            }
        )
        is_error, listing = _parse_tool_payload(resp_list)
        assert is_error is False
        assert listing["action"] == "list"
        assert listing["read_only"] is True
        assert listing["suite_count"] == 1
        assert listing["model_count"] == 2
        assert listing["suites"][0]["name"] == meta["suite_name"]
        assert "library_root" not in listing
        list_blob = json.dumps(listing, ensure_ascii=False)
        assert meta["model_a_path"] not in list_blob
        assert meta["model_b_path"] not in list_blob

        # 2. Filter starred_only=True.
        resp_starred = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "validation_scorecard",
                    "arguments": {
                        "library_path": str(lib_dir),
                        "action": "list",
                        "starred_only": True,
                    },
                },
            }
        )
        is_error, starred = _parse_tool_payload(resp_starred)
        assert is_error is False
        assert [m["name"] for m in starred["models"]] == ["pbte-v2"]

        # 3. Read cached scorecard by suite name.
        resp_card = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "validation_scorecard",
                    "arguments": {
                        "library_path": str(lib_dir),
                        "suite": meta["suite_name"],
                    },
                },
            }
        )
        is_error, card = _parse_tool_payload(resp_card)
        assert is_error is False
        assert card["action"] == "scorecard"
        assert card["read_only"] is True
        assert card["suite"]["id"] == meta["suite_id"]
        assert len(card["columns"]) == 3
        assert len(card["rows"]) == 2
        by_name = {row["name"]: row for row in card["rows"]}
        assert by_name["pbte-v1"]["is_baseline"] is True
        assert by_name["pbte-v1"]["complete"] is True
        assert by_name["pbte-v2"]["complete"] is True
        assert by_name["pbte-v2"]["comparison_complete"] is True

        # 4. Read cached scorecard by integer suite ID.
        resp_by_id = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "validation_scorecard",
                    "arguments": {
                        "library_path": str(lib_dir),
                        "action": "scorecard",
                        "suite": meta["suite_id"],
                        "model_ids": [meta["model_b_id"]],
                    },
                },
            }
        )
        is_error, card_by_id = _parse_tool_payload(resp_by_id)
        assert is_error is False
        assert card_by_id["suite"]["name"] == meta["suite_name"]

        # 5. Unknown suite returns structured tool error.
        resp_missing = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "validation_scorecard",
                    "arguments": {"library_path": str(lib_dir), "suite": "NoSuchSuite"},
                },
            }
        )
        is_error, missing_err = _parse_tool_payload(resp_missing)
        assert is_error is True
        assert missing_err["code"] == "suite_absent"

        # 6. Database bytes remained 100% untouched (strict read-only).
        db_sha_after = hashlib.sha256(db_path.read_bytes()).hexdigest()
        assert db_sha_after == db_sha_before

        # 7. Empty library without library.db returns empty list without creating library.db.
        empty_lib = tmp_path / "empty_val_lib"
        Library(empty_lib)
        assert not (empty_lib / "library.db").exists()
        resp_empty = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {
                    "name": "validation_scorecard",
                    "arguments": {"library_path": str(empty_lib)},
                },
            }
        )
        is_error, empty_listing = _parse_tool_payload(resp_empty)
        assert is_error is False
        assert empty_listing["suites"] == []
        assert empty_listing["models"] == []
        assert not (empty_lib / "library.db").exists()

    def test_tool_5_validation_scorecard_default_library_enforces_allow_root(
        self, tmp_path: Path, monkeypatch
    ):
        outside_root = tmp_path / "outside_lib_parent"
        sandbox_root = tmp_path / "sandbox"
        outside_root.mkdir()
        sandbox_root.mkdir()

        lib_dir, meta = _build_populated_validation_library(outside_root)
        monkeypatch.setenv("NEPTRAINKIT_LIBRARY", str(lib_dir))

        # Omitting library_path must NOT escape --allow-root into the global library.
        restricted_server = MCPServer(allow_roots=[sandbox_root])
        resp_denied = restricted_server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "validation_scorecard", "arguments": {}},
            }
        )
        is_error, denied = _parse_tool_payload(resp_denied)
        assert is_error is True
        assert denied["code"] == "path_denied"
        assert "--allow-root" in denied["error"]
        assert str(lib_dir) not in denied["error"]

        # When --allow-root includes the default library, omitting library_path works.
        allowed_server = MCPServer(allow_roots=[outside_root])
        resp_ok = allowed_server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "validation_scorecard", "arguments": {}},
            }
        )
        is_error, listing = _parse_tool_payload(resp_ok)
        assert is_error is False
        assert listing["suite_count"] == 1
        assert listing["suites"][0]["name"] == meta["suite_name"]

    def test_tool_6_inspect_seed_structures_metadata_privacy_and_bounds(self, tmp_path: Path):
        secret_dir = tmp_path / "secret_seed_dir_9911"
        secret_dir.mkdir()
        seed_file = secret_dir / "private_seeds_9911.xyz"

        unique_coord = 1.35792468
        f0 = Atoms(
            symbols=["Fe", "Fe", "Ni", "Ni"],
            positions=[
                [0.0, 0.0, 0.0],
                [unique_coord, 1.43, 1.43],
                [0.0, 1.43, 1.43],
                [1.43, 0.0, 1.43],
            ],
            cell=[2.86, 2.86, 2.86],
            pbc=[True, True, True],
        )
        f0.info["Config_type"] = "bcc_afm_seed"
        f0.set_initial_magnetic_moments([[0.0, 0.0, 2.2], [0.0, 0.0, -2.2], [0.0, 0.0, 0.6], [0.0, 0.0, -0.6]])
        f0.new_array("group", np.array(["A", "B", "A", "B"]))

        f1 = Atoms(
            symbols=["Fe", "Fe"],
            positions=[[0.0, 0.0, 0.0], [1.43, 1.43, 1.43]],
            cell=[2.86, 2.86, 2.86],
            pbc=[True, True, False],
        )
        f1.info["Config_type"] = "bcc_plain"
        ase_write(str(seed_file), [f0, f1], format="extxyz")

        server = MCPServer(allow_roots=[tmp_path])
        resp = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "inspect_seed_structures",
                    "arguments": {"path": str(seed_file), "max_frames": 1},
                },
            }
        )
        is_error, payload = _parse_tool_payload(resp)
        assert is_error is False
        assert payload["read_only"] is True
        assert payload["privacy"] == {"path_omitted": True, "raw_coordinates_omitted": True}
        assert payload["frame_count"] == 2
        assert payload["inspected_frame_count"] == 1
        assert payload["truncated"] is True
        assert payload["elements"] == ["Fe", "Ni"]
        assert payload["atom_count_range"] == {"min": 2, "max": 4}
        assert payload["config_types"] == ["bcc_afm_seed", "bcc_plain"]
        assert payload["has_magnetic_moments"] is True
        assert payload["has_group_array"] is True

        frame0 = payload["frames"][0]
        assert frame0["formula"] == "Fe2Ni2"
        assert frame0["atom_count"] == 4
        assert frame0["lattice"]["a"] == pytest.approx(2.86, abs=1e-4)
        assert frame0["lattice"]["alpha"] == pytest.approx(90.0, abs=1e-4)
        assert frame0["pbc"] == [True, True, True]
        assert frame0["config_type"] == "bcc_afm_seed"
        assert frame0["magnetic_moments"]["present"] is True
        assert "initial_magmoms" in frame0["magnetic_moments"]["arrays"]
        assert frame0["magnetic_moments"]["arrays"]["initial_magmoms"]["shape"] == [4, 3]
        assert frame0["magnetic_moments"]["arrays"]["initial_magmoms"]["non_zero_count"] == 4
        assert frame0["group"]["present"] is True
        assert frame0["group"]["unique_values"] == ["A", "B"]

        blob = json.dumps(payload, ensure_ascii=False)
        for sensitive in (str(tmp_path), "secret_seed_dir_9911", "private_seeds_9911.xyz", str(unique_coord)):
            assert sensitive not in blob

        # max_frames cap enforced (>100 rejected).
        resp_cap = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "inspect_seed_structures",
                    "arguments": {"path": str(seed_file), "max_frames": 101},
                },
            }
        )
        is_error, cap_err = _parse_tool_payload(resp_cap)
        assert is_error is True
        assert cap_err["code"] == "bad_argument"

    def test_tool_7_dry_run_workflow_success_generator_scale_block_and_card_errors(
        self, tmp_path: Path
    ):
        work_dir = tmp_path / "dry_run_sandbox"
        work_dir.mkdir()
        seed_xyz = work_dir / "cu_seed.xyz"
        ase_write(str(seed_xyz), [bulk("Cu", "fcc", a=3.6), bulk("Cu", "fcc", a=3.7)], format="extxyz")

        before_files = sorted(p.name for p in work_dir.iterdir())
        server = MCPServer(allow_roots=[work_dir])

        # 1. Seed-based workflow executes on 1 seed frame in memory with zero disk writes.
        wf_valid = {
            "workflow_schema": 2,
            "cards": [
                {
                    "class": "SuperCellCard",
                    "check_state": True,
                    "params": {"mode": "scale", "output_mode": "single", "super_scale": [2, 2, 2]},
                },
                {
                    "class": "PerturbCard",
                    "check_state": True,
                    "params": {"max_num": 3, "max_distance": 0.05},
                },
            ],
        }
        resp_ok = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "dry_run_workflow",
                    "arguments": {"workflow": wf_valid, "seed_path": str(seed_xyz), "max_outputs": 10},
                },
            }
        )
        is_error, ok_payload = _parse_tool_payload(resp_ok)
        assert is_error is False
        assert ok_payload["ok"] is True
        assert ok_payload["status"] == "succeeded"
        assert ok_payload["read_only"] is True
        assert ok_payload["seed_total_frames"] == 2
        assert ok_payload["seed_frames_used"] == 1
        assert ok_payload["total_output_count"] == 3
        assert ok_payload["atom_count_range"] == {"min": 8, "max": 8}
        assert ok_payload["output_formulas"] == ["Cu8"]
        assert [(s["card_class"], s["input_count"], s["output_count"]) for s in ok_payload["stages"]] == [
            ("SuperCellCard", 1, 1),
            ("PerturbCard", 1, 3),
        ]
        assert ok_payload["pair_distance_health"]["status"] == "ok"
        assert ok_payload["pair_distance_health"]["min_pair_distance_angstrom"] > 2.0
        assert sorted(p.name for p in work_dir.iterdir()) == before_files

        # 2. Generator workflow succeeds without seed_path.
        wf_gen = {
            "workflow_schema": 2,
            "cards": [
                {
                    "class": "CrystalPrototypeBuilderCard",
                    "check_state": True,
                    "params": {"lattice": "fcc", "element": "Al", "a_range": [4.0, 4.1, 0.1]},
                }
            ],
        }
        resp_gen = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "dry_run_workflow", "arguments": {"workflow": wf_gen}},
            }
        )
        is_error, gen_payload = _parse_tool_payload(resp_gen)
        assert is_error is False
        assert gen_payload["ok"] is True
        assert gen_payload["requires_input"] is False
        assert gen_payload["seed_frames_used"] == 0
        assert gen_payload["total_output_count"] == 2

        # 3. Missing seed_path when workflow requires input returns seed_required error.
        resp_need_seed = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "dry_run_workflow", "arguments": {"workflow": wf_valid}},
            }
        )
        is_error, need_seed = _parse_tool_payload(resp_need_seed)
        assert is_error is True
        assert need_seed["code"] == "seed_required"

        # 4. Combinatorial explosion is refused BEFORE execution.
        wf_explosive = {
            "workflow_schema": 2,
            "cards": [
                {
                    "class": "CellStrainCard",
                    "check_state": True,
                    "params": {
                        "axes": "triaxial",
                        "x_range": [-5.0, 5.0, 1.0],
                        "y_range": [-5.0, 5.0, 1.0],
                        "z_range": [-5.0, 5.0, 1.0],
                    },
                },
                {"class": "PerturbCard", "check_state": True, "params": {"max_num": 50}},
            ],
        }
        resp_blocked = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "dry_run_workflow",
                    "arguments": {"workflow": wf_explosive, "seed_path": str(seed_xyz)},
                },
            }
        )
        is_error, blocked_payload = _parse_tool_payload(resp_blocked)
        assert is_error is False
        assert blocked_payload["ok"] is False
        assert blocked_payload["status"] == "scale_blocked"
        assert blocked_payload["scale_estimate"]["risk_level"] == "blocked"

        # 5a. Structure-dependent CardOperationError: missing initial magnetic moments.
        wf_no_mag = {
            "workflow_schema": 2,
            "cards": [
                {
                    "class": "MagneticMomentRotationCard",
                    "check_state": True,
                    "params": {"max_angle": 15.0, "num_structures": 2},
                }
            ],
        }
        resp_no_mag = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "dry_run_workflow",
                    "arguments": {"workflow": wf_no_mag, "seed_path": str(seed_xyz)},
                },
            }
        )
        is_error, no_mag_payload = _parse_tool_payload(resp_no_mag)
        assert is_error is False
        assert no_mag_payload["ok"] is False
        assert no_mag_payload["status"] == "execution_failed"
        assert no_mag_payload["error"]["message"]

        # 5b. Structure-dependent CardOperationError: AFM/layer-group failure on unexpanded 1-atom cell.
        prim_fe_xyz = work_dir / "prim_fe.xyz"
        ase_write(str(prim_fe_xyz), [bulk("Fe", "bcc", a=2.86)], format="extxyz")
        wf_afm_fail = {
            "workflow_schema": 2,
            "cards": [
                {
                    "class": "GroupLabelCard",
                    "check_state": True,
                    "params": {"miller_index": "001"},
                },
                {
                    "class": "MagneticOrderCard",
                    "check_state": True,
                    "params": {
                        "magmom_map": "Fe:2.2",
                        "gen_fm": False,
                        "gen_afm": True,
                        "afm_mode": "group_ab",
                    },
                },
            ],
        }
        resp_afm_fail = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {
                    "name": "dry_run_workflow",
                    "arguments": {"workflow": wf_afm_fail, "seed_path": str(prim_fe_xyz)},
                },
            }
        )
        is_error, afm_fail_payload = _parse_tool_payload(resp_afm_fail)
        assert is_error is False
        assert afm_fail_payload["ok"] is False
        assert afm_fail_payload["status"] == "execution_failed"
        assert afm_fail_payload["error"]["code"] == "group_label_too_few_layers"

        # 5c. Structure-dependent CardOperationError: infeasible finite-cell stoichiometry.
        wf_infeasible_alloy = {
            "workflow_schema": 2,
            "cards": [
                {
                    "class": "FiniteCellAlloyOccupancyCard",
                    "check_state": True,
                    "params": {
                        "site_rules": json.dumps(
                            {
                                "Cu": {
                                    "mode": "fixed_fraction",
                                    "elements": ["Cu", "Ni"],
                                    "composition": {"Cu": 0.5, "Ni": 0.5},
                                }
                            }
                        ),
                        "arrangements_per_composition": 1,
                    },
                }
            ],
        }
        resp_infeasible = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {
                    "name": "dry_run_workflow",
                    "arguments": {"workflow": wf_infeasible_alloy, "seed_path": str(seed_xyz)},
                },
            }
        )
        is_error, infeasible_payload = _parse_tool_payload(resp_infeasible)
        assert is_error is False
        assert infeasible_payload["ok"] is False
        assert infeasible_payload["status"] == "execution_failed"
        assert infeasible_payload["error"]["message"]

        # 6. Close-contact health warning detected on overlapping output geometry.
        overlap_xyz = work_dir / "overlap.xyz"
        overlap_atoms = Atoms(
            symbols=["Cu", "Cu"],
            positions=[[0.0, 0.0, 0.0], [0.3, 0.0, 0.0]],
            cell=[3.0, 3.0, 3.0],
            pbc=True,
        )
        ase_write(str(overlap_xyz), [overlap_atoms], format="extxyz")
        wf_overlap = {
            "workflow_schema": 2,
            "cards": [
                {
                    "class": "SuperCellCard",
                    "check_state": True,
                    "params": {"mode": "scale", "output_mode": "single", "super_scale": [1, 1, 1]},
                },
            ],
        }
        resp_crush = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 8,
                "method": "tools/call",
                "params": {
                    "name": "dry_run_workflow",
                    "arguments": {"workflow": wf_overlap, "seed_path": str(overlap_xyz)},
                },
            }
        )
        is_error, crush_payload = _parse_tool_payload(resp_crush)
        assert is_error is False
        assert crush_payload["ok"] is True
        assert crush_payload["pair_distance_health"]["status"] == "critical"
        assert crush_payload["pair_distance_health"]["severe_overlap_count"] == 1
        assert crush_payload["pair_distance_health"]["min_pair_distance_angstrom"] == pytest.approx(0.3, abs=1e-4)


class TestMcpPathSecurityBoundary:
    def test_traversal_absolute_prefix_confusion_and_symlink_escape_are_rejected(
        self, tmp_path: Path
    ):
        allowed_dir = tmp_path / "allowed"
        sibling_prefix_dir = tmp_path / "allowed_evil"
        outside_dir = tmp_path / "outside"
        for folder in (allowed_dir, sibling_prefix_dir, outside_dir):
            folder.mkdir()

        outside_xyz = outside_dir / "secret.xyz"
        shutil.copy2(TRAIN_XYZ, outside_xyz)
        outside_nep = outside_dir / "nep.txt"
        shutil.copy2(NEP_TXT, outside_nep)
        outside_wf = outside_dir / "flow.json"
        outside_wf.write_text('{"workflow_schema": 2, "cards": []}', encoding="utf-8")
        outside_lib = outside_dir / "lib"
        Library(outside_lib)

        sibling_xyz = sibling_prefix_dir / "trap.xyz"
        shutil.copy2(TRAIN_XYZ, sibling_xyz)

        inside_xyz = allowed_dir / "ok.xyz"
        shutil.copy2(TRAIN_XYZ, inside_xyz)

        symlink_escape = allowed_dir / "escape_link.xyz"
        symlink_escape.symlink_to(outside_xyz)

        server = MCPServer(allow_roots=[allowed_dir])

        # Traversal via ../
        traversal_path = str(allowed_dir / ".." / "outside" / "secret.xyz")
        for tool_name, arguments in (
            ("audit_dataset", {"dataset_path": traversal_path}),
            ("audit_dataset", {"dataset_path": str(inside_xyz), "model_path": str(allowed_dir / ".." / "outside" / "nep.txt")}),
            ("audit_dataset", {"dataset_path": str(sibling_xyz)}),
            ("audit_dataset", {"dataset_path": str(symlink_escape)}),
            ("validate_workflow", {"workflow_path": str(allowed_dir / ".." / "outside" / "flow.json")}),
            ("build_workflow_prompt_pack", {"dataset_path": str(outside_xyz)}),
            ("validation_scorecard", {"library_path": str(outside_lib)}),
            ("inspect_seed_structures", {"path": traversal_path}),
            ("inspect_seed_structures", {"path": str(symlink_escape)}),
            ("dry_run_workflow", {"workflow_path": str(allowed_dir / ".." / "outside" / "flow.json")}),
            (
                "dry_run_workflow",
                {
                    "workflow": {
                        "workflow_schema": 2,
                        "cards": [{"class": "SuperCellCard", "check_state": True, "params": {}}],
                    },
                    "seed_path": traversal_path,
                },
            ),
            (
                "dry_run_workflow",
                {
                    "workflow": {
                        "workflow_schema": 2,
                        "cards": [
                            {
                                "class": "FPSFilterDataCard",
                                "check_state": True,
                                "params": {"nep_path": str(outside_nep), "n_samples": 1},
                            }
                        ],
                    },
                    "seed_path": str(inside_xyz),
                },
            ),
        ):
            resp = server.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {"name": tool_name, "arguments": arguments},
                }
            )
            is_error, payload = _parse_tool_payload(resp)
            assert is_error is True, f"Expected rejection for {tool_name}({arguments})"
            assert payload["code"] == "path_denied"

    def test_multiple_allow_roots_permit_both_and_block_third(self, tmp_path: Path):
        root_a = tmp_path / "root_a"
        root_b = tmp_path / "root_b"
        root_c = tmp_path / "root_c"
        for folder in (root_a, root_b, root_c):
            folder.mkdir()

        ds_a = root_a / "train.xyz"
        model_b = root_b / "nep.txt"
        wf_c = root_c / "flow.json"
        shutil.copy2(TRAIN_XYZ, ds_a)
        shutil.copy2(NEP_TXT, model_b)
        wf_c.write_text('{"workflow_schema": 2, "cards": []}', encoding="utf-8")

        server = MCPServer(allow_roots=[root_a, root_b])

        ok_resp = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "audit_dataset",
                    "arguments": {
                        "dataset_path": str(ds_a),
                        "model_path": str(model_b),
                        "include_phase": False,
                        "include_magnetism": False,
                    },
                },
            }
        )
        is_error, payload = _parse_tool_payload(ok_resp)
        assert is_error is False
        assert payload["overview"]["structure_count"] == 25

        blocked_resp = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "validate_workflow", "arguments": {"workflow_path": str(wf_c)}},
            }
        )
        is_error, blocked = _parse_tool_payload(blocked_resp)
        assert is_error is True
        assert blocked["code"] == "path_denied"

    def test_default_allow_root_uses_cwd_and_blocks_parent_escape(
        self, tmp_path: Path, monkeypatch
    ):
        work_dir = tmp_path / "cwd_sandbox"
        work_dir.mkdir()
        inside_wf = work_dir / "inside.json"
        inside_wf.write_text(
            json.dumps(
                {
                    "workflow_schema": 2,
                    "cards": [{"class": "SuperCellCard", "check_state": True, "params": {}}],
                }
            ),
            encoding="utf-8",
        )
        outside_wf = tmp_path / "outside.json"
        outside_wf.write_text(inside_wf.read_text(encoding="utf-8"), encoding="utf-8")

        monkeypatch.chdir(work_dir)
        server = MCPServer()
        assert server.allowed_roots == (work_dir.resolve(),)

        ok_resp = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "validate_workflow", "arguments": {"workflow_path": "inside.json"}},
            }
        )
        is_error, ok_payload = _parse_tool_payload(ok_resp)
        assert is_error is False
        assert ok_payload["valid"] is True

        denied_resp = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "validate_workflow",
                    "arguments": {"workflow_path": "../outside.json"},
                },
            }
        )
        is_error, denied_payload = _parse_tool_payload(denied_resp)
        assert is_error is True
        assert denied_payload["code"] == "path_denied"


class TestMcpCliAndSubprocessIsolation:
    def test_main_entry_dispatches_mcp_and_list_tools_cli(self, tmp_path: Path, monkeypatch, capsys):
        import NepTrainKit.__main__ as entry

        assert "mcp" in entry.CLI_SUBCOMMANDS

        assert run_cli(["mcp", "--list-tools"]) == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["serverInfo"]["name"] == SERVER_NAME
        assert tuple(tool["name"] for tool in payload["tools"]) == EXPECTED_TOOLS

        # Non-directory --allow-root fails cleanly with exit code 2.
        a_file = tmp_path / "not_a_dir.txt"
        a_file.write_text("x", encoding="utf-8")
        assert run_cli(["mcp", "--allow-root", str(a_file), "--list-tools"]) == 2
        assert capsys.readouterr().err.startswith("error:")

        # __main__ dispatches mcp before GUI and keeps GUI default when no args.
        seen: list[list[str]] = []
        monkeypatch.setattr("NepTrainKit.cli.run_cli", lambda argv: (seen.append(list(argv)) or 0))
        monkeypatch.setattr(sys, "argv", ["nepkit", "mcp", "--list-tools"])
        with pytest.raises(SystemExit) as excinfo:
            entry.main()
        assert excinfo.value.code == 0
        assert seen == [["mcp", "--list-tools"]]

        gui_called: list[bool] = []
        monkeypatch.setattr("NepTrainKit.main.main", lambda: gui_called.append(True))
        monkeypatch.setattr(sys, "argv", ["nepkit"])
        entry.main()
        assert gui_called == [True]

    def test_subprocess_stdio_e2e_session_over_python_m_neptrainkit_mcp(self, tmp_path: Path):
        allowed_dir = tmp_path / "sandbox"
        outside_dir = tmp_path / "forbidden"
        allowed_dir.mkdir()
        outside_dir.mkdir()

        ds_inside = allowed_dir / "train.xyz"
        ds_outside = outside_dir / "outside.xyz"
        shutil.copy2(TRAIN_XYZ, ds_inside)
        shutil.copy2(TRAIN_XYZ, ds_outside)

        messages = [
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2025-03-26", "clientInfo": {"name": "e2e", "version": "1"}},
            },
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "ping"},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "list_cards", "arguments": {"kinds": ["generator"]}},
            },
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "audit_dataset",
                    "arguments": {
                        "dataset_path": str(ds_inside),
                        "include_phase": False,
                        "include_magnetism": False,
                    },
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {
                    "name": "audit_dataset",
                    "arguments": {"dataset_path": str(ds_outside)},
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {
                    "name": "validate_workflow",
                    "arguments": {"workflow": {"workflow_schema": 999, "cards": []}},
                },
            },
        ]
        stdin_data = "".join(json.dumps(msg, ensure_ascii=False) + "\n" for msg in messages).encode("utf-8")

        proc = subprocess.run(
            [sys.executable, "-m", "NepTrainKit", "mcp", "--allow-root", str(allowed_dir)],
            cwd=PROJECT_ROOT,
            env=_isolated_env(tmp_path),
            input=stdin_data,
            capture_output=True,
            timeout=60,
            check=False,
        )
        assert proc.returncode == 0, f"stderr:\n{proc.stderr.decode('utf-8', 'replace')}"

        output_lines = [
            line for line in proc.stdout.decode("utf-8").splitlines() if line.strip()
        ]
        # 7 requests with id (the notifications/initialized message produces no output).
        assert len(output_lines) == 7
        responses = [json.loads(line) for line in output_lines]
        assert [r["id"] for r in responses] == [1, 2, 3, 4, 5, 6, 7]

        assert responses[0]["result"]["protocolVersion"] == "2025-03-26"
        assert responses[1]["result"] == {}
        assert tuple(t["name"] for t in responses[2]["result"]["tools"]) == EXPECTED_TOOLS

        is_err, gen_cards = _parse_tool_payload(responses[3])
        assert is_err is False
        assert {c["card_class"] for c in gen_cards["cards"]} == {
            "CrystalPrototypeBuilderCard",
            "OrderedAlloyPrototypeCard",
        }

        is_err, audit_payload = _parse_tool_payload(responses[4])
        assert is_err is False
        assert audit_payload["overview"]["structure_count"] == 25
        assert str(allowed_dir) not in json.dumps(audit_payload)

        is_err, denied_payload = _parse_tool_payload(responses[5])
        assert is_err is True
        assert denied_payload["code"] == "path_denied"

        is_err, bad_schema_payload = _parse_tool_payload(responses[6])
        assert is_err is False
        assert bad_schema_payload["valid"] is False
        assert any(
            issue["code"] == "unsupported-schema-version"
            for issue in bad_schema_payload["validation_issues"]["errors"]
        )

    def test_subprocess_lsp_content_length_framing_e2e(self, tmp_path: Path):
        stdin_bytes = b"".join(
            [
                _lsp_frame({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
                _lsp_frame({"jsonrpc": "2.0", "method": "notifications/initialized"}),
                _lsp_frame(
                    {
                        "jsonrpc": "2.0",
                        "id": 2,
                        "method": "tools/call",
                        "params": {"name": "list_cards", "arguments": {"cards": ["PerturbCard"]}},
                    }
                ),
            ]
        )
        proc = subprocess.run(
            [sys.executable, "-m", "NepTrainKit", "mcp", "--allow-root", str(tmp_path)],
            cwd=PROJECT_ROOT,
            env=_isolated_env(tmp_path),
            input=stdin_bytes,
            capture_output=True,
            timeout=60,
            check=False,
        )
        assert proc.returncode == 0, f"stderr:\n{proc.stderr.decode('utf-8', 'replace')}"
        stream = io.BytesIO(proc.stdout)
        msg1, framing1 = read_jsonrpc_message(stream)
        msg2, framing2 = read_jsonrpc_message(stream)
        assert read_jsonrpc_message(stream) is None
        assert framing1 == "lsp" and framing2 == "lsp"
        assert msg1["id"] == 1
        assert msg2["id"] == 2
        is_err, card_payload = _parse_tool_payload(msg2)
        assert is_err is False
        assert [c["card_class"] for c in card_payload["cards"]] == ["PerturbCard"]

    def test_nepkit_mcp_list_tools_subprocess_loads_zero_qt_ui_or_src_rc(self, tmp_path: Path):
        script = (
            "import io, json, sys\n"
            "from contextlib import redirect_stdout\n"
            "import NepTrainKit.__main__ as entry\n"
            "buf = io.StringIO()\n"
            "sys.argv = ['nepkit', 'mcp', '--list-tools']\n"
            "with redirect_stdout(buf):\n"
            "    try:\n"
            "        entry.main()\n"
            "    except SystemExit as exc:\n"
            "        exit_code = exc.code\n"
            "parsed = json.loads(buf.getvalue())\n"
            "report = {\n"
            "    'exit_code': exit_code,\n"
            "    'tool_names': [t['name'] for t in parsed['tools']],\n"
            "    'qtcore': 'PySide6.QtCore' in sys.modules,\n"
            "    'qtgui': 'PySide6.QtGui' in sys.modules,\n"
            "    'qtwidgets': 'PySide6.QtWidgets' in sys.modules,\n"
            "    'src_rc': 'NepTrainKit.src_rc' in sys.modules,\n"
            "    'ui': any(m == 'NepTrainKit.ui' or m.startswith('NepTrainKit.ui.') for m in sys.modules),\n"
            "}\n"
            "print(json.dumps(report))\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=PROJECT_ROOT,
            env=_isolated_env(tmp_path),
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
        report = json.loads(proc.stdout.strip().splitlines()[-1])
        assert report["exit_code"] == 0
        assert tuple(report["tool_names"]) == EXPECTED_TOOLS
        assert report["qtcore"] is False
        assert report["qtgui"] is False
        assert report["qtwidgets"] is False
        assert report["src_rc"] is False
        assert report["ui"] is False

    def test_all_five_mcp_tools_in_isolated_subprocess_load_zero_qt_ui_or_src_rc(
        self, tmp_path: Path
    ):
        lib_dir, meta = _build_populated_validation_library(tmp_path)
        ds_copy = tmp_path / "train.xyz"
        model_copy = tmp_path / "nep.txt"
        shutil.copy2(TRAIN_XYZ, ds_copy)
        shutil.copy2(NEP_TXT, model_copy)

        script = (
            "import json, sys\n"
            "from NepTrainKit.mcp_server import MCPServer\n"
            "root, ds_path, model_path, lib_path, suite_name = sys.argv[1:6]\n"
            "srv = MCPServer(allow_roots=[root])\n"
            "r1 = srv.call_tool('audit_dataset', {'dataset_path': ds_path, 'model_path': model_path, 'include_phase': False, 'include_magnetism': False})\n"
            "r2 = srv.call_tool('list_cards', {'cards': ['SuperCellCard']})\n"
            "r3 = srv.call_tool('validate_workflow', {'workflow': {'workflow_schema': 2, 'cards': [{'class': 'SuperCellCard', 'check_state': True, 'params': {}}]}})\n"
            "r5 = srv.call_tool('validation_scorecard', {'library_path': lib_path, 'suite': suite_name})\n"
            "r6 = srv.call_tool('inspect_seed_structures', {'path': ds_path, 'max_frames': 2})\n"
            "r7 = srv.call_tool('dry_run_workflow', {'workflow': {'workflow_schema': 2, 'cards': [{'class': 'SuperCellCard', 'check_state': True, 'params': {'mode': 'scale', 'output_mode': 'single', 'super_scale': [2, 1, 1]}}]}, 'seed_path': ds_path})\n"
            "qtcore_before_filter = 'PySide6.QtCore' in sys.modules\n"
            "r4 = srv.call_tool('build_workflow_prompt_pack', {'goal': 'PbTe EOS', 'audit_summary': r1['structuredContent'], 'max_cards': 6})\n"
            "report = {\n"
            "    'errors': [r['isError'] for r in (r1, r2, r3, r4, r5, r6, r7)],\n"
            "    'valid_wf': r3['structuredContent']['valid'],\n"
            "    'scorecard_rows': len(r5['structuredContent']['rows']),\n"
            "    'seed_frames': r6['structuredContent']['frame_count'],\n"
            "    'dry_run_ok': r7['structuredContent']['ok'],\n"
            "    'qtcore_before_filter': qtcore_before_filter,\n"
            "    'qtgui': 'PySide6.QtGui' in sys.modules,\n"
            "    'qtwidgets': 'PySide6.QtWidgets' in sys.modules,\n"
            "    'src_rc': 'NepTrainKit.src_rc' in sys.modules,\n"
            "    'ui': any(m == 'NepTrainKit.ui' or m.startswith('NepTrainKit.ui.') for m in sys.modules),\n"
            "}\n"
            "print(json.dumps(report))\n"
        )
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                script,
                str(tmp_path),
                str(ds_copy),
                str(model_copy),
                str(lib_dir),
                meta["suite_name"],
            ],
            cwd=PROJECT_ROOT,
            env=_isolated_env(tmp_path),
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
        report = json.loads(proc.stdout.strip().splitlines()[-1])
        assert report["errors"] == [False, False, False, False, False, False, False]
        assert report["valid_wf"] is True
        assert report["scorecard_rows"] == 2
        assert report["seed_frames"] == 25
        assert report["dry_run_ok"] is True
        assert report["qtcore_before_filter"] is False
        assert report["qtgui"] is False
        assert report["qtwidgets"] is False
        assert report["src_rc"] is False
        assert report["ui"] is False
