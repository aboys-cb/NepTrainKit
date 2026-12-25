"""Architecture boundary ratchet tests for ``NepTrainKit.core``.

These guardrails keep the headless core package 100% free of UI and PySide6
dependencies (including ``PySide6.QtCore``), and verify in isolated
subprocesses that importing headless core/CLI/MCP modules never pulls in
``PySide6.QtCore``, ``PySide6.QtGui``, ``PySide6.QtWidgets``, or
``NepTrainKit.src_rc``.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = ROOT / "src"
PACKAGE_ROOT = SRC_ROOT / "NepTrainKit"
CORE_ROOT = PACKAGE_ROOT / "core"

FORBIDDEN_IMPORT_PREFIXES = (
    "NepTrainKit.ui",
    "qfluentwidgets",
    "PySide6.QtGui",
    "PySide6.QtWidgets",
)

# Zero PySide6 imports are allowed anywhere in NepTrainKit.core.
ALLOWED_CORE_QTCORE_FILES = frozenset()

HEADLESS_IMPORT_TARGETS = (
    "NepTrainKit.core.types",
    "NepTrainKit.core.structure",
    "NepTrainKit.core.audit.engine",
    "NepTrainKit.core.validation.cli",
    "NepTrainKit.core.workflow",
    "NepTrainKit.core.io.base",
    "NepTrainKit.core.io.nep",
    "NepTrainKit.mcp_server",
)


def _module_package_parts(file_path: Path) -> list[str]:
    rel = file_path.relative_to(SRC_ROOT).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        return parts[:-1]
    return parts[:-1]


def _resolve_relative_module(file_path: Path, level: int, module: str | None) -> str:
    pkg_parts = _module_package_parts(file_path)
    ascend = level - 1
    base = pkg_parts[: len(pkg_parts) - ascend] if ascend > 0 else pkg_parts
    if module:
        return ".".join([*base, module])
    return ".".join(base)


def _matches_prefix(target: str, prefix: str) -> bool:
    return target == prefix or target.startswith(prefix + ".")


def _collect_imported_targets(file_path: Path) -> list[tuple[int, str]]:
    """Return ``(lineno, dotted_target)`` pairs for all static imports in a file."""
    source = file_path.read_text(encoding="utf-8-sig")
    tree = ast.parse(source, filename=str(file_path))
    targets: list[tuple[int, str]] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                targets.append((node.lineno, alias.name))
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                resolved = _resolve_relative_module(file_path, node.level, node.module)
            else:
                resolved = node.module or ""
            if resolved:
                targets.append((node.lineno, resolved))
            for alias in node.names:
                if alias.name == "*":
                    continue
                dotted = f"{resolved}.{alias.name}" if resolved else alias.name
                targets.append((node.lineno, dotted))
        elif isinstance(node, ast.Call):
            func = node.func
            call_name = None
            if isinstance(func, ast.Name) and func.id == "__import__":
                call_name = "__import__"
            elif isinstance(func, ast.Attribute) and func.attr == "import_module":
                call_name = "import_module"
            if call_name and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                raw_name = node.args[0].value
                if raw_name.startswith("."):
                    leading_dots = len(raw_name) - len(raw_name.lstrip("."))
                    resolved = _resolve_relative_module(
                        file_path, leading_dots, raw_name[leading_dots:] or None
                    )
                    targets.append((node.lineno, resolved))
                else:
                    targets.append((node.lineno, raw_name))

    return targets


def _isolated_env(tmp_path: Path) -> dict[str, str]:
    env = os.environ.copy()
    env.update(
        {
            "PYTHONPATH": str(SRC_ROOT),
            "HOME": str(tmp_path / "home"),
            "XDG_CONFIG_HOME": str(tmp_path / "config"),
            "LOCALAPPDATA": str(tmp_path / "localappdata"),
            "NEPTRAINKIT_LIBRARY": str(tmp_path / "library"),
            "NEPTRAINKIT_RUNTIME_ROOT": str(tmp_path / "runtime"),
        }
    )
    return env


def test_core_has_no_forbidden_ui_or_qt_gui_imports():
    violations: list[str] = []
    for py_file in sorted(CORE_ROOT.rglob("*.py")):
        rel = py_file.relative_to(PACKAGE_ROOT).as_posix()
        for lineno, target in _collect_imported_targets(py_file):
            for prefix in FORBIDDEN_IMPORT_PREFIXES:
                if _matches_prefix(target, prefix):
                    violations.append(f"{rel}:{lineno}: forbidden import '{target}'")
                    break

    assert not violations, "Forbidden UI/QtGui/QtWidgets imports in core/:\n" + "\n".join(violations)


def test_core_types_has_no_pyside6_imports():
    types_path = CORE_ROOT / "types.py"
    pyside_imports = [
        f"core/types.py:{lineno}: '{target}'"
        for lineno, target in _collect_imported_targets(types_path)
        if _matches_prefix(target, "PySide6")
    ]
    assert not pyside_imports, "core/types.py must remain pure Python:\n" + "\n".join(pyside_imports)


def test_core_pyside6_qtcore_allowlist_ratchet():
    qtcore_files: set[str] = set()
    disallowed_pyside_imports: list[str] = []

    for py_file in sorted(CORE_ROOT.rglob("*.py")):
        rel = py_file.relative_to(PACKAGE_ROOT).as_posix()
        for lineno, target in _collect_imported_targets(py_file):
            if not _matches_prefix(target, "PySide6"):
                continue
            if _matches_prefix(target, "PySide6.QtCore"):
                qtcore_files.add(rel)
            elif target != "PySide6":
                disallowed_pyside_imports.append(
                    f"{rel}:{lineno}: disallowed PySide6 import '{target}'"
                )
            else:
                # Bare ``import PySide6`` or ``from PySide6 import ...`` is only
                # permitted inside the frozen QtCore allowlist.
                qtcore_files.add(rel)

    assert not disallowed_pyside_imports, (
        "Non-QtCore PySide6 imports in core/:\n" + "\n".join(disallowed_pyside_imports)
    )
    unexpected = sorted(qtcore_files - ALLOWED_CORE_QTCORE_FILES)
    assert not unexpected, (
        "New PySide6.QtCore import(s) added outside frozen allowlist "
        f"{sorted(ALLOWED_CORE_QTCORE_FILES)}: {unexpected}"
    )


@pytest.mark.parametrize("module_name", HEADLESS_IMPORT_TARGETS)
def test_headless_core_imports_do_not_load_qt_gui_or_src_rc(module_name: str, tmp_path: Path):
    script = (
        "import importlib, json, sys\n"
        f"importlib.import_module({module_name!r})\n"
        "payload = {\n"
        "    'qtcore': 'PySide6.QtCore' in sys.modules,\n"
        "    'qtgui': 'PySide6.QtGui' in sys.modules,\n"
        "    'qtwidgets': 'PySide6.QtWidgets' in sys.modules,\n"
        "    'src_rc': 'NepTrainKit.src_rc' in sys.modules,\n"
        "    'ui': any(m == 'NepTrainKit.ui' or m.startswith('NepTrainKit.ui.') for m in sys.modules),\n"
        "}\n"
        "print(json.dumps(payload))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        env=_isolated_env(tmp_path),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert result.returncode == 0, (
        f"Failed importing {module_name} in isolated subprocess:\n"
        f"stderr:\n{result.stderr}\nstdout:\n{result.stdout}"
    )
    payload = json.loads(result.stdout.strip().splitlines()[-1])
    assert payload["qtcore"] is False, f"{module_name} unexpectedly loaded PySide6.QtCore"
    assert payload["qtgui"] is False, f"{module_name} unexpectedly loaded PySide6.QtGui"
    assert payload["qtwidgets"] is False, f"{module_name} unexpectedly loaded PySide6.QtWidgets"
    assert payload["src_rc"] is False, f"{module_name} unexpectedly loaded NepTrainKit.src_rc"
    assert payload["ui"] is False, f"{module_name} unexpectedly loaded NepTrainKit.ui"


def test_ui_import_loads_qt_resources_on_demand(tmp_path: Path):
    if not (PACKAGE_ROOT / "src_rc.py").is_file():
        pytest.skip("src_rc.py has not been generated in this checkout")

    script = (
        "import json, sys\n"
        "import NepTrainKit.ui\n"
        "from PySide6.QtCore import QFile\n"
        "payload = {\n"
        "    'src_rc': 'NepTrainKit.src_rc' in sys.modules,\n"
        "    'logo_exists': QFile.exists(':/images/src/images/logo.png'),\n"
        "    'theme_exists': QFile.exists(':/theme/src/qss/theme.qss'),\n"
        "}\n"
        "print(json.dumps(payload))\n"
    )
    env = _isolated_env(tmp_path)
    env["QT_QPA_PLATFORM"] = "offscreen"
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert result.returncode == 0, f"stderr:\n{result.stderr}\nstdout:\n{result.stdout}"
    payload = json.loads(result.stdout.strip().splitlines()[-1])
    assert payload["src_rc"] is True
    assert payload["logo_exists"] is True
    assert payload["theme_exists"] is True
