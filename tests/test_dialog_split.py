"""Regression tests for splitting ui/widgets/dialog.py into dialogs/*."""

from __future__ import annotations

import ast
import builtins
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication, QWidget

import NepTrainKit.ui.widgets.dialog as dialog_facade
import NepTrainKit.ui.widgets.dialogs as dialogs_pkg
from NepTrainKit.ui.widgets.dialogs import (
    common as common_dialogs,
    dataset_tools as dataset_dialogs,
    project_dialogs,
    training_overlay as training_overlay_module,
)

ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = ROOT / "src"
DIALOG_FACADE_PATH = SRC_ROOT / "NepTrainKit" / "ui" / "widgets" / "dialog.py"

EXPECTED_DOMAIN_CLASSES: dict[str, tuple[object, tuple[str, ...]]] = {
    "common": (
        common_dialogs,
        (
            "GetIntMessageBox",
            "GetFloatMessageBox",
            "ExportFormatMessageBox",
            "GetStrMessageBox",
            "ProgressDialog",
        ),
    ),
    "dataset_tools": (
        dataset_dialogs,
        (
            "SparseMessageBox",
            "IndexSelectMessageBox",
            "RangeSelectMessageBox",
            "LatticeRangeSelectMessageBox",
            "ArrowMessageBox",
            "InputInfoMessageBox",
            "EditInfoMessageBox",
            "RenameTagMessageBox",
            "ShiftEnergyDialogValues",
            "ShiftEnergyMessageBox",
            "DFTD3MessageBox",
        ),
    ),
    "project_dialogs": (
        project_dialogs,
        (
            "ProjectInfoMessageBox",
            "ModelInfoMessageBox",
            "AdvancedModelSearchDialog",
            "TagEditDialog",
            "TagManageDialog",
        ),
    ),
    "training_overlay": (
        training_overlay_module,
        (
            "_TrainingOverlayResultData",
            "TrainingOverlayDialog",
        ),
    ),
}

EXPECTED_EXTRA_EXPORTS = (
    "DistributionExplorerWidget",
    "DistributionInspectorMessageBox",
    "PeriodicTableDialog",
    "FramelessDialog",
    "_optional_float",
)


def _ensure_qapp() -> QApplication:
    return QApplication.instance() or QApplication([])


def test_dialog_facade_is_thin_and_defines_no_classes():
    source = DIALOG_FACADE_PATH.read_text(encoding="utf-8")
    lines = source.splitlines()
    assert len(lines) < 80, f"Expected thin re-export facade (< 80 lines), got {len(lines)}"
    assert len(lines) < 120

    tree = ast.parse(source, filename=str(DIALOG_FACADE_PATH))
    class_defs = [node.name for node in tree.body if isinstance(node, ast.ClassDef)]
    func_defs = [node.name for node in tree.body if isinstance(node, ast.FunctionDef)]
    assert class_defs == []
    assert func_defs == []


def test_all_23_dialog_classes_reexported_with_unchanged_names():
    seen: list[str] = []
    for _domain, (submodule, names) in EXPECTED_DOMAIN_CLASSES.items():
        for name in names:
            seen.append(name)
            cls_from_sub = getattr(submodule, name)
            cls_from_pkg = getattr(dialogs_pkg, name)
            cls_from_facade = getattr(dialog_facade, name)

            assert isinstance(cls_from_sub, type)
            assert cls_from_sub is cls_from_pkg
            assert cls_from_sub is cls_from_facade
            assert cls_from_sub.__name__ == name
            assert name in dialog_facade.__all__
            assert name in dialogs_pkg.__all__

    assert len(seen) == 23
    assert len(set(seen)) == 23

    for extra_name in EXPECTED_EXTRA_EXPORTS:
        assert hasattr(dialog_facade, extra_name)
        assert extra_name in dialog_facade.__all__


def test_training_overlay_vispy_mode_never_imports_pyqtgraph(monkeypatch):
    _ensure_qapp()

    real_import = builtins.__import__
    blocked_calls: list[str] = []

    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "pyqtgraph" or name.startswith("pyqtgraph."):
            blocked_calls.append(name)
            raise AssertionError(f"Unexpected pyqtgraph import in VisPy mode: {name}")
        return real_import(name, globals, locals, fromlist, level)

    fake_vispy_axis = SimpleNamespace(
        view=SimpleNamespace(camera=SimpleNamespace(interactive=False)),
    )
    fake_canvas = SimpleNamespace(
        tool_bar=None,
        axes_list=[fake_vispy_axis],
        set_nep_result_data=MagicMock(),
        init_axes=MagicMock(),
        plot_nep_result=MagicMock(),
        apply_overlay_groups=MagicMock(),
    )
    host_widget = QWidget()
    pca_data = {
        "training_pca": np.array([[0.0, 0.0]], dtype=np.float32),
        "current_pca": np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
        "selected_current_indices": np.array([0], dtype=np.int32),
    }

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    monkeypatch.setattr(
        training_overlay_module,
        "create_result_canvas",
        lambda canvas_type, parent=None: (fake_canvas, False),
    )
    monkeypatch.setattr(
        training_overlay_module,
        "resolve_canvas_host_widget",
        lambda _canvas: host_widget,
    )

    dlg = training_overlay_module.TrainingOverlayDialog(
        parent=None,
        pca_data=pca_data,
        canvas_type="vispy",
    )
    try:
        assert blocked_calls == []
        assert dlg._RawAxis is None
        assert dlg._is_pyqtgraph_canvas() is False
        fake_canvas.init_axes.assert_called_once_with(1)
        fake_canvas.plot_nep_result.assert_called_once()
        assert fake_vispy_axis.view.camera.interactive is True
    finally:
        dlg.close()
        dlg.deleteLater()


def test_training_overlay_vispy_subprocess_does_not_load_pyqtgraph(tmp_path):
    script = """
import json
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock
import numpy as np
from PySide6.QtWidgets import QApplication, QWidget

import NepTrainKit.ui.widgets.dialog as dialog_mod
import NepTrainKit.ui.widgets.dialogs.training_overlay as overlay_mod

app = QApplication.instance() or QApplication([])
fake_canvas = SimpleNamespace(
    tool_bar=None,
    axes_list=[SimpleNamespace(view=SimpleNamespace(camera=SimpleNamespace(interactive=False)))],
    set_nep_result_data=MagicMock(),
    init_axes=MagicMock(),
    plot_nep_result=MagicMock(),
    apply_overlay_groups=MagicMock(),
)
host = QWidget()
overlay_mod.create_result_canvas = lambda canvas_type, parent=None: (fake_canvas, False)
overlay_mod.resolve_canvas_host_widget = lambda _canvas: host

dlg = dialog_mod.TrainingOverlayDialog(
    parent=None,
    pca_data={
        "training_pca": np.array([[0.0, 0.0]], dtype=np.float32),
        "current_pca": np.array([[1.0, 1.0]], dtype=np.float32),
        "selected_current_indices": np.array([0], dtype=np.int32),
    },
    canvas_type="vispy",
)
payload = {
    "pyqtgraph_loaded": any(m == "pyqtgraph" or m.startswith("pyqtgraph.") for m in sys.modules),
    "raw_axis_created": dlg._RawAxis is not None,
}
dlg.close()
print(json.dumps(payload))
"""
    env = os.environ.copy()
    env.update(
        {
            "PYTHONPATH": str(SRC_ROOT),
            "QT_QPA_PLATFORM": "offscreen",
            "HOME": str(tmp_path / "home"),
            "XDG_CONFIG_HOME": str(tmp_path / "config"),
            "LOCALAPPDATA": str(tmp_path / "localappdata"),
            "NEPTRAINKIT_LIBRARY": str(tmp_path / "library"),
            "NEPTRAINKIT_RUNTIME_ROOT": str(tmp_path / "runtime"),
        }
    )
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
    assert payload["pyqtgraph_loaded"] is False
    assert payload["raw_axis_created"] is False


def test_training_overlay_pyqtgraph_canvas_lazily_applies_raw_axes():
    _ensure_qapp()
    pg = importlib.import_module("pyqtgraph")
    from NepTrainKit.ui.canvas.pyqtgraph import PyqtgraphCanvas

    pca_data = {
        "training_pca": np.array([[0.0, 0.0]], dtype=np.float32),
        "current_pca": np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
        "selected_current_indices": np.array([1], dtype=np.int32),
    }

    dlg = training_overlay_module.TrainingOverlayDialog(
        parent=None,
        pca_data=pca_data,
        canvas_type="pyqtgraph",
    )
    try:
        assert isinstance(dlg._canvas, PyqtgraphCanvas)
        assert dlg._is_pyqtgraph_canvas() is True
        assert dlg._RawAxis is not None
        assert issubclass(dlg._RawAxis, pg.AxisItem)
        assert len(dlg._canvas.axes_list) == 1
        plot = dlg._canvas.axes_list[0]
        assert isinstance(plot.getAxis("bottom"), dlg._RawAxis)
        assert isinstance(plot.getAxis("left"), dlg._RawAxis)
    finally:
        dlg.close()
        dlg.deleteLater()


def test_training_overlay_vispy_fallback_to_pyqtgraph_applies_raw_axes(monkeypatch):
    _ensure_qapp()
    pg = importlib.import_module("pyqtgraph")
    from NepTrainKit.ui.canvas.pyqtgraph import PyqtgraphCanvas

    monkeypatch.setattr(
        training_overlay_module,
        "create_result_canvas",
        lambda _canvas_type, parent=None: (PyqtgraphCanvas(parent), True),
    )
    pca_data = {
        "training_pca": np.array([[0.0, 0.0]], dtype=np.float32),
        "current_pca": np.array([[1.0, 2.0]], dtype=np.float32),
        "selected_current_indices": np.array([0], dtype=np.int32),
    }

    dlg = training_overlay_module.TrainingOverlayDialog(
        parent=None,
        pca_data=pca_data,
        canvas_type="vispy",
    )
    try:
        assert dlg._canvas_fallback_warned is True
        assert "fallback to pyqtgraph" in dlg._plot_hint_label.text().lower()
        assert dlg._is_pyqtgraph_canvas() is True
        assert dlg._RawAxis is not None
        assert issubclass(dlg._RawAxis, pg.AxisItem)
        plot = dlg._canvas.axes_list[0]
        assert isinstance(plot.getAxis("bottom"), dlg._RawAxis)
        assert isinstance(plot.getAxis("left"), dlg._RawAxis)
    finally:
        dlg.close()
        dlg.deleteLater()


def test_split_dialogs_preserve_qt_i18n_translation_contexts(monkeypatch):
    from NepTrainKit import i18n

    app = _ensure_qapp()
    parent = QWidget()
    parent.resize(800, 600)
    fake_canvas = SimpleNamespace(tool_bar=None)
    host = QWidget()
    monkeypatch.setattr(
        training_overlay_module,
        "create_result_canvas",
        lambda _canvas_type, parent=None: (fake_canvas, False),
    )
    monkeypatch.setattr(
        training_overlay_module,
        "resolve_canvas_host_widget",
        lambda _canvas: host,
    )

    i18n.install_translator(app, "zh_CN")
    try:
        export_box = common_dialogs.ExportFormatMessageBox(parent)
        sparse_box = dataset_dialogs.SparseMessageBox(parent)
        project_box = project_dialogs.ProjectInfoMessageBox(parent)
        overlay_dlg = training_overlay_module.TrainingOverlayDialog(parent, pca_data={}, canvas_type="vispy")
        try:
            assert export_box.tr("Choose export format") != "Choose export format"
            assert sparse_box.tr("Selection strategy") != "Selection strategy"
            assert project_box.tr("Project name") != "Project name"
            assert overlay_dlg.tr("Training overlay") != "Training overlay"
        finally:
            export_box.close()
            export_box.deleteLater()
            sparse_box.close()
            sparse_box.deleteLater()
            project_box.close()
            project_box.deleteLater()
            overlay_dlg.close()
            overlay_dlg.deleteLater()
    finally:
        i18n.install_translator(app, "en_US")
        parent.close()
        parent.deleteLater()
