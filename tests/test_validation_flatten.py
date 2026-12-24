"""Tests verifying flattened ValidationWorkspace inheritance, composition, and i18n."""

from __future__ import annotations

import ast
from pathlib import Path
from unittest.mock import patch

from PySide6.QtWidgets import QApplication, QWidget
from qfluentwidgets import ComboBox

from NepTrainKit import i18n
from NepTrainKit.ui.views.model_library import ModelLibraryWidget
from NepTrainKit.ui.views.validation_controller import ValidationController
from NepTrainKit.ui.views.validation_detail_panel import RunDetailPanel
from NepTrainKit.ui.views.validation_state import ValidationWorkspaceState
from NepTrainKit.ui.views.validation_workspace import ValidationWorkspace
from test_validation_ui import _wait_until
from test_validation_ui import make_service as make_service
from test_validation_ui import scored as scored

ROOT = Path(__file__).resolve().parents[1]
VIEWS_ROOT = ROOT / "src" / "NepTrainKit" / "ui" / "views"


def _imported_modules(file_path: Path) -> list[str]:
    tree = ast.parse(file_path.read_text(encoding="utf-8-sig"), filename=str(file_path))
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)
    return imported


def test_validation_workspace_is_flattened_and_composes_controller():
    assert not issubclass(ValidationWorkspace, ModelLibraryWidget)
    assert ValidationWorkspace.__bases__ == (QWidget,)
    assert ModelLibraryWidget.__bases__ == (QWidget,)

    workspace_imports = _imported_modules(VIEWS_ROOT / "validation_workspace.py")
    assert all(
        not name.endswith(".model_library") and name != "model_library"
        for name in workspace_imports
    ), f"validation_workspace.py must not import model_library: {workspace_imports}"

    controller_imports = _imported_modules(VIEWS_ROOT / "validation_controller.py")
    forbidden = [
        name
        for name in controller_imports
        if name == "pyqtgraph"
        or name.startswith("pyqtgraph.")
        or name.endswith((".model_library", ".validation_workspace"))
    ]
    assert forbidden == [], f"validation_controller.py has forbidden imports: {forbidden}"


def test_flattened_workspace_lifecycle_without_hidden_model_library_controls(scored):
    w = ValidationWorkspace(service=scored.service)
    w.resize(1180, 780)
    try:
        # Composition invariants
        assert isinstance(w.state, ValidationWorkspaceState)
        assert isinstance(w.controller, ValidationController)
        assert isinstance(w.detail, RunDetailPanel)

        # No hidden legacy ModelLibraryWidget selector/layout widgets exist
        assert w.controls_panel.findChildren(ComboBox) == []
        assert not hasattr(w, "all_groups_button")
        assert not hasattr(w, "baseline_button")
        assert not hasattr(w, "baseline_label")
        assert not hasattr(w, "tolerance_label")
        assert not hasattr(w, "scope_hint")
        assert not hasattr(w, "controls_row")
        assert not isinstance(w.model_combo, QWidget)
        assert not isinstance(w.scope_combo, QWidget)
        assert not isinstance(w.property_combo, QWidget)
        assert not isinstance(w.curves_button, QWidget)

        # 1. Refresh suite
        w.refresh(scored.suite["id"], scored.new["id"])
        w.show()
        QApplication.processEvents()
        assert w.current_suite_id() == scored.suite["id"]
        assert w.state.current_model_id == scored.new["id"]
        assert w.state.baseline_model_id == scored.old["id"]
        assert len(w._items) == 2

        # 2. Switch models (via card/picker role logic and proxy)
        w.model_combo.setCurrentIndex(w.model_combo.findData(scored.fresh["id"]))
        assert w.state.current_model_id == scored.fresh["id"]
        assert w.current_model_row()["model_id"] == scored.fresh["id"]
        assert scored.fresh["id"] in w.cards

        # 3. Set baseline without relying on legacy baseline_button
        w._choose_model_role(scored.new["id"], "baseline", reveal=False)
        assert scored.service.get_suite(scored.suite["id"])["baseline_model_id"] == scored.new["id"]
        assert w.state.baseline_model_id == scored.new["id"]

        # 4. Check item & trigger background validation run
        w.checked_ids = {scored.eos["id"]}
        w._update_run_scope()
        assert w.run_selected_button.isEnabled()
        with patch.object(scored.service, "evaluate", wraps=scored.service.evaluate) as evaluate:
            task = w.run_selected()
            assert task is not None
            assert _wait_until(lambda: w._run_task is None)
            assert {call.args[1] for call in evaluate.call_args_list} == {scored.eos["id"]}
            assert scored.fresh["id"] in {call.args[0] for call in evaluate.call_args_list}
        assert "Finished" in w.run_summary.text()

        # 5. Open item & render detail panel
        w.open_item(scored.eos["id"])
        QApplication.processEvents()
        assert w.pages.currentWidget() is w.result_page
        assert w.detail.isVisible()
        assert w.state.focused_reference_id == scored.eos["id"]
        assert len(w.detail.eos_plots) == 1
        assert len(w.detail.eos_plots[0].listDataItems()) >= 2
    finally:
        w.close()
        w.deleteLater()


def test_flattened_workspace_and_controller_preserve_dual_context_chinese_i18n(scored):
    app = QApplication.instance() or QApplication([])
    i18n.install_translator(app, "zh_CN")
    w = None
    lib = None
    try:
        w = ValidationWorkspace(service=scored.service)
        w.refresh(scored.suite["id"], scored.new["id"])

        # Direct ValidationWorkspace context strings
        assert w.tr("Overview") == "套件总览"
        assert w.tr("Validation suites") == "验证套件"
        assert w.tr("Evaluate checked items") == "评估勾选项"
        assert w.tr("Add models") == "添加势"
        assert w.tr("Residual") == "残差"
        assert w.tr("Overlay groups") == "合并"

        # Fallback to ModelLibraryWidget context via ValidationWorkspace.tr()
        assert w.tr("Validate selected models") == "验证所选势"
        assert w.tr("Import reference dataset") == "导入参考基准集"
        assert w.tr("Set baseline model") == "设为基准势版本"
        assert w.tr("Retry failed") == "重试失败项"
        assert w.tr("Stop validation") == "停止验证"
        assert w.tr("Save model version to project…") == "保存势版本到项目…"

        # Controller-owned shared actions rendered inside flattened ValidationWorkspace
        assert w.import_action.text() == "导入参考基准集"
        assert w.diagnostic_action.text() == "新建无参考诊断…"
        assert w.save_action.text() == "保存势版本到项目…"
        assert w.retry_button.text() == "重试失败项"
        assert w.run_current_action.text() == "仅验证当前势"
        assert w.recalculate_action.text() == "重新计算所选模型"
        assert w.star_action.text() == "收藏"
        w.toggle_star()
        assert w.star_action.text() == "取消收藏"
        assert w.run_selected_button.text() == "评估勾选项"

        # Sibling ModelLibraryWidget also gets exact Chinese labels via ValidationController
        lib = ModelLibraryWidget(service=scored.service)
        lib.refresh(scored.suite["id"], scored.new["id"])
        assert isinstance(lib.controller, ValidationController)
        assert lib.run_selected_button.text() == "验证所选势"
        assert lib.import_action.text() == "导入参考基准集"
        assert lib.baseline_button.accessibleName() == "设为基准势版本"
    finally:
        if w is not None:
            w.close()
            w.deleteLater()
        if lib is not None:
            lib.close()
            lib.deleteLater()
        i18n.install_translator(app, "en_US")


def test_validation_controller_tr_strings_exist_in_model_library_context():
    import xml.etree.ElementTree as ET

    ts_path = ROOT / "src" / "NepTrainKit" / "translations" / "neptrainkit_zh_CN.ts"
    ts_root = ET.parse(ts_path).getroot()
    ml_context = next(
        ctx for ctx in ts_root.findall("context") if ctx.findtext("name") == "ModelLibraryWidget"
    )
    translated = {
        msg.findtext("source"): (msg.findtext("translation") or "")
        for msg in ml_context.findall("message")
        if msg.find("translation") is None
        or msg.find("translation").get("type") not in ("vanished", "obsolete", "unfinished")
    }

    tree = ast.parse((VIEWS_ROOT / "validation_controller.py").read_text(encoding="utf-8-sig"))
    sources = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "_tr"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            sources.append(node.args[0].value)

    assert sources, "Expected _tr() calls in validation_controller.py"
    missing = [src for src in sources if not translated.get(src, "").strip()]
    assert missing == [], f"Missing ModelLibraryWidget zh_CN catalog entries: {missing}"
