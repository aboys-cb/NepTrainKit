from __future__ import annotations

import ast
import importlib.util
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11
    import tomli as tomllib

from PySide6.QtCore import QCoreApplication
from PySide6.QtWidgets import QApplication, QWidget
from qfluentwidgets import StateToolTip
import pytest

from NepTrainKit import i18n
from NepTrainKit.ui import update
from NepTrainKit.ui.pages.show_nep import _LoadCompletionRelay
from NepTrainKit.core.cards.errors import CardOperationError
from NepTrainKit.ui.messages import (
    _RUNTIME_EXCEPTION_REPLACEMENTS,
    _RUNTIME_PREFIX_REPLACEMENTS,
    _RUNTIME_TEXT_REPLACEMENTS,
    translate_runtime_message,
)

_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "tools" / "update_translations.py"
_SCRIPT_SPEC = importlib.util.spec_from_file_location("update_translations", _SCRIPT_PATH)
assert _SCRIPT_SPEC and _SCRIPT_SPEC.loader
update_translations = importlib.util.module_from_spec(_SCRIPT_SPEC)
sys.modules.setdefault("update_translations", update_translations)
_SCRIPT_SPEC.loader.exec_module(update_translations)


@pytest.fixture(autouse=True)
def _restore_application_language_after_test():
    """Keep translator state from leaking into unrelated Qt test modules."""
    app = QApplication.instance()
    if app is not None:
        i18n.install_translator(app, "en_US")
    yield
    app = QApplication.instance()
    if app is not None:
        i18n.install_translator(app, "en_US")


def test_documentation_urls_follow_the_resolved_ui_language():
    page = "module/make-dataset-cards/cards/super-cell-card.html"

    assert i18n.localized_docs_url(page, "en_US") == (
        "https://neptrainkit.readthedocs.io/en/latest/" + page
    )
    assert i18n.localized_docs_url(page, "zh_CN") == (
        "https://neptrainkit.readthedocs.io/zh_CN/latest/" + page
    )
    assert i18n.localized_docs_url(
        "https://neptrainkit.readthedocs.io/en/latest/" + page,
        "zh_CN",
    ) == "https://neptrainkit.readthedocs.io/zh_CN/latest/" + page
    assert i18n.localized_docs_url("https://example.com/card.html", "zh_CN") == (
        "https://example.com/card.html"
    )

    app = QApplication.instance() or QApplication([])
    i18n.install_translator(app, "zh_CN")
    from NepTrainKit.ui.views._card.super_cell_card import SuperCellCard

    assert SuperCellCard().get_online_doc_url() == (
        "https://neptrainkit.readthedocs.io/zh_CN/latest/" + page
    )
_MAKE_DATA_PATH = Path(__file__).resolve().parents[1] / "src" / "NepTrainKit" / "ui" / "pages" / "makedata.py"
_SHOW_NEP_PATH = Path(__file__).resolve().parents[1] / "src" / "NepTrainKit" / "ui" / "pages" / "show_nep.py"
_UPDATE_PATH = Path(__file__).resolve().parents[1] / "src" / "NepTrainKit" / "ui" / "update.py"
_ZH_TS_PATH = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "NepTrainKit"
    / "translations"
    / "neptrainkit_zh_CN.ts"
)

_TASK5_MAKE_DATA_MARKERS = (
    'self.tr("Please choose the structure files")',
    '"Only .xyz, .extxyz, .vasp, .cif, POSCAR, CONTCAR, or JSON files are supported for import."',
    'self.tr("Folder for Custom Cards")',
    'self.tr("success load {count} structures.")',
    'self.tr("Success load {count} structures.")',
    'self.tr("Cards are still running. Please wait for the current run to finish.")',
    'self.tr("Please import the structure file first. You can drag it in directly or import it from the upper left corner!")',
    'self.tr("No card selected. Please select a card in the workspace.")',
    'self.tr("Training structures generated.")',
    'self.tr("no card")',
    'self.tr("No cards in workspace.")',
    'self.tr("Card configuration exported successfully.")',
    'self.tr("Card configuration JSON copied to clipboard.")',
    'self.tr("Clipboard does not contain card JSON.")',
    'self.tr("Invalid card configuration file: {error}")',
    'self.tr("Failed to load {name}: {error}")',
    'self.tr("Added {count} card configuration(s).")',
)

_TASK5_SHOW_NEP_MARKERS = (
    'self.tr("Open File…")',
    'self.tr("Open Folder…")',
    'self.tr("Export All…")',
    'self.tr("Export Selected ({selected})…")',
    'self.tr("Export Removed ({removed})…")',
    'self.tr("Export Active ({active})…")',
    'self.tr("Original index")',
    'self.tr("/ {count:,} frames")',
    'self.tr("Current file: {file_name}")',
    'self.tr("NEP data has not been loaded yet!")',
    'self.tr("No active structures to export.")',
    'self.tr("Please select some structures first!")',
    'self.tr("No removed structures to export.")',
    'self.tr("File exported to: {save_file_path}")',
    'self.tr("Arrow overlay is unavailable for current structure canvas backend.")',
    'self.tr("No vector data available")',
    'self.tr("No bad structures tagged.")',
    'self.tr("Failed to delete rejected structures.")',
    'self.tr("Confirm")',
    'self.tr("A working directory already exists. Loading a new directory will erase the previous results.\\nDo you want to load the new working path?")',
    'self.tr("This will delete {count} structures marked as bad.\\nDo you want to continue?")',
    'self.tr("unsupported file format")',
    'self.tr("Please choose the data file")',
    'self.tr("Failed to switch NEP model")',
)

_FINAL_REVIEW_MAKE_DATA_MARKERS = (
    'self.tr("Export Card Config")',
    'self.tr("Import Card Config")',
    'self.tr("Paste Card JSON")',
    'self.tr("Load structure failed: {path}")',
)

_FINAL_REVIEW_UPDATE_MARKERS = (
    '_tr("Upgrade command: {command}")',
    '_tr("Pip Upgrade")',
)

_TASK5_TRANSLATIONS = {
    "MakeDataWidget": {
        "Only .xyz, .extxyz, .vasp, .cif, POSCAR, CONTCAR, or JSON files are supported for import.": "仅支持导入 .xyz、.extxyz、.vasp、.cif、POSCAR、CONTCAR 或 JSON 文件。",
        "Please choose the structure files": "请选择结构文件",
        "Structure files (*.xyz *.extxyz *.vasp *.cif POSCAR CONTCAR);;All files (*)": "结构文件 (*.xyz *.extxyz *.vasp *.cif POSCAR CONTCAR);;所有文件 (*)",
        "Folder for Custom Cards": "自定义卡片目录",
        "success load {count} structures.": "已成功加载 {count} 个结构。",
        "Success load {count} structures.": "已成功加载 {count} 个结构。",
        "Cards are still running. Please wait for the current run to finish.": "卡片仍在运行，请等待当前任务完成。",
        "Please import the structure file first. You can drag it in directly or import it from the upper left corner!": "请先导入结构文件。你可以直接拖入，或从左上角导入。",
        "No card selected. Please select a card in the workspace.": "尚未选择卡片，请先在工作区选择一个卡片。",
        "Training structures generated.": "训练结构已生成。",
        "Workflow completed with 0 output structures.": "工作流已完成，输出 0 个结构。",
        "no card": "没有卡片",
        "No cards in workspace.": "工作区中没有卡片。",
        "Card configuration exported successfully.": "卡片配置已导出。",
        "Card configuration JSON copied to clipboard.": "卡片配置 JSON 已复制到剪贴板。",
        "Clipboard does not contain card JSON.": "剪贴板中没有卡片 JSON。",
        "Invalid card configuration file: {error}": "卡片配置文件无效：{error}",
        "Failed to load {name}: {error}": "加载 {name} 失败：{error}",
        "Added {count} card configuration(s).": "已添加 {count} 个卡片配置。",
        "Export Card Config": "导出卡片配置",
        "Import Card Config": "导入卡片配置",
        "Paste Card JSON": "粘贴卡片 JSON",
        "Load structure failed: {path}": "加载结构失败：{path}",
    },
    "ShowNepWidget": {
        "Open File…": "打开文件…",
        "Open Folder…": "打开文件夹…",
        "Export All…": "导出全部…",
        "Export Selected ({selected})…": "导出已选择结构（{selected}）…",
        "Export Removed ({removed})…": "导出已移除结构（{removed}）…",
        "Export Active ({active})…": "导出当前保留结构（{active}）…",
        "Original index": "原始索引",
        "/ {count:,} frames": "/ {count:,} 帧",
        "Current file: {file_name}": "当前文件：{file_name}",
        "NEP data has not been loaded yet!": "尚未加载 NEP 数据！",
        "No active structures to export.": "没有可导出的保留结构。",
        "Please select some structures first!": "请先选择一些结构！",
        "No removed structures to export.": "没有可导出的已移除结构。",
        "File exported to: {save_file_path}": "文件已导出到：{save_file_path}",
        "Arrow overlay is unavailable for current structure canvas backend.": "当前结构绘图后端不支持箭头叠加。",
        "No vector data available": "没有可用的矢量数据",
        "No bad structures tagged.": "没有标记为异常的结构。",
        "Failed to delete rejected structures.": "删除已剔除结构失败。",
        "Confirm": "确认",
        "A working directory already exists. Loading a new directory will erase the previous results.\nDo you want to load the new working path?": "已有工作目录。加载新目录会清除之前的结果。\n仍要加载新的工作路径吗？",
        "This will delete {count} structures marked as bad.\nDo you want to continue?": "这将删除 {count} 个标记为异常的结构。\n要继续吗？",
        "unsupported file format": "不支持的文件格式",
        "Please choose the data file": "请选择数据文件",
        "Supported data files (*.xyz *.extxyz *.traj *.dump *.lammpstrj *.lammpstraj OUTCAR OUTCAR* XDATCAR XDATCAR*);;Advanced / experimental structure files (*.out *.log *.data *.cfg input.data);;All files (*)": "支持的数据文件 (*.xyz *.extxyz *.traj *.dump *.lammpstrj *.lammpstraj OUTCAR OUTCAR* XDATCAR XDATCAR*);;高级 / 实验性结构文件 (*.out *.log *.data *.cfg input.data);;所有文件 (*)",
        "Failed to switch NEP model": "切换 NEP 模型失败",
    },
    "StructureInfoWidget": {
        "Structure information": "结构信息",
        "Frame signals": "逐帧检查",
        "Strong evidence": "强证据",
        "Confirmed prototype": "已确认原型",
        "Mixed local structure": "混合局域结构",
        "Unresolved": "未解析",
        "Other / unresolved": "其他 / 未解析",
        "a-CNA local environments (FCC/HCP/BCC only)": "a-CNA 局域环境（仅 FCC/HCP/BCC）",
        "Structure-level phase evidence combines a-CNA with ordered-phase refinement.": "结构级相证据由 a-CNA 与有序相复核共同组成。",
        "Specific prototypes use separate geometry and species-ordering checks; a-CNA only reports FCC, HCP, and BCC local environments. A face-centered cubic Bravais lattice does not by itself make every site an FCC a-CNA environment.": "具体晶体原型使用独立的几何与物种有序检查；a-CNA 只报告 FCC、HCP 和 BCC 局域环境。面心立方布拉菲格子本身不代表每个原子位点都是 a-CNA 的 FCC 环境。",
        "Reference crystallography (ideal prototype): {pearson} · {space_group} (No. {number}) · {bravais}": "参考晶体学（理想原型）：{pearson} · {space_group}（No. {number}）· {bravais}",
        "Reference values describe the matched ideal prototype; the distorted snapshot may have lower instantaneous symmetry.": "参考值描述已匹配的理想原型；畸变后的当前快照可能具有更低的瞬时对称性。",
        "Face-centered cubic Bravais lattice": "面心立方布拉菲格子",
        "Body-centered cubic Bravais lattice": "体心立方布拉菲格子",
        "Primitive hexagonal Bravais lattice": "六方原始布拉菲格子",
        "Primitive cubic Bravais lattice; FCC-derived ordering": "简单立方布拉菲格子；FCC 衍生有序结构",
        "Primitive tetragonal Bravais lattice; FCC-derived ordering": "简单四方布拉菲格子；FCC 衍生有序结构",
        "Primitive cubic Bravais lattice; BCC-derived ordering": "简单立方布拉菲格子；BCC 衍生有序结构",
        "Face-centered cubic Bravais lattice; BCC-derived ordering": "面心立方布拉菲格子；BCC 衍生有序结构",
        "Diamond (A4)": "金刚石（A4）",
        "B1 (rock-salt)": "B1（岩盐）",
        "B3 (zinc blende)": "B3（闪锌矿）",
        "B4 (wurtzite)": "B4（纤锌矿）",
        "C1 (fluorite)": "C1（萤石）",
        "L2₁ (full-Heusler)": "L2₁（全赫斯勒）",
        "C1ᵦ (half-Heusler)": "C1ᵦ（半赫斯勒）",
        "Within threshold": "间距正常",
    },
    "TrainingSetAuditHost": {
        "Training Set Audit is open in a separate window": "训练集评估已在独立窗口中打开",
        "Locate window": "定位窗口",
        "Return to main window": "收回主窗口",
    },
    "TrainingSetAuditWindow": {
        "Training Set Audit — NepTrainKit": "训练集评估 — NepTrainKit",
    },
    "TrainingSetAuditWidget": {
        "Open in separate window": "在独立窗口中打开",
        "Return to main window": "收回主窗口",
        "Diamond (A4)": "金刚石（A4）",
        "B1 (rock-salt)": "B1（岩盐）",
        "B3 (zinc blende)": "B3（闪锌矿）",
        "B4 (wurtzite)": "B4（纤锌矿）",
        "C1 (fluorite)": "C1（萤石）",
        "L2₁ (full-Heusler)": "L2₁（全赫斯勒）",
        "C1ᵦ (half-Heusler)": "C1ᵦ（半赫斯勒）",
        " Confirmed prototypes: {values}.": " 已确认原型：{values}。",
    },
    "Update": {
        "Upgrade command: {command}": "升级命令：{command}",
        "Pip Upgrade": "Pip 升级",
    },
}


def test_normalize_language_accepts_only_supported_values():
    assert i18n.normalize_language("auto") == "auto"
    assert i18n.normalize_language("en_US") == "en_US"


def test_legacy_runtime_translation_table_is_frozen():
    replacement_count = sum(
        len(items)
        for items in (
            _RUNTIME_PREFIX_REPLACEMENTS,
            _RUNTIME_TEXT_REPLACEMENTS,
            _RUNTIME_EXCEPTION_REPLACEMENTS,
        )
    )
    assert replacement_count <= 258


def test_card_core_has_no_mixed_language_constant_runtime_errors():
    app = QApplication.instance() or QApplication([])
    i18n.install_translator(app, "zh_CN")
    cards_root = Path(__file__).resolve().parents[1] / "src" / "NepTrainKit" / "core" / "cards"
    english_markers = (
        " requires ",
        " must ",
        " at least ",
        " cannot ",
        " could not ",
        " invalid ",
        " unsupported ",
        " failed ",
        " needs ",
        " is empty",
    )
    failures = []
    for path in sorted(cards_root.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Raise) or not isinstance(node.exc, ast.Call):
                continue
            call = node.exc
            if not isinstance(call.func, ast.Name) or call.func.id not in {
                "ValueError",
                "RuntimeError",
            }:
                continue
            if not call.args or not isinstance(call.args[0], ast.Constant):
                continue
            source = call.args[0].value
            if not isinstance(source, str):
                continue
            translated = translate_runtime_message(source)
            if translated == source or any(
                marker in translated.lower() for marker in english_markers
            ):
                failures.append((path.name, node.lineno, source, translated))
    assert failures == []


def test_composition_gradient_and_internal_invariants_translate_fully():
    from NepTrainKit.core.cards.alloy import (
        CompositionGradientOperation,
        CompositionGradientParams,
    )

    app = QApplication.instance() or QApplication([])
    i18n.install_translator(app, "zh_CN")

    with pytest.raises(CardOperationError) as raised:
        CompositionGradientOperation.sampling_summary(
            CompositionGradientParams(elements="")
        )

    assert translate_runtime_message(raised.value) == "成分梯度至少需要两种元素。"
    assert translate_runtime_message(
        "Conditional Replace matched-site count changed during execution."
    ) == "条件替换执行期间，匹配位点数量发生了变化。"
    assert translate_runtime_message(
        "CellStrain output-count preview disagrees with generation."
    ) == "晶格应变的输出数量预览与实际生成结果不一致。"


def test_structured_card_error_formats_in_english():
    app = QApplication.instance() or QApplication([])
    i18n.install_translator(app, "en_US")
    error = CardOperationError(
        "perturb.sobol_dimension_limit",
        "Perturb: Sobol sampling supports at most {max_atoms} atoms; "
        "use Uniform sampling for larger structures.",
        max_atoms=7067,
    )

    assert translate_runtime_message(error) == (
        "Perturb: Sobol sampling supports at most 7067 atoms; "
        "use Uniform sampling for larger structures."
    )


def test_structured_card_error_uses_qt_catalog_in_chinese():
    app = QApplication.instance() or QApplication([])
    i18n.install_translator(app, "zh_CN")
    error = CardOperationError(
        "perturb.sobol_dimension_limit",
        "Perturb: Sobol sampling supports at most {max_atoms} atoms; "
        "use Uniform sampling for larger structures.",
        max_atoms=7067,
    )

    assert translate_runtime_message(error) == (
        "原子扰动：Sobol 采样最多支持 7067 个原子；"
        "更大的结构请使用 Uniform 采样。"
    )
    assert i18n.normalize_language("zh_CN") == "zh_CN"
    assert i18n.normalize_language("  zh_CN  ") == "zh_CN"
    assert i18n.normalize_language("zh") == "auto"
    assert i18n.normalize_language(None) == "auto"


def test_structured_card_error_translates_interpolated_field_name():
    app = QApplication.instance() or QApplication([])
    i18n.install_translator(app, "zh_CN")
    error = CardOperationError(
        "organic-bond-detection-radius-positive",
        "{field} must be positive.",
        field="Bond detection radius",
    )

    assert translate_runtime_message(error) == "成键检测半径必须为正数。"


def test_local_solvation_structured_errors_are_fully_chinese():
    app = QApplication.instance() or QApplication([])
    i18n.install_translator(app, "zh_CN")

    field_error = CardOperationError(
        "local-solvation-solvent-count-minimum",
        "{field} must be at least {minimum}.",
        field="Total solvent molecules per output",
        minimum=1,
    )
    mode_error = CardOperationError(
        "local-solvation-ion-water-requires-water",
        "Supported ion hydration requires a water solvent molecule.",
    )

    assert translate_runtime_message(field_error) == "每个输出的溶剂分子总数必须至少为 1。"
    assert translate_runtime_message(mode_error) == "受支持的离子水合模式要求溶剂分子为水。"


def test_random_occupancy_structured_errors_are_fully_chinese():
    app = QApplication.instance() or QApplication([])
    i18n.install_translator(app, "zh_CN")

    source_error = CardOperationError(
        "random_occupancy.invalid_source",
        "RandomOccupancy: source must be 'Auto (Comp tag)' or 'Manual'.",
    )
    parse_error = CardOperationError(
        "random_occupancy.invalid_composition",
        "RandomOccupancy could not parse the manual composition: {error}",
        error="Composition ratio for Fe must be non-negative.",
    )

    assert translate_runtime_message(source_error) == (
        "随机占位：组成来源必须是“自动（Comp 标签）”或“手动”。"
    )
    assert translate_runtime_message(parse_error) == (
        "随机占位无法解析手动组成：元素 Fe 的成分比例不能为负数。"
    )


def test_random_doping_structured_errors_are_fully_chinese():
    app = QApplication.instance() or QApplication([])
    i18n.install_translator(app, "zh_CN")

    empty_rules = CardOperationError(
        "random_doping.empty_rules",
        "Random Doping requires at least one replacement rule.",
    )
    no_effect = CardOperationError(
        "random_doping.no_effect",
        "Random Doping cannot replace any atoms with the current rules and input. Increase the amount or use a larger structure.",
    )

    assert translate_runtime_message(empty_rules) == "随机掺杂至少需要一条替换规则。"
    assert translate_runtime_message(no_effect) == (
        "当前规则和输入无法替换任何原子。请提高替换用量或使用更大的结构。"
    )


def test_translation_path_uses_runtime_resource_root(monkeypatch, tmp_path):
    monkeypatch.setattr(i18n, "module_path", tmp_path)

    assert i18n.translation_path("zh_CN") == (
        tmp_path / "translations" / "neptrainkit_zh_CN.qm"
    )


def test_resolve_language_from_locale_name():
    assert i18n.resolve_language("auto", "zh_CN") == "zh_CN"
    assert i18n.resolve_language("auto", "zh_Hans_CN") == "zh_CN"
    assert i18n.resolve_language("auto", "zh-Hans-CN") == "zh_CN"
    assert i18n.resolve_language("auto", "en_US") == "en_US"
    assert i18n.resolve_language("zh_CN", "en_US") == "zh_CN"
    assert i18n.resolve_language("en_US", "zh_CN") == "en_US"
    assert i18n.resolve_language("bad-value", "zh_CN") == "zh_CN"


def test_resolve_language_uses_system_candidates(monkeypatch):
    monkeypatch.setattr(i18n, "_system_locale_candidates", lambda: ["zh-Hans-CN", "en_US"])
    assert i18n.resolve_language("auto") == "zh_CN"


def test_resolve_language_uses_next_supported_candidate(monkeypatch):
    monkeypatch.setattr(i18n, "_system_locale_candidates", lambda: ["C", "POSIX", "en_US", "zh_CN"])
    assert i18n.resolve_language("auto") == "en_US"


def test_environment_locale_candidates_prefer_ui_message_language(monkeypatch):
    monkeypatch.setenv("LANGUAGE", "zh_CN:en_US")
    monkeypatch.setenv("LC_MESSAGES", "en_US.UTF-8")
    monkeypatch.setenv("LANG", "en_US.UTF-8")
    monkeypatch.setenv("LC_ALL", "C.UTF-8")
    assert i18n._environment_locale_candidates()[:4] == [
        "zh_CN",
        "en_US",
        "en_US.UTF-8",
        "en_US.UTF-8",
    ]


def test_translation_path_only_for_chinese():
    path = i18n.translation_path("zh_CN")
    assert isinstance(path, Path)
    assert path.name == "neptrainkit_zh_CN.qm"
    assert i18n.translation_path("en_US") is None
    assert i18n.translation_path("auto") is None


def test_install_translator_falls_back_when_qm_is_missing(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(i18n, "translation_path", lambda language: tmp_path / f"{language}.qm")
    resolved = i18n.install_translator(app, "zh_CN")
    assert resolved == "zh_CN"
    assert i18n.current_language() == "zh_CN"
    assert QCoreApplication.translate("MessageManager", "Tip") == "Tip"


def test_pyproject_includes_translation_package_data():
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    package_data = data["tool"]["setuptools"]["package-data"]
    assert "NepTrainKit" in package_data
    assert "translations/*.qm" in package_data["NepTrainKit"]
    assert "translations/*.ts" in package_data["NepTrainKit"]


def test_chinese_catalog_has_no_active_unfinished_messages():
    root = ET.parse(_ZH_TS_PATH).getroot()
    unfinished = []
    for context in root.findall("context"):
        context_name = context.findtext("name") or ""
        for message in context.findall("message"):
            translation = message.find("translation")
            if translation is not None and translation.get("type") == "unfinished":
                unfinished.append((context_name, message.findtext("source") or ""))
    assert unfinished == []


def test_training_set_audit_uses_one_product_name_in_active_translations():
    root = ET.parse(_ZH_TS_PATH).getroot()
    active_messages: list[tuple[str, str]] = []
    for message in root.findall(".//message"):
        translation = message.find("translation")
        if translation is None or translation.get("type") in {"vanished", "obsolete"}:
            continue
        active_messages.append(
            (
                message.findtext("source") or "",
                "".join(translation.itertext()).strip(),
            )
        )

    assert not any("Training Set Check" in source for source, _ in active_messages)
    audit_messages = [
        (source, translated)
        for source, translated in active_messages
        if "Training Set Audit" in source
    ]
    assert audit_messages
    assert all("训练集评估" in translated for _, translated in audit_messages)
    assert not any("训练集检查" in translated for _, translated in audit_messages)


def test_settings_language_combo_persists_config():
    from NepTrainKit.config import Config
    from NepTrainKit.ui.pages.settings import SettingsWidget

    QApplication.instance() or QApplication([])
    prev_language = Config.get("ui", "language")
    try:
        Config.set("ui", "language", "auto")
        widget = SettingsWidget(None)

        values = [
            widget.language_combo.itemData(i)
            for i in range(widget.language_combo.count())
        ]
        assert values == ["auto", "en_US", "zh_CN"]

        index = values.index("zh_CN")
        widget.language_combo.setCurrentIndex(index)
        assert Config.get("ui", "language") == "zh_CN"
    finally:
        if prev_language is None:
            Config.delete("ui", "language")
        else:
            Config.set("ui", "language", prev_language)


def test_chinese_qm_translates_core_label():
    app = QApplication.instance() or QApplication([])
    qm_path = i18n.translation_path("zh_CN")
    assert qm_path is not None
    assert qm_path.exists()

    i18n.install_translator(app, "zh_CN")
    translated = QCoreApplication.translate("NepTrainKitMainWindow", "Settings")
    assert translated == "设置"
    assert QCoreApplication.translate("SettingsWidget", "Log level") == "日志等级"
    assert i18n.current_language() == "zh_CN"


def test_core_message_defaults_are_translated_in_chinese_mode():
    app = QApplication.instance() or QApplication([])
    i18n.install_translator(app, "zh_CN")

    from NepTrainKit.core.message import MessageManager as CoreMessageManager
    from NepTrainKit.ui.messages import MessageManager as UiMessageManager

    message_titles: list[str] = []
    box_titles: list[str] = []

    class _Signal:
        def __init__(self, sink: list[str], title_index: int):
            self._sink = sink
            self._title_index = title_index

        def emit(self, *args):
            self._sink.append(args[self._title_index])

    class _FakeInstance:
        showMessageSignal = _Signal(message_titles, 2)
        showBoxSignal = _Signal(box_titles, 1)

    previous_instance = UiMessageManager._instance
    try:
        UiMessageManager._instance = _FakeInstance()
        CoreMessageManager.register_sink(UiMessageManager)

        CoreMessageManager.send_info_message("info")
        CoreMessageManager.send_success_message("success")
        CoreMessageManager.send_warning_message("warning")
        CoreMessageManager.send_error_message("error")
        CoreMessageManager.send_message_box("box")
    finally:
        UiMessageManager._instance = previous_instance
        CoreMessageManager.reset_sink()

    assert message_titles == ["提示", "成功", "警告", "错误"]
    assert box_titles == ["提示"]


def test_chinese_qm_translates_helper_contexts():
    app = QApplication.instance() or QApplication([])
    i18n.install_translator(app, "zh_CN")

    assert QCoreApplication.translate("MessageManager", "Tip") == "提示"
    assert QCoreApplication.translate("Update", "Update available") == "发现新版本"


def test_result_loading_tooltip_translates_runtime_status():
    app = QApplication.instance() or QApplication([])
    i18n.install_translator(app, "zh_CN")
    captured: list[str] = []

    assert QCoreApplication.translate("ShowNepWidget", "Loading") == "正在加载"
    assert (
        QCoreApplication.translate("ShowNepWidget", "Please wait patiently...")
        == "请稍候……"
    )

    class _Tip:
        def setContent(self, message: str) -> None:
            captured.append(message)

    relay = _LoadCompletionRelay(_Tip(), object(), ())
    relay.update_content(
        "Loading existing official NEP .out files without opening the model."
    )

    assert captured == ["已直接加载现有的官方 NEP .out 文件，无需打开模型。"]


def test_result_loading_tooltip_wraps_long_runtime_status():
    app = QApplication.instance() or QApplication([])
    i18n.install_translator(app, "zh_CN")
    parent = QWidget()
    parent.resize(800, 500)
    tip = StateToolTip("正在加载", "请稍候……", parent)
    initial_width = tip.width()
    relay = _LoadCompletionRelay(tip, object(), ())

    relay.update_content(
        "Loading existing official NEP .out files without opening the model. "
        "descriptor.out is missing, so descriptor plots and FPS are unavailable. "
        "Install a nep-adapters version that supports this model to generate descriptors."
    )

    assert tip.width() > initial_width
    assert tip.width() <= 680
    assert tip.height() > 51
    assert tip.contentLabel.wordWrap()


@pytest.mark.parametrize("load_flag", [False, True])
def test_result_loading_tooltip_always_leaves_loading_state(load_flag):
    app = QApplication.instance() or QApplication([])
    events: list[object] = []

    class _Tip:
        def setState(self, state: bool) -> None:
            events.append(("state", state))

        def close(self) -> None:
            events.append("closed")

    relay = _LoadCompletionRelay(
        _Tip(),
        type("_Result", (), {"load_flag": load_flag})(),
        (lambda: events.append("callback"),),
    )
    relay.handle_finished()
    app.processEvents()

    if load_flag:
        assert events == [("state", True), "callback"]
    else:
        assert events == ["closed", "callback"]


def test_task5_source_strings_are_marked_for_translation():
    make_data_text = _MAKE_DATA_PATH.read_text(encoding="utf-8")
    show_nep_text = _SHOW_NEP_PATH.read_text(encoding="utf-8")
    update_text = _UPDATE_PATH.read_text(encoding="utf-8")

    for marker in _TASK5_MAKE_DATA_MARKERS:
        assert marker in make_data_text

    for marker in _TASK5_SHOW_NEP_MARKERS:
        assert marker in show_nep_text

    for marker in _FINAL_REVIEW_MAKE_DATA_MARKERS:
        assert marker in make_data_text

    for marker in _FINAL_REVIEW_UPDATE_MARKERS:
        assert marker in update_text


def test_task5_chinese_qm_translates_primary_workflow_strings():
    app = QApplication.instance() or QApplication([])
    i18n.install_translator(app, "zh_CN")

    for context, entries in _TASK5_TRANSLATIONS.items():
        for source, expected in entries.items():
            assert QCoreApplication.translate(context, source) == expected


def test_translation_script_discovers_standard_qt_markers(tmp_path, monkeypatch):
    src = tmp_path / "src"
    src.mkdir()
    markers = {
        "uses_tr.py": "label = self.tr('Settings')\n",
        "uses_helper.py": "label = _tr('Update available')\n",
        "uses_translate.py": "label = QCoreApplication.translate('Update', 'Close')\n",
        "plain.py": "label = 'not translated'\n",
        "dialog.ui": "<ui></ui>\n",
    }
    for name, content in markers.items():
        (src / name).write_text(content, encoding="utf-8")

    monkeypatch.setattr(update_translations, "SRC", src)

    files = {Path(path).name for path in update_translations._source_files()}

    assert files == {"uses_tr.py", "uses_helper.py", "uses_translate.py", "dialog.ui"}


def test_translation_script_normalizes_helper_contexts_from_update_path(tmp_path):
    ts_path = tmp_path / "neptrainkit_zh_CN.ts"
    ts_path.write_text(
        """<?xml version="1.0" encoding="utf-8"?>
<TS version="2.1" language="zh_CN">
  <context>
    <name></name>
    <message>
      <location filename="src/NepTrainKit/ui/update.py" line="10" />
      <source>Close</source>
      <translation>关闭</translation>
    </message>
  </context>
</TS>
""",
        encoding="utf-8",
    )

    update_translations._normalize_helper_contexts(ts_path)
    text = ts_path.read_text(encoding="utf-8")

    assert "<name>Update</name>" in text
    assert 'filename="src/NepTrainKit/ui/update.py"' in text
    assert "<name />" not in text


def test_startup_pending_notice_is_localized(monkeypatch):
    app = QApplication.instance() or QApplication([])
    i18n.install_translator(app, "zh_CN")
    notifier = update.AutoUpdateNotifier()
    captured: dict[str, str] = {}

    monkeypatch.setattr(update, "get_pending_update_version", lambda: "1.2.3")
    monkeypatch.setattr(
        update.MessageManager,
        "send_info_message",
        lambda message, title=None: captured.update({"message": message, "title": title or ""}),
    )

    notifier._show_startup_pending_notice()

    assert captured["title"] == "发现新版本"
    assert captured["message"] == "发现新版本 v1.2.3。请前往 设置 > 关于 > 检查更新 查看详情。"


def test_auto_update_summary_notice_is_localized(monkeypatch):
    app = QApplication.instance() or QApplication([])
    i18n.install_translator(app, "zh_CN")

    result = {
        "ok": True,
        "has_update": True,
        "latest_version": "1.2.3",
        "notes": "Detailed release notes",
        "summary": "修复了若干问题。",
        "release_url": "https://example.com/release",
    }
    captured: dict[str, str] = {}
    notifier = update.AutoUpdateNotifier()

    monkeypatch.setattr(update.Config, "set", lambda *args, **kwargs: None)
    monkeypatch.setattr(update.Config, "get", lambda *args, **kwargs: "")
    monkeypatch.setattr(update, "_set_pending_update_state", lambda *args, **kwargs: None)
    monkeypatch.setattr(update, "should_notify_version", lambda *args, **kwargs: True)
    monkeypatch.setattr(
        update.MessageManager,
        "send_info_message",
        lambda message, title=None: captured.update({"message": message, "title": title or ""}),
    )

    notifier._handle_auto_result(result)

    assert captured["title"] == "发现新版本"
    assert captured["message"] == "发现新版本 v1.2.3。修复了若干问题。请前往 设置 > 关于 > 检查更新 查看详情。"


def test_nep89_prompt_and_warehouse_warning_are_localized(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    i18n.install_translator(app, "zh_CN")
    worker = update.UpdateNEP89Woker(None)
    warnings: list[tuple[str, str | None]] = []
    prompt: dict[str, str] = {}

    class FakeResponse:
        status_code = 503

    class FakeMessageBox:
        def __init__(self, title, content, parent):
            prompt["title"] = title
            prompt["content"] = content
            self.yesButton = type("Button", (), {"setText": lambda self, text: prompt.setdefault("yes", text)})()
            self.cancelButton = type("Button", (), {"setText": lambda self, text: prompt.setdefault("cancel", text)})()

        def exec_(self):
            return None

        def result(self):
            return 0

    config_dir = tmp_path / "Config"
    config_dir.mkdir()
    nep_json = config_dir / "nep.json"
    nep_json.write_text('{"date": 20240101}', encoding="utf-8")
    monkeypatch.setattr(update, "module_path", tmp_path)
    monkeypatch.setattr(update, "MessageBox", FakeMessageBox)
    monkeypatch.setattr(
        update.MessageManager,
        "send_warning_message",
        lambda message, title=None: warnings.append((message, title)),
    )

    def fake_get(*args, **kwargs):
        return FakeResponse()

    monkeypatch.setitem(sys.modules, "requests", type("Requests", (), {"get": staticmethod(fake_get)}))

    worker._check_update()
    worker._check_update_call_back(20250101)

    assert warnings == [("无法访问仓库目录，状态码：503", None)]
    assert prompt["title"] == "发现新版本"
    assert prompt["content"] == "检测到大模型有新版本：20250101"
    assert prompt["yes"] == "更新"
    assert prompt["cancel"] == "取消"


@pytest.mark.parametrize("language", ["en_US", "zh_CN"])
def test_nep_calculation_failure_translates_complete_message(language):
    app = QApplication.instance() or QApplication([])
    i18n.install_translator(app, language)
    message = (
        "NEP calculation failed [model_load_error]: runtime error: "
        "nep4_spin3 is an unsupported NEP model "
        "Check the selected backend, model type, spin fields, and chunk size."
    )
    expected = (
        "NEP 计算失败 [model_load_error]：当前后端不支持 NEP 模型 nep4_spin3。 "
        "请检查所选后端、模型类型、自旋字段和分块大小。"
    )
    assert translate_runtime_message(message) == (expected if language == "zh_CN" else message)


def test_nep_calculation_failure_preserves_unknown_diagnostic_values():
    app = QApplication.instance() or QApplication([])
    i18n.install_translator(app, "zh_CN")
    reason = r"runtime error: unknown failure in D:\unsupported\failed model.txt"
    message = (
        f"NEP calculation failed [model_load_error]: {reason} "
        "Check the selected backend, model type, spin fields, and chunk size."
    )
    assert reason in translate_runtime_message(message)


@pytest.mark.parametrize("language", ["en_US", "zh_CN"])
def test_cached_force_mismatch_reason_uses_selected_language(tmp_path, language):
    import numpy as np
    from NepTrainKit.core.io.nep import NepTrainResultData

    app = QApplication.instance() or QApplication([])
    i18n.install_translator(app, language)
    dataset = tmp_path / "train.xyz"
    dataset.write_text(
        '1\nLattice="5 0 0 0 5 0 0 0 5" Properties=species:S:1:pos:R:3:force:R:3 energy=1\n'
        'H 0 0 0 1 2 3\n', encoding="utf-8"
    )
    result = NepTrainResultData(
        *(tmp_path / name for name in (
            "nep.txt", "train.xyz", "energy_train.out", "force_train.out",
            "stress_train.out", "virial_train.out", "descriptor.out",
        )), charge_model=False, spin_model=False,
    )
    result.load_structures()
    reason = result._cached_output_alignment_error(
        np.array([[1., 1.]]), np.array([[0., 0., 0., 3., 2., 1.]])
    )
    expected = (
        "force_train.out 中的 DFT x 列与读取结构的逐原子受力不一致"
        if language == "zh_CN" else
        "the DFT x columns in force_train.out do not match the parsed per-atom structure forces"
    )
    assert reason == expected


@pytest.mark.parametrize("language", ["en_US", "zh_CN"])
def test_sampling_runtime_messages_keep_dynamic_values(language):
    app = QApplication.instance() or QApplication([])
    i18n.install_translator(app, language)
    value = "unsupported/failed 用户输入"
    for source, translated in (
        (f"Unsupported FPS selection strategy: {value}", f"不支持的 FPS 选择策略：{value}"),
        (f"Unsupported physics count mode: {value}", f"不支持的物理分层数量模式：{value}"),
        ("Raw structure descriptors are required for structured balanced FPS.", "结构化均衡 FPS 采样需要原始结构描述符。"),
        ("Existing training descriptors do not match the loaded raw descriptor dimensions.", "已有训练集的描述符维数与加载的原始描述符不一致。"),
    ):
        assert translate_runtime_message(source) == (translated if language == "zh_CN" else source)


@pytest.mark.parametrize("language", ["en_US", "zh_CN"])
def test_dynamic_card_validation_errors_use_complete_templates(language):
    import numpy as np
    from NepTrainKit.core.cards.magnetism import parse_pair_filter
    from NepTrainKit.core.cards.structure import parse_dz_params
    from NepTrainKit.core.cards.filter import FPSFilterOperation

    app = QApplication.instance() or QApplication([])
    i18n.install_translator(app, language)
    cases = (
        (lambda: parse_pair_filter("FeCo"), "原子对筛选条件“FeCo”无效，应采用 A-B 格式。"),
        (lambda: parse_dz_params("a+1"), "参数“a+1”无效，应采用 name=value 格式。"),
        (lambda: parse_dz_params("1a=2"), "参数名“1a”无效。"),
        (lambda: FPSFilterOperation._validate_descriptors(np.zeros((2, 3)), 4, "candidate"),
         "FPS 代表性采样：候选集的描述符形状必须为 (4, D)，且 D >= 1。"),
        (lambda: FPSFilterOperation._validate_descriptors(np.full((2, 3), np.nan), 2, "existing"),
         "FPS 代表性采样：已有训练集的描述符包含 NaN/Inf。"),
    )
    for operation, expected in cases:
        with pytest.raises(CardOperationError) as raised:
            operation()
        assert translate_runtime_message(raised.value) == (expected if language == "zh_CN" else str(raised.value))


def test_distribution_plot_labels_use_chinese_catalog():
    from NepTrainKit.ui.canvas.pyqtgraph.distribution import _tr as pg_tr
    from NepTrainKit.ui.canvas.vispy.distribution import _tr as vispy_tr

    app = QApplication.instance() or QApplication([])
    i18n.install_translator(app, "zh_CN")
    for translate in (pg_tr, vispy_tr):
        assert translate("Count") == "数量"
        assert translate("value") == "数值"
        assert translate("Groups: {count}").format(count=3) == "组数：3"


@pytest.mark.parametrize("language", ["en_US", "zh_CN"])
def test_validation_core_errors_translate_cleanly_without_qt_in_core(language):
    import re

    app = QApplication.instance() or QApplication([])
    i18n.install_translator(app, language)

    root = Path(__file__).resolve().parents[1]
    han = re.compile(r"[\u4e00-\u9fff]")
    for rel in (
        "src/NepTrainKit/core/validation/protocols/diagnostic.py",
        "src/NepTrainKit/core/validation/package.py",
        "src/NepTrainKit/core/validation/service.py",
    ):
        source = (root / rel).read_text(encoding="utf-8")
        assert "PySide6" not in source, f"Headless module {rel} must not import PySide6"
        assert not han.search(source), f"Core validation module {rel} still contains hardcoded Chinese"

    cases = (
        (
            "Validation currently supports NEP models only.",
            "验证目前仅支持 NEP 模型。",
        ),
        (
            "Provide a local NEP file or a directory containing nep.txt.",
            "请提供本地 NEP 文件或包含 nep.txt 的目录。",
        ),
        (
            "v1 sharing packages do not support the reference-free diagnostic protocol.",
            "v1 分享包不支持无参考诊断协议。",
        ),
        (
            "Magnetic diagnostics require explicit 3D magnetic moments, and the target atom moment cannot be zero.",
            "磁性诊断需要明确的三维磁矩；目标原子磁矩不能为零。",
        ),
        (
            "A plan with this name already exists; choose a different name.",
            "已有同名方案，请使用新名称。",
        ),
    )
    for english, chinese in cases:
        assert translate_runtime_message(english) == (chinese if language == "zh_CN" else english)

    # ValidationWorkspace localized labels
    assert QCoreApplication.translate("ValidationWorkspace", "{value} ↓ Improved").format(value="0.1") == (
        "0.1 ↓改善" if language == "zh_CN" else "0.1 ↓ Improved"
    )
    assert QCoreApplication.translate("ValidationWorkspace", "{value} ↑ Regressed").format(value="0.2") == (
        "0.2 ↑退化" if language == "zh_CN" else "0.2 ↑ Regressed"
    )
    assert QCoreApplication.translate("ValidationWorkspace", "{name} (Baseline)").format(name="v1") == (
        "v1 (基准)" if language == "zh_CN" else "v1 (Baseline)"
    )
