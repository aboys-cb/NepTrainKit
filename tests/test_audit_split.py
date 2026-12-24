#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Guardrail tests for the TrainingSetAuditWidget modular split."""
from __future__ import annotations

import ast
import importlib
import importlib.util
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest
from PySide6.QtCore import QCoreApplication, QEvent, Qt, QTranslator
from PySide6.QtWidgets import QApplication

from NepTrainKit.core.audit.result import (
    AuditBiasType,
    AuditDimension,
    AuditFindingKind,
    AuditResult,
    AuditSeverity,
    AuditSlice,
    AuditStatus,
    CompositionMagneticEvidence,
    CompositionPhaseEvidence,
    CompositionPoint,
    DatasetInventory,
    MagneticInventory,
    PhaseInventory,
    StructureMagneticEvidence,
    StructurePhaseEvidence,
)
from NepTrainKit.ui.pages.training_set_audit import TrainingSetAuditWidget


ROOT = Path(__file__).resolve().parents[1]
AUDIT_PAGE_PATH = ROOT / "src" / "NepTrainKit" / "ui" / "pages" / "training_set_audit.py"
AUDIT_VIEWS_DIR = ROOT / "src" / "NepTrainKit" / "ui" / "views" / "audit"
ZH_TS_PATH = ROOT / "src" / "NepTrainKit" / "translations" / "neptrainkit_zh_CN.ts"
ZH_QM_PATH = ROOT / "src" / "NepTrainKit" / "translations" / "neptrainkit_zh_CN.qm"


def _app() -> QApplication:
    return QApplication.instance() or QApplication([])


def _dispose(widget) -> None:
    app = QApplication.instance()
    if app is not None:
        app.processEvents()
    widget.close()
    widget.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    if app is not None:
        app.processEvents()


def _load_update_translations():
    spec = importlib.util.spec_from_file_location(
        "update_translations_split_check",
        ROOT / "tools" / "update_translations.py",
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sample_audit_result() -> AuditResult:
    local_plot = {
        "kind": "histogram",
        "id": "local_chemistry:angular:Fe:neighbor_count",
        "scope": "angular",
        "center_element": "Fe",
        "metric_kind": "neighbor_count",
        "title": "Angular core: Fe neighbor count",
        "x_label": "Neighbor count",
        "y_label": "Local environments",
        "series": (
            {
                "id": "neighbor_count",
                "label": "neighbor count",
                "counts": (1, 2),
                "bin_edges": (0.0, 0.5, 1.0),
                "structure_indices": ((0,), (1, 2)),
            },
        ),
    }
    phase = PhaseInventory(
        schema_version="phase-inventory-v2",
        method_id="adaptive-cna-ordering-v1",
        reference_bank_id="aflow-l12-laves-v1",
        analysis_strategy="all-structures-v1",
        source_structure_count=3,
        analyzed_structure_count=3,
        analyzed_atom_count=48,
        composition_points=(
            CompositionPhaseEvidence(
                reduced_counts=(1, 0),
                source_structure_count=1,
                analyzed_structure_count=1,
                analyzed_atom_count=16,
                local_phase_fractions=(("fcc", 1.0), ("hcp", 0.0), ("bcc", 0.0), ("unresolved", 0.0)),
                structure_phase_fractions=(("fcc", 1.0),),
                confidence_counts=(("strong", 1),),
                structures=(
                    StructurePhaseEvidence(
                        source_index=0,
                        atom_count=16,
                        phase_label="fcc",
                        confidence_state="strong",
                        local_phase_fractions=(("fcc", 1.0), ("hcp", 0.0), ("bcc", 0.0), ("unresolved", 0.0)),
                    ),
                ),
            ),
            CompositionPhaseEvidence(
                reduced_counts=(1, 1),
                source_structure_count=2,
                analyzed_structure_count=2,
                analyzed_atom_count=32,
                local_phase_fractions=(("fcc", 0.5), ("hcp", 0.0), ("bcc", 0.5), ("unresolved", 0.0)),
                structure_phase_fractions=(("fcc", 0.5), ("bcc", 0.5)),
                confidence_counts=(("strong", 2),),
                structures=(
                    StructurePhaseEvidence(
                        source_index=1,
                        atom_count=16,
                        phase_label="fcc",
                        confidence_state="strong",
                        local_phase_fractions=(("fcc", 1.0), ("hcp", 0.0), ("bcc", 0.0), ("unresolved", 0.0)),
                    ),
                    StructurePhaseEvidence(
                        source_index=2,
                        atom_count=16,
                        phase_label="bcc",
                        confidence_state="strong",
                        local_phase_fractions=(("fcc", 0.0), ("hcp", 0.0), ("bcc", 1.0), ("unresolved", 0.0)),
                    ),
                ),
            ),
        ),
    )
    magnetic = MagneticInventory(
        schema_version="magnetic-inventory-v3",
        method_id="spin-order-layer-afm-v3",
        analysis_strategy="all-spin-structures-v1",
        source_structure_count=3,
        analyzed_structure_count=3,
        missing_spin_count=0,
        composition_points=(
            CompositionMagneticEvidence(
                reduced_counts=(1, 0),
                source_structure_count=1,
                analyzed_structure_count=1,
                missing_spin_count=0,
                order_fractions=(("fm", 1.0),),
                confidence_counts=(("strong", 1),),
                mean_net_moment_ratio=1.0,
                mean_collinearity=1.0,
                mean_q_peak_strength=0.0,
                structures=(
                    StructureMagneticEvidence(
                        source_index=0,
                        atom_count=16,
                        spin_atom_count=16,
                        order_label="fm",
                        confidence_state="strong",
                        mean_moment=2.0,
                        moment_std=0.1,
                        net_moment_ratio=1.0,
                        collinearity=1.0,
                        coplanarity=1.0,
                        neighbor_correlation=1.0,
                        neighbor_abs_correlation=1.0,
                        parallel_fraction=1.0,
                        antiparallel_fraction=0.0,
                        q_peak_strength=0.0,
                        q_vector=(0, 0, 0),
                    ),
                ),
            ),
            CompositionMagneticEvidence(
                reduced_counts=(1, 1),
                source_structure_count=2,
                analyzed_structure_count=2,
                missing_spin_count=0,
                order_fractions=(("afm", 1.0),),
                confidence_counts=(("strong", 2),),
                mean_net_moment_ratio=0.0,
                mean_collinearity=1.0,
                mean_q_peak_strength=1.0,
                structures=(
                    StructureMagneticEvidence(
                        source_index=1,
                        atom_count=16,
                        spin_atom_count=16,
                        order_label="afm",
                        confidence_state="strong",
                        mean_moment=1.8,
                        moment_std=0.1,
                        net_moment_ratio=0.0,
                        collinearity=1.0,
                        coplanarity=1.0,
                        neighbor_correlation=-1.0,
                        neighbor_abs_correlation=1.0,
                        parallel_fraction=0.0,
                        antiparallel_fraction=1.0,
                        q_peak_strength=1.0,
                        q_vector=(1, 0, 0),
                    ),
                    StructureMagneticEvidence(
                        source_index=2,
                        atom_count=16,
                        spin_atom_count=16,
                        order_label="afm",
                        confidence_state="strong",
                        mean_moment=1.8,
                        moment_std=0.1,
                        net_moment_ratio=0.0,
                        collinearity=1.0,
                        coplanarity=1.0,
                        neighbor_correlation=-1.0,
                        neighbor_abs_correlation=1.0,
                        parallel_fraction=0.0,
                        antiparallel_fraction=1.0,
                        q_peak_strength=1.0,
                        q_vector=(1, 0, 0),
                    ),
                ),
            ),
        ),
    )
    return AuditResult(
        dataset_id="split_check.xyz",
        generated_at="2026-07-10T08:30:00+00:00",
        inputs={"structure_count": 3},
        dimensions=(
            AuditDimension(
                "local_chemistry",
                "Local chemistry",
                AuditStatus.AVAILABLE,
                plots=(local_plot,),
            ),
        ),
        slices=(
            AuditSlice(
                id="data_quality:nonfinite_labels",
                title="Non-finite label values",
                dimension_id="data_quality",
                severity=AuditSeverity.HIGH,
                bias_type=AuditBiasType.RISK_CONCENTRATION,
                finding_kind=AuditFindingKind.BLOCKER,
                structure_indices=(0,),
                observed="One structure has a non-finite label.",
                interpretation="Training loss would become non-finite.",
                limit="Missing labels are not included.",
            ),
            AuditSlice(
                id="label_ranges:force_high_tail",
                title="High force tail",
                dimension_id="label_ranges",
                severity=AuditSeverity.MEDIUM,
                bias_type=AuditBiasType.RISK_CONCENTRATION,
                structure_indices=(1, 2),
                observed="Two structures are in the force tail.",
                interpretation="Inspect these structures.",
                limit="High force is not automatically wrong.",
            ),
        ),
        overview_metrics={
            "structures": 3,
            "finding_count": 2,
            "label_counts": {"energy": 3, "force": 2, "virial": 0},
            "phase_inventory": {"available": True, "status": "complete"},
            "magnetic_inventory": {"available": True, "status": "complete"},
        },
        inventory=DatasetInventory(
            structure_count=3,
            elements=("Fe", "Ni"),
            composition_points=(
                CompositionPoint((1, 0), (1.0, 0.0), 1, 1 / 3, (0,), atom_counts=((16, 1),)),
                CompositionPoint((1, 1), (0.5, 0.5), 2, 2 / 3, (1, 2), atom_counts=((16, 2),)),
            ),
            atom_counts=((16, 3),),
        ),
        phase_inventory=phase,
        magnetic_inventory=magnetic,
    )


def test_training_set_audit_page_line_count_converged():
    line_count = len(AUDIT_PAGE_PATH.read_text(encoding="utf-8").splitlines())
    assert line_count < 2600, (
        f"Expected training_set_audit.py to stay slim (< 2600 lines), got {line_count}"
    )


@pytest.mark.parametrize(
    ("module_name", "expected_symbols"),
    [
        (
            "NepTrainKit.ui.views.audit",
            (
                "apply_audit_stylesheet",
                "build_audit_ui",
                "populate_overview_matrix",
                "magnetic_evidence_plots",
                "populate_slice_table",
            ),
        ),
        (
            "NepTrainKit.ui.views.audit.stylesheet",
            ("AUDIT_STYLESHEET", "apply_audit_stylesheet", "resolve_tr"),
        ),
        (
            "NepTrainKit.ui.views.audit.ui_builder",
            ("build_audit_ui", "add_metric", "add_evidence_block"),
        ),
        (
            "NepTrainKit.ui.views.audit.tabs_builder",
            ("build_data_map_tab", "build_review_tab", "build_target_tab"),
        ),
        (
            "NepTrainKit.ui.views.audit.overview_renderer",
            ("update_element_overview", "populate_overview_matrix", "populate_overview_element_sets"),
        ),
        (
            "NepTrainKit.ui.views.audit.evidence_renderer",
            ("composition_plot", "render_phase_summary", "apply_composition_target", "magnetic_evidence_plots", "phase_evidence_plots"),
        ),
        (
            "NepTrainKit.ui.views.audit.findings_renderer",
            ("AuditTopic", "build_topics", "localized_core_finding", "populate_slice_table", "update_analysis"),
        ),
    ],
)
def test_audit_submodules_import_independently(module_name: str, expected_symbols: tuple[str, ...]):
    module = importlib.import_module(module_name)
    for symbol in expected_symbols:
        assert hasattr(module, symbol), f"{module_name} missing expected symbol {symbol}"


def test_audit_submodules_pin_translation_context_to_training_set_audit_widget():
    root = ET.parse(ZH_TS_PATH).getroot()
    widget_catalog: dict[str, str] = {}
    for ctx in root.findall("context"):
        if (ctx.findtext("name") or "") != "TrainingSetAuditWidget":
            continue
        for message in ctx.findall("message"):
            translation = message.find("translation")
            if translation is None or translation.get("type") in {"obsolete", "vanished", "unfinished"}:
                continue
            source = message.findtext("source") or ""
            text = (translation.text or "").strip()
            if text:
                widget_catalog[source] = text

    update_mod = _load_update_translations()
    helper_contexts = update_mod._helper_contexts()

    checked = 0
    for path in sorted(AUDIT_VIEWS_DIR.glob("*.py")):
        if path.name == "__init__.py":
            continue
        rel = path.relative_to(ROOT / "src" / "NepTrainKit").as_posix()
        assert helper_contexts.get(rel) == "TrainingSetAuditWidget", (
            f"{rel} must register _tr with TrainingSetAuditWidget context"
        )
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            if (
                isinstance(node.func, ast.Name)
                and node.func.id == "_tr"
                and node.args
            ):
                arg = node.args[0]
                assert isinstance(arg, ast.Constant) and isinstance(arg.value, str), (
                    f"{path.name}:{node.lineno}: _tr() must take a string literal"
                )
                checked += 1
                assert arg.value in widget_catalog, (
                    f"{path.name}:{node.lineno}: {arg.value!r} missing from TrainingSetAuditWidget catalog"
                )
            elif (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "translate"
                and getattr(node.func.value, "id", "") == "QCoreApplication"
                and len(node.args) >= 2
                and isinstance(node.args[0], ast.Constant)
                and node.args[0].value == "TrainingSetAuditWidget"
                and isinstance(node.args[1], ast.Constant)
                and isinstance(node.args[1].value, str)
            ):
                checked += 1
                assert node.args[1].value in widget_catalog, (
                    f"{path.name}:{node.lineno}: {node.args[1].value!r} missing from TrainingSetAuditWidget catalog"
                )

    assert checked >= 300


def test_bilingual_rendering_hits_translations_across_all_split_modules():
    app = _app()
    result = _sample_audit_result()

    # English (no translator installed)
    en_widget = TrainingSetAuditWidget()
    dialog = None
    try:
        en_widget.set_result(result)
        assert en_widget.header_label.text() == "Training Set Audit"
        assert en_widget.ai_prompt_pack_button.text() == "AI Workflow Prompt"
        assert [en_widget.page_tabs.tabText(i) for i in range(4)] == [
            "Overview",
            "Data map",
            "Review queue",
            "Target & model",
        ]
        assert en_widget.matrix_selection_label.text() == "Filter: none · Click a cell"
        assert en_widget.composition_view_selector.itemText(0) == "Sample counts"
        assert en_widget.composition_view_selector.itemText(1) == "Counts colored by structural phase"
        assert en_widget.composition_view_selector.itemText(2) == "Counts colored by magnetic order"
        assert en_widget.slice_table.item(0, 0).text() == "Data blocker"
        assert en_widget.slice_table.item(1, 0).text() == "Review"
        dialog = en_widget.create_ai_prompt_pack_dialog()
        assert dialog.current_prompt_pack is not None
    finally:
        if dialog is not None:
            _dispose(dialog)
        _dispose(en_widget)

    # Chinese (compiled .qm loaded)
    translator = QTranslator(app)
    assert translator.load(str(ZH_QM_PATH))
    app.installTranslator(translator)
    zh_widget = None
    try:
        zh_widget = TrainingSetAuditWidget()
        zh_widget.set_result(result)

        # ui_builder + tabs_builder
        assert zh_widget.header_label.text() == "训练集评估"
        assert zh_widget.rerun_button.text() == "重新检查"
        assert zh_widget.export_report_button.text() == "导出 HTML 报告"
        assert zh_widget.ai_prompt_pack_button.text() == "AI 工作流提示包"
        assert [zh_widget.page_tabs.tabText(i) for i in range(4)] == [
            "概览",
            "数据地图",
            "复核队列",
            "目标与模型",
        ]
        assert zh_widget.metric_structure_label.text() == "结构数"
        assert zh_widget.metric_findings_label.text() == "精确组分点"

        # overview_renderer
        assert zh_widget.matrix_selection_label.text() == "未筛选 · 单击单元格"
        assert zh_widget.element_sets_table.horizontalHeaderItem(0).text() == "元素集合"
        assert "对有共现" in zh_widget.pair_coverage_label.text()
        assert "精确元素集合" in zh_widget.element_sets_summary_label.text()

        # evidence_renderer
        assert zh_widget.composition_view_selector.itemText(0) == "样本数量"
        assert zh_widget.composition_view_selector.itemText(1) == "按结构相着色"
        assert zh_widget.composition_view_selector.itemText(2) == "按磁序着色"
        zh_widget._render_phase_summary()
        assert "结构相" in zh_widget.composition_phase_summary_label.text()
        assert "磁序" in zh_widget.composition_phase_summary_label.text()
        assert zh_widget._phase_display_name("diamond") == "金刚石（A4）"
        assert zh_widget._magnetic_display_name("afm_double_layered") == "双层反铁磁（↑↑↓↓）"

        # findings_renderer
        assert zh_widget.slice_table.horizontalHeaderItem(0).text() == "类型"
        assert zh_widget.slice_table.item(0, 0).text() == "数据阻塞"
        assert zh_widget.slice_table.item(1, 0).text() == "建议复核"
        assert "复核主题" in zh_widget.review_summary_label.text()

        local_row = next(
            row
            for row in range(zh_widget.dimension_list.count())
            if zh_widget.dimension_list.item(row).data(Qt.ItemDataRole.UserRole) == "local_chemistry"
        )
        zh_widget.dimension_list.setCurrentRow(local_row)
        assert zh_widget.local_scope_selector.itemText(0) == "角向邻居"
        assert zh_widget.chart_widget._plot["title"] == "角向邻居：Fe 邻居数"
        assert QCoreApplication.translate("TrainingSetAuditWidget", "AI Workflow Prompt") == "AI 工作流提示包"
    finally:
        if zh_widget is not None:
            _dispose(zh_widget)
        app.removeTranslator(translator)
