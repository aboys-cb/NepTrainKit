"""End-to-end tests wiring Phase B shell SRO & chem-mag coupling into Audit UI, HTML report, and JSON summary."""
from __future__ import annotations

import gzip
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms
from PySide6.QtCore import QTranslator, Qt
from PySide6.QtWidgets import QApplication

from NepTrainKit.core.audit import (
    AuditDimension,
    AuditFingerprints,
    AuditResult,
    AuditScope,
    AuditScopeKind,
    AuditStatus,
    ChemMagCouplingBin,
    ChemicalSroPair,
    MagneticSroPair,
    build_dataset_inventory,
    build_magnetic_inventory,
    records_from_indexed_structures,
    summarize_magnetic_inventory,
)
from NepTrainKit.core.audit.evidence_cache import TrainingSetEvidenceCache
from NepTrainKit.core.audit.magnetic_inventory import (
    MAGNETIC_ANALYSIS_STRATEGY,
    MAGNETIC_METHOD_ID,
    MAGNETIC_SCHEMA_VERSION,
)
from NepTrainKit.core.audit.report import render_audit_report_html
from NepTrainKit.core.audit.summary_json import build_audit_summary_payload
from NepTrainKit.core.geometry_cache import StructureGeometryCache
from NepTrainKit.core.io.importers import ase_atoms_to_structure
from NepTrainKit.ui.pages.training_set_audit import TrainingSetAuditWidget

REPO_ROOT = Path(__file__).resolve().parents[1]
ZH_QM_PATH = REPO_ROOT / "src" / "NepTrainKit" / "translations" / "neptrainkit_zh_CN.qm"


def _make_b2_feco_structures():
    """Build two 2x2x2 B2 FeCo spin structures: one ordered, one partially swapped."""
    a = 2.86
    positions = []
    symbols_ordered = []
    for i in range(2):
        for j in range(2):
            for k in range(2):
                positions.append([i * a, j * a, k * a])
                symbols_ordered.append("Fe")
                positions.append([(i + 0.5) * a, (j + 0.5) * a, (k + 0.5) * a])
                symbols_ordered.append("Co")

    cell = np.eye(3) * (2.0 * a)

    ordered = Atoms(symbols=symbols_ordered, positions=positions, cell=cell, pbc=True)
    # Ordered B2: Fe and Co antiparallel (1NN unlike AFM, 2NN like FM)
    spins_ordered = np.asarray(
        [[0.0, 0.0, 2.4] if sym == "Fe" else [0.0, 0.0, -1.6] for sym in symbols_ordered],
        dtype=np.float64,
    )
    ordered.set_array("spin", spins_ordered)

    # Partially disordered B2: swap one Fe-Co pair so Fe atoms see multiple unlike-1NN counts
    symbols_swapped = list(symbols_ordered)
    symbols_swapped[0], symbols_swapped[1] = symbols_swapped[1], symbols_swapped[0]
    swapped = Atoms(symbols=symbols_swapped, positions=positions, cell=cell, pbc=True)
    spins_swapped = np.asarray(
        [[0.0, 0.0, 1.8] if sym == "Fe" else [0.0, 0.0, -1.5] for sym in symbols_swapped],
        dtype=np.float64,
    )
    swapped.set_array("spin", spins_swapped)

    return [ase_atoms_to_structure(ordered), ase_atoms_to_structure(swapped)]


def _build_audit_result_with_sro():
    structures = _make_b2_feco_structures()
    indexed = [(0, structures[0]), (1, structures[1])]
    records = records_from_indexed_structures(indexed)
    inventory = build_dataset_inventory(records)
    geom_cache = StructureGeometryCache(structures)
    geometry = geom_cache.snapshot((0, 1))
    mag_inv, _ = build_magnetic_inventory(geometry, inventory, structures)

    scope = AuditScope(
        kind=AuditScopeKind.ACTIVE,
        indices=(0, 1),
        source_count=2,
    )
    result = AuditResult(
        dataset_id="feco-b2",
        generated_at="2026-12-25T00:00:00Z",
        inputs={"structure_count": 2},
        scope=scope,
        fingerprints=AuditFingerprints(dataset="feco-ds", scope="feco-scope"),
        dimensions=(
            AuditDimension(
                id="data_quality",
                title="Data quality",
                status=AuditStatus.AVAILABLE,
            ),
        ),
        inventory=inventory,
        magnetic_inventory=mag_inv,
        overview_metrics={
            "structures": 2,
            "atoms": sum(len(s) for s in structures),
            "elements": ["Co", "Fe"],
            "magnetic_inventory": {
                "available": True,
                "status": "complete",
                "analyzed_structures": 2,
                "missing_spin_structures": 0,
            },
        },
    )
    return structures, result


def _dispose(widget):
    widget.hide()
    widget.close()
    widget.deleteLater()
    QApplication.processEvents()


def test_magnetic_inventory_preserves_shell_chemical_sro_and_cache_roundtrip(tmp_path):
    _structures, result = _build_audit_result_with_sro()
    mag_inv = result.magnetic_inventory
    assert mag_inv is not None

    point = mag_inv.composition_points[0]
    assert point.shell_chemical_pairs
    assert point.shell_magnetic_pairs
    assert point.chem_mag_coupling

    # Ordered B2 structure (source_index 0) must have negative 1NN Warren-Cowley alpha for Fe->Co
    ordered_ev = next(s for s in point.structures if s.source_index == 0)
    fe_co_1nn = next(
        p for p in ordered_ev.shell_chemical_pairs
        if p.shell == 1 and p.element_a == "Fe" and p.element_b == "Co"
    )
    assert fe_co_1nn.alpha == pytest.approx(-1.0, abs=1.0e-3)
    assert isinstance(fe_co_1nn, ChemicalSroPair)

    summary = summarize_magnetic_inventory(mag_inv)
    assert summary is not None
    assert summary.shell_chemical_pairs
    assert summary.shell_magnetic_pairs
    assert summary.chem_mag_coupling
    assert isinstance(summary.shell_magnetic_pairs[0], MagneticSroPair)
    assert isinstance(summary.chem_mag_coupling[0], ChemMagCouplingBin)

    # Persistent JSONL.gz cache round-trip preserves shell_chemical_pairs
    cache = TrainingSetEvidenceCache(tmp_path, "feco.xyz", "ds-fp", "sc-fp")
    assert cache.save_magnetic(mag_inv)
    reloaded = cache.load_magnetic(
        schema_version=MAGNETIC_SCHEMA_VERSION,
        method_id=MAGNETIC_METHOD_ID,
        analysis_strategy=MAGNETIC_ANALYSIS_STRATEGY,
    )
    assert reloaded == mag_inv

    # Legacy cache without shell_chemical_pairs deserializes cleanly to empty tuple
    cache_path = cache.path_for("magnetic")
    with gzip.open(cache_path, "rb") as handle:
        lines = [json.loads(line) for line in handle]
    lines[1]["point"].pop("shell_chemical_pairs", None)
    for rec in lines[2:]:
        rec.pop("shell_chemical_pairs", None)
    with gzip.open(cache_path, "wb") as handle:
        for rec in lines:
            handle.write((json.dumps(rec, separators=(",", ":")) + "\n").encode("utf-8"))
    legacy = cache.load_magnetic(
        schema_version=MAGNETIC_SCHEMA_VERSION,
        method_id=MAGNETIC_METHOD_ID,
        analysis_strategy=MAGNETIC_ANALYSIS_STRATEGY,
    )
    assert legacy is not None
    assert legacy.composition_points[0].shell_chemical_pairs == ()
    assert legacy.composition_points[0].structures[0].shell_chemical_pairs == ()


def test_html_report_and_summary_json_include_shell_sro_and_coupling():
    _structures, result = _build_audit_result_with_sro()

    html = render_audit_report_html(result)
    assert "Shell-resolved magnetic SRO (1NN / 2NN)" in html
    assert "Shell-resolved chemical SRO (Warren-Cowley α)" in html
    assert "1NN chemical-environment magnetic coupling" in html
    assert "Fe → Co" in html

    payload = build_audit_summary_payload(result)
    mag_summary = payload["overview"]["magnetic_distribution"]
    assert mag_summary["shell_magnetic_pairs"]
    assert mag_summary["shell_chemical_pairs"]
    assert mag_summary["chem_mag_coupling"]
    assert any(item["pair"] == "Fe-Co" and item["shell"] == 1 for item in mag_summary["shell_chemical_pairs"])
    assert any(
        item["pair"] in {"Fe-Co", "Co-Fe"}
        and item["shell"] == 1
        and item["coupling_label"] == "antiparallel"
        and item["correlation"] < -0.5
        for item in mag_summary["shell_magnetic_pairs"]
    )


def test_audit_ui_renders_sro_tables_chart_drilldown_and_zh_translations():
    app = QApplication.instance() or QApplication([])
    _structures, result = _build_audit_result_with_sro()

    en_widget = TrainingSetAuditWidget()
    emitted: list[list[int]] = []
    try:
        en_widget.selectStructuresSignal.connect(lambda idxs: emitted.append(list(idxs)))
        en_widget.set_result(result)

        # 1. Composition Map rich-text summary renders all 3 SRO/coupling sections
        en_widget._render_phase_summary()
        summary_html = en_widget.composition_phase_summary_label.text()
        assert "Shell-resolved magnetic SRO (1NN / 2NN)" in summary_html
        assert "Shell-resolved chemical SRO (Warren-Cowley α)" in summary_html
        assert "1NN chemical-environment magnetic coupling" in summary_html

        # 2. Selecting magnetic_evidence in dimension rail shows SRO table + chem-mag chart
        mag_row = next(
            row
            for row in range(en_widget.dimension_list.count())
            if en_widget.dimension_list.item(row).data(Qt.ItemDataRole.UserRole)
            == "magnetic_evidence"
        )
        en_widget.dimension_list.setCurrentRow(mag_row)

        assert not en_widget.sro_evidence_panel.isHidden()
        mode_ids = [
            en_widget.sro_mode_selector.itemData(i)
            for i in range(en_widget.sro_mode_selector.count())
        ]
        assert mode_ids == ["magnetic_sro", "chemical_sro", "chem_mag_coupling"]
        assert en_widget.sro_evidence_table.rowCount() > 0

        plot_ids = {plot["id"] for plot in en_widget._active_plots}
        assert "magnetic_evidence:overall" in plot_ids
        assert "magnetic_evidence:chem_mag_coupling" in plot_ids

        # Switch through all 3 SRO modes and verify row click selects structures
        for mode_idx, expected_cols in ((0, 8), (1, 8), (2, 8)):
            en_widget.sro_mode_selector.setCurrentIndex(mode_idx)
            assert en_widget.sro_evidence_table.columnCount() == expected_cols
            assert en_widget.sro_evidence_table.rowCount() > 0

        en_widget.sro_evidence_table.selectRow(0)
        assert en_widget.chart_send_button.isEnabled()
        assert "SRO selection:" in en_widget.chart_selection_label.text()
        en_widget._emit_chart_structures()
        assert emitted and all(idx in (0, 1) for idx in emitted[-1])

        # Switching away from magnetic_evidence hides the SRO panel
        other_row = next(
            row
            for row in range(en_widget.dimension_list.count())
            if en_widget.dimension_list.item(row).data(Qt.ItemDataRole.UserRole)
            != "magnetic_evidence"
        )
        en_widget.dimension_list.setCurrentRow(other_row)
        assert en_widget.sro_evidence_panel.isHidden()

        # Empty state resets cleanly
        en_widget._set_empty_state()
        assert en_widget.sro_evidence_panel.isHidden()
        assert en_widget.sro_evidence_table.rowCount() == 0
    finally:
        _dispose(en_widget)

    # 3. Chinese translation smoke check with compiled .qm
    translator = QTranslator(app)
    assert translator.load(str(ZH_QM_PATH))
    app.installTranslator(translator)
    zh_widget = TrainingSetAuditWidget()
    try:
        zh_widget.set_result(result)
        zh_widget._render_phase_summary()
        zh_html = zh_widget.composition_phase_summary_label.text()
        assert "壳层分辨磁短程序" in zh_html
        assert "壳层分辨化学短程序" in zh_html
        assert "一近邻化学环境-磁矩耦合" in zh_html

        mag_row = next(
            row
            for row in range(zh_widget.dimension_list.count())
            if zh_widget.dimension_list.item(row).data(Qt.ItemDataRole.UserRole)
            == "magnetic_evidence"
        )
        zh_widget.dimension_list.setCurrentRow(mag_row)
        assert zh_widget.sro_evidence_title.text() == "短程序与化学-磁矩耦合"
        assert zh_widget.sro_mode_selector.itemText(0) == "壳层磁短程序（1NN / 2NN）"
        assert zh_widget.sro_mode_selector.itemText(1) == "化学短程序（Warren-Cowley α）"
        assert zh_widget.sro_mode_selector.itemText(2) == "一近邻化学-磁矩耦合"
    finally:
        _dispose(zh_widget)
        app.removeTranslator(translator)
