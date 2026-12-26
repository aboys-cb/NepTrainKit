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
    build_chemical_sro_inventory,
    build_dataset_inventory,
    build_magnetic_inventory,
    build_training_set_audit,
    chemical_sro_partition_label,
    records_from_indexed_structures,
    summarize_chemical_sro_inventory,
    summarize_magnetic_inventory,
)
from NepTrainKit.core.audit.evidence_cache import TrainingSetEvidenceCache
from NepTrainKit.core.audit.magnetic_inventory import (
    MAGNETIC_ANALYSIS_STRATEGY,
    MAGNETIC_METHOD_ID,
    MAGNETIC_SCHEMA_VERSION,
)
from NepTrainKit.core.audit.sro_inventory import (
    CHEMICAL_SRO_ANALYSIS_STRATEGY,
    CHEMICAL_SRO_METHOD_ID,
    CHEMICAL_SRO_SCHEMA_VERSION,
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
        assert zh_widget.sro_evidence_title.text() == "壳层磁短程序（1NN / 2NN）"
        assert zh_widget.sro_mode_selector.itemText(0) == "壳层磁短程序（1NN / 2NN）"
        assert zh_widget.sro_mode_selector.itemText(1) == "化学短程序（Warren-Cowley α）"
        assert zh_widget.sro_mode_selector.itemText(2) == "一近邻化学-磁矩耦合"

        # Switching SRO mode clears previous selection so stale indices are never emitted (Case B)
        zh_widget.sro_evidence_table.selectRow(0)
        assert zh_widget.chart_send_button.isEnabled()
        zh_widget.sro_mode_selector.setCurrentIndex(1)
        assert zh_widget.sro_evidence_title.text() == "化学短程序（Warren-Cowley α）"
        assert not zh_widget.chart_send_button.isEnabled()
        assert zh_widget._selected_chart_indices == []
    finally:
        _dispose(zh_widget)
        app.removeTranslator(translator)


def _make_nonmagnetic_cuau_structures():
    """Build pure non-magnetic Cu-Au alloy structures (no spin field): ordered B2 + clustered slab + pure Cu."""
    a = 3.0
    positions = []
    ordered_symbols = []
    clustered_symbols = []
    for i in range(4):
        for j in range(2):
            for k in range(2):
                positions.append([i * a, j * a, k * a])
                ordered_symbols.append("Cu")
                clustered_symbols.append("Cu" if i < 2 else "Au")
                positions.append([(i + 0.5) * a, (j + 0.5) * a, (k + 0.5) * a])
                ordered_symbols.append("Au")
                clustered_symbols.append("Cu" if i < 2 else "Au")

    cell = np.diag([4.0 * a, 2.0 * a, 2.0 * a])
    ordered = Atoms(symbols=ordered_symbols, positions=positions, cell=cell, pbc=True)
    clustered = Atoms(symbols=clustered_symbols, positions=positions, cell=cell, pbc=True)
    pure_cu = Atoms(symbols=["Cu"] * len(positions), positions=positions, cell=cell, pbc=True)
    return [
        ase_atoms_to_structure(ordered),
        ase_atoms_to_structure(clustered),
        ase_atoms_to_structure(pure_cu),
    ]


class _FakeResultData:
    """Minimal ResultData-like adapter for testing build_training_set_audit end-to-end."""

    def __init__(self, structures):
        self._geom_cache = StructureGeometryCache(structures)
        self.structure = SimpleNamespace(
            all_data=list(structures),
            now_data=list(structures),
            now_indices=np.arange(len(structures), dtype=np.int64),
            geometry_snapshot=self._geom_cache.snapshot,
        )
        self.nep_txt_path = None
        self.data_xyz_path = None
        self.descriptor_path = None


def test_nonmagnetic_alloy_chemical_sro_end_to_end_audit_cache_report_and_ui(tmp_path):
    app = QApplication.instance() or QApplication([])
    structures = _make_nonmagnetic_cuau_structures()
    for s in structures:
        assert "spin" not in s.atomic_properties

    dataset = _FakeResultData(structures)
    result = build_training_set_audit(dataset, dataset_id="nonmag-cuau")

    # 1. Core chemical_sro_inventory analyzes 2 multi-element alloys and skips 1 pure Cu frame
    assert result.magnetic_inventory is not None
    assert result.magnetic_inventory.analyzed_structure_count == 0
    sro_inv = result.chemical_sro_inventory
    assert sro_inv is not None
    assert sro_inv.analyzed_structure_count == 2
    assert sro_inv.skipped_single_element_count == 1

    by_source = {
        s.source_index: s
        for p in sro_inv.composition_points
        for s in p.structures
    }
    assert set(by_source) == {0, 1}
    assert chemical_sro_partition_label(by_source[0]) == "sro_ordered"
    assert chemical_sro_partition_label(by_source[1]) == "sro_clustered"

    # Persistent JSONL.gz cache round-trip
    cache = TrainingSetEvidenceCache(tmp_path, "cuau.xyz", "ds-cuau", "sc-cuau")
    assert cache.save_chemical_sro(sro_inv)
    reloaded = cache.load_chemical_sro(
        schema_version=CHEMICAL_SRO_SCHEMA_VERSION,
        method_id=CHEMICAL_SRO_METHOD_ID,
        analysis_strategy=CHEMICAL_SRO_ANALYSIS_STRATEGY,
    )
    assert reloaded == sro_inv

    # 2. HTML report and JSON summary expose standalone chemical SRO despite zero spin frames
    html = render_audit_report_html(result)
    assert "Shell-resolved chemical SRO (Warren-Cowley α)" in html
    assert "Cu → Au" in html

    payload = build_audit_summary_payload(result)
    chem_sro_json = payload["overview"]["chemical_sro"]
    assert chem_sro_json["status"] == "complete"
    assert chem_sro_json["analyzed_structure_count"] == 2
    assert chem_sro_json["skipped_single_element_count"] == 1
    assert chem_sro_json["regimes"]["sro_ordered"] == 1
    assert chem_sro_json["regimes"]["sro_clustered"] == 1
    assert chem_sro_json["regimes"]["sro_single_element"] == 1
    assert any(item["pair"] == "Cu-Au" and item["shell"] == 1 for item in chem_sro_json["shell_chemical_pairs"])

    # 3. Audit UI (English + Chinese) shows Chemical SRO check area, Composition Map coloring & drilldown
    en_widget = TrainingSetAuditWidget()
    emitted: list[list[int]] = []
    try:
        en_widget.selectStructuresSignal.connect(lambda idxs: emitted.append(list(idxs)))
        en_widget.set_result(result)

        # Composition Map dropdown includes chemical SRO coloring
        modes = [
            en_widget.composition_view_selector.itemData(i)
            for i in range(en_widget.composition_view_selector.count())
        ]
        assert "chemical_sro" in modes
        en_widget.composition_view_selector.setCurrentIndex(modes.index("chemical_sro"))
        comp_plot = en_widget._composition_plot("Cu")
        assert comp_plot is not None and comp_plot["kind"] == "composition_phase_stacks"
        assert comp_plot["id"] == "inventory:composition-chemical-sro:Cu"

        # Composition Map summary renders chemical SRO even without spin!
        en_widget._render_phase_summary()
        summary_html = en_widget.composition_phase_summary_label.text()
        assert "Shell-resolved chemical SRO (Warren-Cowley α)" in summary_html
        assert "Cu → Au" in summary_html

        # Dimension rail has dedicated "chemical_sro_evidence" item
        sro_row = next(
            row
            for row in range(en_widget.dimension_list.count())
            if en_widget.dimension_list.item(row).data(Qt.ItemDataRole.UserRole)
            == "chemical_sro_evidence"
        )
        en_widget.dimension_list.setCurrentRow(sro_row)

        assert not en_widget.sro_evidence_panel.isHidden()
        assert en_widget.sro_mode_selector.currentData() == "chemical_sro"
        assert en_widget.sro_evidence_table.rowCount() >= 2
        plot_ids = {plot["id"] for plot in en_widget._active_plots}
        assert "chemical_sro_evidence:overall" in plot_ids
        assert "chemical_sro_evidence:phase_to_sro" in plot_ids

        # Clicking a chemical SRO row selects matching multi-element frames (0, 1) and emits signal
        en_widget.sro_evidence_table.selectRow(0)
        assert en_widget.chart_send_button.isEnabled()
        en_widget._emit_chart_structures()
        assert emitted and emitted[-1] == [0, 1]
    finally:
        _dispose(en_widget)

    translator = QTranslator(app)
    assert translator.load(str(ZH_QM_PATH))
    app.installTranslator(translator)
    zh_widget = TrainingSetAuditWidget()
    try:
        zh_widget.set_result(result)
        sro_row = next(
            row
            for row in range(zh_widget.dimension_list.count())
            if zh_widget.dimension_list.item(row).data(Qt.ItemDataRole.UserRole)
            == "chemical_sro_evidence"
        )
        assert zh_widget.dimension_list.item(sro_row).text().startswith("化学短程序\n")
        assert zh_widget._chemical_sro_display_name("sro_ordered") == "化学有序（α₁ ≤ -0.10）"
        assert zh_widget._chemical_sro_display_name("sro_clustered") == "化学偏聚（α₁ ≥ +0.10）"
    finally:
        _dispose(zh_widget)
        app.removeTranslator(translator)


def test_single_element_dataset_skips_chemical_sro_dimension_item():
    app = QApplication.instance() or QApplication([])
    pure_cu = [_make_nonmagnetic_cuau_structures()[2]]
    result = build_training_set_audit(_FakeResultData(pure_cu), dataset_id="pure-cu")

    assert result.chemical_sro_inventory is not None
    assert result.chemical_sro_inventory.analyzed_structure_count == 0
    assert result.chemical_sro_inventory.skipped_single_element_count == 1
    assert result.overview_metrics["chemical_sro_inventory"]["status"] == "single-element"

    widget = TrainingSetAuditWidget()
    try:
        widget.set_result(result)
        dim_ids = [
            widget.dimension_list.item(r).data(Qt.ItemDataRole.UserRole)
            for r in range(widget.dimension_list.count())
        ]
        assert "chemical_sro_evidence" not in dim_ids
    finally:
        _dispose(widget)


def test_chemical_sro_reuses_magnetic_inventory_without_duplicate_native_pass(monkeypatch):
    import NepTrainKit.core.audit.sro_inventory as sro_inv_mod

    structures = _make_b2_feco_structures()
    # Add a third non-magnetic FeCo frame (no spin) to form a mixed dataset
    nonmag = _make_nonmagnetic_cuau_structures()[0]
    all_structures = [*structures, nonmag]
    indexed = [(i, s) for i, s in enumerate(all_structures)]
    records = records_from_indexed_structures(indexed)
    inventory = build_dataset_inventory(records)
    geom = StructureGeometryCache(all_structures).snapshot((0, 1, 2))
    mag_inv, _ = build_magnetic_inventory(geom, inventory, all_structures)

    calls: list[int] = []
    orig_analyze = sro_inv_mod._analyze_structure_chemical_sro

    def _spy(*args, **kwargs):
        calls.append(int(args[1]))
        return orig_analyze(*args, **kwargs)

    monkeypatch.setattr(sro_inv_mod, "_analyze_structure_chemical_sro", _spy)
    chem_inv, _ = build_chemical_sro_inventory(
        geom, inventory, magnetic_inventory=mag_inv
    )
    # Frames 0 & 1 were reused from magnetic_inventory; only non-spin frame 2 ran C++!
    assert calls == [2]
    assert chem_inv.analyzed_structure_count == 3
    summary = summarize_chemical_sro_inventory(chem_inv)
    assert summary is not None and summary.shell_chemical_pairs


def test_evidence_cache_has_no_duplicate_chemical_sro_helpers():
    import ast

    cache_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "NepTrainKit"
        / "core"
        / "audit"
        / "evidence_cache.py"
    )
    tree = ast.parse(cache_path.read_text(encoding="utf-8-sig"))
    names = [node.name for node in tree.body if isinstance(node, ast.FunctionDef)]
    assert names.count("_chemical_sro_structure") == 1
    assert names.count("_chemical_sro_point") == 1


def test_per_structure_in_memory_cache_reuses_surviving_frames_after_deletion(monkeypatch):
    from NepTrainKit.core.audit import (
        build_phase_inventory,
        magnetic_inventory as mag_inv_mod,
        phase_inventory as phase_inv_mod,
        sro_inventory as sro_inv_mod,
    )

    feco = _make_b2_feco_structures()
    cuau = _make_nonmagnetic_cuau_structures()[0]
    all_structures = [*feco, cuau]
    geom_cache = StructureGeometryCache(all_structures)

    # Full pass over (0, 1, 2) populates per-source_index caches on StructureGeometryCache.
    full_indexed = [(i, all_structures[i]) for i in (0, 1, 2)]
    full_inv = build_dataset_inventory(records_from_indexed_structures(full_indexed))
    full_geom = geom_cache.snapshot((0, 1, 2))
    phase_full, _ = build_phase_inventory(full_geom, full_inv, cache_owner=geom_cache)
    mag_full, _ = build_magnetic_inventory(full_geom, full_inv, all_structures, cache_owner=geom_cache)
    sro_full, _ = build_chemical_sro_inventory(
        full_geom, full_inv, magnetic_inventory=mag_full, cache_owner=geom_cache
    )
    assert phase_full.analyzed_structure_count == 3
    assert mag_full.analyzed_structure_count == 2
    assert sro_full.analyzed_structure_count == 3

    # Delete frame 1 -> new scope (0, 2) has a different scope_fingerprint,
    # yet ZERO per-frame analyzers should run because per-source_index evidence is cached!
    phase_calls: list[int] = []
    mag_calls: list[int] = []
    sro_calls: list[int] = []

    orig_phase = phase_inv_mod._classify_structure_arrays
    orig_mag = mag_inv_mod._analyze_structure
    orig_sro = sro_inv_mod._analyze_structure_chemical_sro

    def _spy_phase(*args, **kwargs):
        phase_calls.append(1)
        return orig_phase(*args, **kwargs)

    def _spy_mag(*args, **kwargs):
        mag_calls.append(1)
        return orig_mag(*args, **kwargs)

    def _spy_sro(*args, **kwargs):
        sro_calls.append(1)
        return orig_sro(*args, **kwargs)

    monkeypatch.setattr(phase_inv_mod, "_classify_structure_arrays", _spy_phase)
    monkeypatch.setattr(mag_inv_mod, "_analyze_structure", _spy_mag)
    monkeypatch.setattr(sro_inv_mod, "_analyze_structure_chemical_sro", _spy_sro)

    sub_indexed = [(i, all_structures[i]) for i in (0, 2)]
    sub_inv = build_dataset_inventory(records_from_indexed_structures(sub_indexed))
    sub_geom = geom_cache.snapshot((0, 2))

    phase_sub, phase_hit = build_phase_inventory(sub_geom, sub_inv, cache_owner=geom_cache)
    mag_sub, mag_hit = build_magnetic_inventory(sub_geom, sub_inv, all_structures, cache_owner=geom_cache)
    sro_sub, sro_hit = build_chemical_sro_inventory(
        sub_geom, sub_inv, magnetic_inventory=mag_sub, cache_owner=geom_cache
    )

    assert phase_calls == []
    assert mag_calls == []
    assert sro_calls == []
    assert phase_hit is True
    assert mag_hit is True
    assert sro_hit is True
    assert phase_sub.analyzed_structure_count == 2
    assert mag_sub.analyzed_structure_count == 1
    assert sro_sub.analyzed_structure_count == 2
    assert {
        s.source_index for p in phase_sub.composition_points for s in p.structures
    } == {0, 2}
    assert {
        s.source_index for p in mag_sub.composition_points for s in p.structures
    } == {0}
    assert {
        s.source_index for p in sro_sub.composition_points for s in p.structures
    } == {0, 2}

    # Mutating spin on frame 0 invalidates ONLY frame 0, not unaffected frame 1.
    all_structures[0].atomic_properties["spin"] = (
        np.asarray(all_structures[0].atomic_properties["spin"], dtype=np.float64) * 0.5
    )
    mag_calls.clear()
    inv_01 = build_dataset_inventory(records_from_indexed_structures([(0, all_structures[0]), (1, all_structures[1])]))
    geom_01 = geom_cache.snapshot((0, 1))
    mag_mut, mag_mut_hit = build_magnetic_inventory(geom_01, inv_01, all_structures, cache_owner=geom_cache)
    assert len(mag_calls) == 1
    assert mag_mut_hit is False
    assert mag_mut.analyzed_structure_count == 2


def test_per_structure_disk_cache_reuses_surviving_frames_across_fresh_result_data(tmp_path, monkeypatch):
    from NepTrainKit.core.audit import (
        magnetic_inventory as mag_inv_mod,
        phase_inventory as phase_inv_mod,
        sro_inventory as sro_inv_mod,
    )
    from NepTrainKit.core.audit.engine import complete_structure_evidence

    feco = _make_b2_feco_structures()
    cuau = _make_nonmagnetic_cuau_structures()[0]
    all_structures = [*feco, cuau]
    xyz_path = tmp_path / "alloy.xyz"
    xyz_path.write_text("dummy\n", encoding="utf-8")

    class _VersionedResultData:
        def __init__(self, structs, active_indices, version):
            self._geom_cache = StructureGeometryCache(structs)
            self.structure = SimpleNamespace(
                all_data=list(structs),
                now_data=[structs[i] for i in active_indices],
                now_indices=np.asarray(active_indices, dtype=np.int64),
                data=SimpleNamespace(version=version),
                _geometry_cache=self._geom_cache,
                geometry_snapshot=self._geom_cache.snapshot,
            )
            self.nep_txt_path = None
            self.data_xyz_path = xyz_path
            self.descriptor_path = tmp_path / "descriptor.out"

    full_ds = _VersionedResultData(all_structures, [0, 1, 2], version=1)
    base_full = build_training_set_audit(
        full_ds,
        dataset_id="alloy.xyz",
        include_phase_inventory=False,
        include_magnetic_inventory=False,
        include_chemical_sro_inventory=False,
    )
    completed_full = complete_structure_evidence(full_ds, base_full)
    assert completed_full.phase_inventory is not None
    assert completed_full.magnetic_inventory is not None
    assert completed_full.chemical_sro_inventory is not None

    # Simulate deleting frame 1 in a fresh ResultData (brand-new in-memory StructureGeometryCache
    # AND incremented structure.data.version which changes both dataset & scope fingerprints!).
    sub_ds = _VersionedResultData(all_structures, [0, 2], version=2)
    base_sub = build_training_set_audit(
        sub_ds,
        dataset_id="alloy.xyz",
        include_phase_inventory=False,
        include_magnetic_inventory=False,
        include_chemical_sro_inventory=False,
    )
    assert base_sub.fingerprints.scope != base_full.fingerprints.scope
    assert base_sub.fingerprints.dataset != base_full.fingerprints.dataset

    phase_calls: list[int] = []
    mag_calls: list[int] = []
    sro_calls: list[int] = []

    orig_phase = phase_inv_mod._classify_structure_arrays
    orig_mag = mag_inv_mod._analyze_structure
    orig_sro = sro_inv_mod._analyze_structure_chemical_sro

    monkeypatch.setattr(phase_inv_mod, "_classify_structure_arrays", lambda *a, **k: (phase_calls.append(1), orig_phase(*a, **k))[1])
    monkeypatch.setattr(mag_inv_mod, "_analyze_structure", lambda *a, **k: (mag_calls.append(1), orig_mag(*a, **k))[1])
    monkeypatch.setattr(sro_inv_mod, "_analyze_structure_chemical_sro", lambda *a, **k: (sro_calls.append(1), orig_sro(*a, **k))[1])

    completed_sub = complete_structure_evidence(sub_ds, base_sub)
    assert phase_calls == []
    assert mag_calls == []
    assert sro_calls == []
    assert completed_sub.phase_inventory.analyzed_structure_count == 2
    assert completed_sub.magnetic_inventory.analyzed_structure_count == 1
    assert completed_sub.chemical_sro_inventory.analyzed_structure_count == 2
    assert completed_sub.overview_metrics["phase_inventory"]["cache_hit"] is True
    assert completed_sub.overview_metrics["magnetic_inventory"]["cache_hit"] is True
    assert completed_sub.overview_metrics["chemical_sro_inventory"]["cache_hit"] is True
