#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Tests for Show NEP interactive Phase Space & potential-error visualization."""
from __future__ import annotations

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from NepTrainKit.config import Config
from NepTrainKit.core.io.selection import NepPlotData
from NepTrainKit.core.structure import Structure
from NepTrainKit.ui.views.show_nep.phase_space import (
    CONFIG_SECTION,
    PHASE_SPACE_DATASET_INDEX,
    PhaseSpacePlotDataset,
    PhaseSpacePrefs,
    PhaseSpaceTelemetry,
    load_phase_space_prefs,
    matching_preset_key,
    save_phase_space_prefs,
)
from NepTrainKit.ui.widgets.phase_space_bar import PhaseSpaceControlBar


@pytest.fixture(scope="module")
def app():
    instance = QApplication.instance()
    if instance is None:
        instance = QApplication([])
    return instance


def _make_structure(a: float, energy_per_atom: float, fmax: float, cfg: str, mz: float | None = None):
    lat = np.diag([a, a, a]).astype(np.float32)
    pos = np.array([[0.0, 0.0, 0.0], [a * 0.5, a * 0.5, a * 0.5]], dtype=np.float32)
    forces = np.array([[fmax, 0.0, 0.0], [-fmax, 0.0, 0.0]], dtype=np.float32)
    props = {
        "species": np.array(["Fe", "Fe"], dtype=str),
        "pos": pos,
        "forces": forces,
    }
    if mz is not None:
        props["spin"] = np.array([[0.0, 0.0, mz], [0.0, 0.0, mz]], dtype=np.float32)
    return Structure(
        lat,
        props,
        [],
        {"energy": float(energy_per_atom * 2), "Config_type": cfg, "pbc": "T T T"},
    )


class _DummyStructHolder:
    def __init__(self, frames):
        self.all_data = np.array(frames, dtype=object)
        self.data = type("D", (), {"mask_array": np.ones(len(frames), dtype=bool)})()


class _DummyResultData:
    def __init__(self, frames, *, with_predictions: bool = True, model_name: str = "nep89.txt"):
        self.structure = _DummyStructHolder(frames)
        self.prediction_source = "nep" if with_predictions else "none"
        self.prediction_model_name = model_name if with_predictions else ""
        if with_predictions:
            e_ref = np.array([f.per_atom_energy for f in frames], dtype=np.float64)
            e_pred = e_ref + np.array([0.002, 0.005, 0.010, 0.080, 0.045][: len(frames)])
            self.energy = NepPlotData(np.column_stack([e_pred, e_ref]), title="energy")
            f_rows = []
            f_groups = []
            for idx, frame in enumerate(frames):
                rf = np.asarray(frame.forces, dtype=np.float64)
                pf = rf + (0.40 if idx == 3 else 0.05)
                f_rows.append(np.hstack([pf, rf]))
                f_groups.extend([idx] * len(rf))
            self.force = NepPlotData(np.vstack(f_rows), index_list=f_groups, title="force")
        else:
            self.energy = None
            self.force = None
        self.virial = None
        self.mforce = None


def test_phase_space_telemetry_extracts_physics_and_potential_errors():
    frames = [
        _make_structure(2.85, -8.30, 0.4, "bcc", mz=2.2),
        _make_structure(2.90, -8.25, 0.8, "bcc", mz=2.1),
        _make_structure(2.95, -8.18, 1.2, "bcc", mz=2.3),
        _make_structure(2.88, -7.45, 4.5, "fcc-lcao", mz=0.9),
        _make_structure(2.92, -7.40, 3.2, "fcc-lcao", mz=1.0),
    ]
    res = _DummyResultData(frames, with_predictions=True, model_name="nep89.txt")
    tel = PhaseSpaceTelemetry(res)

    assert tel.has_predictions is True
    assert tel.model_label == "nep89.txt"
    avail_axes = {spec.key for spec in tel.available_axes()}
    assert {"volume_per_atom", "energy_per_atom", "max_force", "mean_moment"}.issubset(avail_axes)
    assert {"energy_err_abs", "energy_err_signed", "force_err_max", "force_err_rmse"}.issubset(avail_axes)
    assert pytest.approx(tel.arrays["energy_err_abs"][3], rel=1e-3) == 80.0
    assert tel.arrays["force_err_max"][3] > tel.arrays["force_err_max"][0]

    # Reference-only dataset exposes physics axes but cleanly omits error axes
    ref_res = _DummyResultData(frames, with_predictions=False)
    ref_tel = PhaseSpaceTelemetry(ref_res)
    assert ref_tel.has_predictions is False
    ref_axes = {spec.key for spec in ref_tel.available_axes()}
    assert "volume_per_atom" in ref_axes
    assert "energy_err_abs" not in ref_axes


def test_phase_space_dataset_zorder_spotlight_log_and_delete_mask():
    frames = [
        _make_structure(2.85, -8.30, 0.4, "bcc"),
        _make_structure(2.90, -8.25, 0.8, "bcc"),
        _make_structure(2.95, -8.18, 1.2, "bcc"),
        _make_structure(2.88, -7.45, 4.5, "fcc-lcao"),
        _make_structure(2.92, -7.40, 3.2, "fcc-lcao"),
    ]
    res = _DummyResultData(frames, with_predictions=True)
    tel = PhaseSpaceTelemetry(res)
    ds = PhaseSpacePlotDataset(tel.count)

    # Continuous error coloring draws highest-error frame (#3: 80 meV/atom) LAST (on top!)
    ds.update_from_telemetry(
        tel,
        res,
        x_key="volume_per_atom",
        y_key="energy_err_abs",
        color_key="energy_err_abs",
        y_log=True,
        clip_p99=False,
    )
    assert ds.point_colors.shape == (5, 4)
    assert int(ds.point_draw_order[-1]) == 3
    assert ds.active_y_log is True
    assert ds.colorbar_info is not None
    assert ds.get_max_error_index(2)[0] == 3

    # Categorical spotlighting places isolated group ('fcc-lcao': 3, 4) LAST and dims others
    ds.update_from_telemetry(
        tel,
        res,
        x_key="volume_per_atom",
        y_key="energy_per_atom",
        color_key="config_type",
        highlight_group_id="fcc-lcao",
    )
    assert set(ds.point_draw_order[-2:].tolist()) == {3, 4}
    assert ds.point_colors[0, 3] < 0.3  # dimmed bcc alpha
    assert ds.point_colors[3, 3] > 0.9  # bright highlighted fcc-lcao

    # Syncing a deleted frame removes it from active mask and legend counts
    res.structure.data.mask_array[3] = False
    ds.update_from_telemetry(
        tel,
        res,
        x_key="volume_per_atom",
        y_key="energy_per_atom",
        color_key="config_type",
    )
    assert ds.num == 4
    lcao_entry = next(e for e in ds.legend_entries if e.group_id == "fcc-lcao")
    assert lcao_entry.count == 1
    assert lcao_entry.structure_indices == (4,)


def test_phase_space_prefs_roundtrip_config_persistence():
    original = load_phase_space_prefs()
    try:
        custom = PhaseSpacePrefs(
            x_axis="volume_per_atom",
            y_axis="energy_err_abs",
            color_by="force_err_max",
            y_log=True,
            clip_p99=False,
        )
        save_phase_space_prefs(custom)
        reloaded = load_phase_space_prefs()
        assert reloaded == custom
        assert matching_preset_key("volume_per_atom", "energy_err_abs") == "v_de"
        assert matching_preset_key("num_atoms", "force_err_rmse") == "custom"
    finally:
        save_phase_space_prefs(original)


def test_phase_space_control_bar_sync_and_signals(app):
    frames = [
        _make_structure(2.85, -8.30, 0.4, "bcc"),
        _make_structure(2.88, -7.45, 4.5, "fcc-lcao"),
    ]
    res = _DummyResultData(frames, with_predictions=True)
    tel = PhaseSpaceTelemetry(res)
    ds = PhaseSpacePlotDataset(tel.count)
    ds.update_from_telemetry(tel, res, x_key="volume_per_atom", y_key="energy_per_atom", color_key="config_type")

    bar = PhaseSpaceControlBar()
    changed = []
    isolated = []
    bar.configChanged.connect(lambda: changed.append((bar.current_x_key, bar.current_y_key, bar.current_color_key)))
    bar.groupHighlightToggled.connect(isolated.append)

    bar.populate_options(
        presets=tel.available_presets(),
        axes=tel.available_axes(),
        colors=tel.available_colors(),
        x_key=ds.active_x_key,
        y_key=ds.active_y_key,
        color_key=ds.active_color_key,
        y_log=False,
        clip_p99=True,
    )
    bar.update_legend(entries=ds.legend_entries, colorbar=ds.colorbar_info, highlight_group_id="")
    assert len(bar._legend_chips) == 2
    assert bar.colorbar_widget.isHidden()

    # Clicking first legend chip emits highlight request
    bar._legend_chips[0].click()
    assert len(isolated) == 1 and isolated[0] in {"bcc", "fcc-lcao"}

    # Switching preset to V-|ΔE| updates X/Y combos and emits configChanged
    idx_vde = bar.preset_combo.findData("v_de")
    assert idx_vde >= 0
    bar.preset_combo.setCurrentIndex(idx_vde)
    assert bar.current_x_key == "volume_per_atom"
    assert bar.current_y_key == "energy_err_abs"
    assert bar.log_y_toggle.isEnabled()
    assert changed[-1][:2] == ("volume_per_atom", "energy_err_abs")
    assert PHASE_SPACE_DATASET_INDEX == 9999
    bar.close()


def test_phase_space_telemetry_spin_and_spin_force_oxide_fm_vs_afm():
    """Verify non-magnetic atoms don't dilute |m|, FM/AFM separate via |M|, and spin_force errors work."""
    lat = np.diag([4.0, 4.0, 4.0]).astype(np.float32)
    pos = np.array(
        [[0.0, 0.0, 0.0], [2.0, 2.0, 2.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]],
        dtype=np.float32,
    )
    # 2 Fe (magnetic) + 2 O (non-magnetic spin=0) -> mimics BiFeO3 / oxide spin datasets!
    fm_struct = Structure(
        lat,
        {
            "species": np.array(["Fe", "Fe", "O", "O"], dtype=str),
            "pos": pos,
            "forces": np.zeros((4, 3), dtype=np.float32),
            "spin": np.array([[0, 0, 4.0], [0, 0, 4.0], [0, 0, 0.0], [0, 0, 0.0]], dtype=np.float32),
            "force_mag": np.array([[0.2, 0, 0], [0.1, 0, 0], [0, 0, 0], [0, 0, 0]], dtype=np.float32),
        },
        [],
        {"energy": -32.0, "Config_type": "FM", "pbc": "T T T"},
    )
    afm_struct = Structure(
        lat,
        {
            "species": np.array(["Fe", "Fe", "O", "O"], dtype=str),
            "pos": pos,
            "forces": np.zeros((4, 3), dtype=np.float32),
            "spin": np.array([[0, 0, 4.0], [0, 0, -4.0], [0, 0, 0.0], [0, 0, 0.0]], dtype=np.float32),
            "force_mag": np.array([[0.5, 0, 0], [-0.5, 0, 0], [0, 0, 0], [0, 0, 0]], dtype=np.float32),
        },
        [],
        {"energy": -32.4, "Config_type": "AFM", "pbc": "T T T"},
    )

    class _SpinResultData:
        def __init__(self, frames):
            self.structure = _DummyStructHolder(frames)
            self.prediction_source = "nep"
            self.prediction_model_name = "spin_nep.txt"
            self.energy = NepPlotData(np.array([[-7.98, -8.0], [-8.05, -8.1]], dtype=np.float64), title="energy")
            self.force = None
            self.virial = None
            # Real NepTrainResultData exposes ``spin_force`` (NOT ``mforce``)!
            ref_mf = np.array(
                [
                    [0.2, 0.0, 0.0],
                    [0.1, 0.0, 0.0],
                    [np.nan, np.nan, np.nan],
                    [np.nan, np.nan, np.nan],
                    [0.5, 0.0, 0.0],
                    [-0.5, 0.0, 0.0],
                    [np.nan, np.nan, np.nan],
                    [np.nan, np.nan, np.nan],
                ],
                dtype=np.float64,
            )
            pred_mf = ref_mf.copy()
            pred_mf[0, 0] += 0.04  # FM frame max |ΔFm| = 0.04
            pred_mf[4, 0] += 0.25  # AFM frame max |ΔFm| = 0.25
            self.spin_force = NepPlotData(
                np.hstack([pred_mf, ref_mf]),
                index_list=[0, 0, 0, 0, 1, 1, 1, 1],
                title="mforce",
            )

    res = _SpinResultData([fm_struct, afm_struct])
    tel = PhaseSpaceTelemetry(res)

    # Non-magnetic O atoms MUST NOT dilute |m| from 4.0 down to 2.0!
    assert pytest.approx(tel.arrays["mean_moment"][0], abs=1e-5) == 4.0
    assert pytest.approx(tel.arrays["mean_moment"][1], abs=1e-5) == 4.0
    # FM has |M|=4.0 (net ratio=1.0, collinearity=1.0); collinear AFM has |M|=0.0 (net ratio=0.0, collinearity=1.0)!
    assert pytest.approx(tel.arrays["net_magnetization"][0], abs=1e-5) == 4.0
    assert pytest.approx(tel.arrays["net_magnetization"][1], abs=1e-5) == 0.0
    assert pytest.approx(tel.arrays["spin_alignment"][0], abs=1e-5) == 1.0
    assert pytest.approx(tel.arrays["spin_alignment"][1], abs=1e-5) == 0.0
    assert pytest.approx(tel.arrays["spin_collinearity"][0], abs=1e-5) == 1.0
    assert pytest.approx(tel.arrays["spin_collinearity"][1], abs=1e-5) == 1.0
    # DFT magnetic force |Fm|max extracted from force_mag
    assert pytest.approx(tel.arrays["max_mforce"][0], abs=1e-5) == 0.2
    assert pytest.approx(tel.arrays["max_mforce"][1], abs=1e-5) == 0.5
    # Spin NEP prediction errors extracted from ``result_data.spin_force``!
    assert pytest.approx(tel.arrays["mforce_err_max"][0], abs=1e-5) == 0.04
    assert pytest.approx(tel.arrays["mforce_err_max"][1], abs=1e-5) == 0.25
    assert "fm_dfm" in {p.key for p in tel.available_presets()}
    assert "e_mnet" in {p.key for p in tel.available_presets()}
    assert "m_de" in {p.key for p in tel.available_presets()}


def test_p0_1_sparse_ward_revoke_does_not_resurrect_deleted_frame():
    """P0-1: Deleting a frame missing from sparse Ward then revoking once must keep earlier deletion."""
    from NepTrainKit.core.io.selection import StructureData, remove_across_datasets

    frames = [_make_structure(2.85 + 0.05 * i, -8.0 + 0.5 * i, 1.0, "A") for i in range(5)]
    structure = StructureData(np.array(frames, dtype=object))
    # Sparse Ward dataset intentionally omits structure #1 -> rows [0, 2, 3, 4]
    ward = NepPlotData(
        np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]], dtype=np.float32),
        index_list=[0, 2, 3, 4],
        title="ward",
    )

    remove_across_datasets(structure, [ward], [0])
    assert structure.now_indices.tolist() == [1, 2, 3, 4]
    assert ward.structure_index.tolist() == [2, 3, 4]

    # Delete #1 (absent from Ward) -> Ward must push an aligned empty undo slot
    remove_across_datasets(structure, [ward], [1])
    assert structure.now_indices.tolist() == [2, 3, 4]
    assert ward.structure_index.tolist() == [2, 3, 4]

    # Undo once -> #1 returns in structure, while #0 MUST stay deleted in BOTH structure & Ward!
    structure.revoke()
    ward.revoke()
    assert structure.now_indices.tolist() == [1, 2, 3, 4]
    assert ward.structure_index.tolist() == [2, 3, 4]

    # Second undo -> #0 returns in both
    structure.revoke()
    ward.revoke()
    assert structure.now_indices.tolist() == [0, 1, 2, 3, 4]
    assert ward.structure_index.tolist() == [0, 2, 3, 4]


def test_p0_2_norm_mode_uses_raw_atomic_vectors_for_force_and_mforce_errors():
    """P0-2: Opposite forces (+1,0,0) vs (-1,0,0) must yield |ΔF|=2.0 even when display plot is Norm."""
    frame = _make_structure(2.85, -9.0, 1.0, "bcc", mz=2.0)
    raw_f_ref = np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float64)
    raw_f_pred = -raw_f_ref  # completely opposite direction, identical norm!
    raw_mf_ref = np.array([[0.5, 0.0, 0.0], [-0.5, 0.0, 0.0]], dtype=np.float64)
    raw_mf_pred = -raw_mf_ref

    class _NormResultData:
        def __init__(self):
            self.structure = _DummyStructHolder([frame])
            self.prediction_source = "deepmd_imported"
            self.prediction_model_name = "DeepMD"
            self.energy = None
            self.virial = None
            # Display plots collapsed to per-structure norms (pred == ref == 1.0 -> diff 0!)
            self.force = NepPlotData(np.array([[1.0, 1.0]], dtype=np.float64), index_list=[0], title="force")
            self.mforce = NepPlotData(np.array([[0.5, 0.5]], dtype=np.float64), index_list=[0], title="mforce")
            # Raw 3-col atomic vector backing datasets
            self._force_vector_dataset = NepPlotData(
                np.hstack([raw_f_pred, raw_f_ref]), index_list=[0, 0], title="force"
            )
            self._mforce_vector_dataset = NepPlotData(
                np.hstack([raw_mf_pred, raw_mf_ref]), index_list=[0, 0], title="mforce"
            )

    tel = PhaseSpaceTelemetry(_NormResultData())
    assert pytest.approx(tel.arrays["force_err_max"][0], abs=1e-6) == 2.0
    assert pytest.approx(tel.arrays["force_err_rmse"][0], abs=1e-5) == np.sqrt(4.0 / 3.0)
    assert pytest.approx(tel.arrays["mforce_err_max"][0], abs=1e-6) == 1.0
    assert pytest.approx(tel.arrays["mforce_err_rmse"][0], abs=1e-5) == np.sqrt(1.0 / 3.0)


def test_p0_3_mismatched_out_never_overwrites_structure_energy_and_external_label_is_honest():
    """P0-3: Mismatched .out must not fabricate missing structure energy or pretend to be nep.txt."""
    from pathlib import Path

    f0 = _make_structure(2.85, -9.0, 1.0, "A")
    # Frame #1 has NO energy label
    f1 = Structure(
        np.diag([2.9, 2.9, 2.9]).astype(np.float32),
        {"species": np.array(["Fe", "Fe"]), "pos": np.array([[0, 0, 0], [1.45, 1.45, 1.45]], dtype=np.float32)},
        [],
        {"Config_type": "A", "pbc": "T T T"},
    )

    class _MismatchedResult:
        def __init__(self):
            self.structure = _DummyStructHolder([f0, f1])
            self.prediction_source = "nep_external"
            self.prediction_model_name = None
            self.nep_txt_path = Path("/tmp/neighboring/nep.txt")
            # Wrong reference values (0.0 and 1.0 instead of -9.0 and missing)
            self.energy = NepPlotData(
                np.array([[0.5, 0.0], [1.5, 1.0]], dtype=np.float64),
                index_list=[0, 1],
                title="energy",
            )
            self.force = None
            self.virial = None
            self.mforce = None

    tel = PhaseSpaceTelemetry(_MismatchedResult())
    assert tel.model_label == "External .out (unverified)"
    assert pytest.approx(tel.arrays["energy_per_atom"][0], abs=1e-6) == -9.0
    assert np.isnan(tel.arrays["energy_per_atom"][1])
    assert "energy_err_signed" not in tel.arrays
    assert "energy_err_abs" not in tel.arrays


def test_p0_5_p0_6_strict_error_ranking_true_isolation_overlap_pick_and_negative_sentinel(app):
    """P0-5 & P0-6: Top-N ranks real errors only; isolation scopes pick/range/lasso; -12000 survives."""
    from NepTrainKit.core.io.selection import select_structures_by_range
    from NepTrainKit.ui.canvas.vispy.canvas import (
        VispyCanvas,
        _build_subpixel_lod_indices,
        compute_smart_data_range,
    )

    frames = [
        _make_structure(2.85, -9.0, 0.4, "A", mz=2.0),
        _make_structure(2.90, -5.0, 0.8, "B", mz=2.0),
        _make_structure(2.95, -4.0, 1.2, "A", mz=2.0),
        _make_structure(2.88, -3.0, 4.5, "A", mz=2.0),
        _make_structure(2.92, -2.0, 3.2, "B", mz=2.0),
    ]
    res = _DummyResultData(frames, with_predictions=True)
    tel = PhaseSpaceTelemetry(res)
    ds = PhaseSpacePlotDataset(tel.count)

    # Default E-V plot: #0 has largest |E/atom| (-9), #3 has largest error (80 meV/atom) -> MUST pick #3!
    ds.update_from_telemetry(tel, res, x_key="volume_per_atom", y_key="energy_per_atom", color_key="config_type")
    assert ds.get_max_error_index(1) == [3]

    # Reference-only dataset has NO error metric -> MUST return [] instead of ranking by |E/atom|!
    ref_res = _DummyResultData(frames, with_predictions=False)
    ref_tel = PhaseSpaceTelemetry(ref_res)
    ref_ds = PhaseSpacePlotDataset(ref_tel.count)
    ref_ds.update_from_telemetry(ref_tel, ref_res, x_key="volume_per_atom", y_key="energy_per_atom", color_key="config_type")
    assert ref_ds.active_error_metric_key() is None
    assert ref_ds.get_max_error_index(3) == []

    # True group isolation on B ([1, 4]): range & Top-N MUST exclude dimmed A ([0, 2, 3])
    ds.update_from_telemetry(
        tel, res, x_key="volume_per_atom", y_key="energy_per_atom", color_key="config_type", highlight_group_id="B"
    )
    assert ds.is_group_isolated is True
    assert select_structures_by_range(ds, -1e6, 1e6, -1e6, 1e6, True) == [1, 4]
    assert ds.get_max_error_index(5) == [4, 1]

    # Overlapping points: all 5 sit at (num_atoms=2, mean_moment=2), color by energy_err_abs -> #3 on top
    ds.update_from_telemetry(tel, res, x_key="num_atoms", y_key="mean_moment", color_key="energy_err_abs")
    assert int(ds.point_draw_order[-1]) == 3
    canvas = VispyCanvas()
    try:
        x_ov, y_ov = ds.x, ds.y
        sids_ov = np.asarray(ds.structure_index, dtype=np.int64)
        _, picked_sid = canvas._pick_in_arrays(
            x_ov, y_ov, sids_ov, 1, None, 2.0, 2.0, 0.5, 0.5, dataset=ds
        )
        assert picked_sid == 3

        # Sub-pixel LOD with draw_order preserves the highest-error hotspot (#3) in collapsed cells!
        lod = _build_subpixel_lod_indices(
            x_ov, y_ov, [0.0, 4.0], [0.0, 4.0], grid_size=16, filter_negative_sentinel=False, draw_order=ds.point_draw_order
        )
        assert lod.tolist() == [3]

        # Extreme negative signed residual (-12000 meV/atom) MUST survive range & pick (no -10000 sentinel!)
        tel.arrays["energy_err_signed"][2] = -12000.0
        ds.update_from_telemetry(tel, res, x_key="energy_err_signed", y_key="energy_per_atom", color_key="config_type")
        xr, _yr = compute_smart_data_range(ds.x, ds.y, False, range_mode="full", filter_negative_sentinel=False)
        assert xr[0] < -12000.0
        _, picked_neg = canvas._pick_in_arrays(
            ds.x, ds.y, np.asarray(ds.structure_index, dtype=np.int64), 1, None, -12000.0, -4.0, 50.0, 0.5, dataset=ds
        )
        assert picked_neg == 2
    finally:
        canvas.close()


def test_p0_7_zero_moment_partial_nan_and_virial_parity_with_audit():
    """P0-7: Zero-moment -> NaN ratios; partial-NaN rows mark frame incomplete; virial matches Audit."""
    from NepTrainKit.core.audit.extract import _safe_virial_norm

    lat = np.diag([3.0, 3.0, 3.0]).astype(np.float32)
    pos = np.array([[0, 0, 0], [1.5, 1.5, 1.5]], dtype=np.float32)
    s_zero_mag = Structure(
        lat,
        {
            "species": np.array(["Fe", "Fe"], dtype=str),
            "pos": pos,
            "forces": np.array([[1.0, 0.0, 0.0], [np.nan, 0.0, 0.0]], dtype=np.float32),
            "spin": np.zeros((2, 3), dtype=np.float32),
        },
        [],
        {"energy": -16.0, "virial": np.arange(9, dtype=np.float64), "Config_type": "NM", "pbc": "T T T"},
    )

    class _PartialRes:
        def __init__(self):
            self.structure = _DummyStructHolder([s_zero_mag])
            self.prediction_source = "nep"
            self.prediction_model_name = "nep.txt"
            self.energy = None
            self.virial = None
            self.mforce = None
            # Atom 0 exact match (diff 0), atom 1 ref NaN -> whole frame must be NaN (NOT 0.0!)
            ref_f = np.array([[1.0, 0.0, 0.0], [np.nan, 0.0, 0.0]], dtype=np.float64)
            pred_f = np.array([[1.0, 0.0, 0.0], [99.0, 0.0, 0.0]], dtype=np.float64)
            self._force_vector_dataset = NepPlotData(
                np.hstack([pred_f, ref_f]), index_list=[0, 0], title="force"
            )
            self.force = self._force_vector_dataset

    tel = PhaseSpaceTelemetry(_PartialRes())
    assert np.isnan(tel.arrays["spin_alignment"][0])
    assert np.isnan(tel.arrays["spin_collinearity"][0])
    assert np.isnan(tel.arrays["max_force"][0])
    assert "force_err_max" not in tel.arrays
    # Audit and Phase Space virial_norm MUST agree identically (eV/atom)
    assert pytest.approx(tel.arrays["virial_norm"][0], abs=1e-6) == _safe_virial_norm(s_zero_mag)


def test_p1_non_clobbering_prefs_constant_colorbar_and_audit_jump_guard(app):
    """P1: Changing color on no-pred dataset keeps hidden Y pref; constant bar flags is_constant; Audit jump guards staleness."""
    from types import SimpleNamespace
    from NepTrainKit.main import NepTrainKitMainWindow
    from NepTrainKit.ui.views.nep import NepResultPlotWidget

    original = load_phase_space_prefs()
    try:
        save_phase_space_prefs(
            PhaseSpacePrefs(
                x_axis="volume_per_atom",
                y_axis="mforce_err_max",
                color_by="force_err_max",
                y_log=False,
                clip_p99=True,
            )
        )
        frames = [
            _make_structure(2.85, -8.3, 0.5, "bcc"),
            _make_structure(2.95, -7.8, 1.5, "fcc"),
        ]
        # Build a reference-only ResultData (no mforce_err_max)
        ref_res = _DummyResultData(frames, with_predictions=False)
        widget = NepResultPlotWidget()
        try:
            widget.canvas.nep_result_data = ref_res
            widget._sync_phase_space_dataset(force_telemetry=True)
            assert widget._phase_space_dataset.active_y_key == "energy_per_atom"
            # User changes ONLY color -> 'formula'; saved y_axis ('mforce_err_max') MUST NOT be clobbered!
            f_idx = widget.phase_space_bar.color_combo.findData("formula")
            assert f_idx >= 0
            widget.phase_space_bar.color_combo.setCurrentIndex(f_idx)
            saved = load_phase_space_prefs()
            assert saved.y_axis == "mforce_err_max"
            assert saved.color_by == "formula"
        finally:
            widget.close()

        # Constant continuous series sets is_constant=True
        pred_res = _DummyResultData(frames, with_predictions=True)
        tel = PhaseSpaceTelemetry(pred_res)
        tel.arrays["energy_err_abs"][:] = 5.0
        ds = PhaseSpacePlotDataset(tel.count)
        ds.update_from_telemetry(tel, pred_res, x_key="volume_per_atom", y_key="energy_per_atom", color_key="energy_err_abs")
        assert ds.colorbar_info is not None and ds.colorbar_info.is_constant is True

        # MainWindow Audit->Phase Space jump refuses mismatched / empty datasets
        calls = []
        data_a = object()
        data_b = object()
        fake_win = SimpleNamespace(
            show_nep_interface=SimpleNamespace(
                nep_result_data=None,
                open_phase_space_view=lambda **kw: calls.append(("open", kw)) or True,
            ),
            training_set_audit_interface=SimpleNamespace(
                selected_phase_space_group=lambda: ("config_type", "bcc")
            ),
            _audited_result_data=data_a,
            _audited_result_signature="sig_a",
            _training_set_audit_signature=lambda d: "sig_a" if d is data_a else "sig_b",
            switchTo=lambda w: calls.append(("switch", w)),
            raise_=lambda: calls.append(("raise",)),
            activateWindow=lambda: calls.append(("activate",)),
        )
        NepTrainKitMainWindow.handle_training_set_audit_open_phase_space(fake_win)
        assert calls == []
        fake_win.show_nep_interface.nep_result_data = data_b
        NepTrainKitMainWindow.handle_training_set_audit_open_phase_space(fake_win)
        assert calls == []
        fake_win.show_nep_interface.nep_result_data = data_a
        NepTrainKitMainWindow.handle_training_set_audit_open_phase_space(fake_win)
        assert calls[0] == ("open", {"color_by": "config_type", "highlight_group_id": "bcc"})
        assert calls[1][0] == "switch"
    finally:
        save_phase_space_prefs(original)


def test_phase_space_control_bar_stays_compact_on_desktop_width(app):
    """Control bar stays unwrapped (single control row + chip strip) at 740px desktop width."""
    frames = [
        _make_structure(2.85, -8.30, 0.4, "bcc"),
        _make_structure(2.90, -7.80, 1.2, "fcc"),
    ]
    res = _DummyResultData(frames, with_predictions=True)
    tel = PhaseSpaceTelemetry(res)
    ds = PhaseSpacePlotDataset(tel.count)
    ds.update_from_telemetry(
        tel, res, x_key="volume_per_atom", y_key="energy_per_atom", color_key="config_type"
    )
    bar = PhaseSpaceControlBar()
    try:
        bar.populate_options(
            presets=tel.available_presets(),
            axes=tel.available_axes(),
            colors=tel.available_colors(),
            x_key=ds.active_x_key,
            y_key=ds.active_y_key,
            color_key=ds.active_color_key,
            y_log=False,
            clip_p99=True,
        )
        bar.update_legend(entries=ds.legend_entries, colorbar=ds.colorbar_info, highlight_group_id="")
        bar.resize(740, bar.sizeHint().height())
        bar.show()
        app.processEvents()
        assert bar._wrapped_controls is False
        assert bar.sizeHint().height() <= 68
    finally:
        bar.close()


@pytest.mark.parametrize("outputs_only,swapped", [
    (True, "energy"), (True, "force"), (True, "virial"), (True, "stress"), (True, "mforce"),
    (False, "virial"), (False, "mforce"),
])
def test_existing_outputs_skip_only_misaligned_files_before_ranking(tmp_path, outputs_only, swapped):
    from NepTrainKit.core.io.nep import NepTrainResultData

    frames = [_make_structure(3, -8, 1, "A", 2), _make_structure(4, -5, 2, "B", 2)]
    for i, frame in enumerate(frames):
        frame.virial = np.full(6, i + 1.)
        frame.atomic_properties["force_mag"] = np.full((2, 3), i + 1.)
    references = {
        "energy": np.array([[s.per_atom_energy] for s in frames]),
        "force": np.array([s.forces for s in frames]),
        "virial": np.array([s.nep_virial for s in frames]),
        "mforce": np.array([s.atomic_properties["force_mag"] for s in frames]),
    }
    references["stress"] = references["virial"] * np.array([len(s) / s.volume for s in frames])[:, None] * 160.21766208
    for name, ref in references.items():
        rows = np.concatenate((ref + 0.1, ref), axis=-1)
        if name == swapped:
            rows = rows[::-1]
        np.savetxt(tmp_path / f"{name}_train.out", rows.reshape(-1, rows.shape[-1]))
    result = NepTrainResultData.from_path(
        tmp_path / "train.xyz", structures=frames, outputs_only=outputs_only,
        nep_txt_path=tmp_path / "nep.txt", cache_outputs=True,
    )
    path = tmp_path / f"{swapped}_train.out"
    before = path.read_bytes()
    result.load()
    assert result.load_flag and result.nep_calc is None
    assert path.read_bytes() == before
    assert result.stress.num == (0 if swapped == "stress" else 2)
    tel = PhaseSpaceTelemetry(result)
    for name, key in (("energy", "energy_err_abs"), ("force", "force_err_max"),
                      ("virial", "virial_err_rmse"), ("mforce", "mforce_err_max")):
        assert (key in tel.arrays) == (name != swapped)
        dataset = getattr(result, "spin_force" if name == "mforce" else name)
        if name == swapped:
            assert dataset is None or dataset.num == 0
