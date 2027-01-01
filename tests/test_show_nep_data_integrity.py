"""Regression checks for Show NEP edits, exports and model switching."""
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from NepTrainKit.core.io import NepTrainResultData
from NepTrainKit.core.io.base import NepPlotData
from NepTrainKit.core.io.registry import load_result_data
from NepTrainKit.core.structure import Structure, load_npy_structure
from NepTrainKit.ui.views.show_nep import validation_bridge as bridge


def _load(path, field='virial="1 2 3 4 5 6"', width=6):
    xyz = path / "train.xyz"
    xyz.write_text(
        '1\nLattice="2 0 0 0 2 0 0 0 2" pbc="T T T" energy=1 '
        + field + ' Properties=species:S:1:pos:R:3:force:R:3:mforce:R:3\nFe 0 0 0 1 2 3 4 5 6\n'
    )
    frame = Structure.parse_xyz(xyz.read_text())
    for key, ref in {
        "energy": [1], "force": [1, 2, 3], "mforce": [4, 5, 6],
        "virial": frame.nep_virial if width == 6 else frame.virial,
        "stress": frame.nep_virial * 160.21766208 / 8,
    }.items():
        np.savetxt(path / f"{key}_train.out", [np.r_[np.zeros(len(ref)), ref]])
    result = load_result_data(xyz)
    result.load()
    assert result.load_flag
    result.select(0)
    return result, result.structure.all_data[0]


def test_d3_projects_full_tensor_and_rejects_partial_update(tmp_path):
    data, s = _load(tmp_path)
    original = s.virial.copy()
    args = ([0], np.array([2.]), [np.ones((1, 3))], np.arange(9.).reshape(1, 9))
    data.apply_dft_d3_results(0, *args)
    np.testing.assert_allclose(s.virial, original + [0, 4, 8, 1, 5, 6])
    data.apply_dft_d3_results(1, *args)
    np.testing.assert_allclose(s.virial, original)
    with pytest.raises(ValueError):
        data.apply_dft_d3_results(0, *args[:-1], np.ones((1, 5)))
    assert s.energy == 1
    np.testing.assert_allclose(s.forces, [[1, 2, 3]])


@pytest.mark.parametrize("kind", ["standard", "mixed"])
def test_stress_only_npy_roundtrip_and_metadata_delete(tmp_path, kind):
    data, s = _load(tmp_path, 'stress="1 0 0 0 2 0 0 0 3"')
    data.prepare_export("active", npy=True)(tmp_path, npy_format=kind)
    exported, = load_npy_structure(tmp_path / "export_active_model")
    np.testing.assert_allclose(exported.virial, s.virial)
    data.update_structure_metadata(["stress"], {})
    for dataset in (data.stress, data.virial):
        assert np.isnan(dataset.all_data[:, dataset.x_cols]).all()


def test_rename_force_and_remove_mforce(tmp_path):
    data, s = _load(tmp_path)
    data.update_structure_metadata(["mforce"], {}, {"force": "forces"})
    assert s.has_forces and s.force_label == "forces"
    data.update_structure_metadata([], {}, {"forces": "force"})
    assert s.has_forces and s.force_label == "force"
    np.testing.assert_allclose(data.force.all_data[:, data.force.x_cols], [[1, 2, 3]])
    assert np.isnan(data.spin_force.all_data[:, data.spin_force.x_cols]).all()


@pytest.mark.parametrize("key,value", [("energy", "abc"), ("energy", "NaN"), ("virial", "[1,2]")])
def test_invalid_edit_preserves_selection_and_labels(tmp_path, key, value):
    data, s = _load(tmp_path)
    with pytest.raises(ValueError):
        data.update_structure_metadata(["force"], {"Config_type": "edited", key: value})
    assert s.energy == 1 and s.has_forces and s.tag != "edited"
    np.testing.assert_equal(s.virial, np.arange(1, 7))
    assert not data.is_dirty


def test_export_failure_preserves_both_groups(tmp_path):
    _, s = _load(tmp_path)
    data = NepTrainResultData.from_path(tmp_path / "more.xyz", structures=[s.copy(), s.copy()], outputs_only=True)
    data.load()
    data.structure.all_data[1].additional_fields["pbc"] = "T F T"
    data.remove(1)
    targets = [tmp_path / name for name in ("export_good_model", "export_remove_model")]
    for target in targets:
        target.mkdir()
        (target / "previous.txt").write_text("old")
    with pytest.raises(ValueError, match="partial PBC"):
        data.prepare_export("all", npy=True)(tmp_path)
    for target in targets:
        assert (target / "previous.txt").read_text() == "old"


def test_automatic_outputs_only_does_not_override_next_model(tmp_path):
    data, _ = _load(tmp_path)
    assert data.outputs_only
    viewer = SimpleNamespace(nep_result_data=data, _next_nep_file=None)
    model = tmp_path / "nep.txt"
    model.touch()
    assert bridge.nep_options_for_open(viewer, tmp_path / "next.xyz") == {"nep_txt_path": model}
    viewer.nep_result_data = NepTrainResultData.from_path(tmp_path / "train.xyz", outputs_only=True)
    assert bridge.nep_options_for_open(viewer, tmp_path / "next.xyz") == {"outputs_only": True}


def test_nine_component_virial_search_preserves_numeric_aliases(tmp_path):
    data, _ = _load(tmp_path, 'virial="1 2 3 4 5 6 7 8 9"', 9)
    for i, name in enumerate("xx xy xz yx yy yz zx zy zz".split()):
        for token in (name, f"c{i}"):
            assert list(data._search_expression(f"virial.ref.{token} == {i+1}")) == [0]


@pytest.mark.parametrize("same_history", [True, False])
def test_cache_hit_preserves_current_undo_and_dirty_state(tmp_path, same_history):
    _, s = _load(tmp_path)

    def model(name):
        path = tmp_path / name
        path.write_text(name)
        result = NepTrainResultData.from_path(tmp_path / "more.xyz", structures=[s.copy() for _ in range(4)], outputs_only=True)
        result.load()
        result.outputs_only = False
        result.nep_txt_path = path
        result._loaded_model_hash = bridge._model_file_digest(path)
        return result

    cached, current = model("a.txt"), model("b.txt")
    if same_history:
        cached.remove(0)
        cached.remove(1)
    else:
        cached.remove([0, 1])
    cached.mark_clean()
    current.remove(0)
    current.remove(1)
    viewer = SimpleNamespace(
        _updating_nep_combo=False, _available_nep_files=[cached.nep_txt_path],
        _update_default_model_button=Mock(), nep_result_data=current, _load_relay=None,
        _checked_potential=lambda p: p, _nep_result_cache={cached.nep_txt_path: cached},
        struct_index_spinbox=SimpleNamespace(value=lambda: 2), set_dataset=Mock(),
        _restore_selection=Mock(), _select_loaded_model=Mock(), _reload_with_nep_file=Mock(),
    )
    bridge.on_nep_model_changed(viewer, 0)
    if not same_history:
        assert viewer.nep_result_data is current
        viewer._reload_with_nep_file.assert_called_once_with(str(current.data_xyz_path), cached.nep_txt_path)
    else:
        assert viewer.nep_result_data is cached
        assert viewer.nep_result_data.is_dirty
        viewer.nep_result_data.revoke()
        assert viewer.nep_result_data.structure.now_indices.tolist() == [1, 2, 3]


@pytest.mark.parametrize("npy", [False, True])
def test_failed_second_publish_rolls_back_both_groups(tmp_path, monkeypatch, npy):
    _, s = _load(tmp_path)
    data = NepTrainResultData.from_path(tmp_path / "more.xyz", structures=[s.copy(), s.copy()], outputs_only=True)
    data.load()
    data.remove(1)
    targets = [tmp_path / (name if npy else name + ".xyz") for name in ("export_good_model", "export_remove_model")]
    for target in targets:
        if npy:
            target.mkdir()
        (target / "previous.txt" if npy else target).write_text("old")
    replace = os.replace

    def fail_second(source, target):
        if Path(target) == targets[1] and Path(source).parent.name.startswith(".export-"):
            raise OSError("second publish failed")
        replace(source, target)

    monkeypatch.setattr(os, "replace", fail_second)
    with pytest.raises(OSError, match="second publish failed"):
        data.prepare_export("all", npy=npy)(tmp_path)
    for target in targets:
        assert (target / "previous.txt" if npy else target).read_text() == "old"
    assert not list(tmp_path.glob(".*backup*"))
    assert data.is_dirty


def test_d3_stress_only_and_invalid_second_frame(tmp_path):
    _, s = _load(tmp_path, 'stress="1 0 0 0 2 0 0 0 3"')
    data = NepTrainResultData.from_path(tmp_path / "more.xyz", structures=[s, s.copy()], outputs_only=True)
    data.load()
    tensor = s.virial.copy()
    with pytest.raises(ValueError):
        data.apply_dft_d3_results(0, [0, 1], np.ones(2), [np.ones((1, 3)), np.ones((2, 3))], np.ones((2, 9)))
    assert s.energy == 1 and not data.is_dirty
    data.apply_dft_d3_results(0, [0], np.ones(1), [np.ones((1, 3))], np.ones((1, 9)))
    assert "virial" not in s.additional_fields
    np.testing.assert_allclose(s.virial, tensor + 1)
    np.testing.assert_allclose(data.structure.all_data[1].virial, tensor)


def test_remove_bec_clears_reference_only(tmp_path):
    data, s = _load(tmp_path)
    s.bec = np.ones((1, 9))
    data._bec_dataset = NepPlotData(np.ones((1, 18)), group_list=[1], title="bec")
    data.update_structure_metadata(["bec"], {})
    assert not s.has_bec
    assert np.isnan(data.bec.all_data[:, data.bec.x_cols]).all()
    np.testing.assert_equal(data.bec.all_data[:, data.bec.y_cols], np.ones((1, 9)))
