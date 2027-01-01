from pathlib import Path
from types import SimpleNamespace

import numpy as np

from NepTrainKit.core import MessageManager
from NepTrainKit.core.io import StructureData
from NepTrainKit.core.io.deepmd import DeepmdResultData
from NepTrainKit.core.structure import Structure


def _write_deepmd_outputs(root: Path) -> None:
    (root / "data" / "case").mkdir(parents=True)
    (root / "data" / "case" / "type.raw").write_text("0\n", encoding="utf-8")
    for name in (
        "test_result.e_peratom.out",
        "test_result.fr.out",
        "test_result.f.out",
        "test_result.v_peratom.out",
        "test_result.fm.out",
    ):
        (root / name).write_text("0 0\n", encoding="utf-8")


def test_deepmd_root_uses_existing_prediction_outputs(tmp_path: Path):
    _write_deepmd_outputs(tmp_path)

    result = DeepmdResultData.from_path(tmp_path)

    assert result._cached_outputs_only is True
    assert result.energy_out_path == tmp_path / "test_result.e_peratom.out"
    assert result.force_out_path == tmp_path / "test_result.fr.out"
    assert result.virial_out_path == tmp_path / "test_result.v_peratom.out"
    assert result.spin_out_path == tmp_path / "test_result.fm.out"
    assert not (tmp_path / "data_nep89").exists()


def test_deepmd_data_subdir_uses_parent_prediction_outputs(tmp_path: Path):
    _write_deepmd_outputs(tmp_path)

    result = DeepmdResultData.from_path(tmp_path / "data")

    assert result._cached_outputs_only is True
    assert result.energy_out_path == tmp_path / "test_result.e_peratom.out"
    assert result.force_out_path == tmp_path / "test_result.fr.out"
    assert result.virial_out_path == tmp_path / "test_result.v_peratom.out"
    assert result.spin_out_path == tmp_path / "test_result.fm.out"
    assert not (tmp_path / "data_nep89").exists()


def _structure(natoms: int, force_mag: np.ndarray | None = None) -> Structure:
    props = {
        "species": np.array(["Fe"] * natoms, dtype=object),
        "pos": np.zeros((natoms, 3), dtype=np.float32),
    }
    properties = [
        {"name": "species", "type": "S", "count": 1},
        {"name": "pos", "type": "R", "count": 3},
    ]
    if force_mag is not None:
        props["force_mag"] = np.asarray(force_mag, dtype=np.float32).reshape(natoms, 3)
        properties.append({"name": "force_mag", "type": "R", "count": 3})
    return Structure(
        lattice=np.eye(3, dtype=np.float32),
        atomic_properties=props,
        properties=properties,
        additional_fields={"energy": 0.0},
    )


def _labeled_structure(energy: float, forces: list[list[float]]) -> Structure:
    structure = _structure(len(forces))
    structure.energy = energy
    structure.atomic_properties["forces"] = np.asarray(forces, dtype=np.float32)
    structure.properties.append({"name": "forces", "type": "R", "count": 3})
    return structure


def test_deepmd_fm_output_falls_back_to_atom_grouping_without_force_mag(tmp_path: Path):
    for name, text in {
        "test_result.e_peratom.out": "0 0\n",
        "test_result.fr.out": "0 0 0 0 0 0\n0 0 0 0 0 0\n",
        "test_result.v_peratom.out": "0 0 0 0 0 0 0 0 0 0 0 0\n",
        "test_result.fm.out": "0 0 0 0 0 0\n0 0 0 0 0 0\n",
    }.items():
        (tmp_path / name).write_text(text, encoding="utf-8")
    result = DeepmdResultData(
        tmp_path / "nep.txt",
        tmp_path,
        tmp_path / "test_result.e_peratom.out",
        tmp_path / "test_result.fr.out",
        tmp_path / "test_result.v_peratom.out",
        tmp_path / "descriptor.out",
        spin_out_path=tmp_path / "test_result.fm.out",
        cached_outputs_only=True,
    )
    result._atoms_dataset = StructureData([_structure(2)])
    result.atoms_num_list = np.array([2], dtype=np.int64)

    result._load_dataset()

    assert result.mforce.title == "mforce"
    assert result.mforce.group_array.all_data.tolist() == [0, 0]


def test_deepmd_cached_outputs_can_generate_missing_descriptor(tmp_path: Path):
    result = DeepmdResultData(
        tmp_path / "nep.txt",
        tmp_path,
        tmp_path / "test_result.e_peratom.out",
        tmp_path / "test_result.fr.out",
        tmp_path / "test_result.v_peratom.out",
        tmp_path / "descriptor.out",
        cached_outputs_only=True,
    )
    result._atoms_dataset = StructureData([_structure(1)])
    result.atoms_num_list = np.array([1], dtype=np.int64)

    class FakeCalculator:
        def descriptors(self, structures, **_kwargs):
            assert len(structures) == 1
            return np.array([[1.0, 2.0]], dtype=np.float32)

    result.nep_calc = FakeCalculator()

    result._load_descriptors()

    np.testing.assert_allclose(result.descriptor.now_data, np.array([[1.0, 2.0]], dtype=np.float32))
    assert result.descriptor.parity_mode is False
    assert result.descriptor.show_rmse is False


def test_deepmd_cached_outputs_read_predictions_while_generating_descriptor(tmp_path: Path):
    for name, text in {
        "test_result.e_peratom.out": "0.0 20.0\n",
        "test_result.fr.out": "1 2 3 10 20 30\n",
        "test_result.v_peratom.out": "1 2 3 4 5 6 10 20 30 40 50 60\n",
    }.items():
        (tmp_path / name).write_text(text, encoding="utf-8")
    result = DeepmdResultData(
        tmp_path / "nep.txt",
        tmp_path,
        tmp_path / "test_result.e_peratom.out",
        tmp_path / "test_result.fr.out",
        tmp_path / "test_result.v_peratom.out",
        tmp_path / "descriptor.out",
        cached_outputs_only=True,
    )
    result.set_structures([_structure(1)])
    result.load_structures()

    class FakeCalculator:
        def predict(self, _structures):
            raise AssertionError("cached DeepMD outputs must not be recalculated")

        def descriptors(self, structures, **_kwargs):
            assert len(structures) == 1
            return np.array([[7.0, 8.0]], dtype=np.float32)

    result.nep_calc = FakeCalculator()

    result._load_descriptors()
    result._load_dataset()

    np.testing.assert_allclose(result.descriptor.all_data, [[7.0, 8.0]])
    np.testing.assert_allclose(result.energy.all_data, [[0.0, 20.0]])
    np.testing.assert_allclose(result.force.all_data, [[1, 2, 3, 10, 20, 30]])
    np.testing.assert_allclose(result.virial.all_data, [[1, 2, 3, 4, 5, 6, 10, 20, 30, 40, 50, 60]])


def test_deepmd_alignment_uses_dp_x_columns_for_dft_values(tmp_path: Path):
    structures = [
        _labeled_structure(1.0, [[1.0, 2.0, 3.0]]),
        _labeled_structure(2.0, [[4.0, 5.0, 6.0]]),
    ]
    result = DeepmdResultData(
        tmp_path / "nep.txt",
        tmp_path,
        tmp_path / "test_result.e_peratom.out",
        tmp_path / "test_result.fr.out",
        tmp_path / "test_result.v_peratom.out",
        tmp_path / "descriptor.out",
        cached_outputs_only=True,
    )
    result.set_structures(structures)
    result.load_structures()

    matching_energy = np.array([[1.0, 101.0], [2.0, 202.0]])
    matching_force = np.array(
        [
            [1.0, 2.0, 3.0, 101.0, 102.0, 103.0],
            [4.0, 5.0, 6.0, 104.0, 105.0, 106.0],
        ]
    )
    reordered_energy = matching_energy[::-1]
    reordered_force = matching_force[::-1]

    assert result._cached_output_alignment_error(matching_energy, matching_force) is None
    assert "e_peratom" in result._cached_output_alignment_error(
        reordered_energy, matching_force
    )
    assert "force" in result._cached_output_alignment_error(
        matching_energy, reordered_force
    )


def test_deepmd_alignment_mismatch_recalculates_without_touching_imported_outputs(tmp_path: Path, monkeypatch):
    structures = [
        _labeled_structure(1.0, [[1.0, 2.0, 3.0]]),
        _labeled_structure(2.0, [[4.0, 5.0, 6.0]]),
    ]
    data = tmp_path / "data"
    data.mkdir()
    outputs = {
        "test_result.e_peratom.out": b"2 91\n1 92\n",
        "test_result.fr.out": b"1 2 3 0 0 0\n4 5 6 0 0 0\n",
        "test_result.v_peratom.out": b"1 2 3 4 5 6 7 8 9 10 11 12\n" * 2,
        "test_result.fm.out": b"1 2 3 4 5 6\n" * 2,
        "descriptor.out": b"7 8\n" * 2,
    }
    for name, content in outputs.items():
        (tmp_path / name).write_bytes(content)
    result = DeepmdResultData.from_path(data, structures=structures)
    result.set_cache_outputs_override(True)
    result.calculator_factory = lambda _: SimpleNamespace(
        descriptors=lambda frames, **kwargs: np.ones((len(frames), 2)),
        predict=lambda _: SimpleNamespace(
            energy=[1.2, 2.4], forces=np.zeros((2, 3)), structure_virials=np.zeros((2, 9))
        ),
    )
    warnings: list[str] = []
    monkeypatch.setattr(MessageManager, "send_warning_message", warnings.append)

    result.load()

    assert result.load_flag
    assert not result.uses_imported_predictions
    assert result.prediction_fallback_to_nep is True
    assert result.prediction_source == "nep_fallback"
    assert result.prediction_model_path == result.nep_txt_path
    assert result.prediction_fallback_reason and "e_peratom" in result.prediction_fallback_reason
    assert warnings and "will recalculate them in memory" in warnings[0]
    assert "NEP" in warnings[0]
    assert {name: (tmp_path / name).read_bytes() for name in outputs} == outputs
    assert result.mforce is None
    np.testing.assert_allclose(result.energy.all_data, [[1, 1.2], [2, 2.4]])
    np.testing.assert_allclose(result.descriptor.all_data, np.ones((2, 2)))


def test_deepmd_missing_outputs_fallback_marks_nep_provenance_and_warns(tmp_path: Path, monkeypatch):
    structures = [
        _labeled_structure(1.0, [[1.0, 2.0, 3.0]]),
        _labeled_structure(2.0, [[4.0, 5.0, 6.0]]),
    ]
    data = tmp_path / "data"
    data.mkdir()
    result = DeepmdResultData.from_path(data, structures=structures)
    result.set_cache_outputs_override(False)
    result.calculator_factory = lambda _: SimpleNamespace(
        descriptors=lambda frames, **kwargs: np.ones((len(frames), 2), dtype=np.float32),
        predict=lambda _: SimpleNamespace(
            energy=[1.5, 2.5], forces=np.zeros((2, 3)), structure_virials=np.zeros((2, 9))
        ),
    )
    warnings: list[str] = []
    statuses: list[str] = []
    monkeypatch.setattr(MessageManager, "send_warning_message", warnings.append)
    result.predictionStatusSignal.connect(statuses.append)

    result.load()

    assert result.load_flag
    assert not result.uses_imported_predictions
    assert result.prediction_fallback_to_nep is True
    assert result.prediction_source == "nep_fallback"
    assert result.prediction_model_path == result.nep_txt_path
    assert result.prediction_model_name == "NEP89"
    assert result.prediction_fallback_reason
    assert warnings and "falling back to NEP (NEP89)" in warnings[0]
    assert statuses and any("NEP89" in msg for msg in statuses)
    np.testing.assert_allclose(result.energy.all_data, [[1.0, 1.5], [2.0, 2.5]])


def test_deepmd_partial_mismatched_energy_output_rejects_stale_descriptor_and_pca(tmp_path: Path, monkeypatch):
    structures = [
        _labeled_structure(1.0, [[1.0, 2.0, 3.0]]),
        _labeled_structure(2.0, [[4.0, 5.0, 6.0]]),
    ]
    data = tmp_path / "data"
    data.mkdir()
    (tmp_path / "test_result.e_peratom.out").write_text("2 91\n1 92\n", encoding="utf-8")
    stale_desc = np.arange(12, dtype=np.float32).reshape(2, 6)
    np.savetxt(tmp_path / "descriptor.out", stale_desc, fmt="%.6g")
    np.save(tmp_path / "descriptor.pca2.npy", np.array([[99.0, 99.0], [88.0, 88.0]], dtype=np.float32))

    fresh_desc = np.array(
        [[1.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0, 0.0, 0.0]],
        dtype=np.float32,
    )
    result = DeepmdResultData.from_path(data, structures=structures)
    result.calculator_factory = lambda _: SimpleNamespace(
        descriptors=lambda frames, **kwargs: fresh_desc,
        predict=lambda _: SimpleNamespace(
            energy=[1.1, 2.2], forces=np.zeros((2, 3)), structure_virials=np.zeros((2, 9))
        ),
    )
    warnings: list[str] = []
    monkeypatch.setattr(MessageManager, "send_warning_message", warnings.append)

    result.load()

    assert result.load_flag
    assert result.prediction_fallback_to_nep is True
    assert result.prediction_source == "nep_fallback"
    assert warnings and "will recalculate them in memory" in warnings[0]
    assert not np.allclose(result.descriptor.all_data, [[99.0, 99.0], [88.0, 88.0]])


def test_deepmd_explicit_model_uses_its_predictions_and_preserves_imported_evaluation(tmp_path: Path):
    data = tmp_path / "data"
    data.mkdir()
    outputs = {
        "evaluation.e_peratom.out": b"1 91\n",
        "evaluation.fr.out": b"1 2 3 4 5 6\n",
        "evaluation.v_peratom.out": b"0 0 0 0 0 0 0 0 0 0 0 0\n",
        "evaluation.fm.out": b"1 2 3 4 5 6\n",
        "descriptor.out": b"9 9\n",
    }
    for name, content in outputs.items():
        (tmp_path / name).write_bytes(content)
    frames = [_labeled_structure(1.0, [[1, 2, 3]])]
    models = {tmp_path / "nep-a.txt": 10, tmp_path / "nep-b.txt": 20}
    called = []

    def calculator(model_path):
        def predict(structures):
            called.append(Path(model_path))
            return SimpleNamespace(energy=[models[Path(model_path)]], forces=np.zeros((1, 3)),
                                   structure_virials=np.zeros((1, 9)))
        return SimpleNamespace(predict=predict, descriptors=lambda structures, **kwargs: np.ones((1, 2)))

    imported = DeepmdResultData.from_path(data, structures=frames)
    imported.calculator_factory = calculator
    imported.load()
    assert imported.load_flag and imported.uses_imported_predictions
    assert imported.prediction_source == "deepmd_imported"
    assert imported.prediction_fallback_to_nep is False
    assert imported.prediction_model_path is None
    assert imported.energy.y[0] == 91
    assert not called

    for model, expected in models.items():
        result = DeepmdResultData.from_path(data, structures=frames, nep_txt_path=model)
        result.calculator_factory = calculator
        result.set_cache_outputs_override(True)
        result.load()
        assert result.load_flag and not result.uses_imported_predictions
        assert result.prediction_source == "nep"
        assert result.prediction_fallback_to_nep is False
        assert result.prediction_model_path == model
        assert result.prediction_model_name == model.name
        assert result.energy.y[0] == expected
        assert result.mforce is None
        np.testing.assert_allclose(result.descriptor.all_data, [[1, 1]])
    assert called == list(models)
    assert {name: (tmp_path / name).read_bytes() for name in outputs} == outputs


def test_deepmd_raw_shares_vectors_and_norm_syncs_aux_datasets(tmp_path: Path):
    from NepTrainKit.config import Config
    from NepTrainKit.core.types import ForcesMode

    for name, text in {
        "test_result.e_peratom.out": "1.0 1.1\n2.0 2.1\n",
        "test_result.fr.out": "1 2 3 1 2 3\n4 5 6 4 5 6\n7 8 9 7 8 9\n",
        "test_result.v_peratom.out": "0 0 0 0 0 0 0 0 0 0 0 0\n0 0 0 0 0 0 0 0 0 0 0 0\n",
        "test_result.fm.out": "1 0 0 1 0 0\n0 1 0 0 1 0\n0 0 1 0 0 1\n",
    }.items():
        (tmp_path / name).write_text(text, encoding="utf-8")

    def _make_result():
        res = DeepmdResultData(
            tmp_path / "nep.txt",
            tmp_path,
            tmp_path / "test_result.e_peratom.out",
            tmp_path / "test_result.fr.out",
            tmp_path / "test_result.v_peratom.out",
            tmp_path / "descriptor.out",
            spin_out_path=tmp_path / "test_result.fm.out",
            cached_outputs_only=True,
        )
        res._atoms_dataset = StructureData([_structure(1), _structure(2)])
        res.atoms_num_list = np.array([1, 2], dtype=np.int64)
        res._descriptor_dataset = res._energy_dataset = None
        res._descriptor_dataset = res._result_plot_data_class()(np.zeros((2, 2)), title="descriptor")
        res._load_dataset()
        return res

    prev_mode = Config.get("widget", "forces_data", ForcesMode.Raw)
    try:
        Config.set("widget", "forces_data", ForcesMode.Raw)
        raw_res = _make_result()
        assert raw_res.force is raw_res._force_vector_dataset
        assert raw_res.mforce is raw_res._mforce_vector_dataset
        raw_res.remove(0)
        raw_res.remove(1)
        raw_res.revoke()
        assert raw_res.structure.now_indices.tolist() == [1]
        assert raw_res.force.num == 2
        assert raw_res.mforce.num == 2

        Config.set("widget", "forces_data", ForcesMode.Norm)
        norm_res = _make_result()
        assert norm_res.force is not norm_res._force_vector_dataset
        assert norm_res.mforce is not norm_res._mforce_vector_dataset
        assert "force_vector" in norm_res.STRUCTURE_SYNC_RULES
        assert "stress" not in norm_res.STRUCTURE_SYNC_RULES

        norm_res.remove(0)
        assert norm_res.force.num == 1
        assert norm_res._force_vector_dataset.num == 2
        assert norm_res._mforce_vector_dataset.num == 2
        norm_res.revoke()
        assert norm_res.force.num == 2
        assert norm_res._force_vector_dataset.num == 3
        assert norm_res._mforce_vector_dataset.num == 3

        # Syncing force updates both norm force dataset and raw _force_vector_dataset
        norm_res.structure.all_data[0].forces = np.array([[3.0, 4.0, 0.0]], dtype=np.float32)
        norm_res.sync_structures("force", [0])
        np.testing.assert_allclose(
            norm_res._force_vector_dataset.all_data[0, norm_res._force_vector_dataset.x_cols],
            [3.0, 4.0, 0.0],
        )
    finally:
        Config.set("widget", "forces_data", prev_mode if prev_mode is not None else ForcesMode.Raw)


def test_deepmd_save_energy_active_atoms_and_export_empty_removed_and_dp_descriptor_export(tmp_path: Path):
    from NepTrainKit.core.io.exporter import export_descriptor_data

    s0 = _labeled_structure(2.0, [[1.0, 0.0, 0.0]])
    s1 = _labeled_structure(8.0, [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    s0.additional_fields["pbc"] = "T T T"
    s1.additional_fields["pbc"] = "T T T"
    res = DeepmdResultData(
        tmp_path / "nep.txt",
        tmp_path,
        tmp_path / "e.out",
        tmp_path / "f.out",
        tmp_path / "v.out",
        tmp_path / "descriptor.out",
        cached_outputs_only=True,
    )
    res._atoms_dataset = StructureData([s0, s1])
    res.atoms_num_list = np.array([1, 2], dtype=np.int64)
    res._energy_dataset = res._result_plot_data_class()(np.array([[2.0, 20.0], [4.0, 40.0]]), title="energy")
    res._force_dataset = res._result_plot_data_class()(np.zeros((3, 6)), group_list=res.atoms_num_list, title="force")
    res._virial_dataset = res._result_plot_data_class()(np.zeros((2, 12)), title="virial")
    res._descriptor_dataset = res._result_plot_data_class()(np.array([[1.0, 2.0], [3.0, 4.0]]), title="descriptor")

    # Export descriptor data must read DPPlotData reference energy (x_cols = col 0), NOT predicted col 1
    desc_out = tmp_path / "dp_desc.out"
    export_descriptor_data({0, 1}, res.descriptor, desc_out, energy=res.energy)
    loaded_desc = np.loadtxt(desc_out, delimiter="\t")
    np.testing.assert_allclose(loaded_desc, [[1.0, 2.0, 2.0], [3.0, 4.0, 4.0]])

    # Exporting with empty remove_data must succeed without ValueError
    export_dir = tmp_path / "exported_empty_removed"
    export_dir.mkdir()
    res.mark_dirty()
    res.export_model_xyz(export_dir)
    assert (export_dir / "export_good_model").is_dir()
    assert not (export_dir / "export_remove_model").exists()
    assert res.is_dirty is False

    # Removing structure 0 then calling _save_energy_data must slice atoms_num_list by now_indices
    res.remove(0)
    saved = res._save_energy_data(np.array([10.0], dtype=np.float64))
    assert saved.shape == (1, 2)
    np.testing.assert_allclose(saved, [[4.0, 5.0]])


def test_deepmd_checks_dense_and_sparse_magnetic_forces_and_full_virial(tmp_path):
    frames = [_structure(2, [[i, 0, 0], [0, 0, 0]]) for i in (1., 2.)]
    for i, s in enumerate(frames):
        s.virial = np.arange(9.) + i
    tensor = np.array([s.virial.reshape(3, 3).T.ravel() / 2 for s in frames])
    forces = np.array([s.atomic_properties["force_mag"] for s in frames])
    np.savetxt(tmp_path / "detail.e_peratom.out", np.zeros((2, 2)))
    for sparse in (True, False):
        for swapped in ("virial", "mforce", None):
            v = tensor[::-1] if swapped == "virial" else tensor
            f = forces[::-1] if swapped == "mforce" else forces
            f = f[:, 0] if sparse else f.reshape(-1, 3)
            np.savetxt(tmp_path / "detail.v_peratom.out", np.c_[v, v + 1])
            np.savetxt(tmp_path / "detail.fm.out", np.c_[f, f + 1])
            result = DeepmdResultData.from_path(tmp_path, structures=[frame.copy() for frame in frames])
            result.load_structures()
            result._prepare_cached_output_alignment()
            result._load_dataset()
            assert result.uses_imported_predictions and result.energy.num == 2
            assert (result.mforce is None) == (swapped == "mforce")
            assert result.virial.num == (0 if swapped == "virial" else 2)
            if result.virial.num:
                result.sync_structures("virial")
                np.testing.assert_allclose(result.virial.all_data[:, :9], tensor)
            if swapped is None:
                result.select(0)
                result.update_structure_metadata(["force_mag"], {})
                raw = result._mforce_vector_dataset
                assert np.isnan(raw.all_data[raw.convert_index(0), raw.x_cols]).all()
                assert np.isfinite(raw.all_data[raw.convert_index(1), raw.x_cols]).all()
