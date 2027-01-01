#!/usr/bin/env python
# -*- coding: utf-8 -*-
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from NepTrainKit.config import Config
from NepTrainKit.core.io import TaceResultData, load_result_data


class TestTaceResultData(unittest.TestCase):
    def setUp(self) -> None:
        Config()
        self.data_dir = Path(__file__).parent / "data" / "tace"
        # Ensure stable parser path for tests (avoid optional C++ fast parser differences).
        self._old_disable = os.environ.get("NEPKIT_DISABLE_FASTXYZ")
        os.environ["NEPKIT_DISABLE_FASTXYZ"] = "1"

    def tearDown(self) -> None:
        if self._old_disable is None:
            os.environ.pop("NEPKIT_DISABLE_FASTXYZ", None)
        else:
            os.environ["NEPKIT_DISABLE_FASTXYZ"] = self._old_disable

    def _load(self, name: str):
        xyz_path = self.data_dir / name
        dataset = load_result_data(str(xyz_path))
        self.assertIsNotNone(dataset)
        dataset.load()
        return dataset

    def test_mforce_dft_force_mag(self) -> None:
        dataset = self._load("predict_force_mag.xyz")
        titles = [d.title for d in dataset.datasets]
        self.assertIn("mforce", titles)
        self.assertNotIn("stress", titles)

    def test_mforce_dft_mforce(self) -> None:
        dataset = self._load("predict_mforce.xyz")
        titles = [d.title for d in dataset.datasets]
        self.assertIn("mforce", titles)
        self.assertNotIn("stress", titles)

    def test_mforce_missing_not_shown(self) -> None:
        dataset = self._load("predict_no_mforce.xyz")
        titles = [d.title for d in dataset.datasets]
        self.assertNotIn("mforce", titles)
        self.assertNotIn("stress", titles)

        vir = getattr(dataset, "virial", None)
        self.assertIsNotNone(vir)
        self.assertEqual(vir.now_data.shape[0], 2)
        self.assertEqual(vir.now_data.shape[1], 12)

    def test_provenance_marks_imported_predictions_and_descriptor_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            xyz_path = Path(tmp) / "predict_no_mforce.xyz"
            shutil.copy(self.data_dir / "predict_no_mforce.xyz", xyz_path)
            dataset = TaceResultData.from_path(xyz_path)
            dataset.calculator_factory = lambda _: SimpleNamespace(
                descriptors=lambda frames, **kw: np.ones((len(frames), 2), dtype=np.float32),
                predict=lambda _frames: (_ for _ in ()).throw(AssertionError("TACE must not run NEP predict")),
            )
            dataset.set_cache_outputs_override(False)
            dataset.load()

            self.assertTrue(dataset.load_flag)
            self.assertTrue(dataset.uses_imported_predictions)
            self.assertTrue(dataset.nep_switch_updates_descriptors_only)
            self.assertEqual(dataset.prediction_source, "tace_imported")
            self.assertFalse(dataset.prediction_fallback_to_nep)
            self.assertIsNone(dataset.prediction_model_path)
            self.assertEqual(dataset.prediction_model_name, "TACE")
            self.assertEqual(dataset.descriptor_source, "nep")
            self.assertEqual(dataset.descriptor_model_name, "NEP89")
            summary = dataset.provenance_summary
            self.assertTrue(summary["uses_imported_predictions"])
            self.assertEqual(summary["prediction_source"], "tace_imported")
            self.assertEqual(summary["descriptor_model_name"], "NEP89")

    def test_explicit_nep_model_updates_only_descriptors_and_preserves_tace_predictions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            xyz_path = tmp_dir / "predict_no_mforce.xyz"
            shutil.copy(self.data_dir / "predict_no_mforce.xyz", xyz_path)
            default_desc_path = tmp_dir / "descriptor_tace_predict_no_mforce.out"
            default_desc_path.write_text("9 9\n9 9\n", encoding="utf-8")

            baseline = TaceResultData.from_path(xyz_path)
            baseline.calculator_factory = lambda _: SimpleNamespace(
                descriptors=lambda frames, **kw: np.full((len(frames), 2), 1.0, dtype=np.float32),
                predict=lambda _frames: (_ for _ in ()).throw(AssertionError("TACE must not run NEP predict")),
            )
            baseline.load()

            custom_model = tmp_dir / "nep_custom.txt"
            custom_model.write_text("nep4 custom weights\n", encoding="utf-8")
            custom_desc_path = tmp_dir / "descriptor_tace_predict_no_mforce_nep_custom.out"
            custom_desc_path.write_text("7 7\n7 7\n", encoding="utf-8")
            stale_custom_bytes = custom_desc_path.read_bytes()

            switched = TaceResultData.from_path(xyz_path, nep_txt_path=custom_model)
            switched.calculator_factory = lambda _: SimpleNamespace(
                descriptors=lambda frames, **kw: np.array([[2.0, 3.0], [4.0, 5.0]], dtype=np.float32),
                predict=lambda _frames: (_ for _ in ()).throw(AssertionError("TACE must not run NEP predict")),
            )
            switched.load()

            self.assertTrue(switched.load_flag)
            self.assertTrue(switched.uses_imported_predictions)
            self.assertEqual(switched.prediction_source, "tace_imported")
            self.assertEqual(switched.descriptor_model_path, custom_model)
            self.assertEqual(switched.descriptor_model_name, custom_model.name)
            self.assertEqual(switched.descriptor_source, "nep")
            np.testing.assert_allclose(switched.energy.all_data, baseline.energy.all_data)
            np.testing.assert_allclose(switched.force.all_data, baseline.force.all_data)
            np.testing.assert_allclose(switched.virial.all_data, baseline.virial.all_data)
            np.testing.assert_allclose(switched.descriptor.all_data, [[2.0, 3.0], [4.0, 5.0]])
            # Existing disk descriptor caches remain untouched on explicit model switch.
            self.assertEqual(custom_desc_path.read_bytes(), stale_custom_bytes)
            self.assertEqual(default_desc_path.read_text(encoding="utf-8"), "9 9\n9 9\n")

    def test_tace_sync_rules_and_storage_float64_dtype(self) -> None:
        prev_precision = Config.get("nep", "data_precision", "float32")
        try:
            Config.set("nep", "data_precision", "float64")
            dataset = self._load("predict_no_mforce.xyz")
            self.assertEqual(dataset.energy.all_data.dtype, np.float64)
            self.assertEqual(dataset.force.all_data.dtype, np.float64)
            self.assertEqual(dataset.virial.all_data.dtype, np.float64)
            self.assertIs(dataset.force, dataset._force_vector_dataset)
            self.assertIn("energy", dataset.STRUCTURE_SYNC_RULES)
            self.assertIn("force", dataset.STRUCTURE_SYNC_RULES)
            self.assertIn("force_vector", dataset.STRUCTURE_SYNC_RULES)
            self.assertIn("virial", dataset.STRUCTURE_SYNC_RULES)

            before_energy_ver = dataset.energy.data.version
            frame = dataset.structure.all_data[0]
            frame.energy = frame.num_atoms * (-1.234567890123)
            dataset.sync_structures("energy", [0])
            self.assertGreater(dataset.energy.data.version, before_energy_ver)
            np.testing.assert_allclose(
                dataset.energy.all_data[0, dataset.energy.x_cols],
                [-1.234567890123],
                atol=1e-12,
            )
        finally:
            Config.set("nep", "data_precision", prev_precision or "float32")

    def test_tace_norm_mode_syncs_force_and_mforce_vectors_on_remove_and_revoke(self) -> None:
        from NepTrainKit.core.types import ForcesMode

        prev_mode = Config.get("widget", "forces_data", ForcesMode.Raw)
        try:
            Config.set("widget", "forces_data", ForcesMode.Norm)
            dataset = self._load("predict_force_mag.xyz")
            self.assertIsNot(dataset.force, dataset._force_vector_dataset)
            self.assertIsNot(dataset.mforce, dataset._mforce_vector_dataset)
            orig_force_atoms = dataset._force_vector_dataset.num
            orig_mforce_atoms = dataset._mforce_vector_dataset.num
            atoms_in_first = int(dataset.atoms_num_list[0])

            dataset.remove(0)
            self.assertEqual(dataset._force_vector_dataset.num, orig_force_atoms - atoms_in_first)
            self.assertEqual(dataset._mforce_vector_dataset.num, orig_mforce_atoms - atoms_in_first)

            dataset.revoke()
            self.assertEqual(dataset._force_vector_dataset.num, orig_force_atoms)
            self.assertEqual(dataset._mforce_vector_dataset.num, orig_mforce_atoms)

            dataset.select(0)
            dataset.update_structure_metadata(["force_mag"], {})
            for plot in (dataset.mforce, dataset._mforce_vector_dataset):
                self.assertTrue(np.isnan(plot.all_data[plot.convert_index(0), plot.x_cols]).all())
        finally:
            Config.set("widget", "forces_data", prev_mode if prev_mode is not None else ForcesMode.Raw)


if __name__ == "__main__":
    unittest.main()

