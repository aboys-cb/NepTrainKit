#!/usr/bin/env python
# -*- coding: utf-8 -*-
import unittest

import pytest
import numpy as np
from pathlib import Path
import os
import shutil
import tempfile
import uuid
from types import MethodType, SimpleNamespace
from unittest.mock import MagicMock, patch


# Keep test config/database writes inside the repository sandbox.
# This must run before importing NepTrainKit modules because NepTrainKit.config
# initialises the database connection at import time.
os.environ["LOCALAPPDATA"] = str(Path(__file__).resolve().parent / "_localappdata")

from NepTrainKit.core.io import NepTrainResultData,NepPolarizabilityResultData,NepDipoleResultData
from NepTrainKit.core.io.base import DPPlotData, NepPlotData, ResultData
from NepTrainKit.core import MessageManager
from NepTrainKit.core.energy_shift import EnergyBaselinePreset
from NepTrainKit.core.precision import get_storage_float_dtype
from numpy.testing import assert_allclose
from NepTrainKit.core.structure import Structure
from NepTrainKit.core.types import CanvasMode, ForcesMode
from NepTrainKit.config import  Config
from PySide6.QtCore import QCoreApplication, QEvent, QTimer
from PySide6.QtTest import QSignalSpy
from PySide6.QtWidgets import QApplication, QProgressDialog, QWidget
from NepTrainKit.ui.widgets.dialog import ShiftEnergyDialogValues
import NepTrainKit.ui.widgets.dialog as dialog_module
import NepTrainKit.ui.views.nep as nep_view_module
import NepTrainKit.ui.pages.show_nep as show_nep_module
from NepTrainKit.ui.canvas.vispy.structure import StructurePlotWidget, StructureTurntableCamera
from NepTrainKit.ui.canvas.structure_view import structure_view_state

Config()
Config.set("nep", "backend","cpu")
Config.set("nep", "data_precision", "float32")

class TestNepTrainResultData( unittest.TestCase):
    def setUp(self):
        self.test_dir = Path(__file__).parent
        self.data_dir = os.path.join(self.test_dir, "data/nep")
        self.train_path = os.path.join(self.data_dir, "train.xyz")
        self._tmp_dirs = []

    def tearDown(self):
        for tmp in self._tmp_dirs:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_from_path_propagates_prefetched_structure_errors(self):
        with patch.object(
            NepTrainResultData,
            "set_structures",
            side_effect=ValueError("invalid in-memory structures"),
        ):
            with self.assertRaisesRegex(ValueError, "invalid in-memory structures"):
                NepTrainResultData.from_path(
                    self.train_path,
                    structures=[object()],
                    cache_outputs=False,
                )

    def test_load_train(self):
        """Load, select, delete and export a train.xyz with all four targets."""
        tmp_dir = self._make_nep_workdir()
        result = NepTrainResultData.from_path(os.path.join(tmp_dir, "train.xyz"))
        result.load()

        # Energy/stress/virial are per structure; force is per atom.
        self.assertEqual(result.energy.num, 25)
        self.assertEqual(result.stress.num, 25)
        self.assertEqual(result.virial.num, 25)
        self.assertEqual(result.force.num, 6250)

        result.select([0, 1, 3])
        self.assertEqual(result.select_index, {0, 1, 3})
        result.uncheck(0)
        self.assertEqual(result.select_index, {1, 3})

        result.delete_selected()
        self.assertEqual(result.select_index, set())
        self.assertEqual(result.energy.num, 23)
        self.assertEqual(result.stress.num, 23)
        self.assertEqual(result.virial.num, 23)
        self.assertEqual(result.force.num, 5750)

        result.export_model_xyz(tmp_dir)
        good = Structure.read_multiple(os.path.join(tmp_dir, "export_good_model.xyz"))
        removed = Structure.read_multiple(os.path.join(tmp_dir, "export_remove_model.xyz"))
        self.assertEqual(len(good), 23)
        self.assertEqual(len(removed), 2)

    def test_export_model_npy_skips_empty_removed_dataset_and_preserves_existing_output(self):
        tmp_dir = self._make_nep_workdir()
        local_train = os.path.join(tmp_dir, "train.xyz")
        result = NepTrainResultData.from_path(local_train)
        result.load()

        stale_removed = Path(tmp_dir) / "export_remove_model"
        stale_removed.mkdir()
        (stale_removed / "stale.txt").write_text("old", encoding="utf8")

        with (
            patch.object(MessageManager, "send_info_message") as send_info,
            patch.object(MessageManager, "send_warning_message") as send_warning,
        ):
            result.export_model_npy(tmp_dir, group_by_config_type=False)

        self.assertTrue((Path(tmp_dir) / "export_good_model").is_dir())
        self.assertEqual((stale_removed / "stale.txt").read_text(encoding="utf8"), "old")
        self.assertIn(str(stale_removed), send_warning.call_args.args[0])
        send_info.assert_called_once_with(f"File exported to: {tmp_dir}")

    def _make_nep_workdir(self) -> str:
        tmp_path = Path(tempfile.mkdtemp(prefix=f"nep_test_{uuid.uuid4().hex}_"))
        tmp_dir = str(tmp_path)
        self._tmp_dirs.append(tmp_dir)
        for item in os.listdir(self.data_dir):
            src = os.path.join(self.data_dir, item)
            dst = os.path.join(tmp_dir, item)
            if os.path.isdir(src):
                shutil.copytree(src, dst)
            else:
                shutil.copy2(src, dst)
        return tmp_dir

    def test_export_active_xyz(self):
        tmp_dir = self._make_nep_workdir()
        local_train = os.path.join(tmp_dir, "train.xyz")
        result = NepTrainResultData.from_path(local_train)
        result.load()

        result.select([0, 1])
        result.delete_selected()

        export_path = os.path.join(tmp_dir, "active_structures.xyz")
        result.export_active_xyz(export_path)
        exported = Structure.read_multiple(export_path)
        self.assertEqual(len(exported), int(result.structure.now_data.shape[0]))

    def test_mixed_export_dialog_choice_reaches_active_npy_writer(self):
        export_method = MagicMock()
        widget = SimpleNamespace(
            _dataset_ready=lambda: True,
            _choose_export_format=lambda: ("deepmd/npy/mixed", True, 16),
            nep_result_data=SimpleNamespace(
                structure=SimpleNamespace(now_data=np.empty(1, dtype=object)),
                prepare_export=MagicMock(return_value=export_method),
            ),
        )
        widget._export_structures = MethodType(show_nep_module.ShowNepWidget._export_structures, widget)
        worker = MagicMock()
        with (
            patch.object(show_nep_module, "BackgroundTask", return_value=worker),
            patch.object(show_nep_module, "call_path_dialog", return_value="/tmp/export"),
        ):
            show_nep_module.ShowNepWidget.export_active_structures(widget)

        widget.nep_result_data.prepare_export.assert_called_once_with("active", npy=True)
        worker.start_work.assert_called_once_with(
            export_method,
            "/tmp/export",
            npy_format="mixed",
            group_by_config_type=True,
            mixed_atom_numb_pad=16,
        )

    def test_sync_structures_updates_all_fields(self):
        tmp_dir = self._make_nep_workdir()
        local_train = os.path.join(tmp_dir, "train.xyz")
        result = NepTrainResultData.from_path(local_train)
        result.load()


        target_idx=10

        self.assertIsNotNone(target_idx)
        structure = result.structure.all_data[target_idx]
        structure.virial=np.array([1,2,3,1,2,3,1,2,3])
        structure.energy = structure.num_atoms * 2.5
        new_forces = np.full_like(structure.forces, 0.1234, dtype=np.float32)
        structure.forces = new_forces
        new_virial = np.linspace(1.0, 9.0, num=9, dtype=np.float32)
        structure.virial = new_virial

        result.sync_structures(fields=None, structure_indices=[target_idx])

        expected_energy = np.array([structure.per_atom_energy], dtype=get_storage_float_dtype())
        synced_energy = result.energy.now_data[target_idx, result.energy.x_cols]
        assert_allclose(synced_energy, expected_energy, atol=1e-12)

        force_rows = result.force.convert_index([target_idx])
        synced_force = result.force.now_data[force_rows, result.force.x_cols].reshape(-1, 3)
        assert_allclose(synced_force, new_forces, atol=1e-6)

        virial_rows = result.virial.convert_index([target_idx])
        expected_virial = structure.nep_virial.astype(get_storage_float_dtype(), copy=False)
        assert_allclose(
            result.virial.now_data[virial_rows, result.virial.x_cols],
            expected_virial.reshape(1, -1),
            atol=1e-6,
        )

        stress_rows = result.stress.convert_index([target_idx])
        atoms = result.atoms_num_list[target_idx]
        coeff = atoms / structure.volume
        expected_stress = (expected_virial * coeff * 160.21766208).astype(get_storage_float_dtype(), copy=False)
        assert_allclose(
            result.stress.now_data[stress_rows, result.stress.x_cols],
            expected_stress.reshape(1, -1),
            atol=1e-5,
        )

    def test_sync_structures_updates_all_when_indices_missing(self):
        tmp_dir = self._make_nep_workdir()
        local_train = os.path.join(tmp_dir, "train.xyz")
        result = NepTrainResultData.from_path(local_train)
        result.load()

        indices = list(map(int, result.structure.now_indices[:2]))
        expected = []
        for idx, per_atom in zip(indices, (3.0, 4.5)):
            structure = result.structure.all_data[idx]
            structure.energy = structure.num_atoms * per_atom
            expected.append(per_atom)

        result.sync_structures("energy")
        for idx, per_atom in zip(indices, expected):
            synced_energy = result.energy.now_data[idx, result.energy.x_cols]
            assert_allclose(synced_energy, np.array([per_atom], dtype=get_storage_float_dtype()), atol=1e-12)

    def test_sync_structures_respects_force_mode_norm(self):
        tmp_dir = self._make_nep_workdir()
        prev_mode = Config.get("widget", "forces_data", ForcesMode.Raw)
        self.addCleanup(lambda: Config.set("widget", "forces_data", prev_mode if prev_mode is not None else ForcesMode.Raw))
        Config.set("widget", "forces_data", ForcesMode.Norm)

        local_train = os.path.join(tmp_dir, "train.xyz")
        result = NepTrainResultData.from_path(local_train)
        result.load()

        target_idx = int(result.structure.now_indices[0])
        structure = result.structure.all_data[target_idx]
        new_forces = np.full_like(structure.forces, 0.25, dtype=np.float32)
        structure.forces = new_forces

        result.sync_structures("force", [target_idx])
        index=result.force.convert_index(target_idx)
        synced_force = result.force.now_data[index, result.force.x_cols]

        expected_norm = np.linalg.norm(new_forces, axis=0, keepdims=True).astype(get_storage_float_dtype(), copy=False)
        assert_allclose(synced_force, expected_norm, atol=1e-6)

    def test_sync_structures_respects_force_mode_raw(self):
        tmp_dir = self._make_nep_workdir()
        prev_mode = Config.get("widget", "forces_data", ForcesMode.Raw)
        self.addCleanup(lambda: Config.set("widget", "forces_data", prev_mode if prev_mode is not None else ForcesMode.Raw))
        Config.set("widget", "forces_data", ForcesMode.Raw)

        local_train = os.path.join(tmp_dir, "train.xyz")
        result = NepTrainResultData.from_path(local_train)
        result.load()

        target_idx = int(result.structure.now_indices[0])
        structure = result.structure.all_data[target_idx]
        new_forces = np.full_like(structure.forces, 0.25, dtype=np.float32)
        structure.forces = new_forces

        result.sync_structures("force", [target_idx])
        rows = result.force.convert_index([target_idx])
        synced_force = result.force.now_data[rows, result.force.x_cols].reshape(-1, 3)

        assert_allclose(synced_force, new_forces, atol=1e-6)

    def test_sync_structures_ignores_removed_and_unknown(self):
        tmp_dir = self._make_nep_workdir()
        local_train = os.path.join(tmp_dir, "train.xyz")
        result = NepTrainResultData.from_path(local_train)
        result.load()

        result.remove(0)
        snapshot = result.energy.now_data.copy()

        result.sync_structures("energy", [0])
        assert_allclose(result.energy.now_data, snapshot, atol=1e-12)

        result.sync_structures(["energy", "unknown"], [0, 1])
        assert_allclose(result.energy.now_data, snapshot, atol=1e-12)


    def test_inverse_select(self):
        result = NepTrainResultData.from_path(self.train_path)
        result.load()
        result.select([0,1,3])
        result.uncheck(0)
        result.inverse_select()
        self.assertEqual(len(result.select_index), result.num-2)
        self.assertNotIn(1, result.select_index)
        self.assertNotIn(3, result.select_index)

    def test_clear_selection_notifies_listeners_and_drops_history(self):
        tmp_dir = self._make_nep_workdir()
        result = NepTrainResultData.from_path(os.path.join(tmp_dir, "train.xyz"))
        result.load()
        result.select([0, 1])
        notified = []
        result.updateInfoSignal.connect(lambda: notified.append(len(result.select_index)))

        self.assertTrue(result.clear_selection())
        self.assertEqual(result.select_index, set())
        self.assertEqual(notified, [0])
        self.assertFalse(result.undo_selection())
        self.assertFalse(result.clear_selection())
        self.assertEqual(notified, [0])

    def test_undo_selection_history(self):
        tmp_dir = self._make_nep_workdir()
        local_train = os.path.join(tmp_dir, "train.xyz")
        result = NepTrainResultData.from_path(local_train)
        result.load()

        result.select([0, 1])
        result.uncheck(0)
        result.inverse_select()

        self.assertTrue(result.undo_selection())
        self.assertEqual(result.select_index, {1})
        self.assertTrue(result.undo_selection())
        self.assertEqual(result.select_index, {0, 1})
        self.assertTrue(result.undo_selection())
        self.assertEqual(result.select_index, set())
        self.assertFalse(result.undo_selection())

        result.select([0, 1])
        result.delete_selected()
        self.assertFalse(result.undo_selection())


class _ShiftDummyStructure:
    def __init__(self, config_types=None, total_structures: int = 3):
        self._config_types = list(config_types or ["A", "B"])
        self.now_data = [object() for _ in range(total_structures)]

    def get_all_config(self, _search_type):
        return list(self._config_types)


class _ShiftDummyData:
    def __init__(self):
        self.select_index = {0}
        self.structure = _ShiftDummyStructure()

    def iter_shift_energy_baseline(self, *_args, **_kwargs):
        if False:
            yield 1


class _FakeShiftDialog:
    def __init__(self, accepted: bool, values: ShiftEnergyDialogValues):
        self._accepted = accepted
        self._values = values

    def exec(self):
        return self._accepted

    def collect_values(self):
        return self._values


class TestNepResultPlotWidgetShiftEnergyBaseline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._app = QApplication.instance() or QApplication([])

    @staticmethod
    def _make_widget(data):
        widget = nep_view_module.NepResultPlotWidget.__new__(nep_view_module.NepResultPlotWidget)
        widget._parent = None
        widget.canvas = SimpleNamespace(
            nep_result_data=data,
            plot_nep_result=MagicMock(),
        )
        return widget

    def test_shift_energy_baseline_cancel_does_not_run_task(self):
        data = _ShiftDummyData()
        values = ShiftEnergyDialogValues()
        dialog = _FakeShiftDialog(False, values)
        widget = self._make_widget(data)

        with patch.object(
            nep_view_module.NepResultPlotWidget,
            "_build_shift_energy_dialog",
            return_value=dialog,
        ), patch.object(nep_view_module.NepResultPlotWidget, "_run_shift_energy_task") as run_mock:
            widget.shift_energy_baseline()

        run_mock.assert_not_called()
        widget.canvas.plot_nep_result.assert_not_called()

    def test_shift_energy_baseline_passes_selected_preset_to_runner(self):
        data = _ShiftDummyData()
        values = ShiftEnergyDialogValues(
            group_patterns=["A.*"],
            alignment_mode="REF_GROUP",
            max_generations=123,
            population_size=7,
            convergence_tol=1e-5,
            selected_preset_name="preset_a",
        )
        dialog = _FakeShiftDialog(True, values)
        widget = self._make_widget(data)
        preset = EnergyBaselinePreset(metadata={"name": "preset_a"})
        captured: dict[str, object] = {}

        def _capture_run(_self, _data, _ref_index, run_values, selected_preset):
            captured["values"] = run_values
            captured["selected_preset"] = selected_preset
            return {"apply_stats": {"shifted_structures": 1, "total_structures": 3, "unmatched_config_types": []}}

        with patch.object(
            nep_view_module.NepResultPlotWidget,
            "_build_shift_energy_dialog",
            return_value=dialog,
        ), patch.object(
            nep_view_module,
            "load_energy_baseline_preset",
            return_value=preset,
        ) as load_mock, patch.object(
            nep_view_module.NepResultPlotWidget,
            "_run_shift_energy_task",
            autospec=True,
            side_effect=_capture_run,
        ):
            widget.shift_energy_baseline()

        load_mock.assert_called_once_with("preset_a")
        self.assertIs(captured["selected_preset"], preset)
        self.assertIs(captured["values"], values)
        widget.canvas.plot_nep_result.assert_called_once()

    def test_shift_energy_baseline_save_preset_after_run(self):
        data = _ShiftDummyData()
        values = ShiftEnergyDialogValues(
            group_patterns=["A.*"],
            save_preset=True,
            preset_name="custom_baseline",
        )
        dialog = _FakeShiftDialog(True, values)
        widget = self._make_widget(data)
        baseline = EnergyBaselinePreset(metadata={})

        with patch.object(
            nep_view_module.NepResultPlotWidget,
            "_build_shift_energy_dialog",
            return_value=dialog,
        ), patch.object(
            nep_view_module.NepResultPlotWidget,
            "_run_shift_energy_task",
            return_value={"baseline": baseline},
        ), patch.object(nep_view_module, "save_energy_baseline_preset") as save_mock:
            widget.shift_energy_baseline()

        save_mock.assert_called_once_with("custom_baseline", baseline)
        widget.canvas.plot_nep_result.assert_called_once()

    def test_shift_energy_baseline_invalid_selected_preset_aborts(self):
        data = _ShiftDummyData()
        values = ShiftEnergyDialogValues(selected_preset_name="missing_preset")
        dialog = _FakeShiftDialog(True, values)
        widget = self._make_widget(data)

        with patch.object(
            nep_view_module.NepResultPlotWidget,
            "_build_shift_energy_dialog",
            return_value=dialog,
        ), patch.object(
            nep_view_module,
            "load_energy_baseline_preset",
            return_value=None,
        ), patch.object(
            nep_view_module.NepResultPlotWidget,
            "_run_shift_energy_task",
        ) as run_mock, patch.object(
            nep_view_module.MessageManager,
            "send_warning_message",
        ) as warn_mock:
            widget.shift_energy_baseline()

        run_mock.assert_not_called()
        warn_mock.assert_called_once_with("Selected preset unavailable.")
        widget.canvas.plot_nep_result.assert_not_called()


class TestNepResultPlotWidgetCanvasFactory(unittest.TestCase):
    def test_apply_canvas_mode_is_noop_when_unified_on_vispy(self):
        widget = nep_view_module.NepResultPlotWidget.__new__(nep_view_module.NepResultPlotWidget)
        self.assertFalse(nep_view_module.NepResultPlotWidget.apply_canvas_mode(widget, CanvasMode.VISPY.value))

    def test_set_dataset_plots_directly_on_vispy_canvas(self):
        widget = nep_view_module.NepResultPlotWidget.__new__(nep_view_module.NepResultPlotWidget)
        widget.last_figure_num = 1
        widget.canvas = SimpleNamespace(
            init_axes=MagicMock(),
            set_nep_result_data=MagicMock(),
            plot_nep_result=MagicMock(),
        )
        dataset = SimpleNamespace(datasets=[object(), object()])

        nep_view_module.NepResultPlotWidget.set_dataset(widget, dataset)

        widget.canvas.init_axes.assert_called_once_with(2)
        widget.canvas.set_nep_result_data.assert_called_once_with(dataset)
        widget.canvas.plot_nep_result.assert_called_once_with()
        self.assertEqual(widget.last_figure_num, 2)

    def test_failed_prepared_switch_keeps_existing_canvas(self):
        widget = nep_view_module.NepResultPlotWidget.__new__(nep_view_module.NepResultPlotWidget)
        widget._layout = MagicMock()
        widget._canvas_fallback_warned = False
        widget._vispy_unavailable = False
        old_canvas = object()
        old_host = object()
        widget.canvas = old_canvas
        widget._canvas_host_widget = old_host
        candidate = SimpleNamespace(
            init_axes=MagicMock(side_effect=RuntimeError("render failed")),
            close=MagicMock(),
        )
        candidate_host = MagicMock()
        dataset = SimpleNamespace(datasets=[object()])

        with patch.object(nep_view_module, "create_result_canvas", return_value=(candidate, False)), patch.object(
            nep_view_module, "resolve_canvas_host_widget", return_value=candidate_host
        ), patch.object(nep_view_module.MessageManager, "send_warning_message") as warn_mock:
            switched = nep_view_module.NepResultPlotWidget.swith_canvas(
                widget,
                CanvasMode.VISPY.value,
                dataset=dataset,
            )

        self.assertFalse(switched)
        self.assertIs(widget.canvas, old_canvas)
        widget._layout.removeWidget.assert_not_called()
        candidate.close.assert_called_once_with()
        warn_mock.assert_called_once()

    def test_swith_canvas_uses_factory_and_host_widget(self):
        widget = nep_view_module.NepResultPlotWidget.__new__(nep_view_module.NepResultPlotWidget)
        widget._layout = MagicMock()
        widget._canvas_fallback_warned = False
        canvas_obj = object()
        host_widget = object()

        with patch.object(nep_view_module, "create_result_canvas", return_value=(canvas_obj, False)) as create_mock, patch.object(
            nep_view_module, "resolve_canvas_host_widget", return_value=host_widget
        ) as resolve_mock:
            nep_view_module.NepResultPlotWidget.swith_canvas(widget, "pyqtgraph")

        self.assertIs(widget.canvas, canvas_obj)
        create_mock.assert_called_once_with("vispy", widget)
        resolve_mock.assert_called_once_with(canvas_obj)
        widget._layout.addWidget.assert_called_once_with(host_widget)

    def test_swith_canvas_warns_only_once_for_fallback(self):
        widget = nep_view_module.NepResultPlotWidget.__new__(nep_view_module.NepResultPlotWidget)
        widget._layout = MagicMock()
        widget._canvas_fallback_warned = False

        with patch.object(
            nep_view_module,
            "create_result_canvas",
            side_effect=[(object(), True), (object(), True)],
        ), patch.object(
            nep_view_module,
            "resolve_canvas_host_widget",
            side_effect=[object(), object()],
        ), patch.object(nep_view_module.MessageManager, "send_warning_message") as warn_mock:
            nep_view_module.NepResultPlotWidget.swith_canvas(widget, "vispy")
            nep_view_module.NepResultPlotWidget.swith_canvas(widget, "vispy")

        warn_mock.assert_called_once_with(
            "VisPy 2D scatter canvas failed to initialize; switched to read-only placeholder. Try enabling Software OpenGL rendering in Settings."
        )
        self.assertTrue(widget._canvas_fallback_warned)


class TestTrainingOverlayDialog(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._app = QApplication.instance() or QApplication([])

    def test_dialog_uses_result_canvas_and_single_axis(self):
        from PySide6.QtWidgets import QWidget

        fake_canvas = SimpleNamespace(
            tool_bar=None,
            set_nep_result_data=MagicMock(),
            init_axes=MagicMock(),
            plot_nep_result=MagicMock(),
            apply_overlay_groups=MagicMock(),
        )
        host_widget = QWidget()

        pca_data = {
            "training_pca": np.array([[0.0, 0.0]], dtype=np.float32),
            "current_pca": np.array([[1.0, 1.0], [2.0, 2.0]], dtype=np.float32),
            "selected_current_indices": np.array([1], dtype=np.int32),
        }

        with patch.object(dialog_module, "create_result_canvas", return_value=(fake_canvas, False)) as create_mock, patch.object(
            dialog_module,
            "resolve_canvas_host_widget",
            return_value=host_widget,
        ) as resolve_mock:
            dlg = dialog_module.TrainingOverlayDialog(parent=None, pca_data=pca_data, canvas_type="pyqtgraph")

        create_mock.assert_called_once_with("vispy", dlg)
        resolve_mock.assert_called_once_with(fake_canvas)
        fake_canvas.init_axes.assert_called_once_with(1)
        fake_canvas.plot_nep_result.assert_called_once()
        fake_canvas.apply_overlay_groups.assert_called_once()
        loaded_ids, selected_ids = fake_canvas.apply_overlay_groups.call_args.args
        self.assertListEqual(list(map(int, loaded_ids)), [1, 2])
        self.assertListEqual(list(map(int, selected_ids)), [2])

        result_data = fake_canvas.set_nep_result_data.call_args.args[0]
        self.assertEqual(len(result_data.datasets), 1)
        self.assertEqual(result_data.datasets[0].display_title, "Training Overlay")
        self.assertEqual(result_data.datasets[0].x_label, "PC1")
        self.assertEqual(result_data.datasets[0].y_label, "PC2")
        self.assertFalse(result_data.datasets[0].parity_mode)

    def test_dialog_shows_fallback_hint_for_vispy_failure(self):
        fake_canvas = SimpleNamespace(
            tool_bar=None,
            set_nep_result_data=MagicMock(),
            init_axes=MagicMock(),
            plot_nep_result=MagicMock(),
            apply_overlay_groups=MagicMock(),
        )
        from PySide6.QtWidgets import QWidget

        with patch.object(dialog_module, "create_result_canvas", return_value=(fake_canvas, True)), patch.object(
            dialog_module,
            "resolve_canvas_host_widget",
            return_value=QWidget(),
        ):
            dlg = dialog_module.TrainingOverlayDialog(parent=None, pca_data={}, canvas_type="vispy")

        self.assertIn("read-only placeholder", dlg._plot_hint_label.text().lower())


class _SparseBoxControl:
    def __init__(self, value, items=None):
        self._value = value
        self._items = list(items or [])

    def value(self):
        return self._value

    def setValue(self, value):
        self._value = value

    def currentIndex(self):
        return self._value

    def setCurrentIndex(self, value):
        self._value = value

    def currentData(self):
        if self._items and isinstance(self._value, int) and 0 <= self._value < len(self._items):
            return self._items[self._value]
        return self._value

    def findData(self, value):
        try:
            return self._items.index(value)
        except ValueError:
            return -1

    def text(self):
        return self._value

    def setText(self, value):
        self._value = value

    def isChecked(self):
        return bool(self._value)


class _SparseBox:
    def __init__(
        self,
        accepted=True,
        training_path="train.xyz",
        show_overlay=True,
        selection_strategy="global",
        sampling_mode="count",
        physics_count_mode="limit",
    ):
        self._accepted = accepted
        self.intSpinBox = _SparseBoxControl(5)
        self.doubleSpinBox = _SparseBoxControl(0.1)
        self.coverageRadiusSpinBox = _SparseBoxControl(0.25)
        self.regionCheck = _SparseBoxControl(False)
        self.descriptorCombo = _SparseBoxControl(0, ["reduced", "raw"])
        self.modeCombo = _SparseBoxControl(
            1 if sampling_mode == "r2" else 0,
            ["count", "r2"],
        )
        self.strategyCombo = _SparseBoxControl(
            {"global": 0, "element_set": 1, "physics": 2}.get(
                selection_strategy,
                0,
            ),
            ["global", "element_set", "physics"],
        )
        self.physicsCountModeCombo = _SparseBoxControl(
            1 if physics_count_mode == "automatic" else 0,
            ["limit", "automatic"],
        )
        self.r2SpinBox = _SparseBoxControl(0.9)
        self.trainingPathEdit = _SparseBoxControl(training_path)
        self.trainingOverlayCheck = _SparseBoxControl(show_overlay)

    def exec(self):
        return self._accepted


class _OverlayDialogRecorder:
    last_kwargs = None
    shown = False

    def __init__(self, *args, **kwargs):
        type(self).last_kwargs = kwargs

    @staticmethod
    def compute_pca_data(*_args, **_kwargs):
        return {
            "training_pca": np.array([[0.0, 0.0]], dtype=np.float32),
            "current_pca": np.array([[1.0, 1.0]], dtype=np.float32),
            "selected_current_indices": np.array([0], dtype=np.int32),
        }

    def show(self):
        type(self).shown = True


class TestSparseMessageBoxStrategy(unittest.TestCase):
    def test_dialog_uses_fluent_grouping_without_a_scroll_area(self):
        from PySide6.QtWidgets import QAbstractScrollArea, QWidget
        from qfluentwidgets import SimpleCardWidget, StrongBodyLabel

        self._app = QApplication.instance() or QApplication([])
        parent = QWidget()
        parent.resize(900, 760)
        box = dialog_module.SparseMessageBox(parent)
        box.strategyCombo.setCurrentIndex(box.strategyCombo.findData("physics"))
        box.show()
        self._app.processEvents()

        self.assertIsInstance(box.titleLabel, StrongBodyLabel)
        self.assertIsInstance(box._frame, SimpleCardWidget)
        self.assertIsInstance(box.advancedFrame, SimpleCardWidget)
        self.assertEqual(box.findChildren(QAbstractScrollArea), [])
        self.assertGreaterEqual(box.widget.width(), 600)
        self.assertEqual(box.frame_layout.contentsMargins().left(), 14)
        self.assertEqual(box.frame_layout.verticalSpacing(), 10)
        self.assertTrue(box.advancedFrame.isAncestorOf(box.regionCheck))
        self.assertTrue(box.advancedFrame.isAncestorOf(box.trainingOverlayCheck))

        box.strategyCombo.setCurrentIndex(box.strategyCombo.findData("global"))
        box.modeCombo.setCurrentIndex(box.modeCombo.findData("r2"))
        self._app.processEvents()
        self.assertLessEqual(box.widget.sizeHint().height(), parent.height())
        self.assertFalse(box.r2SpinBox.isHidden())

    def test_structured_strategies_lock_validated_descriptor_and_mode(self):
        from PySide6.QtWidgets import QWidget

        self._app = QApplication.instance() or QApplication([])
        parent = QWidget()
        box = dialog_module.SparseMessageBox(parent)
        box.modeCombo.setCurrentIndex(box.modeCombo.findData("r2"))
        box.descriptorCombo.setCurrentIndex(box.descriptorCombo.findData("reduced"))

        box.strategyCombo.setCurrentIndex(box.strategyCombo.findData("element_set"))

        self.assertEqual(box.modeCombo.currentData(), "count")
        self.assertEqual(box.descriptorCombo.currentData(), "raw")
        self.assertFalse(box.modeCombo.isEnabled())
        self.assertFalse(box.descriptorCombo.isEnabled())
        self.assertTrue(box.r2SpinBox.isHidden())
        self.assertTrue(box.modeCombo.isHidden())
        self.assertTrue(box.descriptorCombo.isHidden())

        box.strategyCombo.setCurrentIndex(box.strategyCombo.findData("physics"))
        self.assertEqual(box.modeCombo.currentData(), "count")
        self.assertEqual(box.descriptorCombo.currentData(), "raw")
        self.assertFalse(box.modeCombo.isEnabled())
        self.assertFalse(box.descriptorCombo.isEnabled())
        self.assertIn("atomic environments", box.strategyHint.text())
        self.assertIn("only for spin models", box.strategyHint.text())
        self.assertFalse(box.physicsCountModeCombo.isHidden())
        box.physicsCountModeCombo.setCurrentIndex(
            box.physicsCountModeCombo.findData("automatic")
        )
        self.assertTrue(box.intSpinBox.isHidden())
        self.assertTrue(box.doubleSpinBox.isHidden())
        self.assertFalse(box.coverageRadiusSpinBox.isHidden())
        self.assertEqual(box.coverageRadiusSpinBox.value(), 0.25)

        box.strategyCombo.setCurrentIndex(box.strategyCombo.findData("global"))
        self.assertEqual(box.modeCombo.currentData(), "r2")
        self.assertEqual(box.descriptorCombo.currentData(), "reduced")
        self.assertTrue(box.modeCombo.isEnabled())
        self.assertTrue(box.descriptorCombo.isEnabled())
        self.assertFalse(box.r2SpinBox.isHidden())
        self.assertTrue(box.coverageRadiusSpinBox.isHidden())

class TestNepResultPlotWidgetSparseOverlay(unittest.TestCase):
    def setUp(self):
        self._prev_canvas = Config.get("widget", "canvas_type", "pyqtgraph")
        self._prev_coverage_radius = Config.getfloat("widget", "sparse_coverage_radius", 0.25)
        self._prev_training_path = Config.get("widget", "sparse_training_path", "")
        self._prev_strategy = Config.get("widget", "sparse_selection_strategy", "global")
        self._prev_sampling_mode = Config.get(
            "widget",
            "sparse_sampling_mode",
            "count",
        )
        self._prev_physics_count_mode = Config.get(
            "widget",
            "sparse_physics_count_mode",
            "limit",
        )
        Config.set("widget", "sparse_selection_strategy", "global")

    def tearDown(self):
        Config.set("widget", "canvas_type", self._prev_canvas)
        Config.set("widget", "sparse_coverage_radius", self._prev_coverage_radius)
        Config.set("widget", "sparse_training_path", self._prev_training_path)
        Config.set("widget", "sparse_selection_strategy", self._prev_strategy)
        Config.set("widget", "sparse_sampling_mode", self._prev_sampling_mode)
        Config.set(
            "widget",
            "sparse_physics_count_mode",
            self._prev_physics_count_mode,
        )
        _OverlayDialogRecorder.last_kwargs = None
        _OverlayDialogRecorder.shown = False

    def test_sparse_point_calls_real_result_data_interface(self):
        for strategy, count_mode in (
            ("global", "limit"),
            ("element_set", "limit"),
            ("physics", "limit"),
            ("physics", "automatic"),
        ):
            with self.subTest(strategy=strategy, count_mode=count_mode):
                Config.set("widget", "sparse_selection_strategy", strategy)
                Config.set("widget", "sparse_physics_count_mode", count_mode)
                widget = nep_view_module.NepResultPlotWidget.__new__(
                    nep_view_module.NepResultPlotWidget
                )
                widget._parent = None
                data = SimpleNamespace(
                    _sampler=SimpleNamespace(
                        sparse_point_selection=MagicMock(return_value=([1, 4], False))
                    ),
                )
                # Keep the production UI -> ResultData boundary intact.
                data.sparse_point_selection = MethodType(
                    ResultData.sparse_point_selection, data
                )
                widget.canvas = SimpleNamespace(
                    nep_result_data=data, select_index=MagicMock()
                )
                with patch.object(
                    nep_view_module,
                    "SparseMessageBox",
                    return_value=_SparseBox(
                        training_path="", show_overlay=False,
                        selection_strategy=strategy, physics_count_mode=count_mode,
                    ),
                ), patch.object(nep_view_module.MessageManager, "send_info_message"):
                    nep_view_module.NepResultPlotWidget.sparse_point(widget)

                kwargs = data._sampler.sparse_point_selection.call_args.kwargs
                self.assertEqual(kwargs["selection_strategy"], strategy)
                self.assertEqual(kwargs["physics_count_mode"], count_mode)
                widget.canvas.select_index.assert_called_once_with([1, 4], False)

    def test_sparse_point_passes_canvas_type_to_overlay_dialog(self):
        Config.set("widget", "canvas_type", "vispy")
        Config.set("widget", "sparse_training_path", "train.xyz")
        widget = nep_view_module.NepResultPlotWidget.__new__(nep_view_module.NepResultPlotWidget)
        widget._parent = None
        data = SimpleNamespace(
            sparse_point_selection=MagicMock(return_value=([3], False)),
        )
        widget.canvas = SimpleNamespace(
            nep_result_data=data,
            select_index=MagicMock(),
        )

        with patch.object(nep_view_module, "SparseMessageBox", return_value=_SparseBox()), patch.object(
            nep_view_module,
            "TrainingOverlayDialog",
            _OverlayDialogRecorder,
        ):
            nep_view_module.NepResultPlotWidget.sparse_point(widget)

        data.sparse_point_selection.assert_called_once()
        self.assertEqual(
            data.sparse_point_selection.call_args.kwargs["selection_strategy"],
            "global",
        )
        widget.canvas.select_index.assert_called_once_with([3], False)
        self.assertTrue(_OverlayDialogRecorder.shown)
        self.assertEqual(_OverlayDialogRecorder.last_kwargs["canvas_type"], "vispy")

    def test_sparse_point_skips_overlay_without_training_path(self):
        Config.set("widget", "sparse_training_path", "")
        widget = nep_view_module.NepResultPlotWidget.__new__(nep_view_module.NepResultPlotWidget)
        widget._parent = None
        data = SimpleNamespace(
            sparse_point_selection=MagicMock(return_value=([3], False)),
        )
        widget.canvas = SimpleNamespace(
            nep_result_data=data,
            select_index=MagicMock(),
        )

        with patch.object(nep_view_module, "SparseMessageBox", return_value=_SparseBox(training_path="", show_overlay=True)), patch.object(
            nep_view_module,
            "TrainingOverlayDialog",
            _OverlayDialogRecorder,
        ):
            nep_view_module.NepResultPlotWidget.sparse_point(widget)

        self.assertIsNone(_OverlayDialogRecorder.last_kwargs)

    def test_sparse_point_passes_element_set_strategy_with_raw_fixed_count(self):
        Config.set("widget", "sparse_selection_strategy", "element_set")
        widget = nep_view_module.NepResultPlotWidget.__new__(nep_view_module.NepResultPlotWidget)
        widget._parent = None
        data = SimpleNamespace(
            sparse_point_selection=MagicMock(return_value=([1, 4], False)),
            _last_sparse_group_report={("H",): {}, ("He",): {}},
        )
        widget.canvas = SimpleNamespace(
            nep_result_data=data,
            select_index=MagicMock(),
        )

        with patch.object(
            nep_view_module,
            "SparseMessageBox",
            return_value=_SparseBox(
                training_path="",
                show_overlay=False,
                selection_strategy="element_set",
            ),
        ), patch.object(nep_view_module.MessageManager, "send_info_message"):
            nep_view_module.NepResultPlotWidget.sparse_point(widget)

        kwargs = data.sparse_point_selection.call_args.kwargs
        self.assertEqual(kwargs["selection_strategy"], "element_set")
        self.assertEqual(kwargs["descriptor_source"], "raw")
        self.assertEqual(kwargs["sampling_mode"], "count")
        widget.canvas.select_index.assert_called_once_with([1, 4], False)

    def test_sparse_point_passes_physics_strategy_and_reports_strata(self):
        # The dialog restores the persisted count mode; other tests (and the
        # GUI) may have saved "automatic", so pin the mode this test asserts.
        for option, value in (("sparse_selection_strategy", "physics"),
                              ("sparse_physics_count_mode", "limit")):
            previous = Config.get("widget", option, None)
            self.addCleanup(lambda o=option, p=previous: p is not None and Config.set("widget", o, p))
            Config.set("widget", option, value)
        widget = nep_view_module.NepResultPlotWidget.__new__(
            nep_view_module.NepResultPlotWidget
        )
        widget._parent = None
        plan = SimpleNamespace(group_count=3, element_set_count=2)
        data = SimpleNamespace(
            sparse_point_selection=MagicMock(return_value=([1, 4], False)),
            _last_sparse_group_report={
                "a": {"selected_count": 1},
                "b": {"selected_count": 0},
                "c": {"selected_count": 1},
            },
            _last_sparse_physics_plan=plan,
        )
        widget.canvas = SimpleNamespace(
            nep_result_data=data,
            select_index=MagicMock(),
        )

        with patch.object(
            nep_view_module,
            "SparseMessageBox",
            return_value=_SparseBox(
                training_path="",
                show_overlay=False,
                selection_strategy="physics",
            ),
        ), patch.object(
            nep_view_module.MessageManager,
            "send_info_message",
        ) as send_info:
            nep_view_module.NepResultPlotWidget.sparse_point(widget)

        kwargs = data.sparse_point_selection.call_args.kwargs
        self.assertEqual(kwargs["selection_strategy"], "physics")
        self.assertEqual(kwargs["descriptor_source"], "raw")
        self.assertEqual(kwargs["sampling_mode"], "count")
        self.assertEqual(kwargs["physics_count_mode"], "limit")
        widget.canvas.select_index.assert_called_once_with([1, 4], False)
        self.assertIn("covered 2/3", send_info.call_args.args[0])

    def test_sparse_point_passes_automatic_physics_count_mode(self):
        Config.set("widget", "sparse_coverage_radius", 0.12)
        Config.set("widget", "sparse_selection_strategy", "physics")
        Config.set("widget", "sparse_physics_count_mode", "automatic")
        widget = nep_view_module.NepResultPlotWidget.__new__(
            nep_view_module.NepResultPlotWidget
        )
        widget._parent = None
        data = SimpleNamespace(
            sparse_point_selection=MagicMock(return_value=([], False)),
        )
        widget.canvas = SimpleNamespace(
            nep_result_data=data,
            select_index=MagicMock(),
        )

        with patch.object(
            nep_view_module,
            "SparseMessageBox",
            return_value=_SparseBox(
                training_path="",
                show_overlay=False,
                selection_strategy="physics",
                physics_count_mode="automatic",
            ),
        ):
            nep_view_module.NepResultPlotWidget.sparse_point(widget)

        kwargs = data.sparse_point_selection.call_args.kwargs
        self.assertEqual(kwargs["selection_strategy"], "physics")
        self.assertEqual(kwargs["physics_count_mode"], "automatic")
        self.assertEqual(kwargs["coverage_radius"], 0.12)

    def test_sparse_point_reports_final_coverage_r2(self):
        Config.set("widget", "sparse_sampling_mode", "r2")
        widget = nep_view_module.NepResultPlotWidget.__new__(
            nep_view_module.NepResultPlotWidget
        )
        widget._parent = None
        data = SimpleNamespace(
            sparse_point_selection=MagicMock(return_value=([2, 5], False)),
            _last_sparse_coverage_r2=0.93456,
        )
        widget.canvas = SimpleNamespace(
            nep_result_data=data,
            select_index=MagicMock(),
        )

        with patch.object(
            nep_view_module,
            "SparseMessageBox",
            return_value=_SparseBox(
                training_path="",
                show_overlay=False,
                sampling_mode="r2",
            ),
        ), patch.object(
            nep_view_module.MessageManager,
            "send_info_message",
        ) as send_info:
            nep_view_module.NepResultPlotWidget.sparse_point(widget)

        kwargs = data.sparse_point_selection.call_args.kwargs
        self.assertEqual(kwargs["selection_strategy"], "global")
        self.assertEqual(kwargs["sampling_mode"], "r2")
        widget.canvas.select_index.assert_called_once_with([2, 5], False)
        self.assertIn("final coverage R^2: 0.9346", send_info.call_args.args[0])

    def _run_sparse_background(self, strategy, count_mode, *, fail=False):
        from ase import Atoms
        from NepTrainKit.ui.threads import BackgroundTask

        # Use real ResultData and SparseSampler; only file-backed arrays are fixtures.
        workdir = tempfile.TemporaryDirectory(prefix="neptrainkit-fps-")
        self.addCleanup(workdir.cleanup)
        root = Path(workdir.name)
        data = ResultData(root / "model.nep", root / "data.xyz", root / "descriptor.out")
        indices = np.arange(4, dtype=np.int64)
        raw = np.asarray([[0.0], [1.0], [3.0], [5.0]], dtype=np.float32)
        data._descriptor_raw_all = raw
        data._descriptor_dataset = SimpleNamespace(
            now_data=np.column_stack((raw[:, 0], np.zeros(4))),
            group_array=SimpleNamespace(now_data=indices),
            data=SimpleNamespace(now_indices=indices),
        )
        data._atoms_dataset = SimpleNamespace(
            num=4,
            all_data=[Atoms("H", cell=[10, 10, 10]) for _ in indices],
        )
        widget = nep_view_module.NepResultPlotWidget.__new__(
            nep_view_module.NepResultPlotWidget
        )
        QWidget.__init__(widget)
        widget._parent = None
        widget.canvas = SimpleNamespace(nep_result_data=data, select_index=MagicMock())
        task = BackgroundTask(show_tip=False)
        progress_dialog = QProgressDialog()
        accepted = QSignalSpy(progress_dialog.accepted)
        deadline = QTimer(progress_dialog)
        deadline.setSingleShot(True)
        deadline.timeout.connect(progress_dialog.reject)
        timed_out = QSignalSpy(deadline.timeout)

        def wait_for_worker():
            # Exercise the real queued finished -> accept connection instead
            # of blocking the GUI thread and leaving its callbacks pending.
            deadline.start(10000)
            try:
                return QProgressDialog.exec(progress_dialog)
            finally:
                deadline.stop()

        values = {
            "sparse_selection_strategy": strategy,
            "sparse_physics_count_mode": count_mode,
            "sparse_sampling_mode": "count",
            "sparse_descriptor_source": "raw",
            "sparse_training_path": "",
        }
        original_get = Config.get

        def get_config(section, option, default=None):
            return values.get(option, original_get(section, option, default))

        try:
            with patch.object(Config, "get", side_effect=get_config), patch.object(
                Config, "getint", return_value=2,
            ), patch.object(Config, "getfloat", side_effect=lambda _section, option, _default:
                            0.25 if option == "sparse_coverage_radius" else 0.0), patch.object(
                Config, "set",
            ), patch.object(
                nep_view_module, "SPARSE_BACKGROUND_THRESHOLD", 4,
            ), patch.object(
                nep_view_module, "SparseMessageBox",
                return_value=_SparseBox(training_path="", show_overlay=False),
            ), patch.object(
                nep_view_module, "BackgroundTask", return_value=task,
            ) as task_factory, patch.object(
                nep_view_module, "QProgressDialog", return_value=progress_dialog,
            ), patch.object(
                progress_dialog, "exec", side_effect=wait_for_worker,
            ) as dialog_exec, patch.object(
                nep_view_module.MessageManager, "send_info_message",
            ), patch.object(
                nep_view_module.MessageManager, "send_warning_message",
            ) as warning, patch.object(
                data._sampler, "sparse_point_selection",
                wraps=data._sampler.sparse_point_selection,
            ) as sample:
                if fail:
                    sample.side_effect = RuntimeError("sampling regression sentinel")
                nep_view_module.NepResultPlotWidget.sparse_point(widget)
                task_factory.assert_called_once_with(None, show_tip=False)
                dialog_exec.assert_called_once_with()
                self.assertEqual(timed_out.count(), 0, "FPS worker did not finish")
                self.assertEqual(
                    accepted.count(), 1, "Worker did not close the progress dialog"
                )
                sample.assert_called_once()
                self.assertEqual(sample.call_args.kwargs["physics_count_mode"], count_mode)
                self.assertEqual(sample.call_args.kwargs["selection_strategy"], strategy)
                if fail:
                    self.assertEqual(task.outcome, "failed")
                    self.assertIsNone(task.result)
                    warning.assert_called_once()
                    self.assertIn("sampling regression sentinel", warning.call_args.args[0])
                    widget.canvas.select_index.assert_not_called()
                else:
                    self.assertEqual(task.outcome, "succeeded", task.error_message)
                    warning.assert_not_called()
                    selected, reverse = task.result
                    expected = {
                        ("global", "limit"): [0, 3],
                        ("element_set", "limit"): [0, 2],
                        ("physics", "limit"): [0, 2],
                        ("physics", "automatic"): [0, 1, 2, 3],
                    }[(strategy, count_mode)]
                    self.assertEqual(selected, expected)
                    self.assertFalse(reverse)
                    widget.canvas.select_index.assert_called_once_with(expected, False)
        finally:
            task.requestInterruption()
            # Join native thread-local cleanup after dispatching completion.
            self.assertTrue(task.wait(10000), "FPS worker cleanup did not finish")
            progress_dialog.close()
            progress_dialog.deleteLater()
            widget.deleteLater()
            QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    def test_sparse_point_runs_real_sampler_in_background_task(self):
        for strategy, count_mode in (
            ("global", "limit"),
            ("element_set", "limit"),
            ("physics", "limit"),
            ("physics", "automatic"),
        ):
            with self.subTest(strategy=strategy, count_mode=count_mode):
                self._run_sparse_background(strategy, count_mode)

    def test_sparse_point_reports_background_failure_without_selecting(self):
        self._run_sparse_background("physics", "automatic", fail=True)


class TestShowNepWidgetArrowCapability(unittest.TestCase):
    class _FakeStructure:
        def __init__(self, index=0, natoms=1):
            self.index = index
            self.atomic_properties = {}
            self.has_forces = False
            self._natoms = natoms

        def __len__(self):
            return self._natoms

        def copy(self):
            clone = TestShowNepWidgetArrowCapability._FakeStructure(self.index, self._natoms)
            clone.atomic_properties = {key: value.copy() for key, value in self.atomic_properties.items()}
            clone.has_forces = self.has_forces
            return clone

    def test_update_structure_arrow_availability_disables_when_unsupported(self):
        widget = show_nep_module.ShowNepWidget.__new__(show_nep_module.ShowNepWidget)
        widget.show_struct_widget = object()
        widget.structure_toolbar = SimpleNamespace(set_arrow_enabled=MagicMock())
        with patch.object(show_nep_module, "supports_structure_arrows", return_value=False):
            show_nep_module.ShowNepWidget._update_structure_arrow_availability(widget)
        widget.structure_toolbar.set_arrow_enabled.assert_called_once_with(
            False,
            "Arrow overlay is available only for vispy structure canvas.",
        )

    def test_show_arrow_dialog_guard_when_backend_not_supported(self):
        widget = show_nep_module.ShowNepWidget.__new__(show_nep_module.ShowNepWidget)
        widget.show_struct_widget = object()
        with patch.object(show_nep_module, "supports_structure_arrows", return_value=False), patch.object(
            show_nep_module.MessageManager, "send_info_message"
        ) as info_mock:
            show_nep_module.ShowNepWidget.show_arrow_dialog(widget)
        info_mock.assert_called_once_with("Arrow overlay is unavailable for current structure canvas backend.")

    def test_ml_arrow_vectors_use_nep_plot_column_order(self):
        widget = show_nep_module.ShowNepWidget.__new__(show_nep_module.ShowNepWidget)
        widget._arrow_vector_lookup_cache = {}
        rows = np.array(
            [
                [1.0, 2.0, 3.0, 10.0, 20.0, 30.0],
                [4.0, 5.0, 6.0, 40.0, 50.0, 60.0],
                [7.0, 8.0, 9.0, 70.0, 80.0, 90.0],
            ],
            dtype=np.float32,
        )
        widget.nep_result_data = SimpleNamespace(_force_vector_dataset=NepPlotData(rows, group_list=np.array([2, 1]), title="force"))
        structure = self._FakeStructure(natoms=2)

        show_nep_module.ShowNepWidget._inject_ml_arrow_vectors(widget, structure, 0)

        np.testing.assert_allclose(structure.atomic_properties[show_nep_module._ARROW_ML_FORCE], rows[:2, :3])
        np.testing.assert_allclose(structure.atomic_properties[show_nep_module._ARROW_DFT_FORCE], rows[:2, 3:])
        np.testing.assert_allclose(structure.atomic_properties[show_nep_module._ARROW_FORCE_ERROR], rows[:2, :3] - rows[:2, 3:])

    def test_ml_arrow_vectors_use_deepmd_plot_column_order(self):
        widget = show_nep_module.ShowNepWidget.__new__(show_nep_module.ShowNepWidget)
        widget._arrow_vector_lookup_cache = {}
        rows = np.array(
            [
                [10.0, 20.0, 30.0, 1.0, 2.0, 3.0],
                [40.0, 50.0, 60.0, 4.0, 5.0, 6.0],
            ],
            dtype=np.float32,
        )
        widget.nep_result_data = SimpleNamespace(_force_vector_dataset=DPPlotData(rows, group_list=np.array([2]), title="force"))
        structure = self._FakeStructure(natoms=2)

        show_nep_module.ShowNepWidget._inject_ml_arrow_vectors(widget, structure, 0)

        np.testing.assert_allclose(structure.atomic_properties[show_nep_module._ARROW_DFT_FORCE], rows[:, :3])
        np.testing.assert_allclose(structure.atomic_properties[show_nep_module._ARROW_ML_FORCE], rows[:, 3:])
        np.testing.assert_allclose(structure.atomic_properties[show_nep_module._ARROW_FORCE_ERROR], rows[:, 3:] - rows[:, :3])

    def test_deepmd_mforce_arrow_error_does_not_require_existing_mforce_property(self):
        widget = show_nep_module.ShowNepWidget.__new__(show_nep_module.ShowNepWidget)
        widget._arrow_vector_lookup_cache = {}
        rows = np.array(
            [
                [10.0, 20.0, 30.0, 1.0, 2.0, 3.0],
                [40.0, 50.0, 60.0, 4.0, 5.0, 6.0],
            ],
            dtype=np.float32,
        )
        widget.nep_result_data = SimpleNamespace(mforce=DPPlotData(rows, group_list=np.array([2]), title="mforce"))
        structure = self._FakeStructure(natoms=2)
        structure.atomic_properties["force"] = np.zeros((2, 3), dtype=np.float32)

        show_nep_module.ShowNepWidget._inject_ml_arrow_vectors(widget, structure, 0)

        self.assertNotIn("mforce", structure.atomic_properties)
        np.testing.assert_allclose(structure.atomic_properties[show_nep_module._ARROW_DFT_MFORCE], rows[:, :3])
        np.testing.assert_allclose(structure.atomic_properties[show_nep_module._ARROW_ML_MFORCE], rows[:, 3:])
        np.testing.assert_allclose(structure.atomic_properties[show_nep_module._ARROW_MFORCE_ERROR], rows[:, 3:] - rows[:, :3])

    def test_sparse_mforce_arrow_error_uses_magnetic_force_mask(self):
        rows = np.array(
            [
                [10.0, 20.0, 30.0, 1.0, 2.0, 3.0],
                [40.0, 50.0, 60.0, 4.0, 5.0, 6.0],
            ],
            dtype=np.float32,
        )
        for label in ("force_mag", "mforce"):
            with self.subTest(label=label):
                widget = show_nep_module.ShowNepWidget.__new__(show_nep_module.ShowNepWidget)
                widget._arrow_vector_lookup_cache = {}
                widget.nep_result_data = SimpleNamespace(mforce=DPPlotData(rows, group_list=np.array([2]), title="mforce"))
                structure = self._FakeStructure(natoms=3)
                structure.atomic_properties[label] = np.array(
                    [
                        [0.0, 0.0, 0.0],
                        [1.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0],
                    ],
                    dtype=np.float32,
                )

                show_nep_module.ShowNepWidget._inject_ml_arrow_vectors(widget, structure, 0)

                expected_error = np.zeros((3, 3), dtype=np.float32)
                expected_error[1:] = rows[:, 3:] - rows[:, :3]
                np.testing.assert_allclose(structure.atomic_properties[show_nep_module._ARROW_MFORCE_ERROR], expected_error)

    def test_arrow_display_names_hide_internal_ml_force_keys(self):
        labels, label_to_prop = show_nep_module.ShowNepWidget._arrow_display_names(
            [show_nep_module._ARROW_ML_FORCE, show_nep_module._ARROW_FORCE_ERROR, "spin"]
        )

        self.assertEqual(labels, ["ML force", "Force error (ML - DFT)", "spin"])
        self.assertEqual(label_to_prop["ML force"], show_nep_module._ARROW_ML_FORCE)
        self.assertEqual(label_to_prop["spin"], "spin")

    def test_existing_atomic_vector_properties_remain_arrow_options(self):
        structure = self._FakeStructure(natoms=2)
        structure.atomic_properties["spin"] = np.ones((2, 3), dtype=np.float32)
        structure.atomic_properties[show_nep_module._ARROW_ML_FORCE] = np.zeros((2, 3), dtype=np.float32)

        props = [
            name for name, arr in structure.atomic_properties.items()
            if isinstance(arr, np.ndarray) and arr.ndim == 2 and arr.shape[1] == 3
        ]
        labels, label_to_prop = show_nep_module.ShowNepWidget._arrow_display_names(props)

        self.assertIn("spin", labels)
        self.assertIn("ML force", labels)
        self.assertEqual(label_to_prop["spin"], "spin")

    def test_display_structure_copy_reuses_atomic_arrays(self):
        source = self._FakeStructure(index=0, natoms=2)
        spin = np.ones((2, 3), dtype=np.float32)
        source.atomic_properties["spin"] = spin

        display = show_nep_module.ShowNepWidget._copy_structure_for_display(source)

        self.assertIsNot(display, source)
        self.assertIsNot(display.atomic_properties, source.atomic_properties)
        self.assertIs(display.atomic_properties["spin"], spin)
        display.atomic_properties[show_nep_module._ARROW_ML_FORCE] = np.zeros((2, 3), dtype=np.float32)
        self.assertNotIn(show_nep_module._ARROW_ML_FORCE, source.atomic_properties)

    def test_show_current_structure_defers_and_coalesces_structure_render(self):
        app = QApplication.instance() or QApplication([])
        widget = show_nep_module.ShowNepWidget.__new__(show_nep_module.ShowNepWidget)
        widget._pending_structure_index = None
        widget._structure_update_scheduled = False
        widget._sync_reject_toolbar_state = MagicMock()
        source_atoms = self._FakeStructure(index=3)
        widget.nep_result_data = SimpleNamespace(get_atoms=MagicMock(return_value=source_atoms))
        widget.graph_widget = SimpleNamespace(canvas=SimpleNamespace(plot_current_point=MagicMock()))
        widget.show_struct_widget = SimpleNamespace(show_structure=MagicMock())
        widget.update_structure_bond_info = MagicMock()
        widget.struct_info_widget = SimpleNamespace(show_structure_info=MagicMock())
        widget.force_label = SimpleNamespace(setText=MagicMock())
        widget._refresh_export_actions = MagicMock()

        show_nep_module.ShowNepWidget.show_current_structure(widget, 1)
        show_nep_module.ShowNepWidget.show_current_structure(widget, 2)
        show_nep_module.ShowNepWidget.show_current_structure(widget, 3)

        self.assertEqual(widget.graph_widget.canvas.plot_current_point.call_count, 3)
        widget.show_struct_widget.show_structure.assert_not_called()

        app.processEvents()

        widget.nep_result_data.get_atoms.assert_called_once_with(3)
        widget.show_struct_widget.show_structure.assert_called_once()
        rendered_atoms = widget.show_struct_widget.show_structure.call_args.args[0]
        self.assertEqual(rendered_atoms.index, 3)
        self.assertIsNot(rendered_atoms, source_atoms)

    def test_ml_arrow_vectors_do_not_mutate_export_source_structure(self):
        app = QApplication.instance() or QApplication([])
        widget = show_nep_module.ShowNepWidget.__new__(show_nep_module.ShowNepWidget)
        widget._arrow_vector_lookup_cache = {}
        widget._pending_structure_index = None
        widget._structure_update_scheduled = False
        widget._sync_reject_toolbar_state = MagicMock()
        source_atoms = self._FakeStructure(index=0, natoms=2)
        rows = np.array(
            [
                [1.0, 2.0, 3.0, 10.0, 20.0, 30.0],
                [4.0, 5.0, 6.0, 40.0, 50.0, 60.0],
            ],
            dtype=np.float32,
        )
        widget.nep_result_data = SimpleNamespace(
            get_atoms=MagicMock(return_value=source_atoms),
            _force_vector_dataset=NepPlotData(rows, group_list=np.array([2]), title="force"),
        )
        widget.graph_widget = SimpleNamespace(canvas=SimpleNamespace(plot_current_point=MagicMock()))
        widget.show_struct_widget = SimpleNamespace(show_structure=MagicMock())
        widget.update_structure_bond_info = MagicMock()
        widget.struct_info_widget = SimpleNamespace(show_structure_info=MagicMock())
        widget.force_label = SimpleNamespace(setText=MagicMock())
        widget._refresh_export_actions = MagicMock()

        show_nep_module.ShowNepWidget.show_current_structure(widget, 0)
        app.processEvents()

        rendered_atoms = widget.show_struct_widget.show_structure.call_args.args[0]
        self.assertIn(show_nep_module._ARROW_ML_FORCE, rendered_atoms.atomic_properties)
        self.assertNotIn(show_nep_module._ARROW_ML_FORCE, source_atoms.atomic_properties)
        self.assertNotIn(show_nep_module._ARROW_DFT_FORCE, source_atoms.atomic_properties)
        self.assertNotIn(show_nep_module._ARROW_FORCE_ERROR, source_atoms.atomic_properties)

    def test_arrow_vector_lookup_keeps_force_and_mforce_cached(self):
        widget = show_nep_module.ShowNepWidget.__new__(show_nep_module.ShowNepWidget)
        widget._arrow_vector_lookup_cache = {}
        force = NepPlotData(np.zeros((2, 6), dtype=np.float32), group_list=np.array([2]), title="force")
        mforce = NepPlotData(np.ones((2, 6), dtype=np.float32), group_list=np.array([2]), title="mforce")

        show_nep_module.ShowNepWidget._arrow_vector_lookup(widget, force)
        show_nep_module.ShowNepWidget._arrow_vector_lookup(widget, mforce)

        self.assertEqual(len(widget._arrow_vector_lookup_cache), 2)

    def test_arrow_vector_pair_uses_cached_sorted_lookup(self):
        widget = show_nep_module.ShowNepWidget.__new__(show_nep_module.ShowNepWidget)
        widget._arrow_vector_lookup_cache = {}
        rows = np.array(
            [
                [1.0, 2.0, 3.0, 11.0, 12.0, 13.0],
                [4.0, 5.0, 6.0, 14.0, 15.0, 16.0],
                [7.0, 8.0, 9.0, 17.0, 18.0, 19.0],
            ],
            dtype=np.float32,
        )
        dataset = NepPlotData(rows, group_list=np.array([2, 1]), title="force")

        dft, ml = show_nep_module.ShowNepWidget._extract_arrow_vector_pair(widget, dataset, 0, 2)

        np.testing.assert_allclose(ml, rows[:2, :3])
        np.testing.assert_allclose(dft, rows[:2, 3:])
        self.assertEqual(len(widget._arrow_vector_lookup_cache), 1)


class TestStructurePlotWidgetInteraction(unittest.TestCase):
    class _Projection:
        def __init__(self, screen_positions):
            self.screen_positions = np.asarray(screen_positions, dtype=np.float64)

        def map(self, positions):
            positions = np.asarray(positions)
            return np.column_stack(
                [
                    self.screen_positions[: positions.shape[0]],
                    np.zeros(positions.shape[0], dtype=np.float64),
                    np.ones(positions.shape[0], dtype=np.float64),
                ]
            )

    def test_structure_canvas_uses_custom_turntable_camera(self):
        app = QApplication.instance() or QApplication([])
        canvas = StructurePlotWidget(show=False, size=(200, 150))
        try:
            self.assertIsInstance(canvas.view.camera, StructureTurntableCamera)
            self.assertEqual(canvas.view.camera.translate_speed, 1.3)
            canvas.set_projection(True)
            self.assertIsInstance(canvas.view.camera, StructureTurntableCamera)
            self.assertEqual(canvas.view.camera.translate_speed, 1.3)
            canvas.set_projection(False)
            self.assertIsInstance(canvas.view.camera, StructureTurntableCamera)
            self.assertEqual(canvas.view.camera.translate_speed, 1.3)
        finally:
            canvas.close()
            app.processEvents()

    def test_initial_structure_view_includes_cell_and_avoids_origin_bias(self):
        props = [
            {"name": "species", "type": "S", "cols": 1},
            {"name": "pos", "type": "R", "cols": 3},
        ]
        structure = Structure(
            np.eye(3) * 4.0,
            {
                "pos": np.array([[10.0, 10.0, 10.0], [11.0, 10.0, 10.0]], dtype=np.float32),
                "species": np.array(["H", "H"]),
            },
            props,
            {},
        )

        center, distance, _elevation, _azimuth = structure_view_state(structure)

        np.testing.assert_allclose(center, np.array([5.5, 5.0, 5.0]))
        self.assertGreater(distance, 0.0)

    def test_first_structure_is_fitted_without_enabling_continuous_auto_view(self):
        app = QApplication.instance() or QApplication([])
        canvas = StructurePlotWidget(show=False, size=(200, 150))
        props = [
            {"name": "species", "type": "S", "cols": 1},
            {"name": "pos", "type": "R", "cols": 3},
        ]
        structure = Structure(
            np.eye(3) * 4.0,
            {
                "pos": np.array([[10.0, 10.0, 10.0], [11.0, 10.0, 10.0]], dtype=np.float32),
                "species": np.array(["H", "H"]),
            },
            props,
            {},
        )
        try:
            canvas.show_structure(structure)

            self.assertFalse(canvas.auto_view)
            np.testing.assert_allclose(canvas.view.camera.center, np.array([5.5, 5.0, 5.0]))
            self.assertGreater(float(canvas.view.camera.distance), 0.0)
        finally:
            canvas.close()
            app.processEvents()

    def test_manual_camera_center_is_preserved_until_next_dataset_fit(self):
        app = QApplication.instance() or QApplication([])
        canvas = StructurePlotWidget(show=False, size=(200, 150))
        props = [
            {"name": "species", "type": "S", "cols": 1},
            {"name": "pos", "type": "R", "cols": 3},
        ]
        first = Structure(
            np.eye(3) * 4.0,
            {"pos": np.array([[1.0, 1.0, 1.0]], dtype=np.float32), "species": np.array(["H"])},
            props,
            {},
        )
        second = Structure(
            np.eye(3) * 8.0,
            {"pos": np.array([[7.0, 7.0, 7.0]], dtype=np.float32), "species": np.array(["H"])},
            props,
            {},
        )
        try:
            canvas.show_structure(first)
            canvas.view.camera.center = (20.0, 21.0, 22.0)
            canvas.show_structure(second)
            np.testing.assert_allclose(canvas.view.camera.center, np.array([20.0, 21.0, 22.0]))

            canvas.reset_camera_fit()
            canvas.show_structure(second)
            np.testing.assert_allclose(canvas.view.camera.center, np.array([4.0, 4.0, 4.0]))
        finally:
            canvas.close()
            app.processEvents()

    def test_nearest_atom_for_double_click_uses_screen_distance(self):
        app = QApplication.instance() or QApplication([])
        canvas = StructurePlotWidget(show=False, size=(200, 150))
        canvas.structure = SimpleNamespace(positions=np.zeros((3, 3), dtype=np.float32))
        projection = self._Projection(
            [
                [10.0, 10.0],
                [40.0, 30.0],
                [100.0, 100.0],
            ]
        )
        try:
            with patch.object(canvas.view.scene, "node_transform", return_value=projection):
                atom_index = canvas._nearest_atom_index_at_canvas_pos(np.array([42.0, 31.0]))
                blank_index = canvas._nearest_atom_index_at_canvas_pos(np.array([70.0, 70.0]), max_distance=5.0)

            self.assertEqual(atom_index, 1)
            self.assertIsNone(blank_index)
        finally:
            canvas.close()
            app.processEvents()

    def test_left_double_click_sets_rotation_center_without_moving_view(self):
        app = QApplication.instance() or QApplication([])
        canvas = StructurePlotWidget(show=False, size=(200, 150))
        props = [
            {"name": "species", "type": "S", "cols": 1},
            {"name": "pos", "type": "R", "cols": 3},
        ]
        structure = Structure(
            np.eye(3),
            {
                "pos": np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]], dtype=np.float32),
                "species": np.array(["H", "H"]),
            },
            props,
            {},
        )
        projection = self._Projection(
            [
                [10.0, 10.0],
                [30.0, 30.0],
            ]
        )
        event = SimpleNamespace(button=1, pos=np.array([31.0, 29.0]), handled=False)
        try:
            canvas.show_structure(structure)
            original_center = tuple(canvas.view.camera.center)
            with patch.object(canvas.view.scene, "node_transform", return_value=projection), patch.object(
                canvas, "update"
            ) as update_mock:
                canvas._on_mouse_double_click(event)

            self.assertEqual(tuple(canvas.view.camera.center), original_center)
            self.assertEqual(canvas.view.camera._rotation_center, (1.0, 2.0, 3.0))
            self.assertIsNotNone(canvas._rotation_center_marker)
            self.assertTrue(event.handled)
            self.assertGreaterEqual(update_mock.call_count, 1)
        finally:
            canvas.close()
            app.processEvents()

    def test_show_structure_resets_to_default_rotation_center_marker(self):
        app = QApplication.instance() or QApplication([])
        canvas = StructurePlotWidget(show=False, size=(200, 150))
        props = [
            {"name": "species", "type": "S", "cols": 1},
            {"name": "pos", "type": "R", "cols": 3},
        ]
        first = Structure(
            np.eye(3),
            {"pos": np.zeros((1, 3), dtype=np.float32), "species": np.array(["H"])},
            props,
            {},
        )
        second = Structure(
            np.eye(3),
            {"pos": np.ones((1, 3), dtype=np.float32), "species": np.array(["H"])},
            props,
            {},
        )
        try:
            canvas.show_structure(first)
            canvas.view.camera.set_rotation_center((1.0, 2.0, 3.0))
            canvas._set_rotation_center_marker((1.0, 2.0, 3.0))
            canvas.show_structure(second)

            self.assertIsNone(canvas.view.camera._rotation_center)
            self.assertIsNotNone(canvas._rotation_center_marker)
        finally:
            canvas.close()
            app.processEvents()

    def test_show_structure_displays_default_rotation_center_marker(self):
        app = QApplication.instance() or QApplication([])
        canvas = StructurePlotWidget(show=False, size=(200, 150))
        props = [
            {"name": "species", "type": "S", "cols": 1},
            {"name": "pos", "type": "R", "cols": 3},
        ]
        structure = Structure(
            np.eye(3),
            {"pos": np.zeros((1, 3), dtype=np.float32), "species": np.array(["H"])},
            props,
            {},
        )
        try:
            canvas.show_structure(structure)

            self.assertIsNone(canvas.view.camera._rotation_center)
            self.assertIsNotNone(canvas._rotation_center_marker)
        finally:
            canvas.close()
            app.processEvents()

    def test_rotation_center_keeps_pivot_screen_position_stable(self):
        app = QApplication.instance() or QApplication([])
        canvas = StructurePlotWidget(show=True, size=(500, 400))
        props = [
            {"name": "species", "type": "S", "cols": 1},
            {"name": "pos", "type": "R", "cols": 3},
        ]
        structure = Structure(
            np.eye(3) * 10,
            {"pos": np.array([[0, 0, 0], [2, 0, 0]], dtype=np.float32), "species": np.array(["H", "H"])},
            props,
            {},
        )
        try:
            canvas.show_structure(structure)
            canvas.show()
            app.processEvents()
            camera = canvas.view.camera
            camera.center = (0, 0, 0)
            camera.distance = 50
            camera.scale_factor = 10
            camera.azimuth = 30
            camera.elevation = 30
            app.processEvents()

            pivot = np.array([2.0, 0.0, 0.0])
            before = camera._project_scene_point(pivot)
            camera.set_rotation_center(pivot)
            press = SimpleNamespace(pos=np.array([100.0, 100.0]))
            mouse = SimpleNamespace(press_event=press, pos=np.array([120.0, 100.0]), modifiers=[])
            camera._event_value = None
            camera._update_rotation(SimpleNamespace(mouse_event=mouse))
            app.processEvents()
            after = camera._project_scene_point(pivot)

            self.assertLess(float(np.linalg.norm(after - before)), 0.5)
        finally:
            canvas.close()
            app.processEvents()

    def test_right_drag_pan_tracks_screen_delta_after_zoom(self):
        app = QApplication.instance() or QApplication([])
        canvas = StructurePlotWidget(show=True, size=(500, 400))
        try:
            canvas.show()
            app.processEvents()
            camera = canvas.view.camera
            camera.center = (0, 0, 0)
            camera.distance = 5
            camera.scale_factor = 1
            camera.azimuth = 20
            camera.elevation = 30
            app.processEvents()
            point = np.array([0.0, 0.0, 0.0])
            before = camera._project_scene_point(point)

            camera._event_value = None
            camera._translate_from_mouse_delta(np.array([100.0, 100.0]), np.array([120.0, 100.0]))
            app.processEvents()
            after = camera._project_scene_point(point)

            delta = after - before
            self.assertGreater(float(delta[0]), 15.0)
            self.assertLess(float(delta[0]), 30.0)
            self.assertAlmostEqual(float(delta[1]), 0.0, delta=1.0)
        finally:
            canvas.close()
            app.processEvents()


# Polarizability and dipole share the whole select/export flow; only the
# dataset attribute and the fixture directory differ. One parametrized test
# covers both instead of a copy per class.
PARALLEL_RESULT_CASES = [
    pytest.param(
        NepPolarizabilityResultData,
        "polarizability",
        ("polarizability_diagonal", "polarizability_no_diagonal"),
        5768,
        id="polarizability",
    ),
    pytest.param(NepDipoleResultData, "dipole", ("dipole",), 5768, id="dipole"),
]


@pytest.mark.parametrize("result_cls, fixture, datasets, total", PARALLEL_RESULT_CASES)
def test_parallel_dataset_result_loads_selects_deletes_and_exports(
    tmp_path, result_cls, fixture, datasets, total
):
    """Structure loading, selection bookkeeping, delete and xyz export."""
    data_dir = tmp_path / fixture
    shutil.copytree(Path(__file__).parent / "data" / fixture, data_dir)
    result = result_cls.from_path(str(data_dir / "train.xyz"))
    result.load()

    for name in datasets:
        assert getattr(result, name).num == total

    result.select([0, 1, 3])
    assert result.select_index == {0, 1, 3}
    result.uncheck(0)
    assert result.select_index == {1, 3}

    result.delete_selected()
    assert result.select_index == set()
    for name in datasets:
        assert getattr(result, name).num == total - 2

    result.export_model_xyz(str(data_dir))
    good = Structure.read_multiple(str(data_dir / "export_good_model.xyz"))
    removed = Structure.read_multiple(str(data_dir / "export_remove_model.xyz"))
    assert len(good) == total - 2
    assert len(removed) == 2


@pytest.mark.parametrize("result_cls, fixture, datasets, total", PARALLEL_RESULT_CASES)
def test_parallel_dataset_result_inverse_select(tmp_path, result_cls, fixture, datasets, total):
    """Inverse select keeps everything except the two unchecked indices."""
    data_dir = tmp_path / fixture
    shutil.copytree(Path(__file__).parent / "data" / fixture, data_dir)
    result = result_cls.from_path(str(data_dir / "train.xyz"))
    result.load()

    result.select([0, 1, 3])
    result.uncheck(0)
    result.inverse_select()

    assert len(result.select_index) == result.num - 2
    assert 1 not in result.select_index
    assert 3 not in result.select_index


def test_nep_raw_shares_force_dataset_and_norm_syncs_aux_and_hidden_stress(tmp_path):
    data_dir = tmp_path / "nep"
    shutil.copytree(Path(__file__).parent / "data/nep", data_dir)
    prev_mode = Config.get("widget", "forces_data", ForcesMode.Raw)
    try:
        Config.set("widget", "forces_data", ForcesMode.Raw)
        raw_res = NepTrainResultData.from_path(data_dir / "train.xyz")
        raw_res.load()
        assert raw_res.force is raw_res._force_vector_dataset
        raw_res.remove(0)
        raw_res.remove(1)
        raw_res.revoke()
        assert raw_res.structure.now_indices.tolist()[0] == 1
        assert raw_res.energy.num == 24
        assert raw_res.force.num == int(np.sum(raw_res.atoms_num_list[1:]))

        Config.set("widget", "forces_data", ForcesMode.Norm)
        norm_res = NepTrainResultData.from_path(data_dir / "train.xyz")
        norm_res.load()
        assert norm_res.force is not norm_res._force_vector_dataset
        # Simulate spin model hiding _stress_dataset from datasets property
        norm_res.is_spin_model = True
        assert norm_res.stress not in norm_res.datasets

        orig_atoms = norm_res._force_vector_dataset.num
        atoms0 = int(norm_res.atoms_num_list[0])
        norm_res.remove(0)
        assert norm_res.force.num == 24
        assert norm_res._force_vector_dataset.num == orig_atoms - atoms0
        assert norm_res.stress.num == 24

        norm_res.revoke()
        assert norm_res.force.num == 25
        assert norm_res._force_vector_dataset.num == orig_atoms
        assert norm_res.stress.num == 25
    finally:
        Config.set("widget", "forces_data", prev_mode if prev_mode is not None else ForcesMode.Raw)


def test_remove_discards_stale_select_index_and_keeps_repr_and_export_consistent(tmp_path):
    data_dir = tmp_path / "nep"
    shutil.copytree(Path(__file__).parent / "data/nep", data_dir)
    result = NepTrainResultData.from_path(data_dir / "train.xyz")
    result.load()

    result.select([0, 1, 2])
    result.remove(1)
    assert result.select_index == {0, 2}
    assert len(result.get_selected_structures()) == 2
    assert "Sel: 2 Unsel: 22" in repr(result)

    out_xyz = tmp_path / "selected_after_remove.xyz"
    result.export_selected_xyz(out_xyz)
    assert len(Structure.read_multiple(str(out_xyz))) == 2

    # Set input works cleanly too
    result.remove({0, 2})
    assert result.select_index == set()
    assert "Sel: 0 Unsel: 22" in repr(result)


def test_save_helpers_and_response_use_active_atoms_num_after_deletion(tmp_path):
    data_dir = tmp_path / "nep"
    shutil.copytree(Path(__file__).parent / "data/nep", data_dir)
    result = NepTrainResultData.from_path(data_dir / "train.xyz")
    result.load()
    result.set_cache_outputs_override(False)
    # Give distinct atom counts so slicing bugs show up numerically as well as by shape
    result.atoms_num_list = np.arange(1, len(result.atoms_num_list) + 1, dtype=np.int64)
    result.remove([0, 2])

    active_count = len(result.structure.now_indices)
    potentials = np.arange(active_count, dtype=np.float64) * 10.0
    saved_e = result._save_energy_data(potentials)
    assert saved_e.shape == (active_count, 2)
    expected_atoms = result.atoms_num_list[result.structure.now_indices]
    assert_allclose(saved_e[:, 0], potentials / expected_atoms, rtol=1e-5)

    virials = np.ones((active_count, 6), dtype=np.float64)
    saved_v, saved_s = result._save_virial_and_stress_data(virials)
    assert saved_v.shape == (active_count, 12)
    assert saved_s.shape == (active_count, 12)

    # _NepResponseResultData._load_response after deletion
    dipole_dir = tmp_path / "dipole"
    shutil.copytree(Path(__file__).parent / "data/dipole", dipole_dir)
    dipole = NepDipoleResultData.from_path(dipole_dir / "train.xyz")
    dipole.set_cache_outputs_override(False)
    dipole.load_structures()
    dipole._dipole_dataset = NepPlotData(np.zeros((dipole.structure.num, 6)), title="dipole")
    dipole._descriptor_dataset = NepPlotData(np.zeros((dipole.structure.num, 2)), title="descriptor")
    dipole.remove([0, 1])
    dipole._force_recalculate_outputs = True
    n_active = len(dipole.structure.now_indices)
    dipole.nep_calc = SimpleNamespace(
        dipoles=lambda frames: np.ones((len(frames), 3), dtype=np.float64) * 6.0
    )
    response = dipole._load_response()
    assert response.shape == (n_active, 6)
    assert_allclose(
        response[:, :3],
        (np.ones((n_active, 3)) * 6.0) / dipole.atoms_num_list[dipole.structure.now_indices, None],
        rtol=1e-5,
    )


def test_dft_d3_live_race_applies_to_captured_indices_and_guards_replacement(tmp_path):
    data_dir = tmp_path / "nep"
    shutil.copytree(Path(__file__).parent / "data/nep", data_dir)
    result = NepTrainResultData.from_path(data_dir / "train.xyz")
    result.load()
    result.remove(list(range(3, result.structure.num)))  # Keep structures [0, 1, 2]

    orig_energies = [float(result.structure.all_data[i].energy) for i in (0, 1, 2)]
    orig_energy_ver = result.energy.data.version

    captured_indices, captured_structures = result.snapshot_dft_d3_targets()
    assert captured_indices.tolist() == [0, 1, 2]

    fake_pred = SimpleNamespace(
        energy=np.array([10.0, 20.0, 30.0], dtype=np.float64),
        force_blocks=lambda: [np.zeros_like(s.forces, dtype=np.float64) for s in captured_structures],
        structure_virials=np.zeros((3, 9), dtype=np.float64),
    )
    with patch("NepTrainKit.core.io.base.NepCalculator") as calc_cls:
        calc_cls.return_value.predict_dftd3.return_value = fake_pred
        computed = result.compute_dft_d3_correction(
            functional="pbe",
            cutoff=12.0,
            cutoff_cn=6.0,
            source_indices=captured_indices,
            structures=captured_structures,
        )

    # Worker compute must not mutate ResultData before GUI completion
    assert [float(result.structure.all_data[i].energy) for i in (0, 1, 2)] == orig_energies
    assert result.energy.data.version == orig_energy_ver

    # Simulate user deleting structure 0 while worker was running!
    result.remove(0)

    # Now apply computed results on GUI thread
    applied = result.apply_dft_d3_results(0, *computed)
    assert applied.tolist() == [1, 2]
    # Structure 0 was deleted: untouched; 1 gets +20 (NOT +10!), 2 gets +30 (NOT +20!)
    assert result.structure.all_data[0].energy == pytest.approx(orig_energies[0])
    assert result.structure.all_data[1].energy == pytest.approx(orig_energies[1] + 20.0)
    assert result.structure.all_data[2].energy == pytest.approx(orig_energies[2] + 30.0)
    assert result.energy.data.version > orig_energy_ver
    assert result.is_dirty is True


def test_calc_dft_d3_connects_before_start_blocks_reentry_and_discards_replaced_dataset(tmp_path):
    data_dir = tmp_path / "nep"
    shutil.copytree(Path(__file__).parent / "data/nep", data_dir)
    data_a = NepTrainResultData.from_path(data_dir / "train.xyz")
    data_a.load()
    data_b = NepTrainResultData.from_path(data_dir / "train.xyz")
    data_b.load()

    widget = nep_view_module.NepResultPlotWidget.__new__(nep_view_module.NepResultPlotWidget)
    widget._parent = None
    widget._dft_d3_task = None
    widget._dft_d3_job = None
    widget._dft_d3_token = 0
    widget.canvas = SimpleNamespace(nep_result_data=data_a, plot_nep_result=MagicMock())

    events: list[str] = []

    class FakeSignal:
        def __init__(self, name):
            self.name = name
            self.slots = []

        def connect(self, slot):
            events.append(f"connect:{self.name}")
            self.slots.append(slot)

        def emit(self, *args):
            for slot in list(self.slots):
                slot(*args)

    class FakeTask:
        def __init__(self, *_a, **_kw):
            self.succeeded = FakeSignal("succeeded")
            self.failed = FakeSignal("failed")
            self.finished = FakeSignal("finished")
            self.running = False
            self.outcome = "idle"
            self.start_args = None

        def isRunning(self):
            return self.running

        def start_work(self, func, *args, **kwargs):
            events.append("start_work")
            self.running = True
            self.start_args = (func, args, kwargs)

    fake_box = SimpleNamespace(
        functionEdit=SimpleNamespace(setText=lambda _v: None, text=lambda: "pbe"),
        d1SpinBox=SimpleNamespace(setValue=lambda _v: None, value=lambda: 12.0),
        d1cnSpinBox=SimpleNamespace(setValue=lambda _v: None, value=lambda: 6.0),
        modeCombo=SimpleNamespace(setCurrentIndex=lambda _v: None, currentIndex=lambda: 0),
        exec=lambda: True,
    )
    created_tasks: list[FakeTask] = []

    def make_task(*args, **kwargs):
        task = FakeTask(*args, **kwargs)
        created_tasks.append(task)
        return task

    with (
        patch.object(nep_view_module, "DFTD3MessageBox", return_value=fake_box),
        patch.object(nep_view_module, "BackgroundTask", side_effect=make_task),
        patch.object(nep_view_module.MessageManager, "send_info_message") as info_mock,
    ):
        widget.calc_dft_d3()
        # Signals must be connected strictly before start_work
        assert events.index("connect:succeeded") < events.index("start_work")
        assert events.index("connect:failed") < events.index("start_work")
        assert events.index("connect:finished") < events.index("start_work")
        assert len(created_tasks) == 1
        assert created_tasks[0].start_args[0] == data_a.compute_dft_d3_correction

        # Second concurrent invocation while running must be ignored
        widget.calc_dft_d3()
        assert len(created_tasks) == 1
        assert any("already running" in call.args[0] for call in info_mock.call_args_list)

    # Replace active dataset before D3 completes -> stale result must be discarded!
    widget.canvas.nep_result_data = data_b
    orig_a0 = float(data_a.structure.all_data[0].energy)
    orig_b0 = float(data_b.structure.all_data[0].energy)
    created_tasks[0].outcome = "succeeded"
    created_tasks[0].running = False
    created_tasks[0].succeeded.emit(
        (
            np.array([0], dtype=np.int64),
            np.array([999.0], dtype=np.float64),
            [np.zeros_like(data_a.structure.all_data[0].forces)],
            np.zeros((1, 9), dtype=np.float64),
        )
    )
    created_tasks[0].finished.emit()
    assert float(data_a.structure.all_data[0].energy) == pytest.approx(orig_a0)
    assert float(data_b.structure.all_data[0].energy) == pytest.approx(orig_b0)
    widget.canvas.plot_nep_result.assert_not_called()
    assert widget._dft_d3_task is None


def test_nep_data_convert_index_identity_csr_fast_paths_and_fallback(monkeypatch):
    import NepTrainKit.core.io.selection as selection_module
    from NepTrainKit.core.io.selection import DataBase, NepData

    def forbid_isin(*_args, **_kwargs):
        raise AssertionError("np.isin must not run on identity/CSR fast paths")

    # 1. Identity 1-to-1 group_list=1
    identity = NepData(np.arange(10, dtype=np.float32).reshape(5, 2), group_list=1)
    with monkeypatch.context() as mp:
        mp.setattr(selection_module.np, "isin", forbid_isin)
        np.testing.assert_array_equal(identity.convert_index(2), np.array([2], dtype=np.int32))
        np.testing.assert_array_equal(identity.convert_index(99), np.array([], dtype=np.int32))
        np.testing.assert_array_equal(
            identity.convert_index([4, 1, 4, -2, 8]),
            np.array([1, 4], dtype=np.int32),
        )
        np.testing.assert_array_equal(identity.convert_index([]), np.array([], dtype=np.int32))
        identity.remove([1, 3])
        np.testing.assert_array_equal(identity.convert_index([3, 1]), np.array([1, 3], dtype=np.int32))
        identity.revoke()
        assert identity.convert_index(0).dtype == np.int32

    # 2. Contiguous per-structure CSR counts including a zero-atom entry
    counts = [3, 0, 5, 2]
    grouped = NepData(np.zeros((sum(counts), 2), dtype=np.float32), group_list=counts)
    with monkeypatch.context() as mp:
        mp.setattr(selection_module.np, "isin", forbid_isin)
        np.testing.assert_array_equal(grouped.convert_index(0), np.array([0, 1, 2], dtype=np.int32))
        np.testing.assert_array_equal(grouped.convert_index(1), np.array([], dtype=np.int32))
        np.testing.assert_array_equal(grouped.convert_index(2), np.array([3, 4, 5, 6, 7], dtype=np.int32))
        np.testing.assert_array_equal(
            grouped.convert_index([3, 1, 0, 3, -1, 10]),
            np.array([0, 1, 2, 8, 9], dtype=np.int32),
        )
        np.testing.assert_array_equal(grouped.convert_index([1]), np.array([], dtype=np.int32))
        grouped.remove([2])
        np.testing.assert_array_equal(grouped.convert_index(2), np.array([3, 4, 5, 6, 7], dtype=np.int32))

    # 3. Fallback when custom non-monotonic index_list is provided
    custom = NepData(np.zeros((4, 2), dtype=np.float32), index_list=[2, 0, 2, 1])
    np.testing.assert_array_equal(custom.convert_index(2), np.array([0, 2], dtype=np.int32))

    # 4. Fallback when group_array is mutated (with touch or direct in-place edit) or replaced
    grouped.group_array.all_data[0] = 3
    grouped.group_array.touch()
    np.testing.assert_array_equal(grouped.convert_index(3), np.array([0, 8, 9], dtype=np.int32))

    identity2 = NepData(np.zeros((4, 2), dtype=np.float32), group_list=1)
    identity2.group_array.all_data[2] = 0
    np.testing.assert_array_equal(identity2.convert_index(2), np.array([], dtype=np.int32))
    np.testing.assert_array_equal(identity2.convert_index(0), np.array([0, 2], dtype=np.int32))

    identity3 = NepData(np.zeros((3, 2), dtype=np.float32), group_list=1)
    identity3.group_array = DataBase(np.array([5, 5, 1], dtype=np.uint32))
    np.testing.assert_array_equal(identity3.convert_index(5), np.array([0, 1], dtype=np.int32))


def test_snapshot_card_dataset_single_pass_clones_arrays_and_nested_info():
    from ase.build import bulk
    from ase.calculators.singlepoint import SinglePointCalculator
    from NepTrainKit.ui.widgets.card_widget import snapshot_card_dataset

    atoms = bulk("Fe", "bcc", a=2.86).repeat((2, 1, 1))
    atoms.info["nested"] = {"tags": ["a", "b"], "meta": {"step": 1}}
    atoms.calc = SinglePointCalculator(atoms, energy=-10.0)

    copy_calls = 0
    real_copy = atoms.copy

    def tracked_copy():
        nonlocal copy_calls
        copy_calls += 1
        return real_copy()

    atoms.copy = tracked_copy
    with patch("NepTrainKit.ui.widgets.card_widget.deepcopy", wraps=__import__("copy").deepcopy) as dc_mock:
        cloned = snapshot_card_dataset([atoms])

    assert copy_calls == 1
    assert dc_mock.call_count == 1
    assert dc_mock.call_args.args[0] is atoms.info
    assert len(cloned) == 1
    assert cloned[0].calc is None
    assert not np.shares_memory(cloned[0].positions, atoms.positions)
    cloned[0].positions[0, 0] += 10.0
    cloned[0].info["nested"]["tags"].append("c")
    assert atoms.info["nested"]["tags"] == ["a", "b"]


if __name__ == "__main__":
    unittest.main()
