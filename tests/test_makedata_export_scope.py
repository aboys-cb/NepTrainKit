#!/usr/bin/env python
# -*- coding: utf-8 -*-
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from ase import Atoms
from ase.io import read

from PySide6.QtCore import QTranslator
from PySide6.QtWidgets import QApplication

from NepTrainKit.ui.pages.makedata import MakeDataWidget
from NepTrainKit.ui.widgets.card_widget import MakeDataCard


def _card(name, *, enabled=True, output_count=1):
    card = SimpleNamespace(
        name=name,
        check_state=enabled,
        result_dataset=[object()] * output_count,
    )

    def write_result_dataset(file, *, append):
        file.write(f"{name}:{append}\n")

    card.write_result_dataset = MagicMock(side_effect=write_result_dataset)
    return card


def _page(*cards, sampling_attached=False, revision=0, run_revision=0):
    """A stand-in for MakeDataWidget with the state export reads.

    ``_sampling_attached`` and the revision pair are set in ``__init__``, so a
    double that omits them is not a valid stand-in.
    """
    return SimpleNamespace(
        workspace_card_widget=SimpleNamespace(cards=list(cards)),
        _sampling_attached=sampling_attached,
        _sampling_revision=revision,
        _sampling_run_revision=run_revision,
    )


class TestMakeDataExportScope(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._app = QApplication.instance() or QApplication([])

    def test_default_export_selects_only_final_enabled_output(self):
        first = _card("first")
        disabled = _card("disabled", enabled=False)
        final = _card("final")
        page = _page(first, disabled, final)

        cards = MakeDataWidget._cards_for_export(page, include_all=False)

        self.assertEqual(cards, [final])

    def test_all_outputs_scope_skips_disabled_and_unavailable_cards(self):
        first = _card("first")
        unavailable = _card("unavailable", output_count=0)
        disabled = _card("disabled", enabled=False)
        final = _card("final")
        page = _page(first, unavailable, disabled, final)

        cards = MakeDataWidget._cards_for_export(page, include_all=True)

        self.assertEqual(cards, [first, final])

    def test_final_scope_uses_last_output_completed_in_current_run(self):
        completed = _card("completed")
        stale = _card("stale")
        page = _page(completed, stale)
        page._last_completed_card_index = 0

        cards = MakeDataWidget._cards_for_export(page, include_all=False)

        self.assertEqual(cards, [completed])

    def test_writer_preserves_explicit_card_order_and_append_mode(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "dataset.xyz"
            MakeDataWidget._export_file(None, str(path), [[Atoms("H")], [Atoms("He")]])
            self.assertEqual([a.get_chemical_formula() for a in read(path, index=":")], ["H", "He"])

    def test_writer_replaces_existing_file_only_after_success(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "dataset.xyz"
            path.write_text("old dataset\n", encoding="utf-8")

            MakeDataWidget._export_file(None, str(path), [[Atoms("H")]])

            self.assertEqual(read(path).get_chemical_formula(), "H")
            self.assertEqual(list(path.parent.glob(f".{path.name}.*.tmp")), [])

    def test_writer_preserves_existing_file_when_card_export_fails(self):
        def fail_after_partial_write(file, dataset, *, append):
            file.write("partial dataset\n")
            raise RuntimeError("synthetic export failure")

        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "dataset.xyz"
            path.write_text("old dataset\n", encoding="utf-8")

            with patch("NepTrainKit.ui.pages.makedata.write_card_dataset", side_effect=fail_after_partial_write):
                with self.assertRaisesRegex(RuntimeError, "synthetic export failure"):
                    MakeDataWidget._export_file(None, str(path), [[Atoms("H")]])

            self.assertEqual(path.read_text(encoding="utf-8"), "old dataset\n")
            self.assertEqual(list(path.parent.glob(f".{path.name}.*.tmp")), [])

    def test_chinese_catalog_names_both_export_scopes(self):
        catalog = (
            Path(__file__).resolve().parents[1]
            / "src"
            / "NepTrainKit"
            / "translations"
            / "neptrainkit_zh_CN.qm"
        )
        translator = QTranslator(self._app)
        self.assertTrue(translator.load(str(catalog)))
        self._app.installTranslator(translator)
        try:
            widget = MakeDataWidget()
            self.assertEqual(
                widget.export_final_output_action.text(), "导出工作流最终输出"
            )
            self.assertEqual(
                widget.export_all_outputs_action.text(), "导出全部可用卡片输出"
            )
            self.assertEqual(
                widget.setting_group.view_output_button.text(), "查看最终输出"
            )
            self.assertEqual(
                widget.setting_group.view_output_action.text(), "查看最终输出"
            )
            self.assertEqual(
                widget.setting_group.view_all_outputs_action.text(), "查看全部阶段输出"
            )
        finally:
            self._app.removeTranslator(translator)

    def test_primary_view_output_emits_only_final_workflow_output(self):
        widget = MakeDataWidget()
        first_structures = [Atoms("H")]
        final_structures = [Atoms("He"), Atoms("Li")]
        first = SimpleNamespace(
            check_state=True,
            run_outcome="succeeded",
            result_dataset=first_structures,
        )
        final = SimpleNamespace(
            check_state=True,
            run_outcome="succeeded",
            result_dataset=final_structures,
        )
        widget.workspace_card_widget._cards = [first, final]
        widget._last_completed_card_index = 1
        requested = []
        widget.finalOutputRequestedSignal.connect(requested.append)

        widget.request_selected_outputs()

        self.assertEqual(requested, [final_structures])

    def test_secondary_view_all_stage_outputs_emits_all_checked_stages(self):
        widget = MakeDataWidget()
        first_structures = [Atoms("H")]
        final_structures = [Atoms("He"), Atoms("Li")]
        first = SimpleNamespace(
            check_state=True,
            run_outcome="succeeded",
            result_dataset=first_structures,
        )
        final = SimpleNamespace(
            check_state=True,
            run_outcome="succeeded",
            result_dataset=final_structures,
        )
        widget.workspace_card_widget._cards = [first, final]
        widget._last_completed_card_index = 1
        requested = []
        widget.finalOutputRequestedSignal.connect(requested.append)

        widget.request_all_outputs()

        self.assertEqual(requested, [first_structures + final_structures])

    def test_view_output_menu_keeps_all_stage_option_available_when_final_is_empty(self):
        widget = MakeDataWidget()
        first = SimpleNamespace(
            check_state=True,
            run_outcome="succeeded",
            result_dataset=[Atoms("H")],
        )
        final = SimpleNamespace(
            check_state=True,
            run_outcome="succeeded",
            result_dataset=[],
        )
        widget.workspace_card_widget._cards = [first, final]
        widget._last_completed_card_index = 1

        widget._refresh_selected_output_available()

        self.assertFalse(widget.setting_group.view_output_action.isEnabled())
        self.assertTrue(widget.setting_group.view_all_outputs_action.isEnabled())
        self.assertTrue(widget.setting_group.view_output_menu_button.isEnabled())

    def test_primary_view_output_on_unmerged_fork_tags_terminal_branches_only(self):
        widget = MakeDataWidget()
        fork = widget.add_card("WorkflowFork", at_workflow_root=True)
        branch_a, branch_b = fork.branches
        branch_a.spec.name = "Surface"
        branch_b.spec.name = "Bulk"
        intermediate_a = MakeDataCard(widget)
        intermediate_a.result_dataset = [Atoms("C")]
        intermediate_a.run_outcome = "succeeded"
        terminal_a = MakeDataCard(widget)
        terminal_a.result_dataset = [Atoms("Si")]
        terminal_a.run_outcome = "succeeded"
        terminal_b = MakeDataCard(widget)
        terminal_b.result_dataset = [Atoms("Ge")]
        terminal_b.run_outcome = "succeeded"
        fork.add_card(intermediate_a, branch_a)
        fork.add_card(terminal_a, branch_a)
        fork.add_card(terminal_b, branch_b)
        fork.run_outcome = "succeeded"
        fork._results_invalidated = False
        widget._last_completed_card_index = 0

        requested = []
        widget.finalOutputRequestedSignal.connect(requested.append)
        with patch("NepTrainKit.ui.pages.makedata.MessageManager.send_info_message") as info:
            widget.request_selected_outputs()

        self.assertEqual(len(requested), 1)
        emitted = requested[0]
        self.assertEqual([a.get_chemical_formula() for a in emitted], ["Si", "Ge"])
        self.assertIn("Branch(A:Surface)", emitted[0].info["Config_type"])
        self.assertEqual(emitted[0].info["workflow_branch"], "Surface")
        self.assertIn("Branch(B:Bulk)", emitted[1].info["Config_type"])
        self.assertEqual(emitted[1].info["workflow_branch"], "Bulk")
        # Original stored results must remain unmutated.
        self.assertNotIn("workflow_branch", terminal_a.result_dataset[0].info)
        info.assert_called_once()

    def test_global_final_export_on_unmerged_fork_delegates_to_folder_export(self):
        widget = MakeDataWidget()
        fork = widget.add_card("WorkflowFork", at_workflow_root=True)
        branch_a, branch_b = fork.branches
        branch_a.spec.name = "Surface"
        branch_b.spec.name = "Bulk"
        terminal_a = MakeDataCard(widget)
        terminal_a.result_dataset = [Atoms("Si")]
        terminal_a.run_outcome = "succeeded"
        terminal_b = MakeDataCard(widget)
        terminal_b.result_dataset = [Atoms("Ge")]
        terminal_b.run_outcome = "succeeded"
        fork.add_card(terminal_a, branch_a)
        fork.add_card(terminal_b, branch_b)
        fork.run_outcome = "succeeded"
        fork._results_invalidated = False
        widget._last_completed_card_index = 0

        with tempfile.TemporaryDirectory() as tmp_dir:
            worker = MagicMock()
            with (
                patch("NepTrainKit.ui.views._card.workflow_fork.BackgroundTask", return_value=worker),
                patch("NepTrainKit.ui.views._card.workflow_fork.call_path_dialog", return_value=tmp_dir),
            ):
                widget.export_file()
            fn, *args = worker.start_work.call_args.args
            fn(*args)
            out_dir = Path(tmp_dir)
            self.assertEqual(sorted(p.name for p in out_dir.iterdir()), ["Bulk.xyz", "Surface.xyz"])
            self.assertEqual(read(out_dir / "Surface.xyz").get_chemical_formula(), "Si")
            self.assertEqual(read(out_dir / "Bulk.xyz").get_chemical_formula(), "Ge")

    def test_card_output_action_emits_only_that_card_result(self):
        widget = MakeDataWidget()
        card = MakeDataCard(widget)
        structures = [object(), object()]
        card.result_dataset = structures
        card.run_outcome = "succeeded"
        card.set_output_available(True)
        widget._connect_card_output_actions(card)
        requested = []
        widget.finalOutputRequestedSignal.connect(requested.append)

        card.view_output_button.click()

        self.assertEqual(requested, [structures])

    @patch("NepTrainKit.ui.pages.makedata.call_path_dialog")
    @patch("NepTrainKit.ui.pages.makedata.MessageManager.send_info_message")
    def test_final_export_without_output_explains_next_step(
        self, info_message, path_dialog
    ):
        card = _card("final", output_count=0)
        page = _page(card)
        page.tr = lambda text: text
        page._cards_for_export = lambda include_all: MakeDataWidget._cards_for_export(
            page, include_all
        )

        MakeDataWidget._start_export(page, include_all=False)

        path_dialog.assert_not_called()
        info_message.assert_called_once_with(
            "The final enabled card has no output. Run the workflow first."
        )

    def test_dft_batch_export_module_has_no_qt_imports(self):
        import ast

        module_path = (
            Path(__file__).resolve().parents[1]
            / "src"
            / "NepTrainKit"
            / "core"
            / "io"
            / "dft_batch_export.py"
        )
        tree = ast.parse(module_path.read_text(encoding="utf-8"))
        forbidden = {"PySide6", "qfluentwidgets"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn(alias.name.split(".", 1)[0], forbidden)
            elif isinstance(node, ast.ImportFrom):
                self.assertNotIn((node.module or "").split(".", 1)[0], forbidden)

    def test_export_dft_poscar_batch_writes_poscars_magmom_and_manifest(self):
        import json
        import numpy as np

        from NepTrainKit.core.io.dft_batch_export import export_dft_poscar_batch
        from NepTrainKit.core.io.importers import ase_atoms_to_structure
        from NepTrainKit.core.magnetism import set_initial_magmoms_safe

        # 0: non-magnetic Si2 (passed as NepTrainKit Structure!)
        nonmag_atoms = Atoms(
            "Si2",
            positions=[[0.0, 0.0, 0.0], [1.35, 1.35, 1.35]],
            cell=[5.4, 5.4, 5.4],
            pbc=True,
        )
        nonmag_atoms.info["Config_type"] = "bulk_si"
        nonmag_struct = ase_atoms_to_structure(nonmag_atoms)

        # 1: interleaved FeCoFeCo with collinear moments (species must group & MAGMOM align!)
        collinear = Atoms(
            "FeCoFeCo",
            positions=[[0, 0, 0], [1.4, 0, 0], [2.8, 0, 0], [4.2, 0, 0]],
            cell=[6.0, 4.0, 4.0],
            pbc=True,
        )
        collinear.info["Config_type"] = "alloy_afm"
        collinear.set_initial_magnetic_moments([2.2, 0.5, -2.2, -0.5])

        # 2: noncollinear spin vectors
        noncollinear = Atoms(
            "Fe2",
            positions=[[0.0, 0.0, 0.0], [1.43, 1.43, 1.43]],
            cell=[2.86, 2.86, 2.86],
            pbc=True,
        )
        noncollinear.info["Config_type"] = "canted_spin"
        set_initial_magmoms_safe(
            noncollinear,
            np.array([[1.5, 0.0, 1.5], [0.0, -1.5, 1.5]]),
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir) / "dft_batch"
            summary = export_dft_poscar_batch(
                out_dir,
                [nonmag_struct, collinear, noncollinear],
                prefix="al_seed",
            )
            self.assertEqual(summary["count"], 3)
            self.assertTrue((out_dir / "0000" / "POSCAR").is_file())
            self.assertFalse((out_dir / "0000" / "MAGMOM.txt").exists())

            # Interleaved alloy species grouped in POSCAR and MAGMOM aligned!
            poscar_1 = read(out_dir / "0001" / "POSCAR", format="vasp")
            self.assertEqual(poscar_1.get_chemical_symbols(), ["Fe", "Fe", "Co", "Co"])
            magmom_1 = (out_dir / "0001" / "MAGMOM.txt").read_text(encoding="utf-8")
            self.assertIn("ISPIN = 2", magmom_1)
            self.assertIn("MAGMOM = 2.2 -2.2 0.5 -0.5", magmom_1)

            # Noncollinear 3*N MAGMOM values!
            magmom_2 = (out_dir / "0002" / "MAGMOM.txt").read_text(encoding="utf-8")
            self.assertIn("LNONCOLLINEAR = .TRUE.", magmom_2)
            self.assertIn("MAGMOM = 1.5 0 1.5 0 -1.5 1.5", magmom_2)

            # Atomic manifest.json contains required metadata fields
            manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["count"], 3)
            self.assertEqual(
                [entry["magnetic_state"] for entry in manifest["entries"]],
                ["none", "collinear", "noncollinear"],
            )
            self.assertEqual(
                [entry["natoms"] for entry in manifest["entries"]],
                [2, 4, 2],
            )
            self.assertEqual(
                [entry["Config_type"] for entry in manifest["entries"]],
                ["bulk_si", "alloy_afm", "canted_spin"],
            )
            self.assertEqual(list(out_dir.rglob("*.tmp")), [])

    def test_export_cif_and_vasp_multi_file_batches(self):
        import json

        from NepTrainKit.core.io.dft_batch_export import (
            export_cif_batch,
            export_vasp_batch,
        )

        frames = [
            Atoms("Cu", positions=[[0, 0, 0]], cell=[3.6, 3.6, 3.6], pbc=True),
            Atoms("Ni", positions=[[0, 0, 0]], cell=[3.5, 3.5, 3.5], pbc=True),
        ]
        with tempfile.TemporaryDirectory() as tmp_dir:
            cif_dir = Path(tmp_dir) / "cifs"
            export_cif_batch(cif_dir, frames, prefix="mol")
            self.assertEqual(
                sorted(p.name for p in cif_dir.iterdir()),
                ["manifest.json", "mol_0000.cif", "mol_0001.cif"],
            )
            self.assertEqual(read(cif_dir / "mol_0000.cif").get_chemical_formula(), "Cu")

            vasp_dir = Path(tmp_dir) / "vasps"
            export_vasp_batch(vasp_dir, frames, prefix="cell")
            self.assertEqual(
                sorted(p.name for p in vasp_dir.iterdir()),
                ["cell_0000.vasp", "cell_0001.vasp", "manifest.json"],
            )
            self.assertEqual(
                read(vasp_dir / "cell_0001.vasp", format="vasp").get_chemical_formula(),
                "Ni",
            )
            manifest = json.loads((vasp_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["format"], "vasp_batch")
            self.assertEqual(manifest["count"], 2)

    def test_makedata_exposes_and_executes_dft_poscar_batch_export_action(self):
        from PySide6.QtWidgets import QMenu, QWidget

        parent = QWidget()
        parent.load_menu = QMenu(parent)
        parent.save_menu = QMenu(parent)
        widget = MakeDataWidget(parent)
        parent.show()
        widget.show()
        self._app.processEvents()
        self.assertIn(widget.export_dft_poscar_batch_action, parent.save_menu.actions())
        self.assertEqual(
            widget.export_dft_poscar_batch_action.text(),
            "Export DFT POSCAR batch folder...",
        )

        card = MakeDataCard(widget)
        card.result_dataset = [
            Atoms("Fe", positions=[[0, 0, 0]], cell=[2.86, 2.86, 2.86], pbc=True)
        ]
        card.run_outcome = "succeeded"
        widget.workspace_card_widget._cards = [card]
        widget._last_completed_card_index = 0

        with tempfile.TemporaryDirectory() as tmp_dir:
            worker = MagicMock()
            with (
                patch("NepTrainKit.ui.pages.makedata.BackgroundTask", return_value=worker),
                patch("NepTrainKit.ui.pages.makedata.call_path_dialog", return_value=tmp_dir),
            ):
                widget.export_dft_poscar_batch_action.trigger()
            fn, *args = worker.start_work.call_args.args
            fn(*args)
            out_dir = Path(tmp_dir)
            self.assertTrue((out_dir / "0000" / "POSCAR").is_file())
            self.assertTrue((out_dir / "manifest.json").is_file())

        widget.hide()
        self.assertNotIn(widget.export_dft_poscar_batch_action, parent.save_menu.actions())
        widget.close()
        parent.close()


if __name__ == "__main__":
    unittest.main()
