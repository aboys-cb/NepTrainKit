"""Regression cases for the card-module audit: inputs, edits, exports and forks."""

import threading
from unittest.mock import Mock, patch

import numpy as np
import pytest
from ase import Atoms
from ase.io import read, write

from test_makedata_failure_semantics import _wait_until
from NepTrainKit.core.cards.lattice import SuperCellOperation, SuperCellParams
from NepTrainKit.core.workflow import WorkflowError, load_workflow
from NepTrainKit.ui.pages import makedata


@pytest.fixture
def page():
    viewer = makedata.MakeDataWidget()
    yield viewer
    viewer.stop_run_card()
    assert _wait_until(lambda: not viewer._has_running_card())
    viewer.close()


def add_scale(page, factor=2):
    card = page.add_card("SuperCellCard", at_workflow_root=True)
    card.set_params(SuperCellParams(super_scale=(factor, 1, 1)))
    return card


def run_page(page, last):
    page.run_card()
    assert _wait_until(lambda: last.run_outcome == "succeeded" and not page._has_running_card(), timeout_ms=30000)


def setup_container(page, name):
    root = page.add_card(name, at_workflow_root=True)
    child = add_scale(page)
    page.workspace_card_widget.remove_card(child, close=False)
    if name == "WorkflowFork":
        root.add_card(child, root.branches[0])
        root.branches[1].enabled_checkbox.setChecked(False)
    else:
        root.add_card(child)
    page.dataset = [Atoms("H", cell=[3, 3, 3], pbc=True)]
    return root, child


@pytest.mark.parametrize("container", ["CardGroup", "WorkflowFork"])
def test_completed_container_edit_clears_every_nested_output_and_can_rerun(page, container):
    root, child = setup_container(page, container)
    run_page(page, root)
    assert len(child.result_dataset[0]) == 2
    child.super_scale_condition_frame.set_input_value([3, 1, 1])
    assert root.result_dataset == child.result_dataset == []
    assert root.run_outcome == child.run_outcome == "idle"
    assert not page._cards_for_export(True)
    run_page(page, root)
    assert len(child.result_dataset[0]) == 3
    assert page._cards_for_export(True)


@pytest.mark.parametrize("tag", ["stress_sample", "bcc|stress", "stress sample"])
def test_new_input_invalidates_outputs_and_preserves_config_tokens(page, tmp_path, tag):
    card = add_scale(page)
    page.dataset = [Atoms("H", cell=[3, 3, 3], pbc=True)]
    run_page(page, card)
    replacement = Atoms("He", cell=[3, 3, 3], pbc=True)
    replacement.info["Config_type"] = tag
    path = tmp_path / "replacement.xyz"
    write(path, replacement)
    page.load_base_structure([str(path)])
    assert card.result_dataset == []
    assert not page._cards_for_export(False)
    assert page.dataset[0].info["Config_type"] == tag.replace(" ", "|")
    run_page(page, card)
    assert card.result_dataset[0].get_chemical_formula() == "He2"


def test_disabling_stage_invalidates_downstream_and_changes_next_run(page):
    first, last = add_scale(page, 2), add_scale(page, 3)
    page.dataset = [Atoms("H", cell=[3, 3, 3], pbc=True)]
    run_page(page, last)
    assert len(last.result_dataset[0]) == 6
    first.state_checkbox.setChecked(False)
    assert first.result_dataset == last.result_dataset == []
    assert not page._cards_for_export(False)
    run_page(page, last)
    assert len(last.result_dataset[0]) == 3


def test_reordering_while_running_cancels_old_schedule_before_callback(page, monkeypatch):
    first, last = add_scale(page, 2), add_scale(page, 3)
    started, release = threading.Event(), threading.Event()

    class GatedOperation(SuperCellOperation):
        def run_structure(self, atoms, params):
            started.set()
            assert release.wait(5)
            return super().run_structure(atoms, params)

    monkeypatch.setattr(first, "create_operation", lambda: GatedOperation())
    page.dataset = [Atoms("H", cell=[3, 3, 3], pbc=True)]
    page.run_card()
    try:
        assert started.wait(2)
        page.workspace_card_widget.move_card(first, 1)
        assert first.run_outcome == "canceling"
    finally:
        release.set()
    assert _wait_until(lambda: not hasattr(first, "worker_thread"))
    assert first.run_outcome == "canceled"
    assert last.run_outcome == "idle"
    assert not page._cards_for_export(True)
    assert page._last_completed_card_index is None
    monkeypatch.setattr(first, "create_operation", lambda: SuperCellOperation())
    run_page(page, first)
    assert len(first.result_dataset[0]) == 6


def test_new_dynamic_rule_marks_saved_workflow_dirty_and_invalidates_results(page):
    card = page.add_card("RandomDopingCard", at_workflow_root=True)
    card.rules_widget.from_rules([{"target": "Fe", "dopants": {"Co": 1.}, "use": "count", "count": [1, 1]}])
    card.max_atoms_condition_frame.set_input_value([1])
    page.dataset = [Atoms("Fe2", positions=[[0, 0, 0], [1, 1, 1]], cell=[4, 4, 4], pbc=True)]
    run_page(page, card)
    page._workflow_dirty = False
    row = card.rules_widget.add_rule()
    row.from_rule({"target": "Fe", "dopants": {"Ni": 1.}, "use": "count", "count": [1, 1]})
    assert page._workflow_dirty
    assert card.result_dataset == []
    assert not page._cards_for_export(True)


def test_new_element_row_controls_are_tracked_after_add_button(page):
    from NepTrainKit.core.cards.lattice import PerturbParams
    card = page.add_card("PerturbCard", at_workflow_root=True)
    card.set_params(PerturbParams(engine_type=1, max_num=1, use_element_scaling=True))
    page.dataset = [Atoms("H", cell=[3, 3, 3], pbc=True)]
    run_page(page, card)
    page._workflow_dirty = False
    card.add_element_button.click()
    card.element_rows[-1].element_input.setText("H")
    assert card.result_dataset == []
    assert page._workflow_dirty


def test_table_cell_edit_invalidates_results_and_marks_workflow_dirty(page):
    from NepTrainKit.core.cards.alloy import ConditionalReplaceParams
    card = page.add_card("ConditionalReplaceCard", at_workflow_root=True)
    card.set_params(ConditionalReplaceParams(target="Fe", replacements="Co:1"))
    page.dataset = [Atoms("Fe", cell=[3, 3, 3], pbc=True)]
    run_page(page, card)
    page._workflow_dirty = False
    card.replacements_edit.table.item(0, 1).setText("2")
    assert card.result_dataset == []
    assert page._workflow_dirty


@pytest.mark.parametrize("container", [None, "CardGroup", "WorkflowFork"])
def test_direct_export_uses_deep_snapshot_after_card_is_reset(page, tmp_path, container):
    if container:
        root, child = setup_container(page, container)
        if container == "WorkflowFork":
            root.merge_checkbox.setChecked(True)
    else:
        root = child = add_scale(page)
        page.dataset = [Atoms("H", cell=[3, 3, 3], pbc=True)]
    run_page(page, root)
    original = root.result_dataset[0]
    original.info["custom"] = np.array([3., 4.])
    path = tmp_path / "snapshot.xyz"
    worker = Mock()
    module = __import__(type(root).__module__, fromlist=["BackgroundTask"])
    if container is None:
        from NepTrainKit.ui.widgets import card_widget as module
    with patch.object(module, "BackgroundTask", return_value=worker), \
         patch.object(module, "call_path_dialog", return_value=str(path)):
        root.export_data()
    original.info["custom"][:] = 100.
    original.positions[:] = 2.
    root.set_dataset([])
    func, *args = worker.start_work.call_args.args
    func(*args)
    exported = read(path)
    assert exported.get_chemical_formula() == "H2"
    np.testing.assert_equal(exported.info["custom"], [3., 4.])
    assert not np.all(exported.positions == 2.)


@pytest.mark.parametrize("include_all", [False, True])
def test_workflow_export_snapshot_survives_input_replacement(page, tmp_path, include_all):
    card = add_scale(page)
    page.dataset = [Atoms("H", cell=[3, 3, 3], pbc=True)]
    run_page(page, card)
    path = tmp_path / "export.xyz"
    worker = Mock()
    with patch.object(makedata, "BackgroundTask", return_value=worker), \
         patch.object(makedata, "call_path_dialog", return_value=str(path)):
        page._start_export(include_all)
    page._invalidate_workflow_results()
    func, *args = worker.start_work.call_args.args
    func(*args)
    assert read(path).get_chemical_formula() == "H2"


def test_cancelled_partial_output_is_unavailable_through_every_entry(page, monkeypatch):
    card = add_scale(page)
    started, release = threading.Event(), threading.Event()

    class PartialOperation(SuperCellOperation):
        count = 0

        def run_structure(self, atoms, params):
            self.count += 1
            if self.count == 2:
                started.set()
                assert release.wait(5)
            return [atoms.copy()]

    monkeypatch.setattr(card, "create_operation", lambda: PartialOperation())
    card.set_dataset([Atoms("H"), Atoms("He")])
    card.run()
    try:
        assert started.wait(2)
        card.stop()
    finally:
        release.set()
    assert _wait_until(lambda: not hasattr(card, "worker_thread"))
    assert card.run_outcome == "canceled" and card.result_dataset
    assert not page._cards_for_export(True)
    handoff = Mock()
    page.finalOutputRequestedSignal.connect(handoff)
    with patch.object(makedata.MessageManager, "send_info_message"):
        page.request_card_output(card)
        page.request_selected_outputs()
    handoff.assert_not_called()
    with patch("NepTrainKit.ui.widgets.card_widget.call_path_dialog") as dialog:
        card.export_data()
    dialog.assert_not_called()


def test_generator_first_branch_runs_without_external_input(page):
    fork = page.add_card("WorkflowFork", at_workflow_root=True)
    generator = page.add_card("CrystalPrototypeBuilderCard", at_workflow_root=True)
    stage = add_scale(page)
    for card in (generator, stage):
        page.workspace_card_widget.remove_card(card, close=False)
        fork.add_card(card, fork.branches[0])
    fork.branches[1].enabled_checkbox.setChecked(False)
    assert not fork.requires_input_dataset
    run_page(page, fork)
    assert len(stage.result_dataset[0]) == len(generator.result_dataset[0]) * 2
    assert page._cards_for_export(True) == [stage]


def test_headless_fork_requires_explicit_merge_and_preserves_terminal_stages():
    def scale(n):
        return {"class": "SuperCellCard", "params": {"super_scale": [n, 1, 1]}}

    fork = {"class": "WorkflowFork", "merge": False, "branches": [
        {"cards": [scale(2), scale(3)]}, {"cards": [scale(4)]}]}
    with pytest.raises(WorkflowError, match="explicit Merge"):
        load_workflow({"cards": [fork, scale(5)]})
    seed = Atoms("H", cell=[3, 3, 3], pbc=True)
    result = load_workflow({"cards": [fork]}).run([seed])
    assert result.final() == []
    assert [len(output.structures[0]) for output in result.card_outputs[:-1]] == [2, 6, 4]
    fork["merge"] = True
    merged = load_workflow({"cards": [fork, scale(5)]}).run([seed])
    assert [len(atoms) for atoms in merged.final()] == [30, 20]
    generated = load_workflow({"cards": [{"class": "CrystalPrototypeBuilderCard", "params": {}}, scale(2)]})
    assert not generated.requires_input()
    assert generated.run().final()


def test_shared_card_deserialization_handles_empty_payloads_and_rejects_unknown_keys():
    from PySide6.QtCore import QCoreApplication, QEvent

    from NepTrainKit.core.cards.params import UnsupportedCardFormatError
    from NepTrainKit.ui.views._card import (
        BainPathCard,
        GeometryFilterCard,
        LayerCopyCard,
        PerturbCard,
        RandomSlabCard,
    )

    def _dispose(widget):
        widget.close()
        widget.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    geom = GeometryFilterCard()
    try:
        default_geom = geom.get_params()
        for payload in (
            {"check_state": True},
            {"check_state": True, "params": None},
            {"check_state": True, "params": {}},
        ):
            geom.from_dict(payload)
            assert geom.get_params() == default_geom
        with pytest.raises(UnsupportedCardFormatError):
            geom.from_dict({"check_state": True, "params": {"unknown_key": 1}})
        with pytest.raises(UnsupportedCardFormatError):
            geom.from_dict({"check_state": True, "params": "invalid"})
        with pytest.raises(UnsupportedCardFormatError):
            geom.from_dict({"check_state": True, "unknown_flat_key": 1})
    finally:
        _dispose(geom)

    bain = BainPathCard()
    try:
        bain.from_dict({"check_state": True, "params": {}})
        assert bain.get_params().coordinate_mode == "relative_ca"
        bain.from_dict({"check_state": True, "params": {"axis": "z"}})
        assert bain.get_params().coordinate_mode == "axis_scale"
    finally:
        _dispose(bain)

    perturb = PerturbCard()
    try:
        perturb.from_dict({"check_state": False, "scaling_condition": [0.15], "num_condition": [4]})
        assert not perturb.check_state
        assert perturb.get_params().max_distance == pytest.approx(0.15)
        assert perturb.get_params().max_num == 4
        with pytest.raises(UnsupportedCardFormatError):
            perturb.from_dict({"check_state": True, "scaling_condition": [0.15], "bogus_key": 1})
    finally:
        _dispose(perturb)

    slab = RandomSlabCard()
    try:
        with patch("NepTrainKit.ui.views._card.random_slab_card.MessageManager.send_warning_message") as warn:
            slab.from_dict(
                {
                    "check_state": True,
                    "params": {"hkl_list": [[1, 1, 1]], "h_range": [0, 1, 1]},
                }
            )
        assert slab.get_params().hkl_list == ((1, 1, 1),)
        warn.assert_not_called()
        assert slab.legacy_notice.isHidden()
    finally:
        _dispose(slab)

    layer = LayerCopyCard()
    try:
        with patch("NepTrainKit.ui.views._card.layer_copy_card.MessageManager.send_warning_message") as warn:
            layer.from_dict(
                {
                    "check_state": True,
                    "operation_params": {"layers": 4, "distance_mode": "surface_gap", "distance": 2.5},
                }
            )
        assert layer.get_params().distance_mode == "surface_gap"
        assert layer.get_params().layers == 4
        warn.assert_not_called()
        assert layer.legacy_notice.isHidden()
    finally:
        _dispose(layer)


def test_downstream_parameter_edit_preserves_upstream_cache_and_reuses_it_on_rerun(page, monkeypatch):
    first = add_scale(page, 2)
    second = add_scale(page, 2)
    third = add_scale(page, 2)

    counts = {"first": 0, "second": 0, "third": 0}

    def _counting_op(name):
        class CountingSuperCell(SuperCellOperation):
            def run_structure(self, atoms, params):
                counts[name] += 1
                return super().run_structure(atoms, params)

        return CountingSuperCell()

    monkeypatch.setattr(first, "create_operation", lambda: _counting_op("first"))
    monkeypatch.setattr(second, "create_operation", lambda: _counting_op("second"))
    monkeypatch.setattr(third, "create_operation", lambda: _counting_op("third"))

    page.dataset = [Atoms("H", cell=[3, 3, 3], pbc=True)]
    run_page(page, third)
    assert counts == {"first": 1, "second": 1, "third": 1}
    assert len(third.result_dataset[0]) == 8

    # Editing card #3 must keep cards #1 and #2 cached & valid!
    third.super_scale_condition_frame.set_input_value([3, 1, 1])
    assert first.run_outcome == "succeeded" and len(first.result_dataset[0]) == 2
    assert second.run_outcome == "succeeded" and len(second.result_dataset[0]) == 4
    assert third.run_outcome == "idle" and third.result_dataset == []
    assert not page._cards_for_export(include_all=False)
    assert page._cards_for_export(include_all=True) == [first, second]

    # Running again reuses card #2's cached output without recomputing cards #1 or #2.
    run_page(page, third)
    assert counts == {"first": 1, "second": 1, "third": 2}
    assert len(third.result_dataset[0]) == 12


def test_run_from_card_reuses_upstream_and_force_rerun_recomputes_all(page, monkeypatch):
    first = add_scale(page, 2)
    second = add_scale(page, 2)
    third = add_scale(page, 2)

    counts = {"first": 0, "second": 0, "third": 0}

    def _counting_op(name):
        class CountingSuperCell(SuperCellOperation):
            def run_structure(self, atoms, params):
                counts[name] += 1
                return super().run_structure(atoms, params)

        return CountingSuperCell()

    monkeypatch.setattr(first, "create_operation", lambda: _counting_op("first"))
    monkeypatch.setattr(second, "create_operation", lambda: _counting_op("second"))
    monkeypatch.setattr(third, "create_operation", lambda: _counting_op("third"))

    page.dataset = [Atoms("H", cell=[3, 3, 3], pbc=True)]
    run_page(page, third)
    assert counts == {"first": 1, "second": 1, "third": 1}

    # Explicit "Run from this card" on card #2 reuses card #1 and reruns #2 -> #3.
    page.run_from_card(second)
    assert _wait_until(lambda: third.run_outcome == "succeeded" and not page._has_running_card())
    assert counts == {"first": 1, "second": 2, "third": 2}

    # Explicit "Force rerun all" recomputes every enabled stage from scratch.
    page.force_run_card()
    assert _wait_until(lambda: third.run_outcome == "succeeded" and not page._has_running_card())
    assert counts == {"first": 2, "second": 3, "third": 3}


def test_editing_downstream_container_preserves_upstream_root_cache(page):
    upstream = add_scale(page, 2)
    group = page.add_card("CardGroup", at_workflow_root=True)
    child = add_scale(page, 2)
    page.workspace_card_widget.remove_card(child, close=False)
    group.add_card(child)
    page.dataset = [Atoms("H", cell=[3, 3, 3], pbc=True)]

    run_page(page, group)
    assert len(upstream.result_dataset[0]) == 2
    assert len(group.result_dataset[0]) == 4

    child.super_scale_condition_frame.set_input_value([3, 1, 1])
    assert upstream.run_outcome == "succeeded" and len(upstream.result_dataset[0]) == 2
    assert group.run_outcome == "idle" and group.result_dataset == []
    assert child.run_outcome == "idle" and child.result_dataset == []


def test_preflight_scale_propagates_to_downstream_cards_and_guards_high_risk(page):
    from PySide6.QtWidgets import QApplication

    from NepTrainKit.core.cards.lattice import CellStrainParams

    app = QApplication.instance() or QApplication([])
    strain = page.add_card("CellStrainCard", at_workflow_root=True)
    perturb = page.add_card("PerturbCard", at_workflow_root=True)
    strain.set_params(CellStrainParams(axes="x", x_range=(-5.0, 5.0, 5.0)))
    perturb.num_condition_frame.set_input_value([4])
    page.dataset = [
        Atoms("Fe", cell=[3, 3, 3], pbc=True),
        Atoms("Fe", cell=[3, 3, 3], pbc=True),
    ]
    page._refresh_input_count_previews()
    app.processEvents()

    # 2 seeds * 3 triaxial strains = 6 inputs propagated into Card #2 before execution!
    assert getattr(perturb, "_preview_input_count", None) == 6
    assert "6 × 4 = 24 outputs" in perturb.get_guidance_text()

    # Live parameter update on Card #1 immediately propagates to Card #2.
    strain.strain_x_frame.set_input_value([-5.0, 5.0, 1.0])  # 11 strain points -> 22
    app.processEvents()
    assert getattr(perturb, "_preview_input_count", None) == 22
    assert "22 × 4 = 88 outputs" in perturb.get_guidance_text()

    # Build a high-risk chain (>5,000 estimated outputs) and verify visible MessageBox guard.
    perturb2 = page.add_card("PerturbCard", at_workflow_root=True)
    perturb.num_condition_frame.set_input_value([50])
    perturb2.num_condition_frame.set_input_value([20])
    page.show()
    app.processEvents()

    fake_box = Mock()
    fake_box.yesButton = Mock()
    fake_box.cancelButton = Mock()
    fake_box.exec.return_value = False
    with patch.object(makedata, "MessageBox", return_value=fake_box) as msg_cls:
        page.run_card()
    msg_cls.assert_called_once()
    dialog_body = msg_cls.call_args.args[1]
    assert "PerturbCard" in dialog_body
    assert not page._has_running_card()
    assert strain.run_outcome == "idle"


def test_canvas_undo_redo_shortcuts_focus_guard_and_bound(page):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QLineEdit

    app = QApplication.instance() or QApplication([])
    page.show()
    app.processEvents()

    first = page.add_card("PerturbCard", at_workflow_root=True)
    first.num_condition_frame.set_input_value([7])
    second = page.add_card("CellStrainCard", at_workflow_root=True)
    assert [c.__class__.__name__ for c in page.workspace_card_widget.cards] == [
        "PerturbCard",
        "CellStrainCard",
    ]

    # Reorder cards
    page.workspace_card_widget.move_card(first, 1)
    assert [c.__class__.__name__ for c in page.workspace_card_widget.cards] == [
        "CellStrainCard",
        "PerturbCard",
    ]

    # Clear all via new_workflow (confirm discard)
    with patch.object(
        makedata.QMessageBox,
        "question",
        return_value=makedata.QMessageBox.StandardButton.Discard,
    ):
        page.new_workflow()
    assert page.workspace_card_widget.cards == []

    # Ctrl+Z restores cleared workflow with edited parameter intact!
    QTest.keyClick(page, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    app.processEvents()
    assert [c.__class__.__name__ for c in page.workspace_card_widget.cards] == [
        "CellStrainCard",
        "PerturbCard",
    ]
    assert page.workspace_card_widget.cards[1].get_params().max_num == 7

    # Second Ctrl+Z undoes reorder.
    QTest.keyClick(page, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    app.processEvents()
    assert [c.__class__.__name__ for c in page.workspace_card_widget.cards] == [
        "PerturbCard",
        "CellStrainCard",
    ]

    # Third Ctrl+Z undoes adding CellStrainCard while preserving PerturbCard's edit.
    QTest.keyClick(page, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    app.processEvents()
    assert [c.__class__.__name__ for c in page.workspace_card_widget.cards] == [
        "PerturbCard"
    ]
    assert page.workspace_card_widget.cards[0].get_params().max_num == 7

    # Ctrl+Y redoes adding CellStrainCard.
    QTest.keyClick(page, Qt.Key.Key_Y, Qt.KeyboardModifier.ControlModifier)
    app.processEvents()
    assert [c.__class__.__name__ for c in page.workspace_card_widget.cards] == [
        "PerturbCard",
        "CellStrainCard",
    ]

    # When focus is inside a QLineEdit, Ctrl+Z must NOT trigger canvas undo.
    editor = QLineEdit("hello", page)
    editor.show()
    editor.setFocus()
    app.processEvents()
    assert not page._focus_allows_card_json_paste()
    QTest.keyClick(editor, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    app.processEvents()
    assert len(page.workspace_card_widget.cards) == 2

    # Undo limit is bounded at 30 snapshots.
    assert page.undo_stack.undoLimit() == 30
    for _ in range(35):
        page.add_card("SuperCellCard", at_workflow_root=True)
    assert page.undo_stack.count() <= 30


@pytest.mark.parametrize("container", ["CardGroup", "WorkflowFork"])
def test_closing_visible_non_empty_container_requires_confirmation_and_supports_undo(page, container):
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    root, child = setup_container(page, container)
    page.show()
    app.processEvents()
    root.set_workflow_selected(True)

    module_name = (
        "NepTrainKit.ui.views._card.card_group"
        if container == "CardGroup"
        else "NepTrainKit.ui.views._card.workflow_fork"
    )
    fake_box = Mock()
    fake_box.yesButton = Mock()
    fake_box.cancelButton = Mock()
    fake_box.exec.return_value = False

    # Cancelling confirmation preserves container and child cards.
    with patch(f"{module_name}.MessageBox", return_value=fake_box) as msg_cls:
        root.close_button.click()
        app.processEvents()
    msg_cls.assert_called_once()
    assert root in page.workspace_card_widget.cards
    assert root.isVisible()

    # Accepting confirmation removes container, and undo restores it with child intact.
    fake_box.exec.return_value = True
    with patch(f"{module_name}.MessageBox", return_value=fake_box) as msg_cls:
        root.close_button.click()
        app.processEvents()
    msg_cls.assert_called_once()
    assert page.workspace_card_widget.cards == []

    assert page.undo_workflow()
    app.processEvents()
    assert len(page.workspace_card_widget.cards) == 1
    restored = page.workspace_card_widget.cards[0]
    assert restored.__class__.__name__ == container
    if container == "CardGroup":
        assert len(restored.card_list) == 1
    else:
        assert len(restored.branches[0].cards) == 1


@pytest.mark.parametrize("container", ["CardGroup", "WorkflowFork"])
def test_closing_empty_visible_container_does_not_prompt(page, container):
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    root = page.add_card(container, at_workflow_root=True)
    page.show()
    app.processEvents()
    root.set_workflow_selected(True)

    module_name = (
        "NepTrainKit.ui.views._card.card_group"
        if container == "CardGroup"
        else "NepTrainKit.ui.views._card.workflow_fork"
    )
    with patch(f"{module_name}.MessageBox") as msg_cls:
        root.close_button.click()
        app.processEvents()
    msg_cls.assert_not_called()
    assert page.workspace_card_widget.cards == []


def test_inline_3d_structure_preview_stepper_source_toggle_and_headless_guard(page):
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    card = add_scale(page, 2)
    page.resize(1100, 720)
    page.show()
    app.processEvents()

    panel = page.workspace_card_widget.guidance_panel
    assert panel.preview_body.isHidden()
    assert panel.structure_preview_plot is None

    page.dataset = [
        Atoms("Fe", positions=[[0, 0, 0]], cell=[3, 3, 3], pbc=True),
        Atoms("Si", positions=[[0, 0, 0]], cell=[4, 4, 4], pbc=True),
    ]
    page._refresh_structure_preview()
    panel.set_preview_expanded(True)
    app.processEvents()

    assert not panel.preview_body.isHidden()
    assert panel.structure_preview_plot is not None
    assert panel.preview_index_label.text() == "1 / 2"
    assert panel.structure_preview_plot.structure.formula == "Fe"

    panel.preview_next_button.click()
    app.processEvents()
    assert panel.preview_index_label.text() == "2 / 2"
    assert panel.structure_preview_plot.structure.formula == "Si"

    panel.preview_prev_button.click()
    app.processEvents()
    assert panel.preview_index_label.text() == "1 / 2"

    # Run card and toggle preview to Selected Card Output.
    run_page(page, card)
    page.workspace_card_widget.select_card(card)
    panel.preview_source_output_button.click()
    app.processEvents()
    assert panel.preview_index_label.text() == "1 / 2"
    assert panel.structure_preview_plot.structure.formula == "Fe2"
    assert panel.parameter_scroll.horizontalScrollBar().maximum() == 0
