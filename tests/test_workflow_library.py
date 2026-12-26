from __future__ import annotations

import json

import pytest
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtTest import QSignalSpy
from PySide6.QtWidgets import QApplication, QStyleOptionViewItem, QWidget

from NepTrainKit.core.workflow_library import WorkflowLibrary
from NepTrainKit.ui.pages.makedata import MakeDataWidget
from NepTrainKit.ui.widgets.workflow_library import WorkflowLibraryPanel


def _payload():
    return {
        "software_version": "test",
        "workflow_schema": 2,
        "cards": [
            {
                "class": "PerturbCard",
                "check_state": True,
                "params": {"max_distance": 0.3},
                "dataset": ["must not persist"],
                "result_dataset": ["must not persist"],
                "run_outcome": "success",
            }
        ],
    }


def test_library_crud_and_runtime_data_exclusion(tmp_path):
    library = WorkflowLibrary(tmp_path)
    saved = library.save("Perturbation", _payload())

    assert saved.card_count == 1
    card = saved.workflow["cards"][0]
    assert card["params"] == {"max_distance": 0.3}
    assert "dataset" not in card
    assert "result_dataset" not in card
    assert "run_outcome" not in card

    renamed = library.rename(saved.workflow_id, "workflow", "Perturbation v2")
    assert renamed.name == "Perturbation v2"
    duplicate = library.duplicate(
        saved.workflow_id,
        "workflow",
        name="Reusable perturbation",
        target_kind="template",
    )
    assert duplicate.kind == "template"
    assert [
        entry.name for entry in library.list("template") if entry.origin == "user"
    ] == [
        "Reusable perturbation"
    ]

    library.delete(saved.workflow_id, "workflow")
    assert library.list("workflow") == []


def test_library_import_and_export_keep_portable_workflow_record(tmp_path):
    library = WorkflowLibrary(tmp_path / "library")
    source = tmp_path / "source.json"
    source.write_text(json.dumps(_payload()), encoding="utf-8")

    imported = library.import_file(source, name="Imported")
    destination = tmp_path / "exported.json"
    library.export_file(imported.workflow_id, "workflow", destination)

    record = json.loads(destination.read_text(encoding="utf-8"))
    assert record["name"] == "Imported"
    assert record["workflow"]["cards"][0]["class"] == "PerturbCard"
    assert "dataset" not in record["workflow"]["cards"][0]


def test_builtin_templates_are_packaged_read_only_recipes(tmp_path):
    library = WorkflowLibrary(tmp_path / "library")
    builtins = [
        entry for entry in library.list("template") if entry.origin == "builtin"
    ]

    assert [entry.workflow_id for entry in builtins] == [
        "builtin-structure-perturbation",
        "builtin-alloy-solid-solution-fps",
        "builtin-surface-slab-adsorbate",
        "builtin-magnetic-orders-spin-perturb",
        "builtin-point-defects-vacancy",
        "builtin-bain-eos-phase-path",
        "builtin-electrolyte-local-solvation",
    ]
    assert all(entry.read_only for entry in builtins)
    assert all(entry.description and entry.input_requirement for entry in builtins)
    assert all(entry.card_count >= 2 for entry in builtins)

    selected = builtins[0]
    assert selected.workflow["software_version"] == "3.0.1.dev29"
    assert [card["class"] for card in selected.workflow["cards"]] == [
        "SuperCellCard",
        "CardGroup",
        "PerturbCard",
    ]
    assert [
        card["class"] for card in selected.workflow["cards"][1]["card_list"]
    ] == ["CellStrainCard", "CellScalingCard"]
    assert selected.workflow["cards"][0]["params"]["max_atoms"] == 64
    assert selected.workflow["cards"][2]["params"]["max_distance"] == 0.3
    assert library.get(selected.workflow_id, "template") == selected
    with pytest.raises(ValueError, match="cannot be renamed"):
        library.rename(selected.workflow_id, "template", "Changed")
    with pytest.raises(ValueError, match="cannot be deleted"):
        library.delete(selected.workflow_id, "template")

    duplicate = library.duplicate(
        selected.workflow_id,
        "template",
        name="My crystal recipe",
    )
    assert duplicate.origin == "user"
    assert duplicate.workflow_id != selected.workflow_id

    destination = tmp_path / "builtin.json"
    library.export_file(selected.workflow_id, "template", destination)
    exported = json.loads(destination.read_text(encoding="utf-8"))
    assert exported["id"] == selected.workflow_id
    assert exported["workflow"] == selected.workflow


def test_make_data_workbench_opens_template_as_pristine_preview(tmp_path):
    app = QApplication.instance() or QApplication([])
    library = WorkflowLibrary(tmp_path)
    widget = MakeDataWidget(workflow_library=library)
    widget.add_card("PerturbCard")
    card = widget.workspace_card_widget.cards[0]
    card.dataset = ["runtime input"]
    card.result_dataset = ["runtime output"]

    saved = library.save("Saved perturbation", widget._current_card_config_payload())
    template = library.save(
        "Perturbation template",
        widget._current_card_config_payload(),
        kind="template",
    )
    widget._refresh_workflow_library()

    assert widget.workspace_card_widget.library_panel.workflow_list.count() == 1
    assert widget.workspace_card_widget.library_panel.builtin_template_list.count() == 7
    assert widget.workspace_card_widget.library_panel.template_list.count() == 1

    widget._load_library_entry(saved)
    restored = widget.workspace_card_widget.cards[0]
    assert widget._active_workflow_id == saved.workflow_id
    assert widget._workflow_dirty is False
    assert restored.dataset is None
    assert restored.result_dataset == []
    restored.scaling_condition_frame.set_input_value([0.4])
    assert widget._workflow_dirty is True
    assert "0.4" in restored.summary_label.text()

    widget._load_library_entry(template)
    assert widget._active_workflow_id is None
    assert widget._workflow_dirty is False
    assert widget._active_workflow_name == "Perturbation template"
    panel = widget.workspace_card_widget.library_panel
    assert panel.current_caption.text() == "PREVIEW"
    assert panel.dirty_label.text() == "Not modified"
    assert panel.save_button.text() == "Save as workflow"
    assert panel.save_button.toolTip() == "Save as workflow"
    assert widget._confirm_discard_workflow_changes() is True

    preview_card = widget.workspace_card_widget.cards[0]
    preview_card.scaling_condition_frame.set_input_value([0.5])
    assert widget._workflow_dirty is True
    assert widget._active_workflow_name == "Based on Perturbation template"
    assert panel.current_caption.text() == "CURRENT"
    assert panel.dirty_label.text() == "Unsaved changes"

    builtin = next(
        entry
        for entry in library.list("template")
        if entry.workflow_id == "builtin-structure-perturbation"
    )
    widget._load_library_entry(builtin)
    assert widget._active_workflow_id is None
    assert widget._workflow_dirty is False
    assert widget._active_workflow_name == "Structure perturbation"
    assert [card.__class__.__name__ for card in widget.workspace_card_widget.cards] == [
        "SuperCellCard",
        "CardGroup",
        "PerturbCard",
    ]
    loaded_group = widget.workspace_card_widget.cards[1]
    assert [card.__class__.__name__ for card in loaded_group.card_list] == [
        "CellStrainCard",
        "CellScalingCard",
    ]

    widget.close()
    widget.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()


def test_all_builtin_templates_deserialise_into_registered_cards(tmp_path):
    app = QApplication.instance() or QApplication([])
    library = WorkflowLibrary(tmp_path)
    widget = MakeDataWidget(workflow_library=library)

    builtins = [
        entry for entry in library.list("template") if entry.origin == "builtin"
    ]
    for entry in builtins:
        widget._load_library_entry(entry)
        assert len(widget.workspace_card_widget.cards) == entry.card_count
        assert [
            card.__class__.__name__ for card in widget.workspace_card_widget.cards
        ] == [card["class"] for card in entry.workflow["cards"]]
        assert widget._active_workflow_id is None
        assert widget._workflow_dirty is False
        assert widget.workspace_card_widget.library_panel.current_caption.text() == (
            "PREVIEW"
        )

    widget.close()
    widget.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()


def test_workflow_list_delegate_supports_fluent_hover_lifecycle(tmp_path):
    app = QApplication.instance() or QApplication([])
    widget = MakeDataWidget(workflow_library=WorkflowLibrary(tmp_path))
    workflow_list = widget.workspace_card_widget.library_panel.workflow_list

    workflow_list._setHoverRow(0)
    QApplication.sendEvent(workflow_list, QEvent(QEvent.Type.Leave))

    assert workflow_list.delegate.hoverRow == -1
    panel = widget.workspace_card_widget.library_panel
    assert panel.current_label.font().pixelSize() == 13
    assert all(item.font().pixelSize() == 14 for item in panel.pivot.items.values())
    assert all(item.height() == 36 for item in panel.pivot.items.values())
    assert (
        workflow_list.itemDelegate().sizeHint(QStyleOptionViewItem(), None).height()
        == 56
    )
    widget.close()
    widget.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()


def test_workflow_actions_live_in_current_workflow_panel():
    app = QApplication.instance() or QApplication([])
    panel = WorkflowLibraryPanel()
    copy_spy = QSignalSpy(panel.copyRequested)
    paste_spy = QSignalSpy(panel.pasteRequested)
    new_spy = QSignalSpy(panel.newRequested)

    assert not hasattr(panel, "new_button")
    assert not panel.copy_button.isEnabled()
    assert not panel.new_shortcut_action.isEnabled()
    panel.paste_button.click()
    assert paste_spy.count() == 1

    panel.set_current("Draft", dirty=True, has_cards=True)
    panel.copy_button.click()
    panel.new_shortcut_action.trigger()

    assert copy_spy.count() == 1
    assert new_spy.count() == 1
    assert panel.copy_button.toolTip() == "Copy workflow JSON"
    assert panel.paste_button.toolTip() == "Add cards from clipboard"
    assert panel.save_button.text() == "Save as workflow"
    panel.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()


def test_blank_editor_moves_the_single_card_picker_and_restores_it(tmp_path):
    app = QApplication.instance() or QApplication([])
    widget = MakeDataWidget(workflow_library=WorkflowLibrary(tmp_path))
    widget.resize(1100, 700)
    widget.show()
    app.processEvents()
    area = widget.workspace_card_widget
    panel = area.library_panel
    button = widget.setting_group.new_card_button
    assert area.start_panel.isVisible() and area.guidance_panel.isHidden()
    assert button.isVisible() and button.parent() is area.start_panel
    assert panel.dirty_label.text() == "No cards yet"
    assert not panel.save_button.isEnabled()
    area.templates_button.click()
    assert panel.stack.currentWidget() is panel.builtin_template_list
    widget.add_card("PerturbCard")
    app.processEvents()
    assert area.start_panel.isHidden() and area.guidance_panel.isVisible()
    assert button.isVisible() and button.parent() is widget.setting_group
    assert panel.save_button.isEnabled()
    area.clear_cards()
    app.processEvents()
    assert area.start_panel.isVisible() and button.parent() is area.start_panel
    widget.close()
    widget.deleteLater()


def test_make_data_status_bar_spans_the_full_workbench(tmp_path):
    app = QApplication.instance() or QApplication([])
    widget = MakeDataWidget(workflow_library=WorkflowLibrary(tmp_path))
    widget.resize(1200, 720)
    widget.show()
    app.processEvents()

    workspace = widget.workspace_card_widget
    status_bar = workspace.findChild(QWidget, "makeDataStatusBar")
    assert status_bar is not None
    assert status_bar.parent() is workspace
    assert workspace.main_layout.indexOf(status_bar) > workspace.main_layout.indexOf(
        workspace.splitter
    )
    assert status_bar.geometry().left() == 0
    assert status_bar.width() == workspace.width()

    widget.close()
    widget.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()


def test_curated_builtin_templates_validate_zero_warnings_and_bounded_scale(tmp_path):
    from NepTrainKit.core import CardManager
    from NepTrainKit.core.workflow_scale import estimate_workflow_output_scale
    from NepTrainKit.core.workflow import validate_workflow

    app = QApplication.instance() or QApplication([])
    library = WorkflowLibrary(tmp_path / "library")
    widget = MakeDataWidget(workflow_library=library)

    curated_ids = {
        "builtin-alloy-solid-solution-fps",
        "builtin-surface-slab-adsorbate",
        "builtin-magnetic-orders-spin-perturb",
        "builtin-point-defects-vacancy",
        "builtin-bain-eos-phase-path",
        "builtin-electrolyte-local-solvation",
    }

    def _collect_classes(cards):
        names = []
        for card in cards:
            names.append(card["class"])
            if card["class"] == "CardGroup":
                names.extend(_collect_classes(card.get("card_list", [])))
                if card.get("filter_card"):
                    names.extend(_collect_classes([card["filter_card"]]))
            elif card["class"] == "WorkflowFork":
                for branch in card.get("branches", []):
                    names.extend(_collect_classes(branch.get("cards", [])))
        return names

    builtins = {
        entry.workflow_id: entry
        for entry in library.list("template")
        if entry.origin == "builtin"
    }
    assert curated_ids.issubset(builtins)

    for template_id in sorted(curated_ids):
        entry = builtins[template_id]
        assert entry.workflow["workflow_schema"] == 2
        report = validate_workflow(entry.workflow)
        assert report.valid, (template_id, report.errors)
        assert report.errors == (), (template_id, report.errors)
        assert report.warnings == (), (template_id, report.warnings)
        assert report.plan is not None

        scale = estimate_workflow_output_scale(report.plan, input_count=1)
        assert scale.peak_max < 500, (template_id, scale.peak_max)
        assert scale.final_max < 500, (template_id, scale.final_max)

        for cls_name in _collect_classes(entry.workflow["cards"]):
            assert getattr(CardManager.card_info_dict[cls_name], "discoverable", True), (
                template_id,
                cls_name,
            )

        widget._load_library_entry(entry)
        reexported = widget._current_card_config_payload()
        recheck = validate_workflow(reexported)
        assert recheck.valid and not recheck.errors and not recheck.warnings, (
            template_id,
            recheck,
        )

    widget.close()
    widget.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()


def test_make_data_workspace_open_seed_structures_non_destructive_handoff():
    import numpy as np
    from ase import Atoms

    from NepTrainKit.core.io.importers import ase_atoms_to_structure
    from NepTrainKit.core.magnetism import set_initial_magmoms_safe
    from NepTrainKit.ui.pages.makedata_workspace import MakeDataWorkspace

    app = QApplication.instance() or QApplication([])
    workspace = MakeDataWorkspace()

    # Build a NepTrainKit Structure carrying canonical 3D spin and Config_type.
    seed_atoms = Atoms(
        "Fe2",
        positions=[[0.0, 0.0, 0.0], [1.43, 1.43, 1.43]],
        cell=[2.86, 2.86, 2.86],
        pbc=[True, True, False],
    )
    seed_atoms.info["Config_type"] = "audit_gap"
    set_initial_magmoms_safe(seed_atoms, np.array([[0.0, 0.0, 2.2], [0.0, 0.0, -2.2]]))
    seed_structure = ase_atoms_to_structure(seed_atoms)

    # 1. Pristine primary editor receives seeds in-place without exposing extra tabs.
    first_editor = workspace.open_seed_structures([seed_structure], title="Audit gap")
    assert first_editor is workspace.primary_editor
    assert workspace.stack.count() == 1
    assert workspace.tabs.isHidden()
    assert len(first_editor.dataset) == 1
    assert "Audit gap" in first_editor.workspace_card_widget.empty_label.text()
    preview = first_editor.workspace_card_widget.guidance_panel.preview_section
    assert preview.parent() is first_editor.workspace_card_widget.start_panel
    assert not preview.isHidden()
    assert "1" in first_editor.workspace_card_widget.start_title.text()
    assert isinstance(first_editor.dataset[0], Atoms)
    assert first_editor.dataset[0].get_chemical_formula() == "Fe2"
    assert tuple(first_editor.dataset[0].pbc) == (True, True, False)
    assert "audit_gap" in first_editor.dataset[0].info["Config_type"]
    np.testing.assert_allclose(
        first_editor.dataset[0].arrays["spin"],
        [[0.0, 0.0, 2.2], [0.0, 0.0, -2.2]],
    )

    # 2. Once primary_editor has data/cards, handoff opens a new closable tab non-destructively.
    workflow_doc = {
        "workflow_schema": 2,
        "cards": [
            {
                "class": "PerturbCard",
                "check_state": True,
                "params": {"max_distance": 0.12, "max_num": 3},
            }
        ],
    }
    second_atoms = Atoms("Cu", positions=[[0.0, 0.0, 0.0]], cell=[3.6, 3.6, 3.6], pbc=True)
    second_editor = workspace.open_seed_structures(
        [second_atoms],
        title="Active learning batch",
        workflow=workflow_doc,
    )
    assert second_editor is not workspace.primary_editor
    assert workspace.stack.count() == 2
    assert not workspace.tabs.isHidden()
    assert workspace.stack.currentWidget() is second_editor
    assert [c.__class__.__name__ for c in second_editor.workspace_card_widget.cards] == [
        "PerturbCard"
    ]
    assert second_editor.dataset[0].get_chemical_formula() == "Cu"
    # Mutating original input Atoms must not mutate stored dataset.
    second_atoms.positions[0, 0] = 9.0
    assert second_editor.dataset[0].positions[0, 0] == pytest.approx(0.0)
    # Primary editor remains completely untouched.
    assert workspace.primary_editor.dataset[0].get_chemical_formula() == "Fe2"

    # 3. Invalid workflow rolls back the newly added tab cleanly.
    with pytest.raises(ValueError):
        workspace.open_seed_structures(
            [second_atoms],
            title="Bad workflow",
            workflow={"workflow_schema": 2, "cards": [{"class": "NoSuchCard"}]},
        )
    assert workspace.stack.count() == 2

    workspace.close()
    workspace.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()
