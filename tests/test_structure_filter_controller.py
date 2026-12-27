from types import SimpleNamespace
from unittest.mock import MagicMock

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from NepTrainKit.core.search import StructureFilterValidationError
from NepTrainKit.core.types import (
    FilterField,
    StructureFilterCondition,
    StructureFilterResult,
    StructureFilterSpec,
)
from NepTrainKit.ui.controllers import structure_filter_controller as controller_module
from NepTrainKit.ui.controllers.structure_filter_controller import StructureFilterController
from NepTrainKit.ui.pages.show_nep import ShowNepWidget
from NepTrainKit.ui.widgets.structure_filter_bar import StructureFilterBar


def _dataset(version=1):
    return SimpleNamespace(structure=SimpleNamespace(data=SimpleNamespace(version=version)))


def _spec(value):
    return StructureFilterSpec(
        conditions=(
            StructureFilterCondition(
                condition_id=value,
                field=FilterField.CONFIG_TYPE,
                text_values=(value,),
            ),
        )
    )


def _result(spec, version=1):
    return StructureFilterResult(
        indices=(1,),
        active_count=3,
        dataset_version=version,
        elapsed_ms=1.0,
        spec=spec,
    )


def test_switching_plot_refreshes_coordinate_filter_and_discards_pending_apply(monkeypatch):
    import numpy as np
    from NepTrainKit.core.io.base import NepPlotData
    from NepTrainKit.core.query_expr import evaluate_dataset_expression
    from NepTrainKit.ui.canvas.vispy.canvas import VispyCanvas
    from NepTrainKit.ui.views import nep

    pending = []

    def enqueue(parent, func, *, on_finished, on_error):
        pending.append(lambda: on_finished(func()))

    monkeypatch.setattr(controller_module, "run_in_thread", enqueue)
    monkeypatch.setattr(nep, "create_result_canvas", lambda *_: (VispyCanvas(), False))
    page = ShowNepWidget()
    try:
        data = _dataset()
        data.structure.all_data = [None, None]
        data.structure.now_indices = np.arange(2)
        data.select_index = set()
        data.datasets = [
            NepPlotData(np.array([[0., 0.], [1., 1.]]), title="energy"),
            NepPlotData(np.array([[7., 7.], [8., 8.]]), title="force"),
        ]
        data.search_config = lambda expr, _: evaluate_dataset_expression(data, expr)
        page.graph_widget.set_dataset(data)
        controller = page.structure_filter_controller
        controller.set_dataset(data)
        bar = page.structure_filter_bar
        bar.set_spec(StructureFilterSpec(conditions=(
            StructureFilterCondition("plot", FilterField.EXPRESSION, text_values=("x > 5",)),
        )))
        bar.preview_button.click()
        pending.pop(0)()
        assert not bar.apply_button.isEnabled()
        canvas = page.graph_widget.canvas
        canvas.activate_dataset_by_index(1)
        pending.pop(0)()
        assert bar.apply_button.isEnabled()
        assert canvas._search_highlight_indices == {0, 1}
        assert controller.result_is_current()

        canvas.activate_dataset_by_index(0)
        assert not canvas._search_highlight_indices
        page._pending_structure_filter_apply = "replace"
        canvas.activate_dataset_by_index(1)
        assert page._pending_structure_filter_apply is None
        pending.pop(0)()
        assert not canvas._search_highlight_indices
        pending.pop(0)()
        assert canvas._search_highlight_indices == {0, 1}
        bar.set_spec(_spec("surface"))
        canvas.activate_dataset_by_index(0)
        assert not pending
    finally:
        page.close()
        QApplication.processEvents()
        page.graph_widget.canvas.close()
        page.deleteLater()


def test_superseded_background_result_is_ignored(monkeypatch):
    pending = []

    def fake_run_in_thread(parent, func, *, on_finished, on_error):
        pending.append((func, on_finished, on_error))
        return object()

    monkeypatch.setattr(controller_module, "run_in_thread", fake_run_in_thread)
    monkeypatch.setattr(
        controller_module.StructureFilterEngine,
        "evaluate",
        lambda dataset, spec: _result(spec),
    )

    controller = StructureFilterController()
    controller.set_dataset(_dataset())
    first = _spec("first")
    second = _spec("second")
    ready = []
    controller.previewReady.connect(ready.append)

    controller.set_spec(first)
    controller.preview()
    controller.set_spec(second)
    controller.preview()

    pending[0][1](pending[0][0]())
    assert ready == []
    pending[1][1](pending[1][0]())
    assert [result.spec for result in ready] == [second]


def test_validation_error_keeps_previous_result_but_marks_it_stale(monkeypatch):
    callbacks = []

    def fake_run_in_thread(parent, func, *, on_finished, on_error):
        callbacks.append((func, on_finished))
        return object()

    monkeypatch.setattr(controller_module, "run_in_thread", fake_run_in_thread)
    controller = StructureFilterController()
    controller.set_dataset(_dataset())
    good = _spec("good")
    bad = _spec("bad")
    context = MagicMock()
    controller.set_plot_context_provider(context)
    bar = StructureFilterBar()
    viewer = SimpleNamespace(structure_filter_bar=bar)
    controller.stateChanged.connect(lambda state: ShowNepWidget._on_structure_filter_state_changed(viewer, state))
    controller.previewReady.connect(lambda result: bar.set_result(len(result.indices), result.active_count, result.elapsed_ms))
    controller.previewFailed.connect(bar.set_error)

    controller.set_spec(good)
    monkeypatch.setattr(
        controller_module.StructureFilterEngine,
        "evaluate",
        lambda dataset, spec: _result(spec),
    )
    controller.preview()
    callbacks.pop(0)[1](_result(good))

    controller.set_spec(bad)
    error = StructureFilterValidationError("invalid_regex", "Invalid regex", "bad")
    monkeypatch.setattr(
        controller_module.StructureFilterEngine,
        "evaluate",
        lambda dataset, spec: (_ for _ in ()).throw(error),
    )
    controller.preview()
    func, done = callbacks.pop(0)
    done(func())

    assert controller.state.result.spec == good
    assert controller.state.error is error
    assert controller.state.stale
    assert not controller.result_is_current()
    context.assert_not_called()
    assert bar.match_button.text() == bar.tr("Error")
    assert bar.match_button.toolTip() == "Invalid regex"
    bar.open_editor = MagicMock()
    bar.match_button.click()
    bar.open_editor.assert_called_once_with("bad")
    assert bar._result_tip is None
    bar.deleteLater()


def test_dataset_version_change_invalidates_cached_result(monkeypatch):
    callbacks = []

    def fake_run_in_thread(parent, func, *, on_finished, on_error):
        callbacks.append((func, on_finished))
        return object()

    monkeypatch.setattr(controller_module, "run_in_thread", fake_run_in_thread)
    dataset = _dataset()
    spec = _spec("surface")
    controller = StructureFilterController()
    controller.set_dataset(dataset)
    controller.set_spec(spec)
    monkeypatch.setattr(
        controller_module.StructureFilterEngine,
        "evaluate",
        lambda current, current_spec: _result(current_spec, current.structure.data.version),
    )

    controller.preview()
    func, done = callbacks.pop(0)
    done(func())
    assert controller.result_is_current()

    dataset.structure.data.version += 1
    assert not controller.result_is_current()


def test_removing_the_last_condition_clears_preview_state_and_highlight():
    canvas = SimpleNamespace(clear_search_highlight=MagicMock())
    page = SimpleNamespace(
        structure_filter_controller=SimpleNamespace(
            clear=MagicMock(),
            set_spec=MagicMock(),
        ),
        structure_filter_bar=SimpleNamespace(
            clear_state=MagicMock(),
            set_stale=MagicMock(),
        ),
        graph_widget=SimpleNamespace(canvas=canvas),
    )

    ShowNepWidget._on_structure_filter_spec_changed(page, StructureFilterSpec())

    page.structure_filter_controller.clear.assert_called_once_with()
    page.structure_filter_controller.set_spec.assert_not_called()
    page.structure_filter_bar.clear_state.assert_called_once_with()
    page.structure_filter_bar.set_stale.assert_not_called()
    canvas.clear_search_highlight.assert_called_once_with()


def test_blank_editor_row_clears_preview_without_deleting_the_draft_condition():
    blank_spec = StructureFilterSpec(
        conditions=(
            StructureFilterCondition(
                condition_id="draft",
                field=FilterField.CONFIG_TYPE,
                text_values=(),
            ),
        )
    )
    page = SimpleNamespace(
        structure_filter_controller=SimpleNamespace(
            clear=MagicMock(),
            set_spec=MagicMock(),
        ),
        structure_filter_bar=SimpleNamespace(
            clear_state=MagicMock(),
            set_stale=MagicMock(),
        ),
        graph_widget=SimpleNamespace(canvas=SimpleNamespace(clear_search_highlight=MagicMock())),
    )

    ShowNepWidget._on_structure_filter_spec_changed(page, blank_spec)

    page.structure_filter_controller.clear.assert_called_once_with()
    page.structure_filter_controller.set_spec.assert_not_called()
    page.structure_filter_bar.clear_state.assert_not_called()
    page.structure_filter_bar.set_stale.assert_called_once_with()


def test_real_filter_bar_can_add_blank_rows_when_connected_to_show_nep_page():
    app = QApplication.instance() or QApplication([])
    bar = StructureFilterBar()
    page = SimpleNamespace(
        structure_filter_controller=SimpleNamespace(
            clear=MagicMock(),
            set_spec=MagicMock(),
        ),
        structure_filter_bar=bar,
        graph_widget=SimpleNamespace(canvas=SimpleNamespace(clear_search_highlight=MagicMock())),
    )
    bar.specChanged.connect(
        lambda spec: ShowNepWidget._on_structure_filter_spec_changed(page, spec)
    )
    bar.resize(700, 38)
    bar.show()
    app.processEvents()

    QTest.mouseClick(bar.chip_layout.itemAt(0).widget(), Qt.MouseButton.LeftButton)
    app.processEvents()
    assert len(bar._popup._rows) == 1

    QTest.mouseClick(bar._popup.add_button, Qt.MouseButton.LeftButton)
    app.processEvents()
    assert len(bar._popup._rows) == 2
    bar.close()


def test_previews_run_one_at_a_time_and_rerun_once_with_the_latest_spec(monkeypatch):
    pending = []

    def fake_run_in_thread(parent, func, *, on_finished, on_error):
        pending.append((func, on_finished, on_error))
        return object()

    monkeypatch.setattr(controller_module, "run_in_thread", fake_run_in_thread)
    monkeypatch.setattr(
        controller_module.StructureFilterEngine,
        "evaluate",
        lambda dataset, spec: _result(spec),
    )
    controller = StructureFilterController()
    controller.set_dataset(_dataset())
    ready = []
    controller.previewReady.connect(ready.append)

    controller.set_spec(_spec("a"))
    controller.preview()
    # Repeating an unchanged request reuses the running job.
    controller.preview()
    assert len(pending) == 1
    pending[0][1](pending[0][0]())
    assert [result.spec for result in ready] == [_spec("a")]
    assert len(pending) == 1

    controller.set_spec(_spec("b"))
    controller.preview()
    controller.set_spec(_spec("c"))
    controller.preview()
    controller.set_spec(_spec("d"))
    controller.preview()
    assert len(pending) == 2
    assert controller.state.running

    # The superseded job is discarded and exactly one rerun uses the newest spec.
    pending[1][2]("worker crashed")
    assert len(pending) == 3
    assert controller.state.error is None
    pending[2][1](pending[2][0]())
    assert [result.spec for result in ready] == [_spec("a"), _spec("d")]
    assert not controller.state.running
    assert len(pending) == 3


def test_clearing_the_query_cancels_a_queued_rerun(monkeypatch):
    pending = []

    def fake_run_in_thread(parent, func, *, on_finished, on_error):
        pending.append((func, on_finished, on_error))
        return object()

    monkeypatch.setattr(controller_module, "run_in_thread", fake_run_in_thread)
    monkeypatch.setattr(
        controller_module.StructureFilterEngine,
        "evaluate",
        lambda dataset, spec: _result(spec),
    )
    controller = StructureFilterController()
    controller.set_dataset(_dataset())
    controller.set_spec(_spec("a"))
    controller.preview()
    controller.set_spec(_spec("b"))
    controller.preview()
    controller.clear()

    pending[0][1](pending[0][0]())
    assert len(pending) == 1
    assert controller.state.result is None
    assert not controller.state.running


def _apply_page(current, empty=False):
    data = SimpleNamespace(select_index=[])
    canvas = SimpleNamespace(apply_selection_result=MagicMock(), set_search_highlight=MagicMock())
    result = SimpleNamespace(indices=(1, 2), active_count=3, elapsed_ms=1.0)
    page = SimpleNamespace(
        nep_result_data=data,
        graph_widget=SimpleNamespace(canvas=canvas),
        _pending_structure_filter_apply=None,
        structure_filter_controller=SimpleNamespace(
            result_is_current=MagicMock(side_effect=current),
            preview=MagicMock(),
            state=SimpleNamespace(result=result),
        ),
        structure_filter_bar=SimpleNamespace(
            spec=SimpleNamespace(is_empty=lambda: empty),
            set_stale=MagicMock(),
            set_result=MagicMock(),
            set_selection_count=MagicMock(),
        ),
    )
    page._apply_structure_filter_result = lambda mode: ShowNepWidget._apply_structure_filter_result(page, mode)
    return page, canvas, result


def test_applying_a_stale_result_previews_once_then_applies_the_fresh_matches():
    page, canvas, result = _apply_page([False, True])

    ShowNepWidget._apply_structure_filter_result(page, "add")
    page.structure_filter_controller.preview.assert_called_once_with()
    canvas.apply_selection_result.assert_not_called()
    assert page._pending_structure_filter_apply == "add"

    ShowNepWidget._on_structure_filter_preview_ready(page, result)
    canvas.apply_selection_result.assert_called_once_with((1, 2), "add")
    assert page._pending_structure_filter_apply is None


def test_failed_preview_drops_the_pending_apply_and_empty_specs_do_nothing():
    page, canvas, _result = _apply_page([False])
    page.structure_filter_bar.set_error = MagicMock()
    ShowNepWidget._apply_structure_filter_result(page, "replace")
    error = StructureFilterValidationError("invalid_regex", "Invalid regular expression: x", "tag")
    page.structure_filter_bar.editor_is_open = True
    ShowNepWidget._on_structure_filter_preview_failed(page, error)
    assert page._pending_structure_filter_apply is None
    canvas.apply_selection_result.assert_not_called()

    page, canvas, _result = _apply_page([False], empty=True)
    ShowNepWidget._apply_structure_filter_result(page, "replace")
    page.structure_filter_controller.preview.assert_not_called()


def test_clearing_selection_cancels_pending_apply_before_preview_finishes():
    page, canvas, result = _apply_page([False, True])
    ShowNepWidget._apply_structure_filter_result(page, "replace")
    ShowNepWidget._apply_structure_filter_result(page, "clear")
    ShowNepWidget._on_structure_filter_preview_ready(page, result)

    canvas.apply_selection_result.assert_called_once_with((), "clear")
    assert page._pending_structure_filter_apply is None


def test_invalidating_dataset_jobs_cancels_pending_filter_apply():
    page, canvas, result = _apply_page([False, True])
    page.structure_filter_controller.invalidate_result = MagicMock()
    ShowNepWidget._apply_structure_filter_result(page, "replace")
    ShowNepWidget._invalidate_background_jobs(page)
    # A later preview, including one for the new dataset, must not apply the old action.
    ShowNepWidget._on_structure_filter_preview_ready(page, result)

    canvas.apply_selection_result.assert_not_called()
    assert page._pending_structure_filter_apply is None
