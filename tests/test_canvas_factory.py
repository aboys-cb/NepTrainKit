#!/usr/bin/env python
# -*- coding: utf-8 -*-
import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import numpy as np

from PySide6.QtWidgets import QApplication, QWidget

os.environ["LOCALAPPDATA"] = str(Path(__file__).resolve().parent / "_localappdata")

from NepTrainKit.config import Config
from NepTrainKit.core.io.base import NepPlotData
from NepTrainKit.core.types import CanvasMode
from NepTrainKit.ui.plot_style import Brushes, Pens
import NepTrainKit.ui.canvas.canvas_factory as canvas_factory
import NepTrainKit.ui.canvas.distribution_factory as distribution_factory
import NepTrainKit.ui.canvas.vispy.canvas as vispy_canvas
import NepTrainKit.ui.canvas.vispy.structure as vispy_structure


class _ArrowCapable:
    def show_arrow(self, *_args, **_kwargs):
        return None

    def clear_arrow(self):
        return None


class _ArrowMissing:
    def show_arrow(self, *_args, **_kwargs):
        return None


class _InverseSelectionData:
    def __init__(self, datasets):
        self.datasets = datasets
        self.select_index = set()
        self.reject_index = set()
        self.structure = SimpleNamespace(now_indices=np.array([0, 1, 2], dtype=np.int32))

    def inverse_select(self):
        self.select_index = set(self.structure.now_indices.tolist()) - set(self.select_index)

    def clear_selection_history(self):
        pass


class TestCanvasFactory(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._app = QApplication.instance() or QApplication([])

    def test_normalize_canvas_type_handles_enums_legacy_and_invalid_values(self):
        class _BrokenStr:
            def __str__(self):
                raise RuntimeError("unprintable")

        self.assertIs(canvas_factory._normalize_canvas_type, canvas_factory.normalize_canvas_type)
        cases = [
            CanvasMode.VISPY,
            "auto",
            "  AUTO  ",
            "CanvasMode.AUTO",
            "canvasmode.auto",
            "vispy",
            "VISPY",
            "CanvasMode.VISPY",
            "pyqtgraph",
            "CanvasMode.PYQTGRAPH",
            "",
            None,
            "unknown-backend",
            123,
            _BrokenStr(),
        ]
        for raw in cases:
            with self.subTest(raw=raw):
                self.assertEqual(canvas_factory.normalize_canvas_type(raw), "vispy")

    def test_distribution_factory_and_nep_view_use_shared_canvas_normalizer(self):
        from NepTrainKit.ui.views.nep import NepResultPlotWidget

        self.assertEqual(NepResultPlotWidget._canvas_mode_value("CanvasMode.VISPY"), "vispy")
        self.assertEqual(NepResultPlotWidget._canvas_mode_value("CanvasMode.AUTO"), "vispy")
        self.assertEqual(NepResultPlotWidget._canvas_mode_value("invalid"), "vispy")

        with patch.object(
            distribution_factory,
            "normalize_canvas_type",
            wraps=canvas_factory.normalize_canvas_type,
        ) as normalizer:
            adapter, fallback = distribution_factory.create_distribution_plot_adapter(
                CanvasMode.VISPY, None
            )
        normalizer.assert_called_once_with(CanvasMode.VISPY)
        self.assertEqual(type(adapter).__name__, "QPainterDistributionPlot")
        self.assertFalse(fallback)

        for mode in (CanvasMode.VISPY, "auto", "pyqtgraph"):
            with self.subTest(mode=mode):
                other, other_fallback = distribution_factory.create_distribution_plot_adapter(mode, None)
                self.assertEqual(type(other).__name__, "QPainterDistributionPlot")
                self.assertFalse(other_fallback)

    def test_create_result_canvas_uses_vispy_for_all_modes(self):
        self.assertFalse(hasattr(canvas_factory, "_create_pyqtgraph_result_canvas"))
        for mode in (CanvasMode.VISPY, "auto", "pyqtgraph", "unknown-backend"):
            with self.subTest(mode=mode):
                canvas, fallback = canvas_factory.create_result_canvas(mode, None)
                self.assertIsInstance(canvas, vispy_canvas.VispyCanvas)
                self.assertFalse(fallback)
                canvas.close()

    def test_create_result_canvas_vispy_failure_falls_back_to_qt_placeholder(self):
        with patch.object(
            canvas_factory,
            "_create_vispy_result_canvas",
            side_effect=RuntimeError("OpenGL unavailable"),
        ):
            canvas, fallback = canvas_factory.create_result_canvas(CanvasMode.VISPY, None)
        self.assertTrue(fallback)
        self.assertIsInstance(canvas, canvas_factory.ResultCanvasPlaceholder)
        self.assertIsInstance(canvas, QWidget)
        self.assertIs(canvas_factory.resolve_canvas_host_widget(canvas), canvas)
        self.assertEqual(canvas.detail_label.text(), "OpenGL unavailable")
        canvas.init_axes(2)
        canvas.set_nep_result_data(SimpleNamespace(datasets=[]))
        canvas.plot_nep_result()
        canvas.plot_current_point(1)
        canvas.set_search_highlight([0])
        canvas.apply_overlay_groups([0], [0])
        canvas.auto_range()
        canvas.close()

    def test_create_structure_plot_uses_vispy_for_all_modes(self):
        self.assertFalse(hasattr(canvas_factory, "_create_pyqtgraph_structure_plot"))

        sentinel = object()
        for mode in (CanvasMode.VISPY, "auto", "pyqtgraph", "unknown-backend"):
            with self.subTest(mode=mode):
                with patch.object(
                    canvas_factory, "_create_vispy_structure_plot", return_value=sentinel
                ) as create_vispy:
                    plot, fallback = canvas_factory.create_structure_plot(mode, None)
                create_vispy.assert_called_once_with(None)
                self.assertIs(plot, sentinel)
                self.assertFalse(fallback)

        plot, fallback = canvas_factory.create_structure_plot(CanvasMode.VISPY, None)
        self.assertIsInstance(plot, vispy_structure.StructurePlotWidget)
        self.assertFalse(fallback)
        plot.close()

    def test_create_structure_plot_vispy_failure_falls_back_to_qt_placeholder(self):
        import sys

        for mode in (CanvasMode.VISPY, "auto", "pyqtgraph"):
            with self.subTest(mode=mode):
                with patch.object(
                    canvas_factory,
                    "_create_vispy_structure_plot",
                    side_effect=RuntimeError("OpenGL unavailable"),
                ):
                    plot, fallback = canvas_factory.create_structure_plot(mode, None)

                self.assertTrue(fallback)
                self.assertIsInstance(plot, canvas_factory.StructurePlotPlaceholder)
                self.assertIsInstance(plot, QWidget)
                self.assertIs(canvas_factory.resolve_canvas_host_widget(plot), plot)
                self.assertFalse(canvas_factory.supports_structure_arrows(plot))
                self.assertEqual(plot.detail_label.text(), "OpenGL unavailable")
                self.assertNotIn("pyqtgraph", sys.modules)

                fake_structure = SimpleNamespace(formula="Fe2")
                plot.show_structure(fake_structure)
                self.assertIs(plot.structure, fake_structure)
                plot.set_show_bonds(True)
                self.assertTrue(plot.show_bond_flag)
                plot.set_projection(True)
                self.assertTrue(plot.ortho)
                plot.set_auto_view(True)
                self.assertTrue(plot.auto_view)
                plot.reset_camera_fit()
                plot.apply_style_from_config()
                plot.show_arrow("spin", 1.0, "viridis", "Spin")
                plot.clear_arrow()
                self.assertIsNone(plot.atom_index_at((10, 10)))
                plot.set_hover_atom(0)
                plot.close()

    def test_show_nep_widget_handles_structure_placeholder_without_crash(self):
        from NepTrainKit.ui.pages.show_nep import ShowNepWidget

        with patch.object(
            canvas_factory,
            "_create_vispy_structure_plot",
            side_effect=RuntimeError("no GL context"),
        ), patch("NepTrainKit.ui.pages.show_nep.MessageManager.send_warning_message"):
            viewer = ShowNepWidget(None)
        try:
            self.assertIsInstance(
                viewer.show_struct_widget, canvas_factory.StructurePlotPlaceholder
            )
            viewer.show_struct_widget.show_structure(SimpleNamespace(formula="Si"))
            viewer.show_struct_widget.apply_style_from_config()
        finally:
            viewer.close()
            viewer.deleteLater()

    def test_resolve_canvas_host_widget_prefers_native(self):
        plain = QWidget()
        self.assertIs(canvas_factory.resolve_canvas_host_widget(plain), plain)

        native = QWidget()
        wrapped = SimpleNamespace(native=native)
        self.assertIs(canvas_factory.resolve_canvas_host_widget(wrapped), native)

    def test_supports_structure_arrows_detects_runtime_methods(self):
        self.assertTrue(canvas_factory.supports_structure_arrows(_ArrowCapable()))
        self.assertFalse(canvas_factory.supports_structure_arrows(_ArrowMissing()))

    def test_unlabelled_mforce_uses_frame_and_prediction_in_vispy_canvas(self):
        predictions = np.arange(9, dtype=np.float32).reshape(3, 3)
        dataset = NepPlotData(
            np.column_stack([predictions, np.full_like(predictions, np.nan)]),
            group_list=[2, 1],
            title="mforce",
        )
        vispy = canvas_factory._create_vispy_result_canvas(None)
        x, y, groups = vispy._dataset_cache.arrays(dataset)
        np.testing.assert_array_equal(x, groups)
        np.testing.assert_array_equal(y, predictions.ravel())
        np.testing.assert_array_equal(groups, [0] * 6 + [1] * 3)
        positions = vispy._overlay_positions_for_indices(dataset, {1})
        np.testing.assert_array_equal(positions, np.column_stack([np.ones(3), predictions[2]]))

    def test_full_replot_clears_selection_through_notifying_data_api(self):
        canvas = canvas_factory._create_vispy_result_canvas(None)
        dataset = NepPlotData(
            np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]], dtype=np.float32),
            index_list=np.array([0, 1, 2], dtype=np.int32),
            title="descriptor",
        )
        dataset.show_rmse = False
        result_data = SimpleNamespace(
            datasets=[dataset],
            select_index={1},
            reject_index=set(),
            clear_selection=MagicMock(),
            clear_selection_history=MagicMock(),
        )
        canvas.init_axes(1)
        canvas.set_nep_result_data(result_data)
        canvas.plot_nep_result()
        # The status bar listens to the data API; a raw set.clear() skips it.
        result_data.clear_selection.assert_called_once_with()
        result_data.clear_selection_history.assert_not_called()

    def test_vispy_set_view_layout_single_axis_uses_nonzero_col_span(self):
        canvas = canvas_factory._create_vispy_result_canvas(None)
        plot = SimpleNamespace(_stretch=None, rmse_size=None)
        canvas.axes_list = [plot]
        canvas.current_axes = plot
        canvas.grid = SimpleNamespace(remove_widget=MagicMock(), add_widget=MagicMock())

        canvas.set_view_layout()

        canvas.grid.add_widget.assert_called_once_with(plot, row=0, col=0, row_span=7, col_span=1)

    def test_vispy_axis_labels_can_be_cleared_after_being_shown(self):
        canvas = canvas_factory._create_vispy_result_canvas(None)
        canvas.init_axes(1)
        plot = canvas.axes_list[0]
        plot.set_full_detail(True)

        plot.set_axis_labels("Reference energy (eV/atom)", "Predicted energy (eV/atom)")
        self.assertGreater(plot.xaxis.height_min, 0)
        plot.set_axis_labels(None, None)

        self.assertEqual(plot.xaxis.height_min, 0)
        self.assertEqual(plot.yaxis.width_min, 0)

    def test_vispy_init_axes_keeps_thumbnails_compact_until_selected(self):
        canvas = canvas_factory._create_vispy_result_canvas(None)

        canvas.init_axes(3)

        self.assertIsNotNone(canvas.axes_list[0].xaxis)
        self.assertIsNotNone(canvas.axes_list[1].xaxis)
        self.assertIsNotNone(canvas.axes_list[2].xaxis)
        self.assertTrue(canvas.axes_list[0].xaxis.visible)
        self.assertTrue(canvas.axes_list[0].yaxis.visible)
        self.assertFalse(canvas.axes_list[1].xaxis.visible)
        self.assertFalse(canvas.axes_list[1].yaxis.visible)
        self.assertFalse(canvas.axes_list[1].text.visible)
        self.assertEqual(
            type(canvas.axes_list[1].xaxis.axis.ticker).__name__,
            "_CompactAxisTicker",
        )
        self.assertNotEqual(
            type(canvas.axes_list[0].xaxis.axis.ticker).__name__,
            "_CompactAxisTicker",
        )

        canvas.set_current_axes(canvas.axes_list[2])
        canvas.set_view_layout()

        self.assertIsNotNone(canvas.axes_list[2].xaxis)
        self.assertTrue(canvas.axes_list[0].xaxis.visible)
        self.assertTrue(canvas.axes_list[0].yaxis.visible)
        self.assertTrue(canvas.axes_list[0].text.visible)
        self.assertFalse(canvas.axes_list[2].xaxis.visible)
        self.assertFalse(canvas.axes_list[2].yaxis.visible)
        self.assertFalse(canvas.axes_list[2].text.visible)

    def test_vispy_layout_switch_keeps_numeric_grid_stretch(self):
        canvas = canvas_factory._create_vispy_result_canvas(None)

        canvas.init_axes(3)
        canvas.grid._recreate_solver()
        canvas.set_current_axes(canvas.axes_list[1])
        canvas.grid._recreate_solver()

        for plot in canvas.axes_list:
            self.assertTrue(all(value is not None for value in plot.stretch))

    def test_vispy_compact_thumbnail_keeps_axes_and_diagonal(self):
        canvas = canvas_factory._create_vispy_result_canvas(None)

        canvas.init_axes(2)
        main_plot = canvas.axes_list[0]
        thumbnail = canvas.axes_list[1]
        main_plot.title = "energy"
        main_plot.scatter(
            np.array([0.0, 1.0], dtype=np.float32),
            np.array([0.0, 1.0], dtype=np.float32),
            np.array([0, 1], dtype=np.int32),
        )
        thumbnail.title = "energy"
        thumbnail.scatter(
            np.array([0.0, 1.0], dtype=np.float32),
            np.array([0.0, 1.0], dtype=np.float32),
            np.array([0, 1], dtype=np.int32),
        )

        self.assertIsNotNone(main_plot.xaxis)
        self.assertIsNotNone(thumbnail.xaxis)
        self.assertTrue(main_plot.xaxis.visible)
        self.assertFalse(thumbnail.xaxis.visible)
        self.assertFalse(thumbnail.yaxis.visible)
        self.assertFalse(thumbnail.text.visible)
        self.assertIsNotNone(thumbnail._diagonal)
        self.assertTrue(thumbnail._diagonal.visible)

        canvas.set_current_axes(thumbnail)
        canvas.set_view_layout()

        self.assertFalse(thumbnail.text.visible)
        self.assertTrue(main_plot.text.visible)

    def test_vispy_reused_parity_plot_hides_diagonal_for_descriptor(self):
        canvas = canvas_factory._create_vispy_result_canvas(None)
        canvas.init_axes(1)
        plot = canvas.axes_list[0]
        plot.title = "energy"
        plot.scatter(
            np.array([0.0, 1.0], dtype=np.float32),
            np.array([0.0, 1.0], dtype=np.float32),
            np.array([0, 1], dtype=np.int32),
        )
        self.assertTrue(plot._diagonal.visible)

        plot.parity_mode = False
        plot.title = "descriptor"
        plot.update_diagonal()

        self.assertFalse(plot._diagonal.visible)

    def test_vispy_empty_scatter_does_not_auto_range_from_missing_marker_data(self):
        canvas = canvas_factory._create_vispy_result_canvas(None)
        canvas.init_axes(1)
        plot = canvas.axes_list[0]

        plot.scatter(
            np.array([], dtype=np.float32),
            np.array([], dtype=np.float32),
            np.array([], dtype=np.int32),
        )

        self.assertEqual(plot._scatter_ranges[("full", "all")], ([0, 1], [0, 1]))

    def test_vispy_point_at_uses_cpu_pick_without_render(self):
        canvas = canvas_factory._create_vispy_result_canvas(None)
        canvas.init_axes(1)
        canvas.nep_result_data = object()
        plot = canvas.axes_list[0]
        plot.scatter(
            np.array([1.02, 3.0], dtype=np.float32),
            np.array([1.01, 3.0], dtype=np.float32),
            np.array([10, 20], dtype=np.int32),
        )

        def map_pos(_axes, pos):
            if pos == (16, 10):
                return 1.2, 1.0
            if pos == (10, 16):
                return 1.0, 1.2
            return 1.0, 1.0

        with patch.object(canvas, "_get_clicked_axes", return_value=plot), patch.object(
            canvas, "_canvas_to_data_pos", side_effect=map_pos
        ), patch.object(canvas, "render", side_effect=AssertionError("render should not be used")):
            self.assertEqual(canvas.point_at((10, 10)), 0)

    def test_vispy_structure_at_uses_full_dataset_not_rendered_sample(self):
        canvas = canvas_factory._create_vispy_result_canvas(None)
        canvas.init_axes(1)
        plot = canvas.axes_list[0]
        plot.scatter(
            np.array([1.02], dtype=np.float32),
            np.array([1.01], dtype=np.float32),
            np.array([10], dtype=np.int32),
        )
        dataset = SimpleNamespace(
            x=np.array([1.02, 2.02], dtype=np.float32),
            y=np.array([1.01, 2.01], dtype=np.float32),
            structure_index=np.array([10, 20], dtype=np.int32),
        )
        canvas.nep_result_data = SimpleNamespace(datasets=[dataset])

        def map_pos(_axes, pos):
            if pos == (16, 10):
                return 2.2, 2.0
            if pos == (10, 16):
                return 2.0, 2.2
            return 2.0, 2.0

        with patch.object(canvas, "_get_clicked_axes", return_value=plot), patch.object(
            canvas, "_canvas_to_data_pos", side_effect=map_pos
        ), patch.object(canvas, "render", side_effect=AssertionError("render should not be used")):
            self.assertEqual(canvas.point_at((10, 10)), 1)
            self.assertEqual(canvas.structure_at((10, 10)), 20)

    def test_vispy_polygon_selection_uses_full_dataset_not_rendered_sample(self):
        canvas = canvas_factory._create_vispy_result_canvas(None)
        canvas.init_axes(1)
        plot = canvas.axes_list[0]
        canvas.current_axes = plot
        plot.scatter(
            np.array([0.0], dtype=np.float32),
            np.array([0.0], dtype=np.float32),
            np.array([10], dtype=np.int32),
        )
        dataset = SimpleNamespace(
            x=np.array([0.0, 2.0, 3.0], dtype=np.float32),
            y=np.array([0.0, 2.0, 3.0], dtype=np.float32),
            structure_index=np.array([10, 20, 30], dtype=np.int32),
        )
        canvas.nep_result_data = SimpleNamespace(datasets=[dataset])
        canvas.select_index = MagicMock()

        canvas.select_point_from_polygon(
            np.array([[1.5, 1.5], [2.5, 1.5], [2.5, 2.5], [1.5, 2.5]], dtype=np.float32),
            False,
        )

        canvas.select_index.assert_called_once_with([20], False)

    def test_vispy_reuses_scatter_layer_when_dataset_version_is_unchanged(self):
        canvas = canvas_factory._create_vispy_result_canvas(None)
        canvas.init_axes(1)
        plot = canvas.axes_list[0]
        dataset = SimpleNamespace(
            title="energy",
            display_title="energy",
            parity_mode=True,
            x=np.arange(10, dtype=np.float32),
            y=np.arange(10, dtype=np.float32),
            structure_index=np.arange(10, dtype=np.int32),
            all_data=np.column_stack([np.arange(10, dtype=np.float32), np.arange(10, dtype=np.float32)]),
            x_cols=slice(1, None),
            y_cols=slice(None, 1),
            data=SimpleNamespace(
                version=0,
                num=10,
                all_data=np.column_stack([np.arange(10, dtype=np.float32), np.arange(10, dtype=np.float32)]),
                mask_array=np.ones(10, dtype=bool),
            ),
            group_array=SimpleNamespace(version=0, num=10, all_data=np.arange(10, dtype=np.int32)),
        )

        canvas._plot_dataset_on_axes(plot, dataset, True)
        scatter = plot._scatter_layers[canvas._dataset_layer_key(dataset)]

        with patch.object(scatter, "set_data", side_effect=AssertionError("scatter VBO should be reused")):
            canvas._plot_dataset_on_axes(plot, dataset, True)

    def test_vispy_reuse_path_does_not_recompute_plot_arrays(self):
        canvas = canvas_factory._create_vispy_result_canvas(None)
        canvas.init_axes(1)
        plot = canvas.axes_list[0]
        dataset = SimpleNamespace(
            title="energy",
            display_title="energy",
            parity_mode=True,
            x=np.arange(10, dtype=np.float32),
            y=np.arange(10, dtype=np.float32),
            structure_index=np.arange(10, dtype=np.int32),
            all_data=np.column_stack([np.arange(10, dtype=np.float32), np.arange(10, dtype=np.float32)]),
            x_cols=slice(1, None),
            y_cols=slice(None, 1),
            data=SimpleNamespace(
                version=0,
                num=10,
                all_data=np.column_stack([np.arange(10, dtype=np.float32), np.arange(10, dtype=np.float32)]),
                mask_array=np.ones(10, dtype=bool),
            ),
            group_array=SimpleNamespace(version=0, num=10, all_data=np.arange(10, dtype=np.int32)),
        )

        canvas._plot_dataset_on_axes(plot, dataset, True)

        with patch.object(canvas, "_full_plot_arrays", side_effect=AssertionError("plot arrays should be cached")):
            canvas._plot_dataset_on_axes(plot, dataset, True)

    def test_vispy_base_scatter_uses_fast_scatter(self):
        canvas = canvas_factory._create_vispy_result_canvas(None)
        canvas.init_axes(1)
        canvas.axes_list[0].scatter(
            np.array([0.0], dtype=np.float32),
            np.array([0.0], dtype=np.float32),
            np.array([0], dtype=np.int32),
        )

        self.assertEqual(type(canvas.axes_list[0]._scatter).__name__, "FastScatter")

    def test_fast_scatter_keeps_edge_color_when_face_is_transparent(self):
        from NepTrainKit.ui.canvas.vispy.fast_scatter import FastScatterVisual

        visual = FastScatterVisual()
        visual.set_data(
            np.array([[0.0, 0.0]], dtype=np.float32),
            face_color=(1.0, 1.0, 1.0, 0.0),
            edge_color=(0.0, 0.25, 0.75, 1.0),
            edge_width=0.8,
            antialias=1.25,
        )

        self.assertEqual(visual._face_color, (1.0, 1.0, 1.0, 0.0))
        self.assertEqual(visual._edge_color, (0.0, 0.25, 0.75, 1.0))
        self.assertEqual(visual._edge_width, 0.8)
        self.assertEqual(visual._antialias, 1.25)

    def test_vispy_base_scatter_uses_configured_antialias(self):
        plot = vispy_canvas.ViewBoxWidget("energy")
        plot.marker_antialias = 1.5

        plot.scatter(
            np.array([0.0], dtype=np.float32),
            np.array([0.0], dtype=np.float32),
            np.array([0], dtype=np.int32),
        )

        self.assertEqual(plot._scatter._antialias, 1.5)

    def test_vispy_active_mask_updates_index_buffer_without_reuploading_positions(self):
        canvas = canvas_factory._create_vispy_result_canvas(None)
        canvas.init_axes(1)
        plot = canvas.axes_list[0]
        all_data = np.column_stack([np.arange(6, dtype=np.float32), np.arange(6, dtype=np.float32)])
        dataset = SimpleNamespace(
            title="energy",
            display_title="energy",
            parity_mode=True,
            x=np.arange(6, dtype=np.float32),
            y=np.arange(6, dtype=np.float32),
            structure_index=np.arange(6, dtype=np.int32),
            all_data=all_data,
            x_cols=slice(1, None),
            y_cols=slice(None, 1),
            data=SimpleNamespace(version=0, num=6, all_data=all_data, mask_array=np.ones(6, dtype=bool)),
            group_array=SimpleNamespace(version=0, num=6, all_data=np.arange(6, dtype=np.int32)),
        )

        canvas._plot_dataset_on_axes(plot, dataset, True)
        scatter = plot._scatter_layers[canvas._dataset_layer_key(dataset)]
        dataset.data.mask_array = np.array([True, False, True, False, True, True], dtype=bool)
        dataset.data.version = 1
        dataset.data.num = 4
        dataset.group_array.version = 1
        dataset.group_array.num = 4

        with patch.object(scatter, "set_data", side_effect=AssertionError("positions should stay on GPU")), patch.object(
            scatter, "set_indices", wraps=scatter.set_indices
        ) as set_indices:
            canvas._plot_dataset_on_axes(plot, dataset, True)

        set_indices.assert_called_once()
        np.testing.assert_array_equal(set_indices.call_args.args[0], np.array([0, 2, 4, 5], dtype=np.uint32))

    def test_vispy_active_point_indices_repeat_force_components(self):
        canvas = canvas_factory._create_vispy_result_canvas(None)
        all_data = np.zeros((4, 6), dtype=np.float32)
        dataset = SimpleNamespace(
            all_data=all_data,
            data=SimpleNamespace(mask_array=np.array([True, False, True, False], dtype=bool)),
        )

        np.testing.assert_array_equal(
            canvas._active_point_indices(dataset),
            np.array([0, 1, 2, 6, 7, 8], dtype=np.uint32),
        )

    def test_vispy_plot_coord_version_reuploads_positions(self):
        canvas = canvas_factory._create_vispy_result_canvas(None)
        canvas.init_axes(1)
        plot = canvas.axes_list[0]
        all_data = np.column_stack([np.arange(4, dtype=np.float32), np.arange(4, dtype=np.float32)])
        dataset = SimpleNamespace(
            title="energy",
            display_title="energy",
            parity_mode=True,
            x=np.arange(4, dtype=np.float32),
            y=np.arange(4, dtype=np.float32),
            structure_index=np.arange(4, dtype=np.int32),
            all_data=all_data,
            x_cols=slice(1, None),
            y_cols=slice(None, 1),
            data=SimpleNamespace(version=0, num=4, all_data=all_data, mask_array=np.ones(4, dtype=bool)),
            group_array=SimpleNamespace(version=0, num=4, all_data=np.arange(4, dtype=np.int32)),
            _plot_coord_version=0,
        )

        canvas._plot_dataset_on_axes(plot, dataset, True)
        scatter = plot._scatter_layers[canvas._dataset_layer_key(dataset)]
        dataset.all_data[0, 1] = 100.0
        dataset._plot_coord_version = 1

        with patch.object(scatter, "set_data", wraps=scatter.set_data) as set_data:
            canvas._plot_dataset_on_axes(plot, dataset, True)

        set_data.assert_called_once()

    def test_vispy_preview_uses_image_and_main_reuses_dataset_layer(self):
        canvas = canvas_factory._create_vispy_result_canvas(None)
        canvas.init_axes(1)
        plot = canvas.axes_list[0]
        all_data = np.column_stack([np.arange(10, dtype=np.float32), np.arange(10, dtype=np.float32)])
        dataset = SimpleNamespace(
            title="energy",
            display_title="energy",
            parity_mode=True,
            x=np.arange(10, dtype=np.float32),
            y=np.arange(10, dtype=np.float32),
            structure_index=np.arange(10, dtype=np.int32),
            all_data=all_data,
            x_cols=slice(1, None),
            y_cols=slice(None, 1),
            data=SimpleNamespace(version=0, num=10, all_data=all_data, mask_array=np.ones(10, dtype=bool)),
            group_array=SimpleNamespace(version=0, num=10, all_data=np.arange(10, dtype=np.int32)),
        )

        canvas._plot_dataset_on_axes(plot, dataset, True)
        scatter = plot._scatter_layers[canvas._dataset_layer_key(dataset)]
        canvas._plot_dataset_on_axes(plot, dataset, False)
        self.assertIsNotNone(plot._preview_image)
        self.assertIsNone(plot._scatter)

        with patch.object(scatter, "set_data", side_effect=AssertionError("positions should stay on GPU")):
            canvas._plot_dataset_on_axes(plot, dataset, True)

    def test_vispy_preview_uses_pen_color_when_face_is_transparent(self):
        canvas = canvas_factory._create_vispy_result_canvas(None)
        canvas.init_axes(1)
        plot = canvas.axes_list[0]
        all_data = np.column_stack([np.linspace(0, 1, 10, dtype=np.float32), np.linspace(0, 1, 10, dtype=np.float32)])
        dataset = SimpleNamespace(
            title="energy",
            display_title="energy",
            parity_mode=True,
            show_rmse=False,
            x=all_data[:, 1],
            y=all_data[:, 0],
            structure_index=np.arange(10, dtype=np.int32),
            all_data=all_data,
            x_cols=slice(1, None),
            y_cols=slice(None, 1),
            data=SimpleNamespace(version=0, num=10, all_data=all_data, mask_array=np.ones(10, dtype=bool)),
            group_array=SimpleNamespace(
                version=0,
                num=10,
                all_data=np.arange(10, dtype=np.int32),
                now_data=np.arange(10, dtype=np.int32),
            ),
        )

        canvas._render_plot(plot, dataset, False)

        image = plot._preview_image._data
        visible = image[:, :, 3] > 0
        self.assertTrue(np.any(visible))
        self.assertGreater(np.max(image[:, :, 2][visible]), np.max(image[:, :, 0][visible]))

    def test_vispy_preview_reuses_cached_image_without_set_data(self):
        canvas = canvas_factory._create_vispy_result_canvas(None)
        canvas.init_axes(1)
        plot = canvas.axes_list[0]
        all_data = np.column_stack([np.linspace(0, 1, 10, dtype=np.float32), np.linspace(0, 1, 10, dtype=np.float32)])
        dataset = SimpleNamespace(
            title="energy",
            display_title="energy",
            parity_mode=True,
            show_rmse=False,
            x=all_data[:, 1],
            y=all_data[:, 0],
            structure_index=np.arange(10, dtype=np.int32),
            all_data=all_data,
            x_cols=slice(1, None),
            y_cols=slice(None, 1),
            data=SimpleNamespace(version=0, num=10, all_data=all_data, mask_array=np.ones(10, dtype=bool)),
            group_array=SimpleNamespace(
                version=0,
                num=10,
                all_data=np.arange(10, dtype=np.int32),
                now_data=np.arange(10, dtype=np.int32),
            ),
        )

        canvas._render_plot(plot, dataset, False)

        with patch.object(plot._preview_image, "set_data", side_effect=AssertionError("cached preview image should be reused")):
            canvas._render_plot(plot, dataset, False)

    def test_vispy_preview_sparse_points_survive_compact_sampling(self):
        cache = vispy_canvas.DatasetGpuCache()
        dataset = NepPlotData([[0, 0], [0.31, 0.7], [1, 1]], title="descriptor")
        image, _, _, counts = cache.preview(dataset, (0.18, 0.44, 0.66, 1.0), False)
        height, width = counts.shape
        sample_x = ((np.arange(64) + 0.5) * width / 64).astype(int)
        sample_y = ((np.arange(52) + 0.5) * height / 52).astype(int)
        for y, x in np.argwhere(counts):
            nearby_x = sample_x[np.abs(sample_x - x) <= 5]
            nearby_y = sample_y[np.abs(sample_y - y) <= 3]
            self.assertGreaterEqual(image[..., 3][np.ix_(nearby_y, nearby_x)].max(), 180)

        single = NepPlotData([[1.0, 1.0]], title="descriptor")
        _, x_range, y_range, _ = cache.preview(single, (0.18, 0.44, 0.66, 1.0), False)
        self.assertLess(x_range[0], 1.0)
        self.assertGreater(y_range[1], 1.0)

    def test_vispy_preview_does_not_compute_rmse(self):
        canvas = canvas_factory._create_vispy_result_canvas(None)
        canvas.init_axes(1)
        plot = canvas.axes_list[0]
        all_data = np.column_stack([np.linspace(0, 1, 10, dtype=np.float32), np.linspace(0, 1, 10, dtype=np.float32)])
        dataset = SimpleNamespace(
            title="force",
            display_title="force",
            parity_mode=True,
            show_rmse=True,
            get_formart_rmse=MagicMock(side_effect=AssertionError("preview should not compute RMSE")),
            x=all_data[:, 1],
            y=all_data[:, 0],
            structure_index=np.arange(10, dtype=np.int32),
            all_data=all_data,
            x_cols=slice(1, None),
            y_cols=slice(None, 1),
            data=SimpleNamespace(version=0, num=10, all_data=all_data, mask_array=np.ones(10, dtype=bool)),
            group_array=SimpleNamespace(
                version=0,
                num=10,
                all_data=np.arange(10, dtype=np.int32),
                now_data=np.arange(10, dtype=np.int32),
            ),
        )

        canvas._render_plot(plot, dataset, False)

    def test_vispy_preview_current_marker_is_scaled_down(self):
        canvas = canvas_factory._create_vispy_result_canvas(None)
        canvas.init_axes(2)
        main_plot = canvas.axes_list[0]
        preview_plot = canvas.axes_list[1]

        main_plot.set_current_point(np.array([0.0], dtype=np.float32), np.array([0.0], dtype=np.float32))
        preview_plot.set_current_point(np.array([0.0], dtype=np.float32), np.array([0.0], dtype=np.float32))

        self.assertLess(preview_plot.current_point._data["a_size"][0], main_plot.current_point._data["a_size"][0])

    def test_vispy_switch_view_box_swaps_dataset_mapping_without_layout_move(self):
        canvas = canvas_factory._create_vispy_result_canvas(None)
        canvas.init_axes(2)
        datasets = []
        for offset, title in enumerate(("energy", "force")):
            base = np.arange(4, dtype=np.float32) + offset * 100
            all_data = np.column_stack([base, base + 10])
            datasets.append(
                SimpleNamespace(
                    title=title,
                    display_title=title,
                    parity_mode=True,
                    show_rmse=False,
                    x=all_data[:, 1],
                    y=all_data[:, 0],
                    structure_index=np.arange(4, dtype=np.int32),
                    all_data=all_data,
                    x_cols=slice(1, None),
                    y_cols=slice(None, 1),
                    convert_index=lambda index: np.array([int(index)], dtype=np.int64),
                    is_visible=lambda array_index: np.asarray(array_index).size > 0,
                    data=SimpleNamespace(version=0, num=4, all_data=all_data, mask_array=np.ones(4, dtype=bool)),
                    group_array=SimpleNamespace(
                        version=0,
                        num=4,
                        all_data=np.arange(4, dtype=np.int32),
                        now_data=np.arange(4, dtype=np.int32),
                    ),
                )
            )
        canvas.nep_result_data = SimpleNamespace(datasets=datasets, select_index=set(), reject_index=set())
        canvas._ensure_plot_dataset_indices()
        canvas.plot_nep_result()
        canvas.plot_current_point(2)

        with patch.object(canvas, "_get_clicked_axes", return_value=canvas.axes_list[1]):
            canvas.switch_view_box(SimpleNamespace(pos=(10, 10)))

        self.assertIs(canvas.current_axes, canvas.axes_list[0])
        self.assertEqual(canvas._plot_dataset_indices, [1, 0])
        self.assertEqual(canvas.get_axes_dataset(canvas.axes_list[0]).title, "force")
        self.assertEqual(canvas.get_axes_dataset(canvas.axes_list[1]).title, "energy")
        self.assertIsNotNone(canvas.axes_list[1]._preview_image)
        np.testing.assert_allclose(canvas.axes_list[0].current_point._data["a_position"][:, :2], [[112.0, 102.0]])
        np.testing.assert_allclose(canvas.axes_list[1].current_point._data["a_position"][:, :2], [[12.0, 2.0]])

        canvas.plot_nep_result()

        np.testing.assert_allclose(canvas.axes_list[0].current_point._data["a_position"][:, :2], [[112.0, 102.0]])
        np.testing.assert_allclose(canvas.axes_list[1].current_point._data["a_position"][:, :2], [[12.0, 2.0]])

    def test_vispy_lasso_overlay_avoids_scene_line_redraw_in_off_mode(self):
        canvas = canvas_factory._create_vispy_result_canvas(None)
        canvas.init_axes(1)
        canvas.current_axes = canvas.axes_list[0]
        canvas.draw_mode = True

        class Transform:
            def map(self, pos):
                return float(pos[0]), float(pos[1]), 0.0, 1.0

        press = SimpleNamespace(button=1, pos=(10, 10))
        move_1 = SimpleNamespace(button=1, pos=(20, 20))
        move_2 = SimpleNamespace(button=1, pos=(30, 20))
        release = SimpleNamespace(button=1, pos=(30, 10))
        with patch.object(canvas.scene, "node_transform", return_value=Transform()), patch.object(
            canvas.current_axes.view, "add", side_effect=AssertionError("lasso should not enter VisPy scene")
        ), patch.object(canvas._lasso_overlay, "setGeometry", side_effect=AssertionError("lasso geometry should be stable")), patch.object(
            canvas._lasso_overlay, "show", side_effect=AssertionError("lasso overlay should stay mounted")
        ), patch.object(canvas._lasso_overlay, "hide", side_effect=AssertionError("lasso overlay should stay mounted")), patch.object(
            canvas._lasso_overlay, "raise_", side_effect=AssertionError("lasso overlay should not change stacking during drag")
        ), patch.object(canvas, "select_point_from_polygon") as select_polygon:
            canvas.on_mouse_press(press)
            canvas.on_mouse_move(move_1)
            canvas.on_mouse_move(move_2)
            canvas.on_mouse_release(release)

        select_polygon.assert_called_once()
        self.assertFalse(canvas._lasso_overlay.isHidden())
        self.assertEqual(canvas._lasso_overlay._points, [])

    def test_vispy_update_scatter_color_uses_overlay_position_cache(self):
        canvas = canvas_factory._create_vispy_result_canvas(None)
        canvas.init_axes(1)
        plot = canvas.axes_list[0]
        x = np.arange(6, dtype=np.float32)
        y = x + 1
        structure_index = np.array([0, 0, 1, 1, 2, 2], dtype=np.int32)
        dataset = SimpleNamespace(
            title="energy",
            x=x,
            y=y,
            structure_index=structure_index,
        )
        canvas.nep_result_data = SimpleNamespace(datasets=[dataset], select_index=set())
        plot.scatter(x, y, structure_index)

        with patch("NepTrainKit.ui.canvas.vispy.canvas.np.isin", side_effect=AssertionError("np.isin should not be used")):
            canvas.update_scatter_color([1], Brushes.Selected)

        overlay = plot._overlays["selected"].positions
        np.testing.assert_array_equal(overlay[:, :2], np.array([[2.0, 3.0], [3.0, 4.0]], dtype=np.float32))

    def test_vispy_search_highlight_replaces_and_coexists_with_selection(self):
        canvas = canvas_factory._create_vispy_result_canvas(None)
        canvas.init_axes(1)
        plot = canvas.axes_list[0]
        dataset = SimpleNamespace(
            title="energy",
            x=np.array([0.0, 1.0, 2.0], dtype=np.float32),
            y=np.array([1.0, 2.0, 3.0], dtype=np.float32),
            structure_index=np.array([0, 1, 2], dtype=np.int32),
        )
        canvas.nep_result_data = SimpleNamespace(datasets=[dataset], select_index={2}, reject_index=set())
        plot.scatter(dataset.x, dataset.y, dataset.structure_index)

        canvas.set_search_highlight([0, 1])
        canvas.set_search_highlight([2])
        canvas.rebuild_selection_display()

        self.assertEqual(canvas._show_by_plot[plot], {2})
        self.assertEqual(canvas._selected_by_plot[plot], {2})
        canvas.clear_search_highlight()
        self.assertEqual(canvas._show_by_plot[plot], set())

    def test_vispy_inverse_select_from_empty_refreshes_selected_overlay(self):
        canvas = canvas_factory._create_vispy_result_canvas(None)
        canvas.init_axes(1)
        plot = canvas.axes_list[0]
        x = np.array([0.0, 1.0, 2.0], dtype=np.float32)
        y = x + 1.0
        structure_index = np.array([0, 1, 2], dtype=np.int32)
        dataset = SimpleNamespace(
            title="energy",
            x=x,
            y=y,
            structure_index=structure_index,
        )
        canvas.nep_result_data = _InverseSelectionData([dataset])
        plot.scatter(x, y, structure_index)

        canvas.inverse_select()

        self.assertEqual(canvas.nep_result_data.select_index, {0, 1, 2})
        self.assertEqual(canvas._selected_by_plot[plot], {0, 1, 2})
        overlay = plot._overlays["selected"].positions
        np.testing.assert_array_equal(overlay[:, :2], np.column_stack([x, y]).astype(np.float32))

    def test_vispy_reject_highlight_uses_overlay_position_cache(self):
        canvas = canvas_factory._create_vispy_result_canvas(None)
        canvas.init_axes(1)
        plot = canvas.axes_list[0]
        x = np.arange(6, dtype=np.float32)
        y = x + 1
        structure_index = np.array([0, 0, 1, 1, 2, 2], dtype=np.int32)
        dataset = SimpleNamespace(
            title="energy",
            x=x,
            y=y,
            structure_index=structure_index,
        )
        canvas.nep_result_data = SimpleNamespace(datasets=[dataset], select_index=set())
        plot.scatter(x, y, structure_index)

        with patch("NepTrainKit.ui.canvas.vispy.canvas.np.isin", side_effect=AssertionError("np.isin should not be used")):
            canvas.set_reject_highlight([1], True)

        overlay = plot._overlays["reject"]._data["a_position"]
        np.testing.assert_array_equal(overlay[:, :2], np.array([[2.0, 3.0], [3.0, 4.0]], dtype=np.float32))

    def test_vispy_plot_nep_result_prewarms_overlay_position_cache(self):
        canvas = canvas_factory._create_vispy_result_canvas(None)
        canvas.init_axes(1)
        dataset = NepPlotData(
            np.array(
                [
                    [0.0, 0.1],
                    [1.0, 1.1],
                    [2.0, 2.1],
                    [3.0, 3.1],
                ],
                dtype=np.float32,
            ),
            index_list=np.arange(4, dtype=np.int32),
            title="energy",
        )
        dataset.show_rmse = False
        dataset.x_label = "x"
        dataset.y_label = "y"
        canvas.nep_result_data = SimpleNamespace(datasets=[dataset], select_index=set(), reject_index=set())

        canvas.plot_nep_result()

        signature = canvas._overlay_cache_signature(dataset)
        self.assertIn(signature, canvas._overlay_position_cache)
        self.assertIn("selected", canvas.axes_list[0]._overlays)
        self.assertFalse(canvas.axes_list[0]._overlays["selected"].visible)

    def test_vispy_overlay_cache_handles_atom_level_mforce_components(self):
        canvas = canvas_factory._create_vispy_result_canvas(None)
        row_groups = np.array([0, 0, 1, 2, 2, 2], dtype=np.int32)
        cols = 3
        x = np.arange(row_groups.size * cols, dtype=np.float32)
        y = x + 100
        dataset = SimpleNamespace(
            title="mforce",
            x=x,
            y=y,
            cols=cols,
            group_array=SimpleNamespace(now_data=row_groups, all_data=row_groups),
        )

        pos = canvas._overlay_positions_for_indices(dataset, {2})

        expected_x = np.arange(9, 18, dtype=np.float32)
        np.testing.assert_array_equal(pos[:, 0], expected_x)
        np.testing.assert_array_equal(pos[:, 1], expected_x + 100)

    def test_vispy_overlay_positions_dense_selection_excludes_missing_structures(self):
        canvas = canvas_factory._create_vispy_result_canvas(None)
        row_groups = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4], dtype=np.int32)
        x = np.arange(row_groups.size, dtype=np.float32)
        y = x + 100
        dataset = SimpleNamespace(
            title="energy",
            x=x,
            y=y,
            structure_index=row_groups,
        )

        pos = canvas._overlay_positions_for_indices(dataset, {0, 1, 3, 4})

        np.testing.assert_array_equal(pos[:, 0], np.array([0, 1, 2, 3, 6, 7, 8, 9], dtype=np.float32))
        np.testing.assert_array_equal(pos[:, 1], np.array([100, 101, 102, 103, 106, 107, 108, 109], dtype=np.float32))

    def test_vispy_preview_dense_overlay_uses_image_layer(self):
        canvas = canvas_factory._create_vispy_result_canvas(None)

        class PreviewPlot:
            pass

        plot = PreviewPlot()
        plot._scatter = None
        plot._preview_image = object()
        # The two rightmost points share part of the enlarged marker footprint.
        values = np.array([*range(9), 8.04], dtype=np.float64)
        dataset = NepPlotData(np.column_stack((values, values)), title="force")
        base, x_range, y_range, counts = canvas._dataset_cache.preview(
            dataset, (0.0, 0.0, 1.0, 1.0), True
        )
        plot._preview_image_source = base
        plot._preview_image_range = (x_range, y_range)
        plot._preview_counts = counts
        plot._full_detail = False
        plot.convert_color = MagicMock(return_value=(1.0, 0.0, 0.0, 1.0))
        plot.set_overlay_image = MagicMock()
        plot.set_overlay_positions = MagicMock()

        canvas.axes_list = [plot]
        canvas.nep_result_data = SimpleNamespace(select_index=set(range(9)), reject_index=set())
        with patch.object(canvas, "get_axes_dataset", return_value=dataset):
            canvas.update_scatter_color(range(9))

        plot.set_overlay_image.assert_called_once()
        plot.set_overlay_positions.assert_not_called()
        image = plot.set_overlay_image.call_args.args[1]
        pixels = canvas._dataset_cache.preview_pixels(values[:9], values[:9], x_range, y_range)
        selected_counts = np.bincount(pixels, minlength=counts.size).reshape(counts.shape)
        np.testing.assert_array_equal(image[..., 3], canvas._dataset_cache.preview_alpha(selected_counts, 1.0))
        self.assertLess(np.count_nonzero(image[..., 3]), np.count_nonzero(base[..., 3]))

    def test_vispy_overlay_cache_signature_reuses_nep_plotdata_properties(self):
        canvas = canvas_factory._create_vispy_result_canvas(None)
        rows = np.arange(24, dtype=np.float32).reshape(4, 6)
        dataset = NepPlotData(rows, group_list=np.array([1, 2, 1], dtype=np.int32), title="force")

        signature_1 = canvas._overlay_cache_signature(dataset)
        signature_2 = canvas._overlay_cache_signature(dataset)
        lookup_1 = canvas._overlay_position_lookup(dataset)
        lookup_2 = canvas._overlay_position_lookup(dataset)

        self.assertEqual(signature_1, signature_2)
        self.assertIs(lookup_1, lookup_2)

    def test_vispy_polygon_selection_prefilters_candidates_by_bounds(self):
        canvas = canvas_factory._create_vispy_result_canvas(None)
        canvas.init_axes(1)
        canvas.current_axes = canvas.axes_list[0]
        x = np.array([0.0, 0.2, 0.8, 5.0, 6.0], dtype=np.float32)
        y = np.array([0.0, 0.2, 0.8, 5.0, 6.0], dtype=np.float32)
        structure_index = np.arange(5, dtype=np.int32)
        dataset = SimpleNamespace(x=x, y=y, structure_index=structure_index)
        canvas.nep_result_data = SimpleNamespace(datasets=[dataset], select_index=set())
        polygon = np.array([[-0.1, -0.1], [1.0, -0.1], [1.0, 1.0], [-0.1, 1.0]], dtype=np.float32)

        def inside(points, _polygon):
            self.assertEqual(points.shape[0], 3)
            return np.array([True, False, True])

        with patch.object(canvas, "is_point_in_polygon", side_effect=inside), patch.object(canvas, "select_index") as select_index:
            canvas.select_point_from_polygon(polygon, False)

        select_index.assert_called_once_with([0, 2], False)

    def test_vispy_structure_plot_reuses_static_visuals(self):
        plot = canvas_factory._create_vispy_structure_plot(None)
        structure_1 = SimpleNamespace(
            numbers=np.array([26, 26, 26], dtype=np.int32),
            positions=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32),
            cell=np.eye(3, dtype=np.float32) * 3.0,
            atomic_properties={},
            get_bad_bond_pairs=MagicMock(return_value=[]),
            get_bond_pairs=MagicMock(return_value=[]),
        )
        structure_2 = SimpleNamespace(
            numbers=np.array([26, 26, 26], dtype=np.int32),
            positions=np.array([[0.1, 0.0, 0.0], [1.1, 0.0, 0.0], [0.0, 1.1, 0.0]], dtype=np.float32),
            cell=np.eye(3, dtype=np.float32) * 3.0,
            atomic_properties={},
            get_bad_bond_pairs=MagicMock(return_value=[]),
            get_bond_pairs=MagicMock(return_value=[]),
        )

        plot.show_structure(structure_1)
        atom_mesh = plot._atom_mesh
        atom_meshdata = plot._atom_meshdata
        expected_fe_color = np.asarray(
            vispy_structure.Color(vispy_structure.table_info["26"]["color"]).rgba,
            dtype=np.float32,
        )
        np.testing.assert_allclose(
            plot._atom_colors_by_atom,
            np.tile(expected_fe_color, (3, 1)),
            atol=1.0e-6,
        )
        np.testing.assert_allclose(
            plot._atom_sizes,
            np.full(
                3,
                vispy_structure.table_info["26"]["radii"] / 150,
                dtype=np.float32,
            ),
        )
        expected_normals = np.tile(
            plot.sphere_meshdata.get_vertex_normals(),
            (len(structure_1.numbers), 1),
        )
        np.testing.assert_allclose(
            atom_meshdata.get_vertex_normals(),
            expected_normals,
            atol=1.0e-6,
        )
        lattice_item = plot.lattice_item
        axes = plot.axes

        plot.show_structure(structure_2)

        self.assertIs(plot._atom_mesh, atom_mesh)
        self.assertIs(plot._atom_meshdata, atom_meshdata)
        self.assertIs(plot.lattice_item, lattice_item)
        self.assertIs(plot.axes, axes)
        plot.close()

    def test_canvas_factories_fall_back_before_vispy_when_gl_probe_fails(self):
        from NepTrainKit.ui.canvas import gl_probe

        failed_probe = gl_probe.GLProbeResult(
            available=False,
            version="1.1.0",
            renderer="GDI Generic",
            is_software=True,
            fbo_ok=False,
            reason="OpenGL version 1.1 is below required 2.1.",
        )
        with (
            patch.object(gl_probe, "probe_opengl", return_value=failed_probe),
            patch.object(
                canvas_factory,
                "_create_vispy_result_canvas",
                side_effect=AssertionError("must not create VispyCanvas when GL probe fails"),
            ),
            patch.object(
                canvas_factory,
                "_create_vispy_structure_plot",
                side_effect=AssertionError("must not create StructurePlotWidget when GL probe fails"),
            ),
        ):
            result_canvas, result_fallback = canvas_factory.create_result_canvas(CanvasMode.VISPY, None)
            struct_plot, struct_fallback = canvas_factory.create_structure_plot(CanvasMode.VISPY, None)

        try:
            self.assertTrue(result_fallback)
            self.assertIsInstance(result_canvas, canvas_factory.ResultCanvasPlaceholder)
            self.assertEqual(result_canvas.detail_label.text(), failed_probe.reason)
            self.assertTrue(struct_fallback)
            self.assertIsInstance(struct_plot, canvas_factory.StructurePlotPlaceholder)
            self.assertEqual(struct_plot.detail_label.text(), failed_probe.reason)
        finally:
            result_canvas.close()
            struct_plot.close()

    def test_vispy_structure_plot_handles_zero_cell_without_nans(self):
        plot = canvas_factory._create_vispy_structure_plot(None)
        try:
            molecule = SimpleNamespace(
                numbers=np.array([6, 1], dtype=np.int32),
                positions=np.array([[0.0, 0.0, 0.0], [1.1, 0.0, 0.0]], dtype=np.float32),
                cell=np.zeros((3, 3), dtype=np.float32),
                atomic_properties={},
                get_bad_bond_pairs=MagicMock(return_value=[]),
                get_bond_pairs=MagicMock(return_value=[]),
            )
            plot.show_structure(molecule)
            self.assertIsNotNone(plot.axes)
            for axis_dir, expected in zip(plot.axes.directions, np.eye(3)):
                self.assertTrue(np.all(np.isfinite(axis_dir)))
                np.testing.assert_allclose(axis_dir, expected, atol=1e-7)

            slab = SimpleNamespace(
                numbers=np.array([6, 1], dtype=np.int32),
                positions=np.array([[0.0, 0.0, 0.0], [1.1, 0.0, 0.0]], dtype=np.float32),
                cell=np.array([[5.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32),
                atomic_properties={},
                get_bad_bond_pairs=MagicMock(return_value=[]),
                get_bond_pairs=MagicMock(return_value=[]),
            )
            plot.show_lattice(slab)
            for axis_dir, expected in zip(plot.axes.directions, np.eye(3)):
                self.assertTrue(np.all(np.isfinite(axis_dir)))
                np.testing.assert_allclose(axis_dir, expected, atol=1e-7)
        finally:
            plot.close()

    def test_vispy_structure_plot_vectorized_bonds_and_batched_halos(self):
        plot = canvas_factory._create_vispy_structure_plot(None)
        try:
            n_atoms = 40
            positions = np.column_stack(
                [
                    np.arange(n_atoms, dtype=np.float32) * 1.5,
                    np.zeros(n_atoms, dtype=np.float32),
                    (np.arange(n_atoms, dtype=np.float32) % 2) * 1.5,
                ]
            )
            # Include a vertical bond and a coincident-atom degenerate pair.
            positions[3] = positions[2] + np.array([0.0, 0.0, 2.0], dtype=np.float32)
            positions[5] = positions[4]
            bond_pairs = [(0, 1), (2, 3), (4, 5), (6, 7)]
            bad_pairs = [(i, i + 1) for i in range(0, 30, 2)]

            structure = SimpleNamespace(
                numbers=np.full(n_atoms, 26, dtype=np.int32),
                positions=positions,
                cell=np.eye(3, dtype=np.float32) * 20.0,
                atomic_properties={},
                get_bad_bond_pairs=MagicMock(return_value=bad_pairs),
                get_bond_pairs=MagicMock(return_value=bond_pairs),
            )
            plot.show_bond_flag = True
            plot.scale_factor = 0.6
            plot.show_structure(structure)

            # Bonds are merged into a single mesh with precomputed finite normals.
            self.assertEqual(len(plot.bond_items), 1)
            self.assertIsInstance(plot._bond_meshdata, vispy_structure._ReusableSphereMeshData)
            bond_verts = plot._bond_meshdata.get_vertices()
            bond_norms = plot._bond_meshdata.get_vertex_normals()
            self.assertTrue(np.all(np.isfinite(bond_verts)))
            self.assertTrue(np.all(np.isfinite(bond_norms)))
            # 3 valid bonds (pair (4, 5) is coincident) * 2 halves * base vertex count.
            base_cyl_verts = plot.cylinder_meshdata.get_vertices().shape[0]
            self.assertEqual(bond_verts.shape[0], 3 * 2 * base_cyl_verts)

            # Short-contact halos are batched into a single _ReusableSphereMeshData mesh.
            self.assertIsNotNone(plot._highlight_halo_mesh)
            self.assertIsInstance(
                plot._highlight_halo_meshdata, vispy_structure._ReusableSphereMeshData
            )
            sphere_verts = plot.sphere_meshdata.get_vertices().shape[0]
            self.assertEqual(
                plot._highlight_halo_meshdata.get_vertices().shape[0],
                30 * sphere_verts,
            )
            scene_children_many = len(plot.view.scene.children)

            # Highlighting fewer atoms reuses the single halo mesh node.
            halo_mesh_ref = plot._highlight_halo_mesh
            with patch.object(plot, "update", wraps=plot.update) as update_many:
                plot.highlight_atoms(range(30), replace=True)
                calls_many = update_many.call_count
            with patch.object(plot, "update", wraps=plot.update) as update_two:
                plot.highlight_atoms([0, 1], replace=True)
                calls_two = update_two.call_count

            self.assertIs(plot._highlight_halo_mesh, halo_mesh_ref)
            self.assertEqual(len(plot.view.scene.children), scene_children_many)
            self.assertEqual(calls_many, calls_two)

            plot.reset_atom(0)
            plot.reset_atom(1)
            self.assertIsNone(plot._highlight_halo_mesh)
            self.assertEqual(plot._highlighted_atoms, set())
        finally:
            plot.close()
