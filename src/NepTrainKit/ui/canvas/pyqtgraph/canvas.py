"""PyQtGraph-based canvas widgets for interactive structure exploration.
"""

from functools import partial

import numpy as np

from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QFont
from pyqtgraph import GraphicsLayoutWidget, ScatterPlotItem, PlotItem, ViewBox, TextItem

from NepTrainKit.utils import timeit
from NepTrainKit.ui.plot_style import Brushes, Pens, mkPen
from NepTrainKit.config import Config
from NepTrainKit import palette
from ..base.canvas import CanvasLayoutBase, dataset_axis_labels
from NepTrainKit.core.io import NepTrainResultData
from NepTrainKit.core.io.base import plot_x_coordinates


class MyPlotItem(PlotItem):
    """Plot item that bundles scatter data, annotations, and current-point markers.
    """

    def __init__(self, **kwargs):
        """Initialise the plot item with scatter, annotation, and current-point handles.
        
        Parameters
        ----------
        **kwargs : dict
            Keyword arguments forwarded to :class:`pyqtgraph.PlotItem`.
        """
        super().__init__(**kwargs)
        self.disableAutoRange()

        self._scatter = ScatterPlotItem()
        self.addItem(self._scatter)

        self.showGrid(x=True, y=True, alpha=0.08)
        self.text = TextItem(color=palette.PLOT_TITLE)
        for name in ("bottom", "left"):
            axis = self.getAxis(name)
            axis.setPen(palette.PLOT_AXIS)
            axis.setTextPen(palette.PLOT_AXIS)

        self.addItem(self.text)

        self.current_point = ScatterPlotItem()
        self.current_point.setZValue(100)
        self.search_highlight = ScatterPlotItem()
        self.search_highlight.setZValue(80)
        self.addItem(self.search_highlight)
        self.parity_mode = True
        self._overlay_base_brush = None
        if "title" in kwargs:
            self.setTitle(kwargs["title"])

    def setTitle(self, title=None, **args):  # noqa: N802 - pyqtgraph API
        """Render titles with the shared plot palette unless overridden."""
        if title is not None:
            args.setdefault("color", palette.PLOT_TITLE)
            args.setdefault("size", "10pt")
            args.setdefault("bold", True)
        super().setTitle(title, **args)

    def scatter(self, *args, **kargs):
        """Update the underlying scatter plot data.
        
        Parameters
        ----------
        *args : tuple
            Positional arguments forwarded to :meth:`pyqtgraph.ScatterPlotItem.setData`.
        **kargs : dict
            Keyword arguments forwarded to :meth:`pyqtgraph.ScatterPlotItem.setData`.
        """
        self._scatter.setData(*args, **kargs)

    def set_current_point(self, x, y):
        """Display a highlighted marker for the active structure.
        
        Parameters
        ----------
        x : array-like
            X coordinates of the marker.
        y : array-like
            Y coordinates of the marker.
        """
        if np.size(x) > 1:
            # Per-atom plots (force) mark every atom of the structure: solid
            # dots at data-point size stay readable where rings would pile up
            # into a dark band.
            marker_size = Config.getint("widget", "pg_marker_size", 7) or 7
            self.current_point.setData(x, y, brush=QBrush(Pens.Current.color()),
                                       pen=mkPen(None), symbol='o', size=marker_size + 1)
        else:
            current_size = Config.getint("plot", "current_marker_size", 20) or 20
            # Hollow ring: keeps the point underneath visible.
            self.current_point.setData(x, y, brush=QBrush(Qt.BrushStyle.NoBrush),
                                       pen=Pens.Current, symbol='o', size=current_size)
        if self.current_point not in self.items:
            self.addItem(self.current_point)

    def set_search_highlight(self, x, y):
        """Draw a hollow halo without replacing base or selection brushes."""
        marker_size = Config.getint("widget", "pg_marker_size", 7) or 7
        self.search_highlight.setData(
            x,
            y,
            brush=QBrush(Qt.BrushStyle.NoBrush),
            pen=mkPen(color=Brushes.Show.color(), width=1.8),
            symbol="o",
            size=marker_size + 4,
        )

    def add_diagonal(self):
        """Draw a unit diagonal line used for parity-style plots.
        """
        self.addLine(angle=45, pos=(0.5, 0.5), pen=Pens.Line)

    def set_compact_axes(self, compact: bool) -> None:
        """Show only major tick labels when this plot is a small preview."""
        self._compact_axes = bool(compact)
        max_text_level = 0 if compact else 2
        for name in ("bottom", "left"):
            axis = self.getAxis(name)
            axis.setStyle(maxTextLevel=max_text_level)
            # Axis titles belong to the large plot only, as in the VisPy view.
            axis.showLabel(not compact and bool(axis.labelText))

    def item_clicked(self, scatter_item, items, event):
        """Emit the selected structure index when a scatter point is clicked.
        
        Parameters
        ----------
        scatter_item : ScatterPlotItem
            Item that produced the signal.
        items : Sequence
            Collection of clicked point handles.
        event : Any
            Mouse event provided by PyQtGraph.
        """
        if items.any():
            item = items[0]

            self.structureIndexChanged.emit(item.data())

    @property
    def title(self):
        """Get the current axes title.
        
        Returns
        -------
        str
            Active title text.
        """
        return self.titleLabel.text

    @title.setter
    def title(self, t):
        """Set the axes title and keep auxiliary overlays in sync.
        
        Parameters
        ----------
        t : str
            New title text.
        """
        if t == self.title:
            return
        self.setTitle(t)
        if self.parity_mode and t != "descriptor":
            self.add_diagonal()

    @property
    def rmse_size(self):
        """Get the font size used for RMSE annotations.
        
        Returns
        -------
        int
            Point size of the RMSE text label.
        """
        return self.text.textItem.font().pointSize()
    @rmse_size.setter
    def rmse_size(self,size):
        """Set the font size used for RMSE annotations.
        
        Parameters
        ----------
        size : int
            Point size applied to the RMSE label.
        """
        font = QFont()
        font.setPointSize(size)
        self.text.setFont(font)
class CombinedMeta(type(CanvasLayoutBase), type(GraphicsLayoutWidget)):
    """Metaclass bridging ``CanvasLayoutBase`` with ``GraphicsLayoutWidget``.
    """
    pass


class PyqtgraphCanvas(CanvasLayoutBase, GraphicsLayoutWidget, metaclass=CombinedMeta):
    """Canvas implementation backed by :class:`pyqtgraph.GraphicsLayoutWidget`.
    """

    def __init__(self, *args, **kwargs):
        """Initialise the layout widget and shared canvas state.
        
        Parameters
        ----------
        *args : tuple
            Positional arguments forwarded to :class:`pyqtgraph.GraphicsLayoutWidget`.
        **kwargs : dict
            Keyword arguments forwarded to :class:`pyqtgraph.GraphicsLayoutWidget`.
        """
        GraphicsLayoutWidget.__init__(self, *args, **kwargs)
        self.setBackground(palette.SURFACE)

        CanvasLayoutBase.__init__(self)
        self.nep_result_data = None

    def set_nep_result_data(self, dataset):
        """Attach a NepTrain result dataset to the canvas.
        
        Parameters
        ----------
        dataset : NepTrainResultData
            Dataset used for plotting and interaction.
        """
        self.nep_result_data: NepTrainResultData = dataset

    def clear_axes(self):
        """Remove all axes from the layout and the cached axis list.
        """
        self.clear()

        super().clear_axes()

    def init_axes(self, axes_num):
        """Create the requested number of axes.
        
        Parameters
        ----------
        axes_num : int
            Number of subplots to allocate.
        """
        self.clear_axes()

        for r in range(axes_num):
            plot = MyPlotItem(title="")
            self.addItem(plot)
            plot.getViewBox().mouseDoubleClickEvent = partial(self.view_on_double_clicked, plot=plot)
            plot.getViewBox().setMouseEnabled(False, False)
            self.axes_list.append(plot)

            plot._scatter.sigClicked.connect(self.item_clicked)

        self.set_view_layout()

    def view_on_double_clicked(self, event, plot):
        """Focus an axes when the user double-clicks it.
        
        Parameters
        ----------
        event : QMouseEvent
            Double-click event provided by PyQtGraph.
        plot : MyPlotItem
            Plot item that should become active.
        """
        self.set_current_axes(plot)

    def set_view_layout(self):
        """Arrange axes so the active plot spans the first row and others share the second.
        """
        if len(self.axes_list) == 0:
            return
        if self.current_axes not in self.axes_list:
            self.set_current_axes(self.axes_list[0])
            return

        self.ci.clear()
        # Place the remaining plots on the second row.
        other_plots = [p for p in self.axes_list if p != self.current_axes]
        if not other_plots:
            self.addItem(self.current_axes, row=0, col=0, colspan=1)
            self.current_axes.rmse_size = 12
            if hasattr(self.current_axes, "set_compact_axes"):
                self.current_axes.set_compact_axes(False)
            self.ci.layout.setRowStretchFactor(0, 1)
            return

        self.addItem(self.current_axes, row=0, col=0, colspan=4)
        self.current_axes.rmse_size = 12
        if hasattr(self.current_axes, "set_compact_axes"):
            self.current_axes.set_compact_axes(False)
        for i, other_plot in enumerate(other_plots):
            self.addItem(other_plot, row=1, col=i)
            other_plot.rmse_size = 6
            if hasattr(other_plot, "set_compact_axes"):
                other_plot.set_compact_axes(True)

        for row, factor in enumerate([3, 1]):
            self.ci.layout.setRowStretchFactor(row, factor)

    @timeit
    def plot_nep_result(self, preserve_selection=False):
        """Render all dataset scatter plots and their annotations.
        
        Notes
        -----
        Invoked after data mutations (delete, undo, reload) to refresh the canvas.
        """
        if not preserve_selection:
            # Go through the data API so selection-count listeners are notified.
            clear_selection = getattr(self.nep_result_data, "clear_selection", None)
            if clear_selection is not None:
                clear_selection()
            else:
                self.nep_result_data.select_index.clear()
                clear_selection_history = getattr(self.nep_result_data, "clear_selection_history", None)
                if clear_selection_history is not None:
                    clear_selection_history()

        for index, _dataset in enumerate(self.nep_result_data.datasets):
            plot = self.axes_list[index]
            prediction_only = getattr(_dataset, "prediction_only", False)
            plot.parity_mode = bool(getattr(_dataset, "parity_mode", _dataset.title != "descriptor"))
            plot.title = _dataset.title
            display_title = str(getattr(_dataset, "display_title", _dataset.title) or _dataset.title)
            if display_title != plot.title:
                plot.setTitle(display_title)
            pg_size = Config.getint("widget", "pg_marker_size", 7) or 7
            plot.scatter(
                _dataset.x,
                _dataset.y,
                data=_dataset.structure_index,
                brush=getattr(_dataset, "base_brush", Brushes.get(_dataset.title.upper())),
                pen=getattr(_dataset, "base_pen", Pens.get(_dataset.title.upper())),
                symbol='o',
                size=pg_size,
            )
            base_brush = getattr(_dataset, "base_brush", Brushes.get(_dataset.title.upper()))
            scatter_data = getattr(plot._scatter, "data", None)
            if scatter_data is not None and getattr(scatter_data, "dtype", None) is not None and scatter_data.dtype.names:
                plot._scatter.data["brush"] = np.array(
                    [base_brush for _ in range(len(plot._scatter.data["data"]))],
                    dtype=object,
                )
                plot._scatter.updateSpots()
            plot._overlay_base_brush = np.array(plot._scatter.data["brush"], copy=True)

            # Update the view box range after plotting.
            self.auto_range(plot)
            if _dataset.group_array.num != 0:
                # Update the structure selection.
                if self.structure_index not in _dataset.group_array.now_data:
                    self.structure_index = _dataset.group_array.now_data[0]
                    self.structureIndexChanged.emit(self.structure_index)
            else:
                plot.set_current_point([], [])

            if not prediction_only and bool(getattr(_dataset, "show_rmse", _dataset.title != "descriptor")):
                # Update RMSE overlays for non-descriptor plots.
                pos = self.convert_pos(plot, (0, 1))
                text = f"RMSE: {_dataset.get_formart_rmse()}"
                plot.text.setText(text)
                plot.text.setPos(*pos)
            else:
                plot.text.setText("")

            x_label, y_label = dataset_axis_labels(_dataset)
            if x_label:
                plot.setLabel("bottom", str(x_label))
            if y_label:
                plot.setLabel("left", str(y_label))
            if x_label or y_label:
                plot.set_compact_axes(getattr(plot, "_compact_axes", False))

        # Restore reject highlights after a full replot.
        reject = getattr(self.nep_result_data, "reject_index", None)
        if reject:
            self.set_reject_highlight(list(reject), True)
        if preserve_selection:
            self.rebuild_selection_display()
        if self._search_highlight_indices:
            self.set_search_highlight(self._search_highlight_indices)

    def plot_current_point(self, structure_index):
        """Highlight the selected structure across all axes.
        
        Parameters
        ----------
        structure_index : int
            Structure index to highlight.
        """
        self.structure_index = structure_index

        for plot in self.axes_list:
            dataset = self.get_axes_dataset(plot)
            array_index = dataset.convert_index(structure_index)
            if dataset.is_visible(array_index):
                rows = dataset.all_data[array_index]
                plot.set_current_point(
                    plot_x_coordinates(dataset, rows), rows[:, dataset.y_cols].ravel()
                )
            else:
                plot.set_current_point([], [])
    def item_clicked(self, scatter_item, items, event):
        """Handle scatter click events and propagate the selected structure index.
        
        Parameters
        ----------
        scatter_item : ScatterPlotItem
            Item emitting the signal.
        items : Sequence
            Collection of clicked point handles.
        event : Any
            Mouse event provided by PyQtGraph.
        """
        if items.any():
            item = items[0]

            self.structureIndexChanged.emit(item.data())

    def select_point_from_polygon(self, polygon_xy, reverse):
        """Select points enclosed by a user-drawn polygon.
        
        Parameters
        ----------
        polygon_xy : ndarray
            Polygon vertices expressed in plot coordinates.
        reverse : bool
            When ``True`` remove the enclosed points from the selection.
        """
        index = self.is_point_in_polygon(
            np.column_stack([self.current_axes._scatter.data["x"], self.current_axes._scatter.data["y"]]), polygon_xy)
        index = np.where(index)[0]
        select_index = self.current_axes._scatter.data[index]["data"].tolist()
        self.select_index(select_index, reverse)

    def select_point(self, pos, reverse):
        """Select a single point at the provided scene position.
        
        Parameters
        ----------
        pos : QPointF
            Scene position to map back to data coordinates.
        reverse : bool
            When ``True`` toggle the current selection state off.
        """
        items = self.current_axes._scatter.pointsAt(pos)
        if len(items):
            item = items[0]
            index = item.index()
            structure_index = item.data()
            self.select_index(structure_index, reverse)
    @timeit
    def update_scatter_color(self, structure_index, color=Brushes.Selected):
        """Update scatter colours to reflect the latest selection state.
        
        Parameters
        ----------
        structure_index : Sequence[int]
            Indices whose colours should be refreshed.
        color : Any
            Brush applied to the selected points.
        """

        if color is Brushes.Show:
            self.set_search_highlight(structure_index)
            return

        for i, plot in enumerate(self.axes_list):

            if not plot._scatter:
                continue
            structure_index_set = set(structure_index)
            index_list = [i for i, val in enumerate(plot._scatter.data["data"]) if val in structure_index_set]

            plot._scatter.data["brush"][index_list] = color
            plot._scatter.data['sourceRect'][index_list] = (0, 0, 0, 0)

            plot._scatter.updateSpots()

    def set_search_highlight(self, indices):
        """Replace the current search halo on every result subplot."""
        super().set_search_highlight(indices)
        wanted = self._search_highlight_indices
        for plot in self.axes_list:
            scatter = getattr(plot, "_scatter", None)
            if scatter is None or scatter.data is None or len(scatter.data) == 0:
                plot.set_search_highlight([], [])
                continue
            structure_ids = np.asarray(scatter.data["data"], dtype=np.int64)
            mask = np.isin(structure_ids, np.fromiter(wanted, dtype=np.int64)) if wanted else np.zeros(structure_ids.size, dtype=bool)
            plot.set_search_highlight(scatter.data["x"][mask], scatter.data["y"][mask])

    def clear_search_highlight(self):
        """Remove every search halo while preserving selection and reject state."""
        super().clear_search_highlight()
        for plot in self.axes_list:
            plot.set_search_highlight([], [])

    def rebuild_selection_display(self):
        """Rebuild point brushes from the current selection set."""
        if self.nep_result_data is None:
            return
        selected = set(getattr(self.nep_result_data, "select_index", set()))
        reject = set(getattr(self.nep_result_data, "reject_index", set()) or set())
        for plot in self.axes_list:
            scatter = getattr(plot, "_scatter", None)
            if not scatter:
                continue
            base = getattr(plot, "_overlay_base_brush", None)
            if base is not None:
                scatter.data["brush"] = np.array(base, copy=True)
            data = scatter.data["data"]
            selected_rows = [i for i, value in enumerate(data) if int(value) in selected]
            reject_rows = [i for i, value in enumerate(data) if int(value) in reject and int(value) not in selected]
            if reject_rows:
                scatter.data["brush"][reject_rows] = Brushes.Reject
            if selected_rows:
                scatter.data["brush"][selected_rows] = Brushes.Selected
            scatter.data["sourceRect"][:] = (0, 0, 0, 0)
            scatter.updateSpots()

    def set_reject_highlight(self, structure_indices, enabled: bool) -> None:
        """Toggle the reject highlight for the provided structure indices.

        Notes
        -----
        Reject highlighting is independent from selection; selected points keep
        :data:`Brushes.Selected` so they remain visually dominant.
        """
        if self.nep_result_data is None:
            return

        if isinstance(structure_indices, (int, np.integer, np.number)):
            indices = [int(structure_indices)]
        elif isinstance(structure_indices, np.ndarray):
            indices = [int(v) for v in structure_indices.ravel().tolist()]
        else:
            indices = [int(v) for v in structure_indices] if structure_indices else []
        if not indices:
            return

        selected = set(getattr(self.nep_result_data, "select_index", set()))
        if enabled:
            to_reject = [idx for idx in indices if idx not in selected]
            if to_reject:
                self.update_scatter_color(to_reject, Brushes.Reject)
            if selected:
                to_selected = [idx for idx in indices if idx in selected]
                if to_selected:
                    self.update_scatter_color(to_selected, Brushes.Selected)
            return

        to_default = [idx for idx in indices if idx not in selected]
        if to_default:
            self.update_scatter_color(to_default, Brushes.Default)
        to_selected = [idx for idx in indices if idx in selected]
        if to_selected:
            self.update_scatter_color(to_selected, Brushes.Selected)

    def apply_overlay_groups(self, loaded_index, selected_index) -> None:
        """Apply read-only overlay coloring for a synthetic single-plot dataset."""
        if self.nep_result_data is None:
            return

        self.clear_search_highlight()

        loaded_ids = {int(v) for v in np.atleast_1d(np.asarray(loaded_index, dtype=np.int64)).tolist()} if loaded_index is not None else set()
        selected_ids = {int(v) for v in np.atleast_1d(np.asarray(selected_index, dtype=np.int64)).tolist()} if selected_index is not None else set()

        for plot in self.axes_list:
            scatter = getattr(plot, "_scatter", None)
            if not scatter:
                continue
            if getattr(plot, "_overlay_base_brush", None) is not None:
                scatter.data["brush"] = np.array(plot._overlay_base_brush, copy=True)
            scatter.data["sourceRect"][:] = (0, 0, 0, 0)
            scatter.updateSpots()

        if loaded_ids:
            self.update_scatter_color(sorted(loaded_ids), Brushes.LoadedOverlay)
        if selected_ids:
            self.update_scatter_color(sorted(selected_ids), Brushes.Selected)

    def convert_pos(self, plot, pos):
        """Convert a relative position tuple to plot coordinates.
        
        Parameters
        ----------
        plot : MyPlotItem
            Plot providing the view range.
        pos : Tuple[float, float]
            Relative x/y positions in the range ``[0, 1]``.
        
        Returns
        -------
        tuple of float
            Converted coordinate in plot space.
        """
        view_range = plot.viewRange()
        x_range = view_range[0]  # x-axis span [xmin, xmax]
        y_range = view_range[1]  # y-axis span [ymin, ymax]
        y_range = view_range[1]
        # Convert the percentage position into data coordinates.
        x_percent = pos[0]  # 50% corresponds to the midpoint of the x-axis.
        y_percent = pos[1]  # Relative y position expressed as a percentage.
        y_percent = pos[1]
        x_pos = x_range[0] + x_percent * (x_range[1] - x_range[0])  # Compute the absolute x coordinate.
        y_pos = y_range[0] + y_percent * (y_range[1] - y_range[0])  # Compute the absolute y coordinate.
        y_pos = y_range[0] + y_percent * (y_range[1] - y_range[0])
        return x_pos, y_pos

    def auto_range(self, plot=None):
        """Auto-scale the specified plot or the currently active axes.
        
        Parameters
        ----------
        plot : MyPlotItem, optional
            Plot to rescale. Defaults to the active axes when ``None``.
        """
        if plot is None:
            plot = self.current_axes
        if plot:
            view = plot.getViewBox()
            scatter_data = getattr(plot._scatter, "data", None)
            if scatter_data is None or not scatter_data.dtype.names:
                x_range = [0.0, 1.0]
                y_range = [0.0, 1.0]
            else:
                x = np.asarray(scatter_data["x"], dtype=float)
                y = np.asarray(scatter_data["y"], dtype=float)
                valid = np.isfinite(x) & np.isfinite(y)
                if not np.any(valid):
                    x_range = [0.0, 1.0]
                    y_range = [0.0, 1.0]
                else:
                    x = x[valid]
                    y = y[valid]
                    x_range = [float(np.min(x)), float(np.max(x))]
                    y_range = [float(np.min(y)), float(np.max(y))]

            if plot.parity_mode and plot.title != "descriptor":
                real_range = [min(x_range[0], y_range[0]), max(x_range[1], y_range[1])]
                view.setRange(xRange=real_range, yRange=real_range)
            else:
                view.setRange(xRange=x_range, yRange=y_range)

    def pan(self, checked):
        """Enable or disable panning mode on the active axes.
        
        Parameters
        ----------
        checked : bool
            Whether panning should be enabled.
        """
        if self.current_axes:
            self.current_axes.setMouseEnabled(checked, checked)
            self.current_axes.getViewBox().setMouseMode(ViewBox.PanMode)

    def pen(self, checked):
        """Toggle polygon-drawing mode used for lasso selection.

        Parameters
        ----------
        checked : bool
            ``True`` to begin collecting polygon vertices, ``False`` to cancel.
        """
        if self.current_axes is None:
            return False

        if checked:
            self.draw_mode = True
            # Reset mouse state and path buffers.
            self.is_drawing = False
            self.x_data = []
            self.y_data = []
        else:
            self.draw_mode = False

    def mousePressEvent(self, event):
        """Handle mouse press events for polygon drawing and default interaction.

        Parameters
        ----------
        event : QMouseEvent
            Mouse press event forwarded by Qt.
        """
        if not self.draw_mode:
            return super().mousePressEvent(event)

        if event.button() in {Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton}:
            self.is_drawing = True
            self.x_data.clear()
            self.y_data.clear()
            self.curve = self.current_axes.plot([], [], pen='r')
            self.curve.setData([], [])

    def mouseReleaseEvent(self, event):
        """Complete polygon selection or defer to the default handler.

        Parameters
        ----------
        event : QMouseEvent
            Mouse release event forwarded by Qt.
        """
        if not self.draw_mode:
            return super().mouseReleaseEvent(event)
        if event.button() in {Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton}:
            self.is_drawing = False
            reverse = event.button() == Qt.MouseButton.RightButton
            self.current_axes.removeItem(self.curve)
            if len(self.x_data) > 2:
                # Build a polygon from the captured mouse path.
                points = np.column_stack((self.x_data, self.y_data))
                self.select_point_from_polygon(points, reverse)
            else:
                # On right click, treat the interaction as a single-point selection.
                mouse_point = self.current_axes.getViewBox().mapSceneToView(event.pos())
                self.select_point(mouse_point, reverse)
            return

    def mouseMoveEvent(self, event):
        """Track the polygon path while the user is drawing.

        Parameters
        ----------
        event : QMouseEvent
            Mouse move event forwarded by Qt.
        """
        if not self.draw_mode:
            return super().mouseMoveEvent(event)

        if self.is_drawing:
            pos = event.pos()
            if self.current_axes.sceneBoundingRect().contains(pos):
                mouse_point = self.current_axes.getViewBox().mapSceneToView(pos)
                x, y = mouse_point.x(), mouse_point.y()
                self.x_data.append(x)
                self.y_data.append(y)
                self.curve.setData(self.x_data, self.y_data)
