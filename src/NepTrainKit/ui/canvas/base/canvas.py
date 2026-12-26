"""Shared abstractions for canvas widgets used by multiple backends."""

from abc import ABC, abstractmethod

import numpy as np
from PySide6.QtCore import QCoreApplication, QObject, Signal

from NepTrainKit.core import MessageManager
from NepTrainKit.ui.plot_style import Brushes
from NepTrainKit.ui.views import KitToolBarBase


def _tr(text: str) -> str:
    return QCoreApplication.translate("CanvasBase", text)


def _parity_axis_labels(title: str) -> tuple[str, str] | None:
    """Return (x, y) labels for reference-vs-prediction parity plots.

    Every parity dataset stores the reference value on x and the model
    prediction on y; units follow the per-atom NEP/DeepMD output files.
    """
    normalized = str(title or "").strip().lower()
    labels = {
        "energy": (
            _tr("Reference energy (eV/atom)"),
            _tr("Predicted energy (eV/atom)"),
        ),
        "force": (
            _tr("Reference force (eV/Å)"),
            _tr("Predicted force (eV/Å)"),
        ),
        "virial": (
            _tr("Reference virial (eV/atom)"),
            _tr("Predicted virial (eV/atom)"),
        ),
        "stress": (
            _tr("Reference stress (GPa)"),
            _tr("Predicted stress (GPa)"),
        ),
        # Magnetic force -dE/dm of NEP spin models.
        "mforce": (
            _tr("Reference magnetic force (eV/μB)"),
            _tr("Predicted magnetic force (eV/μB)"),
        ),
        "spin": (
            _tr("Reference magnetic force (eV/μB)"),
            _tr("Predicted magnetic force (eV/μB)"),
        ),
        "bec": (
            _tr("Reference BEC (e)"),
            _tr("Predicted BEC (e)"),
        ),
        "dipole": (
            _tr("Reference dipole (a.u./atom)"),
            _tr("Predicted dipole (a.u./atom)"),
        ),
        "polarizability": (
            _tr("Reference polarizability (a.u./atom)"),
            _tr("Predicted polarizability (a.u./atom)"),
        ),
        "descriptor": (
            _tr("Descriptor PC1"),
            _tr("Descriptor PC2"),
        ),
    }
    if normalized in labels:
        return labels[normalized]
    if "polar" in normalized:
        return labels["polarizability"]
    return None


def dataset_axis_labels(dataset) -> tuple[str | None, str | None]:
    """Return a dataset's explicit axis labels, else known parity/descriptor labels."""
    x_label = getattr(dataset, "x_label", None)
    y_label = getattr(dataset, "y_label", None)
    if x_label or y_label:
        return x_label, y_label
    raw_title = str(getattr(dataset, "title", "") or "")
    normalized = raw_title.strip().lower()
    if normalized == "descriptor":
        return _tr("Descriptor PC1"), _tr("Descriptor PC2")
    labels = _parity_axis_labels(raw_title)
    if getattr(dataset, "prediction_only", False):
        label = labels[1] if labels else _tr("Predicted value")
        return _tr("Original frame index"), label
    return labels if labels is not None else (None, None)


class CanvasBase(ABC):
    """Abstract base class for canvas backends.

    Notes
    -----
    Subclasses must implement user interaction hooks such as panning and data removal.
    """

    def __init__(self):
        """Initialise shared canvas state.

        Attributes
        ----------
        current_axes : Any
            Reference to the axes currently receiving interactions.
        tool_bar : KitToolBarBase
            Toolbar instance mirroring the canvas state.
        """

        self.current_axes = None
        self.tool_bar: KitToolBarBase | None = None

    @abstractmethod
    def pan(self, *args, **kwargs):
        """Enable panning on the active axes.

        Parameters
        ----------
        *args : tuple
            Backend-specific positional arguments.
        **kwargs : dict
            Backend-specific keyword arguments.
        """

    def pen(self, *args, **kwargs):
        """Toggle drawing mode for polygon selection tools.

        Parameters
        ----------
        *args : tuple
            Backend-specific positional arguments.
        **kwargs : dict
            Backend-specific keyword arguments.
        """

    @abstractmethod
    def auto_range(self):
        """Resize the axes to fit the visible data.

        Notes
        -----
        Implementations should discard sentinel values before computing limits.
        """

    @abstractmethod
    def delete(self, *args, **kwargs):
        """Remove structures from the underlying dataset.

        Parameters
        ----------
        *args : tuple
            Backend-specific positional arguments.
        **kwargs : dict
            Backend-specific keyword arguments.
        """

    def select_point_from_polygon(self, *args, **kwargs):
        """Select structures enclosed by a user-drawn polygon.

        Parameters
        ----------
        *args : tuple
            Backend-specific positional arguments for the selection routine.
        **kwargs : dict
            Backend-specific keyword arguments for the selection routine.
        """

    @staticmethod
    def is_point_in_polygon(points, polygon):
        """Vectorised point-in-polygon test.

        Parameters
        ----------
        points : ndarray
            Array of shape (N, 2) with point coordinates.
        polygon : ndarray
            Array of shape (M, 2) with polygon vertex coordinates.

        Returns
        -------
        ndarray
            Boolean mask indicating whether each point lies inside the polygon.
        """

        n = len(polygon)
        inside = np.zeros(len(points), dtype=bool)

        px, py = points[:, 0], points[:, 1]
        p1x, p1y = polygon[0]

        for i in range(n + 1):
            p2x, p2y = polygon[i % n]
            mask = ((py > np.minimum(p1y, p2y)) &
                    (py <= np.maximum(p1y, p2y)) &
                    (px <= np.maximum(p1x, p2x)) &
                    (p1y != p2y))
            xinters = (py[mask] - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
            inside[mask] ^= (px[mask] <= xinters)
            p1x, p1y = p2x, p2y

        return inside


class CombinedMeta(type(CanvasBase), type(QObject)):
    """Metaclass that merges ``CanvasBase`` and ``QObject`` inheritance hierarchies."""

    pass


class CanvasLayoutBase(CanvasBase):
    """Mixin that manages axes layout and selection state."""

    CurrentAxesChanged = Signal()
    structureIndexChanged = Signal(int)
    viewMetaChanged = Signal()

    def __init__(self):
        """Initialise layout-specific bookkeeping."""

        CanvasBase.__init__(self)
        self.draw_mode = False
        self.structure_index = 0
        self.axes_list = []
        self._search_highlight_indices: set[int] = set()
        self.CurrentAxesChanged.connect(self.set_view_layout)

    @abstractmethod
    def set_view_layout(self):
        """Arrange axes widgets in the backing canvas."""

    @abstractmethod
    def init_axes(self, *args, **kwargs):
        """Create axes widgets for the current layout.

        Parameters
        ----------
        *args : tuple
            Backend-specific positional arguments.
        **kwargs : dict
            Backend-specific keyword arguments.
        """

    def set_current_axes(self, axes):
        """Update the axes receiving focus and emit change events.

        Parameters
        ----------
        axes : Any
            Axes instance that should become active.

        Returns
        -------
        bool
            ``True`` when the focus changed, otherwise ``False``.
        """

        if self.current_axes != axes:
            self.current_axes = axes
            if self.tool_bar is not None:
                self.tool_bar.reset()
            self.CurrentAxesChanged.emit()
            self.viewMetaChanged.emit()
            return True
        return False

    def get_axes_dataset(self, axes):
        """Return the dataset bound to a given axes.

        Parameters
        ----------
        axes : Any
            Axes instance present in ``axes_list``.

        Returns
        -------
        NepTrainResultData or None
            Dataset corresponding to the axes, or ``None`` when unavailable.
        """

        if axes is None or self.nep_result_data is None:
            return None
        axes_index = self.axes_list.index(axes)
        return self.nep_result_data.datasets[axes_index]

    def clear_axes(self):
        """Remove all tracked axes without touching backend widgets."""

        self.axes_list.clear()

    def delete(self):
        """Delete selected structures and refresh the canvas."""

        if self.nep_result_data is not None and self.nep_result_data.select_index:
            self.clear_search_highlight()
            self.nep_result_data.delete_selected()
            self.plot_nep_result()

    def revoke(self):
        """Undo the most recent deletion when possible."""

        if self.nep_result_data and self.nep_result_data.is_revoke:
            self.clear_search_highlight()
            self.nep_result_data.revoke()
            self.plot_nep_result()
        else:
            MessageManager.send_info_message(_tr("No undoable deletion!"))

    def _restore_reject_highlight(self, indices):
        """Restore reject color for unselected rejected structures."""
        try:
            reject = getattr(self.nep_result_data, "reject_index", None)
            if reject:
                to_reject = [idx for idx in indices if idx in reject]
                setter = getattr(self, "set_reject_highlight", None)
                if setter is not None and to_reject:
                    setter(to_reject, True)
        except Exception:
            pass

    def _sync_selection_colors(self, before, after):
        """Update scatter colors from two selection snapshots."""
        try:
            active = set(self.nep_result_data.structure.now_indices.tolist())
        except Exception:
            active = set()
        if not before and active and after == active:
            self.rebuild_selection_display()
            return
        to_default = sorted(before - after)
        to_selected = sorted(after - before)
        if to_default:
            self.update_scatter_color(to_default, Brushes.Default)
            self._restore_reject_highlight(to_default)
        if to_selected:
            self.update_scatter_color(to_selected, Brushes.Selected)

    def rebuild_selection_display(self):
        """Rebuild selection visuals from the current selection set."""
        selected = set(getattr(self.nep_result_data, "select_index", set()))
        if selected:
            self.update_scatter_color(sorted(selected), Brushes.Selected)

    def set_search_highlight(self, indices):
        """Replace the current non-destructive search preview."""
        self._search_highlight_indices = {int(index) for index in indices}

    def clear_search_highlight(self):
        """Clear the non-destructive search preview."""
        self._search_highlight_indices.clear()

    def apply_selection_result(self, indices, mode: str) -> bool:
        """Apply one cached match set and refresh selection visuals once."""
        if self.nep_result_data is None:
            return False
        changed = bool(self.nep_result_data.apply_selection(indices, mode))
        if changed:
            self.rebuild_selection_display()
        return changed

    def undo_selection(self):
        """Undo the most recent selection change."""
        if self.nep_result_data is None:
            return
        before = set(self.nep_result_data.select_index)
        if self.nep_result_data.undo_selection():
            self._sync_selection_colors(before, set(self.nep_result_data.select_index))
        else:
            MessageManager.send_info_message(_tr("No undoable selection!"))

    def select_index(self, structure_index, reverse):
        """Toggle selection state for one or more structures.

        Parameters
        ----------
        structure_index : int or Sequence[int]
            Structure indices to update.
        reverse : bool
            When ``True`` remove the indices from the selection.
        """

        if isinstance(structure_index, (int, np.number)):
            structure_index = [structure_index]
        elif isinstance(structure_index, np.ndarray):
            structure_index = structure_index.tolist()

        if not structure_index:
            return
        selected = set(getattr(self.nep_result_data, "select_index", set()))
        idx_set = {int(i) for i in structure_index}
        if reverse:
            changed = sorted(idx_set.intersection(selected))
            if not changed:
                return
            self.nep_result_data.uncheck(changed)
            self.update_scatter_color(changed, Brushes.Default)
            self._restore_reject_highlight(changed)
        else:
            changed = sorted(idx_set.difference(selected))
            if not changed:
                return
            self.nep_result_data.select(changed)
            self.update_scatter_color(changed, Brushes.Selected)

    def inverse_select(self):
        """Flip the selection state across all active structures."""

        if self.nep_result_data is None:
            return

        before = set(self.nep_result_data.select_index)
        self.nep_result_data.inverse_select()
        self._sync_selection_colors(before, set(self.nep_result_data.select_index))


class VispyCanvasLayoutBase(CanvasLayoutBase, QObject, metaclass=CombinedMeta):
    """Base class for VisPy-backed canvases with Qt integration."""

    def __init__(self, *args, **kwargs):
        """Initialise the QObject and layout base classes."""

        QObject.__init__(self)
        CanvasLayoutBase.__init__(self)
