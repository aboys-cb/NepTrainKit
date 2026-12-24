#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Factory for distribution plot backends."""

from __future__ import annotations

from PySide6.QtWidgets import QWidget

from NepTrainKit.core.types import CanvasMode
from NepTrainKit.ui.canvas.base.distribution import DistributionPlotBase
from NepTrainKit.ui.canvas.canvas_factory import normalize_canvas_type


def create_distribution_plot_adapter(canvas_type: object, parent: QWidget | None = None) -> tuple[DistributionPlotBase, bool]:
    """Create plot adapter for selected backend.

    Returns
    -------
    tuple[DistributionPlotBase, bool]
        Adapter instance and fallback flag (True means requested backend failed
        and adapter fell back to pyqtgraph).
    """
    if normalize_canvas_type(canvas_type) == CanvasMode.VISPY.value:
        try:
            from NepTrainKit.ui.canvas.vispy.distribution import VispyDistributionPlot
            return VispyDistributionPlot(parent), False
        except Exception:
            from NepTrainKit.ui.canvas.pyqtgraph.distribution import PyqtgraphDistributionPlot
            return PyqtgraphDistributionPlot(parent), True
    from NepTrainKit.ui.canvas.pyqtgraph.distribution import PyqtgraphDistributionPlot
    return PyqtgraphDistributionPlot(parent), False
