#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Factory for distribution plot backends."""

from __future__ import annotations

from PySide6.QtWidgets import QWidget

from NepTrainKit.ui.canvas.base.distribution import DistributionPlotBase
from NepTrainKit.ui.canvas.canvas_factory import normalize_canvas_type
from NepTrainKit.ui.canvas.qpainter.distribution import QPainterDistributionPlot


def create_distribution_plot_adapter(canvas_type: object, parent: QWidget | None = None) -> tuple[DistributionPlotBase, bool]:
    """Create the unified pure-Qt QPainter distribution plot adapter.

    Returns
    -------
    tuple[DistributionPlotBase, bool]
        Adapter instance and fallback flag (always ``False`` since QPainter
        requires no OpenGL or optional plotting library).
    """
    normalize_canvas_type(canvas_type)
    return QPainterDistributionPlot(parent), False
