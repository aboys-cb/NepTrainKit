#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Pure-Qt QPainter 2D plotting backends (zero OpenGL/PyQtGraph/VisPy)."""

from __future__ import annotations

from .curve import DraggableRegionBand, QPainterCurveItem, QPainterCurvePlot
from .distribution import QPainterDistributionPlot

__all__ = [
    "DraggableRegionBand",
    "QPainterCurveItem",
    "QPainterCurvePlot",
    "QPainterDistributionPlot",
]
