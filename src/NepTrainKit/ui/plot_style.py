#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""QtGui plotting styles (pens, brushes, and plot palette migration).

These helpers depend on ``PySide6.QtGui`` and live in the UI layer so headless
core and CLI modules can import ``NepTrainKit.core.types`` without loading Qt
graphics libraries.
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor, QPen

from NepTrainKit import palette
from NepTrainKit.config import Config

__all__ = [
    "Base",
    "Brushes",
    "ModelTypeIcon",
    "Pens",
    "_LEGACY_PLOT_DEFAULTS",
    "_PLOT_PALETTE_VERSION",
    "_get_color",
    "migrate_plot_palette",
    "mkPen",
    "resolve_default_scatter_style",
]


def mkPen(*args, **kwargs):
    """Construct a ``QPen`` from flexible arguments.

    Parameters
    ----------
    color : Any, optional
        Any value accepted by :class:`QColor`, e.g. name, hex string, RGB.
    width : float, default=1
        Line width in device-independent pixels.
    style : Qt.PenStyle, optional
        Dash/line style.
    dash : Sequence[float], optional
        Custom dash pattern.
    cosmetic : bool, default=True
        If ``True``, the pen width is independent of view transforms.

    Returns
    -------
    QPen
        A configured pen instance. For widths > 4.0 the cap style is set to
        ``RoundCap`` to avoid visual artifacts for many short segments.

    Examples
    --------
    >>> isinstance(mkPen('#f00', width=2), QPen)  # doctest: +SKIP
    True
    """
    color = kwargs.get("color", None)
    width = kwargs.get("width", 1)
    style = kwargs.get("style", None)
    dash = kwargs.get("dash", None)
    cosmetic = kwargs.get("cosmetic", True)
    hsv = kwargs.get("hsv", None)

    if len(args) == 1:
        arg = args[0]
        if isinstance(arg, dict):
            return mkPen(**arg)
        if isinstance(arg, QPen):
            return QPen(arg)  # return a copy of this pen
        elif arg is None:
            style = Qt.PenStyle.NoPen
        else:
            color = arg
    if len(args) > 1:
        color = args

    color = QColor(color)

    pen = QPen(QBrush(color), width)
    pen.setCosmetic(cosmetic)
    if style is not None:
        pen.setStyle(style)
    if dash is not None:
        pen.setDashPattern(dash)

    if width > 4.0:
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)

    return pen


class Base:
    """Mixin providing a ``get`` helper that falls back to ``Default``."""

    @classmethod
    def get(cls, name):
        if hasattr(cls, name):
            return getattr(cls, name)
        else:
            return getattr(cls, "Default")


def _get_color(section: str, option: str, default_hex: str) -> QColor:
    """Read a color from config with a safe fallback to ``default_hex``."""
    val = Config.get(section, option, default_hex)
    try:
        c = QColor(val)
        if c.isValid():
            return c
        return QColor(default_hex)
    except Exception:
        return QColor(default_hex)


# Plot colours shipped as earlier defaults.  ``Config.get`` persists its
# fallback on first read, so every existing profile stores these values even
# when the user never touched them.  Version 2 used a near-black current ring.
_LEGACY_PLOT_DEFAULTS = {
    "marker_edge_color": (("#07519C",), palette.PLOT_MARKER_EDGE),
    "current_color": (("#FF0000", "#1B1F23"), palette.PLOT_CURRENT),
    "line_color": (("#FF0000",), palette.PLOT_LINE),
    "show_color": (("#00FF00",), palette.PLOT_SHOW),
    "selected_color": (("#FF0000",), palette.PLOT_SELECTED),
    "reject_color": (("#FF8C00",), palette.PLOT_REJECT),
}
_PLOT_PALETTE_VERSION = "3"


def migrate_plot_palette() -> None:
    """Move untouched legacy plot colours to the shared palette once.

    Values that still equal the old shipped default are replaced; any colour
    the user picked in Settings is left alone.
    """
    if str(Config.get("plot", "palette_version") or "") == _PLOT_PALETTE_VERSION:
        return
    for option, (legacy_values, current) in _LEGACY_PLOT_DEFAULTS.items():
        stored = Config.get("plot", option)
        if stored is not None and str(stored).strip().upper() in legacy_values:
            Config.set("plot", option, current)
    Config.set("plot", "palette_version", _PLOT_PALETTE_VERSION)


class Pens(Base):
    """Convenience accessors for pens configured via the config file."""

    @classmethod
    def update_from_config(cls):
        edge = _get_color("plot", "marker_edge_color", palette.PLOT_MARKER_EDGE)
        current = _get_color("plot", "current_color", palette.PLOT_CURRENT)
        line = _get_color("plot", "line_color", palette.PLOT_LINE)
        training_overlay = _get_color(
            "plot", "training_overlay_edge_color", palette.PLOT_TRAINING_OVERLAY_EDGE
        )
        loaded_overlay = _get_color(
            "plot", "loaded_overlay_edge_color", palette.PLOT_LOADED_OVERLAY_EDGE
        )

        cls.Default = mkPen(color=edge, width=1.4)
        cls.Energy = cls.Default
        cls.Force = cls.Default
        cls.Virial = cls.Default
        cls.Stress = cls.Default
        cls.Descriptor = cls.Default
        cls.TrainingOverlay = mkPen(color=training_overlay, width=0.8)
        cls.LoadedOverlay = mkPen(color=loaded_overlay, width=0.8)
        cls.Current = mkPen(color=current, width=2.5)
        cls.Line = mkPen(color=line, width=1.5)

    def __getattr__(self, item):
        return getattr(self.Default, item)


class Brushes(Base):
    """Convenience accessors for brushes configured via the config file."""

    @classmethod
    def update_from_config(cls):
        face = _get_color("plot", "marker_face_color", palette.PLOT_MARKER_FACE)
        alpha = Config.getint("plot", "marker_face_alpha", 0) or 0
        face.setAlpha(int(max(0, min(255, alpha))))

        show = _get_color("plot", "show_color", palette.PLOT_SHOW)
        selected = _get_color("plot", "selected_color", palette.PLOT_SELECTED)
        current = _get_color("plot", "current_color", palette.PLOT_CURRENT)
        reject = _get_color("plot", "reject_color", palette.PLOT_REJECT)
        training_overlay = _get_color(
            "plot", "training_overlay_color", palette.PLOT_TRAINING_OVERLAY
        )
        loaded_overlay = _get_color(
            "plot", "loaded_overlay_color", palette.PLOT_LOADED_OVERLAY
        )

        cls.BlueBrush = QBrush(QColor(0, 0, 255))
        cls.YellowBrush = QBrush(QColor(255, 255, 0))
        cls.Default = QBrush(face)
        cls.Energy = cls.Default
        cls.Force = cls.Default
        cls.Virial = cls.Default
        cls.Stress = cls.Default
        cls.Descriptor = cls.Default
        cls.TrainingOverlay = QBrush(training_overlay)
        cls.LoadedOverlay = QBrush(loaded_overlay)
        cls.Show = QBrush(show)
        cls.Selected = QBrush(selected)
        cls.Current = QBrush(current)
        cls.Reject = QBrush(reject)

    def __getattr__(self, item):
        return getattr(self.Default, item)


class ModelTypeIcon(Base):
    """Static resource paths used for model type icons."""

    NEP = ":/images/src/images/gpumd_new.png"


def resolve_default_scatter_style(
    brush,
    pen,
    *,
    default_face_alpha: float = palette.PLOT_DEFAULT_FACE_ALPHA,
    default_edge_width: float = 0.9,
):
    """Derive translucent scientific marker fill when face settings are untouched.

    When the user has not customized ``marker_face_color`` (still ``#FFFFFF``)
    and ``marker_face_alpha`` is ``0``, return a translucent fill derived from
    the edge colour (alpha ``0.22``) paired with a crisp thin outline
    (``0.9`` px). Any user-customized face colour, non-zero face alpha, or
    custom dataset pen/brush is preserved untouched.
    """
    if not isinstance(brush, QBrush) or not isinstance(pen, QPen):
        return brush, pen

    face_color = brush.color()
    if (
        face_color.alpha() == 0
        and face_color.name().upper() == palette.PLOT_MARKER_FACE.upper()
    ):
        edge_color = pen.color()
        fill_color = QColor(edge_color)
        fill_color.setAlpha(int(round(max(0.0, min(1.0, float(default_face_alpha))) * 255)))
        resolved_brush = QBrush(fill_color)
        resolved_pen = QPen(pen)
        default_pen = getattr(Pens, "Default", None)
        if pen is default_pen or (
            default_pen is not None
            and abs(float(pen.widthF() or pen.width()) - float(default_pen.widthF() or default_pen.width())) < 1e-6
        ):
            resolved_pen.setWidthF(float(default_edge_width))
        return resolved_brush, resolved_pen

    return brush, pen


# Initialize pens/brushes on import
migrate_plot_palette()
Pens.update_from_config()
Brushes.update_from_config()
