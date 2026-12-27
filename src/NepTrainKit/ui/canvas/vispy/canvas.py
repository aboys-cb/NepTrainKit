"""VisPy canvas widgets for interactive NepTrain result exploration.
"""

import os
import sys
os.environ["VISPY_IGNORE_OLD_VERSION"] = "true"

# os.environ["VISPY_PYQT5_SHARE_CONTEXT"] = "true"

import numpy as np
import time

from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QWidget
from loguru import logger
from scipy.ndimage import maximum_filter
from vispy import scene

from vispy.visuals.filters import MarkerPickingFilter
from vispy.visuals.axis import Ticker
try:
    from vispy.visuals.axis import _get_ticks_talbot
except Exception:  # pragma: no cover
    _get_ticks_talbot = None
from vispy.visuals.transforms import STTransform
from NepTrainKit.utils import timeit
from NepTrainKit.config import Config
from NepTrainKit import palette
from NepTrainKit.ui.canvas.base.canvas import (
    CanvasBase,
    VispyCanvasLayoutBase,
    dataset_axis_labels,
)
from NepTrainKit.ui.canvas.sampling import plot_sample_indices
from NepTrainKit.ui.canvas.vispy.fast_scatter import FastScatter
from NepTrainKit.core.io import NepTrainResultData
from NepTrainKit.core.io.selection import is_parity_plot, plot_x_coordinates
from NepTrainKit.ui.plot_style import Brushes, Pens, resolve_default_scatter_style
from NepTrainKit.ui.views.show_nep.phase_space import PHASE_SPACE_DATASET_INDEX


VISPY_PREVIEW_WIDTH = 256
VISPY_PREVIEW_HEIGHT = 192
_PREVIEW_DISC_FOOTPRINT = np.array(
    [
        [False, True, True, True, False],
        [True, True, True, True, True],
        [True, True, True, True, True],
        [True, True, True, True, True],
        [False, True, True, True, False],
    ],
    dtype=bool,
)
if sys.platform == "darwin":
    _CJK_FONT_FACE = "PingFang SC"
elif sys.platform.startswith("win"):
    _CJK_FONT_FACE = "Microsoft YaHei"
else:
    _CJK_FONT_FACE = "Noto Sans CJK SC"
VISPY_PREVIEW_RASTER_OVERLAY_MIN_RATIO = 0.9

# Smart quantile auto-focus parameters.
VISPY_SMART_QUANTILE_SAMPLE_LIMIT = 131072
VISPY_SMART_MIN_POINTS = 24
VISPY_SMART_SPAN_RATIO = 1.75
VISPY_SMART_MARGIN_FRAC = 0.055
VISPY_FULL_MARGIN_FRAC = 0.03

# Large-dataset interaction & rendering thresholds.
VISPY_MAIN_LOD_THRESHOLD = 2_000_000
VISPY_MAIN_LOD_GRID = 1600
SPATIAL_BIN_GRID_SIZE = 128
SPATIAL_BIN_MIN_POINTS = 4096
POLYGON_GRID_CULL_MIN_CANDIDATES = 8192
LASSO_MIN_MOVE_PX = 1.5
DIAGONAL_DASH_COUNT = 36

_DISPLAY_TITLE_MAP = {
    "energy": "Energy",
    "force": "Force",
    "virial": "Virial",
    "stress": "Stress",
    "mforce": "MForce",
    "spin": "Spin",
    "bec": "BEC",
    "dipole": "Dipole",
    "descriptor": "Descriptor",
    "polar diag": "Polar Diag",
    "polar nodiag": "Polar NoDiag",
    "polarizability": "Polarizability",
}


def _normalize_range_mode(mode) -> str:
    value = str(mode or "smart").strip().lower()
    return "full" if value == "full" else "smart"


def _normalize_thumbnail_dock(dock) -> str:
    value = str(dock or "bottom").strip().lower()
    return "side" if value == "side" else "bottom"


def _humanize_dataset_title(title, display_title=None) -> str:
    raw_title = str(title or "").strip()
    explicit = str(display_title or "").strip()
    if explicit and explicit != raw_title:
        return explicit
    key = raw_title.lower()
    if key in _DISPLAY_TITLE_MAP:
        return _DISPLAY_TITLE_MAP[key]
    if raw_title and raw_title == raw_title.lower():
        return raw_title.title()
    return raw_title or explicit


def _dataset_metric_unit_spec(title: str) -> tuple[str, str, float]:
    """Return ``(small_unit, base_unit, small_scale)`` for a dataset title."""
    raw = str(title or "").strip()
    key = raw.lower()
    if key in ("energy", "virial"):
        return "meV/atom", "eV/atom", 1000.0
    if key == "force":
        return "meV/Å", "eV/Å", 1000.0
    if key == "stress":
        return "MPa", "GPa", 1000.0
    if "polar" in key or key == "dipole":
        return "(m.a.u./atom)", "(a.u./atom)", 1000.0
    if key in ("spin", "mforce"):
        return "meV/μB", "eV/μB", 1000.0
    if key == "bec":
        return "e", "e", 1.0
    return "", "", 1.0


def _dataset_metric_unit_and_scale(title: str) -> tuple[str, float]:
    small_unit, _base_unit, scale = _dataset_metric_unit_spec(title)
    return small_unit, scale


def format_smart_metric_value(value: float, title: str) -> tuple[str, str]:
    """Format a metric value with automatic unit promotion for large residuals.

    Values smaller than ``1.0`` in base units are rendered in sub-units
    (``meV/atom``, ``meV/Å``, ``MPa``, etc.); values with ``abs(value) >= 1.0``
    auto-promote to base units (``eV/atom``, ``eV/Å``, ``GPa``, etc.) and switch
    to one decimal place once ``abs(value) >= 1000.0``.
    """
    small_unit, base_unit, scale = _dataset_metric_unit_spec(title)
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return "—", small_unit
    if not np.isfinite(numeric):
        return "—", small_unit

    abs_val = abs(numeric)
    if scale != 1.0 and abs_val < 1.0:
        text = f"{numeric * scale:.2f} {small_unit}".strip()
        return text, small_unit

    unit = base_unit if scale != 1.0 else small_unit
    precision = 1 if abs_val >= 1000.0 else 2
    text = f"{numeric:.{precision}f} {unit}".strip()
    return text, unit


def _pad_range_bounds(lo: float, hi: float, frac: float) -> list[float]:
    span = float(hi) - float(lo)
    if not np.isfinite(span) or span <= 0.0:
        pad = max(abs(float(lo)) * float(frac), 0.5)
    else:
        pad = span * float(frac)
    return [float(lo - pad), float(hi + pad)]


def _axis_smart_core(values: np.ndarray, full_lo: float, full_hi: float) -> tuple[bool, float, float]:
    """Compute guarded (0.25%, 99.75%) core bounds on a bounded stratified sample."""
    n = int(values.size)
    if n < VISPY_SMART_MIN_POINTS:
        return False, float(full_lo), float(full_hi)

    sample = values[plot_sample_indices(n, VISPY_SMART_QUANTILE_SAMPLE_LIMIT)]
    sn = int(sample.size)
    q25, q75 = np.quantile(sample, (0.25, 0.75))
    iqr = float(q75 - q25)
    k = max(1, int(np.ceil(0.0025 * sn)))
    if sn > 2 * k + 2:
        part = np.partition(sample, (k, sn - 1 - k))
        q_lo = float(part[k])
        q_hi = float(part[sn - 1 - k])
    else:
        q_lo = float(np.min(sample))
        q_hi = float(np.max(sample))

    raw_core_span = max(0.0, q_hi - q_lo)
    guard = max(0.25 * iqr, 0.05 * raw_core_span)
    tail_threshold = 0.35 * max(raw_core_span, iqr)
    # Only clip a tail that actually stretches far beyond the core cloud; keep clean tails intact.
    if (q_lo - float(full_lo)) > tail_threshold:
        core_lo = max(float(full_lo), q_lo - guard)
    else:
        core_lo = float(full_lo)
    if (float(full_hi) - q_hi) > tail_threshold:
        core_hi = min(float(full_hi), q_hi + guard)
    else:
        core_hi = float(full_hi)
    core_span = core_hi - core_lo
    full_span = float(full_hi) - float(full_lo)
    is_smart = bool(core_span > 1e-12 and full_span > VISPY_SMART_SPAN_RATIO * core_span)
    return is_smart, float(core_lo), float(core_hi)


def _dominant_outlier_direction(
    ox: np.ndarray,
    oy: np.ndarray,
    x_bounds: list[float],
    y_bounds: list[float],
) -> str:
    total = int(ox.size)
    if total == 0:
        return ""
    x0, x1 = float(x_bounds[0]), float(x_bounds[1])
    y0, y1 = float(y_bounds[0]), float(y_bounds[1])
    hx = np.where(ox < x0, -1, np.where(ox > x1, 1, 0))
    hy = np.where(oy < y0, -1, np.where(oy > y1, 1, 0))
    # Map (hx, hy) in {-1, 0, 1}^2 -> 0..8
    codes = (hx + 1) * 3 + (hy + 1)
    counts = np.bincount(codes, minlength=9)
    # Ignore code 4 == (0, 0) (inside box)
    counts[4] = 0
    best_code = int(np.argmax(counts))
    best_count = int(counts[best_code])
    if best_count <= 0:
        return ""
    if best_count / float(total) < 0.6:
        return "mixed"
    direction_names = {
        0: "bottom-left",
        1: "left",
        2: "top-left",
        3: "bottom",
        4: "",
        5: "top",
        6: "bottom-right",
        7: "right",
        8: "top-right",
    }
    return direction_names.get(best_code, "mixed")


def compute_smart_data_range(
    x,
    y,
    parity_mode: bool,
    range_mode: str = "smart",
    *,
    structure_index=None,
    row_scale: int = 1,
    include_summary: bool = False,
    filter_negative_sentinel: bool = True,
):
    """Compute view bounds for ``smart`` or ``full`` range mode and optional outlier summary."""
    normalized_mode = _normalize_range_mode(range_mode)
    x_arr = np.asarray(x).reshape(-1)
    y_arr = np.asarray(y).reshape(-1)
    n_raw = min(int(x_arr.size), int(y_arr.size))
    if n_raw == 0:
        empty_summary = {
            "mode": normalized_mode,
            "smart_active": False,
            "outside_points": 0,
            "smart_outside_points": 0,
            "outside_structures": 0,
            "direction": "",
        }
        return ([0.0, 1.0], [0.0, 1.0], empty_summary) if include_summary else ([0.0, 1.0], [0.0, 1.0])

    x_arr = x_arr[:n_raw]
    y_arr = y_arr[:n_raw]
    valid_mask = np.isfinite(x_arr) & np.isfinite(y_arr)
    if filter_negative_sentinel:
        valid_mask &= x_arr > -10000
    all_valid = bool(np.all(valid_mask))
    if all_valid:
        vx = x_arr
        vy = y_arr
    else:
        if not np.any(valid_mask):
            empty_summary = {
                "mode": normalized_mode,
                "smart_active": False,
                "outside_points": 0,
                "smart_outside_points": 0,
                "outside_structures": 0,
                "direction": "",
            }
            return ([0.0, 1.0], [0.0, 1.0], empty_summary) if include_summary else ([0.0, 1.0], [0.0, 1.0])
        vx = x_arr[valid_mask]
        vy = y_arr[valid_mask]

    full_xmin, full_xmax = float(np.min(vx)), float(np.max(vx))
    full_ymin, full_ymax = float(np.min(vy)), float(np.max(vy))
    if parity_mode:
        f_lo = min(full_xmin, full_ymin)
        f_hi = max(full_xmax, full_ymax)
        full_x_range = _pad_range_bounds(f_lo, f_hi, VISPY_FULL_MARGIN_FRAC)
        full_y_range = list(full_x_range)
    else:
        full_x_range = _pad_range_bounds(full_xmin, full_xmax, VISPY_FULL_MARGIN_FRAC)
        full_y_range = _pad_range_bounds(full_ymin, full_ymax, VISPY_FULL_MARGIN_FRAC)

    need_smart = (normalized_mode == "smart") or include_summary
    smart_active = False
    smart_x_range = full_x_range
    smart_y_range = full_y_range
    smart_outside_points = 0
    outside_structures = 0
    direction = ""

    if need_smart and vx.size >= VISPY_SMART_MIN_POINTS:
        x_smart, x_clo, x_chi = _axis_smart_core(vx, full_xmin, full_xmax)
        y_smart, y_clo, y_chi = _axis_smart_core(vy, full_ymin, full_ymax)
        if parity_mode:
            c_lo = min(x_clo, y_clo)
            c_hi = max(x_chi, y_chi)
            core_span = c_hi - c_lo
            full_span = max(full_xmax, full_ymax) - min(full_xmin, full_ymin)
            if core_span > 1e-12 and full_span > VISPY_SMART_SPAN_RATIO * core_span:
                smart_active = True
                smart_x_range = _pad_range_bounds(c_lo, c_hi, VISPY_SMART_MARGIN_FRAC)
                smart_y_range = list(smart_x_range)
        else:
            if x_smart or y_smart:
                smart_active = True
                smart_x_range = (
                    _pad_range_bounds(x_clo, x_chi, VISPY_SMART_MARGIN_FRAC)
                    if x_smart
                    else full_x_range
                )
                smart_y_range = (
                    _pad_range_bounds(y_clo, y_chi, VISPY_SMART_MARGIN_FRAC)
                    if y_smart
                    else full_y_range
                )

        if smart_active:
            out_mask = (
                (vx < smart_x_range[0])
                | (vx > smart_x_range[1])
                | (vy < smart_y_range[0])
                | (vy > smart_y_range[1])
            )
            smart_outside_points = int(np.count_nonzero(out_mask))
            if smart_outside_points == 0:
                smart_active = False
                smart_x_range = full_x_range
                smart_y_range = full_y_range
            elif include_summary:
                direction = _dominant_outlier_direction(
                    vx[out_mask], vy[out_mask], smart_x_range, smart_y_range
                )
                if structure_index is not None:
                    sidx_arr = np.asarray(structure_index, dtype=np.int64).reshape(-1)
                    if all_valid:
                        out_point_idx = np.flatnonzero(out_mask)
                    else:
                        out_point_idx = np.flatnonzero(valid_mask)[out_mask]
                    scale = max(1, int(row_scale or 1))
                    row_ids = out_point_idx // scale if scale > 1 else out_point_idx
                    row_ids = row_ids[row_ids < sidx_arr.size]
                    outside_structures = int(np.unique(sidx_arr[row_ids]).size) if row_ids.size else 0
                else:
                    outside_structures = smart_outside_points

    chosen_x = smart_x_range if (normalized_mode == "smart" and smart_active) else full_x_range
    chosen_y = smart_y_range if (normalized_mode == "smart" and smart_active) else full_y_range

    if not include_summary:
        return chosen_x, chosen_y

    summary = {
        "mode": normalized_mode,
        "smart_active": bool(smart_active),
        "outside_points": int(smart_outside_points),
        "smart_outside_points": int(smart_outside_points),
        "outside_structures": int(outside_structures),
        "direction": str(direction),
    }
    return chosen_x, chosen_y, summary


def _build_subpixel_lod_indices(
    x: np.ndarray,
    y: np.ndarray,
    x_range,
    y_range,
    *,
    active_indices=None,
    grid_size: int = VISPY_MAIN_LOD_GRID,
    filter_negative_sentinel: bool = True,
    draw_order=None,
) -> np.ndarray:
    """Build a uint32 sub-pixel deduplicated display IndexBuffer preserving sparse/outlier points."""
    x_arr = np.asarray(x).reshape(-1)
    y_arr = np.asarray(y).reshape(-1)
    if draw_order is not None and x_arr.size > 0:
        raw_ord = np.asarray(draw_order, dtype=np.int64).ravel()
        valid_ord = raw_ord[(raw_ord >= 0) & (raw_ord < x_arr.size)]
        if active_indices is None:
            active_indices = valid_ord.astype(np.uint32, copy=False)
        else:
            act_arr = np.asarray(active_indices, dtype=np.int64).ravel()
            keep = np.zeros(x_arr.size, dtype=bool)
            keep[act_arr[(act_arr >= 0) & (act_arr < x_arr.size)]] = True
            active_indices = valid_ord[keep[valid_ord]].astype(np.uint32, copy=False)
    if active_indices is None:
        n_active = min(int(x_arr.size), int(y_arr.size))
        ax = x_arr[:n_active]
        ay = y_arr[:n_active]
        global_ids = None
    else:
        act = np.asarray(active_indices, dtype=np.uint32).reshape(-1)
        ax = x_arr[act]
        ay = y_arr[act]
        global_ids = act
        n_active = int(act.size)

    if n_active == 0:
        return np.empty(0, dtype=np.uint32)

    valid = np.isfinite(ax) & np.isfinite(ay)
    if filter_negative_sentinel:
        valid &= ax > -10000
    x0, x1 = float(x_range[0]), float(x_range[1])
    y0, y1 = float(y_range[0]), float(y_range[1])
    in_view = valid & (ax >= x0) & (ax <= x1) & (ay >= y0) & (ay <= y1)
    out_view = valid & ~in_view

    grid = max(16, int(grid_size))
    slot_dtype = np.int32 if int(x_arr.size) < 2**31 - 1 else np.int64
    parts = []

    in_local = np.flatnonzero(in_view)
    if in_local.size:
        ix = ax[in_local]
        iy = ay[in_local]
        inv_dx = (grid - 1) / (x1 - x0) if x1 > x0 else 0.0
        inv_dy = (grid - 1) / (y1 - y0) if y1 > y0 else 0.0
        qx = np.clip(((ix - x0) * inv_dx).astype(np.int32), 0, grid - 1)
        qy = np.clip(((iy - y0) * inv_dy).astype(np.int32), 0, grid - 1)
        keys = qy.astype(np.int64) * grid + qx.astype(np.int64)
        slots = np.full(grid * grid, -1, dtype=slot_dtype)
        in_global = in_local.astype(slot_dtype, copy=False) if global_ids is None else global_ids[in_local].astype(slot_dtype, copy=False)
        slots[keys] = in_global
        parts.append(slots[slots >= 0].astype(np.uint32, copy=False))

    out_local = np.flatnonzero(out_view)
    if out_local.size:
        out_global = out_local.astype(np.uint32, copy=False) if global_ids is None else global_ids[out_local]
        if out_local.size <= 100_000:
            parts.append(out_global)
        else:
            ox = ax[out_local]
            oy = ay[out_local]
            ox0, ox1 = float(np.min(ox)), float(np.max(ox))
            oy0, oy1 = float(np.min(oy)), float(np.max(oy))
            oinv_dx = (grid - 1) / (ox1 - ox0) if ox1 > ox0 else 0.0
            oinv_dy = (grid - 1) / (oy1 - oy0) if oy1 > oy0 else 0.0
            oqx = np.clip(((ox - ox0) * oinv_dx).astype(np.int32), 0, grid - 1)
            oqy = np.clip(((oy - oy0) * oinv_dy).astype(np.int32), 0, grid - 1)
            okeys = oqy.astype(np.int64) * grid + oqx.astype(np.int64)
            oslots = np.full(grid * grid, -1, dtype=slot_dtype)
            oslots[okeys] = out_global.astype(slot_dtype, copy=False)
            parts.append(oslots[oslots >= 0].astype(np.uint32, copy=False))

    if not parts:
        return np.empty(0, dtype=np.uint32)
    if len(parts) == 1:
        return np.ascontiguousarray(parts[0], dtype=np.uint32)
    return np.ascontiguousarray(np.concatenate(parts), dtype=np.uint32)


def _segments_intersect_aabbs(
    rx0: np.ndarray,
    rx1: np.ndarray,
    ry0: np.ndarray,
    ry1: np.ndarray,
    polygon_xy: np.ndarray,
) -> np.ndarray:
    """Vectorized Liang-Barsky test: which of M cells intersect any edge of ``polygon_xy``."""
    m = int(rx0.size)
    n_edges = int(polygon_xy.shape[0])
    if m == 0 or n_edges == 0:
        return np.zeros(m, dtype=bool)

    p1 = np.asarray(polygon_xy, dtype=np.float64)
    p2 = np.roll(p1, -1, axis=0)
    dx = (p2[:, 0] - p1[:, 0])[None, :]  # (1, E)
    dy = (p2[:, 1] - p1[:, 1])[None, :]
    x1 = p1[:, 0][None, :]
    y1 = p1[:, 1][None, :]

    # Quick edge-vs-cell bbox reject before parametric clipping.
    ex0 = np.minimum(p1[:, 0], p2[:, 0])[None, :]
    ex1 = np.maximum(p1[:, 0], p2[:, 0])[None, :]
    ey0 = np.minimum(p1[:, 1], p2[:, 1])[None, :]
    ey1 = np.maximum(p1[:, 1], p2[:, 1])[None, :]
    alive = (
        (rx1[:, None] >= ex0)
        & (rx0[:, None] <= ex1)
        & (ry1[:, None] >= ey0)
        & (ry0[:, None] <= ey1)
    )
    if not np.any(alive):
        return np.zeros(m, dtype=bool)

    t0 = np.zeros((m, n_edges), dtype=np.float64)
    t1 = np.ones((m, n_edges), dtype=np.float64)

    for p, q in (
        (-dx, x1 - rx0[:, None]),
        (dx, rx1[:, None] - x1),
        (-dy, y1 - ry0[:, None]),
        (dy, ry1[:, None] - y1),
    ):
        zero_p = p == 0.0
        alive &= (~zero_p) | (q >= 0.0)
        safe_p = np.where(zero_p, 1.0, p)
        r = q / safe_p
        neg_p = p < 0.0
        pos_p = p > 0.0
        t0 = np.where(neg_p & (r > t0), r, t0)
        t1 = np.where(pos_p & (r < t1), r, t1)

    hits = alive & (t0 <= t1)
    return np.any(hits, axis=1)


class SpatialBinIndex:
    """Outlier-resilient 128x128 2D CSR spatial index for O(1) picking and polygon culling."""

    def __init__(
        self,
        grid_size: int,
        x_edges: np.ndarray,
        y_edges: np.ndarray,
        offsets: np.ndarray,
        point_ids: np.ndarray,
    ):
        self.grid_size = int(grid_size)
        self.x_edges = x_edges
        self.y_edges = y_edges
        self.offsets = offsets
        self.point_ids = point_ids
        self._x_tol = 1e-7 * max(1.0, float(x_edges[-1] - x_edges[0])) if x_edges.size >= 2 else 1e-7
        self._y_tol = 1e-7 * max(1.0, float(y_edges[-1] - y_edges[0])) if y_edges.size >= 2 else 1e-7

    @staticmethod
    def _build_axis_bins(values: np.ndarray, grid_size: int) -> tuple[np.ndarray, np.ndarray]:
        vmin = float(np.min(values))
        vmax = float(np.max(values))
        span = vmax - vmin
        if not np.isfinite(span) or span <= 0.0:
            edges = np.full(grid_size + 1, vmin, dtype=np.float64)
            return np.zeros(values.size, dtype=np.int32), edges

        use_core = False
        core_lo, core_hi = vmin, vmax
        if values.size >= VISPY_SMART_MIN_POINTS and grid_size >= 4:
            is_smart, clo, chi = _axis_smart_core(values, vmin, vmax)
            if is_smart and (chi - clo) > 1e-12:
                use_core = True
                core_lo, core_hi = clo, chi

        if use_core:
            n_inner = grid_size - 2
            edges = np.empty(grid_size + 1, dtype=np.float64)
            edges[0] = vmin
            edges[1:-1] = np.linspace(core_lo, core_hi, n_inner + 1, dtype=np.float64)
            edges[-1] = vmax
            inv_step = n_inner / (core_hi - core_lo)
            bins = np.floor((values.astype(np.float64, copy=False) - core_lo) * inv_step).astype(np.int32) + 1
            bins = np.where(values < core_lo, 0, np.where(values >= core_hi, grid_size - 1, bins))
            bins = np.clip(bins, 0, grid_size - 1)
        else:
            edges = np.linspace(vmin, vmax, grid_size + 1, dtype=np.float64)
            inv_step = grid_size / span
            bins = np.floor((values.astype(np.float64, copy=False) - vmin) * inv_step).astype(np.int32)
            bins = np.clip(bins, 0, grid_size - 1)
        return bins, edges

    @classmethod
    def build(
        cls,
        x: np.ndarray,
        y: np.ndarray,
        grid_size: int = SPATIAL_BIN_GRID_SIZE,
        *,
        filter_negative_sentinel: bool = True,
    ) -> "SpatialBinIndex":
        t0 = time.perf_counter()
        x_arr = np.asarray(x).reshape(-1)
        y_arr = np.asarray(y).reshape(-1)
        n = min(int(x_arr.size), int(y_arr.size))
        grid = max(4, min(255, int(grid_size)))
        if n == 0:
            return cls(
                grid,
                np.zeros(grid + 1, dtype=np.float64),
                np.zeros(grid + 1, dtype=np.float64),
                np.zeros(grid * grid + 1, dtype=np.int64),
                np.empty(0, dtype=np.int32),
            )

        x_arr = x_arr[:n]
        y_arr = y_arr[:n]
        valid = np.isfinite(x_arr) & np.isfinite(y_arr)
        if filter_negative_sentinel:
            valid &= x_arr > -10000
        all_valid = bool(np.all(valid))
        if all_valid:
            vx, vy = x_arr, y_arr
            valid_idx = None
        else:
            valid_idx = np.flatnonzero(valid)
            if valid_idx.size == 0:
                return cls(
                    grid,
                    np.zeros(grid + 1, dtype=np.float64),
                    np.zeros(grid + 1, dtype=np.float64),
                    np.zeros(grid * grid + 1, dtype=np.int64),
                    np.empty(0, dtype=np.int32),
                )
            vx = x_arr[valid_idx]
            vy = y_arr[valid_idx]

        bx, x_edges = cls._build_axis_bins(vx, grid)
        by, y_edges = cls._build_axis_bins(vy, grid)
        cell_ids = (by * grid + bx).astype(np.uint16, copy=False)
        order = np.argsort(cell_ids, kind="stable")
        counts = np.bincount(cell_ids, minlength=grid * grid)
        offsets = np.empty(grid * grid + 1, dtype=np.int64)
        offsets[0] = 0
        np.cumsum(counts, out=offsets[1:])
        id_dtype = np.int32 if n < 2**31 - 1 else np.int64
        if valid_idx is None:
            point_ids = order.astype(id_dtype, copy=False)
        else:
            point_ids = valid_idx[order].astype(id_dtype, copy=False)

        _vispy_perf_log(
            "spatial.build",
            points=int(point_ids.size),
            grid=grid,
            ms=f"{_elapsed_ms(t0):.3f}",
        )
        return cls(grid, x_edges, y_edges, offsets, point_ids)

    def _gather_cells(self, cell_indices: np.ndarray) -> np.ndarray:
        if cell_indices.size == 0:
            return np.empty(0, dtype=self.point_ids.dtype)
        starts = self.offsets[cell_indices]
        ends = self.offsets[cell_indices + 1]
        lengths = ends - starts
        nonempty = lengths > 0
        if not np.any(nonempty):
            return np.empty(0, dtype=self.point_ids.dtype)
        starts = starts[nonempty]
        lengths = lengths[nonempty]
        if starts.size == 1:
            return self.point_ids[int(starts[0]) : int(starts[0] + lengths[0])]
        total = int(np.sum(lengths))
        offsets = np.arange(total, dtype=np.int64) - np.repeat(np.cumsum(lengths) - lengths, lengths)
        gather_idx = np.repeat(starts, lengths) + offsets
        return self.point_ids[gather_idx]

    def query_rect(self, x0: float, x1: float, y0: float, y1: float) -> np.ndarray:
        if self.point_ids.size == 0:
            return np.empty(0, dtype=self.point_ids.dtype)
        qx0 = float(min(x0, x1)) - self._x_tol
        qx1 = float(max(x0, x1)) + self._x_tol
        qy0 = float(min(y0, y1)) - self._y_tol
        qy1 = float(max(y0, y1)) + self._y_tol
        xb = np.flatnonzero((self.x_edges[1:] >= qx0) & (self.x_edges[:-1] <= qx1))
        if xb.size == 0:
            return np.empty(0, dtype=self.point_ids.dtype)
        yb = np.flatnonzero((self.y_edges[1:] >= qy0) & (self.y_edges[:-1] <= qy1))
        if yb.size == 0:
            return np.empty(0, dtype=self.point_ids.dtype)
        cells = (yb[:, None] * self.grid_size + xb[None, :]).ravel()
        return self._gather_cells(cells)

    def query_polygon_cells(
        self,
        polygon_xy: np.ndarray,
        pip_func,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Classify overlapping non-empty cells into bulk-accepted interior and boundary candidates."""
        empty = np.empty(0, dtype=self.point_ids.dtype)
        if self.point_ids.size == 0:
            return empty, empty

        px = polygon_xy[:, 0]
        py = polygon_xy[:, 1]
        xmin, xmax = float(np.min(px)), float(np.max(px))
        ymin, ymax = float(np.min(py)), float(np.max(py))
        xb = np.flatnonzero((self.x_edges[1:] >= xmin - self._x_tol) & (self.x_edges[:-1] <= xmax + self._x_tol))
        if xb.size == 0:
            return empty, empty
        yb = np.flatnonzero((self.y_edges[1:] >= ymin - self._y_tol) & (self.y_edges[:-1] <= ymax + self._y_tol))
        if yb.size == 0:
            return empty, empty

        grid_x = np.broadcast_to(xb[None, :], (yb.size, xb.size)).ravel()
        grid_y = np.broadcast_to(yb[:, None], (yb.size, xb.size)).ravel()
        cells = grid_y * self.grid_size + grid_x
        counts = self.offsets[cells + 1] - self.offsets[cells]
        nonempty = counts > 0
        if not np.any(nonempty):
            return empty, empty

        cells = cells[nonempty]
        grid_x = grid_x[nonempty]
        grid_y = grid_y[nonempty]

        # Inflate cell rects slightly so points on exact float-rounded bin borders are never miscategorized.
        rx0 = self.x_edges[grid_x] - self._x_tol
        rx1 = self.x_edges[grid_x + 1] + self._x_tol
        ry0 = self.y_edges[grid_y] - self._y_tol
        ry1 = self.y_edges[grid_y + 1] + self._y_tol

        # Bound the cell-by-edge temporaries without approximating the lasso.
        batch_size = max(1, 262144 // len(polygon_xy))
        boundary_mask = np.empty(cells.size, dtype=bool)
        for start in range(0, cells.size, batch_size):
            batch = slice(start, start + batch_size)
            boundary_mask[batch] = _segments_intersect_aabbs(
                rx0[batch], rx1[batch], ry0[batch], ry1[batch], polygon_xy
            )
        boundary_cells = cells[boundary_mask]
        non_boundary_mask = ~boundary_mask

        accepted = empty
        if np.any(non_boundary_mask):
            nb_cells = cells[non_boundary_mask]
            centers = np.column_stack(
                [
                    0.5 * (self.x_edges[grid_x[non_boundary_mask]] + self.x_edges[grid_x[non_boundary_mask] + 1]),
                    0.5 * (self.y_edges[grid_y[non_boundary_mask]] + self.y_edges[grid_y[non_boundary_mask] + 1]),
                ]
            )
            inside_cells = nb_cells[np.asarray(pip_func(centers, polygon_xy), dtype=bool)]
            if inside_cells.size:
                accepted = self._gather_cells(inside_cells)

        boundary_pts = self._gather_cells(boundary_cells) if boundary_cells.size else empty
        return accepted, boundary_pts


def _midpoint_minor_ticks(major_fracs: np.ndarray) -> np.ndarray:
    """Compute at most one clean midpoint minor tick between consecutive kept major ticks."""
    arr = np.asarray(major_fracs, dtype=float).reshape(-1)
    if arr.size < 2:
        return np.empty(0, dtype=float)
    ordered = np.sort(arr)
    mids = 0.5 * (ordered[:-1] + ordered[1:])
    return mids[(mids >= 0.0) & (mids <= 1.0)]


class _CompactAxisTicker(Ticker):
    """Limit labelled ticks to the pixels available in a preview axis."""

    _MIN_LABEL_SPACING = 72.0
    _MAX_LABELS = 4

    def _get_tick_frac_labels(self):
        major, _minor, labels = super()._get_tick_frac_labels()
        empty_minor = np.empty(0, dtype=float)
        if len(labels) <= 2:
            return major, empty_minor, labels

        axis_length = float(np.linalg.norm(self.axis.pos[1] - self.axis.pos[0]))
        max_labels = max(
            2,
            min(
                self._MAX_LABELS,
                int(axis_length // self._MIN_LABEL_SPACING) + 1,
            ),
        )
        if len(labels) <= max_labels:
            return major, empty_minor, labels

        if len(labels) >= max_labels + 2:
            # Avoid clipping long numeric labels at the thumbnail boundaries.
            keep = np.linspace(1, len(labels) - 2, max_labels, dtype=np.int64)
        else:
            keep = np.linspace(0, len(labels) - 1, max_labels, dtype=np.int64)
        return major[keep], empty_minor, [labels[int(index)] for index in keep]


class _ReadableAxisTicker(Ticker):
    """Keep full-size axis labels from running into each other.

    Drops labels with a regular stride so the remaining ones stay evenly
    spaced; vertical axes need less room than horizontal ones. Emits at most
    one midpoint minor tick between consecutive kept major ticks.
    """

    _MIN_HORIZONTAL_SPACING = 64.0
    _MIN_VERTICAL_SPACING = 28.0

    def _get_tick_frac_labels(self):
        major, _minor, labels = super()._get_tick_frac_labels()
        major = np.asarray(major, dtype=float)
        if len(labels) <= 2:
            return major, _midpoint_minor_ticks(major), labels
        delta = np.asarray(self.axis.pos[1], dtype=float) - np.asarray(self.axis.pos[0], dtype=float)
        axis_length = float(np.linalg.norm(delta))
        orientation = getattr(self.axis, "orientation", None)
        if orientation in ("left", "right"):
            vertical = True
        elif orientation in ("bottom", "top"):
            vertical = False
        else:
            vertical = bool(abs(float(delta[1])) > abs(float(delta[0])))
        if axis_length > 40.0:
            edge_pad_px = 8.0 if vertical else 12.0
            edge_frac = min(0.08, edge_pad_px / axis_length)
            interior = np.flatnonzero((major >= edge_frac) & (major <= (1.0 - edge_frac)))
            if interior.size >= 2:
                major = major[interior]
                labels = [labels[int(index)] for index in interior]
        spacing = self._MIN_VERTICAL_SPACING if vertical else self._MIN_HORIZONTAL_SPACING
        max_labels = max(2, int(axis_length // spacing) + 1)
        if len(labels) <= max_labels:
            return major, _midpoint_minor_ticks(major), labels
        stride = int(np.ceil(len(labels) / max_labels))
        keep = np.arange(0, len(labels), stride, dtype=np.int64)
        kept_major = major[keep]
        return kept_major, _midpoint_minor_ticks(kept_major), [labels[int(index)] for index in keep]


def _set_compact_axis_ticks(axis_widget, compact: bool) -> None:
    """Switch an AxisWidget between normal and preview label density."""
    axis = axis_widget.axis
    wanted = _CompactAxisTicker if compact else _ReadableAxisTicker
    if type(axis.ticker) is wanted:
        return
    anchors = getattr(axis.ticker, "_anchors", None)
    axis.ticker = wanted(axis, anchors=anchors)
    axis._need_update = True
    axis.update()


def _vispy_perf_enabled():
    return os.environ.get("NEPKIT_VISPY_PERF", "").strip().lower() in {"1", "true", "yes", "on"}


def _vispy_perf_log(message, **values):
    if not _vispy_perf_enabled():
        return
    payload = " ".join(f"{key}={value}" for key, value in values.items())
    logger.debug(f"[vispy-perf] {message} {payload}".rstrip())


def _elapsed_ms(start):
    return (time.perf_counter() - start) * 1000


class _LassoOverlay(QWidget):
    """Paint lasso feedback without asking VisPy to redraw point clouds."""

    def __init__(self, parent):
        super().__init__(parent)
        self._points = []
        self._path = QPainterPath()
        self._pen = QPen(QColor(palette.PLOT_SELECTED), 1.6)
        self._fill_brush = QBrush(QColor(247, 103, 7, 22))
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WA_NoSystemBackground, True)
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.hide()

    def clear_points(self):
        self._points = []
        self._path = QPainterPath()
        self.update()

    def append_point(self, point):
        pt = QPointF(float(point[0]), float(point[1]))
        if not self._points:
            self._path = QPainterPath()
            self._path.moveTo(pt)
        else:
            self._path.lineTo(pt)
        self._points.append(pt)
        self.update()

    def set_points(self, points):
        self._points = [QPointF(float(x), float(y)) for x, y in points]
        self._path = QPainterPath()
        if self._points:
            self._path.moveTo(self._points[0])
            for pt in self._points[1:]:
                self._path.lineTo(pt)
        self.update()

    def paintEvent(self, _event):
        if len(self._points) < 2:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setPen(self._pen)
        if len(self._points) >= 3:
            painter.setBrush(self._fill_brush)
        else:
            painter.setBrush(Qt.NoBrush)
        painter.drawPath(self._path)


class DatasetGpuCache:
    """Cache full plot arrays, smart ranges, metrics, LOD indices, and preview rasters."""

    def __init__(self):
        self._arrays = {}
        self._previews = {}
        self._ranges = {}
        self._metrics = {}
        self._lod_indices = {}

    def clear(self):
        self._arrays.clear()
        self._previews.clear()
        self._ranges.clear()
        self._metrics.clear()
        self._lod_indices.clear()

    def position_signature(self, dataset):
        data = getattr(dataset, "data", None)
        group_array = getattr(dataset, "group_array", None)
        raw_x = getattr(dataset, "__dict__", {}).get("x")
        raw_y = getattr(dataset, "__dict__", {}).get("y")
        all_data = getattr(data, "all_data", None)
        if all_data is None:
            all_data = getattr(dataset, "__dict__", {}).get("all_data")
        source_x = all_data if all_data is not None else raw_x
        source_y = all_data if all_data is not None else raw_y
        return (
            id(dataset),
            int(getattr(dataset, "_plot_coord_version", getattr(dataset, "_content_version", 0)) or 0),
            id(source_x),
            id(source_y),
            id(getattr(group_array, "all_data", None)),
            np.shape(source_x if source_x is not None else ()),
            np.shape(getattr(group_array, "all_data", ())),
        )

    def dataset_version(self, dataset):
        data = getattr(dataset, "data", None)
        group_array = getattr(dataset, "group_array", None)
        return (
            getattr(data, "version", 0),
            getattr(group_array, "version", 0),
            getattr(data, "num", None),
            getattr(group_array, "num", None),
            np.shape(getattr(data, "all_data", ())),
            np.shape(getattr(group_array, "all_data", ())),
        )

    def arrays(self, dataset):
        signature = self.position_signature(dataset)
        cached = self._arrays.get(signature)
        if cached is not None:
            return cached

        if hasattr(dataset, "all_data"):
            data = np.asarray(dataset.all_data)
            if data.ndim < 2 or data.shape[1] < 2:
                x = data.reshape(-1)
                y = x
                group_array = getattr(dataset, "group_array", None)
                if group_array is not None and hasattr(group_array, "all_data"):
                    structure_index = np.asarray(group_array.all_data, dtype=np.int32).reshape(-1)
                else:
                    structure_index = np.arange(x.size, dtype=np.int32)
            else:
                cols = data.shape[1] // 2
                y = data[:, dataset.y_cols].ravel()
                group_array = getattr(dataset, "group_array", None)
                if group_array is not None and hasattr(group_array, "all_data"):
                    structure_index = np.asarray(group_array.all_data, dtype=np.int32).repeat(cols)
                elif hasattr(dataset, "structure_index"):
                    structure_index = np.asarray(dataset.structure_index, dtype=np.int32).reshape(-1)
                else:
                    structure_index = np.arange(data.shape[0], dtype=np.int32).repeat(cols)
                x = structure_index if getattr(dataset, "prediction_only", False) else plot_x_coordinates(dataset, data)
        else:
            x = np.asarray(getattr(dataset, "x", np.empty(0, dtype=np.float32))).reshape(-1)
            y = np.asarray(getattr(dataset, "y", np.empty(0, dtype=np.float32))).reshape(-1)
            if hasattr(dataset, "structure_index"):
                structure_index = np.asarray(dataset.structure_index, dtype=np.int32).reshape(-1)
            else:
                structure_index = np.arange(min(x.size, y.size), dtype=np.int32)

        cached = (x, y, structure_index)
        dataset_id = id(dataset)
        for key in list(self._arrays):
            if key[0] == dataset_id and key != signature:
                self._arrays.pop(key, None)
        self._arrays[signature] = cached
        return cached

    def active_indices(self, dataset):
        data = getattr(dataset, "data", None)
        mask = getattr(data, "mask_array", None)
        if mask is None:
            return None
        mask = np.asarray(mask, dtype=bool).reshape(-1)
        if mask.size == 0 or bool(np.all(mask)):
            return None
        all_data = np.asarray(dataset.all_data)
        if all_data.ndim < 2 or all_data.shape[1] < 2:
            return np.nonzero(mask)[0].astype(np.uint32, copy=False)
        cols = all_data.shape[1] // 2
        rows = np.nonzero(mask)[0].astype(np.uint32, copy=False)
        offsets = np.arange(cols, dtype=np.uint32)
        return (rows[:, None] * np.uint32(cols) + offsets[None, :]).ravel()

    @staticmethod
    def _use_negative_sentinel(dataset) -> bool:
        return not bool(getattr(dataset, "disable_negative_sentinel", False))

    def data_range(
        self,
        x,
        y,
        parity_mode,
        range_mode="full",
        *,
        filter_negative_sentinel: bool = True,
    ):
        return compute_smart_data_range(
            x,
            y,
            bool(parity_mode),
            range_mode=range_mode,
            include_summary=False,
            filter_negative_sentinel=filter_negative_sentinel,
        )

    def _range_bundle(self, dataset, parity_mode: bool):
        use_sentinel = self._use_negative_sentinel(dataset)
        key = (
            self.position_signature(dataset),
            self.dataset_version(dataset),
            bool(parity_mode),
            bool(use_sentinel),
        )
        cached = self._ranges.get(key)
        if cached is not None:
            return cached

        x, y, structure_index = self.arrays(dataset)
        active = self.active_indices(dataset)
        if active is not None:
            ax = x[active]
            ay = y[active]
            asidx = structure_index[active] if structure_index.size >= x.size else None
        else:
            ax = x
            ay = y
            asidx = structure_index if structure_index.size >= x.size else None

        smart_xr, smart_yr, smart_summary = compute_smart_data_range(
            ax,
            ay,
            bool(parity_mode),
            range_mode="smart",
            structure_index=asidx,
            include_summary=True,
            filter_negative_sentinel=use_sentinel,
        )
        full_xr, full_yr = compute_smart_data_range(
            ax,
            ay,
            bool(parity_mode),
            range_mode="full",
            include_summary=False,
            filter_negative_sentinel=use_sentinel,
        )
        bundle = {
            "smart": (smart_xr, smart_yr),
            "full": (full_xr, full_yr),
            "summary": smart_summary,
        }
        dataset_id = id(dataset)
        for existing in list(self._ranges):
            if existing[0][0] == dataset_id and existing != key:
                self._ranges.pop(existing, None)
        self._ranges[key] = bundle
        return bundle

    def dataset_range_and_summary(self, dataset, parity_mode: bool, range_mode: str = "smart"):
        normalized = _normalize_range_mode(range_mode)
        bundle = self._range_bundle(dataset, bool(parity_mode))
        x_range, y_range = bundle[normalized]
        summary = dict(bundle["summary"])
        summary["mode"] = normalized
        return list(x_range), list(y_range), summary

    def dataset_range(self, dataset, parity_mode: bool, range_mode: str = "smart"):
        normalized = _normalize_range_mode(range_mode)
        bundle = self._range_bundle(dataset, bool(parity_mode))
        x_range, y_range = bundle[normalized]
        return list(x_range), list(y_range)

    def main_display_indices(self, dataset, parity_mode: bool, range_mode: str = "smart", active_indices=None):
        x, y, _ = self.arrays(dataset)
        active = self.active_indices(dataset) if active_indices is None else active_indices
        active_count = int(x.size) if active is None else int(np.asarray(active).size)
        if active_count <= VISPY_MAIN_LOD_THRESHOLD:
            return active

        normalized = _normalize_range_mode(range_mode)
        use_sentinel = self._use_negative_sentinel(dataset)
        draw_order = getattr(dataset, "point_draw_order", None)
        color_ver = int(getattr(dataset, "_color_version", 0) or 0) if draw_order is not None else 0
        lod_key = (
            self.position_signature(dataset),
            self.dataset_version(dataset),
            bool(parity_mode),
            normalized,
            bool(use_sentinel),
            color_ver,
        )
        cached = self._lod_indices.get(lod_key)
        if cached is not None:
            return cached

        t0 = time.perf_counter()
        x_range, y_range = self.dataset_range(dataset, parity_mode, normalized)
        lod = _build_subpixel_lod_indices(
            x,
            y,
            x_range,
            y_range,
            active_indices=active,
            grid_size=VISPY_MAIN_LOD_GRID,
            filter_negative_sentinel=use_sentinel,
            draw_order=draw_order,
        )
        dataset_id = id(dataset)
        for existing in list(self._lod_indices):
            if existing[0][0] == dataset_id and existing != lod_key:
                self._lod_indices.pop(existing, None)
        self._lod_indices[lod_key] = lod
        _vispy_perf_log(
            "lod.build",
            title=getattr(dataset, "title", ""),
            active=active_count,
            kept=int(lod.size),
            mode=normalized,
            ms=f"{_elapsed_ms(t0):.3f}",
        )
        return lod

    def metrics(self, dataset, *, allow_dataset_formatter: bool = False) -> dict:
        key = (
            self.position_signature(dataset),
            self.dataset_version(dataset),
            bool(allow_dataset_formatter),
        )
        cached = self._metrics.get(key)
        if cached is not None:
            return dict(cached)

        raw_title = str(getattr(dataset, "title", "") or "")
        display_title = _humanize_dataset_title(raw_title, getattr(dataset, "display_title", None))
        parity = is_parity_plot(dataset)
        prediction_only = bool(getattr(dataset, "prediction_only", False))
        unit, scale = _dataset_metric_unit_and_scale(raw_title)

        result = {
            "title": raw_title,
            "display_title": display_title,
            "unit": unit,
            "parity": parity,
            "prediction_only": prediction_only,
            "has_metrics": False,
            "rmse": None,
            "rmse_text": "",
            "mae": None,
            "mae_text": "",
            "r2": None,
            "r2_text": "",
        }

        if parity and getattr(dataset, "show_rmse", True):
            x, y, _ = self.arrays(dataset)
            active = self.active_indices(dataset)
            ax = x if active is None else x[active]
            ay = y if active is None else y[active]
            n_total = min(int(ax.size), int(ay.size))
            if n_total > 0:
                # Single-pass chunked accumulation keeps peak memory < 4 MB even for 15M force points.
                chunk_size = 262144
                count = 0
                sum_sq_err = 0.0
                sum_abs_err = 0.0
                sum_x = 0.0
                sum_x2 = 0.0
                for start in range(0, n_total, chunk_size):
                    stop = min(n_total, start + chunk_size)
                    cx = ax[start:stop]
                    cy = ay[start:stop]
                    mask = np.isfinite(cx) & np.isfinite(cy)
                    if self._use_negative_sentinel(dataset):
                        mask &= cx > -10000
                    if not np.any(mask):
                        continue
                    vx = np.asarray(cx[mask], dtype=np.float64)
                    vy = np.asarray(cy[mask], dtype=np.float64)
                    diff = vy - vx
                    count += int(vx.size)
                    sum_sq_err += float(np.dot(diff, diff))
                    sum_abs_err += float(np.sum(np.abs(diff)))
                    sum_x += float(np.sum(vx))
                    sum_x2 += float(np.dot(vx, vx))

                if count > 0:
                    rmse = float(np.sqrt(sum_sq_err / count))
                    mae = float(sum_abs_err / count)
                    mean_x = sum_x / count
                    ss_tot = max(0.0, sum_x2 - count * mean_x * mean_x)
                    if ss_tot > 1e-30:
                        r2 = float(1.0 - sum_sq_err / ss_tot)
                    else:
                        r2 = None

                    smart_rmse_text, smart_rmse_unit = format_smart_metric_value(rmse, raw_title)
                    if (
                        allow_dataset_formatter
                        and callable(getattr(dataset, "get_formart_rmse", None))
                        and np.isfinite(rmse)
                        and abs(rmse) < 1.0
                    ):
                        rmse_text = str(dataset.get_formart_rmse() or "").strip()
                        effective_unit = unit
                    else:
                        rmse_text = smart_rmse_text
                        effective_unit = smart_rmse_unit
                    mae_text, _mae_unit = format_smart_metric_value(mae, raw_title)
                    r2_text = f"{r2:.4f}" if (r2 is not None and np.isfinite(r2)) else "—"

                    result.update(
                        {
                            "unit": effective_unit,
                            "has_metrics": True,
                            "rmse": rmse,
                            "rmse_text": rmse_text,
                            "mae": mae,
                            "mae_text": mae_text,
                            "r2": r2,
                            "r2_text": r2_text,
                        }
                    )

        dataset_id = id(dataset)
        for existing in list(self._metrics):
            if existing[0][0] == dataset_id and existing != key:
                self._metrics.pop(existing, None)
        self._metrics[key] = result
        return dict(result)

    def preview(self, dataset, color, parity_mode, active_indices=None, range_mode="full"):
        normalized_mode = _normalize_range_mode(range_mode)
        color_arr = np.asarray(color, dtype=np.float32).reshape(-1)
        color_key = tuple(float(v) for v in color_arr[:4])
        preview_signature = (
            self.position_signature(dataset),
            self.dataset_version(dataset),
            color_key,
            bool(parity_mode),
            normalized_mode,
            VISPY_PREVIEW_WIDTH,
            VISPY_PREVIEW_HEIGHT,
        )
        cached = self._previews.get(preview_signature)
        if cached is not None:
            return cached

        t0 = time.perf_counter()
        x, y, _structure_index = self.arrays(dataset)
        if active_indices is not None:
            active_indices = np.asarray(active_indices, dtype=np.int64)
            x = x[active_indices]
            y = y[active_indices]

        use_sentinel = self._use_negative_sentinel(dataset)
        x_range, y_range = self.data_range(
            x,
            y,
            parity_mode,
            range_mode=normalized_mode,
            filter_negative_sentinel=use_sentinel,
        )
        pixels = self.preview_pixels(
            x,
            y,
            x_range,
            y_range,
            filter_negative_sentinel=use_sentinel,
        )
        counts = np.bincount(pixels, minlength=VISPY_PREVIEW_WIDTH * VISPY_PREVIEW_HEIGHT)
        counts = counts.reshape(VISPY_PREVIEW_HEIGHT, VISPY_PREVIEW_WIDTH).astype(np.int32)
        image = np.zeros((*counts.shape, 4), dtype=np.uint8)
        image[..., :3] = np.clip(color_arr[:3] * 255, 0, 255).astype(np.uint8)
        opacity = max(0.85, float(color_arr[3])) if color_arr.size >= 4 else 1.0
        image[..., 3] = self.preview_alpha(counts, opacity)
        cached = (image, x_range, y_range, counts)
        dataset_id = id(dataset)
        for key in list(self._previews):
            if key[0][0] == dataset_id and key != preview_signature:
                self._previews.pop(key, None)
        self._previews[preview_signature] = cached
        _vispy_perf_log(
            "preview.raster",
            title=getattr(dataset, "title", ""),
            points=int(np.asarray(x).size),
            mode=normalized_mode,
            width=VISPY_PREVIEW_WIDTH,
            height=VISPY_PREVIEW_HEIGHT,
            ms=f"{_elapsed_ms(t0):.3f}",
        )
        return cached

    @staticmethod
    def preview_pixels(x, y, x_range, y_range, *, filter_negative_sentinel: bool = True):
        """Map finite points to the shared preview histogram."""
        mask = np.isfinite(x) & np.isfinite(y)
        if filter_negative_sentinel:
            mask &= x > -10000
        x_min, x_max = x_range
        y_min, y_max = y_range
        px = ((x[mask] - x_min) / (x_max - x_min) * (VISPY_PREVIEW_WIDTH - 1)).astype(np.int64)
        py = ((y[mask] - y_min) / (y_max - y_min) * (VISPY_PREVIEW_HEIGHT - 1)).astype(np.int64)
        valid = (px >= 0) & (px < VISPY_PREVIEW_WIDTH) & (py >= 0) & (py < VISPY_PREVIEW_HEIGHT)
        return py[valid] * VISPY_PREVIEW_WIDTH + px[valid]

    @staticmethod
    def preview_alpha(counts, opacity):
        """Keep isolated samples visible while retaining logarithmic density contrast."""
        occupied = counts > 0
        alpha = np.zeros(counts.shape, dtype=np.uint8)
        alpha[occupied] = np.minimum(255, (160 + np.log1p(counts[occupied]) * 36) * opacity)
        return maximum_filter(alpha, footprint=_PREVIEW_DISC_FOOTPRINT, mode="constant")


def _ordered_display_indices(dataset, display_indices, total_points: int):
    """Preserve dataset-provided draw order (e.g., high-error or highlighted points on top)."""
    raw_order = getattr(dataset, "point_draw_order", None)
    if raw_order is None or total_points <= 0:
        return display_indices
    order = np.asarray(raw_order, dtype=np.int64).ravel()
    if order.size == 0:
        return np.empty(0, dtype=np.uint32)
    valid_order = order[(order >= 0) & (order < total_points)]
    if display_indices is None:
        return valid_order.astype(np.uint32, copy=False)
    disp = np.asarray(display_indices, dtype=np.int64).ravel()
    if disp.size == 0:
        return np.empty(0, dtype=np.uint32)
    keep = np.zeros(total_points, dtype=bool)
    keep[disp[(disp >= 0) & (disp < total_points)]] = True
    return valid_order[keep[valid_order]].astype(np.uint32, copy=False)


class MainPlotView:
    """Render the active plot as a real interactive scatter visual."""

    def __init__(self, cache: DatasetGpuCache, range_mode: str = "smart"):
        self.cache = cache
        self.range_mode = _normalize_range_mode(range_mode)

    def render(self, plot, dataset, brush, pen, marker_size, layer_key, cache_signature, index_signature):
        x, y, structure_index = self.cache.arrays(dataset)
        active_indices = self.cache.active_indices(dataset)
        display_indices = self.cache.main_display_indices(
            dataset,
            plot.parity_mode,
            self.range_mode,
            active_indices=active_indices,
        )
        display_indices = _ordered_display_indices(dataset, display_indices, int(np.asarray(x).size))
        view_range = self.cache.dataset_range(dataset, plot.parity_mode, self.range_mode)
        resolved_brush, resolved_pen = resolve_default_scatter_style(brush, pen)
        point_colors = getattr(dataset, "point_colors", None)
        plot.set_preview_visible(False)
        return plot.scatter(
            x,
            y,
            data=structure_index,
            brush=resolved_brush,
            pen=resolved_pen,
            point_colors=point_colors,
            symbol='o',
            size=marker_size,
            layer_key=layer_key,
            cache_signature=cache_signature,
            indices=display_indices,
            index_signature=index_signature,
            view_range=view_range,
        )


class PreviewPlotView:
    """Render inactive plots as cached full-data preview images plus overlays."""

    def __init__(self, cache: DatasetGpuCache, range_mode: str = "smart"):
        self.cache = cache
        self.range_mode = _normalize_range_mode(range_mode)

    def render(self, plot, dataset, brush, pen, marker_size):
        face_color = np.asarray(plot.convert_color(brush), dtype=np.float32).reshape(-1)
        if face_color.size < 4 or face_color[3] <= 0.1:
            color = plot.convert_color(pen)
        else:
            color = face_color
        active_indices = self.cache.active_indices(dataset)
        image, x_range, y_range, counts = self.cache.preview(
            dataset,
            color,
            plot.parity_mode,
            active_indices=active_indices,
            range_mode=self.range_mode,
        )
        plot.set_preview_image(image, x_range, y_range, counts)
        return plot._preview_image


class ViewBoxWidget(scene.Widget):

    """Composite widget combining axes, scatter visuals, and overlays for a single subplot.
    """
    def __init__(self, title, full_detail: bool = False, *args, **kwargs):
        """Initialise the widget layout, axes, and default visuals.
        
        Parameters
        ----------
        title : str
            Title label rendered above the view.
        *args : tuple
            Positional arguments forwarded to :class:`vispy.scene.Widget`.
        **kwargs : dict
            Keyword arguments forwarded to :class:`vispy.scene.Widget`.
        """
        super(ViewBoxWidget, self).__init__(*args, **kwargs)

        self.unfreeze()
        self.grid = self.add_grid(margin=0)

        self.grid.spacing = 0
        self._raw_title = str(title or "")
        self._header_text = self._raw_title
        self.title_label = scene.Label(title, color=palette.PLOT_TITLE, font_size=10, bold=True)
        self.title_label.height_max = 30
        self.grid.add_widget(self.title_label, row=0, col=0, col_span=3)

        self.right_padding = self.grid.add_widget(row=1, col=2, row_span=1)
        self.right_padding.width_max = 6
        self._view = self.grid.add_view(
            row=1,
            col=1,
            bgcolor=palette.PLOT_BACKGROUND,
            border_color=palette.PLOT_BORDER,
        )

        self._view.camera = scene.cameras.PanZoomCamera()
        self._view.camera.interactive = False

        self.xaxis = None
        self.yaxis = None
        self.text = None
        self._x_label = ""
        self._y_label = ""
        self._rmse_text = ""
        self._full_detail = False
        self._external_chrome = False
        self._updating_view_decorations = False

        self.data = np.array([])

        # Configurable marker antialias and size
        try:
            self.marker_antialias = Config.getfloat("widget", "vispy_marker_antialias", 0.5)
        except Exception:
            self.marker_antialias = 0.5
        try:
            self.marker_size_default = Config.getint("widget", "vispy_marker_size", 6)
        except Exception:
            self.marker_size_default = 6

        self.picking_filter = MarkerPickingFilter()

        self._scatter = None
        self._scatter_layers = {}
        self._scatter_signatures = {}
        self._scatter_index_signatures = {}
        self._scatter_ranges = {}
        self._scatter_active_indices = {}
        self._active_scatter_layer = None
        self._scatter_active_signature = None
        self._preview_image = None
        self._preview_image_source = None
        self._preview_image_range = None
        self._preview_counts = None
        # Overlay marker layers by name (e.g., 'selected', 'show')
        self._overlays = {}
        self._overlay_images = {}
        self.parity_mode = True

        self._grid_lines = scene.Line(
            pos=np.empty((0, 2), dtype=np.float32),
            connect="segments",
            color=palette.PLOT_GRID,
            width=1.0,
            parent=self._view.scene,
        )
        self._grid_lines.order = 0
        self._grid_lines.update_gl_state(
            depth_test=False,
            blend=True,
            blend_func=("src_alpha", "one_minus_src_alpha"),
        )
        self._grid_lines.visible = False

        self._diagonal = None
        self.current_point = None
        self._current_point_halo = None
        self._layout_attached = False
        self._layout_position = None
        self._plot_full_detail = None

        try:
            self._view.camera.transform.changed.connect(self._on_view_transform_changed)
        except Exception:
            pass

        self.set_full_detail(full_detail)
        self.freeze()

    def _on_view_transform_changed(self, _event=None):
        if self._updating_view_decorations:
            return
        self._updating_view_decorations = True
        try:
            self.update_diagonal()
            self.update_grid_lines()
        finally:
            self._updating_view_decorations = False

    def _is_parity_diagonal_enabled(self) -> bool:
        raw = str(getattr(self, "_raw_title", "") or "").strip().lower()
        return bool(self.parity_mode and raw not in ("", "descriptor"))

    def _diagonal_color(self):
        try:
            if Pens.Line.color().name().upper() == palette.PLOT_LINE.upper():
                return palette.PLOT_DIAGONAL
        except Exception:
            pass
        return self.convert_color(Pens.Line)

    def _current_view_bounds(self):
        try:
            rect = self._view.camera.rect
            left = float(rect.left)
            right = float(rect.right)
            bottom = float(rect.bottom)
            top = float(rect.top)
            if (
                np.isfinite(left)
                and np.isfinite(right)
                and np.isfinite(bottom)
                and np.isfinite(top)
                and right > left
                and top > bottom
            ):
                return (left, right), (bottom, top)
        except Exception:
            pass
        if self.xaxis is not None and self.yaxis is not None:
            try:
                xd = self.xaxis.axis.domain
                yd = self.yaxis.axis.domain
                if len(xd) == 2 and len(yd) == 2:
                    return (float(xd[0]), float(xd[1])), (float(yd[0]), float(yd[1]))
            except Exception:
                pass
        return None

    def _apply_header_chrome_state(self):
        # VisPy asserts 0 <= height_min <= height_max on height_max assignment;
        # reset height_min before resizing row 0.
        self.title_label.height_min = 0
        if self._full_detail:
            if self._external_chrome:
                self.title_label.visible = False
                self.title_label._text_visual.text = ""
                self.title_label.height_max = 8
                self.title_label.height_min = 8
                if self.text is not None:
                    self.text.visible = False
            else:
                self.title_label.visible = True
                self.title_label._text_visual.text = self._header_text
                self.title_label.height_max = 30
                self.title_label.height_min = 0
                self.title_label._text_visual.font_size = 10
                if self.text is not None:
                    self.text.visible = True
        else:
            self.title_label.visible = True
            self.title_label._text_visual.text = self._header_text
            self.title_label.height_max = 24
            self.title_label.height_min = 24
            self.title_label._text_visual.font_size = 9
            if self.text is not None:
                self.text.visible = False
        self.grid._need_solver_recreate = True

    def set_external_chrome(self, enabled: bool):
        """Hide main-plot internal OpenGL title and floating RMSE when Qt header HUD renders them."""
        self._external_chrome = bool(enabled)
        self._apply_header_chrome_state()

    def set_header_text(self, text: str):
        """Update the displayed title label without altering the logical dataset title."""
        self._header_text = str(text or "")
        if self._full_detail and self._external_chrome:
            self.title_label._text_visual.text = ""
        else:
            self.title_label._text_visual.text = self._header_text

    def set_full_detail(self, enabled: bool):
        """Toggle full plot controls for the active main plot vs zero-gutter spark-card thumbnails."""
        if self.xaxis is None:
            self.xaxis = scene.AxisWidget(
                orientation='bottom',
                axis_width=1,
                major_tick_length=5,
                minor_tick_length=3,
                tick_label_margin=6,
                axis_color=palette.PLOT_AXIS,
                text_color=palette.PLOT_AXIS,
            )
            self.xaxis.height_max = 22
            self.grid.add_widget(self.xaxis, row=2, col=1)

            self.yaxis = scene.AxisWidget(
                orientation='left',
                axis_width=1,
                major_tick_length=5,
                minor_tick_length=3,
                tick_label_margin=5,
                axis_color=palette.PLOT_AXIS,
                text_color=palette.PLOT_AXIS,
            )
            self.yaxis.width_max = 44
            self.grid.add_widget(self.yaxis, row=1, col=0)

            self.xaxis.link_view(self._view)
            self.yaxis.link_view(self._view)

            self.text = scene.Text('', parent=self._view.scene, color=palette.PLOT_TITLE, anchor_x="left", anchor_y="top")
            self.text.font_size = 8
            self.set_axis_labels(self._x_label, self._y_label)
            self.set_rmse_text(self._rmse_text)

        self._full_detail = bool(enabled)
        if self.xaxis is not None:
            _set_compact_axis_ticks(self.xaxis, not enabled)
            self.xaxis.visible = bool(enabled)
        if self.yaxis is not None:
            _set_compact_axis_ticks(self.yaxis, not enabled)
            self.yaxis.visible = bool(enabled)
        self.right_padding.width_min = 0
        self.right_padding.width_max = 6 if enabled else 0
        self._apply_axis_labels()
        self._apply_header_chrome_state()
        if self._is_parity_diagonal_enabled() and self._diagonal is None:
            self.add_diagonal()
        self.update_diagonal()
        self.update_grid_lines()

    def set_preview_visible(self, visible: bool):
        if self._preview_image is not None:
            self._preview_image.visible = bool(visible)
        if not visible:
            for image in self._overlay_images.values():
                image.visible = False
        for layer in self._scatter_layers.values():
            layer.visible = not visible and layer is self._scatter

    def set_preview_image(self, image, x_range, y_range, counts):
        self._preview_counts = counts
        preview_range = (tuple(float(v) for v in x_range), tuple(float(v) for v in y_range))
        if self._preview_image is not None and self._preview_image_source is image and self._preview_image_range == preview_range:
            self._preview_image.visible = True
            for layer in self._scatter_layers.values():
                layer.visible = False
            self._scatter = None
            self._active_scatter_layer = None
            self._apply_data_range(x_range, y_range, padded=True)
            if self._is_parity_diagonal_enabled() and self._diagonal is None:
                self.add_diagonal()
            self.update_diagonal()
            return

        if self._preview_image is None:
            self._preview_image = scene.visuals.Image(image, interpolation="nearest", parent=self._view.scene)
            self._preview_image.order = 1
            self._preview_image.update_gl_state(
                depth_test=False,
                blend=True,
                blend_func=("src_alpha", "one_minus_src_alpha"),
            )
        else:
            self._preview_image.set_data(image)
        self._preview_image_source = image
        self._preview_image_range = preview_range

        width = max(1, image.shape[1])
        height = max(1, image.shape[0])
        x_min, x_max = x_range
        y_min, y_max = y_range
        self._preview_image.transform = STTransform(
            scale=((x_max - x_min) / width, (y_max - y_min) / height),
            translate=(x_min, y_min),
        )
        self._preview_image.visible = True
        for layer in self._scatter_layers.values():
            layer.visible = False
        self._scatter = None
        self._active_scatter_layer = None
        self._apply_data_range(x_range, y_range, padded=True)
        if self._is_parity_diagonal_enabled() and self._diagonal is None:
            self.add_diagonal()
        self.update_diagonal()

    def set_axis_labels(self, x_label=None, y_label=None):
        """Store and apply axis labels when full controls exist."""
        self._x_label = str(x_label or "")
        self._y_label = str(y_label or "")
        self._apply_axis_labels()

    def _apply_axis_labels(self):
        """Show axis titles on the large plot only and collapse thumbnail axes to zero gutter."""
        if self.xaxis is None or self.yaxis is None:
            return
        full = self._full_detail
        x_label = self._x_label if full else ""
        y_label = self._y_label if full else ""
        for axis, label in ((self.xaxis.axis, x_label), (self.yaxis.axis, y_label)):
            # VisPy's bundled OpenSans has no CJK glyphs.
            if not label.isascii():
                axis._axis_label_vis.face = _CJK_FONT_FACE
            axis.axis_label = label
        # Below/left of the tick labels instead of on top of them.
        self.xaxis.axis.tick_label_margin = 6
        self.xaxis.axis.axis_label_margin = 22
        self.yaxis.axis.tick_label_margin = 5
        self.yaxis.axis.axis_label_margin = 40
        x_height = (38 if x_label else 22) if full else 0
        y_width = (64 if y_label else 44) if full else 0
        # VisPy asserts min <= max on every assignment: drop the minimum
        # first so switching from a labelled to an unlabelled plot works.
        self.xaxis.height_min = 0
        self.yaxis.width_min = 0
        self.xaxis.height_max = x_height
        self.xaxis.height_min = x_height if (full and x_label) else 0
        self.yaxis.width_max = y_width
        self.yaxis.width_min = y_width if (full and y_label) else 0
        self.xaxis.axis._need_update = True
        self.yaxis.axis._need_update = True
        self.xaxis.axis.update()
        self.yaxis.axis.update()
        self.grid._need_solver_recreate = True

    def set_rmse_text(self, text: str):
        """Store and apply the RMSE annotation."""
        self._rmse_text = str(text or "")
        if self.text is not None:
            self.text.text = self._rmse_text

    def convert_color(self, obj):
        """Convert Qt colour objects to RGBA floats understood by VisPy.
        
        Parameters
        ----------
        obj : QPen or QBrush or QColor or Sequence[float]
            Colour-like object to convert.
        
        Returns
        -------
        list[float]
            Normalised RGBA components.
        """
        if isinstance(obj, (QPen, QBrush)):
            color = obj.color()
            edge_color = list(color.getRgbF())
        elif isinstance(obj, QColor):
            color = obj
            edge_color = list(color.getRgbF())
        else:
            edge_color = obj
        return edge_color

    def _range_from_arrays(self, x, y, range_mode: str = "full"):
        return compute_smart_data_range(
            x,
            y,
            self.parity_mode,
            range_mode=range_mode,
            include_summary=False,
        )

    def _apply_data_range(self, x_range, y_range, *, padded: bool = False):
        margin = 0.0 if padded else 0.03
        if self.parity_mode:
            real_range = (min(float(x_range[0]), float(y_range[0])), max(float(x_range[1]), float(y_range[1])))
            # Provide z-range to avoid VisPy querying scene bounds for z (empty visuals would error)
            self._view.camera.set_range(x=real_range, y=real_range, z=(0, 0), margin=margin)
        else:
            self._view.camera.set_range(
                x=(float(x_range[0]), float(x_range[1])),
                y=(float(y_range[0]), float(y_range[1])),
                z=(0, 0),
                margin=margin,
            )

    def _apply_scatter_range(self, layer_key):
        cached_range = self._scatter_ranges.get(layer_key)
        if cached_range is None:
            return False
        self._apply_data_range(*cached_range, padded=True)
        return True

    def auto_range(self, range_mode: str = "full"):
        """Auto-scale the pan/zoom camera to fit the scatter data."""
        if self._scatter is None:
            if self._preview_image_range is not None:
                self._apply_data_range(*self._preview_image_range, padded=True)
                self.update_diagonal()
                self.update_grid_lines()
            return

        if hasattr(self._scatter, "positions"):
            pos = self._scatter.positions
        else:
            pos = self._scatter._data["a_position"]
        if pos.size == 0:
            return
        active_indices = self._scatter_active_indices.get(self._active_scatter_layer)
        if active_indices is not None:
            pos = pos[np.asarray(active_indices, dtype=np.int64)]
        x_range, y_range = self._range_from_arrays(pos[:, 0], pos[:, 1], range_mode=range_mode)
        if self._active_scatter_layer is not None:
            self._scatter_ranges[self._active_scatter_layer] = (x_range, y_range)
        self._apply_data_range(x_range, y_range, padded=True)
        self.update_diagonal()
        self.update_grid_lines()

    def set_current_point(self, x, y):
        """Display a highlighted marker (with white contrast under-halo) for the active structure."""
        x_arr = np.asarray(x).reshape(-1)
        y_arr = np.asarray(y).reshape(-1)
        if x_arr.size == 0 or y_arr.size == 0:
            if self.current_point is not None:
                self.current_point.parent = None
                self.current_point = None
            if self._current_point_halo is not None:
                self._current_point_halo.parent = None
                self._current_point_halo = None
            return

        if self.current_point is None:
            # Create a top-most marker layer for current structure
            self.current_point = scene.visuals.Markers(antialias=1)
            self.current_point.order = 100
            self.current_point.update_gl_state(depth_test=False)
            self._view.add(self.current_point)

        z = np.full(x_arr.shape, 2.0)
        pos = np.vstack([x_arr, y_arr, z]).T
        current_color = self.convert_color(Pens.Current)
        if x_arr.size > 1:
            if self._current_point_halo is not None:
                self._current_point_halo.visible = False
            # Per-atom plots (force) mark every atom of the structure: solid
            # dots at data-point size stay readable where rings would pile up
            # into a dark band.
            marker_size = Config.getint("widget", "vispy_marker_size", 6) or 6
            dot_size = (marker_size + 1) if self._full_detail else max(2.5, marker_size * 0.45)
            self.current_point.set_data(
                pos,
                face_color=current_color,
                edge_width=0,
                symbol='disc',
                size=dot_size,
            )
            return

        current_size = Config.getint("plot", "current_marker_size", 20) or 20
        if self._full_detail:
            ring_size = current_size
            edge_width = 2.2
            halo_size = current_size + 3
            halo_edge_width = 3.5
        else:
            ring_size = max(6, int(current_size * 0.45))
            edge_width = 1.5
            halo_size = ring_size + 2
            halo_edge_width = 2.4

        if self._current_point_halo is None:
            self._current_point_halo = scene.visuals.Markers(antialias=1)
            self._current_point_halo.order = 99
            self._current_point_halo.update_gl_state(depth_test=False)
            self._view.add(self._current_point_halo)

        self._current_point_halo.set_data(
            pos,
            face_color=(1.0, 1.0, 1.0, 0.22),
            edge_color=(1.0, 1.0, 1.0, 0.95),
            edge_width=halo_edge_width,
            symbol='disc',
            size=halo_size,
        )
        self._current_point_halo.visible = True

        self.current_point.set_data(
            pos,
            # Hollow ring: keeps the point underneath visible.
            face_color=(0.0, 0.0, 0.0, 0.0),
            edge_color=current_color,
            edge_width=edge_width,
            symbol='disc',
            size=ring_size,
        )

    def _ensure_scatter(self, layer_key):
        if layer_key in self._scatter_layers and self._scatter_layers[layer_key] is not None:
            return self._scatter_layers[layer_key]

        scatter = FastScatter()
        scatter.order = 1
        self._view.add(scatter)
        scatter.visible = False
        self._scatter_layers[layer_key] = scatter
        return scatter

    def _set_scatter_indices(self, layer_key, indices=None, index_signature=None):
        scatter = self._scatter_layers.get(layer_key)
        if scatter is None or not hasattr(scatter, "set_indices"):
            return False
        if index_signature is not None and self._scatter_index_signatures.get(layer_key) == index_signature:
            return False
        scatter.set_indices(indices)
        self._scatter_active_indices[layer_key] = None if indices is None else np.asarray(indices, dtype=np.uint32)
        if indices is None:
            cached_range = self._scatter_ranges.get((layer_key, "all"))
            if cached_range is not None:
                self._scatter_ranges[layer_key] = cached_range
        if index_signature is not None:
            self._scatter_index_signatures[layer_key] = index_signature
        return True

    def activate_scatter_layer(
        self,
        layer_key,
        data=None,
        cache_signature=None,
        indices=None,
        index_signature=None,
        view_range=None,
    ):
        scatter = self._ensure_scatter(layer_key)
        if self._preview_image is not None:
            self._preview_image.visible = False
        layer_changed = self._active_scatter_layer != layer_key
        for key, layer in self._scatter_layers.items():
            layer.visible = key == layer_key
        self._scatter = scatter
        self._active_scatter_layer = layer_key
        if data is not None:
            self.data = data
        if cache_signature is not None and self._scatter_signatures.get(layer_key) == cache_signature:
            index_changed = self._set_scatter_indices(layer_key, indices, index_signature)
            range_changed = False
            if view_range is not None:
                old_range = self._scatter_ranges.get(layer_key)
                if old_range != view_range:
                    self._scatter_ranges[layer_key] = view_range
                    range_changed = True
            active_signature = (cache_signature, index_signature)
            if layer_changed or index_changed or range_changed or self._scatter_active_signature != active_signature:
                self._apply_scatter_range(layer_key)
                self.update_diagonal()
                self.update_grid_lines()
                self._scatter_active_signature = active_signature
            return True
        return False

    def scatter(
        self,
        x,
        y,
        data,
        brush=None,
        pen=None,
        *,
        layer_key="full",
        cache_signature=None,
        indices=None,
        index_signature=None,
        view_range=None,
        **kwargs,
    ):
        """Update or create the primary scatter visual."""
        if brush is not None:
            kwargs["face_color"] = self.convert_color(brush)
        if pen is not None:
            kwargs["edge_color"] = self.convert_color(pen)
            if isinstance(pen, QPen):
                kwargs["edge_width"] = max(0.0, float(pen.widthF() or pen.width() or 1.0))
        kwargs.setdefault("antialias", self.marker_antialias)
        signature = cache_signature
        if signature is None:
            pc = kwargs.get("point_colors")
            pc_sig = (id(pc), tuple(np.shape(pc))) if pc is not None else None
            signature = (
                id(x),
                id(y),
                id(data),
                tuple(np.shape(x)),
                tuple(np.shape(y)),
                tuple(np.shape(data)),
                pc_sig,
                kwargs.get("size"),
                kwargs.get("symbol"),
                str(kwargs.get("face_color")),
                str(kwargs.get("edge_color")),
                kwargs.get("edge_width"),
                kwargs.get("antialias"),
            )

        if self.activate_scatter_layer(
            layer_key,
            data=data,
            cache_signature=signature,
            indices=indices,
            index_signature=index_signature,
            view_range=view_range,
        ):
            return self._scatter
        scatter = self._scatter

        if x.size != 0:
            pos = np.column_stack([x, y]).astype(np.float32, copy=False)
            if 'size' not in kwargs or kwargs.get('size') is None:
                kwargs['size'] = self.marker_size_default
            scatter.set_data(pos, **kwargs)
            self._scatter_signatures[layer_key] = signature
            computed_range = (
                view_range
                if view_range is not None
                else self._range_from_arrays(pos[:, 0], pos[:, 1], range_mode="full")
            )
            self._scatter_ranges[(layer_key, "all")] = computed_range
            self._scatter_ranges[layer_key] = computed_range
            self._set_scatter_indices(layer_key, indices, index_signature)
            self._apply_scatter_range(layer_key)
            self._scatter_active_signature = (signature, index_signature)
        else:
            scatter.set_data(np.empty((0, 3)), **kwargs)
            self._scatter_signatures[layer_key] = signature
            self._scatter_ranges[(layer_key, "all")] = ([0, 1], [0, 1])
            self._scatter_ranges[layer_key] = ([0, 1], [0, 1])
            self._set_scatter_indices(layer_key, None, index_signature)
            self._apply_scatter_range(layer_key)
            self._scatter_active_signature = (signature, index_signature)
        if self._is_parity_diagonal_enabled() and self._diagonal is None:
            self.add_diagonal()
        self.update_diagonal()
        self.update_grid_lines()
        return self._scatter

    def line(self, x, y, **kwargs):
        """Draw a line visual within the view."""
        xy = np.vstack([x, y]).T
        line = scene.Line(xy, **kwargs)
        self.view.add(line)
        return line

    @staticmethod
    def _build_dashed_diagonal_segments(bounds, n_dashes: int = DIAGONAL_DASH_COUNT) -> np.ndarray:
        (x0, x1), (y0, y1) = bounds
        d0 = max(x0, y0)
        d1 = min(x1, y1)
        if d1 <= d0:
            d0 = min(x0, y0)
            d1 = max(x1, y1)
        span = d1 - d0
        if not np.isfinite(span) or span <= 0.0:
            return np.empty((0, 2), dtype=np.float32)
        count = max(8, int(n_dashes))
        idx = np.arange(count, dtype=np.float64)
        starts = d0 + (idx / count) * span
        ends = d0 + np.minimum(1.0, (idx + 0.58) / count) * span
        coords = np.empty((count * 2, 2), dtype=np.float32)
        coords[0::2, 0] = starts
        coords[0::2, 1] = starts
        coords[1::2, 0] = ends
        coords[1::2, 1] = ends
        return coords

    def add_diagonal(self, **kwargs):
        """Add a dashed parity y = x diagonal overlay using the active view domain."""
        bounds = self._current_view_bounds()
        if bounds is None:
            bounds = ((0.0, 1.0), (0.0, 1.0))
        xy = self._build_dashed_diagonal_segments(bounds)
        color = kwargs.pop("color", self._diagonal_color())
        width = kwargs.pop("width", 1.35 if self._full_detail else 1.15)
        kwargs.setdefault("connect", "segments")
        kwargs.setdefault("antialias", True)
        kwargs.setdefault("method", "gl")
        self._diagonal = scene.Line(xy, color=color, width=width, parent=self._view.scene, **kwargs)
        self._diagonal.order = 3
        self._diagonal.update_gl_state(
            depth_test=False,
            blend=True,
            blend_func=("src_alpha", "one_minus_src_alpha"),
        )
        self._diagonal.visible = self._is_parity_diagonal_enabled()

    def update_diagonal(self):
        """Update the dashed parity diagonal to match the latest camera domain."""
        if self._diagonal is None:
            return None
        self._diagonal.visible = self._is_parity_diagonal_enabled()
        if not self._diagonal.visible:
            return None
        bounds = self._current_view_bounds()
        if bounds is None:
            return None
        xy = self._build_dashed_diagonal_segments(bounds)
        width = 1.35 if self._full_detail else 1.15
        self._diagonal.set_data(
            pos=xy,
            color=self._diagonal_color(),
            width=width,
            connect="segments",
        )

    def _major_tick_coords(self, axis_widget, d0: float, d1: float) -> np.ndarray:
        span = d1 - d0
        if not np.isfinite(span) or span <= 0.0:
            return np.empty(0, dtype=np.float64)
        coords = None
        if axis_widget is not None:
            try:
                axis = axis_widget.axis
                axis_len = float(np.linalg.norm(axis.pos[1] - axis.pos[0]))
                if axis_len > 1.0:
                    major_frac, _minor, _labels = axis.ticker._get_tick_frac_labels()
                    frac = np.asarray(major_frac, dtype=np.float64).reshape(-1)
                    if frac.size:
                        coords = d0 + frac * span
            except Exception:
                coords = None
        if coords is None:
            if _get_ticks_talbot is not None:
                try:
                    coords = np.asarray(_get_ticks_talbot(d0, d1, 4.0, 2), dtype=np.float64)
                except Exception:
                    coords = None
        if coords is None or coords.size == 0:
            coords = np.linspace(d0, d1, 6, dtype=np.float64)[1:-1]
        eps = 1e-4 * span
        return coords[(coords > d0 + eps) & (coords < d1 - eps)]

    def update_grid_lines(self):
        """Synchronize subtle major grid segments on the active main plot."""
        if self._grid_lines is None:
            return
        if not self._full_detail:
            self._grid_lines.visible = False
            return
        bounds = self._current_view_bounds()
        if bounds is None:
            self._grid_lines.visible = False
            return
        (x0, x1), (y0, y1) = bounds
        xs = self._major_tick_coords(self.xaxis, x0, x1)
        ys = self._major_tick_coords(self.yaxis, y0, y1)
        n_v = int(xs.size)
        n_h = int(ys.size)
        if n_v + n_h == 0:
            self._grid_lines.set_data(pos=np.empty((0, 2), dtype=np.float32), connect="segments")
            self._grid_lines.visible = False
            return
        segs = np.empty((2 * (n_v + n_h), 2), dtype=np.float32)
        if n_v:
            segs[0 : 2 * n_v : 2, 0] = xs
            segs[0 : 2 * n_v : 2, 1] = y0
            segs[1 : 2 * n_v : 2, 0] = xs
            segs[1 : 2 * n_v : 2, 1] = y1
        if n_h:
            off = 2 * n_v
            segs[off::2, 0] = x0
            segs[off::2, 1] = ys
            segs[off + 1 :: 2, 0] = x1
            segs[off + 1 :: 2, 1] = ys
        self._grid_lines.set_data(
            pos=segs,
            color=palette.PLOT_GRID,
            width=1.0,
            connect="segments",
        )
        self._grid_lines.visible = True

    @property
    def view(self):
        """scene.widgets.ViewBox: Underlying view used to render data."""
        return self._view

    def _ensure_overlay(self, name: str, color, size: int = 9, symbol: str = 'o'):
        """Create or retrieve a named overlay marker layer."""
        if name in self._overlays and self._overlays[name] is not None:
            return self._overlays[name]
        if symbol == 'o':
            ov = FastScatter()
        else:
            ov = scene.visuals.Markers(antialias=1)
        order_map = {
            "loaded": 4,
            "show": 4,
            "reject": 5,
            "selected": 6,
        }
        ov.order = order_map.get(name, 4)  # above base scatter and diagonal
        self._view.add(ov)
        if hasattr(ov, "update_gl_state"):
            ov.update_gl_state(depth_test=False)
        marker_kwargs = {"antialias": self.marker_antialias} if symbol == 'o' else {}
        ov.set_data(
            np.empty((0, 2), dtype=np.float32),
            face_color=self.convert_color(color),
            edge_width=0,
            symbol=symbol,
            size=size,
            **marker_kwargs,
        )
        ov.visible = False
        self._overlays[name] = ov
        return ov

    def set_overlay_positions(self, name: str, pos: np.ndarray, color=None, size: int = 9, symbol: str = 'o'):
        """Replace the geometry of a named overlay layer."""
        if pos is None:
            pos = np.empty((0, 2), dtype=np.float32)
        ov = self._ensure_overlay(name, color=color if color is not None else Brushes.Selected, size=size, symbol=symbol)
        kwargs = {}
        if color is not None:
            kwargs['face_color'] = self.convert_color(color)
        if symbol == 'o':
            kwargs['antialias'] = self.marker_antialias
        pos = np.asarray(pos, dtype=np.float32)
        ov.set_data(pos=pos, edge_width=0, symbol=symbol, size=size, **kwargs)
        ov.visible = bool(pos.size)
        image = self._overlay_images.get(name)
        if image is not None:
            image.visible = False
        return ov

    def set_overlay_image(self, name: str, image: np.ndarray | None, x_range, y_range):
        """Replace a preview overlay image layer."""
        marker = self._overlays.get(name)
        if marker is not None:
            marker.visible = False
        overlay = self._overlay_images.get(name)
        if image is None or not np.asarray(image).size:
            if overlay is not None:
                overlay.visible = False
            return overlay

        image = np.asarray(image, dtype=np.uint8)
        if overlay is None:
            overlay = scene.visuals.Image(image, interpolation="nearest", parent=self._view.scene)
            order_map = {
                "loaded": 4,
                "show": 4,
                "reject": 5,
                "selected": 6,
            }
            overlay.order = order_map.get(name, 4)
            overlay.update_gl_state(
                depth_test=False,
                blend=True,
                blend_func=("src_alpha", "one_minus_src_alpha"),
            )
            self._overlay_images[name] = overlay
        else:
            overlay.set_data(image)

        width = max(1, image.shape[1])
        height = max(1, image.shape[0])
        x_min, x_max = x_range
        y_min, y_max = y_range
        overlay.transform = STTransform(
            scale=((x_max - x_min) / width, (y_max - y_min) / height),
            translate=(x_min, y_min),
        )
        overlay.visible = bool(np.any(image[..., 3]))
        return overlay

    def clear_overlays(self):
        """Hide and clear all overlay layers for this view."""
        empty = np.empty((0, 2), dtype=np.float32)
        for ov in self._overlays.values():
            kwargs = {"antialias": self.marker_antialias} if isinstance(ov, FastScatter) else {}
            ov.set_data(pos=empty, edge_width=0, symbol='o', size=9, **kwargs)
            ov.visible = False
        for image in self._overlay_images.values():
            image.visible = False

    @property
    def title(self):
        """Get the logical title associated with the view."""
        return self._raw_title or self.title_label._text_visual.text

    @property
    def rmse_size(self):
        """Get the font size used for the RMSE annotation."""
        if self.text is None:
            return 0
        return self.text.font_size

    @rmse_size.setter
    def rmse_size(self, size):
        """Set the font size used for the RMSE annotation."""
        if self.text is not None:
            self.text.font_size = size

    @title.setter
    def title(self, t):
        """Update the logical title and refresh derived overlays."""
        new_title = str(t or "")
        visible_text = "" if (self._full_detail and self._external_chrome) else new_title
        if (
            new_title == self._raw_title
            and self._header_text == new_title
            and self.title_label._text_visual.text == visible_text
        ):
            return
        self._raw_title = new_title
        self._header_text = new_title
        self.title_label._text_visual.text = visible_text
        if self._is_parity_diagonal_enabled() and self._diagonal is None:
            self.add_diagonal()
        self.update_diagonal()
class CombinedMeta(type(VispyCanvasLayoutBase), type(scene.SceneCanvas) ):
    """Metaclass bridging ``VispyCanvasLayoutBase`` with ``SceneCanvas`` inheritance.
    """
    pass


class VispyCanvas(VispyCanvasLayoutBase, scene.SceneCanvas, metaclass=CombinedMeta):

    """SceneCanvas-based implementation that arranges multiple ViewBoxWidget instances.
    """

    overlaysChanged = Signal()

    def __init__(self, *args, **kwargs):

        """Initialise the scene canvas and shared layout state.
        
        Parameters
        ----------
        *args : tuple
            Positional arguments forwarded to :class:`vispy.scene.SceneCanvas`.
        **kwargs : dict
            Keyword arguments forwarded to :class:`vispy.scene.SceneCanvas`.
        """
        VispyCanvasLayoutBase.__init__(self)

        kwargs.setdefault("bgcolor", palette.PLOT_CARD_BG)
        scene.SceneCanvas.__init__(self, *args, **kwargs)

        self.unfreeze()
        self.nep_result_data = None

        self._range_mode = _normalize_range_mode(Config.get("plot", "range_mode", "smart"))
        self._thumbnail_dock = _normalize_thumbnail_dock(Config.get("plot", "thumbnail_dock", "bottom"))
        self._external_chrome_enabled = False
        self._main_only_mode = False

        # Per-axes overlay state: track indices to render in overlays without touching base VBO
        self._selected_by_plot = {}
        self._show_by_plot = {}
        self._loaded_by_plot = {}
        self._reject_by_plot = {}
        self._overlay_position_cache = {}
        self._dataset_cache = DatasetGpuCache()
        self._main_plot_view = MainPlotView(self._dataset_cache, range_mode=self._range_mode)
        self._preview_plot_view = PreviewPlotView(self._dataset_cache, range_mode=self._range_mode)
        self._plot_dataset_indices = []
        self._phase_space_dataset = None
        self._phase_space_active = False
        self._phase_space_sync_hook = None

        self.grid = self.central_widget.add_grid(margin=6, spacing=8)
        self._sync_canvas_grid_margins()

        self.events.mouse_double_click.connect(self.switch_view_box)
        self._lasso_overlay = _LassoOverlay(self.native)
        self._sync_lasso_overlay_geometry()
        self._lasso_overlay.show()
        self._lasso_overlay.raise_()
        self._lasso_screen_path = []
        self._lasso_perf = None
        self.events.resize.connect(lambda _event: self._sync_lasso_overlay_geometry())

    @property
    def range_mode(self) -> str:
        """Current view range mode: ``'smart'`` or ``'full'``."""
        return self._range_mode

    def set_range_mode(self, mode: str, persist: bool = True) -> None:
        """Switch between smart quantile auto-focus and full data range across all plots."""
        normalized = _normalize_range_mode(mode)
        if persist:
            Config.set("plot", "range_mode", normalized)
        self._range_mode = normalized
        self._main_plot_view.range_mode = normalized
        self._preview_plot_view.range_mode = normalized

        if self.nep_result_data is not None and self.axes_list:
            self._ensure_plot_dataset_indices()
            for plot in self.axes_list:
                if not self._is_plot_rendered(plot):
                    continue
                dataset = self.get_axes_dataset(plot)
                if dataset is None:
                    continue
                is_main = plot is self.axes_list[0]
                if is_main:
                    self._plot_dataset_on_axes(plot, dataset, True)
                    self._apply_plot_annotations(plot, dataset, True)
                else:
                    self._render_plot(plot, dataset, False)
                    self._refresh_plot_overlays(plot, dataset)
            self._refresh_current_point_marker()
        elif self.current_axes is not None and hasattr(self.current_axes, "auto_range"):
            self.current_axes.auto_range(range_mode=normalized)

        self.update()
        self.viewMetaChanged.emit()
        self.overlaysChanged.emit()

    def _sync_canvas_grid_margins(self) -> None:
        """Keep canvas grid margin and spacing tight under external chrome or main-only mode."""
        if self.grid is None:
            return
        if self._external_chrome_enabled or self._main_only_mode:
            margin = 4
            spacing = 0 if self._main_only_mode else 8
        else:
            margin = 6
            spacing = 8
        self.grid.margin = margin
        self.grid.spacing = spacing
        if hasattr(self.grid, "_need_solver_recreate"):
            self.grid._need_solver_recreate = True

    def _is_plot_rendered(self, plot) -> bool:
        """Return True when ``plot`` is actively attached and rendered in the OpenGL grid."""
        if plot is None:
            return False
        if self._main_only_mode and self.axes_list and plot is not self.axes_list[0]:
            return False
        return True

    @property
    def main_only_mode(self) -> bool:
        """Whether the OpenGL stage dedicates 100% of its viewport to the main plot."""
        return self._main_only_mode

    def set_main_only_mode(self, enabled: bool) -> None:
        """Toggle main-only mode, detaching internal thumbnail subplots from the OpenGL grid."""
        flag = bool(enabled)
        if self._main_only_mode == flag:
            return
        self._main_only_mode = flag
        self._sync_canvas_grid_margins()
        self.set_view_layout()
        if self.nep_result_data is not None and self.axes_list:
            self._ensure_plot_dataset_indices()
            if not flag:
                for plot_index in range(1, len(self.axes_list)):
                    plot = self.axes_list[plot_index]
                    dataset = self.get_axes_dataset(plot)
                    if dataset is not None:
                        self._render_plot(plot, dataset, False)
                        self._refresh_plot_overlays(plot, dataset)
                self._refresh_current_point_marker()
            else:
                main_plot = self.axes_list[0]
                if hasattr(main_plot, "update_diagonal"):
                    main_plot.update_diagonal()
                if hasattr(main_plot, "update_grid_lines"):
                    main_plot.update_grid_lines()
        self.update()
        self.viewMetaChanged.emit()
        self.overlaysChanged.emit()

    @property
    def thumbnail_dock(self) -> str:
        """Current thumbnail strip placement: ``'bottom'`` or ``'side'``."""
        return self._thumbnail_dock

    def set_thumbnail_dock(self, dock: str, persist: bool = True) -> None:
        """Place thumbnail spark-cards along the bottom strip or right side column."""
        normalized = _normalize_thumbnail_dock(dock)
        if persist:
            Config.set("plot", "thumbnail_dock", normalized)
        if self._thumbnail_dock != normalized:
            self._thumbnail_dock = normalized
            self.set_view_layout()
            for plot in self.axes_list:
                if not self._is_plot_rendered(plot):
                    continue
                if hasattr(plot, "update_diagonal"):
                    plot.update_diagonal()
                if hasattr(plot, "update_grid_lines"):
                    plot.update_grid_lines()
            self.update()
        self.viewMetaChanged.emit()

    def set_external_chrome_enabled(self, enabled: bool) -> None:
        """Toggle external Qt header HUD mode, hiding main-plot OpenGL title and floating RMSE."""
        self._external_chrome_enabled = bool(enabled)
        self._sync_canvas_grid_margins()
        for plot_index, plot in enumerate(self.axes_list):
            if hasattr(plot, "set_external_chrome"):
                plot.set_external_chrome(self._external_chrome_enabled if plot_index == 0 else False)
        if self.current_axes is not None:
            dataset = self.get_axes_dataset(self.current_axes)
            if dataset is not None:
                self._apply_plot_annotations(self.current_axes, dataset, True)
        self.update()
        self.viewMetaChanged.emit()

    @property
    def is_phase_space_active(self) -> bool:
        """Whether the optional virtual phase-space dataset is currently promoted to the main plot."""
        return bool(self._phase_space_active and self._phase_space_dataset is not None)

    def set_phase_space_dataset(
        self,
        dataset,
        *,
        activate: bool | None = None,
        preserve_view: bool = False,
    ) -> None:
        """Attach or refresh the virtual phase-space dataset displayed in the spark strip / main plot."""
        self._phase_space_dataset = dataset
        if dataset is None:
            was_active = self._phase_space_active
            self._phase_space_active = False
            if was_active and self.nep_result_data is not None and self.axes_list:
                self.plot_nep_result(preserve_selection=True)
            return
        if activate is not None:
            self._phase_space_active = bool(activate)
        if self._phase_space_active and self.axes_list:
            self._render_main_dataset_with_overlays(
                self._phase_space_dataset,
                reset_toolbar=False,
                preserve_view=preserve_view,
            )
        else:
            self.overlaysChanged.emit()

    def _render_main_dataset_with_overlays(
        self,
        dataset,
        *,
        reset_toolbar: bool = True,
        preserve_view: bool = False,
    ) -> None:
        """Render one dataset on the primary plot and restore all live selection/search/current overlays."""
        if not self.axes_list or dataset is None:
            return
        main_plot = self.axes_list[0]
        saved_rect = None
        if preserve_view:
            try:
                saved_rect = main_plot.view.camera.rect
            except Exception:
                saved_rect = None
        self.current_axes = main_plot
        self._render_plot(main_plot, dataset, True)
        if saved_rect is not None:
            try:
                main_plot.view.camera.rect = saved_rect
                main_plot.update_diagonal()
                main_plot.update_grid_lines()
            except Exception:
                pass
        if self._is_plot_rendered(main_plot):
            main_plot.clear_overlays()
        self._selected_by_plot.setdefault(main_plot, set()).clear()
        self._show_by_plot.setdefault(main_plot, set()).clear()
        self._loaded_by_plot.setdefault(main_plot, set()).clear()
        self._reject_by_plot.setdefault(main_plot, set()).clear()
        if self.nep_result_data is not None:
            selected = sorted(getattr(self.nep_result_data, "select_index", set()) or [])
            if selected:
                self.update_scatter_color(selected, Brushes.Selected)
            reject = sorted(getattr(self.nep_result_data, "reject_index", set()) or [])
            if reject:
                self.set_reject_highlight(reject, True)
        if self._search_highlight_indices:
            self.set_search_highlight(self._search_highlight_indices)
        self._refresh_current_axes_annotations()
        self._refresh_current_point_marker()
        if reset_toolbar and self.tool_bar is not None:
            self.tool_bar.reset()
        self.CurrentAxesChanged.emit()
        self.viewMetaChanged.emit()
        self.overlaysChanged.emit()

    def get_active_dataset_index(self) -> int | None:
        """Return the dataset index currently displayed in the active main plot."""
        if self.is_phase_space_active:
            return PHASE_SPACE_DATASET_INDEX
        if not self.axes_list or self.nep_result_data is None:
            return None
        target = self.current_axes if self.current_axes in self.axes_list else self.axes_list[0]
        return self._dataset_index_for_plot(target)

    def activate_dataset_by_index(self, dataset_index: int) -> bool:
        """Promote the requested dataset index into the active main plot."""
        if self.nep_result_data is None or not self.axes_list:
            return False
        idx = int(dataset_index)
        if idx == PHASE_SPACE_DATASET_INDEX:
            if self._phase_space_dataset is None:
                return False
            self._phase_space_active = True
            self._render_main_dataset_with_overlays(self._phase_space_dataset, reset_toolbar=True)
            return True

        datasets = getattr(self.nep_result_data, "datasets", None) or []
        if idx < 0 or idx >= len(datasets):
            return False
        self._ensure_plot_dataset_indices()
        was_phase_space = self._phase_space_active
        self._phase_space_active = False
        if not was_phase_space and self.get_active_dataset_index() == idx:
            return False
        if idx in self._plot_dataset_indices:
            slot = self._plot_dataset_indices.index(idx)
            if slot == 0:
                if was_phase_space:
                    self._render_main_dataset_with_overlays(datasets[idx], reset_toolbar=True)
                    return True
                return False
            if not was_phase_space and slot < len(self.axes_list):
                return self._swap_plot_to_main(self.axes_list[slot])
            self._plot_dataset_indices[0], self._plot_dataset_indices[slot] = (
                self._plot_dataset_indices[slot],
                self._plot_dataset_indices[0],
            )
        else:
            self._plot_dataset_indices[0] = idx

        # Dataset slot has no dedicated axes_list widget or we exited phase-space mode.
        self._render_main_dataset_with_overlays(datasets[idx], reset_toolbar=True)
        return True

    def get_active_outlier_summary(self) -> dict:
        """Return smart-focus status and clipped outlier diagnostics for the active dataset."""
        empty = {
            "mode": self._range_mode,
            "smart_active": False,
            "outside_points": 0,
            "smart_outside_points": 0,
            "outside_structures": 0,
            "direction": "",
        }
        plot = self.current_axes if self.current_axes is not None else (self.axes_list[0] if self.axes_list else None)
        dataset = self.get_axes_dataset(plot)
        if plot is None or dataset is None:
            return empty
        parity = is_parity_plot(dataset)
        _xr, _yr, summary = self._dataset_cache.dataset_range_and_summary(
            dataset, parity, range_mode=self._range_mode
        )
        return summary

    def get_dataset_metrics(self, dataset=None) -> dict:
        """Return cached vectorized RMSE / MAE / R^2 metrics for ``dataset`` (defaults to active)."""
        if dataset is None:
            plot = self.current_axes if self.current_axes is not None else (self.axes_list[0] if self.axes_list else None)
            dataset = self.get_axes_dataset(plot)
        if dataset is None:
            return {
                "title": "",
                "display_title": "",
                "unit": "",
                "parity": False,
                "has_metrics": False,
                "rmse": None,
                "rmse_text": "",
                "mae": None,
                "mae_text": "",
                "r2": None,
                "r2_text": "",
            }
        return self._dataset_cache.metrics(dataset, allow_dataset_formatter=True)

    def _current_overlay_id_sets(
        self,
    ) -> tuple[frozenset[int], frozenset[int], frozenset[int], frozenset[int]]:
        """Return canonical ``(selected, search, loaded, reject)`` structure ID sets."""
        main_plot = self.axes_list[0] if self.axes_list else None
        if main_plot is not None and main_plot in self._selected_by_plot:
            selected_ids = frozenset(int(v) for v in self._selected_by_plot[main_plot])
        else:
            raw_sel = (
                getattr(self.nep_result_data, "select_index", None)
                if self.nep_result_data is not None
                else None
            )
            selected_ids = frozenset(int(v) for v in (raw_sel or ()))

        if main_plot is not None and main_plot in self._show_by_plot:
            search_ids = frozenset(int(v) for v in self._show_by_plot[main_plot])
        else:
            search_ids = frozenset(int(v) for v in self._search_highlight_indices)

        if main_plot is not None and main_plot in self._loaded_by_plot:
            loaded_ids = frozenset(int(v) for v in self._loaded_by_plot[main_plot])
        else:
            loaded_ids = frozenset()

        if main_plot is not None and main_plot in self._reject_by_plot:
            raw_reject = {int(v) for v in self._reject_by_plot[main_plot]}
        else:
            raw_rej = (
                getattr(self.nep_result_data, "reject_index", None)
                if self.nep_result_data is not None
                else None
            )
            raw_reject = {int(v) for v in (raw_rej or ())}
        reject_ids = frozenset(raw_reject - selected_ids) if selected_ids else frozenset(raw_reject)
        return selected_ids, search_ids, loaded_ids, reject_ids

    def _current_point_coords_for_dataset(
        self, dataset, structure_index
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(cx, cy)`` float32 coordinate arrays for ``structure_index`` on ``dataset``."""
        empty = np.empty(0, dtype=np.float32)
        if dataset is None or structure_index is None:
            return empty, empty
        use_sentinel = not bool(getattr(dataset, "disable_negative_sentinel", False))
        convert_index = getattr(dataset, "convert_index", None)
        is_visible = getattr(dataset, "is_visible", None)
        if callable(convert_index) and callable(is_visible) and hasattr(dataset, "all_data"):
            try:
                array_index = convert_index(structure_index)
                if is_visible(array_index):
                    rows = dataset.all_data[array_index]
                    cx = np.asarray(plot_x_coordinates(dataset, rows, array_index), dtype=np.float32).reshape(-1)
                    cy = np.asarray(rows[:, dataset.y_cols], dtype=np.float32).reshape(-1)
                    valid = np.isfinite(cx) & np.isfinite(cy)
                    if use_sentinel:
                        valid &= cx > -10000
                    if np.any(valid):
                        return (cx, cy) if bool(np.all(valid)) else (cx[valid], cy[valid])
            except Exception:
                pass
            return empty, empty
        try:
            pos = self._overlay_positions_for_indices(dataset, {int(structure_index)})
            if pos.size:
                cx = np.asarray(pos[:, 0], dtype=np.float32)
                cy = np.asarray(pos[:, 1], dtype=np.float32)
                valid = np.isfinite(cx) & np.isfinite(cy)
                if use_sentinel:
                    valid &= cx > -10000
                if np.any(valid):
                    return (cx, cy) if bool(np.all(valid)) else (cx[valid], cy[valid])
        except Exception:
            pass
        return empty, empty

    def get_spark_card_payloads(self) -> list[dict]:
        """Return zero-copy cached spark-card snapshots for inactive datasets (plus optional phase space)."""
        if self.nep_result_data is None:
            return []
        datasets = getattr(self.nep_result_data, "datasets", None) or []
        n_datasets = len(datasets)
        has_phase = self._phase_space_dataset is not None
        if n_datasets + (1 if has_phase else 0) <= 1:
            return []

        self._ensure_plot_dataset_indices()
        phase_active = self.is_phase_space_active
        active_idx = self.get_active_dataset_index()
        if not phase_active and (active_idx is None or not (0 <= active_idx < n_datasets)):
            active_idx = int(self._plot_dataset_indices[0]) if self._plot_dataset_indices else 0

        inactive_entries: list[tuple[int, object]] = []
        seen: set[int] = set() if phase_active else {int(active_idx)}
        for idx in (self._plot_dataset_indices if phase_active else self._plot_dataset_indices[1:]):
            idx_int = int(idx)
            if 0 <= idx_int < n_datasets and idx_int not in seen:
                inactive_entries.append((idx_int, datasets[idx_int]))
                seen.add(idx_int)
        for idx in range(n_datasets):
            if idx not in seen:
                inactive_entries.append((idx, datasets[idx]))
                seen.add(idx)
        if has_phase and not phase_active:
            inactive_entries.append((PHASE_SPACE_DATASET_INDEX, self._phase_space_dataset))

        selected_ids, search_ids, loaded_ids, reject_ids = self._current_overlay_id_sets()
        struct_idx = int(self.structure_index) if self.structure_index is not None else -1
        overlay_signature = (selected_ids, search_ids, loaded_ids, reject_ids, struct_idx)
        empty_pos = np.empty((0, 2), dtype=np.float32)

        def _make_pos_callable(target_ds, ids_frozen):
            if not ids_frozen:
                return lambda _e=empty_pos: _e
            return lambda _ds=target_ds, _ids=ids_frozen: self._overlay_positions_for_indices(
                _ds, _ids
            )

        payloads: list[dict] = []
        for slot, (idx, ds) in enumerate(inactive_entries, start=1):
            parity = is_parity_plot(ds)
            x, y, _structure_index = self._dataset_cache.arrays(ds)
            active_indices = self._dataset_cache.active_indices(ds)
            x_range, y_range = self._dataset_cache.dataset_range(ds, parity, self._range_mode)
            version_key = (
                self._dataset_cache.position_signature(ds),
                self._dataset_cache.dataset_version(ds),
                getattr(ds, "_color_version", 0),
                parity,
                self._range_mode,
            )
            current_pos = self._current_point_coords_for_dataset(ds, self.structure_index)
            metrics = self.get_dataset_metrics(ds)
            subtitle = str(getattr(ds, "subtitle_text", "") or "").strip()
            if subtitle and isinstance(metrics, dict) and not metrics.get("unit"):
                p_cnt = getattr(ds, "plottable_count", None)
                unit_badge = f"{subtitle} · {int(p_cnt):,}" if p_cnt is not None else subtitle
                metrics = dict(metrics, unit=unit_badge)
            payloads.append(
                {
                    "dataset_index": idx,
                    "slot_index": slot,
                    "dataset": ds,
                    "active": False,
                    "metrics": metrics,
                    "x": x,
                    "y": y,
                    "active_indices": active_indices,
                    "x_range": x_range,
                    "y_range": y_range,
                    "parity_mode": parity,
                    "version_key": version_key,
                    "selected_pos": _make_pos_callable(ds, selected_ids),
                    "search_pos": _make_pos_callable(ds, search_ids),
                    "loaded_pos": _make_pos_callable(ds, loaded_ids),
                    "reject_pos": _make_pos_callable(ds, reject_ids),
                    "current_pos": current_pos,
                    "overlay_signature": overlay_signature,
                }
            )
        return payloads

    def clear_axes(self):
        """Remove all ViewBox widgets from the grid and reset internal state.
        """
        for widget in self.axes_list:
            widget._stretch = (None, None)
            widget.parent=None
            if getattr(widget, "_layout_attached", False):
                self.grid.remove_widget(widget)
                widget._layout_attached = False
        self._selected_by_plot.clear()
        self._show_by_plot.clear()
        self._loaded_by_plot.clear()
        self._reject_by_plot.clear()
        self._overlay_position_cache.clear()
        self._dataset_cache.clear()
        self._plot_dataset_indices.clear()
        self.current_axes = None

        super().clear_axes()


    def set_nep_result_data(self, dataset: NepTrainResultData):
        """Attach a NepTrain result dataset to the canvas.
        
        Parameters
        ----------
        dataset : NepTrainResultData
            Dataset used for plotting and interaction.
        """
        if dataset is not self.nep_result_data:
            self._search_highlight_indices.clear()
            if self._plot_dataset_indices:
                # Spin and standard models can put different properties in the same slot.
                previous = self.nep_result_data.datasets
                order = [previous[i].title for i in self._plot_dataset_indices if i < len(previous)]
                titles = [item.title for item in dataset.datasets]
                self.init_axes(len(titles) if len(self.axes_list) == len(previous) else len(self.axes_list))
                if order and order[0] in titles:
                    self._plot_dataset_indices = sorted(
                        range(len(titles)),
                        key=lambda i: order.index(titles[i]) if titles[i] in order else len(order),
                    )
        self.nep_result_data = dataset
        self._ensure_plot_dataset_indices()

    def _ensure_plot_dataset_indices(self):
        count = len(getattr(self.nep_result_data, "datasets", []) or [])
        if count <= 0:
            self._plot_dataset_indices = []
            return
        if (
            len(self._plot_dataset_indices) != count
            or len(set(self._plot_dataset_indices)) != count
            or any((idx < 0 or idx >= count) for idx in self._plot_dataset_indices)
        ):
            self._plot_dataset_indices = list(range(count))

    def _dataset_index_for_plot(self, plot):
        if plot not in self.axes_list:
            return None
        self._ensure_plot_dataset_indices()
        plot_index = self.axes_list.index(plot)
        if plot_index >= len(self._plot_dataset_indices):
            return None
        return self._plot_dataset_indices[plot_index]

    def get_axes_dataset(self, axes):
        if axes is None or self.nep_result_data is None:
            return None
        if self.is_phase_space_active and self.axes_list and axes is self.axes_list[0]:
            return self._phase_space_dataset
        dataset_index = self._dataset_index_for_plot(axes)
        if dataset_index is None:
            return None
        datasets = self.nep_result_data.datasets
        if dataset_index >= len(datasets):
            return None
        return datasets[dataset_index]


    def _canvas_to_data_pos(self, axes, pos):
        """Map a canvas pixel position into an axes data coordinate."""
        tr = self.scene.node_transform(axes.view.scene)
        x, y, _, _ = tr.map(pos)
        return float(x), float(y)

    def _interaction_lookup_for_axes(self, axes):
        """Return cached (x, y, row_sidx, scale, lookup) without per-click array copies."""
        dataset = None
        try:
            dataset = self.get_axes_dataset(axes)
        except (AttributeError, IndexError, ValueError):
            dataset = None
        if dataset is not None:
            lookup = self._overlay_position_lookup(dataset)
            x = lookup["x"]
            y = lookup["y"]
            row_sidx = lookup["row_sidx"]
            scale = int(lookup.get("scale", 1) or 1)
            if x.size == 0 or row_sidx.size == 0:
                return None, None, None, 1, None
            return x, y, row_sidx, scale, lookup

        if axes is None or axes.data.size == 0 or axes._scatter is None:
            return None, None, None, 1, None
        if hasattr(axes._scatter, "positions"):
            positions = axes._scatter.positions
        else:
            positions = axes._scatter._data["a_position"]
        if positions.size == 0:
            return None, None, None, 1, None
        positions = positions[:, :2]
        size = min(positions.shape[0], axes.data.size)
        return positions[:size, 0], positions[:size, 1], np.asarray(axes.data[:size], dtype=np.int64), 1, None

    def _interaction_arrays_for_axes(self, axes):
        """Return cached full data arrays for picking and polygon selection."""
        x, y, row_sidx, scale, lookup = self._interaction_lookup_for_axes(axes)
        if x is None or y is None or row_sidx is None:
            return None, None, None
        if scale == 1:
            return x, y, row_sidx
        if lookup is not None:
            repeated = lookup.get("point_sidx")
            if repeated is None:
                repeated = row_sidx.repeat(scale)
                lookup["point_sidx"] = repeated
            return x, y, repeated
        return x, y, row_sidx.repeat(scale)

    @staticmethod
    def _spatial_index_for_lookup(lookup):
        if lookup is None:
            return None
        x = lookup["x"]
        if x.size < SPATIAL_BIN_MIN_POINTS:
            return None
        spatial = lookup.get("spatial_index")
        if spatial is None:
            spatial = SpatialBinIndex.build(
                x,
                lookup["y"],
                grid_size=SPATIAL_BIN_GRID_SIZE,
                filter_negative_sentinel=bool(lookup.get("filter_negative_sentinel", True)),
            )
            lookup["spatial_index"] = spatial
        return spatial

    def _pick_in_arrays(
        self,
        x,
        y,
        row_sidx,
        scale: int,
        lookup,
        x0: float,
        y0: float,
        dx: float,
        dy: float,
        *,
        dataset=None,
    ) -> tuple[int | None, int | None]:
        """Find nearest active finite point inside ellipse ``((x-x0)/dx)^2 + ((y-y0)/dy)^2 <= 1``."""
        if x is None or y is None or row_sidx is None or x.size == 0 or row_sidx.size == 0:
            return None, None
        x0 = float(x0)
        y0 = float(y0)
        dx = float(dx)
        dy = float(dy)
        if not (np.isfinite(x0) and np.isfinite(y0) and np.isfinite(dx) and np.isfinite(dy)):
            return None, None
        dx = max(abs(dx), float(np.finfo(np.float32).eps))
        dy = max(abs(dy), float(np.finfo(np.float32).eps))

        use_sentinel = (
            not bool(getattr(dataset, "disable_negative_sentinel", False))
            if dataset is not None
            else bool(lookup.get("filter_negative_sentinel", True) if lookup is not None else True)
        )

        spatial = self._spatial_index_for_lookup(lookup)
        if spatial is not None:
            bin_candidates = spatial.query_rect(x0 - dx, x0 + dx, y0 - dy, y0 + dy)
            if bin_candidates.size == 0:
                return None, None
            cx = x[bin_candidates]
            cy = y[bin_candidates]
            mask = (
                np.isfinite(cx)
                & np.isfinite(cy)
                & (np.abs(cx - x0) <= dx)
                & (np.abs(cy - y0) <= dy)
            )
            if use_sentinel:
                mask &= cx > -10000
            if not np.any(mask):
                return None, None
            candidate_indices = bin_candidates[mask]
            candidate_x = cx[mask].astype(np.float64, copy=False)
            candidate_y = cy[mask].astype(np.float64, copy=False)
        else:
            mask = (
                np.isfinite(x)
                & np.isfinite(y)
                & (np.abs(x - x0) <= dx)
                & (np.abs(y - y0) <= dy)
            )
            if use_sentinel:
                mask &= x > -10000
            if not np.any(mask):
                return None, None
            candidate_indices = np.nonzero(mask)[0]
            candidate_x = x[candidate_indices].astype(np.float64, copy=False)
            candidate_y = y[candidate_indices].astype(np.float64, copy=False)

        # True group isolation: exclude dimmed non-operational structures from picking
        if dataset is not None and getattr(dataset, "is_group_isolated", False):
            op_mask = getattr(dataset, "operational_mask", None)
            if op_mask is not None:
                op_arr = np.asarray(op_mask, dtype=bool)
                if op_arr.size > 0:
                    cand_rows = candidate_indices // scale if scale > 1 else candidate_indices
                    in_r = cand_rows < row_sidx.size
                    cand_sids = np.where(
                        in_r,
                        row_sidx[np.clip(cand_rows, 0, max(0, row_sidx.size - 1))],
                        -1,
                    )
                    in_op = (cand_sids >= 0) & (cand_sids < op_arr.size)
                    keep_op = np.zeros(candidate_indices.size, dtype=bool)
                    keep_op[in_op] = op_arr[cand_sids[in_op]]
                    if not np.any(keep_op):
                        return None, None
                    candidate_indices = candidate_indices[keep_op]
                    candidate_x = candidate_x[keep_op]
                    candidate_y = candidate_y[keep_op]

        dist2 = ((candidate_x - x0) / dx) ** 2 + ((candidate_y - y0) / dy) ** 2
        min_d2 = float(np.min(dist2))
        if min_d2 > 1.0:
            return None, None

        # On overlapping / tied-distance points, prefer the topmost drawn point in point_draw_order
        tied = np.flatnonzero(dist2 <= min_d2 + 1.0e-6)
        if tied.size > 1 and dataset is not None:
            draw_order = getattr(dataset, "point_draw_order", None)
            if draw_order is not None and len(draw_order) > 0:
                order_arr = np.asarray(draw_order, dtype=np.int64).ravel()
                rank_lookup = {int(v): r for r, v in enumerate(order_arr.tolist())}
                best_pos = int(tied[0])
                best_rank = -1
                for pos in tied.tolist():
                    pt_i = int(candidate_indices[pos])
                    r_i = pt_i // scale if scale > 1 else pt_i
                    sid = int(row_sidx[r_i]) if r_i < row_sidx.size else -1
                    rk = rank_lookup.get(sid, -1)
                    if rk >= best_rank:
                        best_rank = rk
                        best_pos = pos
                nearest = best_pos
            else:
                nearest = int(tied[0])
        else:
            nearest = int(np.argmin(dist2))

        point_index = int(candidate_indices[nearest])
        row_index = point_index // scale if scale > 1 else point_index
        if row_index >= row_sidx.size:
            return point_index, None
        return point_index, int(row_sidx[row_index])

    def _pick_point_and_structure(self, pos, current_axes=None):
        """Single-pass cached O(1) spatial-bin click picker returning (point_index, structure_index)."""
        if self.nep_result_data is None:
            return None, None
        if current_axes is None:
            current_axes = self._get_clicked_axes(pos)
        if current_axes is None:
            return None, None

        x, y, row_sidx, scale, lookup = self._interaction_lookup_for_axes(current_axes)
        if x is None or y is None or row_sidx is None or x.size == 0:
            return None, None

        x0, y0 = self._canvas_to_data_pos(current_axes, pos)
        radius_px = float(max(6, getattr(current_axes, "marker_size_default", 6)))
        x1, _y1 = self._canvas_to_data_pos(current_axes, (pos[0] + radius_px, pos[1]))
        _x2, y2 = self._canvas_to_data_pos(current_axes, (pos[0], pos[1] + radius_px))
        dx = max(abs(x1 - x0), float(np.finfo(np.float32).eps))
        dy = max(abs(y2 - y0), float(np.finfo(np.float32).eps))

        dataset = self.get_axes_dataset(current_axes)
        return self._pick_in_arrays(
            x, y, row_sidx, scale, lookup, x0, y0, dx, dy, dataset=dataset
        )

    def pick_structure_in_dataset(
        self,
        dataset_index: int,
        x0: float,
        y0: float,
        dx: float,
        dy: float,
    ) -> int | None:
        """Pick nearest active finite structure point in ``datasets[dataset_index]`` and emit signal."""
        if self.nep_result_data is None:
            return None
        datasets = getattr(self.nep_result_data, "datasets", None) or []
        try:
            idx = int(dataset_index)
        except (TypeError, ValueError):
            return None
        if idx == PHASE_SPACE_DATASET_INDEX and self._phase_space_dataset is not None:
            dataset = self._phase_space_dataset
        elif 0 <= idx < len(datasets):
            dataset = datasets[idx]
        else:
            return None
        lookup = self._overlay_position_lookup(dataset)
        x = lookup["x"]
        y = lookup["y"]
        row_sidx = lookup["row_sidx"]
        scale = int(lookup.get("scale", 1) or 1)
        _point_idx, struct_idx = self._pick_in_arrays(
            x, y, row_sidx, scale, lookup, x0, y0, dx, dy, dataset=dataset
        )
        if struct_idx is not None:
            self.structureIndexChanged.emit(struct_idx)
        return struct_idx

    def point_at(self, pos, current_axes=None):
        """Return the marker index under the given canvas position."""
        point_index, _struct_index = self._pick_point_and_structure(pos, current_axes)
        return point_index

    def structure_at(self, pos, current_axes=None):
        """Return the structure index under the given canvas position."""
        _point_index, struct_index = self._pick_point_and_structure(pos, current_axes)
        return struct_index

    def _sync_lasso_overlay_geometry(self):
        if self._lasso_overlay is None:
            return
        self._lasso_overlay.setGeometry(self.native.rect())

    def _begin_lasso_overlay(self, point):
        if self._lasso_overlay is None:
            return
        self._lasso_overlay.clear_points()
        self._lasso_overlay.append_point(point)

    def _append_lasso_overlay_point(self, point):
        if self._lasso_overlay is None:
            return
        self._lasso_overlay.append_point(point)

    def _clear_lasso_overlay(self):
        if self._lasso_overlay is None:
            return
        self._lasso_overlay.clear_points()

    def on_mouse_press(self, event):
        """Handle mouse press events for structure picking or polygon drawing."""
        if not self.draw_mode:
            clicked_axes = self._get_clicked_axes(event.pos)
            structure_index = self.structure_at(event.pos, clicked_axes)
            if structure_index is not None:
                self.structureIndexChanged.emit(structure_index)
            return False

        if event.button == 1 or event.button == 2:
            if self.draw_mode:
                event_t0 = time.perf_counter()
                transform_t0 = time.perf_counter()
                tr = self.scene.node_transform(self.current_axes.view.scene)
                x, y, _, _ = tr.map(event.pos)
                transform_ms = _elapsed_ms(transform_t0)
                self.mouse_path = [[x, y]]
                self._lasso_screen_path = [tuple(event.pos)]
                overlay_t0 = time.perf_counter()
                self._begin_lasso_overlay(event.pos)
                overlay_ms = _elapsed_ms(overlay_t0)
                self._lasso_perf = {
                    "start": event_t0,
                    "moves": 0,
                    "move_ms": 0.0,
                    "max_move_ms": 0.0,
                    "transform_ms": transform_ms,
                    "overlay_ms": overlay_ms,
                }
                _vispy_perf_log(
                    "lasso.press",
                    transform_ms=f"{transform_ms:.3f}",
                    overlay_ms=f"{overlay_ms:.3f}",
                    total_ms=f"{_elapsed_ms(event_t0):.3f}",
                )

    def on_mouse_move(self, event):
        """Update the polygon path while the user is drawing (filtering sub-1.5px jitter)."""
        if not self.draw_mode:
            return
        if (event.button == 1 or event.button == 2) and len(self.mouse_path) > 0:
            if self._lasso_screen_path:
                last_sx, last_sy = self._lasso_screen_path[-1]
                dx_px = float(event.pos[0]) - float(last_sx)
                dy_px = float(event.pos[1]) - float(last_sy)
                if dx_px * dx_px + dy_px * dy_px < LASSO_MIN_MOVE_PX * LASSO_MIN_MOVE_PX:
                    return
            event_t0 = time.perf_counter()
            transform_t0 = time.perf_counter()
            tr = self.scene.node_transform(self.current_axes.view.scene)
            x, y, _, _ = tr.map(event.pos)
            transform_ms = _elapsed_ms(transform_t0)

            self.mouse_path.append([x, y])
            self._lasso_screen_path.append(tuple(event.pos))
            overlay_t0 = time.perf_counter()
            self._append_lasso_overlay_point(event.pos)
            overlay_ms = _elapsed_ms(overlay_t0)
            total_ms = _elapsed_ms(event_t0)
            if self._lasso_perf is not None:
                self._lasso_perf["moves"] += 1
                self._lasso_perf["move_ms"] += total_ms
                self._lasso_perf["max_move_ms"] = max(self._lasso_perf["max_move_ms"], total_ms)
                self._lasso_perf["transform_ms"] += transform_ms
                self._lasso_perf["overlay_ms"] += overlay_ms
            if total_ms >= 8.0:
                _vispy_perf_log(
                    "lasso.move_slow",
                    points=len(self.mouse_path),
                    transform_ms=f"{transform_ms:.3f}",
                    overlay_ms=f"{overlay_ms:.3f}",
                    total_ms=f"{total_ms:.3f}",
                )

    def on_mouse_release(self, event):
        """Complete selection interactions when the mouse button is released."""
        if not self.draw_mode:
            return
        if event.button == 1 or event.button == 2:
            event_t0 = time.perf_counter()
            reverse = event.button == 2

            clear_t0 = time.perf_counter()
            self._clear_lasso_overlay()
            clear_ms = _elapsed_ms(clear_t0)
            select_ms = 0.0

            if len(self.mouse_path) > 2:
                select_t0 = time.perf_counter()
                self.select_point_from_polygon(np.array(self.mouse_path), reverse)
                select_ms = _elapsed_ms(select_t0)
            else:
                select_t0 = time.perf_counter()
                structure_index = self.structure_at(event.pos, self.current_axes)
                if structure_index is not None:
                    self.select_index(structure_index, reverse)
                select_ms = _elapsed_ms(select_t0)

            perf = self._lasso_perf or {}
            moves = int(perf.get("moves", 0) or 0)
            move_ms = float(perf.get("move_ms", 0.0) or 0.0)
            _vispy_perf_log(
                "lasso.release",
                points=len(self.mouse_path),
                moves=moves,
                avg_move_ms=f"{(move_ms / moves) if moves else 0.0:.3f}",
                max_move_ms=f"{float(perf.get('max_move_ms', 0.0) or 0.0):.3f}",
                transform_ms=f"{float(perf.get('transform_ms', 0.0) or 0.0):.3f}",
                overlay_ms=f"{float(perf.get('overlay_ms', 0.0) or 0.0):.3f}",
                clear_ms=f"{clear_ms:.3f}",
                select_ms=f"{select_ms:.3f}",
                total_ms=f"{_elapsed_ms(event_t0):.3f}",
            )
            self.mouse_path = []
            self._lasso_screen_path = []
            self._lasso_perf = None

    def _get_clicked_axes(self, pos):
        """Return the ViewBoxWidget beneath the given canvas position (including title_label)."""
        node = None
        try:
            node = self.visual_at(pos)
        except Exception:
            node = None

        cur = node
        while cur is not None:
            if isinstance(cur, scene.ViewBox):
                for axes in self.axes_list:
                    if self._is_plot_rendered(axes) and axes.view == cur:
                        return axes
            if isinstance(cur, ViewBoxWidget) and cur in self.axes_list and self._is_plot_rendered(cur):
                return cur
            cur = getattr(cur, "parent", None)

        # Fallback: check each rendered ViewBoxWidget's local bounding rectangle (covers label headers/borders).
        for axes in self.axes_list:
            if not self._is_plot_rendered(axes):
                continue
            try:
                tr = self.scene.node_transform(axes)
                lx, ly, _, _ = tr.map(pos)
                w, h = axes.size
                if w > 0 and h > 0 and 0.0 <= float(lx) <= float(w) and 0.0 <= float(ly) <= float(h):
                    return axes
            except Exception:
                continue

        return None

    def _swap_plot_to_main(self, axes) -> bool:
        """Promote ``axes`` into slot 0 by swapping dataset mappings without moving grid widgets."""
        if axes is None or not self.axes_list or self.nep_result_data is None:
            return False
        if axes is self.axes_list[0]:
            return False
        old_axes = self.axes_list[0]
        self.current_axes = old_axes
        old_index = self._dataset_index_for_plot(old_axes)
        new_index = self._dataset_index_for_plot(axes)
        if old_index is None or new_index is None:
            return False
        main_slot = self.axes_list.index(old_axes)
        preview_slot = self.axes_list.index(axes)
        self._plot_dataset_indices[main_slot], self._plot_dataset_indices[preview_slot] = new_index, old_index
        self._render_plot(old_axes, self.nep_result_data.datasets[new_index], True)
        if self._is_plot_rendered(axes):
            self._render_plot(axes, self.nep_result_data.datasets[old_index], False)
        for plot in (old_axes, axes):
            if self._is_plot_rendered(plot):
                plot.clear_overlays()
            self._selected_by_plot.setdefault(plot, set()).clear()
            self._show_by_plot.setdefault(plot, set()).clear()
            self._loaded_by_plot.setdefault(plot, set()).clear()
            self._reject_by_plot.setdefault(plot, set()).clear()
        selected = sorted(getattr(self.nep_result_data, "select_index", set()) or [])
        if selected:
            self.update_scatter_color(selected, Brushes.Selected)
        reject = sorted(getattr(self.nep_result_data, "reject_index", set()) or [])
        if reject:
            self.set_reject_highlight(reject, True)
        if self._search_highlight_indices:
            self.set_search_highlight(self._search_highlight_indices)
        self._refresh_current_axes_annotations()
        self._refresh_current_point_marker()
        if self.tool_bar is not None:
            self.tool_bar.reset()
        self.CurrentAxesChanged.emit()
        self.viewMetaChanged.emit()
        self.overlaysChanged.emit()
        return True

    def switch_view_box(self, event):
        """Focus the axes associated with a double-click event."""
        mouse_pos = event.pos
        axes = self._get_clicked_axes(mouse_pos)
        self._swap_plot_to_main(axes)

    def init_axes(self, axes_num):
        """Create the requested number of axes widgets."""
        self.clear_axes()
        for r in range(axes_num):
            plot = ViewBoxWidget(title="", full_detail=(r == 0))
            if r == 0 and self._external_chrome_enabled:
                plot.set_external_chrome(True)
            self.axes_list.append(plot)
        if self.axes_list:
            self.current_axes = self.axes_list[0]
        self.set_view_layout()
        self.update()

    def set_view_layout(self):
        """Arrange axes into main stage plus bottom strip or right-column thumbnail dock."""
        total_t0 = time.perf_counter()
        self._sync_canvas_grid_margins()
        n_axes = len(self.axes_list)
        if n_axes == 0:
            return
        self.current_axes = self.axes_list[0]

        if self._main_only_mode:
            main_widget = self.axes_list[0]
            for widget in self.axes_list[1:]:
                if getattr(widget, "_layout_attached", False):
                    self.grid.remove_widget(widget)
                    widget._layout_attached = False
                widget._layout_position = None
                if hasattr(widget, "parent"):
                    widget.parent = None
                if hasattr(widget, "visible"):
                    widget.visible = False

            main_layout = (0, 0, 1, 1)
            old_layout = getattr(main_widget, "_layout_position", None)
            attached = getattr(main_widget, "_layout_attached", False)
            if attached and old_layout != main_layout:
                self.grid.remove_widget(main_widget)
                main_widget._layout_attached = False
                attached = False

            if hasattr(main_widget, "set_external_chrome"):
                main_widget.set_external_chrome(self._external_chrome_enabled)
            if hasattr(main_widget, "set_full_detail"):
                main_widget.set_full_detail(True)
            main_widget.rmse_size = 8
            if hasattr(main_widget, "visible"):
                main_widget.visible = True

            moved = 0
            unchanged = 0
            if not attached:
                main_widget._stretch = (None, None)
                self.grid.add_widget(main_widget, row=0, col=0, row_span=1, col_span=1)
                main_widget._layout_attached = True
                main_widget._layout_position = main_layout
                moved = 1
            else:
                unchanged = 1

            _vispy_perf_log(
                "layout.switch",
                axes=n_axes,
                dock="main_only",
                moved=moved,
                unchanged=unchanged,
                total_ms=f"{_elapsed_ms(total_t0):.3f}",
            )
            return

        n_thumbs = max(0, n_axes - 1)
        dock = self._thumbnail_dock
        desired = []
        for plot_index, widget in enumerate(self.axes_list):
            if plot_index == 0:
                full_detail = True
                rmse_size = 8
                if dock == "side":
                    layout = (0, 0, max(1, n_thumbs), 4)
                else:
                    layout = (0, 0, 7, max(1, n_thumbs))
            else:
                full_detail = False
                rmse_size = 4
                thumb_idx = plot_index - 1
                if dock == "side":
                    layout = (thumb_idx, 4, 1, 1)
                else:
                    layout = (7, thumb_idx, 2, 1)
            desired.append((widget, full_detail, rmse_size, layout))

        # Two-pass update avoids transient cell collisions when toggling bottom <-> side dock.
        for widget, _full_detail, _rmse_size, layout in desired:
            old_layout = getattr(widget, "_layout_position", None)
            attached = getattr(widget, "_layout_attached", False)
            if attached and old_layout != layout:
                self.grid.remove_widget(widget)
                widget._layout_attached = False

        moved = 0
        unchanged = 0
        for plot_index, (widget, full_detail, rmse_size, layout) in enumerate(desired):
            if hasattr(widget, "set_external_chrome"):
                widget.set_external_chrome(self._external_chrome_enabled if plot_index == 0 else False)
            if hasattr(widget, "set_full_detail"):
                widget.set_full_detail(full_detail)
            widget.rmse_size = rmse_size
            if hasattr(widget, "visible"):
                widget.visible = True

            attached = getattr(widget, "_layout_attached", False)
            if not attached:
                widget._stretch = (None, None)
                self.grid.add_widget(widget, row=layout[0], col=layout[1], row_span=layout[2], col_span=layout[3])
                widget._layout_attached = True
                widget._layout_position = layout
                moved += 1
            else:
                unchanged += 1

        _vispy_perf_log(
            "layout.switch",
            axes=n_axes,
            dock=dock,
            moved=moved,
            unchanged=unchanged,
            total_ms=f"{_elapsed_ms(total_t0):.3f}",
        )

    def _dataset_version(self, dataset):
        data = getattr(dataset, "data", None)
        group_array = getattr(dataset, "group_array", None)
        return (
            getattr(data, "version", 0),
            getattr(group_array, "version", 0),
            getattr(data, "num", None),
            getattr(group_array, "num", None),
            np.shape(getattr(data, "all_data", ())),
            np.shape(getattr(group_array, "all_data", ())),
        )

    def _dataset_position_version(self, dataset):
        return self._dataset_cache.position_signature(dataset)[1:]

    def _full_plot_arrays(self, dataset):
        return self._dataset_cache.arrays(dataset)

    def _active_point_indices(self, dataset):
        return self._dataset_cache.active_indices(dataset)

    def _dataset_layer_key(self, dataset):
        return f"dataset-{id(dataset)}"

    def _plot_cache_signature(self, plot, dataset, full_detail: bool):
        marker_size = Config.getint("widget", "vispy_marker_size", 6) or 6
        layer_key = self._dataset_layer_key(dataset)
        brush = getattr(dataset, "base_brush", Brushes.get(dataset.title.upper()))
        pen = getattr(dataset, "base_pen", Pens.get(dataset.title.upper()))
        resolved_brush, resolved_pen = resolve_default_scatter_style(brush, pen)
        version = self._dataset_position_version(dataset)
        color_version = int(getattr(dataset, "_color_version", 0) or 0)
        index_signature = (self._dataset_version(dataset), color_version, self._range_mode)
        pen_width = (
            float(resolved_pen.widthF() or resolved_pen.width() or 1.0)
            if isinstance(resolved_pen, QPen)
            else None
        )
        return (
            layer_key,
            brush,
            pen,
            marker_size,
            (
                id(dataset),
                version,
                color_version,
                layer_key,
                marker_size,
                dataset.title,
                getattr(dataset, "display_title", dataset.title),
                tuple(plot.convert_color(resolved_brush)) if resolved_brush is not None else None,
                tuple(plot.convert_color(resolved_pen)) if resolved_pen is not None else None,
                pen_width,
            ),
            index_signature,
        )

    def _apply_plot_annotations(self, plot, dataset, full_detail):
        raw_title = str(getattr(dataset, "title", "") or "")
        display_title = _humanize_dataset_title(raw_title, getattr(dataset, "display_title", None))
        show_rmse_flag = bool(
            not getattr(dataset, "prediction_only", False)
            and getattr(dataset, "show_rmse", raw_title.strip().lower() != "descriptor")
        )

        if full_detail:
            plot.set_header_text(display_title)
            plot.set_external_chrome(self._external_chrome_enabled)
            rmse_func = getattr(dataset, "get_formart_rmse", None)
            show_internal_rmse = (
                not self._external_chrome_enabled
                and show_rmse_flag
                and callable(rmse_func)
            )
            if show_internal_rmse:
                metrics = self._dataset_cache.metrics(dataset, allow_dataset_formatter=True)
                rmse_label = (
                    metrics["rmse_text"]
                    if (metrics["has_metrics"] and metrics["rmse_text"])
                    else str(rmse_func() or "").strip()
                )
                plot.set_rmse_text(f"RMSE: {rmse_label}")
                if plot.text is not None:
                    plot.text.pos = self.convert_pos(plot, (0.08, 0.88))
            else:
                plot.set_rmse_text("")
        else:
            # Compute compact RMSE directly from DatasetGpuCache without calling dataset.get_formart_rmse().
            header = display_title
            if show_rmse_flag:
                metrics = self._dataset_cache.metrics(dataset, allow_dataset_formatter=False)
                if metrics["has_metrics"] and metrics["rmse_text"] and metrics["rmse_text"] != "—":
                    header = f"{metrics['display_title']}  ·  {metrics['rmse_text']}"
            plot.set_header_text(header)
            plot.set_rmse_text("")

        plot.set_axis_labels(*dataset_axis_labels(dataset))

    def _refresh_plot_overlays(self, plot, dataset):
        """Re-apply cached overlay layers on a single subplot (e.g., after range-mode switch)."""
        if plot is None or dataset is None:
            return
        overlay_size = Config.getint("widget", "vispy_marker_size", 6) or 6
        if not getattr(plot, "_full_detail", False):
            overlay_size = max(3, int(overlay_size * 0.65))
        selected_global = (
            set(getattr(self.nep_result_data, "select_index", set()))
            if self.nep_result_data is not None
            else set()
        )

        def _apply_one(name, indices, brush, symbol='o', size_override=None):
            size = size_override if size_override is not None else overlay_size
            if symbol == 'o' and not getattr(plot, "_full_detail", False):
                preview_range = getattr(plot, "_preview_image_range", None)
                if not indices and preview_range is not None:
                    plot.set_overlay_image(name, None, *preview_range)
                    return
                image = self._preview_overlay_image_for_indices(plot, dataset, indices, brush)
                if image is not None and preview_range is not None:
                    plot.set_overlay_image(name, image, *preview_range)
                    return
            pos = self._overlay_positions_for_indices(dataset, indices)
            if pos.size:
                plot.set_overlay_positions(name, pos, color=brush, size=size, symbol=symbol)
            else:
                plot.set_overlay_positions(name, np.empty((0, 2), dtype=np.float32), color=brush, size=size, symbol=symbol)

        selected_set = self._selected_by_plot.get(plot, set())
        show_set = self._show_by_plot.get(plot, set())
        loaded_set = self._loaded_by_plot.get(plot, set())
        reject_set = self._reject_by_plot.get(plot, set())

        if selected_set:
            _apply_one("selected", selected_set, Brushes.Selected)
        if show_set:
            show_size = (Config.getint("widget", "vispy_marker_size", 6) or 6) + 4
            if not getattr(plot, "_full_detail", False):
                show_size = max(4, int(show_size * 0.65))
            _apply_one("show", show_set, Brushes.Show, size_override=show_size)
        if loaded_set:
            _apply_one("loaded", loaded_set, Brushes.LoadedOverlay)
        if reject_set:
            display_reject = reject_set - selected_global if selected_global else set(reject_set)
            _apply_one("reject", display_reject, Brushes.Reject, symbol='x')

    def _render_plot(self, plot, dataset, full_detail):
        plot.parity_mode = is_parity_plot(dataset)
        plot.title = dataset.title
        self._main_plot_view.range_mode = self._range_mode
        self._preview_plot_view.range_mode = self._range_mode

        layer_key, brush, pen, marker_size, cache_signature, index_signature = self._plot_cache_signature(plot, dataset, full_detail)
        if full_detail:
            plot.set_external_chrome(self._external_chrome_enabled)
            plot.set_full_detail(True)
            self._main_plot_view.render(plot, dataset, brush, pen, marker_size, layer_key, cache_signature, index_signature)
        else:
            plot.set_external_chrome(False)
            plot.set_full_detail(False)
            self._preview_plot_view.render(plot, dataset, brush, pen, marker_size)
        plot._plot_full_detail = bool(full_detail)
        self._apply_plot_annotations(plot, dataset, full_detail)

    def _plot_dataset_on_axes(self, plot, dataset, full_detail: bool):
        total_t0 = time.perf_counter()
        if not full_detail:
            self._render_plot(plot, dataset, False)
            _vispy_perf_log(
                "plot.dataset",
                title=getattr(dataset, "title", ""),
                detail="preview",
                path="preview",
                total_ms=f"{_elapsed_ms(total_t0):.3f}",
            )
            return
        plot.parity_mode = is_parity_plot(dataset)
        plot.title = dataset.title
        plot.set_external_chrome(self._external_chrome_enabled)

        signature_t0 = time.perf_counter()
        layer_key, brush, pen, marker_size, cache_signature, index_signature = self._plot_cache_signature(plot, dataset, full_detail)
        signature_ms = _elapsed_ms(signature_t0)
        if (
            full_detail
            and plot._scatter_signatures.get(layer_key) == cache_signature
            and plot._scatter_index_signatures.get(layer_key) == index_signature
            and plot.activate_scatter_layer(layer_key, cache_signature=cache_signature, index_signature=index_signature)
        ):
            plot._plot_full_detail = bool(full_detail)
            _vispy_perf_log(
                "plot.dataset",
                title=getattr(dataset, "title", ""),
                detail="full",
                path="reuse_full",
                signature_ms=f"{signature_ms:.3f}",
                total_ms=f"{_elapsed_ms(total_t0):.3f}",
            )
            return

        index_t0 = time.perf_counter()
        active_indices = self._active_point_indices(dataset)
        display_indices = self._dataset_cache.main_display_indices(
            dataset,
            plot.parity_mode,
            self._range_mode,
            active_indices=active_indices,
        )
        arrays_t0 = time.perf_counter()
        x, y, structure_index = self._full_plot_arrays(dataset)
        arrays_ms = _elapsed_ms(arrays_t0)
        display_indices = _ordered_display_indices(dataset, display_indices, int(np.asarray(x).size))
        view_range = self._dataset_cache.dataset_range(dataset, plot.parity_mode, self._range_mode)
        index_ms = _elapsed_ms(index_t0)
        activate_t0 = time.perf_counter()
        if plot.activate_scatter_layer(
            layer_key,
            cache_signature=cache_signature,
            indices=display_indices,
            index_signature=index_signature,
            view_range=view_range,
        ):
            plot._plot_full_detail = bool(full_detail)
            _vispy_perf_log(
                "plot.dataset",
                title=getattr(dataset, "title", ""),
                detail="full",
                path="reuse_layer",
                active_indices=0 if display_indices is None else int(display_indices.size),
                signature_ms=f"{signature_ms:.3f}",
                index_ms=f"{index_ms:.3f}",
                activate_ms=f"{_elapsed_ms(activate_t0):.3f}",
                total_ms=f"{_elapsed_ms(total_t0):.3f}",
            )
            return

        resolved_brush, resolved_pen = resolve_default_scatter_style(brush, pen)
        point_colors = getattr(dataset, "point_colors", None)
        scatter_t0 = time.perf_counter()
        plot.scatter(
            x,
            y,
            data=structure_index,
            brush=resolved_brush,
            pen=resolved_pen,
            point_colors=point_colors,
            symbol='o',
            size=marker_size,
            layer_key=layer_key,
            cache_signature=cache_signature,
            indices=display_indices,
            index_signature=index_signature,
            view_range=view_range,
        )
        scatter_ms = _elapsed_ms(scatter_t0)
        plot._plot_full_detail = bool(full_detail)
        _vispy_perf_log(
            "plot.dataset",
            title=getattr(dataset, "title", ""),
            detail="full",
            path="upload",
            points=np.asarray(x).size,
            active_indices=0 if display_indices is None else int(display_indices.size),
            signature_ms=f"{signature_ms:.3f}",
            index_ms=f"{index_ms:.3f}",
            arrays_ms=f"{arrays_ms:.3f}",
            scatter_ms=f"{scatter_ms:.3f}",
            total_ms=f"{_elapsed_ms(total_t0):.3f}",
        )

    def auto_range(self):
        """Reset active axes view bounds back to the current range_mode (smart or full)."""
        if self.current_axes is None:
            return
        dataset = self.get_axes_dataset(self.current_axes)
        if dataset is not None:
            parity = is_parity_plot(dataset)
            x_range, y_range = self._dataset_cache.dataset_range(dataset, parity, self._range_mode)
            if self.current_axes._active_scatter_layer is not None:
                self.current_axes._scatter_ranges[self.current_axes._active_scatter_layer] = (x_range, y_range)
            self.current_axes._apply_data_range(x_range, y_range, padded=True)
            self.current_axes.update_diagonal()
            self.current_axes.update_grid_lines()
            self._apply_plot_annotations(self.current_axes, dataset, True)
        else:
            self.current_axes.auto_range(range_mode=self._range_mode)
        self.viewMetaChanged.emit()


    def pan(self ,checked):
        """Enable or disable panning mode on the active axes.
        
        Parameters
        ----------
        checked : bool
            Whether panning should be enabled.
        """
        self.current_axes.view.camera.interactive = checked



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

        else:
            self.draw_mode = False
            pass

    @timeit

    def plot_nep_result(self, preserve_selection=False):
        """Render all dataset scatter plots and refresh overlay layers.
        
        Notes
        -----
        Called after data mutations to keep the canvas in sync with the dataset.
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
        sync_hook = getattr(self, "_phase_space_sync_hook", None)
        if callable(sync_hook):
            sync_hook()
        self._ensure_plot_dataset_indices()
        # Clear all overlays so deleted selections do not persist visually
        for plot in self.axes_list:
            if self._is_plot_rendered(plot) and hasattr(plot, 'clear_overlays'):
                plot.clear_overlays()
            if plot in self._selected_by_plot:
                self._selected_by_plot[plot].clear()
            if plot in self._show_by_plot:
                self._show_by_plot[plot].clear()
            if plot in self._loaded_by_plot:
                self._loaded_by_plot[plot].clear()
            if plot in self._reject_by_plot:
                self._reject_by_plot[plot].clear()

        for plot_index, dataset_index in enumerate(self._plot_dataset_indices):
            if plot_index >= len(self.axes_list) or dataset_index >= len(self.nep_result_data.datasets):
                continue
            if plot_index == 0 and self.is_phase_space_active:
                _dataset = self._phase_space_dataset
            else:
                _dataset = self.nep_result_data.datasets[dataset_index]
            plot = self.axes_list[plot_index]
            rendered = self._is_plot_rendered(plot)

            is_current_plot = plot is self.current_axes
            if rendered:
                self._plot_dataset_on_axes(plot, _dataset, is_current_plot)

            if is_current_plot:
                if _dataset.group_array.num != 0:
                    if self.structure_index not in _dataset.group_array.now_data:
                        self.structure_index = _dataset.group_array.now_data[0]
                        self.structureIndexChanged.emit(self.structure_index)
                elif rendered:
                    plot.set_current_point([], [])

            if rendered and is_current_plot:
                self._apply_plot_annotations(plot, _dataset, True)

        # Restore reject highlights after a full replot.
        reject = getattr(self.nep_result_data, "reject_index", None)
        if reject:
            self.set_reject_highlight(list(reject), True)
        if preserve_selection:
            self.rebuild_selection_display()
        self._refresh_current_point_marker()
        self.prewarm_overlay_position_cache()
        if self._search_highlight_indices:
            self.set_search_highlight(self._search_highlight_indices)
        self.viewMetaChanged.emit()
        self.overlaysChanged.emit()

    def _refresh_current_axes_annotations(self):
        """Refresh labels and RMSE text after promoting a thumbnail to the main plot."""
        plot = self.current_axes
        dataset = self.get_axes_dataset(plot)
        if plot is None or dataset is None:
            return
        self._apply_plot_annotations(plot, dataset, True)

    def convert_pos(self, plot, pos):
        """Convert a relative position tuple to view coordinates."""
        bounds = plot._current_view_bounds() if hasattr(plot, "_current_view_bounds") else None
        if bounds is not None:
            x_range, y_range = bounds
        else:
            x_range = plot.xaxis.axis.domain
            y_range = plot.yaxis.axis.domain

        x_percent = pos[0]
        y_percent = pos[1]

        x_pos = x_range[0] + x_percent * (x_range[1] - x_range[0])
        y_pos = y_range[0] + y_percent * (y_range[1] - y_range[0])
        return x_pos, y_pos
    def _refresh_current_point_marker(self):
        if self.nep_result_data is None or not self.axes_list:
            return
        self.plot_current_point(self.structure_index)

    def plot_current_point(self, structure_index):
        """Highlight the selected structure across all rendered axes.
        
        Parameters
        ----------
        structure_index : int
            Structure index to highlight.
        """
        self.structure_index = structure_index
        for plot in self.axes_list:
            if not self._is_plot_rendered(plot):
                continue
            dataset = self.get_axes_dataset(plot)
            if dataset is None:
                plot.set_current_point([], [])
                continue
            array_index = dataset.convert_index(structure_index)
            if dataset.is_visible(array_index):
                rows = dataset.all_data[array_index]
                plot.set_current_point(
                    plot_x_coordinates(dataset, rows, array_index), rows[:, dataset.y_cols].ravel()
                )
            else:
                plot.set_current_point([], [])
        self.overlaysChanged.emit()

    def _overlay_cache_signature(self, dataset):
        data = getattr(dataset, "data", None)
        group_array = getattr(dataset, "group_array", None)
        raw_x = getattr(dataset, "__dict__", {}).get("x")
        raw_y = getattr(dataset, "__dict__", {}).get("y")
        raw_sidx = getattr(dataset, "__dict__", {}).get("structure_index")
        data_array = getattr(data, "all_data", None)
        group_array_data = getattr(group_array, "all_data", None)
        x_source = data_array if data_array is not None else raw_x
        y_source = data_array if data_array is not None else raw_y
        sidx_source = group_array_data if group_array_data is not None else raw_sidx
        return (
            id(dataset),
            id(x_source),
            id(y_source),
            id(sidx_source),
            getattr(data, "version", 0),
            getattr(group_array, "version", 0),
            np.shape(x_source if x_source is not None else ()),
            np.shape(y_source if y_source is not None else ()),
            np.shape(sidx_source if sidx_source is not None else ()),
            int(getattr(dataset, "cols", 0) or 0),
            int(getattr(dataset, "_plot_coord_version", getattr(dataset, "_content_version", 0)) or 0),
        )

    def _overlay_position_lookup(self, dataset):
        signature = self._overlay_cache_signature(dataset)
        cached = self._overlay_position_cache.get(signature)
        if cached is not None:
            return cached

        t0 = time.perf_counter()
        group_array = getattr(dataset, "group_array", None)
        active_indices = self._dataset_cache.active_indices(dataset) if hasattr(dataset, "all_data") else None
        cols = int(getattr(dataset, "cols", 0) or 0)

        if hasattr(dataset, "all_data") and active_indices is None and hasattr(dataset, "x_cols") and hasattr(dataset, "y_cols"):
            # Zero-copy fast path when all rows are active: reuse cached arrays directly.
            x, y, _ = self._dataset_cache.arrays(dataset)
            all_data = np.asarray(dataset.all_data)
            if cols == 0 and all_data.ndim >= 2 and all_data.shape[1] >= 2:
                cols = all_data.shape[1] // 2
            row_groups = getattr(group_array, "all_data", None) if group_array is not None else None
        elif hasattr(dataset, "now_data") and hasattr(dataset, "x_cols") and hasattr(dataset, "y_cols"):
            rows = np.asarray(dataset.now_data)
            if cols == 0 and rows.ndim >= 2 and rows.shape[1] >= 2:
                cols = rows.shape[1] // 2
            if cols == 0:
                x = rows.reshape(-1)
                y = x
            else:
                x = plot_x_coordinates(dataset, rows)
                y = rows[:, dataset.y_cols].ravel()
            row_groups = getattr(group_array, "now_data", None) if group_array is not None else None
        else:
            x = np.asarray(dataset.x).reshape(-1)
            y = np.asarray(dataset.y).reshape(-1)
            row_groups = getattr(group_array, "now_data", None) if group_array is not None else None

        if row_groups is not None and cols > 0:
            row_groups = np.asarray(row_groups, dtype=np.int64).reshape(-1)
            count = min(x.size, y.size, row_groups.size * cols)
            rows_n = count // cols
            row_groups = row_groups[:rows_n]
            sidx = row_groups
            scale = cols
            x = x[: rows_n * cols]
            y = y[: rows_n * cols]
        else:
            sidx = np.asarray(dataset.structure_index, dtype=np.int64).reshape(-1)
            count = min(x.size, y.size, sidx.size)
            x = x[:count]
            y = y[:count]
            sidx = sidx[:count]
            scale = 1

        use_sentinel = not bool(getattr(dataset, "disable_negative_sentinel", False))
        n_sidx = int(sidx.size)
        if n_sidx == 0:
            lookup = {
                "x": x,
                "y": y,
                "row_sidx": sidx,
                "unique": np.empty(0, dtype=np.int64),
                "starts": np.empty(0, dtype=np.int64),
                "counts": np.empty(0, dtype=np.int64),
                "scale": scale,
                "order": None,
                "spatial_index": None,
                "filter_negative_sentinel": use_sentinel,
            }
        else:
            if n_sidx == 1:
                unique = sidx.astype(np.int64, copy=False)
                starts = np.zeros(1, dtype=np.int64)
                counts = np.ones(1, dtype=np.int64)
                order = None
            elif bool(np.all(sidx[:-1] < sidx[1:])):
                # Strictly increasing (1 row per structure): O(N) check, zero np.unique/sort.
                unique = sidx.astype(np.int64, copy=False)
                starts = np.arange(n_sidx, dtype=np.int64)
                counts = np.ones(n_sidx, dtype=np.int64)
                order = None
            elif bool(np.all(sidx[:-1] <= sidx[1:])):
                # Non-decreasing (per-atom force/mforce): single O(N) boundary scan, zero np.unique.
                boundaries = np.flatnonzero(sidx[1:] != sidx[:-1]) + 1
                starts = np.empty(boundaries.size + 1, dtype=np.int64)
                starts[0] = 0
                starts[1:] = boundaries
                unique = sidx[starts].astype(np.int64, copy=False)
                counts = np.empty_like(starts)
                counts[:-1] = starts[1:] - starts[:-1]
                counts[-1] = n_sidx - starts[-1]
                order = None
            else:
                order = np.argsort(sidx, kind="stable")
                sorted_sidx = sidx[order]
                boundaries = np.flatnonzero(sorted_sidx[1:] != sorted_sidx[:-1]) + 1
                starts = np.empty(boundaries.size + 1, dtype=np.int64)
                starts[0] = 0
                starts[1:] = boundaries
                unique = sorted_sidx[starts].astype(np.int64, copy=False)
                counts = np.empty_like(starts)
                counts[:-1] = starts[1:] - starts[:-1]
                counts[-1] = n_sidx - starts[-1]

            lookup = {
                "x": x,
                "y": y,
                "row_sidx": sidx,
                "unique": unique,
                "starts": starts.astype(np.int64, copy=False),
                "counts": counts.astype(np.int64, copy=False),
                "scale": scale,
                "order": order,
                "spatial_index": None,
                "filter_negative_sentinel": use_sentinel,
            }

        dataset_id = id(dataset)
        for key in list(self._overlay_position_cache):
            if key[0] == dataset_id and key != signature:
                self._overlay_position_cache.pop(key, None)
        self._overlay_position_cache[signature] = lookup
        _vispy_perf_log(
            "overlay.cache_build",
            points=count,
            structures=lookup["unique"].size,
            scale=scale,
            sorted=lookup["order"] is None,
            ms=f"{_elapsed_ms(t0):.3f}",
        )
        return lookup

    def prewarm_overlay_position_cache(self):
        if self.nep_result_data is None:
            return

        total_t0 = time.perf_counter()
        warmed = 0
        overlay_size = Config.getint("widget", "vispy_marker_size", 6) or 6
        for plot in self.axes_list:
            dataset = self.get_axes_dataset(plot)
            if dataset is None:
                continue
            t0 = time.perf_counter()
            self._overlay_position_lookup(dataset)
            if self._is_plot_rendered(plot) and getattr(plot, "_scatter", None):
                plot._ensure_overlay("loaded", color=Brushes.LoadedOverlay, size=overlay_size)
                plot._ensure_overlay("show", color=Brushes.Show, size=overlay_size)
                plot._ensure_overlay("selected", color=Brushes.Selected, size=overlay_size)
            warmed += 1
            _vispy_perf_log(
                "overlay.cache_prewarm_plot",
                title=getattr(dataset, "title", ""),
                ms=f"{_elapsed_ms(t0):.3f}",
            )
        _vispy_perf_log(
            "overlay.cache_prewarm",
            plots=warmed,
            total_ms=f"{_elapsed_ms(total_t0):.3f}",
        )

    def _overlay_positions_for_indices(self, dataset, indices: set[int], dtype=np.float32):
        if not indices:
            return np.empty((0, 2), dtype=np.float32)

        t0 = time.perf_counter()
        lookup = self._overlay_position_lookup(dataset)
        unique = lookup["unique"]
        if unique.size == 0:
            return np.empty((0, 2), dtype=np.float32)

        indices_arr = np.fromiter(indices, dtype=np.int64)
        if lookup["order"] is None and indices_arr.size > unique.size * 0.75:
            selected_mask = np.zeros(unique.size, dtype=bool)
            positions = np.searchsorted(unique, indices_arr)
            in_bounds = positions < unique.size
            positions = positions[in_bounds]
            valid_indices = indices_arr[in_bounds]
            valid = unique[positions] == valid_indices
            selected_mask[positions[valid]] = True

            starts = lookup["starts"]
            counts = lookup["counts"]
            scale = int(lookup.get("scale", 1) or 1)
            point_counts = counts * scale
            total_points = int(np.sum(point_counts))
            point_mask = np.ones(total_points, dtype=bool)
            missing = np.nonzero(~selected_mask)[0]
            if missing.size:
                point_starts = starts[missing] * scale
                for start, count in zip(point_starts, point_counts[missing]):
                    point_mask[int(start):int(start + count)] = False
            pos = np.column_stack([lookup["x"][point_mask], lookup["y"][point_mask]])
            if dtype is not None:
                pos = pos.astype(dtype, copy=False)
            _vispy_perf_log(
                "overlay.positions",
                requested=indices_arr.size,
                matched=int(np.count_nonzero(selected_mask)),
                points=pos.shape[0],
                mode="dense",
                ms=f"{_elapsed_ms(t0):.3f}",
            )
            return pos

        positions = np.searchsorted(unique, indices_arr)
        in_bounds = positions < unique.size
        valid = np.zeros(indices_arr.shape, dtype=bool)
        valid[in_bounds] = unique[positions[in_bounds]] == indices_arr[in_bounds]
        positions = positions[valid]
        if positions.size == 0:
            _vispy_perf_log(
                "overlay.positions",
                requested=indices_arr.size,
                matched=0,
                points=0,
                ms=f"{_elapsed_ms(t0):.3f}",
            )
            return np.empty((0, 2), dtype=np.float32)

        starts = lookup["starts"][positions]
        counts = lookup["counts"][positions]
        scale = int(lookup.get("scale", 1) or 1)
        total = int(np.sum(counts) * scale)
        order = lookup["order"]
        if order is None:
            point_starts = starts * scale
            point_counts = counts * scale
            if point_counts.size > 0 and bool(np.all(point_counts == point_counts[0])):
                offsets = np.arange(int(point_counts[0]), dtype=np.int64)
                result_indices = (point_starts[:, None] + offsets[None, :]).ravel()
            else:
                group_offsets = np.arange(total, dtype=np.int64) - np.repeat(np.cumsum(point_counts) - point_counts, point_counts)
                result_indices = np.repeat(point_starts, point_counts) + group_offsets
        else:
            if counts.size > 0 and bool(np.all(counts == counts[0])):
                row_offsets = np.arange(int(counts[0]), dtype=np.int64)
                row_indices = (starts[:, None] + row_offsets[None, :]).ravel()
            else:
                row_total = int(np.sum(counts))
                row_offsets = np.arange(row_total, dtype=np.int64) - np.repeat(np.cumsum(counts) - counts, counts)
                row_indices = np.repeat(starts, counts) + row_offsets
            row_indices = order[row_indices]
            if scale > 1:
                comp_offsets = np.arange(scale, dtype=np.int64)
                result_indices = (row_indices[:, None] * scale + comp_offsets[None, :]).ravel()
            else:
                result_indices = row_indices

        pos = np.column_stack([lookup["x"][result_indices], lookup["y"][result_indices]])
        if dtype is not None:
            pos = pos.astype(dtype, copy=False)
        _vispy_perf_log(
            "overlay.positions",
            requested=indices_arr.size,
            matched=positions.size,
            points=pos.shape[0],
            ms=f"{_elapsed_ms(t0):.3f}",
        )
        return pos

    def _preview_overlay_image_for_indices(self, plot, dataset, indices: set[int], brush):
        if getattr(plot, "_full_detail", False):
            return None
        base_image = getattr(plot, "_preview_image_source", None)
        preview_range = getattr(plot, "_preview_image_range", None)
        if base_image is None or preview_range is None:
            return None
        if not indices:
            return np.zeros_like(np.asarray(base_image, dtype=np.uint8))

        t0 = time.perf_counter()
        lookup = self._overlay_position_lookup(dataset)
        unique = lookup["unique"]
        if unique.size == 0:
            return np.zeros_like(np.asarray(base_image, dtype=np.uint8))

        indices_arr = np.fromiter(indices, dtype=np.int64)
        positions = np.searchsorted(unique, indices_arr)
        in_bounds = positions < unique.size
        positions = positions[in_bounds]
        valid_indices = indices_arr[in_bounds]
        valid = unique[positions] == valid_indices
        selected_mask = np.zeros(unique.size, dtype=bool)
        selected_mask[positions[valid]] = True
        matched = int(np.count_nonzero(selected_mask))
        ratio = matched / float(unique.size)
        if ratio < VISPY_PREVIEW_RASTER_OVERLAY_MIN_RATIO:
            return None

        base = np.asarray(base_image, dtype=np.uint8)
        image = np.zeros_like(base)
        color = np.asarray(plot.convert_color(brush), dtype=np.float32).reshape(-1)
        rgb = np.clip(color[:3] * 255, 0, 255).astype(np.uint8)
        alpha_factor = float(color[3]) if color.size >= 4 else 1.0
        image[..., :3] = rgb
        image[..., 3] = np.clip(base[..., 3].astype(np.float32) * max(0.35, alpha_factor), 0, 255).astype(np.uint8)

        missing = unique[~selected_mask]
        if missing.size:
            counts = getattr(plot, "_preview_counts", None)
            if counts is None:
                return None
            pos = self._overlay_positions_for_indices(dataset, set(missing.tolist()), dtype=None)
            pixels = self._dataset_cache.preview_pixels(pos[:, 0], pos[:, 1], *preview_range)
            # Remove unselected samples before expanding the marker footprint.
            remaining = counts.copy()
            np.subtract.at(remaining.ravel(), pixels, 1)
            image[..., 3] = self._dataset_cache.preview_alpha(remaining, max(0.35, alpha_factor))

        _vispy_perf_log(
            "overlay.preview_image",
            title=getattr(dataset, "title", ""),
            requested=indices_arr.size,
            matched=matched,
            missing=int(missing.size),
            ratio=f"{ratio:.3f}",
            ms=f"{_elapsed_ms(t0):.3f}",
        )
        return image

    @timeit
    def update_scatter_color(self,structure_index,color=Brushes.Selected):
        # Switch to overlay layers so we don't reupload the entire base VBO
        """Update overlay colours to reflect the latest selection state.
        
        Parameters
        ----------
        structure_index : Sequence[int]
            Indices whose colours should be refreshed.
        color : Any, optional
            Brush applied to the selected points.
        """
        if color is Brushes.Show:
            self.set_search_highlight(structure_index)
            return

        total_t0 = time.perf_counter()
        idx = np.atleast_1d(np.asarray(structure_index)).astype(np.int64)
        if idx.size == 0:
            return

        selected_global = set(getattr(self.nep_result_data, "select_index", set())) if self.nep_result_data is not None else set()
        idx_list = idx.tolist()
        idx_set = set(idx_list)
        total_positions_ms = 0.0
        total_overlay_ms = 0.0
        for plot in self.axes_list:
            plot_t0 = time.perf_counter()
            rendered = self._is_plot_rendered(plot)
            if rendered and not plot._scatter and getattr(plot, "_preview_image", None) is None:
                continue
            # init overlay sets for this plot
            if plot not in self._selected_by_plot:
                self._selected_by_plot[plot] = set()
            if plot not in self._show_by_plot:
                self._show_by_plot[plot] = set()
            if plot not in self._loaded_by_plot:
                self._loaded_by_plot[plot] = set()

            sets_t0 = time.perf_counter()
            dirty_layers = set()
            if color is Brushes.Default:
                # Selection changes never mutate the independent search preview.
                self._selected_by_plot[plot].difference_update(idx_list)
                self._loaded_by_plot[plot].difference_update(idx_list)
                dirty_layers.update(("selected", "loaded"))
            elif color is Brushes.Selected:
                # Search halo remains visible around selected points.
                loaded_dirty = bool(self._loaded_by_plot[plot].intersection(idx_set))
                self._selected_by_plot[plot].update(idx_list)
                self._loaded_by_plot[plot].difference_update(idx_list)
                dirty_layers.add("selected")
                if loaded_dirty:
                    dirty_layers.add("loaded")
            elif color is Brushes.LoadedOverlay:
                show_dirty = bool(self._show_by_plot[plot].intersection(idx_set))
                self._loaded_by_plot[plot].update(idx_list)
                self._show_by_plot[plot].difference_update(idx_list)
                dirty_layers.add("loaded")
                if show_dirty:
                    dirty_layers.add("show")
            else:
                # Fallback: treat as selected
                self._selected_by_plot[plot].update(idx_list)
                dirty_layers.add("selected")
            sets_ms = _elapsed_ms(sets_t0)

            if not rendered:
                continue

            dataset = self.get_axes_dataset(plot)
            if dataset is None:
                continue

            # Update overlays (filled squares, no edges for perf)
            overlay_size = Config.getint("widget", "vispy_marker_size", 6) or 6
            if not getattr(plot, "_full_detail", False):
                overlay_size = max(3, int(overlay_size * 0.65))
            position_ms = 0.0
            overlay_t0 = time.perf_counter()

            def _refresh_overlay(name, indices, brush, symbol='o'):
                nonlocal position_ms
                pos_t0 = time.perf_counter()
                if symbol == 'o' and not getattr(plot, "_full_detail", False):
                    preview_range = getattr(plot, "_preview_image_range", None)
                    if not indices and preview_range is not None:
                        position_ms += _elapsed_ms(pos_t0)
                        plot.set_overlay_image(name, None, *preview_range)
                        return
                    image = self._preview_overlay_image_for_indices(plot, dataset, indices, brush)
                    if image is not None:
                        position_ms += _elapsed_ms(pos_t0)
                        plot.set_overlay_image(name, image, *preview_range)
                        return
                pos = self._overlay_positions_for_indices(dataset, indices)
                position_ms += _elapsed_ms(pos_t0)
                if pos.size:
                    plot.set_overlay_positions(name, pos, color=brush, size=overlay_size, symbol=symbol)
                else:
                    plot.set_overlay_positions(name, np.empty((0, 2), dtype=np.float32), color=brush, size=overlay_size, symbol=symbol)

            if "selected" in dirty_layers:
                _refresh_overlay("selected", self._selected_by_plot[plot], Brushes.Selected)
            if "show" in dirty_layers:
                _refresh_overlay("show", self._show_by_plot[plot], Brushes.Show)
            if "loaded" in dirty_layers:
                _refresh_overlay("loaded", self._loaded_by_plot[plot], Brushes.LoadedOverlay)

            # Keep reject overlay on top of show but below selected.
            reject_set = self._reject_by_plot.get(plot, set())
            display_reject = reject_set - selected_global if reject_set else set()
            if reject_set and bool(reject_set.intersection(idx_set)):
                _refresh_overlay("reject", display_reject, Brushes.Reject, symbol='x')
            overlay_ms = _elapsed_ms(overlay_t0)
            total_positions_ms += position_ms
            total_overlay_ms += overlay_ms
            _vispy_perf_log(
                "overlay.update_plot",
                title=getattr(dataset, "title", ""),
                changed=idx.size,
                dirty=",".join(sorted(dirty_layers)) or "-",
                selected=len(self._selected_by_plot[plot]),
                show=len(self._show_by_plot[plot]),
                loaded=len(self._loaded_by_plot[plot]),
                reject=len(display_reject),
                sets_ms=f"{sets_ms:.3f}",
                positions_ms=f"{position_ms:.3f}",
                overlay_ms=f"{overlay_ms:.3f}",
                total_ms=f"{_elapsed_ms(plot_t0):.3f}",
            )
        _vispy_perf_log(
            "overlay.update_total",
            changed=idx.size,
            plots=len(self.axes_list),
            positions_ms=f"{total_positions_ms:.3f}",
            overlay_ms=f"{total_overlay_ms:.3f}",
            total_ms=f"{_elapsed_ms(total_t0):.3f}",
        )
        self.overlaysChanged.emit()

    def set_search_highlight(self, indices):
        """Replace the current search overlay on every result subplot."""
        super().set_search_highlight(indices)
        wanted = set(self._search_highlight_indices)
        for plot in self.axes_list:
            self._show_by_plot[plot] = set(wanted)
            if not self._is_plot_rendered(plot):
                continue
            dataset = self.get_axes_dataset(plot)
            if dataset is None:
                continue
            overlay_size = (Config.getint("widget", "vispy_marker_size", 6) or 6) + 4
            if not getattr(plot, "_full_detail", False):
                preview_range = getattr(plot, "_preview_image_range", None)
                image = self._preview_overlay_image_for_indices(plot, dataset, wanted, Brushes.Show)
                if image is not None and preview_range is not None:
                    plot.set_overlay_image("show", image, *preview_range)
                    continue
                overlay_size = max(4, int(overlay_size * 0.65))
            positions = self._overlay_positions_for_indices(dataset, wanted)
            plot.set_overlay_positions("show", positions, color=Brushes.Show, size=overlay_size)
        self.overlaysChanged.emit()

    def clear_search_highlight(self):
        """Clear only the search overlay, preserving selection and rejects."""
        super().clear_search_highlight()
        empty = np.empty((0, 2), dtype=np.float32)
        for plot in self.axes_list:
            self._show_by_plot.setdefault(plot, set()).clear()
            if not self._is_plot_rendered(plot):
                continue
            overlay_size = Config.getint("widget", "vispy_marker_size", 6) or 6
            plot.set_overlay_positions("show", empty, color=Brushes.Show, size=overlay_size)
            preview_range = getattr(plot, "_preview_image_range", None)
            if preview_range is not None:
                plot.set_overlay_image("show", None, *preview_range)
        self.overlaysChanged.emit()

    def rebuild_selection_display(self):
        """Rebuild selected overlays from the current selection set."""
        if self.nep_result_data is None:
            return
        selected = set(getattr(self.nep_result_data, "select_index", set()))
        overlay_size = Config.getint("widget", "vispy_marker_size", 6) or 6
        for plot in self.axes_list:
            dataset = self.get_axes_dataset(plot)
            if dataset is None:
                continue
            if plot not in self._selected_by_plot:
                self._selected_by_plot[plot] = set()
            if plot not in self._show_by_plot:
                self._show_by_plot[plot] = set()
            if plot not in self._loaded_by_plot:
                self._loaded_by_plot[plot] = set()
            self._selected_by_plot[plot] = set(selected)
            self._loaded_by_plot[plot].difference_update(selected)
            if not self._is_plot_rendered(plot):
                continue
            size = overlay_size
            if not getattr(plot, "_full_detail", False):
                size = max(3, int(size * 0.65))
            pos = self._overlay_positions_for_indices(dataset, selected)
            plot.set_overlay_positions("selected", pos, color=Brushes.Selected, size=size)
            reject_set = self._reject_by_plot.get(plot, set())
            if reject_set:
                display_reject = reject_set - selected
                reject_pos = self._overlay_positions_for_indices(dataset, display_reject)
                plot.set_overlay_positions("reject", reject_pos, color=Brushes.Reject, size=size, symbol='x')
        self.overlaysChanged.emit()

    def set_reject_highlight(self, structure_indices, enabled: bool) -> None:
        """Toggle the reject highlight overlay for the provided structure indices.

        Notes
        -----
        Reject highlighting is independent from selection. Selected points are
        removed from the reject overlay to keep selection visually dominant.
        """
        if self.nep_result_data is None:
            return

        idx = np.atleast_1d(np.asarray(structure_indices, dtype=np.int64)).ravel()
        if idx.size == 0:
            return

        selected = set(getattr(self.nep_result_data, "select_index", set()))
        indices = idx.tolist()

        for plot in self.axes_list:
            rendered = self._is_plot_rendered(plot)
            if rendered and not getattr(plot, "_scatter", None) and getattr(plot, "_preview_image", None) is None:
                continue
            if plot not in self._reject_by_plot:
                self._reject_by_plot[plot] = set()

            if enabled:
                self._reject_by_plot[plot].update(indices)
            else:
                self._reject_by_plot[plot].difference_update(indices)

            if not rendered:
                continue

            dataset = self.get_axes_dataset(plot)
            if dataset is None:
                continue

            overlay_size = Config.getint("widget", "vispy_marker_size", 6) or 6
            if not getattr(plot, "_full_detail", False):
                overlay_size = max(3, int(overlay_size * 0.65))

            display_reject = self._reject_by_plot[plot] - selected if selected else set(self._reject_by_plot[plot])
            if not display_reject:
                plot.set_overlay_positions(
                    "reject",
                    np.empty((0, 2), dtype=np.float32),
                    color=Brushes.Reject,
                    size=overlay_size,
                    symbol="x",
                )
                continue

            pos = self._overlay_positions_for_indices(dataset, display_reject)
            plot.set_overlay_positions(
                "reject",
                pos,
                color=Brushes.Reject,
                size=overlay_size,
                symbol="x",
            )
        self.overlaysChanged.emit()

    def apply_overlay_groups(self, loaded_index, selected_index) -> None:
        """Apply read-only overlay coloring for a synthetic single-plot dataset."""
        if self.nep_result_data is None:
            return

        self.clear_search_highlight()

        loaded_ids = {int(v) for v in np.atleast_1d(np.asarray(loaded_index, dtype=np.int64)).tolist()} if loaded_index is not None else set()
        selected_ids = {int(v) for v in np.atleast_1d(np.asarray(selected_index, dtype=np.int64)).tolist()} if selected_index is not None else set()

        for plot in self.axes_list:
            self._selected_by_plot.setdefault(plot, set()).clear()
            self._show_by_plot.setdefault(plot, set()).clear()
            self._loaded_by_plot.setdefault(plot, set()).clear()
            self._reject_by_plot.setdefault(plot, set())

        if loaded_ids:
            self.update_scatter_color(sorted(loaded_ids), Brushes.LoadedOverlay)
        if selected_ids:
            self.update_scatter_color(sorted(selected_ids), Brushes.Selected)
        self.overlaysChanged.emit()


    def select_point_from_polygon(self, polygon_xy, reverse):
        """Select points enclosed by the polygon drawn by the user."""
        total_t0 = time.perf_counter()
        arrays_t0 = time.perf_counter()
        x, y, row_sidx, scale, lookup = self._interaction_lookup_for_axes(self.current_axes)
        arrays_ms = _elapsed_ms(arrays_t0)
        if x is None or y is None or row_sidx is None or x.size == 0:
            _vispy_perf_log(
                "polygon.select",
                points=0,
                selected=0,
                arrays_ms=f"{arrays_ms:.3f}",
                total_ms=f"{_elapsed_ms(total_t0):.3f}",
            )
            return

        polygon_xy = np.asarray(polygon_xy, dtype=np.float64)
        if polygon_xy.ndim != 2 or polygon_xy.shape[0] < 3:
            self.select_index([], reverse)
            return

        px = polygon_xy[:, 0]
        py = polygon_xy[:, 1]
        xmin = float(np.min(px))
        xmax = float(np.max(px))
        ymin = float(np.min(py))
        ymax = float(np.max(py))

        is_pip_patched = (
            "is_point_in_polygon" in getattr(self, "__dict__", {})
            or getattr(type(self), "is_point_in_polygon", None) is not CanvasBase.is_point_in_polygon
        )
        spatial = (
            self._spatial_index_for_lookup(lookup)
            if (not is_pip_patched and x.size > POLYGON_GRID_CULL_MIN_CANDIDATES)
            else None
        )

        mask_t0 = time.perf_counter()
        stack_ms = 0.0
        pip_ms = 0.0
        candidates_count = 0
        dataset = self.get_axes_dataset(self.current_axes)
        use_sentinel = (
            not bool(getattr(dataset, "disable_negative_sentinel", False))
            if dataset is not None
            else bool(lookup.get("filter_negative_sentinel", True) if lookup is not None else True)
        )

        if spatial is not None:
            accepted_pts, boundary_pts = spatial.query_polygon_cells(polygon_xy, self.is_point_in_polygon)
            mask_ms = _elapsed_ms(mask_t0)
            selected_parts = []
            if accepted_pts.size:
                selected_parts.append(accepted_pts)
            if boundary_pts.size:
                bx = x[boundary_pts]
                by = y[boundary_pts]
                bmask = np.isfinite(bx) & np.isfinite(by) & (bx >= xmin) & (bx <= xmax) & (by >= ymin) & (by <= ymax)
                if use_sentinel:
                    bmask &= bx > -10000
                if np.any(bmask):
                    b_cand = boundary_pts[bmask]
                    candidates_count = int(b_cand.size)
                    stack_t0 = time.perf_counter()
                    points = np.column_stack([bx[bmask], by[bmask]])
                    stack_ms = _elapsed_ms(stack_t0)
                    pip_t0 = time.perf_counter()
                    inside = self.is_point_in_polygon(points, polygon_xy)
                    pip_ms = _elapsed_ms(pip_t0)
                    if np.any(inside):
                        selected_parts.append(b_cand[inside])
            if not selected_parts:
                self.select_index([], reverse)
                return
            selected_point_ids = (
                selected_parts[0] if len(selected_parts) == 1 else np.concatenate(selected_parts)
            )
            unique_t0 = time.perf_counter()
            row_ids = selected_point_ids // scale if scale > 1 else selected_point_ids
            select_index = np.unique(row_sidx[row_ids]).astype(np.int64).tolist()
            unique_ms = _elapsed_ms(unique_t0)
        else:
            mask = np.isfinite(x) & np.isfinite(y) & (x >= xmin) & (x <= xmax) & (y >= ymin) & (y <= ymax)
            if use_sentinel:
                mask &= x > -10000
            mask_ms = _elapsed_ms(mask_t0)
            if not np.any(mask):
                apply_t0 = time.perf_counter()
                self.select_index([], reverse)
                apply_ms = _elapsed_ms(apply_t0)
                _vispy_perf_log(
                    "polygon.select",
                    points=int(x.size),
                    candidates=0,
                    vertices=int(polygon_xy.shape[0]),
                    selected=0,
                    reverse=bool(reverse),
                    arrays_ms=f"{arrays_ms:.3f}",
                    mask_ms=f"{mask_ms:.3f}",
                    stack_ms="0.000",
                    pip_ms="0.000",
                    unique_ms="0.000",
                    apply_ms=f"{apply_ms:.3f}",
                    total_ms=f"{_elapsed_ms(total_t0):.3f}",
                )
                return
            cand_indices = np.flatnonzero(mask)
            candidates_count = int(cand_indices.size)
            stack_t0 = time.perf_counter()
            points = np.column_stack([x[cand_indices], y[cand_indices]])
            stack_ms = _elapsed_ms(stack_t0)
            pip_t0 = time.perf_counter()
            selected = self.is_point_in_polygon(points, polygon_xy)
            pip_ms = _elapsed_ms(pip_t0)
            unique_t0 = time.perf_counter()
            selected_point_ids = cand_indices[selected]
            row_ids = selected_point_ids // scale if scale > 1 else selected_point_ids
            select_index = np.unique(row_sidx[row_ids]).astype(np.int64).tolist()
            unique_ms = _elapsed_ms(unique_t0)

        # True group isolation: restrict lasso selection strictly to the isolated group
        if select_index and dataset is not None and getattr(dataset, "is_group_isolated", False):
            op_mask = getattr(dataset, "operational_mask", None)
            if op_mask is not None:
                op_arr = np.asarray(op_mask, dtype=bool)
                if op_arr.size > 0:
                    select_index = [
                        sid for sid in select_index
                        if 0 <= sid < op_arr.size and bool(op_arr[sid])
                    ]

        apply_t0 = time.perf_counter()
        self.select_index(select_index, reverse)
        apply_ms = _elapsed_ms(apply_t0)
        _vispy_perf_log(
            "polygon.select",
            points=int(x.size),
            candidates=candidates_count,
            vertices=int(polygon_xy.shape[0]),
            selected=len(select_index),
            reverse=bool(reverse),
            arrays_ms=f"{arrays_ms:.3f}",
            mask_ms=f"{mask_ms:.3f}",
            stack_ms=f"{stack_ms:.3f}",
            pip_ms=f"{pip_ms:.3f}",
            unique_ms=f"{unique_ms:.3f}",
            apply_ms=f"{apply_ms:.3f}",
            total_ms=f"{_elapsed_ms(total_t0):.3f}",
        )
