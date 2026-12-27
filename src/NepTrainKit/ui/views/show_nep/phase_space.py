#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Interactive phase-space, spin, and potential-error data engine for Show NEP."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from math import gcd
from typing import Any

import numpy as np
from PySide6.QtCore import QCoreApplication

from NepTrainKit.config import Config
from NepTrainKit.core.io.selection import NepPlotData


def _tr(text: str) -> str:
    return QCoreApplication.translate("ShowNepWidget", text)


CONFIG_SECTION = "show_nep_phase_space"
PHASE_SPACE_DATASET_INDEX = 9999
_MOMENT_SITE_EPS = 1.0e-4

# High-contrast categorical palette harmonized with NepTrainKit teal accent.
CATEGORICAL_PALETTE: tuple[str, ...] = (
    "#009FAA",  # brand teal
    "#2563EB",  # cobalt blue
    "#EA580C",  # vivid orange
    "#7C3AED",  # violet
    "#16A34A",  # emerald
    "#DB2777",  # magenta
    "#CA8A04",  # ochre gold
    "#0891B2",  # cyan
    "#DC2626",  # crimson
    "#4F46E5",  # indigo
    "#65A30D",  # lime
    "#64748B",  # slate fallback
)

# Luminance-monotonic scientific sequential scale (calm pale ice -> teal -> amber -> deep crimson)
# so hotspot severity stays legible even at small sizes or grayscale.
CONTINUOUS_STOPS: tuple[tuple[float, tuple[float, float, float]], ...] = (
    (0.00, (0.788, 0.914, 0.925)),  # #C9E9EC pale mist teal (low error / calm)
    (0.28, (0.204, 0.678, 0.729)),  # #34ADBA crisp teal
    (0.58, (0.918, 0.631, 0.133)),  # #EAA122 warm amber
    (0.82, (0.859, 0.294, 0.125)),  # #DB4B20 strong vermilion
    (1.00, (0.569, 0.067, 0.129)),  # #911121 deep crimson hotspot
)


def _axis_label(key: str) -> str:
    return {
        "volume_per_atom": _tr("Volume per atom"),
        "energy_per_atom": _tr("Energy per atom"),
        "max_force": _tr("Max force |F|max"),
        "rms_force": _tr("Force norm RMS"),
        "virial_norm": _tr("Virial norm |W|"),
        "mean_moment": _tr("Mean moment |m|"),
        "net_magnetization": _tr("Net moment per site |M|"),
        "spin_alignment": _tr("Net moment ratio |M|/Σ|m|"),
        "spin_collinearity": _tr("Spin collinearity (λmax)"),
        "max_mforce": _tr("Max magnetic force |Fm|max"),
        "num_atoms": _tr("Atoms per cell"),
        "frame_index": _tr("Frame index"),
        "energy_err_abs": _tr("Energy error |ΔE|"),
        "energy_err_signed": _tr("Energy residual ΔE"),
        "force_err_max": _tr("Max force error |ΔF|max"),
        "force_err_rmse": _tr("Force RMSE (frame)"),
        "virial_err_rmse": _tr("Virial RMSE (frame)"),
        "mforce_err_max": _tr("Max magnetic force error |ΔFm|max"),
        "mforce_err_rmse": _tr("Magnetic force RMSE (frame)"),
    }.get(key, key)


def _axis_compact_label(key: str) -> str:
    """Short, clear label for closed combo boxes (full symbol & unit appear on axes & tooltips)."""
    return {
        "volume_per_atom": _tr("Volume / atom"),
        "energy_per_atom": _tr("Energy / atom"),
        "max_force": _tr("Max force"),
        "rms_force": _tr("Force RMS"),
        "virial_norm": _tr("Virial norm"),
        "mean_moment": _tr("Mean |m|"),
        "net_magnetization": _tr("Net |M| / site"),
        "spin_alignment": _tr("Net ratio |M|/Σ|m|"),
        "spin_collinearity": _tr("Collinearity λmax"),
        "max_mforce": _tr("Max mag force"),
        "num_atoms": _tr("Atoms / cell"),
        "frame_index": _tr("Frame index"),
        "energy_err_abs": _tr("Energy err |ΔE|"),
        "energy_err_signed": _tr("Energy ΔE"),
        "force_err_max": _tr("Max force err"),
        "force_err_rmse": _tr("Force RMSE"),
        "virial_err_rmse": _tr("Virial RMSE"),
        "mforce_err_max": _tr("Max mag-force err"),
        "mforce_err_rmse": _tr("Mag-force RMSE"),
    }.get(key, key)


def _axis_short_label(key: str) -> str:
    return {
        "volume_per_atom": _tr("V/atom"),
        "energy_per_atom": _tr("E/atom"),
        "max_force": _tr("|F|max"),
        "rms_force": _tr("RMS F"),
        "virial_norm": _tr("|W|"),
        "mean_moment": _tr("|m|"),
        "net_magnetization": _tr("|M|"),
        "spin_alignment": _tr("|M|/Σ|m|"),
        "spin_collinearity": _tr("λmax"),
        "max_mforce": _tr("|Fm|max"),
        "num_atoms": _tr("N atoms"),
        "frame_index": _tr("Index"),
        "energy_err_abs": _tr("|ΔE|"),
        "energy_err_signed": _tr("ΔE"),
        "force_err_max": _tr("|ΔF|max"),
        "force_err_rmse": _tr("RMSE F"),
        "virial_err_rmse": _tr("RMSE W"),
        "mforce_err_max": _tr("|ΔFm|max"),
        "mforce_err_rmse": _tr("RMSE Fm"),
    }.get(key, key)


def _preset_label(key: str) -> str:
    return {
        "ev": _tr("E – V (Energy–Volume)"),
        "ef": _tr("E – |F|max (Energy–Force)"),
        "v_de": _tr("V – |ΔE| (Volume–Error)"),
        "e_de": _tr("E – |ΔE| (Energy–Error)"),
        "f_df": _tr("|F| – |ΔF| (Force–Error)"),
        "em": _tr("E – |m| (Energy–Moment)"),
        "vm": _tr("V – |m| (Magnetovolume)"),
        "e_mnet": _tr("E – |M| (FM vs AFM)"),
        "m_de": _tr("|m| – |ΔE| (Moment–Error)"),
        "fm_dfm": _tr("|Fm| – |ΔFm| (Mag force–Error)"),
    }.get(key, key)


def _color_label(key: str) -> str:
    return {
        "config_type": _tr("Config_type"),
        "formula": _tr("Formula"),
        "num_atoms": _tr("Cell size (atoms)"),
        "energy_err_abs": _tr("Energy err |ΔE|"),
        "force_err_max": _tr("Max force err"),
        "force_err_rmse": _tr("Force RMSE"),
        "virial_err_rmse": _tr("Virial RMSE"),
        "mforce_err_max": _tr("Max mag-force err"),
        "mforce_err_rmse": _tr("Mag-force RMSE"),
        "max_force": _tr("Max force |F|max"),
        "mean_moment": _tr("Mean |m|"),
        "net_magnetization": _tr("Net |M| / site"),
        "spin_alignment": _tr("Net ratio |M|/Σ|m|"),
        "spin_collinearity": _tr("Collinearity λmax"),
        "max_mforce": _tr("Max mag force"),
    }.get(key, key)


@dataclass(frozen=True)
class AxisSpec:
    """Descriptor for one frame-level physical or prediction-error coordinate."""

    key: str
    label_en: str
    short_label_en: str
    unit: str
    is_error: bool = False
    allow_log: bool = False

    def display_label(self) -> str:
        base = _axis_label(self.key)
        return f"{base} ({self.unit})" if self.unit else base

    def compact_label(self) -> str:
        return _axis_compact_label(self.key)

    def short_label(self) -> str:
        return _axis_short_label(self.key)


@dataclass(frozen=True)
class PresetSpec:
    """Quick 1-click X/Y pair preset."""

    key: str
    label_en: str
    x_key: str
    y_key: str
    requires_error: bool = False

    def display_label(self) -> str:
        return _preset_label(self.key)


@dataclass(frozen=True)
class ColorSpec:
    """Descriptor for categorical or continuous point coloring."""

    key: str
    label_en: str
    categorical: bool
    unit: str = ""
    is_error: bool = False

    def display_label(self) -> str:
        return _color_label(self.key)


@dataclass(frozen=True)
class LegendEntry:
    """One clickable discrete group chip in the phase-space legend."""

    group_id: str
    label: str
    color_hex: str
    count: int
    structure_indices: tuple[int, ...]


@dataclass(frozen=True)
class ColorbarInfo:
    """Metadata for rendering the continuous gradient colorbar."""

    label: str
    unit: str
    vmin: float
    vmed: float
    vmax: float
    raw_max: float
    clipped_p99: bool
    valid_count: int = 0
    missing_count: int = 0
    clipped_count: int = 0
    is_constant: bool = False


@dataclass(frozen=True)
class PhaseSpacePrefs:
    """Persisted user configuration for the Show NEP phase-space explorer."""

    x_axis: str = "volume_per_atom"
    y_axis: str = "energy_per_atom"
    color_by: str = "auto"
    y_log: bool = False
    clip_p99: bool = True


AXIS_SPECS: tuple[AxisSpec, ...] = (
    AxisSpec("volume_per_atom", "Volume per atom", "V/atom", "Å³/atom"),
    AxisSpec("energy_per_atom", "Energy per atom", "E/atom", "eV/atom"),
    AxisSpec("max_force", "Max force |F|max", "|F|max", "eV/Å", allow_log=True),
    AxisSpec("rms_force", "Force norm RMS", "RMS F", "eV/Å", allow_log=True),
    AxisSpec("virial_norm", "Virial norm |W|", "|W|", "eV/atom", allow_log=True),
    AxisSpec("mean_moment", "Mean moment |m|", "|m|", "μB/mag", allow_log=True),
    AxisSpec("net_magnetization", "Net moment per site |M|", "|M|", "μB/mag", allow_log=True),
    AxisSpec("spin_alignment", "Net moment ratio |M|/Σ|m|", "|M|/Σ|m|", ""),
    AxisSpec("spin_collinearity", "Spin collinearity (λmax)", "λmax", ""),
    AxisSpec("max_mforce", "Max magnetic force |Fm|max", "|Fm|max", "eV/μB", allow_log=True),
    AxisSpec("num_atoms", "Atoms per cell", "N atoms", ""),
    AxisSpec("frame_index", "Frame index", "Index", ""),
    AxisSpec(
        "energy_err_abs",
        "Energy error |ΔE|",
        "|ΔE|",
        "meV/atom",
        is_error=True,
        allow_log=True,
    ),
    AxisSpec(
        "energy_err_signed",
        "Energy residual ΔE",
        "ΔE",
        "meV/atom",
        is_error=True,
        allow_log=False,
    ),
    AxisSpec(
        "force_err_max",
        "Max force error |ΔF|max",
        "|ΔF|max",
        "eV/Å",
        is_error=True,
        allow_log=True,
    ),
    AxisSpec(
        "force_err_rmse",
        "Force RMSE (frame)",
        "RMSE F",
        "eV/Å",
        is_error=True,
        allow_log=True,
    ),
    AxisSpec(
        "virial_err_rmse",
        "Virial RMSE (frame)",
        "RMSE W",
        "meV/atom",
        is_error=True,
        allow_log=True,
    ),
    AxisSpec(
        "mforce_err_max",
        "Max magnetic force error |ΔFm|max",
        "|ΔFm|max",
        "eV/μB",
        is_error=True,
        allow_log=True,
    ),
    AxisSpec(
        "mforce_err_rmse",
        "Magnetic force RMSE (frame)",
        "RMSE Fm",
        "eV/μB",
        is_error=True,
        allow_log=True,
    ),
)
AXIS_SPEC_MAP: dict[str, AxisSpec] = {spec.key: spec for spec in AXIS_SPECS}

PHASE_SPACE_PRESETS: tuple[PresetSpec, ...] = (
    PresetSpec("ev", "E – V (Energy–Volume)", "volume_per_atom", "energy_per_atom"),
    PresetSpec("ef", "E – |F|max (Energy–Force)", "energy_per_atom", "max_force"),
    PresetSpec(
        "v_de",
        "V – |ΔE| (Volume–Error)",
        "volume_per_atom",
        "energy_err_abs",
        requires_error=True,
    ),
    PresetSpec(
        "e_de",
        "E – |ΔE| (Energy–Error)",
        "energy_per_atom",
        "energy_err_abs",
        requires_error=True,
    ),
    PresetSpec(
        "f_df",
        "|F| – |ΔF| (Force–Error)",
        "max_force",
        "force_err_max",
        requires_error=True,
    ),
    PresetSpec("em", "E – |m| (Energy–Moment)", "energy_per_atom", "mean_moment"),
    PresetSpec("vm", "V – |m| (Magnetovolume)", "volume_per_atom", "mean_moment"),
    PresetSpec(
        "e_mnet",
        "E – |M| (FM vs AFM)",
        "energy_per_atom",
        "net_magnetization",
    ),
    PresetSpec(
        "m_de",
        "|m| – |ΔE| (Moment–Error)",
        "mean_moment",
        "energy_err_abs",
        requires_error=True,
    ),
    PresetSpec(
        "fm_dfm",
        "|Fm| – |ΔFm| (Mag force–Error)",
        "max_mforce",
        "mforce_err_max",
        requires_error=True,
    ),
)

COLOR_SPECS: tuple[ColorSpec, ...] = (
    ColorSpec("config_type", "Config_type", categorical=True),
    ColorSpec("formula", "Formula", categorical=True),
    ColorSpec("num_atoms", "Cell size (atoms)", categorical=True),
    ColorSpec(
        "energy_err_abs",
        "Energy err |ΔE|",
        categorical=False,
        unit="meV/atom",
        is_error=True,
    ),
    ColorSpec(
        "force_err_max",
        "Max force err",
        categorical=False,
        unit="eV/Å",
        is_error=True,
    ),
    ColorSpec(
        "force_err_rmse",
        "Force RMSE",
        categorical=False,
        unit="eV/Å",
        is_error=True,
    ),
    ColorSpec(
        "virial_err_rmse",
        "Virial RMSE",
        categorical=False,
        unit="meV/atom",
        is_error=True,
    ),
    ColorSpec(
        "mforce_err_max",
        "Max mag-force err",
        categorical=False,
        unit="eV/μB",
        is_error=True,
    ),
    ColorSpec(
        "mforce_err_rmse",
        "Mag-force RMSE",
        categorical=False,
        unit="eV/μB",
        is_error=True,
    ),
    ColorSpec("max_force", "Max force |F|max", categorical=False, unit="eV/Å"),
    ColorSpec("mean_moment", "Mean |m|", categorical=False, unit="μB/mag"),
    ColorSpec("net_magnetization", "Net |M| / site", categorical=False, unit="μB/mag"),
    ColorSpec("spin_alignment", "Net ratio |M|/Σ|m|", categorical=False, unit=""),
    ColorSpec("spin_collinearity", "Collinearity λmax", categorical=False, unit=""),
    ColorSpec("max_mforce", "Max mag force", categorical=False, unit="eV/μB"),
)
COLOR_SPEC_MAP: dict[str, ColorSpec] = {spec.key: spec for spec in COLOR_SPECS}


def load_phase_space_prefs() -> PhaseSpacePrefs:
    """Load persisted phase-space user preferences from Config."""
    x_axis = str(Config.get(CONFIG_SECTION, "x_axis", "volume_per_atom") or "volume_per_atom")
    y_axis = str(Config.get(CONFIG_SECTION, "y_axis", "energy_per_atom") or "energy_per_atom")
    color_by = str(Config.get(CONFIG_SECTION, "color_by", "auto") or "auto")
    y_log = bool(Config.getboolean(CONFIG_SECTION, "y_log", False))
    clip_p99 = bool(Config.getboolean(CONFIG_SECTION, "clip_p99", True))
    if x_axis not in AXIS_SPEC_MAP:
        x_axis = "volume_per_atom"
    if y_axis not in AXIS_SPEC_MAP:
        y_axis = "energy_per_atom"
    if color_by != "auto" and color_by not in COLOR_SPEC_MAP:
        color_by = "auto"
    return PhaseSpacePrefs(
        x_axis=x_axis,
        y_axis=y_axis,
        color_by=color_by,
        y_log=y_log,
        clip_p99=clip_p99,
    )


def save_phase_space_prefs(prefs: PhaseSpacePrefs) -> None:
    """Persist user-selected axes, coloring, log scale, and P99 clipping to Config."""
    Config.set(CONFIG_SECTION, "x_axis", prefs.x_axis)
    Config.set(CONFIG_SECTION, "y_axis", prefs.y_axis)
    Config.set(CONFIG_SECTION, "color_by", prefs.color_by)
    Config.set(CONFIG_SECTION, "y_log", bool(prefs.y_log))
    Config.set(CONFIG_SECTION, "clip_p99", bool(prefs.clip_p99))


def _reduced_formula(elements: Any) -> str:
    counts = Counter(str(el) for el in elements)
    if not counts:
        return "—"
    divisor = 0
    for count in counts.values():
        divisor = count if divisor == 0 else gcd(divisor, count)
    divisor = max(1, divisor)
    parts: list[str] = []
    for el in sorted(counts):
        qty = counts[el] // divisor
        parts.append(el if qty == 1 else f"{el}{qty}")
    return "".join(parts)


def _hex_to_rgba(color_hex: str, alpha: float = 0.86) -> tuple[float, float, float, float]:
    raw = color_hex.lstrip("#")
    r = int(raw[0:2], 16) / 255.0
    g = int(raw[2:4], 16) / 255.0
    b = int(raw[4:6], 16) / 255.0
    return (r, g, b, alpha)


def _sample_continuous_colormap(t: np.ndarray, alpha: float = 0.88) -> np.ndarray:
    """Vectorized piecewise-linear RGB lookup along CONTINUOUS_STOPS."""
    clamped = np.clip(np.asarray(t, dtype=np.float64), 0.0, 1.0)
    xp = np.array([stop[0] for stop in CONTINUOUS_STOPS], dtype=np.float64)
    rs = np.array([stop[1][0] for stop in CONTINUOUS_STOPS], dtype=np.float64)
    gs = np.array([stop[1][1] for stop in CONTINUOUS_STOPS], dtype=np.float64)
    bs = np.array([stop[1][2] for stop in CONTINUOUS_STOPS], dtype=np.float64)
    out = np.empty((clamped.size, 4), dtype=np.float32)
    out[:, 0] = np.interp(clamped, xp, rs)
    out[:, 1] = np.interp(clamped, xp, gs)
    out[:, 2] = np.interp(clamped, xp, bs)
    out[:, 3] = alpha
    return out


def _extract_property_pair(
    result_data: Any,
    attr: str,
    *,
    allowed_cols: tuple[int, ...] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Return ``(ref, pred, group_idx)`` arrays when both reference & model prediction are valid."""
    ds = getattr(result_data, attr, None)
    if ds is None:
        return None
    if getattr(ds, "prediction_only", False):
        return None
    cols = int(getattr(ds, "cols", 0) or 0)
    if cols <= 0:
        return None
    if allowed_cols is not None and cols not in allowed_cols:
        return None
    all_data = getattr(ds, "all_data", None)
    if all_data is None:
        return None
    arr = np.asarray(all_data, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] < 2 * cols:
        return None
    group_array = getattr(ds, "group_array", None)
    if group_array is None or getattr(group_array, "all_data", None) is None:
        return None
    groups = np.asarray(group_array.all_data, dtype=np.int64).ravel()
    if groups.size != arr.shape[0]:
        return None
    ref = arr[:, ds.x_cols]
    pred = arr[:, ds.y_cols]
    if ref.shape != pred.shape:
        return None
    valid = np.isfinite(ref) & np.isfinite(pred)
    if not np.any(valid):
        return None
    return ref, pred, groups


def _extract_vector_pair(
    result_data: Any,
    vector_attrs: tuple[str, ...],
    fallback_attrs: tuple[str, ...],
    expected_atom_counts: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Always prefer raw per-atom 3-vector datasets so Norm display mode never distorts errors."""
    for attr in vector_attrs:
        pair = _extract_property_pair(result_data, attr, allowed_cols=(3,))
        if pair is not None:
            return pair
    # Fallback only when rows genuinely match per-atom layout (not structure-collapsed Norm rows!).
    total_atoms = int(np.sum(expected_atom_counts))
    for attr in fallback_attrs:
        pair = _extract_property_pair(result_data, attr, allowed_cols=(1, 3))
        if pair is None:
            continue
        ref, _pred, groups = pair
        # Reject structure-collapsed Norm tables (e.g. N_frames rows when frames have >1 atom).
        if ref.shape[1] == 3 and total_atoms > expected_atom_counts.size and ref.shape[0] == expected_atom_counts.size:
            continue
        if ref.shape[1] == 1 and expected_atom_counts.size > 0 and ref.shape[0] == expected_atom_counts.size and np.any(expected_atom_counts > 1):
            # Single-column per-structure norm table cannot measure vector force error.
            continue
        # Ensure per-frame row counts don't contradict atom counts for 3-col vector tables
        if ref.shape[1] in (1, 3):
            return pair
    return None


def _has_real_predictions(result_data: Any) -> bool:
    """Detect whether ``result_data`` contains real model predictions (nep.txt, nep89, DeepMD, etc.)."""
    if result_data is None:
        return False
    source = str(getattr(result_data, "prediction_source", "") or "").strip().lower()
    if source == "none":
        return False
    for attr in (
        "energy",
        "_force_vector_dataset",
        "force",
        "virial",
        "_spin_force_vector_dataset",
        "_mforce_vector_dataset",
        "spin_force",
        "mforce",
    ):
        pair = _extract_property_pair(result_data, attr)
        if pair is None:
            continue
        ref, pred, _groups = pair
        if np.any(np.isfinite(ref) & np.isfinite(pred)):
            return True
    return False


class PhaseSpaceTelemetry:
    """Cached vectorized frame-level physics & model-error telemetry for one ``ResultData``."""

    def __init__(self, result_data: Any) -> None:
        self.result_data = result_data
        raw_structures = getattr(getattr(result_data, "structure", None), "all_data", None)
        structures = list(raw_structures) if raw_structures is not None else []
        self.count = len(structures)
        self.arrays: dict[str, np.ndarray] = {}
        self.config_types: list[str] = []
        self.formulas: list[str] = []
        self.cell_size_labels: list[str] = []
        self.has_predictions = False
        self.model_label = ""
        self._has_spin_per_frame: list[bool] = []
        self._mag_atom_masks: list[np.ndarray | None] = []
        self._extract_structures(structures)
        self._extract_predictions(result_data)
        self._stable_color_maps: dict[str, dict[str, str]] = {}
        self._init_stable_color_maps()

    def _init_stable_color_maps(self) -> None:
        """Assign deterministic group_id -> hex color maps so deletions never shift colors."""
        for key, raw_ids in (
            ("config_type", self.config_types),
            ("formula", self.formulas),
            ("num_atoms", self.cell_size_labels),
        ):
            counts = Counter(raw_ids)
            ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
            self._stable_color_maps[key] = {
                gid: CATEGORICAL_PALETTE[rank % len(CATEGORICAL_PALETTE)]
                for rank, (gid, _cnt) in enumerate(ordered)
            }

    def color_for_group(self, color_key: str, group_id: str, fallback_rank: int = 0) -> str:
        table = self._stable_color_maps.get(color_key)
        if table is not None and group_id in table:
            return table[group_id]
        return CATEGORICAL_PALETTE[fallback_rank % len(CATEGORICAL_PALETTE)]

    def _extract_structures(self, structures: list[Any]) -> None:
        n = self.count
        vol = np.full(n, np.nan, dtype=np.float64)
        energy = np.full(n, np.nan, dtype=np.float64)
        fmax = np.full(n, np.nan, dtype=np.float64)
        frms = np.full(n, np.nan, dtype=np.float64)
        wnorm = np.full(n, np.nan, dtype=np.float64)
        moment = np.full(n, np.nan, dtype=np.float64)
        net_mag = np.full(n, np.nan, dtype=np.float64)
        spin_ratio = np.full(n, np.nan, dtype=np.float64)
        spin_collin = np.full(n, np.nan, dtype=np.float64)
        mforce_max = np.full(n, np.nan, dtype=np.float64)
        natoms = np.zeros(n, dtype=np.float64)
        indices = np.arange(n, dtype=np.float64)
        cfg_list: list[str] = []
        formula_list: list[str] = []
        size_labels: list[str] = []
        has_spin_flags: list[bool] = []
        mag_masks: list[np.ndarray | None] = []

        for idx, st in enumerate(structures):
            n_at = int(len(st)) if hasattr(st, "__len__") else 0
            natoms[idx] = float(n_at)
            size_labels.append(f"{n_at}")
            cfg = str(getattr(st, "tag", "") or "").strip()
            if not cfg:
                add = getattr(st, "additional_fields", None)
                if isinstance(add, dict):
                    cfg = str(add.get("Config_type", "") or "").strip()
            cfg_list.append(cfg or _tr("Unlabeled"))
            elems = getattr(st, "elements", ())
            formula_list.append(_reduced_formula(elems))
            frame_has_spin = False
            frame_mag_mask: np.ndarray | None = None

            if n_at > 0:
                try:
                    v = float(getattr(st, "volume", np.nan))
                    if np.isfinite(v) and v > 1.0e-12:
                        vol[idx] = v / n_at
                except Exception:
                    pass
                try:
                    if getattr(st, "has_energy", False):
                        e = float(st.per_atom_energy)
                        if np.isfinite(e):
                            energy[idx] = e
                except Exception:
                    pass
                try:
                    if getattr(st, "has_forces", False):
                        f = np.asarray(st.forces, dtype=np.float64)
                        # Strict completeness: require all atoms to have finite 3D forces
                        if f.ndim == 2 and f.shape == (n_at, 3) and np.all(np.isfinite(f)):
                            norms = np.linalg.norm(f, axis=1)
                            fmax[idx] = float(np.max(norms))
                            frms[idx] = float(np.sqrt(np.mean(norms * norms)))
                except Exception:
                    pass
                try:
                    if getattr(st, "has_virial", False):
                        w = np.asarray(st.nep_virial, dtype=np.float64).ravel()
                        if w.size and np.all(np.isfinite(w)):
                            wnorm[idx] = float(np.linalg.norm(w))
                except Exception:
                    pass
                try:
                    props = getattr(st, "atomic_properties", None)
                    raw_spin = None
                    if isinstance(props, dict):
                        for key in ("spin", "magmoms", "magmom", "initial_magmoms"):
                            if key in props:
                                raw_spin = props[key]
                                break
                    if raw_spin is not None:
                        sp = np.asarray(raw_spin, dtype=np.float64)
                        if sp.ndim == 2 and sp.shape[0] == n_at and sp.shape[1] >= 3 and np.all(np.isfinite(sp[:, :3])):
                            sp3 = sp[:, :3]
                            frame_has_spin = True
                            norms = np.linalg.norm(sp3, axis=1)
                            mag_mask = norms > _MOMENT_SITE_EPS
                            frame_mag_mask = mag_mask
                            if np.any(mag_mask):
                                mag_sp = sp3[mag_mask]
                                mag_norms = norms[mag_mask]
                                sum_norm = float(np.sum(mag_norms))
                                net_norm = float(np.linalg.norm(np.sum(mag_sp, axis=0)))
                                n_mag = float(mag_norms.size)
                                moment[idx] = sum_norm / n_mag
                                net_mag[idx] = net_norm / n_mag
                                spin_ratio[idx] = net_norm / max(1.0e-12, sum_norm)
                                # True nematic collinearity: max eigenvalue of Q = (1/n) sum u_i u_i^T
                                units = mag_sp / mag_norms[:, None]
                                q_tensor = (units.T @ units) / n_mag
                                eigvals = np.linalg.eigvalsh(q_tensor)
                                spin_collin[idx] = float(np.clip(eigvals[-1], 0.0, 1.0))
                            else:
                                # Zero-moment frame: |m|=0, |M|=0, ratios undefined (NaN — never mix with AFM!)
                                moment[idx] = 0.0
                                net_mag[idx] = 0.0
                        elif sp.ndim == 1 and sp.size == n_at and np.all(np.isfinite(sp)):
                            frame_has_spin = True
                            abs_v = np.abs(sp)
                            mag_mask = abs_v > _MOMENT_SITE_EPS
                            frame_mag_mask = mag_mask
                            if np.any(mag_mask):
                                moment[idx] = float(np.mean(abs_v[mag_mask]))
                                net_v = float(abs(np.sum(sp[mag_mask])))
                                net_mag[idx] = net_v / float(np.sum(mag_mask))
                                spin_ratio[idx] = net_v / max(1.0e-12, float(np.sum(abs_v[mag_mask])))
                                spin_collin[idx] = 1.0
                            else:
                                moment[idx] = 0.0
                                net_mag[idx] = 0.0
                except Exception:
                    pass
                try:
                    props = getattr(st, "atomic_properties", None)
                    raw_mf = None
                    if isinstance(props, dict):
                        if "force_mag" in props:
                            raw_mf = props["force_mag"]
                        elif "mforce" in props:
                            raw_mf = props["mforce"]
                    if raw_mf is not None:
                        mf = np.asarray(raw_mf, dtype=np.float64)
                        if mf.ndim == 2 and mf.shape[0] == n_at and mf.shape[1] >= 3:
                            mf3 = mf[:, :3]
                            row_finite = np.all(np.isfinite(mf3), axis=1)
                            row_all_nan = np.all(np.isnan(mf3), axis=1)
                            if not np.any(~row_finite & ~row_all_nan):
                                if frame_mag_mask is not None:
                                    if not np.any(frame_mag_mask & ~row_finite):
                                        target = mf3[frame_mag_mask] if np.any(frame_mag_mask) else mf3[row_finite]
                                        if target.shape[0] > 0:
                                            mforce_max[idx] = float(np.max(np.linalg.norm(target, axis=1)))
                                elif np.all(row_finite):
                                    mforce_max[idx] = float(np.max(np.linalg.norm(mf3, axis=1)))
                        elif mf.ndim == 1 and mf.size == n_at and np.all(np.isfinite(mf)):
                            mforce_max[idx] = float(np.max(np.abs(mf)))
                except Exception:
                    pass

            has_spin_flags.append(frame_has_spin)
            mag_masks.append(frame_mag_mask)

        self.config_types = cfg_list
        self.formulas = formula_list
        self.cell_size_labels = size_labels
        self._has_spin_per_frame = has_spin_flags
        self._mag_atom_masks = mag_masks
        self.arrays["volume_per_atom"] = vol
        self.arrays["energy_per_atom"] = energy
        self.arrays["max_force"] = fmax
        self.arrays["rms_force"] = frms
        self.arrays["virial_norm"] = wnorm
        self.arrays["mean_moment"] = moment
        self.arrays["net_magnetization"] = net_mag
        self.arrays["spin_alignment"] = spin_ratio
        self.arrays["spin_collinearity"] = spin_collin
        self.arrays["max_mforce"] = mforce_max
        self.arrays["num_atoms"] = natoms
        self.arrays["frame_index"] = indices

    def _extract_predictions(self, result_data: Any) -> None:
        n = self.count
        if n == 0 or not _has_real_predictions(result_data):
            self.has_predictions = False
            return

        source = str(getattr(result_data, "prediction_source", "") or "").strip().lower()
        self.has_predictions = True
        if source == "nep_external":
            self.model_label = _tr("External .out (unverified)")
        elif source == "nep_outputs_only":
            self.model_label = _tr("Existing .out")
        else:
            model_name = str(getattr(result_data, "prediction_model_name", "") or "").strip()
            if not model_name and source in {"nep", "nep_cached"}:
                nep_path = getattr(result_data, "nep_txt_path", None)
                if nep_path is not None:
                    model_name = getattr(nep_path, "name", str(nep_path))
            self.model_label = model_name

        natoms_int = np.asarray(self.arrays["num_atoms"], dtype=np.int64)

        # 1. Energy errors (meV/atom) — NEVER overwrite structure reference energy from .out!
        e_pair = _extract_property_pair(result_data, "energy", allowed_cols=(1,))
        if e_pair is not None:
            ref, pred, groups = e_pair
            valid_g = (groups >= 0) & (groups < n)
            ref_1d = ref[:, 0]
            pred_1d = pred[:, 0]
            ok = valid_g & np.isfinite(ref_1d) & np.isfinite(pred_1d)
            if np.any(ok):
                struct_e = self.arrays["energy_per_atom"]
                # Verify alignment against structure energies whenever present (blocks mismatched .out!)
                aligned_ok = ok.copy()
                for row_i in np.flatnonzero(ok):
                    g = int(groups[row_i])
                    se = struct_e[g]
                    if not np.isfinite(se):
                        # Structure lacks reference energy -> do not fabricate error from stale .out
                        aligned_ok[row_i] = False
                    elif source in {"nep_outputs_only", "nep_external"}:
                        if not np.isclose(ref_1d[row_i], se, rtol=1.0e-3, atol=1.0e-3):
                            aligned_ok[row_i] = False
                if np.any(aligned_ok):
                    signed = np.full(n, np.nan, dtype=np.float64)
                    abs_err = np.full(n, np.nan, dtype=np.float64)
                    g_ok = groups[aligned_ok]
                    diff_mev = (pred_1d[aligned_ok] - ref_1d[aligned_ok]) * 1000.0
                    signed[g_ok] = diff_mev
                    abs_err[g_ok] = np.abs(diff_mev)
                    self.arrays["energy_err_signed"] = signed
                    self.arrays["energy_err_abs"] = abs_err

        # 2. Force errors per frame from RAW per-atom vectors (immune to Norm display mode!)
        f_pair = _extract_vector_pair(
            result_data,
            vector_attrs=("_force_vector_dataset",),
            fallback_attrs=("force",),
            expected_atom_counts=natoms_int,
        )
        if f_pair is not None:
            ref, pred, groups = f_pair
            valid_g = (groups >= 0) & (groups < n)
            diff = pred - ref
            row_ok = valid_g & np.all(np.isfinite(diff), axis=1)
            # Detect frames that have ANY invalid atom row -> mark whole frame incomplete (NaN)
            bad_rows = valid_g & ~row_ok
            incomplete_frames = np.zeros(n, dtype=bool)
            if np.any(bad_rows):
                incomplete_frames[groups[bad_rows]] = True
            if np.any(row_ok):
                g_ok = groups[row_ok]
                d_ok = diff[row_ok]
                row_norm = np.linalg.norm(d_ok, axis=1) if d_ok.shape[1] == 3 else np.abs(d_ok[:, 0])
                row_sq = np.sum(d_ok * d_ok, axis=1)
                comp_count = float(d_ok.shape[1])

                f_err_max = np.full(n, -1.0, dtype=np.float64)
                np.maximum.at(f_err_max, g_ok, row_norm)
                f_err_max[f_err_max < 0.0] = np.nan

                sq_sum = np.zeros(n, dtype=np.float64)
                cnt = np.zeros(n, dtype=np.float64)
                np.add.at(sq_sum, g_ok, row_sq)
                np.add.at(cnt, g_ok, comp_count)
                f_err_rmse = np.full(n, np.nan, dtype=np.float64)
                has_c = cnt > 0
                f_err_rmse[has_c] = np.sqrt(sq_sum[has_c] / cnt[has_c])

                if np.any(incomplete_frames):
                    f_err_max[incomplete_frames] = np.nan
                    f_err_rmse[incomplete_frames] = np.nan
                if np.any(np.isfinite(f_err_max)):
                    self.arrays["force_err_max"] = f_err_max
                    self.arrays["force_err_rmse"] = f_err_rmse

        # 3. Virial RMSE per frame (meV/atom)
        v_pair = _extract_property_pair(result_data, "virial", allowed_cols=(6, 9))
        if v_pair is not None:
            ref, pred, groups = v_pair
            valid_g = (groups >= 0) & (groups < n)
            diff = pred - ref
            row_ok = valid_g & np.all(np.isfinite(diff), axis=1)
            if np.any(row_ok):
                g_ok = groups[row_ok]
                d_ok = diff[row_ok]
                v_err = np.full(n, np.nan, dtype=np.float64)
                v_err[g_ok] = np.sqrt(np.mean(d_ok * d_ok, axis=1)) * 1000.0
                self.arrays["virial_err_rmse"] = v_err

        # 4. Magnetic force errors per frame from RAW per-atom vectors (spin_force / mforce)
        mf_pair = _extract_vector_pair(
            result_data,
            vector_attrs=("_spin_force_vector_dataset", "_mforce_vector_dataset"),
            fallback_attrs=("spin_force", "mforce"),
            expected_atom_counts=natoms_int,
        )
        if mf_pair is not None:
            ref, pred, groups = mf_pair
            valid_g = (groups >= 0) & (groups < n)
            # Group rows by frame so we cleanly distinguish non-magnetic atoms (all-NaN ref on spin=0)
            # from corrupt/partial missing rows!
            mf_err_max = np.full(n, np.nan, dtype=np.float64)
            mf_err_rmse = np.full(n, np.nan, dtype=np.float64)
            valid_indices = np.flatnonzero(valid_g)
            if valid_indices.size > 0:
                g_sub = groups[valid_indices]
                order = np.argsort(g_sub, kind="mergesort")
                sorted_rows = valid_indices[order]
                sorted_g = g_sub[order]
                boundaries = np.flatnonzero(np.diff(sorted_g)) + 1
                starts = np.concatenate(([0], boundaries))
                stops = np.concatenate((boundaries, [sorted_g.size]))
                for st_i, sp_i in zip(starts.tolist(), stops.tolist()):
                    frame_id = int(sorted_g[st_i])
                    rows = sorted_rows[st_i:sp_i]
                    r_sub = ref[rows]
                    p_sub = pred[rows]
                    ref_all_nan = np.all(np.isnan(r_sub), axis=1)
                    ref_all_fin = np.all(np.isfinite(r_sub), axis=1)
                    pred_all_fin = np.all(np.isfinite(p_sub), axis=1)
                    # Reject partial-component NaNs in ref
                    if np.any(~ref_all_fin & ~ref_all_nan):
                        continue
                    mag_mask = self._mag_atom_masks[frame_id]
                    if mag_mask is not None and mag_mask.size == rows.size:
                        # Non-magnetic atoms with all-NaN ref are exempt; magnetic atoms must all be finite
                        if np.any(mag_mask & (~ref_all_fin | ~pred_all_fin)):
                            continue
                        use = ref_all_fin & pred_all_fin & (mag_mask | ~ref_all_nan)
                    else:
                        # Without spin site mask, require all rows of the frame to be complete
                        if not np.all(ref_all_fin & pred_all_fin):
                            continue
                        use = ref_all_fin & pred_all_fin
                    if not np.any(use):
                        continue
                    d_use = p_sub[use] - r_sub[use]
                    norms = np.linalg.norm(d_use, axis=1) if d_use.shape[1] == 3 else np.abs(d_use[:, 0])
                    mf_err_max[frame_id] = float(np.max(norms))
                    mf_err_rmse[frame_id] = float(np.sqrt(np.mean(d_use * d_use)))
            if np.any(np.isfinite(mf_err_max)):
                self.arrays["mforce_err_max"] = mf_err_max
                self.arrays["mforce_err_rmse"] = mf_err_rmse

    def available_axes(self, active_mask: np.ndarray | None = None) -> list[AxisSpec]:
        """Return all axes that have at least one finite active value."""
        out: list[AxisSpec] = []
        for spec in AXIS_SPECS:
            arr = self.arrays.get(spec.key)
            if arr is None or arr.size == 0:
                continue
            if active_mask is not None and active_mask.size == arr.size:
                if np.any(active_mask & np.isfinite(arr)):
                    out.append(spec)
            elif np.any(np.isfinite(arr)):
                out.append(spec)
        return out

    def available_presets(self, active_mask: np.ndarray | None = None) -> list[PresetSpec]:
        """Return presets that have at least one active frame where BOTH X and Y are finite."""
        out: list[PresetSpec] = []
        for preset in PHASE_SPACE_PRESETS:
            xa = self.arrays.get(preset.x_key)
            ya = self.arrays.get(preset.y_key)
            if xa is None or ya is None or xa.size == 0 or ya.size != xa.size:
                continue
            both = np.isfinite(xa) & np.isfinite(ya)
            if active_mask is not None and active_mask.size == xa.size:
                both = both & active_mask
            if np.any(both):
                out.append(preset)
        return out

    def available_colors(self, active_mask: np.ndarray | None = None) -> list[ColorSpec]:
        """Return categorical & continuous coloring choices available on this dataset."""
        avail_axes = {spec.key for spec in self.available_axes(active_mask)}
        out: list[ColorSpec] = []
        for spec in COLOR_SPECS:
            if spec.categorical:
                if self.count > 0:
                    out.append(spec)
            elif spec.key in avail_axes:
                out.append(spec)
        return out

    def default_color_key(self) -> str:
        """Pick Formula for multi-stoichiometry datasets, else Config_type."""
        unique_formulas = {f for f in self.formulas if f and f != "—"}
        return "formula" if len(unique_formulas) >= 2 else "config_type"


class PhaseSpacePlotDataset(NepPlotData):
    """Virtual ``NepPlotData`` powering GPU-rendered phase-space plots in Show NEP."""

    def __init__(self, count: int) -> None:
        empty = np.zeros((max(0, count), 2), dtype=np.float32)
        indices = np.arange(max(0, count), dtype=np.int32)
        super().__init__(
            empty,
            index_list=indices,
            title="phase_space",
            display_title=_tr("Phase Space"),
            parity_mode=False,
            show_rmse=False,
        )
        self.x_label = ""
        self.y_label = ""
        self.point_colors: np.ndarray | None = None
        self.point_draw_order: np.ndarray | None = None
        self._color_version: int = 0
        self.legend_entries: tuple[LegendEntry, ...] = ()
        self.colorbar_info: ColorbarInfo | None = None
        self.subtitle_text: str = ""
        self.active_x_key: str = "volume_per_atom"
        self.active_y_key: str = "energy_per_atom"
        self.active_color_key: str = "config_type"
        self.active_y_log: bool = False
        self.active_clip_p99: bool = True
        self.highlight_group_id: str = ""
        self.operational_mask: np.ndarray = np.ones(max(0, count), dtype=bool)
        self.plottable_count: int = 0
        self.active_structure_count: int = 0
        self.empty_reason: str = ""
        self.y_log_zero_count: int = 0
        self.disable_negative_sentinel: bool = True
        self._telemetry_ref: PhaseSpaceTelemetry | None = None

    @property
    def is_group_isolated(self) -> bool:
        """Whether interaction scope is restricted to a single isolated legend group."""
        return bool(self.highlight_group_id)

    def update_from_telemetry(
        self,
        telemetry: PhaseSpaceTelemetry,
        result_data: Any,
        *,
        x_key: str,
        y_key: str,
        color_key: str,
        y_log: bool = False,
        clip_p99: bool = True,
        highlight_group_id: str = "",
    ) -> None:
        """Recompute (x, y), active mask, GPU RGBA colors, and draw order in O(N)."""
        n = telemetry.count
        struct_data = getattr(getattr(result_data, "structure", None), "data", None)
        struct_mask = getattr(struct_data, "mask_array", None)
        if struct_mask is not None and len(struct_mask) == n:
            active_mask = np.asarray(struct_mask, dtype=bool).copy()
        else:
            active_mask = np.ones(n, dtype=bool)

        avail_specs = telemetry.available_axes(active_mask)
        avail_ordered = [spec.key for spec in avail_specs]
        avail_set = set(avail_ordered)

        # Deterministic fallback order (never rely on unordered set iteration!)
        if x_key not in avail_set:
            x_key = "volume_per_atom" if "volume_per_atom" in avail_set else (
                avail_ordered[0] if avail_ordered else "frame_index"
            )
        if y_key not in avail_set:
            if "energy_per_atom" in avail_set and x_key != "energy_per_atom":
                y_key = "energy_per_atom"
            elif "max_force" in avail_set and x_key != "max_force":
                y_key = "max_force"
            else:
                y_key = next((k for k in avail_ordered if k != x_key), x_key)

        avail_colors = {spec.key for spec in telemetry.available_colors(active_mask)}
        if color_key == "auto" or color_key not in avail_colors:
            color_key = telemetry.default_color_key()
            if color_key not in avail_colors:
                color_key = "config_type"

        x_spec = AXIS_SPEC_MAP[x_key]
        y_spec = AXIS_SPEC_MAP[y_key]
        c_spec = COLOR_SPEC_MAP[color_key]

        raw_x = np.asarray(
            telemetry.arrays.get(x_key, np.full(n, np.nan, dtype=np.float64)),
            dtype=np.float64,
        )
        raw_y = np.asarray(
            telemetry.arrays.get(y_key, np.full(n, np.nan, dtype=np.float64)),
            dtype=np.float64,
        )

        effective_y_log = bool(y_log and y_spec.allow_log)
        zero_count = 0
        if effective_y_log:
            finite_active_y = raw_y[active_mask & np.isfinite(raw_y)]
            pos_y = finite_active_y[finite_active_y > 1.0e-12]
            if pos_y.size > 0:
                zero_count = int(np.sum(finite_active_y <= 1.0e-12))
                floor_val = max(1.0e-6, float(np.min(pos_y)) * 0.5)
                y_plot = np.where(
                    np.isfinite(raw_y),
                    np.log10(np.maximum(raw_y, floor_val)),
                    np.nan,
                )
            else:
                effective_y_log = False
                y_plot = raw_y.copy()
        else:
            y_plot = raw_y.copy()

        x_plot = raw_x.copy()
        finite_xy = np.isfinite(x_plot) & np.isfinite(y_plot)
        final_mask = active_mask & finite_xy
        self.plottable_count = int(np.sum(final_mask))
        self.active_structure_count = int(np.sum(active_mask))
        self.y_log_zero_count = zero_count
        if self.active_structure_count > 0 and self.plottable_count == 0:
            self.empty_reason = _tr(
                "0 / {total:,} frames have both {x} and {y} labeled."
            ).format(
                total=self.active_structure_count,
                x=x_spec.compact_label(),
                y=y_spec.compact_label(),
            )
        else:
            self.empty_reason = ""

        # NepPlotData layout: col 0 = y, col 1 = x
        packed = np.empty((n, 2), dtype=np.float32)
        packed[:, 0] = np.where(finite_xy, y_plot, np.nan).astype(np.float32, copy=False)
        packed[:, 1] = np.where(finite_xy, x_plot, np.nan).astype(np.float32, copy=False)

        coords_changed = (
            self.data._data.shape != packed.shape
            or not np.array_equal(self.data._data, packed, equal_nan=True)
            or not np.array_equal(self.data._active_mask, final_mask)
        )
        if coords_changed:
            self.data._data = packed
            self.data._active_mask = final_mask
            self.data.touch()
            group_ids = np.arange(n, dtype=np.int32)
            self.group_array._data = group_ids
            self.group_array._active_mask = final_mask.copy()
            self.group_array.touch()
            self._group_backing_ref = group_ids
            self._group_content_version = self.group_array._content_version
            self._group_identity_len = n
            self.__dict__.pop("cols", None)
            self._plot_coord_version = int(getattr(self, "_plot_coord_version", 0) or 0) + 1

        self.x_label = x_spec.display_label()
        self.y_label = (
            f"log₁₀({y_spec.display_label()})" if effective_y_log else y_spec.display_label()
        )
        self.display_title = _tr("Phase Space")
        self.subtitle_text = f"{x_spec.short_label()} – {y_spec.short_label()}"

        # Compute per-point GPU colors, stable group palette, z-order, and operational mask
        colors = np.full((n, 4), (0.0, 0.624, 0.667, 0.85), dtype=np.float32)
        draw_order = np.flatnonzero(final_mask).astype(np.int64)
        legend_entries: list[LegendEntry] = []
        colorbar_info: ColorbarInfo | None = None
        op_mask = final_mask.copy()

        if c_spec.categorical:
            if color_key == "formula":
                labels = telemetry.formulas
                raw_ids = telemetry.formulas
            elif color_key == "num_atoms":
                labels = [
                    _tr("{count} atoms").format(count=s)
                    for s in telemetry.cell_size_labels
                ]
                raw_ids = telemetry.cell_size_labels
            else:
                labels = telemetry.config_types
                raw_ids = telemetry.config_types

            grouped_indices: dict[str, list[int]] = {}
            label_by_id: dict[str, str] = {}
            for idx in np.flatnonzero(final_mask).tolist():
                gid = raw_ids[idx]
                grouped_indices.setdefault(gid, []).append(idx)
                if gid not in label_by_id:
                    label_by_id[gid] = labels[idx]

            sorted_groups = sorted(
                grouped_indices.items(),
                key=lambda item: (-len(item[1]), item[0]),
            )
            hi = highlight_group_id if highlight_group_id in grouped_indices else ""
            dim_rgba = (0.796, 0.835, 0.882, 0.20)
            order_chunks: list[np.ndarray] = []
            hi_chunk: np.ndarray | None = None

            if hi:
                op_mask = np.zeros(n, dtype=bool)
                op_mask[np.asarray(grouped_indices[hi], dtype=np.int64)] = True

            for rank, (gid, idxs) in enumerate(sorted_groups):
                hex_col = telemetry.color_for_group(color_key, gid, fallback_rank=rank)
                idx_arr = np.asarray(idxs, dtype=np.int64)
                legend_entries.append(
                    LegendEntry(
                        group_id=gid,
                        label=label_by_id[gid],
                        color_hex=hex_col,
                        count=len(idxs),
                        structure_indices=tuple(idxs),
                    )
                )
                if hi and gid != hi:
                    colors[idx_arr] = dim_rgba
                    order_chunks.append(idx_arr)
                elif hi and gid == hi:
                    colors[idx_arr] = _hex_to_rgba(hex_col, alpha=0.96)
                    hi_chunk = idx_arr
                else:
                    alpha = 0.94 if len(idxs) <= 80 else (0.78 if n > 2000 else 0.86)
                    colors[idx_arr] = _hex_to_rgba(hex_col, alpha=alpha)
                    order_chunks.append(idx_arr)

            if hi_chunk is not None:
                order_chunks.append(hi_chunk)
            if order_chunks:
                draw_order = np.concatenate(order_chunks)
            self.highlight_group_id = hi
        else:
            self.highlight_group_id = ""
            c_vals = np.asarray(
                telemetry.arrays.get(color_key, np.full(n, np.nan, dtype=np.float64)),
                dtype=np.float64,
            )
            valid_c = final_mask & np.isfinite(c_vals)
            valid_count = int(np.sum(valid_c))
            missing_count = int(np.sum(final_mask & ~valid_c))
            if valid_count > 0:
                vc = c_vals[valid_c]
                vmin = float(np.min(vc))
                raw_max = float(np.max(vc))
                vmed = float(np.median(vc))
                is_constant = abs(raw_max - vmin) <= 1.0e-12 * max(1.0, abs(raw_max))
                clipped_count = 0
                if not is_constant and clip_p99 and vc.size >= 20:
                    vmax = float(np.percentile(vc, 99.0))
                    if vmax <= vmin:
                        vmax = raw_max
                    clipped_count = int(np.sum(vc > vmax * (1.0 + 1.0e-9)))
                else:
                    vmax = raw_max
                if is_constant:
                    colors[valid_c] = _hex_to_rgba("#009FAA", alpha=0.88)
                else:
                    span = max(1.0e-12, vmax - vmin)
                    norm = np.clip((c_vals - vmin) / span, 0.0, 1.0)
                    colors[valid_c] = _sample_continuous_colormap(norm[valid_c], alpha=0.88)
                missing_c = final_mask & ~valid_c
                if np.any(missing_c):
                    colors[missing_c] = (0.796, 0.835, 0.882, 0.45)

                active_ids = np.flatnonzero(final_mask)
                sort_keys = np.where(np.isfinite(c_vals[active_ids]), c_vals[active_ids], -np.inf)
                draw_order = active_ids[np.argsort(sort_keys, kind="mergesort")]
                colorbar_info = ColorbarInfo(
                    label=c_spec.display_label(),
                    unit=c_spec.unit,
                    vmin=vmin,
                    vmed=vmed,
                    vmax=vmax,
                    raw_max=raw_max,
                    clipped_p99=bool(not is_constant and clip_p99 and clipped_count > 0),
                    valid_count=valid_count,
                    missing_count=missing_count,
                    clipped_count=clipped_count,
                    is_constant=is_constant,
                )

        self.operational_mask = op_mask
        self.point_colors = colors
        self.point_draw_order = draw_order
        self._color_version = int(self._color_version) + 1
        self.legend_entries = tuple(legend_entries)
        self.colorbar_info = colorbar_info
        self.active_x_key = x_key
        self.active_y_key = y_key
        self.active_color_key = color_key
        self.active_y_log = effective_y_log
        self.active_clip_p99 = bool(clip_p99)
        self._telemetry_ref = telemetry

    def active_error_metric_key(self) -> str | None:
        """Return the active real error metric key (never falls back to physical axes like E/atom)."""
        telemetry = self._telemetry_ref
        if telemetry is None:
            return None
        c_spec = COLOR_SPEC_MAP.get(self.active_color_key)
        if c_spec is not None and c_spec.is_error and self.active_color_key in telemetry.arrays:
            return self.active_color_key
        y_spec = AXIS_SPEC_MAP.get(self.active_y_key)
        if y_spec is not None and y_spec.is_error and self.active_y_key in telemetry.arrays:
            return self.active_y_key
        x_spec = AXIS_SPEC_MAP.get(self.active_x_key)
        if x_spec is not None and x_spec.is_error and self.active_x_key in telemetry.arrays:
            return self.active_x_key
        for fallback in ("energy_err_abs", "force_err_max", "mforce_err_max", "virial_err_rmse"):
            arr = telemetry.arrays.get(fallback)
            if arr is not None and np.any(self.operational_mask & np.isfinite(arr)):
                return fallback
        return None

    def active_error_metric_label(self) -> str:
        key = self.active_error_metric_key()
        if key is None:
            return ""
        spec = AXIS_SPEC_MAP.get(key)
        return spec.display_label() if spec is not None else key

    def get_max_error_index(self, nmax: int) -> list[int]:
        """Return the top ``nmax`` active operational structures ranked strictly by a real error metric."""
        telemetry = self._telemetry_ref
        if telemetry is None or nmax <= 0:
            return []
        metric_key = self.active_error_metric_key()
        if metric_key is None or metric_key not in telemetry.arrays:
            return []
        vals = np.abs(np.asarray(telemetry.arrays[metric_key], dtype=np.float64))
        mask = np.asarray(self.operational_mask, dtype=bool) & np.isfinite(vals)
        valid_ids = np.flatnonzero(mask)
        if valid_ids.size == 0:
            return []
        order = valid_ids[np.argsort(vals[valid_ids], kind="mergesort")[::-1]]
        return [int(i) for i in order[: int(nmax)].tolist()]


def matching_preset_key(x_key: str, y_key: str) -> str:
    """Return the preset key matching ``(x_key, y_key)``, or ``'custom'``."""
    for preset in PHASE_SPACE_PRESETS:
        if preset.x_key == x_key and preset.y_key == y_key:
            return preset.key
    return "custom"
