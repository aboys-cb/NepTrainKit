#!/usr/bin/env python
# -*- coding: utf-8 -*-
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

os.environ["LOCALAPPDATA"] = str(Path(__file__).resolve().parent / "_localappdata")

from PySide6.QtWidgets import QApplication

from NepTrainKit.config import Config
from NepTrainKit.core.precision import get_storage_float_dtype, get_storage_precision
from NepTrainKit.core.types import CanvasMode, DataPrecision
from NepTrainKit.ui.pages.settings import SettingsWidget


def _app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_storage_precision_defaults_to_float32():
    Config.delete("nep", "data_precision")

    assert get_storage_precision() == DataPrecision.FLOAT32
    assert get_storage_float_dtype() == np.dtype(np.float32)


def test_storage_precision_switches_to_float64():
    prev = Config.get("nep", "data_precision")
    try:
        Config.set("nep", "data_precision", DataPrecision.FLOAT64)
        assert get_storage_precision() == DataPrecision.FLOAT64
        assert get_storage_float_dtype() == np.dtype(np.float64)
    finally:
        if prev is None:
            Config.delete("nep", "data_precision")
        else:
            Config.set("nep", "data_precision", prev)


def test_settings_widget_shows_default_data_precision():
    _app()
    Config.delete("nep", "data_precision")

    widget = SettingsWidget(None)
    assert widget.data_precision_card.comboBox.currentText() == DataPrecision.FLOAT32.value


def test_settings_widget_shows_float64_when_configured():
    _app()
    prev = Config.get("nep", "data_precision")
    try:
        Config.set("nep", "data_precision", DataPrecision.FLOAT64)
        widget = SettingsWidget(None)
        assert widget.data_precision_card.comboBox.currentText() == DataPrecision.FLOAT64.value
    finally:
        if prev is None:
            Config.delete("nep", "data_precision")
        else:
            Config.set("nep", "data_precision", prev)


def test_settings_widget_hides_removed_vispy_thumbnail_controls():
    _app()
    widget = SettingsWidget(None)
    assert not hasattr(widget, "vispy_thumbnail_mode_card")
    assert not hasattr(widget, "vispy_thumbnail_limit_card")


def test_settings_widget_hides_removed_canvas_backend_and_pg_controls():
    _app()
    widget = SettingsWidget(None)
    assert not hasattr(widget, "canvas_card")
    assert not hasattr(widget, "pg_size_card")
    assert not hasattr(widget, "canvasModeChanged")


def test_storage_precision_controls_fastxyz_lattice_virial_stress_and_preserves_float64_magnetic(
    tmp_path: Path,
):
    from NepTrainKit.core.structure import Structure

    prev = Config.get("nep", "data_precision")
    prev_disable = os.environ.pop("NEPKIT_DISABLE_FASTXYZ", None)
    precise_lattice = np.array(
        [
            [3.1234567890123457, 0.0, 0.0],
            [0.0, 4.2345678901234567, 0.0],
            [0.0, 0.0, 5.345678901234567],
        ],
        dtype=np.float64,
    )
    precise_virial = np.array(
        [1.1234567890123457, 0.1, 0.2, 0.1, 2.2345678901234567, 0.3, 0.2, 0.3, 3.345678901234567],
        dtype=np.float64,
    )
    precise_stress = np.array(
        [-0.12345678901234568, 0.01, 0.02, 0.01, -0.23456789012345678, 0.03, 0.02, 0.03, -0.3456789012345678],
        dtype=np.float64,
    )
    xyz = tmp_path / "precision_contract.xyz"
    xyz.write_text(
        "1\n"
        f'Lattice="{" ".join(format(v, ".17g") for v in precise_lattice.reshape(-1))}" '
        "Properties=species:S:1:pos:R:3 "
        f'virial="{" ".join(format(v, ".17g") for v in precise_virial)}" '
        f'stress="{" ".join(format(v, ".17g") for v in precise_stress)}" '
        'pbc="T T T"\n'
        "Fe 0.12345678901234567 0 0\n",
        encoding="utf-8",
    )
    try:
        Config.set("nep", "data_precision", DataPrecision.FLOAT32)
        f32 = Structure.read_multiple_fast(str(xyz), max_workers=1)[0]
        assert f32.lattice.dtype == np.float32
        assert f32.positions.dtype == np.float32
        assert f32.virial.dtype == np.float32
        assert f32.additional_fields["stress"].dtype == np.float32

        # Direct Structure initialization under FLOAT32 preserves float64 magnetic arrays
        # while keeping bulk pos/forces in float32.
        precise_spin = np.array([[0.350000013812345, -0.12345678901234567, 2.25]], dtype=np.float64)
        precise_mforce = np.array([[-0.007276192312345, 0.9876543210987654, -1.0e-16]], dtype=np.float64)
        mag_struct = Structure(
            precise_lattice,
            {
                "species": np.array(["Fe"], dtype=np.str_),
                "pos": np.array([[0.1, 0.2, 0.3]], dtype=np.float64),
                "forces": np.array([[0.4, 0.5, 0.6]], dtype=np.float64),
                "spin": precise_spin,
                "mforce": precise_mforce,
                "force_mag": precise_mforce,
            },
            [
                {"name": "species", "type": "S", "count": 1},
                {"name": "pos", "type": "R", "count": 3},
                {"name": "forces", "type": "R", "count": 3},
                {"name": "spin", "type": "R", "count": 3},
                {"name": "mforce", "type": "R", "count": 3},
                {"name": "force_mag", "type": "R", "count": 3},
            ],
            {"pbc": "T T T"},
        )
        assert mag_struct.lattice.dtype == np.float32
        assert mag_struct.positions.dtype == np.float32
        assert mag_struct.forces.dtype == np.float32
        assert mag_struct.atomic_properties["spin"].dtype == np.float64
        assert mag_struct.atomic_properties["mforce"].dtype == np.float64
        assert mag_struct.atomic_properties["force_mag"].dtype == np.float64
        np.testing.assert_array_equal(mag_struct.atomic_properties["spin"], precise_spin)
        np.testing.assert_array_equal(mag_struct.atomic_properties["mforce"], precise_mforce)

        Config.set("nep", "data_precision", DataPrecision.FLOAT64)
        f64 = Structure.read_multiple_fast(str(xyz), max_workers=1)[0]
        assert f64.lattice.dtype == np.float64
        assert f64.positions.dtype == np.float64
        assert f64.virial.dtype == np.float64
        assert f64.additional_fields["stress"].dtype == np.float64
        np.testing.assert_allclose(f64.lattice, precise_lattice, rtol=0.0, atol=1e-15)
        np.testing.assert_allclose(f64.virial, precise_virial, rtol=0.0, atol=1e-15)
        np.testing.assert_allclose(
            f64.additional_fields["stress"], precise_stress, rtol=0.0, atol=1e-15
        )
    finally:
        if prev is None:
            Config.delete("nep", "data_precision")
        else:
            Config.set("nep", "data_precision", prev)
        if prev_disable is not None:
            os.environ["NEPKIT_DISABLE_FASTXYZ"] = prev_disable
