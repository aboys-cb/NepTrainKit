#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Regression tests for CIF -> Make Dataset -> Show NEP -> EXTXYZ round-trips and magnetic contracts."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk
from ase.io import read as ase_read
from ase.io import write as ase_write
from ase.spacegroup import Spacegroup
from PySide6.QtWidgets import QApplication

from NepTrainKit.config import Config
from NepTrainKit.core.io import StructureData
from NepTrainKit.core.io.deepmd import DeepmdResultData
from NepTrainKit.core.io.importers import ase_atoms_to_structure
from NepTrainKit.core.io.tace import TaceResultData
from NepTrainKit.core.structure import Structure
from NepTrainKit.core.types import DataPrecision
from NepTrainKit.ui.pages.makedata import MakeDataWidget
from NepTrainKit.ui.widgets.card_widget import write_card_dataset


def _ensure_qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _read_with_both_neptrainkit_readers(path: Path) -> tuple[list[Structure], list[Structure]]:
    """Read an EXTXYZ file through both the Python parser and native C++ ``_io`` parser."""
    old_disable = os.environ.get("NEPKIT_DISABLE_FASTXYZ")
    try:
        os.environ["NEPKIT_DISABLE_FASTXYZ"] = "1"
        py_frames = Structure.read_multiple(str(path))
        os.environ.pop("NEPKIT_DISABLE_FASTXYZ", None)
        try:
            from NepTrainKit._native import _io as _native_io
        except Exception:
            _native_io = None
        if _native_io is not None:
            with patch.object(
                Structure,
                "read_multiple",
                side_effect=AssertionError("native C++ _io parser unexpectedly fell back to Python reader"),
            ):
                fast_frames = Structure.read_multiple_fast(str(path))
        else:
            fast_frames = Structure.read_multiple_fast(str(path))
    finally:
        if old_disable is None:
            os.environ.pop("NEPKIT_DISABLE_FASTXYZ", None)
        else:
            os.environ["NEPKIT_DISABLE_FASTXYZ"] = old_disable
    return py_frames, fast_frames


def _parse_json_or_ase_json(value: object) -> object:
    if isinstance(value, str):
        if value.startswith("_JSON "):
            return json.loads(value[6:])
        return json.loads(value)
    return value


def test_end_to_end_cif_makedata_to_show_nep_extxyz_roundtrip(tmp_path: Path):
    """Real CIF -> MakeDataWidget -> card metadata -> Show NEP handoff -> Structure.write -> full read-back."""
    _ensure_qapp()

    # Create a real CIF via ASE (read-back populates Spacegroup, unit_cell, occupancy).
    cif_path = tmp_path / "bcc_fe.cif"
    seed = bulk("Fe", "bcc", a=2.87, cubic=True)
    ase_write(cif_path, seed, format="cif")

    # Sanity-check that raw ASE CIF reading really produces the hazardous Spacegroup + dict metadata.
    raw_cif_atoms = ase_read(cif_path, ":")[0]
    assert isinstance(raw_cif_atoms.info.get("spacegroup"), Spacegroup)
    assert isinstance(raw_cif_atoms.info.get("occupancy"), dict)

    # Defense 3: load through MakeDataWidget.load_base_structure.
    widget = MakeDataWidget()
    try:
        widget.load_base_structure([str(cif_path)])
        assert widget.dataset is not None and len(widget.dataset) == 1
        loaded_atoms = widget.dataset[0]

        # Spacegroup must already be normalized to a single-line symbol string.
        assert isinstance(loaded_atoms.info["spacegroup"], str)
        assert "\n" not in loaded_atoms.info["spacegroup"]
        assert loaded_atoms.info["spacegroup"] == raw_cif_atoms.info["spacegroup"].symbol.strip()
        assert isinstance(loaded_atoms.info["occupancy"], dict)
        assert loaded_atoms.info["occupancy"] == raw_cif_atoms.info["occupancy"]

        # Simulate Make Dataset card outputs (JSON strings + internal temporary metadata + magnetic arrays).
        card_atoms = loaded_atoms.copy()
        doping_payload = {
            "mode": "exact",
            "targets": {"Ni": 0.25, "Cr": 0.25},
            "note": 'quoted "tag" & slash \\ path',
        }
        alloy_payload = {"schema": 1, "sublattices": [{"sites": [0, 1], "species": ["Fe", "Ni"]}]}
        card_atoms.info["random_doping"] = json.dumps(doping_payload, separators=(",", ":"))
        card_atoms.info["finite_cell_alloy"] = json.dumps(alloy_payload, separators=(",", ":"))
        card_atoms.info["_response_manifest_record"] = {"card": "MagneticResponse", "step": 2}
        spin = np.array([[0.0, 0.0, 2.2], [0.0, 0.0, -2.2]], dtype=np.float64)
        card_atoms.arrays.pop("initial_magmoms", None)
        card_atoms.set_array("spin", spin)
        card_atoms.set_initial_magnetic_moments(spin)
        card_atoms.set_array("spin_tangent", np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))

        # Direct Make Dataset card export must also stay valid for both ASE and NepTrainKit readers.
        direct_xyz = tmp_path / "direct_card.xyz"
        write_card_dataset(direct_xyz, [card_atoms])
        direct_lines = direct_xyz.read_text(encoding="utf-8").splitlines()
        assert len(direct_lines) == len(card_atoms) + 2
        assert len(ase_read(direct_xyz, ":", format="extxyz")) == 1
        assert len(Structure.read_multiple_fast(str(direct_xyz))) == 1

        # Defense 2: handoff to Show NEP via ase_atoms_to_structure.
        structure = ase_atoms_to_structure(card_atoms)
        assert "_response_manifest_record" not in structure.additional_fields
        assert "spin_tangent" not in structure.atomic_properties
        assert "initial_magmoms" not in structure.atomic_properties
        assert "spin" in structure.atomic_properties
        np.testing.assert_allclose(structure.atomic_properties["spin"], spin)
        # Ensure source Atoms was not mutated by conversion.
        assert "_response_manifest_record" in card_atoms.info
        assert "spin_tangent" in card_atoms.arrays

        # Defense 1: export from Show NEP via Structure.write().
        exported_xyz = tmp_path / "show_nep_export.xyz"
        with exported_xyz.open("w", encoding="utf-8") as handle:
            structure.write(handle)

        raw_text = exported_xyz.read_text(encoding="utf-8")
        lines = raw_text.splitlines()
        assert len(lines) == len(card_atoms) + 2
        assert "\r" not in lines[1]
        assert "_response_manifest_record" not in lines[1]
        assert "spin_tangent" not in lines[1]
        assert "initial_magmoms" not in lines[1]

        # Read back with Python Structure.read_multiple, C++ native _io read_multiple_fast, AND ASE.
        py_frames, fast_frames = _read_with_both_neptrainkit_readers(exported_xyz)
        ase_frames = ase_read(exported_xyz, ":", format="extxyz")

        assert len(py_frames) == 1
        assert len(fast_frames) == 1
        assert len(ase_frames) == 1

        for parsed in (py_frames[0], fast_frames[0]):
            assert parsed.num_atoms == len(card_atoms)
            assert parsed.additional_fields["spacegroup"] == raw_cif_atoms.info["spacegroup"].symbol.strip()
            assert parsed.additional_fields["unit_cell"] == raw_cif_atoms.info["unit_cell"]
            assert _parse_json_or_ase_json(parsed.additional_fields["occupancy"]) == raw_cif_atoms.info["occupancy"]
            assert json.loads(parsed.additional_fields["random_doping"]) == doping_payload
            assert json.loads(parsed.additional_fields["finite_cell_alloy"]) == alloy_payload
            assert "_response_manifest_record" not in parsed.additional_fields
            assert "spin_tangent" not in parsed.atomic_properties
            assert "initial_magmoms" not in parsed.atomic_properties
            np.testing.assert_allclose(parsed.atomic_properties["spin"], spin, atol=1e-6)

        ase_frame = ase_frames[0]
        assert len(ase_frame) == len(card_atoms)
        assert ase_frame.info["spacegroup"] == raw_cif_atoms.info["spacegroup"].symbol.strip()
        assert ase_frame.info["unit_cell"] == raw_cif_atoms.info["unit_cell"]
        assert ase_frame.info["occupancy"] == raw_cif_atoms.info["occupancy"]
        assert json.loads(ase_frame.info["random_doping"]) == doping_payload
        assert json.loads(ase_frame.info["finite_cell_alloy"]) == alloy_payload
        assert "_response_manifest_record" not in ase_frame.info
        assert "spin_tangent" not in ase_frame.arrays
        assert "initial_magmoms" not in ase_frame.arrays
        np.testing.assert_allclose(ase_frame.arrays["spin"], spin, atol=1e-6)

        # Second write/read round-trip must be idempotent.
        reexported_xyz = tmp_path / "show_nep_reexport.xyz"
        with reexported_xyz.open("w", encoding="utf-8") as handle:
            fast_frames[0].write(handle)
        assert len(reexported_xyz.read_text(encoding="utf-8").splitlines()) == len(card_atoms) + 2
        ase_second = ase_read(reexported_xyz, ":", format="extxyz")[0]
        assert ase_second.info["occupancy"] == raw_cif_atoms.info["occupancy"]
        assert json.loads(ase_second.info["random_doping"]) == doping_payload
    finally:
        widget.deleteLater()


def test_ase_atoms_to_structure_sanitizes_raw_cif_and_promotes_2d_initial_magmoms(tmp_path: Path):
    """Defense 2 works even when Atoms bypasses MakeDataWidget.load_base_structure."""
    atoms = bulk("Fe", "bcc", a=2.87, cubic=True)
    sg = Spacegroup(229)
    assert len(str(sg).splitlines()) > 10

    atoms.info["spacegroup"] = sg
    atoms.info["occupancy"] = {"0": {"Fe": 1.0}}
    atoms.info["multiline_note"] = "row1\nrow2\r\nrow3"
    atoms.info["jagged"] = [[1, 2], [3]]
    atoms.info["_response_manifest_record"] = {"internal": True}
    atoms.info["none_field"] = None
    vec_magmoms = np.array([[0.0, 0.0, 2.2], [0.0, 0.0, -2.2]], dtype=np.float64)
    atoms.arrays.pop("initial_magmoms", None)
    atoms.set_initial_magnetic_moments(vec_magmoms)
    atoms.set_array("spin_tangent", np.zeros((2, 3), dtype=np.float64))

    structure = ase_atoms_to_structure(atoms)

    assert structure.additional_fields["spacegroup"] == "I m -3 m"
    assert _parse_json_or_ase_json(structure.additional_fields["occupancy"]) == {"0": {"Fe": 1.0}}
    assert "\n" not in structure.additional_fields["multiline_note"]
    assert "\r" not in structure.additional_fields["multiline_note"]
    assert json.loads(structure.additional_fields["jagged"]) == [[1, 2], [3]]
    assert "_response_manifest_record" not in structure.additional_fields
    assert "none_field" not in structure.additional_fields
    assert "spin_tangent" not in structure.atomic_properties
    assert "initial_magmoms" not in structure.atomic_properties
    assert "spin" in structure.atomic_properties
    np.testing.assert_allclose(structure.atomic_properties["spin"], vec_magmoms)

    # Scalar (1D) initial_magmoms without spin must remain untouched.
    collinear = bulk("Fe", "bcc", a=2.87, cubic=True)
    collinear.arrays.pop("initial_magmoms", None)
    collinear.set_initial_magnetic_moments([2.2, -2.2])
    collinear_struct = ase_atoms_to_structure(collinear)
    assert "spin" not in collinear_struct.atomic_properties
    np.testing.assert_allclose(collinear_struct.atomic_properties["initial_magmoms"], [2.2, -2.2])


def test_structure_write_extreme_edge_cases_roundtrip(tmp_path: Path):
    """Defense 1 handles hostile additional_fields directly in Structure.write() without corrupting EXTXYZ."""
    sg = Spacegroup(229)
    complex_dict = {
        "site": {"0": {"Fe": 0.75, "Ni": 0.25}},
        "sg": sg,
        "jagged_inside_dict": [[1, 2], [3]],
        "text": 'line1\nline2 "quoted" \\ slash',
        "arr": np.array([1.5, 2.5]),
        "flag": np.bool_(True),
    }
    structure = Structure(
        lattice=np.diag([3.0, 3.0, 3.0]),
        atomic_properties={
            "species": np.array(["Fe", "Ni"], dtype=np.str_),
            "pos": np.array([[0.0, 0.0, 0.0], [1.5, 1.5, 1.5]], dtype=np.float64),
        },
        properties=[
            {"name": "species", "type": "S", "count": 1},
            {"name": "pos", "type": "R", "count": 3},
        ],
        additional_fields={
            "Config_type": "edge_cases",
            "pbc": "T T T",
            "energy": -12.3456789012345,
            "spacegroup": sg,
            "multiline": "alpha\nbeta\r\ngamma\rdelta",
            "quoted_and_slash": 'say "hello" \\ world',
            "jagged_list": [[1, 2], [3]],
            "complex_dict": complex_dict,
            "str_list": ["hello world", 'quote "x"', "a\\b"],
            "int_list": [1, 2, 3],
            "float_list": [0.5, 1.5],
            "bool_true": True,
            "bool_false": False,
            "np_bool": np.bool_(True),
            "none_val": None,
            "_response_manifest_record": {"drop": "me"},
            "type_map": ["Fe", "Ni"],
            "": "skip_empty_key",
            "   ": "skip_blank_key",
            "===": "skip_equals_only",
            "bad key=name": "sanitized_value",
        },
    )

    xyz_path = tmp_path / "extreme.xyz"
    with xyz_path.open("w", encoding="utf-8") as handle:
        structure.write(handle)

    raw_text = xyz_path.read_text(encoding="utf-8")
    lines = raw_text.splitlines()
    assert len(lines) == 4  # 2 atoms + 2 header lines
    header = lines[1]
    assert "\n" not in header and "\r" not in header
    assert "_response_manifest_record" not in header
    assert "type_map=" not in header
    assert "none_val=" not in header
    assert "bool_true=T" in header
    assert "bool_false=F" in header
    assert "np_bool=T" in header

    py_frames, fast_frames = _read_with_both_neptrainkit_readers(xyz_path)
    ase_frames = ase_read(xyz_path, ":", format="extxyz")

    assert len(py_frames) == 1
    assert len(fast_frames) == 1
    assert len(ase_frames) == 1

    expected_dict = {
        "site": {"0": {"Fe": 0.75, "Ni": 0.25}},
        "sg": "I m -3 m",
        "jagged_inside_dict": [[1, 2], [3]],
        "text": 'line1\nline2 "quoted" \\ slash',
        "arr": [1.5, 2.5],
        "flag": True,
    }

    for parsed in (py_frames[0], fast_frames[0]):
        fields = parsed.additional_fields
        assert fields["spacegroup"] == "I m -3 m"
        assert fields["multiline"] == r"alpha\nbeta\ngamma\ndelta"
        assert fields["quoted_and_slash"] == 'say "hello" \\ world'
        assert json.loads(fields["jagged_list"]) == [[1, 2], [3]]
        assert _parse_json_or_ase_json(fields["complex_dict"]) == expected_dict
        assert _parse_json_or_ase_json(fields["str_list"]) == ["hello world", 'quote "x"', "a\\b"]
        assert fields["bad_key_name"] == "sanitized_value"
        assert "none_val" not in fields
        assert "_response_manifest_record" not in fields
        assert fields["energy"] == pytest.approx(-12.3456789012345)

    ase_info = ase_frames[0].info
    assert ase_info["spacegroup"] == "I m -3 m"
    assert ase_info["multiline"] == r"alpha\nbeta\ngamma\ndelta"
    assert ase_info["quoted_and_slash"] == 'say "hello" \\ world'
    assert json.loads(ase_info["jagged_list"]) == [[1, 2], [3]]
    assert ase_info["complex_dict"] == expected_dict
    assert ase_info["str_list"] == ["hello world", 'quote "x"', "a\\b"]
    np.testing.assert_array_equal(ase_info["int_list"], [1, 2, 3])
    np.testing.assert_allclose(ase_info["float_list"], [0.5, 1.5])
    assert ase_info["bool_true"] is True
    assert ase_info["bool_false"] is False
    assert ase_info["np_bool"] is True
    assert ase_info["bad_key_name"] == "sanitized_value"
    assert "none_val" not in ase_info
    assert "_response_manifest_record" not in ase_info


def test_structure_magnetic_atom_count_vs_mforce_atom_count_and_spin_num():
    """Clarify spin_num (legacy mforce count) vs magnetic_atom_count (non-zero spin) vs mforce_atom_count."""
    lattice = np.diag([4.0, 4.0, 4.0])
    pos = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [2.0, 2.0, 2.0]])
    species = np.array(["Fe", "Fe", "O"], dtype=np.str_)

    both = Structure(
        lattice=lattice,
        atomic_properties={
            "species": species,
            "pos": pos,
            "spin": np.array([[0.0, 0.0, 2.2], [0.0, 0.0, -2.2], [0.0, 0.0, 0.0]]),
            "mforce": np.array([[0.1, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
        },
        properties=[
            {"name": "species", "type": "S", "count": 1},
            {"name": "pos", "type": "R", "count": 3},
            {"name": "spin", "type": "R", "count": 3},
            {"name": "mforce", "type": "R", "count": 3},
        ],
        additional_fields={"pbc": "T T T"},
    )
    assert both.magnetic_atom_count == 2
    assert both.mforce_atom_count == 1
    assert both.spin_num == 1
    assert isinstance(both.magnetic_atom_count, int)
    assert isinstance(both.mforce_atom_count, int)
    assert isinstance(both.spin_num, int)

    force_mag_only = Structure(
        lattice=lattice,
        atomic_properties={
            "species": species,
            "pos": pos,
            "force_mag": np.array([[0.0, 0.2, 0.0], [0.0, 0.0, -0.3], [0.0, 0.0, 0.0]]),
        },
        properties=[
            {"name": "species", "type": "S", "count": 1},
            {"name": "pos", "type": "R", "count": 3},
            {"name": "force_mag", "type": "R", "count": 3},
        ],
        additional_fields={"pbc": "T T T"},
    )
    assert force_mag_only.magnetic_atom_count == 0
    assert force_mag_only.mforce_atom_count == 2
    assert force_mag_only.spin_num == 2

    spin_only = Structure(
        lattice=lattice,
        atomic_properties={
            "species": species,
            "pos": pos,
            "spin": np.array([[0.0, 0.0, 2.2], [0.0, 0.0, -2.2], [0.0, 0.0, 0.0]]),
        },
        properties=[
            {"name": "species", "type": "S", "count": 1},
            {"name": "pos", "type": "R", "count": 3},
            {"name": "spin", "type": "R", "count": 3},
        ],
        additional_fields={"pbc": "T T T"},
    )
    assert spin_only.magnetic_atom_count == 2
    assert spin_only.mforce_atom_count == 0
    assert spin_only.spin_num == 0

    plain = Structure(
        lattice=lattice,
        atomic_properties={"species": species, "pos": pos},
        properties=[
            {"name": "species", "type": "S", "count": 1},
            {"name": "pos", "type": "R", "count": 3},
        ],
        additional_fields={"pbc": "T T T"},
    )
    assert plain.magnetic_atom_count == 0
    assert plain.mforce_atom_count == 0
    assert plain.spin_num == 0


def test_tace_mforce_respects_storage_float64_precision(tmp_path: Path):
    """TACE mforce extraction must follow storage precision rather than truncating unconditionally to float32."""
    prev_precision = Config.get("nep", "data_precision")
    try:
        Config.set("nep", "data_precision", DataPrecision.FLOAT64)
        dft_mf = np.array([[0.1234567890123456, -0.2345678901234567, 0.3456789012345678]], dtype=np.float64)
        pred_mf = np.array([[0.1234567890123457, -0.2345678901234566, 0.3456789012345679]], dtype=np.float64)
        structure = Structure(
            lattice=np.diag([3.0, 3.0, 3.0]),
            atomic_properties={
                "species": np.array(["Fe"], dtype=np.str_),
                "pos": np.zeros((1, 3), dtype=np.float64),
                "forces": np.zeros((1, 3), dtype=np.float64),
                "TACE_forces": np.zeros((1, 3), dtype=np.float64),
                "mforce": dft_mf,
                "TACE_noncollinear_magnetic_forces": pred_mf,
            },
            properties=[
                {"name": "species", "type": "S", "count": 1},
                {"name": "pos", "type": "R", "count": 3},
                {"name": "forces", "type": "R", "count": 3},
                {"name": "TACE_forces", "type": "R", "count": 3},
                {"name": "mforce", "type": "R", "count": 3},
                {"name": "TACE_noncollinear_magnetic_forces", "type": "R", "count": 3},
            ],
            additional_fields={
                "pbc": "T T T",
                "energy": -5.0,
                "TACE_energy": -5.0,
                "virial": np.zeros(9, dtype=np.float64),
                "TACE_virials": np.zeros(9, dtype=np.float64),
            },
        )

        extracted_dft = TaceResultData._extract_dft_mforce(structure)
        extracted_tace = TaceResultData._extract_tace_mforce(structure)
        assert extracted_dft is not None and extracted_dft.dtype == np.float64
        assert extracted_tace is not None and extracted_tace.dtype == np.float64
        np.testing.assert_allclose(extracted_dft, dft_mf, rtol=0.0, atol=1e-15)
        np.testing.assert_allclose(extracted_tace, pred_mf, rtol=0.0, atol=1e-15)

        xyz_path = tmp_path / "tace_f64.xyz"
        with xyz_path.open("w", encoding="utf-8") as handle:
            structure.write(handle)

        dataset = TaceResultData.from_path(xyz_path, structures=[structure])
        dataset.calculator_factory = lambda _: SimpleNamespace(
            descriptors=lambda frames, **_kw: np.zeros((len(frames), 2), dtype=np.float32),
            predict=lambda _frames: (_ for _ in ()).throw(AssertionError("TACE must not run NEP predict")),
        )
        dataset.set_cache_outputs_override(False)
        dataset.load()

        assert dataset.mforce.all_data.dtype == np.float64
        np.testing.assert_allclose(dataset.mforce.all_data[:, :3], pred_mf, rtol=0.0, atol=1e-15)
        np.testing.assert_allclose(dataset.mforce.all_data[:, 3:], dft_mf, rtol=0.0, atol=1e-15)
    finally:
        if prev_precision is None:
            Config.delete("nep", "data_precision")
        else:
            Config.set("nep", "data_precision", prev_precision)


def test_deepmd_mforce_is_primary_and_spin_aliases_mforce(tmp_path: Path):
    """DeepmdResultData exposes mforce as primary and keeps spin as a backward-compatible alias."""
    for name, text in {
        "test_result.e_peratom.out": "0 0\n",
        "test_result.fr.out": "0 0 0 0 0 0\n0 0 0 0 0 0\n0 0 0 0 0 0\n",
        "test_result.v_peratom.out": "0 0 0 0 0 0 0 0 0 0 0 0\n",
        "test_result.fm.out": "0.1 0.2 0.3 0.1 0.2 0.3\n",
    }.items():
        (tmp_path / name).write_text(text, encoding="utf-8")

    structure = Structure(
        lattice=np.diag([3.0, 3.0, 3.0]),
        atomic_properties={
            "species": np.array(["Fe", "Fe", "O"], dtype=np.str_),
            "pos": np.zeros((3, 3), dtype=np.float32),
            "spin": np.array([[0.0, 0.0, 2.2], [0.0, 0.0, -2.2], [0.0, 0.0, 0.0]], dtype=np.float32),
            "force_mag": np.array([[0.1, 0.2, 0.3], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32),
        },
        properties=[
            {"name": "species", "type": "S", "count": 1},
            {"name": "pos", "type": "R", "count": 3},
            {"name": "spin", "type": "R", "count": 3},
            {"name": "force_mag", "type": "R", "count": 3},
        ],
        additional_fields={"energy": 0.0, "pbc": "T T T"},
    )
    assert structure.magnetic_atom_count == 2
    assert structure.mforce_atom_count == 1

    result = DeepmdResultData(
        tmp_path / "nep.txt",
        tmp_path,
        tmp_path / "test_result.e_peratom.out",
        tmp_path / "test_result.fr.out",
        tmp_path / "test_result.v_peratom.out",
        tmp_path / "descriptor.out",
        spin_out_path=tmp_path / "test_result.fm.out",
        cached_outputs_only=True,
    )
    result._atoms_dataset = StructureData([structure])
    result.atoms_num_list = np.array([3], dtype=np.int64)
    result._load_dataset()

    assert result.mforce is not None
    assert result.mforce.title == "mforce"
    assert result.spin is result.mforce
    assert result.mforce.group_array.all_data.tolist() == [0]


def test_ase_atoms_to_structure_preserves_float64_magnetic_precision_under_float32_mode(
    tmp_path: Path,
):
    """In-memory ASE -> Structure conversion keeps 17-digit float64 magnetic arrays under default FLOAT32."""
    prev_precision = Config.get("nep", "data_precision")
    try:
        Config.set("nep", "data_precision", DataPrecision.FLOAT32)
        spin = np.array(
            [[0.350000013812345, -0.12345678901234567, 1.0e-15], [0.0, 0.5, -2.1234567890123456]],
            dtype=np.float64,
        )
        mforce = np.array(
            [[-0.007276192312345, 0.9876543210987654, -1.0e-16], [1.234567890123456e-6, 0.0, 0.25]],
            dtype=np.float64,
        )
        force_mag = np.array(
            [[0.1111111111111111, -0.2222222222222222, 0.3333333333333333], [0.0, 0.0, 1.0e-15]],
            dtype=np.float64,
        )
        atoms = bulk("Fe", "bcc", a=2.87, cubic=True)
        atoms.set_array("forces", np.ones((2, 3), dtype=np.float64) * 0.25)
        atoms.arrays.pop("initial_magmoms", None)
        atoms.set_initial_magnetic_moments(spin)
        atoms.set_array("mforce", mforce)
        atoms.set_array("force_mag", force_mag)

        structure = ase_atoms_to_structure(atoms)
        assert structure.positions.dtype == np.float32
        assert structure.forces.dtype == np.float32
        assert structure.atomic_properties["spin"].dtype == np.float64
        assert structure.atomic_properties["mforce"].dtype == np.float64
        assert structure.atomic_properties["force_mag"].dtype == np.float64
        np.testing.assert_array_equal(structure.atomic_properties["spin"], spin)
        np.testing.assert_array_equal(structure.atomic_properties["mforce"], mforce)
        np.testing.assert_array_equal(structure.atomic_properties["force_mag"], force_mag)

        xyz_path = tmp_path / "mag_precise_export.xyz"
        with xyz_path.open("w", encoding="utf-8") as handle:
            structure.write(handle, atomic_float_digits=8)

        # Read back with ASE (float64) to verify Structure.write emitted full 17-digit magnetic values.
        reloaded_ase = ase_read(xyz_path, ":", format="extxyz")[0]
        np.testing.assert_allclose(reloaded_ase.arrays["spin"], spin, rtol=0.0, atol=1e-15)
        np.testing.assert_allclose(reloaded_ase.arrays["mforce"], mforce, rtol=0.0, atol=1e-15)
        np.testing.assert_allclose(reloaded_ase.arrays["force_mag"], force_mag, rtol=0.0, atol=1e-15)
    finally:
        if prev_precision is None:
            Config.delete("nep", "data_precision")
        else:
            Config.set("nep", "data_precision", prev_precision)


def test_prepare_magnetic_extxyz_export_sanitizes_cif_spacegroup_defense_in_depth(tmp_path: Path):
    """prepare_magnetic_extxyz_export strips multiline CIF Spacegroup metadata before ASE EXTXYZ write."""
    from NepTrainKit.core.magnetism import prepare_magnetic_extxyz_export

    atoms = bulk("Fe", "bcc", a=2.87, cubic=True)
    atoms.info["spacegroup"] = Spacegroup(229)
    atoms.info["multiline_note"] = "line1\nline2"
    atoms.info["_response_manifest_record"] = {"internal": True}
    atoms.info["virial"] = np.arange(1.0, 10.0, dtype=np.float64).reshape(3, 3)
    atoms.arrays.pop("initial_magmoms", None)
    atoms.set_initial_magnetic_moments([[0.0, 0.0, 2.2], [0.0, 0.0, -2.2]])
    atoms.set_array("spin_tangent", np.ones((2, 3), dtype=np.float64))

    exported = prepare_magnetic_extxyz_export(atoms)

    # Original Atoms is left untouched.
    assert isinstance(atoms.info["spacegroup"], Spacegroup)
    assert "_response_manifest_record" in atoms.info
    # Exported Atoms is safe for single-line EXTXYZ output.
    assert exported.info["spacegroup"] == "I m -3 m"
    assert "\n" not in exported.info["multiline_note"]
    assert "_response_manifest_record" not in exported.info
    assert exported.info["virial"].shape == (3, 3)
    assert exported.info["virial"].dtype == np.float64

    xyz_path = tmp_path / "prepared_cif_mag.xyz"
    ase_write(xyz_path, exported, format="extxyz")
    assert len(xyz_path.read_text(encoding="utf-8").splitlines()) == len(atoms) + 2
    reloaded = ase_read(xyz_path, ":", format="extxyz")[0]
    assert reloaded.info["spacegroup"] == "I m -3 m"
    assert "spin" in reloaded.arrays
    assert "initial_magmoms" not in reloaded.arrays


def test_ase_atoms_to_structure_handles_six_component_virial_and_stress_conventions():
    """ase_atoms_to_structure supports GPUMD and Voigt 6-component virial/stress tensors."""
    gpumd_virial = np.array([10.0, 20.0, 30.0, 4.0, 5.0, 6.0], dtype=np.float64)
    # Default 6-component info['virial'] follows GPUMD/NEP [xx, yy, zz, xy, yz, zx].
    atoms_gpumd = bulk("Fe", "bcc", a=2.87, cubic=True)
    atoms_gpumd.info["virial"] = gpumd_virial
    struct_gpumd = ase_atoms_to_structure(atoms_gpumd)
    assert struct_gpumd.additional_fields["virial"].shape == (6,)
    np.testing.assert_allclose(struct_gpumd.nep_virial, gpumd_virial / len(atoms_gpumd))

    # Explicit Voigt 6-component info['virial'] = [xx, yy, zz, yz, xz, xy] converts to GPUMD order.
    voigt_virial = np.array([10.0, 20.0, 30.0, 5.0, 6.0, 4.0], dtype=np.float64)
    atoms_voigt = bulk("Fe", "bcc", a=2.87, cubic=True)
    atoms_voigt.info["virial"] = voigt_virial
    atoms_voigt.info["neptrain_virial_order"] = "voigt"
    struct_voigt = ase_atoms_to_structure(atoms_voigt)
    assert struct_voigt.additional_fields["neptrain_virial_order"] == "gpumd"
    np.testing.assert_allclose(struct_voigt.virial, gpumd_virial)
    np.testing.assert_allclose(struct_voigt.nep_virial, gpumd_virial / len(atoms_voigt))

    # 6-component info['stress'] defaults to ASE Voigt and expands to 9-component symmetric tensor.
    voigt_stress = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=np.float64)
    atoms_stress = bulk("Fe", "bcc", a=2.87, cubic=True)
    atoms_stress.info["stress"] = voigt_stress
    struct_stress = ase_atoms_to_structure(atoms_stress)
    np.testing.assert_allclose(
        struct_stress.additional_fields["stress"],
        [1.0, 6.0, 5.0, 6.0, 2.0, 4.0, 5.0, 4.0, 3.0],
    )
    np.testing.assert_allclose(
        struct_stress.nep_virial,
        -np.array([1.0, 2.0, 3.0, 6.0, 4.0, 5.0]) * struct_stress.volume / len(atoms_stress),
        rtol=1e-6,
    )

    # Explicit GPUMD 6-component info['stress'] stays in GPUMD order.
    gpumd_stress = np.array([1.0, 2.0, 3.0, 6.0, 4.0, 5.0], dtype=np.float64)
    atoms_gpumd_stress = bulk("Fe", "bcc", a=2.87, cubic=True)
    atoms_gpumd_stress.info["stress"] = gpumd_stress
    atoms_gpumd_stress.info["neptrain_virial_order"] = "gpumd"
    struct_gpumd_stress = ase_atoms_to_structure(atoms_gpumd_stress)
    assert struct_gpumd_stress.additional_fields["stress"].shape == (6,)
    np.testing.assert_allclose(
        struct_gpumd_stress.nep_virial,
        -gpumd_stress * struct_gpumd_stress.volume / len(atoms_gpumd_stress),
        rtol=1e-6,
    )

    # Invalid length is rejected.
    atoms_bad = bulk("Fe", "bcc", a=2.87, cubic=True)
    atoms_bad.info["virial"] = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    with pytest.raises(ValueError, match="six or nine finite tensor values"):
        ase_atoms_to_structure(atoms_bad)
