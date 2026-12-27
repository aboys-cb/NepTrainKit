#!/usr/bin/env python
# -*- coding: utf-8 -*-
from __future__ import annotations

import unittest
import os
import tempfile
import threading
from io import StringIO
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import dpdata

os.environ["LOCALAPPDATA"] = str(Path(__file__).resolve().parent / "_localappdata")

from NepTrainKit.config import Config
from NepTrainKit.core.precision import get_storage_precision
import NepTrainKit.core.structure as structure_module
from NepTrainKit.core.structure import (
    FastStructure,
    Structure,
    load_npy_structure,
    save_npy_structure,
    write_structures_extxyz_atomic,
)
from NepTrainKit.core.types import DataPrecision


class TestStructure(unittest.TestCase):
    lattice: np.ndarray = np.array([])
    structure_info: dict = {}
    properties: list[dict] = []
    additional_fields: dict = {}
    structure: Structure

    def setUp(self):
        self._prev_precision = Config.get("nep", "data_precision")
        self._prev_export_digits = Config.get("io", "export_significant_digits")
        Config.delete("nep", "data_precision")
        Config.delete("io", "export_significant_digits")
        self.lattice = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
        self.structure_info = {
            "species": ["H", "O"],
            "pos": np.array([[0, 0, 0], [0.5, 0.5, 0.5]], dtype=np.float32),
            "forces": np.array([[0.1, 0.1, 0.1], [-0.1, -0.1, -0.1]], dtype=np.float32),
        }
        self.properties = [
            {"name": "species", "type": "S", "count": 1},
            {"name": "pos", "type": "R", "count": 3},
            {"name": "forces", "type": "R", "count": 3},
        ]
        self.additional_fields = {
            "energy": 1.0,
            "virial": np.array([0, 0, 0, 0, 0, 0, 0, 0, 0]),
            "pbc": "T T T",
        }
        self.structure = Structure(self.lattice, self.structure_info, self.properties, self.additional_fields)

    def tearDown(self):
        if self._prev_precision is None:
            Config.delete("nep", "data_precision")
        else:
            Config.set("nep", "data_precision", self._prev_precision)
        if self._prev_export_digits is None:
            Config.delete("io", "export_significant_digits")
        else:
            Config.set("io", "export_significant_digits", self._prev_export_digits)

    def test_default_storage_precision_is_float32(self):
        self.assertEqual(get_storage_precision(), DataPrecision.FLOAT32)

    def test_basic_properties(self):
        self.assertEqual(len(self.structure), 2)
        self.assertEqual(self.structure.num_atoms, 2)
        self.assertEqual(self.structure.formula, "HO")
        self.assertEqual(self.structure.html_formula, "HO")
        self.assertListEqual(self.structure.numbers, [1, 8])
        self.assertEqual(self.structure.lattice.dtype, np.float32)
        self.assertEqual(self.structure.positions.dtype, np.float32)
        self.assertEqual(self.structure.forces.dtype, np.float32)
        self.assertEqual(self.structure.virial.dtype, np.float32)
        self.assertEqual(self.structure.angles.dtype, np.float64)

    def test_energy_calculations(self):
        self.assertEqual(self.structure.per_atom_energy, 0.5)

    def test_bad_bond_scan_can_skip_large_structures(self):
        large_structure = Structure(
            np.eye(3),
            {
                "species": ["H"] * 501,
                "pos": np.zeros((501, 3), dtype=np.float32),
            },
            [
                {"name": "species", "type": "S", "count": 1},
                {"name": "pos", "type": "R", "count": 3},
            ],
            {},
        )

        with patch.object(structure_module, "_native_audit", None), patch.object(
            large_structure, "get_all_distances"
        ) as get_all_distances:
            self.assertEqual(large_structure.get_bad_bond_pairs(max_atoms=500), [])

        get_all_distances.assert_not_called()

    def test_bad_bond_scan_keeps_complete_analysis_by_default(self):
        with patch.object(structure_module, "_native_audit", None), patch.object(
            self.structure,
            "get_all_distances",
            return_value=np.array([[0.0, 0.1], [0.1, 0.0]]),
        ) as get_all_distances:
            self.assertEqual(self.structure.get_bad_bond_pairs(), [(0, 1)])

        get_all_distances.assert_called_once_with()

    def test_bad_bond_scan_uses_native_pairs_without_size_limit(self):
        native_scan = MagicMock()
        native_scan.scaled_radii_collision_pairs.return_value = np.array(
            [[0, 1]], dtype=np.int32
        )
        large_structure = Structure(
            np.eye(3) * 100,
            {
                "species": ["H"] * 501,
                "pos": np.arange(1503, dtype=np.float32).reshape(501, 3),
            },
            [
                {"name": "species", "type": "S", "count": 1},
                {"name": "pos", "type": "R", "count": 3},
            ],
            {},
        )

        with patch.object(structure_module, "_native_audit", native_scan), patch.object(
            large_structure, "get_all_distances"
        ) as get_all_distances:
            pairs = large_structure.get_bad_bond_pairs(max_atoms=500)

        self.assertEqual(pairs, [(0, 1)])
        native_scan.scaled_radii_collision_pairs.assert_called_once()
        get_all_distances.assert_not_called()

    def test_lattice_operations(self):
        new_lattice = np.array([[2, 0, 0], [0, 2, 0], [0, 0, 2]], dtype=np.float32)
        new_structure = self.structure.set_lattice(new_lattice)
        self.assertEqual(new_structure.lattice.dtype, np.float32)
        self.assertEqual(new_structure.positions.dtype, np.float32)
        np.testing.assert_array_equal(new_structure.lattice, new_lattice)
        np.testing.assert_allclose(
            new_structure.positions,
            np.array([[0, 0, 0], [1, 1, 1]], dtype=np.float32),
        )

    def test_virial_calculation(self):
        expected_virial = np.zeros(6, dtype=np.float32)
        np.testing.assert_array_equal(self.structure.nep_virial, expected_virial)

    def test_xyz_io(self):
        test_file = "test.xyz"
        with open(test_file, "w", encoding="utf8") as f:
            self.structure.write(f)

        read_structure = Structure.read_xyz(test_file)
        self.assertEqual(len(read_structure), 2)
        self.assertEqual(read_structure.num_atoms, 2)
        self.assertEqual(read_structure.positions.dtype, np.float32)
        self.assertEqual(read_structure.forces.dtype, np.float32)
        np.testing.assert_array_equal(read_structure.lattice, self.lattice)
        np.testing.assert_array_equal(read_structure.positions, self.structure_info["pos"])
        np.testing.assert_array_equal(read_structure.elements, self.structure_info["species"])

        import os

        os.remove(test_file)

    def test_xyz_energy_roundtrip_preserves_float64_precision(self):
        test_file = "test_precision.xyz"
        Config.set("nep", "data_precision", DataPrecision.FLOAT64)
        precise_energy = 1.1234567890123457
        precise_original = 9.876543210987654
        precise_lattice = np.array(
            [
                [1.1234567890123457, 0.0, 0.0],
                [0.0, 2.2345678901234567, 0.0],
                [0.0, 0.0, 3.345678901234567],
            ],
            dtype=np.float64,
        )
        precise_positions = np.array(
            [[0.12345678901234567, 0.0, 0.0], [0.5, 0.5000000000000001, 0.5]],
            dtype=np.float64,
        )
        precise_forces = np.array(
            [[0.1111111111111111, 0.2222222222222222, 0.3333333333333333],
             [-0.4444444444444444, -0.5555555555555556, -0.6666666666666666]],
            dtype=np.float64,
        )
        precise_virial = np.array(
            [1.1234567890123457, 0.0, 0.0, 0.0, 2.2345678901234567, 0.0, 0.0, 0.0, 3.345678901234567],
            dtype=np.float64,
        )
        structure = Structure(
            precise_lattice,
            {
                "species": ["H", "O"],
                "pos": precise_positions,
                "forces": precise_forces,
            },
            self.properties,
            {
                "energy": precise_energy,
                "energy_original": precise_original,
                "virial": precise_virial,
            },
        )

        with open(test_file, "w", encoding="utf8") as f:
            structure.write(f, atomic_float_digits=17)

        read_structure = Structure.read_xyz(test_file)
        self.assertEqual(read_structure.lattice.dtype, np.float64)
        self.assertEqual(read_structure.positions.dtype, np.float64)
        self.assertEqual(read_structure.forces.dtype, np.float64)
        self.assertEqual(read_structure.virial.dtype, np.float64)
        np.testing.assert_allclose(read_structure.lattice, precise_lattice, rtol=0.0, atol=1e-15)
        np.testing.assert_allclose(read_structure.positions, precise_positions, rtol=0.0, atol=1e-15)
        np.testing.assert_allclose(read_structure.forces, precise_forces, rtol=0.0, atol=1e-15)
        np.testing.assert_allclose(read_structure.virial, precise_virial, rtol=0.0, atol=1e-15)
        self.assertAlmostEqual(read_structure.energy, precise_energy, places=15)
        self.assertAlmostEqual(read_structure.additional_fields["energy_original"], precise_original, places=15)

        import os

        os.remove(test_file)

    def test_xyz_escaped_json_metadata_roundtrip_preserves_following_fields(self):
        xyz = r'''1
Lattice="3 0 0 0 3 0 0 0 3" Properties=species:S:1:pos:R:3 rss_composition="_JSON {\"B\": 0.6, \"N\": 0.4}" prerelax_energy=-4.5 stress="1 0 0 0 1 0 0 0 1" energy=-10.25 pbc="T T T"
B 0 0 0
'''

        structure = Structure.parse_xyz(xyz)

        self.assertEqual(structure.additional_fields["rss_composition"], '_JSON {"B": 0.6, "N": 0.4}')
        self.assertEqual(structure.additional_fields["prerelax_energy"], -4.5)
        self.assertEqual(structure.energy, -10.25)
        np.testing.assert_array_equal(structure.additional_fields["stress"], np.eye(3).reshape(-1))
        self.assertEqual(structure.additional_fields["pbc"], "T T T")

        handle = StringIO()
        structure.write(handle)
        written = handle.getvalue()
        self.assertIn(r'rss_composition="_JSON {\"B\": 0.6, \"N\": 0.4}"', written.splitlines()[1])

        reparsed = Structure.parse_xyz(written)
        self.assertEqual(reparsed.additional_fields["rss_composition"], structure.additional_fields["rss_composition"])
        self.assertEqual(reparsed.energy, structure.energy)
        np.testing.assert_array_equal(reparsed.additional_fields["stress"], structure.additional_fields["stress"])

    def test_atomic_extxyz_write_preserves_existing_target_on_failure(self):
        class BrokenStructure:
            def write(self, handle, **_kwargs):
                handle.write("partial replacement")
                raise RuntimeError("injected write failure")

        with tempfile.TemporaryDirectory() as tmp_dir:
            target = Path(tmp_dir) / "existing.xyz"
            target.write_text("trusted original", encoding="utf8")

            with self.assertRaisesRegex(RuntimeError, "injected write failure"):
                write_structures_extxyz_atomic(target, [BrokenStructure()])

            self.assertEqual(target.read_text(encoding="utf8"), "trusted original")
            self.assertEqual(list(target.parent.glob(f".{target.name}.*.tmp")), [])

    def test_xyz_export_digits_only_affect_atomic_float_fields(self):
        Config.set("nep", "data_precision", DataPrecision.FLOAT64)
        Config.set("io", "export_significant_digits", 8)
        precise_lattice = np.array(
            [
                [1.1234567890123457, 0.0, 0.0],
                [0.0, 2.2345678901234567, 0.0],
                [0.0, 0.0, 3.345678901234567],
            ],
            dtype=np.float64,
        )
        precise_positions = np.array(
            [[0.12345678901234567, 0.0, 0.0], [0.5, 0.5000000000000001, 0.5]],
            dtype=np.float64,
        )
        precise_forces = np.array(
            [[0.1111111111111111, 0.2222222222222222, 0.3333333333333333],
             [-0.4444444444444444, -0.5555555555555556, -0.6666666666666666]],
            dtype=np.float64,
        )
        precise_virial = np.array(
            [1.1234567890123457, 0.0, 0.0, 0.0, 2.2345678901234567, 0.0, 0.0, 0.0, 3.345678901234567],
            dtype=np.float64,
        )
        structure = Structure(
            precise_lattice,
            {
                "species": ["H", "O"],
                "pos": precise_positions,
                "forces": precise_forces,
            },
            self.properties,
            {
                "energy": 1.1234567890123457,
                "virial": precise_virial,
            },
        )

        handle = StringIO()
        structure.write(handle)
        lines = handle.getvalue().splitlines()

        self.assertIn('Lattice="1.1234567890123457', lines[1])
        self.assertIn('virial="1.1234567890123457', lines[1])
        self.assertIn("energy=1.1234567890123457", lines[1])
        self.assertEqual(lines[2], "H 0.12345679 0 0 0.11111111 0.22222222 0.33333333")
        self.assertEqual(lines[3], "O 0.5 0.5 0.5 -0.44444444 -0.55555556 -0.66666667")

    def test_xyz_logical_fields_preserve_false_and_true_in_both_readers(self):
        text = """2
Lattice="2 0 0 0 2 0 0 0 2" Properties=species:S:1:pos:R:3:mask:L:1 pbc="T T T"
H 0 0 0 F
He 1 1 1 T
"""
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "logical.extxyz"
            path.write_text(text, encoding="utf-8")

            with patch.dict(os.environ, {"NEPKIT_DISABLE_FASTXYZ": "1"}):
                python_result = Structure.read_multiple_fast(str(path))
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("NEPKIT_DISABLE_FASTXYZ", None)
                native_result = Structure.read_multiple_fast(str(path))

        np.testing.assert_array_equal(
            python_result[0].atomic_properties["mask"],
            np.array([False, True]),
        )
        np.testing.assert_array_equal(
            native_result[0].atomic_properties["mask"],
            np.array([False, True]),
        )

    def test_xyz_reader_accepts_blank_crlf_lines_between_and_after_frames(self):
        frame = b'1\r\nLattice="2 0 0 0 2 0 0 0 2" Properties=species:S:1:pos:R:3\r\nH 0 0 0\r\n'
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "windows.xyz"
            path.write_bytes((frame + b"\r\n") * 2)
            self.assertEqual(len(Structure.read_multiple_fast(str(path))), 2)

    def test_xyz_readers_reject_truncated_and_malformed_atom_rows(self):
        damaged_frames = (
            """2
Lattice="2 0 0 0 2 0 0 0 2" Properties=species:S:1:pos:R:3 pbc="T T T"
H 0 0 0
""",
            """1
Lattice="2 0 0 0 2 0 0 0 2" Properties=species:S:1:pos:R:3:force:R:3 pbc="T T T"
H 0 0 0 1 2
""",
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            for index, text in enumerate(damaged_frames):
                path = Path(tmp_dir) / f"damaged-{index}.extxyz"
                path.write_text(text, encoding="utf-8")
                with patch.dict(os.environ, {"NEPKIT_DISABLE_FASTXYZ": "1"}):
                    with self.assertRaises(ValueError):
                        Structure.read_multiple_fast(str(path))
                with patch.dict(os.environ, {}, clear=False):
                    os.environ.pop("NEPKIT_DISABLE_FASTXYZ", None)
                    with self.assertRaises(ValueError):
                        Structure.read_multiple_fast(str(path))

    def test_xyz_reader_rejects_invalid_element_pbc_and_periodic_cell(self):
        invalid_frames = (
            """1
Lattice="2 0 0 0 2 0 0 0 2" Properties=species:S:1:pos:R:3 pbc="T T T"
Qq 0 0 0
""",
            """1
Lattice="2 0 0 0 2 0 0 0 2" Properties=species:S:1:pos:R:3 pbc="maybe"
H 0 0 0
""",
            """1
Lattice="0 0 0 0 0 0 0 0 0" Properties=species:S:1:pos:R:3 pbc="T T T"
H 0 0 0
""",
        )
        for text in invalid_frames:
            with self.assertRaises(ValueError):
                Structure.parse_xyz(text)

    def test_xyz_missing_pbc_defaults_to_nep_periodic_contract(self):
        structure = Structure.parse_xyz(
            """1
Lattice="2 0 0 0 2 0 0 0 2" Properties=species:S:1:pos:R:3
H 0 0 0
"""
        )

        self.assertEqual(structure.additional_fields["pbc"], "T T T")

    def test_fast_structure_iterator_and_pre_canceled_import(self):
        text = """1
Lattice="2 0 0 0 2 0 0 0 2" Properties=species:S:1:pos:R:3 pbc="T T T"
H 0 0 0
"""
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "one.extxyz"
            path.write_text(text, encoding="utf-8")
            with patch.dict(os.environ, {"NEPKIT_DISABLE_FASTXYZ": "1"}):
                self.assertEqual(len(list(FastStructure.iter_read_multiple(str(path)))), 1)

            cancel_event = threading.Event()
            cancel_event.set()
            self.assertEqual(
                Structure.read_multiple_fast(str(path), cancel_event=cancel_event),
                [],
            )

    def test_xyz2npy(self):
        save_npy_structure("./npy", [self.structure])
        read_structure = load_npy_structure("./npy")[0]
        self.assertEqual(read_structure.lattice.dtype, np.float32)
        self.assertEqual(read_structure.positions.dtype, np.float32)
        self.assertEqual(read_structure.forces.dtype, np.float32)
        self.assertEqual(read_structure.virial.dtype, np.float32)
        np.testing.assert_array_equal(read_structure.lattice, self.lattice)
        np.testing.assert_array_equal(read_structure.positions, self.structure_info["pos"])
        np.testing.assert_array_equal(read_structure.elements, self.structure_info["species"])
        self.assertEqual(np.load("./npy/HO/set.000/box.npy").dtype, np.float32)
        self.assertEqual(np.load("./npy/HO/set.000/coord.npy").dtype, np.float32)
        self.assertEqual(np.load("./npy/HO/set.000/force.npy").dtype, np.float32)
        self.assertFalse(Path("./npy/HO/set.000/forces.npy").exists())
        self.assertEqual(np.load("./npy/HO/set.000/virial.npy").dtype, np.float32)
        self.assertEqual(np.load("./npy/HO/set.000/energy.npy").dtype, np.float32)

        import shutil

        shutil.rmtree("./npy")

    def test_xyz2npy_uses_float64_when_enabled(self):
        Config.set("nep", "data_precision", DataPrecision.FLOAT64)
        structure = Structure(self.lattice, self.structure_info, self.properties, self.additional_fields)
        structure.energy = -57.4834372943210923
        save_npy_structure("./npy64", [structure])
        read_structure = load_npy_structure("./npy64")[0]
        self.assertEqual(read_structure.energy.hex(), structure.energy.hex())
        self.assertEqual(read_structure.lattice.dtype, np.float64)
        self.assertEqual(read_structure.positions.dtype, np.float64)
        self.assertEqual(read_structure.forces.dtype, np.float64)
        self.assertEqual(read_structure.virial.dtype, np.float64)
        self.assertEqual(np.load("./npy64/HO/set.000/box.npy").dtype, np.float64)
        self.assertEqual(np.load("./npy64/HO/set.000/coord.npy").dtype, np.float64)
        self.assertEqual(np.load("./npy64/HO/set.000/force.npy").dtype, np.float64)
        self.assertFalse(Path("./npy64/HO/set.000/forces.npy").exists())
        self.assertEqual(np.load("./npy64/HO/set.000/virial.npy").dtype, np.float64)
        self.assertEqual(np.load("./npy64/HO/set.000/energy.npy").dtype, np.float64)

        import shutil

        shutil.rmtree("./npy64")

    def test_gpumd_xyz_and_deepmd_npy_use_transposed_virials(self):
        gpumd = np.arange(1.0, 10.0)
        expected = [[1, 4, 7, 2, 5, 8, 3, 6, 9]]
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            xyz = root / "train.xyz"
            xyz.write_text(
                '1\nLattice="3 0 0 0 3 0 0 0 3" energy=-1 '
                'virial="1    2 3 4 5 6 7 8 9" '
                'Properties=species:S:1:pos:R:3:force:R:3\n'
                'Fe 0 0 0 1 2 3\n'
            )
            structure = Structure.read_multiple(str(xyz))[0]
            for layout in ("standard", "mixed"):
                with self.subTest(layout=layout):
                    dataset = root / layout
                    save_npy_structure(dataset, [structure], format=layout)
                    stored = np.load(next(dataset.glob("*/set.000/virial.npy")))
                    np.testing.assert_array_equal(stored, expected)
                    np.testing.assert_array_equal(structure.virial, gpumd)
                    restored = load_npy_structure(dataset)[0]
                    np.testing.assert_array_equal(restored.virial, gpumd)
                    output = root / f"{layout}.xyz"
                    write_structures_extxyz_atomic(output, [restored])
                    np.testing.assert_array_equal(
                        Structure.read_multiple(str(output))[0].virial, gpumd
                    )

    @patch("NepTrainKit.core.structure.Config.getboolean", return_value=True)
    def test_deepmd_roundtrip_preserves_pbc_dtypes_metadata_and_alignment(
        self,
        _preserve_subfolders,
    ):
        properties = [
            {"name": "species", "type": "S", "count": 1},
            {"name": "pos", "type": "R", "count": 3},
            {"name": "forces", "type": "R", "count": 3},
            {"name": "magmom", "type": "R", "count": 1},
            {"name": "group", "type": "I", "count": 1},
            {"name": "mask", "type": "L", "count": 1},
            {"name": "sublattice", "type": "S", "count": 1},
        ]
        structure = Structure(
            np.eye(3) * 4,
            {
                "species": ["O", "H"],
                "pos": np.array([[2.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
                "forces": np.array([[20.0, 0.0, 0.0], [10.0, 0.0, 0.0]]),
                "magmom": np.array([2.0, 1.0]),
                "group": np.array([20, 10], dtype=np.int32),
                "mask": np.array([False, True]),
                "sublattice": np.array(["B", "A"]),
            },
            properties,
            {
                "Config_type": "phase/nonperiodic",
                "pbc": "F F F",
                "energy": -2.5,
                "virial": np.arange(9, dtype=float),
            },
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir) / "deepmd"
            save_npy_structure(root, [structure], type_map=["H", "O"])
            self.assertTrue((root / "phase" / "nonperiodic" / "nopbc").is_file())
            loaded = load_npy_structure(root)

        self.assertEqual(len(loaded), 1)
        restored = loaded[0]
        self.assertEqual(restored.tag, "phase/nonperiodic")
        self.assertEqual(restored.additional_fields["pbc"], "F F F")
        self.assertEqual(restored.elements.tolist(), ["H", "O"])
        np.testing.assert_allclose(restored.positions[:, 0], [1.0, 2.0])
        np.testing.assert_allclose(restored.forces[:, 0], [10.0, 20.0])
        np.testing.assert_allclose(restored.atomic_properties["magmom"], [1.0, 2.0])
        np.testing.assert_array_equal(restored.atomic_properties["group"], [10, 20])
        np.testing.assert_array_equal(restored.atomic_properties["mask"], [True, False])
        np.testing.assert_array_equal(restored.atomic_properties["sublattice"], ["A", "B"])
        self.assertEqual(restored.atomic_properties["group"].dtype, np.int32)
        self.assertEqual(restored.atomic_properties["mask"].dtype, np.bool_)
        self.assertEqual(restored.atomic_properties["sublattice"].dtype.kind, "U")
        property_types = {prop["name"]: prop["type"] for prop in restored.properties}
        self.assertEqual(property_types["group"], "I")
        self.assertEqual(property_types["mask"], "L")
        self.assertEqual(property_types["sublattice"], "S")
        self.assertAlmostEqual(restored.energy, -2.5)
        np.testing.assert_allclose(restored.virial, np.arange(9, dtype=float))

    def test_deepmd_single_atom_energy_remains_a_frame_label(self):
        structure = Structure(
            np.eye(3),
            {"species": ["H"], "pos": np.zeros((1, 3))},
            [
                {"name": "species", "type": "S", "count": 1},
                {"name": "pos", "type": "R", "count": 3},
            ],
            {"Config_type": "single", "pbc": "T T T", "energy": -1.25},
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir) / "deepmd"
            save_npy_structure(root, [structure])
            restored = load_npy_structure(root)[0]

        self.assertAlmostEqual(restored.energy, -1.25)
        self.assertNotIn("energy", restored.atomic_properties)

    def test_deepmd_vector_layouts_preserve_frame_atom_and_component_order(self):
        vectors = np.array([
            [[1000 * frame + 10 * atom + component for component in range(3)]
             for atom in range(16)]
            for frame in range(4)
        ], dtype=np.float64)
        atom_types = np.arange(16) % 2
        real_types = np.tile(atom_types, (4, 1))
        real_types[0, 1] = -1
        real_types[1, 14] = -1
        real_types[2, 3] = -1
        real_types[3, 12] = -1
        fields = {"coord": vectors, "force": -vectors,
                  "spin": vectors + 100, "force_mag": -vectors - 100}

        for layout in ("flat", "C", "F"):
            for mixed in (False, True):
                with self.subTest(layout=layout, mixed=mixed), tempfile.TemporaryDirectory() as tmp_dir:
                    root = Path(tmp_dir)
                    np.savetxt(root / "type.raw", atom_types, fmt="%d")
                    (root / "type_map.raw").write_text("Fe\nRh\n", encoding="utf8")
                    for set_index in range(2):
                        set_dir = root / f"set.{set_index:03d}"
                        set_dir.mkdir()
                        frames = slice(2 * set_index, 2 * set_index + 2)
                        np.save(set_dir / "box.npy", np.tile(np.eye(3).reshape(1, 9), (2, 1)))
                        np.save(set_dir / "energy.npy", np.arange(4, dtype=float)[frames])
                        if mixed:
                            np.save(set_dir / "real_atom_types.npy", real_types[frames])
                        for key, values in fields.items():
                            data = values[frames]
                            # Also exercise concatenation of flat and 3D sets.
                            if layout == "flat" or set_index == 1:
                                data = data.reshape(2, 48)
                            else:
                                data = np.array(data, order=layout)
                            np.save(set_dir / f"{key}.npy", data)

                    loaded = load_npy_structure(root)

                    self.assertEqual(len(loaded), 4)
                    for frame, structure in enumerate(loaded):
                        mask = real_types[frame] >= 0 if mixed else np.ones(16, dtype=bool)
                        np.testing.assert_array_equal(
                            structure.elements, np.array(["Fe", "Rh"])[atom_types[mask]]
                        )
                        for key, values in fields.items():
                            name = "pos" if key == "coord" else key
                            np.testing.assert_array_equal(
                                structure.atomic_properties[name], values[frame][mask]
                            )
                            prop = next(p for p in structure.properties if p["name"] == name)
                            self.assertEqual(prop["count"], 3)
                        self.assertEqual(structure.energy, float(frame))

    def test_standard_deepmd_grouping_handles_mixed_formula_config_type_explicitly(self):
        properties = [
            {"name": "species", "type": "S", "count": 1},
            {"name": "pos", "type": "R", "count": 3},
        ]

        def frame(species):
            return Structure(
                np.eye(3),
                {"species": species, "pos": np.zeros((len(species), 3))},
                properties,
                {"Config_type": "shared", "pbc": "T T T"},
            )

        structures = [frame(["H", "H", "O"]), frame(["H", "O", "O"])]
        with tempfile.TemporaryDirectory() as tmp_dir:
            by_config = Path(tmp_dir) / "by_config"
            with self.assertRaisesRegex(ValueError, "must share atom types"):
                save_npy_structure(
                    by_config,
                    structures,
                    type_map=["H", "O"],
                    group_by_config_type=True,
                )
            self.assertFalse(by_config.exists())

            by_formula = Path(tmp_dir) / "by_formula"
            save_npy_structure(
                by_formula,
                structures,
                type_map=["H", "O"],
                group_by_config_type=False,
            )
            self.assertTrue((by_formula / "H2O" / "type.raw").is_file())
            self.assertTrue((by_formula / "HO2" / "type.raw").is_file())
            self.assertEqual(len(load_npy_structure(by_formula)), 2)

    def test_mixed_deepmd_roundtrip_is_readable_by_dpdata(self):
        properties = [
            {"name": "species", "type": "S", "count": 1},
            {"name": "pos", "type": "R", "count": 3},
            {"name": "forces", "type": "R", "count": 3},
        ]

        def frame(species, offset):
            natoms = len(species)
            positions = np.arange(natoms * 3, dtype=float).reshape(natoms, 3) + offset
            forces = positions + 100.0
            return Structure(
                np.eye(3) * 5,
                {"species": species, "pos": positions, "forces": forces},
                properties,
                {
                    "Config_type": "shared",
                    "pbc": "T T T",
                    "energy": -float(offset + 1),
                    "virial": np.arange(6, dtype=float) + offset,
                },
            )

        structures = [
            frame(["O", "H", "H"], 0.0),
            frame(["H", "O", "O"], 20.0),
        ]
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir) / "mixed"
            save_npy_structure(
                root,
                structures,
                type_map=["H", "O"],
                format="mixed",
                group_by_config_type=True,
            )

            system_dir = root / "3"
            np.testing.assert_array_equal(
                np.loadtxt(system_dir / "type.raw", dtype=int, ndmin=1),
                np.zeros(3, dtype=int),
            )
            np.testing.assert_array_equal(
                np.load(system_dir / "set.000" / "real_atom_types.npy"),
                [[1, 0, 0], [0, 1, 1]],
            )
            self.assertTrue((system_dir / "set.000" / "force.npy").is_file())
            self.assertEqual(
                np.load(system_dir / "set.000" / "virial.npy").shape,
                (2, 9),
            )
            self.assertFalse((system_dir / "set.000" / "forces.npy").exists())

            restored = load_npy_structure(root)
            self.assertEqual([item.elements.tolist() for item in restored], [
                ["O", "H", "H"],
                ["H", "O", "O"],
            ])
            for expected, actual in zip(structures, restored):
                np.testing.assert_allclose(actual.positions, expected.positions)
                np.testing.assert_allclose(
                    actual.atomic_properties["force"], expected.forces
                )

            oracle = dpdata.MultiSystems().load_systems_from_file(
                str(root), fmt="deepmd/npy/mixed"
            )
            self.assertEqual(len(oracle), 2)
            self.assertEqual(
                sorted(system.formula for system in oracle),
                ["H1O2", "H2O1"],
            )

    def test_mixed_deepmd_splits_systems_by_atom_count(self):
        properties = [
            {"name": "species", "type": "S", "count": 1},
            {"name": "pos", "type": "R", "count": 3},
        ]
        structures = [
            Structure(
                np.eye(3),
                {"species": ["H", "O"], "pos": np.zeros((2, 3))},
                properties,
                {"Config_type": "same", "pbc": "T T T"},
            ),
            Structure(
                np.eye(3),
                {"species": ["H", "H", "O"], "pos": np.zeros((3, 3))},
                properties,
                {"Config_type": "same", "pbc": "T T T"},
            ),
        ]
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir) / "mixed"
            save_npy_structure(root, structures, format="mixed")
            self.assertEqual(
                sorted(path.parent.name for path in root.glob("*/type.raw")),
                ["2", "3"],
            )

    def test_mixed_deepmd_padding_merges_atom_counts_and_roundtrips_virtual_atoms(self):
        properties = [
            {"name": "species", "type": "S", "count": 1},
            {"name": "pos", "type": "R", "count": 3},
            {"name": "forces", "type": "R", "count": 3},
        ]
        structures = []
        for species in (["H", "O"], ["H", "H", "O"]):
            natoms = len(species)
            structures.append(
                Structure(
                    np.eye(3),
                    {
                        "species": species,
                        "pos": np.arange(natoms * 3, dtype=float).reshape(natoms, 3),
                        "forces": -np.arange(natoms * 3, dtype=float).reshape(natoms, 3),
                    },
                    properties,
                    {"Config_type": "same", "pbc": "T T T"},
                )
            )

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir) / "mixed"
            save_npy_structure(
                root,
                structures,
                format="mixed",
                mixed_atom_numb_pad=4,
            )

            self.assertEqual(
                [path.parent.name for path in root.glob("*/type.raw")],
                ["4"],
            )
            real_types = np.load(root / "4" / "set.000" / "real_atom_types.npy")
            self.assertEqual(real_types.tolist(), [[0, 1, -1, -1], [0, 0, 1, -1]])

            loaded = load_npy_structure(root)
            self.assertEqual([len(item) for item in loaded], [2, 3])
            for actual, expected in zip(loaded, structures):
                np.testing.assert_allclose(actual.atomic_properties["pos"], expected.positions)
                np.testing.assert_allclose(
                    actual.atomic_properties["force"],
                    expected.atomic_properties["forces"],
                )

            oracle = dpdata.MultiSystems().load_systems_from_file(
                str(root), fmt="deepmd/npy/mixed", labeled=False
            )
            self.assertEqual(sorted(system.get_nframes() for system in oracle), [1, 1])
            self.assertEqual(sorted(sum(system["atom_numbs"]) for system in oracle), [2, 3])

    def test_deepmd_import_fails_closed_for_missing_species_or_required_arrays(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir) / "missing_species"
            set_dir = root / "set.000"
            set_dir.mkdir(parents=True)
            (root / "type.raw").write_text("0\n", encoding="utf8")
            np.save(set_dir / "box.npy", np.eye(3).reshape(1, 9))
            np.save(set_dir / "coord.npy", np.zeros((1, 3)))

            with self.assertRaisesRegex(ValueError, "missing type_map.raw"):
                load_npy_structure(root)

            (root / "type_map.raw").write_text("H\n", encoding="utf8")
            (set_dir / "box.npy").unlink()
            with self.assertRaisesRegex(ValueError, "missing required arrays: box.npy"):
                load_npy_structure(root)

    def test_deepmd_import_rejects_frame_and_atom_count_mismatches(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir) / "mismatched"
            set_dir = root / "set.000"
            set_dir.mkdir(parents=True)
            (root / "type.raw").write_text("0\n1\n", encoding="utf8")
            (root / "type_map.raw").write_text("H\nO\n", encoding="utf8")
            np.save(set_dir / "box.npy", np.tile(np.eye(3).reshape(1, 9), (2, 1)))
            np.save(set_dir / "coord.npy", np.zeros((1, 6)))

            with self.assertRaisesRegex(ValueError, "inconsistent frame counts"):
                load_npy_structure(root)

            np.save(set_dir / "box.npy", np.eye(3).reshape(1, 9))
            np.save(set_dir / "coord.npy", np.zeros((1, 3)))
            with self.assertRaisesRegex(ValueError, "type.raw declares 2 atoms"):
                load_npy_structure(root)

    @patch("NepTrainKit.core.structure.Config.getboolean", return_value=True)
    def test_deepmd_export_fails_closed_for_unrepresentable_pbc_and_mixed_contracts(
        self,
        _preserve_subfolders,
    ):
        base = Structure(
            np.eye(3),
            {"species": ["H"], "pos": np.zeros((1, 3))},
            [
                {"name": "species", "type": "S", "count": 1},
                {"name": "pos", "type": "R", "count": 3},
            ],
            {"Config_type": "same", "pbc": "T T F"},
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            target = Path(tmp_dir) / "partial"
            with self.assertRaisesRegex(ValueError, "partial PBC"):
                save_npy_structure(target, [base])
            self.assertFalse(target.exists())

            periodic = Structure(
                np.eye(3),
                {"species": ["H"], "pos": np.zeros((1, 3))},
                base.properties,
                {"Config_type": "same", "pbc": "T T T"},
            )
            nonperiodic = Structure(
                np.eye(3),
                {"species": ["H"], "pos": np.zeros((1, 3))},
                base.properties,
                {"Config_type": "same", "pbc": "F F F"},
            )
            target = Path(tmp_dir) / "mixed"
            with self.assertRaisesRegex(ValueError, "must share"):
                save_npy_structure(target, [periodic, nonperiodic])
            self.assertFalse(target.exists())

            different_species = Structure(
                np.eye(3),
                {"species": ["He"], "pos": np.zeros((1, 3))},
                base.properties,
                {"Config_type": "same", "pbc": "T T T"},
            )
            target = Path(tmp_dir) / "composition"
            with self.assertRaisesRegex(ValueError, "must share"):
                save_npy_structure(target, [periodic, different_species])
            self.assertFalse(target.exists())

    def test_deepmd_export_requires_explicit_pbc(self):
        structure = Structure(
            np.eye(3),
            {"species": ["H"], "pos": np.zeros((1, 3))},
            [
                {"name": "species", "type": "S", "count": 1},
                {"name": "pos", "type": "R", "count": 3},
            ],
            {"Config_type": "missing-pbc"},
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            target = Path(tmp_dir) / "deepmd"
            with self.assertRaisesRegex(ValueError, "explicit PBC"):
                save_npy_structure(target, [structure])
            self.assertFalse(target.exists())

    def test_deepmd_export_io_failure_preserves_existing_directory(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            parent = Path(tmp_dir)
            target = parent / "deepmd"
            target.mkdir()
            sentinel = target / "existing.txt"
            sentinel.write_text("previous dataset", encoding="utf8")
            real_save = np.save
            call_count = 0

            def fail_on_third_array(path, array, *args, **kwargs):
                nonlocal call_count
                call_count += 1
                if call_count == 3:
                    raise OSError("simulated disk failure")
                return real_save(path, array, *args, **kwargs)

            with patch.object(structure_module.np, "save", side_effect=fail_on_third_array):
                with self.assertRaisesRegex(OSError, "simulated disk failure"):
                    save_npy_structure(target, [self.structure])

            self.assertEqual(sentinel.read_text(encoding="utf8"), "previous dataset")
            self.assertEqual([item.name for item in parent.iterdir()], ["deepmd"])

    def test_deepmd_export_success_replaces_existing_directory(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            target = Path(tmp_dir) / "deepmd"
            target.mkdir()
            (target / "stale.txt").write_text("old", encoding="utf8")

            save_npy_structure(target, [self.structure])

            self.assertFalse((target / "stale.txt").exists())
            restored = load_npy_structure(target)
            self.assertEqual(len(restored), 1)
            np.testing.assert_allclose(restored[0].positions, self.structure.positions)

    def test_standard_deepmd_maps_forces_and_mforce_consistently_with_mixed(self):
        properties = [
            {"name": "species", "type": "S", "count": 1},
            {"name": "pos", "type": "R", "count": 3},
            {"name": "forces", "type": "R", "count": 3},
            {"name": "mforce", "type": "R", "count": 3},
        ]
        forces = np.array([[0.1, 0.2, 0.3], [-0.1, -0.2, -0.3]], dtype=np.float32)
        mforce = np.array([[0.4, 0.5, 0.6], [-0.4, -0.5, -0.6]], dtype=np.float32)
        structure = Structure(
            np.eye(3) * 4.0,
            {
                "species": ["Fe", "Fe"],
                "pos": np.array([[0.0, 0.0, 0.0], [2.0, 2.0, 2.0]], dtype=np.float32),
                "forces": forces,
                "mforce": mforce,
            },
            properties,
            {"Config_type": "mag", "pbc": "T T T", "energy": -2.0},
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir) / "std_deepmd"
            save_npy_structure(root, [structure], format="standard", group_by_config_type=True)
            set_dir = root / "mag" / "set.000"
            self.assertTrue((set_dir / "force.npy").is_file())
            self.assertTrue((set_dir / "force_mag.npy").is_file())
            self.assertFalse((set_dir / "forces.npy").exists())
            self.assertFalse((set_dir / "mforce.npy").exists())

            restored = load_npy_structure(root)
            self.assertEqual(len(restored), 1)
            np.testing.assert_allclose(restored[0].forces, forces)
            np.testing.assert_allclose(restored[0].atomic_properties["force_mag"], mforce)

            duplicate_alias = Structure(
                np.eye(3) * 4.0,
                {
                    "species": ["Fe", "Fe"],
                    "pos": np.array([[0.0, 0.0, 0.0], [2.0, 2.0, 2.0]], dtype=np.float32),
                    "forces": forces,
                    "force": forces,
                },
                [
                    {"name": "species", "type": "S", "count": 1},
                    {"name": "pos", "type": "R", "count": 3},
                    {"name": "forces", "type": "R", "count": 3},
                    {"name": "force", "type": "R", "count": 3},
                ],
                {"Config_type": "dup", "pbc": "T T T"},
            )
            with self.assertRaisesRegex(ValueError, "duplicate output name 'force'"):
                save_npy_structure(Path(tmp_dir) / "dup_deepmd", [duplicate_alias], format="standard")

    def test_native_fastxyz_float64_preserves_17_digit_lattice_virial_and_stress(self):
        from NepTrainKit._native import _io as native_io

        Config.set("nep", "data_precision", DataPrecision.FLOAT64)
        precise_lattice = np.array(
            [
                [3.1234567890123457, 0.1111111111111111, -0.2222222222222222],
                [0.3333333333333333, 4.2345678901234567, 0.4444444444444444],
                [-0.5555555555555556, 0.6666666666666666, 5.345678901234567],
            ],
            dtype=np.float64,
        )
        precise_virial = np.array(
            [
                1.1234567890123457,
                -0.2345678901234567,
                0.3456789012345678,
                -0.4567890123456789,
                2.567890123456789,
                -0.6789012345678901,
                0.7890123456789012,
                -0.8901234567890123,
                3.9012345678901235,
            ],
            dtype=np.float64,
        )
        precise_stress = np.array(
            [
                -0.12345678901234568,
                0.23456789012345678,
                -0.3456789012345678,
                0.4567890123456789,
                -0.567890123456789,
                0.6789012345678901,
                -0.7890123456789012,
                0.8901234567890123,
                -0.9012345678901234,
            ],
            dtype=np.float64,
        )
        precise_virial_6 = np.array(
            [
                1.1234567890123457,
                2.2345678901234567,
                3.345678901234567,
                -0.4567890123456789,
                0.567890123456789,
                -0.6789012345678901,
            ],
            dtype=np.float64,
        )
        lat_str = " ".join(format(v, ".17g") for v in precise_lattice.reshape(-1))
        vir_str = " ".join(format(v, ".17g") for v in precise_virial)
        str_str = " ".join(format(v, ".17g") for v in precise_stress)
        vir6_str = " ".join(format(v, ".17g") for v in precise_virial_6)
        payload = (
            "2\n"
            f'Lattice="{lat_str}" Properties=species:S:1:pos:R:3 '
            f'virial="{vir_str}" stress="{str_str}" energy=-12.345678901234567 pbc="T T T"\n'
            "Fe 0.12345678901234567 0 0\n"
            "Fe 1.2345678901234567 0.5 0.5\n"
            "2\n"
            f'Lattice="{lat_str}" Properties=species:S:1:pos:R:3 '
            f'virial="{vir6_str}" energy=-11.234567890123456 pbc="T T T"\n'
            "Fe 0 0 0\n"
            "Fe 1 1 1\n"
        )

        raw_frames = native_io.parse_all(
            memoryview(payload.encode("utf-8")), 1, float64=True, species_mode="id"
        )
        self.assertEqual(raw_frames[0]["lattice"].dtype, np.float64)
        self.assertEqual(raw_frames[0]["additional_fields"]["virial"].dtype, np.float64)
        self.assertEqual(raw_frames[0]["additional_fields"]["stress"].dtype, np.float64)
        np.testing.assert_allclose(
            raw_frames[0]["lattice"].reshape(3, 3), precise_lattice, rtol=0.0, atol=1e-15
        )
        np.testing.assert_allclose(
            raw_frames[0]["additional_fields"]["virial"], precise_virial, rtol=0.0, atol=1e-15
        )
        np.testing.assert_allclose(
            raw_frames[0]["additional_fields"]["stress"], precise_stress, rtol=0.0, atol=1e-15
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            xyz_path = Path(tmp_dir) / "precise_f64.xyz"
            xyz_path.write_text(payload, encoding="utf-8")
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("NEPKIT_DISABLE_FASTXYZ", None)
                with patch.object(
                    Structure,
                    "read_multiple",
                    side_effect=AssertionError("native _io parser unexpectedly fell back"),
                ):
                    frames = Structure.read_multiple_fast(str(xyz_path), max_workers=1)

            self.assertEqual(len(frames), 2)
            self.assertEqual(frames[0].lattice.dtype, np.float64)
            self.assertEqual(frames[0].virial.dtype, np.float64)
            self.assertEqual(frames[0].additional_fields["stress"].dtype, np.float64)
            np.testing.assert_allclose(frames[0].lattice, precise_lattice, rtol=0.0, atol=1e-15)
            np.testing.assert_allclose(frames[0].virial, precise_virial, rtol=0.0, atol=1e-15)
            np.testing.assert_allclose(
                frames[0].additional_fields["stress"], precise_stress, rtol=0.0, atol=1e-15
            )
            np.testing.assert_allclose(frames[1].virial, precise_virial_6, rtol=0.0, atol=1e-15)
            np.testing.assert_allclose(
                frames[1].nep_virial, precise_virial_6 / 2.0, rtol=0.0, atol=1e-15
            )

            roundtrip_path = Path(tmp_dir) / "roundtrip_f64.xyz"
            write_structures_extxyz_atomic(roundtrip_path, frames, atomic_float_digits=17)
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("NEPKIT_DISABLE_FASTXYZ", None)
                reparsed = Structure.read_multiple_fast(str(roundtrip_path), max_workers=1)
            np.testing.assert_allclose(reparsed[0].lattice, precise_lattice, rtol=0.0, atol=1e-15)
            np.testing.assert_allclose(reparsed[0].virial, precise_virial, rtol=0.0, atol=1e-15)
            np.testing.assert_allclose(
                reparsed[0].additional_fields["stress"], precise_stress, rtol=0.0, atol=1e-15
            )
            np.testing.assert_allclose(reparsed[1].virial, precise_virial_6, rtol=0.0, atol=1e-15)

    def test_read_multiple_fast_species_mode_is_thread_safe_and_does_not_mutate_environ(self):
        from NepTrainKit._native import _io as native_io

        payload = (
            '2\nLattice="4 0 0 0 4 0 0 0 4" Properties=species:S:1:pos:R:3 pbc="T T T"\n'
            "Fe 0 0 0\n"
            "O 1 1 1\n"
        ) * 5

        raw_id = native_io.parse_all(memoryview(payload.encode("utf-8")), 1, species_mode="id")
        raw_str = native_io.parse_all(memoryview(payload.encode("utf-8")), 1, species_mode="str")
        self.assertIn("species_id", raw_id[0]["atomic_properties"])
        self.assertNotIn("species", raw_id[0]["atomic_properties"])
        self.assertEqual(raw_id[0]["additional_fields"]["type_map"], ["Fe", "O"])
        self.assertIn("species", raw_str[0]["atomic_properties"])
        self.assertNotIn("species_id", raw_str[0]["atomic_properties"])

        with tempfile.TemporaryDirectory() as tmp_dir:
            xyz_path = Path(tmp_dir) / "concurrent.xyz"
            xyz_path.write_text(payload, encoding="utf-8")

            prev_mode = os.environ.pop("NEPKIT_FASTXYZ_SPECIES_MODE", None)
            prev_disable = os.environ.pop("NEPKIT_DISABLE_FASTXYZ", None)
            observed_env_present = False
            errors: list[BaseException] = []

            def worker():
                nonlocal observed_env_present
                try:
                    for _ in range(10):
                        if "NEPKIT_FASTXYZ_SPECIES_MODE" in os.environ:
                            observed_env_present = True
                        frames = Structure.read_multiple_fast(str(xyz_path), max_workers=1)
                        assert len(frames) == 5
                        assert "species_id" in frames[0].atomic_properties
                        assert frames[0].elements.tolist() == ["Fe", "O"]
                        if "NEPKIT_FASTXYZ_SPECIES_MODE" in os.environ:
                            observed_env_present = True
                except BaseException as exc:  # pragma: no cover - surfaced below
                    errors.append(exc)

            try:
                threads = [threading.Thread(target=worker) for _ in range(6)]
                for thread in threads:
                    thread.start()
                for thread in threads:
                    thread.join()
            finally:
                if prev_mode is not None:
                    os.environ["NEPKIT_FASTXYZ_SPECIES_MODE"] = prev_mode
                if prev_disable is not None:
                    os.environ["NEPKIT_DISABLE_FASTXYZ"] = prev_disable

            self.assertEqual(errors, [])
            self.assertFalse(observed_env_present)
            self.assertNotIn("NEPKIT_FASTXYZ_SPECIES_MODE", os.environ)

    def test_fast_structure_iter_read_multiple_supports_cancel_event_and_kwargs(self):
        payload = (
            '1\nLattice="3 0 0 0 3 0 0 0 3" Properties=species:S:1:pos:R:3 pbc="T T T"\n'
            "Fe 0 0 0\n"
        ) * 3
        with tempfile.TemporaryDirectory() as tmp_dir:
            xyz_path = Path(tmp_dir) / "three.extxyz"
            xyz_path.write_text(payload, encoding="utf-8")

            pre_canceled = threading.Event()
            pre_canceled.set()
            self.assertEqual(
                list(FastStructure.iter_read_multiple(str(xyz_path), cancel_event=pre_canceled)),
                [],
            )
            self.assertEqual(
                list(FastStructure.iter_read_multiple(str(xyz_path), pre_canceled)),
                [],
            )

            mid_cancel = threading.Event()
            seen = []
            for frame in FastStructure.iter_read_multiple(
                str(xyz_path), cancel_event=mid_cancel, max_workers=1
            ):
                seen.append(frame)
                mid_cancel.set()
            self.assertEqual(len(seen), 1)

    def test_get_bond_pairs_pbc_aware_and_nonperiodic_fallback(self):
        props = [
            {"name": "species", "type": "S", "count": 1},
            {"name": "pos", "type": "R", "count": 3},
        ]
        # Periodic 3D cell: two H atoms 0.6 A apart across the x periodic boundary (9.4 A direct).
        periodic_h2 = Structure(
            np.diag([10.0, 10.0, 10.0]),
            {"species": ["H", "H"], "pos": np.array([[0.1, 5.0, 5.0], [9.5, 5.0, 5.0]])},
            props,
            {"pbc": "T T T"},
        )
        self.assertEqual(periodic_h2.get_bond_pairs(), [(0, 1)])
        with patch.object(structure_module, "_native_audit", None):
            self.assertEqual(periodic_h2.get_bond_pairs(), [(0, 1)])

        # Partial 2D slab (T T F): bond across periodic x, no bond across non-periodic z.
        slab_positions = np.array(
            [
                [0.1, 5.0, 0.1],
                [9.5, 5.0, 0.1],  # 0.6 A from atom 0 across periodic x
                [5.0, 5.0, 0.1],
                [5.0, 5.0, 9.5],  # 9.4 A from atom 2 along non-periodic z
            ]
        )
        for slab_cell in (
            np.diag([10.0, 10.0, 10.0]),
            np.array([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 0.0]]),
        ):
            slab = Structure(
                slab_cell,
                {"species": ["H", "H", "H", "H"], "pos": slab_positions},
                props,
                {"pbc": "T T F"},
            )
            self.assertEqual(slab.get_bond_pairs(), [(0, 1)])
            with patch.object(structure_module, "_native_audit", None):
                self.assertEqual(slab.get_bond_pairs(), [(0, 1)])

        # Non-periodic isolated molecule with zero cell.
        molecule = Structure(
            np.zeros((3, 3)),
            {
                "species": ["H", "H", "H"],
                "pos": np.array([[0.0, 0.0, 0.0], [0.7, 0.0, 0.0], [9.8, 0.0, 0.0]]),
            },
            props,
            {"pbc": "F F F"},
        )
        self.assertEqual(molecule.get_bond_pairs(), [(0, 1)])
        with patch.object(structure_module, "_native_audit", None):
            self.assertEqual(molecule.get_bond_pairs(), [(0, 1)])

        # Zero cell with default periodic flag falls back cleanly to non-periodic distances.
        zero_cell_default = Structure(
            np.zeros((3, 3)),
            {
                "species": ["H", "H", "H"],
                "pos": np.array([[0.0, 0.0, 0.0], [0.7, 0.0, 0.0], [9.8, 0.0, 0.0]]),
            },
            props,
            {},
        )
        self.assertEqual(zero_cell_default.get_bond_pairs(), [(0, 1)])
        with patch.object(structure_module, "_native_audit", None):
            self.assertEqual(zero_cell_default.get_bond_pairs(), [(0, 1)])

    def test_nep_virial_supports_six_and_nine_component_virials(self):
        props = [
            {"name": "species", "type": "S", "count": 1},
            {"name": "pos", "type": "R", "count": 3},
        ]
        virial6 = np.array([10.0, 20.0, 30.0, 4.0, 5.0, 6.0], dtype=np.float32)
        s6 = Structure(
            np.diag([2.0, 2.0, 2.0]),
            {"species": ["Fe", "Fe"], "pos": np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])},
            props,
            {"virial": virial6, "pbc": "T T T"},
        )
        np.testing.assert_allclose(s6.nep_virial, [5.0, 10.0, 15.0, 2.0, 2.5, 3.0])

        virial9 = np.array([10.0, 4.0, 6.0, 4.0, 20.0, 5.0, 6.0, 5.0, 30.0], dtype=np.float32)
        s9 = Structure(
            np.diag([2.0, 2.0, 2.0]),
            {"species": ["Fe", "Fe"], "pos": np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])},
            props,
            {"virial": virial9, "pbc": "T T T"},
        )
        np.testing.assert_allclose(s9.nep_virial, [5.0, 10.0, 15.0, 2.0, 2.5, 3.0])

        stress6 = np.array([1.0, 2.0, 3.0, 0.4, 0.5, 0.6], dtype=np.float32)
        s_stress6 = Structure(
            np.diag([2.0, 2.0, 2.0]),
            {"species": ["Fe", "Fe"], "pos": np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])},
            props,
            {"stress": stress6, "pbc": "T T T"},
        )
        np.testing.assert_allclose(s_stress6.nep_virial, -stress6 * 8.0 / 2.0)

        s_bad = Structure(
            np.diag([2.0, 2.0, 2.0]),
            {"species": ["Fe", "Fe"], "pos": np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])},
            props,
            {"virial": np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32), "pbc": "T T T"},
        )
        with self.assertRaisesRegex(ValueError, "Expected 6 or 9 virial components"):
            _ = s_bad.nep_virial

    def test_species_id_compact_helpers_preserve_memory_across_completer_cache_geometry_and_write(self):
        from NepTrainKit.core.geometry_cache import StructureGeometryCache
        from NepTrainKit.core.io.selection import StructureData

        payload = (
            '3\nLattice="4 0 0 0 4 0 0 0 4" Properties=species:S:1:pos:R:3:forces:R:3 '
            'Config_type=bulk energy=-12.5 pbc="T T T"\n'
            "Fe 0 0 0 0.1 0.2 0.3\n"
            "O 1 0 0 -0.1 0.0 0.2\n"
            "Fe 2 1 1 0.0 -0.2 -0.5\n"
        ) * 4

        with tempfile.TemporaryDirectory() as tmp_dir:
            xyz_path = Path(tmp_dir) / "compact.xyz"
            xyz_path.write_text(payload, encoding="utf-8")
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("NEPKIT_DISABLE_FASTXYZ", None)
                os.environ.pop("NEPKIT_FASTXYZ_SPECIES_MODE", None)
                frames = Structure.read_multiple_fast(str(xyz_path), max_workers=1)

        self.assertEqual(len(frames), 4)
        for frame in frames:
            self.assertIn("species_id", frame.atomic_properties)
            self.assertNotIn("species", frame.atomic_properties)
            self.assertEqual(frame.element_counts_dict(), {"Fe": 2, "O": 1})
            np.testing.assert_array_equal(
                frame.atomic_numbers_view(np.int16),
                np.array([26, 8, 26], dtype=np.int16),
            )
            self.assertEqual(frame.formula, "OFe2")
            self.assertEqual(frame.html_formula, "OFe<sub>2</sub>")
            buf = StringIO()
            frame.write(buf)
            self.assertIn("Fe 0 0 0", buf.getvalue())

        sdata = StructureData(frames)
        sdata.ensure_completer_cache()
        self.assertEqual(sdata.get_completer_cache("formula"), {"OFe2": 4})
        self.assertEqual(sdata.get_completer_cache("elements"), {"Fe": 4, "O": 4})
        counts = sdata.get_element_count_cache()
        np.testing.assert_array_equal(counts["Fe"], np.array([2, 2, 2, 2], dtype=np.int32))
        np.testing.assert_array_equal(counts["O"], np.array([1, 1, 1, 1], dtype=np.int32))

        geom = StructureGeometryCache(frames).snapshot()
        self.assertEqual(geom.structure_count, 4)
        self.assertEqual(geom.atom_count, 12)
        np.testing.assert_array_equal(
            geom.atomic_numbers[:3],
            np.array([26, 8, 26], dtype=np.int16),
        )

        # None of formula, completer cache, geometry cache, or EXTXYZ write may materialize species
        for frame in frames:
            self.assertNotIn("species", frame.atomic_properties)

        # Lazy .elements access still materializes identical symbols on demand
        self.assertEqual(frames[0].elements.tolist(), ["Fe", "O", "Fe"])
        self.assertIn("species", frames[0].atomic_properties)

    def test_batch_loaders_intern_properties_and_query_storage_dtype_once(self):
        payload = (
            '2\nLattice="4 0 0 0 4 0 0 0 4" Properties=species:S:1:pos:R:3 pbc="T T T"\n'
            "Fe 0 0 0\n"
            "O 1 1 1\n"
        ) * 6

        with tempfile.TemporaryDirectory() as tmp_dir:
            xyz_path = Path(tmp_dir) / "batch.xyz"
            xyz_path.write_text(payload, encoding="utf-8")

            real_dtype = structure_module.get_storage_float_dtype
            with patch.object(
                structure_module, "get_storage_float_dtype", wraps=real_dtype
            ) as dtype_mock:
                with patch.dict(os.environ, {}, clear=False):
                    os.environ.pop("NEPKIT_DISABLE_FASTXYZ", None)
                    fast_frames = Structure.read_multiple_fast(str(xyz_path), max_workers=1)
                self.assertEqual(dtype_mock.call_count, 1)

            self.assertEqual(len(fast_frames), 6)
            # Property descriptor dicts are interned across frames, while each frame owns its list
            self.assertIsNot(fast_frames[0].properties, fast_frames[1].properties)
            for p0, p1 in zip(fast_frames[0].properties, fast_frames[1].properties):
                self.assertIs(p0, p1)
            fast_frames[0].properties.append({"name": "extra", "type": "R", "count": 1})
            self.assertEqual(len(fast_frames[1].properties), len(fast_frames[0].properties) - 1)

            with patch.object(
                structure_module, "get_storage_float_dtype", wraps=real_dtype
            ) as dtype_mock:
                py_frames = Structure.read_multiple(str(xyz_path))
                self.assertEqual(dtype_mock.call_count, 1)
            self.assertEqual(len(py_frames), 6)

            npy_dir = Path(tmp_dir) / "npy_batch"
            save_npy_structure(npy_dir, py_frames)
            with patch.object(
                structure_module, "get_storage_float_dtype", wraps=real_dtype
            ) as dtype_mock:
                npy_frames = load_npy_structure(npy_dir)
                self.assertEqual(dtype_mock.call_count, 1)
            self.assertEqual(len(npy_frames), 6)

    def test_structure_write_fast_formatter_preserves_mixed_types_and_precise_magnetic_digits(self):
        Config.set("nep", "data_precision", DataPrecision.FLOAT64)
        Config.set("io", "export_significant_digits", 8)
        spin_val = np.array(
            [
                [0.12345678901234567, -0.23456789012345678, 1.5e-14],
                [0.0, 2.345678901234567, -0.9876543210987654],
            ],
            dtype=np.float64,
        )
        structure = Structure(
            np.eye(3) * 5.0,
            {
                "species_id": np.array([0, 1], dtype=np.int32),
                "pos": np.array(
                    [[0.12345678901234567, 0.0, 0.0], [1.0, 2.0, 3.0]],
                    dtype=np.float64,
                ),
                "spin": spin_val,
                "group": np.array([7, 9], dtype=np.int32),
                "flag": np.array([True, False], dtype=np.bool_),
                "label": np.array(["A", "B"]),
            },
            [
                {"name": "species", "type": "S", "count": 1},
                {"name": "pos", "type": "R", "count": 3},
                {"name": "spin", "type": "R", "count": 3},
                {"name": "group", "type": "I", "count": 1},
                {"name": "flag", "type": "L", "count": 1},
                {"name": "label", "type": "S", "count": 1},
            ],
            {"pbc": "T T T", "type_map": ["Fe", "O"]},
        )
        handle = StringIO()
        structure.write(handle)
        lines = handle.getvalue().splitlines()
        self.assertEqual(lines[0], "2")
        expected_spin0 = structure_module._format_atomic_float_values(spin_val[0], 17)
        expected_spin1 = structure_module._format_atomic_float_values(spin_val[1], 17)
        self.assertEqual(
            lines[2],
            f"Fe 0.12345679 0 0 {expected_spin0} 7 True A",
        )
        self.assertEqual(
            lines[3],
            f"O 1 2 3 {expected_spin1} 9 False B",
        )
        self.assertNotIn("species", structure.atomic_properties)

        reparsed = Structure.parse_xyz(handle.getvalue())
        np.testing.assert_allclose(reparsed.atomic_properties["spin"], spin_val, rtol=0.0, atol=1e-15)
        np.testing.assert_array_equal(reparsed.atomic_properties["group"], [7, 9])
        np.testing.assert_array_equal(reparsed.atomic_properties["flag"], [True, False])
        np.testing.assert_array_equal(reparsed.atomic_properties["label"], ["A", "B"])


if __name__ == "__main__":
    unittest.main()
