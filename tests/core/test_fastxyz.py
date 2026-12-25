from __future__ import annotations

import sys
import threading

import numpy as np
import pytest


def _pos_first_trajectory(frame_count: int = 61) -> bytes:
    lines: list[str] = []
    for frame in range(frame_count):
        atom_count = 47 + frame % 7
        lines.append(str(atom_count))
        lines.append(
            'Lattice="10 0 0 0 11 0 0 0 12" '
            f'frame={frame} Properties=pos:R:3:species:S:1'
        )
        for atom in range(atom_count):
            lines.append(f"1.{atom:02d} 2.{atom:02d} 3.{atom:02d} Fe")
    return ("\n".join(lines) + "\n").encode("ascii")


def _escaped_json_trajectory() -> bytes:
    return (
        '1\n'
        'Lattice="3 0 0 0 3 0 0 0 3" Properties=species:S:1:pos:R:3 '
        'rss_composition="_JSON {\\"B\\": 0.6, \\"N\\": 0.4}" '
        'prerelax_energy=-4.5 stress="1 0 0 0 1 0 0 0 1" '
        'energy=-10.25 pbc="T T T"\n'
        'B 0 0 0\n'
    ).encode("ascii")


def _shifted_energy_trajectory() -> bytes:
    return (
        '1\n'
        'Lattice="3 0 0 0 3 0 0 0 3" Properties=species:S:1:pos:R:3 '
        'Config_type=shifted energy=-10.25 energy_original=-12.5 pbc="T T T"\n'
        'B 0 0 0\n'
    ).encode("ascii")


def _single_atom_trajectory(frame_count: int) -> bytes:
    frame = (
        b"1\n"
        b'Properties=species:S:1:pos:R:3 Lattice="3 0 0 0 3 0 0 0 3"\n'
        b"Fe 0 0 0\n"
    )
    return frame * frame_count


def test_parallel_parse_keeps_pos_first_frame_boundaries(monkeypatch):
    fastxyz = pytest.importorskip("NepTrainKit._native._io")
    monkeypatch.setenv("NEPKIT_FASTXYZ_SPECIES_MODE", "str")

    frames = fastxyz.parse_all(memoryview(_pos_first_trajectory()), 4)

    assert len(frames) == 61
    assert all(frame["lattice"].shape == (9,) for frame in frames)
    assert frames[0]["atomic_properties"]["pos"].shape == (47, 3)
    assert frames[0]["atomic_properties"]["species"][0] == "Fe"
    assert all(
        frame["additional_fields"]["pbc"] == "T T T" for frame in frames
    )


def test_parse_escaped_json_keeps_following_fields(monkeypatch):
    fastxyz = pytest.importorskip("NepTrainKit._native._io")
    monkeypatch.setenv("NEPKIT_FASTXYZ_SPECIES_MODE", "str")

    frame = fastxyz.parse_all(memoryview(_escaped_json_trajectory()), 1)[0]
    additional_fields = frame["additional_fields"]

    assert additional_fields["rss_composition"] == '_JSON {"B": 0.6, "N": 0.4}'
    assert additional_fields["prerelax_energy"] == "-4.5"
    assert additional_fields["energy"] == -10.25
    assert additional_fields["stress"].shape == (9,)
    assert additional_fields["pbc"] == "T T T"


def test_parse_shifted_energy_keeps_original_energy_numeric(monkeypatch):
    fastxyz = pytest.importorskip("NepTrainKit._native._io")
    monkeypatch.setenv("NEPKIT_FASTXYZ_SPECIES_MODE", "str")

    frame = fastxyz.parse_all(memoryview(_shifted_energy_trajectory()), 1)[0]
    additional_fields = frame["additional_fields"]

    assert additional_fields["energy"] == -10.25
    assert additional_fields["energy_original"] == -12.5
    assert isinstance(additional_fields["energy_original"], float)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_fastxyz_magnetic_label_roundtrip(tmp_path, monkeypatch, dtype):
    pytest.importorskip("NepTrainKit._native._io")
    from NepTrainKit.core import structure

    monkeypatch.setenv("NEPKIT_DISABLE_FASTXYZ", "0")
    monkeypatch.setattr(structure, "get_storage_float_dtype", lambda: np.dtype(dtype))
    monkeypatch.setattr(structure, "get_export_significant_digits", lambda: 10)

    def fail_fallback(*args, **kwargs):
        pytest.fail("expected the native XYZ reader")

    monkeypatch.setattr(structure.Structure, "read_multiple", fail_fallback)
    source = tmp_path / "input.xyz"
    source.write_text(
        '1\nLattice="3 0 0 0 3 0 0 0 3" pbc="T T T" '
        'Properties=species:S:1:pos:R:3:spin:R:3:mforce:R:3:force_mag:R:3\n'
        'Fe 0 0 0 0.350000013812345 -0.12345678901234567 1e-15 '
        '-0.007276192312345 0.9876543210987654 -1e-16 '
        '-0.007276192312345 0.9876543210987654 -1e-16\n',
        encoding="utf8",
    )
    expected_spin = np.array([[0.350000013812345, -0.12345678901234567, 1e-15]], dtype=dtype)
    expected_force = np.array([[-0.007276192312345, 0.9876543210987654, -1e-16]], dtype=dtype)
    frames = structure.Structure.read_multiple_fast(str(source), max_workers=1)
    output = tmp_path / "output.xyz"
    structure.write_structures_extxyz_atomic(output, frames)
    restored = structure.Structure.read_multiple_fast(str(output), max_workers=1)
    for frame in (frames[0], restored[0]):
        for name, expected in (("spin", expected_spin), ("mforce", expected_force),
                               ("force_mag", expected_force)):
            values = frame.atomic_properties[name]
            assert values.dtype == dtype
            np.testing.assert_array_equal(values, expected)


def test_index_frames_yields_the_gil_during_large_scans():
    fastxyz = pytest.importorskip("NepTrainKit._native._io")
    payload = memoryview(_single_atom_trajectory(250_000))
    observer_ready = threading.Event()
    start = threading.Event()
    observed = threading.Event()

    def observe_released_gil():
        observer_ready.set()
        start.wait()
        observed.set()

    observer = threading.Thread(target=observe_released_gil)
    observer.start()
    assert observer_ready.wait(timeout=5)

    previous_switch_interval = sys.getswitchinterval()
    try:
        # Prevent an ordinary Python bytecode timeslice from satisfying the
        # assertion.  The observer can run here only while index_frames has
        # explicitly released the GIL around its native scan.
        sys.setswitchinterval(60.0)
        start.set()
        frames = fastxyz.index_frames(payload)
        observed_during_call = observed.is_set()
    finally:
        sys.setswitchinterval(previous_switch_interval)
        start.set()
        observer.join(timeout=5)

    assert not observer.is_alive()
    assert len(frames) == 250_000
    assert observed_during_call


@pytest.mark.parametrize("float64", [False, True])
def test_parallel_species_id_mode_matches_serial_with_many_species_and_empty_frame(float64):
    fastxyz = pytest.importorskip("NepTrainKit._native._io")
    # 22 unique species (> 16) exercises both linear and hash-bucket lookup in
    # FrameSpeciesTable while keeping insertion order deterministic.
    species_pool = [
        "Fe", "Cr", "Ni", "Co", "Mn", "Cu", "Zn", "Al",
        "Ti", "V", "Zr", "Nb", "Mo", "W", "Ta", "Hf",
        "Si", "Ge", "B", "C", "N", "O",
    ]
    blocks = [
        '0\nLattice="4 0 0 0 4 0 0 0 4" pbc="T T T" Properties=species:S:1:pos:R:3:tag:S:1:idx:I:1:flag:L:1\n'
    ]
    for frame_idx in range(79):
        rotated = species_pool[frame_idx % len(species_pool):] + species_pool[:frame_idx % len(species_pool)]
        atoms = rotated + rotated[:10]  # 32 atoms with repeats
        lines = [
            str(len(atoms)),
            f'Lattice="10 0 0 0 11 0 0 0 12" pbc="T T T" frame={frame_idx} '
            'Properties=species:S:1:pos:R:3:tag:S:1:idx:I:1:flag:L:1',
        ]
        for atom_idx, sym in enumerate(atoms):
            lines.append(
                f"{sym} {atom_idx * 0.25:.3f} {frame_idx * 0.1:.3f} 1.500 "
                f"lbl_{atom_idx % 3} {atom_idx} {'T' if atom_idx % 2 == 0 else 'F'}"
            )
        blocks.append("\n".join(lines) + "\n")

    payload = "".join(blocks).encode("ascii")
    serial = fastxyz.parse_all(memoryview(payload), 1, float64, "id")
    parallel = fastxyz.parse_all(memoryview(payload), 4, float64, "id")
    expected_dtype = np.float64 if float64 else np.float32

    assert len(serial) == len(parallel) == 80
    # Empty frame contract
    assert serial[0]["atomic_properties"]["species_id"].shape == (0,)
    assert parallel[0]["atomic_properties"]["species_id"].shape == (0,)
    assert parallel[0]["additional_fields"]["type_map"] == []

    for s_frame, p_frame in zip(serial, parallel):
        assert s_frame["additional_fields"]["type_map"] == p_frame["additional_fields"]["type_map"]
        for key in ("species_id", "pos", "idx", "flag"):
            np.testing.assert_array_equal(
                s_frame["atomic_properties"][key],
                p_frame["atomic_properties"][key],
            )
        assert p_frame["atomic_properties"]["pos"].dtype == expected_dtype
        assert s_frame["atomic_properties"]["tag"] == p_frame["atomic_properties"]["tag"]
        assert "species" not in p_frame["atomic_properties"]

    # Verify exact first-appearance ordering of type_map on frame 1
    first_type_map = parallel[1]["additional_fields"]["type_map"]
    assert first_type_map == species_pool
    reconstructed = [first_type_map[i] for i in parallel[1]["atomic_properties"]["species_id"]]
    assert reconstructed == species_pool + species_pool[:10]
