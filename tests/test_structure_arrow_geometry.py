from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from NepTrainKit.ui.canvas.vispy.structure import (
    StructurePlotWidget,
    _ARROW_MAX_RADIAL_SCALE,
    _ReusableSphereMeshData,
    _arrow_rotation_from_z,
    _arrow_rotations_from_z,
    _arrow_scale_parameters,
)


@pytest.mark.parametrize(
    "direction",
    [
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (0.0, 0.0, -1.0),
        (-1.0, -2.0, 0.5),
    ],
)
def test_arrow_rotation_maps_mesh_tip_to_vector_direction(direction):
    expected = np.asarray(direction, dtype=float)
    expected /= np.linalg.norm(expected)

    rotation = _arrow_rotation_from_z(expected)
    rendered_direction = (rotation @ np.array([0.0, 0.0, 1.0, 0.0]))[:3]

    np.testing.assert_allclose(rendered_direction, expected, atol=1e-7)


def test_vectorized_arrow_rotations_are_proper_so3_and_align_z():
    directions = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
            [-1.0, -2.0, 0.5],
            [0.3, -0.4, -0.8660254],
        ],
        dtype=np.float64,
    )
    unit = directions / np.linalg.norm(directions, axis=1, keepdims=True)
    rotations = _arrow_rotations_from_z(unit)

    assert rotations.shape == (len(unit), 3, 3)
    for rot, expected in zip(rotations, unit):
        np.testing.assert_allclose(rot @ np.array([0.0, 0.0, 1.0]), expected, atol=1e-7)
        np.testing.assert_allclose(rot.T @ rot, np.eye(3), atol=1e-7)
        assert np.linalg.det(rot) == pytest.approx(1.0, abs=1e-7)


def test_arrow_scale_parameters_bound_radius_and_preserve_total_length():
    lengths = np.array([0.2, 1.0, 1.5, 10.0, 80.0], dtype=np.float64)
    radial, shaft, head = _arrow_scale_parameters(lengths)

    np.testing.assert_allclose(shaft + head, lengths, atol=1e-12)
    assert np.all(radial <= _ARROW_MAX_RADIAL_SCALE + 1e-12)
    assert np.all(radial > 0.0)
    assert radial[0] == pytest.approx(0.2)
    assert radial[1] == pytest.approx(1.0)
    assert radial[-1] == pytest.approx(_ARROW_MAX_RADIAL_SCALE)
    assert head[-1] == pytest.approx(0.2 * _ARROW_MAX_RADIAL_SCALE)


def test_show_arrow_vectorized_keeps_exact_tips_and_slender_high_force_cones():
    QApplication.instance() or QApplication([])
    plot = StructurePlotWidget(show=False, size=(240, 240))
    try:
        positions = np.array(
            [
                [0.0, 0.0, 0.0],
                [5.0, 0.0, 0.0],
                [0.0, 5.0, 0.0],
                [5.0, 5.0, 0.0],
            ],
            dtype=np.float32,
        )
        forces = np.array(
            [
                [40.0, 0.0, 0.0],
                [0.0, 0.0, -12.0],
                [0.0, 0.0, 0.0],
                [0.3, 0.4, 0.0],
            ],
            dtype=np.float32,
        )
        structure = SimpleNamespace(
            numbers=np.array([26, 26, 26, 26], dtype=np.int32),
            positions=positions,
            cell=np.eye(3, dtype=np.float32) * 10.0,
            atomic_properties={"force": forces},
            get_bad_bond_pairs=lambda *_a, **_kw: [],
            get_bond_pairs=lambda: [],
        )
        plot.show_structure(structure)
        plot.show_arrow("force", scale=1.0, cmap="viridis")

        assert plot._arrow_mesh is not None
        assert plot._arrow_shading_filter is not None
        assert isinstance(plot._arrow_meshdata, _ReusableSphereMeshData)

        verts = plot._arrow_meshdata.get_vertices()
        norms = plot._arrow_meshdata.get_vertex_normals()
        assert np.all(np.isfinite(verts))
        assert np.all(np.isfinite(norms))

        per_arrow = plot._arrow_base_vertex_count
        # Atom 2 has zero force so exactly 3 arrows are emitted.
        assert verts.shape[0] == 3 * per_arrow

        # Check arrow 0 (large force along +X): exact tip and capped radial thickness.
        a0 = verts[:per_arrow] - positions[0]
        expected_len0 = 40.0 + float(plot._atom_sizes[0])
        assert float(np.max(a0[:, 0])) == pytest.approx(expected_len0, abs=1e-3)
        max_radius0 = float(np.max(np.hypot(a0[:, 1], a0[:, 2])))
        assert max_radius0 <= 0.1 * _ARROW_MAX_RADIAL_SCALE + 1e-4

        # Check arrow 1 (along -Z): exact tip at z = -(12 + radius) and capped radius.
        a1 = verts[per_arrow : 2 * per_arrow] - positions[1]
        expected_len1 = 12.0 + float(plot._atom_sizes[1])
        assert float(np.min(a1[:, 2])) == pytest.approx(-expected_len1, abs=1e-3)
        max_radius1 = float(np.max(np.hypot(a1[:, 0], a1[:, 1])))
        assert max_radius1 <= 0.1 * _ARROW_MAX_RADIAL_SCALE + 1e-4

        # Lighting update propagates to arrow shading filter cleanly.
        plot.update_lighting()
        assert plot._arrow_shading_filter.light_dir == plot.shading_filter.light_dir
    finally:
        plot.close()
