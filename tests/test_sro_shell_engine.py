"""Tests for single-pass shell-resolved chemical/magnetic SRO engine."""
from __future__ import annotations

import gzip
import json
from types import SimpleNamespace

from ase import Atoms
from ase.build import bulk
from ase.data import chemical_symbols
import numpy as np
import pytest

from NepTrainKit._native import _magnetism
from NepTrainKit.core.audit.evidence_cache import TrainingSetEvidenceCache
from NepTrainKit.core.audit.magnetic_inventory import (
    MAGNETIC_ANALYSIS_STRATEGY,
    MAGNETIC_METHOD_ID,
    MAGNETIC_SCHEMA_VERSION,
    analyze_structure_magnetism,
    build_magnetic_inventory,
    summarize_magnetic_inventory,
)
from NepTrainKit.core.audit.result import CompositionPoint, DatasetInventory
from NepTrainKit.core.audit.sro import (
    ChemMagCouplingBin,
    ChemicalSroPair,
    DatasetSroSummary,
    MagneticSroPair,
    StructureSroEvidence,
    analyze_arrays_sro,
    analyze_structure_sro,
    summarize_dataset_sro,
)
from NepTrainKit.core.geometry_cache import GeometrySnapshot, StructureGeometryCache


def _bcc_afm_atoms(repeat: tuple[int, int, int] = (2, 2, 2), *, b2: bool = False) -> Atoms:
    """Build BCC Cr AFM (or B2 Fe-Cr AFM): corners +z, body centers -z."""
    cell_atoms = bulk("Fe" if b2 else "Cr", "bcc", a=2.88, cubic=True)
    if b2:
        cell_atoms.set_chemical_symbols(["Fe", "Cr"])
    atoms = cell_atoms.repeat(repeat)
    scaled = atoms.get_scaled_positions(wrap=True)
    # In an nx*ny*nz conventional BCC supercell, body centers have fractional
    # coords shifted by 0.5/n along each axis.
    sublattice = np.round(scaled[:, 0] * (2 * repeat[0])).astype(int) % 2
    spins = np.zeros((len(atoms), 3), dtype=np.float32)
    spins[:, 2] = np.where(sublattice == 0, 2.0, -2.0)
    atoms.set_array("spin", spins)
    return atoms


def _assert_sro_equivalent(native_ev: StructureSroEvidence, py_ev: StructureSroEvidence) -> None:
    assert native_ev.backend == "native"
    assert py_ev.backend == "python"
    assert native_ev.atom_count == py_ev.atom_count
    assert native_ev.has_spins == py_ev.has_spins
    assert native_ev.elements == py_ev.elements
    assert len(native_ev.shell_coordinations) == len(py_ev.shell_coordinations)
    for (s_a, z_a), (s_b, z_b) in zip(
        native_ev.shell_coordinations, py_ev.shell_coordinations
    ):
        assert s_a == s_b
        assert z_a == pytest.approx(z_b, abs=1.0e-6)
    for (s_a, d_a), (s_b, d_b) in zip(
        native_ev.shell_mean_distances, py_ev.shell_mean_distances
    ):
        assert s_a == s_b
        assert d_a == pytest.approx(d_b, abs=1.0e-5)

    assert len(native_ev.chemical_pairs) == len(py_ev.chemical_pairs)
    for left, right in zip(native_ev.chemical_pairs, py_ev.chemical_pairs):
        assert (left.shell, left.element_a, left.element_b) == (
            right.shell,
            right.element_a,
            right.element_b,
        )
        assert left.center_count == right.center_count
        assert left.contact_count == right.contact_count
        assert left.mean_coordination == pytest.approx(right.mean_coordination, abs=1.0e-6)
        assert left.pair_probability == pytest.approx(right.pair_probability, abs=1.0e-6)
        assert left.concentration_b == pytest.approx(right.concentration_b, abs=1.0e-6)
        assert left.alpha == pytest.approx(right.alpha, abs=1.0e-6)
        assert left.mean_distance == pytest.approx(right.mean_distance, abs=1.0e-5)

    assert len(native_ev.magnetic_pairs) == len(py_ev.magnetic_pairs)
    for left, right in zip(native_ev.magnetic_pairs, py_ev.magnetic_pairs):
        assert (left.shell, left.element_a, left.element_b) == (
            right.shell,
            right.element_a,
            right.element_b,
        )
        assert left.pair_count == right.pair_count
        assert left.correlation == pytest.approx(right.correlation, abs=1.0e-5)
        assert left.parallel_fraction == pytest.approx(right.parallel_fraction, abs=1.0e-6)
        assert left.antiparallel_fraction == pytest.approx(
            right.antiparallel_fraction, abs=1.0e-6
        )
        assert left.mean_chirality == pytest.approx(right.mean_chirality, abs=1.0e-5)
        assert left.coupling_label == right.coupling_label

    assert len(native_ev.chem_mag_coupling) == len(py_ev.chem_mag_coupling)
    for left, right in zip(native_ev.chem_mag_coupling, py_ev.chem_mag_coupling):
        assert (left.element, left.unlike_neighbor_count, left.dominant_ligand) == (
            right.element,
            right.unlike_neighbor_count,
            right.dominant_ligand,
        )
        assert left.atom_count == right.atom_count
        assert left.local_pair_count == right.local_pair_count
        assert left.mean_coordination == pytest.approx(right.mean_coordination, abs=1.0e-6)
        assert left.mean_moment == pytest.approx(right.mean_moment, abs=1.0e-5)
        assert left.moment_std == pytest.approx(right.moment_std, abs=1.0e-5)
        assert left.mean_local_correlation == pytest.approx(
            right.mean_local_correlation, abs=1.0e-5
        )

    assert native_ev.q_peak_strength == pytest.approx(py_ev.q_peak_strength, abs=1.0e-5)
    assert native_ev.q_vector == py_ev.q_vector


def test_bcc_afm_separates_shell1_8_antiparallel_and_shell2_6_parallel_vs_knn12():
    atoms = _bcc_afm_atoms(repeat=(2, 2, 2), b2=False)
    ev = analyze_structure_sro(atoms, max_shells=2, shell_gap_ratio=1.18)

    assert dict(ev.shell_coordinations) == {1: pytest.approx(8.0), 2: pytest.approx(6.0)}
    shell1 = ev.magnetic_pair(1, "Cr", "Cr")
    shell2 = ev.magnetic_pair(2, "Cr", "Cr")
    assert shell1 is not None and shell2 is not None
    assert shell1.pair_count == len(atoms) * 8
    assert shell1.correlation == pytest.approx(-1.0, abs=1.0e-6)
    assert shell1.antiparallel_fraction == pytest.approx(1.0, abs=1.0e-6)
    assert shell1.parallel_fraction == pytest.approx(0.0, abs=1.0e-6)
    assert shell1.mean_chirality == pytest.approx(0.0, abs=1.0e-6)
    assert shell1.coupling_label == "antiparallel"

    assert shell2.pair_count == len(atoms) * 6
    assert shell2.correlation == pytest.approx(1.0, abs=1.0e-6)
    assert shell2.parallel_fraction == pytest.approx(1.0, abs=1.0e-6)
    assert shell2.antiparallel_fraction == pytest.approx(0.0, abs=1.0e-6)
    assert shell2.mean_chirality == pytest.approx(0.0, abs=1.0e-6)
    assert shell2.coupling_label == "parallel"

    # Contrast with legacy kNN=12 which mixes 8 1NN (-1) + 4 of 6 2NN (+1) -> -1/3.
    legacy = _magnetism.magnetic_order_evidence(
        np.ascontiguousarray(atoms.positions, dtype=np.float32),
        np.ascontiguousarray(atoms.cell.array, dtype=np.float32),
        np.asarray(atoms.pbc, dtype=bool),
        np.ascontiguousarray(atoms.arrays["spin"], dtype=np.float32),
        12,
        3,
    )
    assert legacy[6] == pytest.approx(-1.0 / 3.0, abs=1.0e-6)
    assert legacy[9] == pytest.approx(8.0 / 12.0, abs=1.0e-6)
    assert legacy[8] == pytest.approx(4.0 / 12.0, abs=1.0e-6)

    # Also verify 2-atom conventional BCC cell and mild thermal perturbation.
    conv_ev = analyze_structure_sro(_bcc_afm_atoms(repeat=(1, 1, 1), b2=False))
    assert dict(conv_ev.shell_coordinations) == {1: pytest.approx(8.0), 2: pytest.approx(6.0)}
    assert conv_ev.magnetic_pair(1, "Cr", "Cr").correlation == pytest.approx(-1.0, abs=1.0e-6)
    assert conv_ev.magnetic_pair(2, "Cr", "Cr").correlation == pytest.approx(1.0, abs=1.0e-6)

    perturbed = atoms.copy()
    rng = np.random.default_rng(7)
    perturbed.positions += rng.normal(0.0, 0.02, size=perturbed.positions.shape)
    pert_ev = analyze_structure_sro(perturbed)
    assert dict(pert_ev.shell_coordinations) == {1: pytest.approx(8.0), 2: pytest.approx(6.0)}
    assert pert_ev.magnetic_pair(1, "Cr", "Cr").correlation == pytest.approx(-1.0, abs=1.0e-6)
    assert pert_ev.magnetic_pair(2, "Cr", "Cr").correlation == pytest.approx(1.0, abs=1.0e-6)


def test_geometric_shells_cover_fcc_diamond_and_2d_layered_without_spins():
    fcc = bulk("Fe", "fcc", a=3.60, cubic=True).repeat((2, 2, 2))
    fcc_ev = analyze_structure_sro(fcc, max_shells=2)
    assert fcc_ev.has_spins is False
    assert fcc_ev.magnetic_pairs == ()
    assert fcc_ev.chem_mag_coupling == ()
    assert dict(fcc_ev.shell_coordinations) == {1: pytest.approx(12.0), 2: pytest.approx(6.0)}
    # Pure single element has Warren-Cowley alpha == 0 without division by zero.
    assert fcc_ev.chemical_pair(1, "Fe", "Fe").alpha == pytest.approx(0.0, abs=1.0e-7)

    diamond = bulk("Si", "diamond", a=5.43, cubic=True).repeat((2, 2, 2))
    dia_ev = analyze_structure_sro(diamond, max_shells=2)
    assert dict(dia_ev.shell_coordinations) == {1: pytest.approx(4.0), 2: pytest.approx(12.0)}

    a_g = 2.46
    graphene = Atoms(
        "C2",
        scaled_positions=[(0.0, 0.0, 0.5), (1.0 / 3.0, 2.0 / 3.0, 0.5)],
        cell=[[a_g, 0.0, 0.0], [-0.5 * a_g, 0.5 * np.sqrt(3.0) * a_g, 0.0], [0.0, 0.0, 15.0]],
        pbc=(True, True, False),
    ).repeat((3, 3, 1))
    g_ev = analyze_structure_sro(graphene, max_shells=2)
    assert dict(g_ev.shell_coordinations) == {1: pytest.approx(3.0), 2: pytest.approx(6.0)}

    # Passing an explicit empty spin array triggers pure chemical SRO mode.
    empty_spin_payload = _magnetism.analyze_shell_sro_and_magnetism(
        np.ascontiguousarray(fcc.positions, dtype=np.float32),
        np.ascontiguousarray(fcc.cell.array, dtype=np.float32),
        np.asarray(fcc.pbc, dtype=bool),
        np.empty((0, 3), dtype=np.float32),
        np.ascontiguousarray(fcc.numbers, dtype=np.int16),
    )
    assert empty_spin_payload["has_spins"] is False
    assert empty_spin_payload["global_magnetism"] is None
    assert empty_spin_payload["magnetic_sro"] == []
    assert len(empty_spin_payload["chemical_sro"]) == 2


def test_warren_cowley_sro_matches_analytic_b2_l10_l12_segregated_and_random():
    # 1. B2 (CsCl) Fe-Cr: shell 1 all unlike -> alpha_AB^(1) = -1, shell 2 all like -> +1.
    b2 = _bcc_afm_atoms(repeat=(2, 2, 2), b2=True)
    b2_ev = analyze_structure_sro(b2, max_shells=2)
    assert b2_ev.chemical_pair(1, "Fe", "Cr").alpha == pytest.approx(-1.0, abs=1.0e-7)
    assert b2_ev.chemical_pair(1, "Fe", "Fe").alpha == pytest.approx(1.0, abs=1.0e-7)
    assert b2_ev.chemical_pair(2, "Fe", "Cr").alpha == pytest.approx(1.0, abs=1.0e-7)
    assert b2_ev.chemical_pair(2, "Fe", "Fe").alpha == pytest.approx(-1.0, abs=1.0e-7)
    assert b2_ev.magnetic_pair(1, "Cr", "Fe").correlation == pytest.approx(-1.0, abs=1.0e-6)
    assert b2_ev.magnetic_pair(2, "Fe", "Fe").correlation == pytest.approx(1.0, abs=1.0e-6)
    assert b2_ev.magnetic_pair(2, "Cr", "Cr").correlation == pytest.approx(1.0, abs=1.0e-6)

    # 2. L1_0 (CuAu with tetragonal distortion c/a = 0.927):
    #    12 1NN = 4 like + 8 unlike -> P(B|A,1)=2/3, c_B=1/2 -> alpha_AB^(1) = -1/3.
    l10 = bulk("Cu", "fcc", a=3.96, cubic=True)
    l10.cell[2, 2] = 3.67
    l10.set_scaled_positions(l10.get_scaled_positions())
    l10 = l10.repeat((2, 2, 2))
    z_layer = np.round(l10.get_scaled_positions(wrap=True)[:, 2] * 4).astype(int) % 2
    l10.set_chemical_symbols(["Au" if flag else "Cu" for flag in z_layer])
    l10_ev = analyze_structure_sro(l10, max_shells=2)
    assert dict(l10_ev.shell_coordinations) == {1: pytest.approx(12.0), 2: pytest.approx(6.0)}
    assert l10_ev.chemical_pair(1, "Cu", "Au").alpha == pytest.approx(-1.0 / 3.0, abs=1.0e-7)
    assert l10_ev.chemical_pair(1, "Cu", "Cu").alpha == pytest.approx(1.0 / 3.0, abs=1.0e-7)
    assert l10_ev.chemical_pair(2, "Cu", "Au").alpha == pytest.approx(1.0, abs=1.0e-7)

    # 3. L1_2 (Cu3Au): c_Au = 1/4, around Cu 4/12 are Au -> alpha = 1 - (1/3)/(1/4) = -1/3.
    l12 = bulk("Cu", "fcc", a=3.70, cubic=True)
    l12.set_chemical_symbols(["Au", "Cu", "Cu", "Cu"])
    l12 = l12.repeat((2, 2, 2))
    l12_ev = analyze_structure_sro(l12, max_shells=1)
    assert l12_ev.chemical_pair(1, "Cu", "Au").alpha == pytest.approx(-1.0 / 3.0, abs=1.0e-7)
    assert l12_ev.chemical_pair(1, "Au", "Cu").alpha == pytest.approx(-1.0 / 3.0, abs=1.0e-7)

    # 4. Phase-segregated dual-phase BCC slab (half Fe, half Cr along x): alpha_AB^(1) > 0.
    seg = bulk("Fe", "bcc", a=2.87, cubic=True).repeat((6, 3, 3))
    x_frac = seg.get_scaled_positions(wrap=True)[:, 0]
    seg.set_chemical_symbols(["Cr" if x >= 0.5 - 1.0e-6 else "Fe" for x in x_frac])
    seg_ev = analyze_structure_sro(seg, max_shells=1)
    assert seg_ev.chemical_pair(1, "Fe", "Cr").alpha > 0.60

    # 5. Random 50:50 solid solution (large supercell): alpha_AB^(1) ~= 0.
    rand_atoms = bulk("Fe", "bcc", a=2.87, cubic=True).repeat((6, 6, 6))
    rng = np.random.default_rng(2026)
    symbols = np.array(["Fe"] * (len(rand_atoms) // 2) + ["Cr"] * (len(rand_atoms) // 2))
    rng.shuffle(symbols)
    rand_atoms.set_chemical_symbols(symbols.tolist())
    rand_ev = analyze_structure_sro(rand_atoms, max_shells=1)
    assert abs(rand_ev.chemical_pair(1, "Fe", "Cr").alpha) < 0.08


def test_chem_mag_coupling_tracks_moment_suppression_and_spin_flip_by_cr_1nn():
    atoms = bulk("Fe", "bcc", a=2.87, cubic=True).repeat((4, 4, 4))
    rng = np.random.default_rng(11)
    # Periodic Cr concentration wave: pure Fe around x=0 (wraps cleanly across
    # periodic boundaries) and Cr-rich around x=0.5, spanning n_Cr from 0 to 6+.
    x_frac = atoms.get_scaled_positions(wrap=True)[:, 0]
    cr_prob = 0.5 * (1.0 - np.cos(2.0 * np.pi * x_frac))
    symbols = [
        "Cr" if (p > 0.15 and rng.random() < min(0.95, p)) else "Fe"
        for p in cr_prob
    ]
    atoms.set_chemical_symbols(symbols)

    # Compute exact 1NN neighbor lists directly via periodic distances (r1 = sqrt(3)/2 * 2.87 = 2.4855 A).
    inv_cell = np.linalg.inv(atoms.cell.array)
    frac = atoms.positions @ inv_cell
    n_atoms = len(atoms)
    is_cr = np.array([s == "Cr" for s in symbols], dtype=bool)
    cr_1nn = np.zeros(n_atoms, dtype=int)
    nb_lists: list[np.ndarray] = []
    for i in range(n_atoms):
        df = frac - frac[i]
        df -= np.round(df)
        d = np.linalg.norm(df @ atoms.cell.array, axis=1)
        nb = np.flatnonzero((d > 1.0e-3) & (d < 2.65))
        assert len(nb) == 8
        nb_lists.append(nb)
        cr_1nn[i] = int(np.count_nonzero(is_cr[nb]))

    # Assign Fe spin linearly decreasing with Cr 1NN and flipping sign at n_Cr >= 5:
    # m_z(Fe) = 2.4 - 0.5 * n_Cr; Cr fixed at (0, 0, -1.0).
    spins = np.zeros((n_atoms, 3), dtype=np.float32)
    for i in range(n_atoms):
        if is_cr[i]:
            spins[i, 2] = -1.0
        else:
            spins[i, 2] = 2.4 - 0.5 * cr_1nn[i]
    atoms.set_array("spin", spins)

    ev = analyze_structure_sro(atoms, max_shells=2)
    fe_bins = {
        item.unlike_neighbor_count: item
        for item in ev.chem_mag_coupling
        if item.element == "Fe"
    }
    assert 0 in fe_bins
    assert any(k >= 5 for k in fe_bins)

    # Verify exact |m|, std, ligand, and exact local 1NN spin correlation for every bin.
    unit_z = np.sign(spins[:, 2])
    for k, item in fe_bins.items():
        expected_mag = abs(2.4 - 0.5 * k)
        assert item.mean_moment == pytest.approx(expected_mag, abs=1.0e-5)
        assert item.moment_std == pytest.approx(0.0, abs=1.0e-5)
        assert item.mean_coordination == pytest.approx(8.0, abs=1.0e-6)
        assert item.dominant_ligand == ("" if k == 0 else "Cr")

        bin_atoms = [i for i in range(n_atoms) if (not is_cr[i]) and cr_1nn[i] == k]
        assert item.atom_count == len(bin_atoms)
        expected_corr = float(
            np.mean([unit_z[i] * unit_z[j] for i in bin_atoms for j in nb_lists[i]])
        )
        assert item.mean_local_correlation == pytest.approx(expected_corr, abs=1.0e-5)

    # Pure Fe region (n_Cr = 0): Fe +z surrounded by Fe +z -> local correlation == +1.0.
    assert fe_bins[0].mean_local_correlation == pytest.approx(1.0, abs=1.0e-6)
    # Increasing Cr 1NN suppresses Fe moment linearly and drops local correlation before flip.
    mid_k = max(k for k in fe_bins if 1 <= k <= 4)
    assert fe_bins[mid_k].mean_moment < fe_bins[0].mean_moment
    assert fe_bins[mid_k].mean_local_correlation < fe_bins[0].mean_local_correlation
    # High Cr 1NN (n_Cr >= 5): Fe moment flips to -z and aligns with Cr majority!
    high_k = max(fe_bins)
    assert high_k >= 5
    assert fe_bins[high_k].mean_local_correlation > fe_bins[mid_k].mean_local_correlation

    # Verify dataset-level summary aggregates exact pooled statistics.
    summary = summarize_dataset_sro([atoms, atoms])
    assert isinstance(summary, DatasetSroSummary)
    assert summary.structure_count == 2
    assert summary.spin_structure_count == 2
    agg_fe0 = next(
        item for item in summary.chem_mag_coupling
        if item.element == "Fe" and item.unlike_neighbor_count == 0
    )
    assert agg_fe0.atom_count == 2 * fe_bins[0].atom_count
    assert agg_fe0.mean_moment == pytest.approx(fe_bins[0].mean_moment, abs=1.0e-5)
    assert agg_fe0.mean_local_correlation == pytest.approx(
        fe_bins[0].mean_local_correlation, abs=1.0e-5
    )


def test_native_and_python_fallback_match_across_geometries_and_spin_states():
    # 1. BCC Cr AFM (2x2x2 and 2-atom conventional)
    for atoms in (
        _bcc_afm_atoms((2, 2, 2), b2=False),
        _bcc_afm_atoms((1, 1, 1), b2=False),
        _bcc_afm_atoms((2, 2, 2), b2=True),
    ):
        _assert_sro_equivalent(
            analyze_structure_sro(atoms, use_native=True),
            analyze_structure_sro(atoms, use_native=False),
        )

    # 2. Triclinic 4x4x4 non-collinear 90-degree helical spiral (nonzero chirality!)
    cell = np.asarray(
        [[4.0, 0.0, 0.0], [0.9, 3.8, 0.0], [0.4, 0.6, 4.1]],
        dtype=np.float32,
    )
    grid = np.asarray(
        [(i, j, k) for i in range(4) for j in range(4) for k in range(4)],
        dtype=np.float32,
    )
    positions = (grid / 4.0) @ cell
    phase = 2.0 * np.pi * grid[:, 0] / 4.0
    spins = np.column_stack(
        [np.cos(phase), np.sin(phase), np.zeros(len(grid))]
    ).astype(np.float32)
    numbers = np.where((grid[:, 1].astype(int) + grid[:, 2].astype(int)) % 2, 28, 26).astype(np.int16)
    nat_spiral = analyze_arrays_sro(
        positions, cell, np.ones(3, dtype=bool), spins, numbers, use_native=True
    )
    py_spiral = analyze_arrays_sro(
        positions, cell, np.ones(3, dtype=bool), spins, numbers, use_native=False
    )
    _assert_sro_equivalent(nat_spiral, py_spiral)
    assert any(pair.mean_chirality > 0.2 for pair in nat_spiral.magnetic_pairs if pair.shell == 1)

    # 3. Non-periodic 0D cluster (pbc = F F F)
    cluster = Atoms(
        "Fe2Cr2",
        positions=[(0.0, 0.0, 0.0), (2.5, 0.0, 0.0), (0.0, 2.5, 0.0), (2.5, 2.5, 0.0)],
        cell=np.zeros((3, 3)),
        pbc=(False, False, False),
    )
    cluster.set_array(
        "spin",
        np.asarray([[0, 0, 2.2], [0, 0, 2.2], [0, 0, -1.5], [0, 0, -1.5]], dtype=np.float32),
    )
    _assert_sro_equivalent(
        analyze_structure_sro(cluster, use_native=True),
        analyze_structure_sro(cluster, use_native=False),
    )

    # 4. 2D slab without spins
    a_g = 2.46
    slab = Atoms(
        "BC",
        scaled_positions=[(0.0, 0.0, 0.5), (1.0 / 3.0, 2.0 / 3.0, 0.5)],
        cell=[[a_g, 0.0, 0.0], [-0.5 * a_g, 0.5 * np.sqrt(3.0) * a_g, 0.0], [0.0, 0.0, 15.0]],
        pbc=(True, True, False),
    ).repeat((3, 3, 1))
    _assert_sro_equivalent(
        analyze_structure_sro(slab, use_native=True),
        analyze_structure_sro(slab, use_native=False),
    )


def test_magnetic_inventory_cache_invalidates_when_spins_change_on_same_geometry():
    atoms = _bcc_afm_atoms((2, 2, 2), b2=True)
    positions = np.ascontiguousarray(atoms.positions, dtype=np.float32)
    cell = np.ascontiguousarray(atoms.cell.array, dtype=np.float32)
    numbers = np.ascontiguousarray(atoms.numbers, dtype=np.int16)

    fm_spins = np.tile(np.asarray([0.0, 0.0, 2.0], dtype=np.float32), (len(atoms), 1))
    afm_spins = np.ascontiguousarray(atoms.arrays["spin"], dtype=np.float32)

    struct = SimpleNamespace(
        positions=positions,
        cell=cell,
        elements=tuple(atoms.get_chemical_symbols()),
        additional_fields={"pbc": "T T T"},
        atomic_properties={"spin": fm_spins.copy()},
    )
    geom_cache = StructureGeometryCache([struct])
    geometry = geom_cache.snapshot()

    class CacheOwner:
        def cached_geometry_analysis(self, namespace, key, build):
            return geom_cache.analysis_result(namespace, key, build)

    owner = CacheOwner()
    point = CompositionPoint(
        reduced_counts=(1, 1),
        fractions=(0.5, 0.5),
        structure_count=1,
        share=1.0,
        structure_indices=(0,),
    )
    inventory = DatasetInventory(
        structure_count=1,
        elements=("Cr", "Fe"),
        composition_points=(point,),
    )

    fm_inv, hit1 = build_magnetic_inventory(geometry, inventory, [struct], cache_owner=owner)
    fm_inv_cached, hit2 = build_magnetic_inventory(geometry, inventory, [struct], cache_owner=owner)
    assert hit1 is False
    assert hit2 is True
    assert fm_inv_cached is fm_inv
    assert fm_inv.composition_points[0].structures[0].order_label == "fm"
    assert fm_inv.composition_points[0].structures[0].shell_magnetic_pairs
    assert fm_inv.composition_points[0].structures[0].chem_mag_coupling

    # Mutate spin on the exact same geometry (FM -> AFM): MUST NOT hit stale FM cache!
    struct.atomic_properties["spin"] = afm_spins.copy()
    afm_inv, hit3 = build_magnetic_inventory(geometry, inventory, [struct], cache_owner=owner)
    assert hit3 is False
    assert afm_inv is not fm_inv
    afm_struct = afm_inv.composition_points[0].structures[0]
    assert afm_struct.order_label == "afm"
    shell1_cr_fe = next(
        p for p in afm_struct.shell_magnetic_pairs
        if p.shell == 1 and (p.element_a, p.element_b) == ("Cr", "Fe")
    )
    assert shell1_cr_fe.correlation == pytest.approx(-1.0, abs=1.0e-6)

    # Removing spin on the same geometry also invalidates cache.
    struct.atomic_properties.pop("spin")
    nospin_inv, hit4 = build_magnetic_inventory(geometry, inventory, [struct], cache_owner=owner)
    assert hit4 is False
    assert nospin_inv.analyzed_structure_count == 0
    assert nospin_inv.missing_spin_count == 1


def test_evidence_cache_round_trips_shell_sro_and_loads_legacy_v3_cache(tmp_path):
    atoms = _bcc_afm_atoms((2, 2, 2), b2=True)
    geometry = GeometrySnapshot(
        source_indices=np.asarray([0], dtype=np.int64),
        positions=np.ascontiguousarray(atoms.positions, dtype=np.float32),
        atom_offsets=np.asarray([0, len(atoms)], dtype=np.int64),
        cells=np.asarray([atoms.cell.array], dtype=np.float32),
        pbc=np.ones((1, 3), dtype=np.uint8),
        atomic_numbers=np.ascontiguousarray(atoms.numbers, dtype=np.int16),
    )
    point = CompositionPoint(
        reduced_counts=(1, 1),
        fractions=(0.5, 0.5),
        structure_count=1,
        share=1.0,
        structure_indices=(0,),
    )
    dataset_inv = DatasetInventory(
        structure_count=1,
        elements=("Cr", "Fe"),
        composition_points=(point,),
    )
    mag_inv, _ = build_magnetic_inventory(
        geometry,
        dataset_inv,
        [SimpleNamespace(atomic_properties={"spin": atoms.arrays["spin"]})],
    )
    assert mag_inv.composition_points[0].shell_magnetic_pairs
    assert mag_inv.composition_points[0].chem_mag_coupling
    summary = summarize_magnetic_inventory(mag_inv)
    assert summary is not None and summary.shell_magnetic_pairs and summary.chem_mag_coupling

    cache = TrainingSetEvidenceCache(tmp_path, "b2.xyz", "dataset-fp", "scope-fp")
    assert cache.save_magnetic(mag_inv)
    reloaded = cache.load_magnetic(
        schema_version=MAGNETIC_SCHEMA_VERSION,
        method_id=MAGNETIC_METHOD_ID,
        analysis_strategy=MAGNETIC_ANALYSIS_STRATEGY,
    )
    assert reloaded == mag_inv

    # Strip the new optional fields from the persisted JSONL.gz to simulate a
    # legacy magnetic-inventory-v3 cache file created before Phase B.
    cache_path = cache.path_for("magnetic")
    with gzip.open(cache_path, "rb") as handle:
        records = [json.loads(line) for line in handle]
    records[1]["point"].pop("shell_magnetic_pairs", None)
    records[1]["point"].pop("chem_mag_coupling", None)
    records[2].pop("shell_magnetic_pairs", None)
    records[2].pop("chem_mag_coupling", None)
    with gzip.open(cache_path, "wb") as handle:
        for rec in records:
            handle.write((json.dumps(rec, separators=(",", ":")) + "\n").encode("utf-8"))

    legacy_loaded = cache.load_magnetic(
        schema_version=MAGNETIC_SCHEMA_VERSION,
        method_id=MAGNETIC_METHOD_ID,
        analysis_strategy=MAGNETIC_ANALYSIS_STRATEGY,
    )
    assert legacy_loaded is not None
    assert legacy_loaded.composition_points[0].shell_magnetic_pairs == ()
    assert legacy_loaded.composition_points[0].chem_mag_coupling == ()
    assert legacy_loaded.composition_points[0].structures[0].shell_magnetic_pairs == ()
    assert legacy_loaded.composition_points[0].structures[0].chem_mag_coupling == ()
    assert legacy_loaded.composition_points[0].structures[0].order_label == "afm"


def test_reciprocal_sq_normalization_consistent_between_commensurate_afm_and_spiral():
    size = 4
    cell = np.eye(3, dtype=np.float32) * float(size)
    grid = np.asarray(
        [(i, j, k) for i in range(size) for j in range(size) for k in range(size)],
        dtype=np.float32,
    )
    positions = grid.copy()
    pbc = np.ones(3, dtype=bool)
    numbers = np.full(len(positions), 26, dtype=np.int16)
    x = grid[:, 0].astype(int)
    y = grid[:, 1].astype(int)

    # 1. Partial (75% amplitude -> 9/16 = 0.5625 spectral power) collinear
    #    commensurate AFM at self-conjugate q=(2,0,0) (2q == G).
    #    Old buggy formula multiplied by 2 and clamped to 1.0!
    partial_afm = np.zeros((len(positions), 3), dtype=np.float32)
    mask = y < 3  # 48 of 64 atoms participate in AFM along z
    partial_afm[mask, 2] = np.where(x[mask] % 2, -1.0, 1.0)
    partial_afm[~mask, 0] = 1.0  # orthogonal FM along x (0 contribution at q=(2,0,0))

    # 2. Matching 75%-amplitude non-collinear planar spiral at non-self-conjugate q=(1,0,0).
    phase = 2.0 * np.pi * x / float(size)
    partial_spiral = np.zeros((len(positions), 3), dtype=np.float32)
    partial_spiral[mask, 0] = np.cos(phase[mask])
    partial_spiral[mask, 1] = np.sin(phase[mask])
    partial_spiral[~mask, 2] = 1.0  # orthogonal FM along z (0 contribution at q=(1,0,0))

    expected_power = (48.0 / 64.0) ** 2  # 0.5625

    afm_legacy = _magnetism.magnetic_order_evidence(positions, cell, pbc, partial_afm, 12, 3)
    spiral_legacy = _magnetism.magnetic_order_evidence(positions, cell, pbc, partial_spiral, 12, 3)
    assert afm_legacy[10] == pytest.approx(expected_power, abs=1.0e-6)
    assert spiral_legacy[10] == pytest.approx(expected_power, abs=1.0e-6)
    assert afm_legacy[11:14] == (2, 0, 0)
    assert spiral_legacy[11:14] == (1, 0, 0)

    for use_native in (True, False):
        afm_sro = analyze_arrays_sro(
            positions, cell, pbc, partial_afm, numbers, use_native=use_native
        )
        spiral_sro = analyze_arrays_sro(
            positions, cell, pbc, partial_spiral, numbers, use_native=use_native
        )
        assert afm_sro.q_peak_strength == pytest.approx(expected_power, abs=1.0e-6)
        assert spiral_sro.q_peak_strength == pytest.approx(expected_power, abs=1.0e-6)

    # 3. Parseval identity for canted AFM (self-conjugate q=(2,0,0)) and conical
    #    spiral (conjugate pair q=(1,0,0)): net_ratio^2 + S(q) == 1.0.
    theta = np.deg2rad(30.0)
    canted_afm = np.column_stack(
        [
            np.sin(theta) * np.where(x % 2, -1.0, 1.0),
            np.zeros(len(x)),
            np.full(len(x), np.cos(theta)),
        ]
    ).astype(np.float32)
    conical_spiral = np.column_stack(
        [
            np.sin(theta) * np.cos(phase),
            np.sin(theta) * np.sin(phase),
            np.full(len(x), np.cos(theta)),
        ]
    ).astype(np.float32)

    canted_ev = _magnetism.magnetic_order_evidence(positions, cell, pbc, canted_afm, 12, 3)
    conical_ev = _magnetism.magnetic_order_evidence(positions, cell, pbc, conical_spiral, 12, 3)
    assert canted_ev[10] == pytest.approx(np.sin(theta) ** 2, abs=1.0e-6)
    assert conical_ev[10] == pytest.approx(np.sin(theta) ** 2, abs=1.0e-6)
    assert canted_ev[3] ** 2 + canted_ev[10] == pytest.approx(1.0, abs=1.0e-6)
    assert conical_ev[3] ** 2 + conical_ev[10] == pytest.approx(1.0, abs=1.0e-6)

    # 4. Pure FM on 2x2x2 BCC supercell skips structural Bragg aliases (q == G)
    #    and reports q_peak == 0.0 instead of a spurious Bragg peak.
    bcc_fm = _bcc_afm_atoms((2, 2, 2), b2=False)
    bcc_fm.set_array("spin", np.tile(np.asarray([0.0, 0.0, 2.0], dtype=np.float32), (len(bcc_fm), 1)))
    fm_ev = analyze_structure_magnetism(bcc_fm)
    assert fm_ev is not None
    assert fm_ev.order_label == "fm"
    assert fm_ev.q_peak_strength == pytest.approx(0.0, abs=1.0e-7)


def test_large_supercell_sro_and_q_peak_match_single_and_multi_thread(monkeypatch):
    # 7x7x7 conventional B2 cell = 686 atoms (> 512 parallel threshold in _magnetism).
    atoms = _bcc_afm_atoms(repeat=(7, 7, 7), b2=True)
    # Tilt spins slightly into a canted state so chirality and q_peak are non-trivial.
    spins = atoms.arrays["spin"].copy()
    scaled = atoms.get_scaled_positions(wrap=True)
    phase = 2.0 * np.pi * scaled[:, 1]
    spins[:, 0] = (0.4 * np.cos(phase)).astype(np.float32)
    spins[:, 1] = (0.4 * np.sin(phase)).astype(np.float32)

    positions = np.ascontiguousarray(atoms.positions, dtype=np.float32)
    cell = np.ascontiguousarray(atoms.cell.array, dtype=np.float32)
    pbc = np.ones(3, dtype=bool)
    numbers = np.ascontiguousarray(atoms.numbers, dtype=np.int16)

    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    serial = _magnetism.analyze_shell_sro_and_magnetism(
        positions, cell, pbc, spins, numbers, 2, 1.18, 3
    )
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    parallel = _magnetism.analyze_shell_sro_and_magnetism(
        positions, cell, pbc, spins, numbers, 2, 1.18, 3
    )

    assert serial["atom_count"] == parallel["atom_count"] == 686
    assert serial["global_magnetism"][-2:] == parallel["global_magnetism"][-2:]
    assert serial["global_magnetism"][11:14] == parallel["global_magnetism"][11:14]
    for left, right in zip(serial["global_magnetism"][:11], parallel["global_magnetism"][:11]):
        assert left == pytest.approx(right, rel=1.0e-12, abs=1.0e-12)
    assert len(serial["chemical_sro"]) == len(parallel["chemical_sro"])
    for left, right in zip(serial["chemical_sro"], parallel["chemical_sro"]):
        assert left[:4] == right[:4]
        assert left[5] == right[5]
        for lv, rv in zip((left[4], left[6], left[7], left[8], left[9]), (right[4], right[6], right[7], right[8], right[9])):
            assert lv == pytest.approx(rv, rel=1.0e-12, abs=1.0e-12)
    assert len(serial["magnetic_sro"]) == len(parallel["magnetic_sro"])
    for left, right in zip(serial["magnetic_sro"], parallel["magnetic_sro"]):
        assert left[:4] == right[:4]
        assert left[-1] == right[-1]
        for lv, rv in zip(left[4:8], right[4:8]):
            assert lv == pytest.approx(rv, rel=1.0e-12, abs=1.0e-12)


def test_audit_float32_geometry_snapshot_matches_float64_across_all_kernels(monkeypatch):
    _audit = pytest.importorskip("NepTrainKit._native._audit")
    rng = np.random.default_rng(20261225)
    frame_count = 32
    atoms_per_frame = 24
    positions_f32 = rng.uniform(0.0, 6.0, size=(frame_count * atoms_per_frame, 3)).astype(np.float32)
    cells_f32 = np.broadcast_to(np.eye(3, dtype=np.float32) * 6.0, (frame_count, 3, 3)).copy()
    cells_f32[1::2, 1, 0] = rng.uniform(-0.8, 0.8, size=frame_count // 2).astype(np.float32)
    cells_f32[2::4, 2, 1] = rng.uniform(-0.5, 0.5, size=frame_count // 4).astype(np.float32)
    pbc = np.ones((frame_count, 3), dtype=np.uint8)
    pbc[3::8] = np.asarray([0, 0, 0], dtype=np.uint8)
    offsets = np.arange(0, (frame_count + 1) * atoms_per_frame, atoms_per_frame, dtype=np.int64)
    numbers = np.where(np.arange(frame_count * atoms_per_frame) % 2 == 0, 26, 24).astype(np.int16)

    # GeometrySnapshot freezes positions and cells as read-only float32 arrays.
    snapshot = GeometrySnapshot(
        source_indices=np.arange(frame_count, dtype=np.int64),
        positions=positions_f32,
        atom_offsets=offsets,
        cells=cells_f32,
        pbc=pbc,
        atomic_numbers=numbers,
    )
    assert snapshot.positions.dtype == np.float32 and not snapshot.positions.flags.writeable
    assert snapshot.cells.dtype == np.float32 and not snapshot.cells.flags.writeable

    positions_f64 = np.ascontiguousarray(snapshot.positions, dtype=np.float64)
    cells_f64 = np.ascontiguousarray(snapshot.cells, dtype=np.float64)
    atom_types = np.where(numbers == 26, 0, 1).astype(np.int32)
    cutoffs = np.asarray(
        [[[1.8, 1.9], [1.9, 1.7]], [[2.4, 2.5], [2.5, 2.3]]],
        dtype=np.float64,
    )
    detail_mask = np.ones((2, 3), dtype=np.uint8)

    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    np.testing.assert_array_equal(
        _audit.short_distance_mask(snapshot.positions, snapshot.atom_offsets, snapshot.cells, snapshot.pbc, 1.0),
        _audit.short_distance_mask(positions_f64, offsets, cells_f64, pbc, 1.0),
    )
    np.testing.assert_array_equal(
        _audit.cell_status_mask(snapshot.cells, snapshot.pbc),
        _audit.cell_status_mask(cells_f64, pbc),
    )
    pairs_f32 = _audit.cutoff_neighbor_pairs(
        snapshot.positions, snapshot.atom_offsets, snapshot.cells, snapshot.pbc, 2.2
    )
    pairs_f64 = _audit.cutoff_neighbor_pairs(positions_f64, offsets, cells_f64, pbc, 2.2)
    for left, right in zip(pairs_f32, pairs_f64):
        np.testing.assert_array_equal(left, right)

    chem_f32 = _audit.local_chemistry_summary(
        snapshot.positions, snapshot.atom_offsets, snapshot.cells, snapshot.pbc,
        atom_types, cutoffs, detail_mask,
    )
    chem_f64 = _audit.local_chemistry_summary(
        positions_f64, offsets, cells_f64, pbc, atom_types, cutoffs, detail_mask,
    )
    for left, right in zip(chem_f32, chem_f64):
        np.testing.assert_array_equal(left, right)

    # Also verify 1-thread vs 4-thread parity on float32 GeometrySnapshot.
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    chem_f32_serial = _audit.local_chemistry_summary(
        snapshot.positions, snapshot.atom_offsets, snapshot.cells, snapshot.pbc,
        atom_types, cutoffs, detail_mask,
    )
    for left, right in zip(chem_f32_serial, chem_f32):
        np.testing.assert_array_equal(left, right)
