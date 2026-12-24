"""Tests for Wave 6 Track 3: alloy spin cleanup, correlated cone tilts,
chemical/magnetic SRO generators, and SRO-aware physical sampling features.
"""

from __future__ import annotations

from collections import Counter
import time

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

import NepTrainKit.core.io.sampling_features as sampling_features_module
from NepTrainKit.core.audit.magnetic_inventory import (
    MAGNETIC_ANALYSIS_STRATEGY,
    MAGNETIC_METHOD_ID,
    MAGNETIC_SCHEMA_VERSION,
    analyze_structure_magnetism,
)
from NepTrainKit.core.audit.result import (
    CompositionMagneticEvidence,
    MagneticInventory,
)
from NepTrainKit.core.cards.alloy import (
    CompositionGradientOperation,
    CompositionGradientParams,
    ConditionalReplaceOperation,
    ConditionalReplaceParams,
    FiniteCellAlloyOccupancyOperation,
    FiniteCellAlloyOccupancyParams,
    InterfaceLayerMixOperation,
    InterfaceLayerMixParams,
)
from NepTrainKit.core.cards.magnetism import (
    CorrelatedRandomSpinOperation,
    CorrelatedRandomSpinParams,
)
from NepTrainKit.core.io.sampling_features import build_sampling_feature_blocks
from NepTrainKit.core.io.sampling_plan import (
    PhysicsSamplingPlan,
    PhysicsSamplingStratum,
    build_physics_sampling_plan,
)
from NepTrainKit.core.io.sampling_recommendation import (
    recommend_physics_sampling_from_blocks,
)
from NepTrainKit.core.magnetism import set_initial_magmoms_safe
from NepTrainKit.core.sro_sampling import (
    ChemicalSroOperation,
    ChemicalSroParams,
    LocalEnvironmentMomentRule,
    MagneticSroOperation,
    MagneticSroParams,
    compute_magnetic_sro,
    compute_warren_cowley_sro,
    detect_neighbor_shells,
    evaluate_local_environment_moments,
)


def _bcc_fe_cr(repeat=(4, 4, 4), *, cr_fraction: float = 0.5, seed: int = 11) -> Atoms:
    atoms = bulk("Fe", "bcc", a=2.86, cubic=True).repeat(repeat)
    n = len(atoms)
    n_cr = int(round(n * cr_fraction))
    rng = np.random.default_rng(seed)
    symbols = ["Fe"] * (n - n_cr) + ["Cr"] * n_cr
    rng.shuffle(symbols)
    atoms.set_chemical_symbols(symbols)
    return atoms


def _fcc_fe_ni(repeat=(3, 3, 3), *, ni_fraction: float = 0.5, seed: int = 19) -> Atoms:
    atoms = bulk("Fe", "fcc", a=3.55, cubic=True).repeat(repeat)
    n = len(atoms)
    n_ni = int(round(n * ni_fraction))
    rng = np.random.default_rng(seed)
    symbols = ["Fe"] * (n - n_ni) + ["Ni"] * n_ni
    rng.shuffle(symbols)
    atoms.set_chemical_symbols(symbols)
    return atoms


# ---------------------------------------------------------------------------
# 1. Alloy cards stale spin / initial_magmoms cleanup
# ---------------------------------------------------------------------------


def test_three_alloy_cards_clear_stale_species_spin_and_initial_magmoms():
    base = Atoms(
        "Fe4",
        positions=[[0.0, 0.0, float(i)] for i in range(4)],
        cell=np.diag([6.0, 6.0, 8.0]),
        pbc=True,
    )
    spin = np.tile([0.0, 0.0, 2.2], (4, 1))
    magmoms = np.tile([0.0, 0.0, 2.2], (4, 1))
    base.new_array("spin", spin.copy())
    base.set_initial_magnetic_moments(magmoms.copy())
    base.new_array("initial_charges", np.ones(4, dtype=float))
    base.new_array("mforce", np.ones((4, 3), dtype=float))
    base.info["energy"] = -10.0

    cases = [
        (
            FiniteCellAlloyOccupancyOperation(),
            FiniteCellAlloyOccupancyParams(
                site_rules='{"all":{"elements":["Co"],"mode":"fixed_fraction","composition":{"Co":1}}}',
                use_seed=True,
                seed=3,
                max_outputs=1,
            ),
        ),
        (
            CompositionGradientOperation(),
            CompositionGradientParams(
                elements="Fe,Co",
                start_composition="Fe:1,Co:0",
                end_composition="Fe:0,Co:1",
                axis="c",
                bins=2,
                samples=1,
                use_seed=True,
                seed=5,
            ),
        ),
        (
            ConditionalReplaceOperation(),
            ConditionalReplaceParams(
                target="Fe",
                replacements="Co:1",
                condition="z>=2",
                seed=7,
                mode=1,
            ),
        ),
    ]

    for op, params in cases:
        result = op.run_structure(base, params)[0]
        assert result.get_chemical_symbols() != base.get_chemical_symbols()
        assert "spin" not in result.arrays
        assert "initial_magmoms" not in result.arrays
        assert "initial_charges" not in result.arrays
        assert "mforce" not in result.arrays
        assert "energy" not in result.info
        # Input must remain untouched.
        np.testing.assert_array_equal(base.arrays["spin"], spin)
        np.testing.assert_array_equal(base.arrays["initial_magmoms"], magmoms)


def test_interface_layer_mix_preserves_atom_spin_swap_contract():
    atoms = Atoms(
        "FeFeFeFeCrCrCrCr",
        positions=[[0.0, 0.0, float(i)] for i in range(8)],
        cell=np.diag([6.0, 6.0, 8.0]),
        pbc=[True, True, True],
    )
    spins = np.asarray(
        [[0.0, 0.0, 2.2]] * 4 + [[0.0, 0.0, -1.1]] * 4,
        dtype=float,
    )
    atoms.new_array("spin", spins)
    atoms.set_initial_magnetic_moments(spins.copy())

    out = InterfaceLayerMixOperation().run_structure(
        atoms,
        InterfaceLayerMixParams(
            axis="c",
            left_layers=2,
            right_layers=2,
            concentration=0.5,
            num_structures=1,
            use_seed=True,
            seed=11,
        ),
    )[0]
    assert out.get_chemical_symbols() != atoms.get_chemical_symbols()
    assert "spin" in out.arrays
    for sym, vec in zip(out.get_chemical_symbols(), out.arrays["spin"]):
        expected_z = 2.2 if sym == "Fe" else -1.1
        assert vec[2] == pytest.approx(expected_z)


# ---------------------------------------------------------------------------
# 2. CorrelatedRandomSpin cone tilt-angle spatial correlation
# ---------------------------------------------------------------------------


def test_correlated_random_spin_cone_tilt_magnitudes_are_spatially_correlated():
    n_sites = 40
    chain = Atoms(
        f"Fe{n_sites}",
        positions=[[0.0, 0.0, float(i)] for i in range(n_sites)],
        cell=np.diag([10.0, 10.0, float(n_sites)]),
        pbc=[False, False, True],
    )
    chain.set_initial_magnetic_moments(np.tile([0.0, 0.0, 2.0], (n_sites, 1)))

    params = CorrelatedRandomSpinParams(
        mode="Cone around reference",
        correlation_kernel="exponential",
        correlation_length=4.0,
        samples=30,
        cone_angle=45.0,
        max_atoms_for_full=100,
        use_seed=True,
        seed=42,
    )
    op = CorrelatedRandomSpinOperation()
    outputs = op.run_structure(chain, params)
    repeated = op.run_structure(chain, params)

    left_angles: list[np.ndarray] = []
    right_angles: list[np.ndarray] = []
    for sample, copy_sample in zip(outputs, repeated):
        moments = np.asarray(sample.arrays["spin"], dtype=float)
        np.testing.assert_allclose(moments, copy_sample.arrays["spin"], atol=1e-12)
        norms = np.linalg.norm(moments, axis=1)
        np.testing.assert_allclose(norms, 2.0, atol=1e-8)
        cos_theta = np.clip(moments[:, 2] / norms, -1.0, 1.0)
        angles = np.degrees(np.arccos(cos_theta))
        assert np.all(angles >= -1e-8)
        assert np.all(angles <= 45.0 + 1e-8)
        left_angles.append(angles)
        right_angles.append(np.roll(angles, -1))

    corr_tilt = float(
        np.corrcoef(np.concatenate(left_angles), np.concatenate(right_angles))[0, 1]
    )

    # Compare against independent uniform spherical-cap sampling baseline.
    rng_indep = np.random.default_rng(42)
    cos_min = np.cos(np.deg2rad(45.0))
    indep = np.degrees(
        np.arccos(rng_indep.uniform(cos_min, 1.0, size=(30, n_sites)))
    )
    corr_indep = float(
        np.corrcoef(indep.ravel(), np.roll(indep, -1, axis=1).ravel())[0, 1]
    )

    assert corr_tilt > 0.45
    assert corr_tilt - corr_indep > 0.35


def test_correlated_random_spin_cone_boundary_angles():
    chain = Atoms(
        "Fe16",
        positions=[[0.0, 0.0, float(i)] for i in range(16)],
        cell=np.diag([10.0, 10.0, 16.0]),
        pbc=[False, False, True],
    )
    base_moments = np.tile([0.0, 0.0, 2.2], (16, 1))
    chain.set_initial_magnetic_moments(base_moments)
    op = CorrelatedRandomSpinOperation()

    zero = op.run_structure(
        chain,
        CorrelatedRandomSpinParams(
            mode="Cone around reference",
            correlation_length=3.0,
            cone_angle=0.0,
            use_seed=True,
            seed=9,
        ),
    )[0]
    np.testing.assert_allclose(zero.arrays["spin"], base_moments, atol=1e-12)

    full_cone = op.run_structure(
        chain,
        CorrelatedRandomSpinParams(
            mode="Cone around reference",
            correlation_length=1.0,
            cone_angle=180.0,
            samples=10,
            use_seed=True,
            seed=9,
        ),
    )
    all_cos = np.concatenate(
        [np.asarray(a.arrays["spin"], dtype=float)[:, 2] / 2.2 for a in full_cone]
    )
    assert np.min(all_cos) < -0.5
    assert np.max(all_cos) > 0.5


# ---------------------------------------------------------------------------
# 3. Chemical SRO Generator
# ---------------------------------------------------------------------------


def test_chemical_sro_bcc_converges_ordered_random_clustered_and_reproducible():
    base = _bcc_fe_cr(repeat=(4, 4, 4), cr_fraction=0.5, seed=7)
    base_counts = Counter(base.get_chemical_symbols())
    op = ChemicalSroOperation()

    ordered_params = ChemicalSroParams(
        target_alpha={("Fe", "Cr"): -0.35},
        mc_steps=6000,
        samples=1,
        seed=101,
    )
    ordered = op.run_structure(base, ordered_params)[0]
    ordered_repeat = op.run_structure(base, ordered_params)[0]
    assert ordered.get_chemical_symbols() == ordered_repeat.get_chemical_symbols()
    assert Counter(ordered.get_chemical_symbols()) == base_counts
    alpha_ord = compute_warren_cowley_sro(ordered, max_shells=1)[1][("Cr", "Fe")]
    assert alpha_ord < -0.2
    assert abs(alpha_ord - (-0.35)) < 0.03

    random_out = op.run_structure(
        ordered,
        ChemicalSroParams(
            target_alpha={("Fe", "Cr"): 0.0},
            mc_steps=4000,
            randomize_initial=False,
            seed=102,
        ),
    )[0]
    assert Counter(random_out.get_chemical_symbols()) == base_counts
    alpha_rand = compute_warren_cowley_sro(random_out, max_shells=1)[1][("Cr", "Fe")]
    assert abs(alpha_rand) < 0.03

    clustered = op.run_structure(
        base,
        ChemicalSroParams(
            target_alpha={("Fe", "Cr"): 0.45},
            mc_steps=6000,
            seed=103,
        ),
    )[0]
    assert Counter(clustered.get_chemical_symbols()) == base_counts
    alpha_clus = compute_warren_cowley_sro(clustered, max_shells=1)[1][("Cr", "Fe")]
    assert alpha_clus > 0.3
    assert abs(alpha_clus - 0.45) < 0.03


def test_chemical_sro_fcc_schedule_and_two_shell_targeting():
    fcc = _fcc_fe_ni(repeat=(3, 3, 3), ni_fraction=0.5, seed=13)
    fcc_counts = Counter(fcc.get_chemical_symbols())
    op = ChemicalSroOperation()

    scanned = op.run_structure(
        fcc,
        ChemicalSroParams(
            target_alpha_schedule=[
                {("Fe", "Ni"): -0.25},
                {("Fe", "Ni"): 0.0},
                {("Fe", "Ni"): 0.4},
            ],
            mc_steps=6000,
            samples=1,
            seed=21,
        ),
    )
    assert len(scanned) == 3
    alphas = [
        compute_warren_cowley_sro(atoms, max_shells=1)[1][("Fe", "Ni")]
        for atoms in scanned
    ]
    assert all(Counter(atoms.get_chemical_symbols()) == fcc_counts for atoms in scanned)
    assert alphas[0] < -0.2
    assert abs(alphas[1]) < 0.04
    assert alphas[2] > 0.3

    # Two-shell targeting on BCC (1NN unlike ordering, 2NN like clustering).
    bcc = _bcc_fe_cr(repeat=(4, 4, 4), cr_fraction=0.5, seed=29)
    two_shell = op.run_structure(
        bcc,
        ChemicalSroParams(
            target_alpha={1: {("Fe", "Cr"): -0.35}, 2: {("Fe", "Cr"): 0.35}},
            mc_steps=8000,
            seed=31,
        ),
    )[0]
    sro2 = compute_warren_cowley_sro(two_shell, max_shells=2)
    assert sro2[1][("Cr", "Fe")] < -0.2
    assert sro2[2][("Cr", "Fe")] > 0.2


def test_chemical_sro_spin_policy_clear_vs_swap():
    base = _bcc_fe_cr(repeat=(3, 3, 3), cr_fraction=0.5, seed=5)
    spins = np.asarray(
        [[0.0, 0.0, 2.2] if sym == "Fe" else [0.0, 0.0, -1.0] for sym in base.get_chemical_symbols()],
        dtype=float,
    )
    set_initial_magmoms_safe(base, spins.copy())
    base.new_array("mforce", np.ones((len(base), 3), dtype=float))
    base.info["energy"] = -42.0

    op = ChemicalSroOperation()
    cleared = op.run_structure(
        base,
        ChemicalSroParams(
            target_alpha={("Fe", "Cr"): -0.4},
            mc_steps=3000,
            spin_policy="clear",
            seed=17,
        ),
    )[0]
    assert "spin" not in cleared.arrays
    assert "initial_magmoms" not in cleared.arrays
    assert "mforce" not in cleared.arrays
    assert "energy" not in cleared.info

    swapped = op.run_structure(
        base,
        ChemicalSroParams(
            target_alpha={("Fe", "Cr"): -0.4},
            mc_steps=3000,
            spin_policy="swap",
            seed=17,
        ),
    )[0]
    assert "mforce" not in swapped.arrays
    assert "energy" not in swapped.info
    assert "spin" in swapped.arrays
    for sym, vec in zip(swapped.get_chemical_symbols(), swapped.arrays["spin"]):
        expected_z = 2.2 if sym == "Fe" else -1.0
        assert vec[2] == pytest.approx(expected_z)


# ---------------------------------------------------------------------------
# 4. Magnetic SRO Generator & LocalEnvironmentMomentRule
# ---------------------------------------------------------------------------


def test_magnetic_sro_heisenberg_and_ising_sign_controllable_couplings():
    base = _bcc_fe_cr(repeat=(4, 4, 4), cr_fraction=0.5, seed=3)
    op = MagneticSroOperation()
    couplings = {("Fe", "Fe"): 1.0, ("Fe", "Cr"): -1.0, ("Cr", "Cr"): 0.5}

    heis_params = MagneticSroParams(
        exchange_couplings=couplings,
        beta=2.5,
        spin_model="heisenberg",
        sweeps=150,
        moment_map={"Fe": 2.2, "Cr": 1.1},
        seed=55,
    )
    heis = op.run_structure(base, heis_params)[0]
    heis_repeat = op.run_structure(base, heis_params)[0]
    np.testing.assert_allclose(heis.arrays["spin"], heis_repeat.arrays["spin"], atol=1e-12)

    heis_sro = compute_magnetic_sro(heis, max_shells=1)[1]
    assert heis_sro[("Fe", "Fe")] > 0.35
    assert heis_sro[("Cr", "Fe")] < -0.35
    # Genuine 3D non-collinear directions and preserved element magnitudes.
    heis_spins = np.asarray(heis.arrays["spin"], dtype=float)
    assert np.max(np.abs(heis_spins[:, :2])) > 0.1
    expected_mags = np.asarray(
        [2.2 if s == "Fe" else 1.1 for s in base.get_chemical_symbols()]
    )
    np.testing.assert_allclose(np.linalg.norm(heis_spins, axis=1), expected_mags, atol=1e-10)

    # Collinear Ising mode.
    ising = op.run_structure(
        base,
        MagneticSroParams(
            exchange_couplings=couplings,
            beta=1.5,
            spin_model="ising",
            sweeps=150,
            moment_map={"Fe": 2.2, "Cr": 1.1},
            collinear_axis=(0.0, 0.0, 1.0),
            seed=55,
        ),
    )[0]
    ising_spins = np.asarray(ising.arrays["spin"], dtype=float)
    np.testing.assert_allclose(ising_spins[:, :2], 0.0, atol=1e-12)
    np.testing.assert_allclose(np.abs(ising_spins[:, 2]), expected_mags, atol=1e-10)
    ising_sro = compute_magnetic_sro(ising, max_shells=1)[1]
    assert ising_sro[("Fe", "Fe")] > 0.35
    assert ising_sro[("Cr", "Fe")] < -0.35

    # High-temperature (beta=0) limit has near-zero spin correlation.
    para = op.run_structure(
        base,
        MagneticSroParams(
            exchange_couplings=couplings,
            beta=0.0,
            spin_model="heisenberg",
            sweeps=30,
            moment_map={"Fe": 2.2, "Cr": 1.1},
            seed=55,
        ),
    )[0]
    para_sro = compute_magnetic_sro(para, max_shells=1)[1]
    assert abs(para_sro[("Fe", "Fe")]) < 0.25
    assert abs(para_sro[("Cr", "Fe")]) < 0.25


def test_magnetic_sro_scales_past_500_atoms_quickly():
    large = _bcc_fe_cr(repeat=(7, 7, 7), cr_fraction=0.5, seed=71)
    assert len(large) == 686  # Well above dense Cholesky's 200-atom cap.

    t0 = time.perf_counter()
    out = MagneticSroOperation().run_structure(
        large,
        MagneticSroParams(
            exchange_couplings={("Fe", "Fe"): 1.0, ("Fe", "Cr"): -1.0},
            beta=2.0,
            spin_model="heisenberg",
            sweeps=80,
            moment_map={"Fe": 2.2, "Cr": 1.0},
            seed=71,
        ),
    )[0]
    elapsed = time.perf_counter() - t0
    assert elapsed < 5.0
    sro = compute_magnetic_sro(out, max_shells=1)[1]
    assert sro[("Fe", "Fe")] > 0.25
    assert sro[("Cr", "Fe")] < -0.25


def test_local_environment_moment_rule_modulates_magnitude_and_sign():
    atoms = _bcc_fe_cr(repeat=(3, 3, 3), cr_fraction=0.5, seed=41)
    # Force at least one Fe atom to have 8 Cr 1NN (so floor at 0 is exercised).
    shells = detect_neighbor_shells(atoms, max_shells=1)
    symbols = list(atoms.get_chemical_symbols())
    symbols[0] = "Fe"
    for nbr, _mult in shells[0].neighbors[0]:
        symbols[nbr] = "Cr"
    atoms.set_chemical_symbols(symbols)

    fe_rule = LocalEnvironmentMomentRule(
        element="Fe",
        base_moment=2.2,
        neighbor_coefficients={"Cr": -0.35},
        shell=1,
        min_moment=0.0,
    )
    cr_rule = LocalEnvironmentMomentRule(
        element="Cr",
        base_moment=1.2,
        neighbor_coefficients={"Fe": -0.4},
        shell=1,
        min_moment=-2.0,
        max_moment=2.0,
    )

    # Verify standalone evaluator and sweeps=0 signed initialization.
    signed = evaluate_local_environment_moments(atoms, [fe_rule, cr_rule], shells=shells)
    init_only = MagneticSroOperation().run_structure(
        atoms,
        MagneticSroParams(
            exchange_couplings={},
            beta=0.0,
            spin_model="ising",
            sweeps=0,
            local_moment_rules=[fe_rule, cr_rule],
            collinear_axis=(0.0, 0.0, 1.0),
            seed=1,
        ),
    )[0]
    np.testing.assert_allclose(init_only.arrays["spin"][:, 2], signed, atol=1e-12)

    # Check exact analytical formula per atom.
    for i, sym in enumerate(symbols):
        n_cr = sum(mult for j, mult in shells[0].neighbors[i] if symbols[j] == "Cr")
        n_fe = sum(mult for j, mult in shells[0].neighbors[i] if symbols[j] == "Fe")
        if sym == "Fe":
            assert signed[i] == pytest.approx(max(0.0, 2.2 - 0.35 * n_cr))
        else:
            assert signed[i] == pytest.approx(np.clip(1.2 - 0.4 * n_fe, -2.0, 2.0))
    # Atom 0 has 8 Cr neighbors -> 2.2 - 2.8 clamped to 0.0.
    assert signed[0] == pytest.approx(0.0)
    # Sign inversion occurs across Cr atoms with high vs low n_Fe.
    cr_vals = [signed[i] for i, sym in enumerate(symbols) if sym == "Cr"]
    assert min(cr_vals) < 0.0 < max(cr_vals)

    # Under MC sweeps, atom 0 (zero moment) stays strictly zero while active atoms obey modulated magnitudes.
    mc_out = MagneticSroOperation().run_structure(
        atoms,
        MagneticSroParams(
            exchange_couplings={("Fe", "Fe"): 1.0, ("Fe", "Cr"): -1.0},
            beta=1.5,
            spin_model="heisenberg",
            sweeps=40,
            local_moment_rules=[fe_rule, cr_rule],
            seed=99,
        ),
    )[0]
    mc_spins = np.asarray(mc_out.arrays["spin"], dtype=float)
    np.testing.assert_allclose(mc_spins[0], [0.0, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(mc_spins, axis=1), np.abs(signed), atol=1e-10)


# ---------------------------------------------------------------------------
# 5. Upgraded physical sampling features & cached MagneticInventory reuse
# ---------------------------------------------------------------------------


def test_sampling_features_separates_same_lattice_chemical_sro_states():
    base = _bcc_fe_cr(repeat=(4, 4, 4), cr_fraction=0.5, seed=13)
    op = ChemicalSroOperation()
    ordered = op.run_structure(
        base, ChemicalSroParams(target_alpha={("Fe", "Cr"): -0.5}, mc_steps=5000, seed=1)
    )[0]
    random_s = op.run_structure(
        base, ChemicalSroParams(target_alpha={("Fe", "Cr"): 0.0}, mc_steps=3000, seed=2)
    )[0]
    clustered = op.run_structure(
        base, ChemicalSroParams(target_alpha={("Fe", "Cr"): 0.45}, mc_steps=6000, seed=3)
    )[0]

    structures = [ordered, random_s, clustered]
    blocks = build_sampling_feature_blocks(
        structures,
        np.zeros((3, 4), dtype=float),
        spin_model=False,
    )
    assert "input_chemical_sro:Cr-Fe" in blocks.names
    sro_block = blocks.values[blocks.names.index("input_chemical_sro:Cr-Fe")]
    assert sro_block[0, 0] < -0.4
    assert abs(sro_block[1, 0]) < 0.08
    assert sro_block[2, 0] > 0.35
    assert np.linalg.norm(sro_block[0] - sro_block[1]) > 0.5
    assert np.linalg.norm(sro_block[1] - sro_block[2]) > 0.5

    # Coverage recommendation must retain all 3 distinct SRO configurations.
    plan = PhysicsSamplingPlan(
        ((PhysicsSamplingStratum(("Cr", "Fe"), "bcc"), (0, 1, 2)),),
        False,
        (),
        (),
        (),
        (0, 1, 2),
    )
    rec = recommend_physics_sampling_from_blocks(blocks, plan)
    assert rec.recommended_count == 3

    # Verify rotation, atom-order, and supercell invariance of input_chemical_sro.
    rot, _ = np.linalg.qr(np.random.default_rng(5).normal(size=(3, 3)))
    rotated = ordered.copy()
    rotated.positions[:] = ordered.positions @ rot
    rotated.set_cell(ordered.cell.array @ rot)
    reordered = ordered[::-1]
    enlarged = ordered.repeat((2, 1, 1))
    inv_blocks = build_sampling_feature_blocks(
        [ordered, rotated, reordered, enlarged],
        np.zeros((4, 2), dtype=float),
        spin_model=False,
    )
    inv_sro = inv_blocks.values[inv_blocks.names.index("input_chemical_sro:Cr-Fe")]
    np.testing.assert_allclose(inv_sro, np.tile(inv_sro[:1], (4, 1)), atol=1e-7)


def test_sampling_features_separates_same_global_magnetism_different_pair_coupling():
    # Build a 2x2x2 conventional B2 FeCr cell (16 atoms: 8 Fe at corners, 8 Cr at body centers).
    # Every 1NN bond is Fe-Cr; every 2NN bond is Fe-Fe or Cr-Cr.
    cell_atoms = bulk("Fe", "bcc", a=2.86, cubic=True).repeat((2, 2, 2))
    frac = cell_atoms.get_scaled_positions()
    # Body-centered sites have fractional coords shifted by (0.25, 0.25, 0.25) mod 0.5.
    is_body = np.all(np.isclose((frac * 2.0) % 1.0, 0.5, atol=1e-3), axis=1)
    symbols = ["Cr" if body else "Fe" for body in is_body]
    cell_atoms.set_chemical_symbols(symbols)

    # State A: Fe all +z, Cr all -z -> global net moment = 0, collinearity = 1,
    # Fe-Fe intra correlation = +1, Cr-Cr = +1, Fe-Cr pair correlation = -1.
    state_a = cell_atoms.copy()
    spins_a = np.asarray(
        [[0.0, 0.0, 2.0] if s == "Fe" else [0.0, 0.0, -2.0] for s in symbols],
        dtype=float,
    )
    state_a.new_array("spin", spins_a)

    # State B: alternate sign by x-layer so within each B2 cubic unit (Fe+Cr pair),
    # Fe and Cr share the same sign (+z on even x-cells, -z on odd x-cells) while
    # global net moment is still 0 and collinearity is still 1!
    state_b = cell_atoms.copy()
    x_layer = np.floor(frac[:, 0] * 2.0 + 1e-6).astype(int) % 2
    # Wait: even better, assign Fe=(+1,-1 alternating) and Cr matching its local Fe sub-block,
    # giving zero global net moment, identical moment magnitude (2.0), identical collinearity (1.0),
    # but markedly different Fe-Cr pair coupling and intra-element correlation.
    spins_b = np.asarray(
        [[0.0, 0.0, 2.0 if layer == 0 else -2.0] for layer in x_layer],
        dtype=float,
    )
    state_b.new_array("spin", spins_b)

    blocks = build_sampling_feature_blocks(
        [state_a, state_b],
        np.zeros((2, 3), dtype=float),
        spin_model=True,
    )
    assert "input_magnetic_element:Fe" in blocks.names
    assert "input_magnetic_element:Cr" in blocks.names
    assert "input_magnetic_pair:Cr-Fe" in blocks.names

    global_mag = blocks.values[blocks.names.index("magnetism")]
    # Both states share identical mean_moment, moment_std, net_moment_ratio (=0), and collinearity (=1).
    assert global_mag[0, 0] == pytest.approx(global_mag[1, 0], abs=1e-6)
    assert global_mag[0, 2] == pytest.approx(0.0, abs=1e-6)
    assert global_mag[1, 2] == pytest.approx(0.0, abs=1e-6)
    assert global_mag[0, 3] == pytest.approx(1.0, abs=1e-6)
    assert global_mag[1, 3] == pytest.approx(1.0, abs=1e-6)

    pair_mag = blocks.values[blocks.names.index("input_magnetic_pair:Cr-Fe")]
    fe_mag = blocks.values[blocks.names.index("input_magnetic_element:Fe")]
    # State A has Fe-Cr antiparallel (-1.0) and Fe net_moment_ratio = 1.0;
    # State B has Fe-Cr non-negative/mixed and Fe net_moment_ratio = 0.0!
    assert pair_mag[0, 0] < -0.8
    assert pair_mag[1, 0] > pair_mag[0, 0] + 0.5
    assert fe_mag[0, 1] > 0.9
    assert fe_mag[1, 1] < 0.1

    plan = PhysicsSamplingPlan(
        ((PhysicsSamplingStratum(("Cr", "Fe"), "bcc", "afm"), (0, 1)),),
        True,
        (),
        (),
        (),
        (0, 1),
    )
    rec = recommend_physics_sampling_from_blocks(blocks, plan)
    assert rec.recommended_count == 2


def test_sampling_features_reuses_magnetic_inventory_with_zero_recomputation(monkeypatch):
    s0 = _bcc_fe_cr(repeat=(2, 2, 2), cr_fraction=0.5, seed=1)
    s0.new_array("spin", np.tile([0.0, 0.0, 2.0], (len(s0), 1)))
    s1 = _bcc_fe_cr(repeat=(2, 2, 2), cr_fraction=0.5, seed=2)
    s1.new_array(
        "spin",
        np.asarray(
            [[0.0, 0.0, 2.0] if sym == "Fe" else [0.0, 0.0, -1.5] for sym in s1.get_chemical_symbols()],
            dtype=float,
        ),
    )
    structures = [s0, s1]
    descriptors = np.asarray([[0.1, 0.2], [0.3, 0.4]], dtype=float)
    src_indices = (10, 25)

    # Reference computation without cache.
    reference = build_sampling_feature_blocks(
        structures,
        descriptors,
        spin_model=True,
        source_indices=src_indices,
    )

    # Build a cached MagneticInventory keyed by source_indices (10, 25).
    ev0 = analyze_structure_magnetism(s0, source_index=10)
    ev1 = analyze_structure_magnetism(s1, source_index=25)
    assert ev0 is not None and ev1 is not None
    inventory = MagneticInventory(
        schema_version=MAGNETIC_SCHEMA_VERSION,
        method_id=MAGNETIC_METHOD_ID,
        analysis_strategy=MAGNETIC_ANALYSIS_STRATEGY,
        source_structure_count=2,
        analyzed_structure_count=2,
        missing_spin_count=0,
        composition_points=(
            CompositionMagneticEvidence(
                reduced_counts=(1, 1),
                source_structure_count=2,
                analyzed_structure_count=2,
                missing_spin_count=0,
                order_fractions=(("fm", 0.5), ("ferrimagnetic", 0.5)),
                confidence_counts=(("strong", 2),),
                mean_net_moment_ratio=0.5,
                mean_collinearity=1.0,
                mean_q_peak_strength=0.0,
                structures=(ev0, ev1),
            ),
        ),
    )

    # Also build a PhysicsSamplingPlan that preserves its magnetic evidence.
    plan = build_physics_sampling_plan(
        structures,
        spin_model=True,
        source_indices=src_indices,
    )
    projected_plan = plan.project((25, 10))

    # Now forbid any calls to analyze_structure_magnetism!
    def forbidden(*_args, **_kwargs):
        raise AssertionError("analyze_structure_magnetism must not be called on cache hit")

    monkeypatch.setattr(sampling_features_module, "analyze_structure_magnetism", forbidden)

    from_inventory = build_sampling_feature_blocks(
        structures,
        descriptors,
        spin_model=True,
        magnetic_inventory=inventory,
        source_indices=src_indices,
    )
    from_plan = build_sampling_feature_blocks(
        structures,
        descriptors,
        spin_model=True,
        magnetic_inventory=plan,
        source_indices=src_indices,
    )
    from_projected = build_sampling_feature_blocks(
        [s1, s0],
        descriptors[::-1],
        spin_model=True,
        magnetic_inventory=projected_plan,
        source_indices=(25, 10),
    )

    assert from_inventory.names == reference.names
    assert from_plan.names == reference.names
    for left, right in zip(from_inventory.values, reference.values):
        np.testing.assert_array_equal(left, right)
    for left, right in zip(from_plan.values, reference.values):
        np.testing.assert_array_equal(left, right)
    for name, proj_val, ref_val in zip(
        from_projected.names, from_projected.values, reference.values
    ):
        if name == "magnetism" or name.startswith("input_magnetic_"):
            np.testing.assert_array_equal(proj_val, ref_val[::-1])


def test_chemical_sro_small_cell_multi_edge_incremental_matches_exact():
    import json

    small = _bcc_fe_cr(repeat=(2, 2, 2), cr_fraction=0.5, seed=9)
    shells = detect_neighbor_shells(small, max_shells=2)
    # 2x2x2 conventional BCC has 2NN periodic multi-edges (multiplicity 2).
    assert any(mult == 2 for nbrs in shells[1].neighbors for _j, mult in nbrs)

    target = {1: {("Fe", "Cr"): -0.5}, 2: {("Fe", "Cr"): 0.5}}
    out = ChemicalSroOperation().run_structure(
        small,
        ChemicalSroParams(target_alpha=target, mc_steps=3000, seed=42),
    )[0]
    meta = json.loads(out.info["chemical_sro"])
    exact = compute_warren_cowley_sro(out, max_shells=2)
    expected_obj = (
        (exact[1][("Cr", "Fe")] - (-0.5)) ** 2 + (exact[2][("Cr", "Fe")] - 0.5) ** 2
    )
    assert meta["objective"] == pytest.approx(expected_obj, abs=1e-10)
    assert meta["achieved_alpha"]["1"]["Cr-Fe"] == pytest.approx(
        exact[1][("Cr", "Fe")], abs=1e-6
    )
    assert meta["achieved_alpha"]["2"]["Cr-Fe"] == pytest.approx(
        exact[2][("Cr", "Fe")], abs=1e-6
    )


def test_sro_generators_reject_invalid_parameters():
    atoms = _bcc_fe_cr(repeat=(2, 2, 2), cr_fraction=0.5, seed=2)
    chem_op = ChemicalSroOperation()
    for bad_params in (
        ChemicalSroParams(target_alpha={}),
        ChemicalSroParams(target_alpha={("Fe", "Cr"): 0.0}, spin_policy="keep"),
        ChemicalSroParams(target_alpha={("Fe", "Co"): 0.0}),
        ChemicalSroParams(target_alpha={("Fe", "Cr"): 0.0}, seed=-1),
        ChemicalSroParams(target_alpha={("Fe", "Cr"): 0.0}, samples=0),
    ):
        with pytest.raises(ValueError):
            chem_op.run_structure(atoms, bad_params)

    mag_op = MagneticSroOperation()
    for bad_params in (
        MagneticSroParams(beta=-0.5, moment_map={"Fe": 2.0, "Cr": 1.0}),
        MagneticSroParams(spin_model="xy", moment_map={"Fe": 2.0, "Cr": 1.0}),
        MagneticSroParams(
            use_existing_moments=False, default_moment=0.0, moment_map=None
        ),
        MagneticSroParams(seed=-1, moment_map={"Fe": 2.0, "Cr": 1.0}),
    ):
        with pytest.raises(ValueError):
            mag_op.run_structure(atoms, bad_params)


def test_load_result_magnetic_inventory_feeds_sampling_features(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from NepTrainKit.core.audit.context import build_fingerprints, resolve_audit_scope
    from NepTrainKit.core.audit.evidence_cache import TrainingSetEvidenceCache
    from NepTrainKit.core.audit.result import AuditScopeKind
    from NepTrainKit.core.io.sampling_plan import load_result_magnetic_inventory

    s0 = _bcc_fe_cr(repeat=(2, 2, 2), cr_fraction=0.5, seed=4)
    s0.new_array("spin", np.tile([0.0, 0.0, 2.0], (len(s0), 1)))
    s1 = _bcc_fe_cr(repeat=(2, 2, 2), cr_fraction=0.5, seed=8)
    s1.new_array("spin", np.tile([0.0, 0.0, -2.0], (len(s1), 1)))
    structures = [s0, s1]
    data_path = tmp_path / "train.xyz"
    data_path.write_text("cached magnetic scope\n", encoding="utf8")
    result = SimpleNamespace(
        structure=SimpleNamespace(
            all_data=structures,
            now_indices=np.arange(len(structures), dtype=np.int64),
            data=SimpleNamespace(version=0),
        ),
        data_xyz_path=data_path,
        descriptor_path=tmp_path / "descriptor.out",
        cache_outputs_enabled=lambda: True,
    )
    scope, _indexed = resolve_audit_scope(result, AuditScopeKind.ACTIVE)
    fingerprints = build_fingerprints(result, scope)
    cache = TrainingSetEvidenceCache.from_fingerprints(
        result,
        dataset_fingerprint=fingerprints.dataset,
        scope_fingerprint=fingerprints.scope,
    )
    assert cache is not None
    ev0 = analyze_structure_magnetism(s0, source_index=0)
    ev1 = analyze_structure_magnetism(s1, source_index=1)
    assert ev0 is not None and ev1 is not None
    inv = MagneticInventory(
        schema_version=MAGNETIC_SCHEMA_VERSION,
        method_id=MAGNETIC_METHOD_ID,
        analysis_strategy=MAGNETIC_ANALYSIS_STRATEGY,
        source_structure_count=2,
        analyzed_structure_count=2,
        missing_spin_count=0,
        composition_points=(
            CompositionMagneticEvidence(
                reduced_counts=(1, 1),
                source_structure_count=2,
                analyzed_structure_count=2,
                missing_spin_count=0,
                order_fractions=(("fm", 1.0),),
                confidence_counts=(("strong", 2),),
                mean_net_moment_ratio=1.0,
                mean_collinearity=1.0,
                mean_q_peak_strength=0.0,
                structures=(ev0, ev1),
            ),
        ),
    )
    assert cache.save_magnetic(inv)

    loaded = load_result_magnetic_inventory(result, (0, 1))
    assert loaded is not None

    monkeypatch.setattr(
        sampling_features_module,
        "analyze_structure_magnetism",
        lambda *_a, **_k: (_ for _ in ()).throw(
            AssertionError("must reuse persisted MagneticInventory")
        ),
    )
    blocks = build_sampling_feature_blocks(
        structures,
        np.zeros((2, 2), dtype=float),
        spin_model=True,
        magnetic_inventory=loaded,
        source_indices=(0, 1),
    )
    assert "input_magnetic_element:Fe" in blocks.names
    assert "input_magnetic_pair:Cr-Fe" in blocks.names
