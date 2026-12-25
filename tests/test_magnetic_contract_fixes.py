"""Regression tests for Wave 6 Track 1 magnetic state contracts and P0 fixes."""

from __future__ import annotations

from dataclasses import fields
from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator

from NepTrainKit.core.audit import AuditFindingKind
from NepTrainKit.core.audit.data_quality import audit_data_quality
from NepTrainKit.core.cards.labels import (
    invalidate_species_change_labels,
    swap_atoms_with_state,
)
from NepTrainKit.core.geometry_cache import (
    GeometrySnapshot,
    StructureGeometryCache,
    spin_fingerprint,
)
from NepTrainKit.core.magnetic_response import (
    LocalMagneticResponseParams,
    MagneticResponseScanOperation,
    MagnetoelasticResponseParams,
    ResponseManifest,
    audit_response_groups,
)
from NepTrainKit.core.magnetism import (
    MagneticLabels,
    MagneticState,
    existing_moment_vectors,
    extract_magnetic_labels,
    extract_magnetic_state,
    set_initial_magmoms_safe,
    structure_to_ase,
)
from NepTrainKit.core.structure import Structure
from NepTrainKit.core.validation.protocols import read_frames
from NepTrainKit.core.validation.protocols.diagnostic import (
    DiagnosticProtocol,
    DiagnosticSpec,
    as_ase_atoms,
    clean_seed,
    encode_experiment,
)
from NepTrainKit.core.ward import VIRIAL_ORDER_KEY


def _make_structure(
    elements=("Fe", "Fe"),
    positions=((0.0, 0.0, 0.0), (1.2, 0.4, 0.1)),
    *,
    cell=None,
    pbc="T T T",
    spin=None,
    mforce=None,
    force_mag=None,
    virial=None,
    virial_order=None,
    energy=-10.0,
    forces=None,
    use_numbers_only=False,
) -> Structure:
    lattice = (
        np.array([[4.0, 0.2, 0.0], [0.1, 4.2, 0.0], [0.0, 0.0, 15.0]], dtype=np.float64)
        if cell is None
        else np.asarray(cell, dtype=np.float64)
    )
    atomic_properties: dict[str, np.ndarray] = {
        "pos": np.asarray(positions, dtype=np.float64),
    }
    properties = [{"name": "pos", "type": "R", "count": 3}]
    if use_numbers_only:
        from ase.data import atomic_numbers

        atomic_properties["numbers"] = np.asarray(
            [atomic_numbers[sym] for sym in elements], dtype=np.int32
        )
        properties.append({"name": "numbers", "type": "I", "count": 1})
    else:
        atomic_properties["species"] = np.asarray(elements)
        properties.insert(0, {"name": "species", "type": "S", "count": 1})
    if forces is not None:
        atomic_properties["force"] = np.asarray(forces, dtype=np.float64)
        properties.append({"name": "force", "type": "R", "count": 3})

    additional_fields: dict[str, object] = {"Config_type": "mag_fixture"}
    if pbc is not None:
        additional_fields["pbc"] = pbc
    if energy is not None:
        additional_fields["energy"] = energy
    if virial_order is not None:
        additional_fields[VIRIAL_ORDER_KEY] = virial_order

    structure = Structure(lattice, atomic_properties, properties, additional_fields)
    # Assign high-precision arrays directly after init so float64 precision is preserved
    # regardless of global storage dtype settings.
    if spin is not None:
        structure.atomic_properties["spin"] = np.asarray(spin)
    if mforce is not None:
        structure.atomic_properties["mforce"] = np.asarray(mforce)
    if force_mag is not None:
        structure.atomic_properties["force_mag"] = np.asarray(force_mag)
    if virial is not None:
        structure.additional_fields["virial"] = np.asarray(virial, dtype=np.float64)
    return structure


def _labelled_magnetic_atoms(*, nonorthogonal: bool = False) -> Atoms:
    cell = (
        np.array([[4.0, 0.3, 0.0], [0.2, 4.1, 0.0], [0.1, 0.2, 5.0]], dtype=np.float64)
        if nonorthogonal
        else np.diag([5.0, 5.0, 5.0])
    )
    atoms = Atoms(
        "Fe2",
        positions=[[0.0, 0.0, 0.0], [1.2, 0.4, 0.5]],
        cell=cell,
        pbc=(True, True, False) if nonorthogonal else True,
    )
    set_initial_magmoms_safe(atoms, [[0.2, 0.3, 2.0], [-0.1, 0.4, 1.8]])
    atoms.set_array("group", np.asarray(["A", "B"]))
    atoms.info.update(
        energy=-12.5,
        free_energy=-12.6,
        virial=np.arange(9, dtype=np.float64),
        stress=np.arange(6, dtype=np.float64),
        Config_type="dft_ref",
        source_note="keep-me",
    )
    for key in ("force", "forces", "mforce", "force_mag", "spin_tangent"):
        atoms.set_array(key, np.ones((2, 3), dtype=np.float64) * 0.25)
    atoms.set_array("charges", np.array([0.1, -0.1], dtype=np.float64))
    atoms.calc = SinglePointCalculator(
        atoms,
        energy=-12.5,
        forces=np.ones((2, 3), dtype=np.float64) * 0.25,
    )
    return atoms


class _AnalyticSlabSpinPredictor:
    """Analytic magnetic energy model for verifying 2D slab diagnostics."""

    is_spin_model = True
    backend = "analytic-slab"

    def __init__(self) -> None:
        self.seen_frames: list[Atoms] = []

    def predict(self, frames):
        energy, forces, virials, mforces = [], [], [], []
        for atoms in frames:
            self.seen_frames.append(atoms.copy())
            assert atoms.calc is None
            assert "energy" not in atoms.info
            assert "mforce" not in atoms.arrays
            assert "force_mag" not in atoms.arrays
            r = atoms.positions[1] - atoms.positions[0]
            m = existing_moment_vectors(atoms, lift_scalar=False)
            assert m is not None
            e = 0.5 * (r @ r) + 0.25 * np.sum(np.sum(m * m, axis=1) ** 2) - (m[0] @ m[1])
            force = np.array([r, -r], dtype=np.float64)
            virial = -np.outer(r, r)
            mf = -m * np.sum(m * m, axis=1)[:, None] + m[::-1]
            energy.append(e)
            forces.extend(force)
            virials.append((virial / len(atoms)).reshape(9))
            mforces.extend(mf)
        return SimpleNamespace(
            energy=np.asarray(energy, dtype=np.float64),
            forces=np.asarray(forces, dtype=np.float64),
            structure_virials=np.asarray(virials, dtype=np.float64),
            mforces=np.asarray(mforces, dtype=np.float64),
        )


# ---------------------------------------------------------------------------
# 1. MagneticState / MagneticLabels / structure_to_ase contract
# ---------------------------------------------------------------------------


def test_extract_magnetic_state_and_labels_are_strictly_separated_and_readonly():
    spin = np.array([[0.123456789012345, 0.0, 2.25], [-0.5, 0.25, -1.75]], dtype=np.float64)
    mforce = np.array([[1.234567890123456e-6, -2.5e-6, 3.0e-6], [0.0, 1.0e-6, -4.0e-6]], dtype=np.float64)
    force_mag = mforce * 1.1

    only_labels = _make_structure(spin=None, mforce=mforce, force_mag=force_mag)
    state_from_labels = extract_magnetic_state(only_labels)
    assert isinstance(state_from_labels, MagneticState)
    assert not state_from_labels.has_spin
    assert state_from_labels.spin is None
    assert state_from_labels.source == "none"

    extracted_labels = extract_magnetic_labels(only_labels)
    assert isinstance(extracted_labels, MagneticLabels)
    assert extracted_labels.has_mforce
    assert extracted_labels.mforce is not None and extracted_labels.mforce.dtype == np.float64
    assert extracted_labels.force_mag is not None and extracted_labels.force_mag.dtype == np.float64
    assert not extracted_labels.mforce.flags.writeable
    assert not extracted_labels.force_mag.flags.writeable
    np.testing.assert_array_equal(extracted_labels.mforce, mforce)
    np.testing.assert_array_equal(extracted_labels.force_mag, force_mag)

    only_spin = _make_structure(spin=spin, mforce=None, force_mag=None)
    state = extract_magnetic_state(only_spin)
    assert state.has_spin
    assert state.source == "spin"
    assert state.spin is not None and state.spin.dtype == np.float64
    assert not state.spin.flags.writeable
    np.testing.assert_array_equal(state.spin, spin)
    np.testing.assert_allclose(state.magnitudes, np.linalg.norm(spin, axis=1))

    empty_labels = extract_magnetic_labels(only_spin)
    assert not empty_labels.has_mforce
    assert empty_labels.mforce is None and empty_labels.force_mag is None

    # Scalar initial_magmoms must never invent a 3D spin vector.
    scalar_atoms = Atoms("Fe2", positions=[[0, 0, 0], [1, 0, 0]], cell=[4, 4, 4], pbc=True)
    scalar_atoms.set_initial_magnetic_moments([2.0, -2.0])
    assert extract_magnetic_state(scalar_atoms).spin is None

    # Invalid arrays fail closed in strict mode and return empty in non-strict mode.
    bad_spin = _make_structure(spin=np.array([[np.nan, 0.0, 2.0], [0.0, 0.0, 2.0]]))
    with pytest.raises(ValueError, match="spin"):
        extract_magnetic_state(bad_spin)
    assert extract_magnetic_state(bad_spin, strict=False).spin is None

    bad_mforce = _make_structure(mforce=np.array([[1.0, 2.0], [3.0, 4.0]]))
    with pytest.raises(ValueError, match="mforce"):
        extract_magnetic_labels(bad_mforce)
    assert extract_magnetic_labels(bad_mforce, strict=False).mforce is None


def test_structure_to_ase_losslessly_preserves_cell_pbc_spin_mforce_virial_and_order():
    cell = np.array([[4.1, 0.25, 0.0], [0.15, 4.3, 0.0], [0.0, 0.0, 18.5]], dtype=np.float64)
    spin = np.array([[0.123456789012345, -0.25, 2.15], [0.0, 0.5, -1.95]], dtype=np.float64)
    mforce = np.array([[1.234567890123456e-6, -2.345678901234567e-6, 3.5e-6], [0.0, 1.0e-7, -4.5e-6]], dtype=np.float64)
    force_mag = np.array([[1.0e-6, 2.0e-6, 3.0e-6], [4.0e-6, 5.0e-6, 6.0e-6]], dtype=np.float64)
    virial = np.array([1.0, 0.2, -0.3, 0.1, 2.0, 0.000016, 0.4, -0.000010, 3.0], dtype=np.float64)

    for pbc_input in ("T T F", (True, True, False), ["T", "T", "F"]):
        frame = _make_structure(
            cell=cell,
            pbc=pbc_input,
            spin=spin,
            mforce=mforce,
            force_mag=force_mag,
            virial=virial,
            virial_order="row_major",
            energy=-15.12345678901234,
        )
        atoms = structure_to_ase(frame)
        assert isinstance(atoms, Atoms)
        np.testing.assert_allclose(atoms.cell.array, cell, rtol=0.0, atol=1e-6)
        assert tuple(bool(x) for x in atoms.pbc) == (True, True, False)
        np.testing.assert_array_equal(atoms.numbers, np.array([26, 26]))
        np.testing.assert_array_equal(atoms.arrays["spin"], spin)
        np.testing.assert_array_equal(atoms.arrays["initial_magmoms"], spin)
        assert atoms.arrays["spin"].dtype == np.float64
        assert atoms.arrays["mforce"].dtype == np.float64
        assert atoms.arrays["force_mag"].dtype == np.float64
        np.testing.assert_array_equal(atoms.arrays["mforce"], mforce)
        np.testing.assert_array_equal(atoms.arrays["force_mag"], force_mag)
        assert atoms.info["virial"].dtype == np.float64
        np.testing.assert_array_equal(atoms.info["virial"], virial)
        assert atoms.info[VIRIAL_ORDER_KEY] == "row_major"
        assert atoms.info["energy"] == pytest.approx(-15.12345678901234, rel=0.0, abs=1e-12)

    # Legacy ASE Atoms with 3D initial_magmoms gets canonical spin synchronized without mutating input.
    legacy = Atoms("Fe2", positions=[[0, 0, 0], [1, 0, 0]], cell=cell, pbc=(True, True, False))
    legacy.set_initial_magnetic_moments(spin)
    assert "spin" not in legacy.arrays
    normalized = structure_to_ase(legacy)
    assert "spin" not in legacy.arrays
    assert "spin" in normalized.arrays
    assert tuple(bool(x) for x in normalized.pbc) == (True, True, False)
    np.testing.assert_array_equal(normalized.arrays["spin"], spin)
    # Already-normalized ASE Atoms passes straight through by default.
    assert structure_to_ase(normalized) is normalized
    assert structure_to_ase(normalized, copy=True) is not normalized


# ---------------------------------------------------------------------------
# 2. DiagnosticProtocol with Structure carrying spin + 2D slab pbc=(T, T, F)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_numbers_only", [False, True])
@pytest.mark.parametrize("kind", ["spin_angle", "spin_magnitude"])
def test_diagnostic_protocol_preserves_spin_and_2d_slab_pbc_from_structure(use_numbers_only, kind):
    spin = np.array([[0.2, 0.3, 2.0], [0.1, 0.5, 1.8]], dtype=np.float64)
    slab = _make_structure(
        cell=[[4.5, 0.0, 0.0], [0.0, 4.5, 0.0], [0.0, 0.0, 20.0]],
        pbc=(True, True, False),
        spin=spin,
        mforce=np.ones((2, 3), dtype=np.float64),
        virial=np.arange(9, dtype=np.float64),
        virial_order="row_major",
        use_numbers_only=use_numbers_only,
    )

    converted = as_ase_atoms(slab)
    assert tuple(bool(x) for x in converted.pbc) == (True, True, False)
    np.testing.assert_allclose(converted.arrays["spin"], spin)

    cleaned = clean_seed(slab)
    assert tuple(bool(x) for x in cleaned.pbc) == (True, True, False)
    np.testing.assert_allclose(cleaned.arrays["spin"], spin)
    assert "mforce" not in cleaned.arrays
    assert "virial" not in cleaned.info

    spec = DiagnosticSpec(
        kind=kind,
        low=0.8 if kind == "spin_magnitude" else -0.2,
        high=1.2 if kind == "spin_magnitude" else 0.2,
        derivative_step=0.01,
        abs_tolerance=1e-6,
        rel_tolerance=1e-4,
        variable_moments=True,
    )
    # Direct validation & encoding directly from Structure must succeed.
    spec.validate(slab)
    encoded_frames = read_frames(encode_experiment(slab, spec))
    protocol = DiagnosticProtocol()
    assert protocol.check(encoded_frames) == []

    predictor = _AnalyticSlabSpinPredictor()
    evaluation = protocol.evaluate(predictor, encoded_frames)
    assert evaluation.metrics["check_failures"] == 0
    assert evaluation.details["checks"][0]["status"] == "pass"
    assert predictor.seen_frames
    for seen in predictor.seen_frames:
        assert tuple(bool(x) for x in seen.pbc) == (True, True, False)
        np.testing.assert_allclose(seen.cell.array, slab.lattice, atol=1e-5)


def test_diagnostic_rejects_structure_with_only_mforce_and_no_spin():
    slab_only_mforce = _make_structure(
        pbc="T T F",
        spin=None,
        mforce=np.array([[0.0, 0.0, 0.1], [0.0, 0.0, -0.1]], dtype=np.float64),
    )
    spec = DiagnosticSpec(kind="spin_angle", low=-0.2, high=0.2)
    with pytest.raises(ValueError, match="3D magnetic moments"):
        encode_experiment(slab_only_mforce, spec)


# ---------------------------------------------------------------------------
# 3. MagneticResponseScanOperation label invalidation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "params",
    [
        LocalMagneticResponseParams(
            response_kind="Single-spin tilt",
            coordinate_scan_deg="-2,0,2",
            target_mode="Explicit indices",
            target_indices="1",
            rotation_axis=(0.0, 1.0, 0.0),
        ),
        LocalMagneticResponseParams(
            response_kind="Atom pair canting",
            coordinate_scan_deg="-2,0,2",
            pair_left_indices="1",
            pair_right_indices="2",
            rotation_axis=(0.0, 1.0, 0.0),
        ),
        LocalMagneticResponseParams(
            response_kind="Group pair canting",
            coordinate_scan_deg="-2,0,2",
            group_a="A",
            group_b="B",
            rotation_axis=(0.0, 1.0, 0.0),
        ),
        LocalMagneticResponseParams(
            response_kind="Moment magnitude",
            moment_scale_scan="0.9,1.0,1.1",
            target_mode="Explicit indices",
            target_indices="1",
        ),
    ],
)
def test_generate_local_clears_stale_dft_labels_on_non_reference_frames(params):
    seed = _labelled_magnetic_atoms()
    operation = MagneticResponseScanOperation()

    direct_outputs = operation.generate_local(seed, params)
    run_outputs = MagneticResponseScanOperation().run_structure(seed, params)

    for outputs in (direct_outputs, run_outputs):
        assert len(outputs) == 3
        assert audit_response_groups(outputs)["invalid_groups"] == {}
        assert len(ResponseManifest.from_dataset(outputs).records) == 3
        for frame in outputs:
            assert frame.info["source_note"] == "keep-me"
            assert "spin" in frame.arrays and "initial_magmoms" in frame.arrays
            if frame.info["response_branch"] == "reference":
                assert frame.info["energy"] == -12.5
                assert "mforce" in frame.arrays
                assert "force_mag" in frame.arrays
            else:
                assert frame.calc is None
                assert not {"energy", "free_energy", "virial", "stress"}.intersection(frame.info)
                assert not {"force", "forces", "mforce", "force_mag", "charges", "spin_tangent"}.intersection(
                    frame.arrays
                )

    # Input structure remains untouched.
    assert seed.info["energy"] == -12.5
    assert "mforce" in seed.arrays


@pytest.mark.parametrize(
    "structural_mode",
    [
        "Isotropic volume",
        "Uniaxial strain",
        "Biaxial strain",
        "Symmetric shear",
        "Bain / tetragonal",
    ],
)
def test_generate_magnetoelastic_clears_stale_dft_labels_on_strained_or_rotated_frames(structural_mode):
    seed = _labelled_magnetic_atoms(nonorthogonal=True)
    params = MagnetoelasticResponseParams(
        structural_mode=structural_mode,
        structural_scan="-0.02,0,0.02",
        spin_scan_deg="-2,0,2",
        rotation_axis=(0.0, 1.0, 0.0),
        strain_axis=(0.0, 0.0, 1.0),
        shear_direction=(0.0, 1.0, 0.0),
        bain_axis="c",
        target_indices="1",
    )
    operation = MagneticResponseScanOperation()
    outputs = operation.generate_magnetoelastic(seed, params)
    assert len(outputs) == 9
    assert audit_response_groups(outputs)["invalid_groups"] == {}
    manifest = ResponseManifest.from_dataset(outputs)
    record_by_task = {record.task_id: record for record in manifest.records}

    reference_labelled_count = 0
    for frame in outputs:
        record = record_by_task[frame.info["response_task_id"]]
        strain = float(record.metadata["structural_coordinate"])
        angle = float(frame.info["response_coordinate"])
        assert frame.info["source_note"] == "keep-me"
        assert "spin" in frame.arrays
        if abs(strain) == 0.0 and abs(angle) == 0.0:
            reference_labelled_count += 1
            assert frame.info["energy"] == -12.5
            assert "mforce" in frame.arrays
        else:
            # Both strained angle==0 frames and rotated frames must have labels cleared!
            assert frame.calc is None
            assert not {"energy", "free_energy", "virial", "stress"}.intersection(frame.info)
            assert not {"force", "forces", "mforce", "force_mag", "charges", "spin_tangent"}.intersection(
                frame.arrays
            )

    assert reference_labelled_count == 1
    assert seed.info["energy"] == -12.5
    assert "force_mag" in seed.arrays


# ---------------------------------------------------------------------------
# 4. Species-change label invalidation & swap_atoms_with_state
# ---------------------------------------------------------------------------


def test_invalidate_species_change_labels_defaults_to_clearing_species_state():
    atoms = _labelled_magnetic_atoms()
    atoms.set_initial_charges([0.3, -0.3])

    returned = invalidate_species_change_labels(atoms)
    assert returned is atoms
    assert atoms.calc is None
    assert not {"energy", "free_energy", "virial", "stress"}.intersection(atoms.info)
    assert not {
        "force", "forces", "mforce", "force_mag", "charges", "spin_tangent",
        "spin", "initial_magmoms", "initial_charges",
    }.intersection(atoms.arrays)
    assert atoms.info["source_note"] == "keep-me"
    np.testing.assert_array_equal(atoms.arrays["group"], np.asarray(["A", "B"]))

    # Explicit opt-out keeps species initialization while dropping reference labels.
    atoms_keep = _labelled_magnetic_atoms()
    atoms_keep.set_initial_charges([0.3, -0.3])
    invalidate_species_change_labels(atoms_keep, clear_species_initialization=False)
    assert not {"energy", "virial"}.intersection(atoms_keep.info)
    assert not {"forces", "mforce", "force_mag"}.intersection(atoms_keep.arrays)
    assert {"spin", "initial_magmoms", "initial_charges"}.issubset(atoms_keep.arrays)


def test_swap_atoms_with_state_moves_species_and_state_and_clears_labels():
    atoms = Atoms(
        ["Fe", "Co", "Ni"],
        positions=[[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [3.0, 0.0, 0.0]],
        cell=[6.0, 6.0, 6.0],
        pbc=True,
    )
    spins = np.array([[0.0, 0.0, 2.2], [0.0, 0.0, 1.7], [0.0, 0.0, 0.6]], dtype=np.float64)
    charges = np.array([0.1, 0.2, -0.3], dtype=np.float64)
    masses = np.array([55.845, 58.933, 58.693], dtype=np.float64)
    set_initial_magmoms_safe(atoms, spins)
    atoms.set_initial_charges(charges)
    atoms.set_masses(masses)
    atoms.set_array("group", np.asarray(["L", "M", "R"]))
    atoms.info["energy"] = -20.0
    atoms.set_array("mforce", np.ones((3, 3), dtype=np.float64))
    atoms.calc = SinglePointCalculator(atoms, energy=-20.0)

    # Disjoint swap of site 0 (Fe) and site 2 (Ni).
    changed = swap_atoms_with_state(atoms, [0], [2])
    assert changed is True
    assert atoms.get_chemical_symbols() == ["Ni", "Co", "Fe"]
    np.testing.assert_array_equal(atoms.arrays["spin"], spins[[2, 1, 0]])
    np.testing.assert_array_equal(atoms.arrays["initial_magmoms"], spins[[2, 1, 0]])
    np.testing.assert_array_equal(atoms.arrays["initial_charges"], charges[[2, 1, 0]])
    np.testing.assert_array_equal(atoms.arrays["masses"], masses[[2, 1, 0]])
    # Site-bound group labels remain anchored to the spatial sites.
    np.testing.assert_array_equal(atoms.arrays["group"], np.asarray(["L", "M", "R"]))
    assert atoms.calc is None
    assert "energy" not in atoms.info
    assert "mforce" not in atoms.arrays

    # Overlapping sequential swap: (0<->1) then (1<->2) cycles [Ni, Co, Fe] -> [Co, Fe, Ni].
    assert swap_atoms_with_state(atoms, [0, 1], [1, 2]) is True
    assert atoms.get_chemical_symbols() == ["Co", "Fe", "Ni"]
    np.testing.assert_array_equal(atoms.arrays["spin"], spins[[1, 0, 2]])
    np.testing.assert_array_equal(atoms.arrays["initial_charges"], charges[[1, 0, 2]])

    # No-op swaps preserve labels and return False.
    atoms.info["energy"] = -19.0
    assert swap_atoms_with_state(atoms, [], []) is False
    assert swap_atoms_with_state(atoms, [1], [1]) is False
    assert atoms.info["energy"] == -19.0

    # Validation errors on bad arguments.
    with pytest.raises(ValueError):
        swap_atoms_with_state(atoms, [0, 1], [2])
    with pytest.raises(IndexError):
        swap_atoms_with_state(atoms, [0], [5])
    with pytest.raises(IndexError):
        swap_atoms_with_state(atoms, [-1], [0])


# ---------------------------------------------------------------------------
# 5. Magnetic data quality checks & spin_fingerprint
# ---------------------------------------------------------------------------


def test_audit_data_quality_catches_nonfinite_and_malformed_spin_and_mforce():
    valid = _make_structure(
        positions=((0.5, 0.5, 0.5), (2.5, 0.5, 0.5)),
        spin=[[0.0, 0.0, 2.0], [0.0, 0.0, -2.0]],
        mforce=[[0.0, 0.0, 0.1], [0.0, 0.0, -0.1]],
        force_mag=[[0.0, 0.0, 0.1], [0.0, 0.0, -0.1]],
    )
    nan_spin = _make_structure(
        positions=((0.6, 0.5, 0.5), (2.6, 0.5, 0.5)),
        spin=[[np.nan, 0.0, 2.0], [0.0, 0.0, -2.0]],
    )
    inf_mforce = _make_structure(
        positions=((0.7, 0.5, 0.5), (2.7, 0.5, 0.5)),
        spin=[[0.0, 0.0, 2.0], [0.0, 0.0, -2.0]],
        mforce=[[0.0, np.inf, 0.0], [0.0, 0.0, 0.0]],
    )
    inf_force_mag = _make_structure(
        positions=((0.8, 0.5, 0.5), (2.8, 0.5, 0.5)),
        force_mag=[[0.0, 0.0, -np.inf], [0.0, 0.0, 0.0]],
    )
    bad_shape_spin = _make_structure(
        positions=((0.9, 0.5, 0.5), (2.9, 0.5, 0.5)),
        spin=[[0.0, 2.0], [0.0, -2.0]],
    )
    bad_shape_mforce = _make_structure(
        positions=((1.0, 0.5, 0.5), (3.0, 0.5, 0.5)),
        mforce=[[0.0, 0.1]],
    )
    bad_dtype_force_mag = _make_structure(
        positions=((1.1, 0.5, 0.5), (3.1, 0.5, 0.5)),
        force_mag=np.array([[True, False, True], [False, True, False]], dtype=bool),
    )

    indexed = list(
        enumerate(
            [
                valid,
                nan_spin,
                inf_mforce,
                inf_force_mag,
                bad_shape_spin,
                bad_shape_mforce,
                bad_dtype_force_mag,
            ]
        )
    )
    _, slices, _ = audit_data_quality(indexed)
    findings = {item.id: item for item in slices}

    assert set(findings).issubset(
        {
            "data_quality:nonfinite_labels",
            "data_quality:invalid_label_shape",
            "data_quality:exact_duplicates",
            "data_quality:label_conflicts",
        }
    )
    assert findings["data_quality:nonfinite_labels"].finding_kind is AuditFindingKind.BLOCKER
    assert findings["data_quality:nonfinite_labels"].structure_indices == (1, 2, 3)
    assert findings["data_quality:invalid_label_shape"].finding_kind is AuditFindingKind.BLOCKER
    assert findings["data_quality:invalid_label_shape"].structure_indices == (4, 5, 6)
    assert 0 not in findings["data_quality:nonfinite_labels"].structure_indices
    assert 0 not in findings["data_quality:invalid_label_shape"].structure_indices


def test_spin_fingerprint_distinguishes_same_geometry_different_spins_without_changing_snapshot():
    # GeometrySnapshot constructor signature remains untouched.
    assert [f.name for f in fields(GeometrySnapshot)] == [
        "source_indices",
        "positions",
        "atom_offsets",
        "cells",
        "pbc",
        "atomic_numbers",
    ]

    fm = _make_structure(spin=[[0.0, 0.0, 2.0], [0.0, 0.0, 2.0]])
    afm = _make_structure(spin=[[0.0, 0.0, 2.0], [0.0, 0.0, -2.0]])
    fm_neg_zero = _make_structure(spin=[[-0.0, 0.0, 2.0], [0.0, -0.0, 2.0]])
    fm_with_mforce = _make_structure(
        spin=[[0.0, 0.0, 2.0], [0.0, 0.0, 2.0]],
        mforce=[[1.0, 2.0, 3.0], [-1.0, -2.0, -3.0]],
    )
    zero_spin = _make_structure(spin=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    no_spin = _make_structure(spin=None)
    nan_spin = _make_structure(spin=[[np.nan, 0.0, 2.0], [0.0, 0.0, 2.0]])

    # Geometry cache snapshots are identical for FM and AFM, but spin_fingerprint differs.
    snap_fm = StructureGeometryCache([fm]).snapshot([0])
    snap_afm = StructureGeometryCache([afm]).snapshot([0])
    np.testing.assert_array_equal(snap_fm.positions, snap_afm.positions)
    np.testing.assert_array_equal(snap_fm.cells, snap_afm.cells)

    fp_fm = spin_fingerprint([fm], [0])
    fp_afm = spin_fingerprint([afm], [0])
    fp_fm_neg_zero = spin_fingerprint([fm_neg_zero], [0])
    fp_fm_with_mforce = spin_fingerprint([fm_with_mforce], [0])
    fp_zero = spin_fingerprint([zero_spin], [0])
    fp_none = spin_fingerprint([no_spin], [0])
    fp_nan = spin_fingerprint([nan_spin], [0])

    assert len(fp_fm) == 64
    assert fp_fm != fp_afm
    assert fp_fm == fp_fm_neg_zero
    assert fp_fm == fp_fm_with_mforce
    assert fp_zero != fp_none
    assert fp_nan != fp_zero
    assert fp_nan != fp_none
    assert spin_fingerprint([fm, afm], [0, 1]) != spin_fingerprint([fm, afm], [1, 0])
    assert spin_fingerprint([fm, afm]) == spin_fingerprint([fm, afm], [0, 1])

    with pytest.raises(IndexError):
        spin_fingerprint([fm], [2])


def test_structure_init_preserves_float64_magnetic_fields_for_17_digit_write_under_float32():
    from io import StringIO

    from NepTrainKit.config import Config
    from NepTrainKit.core.types import DataPrecision

    prev = Config.get("nep", "data_precision")
    try:
        Config.set("nep", "data_precision", DataPrecision.FLOAT32)
        spin = np.array([[0.12345678901234567, -0.23456789012345678, 2.15]], dtype=np.float64)
        mforce = np.array([[1.2345678901234567e-6, -2.3456789012345678e-6, 3.5e-6]], dtype=np.float64)
        force_mag = np.array([[9.876543210987654e-7, -1.0e-16, 4.5e-6]], dtype=np.float64)
        structure = Structure(
            np.diag([4.0, 4.0, 4.0]),
            {
                "species": np.array(["Fe"], dtype=np.str_),
                "pos": np.array([[0.1, 0.2, 0.3]], dtype=np.float64),
                "spin": spin,
                "mforce": mforce,
                "force_mag": force_mag,
            },
            [
                {"name": "species", "type": "S", "count": 1},
                {"name": "pos", "type": "R", "count": 3},
                {"name": "spin", "type": "R", "count": 3},
                {"name": "mforce", "type": "R", "count": 3},
                {"name": "force_mag", "type": "R", "count": 3},
            ],
            {"pbc": "T T T"},
        )
        assert structure.positions.dtype == np.float32
        assert structure.atomic_properties["spin"].dtype == np.float64
        assert structure.atomic_properties["mforce"].dtype == np.float64
        assert structure.atomic_properties["force_mag"].dtype == np.float64

        buf = StringIO()
        structure.write(buf, atomic_float_digits=8)
        atom_line = buf.getvalue().splitlines()[2]
        tokens = atom_line.split()
        # pos uses 8 significant digits, while spin/mforce/force_mag round-trip at full float64 precision.
        np.testing.assert_array_equal(np.array([float(t) for t in tokens[4:7]]), spin[0])
        np.testing.assert_array_equal(np.array([float(t) for t in tokens[7:10]]), mforce[0])
        np.testing.assert_array_equal(np.array([float(t) for t in tokens[10:13]]), force_mag[0])
        assert format(float(spin[0, 0]), ".17g") in atom_line
        assert format(float(mforce[0, 0]), ".17g") in atom_line
        assert format(float(force_mag[0, 0]), ".17g") in atom_line
    finally:
        if prev is None:
            Config.delete("nep", "data_precision")
        else:
            Config.set("nep", "data_precision", prev)
