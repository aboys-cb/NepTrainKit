from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from NepTrainKit.core.audit import AuditFindingKind, MagneticInventory, PhaseInventory, build_training_set_audit
from NepTrainKit.core.audit.data_quality import audit_data_quality
from NepTrainKit.core.audit.engine import complete_structure_evidence
from NepTrainKit.core.io.base import NepPlotData, StructureData
from NepTrainKit.core.structure import Structure


def _structure(
    elements=("Fe",),
    positions=((1.0, 1.0, 1.0),),
    *,
    cell=None,
    pbc="T T T",
    energy=-1.0,
    forces=None,
    spin=None,
    mforce=None,
):
    lattice = np.eye(3) * 5.0 if cell is None else np.asarray(cell, dtype=np.float64)
    atomic_properties = {
        "species": np.asarray(elements),
        "pos": np.asarray(positions, dtype=np.float64),
    }
    properties = [
        {"name": "species", "type": "S", "count": 1},
        {"name": "pos", "type": "R", "count": 3},
    ]
    if forces is not None:
        atomic_properties["force"] = np.asarray(forces, dtype=np.float64)
        properties.append({"name": "force", "type": "R", "count": 3})
    if spin is not None:
        atomic_properties["spin"] = np.asarray(spin, dtype=np.float64)
        properties.append({"name": "spin", "type": "R", "count": 3})
    if mforce is not None:
        atomic_properties["mforce"] = np.asarray(mforce, dtype=np.float64)
        properties.append({"name": "mforce", "type": "R", "count": 3})
    additional_fields = {"pbc": pbc, "Config_type": "fixture"}
    if energy is not None:
        additional_fields["energy"] = energy
    return Structure(lattice, atomic_properties, properties, additional_fields)


def _run(structures):
    values = np.asarray(structures, dtype=object)
    dataset = SimpleNamespace(
        structure=SimpleNamespace(
            all_data=values,
            now_indices=np.arange(len(values), dtype=np.int32),
        ),
        nep_txt_path=None,
    )
    return build_training_set_audit(dataset, dataset_id="quality-fixture")


def test_engine_attaches_versioned_phase_inventory_and_cache_state():
    structure_data = StructureData([_structure()])
    dataset = SimpleNamespace(
        structure=structure_data,
        nep_txt_path=None,
    )
    phase_inventory = PhaseInventory(
        schema_version="phase-inventory-v2",
        method_id="adaptive-cna-ordering-v1",
        reference_bank_id="aflow-l12-laves-v1",
        analysis_strategy="all-structures-v1",
        source_structure_count=1,
        analyzed_structure_count=1,
        analyzed_atom_count=1,
        composition_points=(),
    )

    with patch(
        "NepTrainKit.core.audit.engine.build_phase_inventory",
        return_value=(phase_inventory, True),
    ):
        run = build_training_set_audit(dataset, dataset_id="phase-fixture")

    assert run.phase_inventory is phase_inventory
    assert run.overview_metrics["phase_inventory"] == {
        "available": True,
        "status": "complete",
        "cache_hit": True,
        "analyzed_structures": 1,
    }
    assert "phase_inventory" in run.overview_metrics["timings_ms"]["stages"]


def test_engine_can_defer_complete_phase_analysis_for_the_desktop_page():
    structure_data = StructureData([_structure()])
    dataset = SimpleNamespace(structure=structure_data, nep_txt_path=None)

    with patch("NepTrainKit.core.audit.engine.build_phase_inventory") as phase_mock:
        run = build_training_set_audit(
            dataset,
            dataset_id="deferred-phase-fixture",
            include_phase_inventory=False,
        )

    phase_mock.assert_not_called()
    assert run.phase_inventory is None
    assert run.overview_metrics["phase_inventory"] == {
        "available": False,
        "status": "pending",
        "cache_hit": False,
        "analyzed_structures": 0,
    }


def test_deferred_evidence_keeps_magnetic_result_when_phase_fails():
    dataset = SimpleNamespace(structure=StructureData([_structure()]), nep_txt_path=None)
    pending = build_training_set_audit(
        dataset, include_phase_inventory=False, include_magnetic_inventory=False,
    )
    magnetic = MagneticInventory(
        schema_version="magnetic-inventory-v3", method_id="spin-order-layer-afm-v3",
        analysis_strategy="all-spin-structures-v1", source_structure_count=1,
        analyzed_structure_count=1, missing_spin_count=0, composition_points=(),
    )
    with (
        patch("NepTrainKit.core.audit.engine.build_phase_inventory", side_effect=RuntimeError("phase failed")),
        patch("NepTrainKit.core.audit.engine.build_magnetic_inventory", return_value=(magnetic, False)),
    ):
        completed = complete_structure_evidence(dataset, pending)

    assert completed.phase_inventory is None
    assert completed.overview_metrics["phase_inventory"]["status"] == "unavailable"
    assert completed.magnetic_inventory is magnetic
    assert completed.overview_metrics["magnetic_inventory"]["status"] == "complete"


def test_quick_check_reports_real_data_contract_failures():
    valid = _structure(positions=((0.5, 0.5, 0.5),))

    nonfinite_geometry = _structure(positions=((1.0, 1.0, 1.0),))
    nonfinite_geometry.atomic_properties["pos"][0, 0] = np.nan

    invalid_cell = _structure(
        positions=((1.5, 1.5, 1.5),),
        cell=np.zeros((3, 3)),
    )
    unknown_element = _structure(elements=("Xx",), positions=((2.0, 2.0, 2.0),))

    invalid_force_shape = _structure(
        positions=((2.5, 2.5, 2.5),),
        forces=((0.0, 0.0, 0.0),),
    )
    invalid_force_shape.atomic_properties["force"] = np.zeros((1, 2))

    nonfinite_label = _structure(positions=((3.0, 3.0, 3.0),), energy=float("nan"))
    short_distance = _structure(
        elements=("Fe", "Fe"),
        positions=((3.5, 3.5, 3.5), (3.6, 3.5, 3.5)),
    )
    duplicate_a = _structure(positions=((4.0, 4.0, 4.0),), energy=-1.0)
    duplicate_b = _structure(positions=((4.0, 4.0, 4.0),), energy=-2.0)

    run = _run(
        [
            valid,
            nonfinite_geometry,
            invalid_cell,
            unknown_element,
            invalid_force_shape,
            nonfinite_label,
            short_distance,
            duplicate_a,
            duplicate_b,
        ]
    )
    findings = {finding.id: finding for finding in run.findings}

    assert findings["data_quality:nonfinite_geometry"].structure_indices == (1,)
    assert findings["data_quality:invalid_cell"].structure_indices == (2,)
    assert findings["data_quality:unknown_elements"].structure_indices == (3,)
    assert findings["data_quality:invalid_label_shape"].structure_indices == (4,)
    assert findings["data_quality:nonfinite_labels"].structure_indices == (5,)
    assert findings["data_quality:short_distance"].structure_indices == (6,)
    assert findings["data_quality:label_conflicts"].structure_indices == (7, 8)
    assert findings["data_quality:label_conflicts"].kind is AuditFindingKind.BLOCKER
    assert findings["data_quality:exact_duplicates"].structure_indices == (7, 8)
    assert findings["data_quality:exact_duplicates"].kind is AuditFindingKind.REVIEW


def test_real_dataset_audit_reuses_structure_geometry_snapshot():
    structures = [
        _structure(elements=("Fe", "Ni"), positions=((1.0, 1.0, 1.0), (3.0, 1.0, 1.0))),
        _structure(elements=("Fe", "Ni"), positions=((1.0, 1.0, 1.0), (1.1, 1.0, 1.0))),
    ]
    structure_data = StructureData(structures)
    dataset = SimpleNamespace(
        structure=structure_data,
        nep_txt_path=None,
        data_xyz_path="",
    )

    with patch.object(
        structure_data,
        "geometry_snapshot",
        wraps=structure_data.geometry_snapshot,
    ) as snapshot_spy:
        run = build_training_set_audit(dataset, dataset_id="cached-geometry")

    short = next(finding for finding in run.findings if finding.id == "data_quality:short_distance")
    assert short.structure_indices == (1,)
    assert snapshot_spy.call_count >= 2


def test_partial_periodic_cell_is_valid_when_periodic_vectors_are_independent():
    slab_cell = np.asarray(
        [
            [5.0, 0.0, 0.0],
            [0.0, 5.0, 0.0],
            [0.0, 0.0, 0.0],
        ]
    )

    run = _run([_structure(cell=slab_cell, pbc="T T F")])

    blocker_ids = {
        finding.id for finding in run.findings if finding.kind is AuditFindingKind.BLOCKER
    }
    assert "data_quality:invalid_cell" not in blocker_ids


def test_duplicate_label_roundoff_is_not_reported_as_a_conflict():
    first = _structure(
        positions=((2.0, 2.0, 2.0),),
        energy=-100.0,
        forces=((0.01, 0.02, 0.03),),
    )
    second = _structure(
        positions=((2.0, 2.0, 2.0),),
        energy=-100.0 + 1.0e-6,
        forces=((0.010004, 0.019996, 0.030004),),
    )
    first.virial = np.zeros(9)
    second.virial = np.full(9, 5.0e-5)

    run = _run([first, second])
    finding_ids = {finding.id for finding in run.findings}

    assert "data_quality:exact_duplicates" in finding_ids
    assert "data_quality:label_conflicts" not in finding_ids


def test_materialized_energy_array_checks_reference_columns_only():
    structures = [
        _structure(positions=((1.0, 1.0, 1.0),), energy=-1.0),
        _structure(positions=((2.0, 2.0, 2.0),), energy=-2.0),
    ]
    energy = NepPlotData(
        np.asarray(
            [
                [np.nan, -1.0],
                [0.0, np.nan],
            ]
        ),
        title="energy",
    )
    result_data = SimpleNamespace(energy=energy, virial=None, _force_vector_dataset=None)

    _, slices, _ = audit_data_quality(
        list(enumerate(structures)),
        result_data=result_data,
    )
    findings = {finding.id: finding for finding in slices}

    assert findings["data_quality:nonfinite_labels"].structure_indices == (1,)


def test_same_geometry_with_distinct_spins_is_not_duplicate_or_conflict():
    positions = ((0.0, 0.0, 0.0), (2.5, 2.5, 2.5))
    fm = _structure(
        elements=("Fe", "Fe"),
        positions=positions,
        energy=-16.4,
        forces=((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        spin=((0.0, 0.0, 2.2), (0.0, 0.0, 2.2)),
        mforce=((0.0, 0.0, 0.01), (0.0, 0.0, 0.01)),
    )
    afm = _structure(
        elements=("Fe", "Fe"),
        positions=positions,
        energy=-15.9,
        forces=((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        spin=((0.0, 0.0, 2.2), (0.0, 0.0, -2.2)),
        mforce=((0.0, 0.0, -0.05), (0.0, 0.0, 0.05)),
    )
    canted = _structure(
        elements=("Fe", "Fe"),
        positions=positions,
        energy=-16.1,
        forces=((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        spin=((1.5, 0.0, 1.5), (0.0, 1.5, 1.5)),
        mforce=((0.02, 0.0, -0.02), (0.0, 0.02, -0.02)),
    )

    run = _run([fm, afm, canted])
    finding_ids = {finding.id for finding in run.findings}
    dq = run.overview_metrics["data_quality"]

    assert "data_quality:exact_duplicates" not in finding_ids
    assert "data_quality:label_conflicts" not in finding_ids
    assert dq["duplicate_group_count"] == 0
    assert dq["clean_duplicate_groups"] == ()
    assert dq["redundant_duplicate_indices"] == ()


def test_same_geometry_and_spin_splits_clean_duplicates_from_mforce_conflicts():
    positions_a = ((0.0, 0.0, 0.0), (2.5, 2.5, 2.5))
    positions_b = ((0.1, 0.0, 0.0), (2.6, 2.5, 2.5))
    spin = ((0.0, 0.0, 2.2), (0.0, 0.0, 2.2))

    # Group A (0, 1): identical geometry & spin, identical energy/force, conflicting mforce -> BLOCKER, NOT clean duplicate
    conflict_0 = _structure(
        elements=("Fe", "Fe"),
        positions=positions_a,
        energy=-16.4,
        forces=((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        spin=spin,
        mforce=((0.0, 0.0, 0.01), (0.0, 0.0, 0.01)),
    )
    conflict_1 = _structure(
        elements=("Fe", "Fe"),
        positions=positions_a,
        energy=-16.4,
        forces=((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        spin=spin,
        mforce=((0.0, 0.0, 0.50), (0.0, 0.0, -0.50)),
    )

    # Group B (2, 3): identical geometry, spin, energy, force, mforce -> clean redundant copy (index 3 only)
    clean_2 = _structure(
        elements=("Fe", "Fe"),
        positions=positions_b,
        energy=-16.3,
        forces=((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        spin=spin,
        mforce=((0.0, 0.0, 0.02), (0.0, 0.0, 0.02)),
    )
    clean_3 = _structure(
        elements=("Fe", "Fe"),
        positions=positions_b,
        energy=-16.3,
        forces=((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        spin=spin,
        mforce=((0.0, 0.0, 0.02), (0.0, 0.0, 0.02)),
    )

    run = _run([conflict_0, conflict_1, clean_2, clean_3])
    findings = {finding.id: finding for finding in run.findings}
    dq = run.overview_metrics["data_quality"]

    assert findings["data_quality:label_conflicts"].kind is AuditFindingKind.BLOCKER
    assert findings["data_quality:label_conflicts"].structure_indices == (0, 1)
    assert "data_quality:exact_duplicates" in findings
    assert dq["clean_duplicate_groups"] == ((2, 3),)
    assert dq["redundant_duplicate_indices"] == (3,)
    assert len(dq["label_conflict_groups"]) == 1
    conflict_group = dq["label_conflict_groups"][0]
    assert conflict_group["indices"] == (0, 1)
    assert conflict_group["fields"] == ("mforce",)
    assert conflict_group["delta_e_mev_per_atom"] is None
    assert conflict_group["delta_mf_max"] == 0.51
    assert dq["label_conflict_summary"]["group_count"] == 1
    assert dq["label_conflict_summary"]["field_counts"] == {"mforce": 1}


def test_label_conflict_groups_sort_worst_first_and_record_cross_tag_deltas():
    pos_small = ((0.0, 0.0, 0.0), (2.5, 2.5, 2.5))
    pos_large = ((0.2, 0.0, 0.0), (2.7, 2.5, 2.5))
    spin = ((0.0, 0.0, 2.2), (0.0, 0.0, 2.2))

    # Small same-tag conflict: ΔE = 0.002 eV on 2 atoms -> 1.0 meV/atom
    s0 = _structure(
        elements=("Fe", "Fe"),
        positions=pos_small,
        energy=-16.000,
        forces=((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        spin=spin,
    )
    s0.tag = "bcc"
    s1 = _structure(
        elements=("Fe", "Fe"),
        positions=pos_small,
        energy=-16.002,
        forces=((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        spin=spin,
    )
    s1.tag = "bcc"

    # Large cross-tag conflict: ΔE = 0.200 eV on 2 atoms -> 100.0 meV/atom, ΔF = 0.8 eV/Å
    s2 = _structure(
        elements=("Fe", "Fe"),
        positions=pos_large,
        energy=-16.000,
        forces=((0.1, 0.0, 0.0), (-0.1, 0.0, 0.0)),
        spin=spin,
    )
    s2.tag = "fcc"
    s3 = _structure(
        elements=("Fe", "Fe"),
        positions=pos_large,
        energy=-15.800,
        forces=((0.9, 0.0, 0.0), (-0.9, 0.0, 0.0)),
        spin=spin,
    )
    s3.tag = "fcc-lcao"

    run = _run([s0, s1, s2, s3])
    dq = run.overview_metrics["data_quality"]
    groups = dq["label_conflict_groups"]
    summary = dq["label_conflict_summary"]

    assert len(groups) == 2
    assert groups[0]["indices"] == (2, 3)
    assert groups[0]["config_types"] == ("fcc", "fcc-lcao")
    assert groups[0]["delta_e_mev_per_atom"] == 100.0
    assert groups[0]["delta_f_max"] == 0.8
    assert groups[1]["indices"] == (0, 1)
    assert groups[1]["config_types"] == ("bcc",)
    assert groups[1]["delta_e_mev_per_atom"] == 1.0
    assert summary["group_count"] == 2
    assert summary["cross_tag_group_count"] == 1
    assert summary["max_delta_e_mev_per_atom"] == 100.0
    assert summary["max_delta_f"] == 0.8


def test_duplicate_selection_requires_equal_valid_label_coverage():
    spin = [[0, 0, 2]]
    incomplete = _structure(spin=spin)
    complete = _structure(spin=spin, mforce=[[0.1, 0, 0]])
    other = _structure(spin=spin, forces=[[1, 0, 0]])
    broken = _structure(spin=spin, energy=float("nan"))
    for frames in ((incomplete, complete), (complete, incomplete), (other, complete), (broken, incomplete)):
        _, _, quality = audit_data_quality(list(enumerate(frames)))
        assert quality["duplicate_groups"] == ((0, 1),)
        assert quality["clean_duplicate_groups"] == ()
        assert quality["redundant_duplicate_indices"] == ()


def test_duplicate_virials_compare_full_tensor_and_expand_symmetric_six():
    a, b = _structure(), _structure()
    a.virial = [1, 2, 3, 4, 5, 6]
    b.virial = [1, 4, 6, 4, 2, 5, 6, 5, 3]
    frames = [(3, a), (7, b)]
    assert audit_data_quality(frames)[2]["redundant_duplicate_indices"] == (7,)
    b.virial[3] += 2
    quality = audit_data_quality(frames)[2]
    assert quality["redundant_duplicate_indices"] == ()
    assert quality["label_conflict_groups"][0]["delta_v_max"] == 2


def test_spin_coverage_counts_active_sites_independently_of_mforce():
    spin = [[0, 0, 2]]
    complete = _structure(spin=spin, mforce=[[0, 0, 0]])
    missing = _structure(spin=spin)
    invalid = _structure(spin=spin, mforce=[[np.nan, 0, 0]])
    zero = _structure(spin=[[0, 0, 0]], mforce=[[0, 0, 0]])
    _, slices, quality = audit_data_quality(list(enumerate([complete, missing, invalid, zero])))
    assert quality["spin_active_count"] == 3
    assert quality["mforce_complete_count"] == 1
    assert quality["missing_mforce_on_spin_count"] == 1
    assert next(s for s in slices if s.id.endswith(":missing_mforce_on_spin")).structure_indices == (1,)
    _, slices, quality = audit_data_quality([(1, missing)])
    assert quality["missing_mforce_on_spin_count"] == 1
    assert not any(s.id.endswith(":missing_mforce_on_spin") for s in slices)


def test_pair_minimum_and_histogram_cover_unsampled_frame_and_fallback_tail():
    from NepTrainKit.core.audit.data_quality import _compute_pair_r_min_summary

    for n, status in ((8000, 3), (2002, 1)):
        positions = [np.array([[0., 0., 0.], [2., 0., 0.]])] * n
        positions[-1] = np.array([[0., 0., 0.], [0.25, 0., 0.]])
        summary, plot, contacts = _compute_pair_r_min_summary(
            range(n), [("Fe", "Co")] * n, positions, [np.eye(3) * 10] * n,
            [np.zeros(3, dtype=bool)] * n, [status] * n,
        )
        assert contacts == {n - 1: (0.25, "Co-Fe")}
        pair = summary["pairs"]["Co-Fe"]
        assert (pair["r_min"], pair["min_frame_index"], pair["pair_count"]) == (0.25, n - 1, n)
        assert sum(plot["series"][0]["counts"]) == n
        assert plot["series"][0]["bin_edges"][0] <= 0.25


@pytest.mark.parametrize("force_python", [False, True])
def test_short_distance_details_include_coincident_atoms_and_slab_images(monkeypatch, force_python):
    if force_python:
        monkeypatch.setattr("NepTrainKit.core.audit.neighbor_scan._native_scan", None)
    frames = [
        (5, _structure(("Fe", "Ni"), ((0, 0, 0), (0, 0, 0)))),
        (8, _structure(("Fe", "Co"), ((0, 0, 0), (4.75, 0, 0)),
                       cell=np.diag([5., 5., 0.]), pbc="T T F")),
    ]
    _, slices, quality = audit_data_quality(frames)
    assert next(s for s in slices if s.id.endswith(":short_distance")).structure_indices == (5, 8)
    assert [(r["index"], r["pair"], r["r_min"]) for r in quality["short_distance_rows"]] == [
        (5, "Fe-Ni", 0.), (8, "Co-Fe", 0.25)]
    assert quality["pair_r_min"]["pairs"]["Fe-Ni"]["r_min"] == 0.
    assert quality["pair_r_min"]["pairs"]["Co-Fe"]["r_min"] == 0.25


def test_failed_slab_search_marks_partial_coverage_without_losing_other_contacts():
    from NepTrainKit.core.audit.result import AuditStatus

    frames = [
        (3, _structure(("Fe", "Co"), ((0, 0, 0), (1, 0, 0)),
                       cell=np.diag([5., 5., 0.]), pbc="T T F")),
        (7, _structure(("Fe", "Fe"), ((0, 0, 0), (0.25, 0, 0)), pbc="F F F")),
    ]
    with patch("NepTrainKit.core.audit.data_quality.primitive_neighbor_list", side_effect=ValueError):
        dimension, _, quality = audit_data_quality(frames)
    assert dimension.status == AuditStatus.PARTIAL
    assert quality["pair_r_min"]["unavailable_indices"] == (3,)
    assert quality["short_distance_rows"][0]["index"] == 7
