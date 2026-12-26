"""Tests for physics-aware MIC/SLERP dense curve interpolation and collision safety."""

from __future__ import annotations

from types import SimpleNamespace
import numpy as np
import pytest
from ase import Atoms
from ase.build import bcc110, bulk
from ase.calculators.singlepoint import SinglePointCalculator

from NepTrainKit.core.validation.dense_curve import build_dense_scan_plan, evaluate_dense_scan
from NepTrainKit.core.validation.protocols.response import ReferenceResponseProtocol, suggest_response_settings
from test_validation_framework import _import, eos_frames, make_service as make_service


def _slip_frames(points: int = 5) -> list[Atoms]:
    slab = bcc110("Fe", size=(1, 2, 6), a=2.866, vacuum=8.0, periodic=True)
    slab.pbc = [True, True, True]
    z = slab.positions[:, 2]
    upper = z > 0.5 * (z.min() + z.max())
    b_vec = 0.5 * (slab.cell[0] + 0.5 * slab.cell[1])
    frames = []
    for lam in np.linspace(0.0, 1.0, points):
        fr = slab.copy()
        fr.positions[upper] += float(lam) * b_vec
        fr.wrap()
        fr.info["slip_frac"] = round(float(lam), 6)
        fr.calc = SinglePointCalculator(fr, energy=-97.0 + 0.5 * np.sin(np.pi * lam) ** 2)
        frames.append(fr)
    return frames


def test_slip_curve_auto_detects_scan_and_builds_mic_dense_plan():
    frames = _slip_frames(points=5)
    spec = suggest_response_settings(frames)
    assert spec["mode"] == "scan"
    assert spec["x_field"] == "slip_frac"

    summary = ReferenceResponseProtocol(spec).summarize_reference(frames)
    benchmark = {"id": "slip-1", "protocol": "response", "summary": summary}
    plan, reason = build_dense_scan_plan(benchmark, frames, target_points=33)
    assert plan is not None and reason == ""
    assert len(plan.branches) == 1
    branch = plan.branches[0]
    assert len(branch.frames) >= 33
    assert branch.xs[0] == pytest.approx(0.0)
    assert branch.xs[-1] == pytest.approx(1.0)
    # Every interpolated frame stays collision-free across periodic boundaries
    for fr in branch.frames:
        dists = fr.get_all_distances(mic=True)
        np.fill_diagonal(dists, np.inf)
        assert float(np.min(dists)) > 2.0


def test_dense_plan_interpolates_magnetic_moments_via_slerp():
    frames = []
    for angle in (0.0, 45.0, 90.0):
        rad = np.deg2rad(angle)
        a = bulk("Fe", "bcc", a=2.866, cubic=True)
        m = np.array([[2.2 * np.sin(rad), 0.0, 2.2 * np.cos(rad)]] * 2)
        a.arrays["spin"] = m
        a.info["coord"] = angle
        a.calc = SinglePointCalculator(a, energy=-16.6 + 0.01 * np.sin(rad) ** 2)
        frames.append(a)
    spec = {"mode": "scan", "x_field": "coord", "quantity": "energy"}
    summary = ReferenceResponseProtocol(spec).summarize_reference(frames)
    plan, reason = build_dense_scan_plan({"id": "spin-1", "protocol": "response", "summary": summary}, frames, target_points=19)
    assert plan is not None and reason == ""
    # SLERP preserves spin magnitude (~2.2) on every intermediate frame (linear interpolation would shrink it!)
    for fr in plan.branches[0].frames:
        mags = np.linalg.norm(fr.arrays["spin"], axis=-1)
        assert np.allclose(mags, 2.2, atol=1e-5)


def test_dense_plan_rejects_overlapping_interpolated_atoms():
    # Two frames where atoms cross directly through each other at t=0.5 -> must refuse dense curve!
    a0 = Atoms("Fe2", positions=[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], cell=[10.0, 10.0, 10.0], pbc=True)
    a1 = Atoms("Fe2", positions=[[2.0, 0.0, 0.0], [0.0, 0.0, 0.0]], cell=[10.0, 10.0, 10.0], pbc=True)
    for idx, a in enumerate((a0, a1)):
        a.info["coord"] = float(idx)
        a.calc = SinglePointCalculator(a, energy=-10.0 - 0.1 * idx)
    spec = {"mode": "scan", "x_field": "coord", "quantity": "energy"}
    summary = ReferenceResponseProtocol(spec).summarize_reference([a0, a1])
    plan, reason = build_dense_scan_plan({"id": "bad-1", "protocol": "response", "summary": summary}, [a0, a1], target_points=11)
    assert plan is None
    assert "overlapping" in reason.lower()


def test_dense_plan_eos_evaluation_does_not_mutate_stored_runs(make_service, tmp_path):
    service = make_service()
    eos = _import(service, tmp_path, eos_frames(), "PbTe EOS", protocol="eos")
    m_path = tmp_path / "nep.txt"
    m_path.write_text("nep4 2 Te Pb\ncutoff 8 4 74 10\n", encoding="utf-8")
    from NepTrainKit.core.dataset.services import ProjectService
    proj = ProjectService(service.db).create_project("PbTe")
    model = service.capture_model(m_path, project_id=proj.id, name="v1")

    # No stored run before dense preview
    assert service.latest_run(model["id"], eos["id"]) is None
    # Use a simple predictor that computes smooth quadratic volume energy
    def smooth_factory(_path, _backend):
        class _P:
            def predict(self, frames):
                e = np.array([-4.0 * len(a) + 0.02 * (a.get_volume() / len(a) - 33.7) ** 2 for a in frames])
                f = np.zeros((sum(len(a) for a in frames), 3))
                v = np.zeros((len(frames), 9))
                return SimpleNamespace(energy=e, structure_energies=e, forces=f, atomic_forces=f, virial=v, structure_virials=v)
            def close(self):
                pass
        return _P()

    service.predictor_factory = smooth_factory
    curves, err = evaluate_dense_scan(service, [model["id"]], eos, target_points=31)
    assert err == ""
    assert model["id"] in curves
    xs, ys = curves[model["id"]][eos["id"]]
    assert len(xs) >= 31 and len(xs) == len(ys)
    # Strictly display-only: must NEVER create or mutate stored runs!
    assert service.latest_run(model["id"], eos["id"]) is None


def test_dense_plan_rejects_strictly_antiparallel_spins():
    frames = []
    for idx, sign in enumerate((1.0, -1.0)):
        a = bulk("Fe", "bcc", a=2.866, cubic=True)
        a.arrays["spin"] = np.array([[0.0, 0.0, 2.2 * sign]] * 2)
        a.info["coord"] = float(idx)
        a.calc = SinglePointCalculator(a, energy=-16.6 + 0.02 * idx)
        frames.append(a)
    spec = {"mode": "scan", "x_field": "coord", "quantity": "energy"}
    summary = ReferenceResponseProtocol(spec).summarize_reference(frames)
    plan, reason = build_dense_scan_plan(
        {"id": "spin-anti", "protocol": "response", "summary": summary}, frames, target_points=11
    )
    assert plan is None
    assert "antiparallel" in reason.lower()
