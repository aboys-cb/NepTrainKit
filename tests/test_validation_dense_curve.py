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


def test_slab_wraps_only_periodic_directions_and_requires_matching_anchors():
    frames = [Atoms("Fe", positions=[p], cell=[10] * 3, pbc=[True, True, False])
              for p in ([9, 0, 1], [1, 0, 9])]
    for idx, a in enumerate(frames):
        a.info["coord"] = float(idx)
        a.calc = SinglePointCalculator(a, energy=-10.0 - 0.1 * idx)
    spec = {"mode": "scan", "x_field": "coord", "quantity": "energy"}
    benchmark = {"id": "slab", "protocol": "response",
                 "summary": ReferenceResponseProtocol(spec).summarize_reference(frames)}
    plan, reason = build_dense_scan_plan(benchmark, frames, target_points=13)
    assert not reason
    assert plan.branches[0].frames[6].positions[0] == pytest.approx([10, 0, 5])
    frames[1].pbc = True
    assert "periodic" in build_dense_scan_plan(benchmark, frames)[1]
    frames[1].pbc = frames[0].pbc
    for i, fr in enumerate(frames):
        fr.arrays["id"] = np.array([i])
    assert "ordering" in build_dense_scan_plan(benchmark, frames)[1]


def test_dense_prediction_failures_stay_visible_per_model(make_service, tmp_path):
    from test_validation_ui import _capture
    service = make_service()
    eos = _import(service, tmp_path, eos_frames(), "eos")
    model = _capture(service, tmp_path, "broken")
    service.predictor_factory = lambda *_: SimpleNamespace(
        predict=lambda _: SimpleNamespace(energy=[np.nan])
    )
    curves, error = evaluate_dense_scan(service, [model["id"]], eos)
    assert not curves and "Invalid predicted energies" in error


def test_dense_worker_switches_to_latest_visible_item_and_can_retry(make_service, tmp_path, monkeypatch):
    import threading
    from PySide6.QtWidgets import QApplication
    from NepTrainKit.ui.views import validation_workspace as workspace
    from test_validation_ui import _capture, _wait_until

    service = make_service()
    model = _capture(service, tmp_path, "model")
    make_service(**{model["content_hash"]: (1.10, 0.0)})
    items = [_import(service, tmp_path, eos_frames(points=n), f"eos{n}") for n in (7, 9)]
    first, last = [item["id"] for item in items]
    suite = service.create_suite("PbTe", [first, last])
    service.run_suite(model["id"], suite["id"])
    service.predictor_factory = lambda *_: SimpleNamespace(
        predict=lambda frames: SimpleNamespace(energy=[a.get_volume() for a in frames])
    )
    widget = workspace.ValidationWorkspace(service=service)
    calls, messages = [], []
    release = threading.Event()

    def evaluate(service, ids, benchmark):
        calls.append((benchmark["id"], threading.current_thread()))
        if len(calls) == 1:
            release.wait(5)
            return {}, "obsolete"
        if len(calls) == 2:
            return {}, "failed predictor"
        return evaluate_dense_scan(service, ids, benchmark)

    monkeypatch.setattr(workspace, "evaluate_dense_scan", evaluate)
    monkeypatch.setattr(workspace.MessageManager, "send_info_message", messages.append)
    try:
        widget.open_scorecard(suite["id"], model["id"])
        widget.show()
        widget.open_item(first)
        QApplication.processEvents()
        widget.dense_curve_button.click()
        assert _wait_until(lambda: bool(calls))
        assert not widget.detail.dense_curve_enabled
        widget.open_item(last)
        QApplication.processEvents()
        release.set()
        assert _wait_until(lambda: widget._dense_task is None)
        assert [item for item, _ in calls] == [first, last]
        assert all(thread is not threading.main_thread() for _, thread in calls)
        assert len(messages) == 1 and "failed predictor" in messages[0]
        assert not widget.dense_curve_button.isChecked()
        widget.dense_curve_button.click()
        assert _wait_until(lambda: widget._dense_task is None)
        assert widget.detail.dense_curve_enabled
        assert set(widget.detail.dense_curves) == {last}
    finally:
        release.set()
        widget.close()
        widget.deleteLater()
