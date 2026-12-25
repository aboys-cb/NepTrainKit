import numpy as np
import pytest

from tools.evaluate_sampling import evaluate, scalar_report, validate_indices


def test_endpoints_alone_do_not_pass_interior_coverage():
    report = scalar_report(np.arange(101), [0, 100])
    assert report["range_fraction"] == 1
    assert report["gap_max"] == .5
    assert report["gap_p95"] > .4


def test_joint_gap_detects_missing_combinations_despite_full_marginals():
    points = np.array([[0, 0], [1, 1], [0, 1], [1, 0]], dtype=float)
    result = evaluate({"scalar__x": points[:, 0], "scalar__y": points[:, 1],
                       "view__joint": points}, {"diagonal": [0, 1]})["diagonal"]
    assert result["scalars"]["x"]["gap_max"] == 0
    assert result["scalars"]["y"]["gap_max"] == 0
    assert result["views"]["joint"]["max"] == 1


def test_equivalent_selected_state_can_cover_another_source():
    result = evaluate({"view__x": np.array([[0], [0], [1]]),
                       "group": np.array(["a", "b", "b"])}, {"method": [0, 2]})
    assert result["method"]["views"]["x"]["groups"]["b"]["max"] == 0


def test_missing_constant_tied_and_signed_values():
    report = scalar_report([-5, -5, 0, 5, 5, np.nan], [0, 2])
    assert report["missing"] == 1
    assert report["tails"]["0.01"]["population"] == 2
    assert report["tails"]["0.99"]["selected"] == 0
    assert scalar_report([1, 1], [0])["gap_max"] == 0
    assert scalar_report([1, np.nan], [1])["gap_max"] is None
    assert "full_range" not in scalar_report([np.nan], [0])


def test_units_and_order_do_not_change_coverage():
    values = np.array([1., 2., 3., 7., 9.])
    a = scalar_report(values, [0, 2, 4])
    b = scalar_report(values * 100 + 3000, [4, 2, 0])
    assert a["gap_max"] == pytest.approx(b["gap_max"])
    assert a["range_fraction"] == pytest.approx(b["range_fraction"])


@pytest.mark.parametrize("ids", [[0, 0], [-1], [3], [1.5], [], [[0]]])
def test_invalid_indices_rejected(ids):
    with pytest.raises(ValueError):
        validate_indices(ids, 3)


def test_invalid_view_and_row_alignment_rejected():
    with pytest.raises(ValueError):
        evaluate({"view__x": np.array([[np.nan]])}, {"a": [0]})
    with pytest.raises(ValueError):
        evaluate({"scalar__x": np.arange(3), "group": ["a"]}, {"a": [0]})


def test_numpy_cdist_and_min_cdist_rows_match_reference_and_stream_chunks(monkeypatch):
    import NepTrainKit.core.io.sampler as sampler

    rng = np.random.default_rng(12345)
    X = rng.normal(size=(37, 11)).astype(np.float32)
    Y = rng.normal(size=(19, 11)).astype(np.float32)
    expected_sq = np.sum((X.astype(np.float64)[:, None, :] - Y.astype(np.float64)[None, :, :]) ** 2, axis=2)
    expected_euc = np.sqrt(expected_sq)

    dist = sampler.numpy_cdist(X, Y)
    assert dist.dtype == np.float32
    np.testing.assert_allclose(dist, expected_euc, rtol=1e-5, atol=1e-5)

    min_sq = sampler.min_cdist_rows(X, Y, metric="sqeuclidean", chunk_rows=7)
    min_euc = sampler.min_cdist_rows(X, Y, metric="euclidean", chunk_rows=7)
    assert min_sq.dtype == np.float32
    assert min_euc.dtype == np.float32
    np.testing.assert_allclose(min_sq, expected_sq.min(axis=1), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(min_euc, expected_euc.min(axis=1), rtol=1e-5, atol=1e-5)

    # Empty inputs
    assert sampler.min_cdist_rows(np.empty((0, 4), dtype=np.float32), Y[:, :4]).shape == (0,)
    empty_ref = sampler.min_cdist_rows(X[:, :4], np.empty((0, 4), dtype=np.float32))
    assert empty_ref.shape == (37,) and np.isinf(empty_ref).all()

    # Pure-NumPy fallback when scipy is absent
    monkeypatch.setattr(sampler, "_scipy_cdist", None)
    np.testing.assert_allclose(sampler.numpy_cdist(X, Y), expected_euc, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(
        sampler.min_cdist_rows(X, Y, metric="sqeuclidean", chunk_rows=5),
        expected_sq.min(axis=1),
        rtol=1e-4,
        atol=1e-4,
    )


def test_cdist_chunk_bounds_keep_temp_memory_under_64mb_and_avoid_full_matrix(monkeypatch):
    import NepTrainKit.core.io.sampler as sampler

    row_block, col_block = sampler._compute_cdist_block_sizes(50_000, 10_000, 60)
    temp_bytes = row_block * col_block * 8 + (row_block + col_block) * 60 * 8
    assert temp_bytes < 64 * 1024 * 1024

    # Warm-start FPS fallback must use min_cdist_rows and never call numpy_cdist
    rng = np.random.default_rng(7)
    points = rng.normal(size=(50, 8)).astype(np.float32)
    warm = rng.normal(size=(12, 8)).astype(np.float32)
    monkeypatch.setattr(
        sampler,
        "numpy_cdist",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("numpy_cdist must not be called")),
    )
    chosen = sampler._farthest_point_sampling_numpy(points, n_samples=5, min_dist=0.0, selected_data=warm)
    assert len(chosen) == 5 and len(set(chosen)) == 5


@pytest.mark.parametrize("with_warm_start", [False, True])
def test_incremental_fps_with_r2_delegates_to_native_trace_and_matches_fallback(
    monkeypatch, with_warm_start
):
    import NepTrainKit.core.io.sampler as sampler

    if sampler._native_sampling is None or not hasattr(
        sampler._native_sampling, "farthest_point_sampling_trace"
    ):
        pytest.skip("native sampling trace helper is unavailable")

    rng = np.random.default_rng(2026)
    points = rng.normal(size=(80, 6)).astype(np.float32)
    selected = rng.normal(size=(4, 6)).astype(np.float32) if with_warm_start else None

    calls = []
    real_trace = sampler._native_sampling.farthest_point_sampling_trace

    def spy_trace(*args, **kwargs):
        calls.append(args)
        return real_trace(*args, **kwargs)

    monkeypatch.setattr(sampler._native_sampling, "farthest_point_sampling_trace", spy_trace)
    native_idx, native_r2 = sampler.incremental_fps_with_r2(
        points,
        r2_threshold=0.75,
        n_samples=25,
        min_dist=0.0,
        selected_data=selected,
    )
    assert len(calls) == 1

    # Compare against streaming Python fallback
    monkeypatch.setattr(sampler, "_native_sampling", None)
    py_idx, py_r2 = sampler.incremental_fps_with_r2(
        points,
        r2_threshold=0.75,
        n_samples=25,
        min_dist=0.0,
        selected_data=selected,
    )
    assert native_idx == py_idx
    assert native_r2 == pytest.approx(py_r2, abs=1e-5)

    # Positive min_dist falls back cleanly without using numpy_cdist
    monkeypatch.setattr(
        sampler,
        "numpy_cdist",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("numpy_cdist must not be called")),
    )
    min_dist_idx, min_dist_r2 = sampler.incremental_fps_with_r2(
        points,
        r2_threshold=0.99,
        n_samples=25,
        min_dist=2.5,
        selected_data=selected,
    )
    assert len(min_dist_idx) == len(set(min_dist_idx))
    assert 0.0 <= min_dist_r2 <= 1.0
