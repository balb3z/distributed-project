"""Tests for Role 2 (problems/kmeans_problem.py).  Run from the project root:

    python -m pytest tests/test_kmeans_problem.py -v
"""
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from contracts import Chunk, ExperimentConfig, load_problem  # noqa: E402
from engines import sequential_engine  # noqa: E402
from orchestrator import read_rows, run_experiment  # noqa: E402
from problems import kmeans_problem as km  # noqa: E402

PARAMS = dict(n_points=5_000, d=2, k=4, k_true=4, max_iter=100, tol=1e-4)


def run_loop(data, params, chunk_size, seed=0, map_fn=map):
    """The engine loop (chunks -> process -> combine), with a pluggable map function."""
    chunks = km.make_chunks(data, params, chunk_size, seed)
    state = km.initial_state(data, params, seed)
    done = False
    while not done:
        partials = list(map_fn(km.process_chunk, chunks, [state] * len(chunks)))
        state, done = km.combine(partials, state)
    return state


# --------------------------------------------------------------------------- #
# make_data
# --------------------------------------------------------------------------- #
def test_make_data_shape_and_reproducible():
    a = km.make_data(PARAMS, seed=1)
    b = km.make_data(PARAMS, seed=1)
    c = km.make_data(PARAMS, seed=2)
    assert a.shape == (5_000, 2) and a.dtype == np.float64
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_make_data_other_dimensions():
    assert km.make_data({**PARAMS, "d": 7, "n_points": 100}, 0).shape == (100, 7)


def test_load_npy_and_csv(tmp_path):
    original = np.random.default_rng(0).normal(size=(50, 3))
    np.save(tmp_path / "x.npy", original)
    np.savetxt(tmp_path / "x.csv", original, delimiter=",")
    from_npy = km.make_data({"data_path": str(tmp_path / "x.npy")}, 0)
    from_csv = km.make_data({"data_path": str(tmp_path / "x.csv")}, 0)
    assert np.array_equal(from_npy, original)
    assert np.allclose(from_csv, original)


@pytest.mark.parametrize("bad", [
    {"n_points": 0}, {"n_points": -5}, {}, {"n_points": 10, "d": 0}, {"n_points": 10, "k_true": 0},
])
def test_make_data_invalid_params(bad):
    with pytest.raises(ValueError):
        km.make_data(bad, 0)


def test_load_invalid_files(tmp_path):
    with pytest.raises(ValueError):                       # missing file
        km.make_data({"data_path": str(tmp_path / "nope.csv")}, 0)
    (tmp_path / "bad.csv").write_text("a,b\nx,y\n")       # no numeric data at all
    with pytest.raises(ValueError):
        km.make_data({"data_path": str(tmp_path / "bad.csv")}, 0)
    np.save(tmp_path / "empty.npy", np.empty((0, 2)))     # empty dataset
    with pytest.raises(ValueError):
        km.make_data({"data_path": str(tmp_path / "empty.npy")}, 0)
    np.save(tmp_path / "1d.npy", np.arange(5.0))          # not 2D
    with pytest.raises(ValueError):
        km.make_data({"data_path": str(tmp_path / "1d.npy")}, 0)
    np.save(tmp_path / "nan.npy", np.array([[1.0, np.nan]]))
    with pytest.raises(ValueError):
        km.make_data({"data_path": str(tmp_path / "nan.npy")}, 0)


# --------------------------------------------------------------------------- #
# make_chunks
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("n, chunk_size", [(1000, 100), (1003, 100), (10, 1000), (7, 1), (100, 100), (1, 5)])
def test_chunks_cover_every_point_exactly_once(n, chunk_size):
    data = np.arange(n * 2, dtype=float).reshape(n, 2)
    chunks = km.make_chunks(data, {}, chunk_size, 0)
    assert [c.chunk_id for c in chunks] == list(range(len(chunks)))
    assert chunks[0].start == 0 and chunks[-1].end == n
    for before, after in zip(chunks, chunks[1:]):
        assert before.end == after.start                  # no gap, no overlap
    for c in chunks:
        assert np.array_equal(c.payload, data[c.start:c.end])
        assert len(c) == len(c.payload) > 0
    assert sum(len(c) for c in chunks) == n
    assert all(len(c) == chunk_size for c in chunks[:-1])
    assert len(chunks) == -(-n // chunk_size)             # ceil division


def test_last_chunk_is_the_remainder():
    chunks = km.make_chunks(np.zeros((1003, 2)), {}, 100, 0)
    assert len(chunks) == 11 and (chunks[-1].start, chunks[-1].end) == (1000, 1003)


@pytest.mark.parametrize("bad", [0, -1])
def test_make_chunks_invalid_chunk_size(bad):
    with pytest.raises(ValueError):
        km.make_chunks(np.zeros((10, 2)), {}, bad, 0)


# --------------------------------------------------------------------------- #
# initial_state
# --------------------------------------------------------------------------- #
def test_initial_state_reproducible_distinct_and_from_data():
    data = km.make_data(PARAMS, 3)
    s1, s2 = km.initial_state(data, PARAMS, 3), km.initial_state(data, PARAMS, 3)
    assert np.array_equal(s1["centers"], s2["centers"])
    assert s1["centers"].shape == (4, 2)
    assert s1["iteration"] == 0 and s1["quality"] is None
    assert len({tuple(row) for row in s1["centers"]}) == 4
    assert all(any(np.array_equal(c, p) for p in data) for c in s1["centers"])
    assert not np.array_equal(s1["centers"], km.initial_state(data, PARAMS, 4)["centers"])


def test_initial_state_is_a_copy_of_the_data():
    data = km.make_data(PARAMS, 3)
    state = km.initial_state(data, PARAMS, 3)
    state["centers"][:] = 0
    assert data.any()


@pytest.mark.parametrize("k", [0, -2, 11])
def test_initial_state_invalid_k(k):
    with pytest.raises(ValueError):
        km.initial_state(np.zeros((10, 2)), {"k": k}, 0)


def test_k_equal_to_number_of_points_is_allowed():
    data = np.random.default_rng(0).normal(size=(6, 2))
    state = km.initial_state(data, {"k": 6}, 0)
    assert len({tuple(r) for r in state["centers"]}) == 6


# --------------------------------------------------------------------------- #
# process_chunk
# --------------------------------------------------------------------------- #
def test_process_chunk_shapes_and_counts():
    data = km.make_data(PARAMS, 5)
    state = km.initial_state(data, PARAMS, 5)
    chunks = km.make_chunks(data, PARAMS, 700, 5)
    total = 0
    for chunk in chunks:
        sums, counts, sse = km.process_chunk(chunk, state)
        assert sums.shape == (4, 2) and counts.shape == (4,) and np.isscalar(sse)
        assert counts.sum() == len(chunk)
        total += counts.sum()
    assert total == len(data)


def test_process_chunk_matches_brute_force():
    rng = np.random.default_rng(1)
    points = rng.normal(size=(300, 3)) * 5
    centers = rng.normal(size=(5, 3)) * 5
    sums, counts, sse = km.process_chunk(Chunk(0, 0, 300, points), {"centers": centers})
    dist = np.linalg.norm(points[:, None, :] - centers[None, :, :], axis=2)
    labels = dist.argmin(axis=1)
    for j in range(5):
        assert counts[j] == (labels == j).sum()
        assert np.allclose(sums[j], points[labels == j].sum(axis=0))
    assert sse == pytest.approx((dist.min(axis=1) ** 2).sum())


def test_process_chunk_single_point_and_one_dimension():
    sums, counts, sse = km.process_chunk(Chunk(0, 0, 1, np.array([[2.0]])), {"centers": np.array([[0.0], [3.0]])})
    assert sums.tolist() == [[0.0], [2.0]] and counts.tolist() == [0, 1] and sse == pytest.approx(1.0)


# --------------------------------------------------------------------------- #
# combine
# --------------------------------------------------------------------------- #
def test_combine_computes_global_centers_and_sse():
    data = np.array([[0.0, 0], [2, 0], [10, 0], [12, 0], [11, 0]])
    state = {"centers": np.array([[1.0, 0], [11.0, 0]]), "iteration": 0, "max_iter": 10, "tol": 1e-4}
    chunks = km.make_chunks(data, {}, 2, 0)                                           # chunks 2+2+1
    new_state, done = km.combine([km.process_chunk(c, state) for c in chunks], state)
    assert np.allclose(new_state["centers"], [[1, 0], [11, 0]])
    assert new_state["quality"] == pytest.approx(4.0)       # 1+1+1+1+0 : GLOBAL, not one chunk's
    assert new_state["iteration"] == 1 and new_state["shift"] == 0.0
    assert done is False and new_state["final_pass"] is True    # converged -> one more round requested
    assert set(new_state) >= {"centers", "iteration", "shift", "quality"}
    final_state, done = km.combine([km.process_chunk(c, new_state) for c in chunks], new_state)
    assert done is True and final_state["final_pass"] is False
    assert final_state["quality"] == pytest.approx(4.0) and final_state["iteration"] == 1


def test_combine_is_not_an_average_of_chunk_centers():
    # chunk A: 1 point in cluster 0; chunk B: 3 points in cluster 0. Correct center = 3.0, not 2.0
    state = {"centers": np.array([[0.0]]), "iteration": 0, "max_iter": 5, "tol": 1e-9}
    a = km.process_chunk(Chunk(0, 0, 1, np.array([[0.0]])), state)
    b = km.process_chunk(Chunk(1, 1, 4, np.array([[4.0], [4.0], [4.0]])), state)
    new_state, _ = km.combine([a, b], state)
    assert new_state["centers"][0, 0] == pytest.approx(3.0)


def test_empty_cluster_keeps_its_old_center():
    points = np.array([[0.0, 0], [1, 0], [0, 1], [1, 1]])
    state = {"centers": np.array([[0.5, 0.5], [100.0, 100.0]]), "iteration": 0, "max_iter": 10, "tol": 1e-4}
    sums, counts, sse = km.process_chunk(Chunk(0, 0, 4, points), state)
    assert counts.tolist() == [4, 0]
    new_state, _ = km.combine([(sums, counts, sse)], state)
    assert np.array_equal(new_state["centers"][1], [100.0, 100.0])
    assert np.all(np.isfinite(new_state["centers"]))


def test_combine_does_not_modify_the_old_state():
    state = {"centers": np.array([[0.0], [9.0]]), "iteration": 3, "max_iter": 10, "tol": 1e-4}
    before = state["centers"].copy()
    km.combine([km.process_chunk(Chunk(0, 0, 2, np.array([[1.0], [8.0]])), state)], state)
    assert np.array_equal(state["centers"], before) and state["iteration"] == 3


def test_combine_rejects_empty_partials():
    with pytest.raises(ValueError):
        km.combine([], {"centers": np.zeros((1, 1)), "iteration": 0, "max_iter": 1, "tol": 0})


def test_max_iter_is_respected():
    data = km.make_data(PARAMS, 7)
    state = run_loop(data, {**PARAMS, "max_iter": 3, "tol": -1.0}, 1000)   # tol < 0 never converges
    assert state["iteration"] == 3


def test_converges_before_max_iter():
    data = km.make_data(PARAMS, 7)
    state = run_loop(data, PARAMS, 1000)
    assert state["iteration"] < PARAMS["max_iter"] and state["shift"] <= PARAMS["tol"]


# --------------------------------------------------------------------------- #
# Final quality = SSE of the FINAL centers
# --------------------------------------------------------------------------- #
def brute_force_sse(data, centers):
    """Independent check: full (n, K) distance matrix, no code shared with kmeans_problem."""
    distances = np.linalg.norm(data[:, None, :] - centers[None, :, :], axis=2)
    return float((distances.min(axis=1) ** 2).sum())


@pytest.mark.parametrize("max_iter", [1, 2, 3, 5, 100])
@pytest.mark.parametrize("chunk_size", [700, 5000])
def test_final_quality_is_the_sse_of_the_returned_final_centers(max_iter, chunk_size):
    params = {**PARAMS, "k": 6, "max_iter": max_iter}      # small max_iter: stops BEFORE converging
    data = km.make_data(params, 42)
    final = run_loop(data, params, chunk_size, 42)
    assert final["quality"] == pytest.approx(brute_force_sse(data, final["centers"]), rel=1e-9)


def test_final_pass_does_not_move_centers_or_count_as_an_iteration():
    params = {**PARAMS, "max_iter": 3, "tol": -1.0}
    data = km.make_data(params, 7)
    chunks = km.make_chunks(data, params, 1000, 7)
    state, done, rounds = km.initial_state(data, params, 7), False, 0
    while not done:
        before = state["centers"].copy()
        state, done = km.combine([km.process_chunk(c, state) for c in chunks], state)
        rounds += 1
    assert rounds == 4                                      # 3 K-Means iterations + 1 evaluation round
    assert state["iteration"] == 3 and state["final_pass"] is False
    assert np.array_equal(state["centers"], before)         # the evaluation round left the centers alone


def test_final_quality_with_an_empty_cluster():
    data = np.array([[0.0, 0], [1, 0], [0, 1], [1, 1]])
    state = {"centers": np.array([[0.5, 0.5], [100.0, 100.0]]), "iteration": 0, "max_iter": 1, "tol": 1e-4}
    chunks = km.make_chunks(data, {}, 3, 0)
    done = False
    while not done:
        state, done = km.combine([km.process_chunk(c, state) for c in chunks], state)
    assert np.array_equal(state["centers"][1], [100.0, 100.0])
    assert state["quality"] == pytest.approx(brute_force_sse(data, state["centers"]))


def test_sequential_engine_reports_the_sse_of_its_final_centers():
    config = ExperimentConfig("kmeans", {**PARAMS, "k": 6, "max_iter": 2}, "sequential", 1, 900, "dynamic", 1, 42)
    result = sequential_engine.run(config)
    data = km.make_data(config.params, config.seed)
    out = result.final_output
    assert out["iteration"] == 2                            # stopped by max_iter, not by convergence
    assert out["quality"] == pytest.approx(brute_force_sse(data, out["centers"]), rel=1e-9)


# --------------------------------------------------------------------------- #
# Whole algorithm: scikit-learn (validation only) and chunk-size independence
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("n, k, seed", [(2_000, 3, 0), (5_000, 5, 1), (10_000, 8, 2)])
def test_matches_scikit_learn_with_same_initial_centers(n, k, seed):
    from sklearn.cluster import KMeans
    params = dict(n_points=n, d=2, k=k, k_true=k, max_iter=300, tol=1e-10)
    data = km.make_data(params, seed)
    start = km.initial_state(data, params, seed)["centers"]
    ours = run_loop(data, params, 777, seed)
    reference = KMeans(n_clusters=k, init=start, n_init=1, algorithm="lloyd", tol=0, max_iter=300).fit(data)
    assert np.allclose(ours["centers"], reference.cluster_centers_, atol=1e-6)
    assert ours["quality"] == pytest.approx(reference.inertia_, rel=1e-9)


@pytest.mark.parametrize("chunk_size", [1, 37, 1000, 4999, 5000, 10**9])
def test_result_does_not_depend_on_chunk_size(chunk_size):
    data = km.make_data(PARAMS, 11)
    reference = run_loop(data, PARAMS, 5000)
    other = run_loop(data, PARAMS, chunk_size)
    assert other["iteration"] == reference["iteration"]
    assert np.allclose(other["centers"], reference["centers"], atol=1e-9)
    assert other["quality"] == pytest.approx(reference["quality"], rel=1e-9)


# --------------------------------------------------------------------------- #
# Multi-core / Dask readiness (real worker processes; no engine code needed)
# --------------------------------------------------------------------------- #
def test_chunks_run_in_other_processes_in_any_order_give_identical_results():
    """Workers finish in random order; results sorted by chunk_id must equal the sequential run exactly."""
    data = km.make_data(PARAMS, 21)
    chunks = km.make_chunks(data, PARAMS, 400, 21)
    state = km.initial_state(data, PARAMS, 21)
    expected = run_loop(data, PARAMS, 400, 21)
    with ProcessPoolExecutor(max_workers=2) as pool:
        done = False
        while not done:
            futures = {}
            order = list(chunks)
            random.Random(state["iteration"]).shuffle(order)          # submit/finish order != chunk order
            for chunk in order:
                futures[chunk.chunk_id] = pool.submit(km.process_chunk, chunk, state)
            partials = [futures[i].result() for i in sorted(futures)]  # chunk-ID order
            state, done = km.combine(partials, state)
    assert state["iteration"] == expected["iteration"]
    assert np.array_equal(state["centers"], expected["centers"])      # bit-for-bit
    assert state["quality"] == expected["quality"]


def test_state_and_partials_are_picklable():
    import pickle
    data = km.make_data(PARAMS, 1)
    state = km.initial_state(data, PARAMS, 1)
    chunk = km.make_chunks(data, PARAMS, 100, 1)[0]
    pickle.loads(pickle.dumps((state, chunk, km.process_chunk(chunk, state))))


# --------------------------------------------------------------------------- #
# Integration with the existing project code (Role 1 files, unchanged)
# --------------------------------------------------------------------------- #
def test_problem_loads_through_contracts_registry():
    assert load_problem("kmeans") is km


def test_sequential_engine_runs_with_kmeans():
    config = ExperimentConfig("kmeans", dict(PARAMS), "sequential", 1, 1_000, "dynamic", 1, 42)
    config.validate()
    result = sequential_engine.run(config)
    assert result.error is None
    assert 1 <= result.iterations <= PARAMS["max_iter"]
    assert len(result.task_events) == result.iterations * 5           # 5000 points / 1000 per chunk
    out = result.final_output
    # the engine counts every round, including the final SSE-evaluation round
    assert out["centers"].shape == (4, 2) and out["quality"] > 0 and out["iteration"] == result.iterations - 1
    # same answer as the plain loop
    data = km.make_data(config.params, config.seed)
    assert np.array_equal(out["centers"], run_loop(data, config.params, 1_000, config.seed)["centers"])


def test_sequential_engine_stop_event():
    import threading
    stop = threading.Event()
    stop.set()
    result = sequential_engine.run(ExperimentConfig("kmeans", dict(PARAMS), chunk_size=1_000), stop_event=stop)
    assert result.error == "stopped"


def test_orchestrator_writes_history_with_quality(tmp_path):
    history = str(tmp_path / "history.csv")
    config = ExperimentConfig("kmeans", dict(PARAMS), "sequential", 1, 1_000, "dynamic", 2, 42)
    results = run_experiment(config, history_path=history)
    rows = read_rows(history)
    assert len(results) == len(rows) == 2 and all(r["error"] == "" for r in rows)
    assert all(float(r["quality"]) > 0 and int(r["iterations"]) >= 1 for r in rows)
    assert rows[0]["K"] == "4" and rows[0]["size"] == "5000"


def test_engine_with_k_larger_than_points_reports_error_via_orchestrator(tmp_path):
    config = ExperimentConfig("kmeans", dict(n_points=10, k=20, max_iter=5), "sequential", 1, 5, "dynamic", 1, 1)
    results = run_experiment(config, history_path=str(tmp_path / "h.csv"))
    assert results[0].error and "ValueError" in results[0].error


# --------------------------------------------------------------------------- #
# Role sheet extras: load_csv, K larger than a chunk, 10k vs 1M, golden file
# --------------------------------------------------------------------------- #
def test_load_csv_keeps_numeric_columns_only(tmp_path):
    (tmp_path / "mixed.csv").write_text("name,x,y\nfoo,1.5,2.5\nbar,3.5,4.5\n")
    assert np.array_equal(km.load_csv(str(tmp_path / "mixed.csv")), [[1.5, 2.5], [3.5, 4.5]])
    (tmp_path / "plain.csv").write_text("1,2\n3,4\n5,6\n")
    assert km.load_csv(str(tmp_path / "plain.csv")).shape == (3, 2)
    (tmp_path / "gap.csv").write_text("1,2\n3,\n")                   # missing value is rejected
    with pytest.raises(ValueError):
        km.make_data({"data_path": str(tmp_path / "gap.csv")}, 0)


def test_k_larger_than_the_points_in_a_chunk():
    """K=8 but every chunk has only 3 points (and the last one 1): empty clusters inside a chunk are fine."""
    params = {**PARAMS, "n_points": 100, "k": 8, "max_iter": 50}
    data = km.make_data(params, 5)
    chunks = km.make_chunks(data, params, 3, 5)
    assert len(chunks) == 34 and len(chunks[-1]) == 1
    state = km.initial_state(data, params, 5)
    sums, counts, _ = km.process_chunk(chunks[0], state)
    assert sums.shape == (8, 2) and counts.sum() == 3 and (counts == 0).sum() >= 5
    tiny_chunks = run_loop(data, params, 3, 5)
    one_chunk = run_loop(data, params, 1000, 5)
    assert np.allclose(tiny_chunks["centers"], one_chunk["centers"], atol=1e-9)
    assert tiny_chunks["quality"] == pytest.approx(brute_force_sse(data, tiny_chunks["centers"]), rel=1e-9)


@pytest.mark.parametrize("n_points", [10_000, 1_000_000])
def test_smallest_and_largest_dataset(n_points):
    params = {**PARAMS, "n_points": n_points, "k": 3}
    data = km.make_data(params, 42)
    chunks = km.make_chunks(data, params, 50_000, 42)
    assert data.shape == (n_points, 2)
    assert sum(len(c) for c in chunks) == n_points
    final = run_loop(data, params, 50_000, 42)
    assert final["quality"] > 0 and final["iteration"] <= params["max_iter"]
    if n_points == 10_000:
        assert final["quality"] == pytest.approx(brute_force_sse(data, final["centers"]), rel=1e-9)


def test_results_match_golden_file():
    """tests/golden_kmeans.json (made by experiments/kmeans_study.py) still matches the current code."""
    import json
    with open(os.path.join(os.path.dirname(__file__), "golden_kmeans.json")) as f:
        golden = json.load(f)
    checked = 0
    for case in golden["cases"]:
        if case["n_points"] == 1_000_000 and case["k"] != 3:
            continue                                                 # slow (100 iterations); covered by the study script
        params = {**golden["settings"], "n_points": case["n_points"], "k": case["k"]}
        final = run_loop(km.make_data(params, golden["seed"]), params, golden["chunk_size"], golden["seed"])
        assert final["iteration"] == case["iterations"]
        # not bit-exact: matrix multiplication (BLAS) can differ in the last digits between computers
        assert np.allclose(final["centers"], np.array(case["centers"]), atol=1e-9)
        assert final["quality"] == pytest.approx(case["final_sse"], rel=1e-9)
        checked += 1
    assert checked >= 7
