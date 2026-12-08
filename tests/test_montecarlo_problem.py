"""Tests for Role 3 (problems/montecarlo_problem.py).  Run from the project root:

    python -m pytest tests/test_montecarlo_problem.py -v
"""
import json
import os
import pickle
import random
import sys
import threading
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from contracts import ExperimentConfig, load_problem  # noqa: E402
from engines import sequential_engine  # noqa: E402
from orchestrator import read_rows, run_experiment  # noqa: E402
from problems import montecarlo_problem as mc  # noqa: E402

PARAMS = {"n_sims": 20_000}
STAT_KEYS = ["mean", "std", "p_loss", "var95", "cvar99"]


def run_loop(params, chunk_size, seed=0, map_fn=map):
    """The engine loop (chunks -> process -> combine), with a pluggable map function."""
    data = mc.make_data(params, seed)
    chunks = mc.make_chunks(data, params, chunk_size, seed)
    state = mc.initial_state(data, params, seed)
    partials = list(map_fn(mc.process_chunk, chunks, [state] * len(chunks)))
    final, done = mc.combine(partials, state)
    assert done is True
    return final, partials


def all_returns(params, chunk_size, seed=0):
    return np.concatenate(run_loop(params, chunk_size, seed)[1])


# --------------------------------------------------------------------------- #
# Parameters: load_params, default set, validation
# --------------------------------------------------------------------------- #
def test_default_set_has_at_least_three_assets_and_is_valid():
    data = mc.make_data({}, 0)
    n = len(data["assets"])
    assert n >= 3
    assert data["mu"].shape == data["sigma"].shape == data["weights"].shape == (n,)
    assert data["correlation"].shape == (n, n)
    assert data["weights"].sum() == pytest.approx(1.0)
    assert data["initial_value"] > 0 and data["horizon"] > 0


def test_json_file_and_in_code_default_are_the_same():
    from_file = mc.load_params(mc.DEFAULT_PARAMS_PATH)
    from_code = mc.validate_params(mc.DEFAULT_ASSETS)
    for key in ("mu", "sigma", "correlation", "weights"):
        assert np.array_equal(from_file[key], from_code[key])
    assert from_file["assets"] == from_code["assets"]


def test_load_params_from_a_custom_file(tmp_path):
    raw = {"mu": [0.1, 0.2, 0.3], "sigma": [0.1, 0.1, 0.1], "weights": [0.2, 0.3, 0.5],
           "correlation": np.eye(3).tolist(), "initial_value": 500, "horizon": 2}
    (tmp_path / "p.json").write_text(json.dumps(raw))
    data = mc.make_data({"params_path": str(tmp_path / "p.json")}, 0)
    assert data["assets"] == ["asset_0", "asset_1", "asset_2"]
    assert data["initial_value"] == 500 and data["horizon"] == 2


def test_assets_dict_in_params():
    data = mc.make_data({"assets": {**mc.DEFAULT_ASSETS, "initial_value": 7.0}}, 0)
    assert data["initial_value"] == 7.0


def _bad(**change):
    return {**mc.DEFAULT_ASSETS, **change}


@pytest.mark.parametrize("raw", [
    {"mu": [0.1]},                                                         # missing keys
    _bad(mu=[0.1, 0.1]),                                                   # length mismatch
    _bad(sigma=[0.1, -0.2, 0.1, 0.1]),                                     # negative volatility
    _bad(weights=[0.5, 0.5, 0.5, 0.5]),                                    # weights do not sum to 1
    _bad(correlation=np.eye(3).tolist()),                                  # wrong shape
    _bad(correlation=(np.eye(4) + np.triu(np.full((4, 4), 0.3), 1)).tolist()),   # not symmetric
    _bad(correlation=(np.eye(4) * 2).tolist()),                            # diagonal not 1
    _bad(correlation=[[1, .99, .99, -.99], [.99, 1, .99, .99], [.99, .99, 1, .99], [-.99, .99, .99, 1]]),  # not PD
    _bad(initial_value=0),
    _bad(horizon=-1),
    _bad(mu=[0.1, float("nan"), 0.1, 0.1]),
    _bad(assets=["a", "b"]),                                               # wrong number of names
    _bad(mu=["x", 1, 2, 3]),                                               # not numbers
])
def test_invalid_params_raise_value_error(raw):
    with pytest.raises(ValueError):
        mc.validate_params(raw)


def test_load_params_invalid_files(tmp_path):
    with pytest.raises(ValueError):
        mc.load_params(str(tmp_path / "missing.json"))
    (tmp_path / "broken.json").write_text("{not json")
    with pytest.raises(ValueError):
        mc.load_params(str(tmp_path / "broken.json"))
    (tmp_path / "list.json").write_text("[1, 2, 3]")
    with pytest.raises(ValueError):
        mc.load_params(str(tmp_path / "list.json"))


# --------------------------------------------------------------------------- #
# Chunks and seeds
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("n, chunk_size", [(1000, 100), (1003, 100), (10, 1000), (7, 1), (100, 100), (1, 5)])
def test_chunks_cover_every_simulation_exactly_once(n, chunk_size):
    pairs = mc.chunk_ranges(n, chunk_size)
    assert [i for i, _ in pairs] == list(range(len(pairs)))
    assert sum(k for _, k in pairs) == n and all(k > 0 for _, k in pairs)
    assert all(k == chunk_size for _, k in pairs[:-1])
    assert len(pairs) == -(-n // chunk_size)
    chunks = mc.make_chunks(None, {"n_sims": n}, chunk_size, 0)
    assert chunks[0].start == 0 and chunks[-1].end == n
    for before, after in zip(chunks, chunks[1:]):
        assert before.end == after.start                    # no gap, no overlap
    assert [len(c) for c in chunks] == [k for _, k in pairs]


def test_last_chunk_is_the_remainder():
    assert mc.chunk_ranges(1003, 100)[-1] == (10, 3)
    returns = all_returns({"n_sims": 1003}, 100)
    assert returns.size == 1003                             # nothing lost, nothing counted twice


@pytest.mark.parametrize("n, chunk_size", [(0, 10), (-5, 10), (10, 0), (10, -1)])
def test_invalid_sizes(n, chunk_size):
    with pytest.raises(ValueError):
        mc.make_chunks(None, {"n_sims": n}, chunk_size, 0)


def test_each_chunk_gets_its_own_seed_sequence_child():
    chunks = mc.make_chunks(None, {"n_sims": 50}, 10, 42)
    children = np.random.SeedSequence(42).spawn(5)
    for chunk, child in zip(chunks, children):
        assert isinstance(chunk.payload, np.random.SeedSequence)
        assert chunk.payload.spawn_key == child.spawn_key and chunk.payload.entropy == child.entropy


def test_two_chunks_give_different_numbers():
    """Seeds are independent: chunks of the same size must NOT simulate the same scenarios."""
    params = {"n_sims": 20_000}
    state = mc.initial_state(mc.make_data(params, 0), params, 0)
    chunks = mc.make_chunks(None, params, 10_000, 0)
    a, b = (mc.process_chunk(c, state) for c in chunks)
    assert not np.array_equal(a, b)
    assert abs(np.corrcoef(a, b)[0, 1]) < 0.05              # no correlation between streams


def test_same_seed_same_numbers_other_seed_other_numbers():
    assert np.array_equal(all_returns(PARAMS, 1000, 1), all_returns(PARAMS, 1000, 1))
    assert not np.array_equal(all_returns(PARAMS, 1000, 1), all_returns(PARAMS, 1000, 2))


def test_a_chunk_gives_the_same_numbers_alone_or_in_the_full_run():
    """A worker that runs only chunk 7 reproduces exactly that part of the full run."""
    params = {"n_sims": 10_000}
    state = mc.initial_state(mc.make_data(params, 3), params, 3)
    chunks = mc.make_chunks(None, params, 1000, 3)
    full = all_returns(params, 1000, 3)
    assert np.array_equal(mc.process_chunk(chunks[7], state), full[chunks[7].start:chunks[7].end])


# --------------------------------------------------------------------------- #
# process_chunk
# --------------------------------------------------------------------------- #
def test_process_chunk_returns_float64_array_of_chunk_length():
    params = {"n_sims": 2_345}
    state = mc.initial_state(mc.make_data(params, 0), params, 0)
    for chunk in mc.make_chunks(None, params, 1000, 0):
        r = mc.process_chunk(chunk, state)
        assert r.dtype == np.float64 and r.shape == (len(chunk),) and np.isfinite(r).all()
        assert (r > -1).all()                               # a long-only portfolio cannot lose more than 100%


def test_process_chunk_matches_the_formula_step_by_step():
    params = {"n_sims": 500}
    data = mc.make_data(params, 0)
    state = mc.initial_state(data, params, 0)
    chunk = mc.make_chunks(data, params, 500, 9)[0]
    rng = np.random.default_rng(chunk.payload)
    z = rng.standard_normal((500, len(data["mu"]))) @ np.linalg.cholesky(data["correlation"]).T
    T = data["horizon"]
    asset = np.exp((data["mu"] - 0.5 * data["sigma"] ** 2) * T + data["sigma"] * np.sqrt(T) * z) - 1
    assert np.allclose(mc.process_chunk(chunk, state), asset @ data["weights"], rtol=1e-12, atol=1e-15)


def test_simulated_correlation_matches_the_input():
    params = {"n_sims": 200_000}
    data = mc.make_data(params, 0)
    state = mc.initial_state(data, params, 0)
    rng = np.random.default_rng(mc.make_chunks(data, params, 200_000, 0)[0].payload)
    z = rng.standard_normal((200_000, len(data["mu"]))) @ state["cholesky"].T
    assert np.allclose(np.corrcoef(z, rowvar=False), data["correlation"], atol=0.01)


def test_zero_volatility_gives_the_deterministic_return():
    assets = {"mu": [0.05, 0.05, 0.05], "sigma": [0, 0, 0], "correlation": np.eye(3).tolist(),
              "weights": [0.2, 0.3, 0.5], "horizon": 1.0}
    final, _ = run_loop({"n_sims": 100, "assets": assets}, 30)
    assert final["mean"] == pytest.approx(np.expm1(0.05))
    assert final["std"] == pytest.approx(0, abs=1e-15) and final["p_loss"] == 0
    assert final["var95"] == pytest.approx(-np.expm1(0.05))


# --------------------------------------------------------------------------- #
# combine
# --------------------------------------------------------------------------- #
def test_combine_statistics_on_known_values():
    state = mc.initial_state(mc.make_data({}, 0), {}, 0)
    r = np.linspace(-0.5, 0.49, 100)                        # 100 evenly spaced returns
    final, done = mc.combine([r[:37], r[37:90], r[90:]], state)
    assert done is True
    assert final["n_sims"] == 100
    assert final["mean"] == pytest.approx(r.mean())
    assert final["p_loss"] == pytest.approx(0.5)            # 50 values are below 0
    assert final["var95"] == pytest.approx(-np.percentile(r, 5))
    assert final["cvar99"] == pytest.approx(-r[r <= np.percentile(r, 1)].mean())
    assert final["quality"] == final["var95"]
    assert final["var95_value"] == pytest.approx(final["var95"] * state["initial_value"])
    assert sum(final["histogram"]["counts"]) == 100


def test_combine_is_not_an_average_of_chunk_var():
    """VaR of the whole set != average of per-chunk VaRs: combine must use ALL values."""
    state = mc.initial_state(mc.make_data({}, 0), {}, 0)
    a = np.zeros(100)                                       # a chunk without any loss
    b = np.concatenate([np.full(10, -0.9), np.zeros(90)])  # a chunk with 10 big losses
    final, _ = mc.combine([a, b], state)
    whole = np.concatenate([a, b])
    assert final["var95"] == pytest.approx(-np.percentile(whole, 5))
    avg_of_chunks = (-np.percentile(a, 5) - np.percentile(b, 5)) / 2
    assert final["var95"] != pytest.approx(avg_of_chunks)


def test_combine_respects_chunk_order_and_does_not_modify_state():
    params = {"n_sims": 5_000}
    data = mc.make_data(params, 0)
    state = mc.initial_state(data, params, 0)
    before = pickle.dumps(state)
    _, partials = run_loop(params, 1000)
    mc.combine(partials, state)
    assert pickle.dumps(state) == before


def test_combine_rejects_empty_partials():
    with pytest.raises(ValueError):
        mc.combine([], mc.initial_state(mc.make_data({}, 0), {}, 0))


def test_cvar_is_at_least_var():
    final, _ = run_loop({"n_sims": 100_000}, 10_000)
    assert final["cvar99"] >= final["var95"] > 0
    assert 0 < final["p_loss"] < 1


# --------------------------------------------------------------------------- #
# Sequential vs chunked / parallel: identical numbers
# --------------------------------------------------------------------------- #
def test_sequential_engine_and_chunked_loop_give_identical_stats():
    config = ExperimentConfig("montecarlo", dict(PARAMS), "sequential", 1, 3_000, "dynamic", 1, 42)
    engine_out = sequential_engine.run(config).final_output
    loop_out, _ = run_loop(PARAMS, 3_000, 42)
    for key in STAT_KEYS:
        assert engine_out[key] == loop_out[key]             # bit-for-bit


@pytest.mark.parametrize("workers", [1, 2, 8])               # one worker, several, more workers than chunks
def test_chunks_in_other_processes_in_any_order_give_identical_results(workers):
    params = {"n_sims": 7_003}
    expected, _ = run_loop(params, 1_000, 5)                 # 8 chunks, the last one has 3 simulations
    data = mc.make_data(params, 5)
    chunks = mc.make_chunks(data, params, 1_000, 5)
    state = mc.initial_state(data, params, 5)
    order = list(chunks)
    random.Random(0).shuffle(order)                          # submit/finish order != chunk order
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {c.chunk_id: pool.submit(mc.process_chunk, c, state) for c in order}
        partials = [futures[i].result() for i in sorted(futures)]   # chunk-ID order
    final, _ = mc.combine(partials, state)
    for key in STAT_KEYS:
        assert final[key] == expected[key]


def test_rerunning_a_failed_chunk_gives_the_same_numbers():
    """Fault tolerance (Role 6): a rescheduled chunk reproduces its numbers exactly."""
    params = {"n_sims": 4_000}
    state = mc.initial_state(mc.make_data(params, 0), params, 0)
    chunk = mc.make_chunks(None, params, 1_000, 0)[2]
    copy = pickle.loads(pickle.dumps(chunk))                 # as if sent to another worker
    assert np.array_equal(mc.process_chunk(chunk, state), mc.process_chunk(copy, state))


@pytest.mark.parametrize("chunk_size", [1_000, 7_777, 100_000])
def test_other_chunk_sizes_agree_within_statistical_error(chunk_size):
    """Different chunk sizes = different random streams, so results agree statistically, not exactly."""
    params = {"n_sims": 100_000}
    ref, _ = run_loop(params, 10_000, 42)
    other, _ = run_loop(params, chunk_size, 42)
    stderr = ref["std"] / np.sqrt(params["n_sims"])
    assert abs(other["mean"] - ref["mean"]) < 5 * stderr
    assert abs(other["var95"] - ref["var95"]) < 0.01
    assert abs(other["p_loss"] - ref["p_loss"]) < 0.01


def test_one_chunk_and_single_simulation():
    one, _ = run_loop({"n_sims": 5_000}, 10**9)
    assert one["n_sims"] == 5_000
    single, _ = run_loop({"n_sims": 1}, 10)
    assert single["n_sims"] == 1 and single["std"] == 0.0 and single["var95"] == -single["mean"]


def test_state_and_partials_are_picklable():
    params = dict(PARAMS)
    data = mc.make_data(params, 1)
    state = mc.initial_state(data, params, 1)
    chunk = mc.make_chunks(data, params, 100, 1)[0]
    pickle.loads(pickle.dumps((state, chunk, mc.process_chunk(chunk, state))))


# --------------------------------------------------------------------------- #
# Sizes, accuracy and the closed form
# --------------------------------------------------------------------------- #
def test_100k_vs_10m_simulations():
    small, _ = run_loop({"n_sims": 100_000}, 50_000, 42)
    large, _ = run_loop({"n_sims": 10_000_000}, 500_000, 42)
    assert large["n_sims"] == 10_000_000
    exact = large["expected_return_analytic"]
    se_small = small["std"] / np.sqrt(100_000)
    se_large = large["std"] / np.sqrt(10_000_000)
    assert abs(small["mean"] - exact) < 4 * se_small
    assert abs(large["mean"] - exact) < 4 * se_large           # ~10x tighter bound
    assert abs(small["var95"] - large["var95"]) < 0.005


def test_single_asset_matches_closed_form():
    mu, sigma = 0.08, 0.2
    assets = {"mu": [mu], "sigma": [sigma], "correlation": [[1.0]], "weights": [1.0], "horizon": 1.0}
    final, _ = run_loop({"n_sims": 1_000_000, "assets": assets}, 100_000, 7)
    exact = mc.analytic_single_asset(mu, sigma)
    assert abs(final["mean"] - exact["mean"]) < 4 * final["std"] / np.sqrt(1_000_000)
    assert final["var95"] == pytest.approx(exact["var95"], abs=2e-3)
    assert final["p_loss"] == pytest.approx(exact["p_loss"], abs=2e-3)


def test_spread_shrinks_like_one_over_sqrt_n():
    """Small version of the accuracy study: 20 seeds, N=1k vs N=100k -> spread about 10x smaller."""
    def spread(n):
        return np.std([run_loop({"n_sims": n}, 10_000, s)[0]["mean"] for s in range(20)], ddof=1)
    ratio = spread(1_000) / spread(100_000)
    assert 5 < ratio < 20                                    # sqrt(100) = 10


def test_results_match_golden_file():
    """tests/golden_mc.json (made by experiments/montecarlo_study.py) still matches the current code."""
    with open(os.path.join(os.path.dirname(__file__), "golden_mc.json")) as f:
        golden = json.load(f)
    checked = 0
    for case in golden["cases"]:
        if case["n_sims"] > 1_000_000:
            continue                                         # 10M is slow; covered by the study script
        final, _ = run_loop({"n_sims": case["n_sims"]}, case["chunk_size"], golden["seed"])
        for key in STAT_KEYS:
            assert final[key] == pytest.approx(case[key], rel=1e-9), (case["n_sims"], case["chunk_size"], key)
        checked += 1
    assert checked >= 4


# --------------------------------------------------------------------------- #
# Integration with the existing project code (Role 1 files, unchanged)
# --------------------------------------------------------------------------- #
def test_problem_loads_through_contracts_registry():
    assert load_problem("montecarlo") is mc


def test_sequential_engine_runs_with_montecarlo():
    config = ExperimentConfig("montecarlo", dict(PARAMS), "sequential", 1, 3_000, "dynamic", 1, 42)
    config.validate()
    result = sequential_engine.run(config)
    assert result.error is None and result.iterations == 1
    assert len(result.task_events) == 7                     # 20000 / 3000 -> 6 full + 1 remainder
    out = result.final_output
    assert out["quality"] == out["var95"] > 0 and out["n_sims"] == 20_000


def test_sequential_engine_stop_event():
    stop = threading.Event()
    stop.set()
    result = sequential_engine.run(ExperimentConfig("montecarlo", dict(PARAMS), chunk_size=1_000), stop_event=stop)
    assert result.error == "stopped"


def test_orchestrator_writes_history_with_quality(tmp_path):
    history = str(tmp_path / "history.csv")
    config = ExperimentConfig("montecarlo", dict(PARAMS), "sequential", 1, 5_000, "dynamic", 2, 42)
    results = run_experiment(config, history_path=history)
    rows = read_rows(history)
    assert len(results) == len(rows) == 2 and all(r["error"] == "" for r in rows)
    assert all(float(r["quality"]) > 0 for r in rows) and rows[0]["size"] == "20000"
    assert rows[0]["quality"] != rows[1]["quality"]           # rep 1 uses seed + 1


def test_bad_params_reported_as_error_via_orchestrator(tmp_path):
    config = ExperimentConfig("montecarlo", {"n_sims": 100, "params_path": str(tmp_path / "nope.json")},
                              "sequential", 1, 10, "dynamic", 1, 1)
    results = run_experiment(config, history_path=str(tmp_path / "h.csv"))
    assert results[0].error and "ValueError" in results[0].error
