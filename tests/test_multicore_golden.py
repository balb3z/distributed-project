"""Multi-core engine vs the golden files from Roles 2 and 3.

Big cases (1M K-Means points, 10M simulations) are slow; they only run when you set
GOLDEN_FULL=1:   $env:GOLDEN_FULL=1; python -m pytest tests/test_multicore_golden.py -v
"""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from contracts import ExperimentConfig, load_engine

ROOT = Path(__file__).resolve().parent.parent
FULL = os.environ.get("GOLDEN_FULL") == "1"


def _golden(name):
    hits = list(ROOT.rglob(name))
    if not hits:
        pytest.skip(f"{name} not found in the repo (git pull?)")
    return json.loads(hits[0].read_text())


def _km_cases():
    hits = list(ROOT.rglob("golden_kmeans.json"))
    if not hits:
        return []
    g = json.loads(hits[0].read_text())
    return [(g, c) for c in g["cases"] if FULL or c["n_points"] <= 100_000]


def _mc_cases():
    hits = list(ROOT.rglob("golden_mc.json"))
    if not hits:
        return []
    g = json.loads(hits[0].read_text())
    return [(g, c) for c in g["cases"] if FULL or c["n_sims"] <= 1_000_000]


@pytest.mark.parametrize("sched", ["static", "dynamic"])
@pytest.mark.parametrize("g,case", _km_cases(),
                         ids=lambda v: f"n{v['n_points']}-k{v['k']}" if isinstance(v, dict) and "k" in v else "")
def test_kmeans_golden(g, case, sched):
    params = {"n_points": case["n_points"], "k": case["k"], **g["settings"]}
    cfg = ExperimentConfig("kmeans", params, "multicore", 4, g["chunk_size"], sched, 1, g["seed"])
    r = load_engine("multicore").run(cfg)
    assert r.error is None, r.error
    assert r.final_output["iteration"] == case["iterations"]
    np.testing.assert_allclose(r.final_output["centers"], case["centers"], atol=1e-6)
    assert r.final_output["quality"] == pytest.approx(case["final_sse"], rel=1e-9)


@pytest.mark.parametrize("sched", ["static", "dynamic"])
@pytest.mark.parametrize("g,case", _mc_cases(),
                         ids=lambda v: f"n{v['n_sims']}-c{v['chunk_size']}" if isinstance(v, dict) and "n_sims" in v else "")
def test_montecarlo_golden(g, case, sched):
    cfg = ExperimentConfig("montecarlo", {"n_sims": case["n_sims"]}, "multicore",
                           4, case["chunk_size"], sched, 1, g["seed"])
    r = load_engine("multicore").run(cfg)
    assert r.error is None, r.error
    for key in ("mean", "std", "p_loss", "var95", "cvar99"):
        assert r.final_output[key] == pytest.approx(case[key], rel=1e-9)