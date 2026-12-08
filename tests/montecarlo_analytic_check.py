"""Analytic sanity check for the Monte Carlo problem (Role 3). Run from the project root:

    python tests/montecarlo_analytic_check.py
    python tests/montecarlo_analytic_check.py --n-sims 1000000

For ONE asset the return is log-normal, so the mean, P(loss) and VaR 95% have closed
forms. We simulate each asset of the default portfolio on its own (weight 1, no
correlation) through the sequential engine and compare with the formulas. The mean must
be within 4 standard errors; P(loss) and VaR within a small tolerance. Also checks the
full portfolio mean against sum_i w_i (exp(mu_i T) - 1). Exit code is 1 on any mismatch.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from contracts import ExperimentConfig  # noqa: E402
from engines import sequential_engine  # noqa: E402
from problems import montecarlo_problem as mc  # noqa: E402


def simulate(assets, n_sims: int, seed: int) -> dict:
    """assets = dict of asset parameters, or None for the default portfolio."""
    params = {"n_sims": n_sims} if assets is None else {"n_sims": n_sims, "assets": assets}
    config = ExperimentConfig("montecarlo", params,
                              "sequential", 1, 50_000, "dynamic", 1, seed)
    result = sequential_engine.run(config)
    if result.error:
        raise RuntimeError(result.error)
    return result.final_output


def single_asset(mu: float, sigma: float, horizon: float) -> dict:
    return {"assets": ["one"], "mu": [mu], "sigma": [sigma], "correlation": [[1.0]],
            "weights": [1.0], "initial_value": 1.0, "horizon": horizon}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-sims", type=int, default=2_000_000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)

    data = mc.default_params()
    ok = True
    print(f"{'asset':12s} {'mu':>6s} {'sigma':>6s} | {'mean sim':>10s} {'mean exact':>10s} {'z':>6s} | "
          f"{'VaR sim':>8s} {'VaR exact':>9s} | {'P(loss) sim':>11s} {'exact':>7s}")
    for name, mu, sigma in zip(data["assets"], data["mu"], data["sigma"]):
        out = simulate(single_asset(float(mu), float(sigma), data["horizon"]), a.n_sims, a.seed)
        exact = mc.analytic_single_asset(float(mu), float(sigma), data["horizon"])
        stderr = out["std"] / np.sqrt(out["n_sims"])
        z = (out["mean"] - exact["mean"]) / stderr
        good = (abs(z) < 4 and abs(out["var95"] - exact["var95"]) < 2e-3
                and abs(out["p_loss"] - exact["p_loss"]) < 2e-3)
        ok &= good
        print(f"{name:12s} {mu:6.3f} {sigma:6.3f} | {out['mean']:10.6f} {exact['mean']:10.6f} {z:6.2f} | "
              f"{out['var95']:8.5f} {exact['var95']:9.5f} | {out['p_loss']:11.5f} {exact['p_loss']:7.5f} "
              f"{'OK' if good else 'MISMATCH'}")

    portfolio = simulate(None, a.n_sims, a.seed)
    z = (portfolio["mean"] - portfolio["expected_return_analytic"]) / (portfolio["std"] / np.sqrt(portfolio["n_sims"]))
    good = abs(z) < 4
    ok &= good
    print(f"\nportfolio mean {portfolio['mean']:.6f} vs exact {portfolio['expected_return_analytic']:.6f} "
          f"(z = {z:.2f}) {'OK' if good else 'MISMATCH'}")
    print("ALL OK" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
