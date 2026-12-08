"""Monte Carlo portfolio risk problem (Role 3)

Implements the Problem interface in contracts.py. Each simulation draws one
correlated return for every asset over the horizon and turns it into one
portfolio return. The engines split the n_sims simulations into chunks;
combine() glues the chunk results back together and computes the risk numbers.

Model (geometric Brownian motion, one step over the horizon T):
    z        ~ N(0, C)  correlated normals, z = L @ e with L = cholesky(C), e ~ N(0, I)
    R_i      = exp((mu_i - 0.5 sigma_i^2) T + sigma_i sqrt(T) z_i) - 1
    R_port   = sum_i w_i R_i

Seeds belong to chunks, not to workers:
    children = SeedSequence(seed).spawn(n_chunks)  ->  chunk i uses default_rng(children[i])
so a chunk produces the same numbers whichever process or Dask worker runs it, and
in whichever order. Sequential, multi-core and Dask runs with the same seed and the
same chunk_size therefore give bit-identical results. A DIFFERENT chunk_size gives
different (but statistically equivalent) random numbers, which is why contracts.py
says to use the same chunk size in all modes when comparing correctness.

Final state (from combine): mean, std, p_loss, var95, cvar99 (as fractions of the
initial value), the same in money, a small histogram for the GUI, and
"quality" = var95.
"""
import json
import os

import numpy as np

from contracts import Chunk

DEFAULT_PARAMS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "montecarlo_params.json")

# Same values as montecarlo_params.json; used if the file is missing.
DEFAULT_ASSETS = {
    "assets": ["Equities", "Bonds", "Gold", "Real estate"],
    "mu": [0.08, 0.03, 0.05, 0.06],
    "sigma": [0.20, 0.06, 0.15, 0.18],
    "correlation": [
        [1.00, 0.20, 0.10, 0.60],
        [0.20, 1.00, 0.30, 0.25],
        [0.10, 0.30, 1.00, 0.15],
        [0.60, 0.25, 0.15, 1.00],
    ],
    "weights": [0.40, 0.30, 0.15, 0.15],
    "initial_value": 1_000_000.0,
    "horizon": 1.0,
}

HISTOGRAM_BINS = 100


# --------------------------------------------------------------------------- #
# Parameters
# --------------------------------------------------------------------------- #
def load_params(path: str) -> dict:
    """Read and validate the asset parameters from a JSON file."""
    try:
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot load Monte Carlo parameters from {path!r}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"{path!r} must contain a JSON object")
    return validate_params(raw)


def default_params() -> dict:
    """The default asset set (from montecarlo_params.json, or the copy in this module)."""
    if os.path.exists(DEFAULT_PARAMS_PATH):
        return load_params(DEFAULT_PARAMS_PATH)
    return validate_params(DEFAULT_ASSETS)


def validate_params(raw: dict) -> dict:
    """Check the asset parameters and convert them to float64 arrays.
    Raises ValueError with a clear message (the GUI shows it as is)."""
    for key in ("mu", "sigma", "correlation", "weights"):
        if key not in raw:
            raise ValueError(f"Monte Carlo parameters are missing {key!r}")
    try:
        mu = np.asarray(raw["mu"], dtype=np.float64)
        sigma = np.asarray(raw["sigma"], dtype=np.float64)
        corr = np.asarray(raw["correlation"], dtype=np.float64)
        weights = np.asarray(raw["weights"], dtype=np.float64)
        initial_value = float(raw.get("initial_value", 1.0))
        horizon = float(raw.get("horizon", 1.0))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Monte Carlo parameters must be numbers: {exc}") from exc

    n = mu.size
    if mu.ndim != 1 or n < 1:
        raise ValueError("mu must be a non-empty list of numbers")
    if sigma.shape != (n,) or weights.shape != (n,):
        raise ValueError(f"mu, sigma and weights must have the same length (got {mu.size}, {sigma.size}, {weights.size})")
    if corr.shape != (n, n):
        raise ValueError(f"correlation must be a {n}x{n} matrix (got shape {corr.shape})")
    for name, arr in (("mu", mu), ("sigma", sigma), ("correlation", corr), ("weights", weights)):
        if not np.isfinite(arr).all():
            raise ValueError(f"{name} contains NaN or infinite values")
    if (sigma < 0).any():
        raise ValueError("volatilities (sigma) must be >= 0")
    if not np.allclose(corr, corr.T, atol=1e-12):
        raise ValueError("correlation matrix must be symmetric")
    if not np.allclose(np.diag(corr), 1.0, atol=1e-12):
        raise ValueError("correlation matrix must have 1.0 on the diagonal")
    if np.abs(corr).max() > 1.0 + 1e-12:
        raise ValueError("correlations must be between -1 and 1")
    try:
        np.linalg.cholesky(corr)
    except np.linalg.LinAlgError:
        raise ValueError("correlation matrix must be positive definite (Cholesky failed)") from None
    if not np.isclose(weights.sum(), 1.0, atol=1e-9):
        raise ValueError(f"weights must sum to 1 (got {weights.sum():.6g})")
    if not np.isfinite(initial_value) or initial_value <= 0:
        raise ValueError("initial_value must be > 0")
    if not np.isfinite(horizon) or horizon <= 0:
        raise ValueError("horizon must be > 0 (years)")

    names = list(raw.get("assets") or [f"asset_{i}" for i in range(n)])
    if len(names) != n:
        raise ValueError(f"assets has {len(names)} names but there are {n} assets")
    return {"assets": names, "mu": mu, "sigma": sigma, "correlation": corr, "weights": weights,
            "initial_value": initial_value, "horizon": horizon}


# --------------------------------------------------------------------------- #
# Problem interface
# --------------------------------------------------------------------------- #
def make_data(params: dict, seed: int) -> dict:
    """Asset parameters: params["assets"] if it is a dict of parameters, else
    load_params(params["params_path"]), else the default set. The seed is not used
    (the parameters are not random)."""
    if isinstance(params.get("assets"), dict):
        return validate_params(params["assets"])
    if params.get("params_path"):
        return load_params(params["params_path"])
    return default_params()


def chunk_ranges(n_sims: int, chunk_size: int) -> list:
    """(chunk_id, n_in_chunk) pairs; every chunk has chunk_size simulations except the
    last one, which holds the remainder."""
    n_sims, chunk_size = int(n_sims), int(chunk_size)
    if n_sims < 1:
        raise ValueError(f"n_sims must be >= 1 (got {n_sims})")
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1 (got {chunk_size})")
    return [(chunk_id, min(chunk_size, n_sims - start))
            for chunk_id, start in enumerate(range(0, n_sims, chunk_size))]


def make_chunks(data, params: dict, chunk_size: int, seed: int) -> list:
    """[Chunk(i, start, end, children[i]), ...] with children = SeedSequence(seed).spawn(n_chunks).
    Seeds are tied to chunks, not workers, so every mode gives identical numbers."""
    ranges = chunk_ranges(params.get("n_sims", 0), chunk_size)
    children = np.random.SeedSequence(int(seed)).spawn(len(ranges))
    chunks, start = [], 0
    for (chunk_id, n_in_chunk), child in zip(ranges, children):
        chunks.append(Chunk(chunk_id, start, start + n_in_chunk, child))
        start += n_in_chunk
    return chunks


def initial_state(data, params: dict, seed: int) -> dict:
    """Everything process_chunk needs, precomputed once: drift and volatility over the
    horizon, the Cholesky factor of the correlation matrix and the weights."""
    T = data["horizon"]
    return {
        "assets": list(data["assets"]),
        "drift": (data["mu"] - 0.5 * data["sigma"] ** 2) * T,     # (mu - sigma^2/2) T
        "vol": data["sigma"] * np.sqrt(T),                          # sigma sqrt(T)
        "cholesky": np.linalg.cholesky(data["correlation"]),        # lower triangular L, L L^T = C
        "weights": data["weights"],
        "mu": data["mu"],
        "initial_value": data["initial_value"],
        "horizon": T,
        "n_sims": int(params.get("n_sims", 0)),
        "iteration": 0,
        "quality": None,
    }


def process_chunk(chunk: Chunk, state: dict):
    """-> float64 array of len(chunk) portfolio returns. rng = default_rng(chunk.payload).

    Returns ALL values, not an average: VaR and CVaR need the whole distribution."""
    rng = np.random.default_rng(chunk.payload)
    n_assets = state["cholesky"].shape[0]
    e = rng.standard_normal((len(chunk), n_assets))          # independent N(0, 1)
    z = e @ state["cholesky"].T                               # rows ~ N(0, C)
    asset_returns = np.expm1(state["drift"] + state["vol"] * z)   # exp(...) - 1, accurate near 0
    return np.ascontiguousarray(asset_returns @ state["weights"], dtype=np.float64)


def risk_stats(returns) -> dict:
    """Mean, std, P(loss), VaR 95% and worst-1% average (CVaR 99%) of portfolio returns.
    VaR and CVaR are positive numbers = size of the loss as a fraction of the initial value."""
    r = np.asarray(returns, dtype=np.float64)
    p5, p1 = np.percentile(r, [5, 1])
    return {
        "mean": float(r.mean()),
        "std": float(r.std(ddof=1)) if r.size > 1 else 0.0,
        "p_loss": float(np.mean(r < 0)),
        "var95": float(-p5),
        "cvar99": float(-r[r <= p1].mean()),
    }


def combine(partials: list, state: dict):
    """partials in chunk-ID order -> (final_state, True). Monte Carlo is a single round.

    final_state = {"mean", "std", "p_loss", "var95", "cvar99", "*_value" (money),
                   "n_sims", "histogram", "quality": var95, ...}

    All chunk arrays are concatenated (10M float64 = 80 MB) because the percentile needs
    every value. Returning a histogram per chunk instead would use far less memory, but
    VaR would then only be as precise as the bin width.
    """
    if not partials:
        raise ValueError("combine() needs at least one partial result")
    returns = np.concatenate([np.asarray(p, dtype=np.float64) for p in partials])
    stats = risk_stats(returns)
    v0 = state["initial_value"]
    counts, edges = np.histogram(returns, bins=HISTOGRAM_BINS)
    final = {
        "assets": state["assets"],
        "initial_value": v0,
        "horizon": state["horizon"],
        "n_sims": int(returns.size),
        **stats,
        "mean_value": stats["mean"] * v0,
        "var95_value": stats["var95"] * v0,
        "cvar99_value": stats["cvar99"] * v0,
        "expected_return_analytic": analytic_mean(state),
        "histogram": {"counts": counts.tolist(), "edges": edges.tolist()},
        "iteration": 1,
        "quality": stats["var95"],
    }
    return final, True


# --------------------------------------------------------------------------- #
# Closed-form checks
# --------------------------------------------------------------------------- #
def analytic_mean(state: dict) -> float:
    """Exact expected portfolio return: sum_i w_i (exp(mu_i T) - 1)."""
    return float(np.dot(state["weights"], np.expm1(state["mu"] * state["horizon"])))


def analytic_single_asset(mu: float, sigma: float, horizon: float = 1.0) -> dict:
    """Closed-form mean, P(loss) and VaR 95% of ONE asset (log-normal return)."""
    from statistics import NormalDist
    nd = NormalDist()
    m, s = (mu - 0.5 * sigma ** 2) * horizon, sigma * np.sqrt(horizon)
    return {
        "mean": float(np.expm1(mu * horizon)),
        "p_loss": nd.cdf(-m / s) if s > 0 else float(m < 0),
        "var95": float(-np.expm1(m + s * nd.inv_cdf(0.05))),
    }
