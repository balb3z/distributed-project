"""Monte Carlo portfolio problem (Role 3). Implements the Problem interface in contracts.py.

TODO(Role 3): fill every function. Keep these exact names and signatures.
The final state returned by combine() must contain "quality" (= VaR 95%).
"""
from contracts import Chunk


def make_data(params: dict, seed: int) -> dict:
    """Asset parameters: load_params(params["params_path"]) or the default set
    (>= 3 assets, mu, sigma, correlation, weights, initial value, horizon)."""
    raise NotImplementedError("Role 3")


def make_chunks(data, params: dict, chunk_size: int, seed: int) -> list:
    """n = params["n_sims"]; children = SeedSequence(seed).spawn(n_chunks);
    [Chunk(i, start, end, children[i]), ...]. Seeds are tied to chunks, not workers."""
    raise NotImplementedError("Role 3")


def initial_state(data, params: dict, seed: int) -> dict:
    """Everything process_chunk needs: asset params + Cholesky factor."""
    raise NotImplementedError("Role 3")


def process_chunk(chunk: Chunk, state: dict):
    """-> float64 array of len(chunk) portfolio returns, rng = default_rng(chunk.payload)."""
    raise NotImplementedError("Role 3")


def combine(partials: list, state: dict):
    """Concatenate in chunk-ID order -> ({"mean", "p_loss", "var95", "cvar99", "quality": var95}, True)."""
    raise NotImplementedError("Role 3")
