"""K-Means problem (Role 2). Implements the Problem interface in contracts.py.

TODO(Role 2): fill every function. Keep these exact names and signatures.
The final state returned by combine() must contain "quality" (= SSE).
"""
from contracts import Chunk


def make_data(params: dict, seed: int):
    """ndarray (n_points, d). Load params["data_path"] if given, else generate
    k_true blobs (see make_data(n, d, k_true, seed) in the role sheet)."""
    raise NotImplementedError("Role 2")


def make_chunks(data, params: dict, chunk_size: int, seed: int) -> list:
    """[Chunk(i, start, end, data[start:end]), ...]; last chunk may be shorter."""
    raise NotImplementedError("Role 2")


def initial_state(data, params: dict, seed: int) -> dict:
    """{"centers": rng.choice(n, K, replace=False) rows, "iteration": 0, "quality": None}"""
    raise NotImplementedError("Role 2")


def process_chunk(chunk: Chunk, state: dict):
    """-> (sums[K, d], counts[K], sse) for chunk.payload against state["centers"]."""
    raise NotImplementedError("Role 2")


def combine(partials: list, state: dict):
    """partials in chunk-ID order -> (new_state, done). Keep old center if a cluster is empty.
    new_state = {"centers", "iteration", "shift", "quality": sse}."""
    raise NotImplementedError("Role 2")
