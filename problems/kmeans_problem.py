"""K-Means problem

Implements the Problem interface using process_chunk() to process
each chunk and combine() to update the cluster centers.

The same functions work with sequential, multi-core, and Dask engines.

Supports generated or file-based datasets, with configurable K,
max_iter, and tol.

A final pass calculates the SSE using the final centers to ensure
accurate clustering quality.
"""
import numpy as np

from contracts import Chunk

DEFAULT_K = 5
DEFAULT_MAX_ITER = 100
DEFAULT_TOL = 1e-4


def make_data(params: dict, seed: int):
    """ndarray (n_points, d), float64. Load params["data_path"] if given, else generate
    k_true Gaussian blobs: centers uniform in [-10, 10]^d, standard deviation 1."""
    data_path = params.get("data_path")
    if data_path:
        data = _load_data(data_path)
    else:
        n_points = int(params.get("n_points", 0))
        d = int(params.get("d", 2))
        k_true = int(params.get("k_true", params.get("k", DEFAULT_K)))
        if n_points < 1 or d < 1 or k_true < 1:
            raise ValueError(f"n_points, d and k_true must be >= 1 (got {n_points}, {d}, {k_true})")
        rng = np.random.default_rng(seed)
        blob_centers = rng.uniform(-10, 10, size=(k_true, d))
        blob_of_point = rng.integers(0, k_true, size=n_points)
        data = blob_centers[blob_of_point] + rng.normal(0.0, 1.0, size=(n_points, d))

    if data.ndim != 2 or data.shape[0] < 1 or data.shape[1] < 1:
        raise ValueError(f"dataset must be a non-empty 2D array, got shape {data.shape}")
    if not np.isfinite(data).all():
        raise ValueError("dataset contains NaN or infinite values")
    return data


def load_csv(path: str):
    """Read a comma-separated file into a float64 array, keeping numeric columns only.
    A header row and text columns come out as NaN and are dropped."""
    data = np.genfromtxt(path, delimiter=",", dtype=np.float64, ndmin=2)
    data = data[:, ~np.isnan(data).all(axis=0)]      # drop text columns
    return data[~np.isnan(data).all(axis=1)]         # drop the header row


def _load_data(path: str):
    """Read a .npy file or a .csv file."""
    try:
        data = np.load(path) if str(path).lower().endswith(".npy") else load_csv(path)
    except (OSError, ValueError) as exc:
        raise ValueError(f"cannot load dataset from {path!r}: {exc}") from exc
    return np.asarray(data, dtype=np.float64)


def make_chunks(data, params: dict, chunk_size: int, seed: int) -> list:
    """[Chunk(i, start, end, data[start:end]), ...]; last chunk may be shorter."""
    chunk_size = int(chunk_size)
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1 (got {chunk_size})")
    n_points = len(data)
    return [
        Chunk(chunk_id, start, min(start + chunk_size, n_points), data[start:start + chunk_size])
        for chunk_id, start in enumerate(range(0, n_points, chunk_size))
    ]


def initial_state(data, params: dict, seed: int) -> dict:
    """Pick k distinct data points as the starting centers (same seed -> same centers)."""
    k = int(params.get("k", DEFAULT_K))
    n_points = len(data)
    if k < 1:
        raise ValueError(f"k must be >= 1 (got {k})")
    if k > n_points:
        raise ValueError(f"k ({k}) cannot be larger than the number of points ({n_points})")
    rng = np.random.default_rng(seed)
    chosen = rng.choice(n_points, size=k, replace=False)
    return {
        "centers": np.array(data[chosen], dtype=np.float64),
        "iteration": 0,
        "quality": None,
        "max_iter": int(params.get("max_iter", DEFAULT_MAX_ITER)),
        "tol": float(params.get("tol", DEFAULT_TOL)),
        "final_pass": False,
    }


def process_chunk(chunk: Chunk, state: dict):
    """-> (sums[K, d], counts[K], sse) for chunk.payload against state["centers"]."""
    points = chunk.payload
    centers = state["centers"]
    k, d = centers.shape

    # Nearest center: |x - c|^2 = |x|^2 - 2 x.c + |c|^2, and |x|^2 does not change the
    # argmin. This avoids building a (points, K, d) array.
    nearest = np.argmin(-2.0 * points @ centers.T + (centers ** 2).sum(axis=1), axis=1)

    # Sum of the points of each cluster: one bincount over (cluster, dimension) pairs.
    flat_index = (nearest[:, None] * d + np.arange(d)).ravel()
    sums = np.bincount(flat_index, weights=points.ravel(), minlength=k * d).reshape(k, d)
    counts = np.bincount(nearest, minlength=k)

    # SSE from the exact differences to the assigned center (more accurate than the
    # expanded formula above).
    sse = float(((points - centers[nearest]) ** 2).sum())
    return sums, counts, sse


def combine(partials: list, state: dict):
    """partials in chunk-ID order -> (new_state, done). Keep old center if a cluster is empty.
    new_state = {"centers", "iteration", "shift", "quality": sse}.

    Normal round: update the centers. When the stopping rule is met (shift <= tol or
    max_iter reached) set "final_pass" and return done=False, asking for one more round.
    Final-pass round: the partials were computed with the final centers, so their global
    SSE is stored as "quality", the centers stay as they are, and done=True.
    "shift" is the largest distance any center moved in the last update.
    """
    if not partials:
        raise ValueError("combine() needs at least one partial result")
    total_sse = float(np.sum([sse for _, _, sse in partials]))

    if state.get("final_pass"):
        return {**state, "quality": total_sse, "final_pass": False}, True

    total_sums = np.sum([sums for sums, _, _ in partials], axis=0)
    total_counts = np.sum([counts for _, counts, _ in partials], axis=0)

    old_centers = state["centers"]
    new_centers = old_centers.copy()          # empty clusters keep their old center
    not_empty = total_counts > 0
    new_centers[not_empty] = total_sums[not_empty] / total_counts[not_empty, None]

    shift = float(np.linalg.norm(new_centers - old_centers, axis=1).max())
    iteration = state["iteration"] + 1
    stop = shift <= state["tol"] or iteration >= state["max_iter"]

    new_state = {
        "centers": new_centers,
        "iteration": iteration,
        "shift": shift,
        "quality": total_sse,                 # SSE of the OLD centers; replaced in the final pass
        "max_iter": state["max_iter"],        # carried along for the next round
        "tol": state["tol"],
        "final_pass": stop,
    }
    return new_state, False
