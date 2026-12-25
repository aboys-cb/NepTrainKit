"""Shared sampling for plot ranges and thumbnail rasters."""

import numpy as np


def plot_sample_indices(count: int, limit: int) -> slice | np.ndarray:
    """Pick one reproducible point per interval without locking onto a force component."""
    if count <= limit:
        return slice(count)
    edges = np.arange(limit + 1, dtype=np.int64) * count // limit
    return np.random.default_rng(0).integers(edges[:-1], edges[1:])
