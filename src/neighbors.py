"""Compatibility helpers for Scanpy neighbourhood graphs."""

from functools import wraps

import numpy as np


def ensure_contiguous_umap_neighbors():
    """Make the Scanpy connectivity workaround safe to install more than once."""
    from scanpy import neighbors

    try:
        from scanpy.neighbors import _connectivity
    except ImportError:
        return

    original = getattr(_connectivity, "umap", None)
    if original is None or getattr(original, "_mlhealth_contiguous", False):
        return

    @wraps(original)
    def contiguous(knn_indices, knn_dists, *args, **kwargs):
        return original(
            np.ascontiguousarray(knn_indices),
            np.ascontiguousarray(knn_dists),
            *args,
            **kwargs,
        )

    contiguous._mlhealth_contiguous = True
    _connectivity.umap = contiguous
    if getattr(neighbors, "umap", None) is original:
        neighbors.umap = contiguous
