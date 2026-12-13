"""Small, sparse-safe helpers for the preprocessing notebook."""

import numpy as np
from scipy import sparse


def read_sparse_selection(matrix, columns, *, row_mask=None, chunk_size=1024):
    """Read selected rows and columns without a full-width intermediate slice."""
    blocks = []
    for start in range(0, matrix.shape[0], chunk_size):
        stop = min(start + chunk_size, matrix.shape[0])
        block_mask = slice(None) if row_mask is None else row_mask[start:stop]
        if row_mask is not None and not block_mask.any():
            continue
        blocks.append(sparse.csr_matrix(matrix[start:stop])[block_mask, :][:, columns])
    if not blocks:
        raise ValueError("No cells remain after row selection. Check the input and QC thresholds.")
    return sparse.vstack(blocks, format="csr")


def count_gene_detection(matrix, cell_mask, chunk_size=1024):
    """Count cells expressing each gene, using only cells that pass QC."""
    detected = np.zeros(matrix.shape[1], dtype=np.int64)
    for start in range(0, matrix.shape[0], chunk_size):
        stop = min(start + chunk_size, matrix.shape[0])
        local_mask = cell_mask[start:stop]
        if not local_mask.any():
            continue
        block = matrix[start:stop][local_mask]
        detected += np.asarray((block > 0).sum(axis=0)).ravel().astype(np.int64)
    return detected


def validate_model_inputs(adata, target_sum=10000, chunk_size=1024):
    """Verify counts and log-normalized expression on identical cells and genes.

    Normalization denominators refer to all QC-retained genes before HVG selection,
    so sums over the selected HVGs are not expected to equal target_sum.
    """
    assert adata.obs_names.is_unique and adata.var_names.is_unique
    assert "counts" in adata.layers, "A counts layer is required."
    assert adata.var["highly_variable"].all(), "Only the common HVG panel is expected."
    assert sparse.issparse(adata.X) and sparse.issparse(adata.layers["counts"])
    denominators = adata.obs["normalization_total_counts"].to_numpy()
    assert np.isfinite(denominators).all() and (denominators > 0).all()
    max_error = 0.0
    zero_count_cells = 0
    for start in range(0, adata.n_obs, chunk_size):
        stop = min(start + chunk_size, adata.n_obs)
        counts = adata.layers["counts"][start:stop].tocsr()
        expression = adata.X[start:stop].tocsr()
        values = counts.data
        assert np.isfinite(values).all() and (values >= 0).all()
        assert np.all(np.abs(values - np.rint(values)) <= 1e-6)
        assert np.isfinite(expression.data).all() and (expression.data >= 0).all()
        zero_count_cells += int((np.asarray(counts.sum(axis=1)).ravel() == 0).sum())
        expected = counts.astype(np.float64).multiply(
            (target_sum / denominators[start:stop])[:, None]).tocsr()
        expected.data = np.log1p(expected.data)
        difference = expression - expected
        if difference.nnz:
            max_error = max(max_error, float(np.max(np.abs(difference.data))))
    assert zero_count_cells == 0, "Some cells have no counts in the selected HVGs."
    assert max_error < 1e-5, "X does not match the documented count normalization."
    return {"max_log_normalization_error": max_error,
            "zero_count_cells_in_hvg_panel": zero_count_cells,
            "count_values_checked": int(adata.layers["counts"].nnz)}
