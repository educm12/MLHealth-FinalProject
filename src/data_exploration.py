"""Inspect expression matrices in small blocks without changing the source file."""

import numpy as np
import pandas as pd
from scipy import sparse


def inspect_matrix(matrix, gene_metadata, cell_names, chunk_size=1024):
    """Read the matrix in blocks and calculate QC for each cell.

    We check whether the values are consistent with counts. The histogram
    uses log1p on positive entries, and the summary gives the zero fraction.
    """
    n_cells, n_genes = matrix.shape
    totals = np.zeros(n_cells, dtype=np.float64)
    detected = np.zeros(n_cells, dtype=np.int64)
    mito_totals = np.zeros(n_cells, dtype=np.float64)
    if "mt" in gene_metadata and gene_metadata["mt"].dtype == bool:
        mito_mask = gene_metadata["mt"].to_numpy()
        mito_source = "var['mt']"
    else:
        symbols = gene_metadata.get("feature_name", pd.Series(gene_metadata.index))
        mito_mask = symbols.astype(str).str.upper().str.startswith("MT-").to_numpy()
        mito_source = "MT- gene symbol prefix"

    finite = nonnegative = integer_like = True
    nonzero = 0
    minimum, maximum = np.inf, -np.inf
    edges = np.linspace(0, 20, 161)
    histogram = np.zeros(len(edges) - 1, dtype=np.int64)
    overflow = 0
    for start in range(0, n_cells, chunk_size):
        stop = min(start + chunk_size, n_cells)
        block = matrix[start:stop]
        if sparse.issparse(block):
            block = block.tocsr()
            block.sum_duplicates()
            values = block.data
            detected[start:stop] = np.asarray((block > 0).sum(axis=1)).ravel()
        else:
            values = np.asarray(block).ravel()
            detected[start:stop] = np.count_nonzero(block > 0, axis=1)
        totals[start:stop] = np.asarray(block.sum(axis=1)).ravel()
        mito_totals[start:stop] = np.asarray(block[:, mito_mask].sum(axis=1)).ravel()
        finite_mask = np.isfinite(values)
        block_is_finite = bool(finite_mask.all())
        finite &= block_is_finite
        nonnegative &= bool((values >= 0).all())
        integer_like &= block_is_finite and bool(np.all(np.abs(values - np.rint(values)) <= 1e-6))
        nonzero += int(np.count_nonzero(values))
        valid = values[finite_mask]
        if valid.size:
            minimum = min(minimum, float(valid.min()))
            maximum = max(maximum, float(valid.max()))
        positive = valid[valid > 0].astype(np.float64)
        log_values = np.log1p(positive)
        histogram += np.histogram(log_values, bins=edges)[0]
        overflow += int((log_values > edges[-1]).sum())

    zero_fraction = 1 - nonzero / (n_cells * n_genes)
    if zero_fraction > 0:
        minimum = min(minimum, 0.0)
    percent_mito = np.full(n_cells, np.nan)
    np.divide(100 * mito_totals, totals, out=percent_mito, where=totals > 0)
    qc = pd.DataFrame({"detected_genes": detected, "total_expression": totals,
                       "percent_mito": percent_mito}, index=cell_names)
    summary = {
        "cells": n_cells, "genes": n_genes, "storage": type(matrix).__name__,
        "dtype": str(matrix.dtype), "finite": finite, "nonnegative": nonnegative,
        "integer_like": integer_like, "minimum": minimum, "maximum": maximum,
        "nonzero_entries": nonzero, "zero_percent": 100 * zero_fraction,
        "zero_total_cells": int((totals == 0).sum()),
        "mitochondrial_genes": int(mito_mask.sum()), "mitochondrial_source": mito_source,
        "histogram_overflow": overflow,
    }
    return summary, qc, histogram, edges
