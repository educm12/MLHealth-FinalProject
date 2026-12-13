"""Compare cluster assignments with the atlas annotations."""

import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


def evaluate_clustering(reference_labels, cluster_labels):
    """Score paired cell labels, skipping cells with either label missing."""
    reference = pd.Series(reference_labels).reset_index(drop=True)
    clusters = pd.Series(cluster_labels).reset_index(drop=True)
    if len(reference) != len(clusters):
        raise ValueError("Reference and cluster labels must have the same length.")
    valid = reference.notna() & clusters.notna()
    evaluated = int(valid.sum())
    if evaluated < 2:
        raise ValueError("At least two cells with complete label pairs are required.")
    reference = reference.loc[valid].astype(str)
    clusters = clusters.loc[valid].astype(str)
    return {
        "evaluated_cells": evaluated,
        "excluded_cells": len(valid) - evaluated,
        "reference_groups": int(reference.nunique()),
        "clusters": int(clusters.nunique()),
        "ari": float(adjusted_rand_score(reference, clusters)),
        "nmi": float(normalized_mutual_info_score(reference, clusters, average_method="arithmetic")),
    }
