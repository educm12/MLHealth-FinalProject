"""Clustering scores that we can reuse for the later model comparisons."""

import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


def evaluate_clustering(reference_labels, cluster_labels):
    """Compare matched cell labels, leaving out pairs with missing annotations."""
    reference = pd.Series(reference_labels).reset_index(drop=True)
    clusters = pd.Series(cluster_labels).reset_index(drop=True)
    if len(reference) != len(clusters):
        raise ValueError("Reference and cluster labels must have the same length.")
    valid = reference.notna() & clusters.notna()
    if valid.sum() < 2:
        raise ValueError("At least two cells with complete label pairs are required.")
    reference = reference.loc[valid].astype(str)
    clusters = clusters.loc[valid].astype(str)
    return {"evaluated_cells": int(valid.sum()), "excluded_cells": int((~valid).sum()),
            "reference_groups": int(reference.nunique()), "clusters": int(clusters.nunique()),
            "ari": float(adjusted_rand_score(reference, clusters)),
            "nmi": float(normalized_mutual_info_score(reference, clusters,
                                                     average_method="arithmetic"))}
