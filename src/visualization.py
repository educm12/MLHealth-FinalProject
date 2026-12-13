"""Simple Matplotlib plots for comparing our cell embeddings."""

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


def plot_categorical_embedding(embedding, labels, ax, title, axis_labels,
                               sample_indices):
    """Use the same cell sample and label colours in each embedding plot."""
    categories = pd.Categorical(labels)
    if (categories.codes < 0).any():
        raise ValueError("Embedding labels must not be missing.")
    n_groups = len(categories.categories)
    if n_groups <= 10:
        palette = "tab10"
    elif n_groups <= 20:
        palette = "tab20"
    else:
        palette = "turbo"
    cmap = plt.get_cmap(palette, n_groups)
    colors = cmap(np.arange(n_groups))
    coordinates = np.asarray(embedding)[sample_indices]
    ax.scatter(coordinates[:, 0], coordinates[:, 1], s=2, alpha=0.65,
               c=colors[categories.codes[sample_indices]], rasterized=True,
               linewidths=0)
    handles = [Line2D([], [], marker="o", linestyle="", markersize=4,
                      color=colors[i], label=str(label))
               for i, label in enumerate(categories.categories)]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1),
              fontsize=7, ncol=2 if n_groups > 20 else 1, frameon=False)
    ax.set(title=title, xlabel=axis_labels[0], ylabel=axis_labels[1])
