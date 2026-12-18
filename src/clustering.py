"""
Hierarchical clustering (extra): groups the patients without using the class and compares the
clusters with Low/Moderate/High. Uses a sample of 3000 patients.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from sklearn.metrics import accuracy_score, balanced_accuracy_score

# Must come before the "from src... import ..." lines.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_loading import CLASS_NAMES, NUMERIC_FEATURES, ORDINAL_FEATURES, PROJECT_ROOT, load_data
from src.preprocessing import Preprocessor

# This section of the code was developed with the help of Artificial Intelligence.

SEED = 0
N_SAMPLE = 3000
N_CLUSTERS = 3
LINKAGES = ["single", "complete", "average", "ward"]
TABLES_DIR = PROJECT_ROOT / "results" / "tables"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"


def prepare(X):
    """Scales the data and keeps only the numerical and ordinal features."""
    Xp = Preprocessor("zscore").fit_transform(X)
    return Xp[NUMERIC_FEATURES + list(ORDINAL_FEATURES)].to_numpy()


def cluster_all(Z):
    """Runs the four linkage rules. Returns {name: cluster of each patient}."""
    return {f"Hierarchical ({m})": fcluster(linkage(Z, method=m), N_CLUSTERS, criterion="maxclust")
            for m in LINKAGES}


def contingency(labels, y):
    """Number of patients of each class in each cluster."""
    table = pd.crosstab(pd.Series(labels, name="cluster"), pd.Series(np.asarray(y), name="class"))
    return table.rename(columns=dict(enumerate(CLASS_NAMES)))


def evaluate(labels, y):
    """Assigns each cluster its most frequent class and measures accuracy and BACC."""
    majority = pd.Series(y).groupby(labels).agg(lambda s: s.mode()[0])
    y_pred = pd.Series(labels).map(majority)
    return {
        "n_clusters": len(set(labels)),
        "largest_cluster_%": 100 * pd.Series(labels).value_counts(normalize=True).iloc[0],
        "accuracy": accuracy_score(y, y_pred),
        "bacc": balanced_accuracy_score(y, y_pred),
    }


def plot_dendrogram(Z, path=None):
    """Dendrogram (Ward), showing only the last 30 merges."""
    fig, ax = plt.subplots(figsize=(8, 3.8))
    dendrogram(linkage(Z, method="ward"), truncate_mode="lastp", p=30, ax=ax,
               leaf_font_size=7, color_threshold=0, above_threshold_color="#257de0")
    ax.set_xlabel("Cluster (number of patients)")
    ax.set_ylabel("Ward distance")
    ax.set_title(f"Hierarchical clustering — {len(Z)} patients")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=150)
    return fig


if __name__ == "__main__":
    X, y = load_data()
    sample = X.sample(N_SAMPLE, random_state=SEED).index
    Z = prepare(X.loc[sample])
    y = y.loc[sample].to_numpy()

    labels = cluster_all(Z)
    table = pd.DataFrame([{"algorithm": name, **evaluate(lab, y)} for name, lab in labels.items()])
    table.to_csv(TABLES_DIR / "clustering.csv", index=False)
    print(table.round(3).to_string(index=False))

    for name in ["Hierarchical (complete)", "Hierarchical (ward)"]:
        print(f"\n{name}: patients of each class per cluster")
        print(contingency(labels[name], y))

    plot_dendrogram(Z, FIGURES_DIR / "clustering_dendrogram.png")
