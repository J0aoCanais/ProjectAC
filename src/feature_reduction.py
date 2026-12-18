"""
Dimensionality reduction with PCA and LDA (at most 2 components, since there are 3 classes).
Fitted on the training set only.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

# Must come before the "from src... import ..." lines.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_loading import CLASS_NAMES, load_data
from src.feature_extraction import add_features
from src.feature_selection import FIGURES_DIR, TABLES_DIR, make_knn, performance_vs_k
from src.partitioning import N_REPEATS, repeated_splits, split_data
from src.preprocessing import preprocess

VARIANCE_TARGET = 0.95   # fraction of the variance PCA should keep

# Same class colours as the EDA (01_eda.ipynb): one hue (blue), light -> dark,
# because the classes are ordered (Low < Moderate < High)
CLASS_COLORS = {"Low": "#84b9f3", "Moderate": "#257de0", "High": "#0f4a96"}

def pca_reduce(X_train, X_val, X_test, n_components=VARIANCE_TARGET):
    """Fits PCA on the training set and applies it to the three sets.
    n_components:
    - integer (e.g. 10) = keep that many components;
    - number between 0 and 1 (e.g. 0.95) = keep the components needed to
      explain that fraction of the variance.
    Returns (X_train_r, X_val_r, X_test_r, pca), with columns PC1, PC2, ...
    """
    pca = PCA(n_components=n_components).fit(X_train)
    columns = [f"PC{i + 1}" for i in range(pca.n_components_)]

    X_train_r = pd.DataFrame(pca.transform(X_train), columns=columns, index=X_train.index)
    X_val_r = pd.DataFrame(pca.transform(X_val), columns=columns, index=X_val.index)
    X_test_r = pd.DataFrame(pca.transform(X_test), columns=columns, index=X_test.index)
    return X_train_r, X_val_r, X_test_r, pca


def lda_reduce(X_train, y_train, X_val, X_test, n_components=2):
    """Fits LDA on the training set (with the classes) and applies it to the three sets.

    With 3 classes, n_components can be 1 or 2.
    Returns (X_train_r, X_val_r, X_test_r, lda), with columns LD1, LD2.
    """
    lda = LinearDiscriminantAnalysis(n_components=n_components).fit(X_train, y_train)
    columns = [f"LD{i + 1}" for i in range(n_components)]

    X_train_r = pd.DataFrame(lda.transform(X_train), columns=columns, index=X_train.index)
    X_val_r = pd.DataFrame(lda.transform(X_val), columns=columns, index=X_val.index)
    X_test_r = pd.DataFrame(lda.transform(X_test), columns=columns, index=X_test.index)
    return X_train_r, X_val_r, X_test_r, lda


def explained_variance_table(pca):
    """Table with the variance explained by each component and the cumulative one."""
    table = pd.DataFrame({
        "component": [f"PC{i + 1}" for i in range(pca.n_components_)],
        "variance": pca.explained_variance_ratio_,
    })
    table["cumulative"] = table["variance"].cumsum()
    return table


def n_components_for(pca, variance):
    """Minimum number of components that explain at least `variance` (e.g. 0.95) of the variance."""
    cumulative = np.cumsum(pca.explained_variance_ratio_)
    return int(np.argmax(cumulative >= variance)) + 1   # argmax = first position where it is True


def top_loadings(pca, feature_names, n_pcs=3, n_features=5):
    """For the first n_pcs components, the n_features original features with the largest weight.
    Helps to understand what each component "represents"."""
    rows = []
    for i in range(n_pcs):
        weights = pd.Series(pca.components_[i], index=feature_names)
        largest = weights.abs().sort_values(ascending=False).head(n_features).index
        for f in largest:
            rows.append({"component": f"PC{i + 1}", "feature": f, "weight": weights[f]})
    return pd.DataFrame(rows)

# This section of the code was developed with the help of Artificial Intelligence.

def plot_explained_variance(pca, path=None):
    """Cumulative explained variance versus the number of components, with the 90/95/99% lines."""
    cumulative = np.cumsum(pca.explained_variance_ratio_)
    n = np.arange(1, len(cumulative) + 1)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(n, cumulative, color="#257de0", lw=2, marker="o", ms=4)
    for v in [0.90, 0.95, 0.99]:
        k = n_components_for(pca, v)
        ax.axhline(v, color="#999999", ls="--", lw=1)
        ax.annotate(f"{int(v * 100)}%: {k} components", (n[-1], v), xytext=(0, -12),
                    textcoords="offset points", ha="right", fontsize=9, color="#333333")
    ax.set_xlabel("Number of principal components")
    ax.set_ylabel("Cumulative explained variance")
    ax.set_title("PCA — explained variance (training set, seed 0)")
    ax.grid(axis="y", color="#e5e5e5")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=150)
    return fig


def plot_lda(X_lda, y, path=None):
    """Patients projected on the 2 LDA components, one colour per class."""
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for c, name in enumerate(CLASS_NAMES):
        points = X_lda[y == c]
        ax.scatter(points["LD1"], points["LD2"], s=6, alpha=0.5, color=CLASS_COLORS[name], label=name)
    ax.set_xlabel("LD1")
    ax.set_ylabel("LD2")
    ax.set_title("LDA — training set projection (seed 0)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, markerscale=3)
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=150)
    return fig


def reduction_performance(X, y, n_repeats=N_REPEATS, make_clf=make_knn, scaling="zscore"):
    """Impact of the reduction on performance (on the VALIDATION set), for several splits.

    In each seed (everything fitted on that seed's training set only):
    - PCA with 1, 2, ..., all components;
    - LDA with 1 and 2 components;
    - no reduction (all features), for comparison.
    Returns a table (seed, method, k, f1_macro, roc_auc).
    """
    results = []
    for seed, (X_train, X_val, X_test, y_train, y_val, _) in repeated_splits(X, y, n_repeats):
        X_train_p, X_val_p, X_test_p = preprocess(X_train, X_val, X_test, scaling=scaling)

        # PCA: the components are already ordered (PC1 = most variance), so
        # "top-k components" works like the top-k of the selection ranking.
        X_train_r, X_val_r, _, _ = pca_reduce(X_train_p, X_val_p, X_test_p, n_components=None)
        curve = performance_vs_k(X_train_r, y_train, X_val_r, y_val, list(X_train_r.columns), make_clf)
        curve["method"] = "pca"
        curve["seed"] = seed
        results.append(curve)

        # LDA: 1 and 2 components
        X_train_r, X_val_r, _, _ = lda_reduce(X_train_p, y_train, X_val_p, X_test_p, n_components=2)
        curve = performance_vs_k(X_train_r, y_train, X_val_r, y_val, ["LD1", "LD2"], make_clf)
        curve["method"] = "lda"
        curve["seed"] = seed
        results.append(curve)

        # No reduction: all pre-processed features
        all_cols = list(X_train_p.columns)
        curve = performance_vs_k(X_train_p, y_train, X_val_p, y_val, all_cols, make_clf, ks=[len(all_cols)])
        curve["method"] = "none"
        curve["seed"] = seed
        results.append(curve)

    return pd.concat(results, ignore_index=True)


if __name__ == "__main__":
    X, y = load_data()
    X = add_features(X)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y, seed=0)
    X_train_p, X_val_p, X_test_p = preprocess(X_train, X_val, X_test, scaling="zscore")
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("Features after pre-processing:", X_train_p.shape[1])

    # 1. PCA (seed 0, with all components to see the variance)
    _, _, _, pca = pca_reduce(X_train_p, X_val_p, X_test_p, n_components=None)
    table = explained_variance_table(pca)
    table.to_csv(TABLES_DIR / "pca_explained_variance.csv", index=False)
    plot_explained_variance(pca, FIGURES_DIR / "pca_explained_variance.png")

    print("\nPCA - explained variance (first 10 components):")
    print(table.head(10).round(3).to_string(index=False))
    for v in [0.90, 0.95, 0.99]:
        print(f"Components for {int(v * 100)}% of the variance: {n_components_for(pca, v)}")

    print("\nFeatures with the largest weight in the first 3 components:")
    print(top_loadings(pca, X_train_p.columns).round(3).to_string(index=False))

    # 2. LDA (seed 0)
    X_train_lda, _, _, lda = lda_reduce(X_train_p, y_train, X_val_p, X_test_p, n_components=2)
    plot_lda(X_train_lda, y_train, FIGURES_DIR / "lda_projection.png")
    print("\nLDA - fraction of the class separation in each component:",
          lda.explained_variance_ratio_.round(3).tolist())

    # 3. Impact on performance (N_REPEATS splits, kNN, validation)
    print(f"\nComputing performance with PCA / LDA / no reduction ({N_REPEATS} splits)...")
    res = reduction_performance(X, y, n_repeats=N_REPEATS)
    res.to_csv(TABLES_DIR / "reduction_performance.csv", index=False)

    summary = res.groupby(["method", "k"])[["f1_macro", "roc_auc"]].agg(["mean", "std"])
    pca_summary = summary.loc["pca"]
    best_k = pca_summary[("f1_macro", "mean")].idxmax()

    print("\nValidation macro F1 and ROC-AUC (mean ± std over seeds), kNN (k=15):")
    rows = [
        ("no reduction", summary.loc["none"].iloc[0]),
        ("LDA, 1 component", summary.loc[("lda", 1)]),
        ("LDA, 2 components", summary.loc[("lda", 2)]),
        (f"PCA, {best_k} components (best)", pca_summary.loc[best_k]),
        (f"PCA, {n_components_for(pca, 0.95)} components (95% var., seed 0)", pca_summary.loc[n_components_for(pca, 0.95)]),
    ]
    for name, r in rows:
        print(f"  {name:<38} F1 {r[('f1_macro', 'mean')]:.3f} ± {r[('f1_macro', 'std')]:.3f}"
              f" | AUC {r[('roc_auc', 'mean')]:.3f} ± {r[('roc_auc', 'std')]:.3f}")

    print("\nTables in results/tables/ and figures in results/figures/")
