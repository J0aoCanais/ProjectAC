"""
Statistical classifiers: Minimum Distance (Euclidean and Mahalanobis), Fisher LDA and
Bayes with full covariance (QDA).

Before using them, drop_collinear() removes pulse_pressure (systolic - diastolic), so that
the covariance matrix is not singular.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis

# Must come before the "from src... import ..." lines.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_loading import load_data
from src.feature_extraction import add_features
from src.feature_selection import FIGURES_DIR, TABLES_DIR, performance_vs_k, select_features
from src.partitioning import N_REPEATS, repeated_splits, split_data
from src.preprocessing import preprocess

REG_PARAM = 1e-3   # covariance regularisation in Bayes (QDA)
BP_FEATURES = ["pulse_pressure", "blood_pressure_systolic", "blood_pressure_diastolic"]


# This section of the code was developed with the help of Artificial Intelligence.

class MinimumDistanceClassifier(ClassifierMixin, BaseEstimator):
    """Minimum Distance to the class centres, Euclidean or Mahalanobis.

    BaseEstimator / ClassifierMixin from sklearn only make this classifier
    work like the sklearn ones.
    """

    def __init__(self, metric="euclidean"):
        self.metric = metric

    def fit(self, X, y):
        """Stores the centre (mean) of each class and, for Mahalanobis, the inverse covariance."""
        if self.metric not in ["euclidean", "mahalanobis"]:
            raise ValueError('metric must be "euclidean" or "mahalanobis"')
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.means_ = np.array([X[y == c].mean(axis=0) for c in self.classes_])

        if self.metric == "mahalanobis":
            # Pooled covariance: covariance of each class, weighted by its number of patients
            # (atleast_2d makes it work with a single feature too)
            weighted_sum = sum((np.sum(y == c) - 1) * np.atleast_2d(np.cov(X[y == c], rowvar=False))
                       for c in self.classes_)
            cov = weighted_sum / (len(y) - len(self.classes_))
            self.inv_cov_ = np.linalg.pinv(cov)   # pinv: works even if the covariance is singular
        return self

    def _distances(self, X):
        """Squared distance of each patient to each class centre: table (patients x classes)."""
        X = np.asarray(X, dtype=float)
        d = np.empty((len(X), len(self.classes_)))
        for i, center in enumerate(self.means_):
            diff = X - center
            if self.metric == "euclidean":
                d[:, i] = (diff ** 2).sum(axis=1)
            else:
                d[:, i] = ((diff @ self.inv_cov_) * diff).sum(axis=1)
        return d

    def predict(self, X):
        """Class of the nearest centre."""
        return self.classes_[self._distances(X).argmin(axis=1)]

    def predict_proba(self, X):
        """Normalised exp(-d²/2). One column per class."""
        d = self._distances(X)
        d = d - d.min(axis=1, keepdims=True)   # avoids exp of very negative numbers (gives 0)
        p = np.exp(-d / 2)
        return p / p.sum(axis=1, keepdims=True)


class FisherLDAClassifier(ClassifierMixin, BaseEstimator):
    """Fisher LDA: LDA projection + Euclidean Minimum Distance in the projected space."""

    def __init__(self, n_components=None):
        self.n_components = n_components   # None = the maximum possible (2 with 3 classes)

    def fit(self, X, y):
        self.lda_ = LinearDiscriminantAnalysis(n_components=self.n_components).fit(X, y)
        self.md_ = MinimumDistanceClassifier("euclidean").fit(self.lda_.transform(X), y)
        self.classes_ = self.md_.classes_
        return self

    def predict(self, X):
        return self.md_.predict(self.lda_.transform(X))

    def predict_proba(self, X):
        return self.md_.predict_proba(self.lda_.transform(X))


def make_bayes(reg_param=REG_PARAM):
    """Bayes with full-covariance Gaussians, one per class (sklearn QDA)."""
    return QuadraticDiscriminantAnalysis(reg_param=reg_param)


# To create each classifier by name (e.g. STATISTICAL_CLASSIFIERS["bayes"]())
STATISTICAL_CLASSIFIERS = {
    "min_dist_euclidean": lambda: MinimumDistanceClassifier("euclidean"),
    "min_dist_mahalanobis": lambda: MinimumDistanceClassifier("mahalanobis"),
    "fisher_lda": lambda: FisherLDAClassifier(),
    "bayes": lambda: make_bayes(),
}

NAMES = {
    "min_dist_euclidean": "Min. distance (Euclidean)",
    "min_dist_mahalanobis": "Min. distance (Mahalanobis)",
    "fisher_lda": "Fisher LDA",
    "bayes": "Bayes (QDA)",
}

def drop_collinear(cols):
    """If pulse_pressure, systolic and diastolic are all in cols, removes pulse_pressure."""
    if all(c in cols for c in BP_FEATURES):
        return [c for c in cols if c != "pulse_pressure"]
    return list(cols)


def statistical_vs_k(X, y, n_repeats=N_REPEATS, scaling="zscore"):
    """Validation performance of each statistical classifier versus the number of features.

    Uses the same ranking as the selection (Kruskal-Wallis + correlation filter), without
    pulse_pressure when there is collinearity. Everything is fitted on each seed's training set.
    Returns a table (seed, classifier, k, f1_macro, roc_auc).
    """
    results = []
    for seed, (X_train, X_val, X_test, y_train, y_val, _) in repeated_splits(X, y, n_repeats):
        X_train_p, X_val_p, _ = preprocess(X_train, X_val, X_test, scaling=scaling)
        ranking = drop_collinear(select_features(X_train_p, y_train, method="kw"))
        for name, make_clf in STATISTICAL_CLASSIFIERS.items():
            curve = performance_vs_k(X_train_p, y_train, X_val_p, y_val, ranking, make_clf)
            curve["seed"] = seed
            curve["classifier"] = name
            results.append(curve)
    return pd.concat(results, ignore_index=True)


def plot_statistical_vs_k(summary, path=None):
    """Macro F1 (mean ± std over seeds) versus the number of features, one line per classifier."""
    colors = {
        "min_dist_euclidean": "#257de0",
        "min_dist_mahalanobis": "#f47230",
        "fisher_lda": "#00b894",
        "bayes": "#f2a600",
    }
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name in STATISTICAL_CLASSIFIERS:
        s = summary[summary["classifier"] == name]
        ax.plot(s["k"], s["mean"], color=colors[name], lw=2, marker="o", ms=3, label=NAMES[name])
        ax.fill_between(s["k"], s["mean"] - s["std"], s["mean"] + s["std"], color=colors[name], alpha=0.15, lw=0)
    ax.set_xlabel("Number of features (top-k of the ranking)")
    ax.set_ylabel("Validation macro F1 (mean ± std)")
    ax.set_title(f"Statistical classifiers vs number of features — {N_REPEATS} splits")
    ax.grid(axis="y", color="#e5e5e5")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=150)
    return fig


if __name__ == "__main__":
    X, y = load_data()
    X = add_features(X)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Quick check (seed 0): the 3 selected features and all features
    X_train, X_val, X_test, y_train, y_val, _ = split_data(X, y, seed=0)
    X_train_p, X_val_p, X_test_p = preprocess(X_train, X_val, X_test, scaling="zscore")
    top3 = drop_collinear(select_features(X_train_p, y_train, method="kw", k=3))
    all_cols = drop_collinear(select_features(X_train_p, y_train, method="kw"))

    print("Seed 0, validation. Top-3:", top3, f"| all: {len(all_cols)} features")
    for cols, cols_name in [(top3, "top-3"), (all_cols, "all")]:
        for name, make_clf in STATISTICAL_CLASSIFIERS.items():
            r = performance_vs_k(X_train_p, y_train, X_val_p, y_val, cols, make_clf, ks=[len(cols)])
            print(f"  {cols_name:>6} | {NAMES[name]:<27} F1 {r['f1_macro'].iloc[0]:.3f} | AUC {r['roc_auc'].iloc[0]:.3f}")

    # 2. Performance vs number of features, for each classifier (N_REPEATS splits)
    print(f"\nComputing performance vs number of features ({N_REPEATS} splits)...")
    res = statistical_vs_k(X, y)
    res.to_csv(TABLES_DIR / "statistical_vs_k.csv", index=False)

    summary = res.groupby(["classifier", "k"])["f1_macro"].agg(["mean", "std"]).reset_index()
    plot_statistical_vs_k(summary, FIGURES_DIR / "statistical_vs_k.png")

    print("\nValidation macro F1 (mean ± std over seeds):")
    for name in STATISTICAL_CLASSIFIERS:
        s = summary[summary["classifier"] == name].set_index("k")
        best = s["mean"].idxmax()
        print(f"  {NAMES[name]:<27} best k={best:>2} -> {s.loc[best, 'mean']:.3f} ± {s.loc[best, 'std']:.3f}"
              f" | k=3: {s.loc[3, 'mean']:.3f} | all (k={s.index.max()}): {s['mean'].iloc[-1]:.3f}")

    print("\nTables in results/tables/ and figures in results/figures/")
