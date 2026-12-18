"""
Feature selection, computed on the training set only: Kruskal-Wallis and ROC-AUC rankings,
removal of highly correlated features (Spearman) and performance vs number of features.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import kruskal
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.neighbors import KNeighborsClassifier

# Must come before the "from src... import ..." lines.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_loading import load_data
from src.feature_extraction import add_features
from src.partitioning import N_REPEATS, repeated_splits, split_data
from src.preprocessing import preprocess

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TABLES_DIR = PROJECT_ROOT / "results" / "tables"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"

CORR_THRESHOLD = 0.9   # |correlation| above this = redundant features
CORR_THRESHOLDS = [0.80, 0.85, 0.90, 0.95, None]   # thresholds to compare (None = no filter)
METHODS = ["kw", "auc"]


def kruskal_wallis_ranking(X, y):
    """Returns a table (feature, H, p_value) sorted from the largest to the smallest H."""
    rows = []
    for col in X.columns:
        values = X[col]
        low = values[y == 0]        # feature values of the Low patients
        moderate = values[y == 1]   # feature values of the Moderate patients
        high = values[y == 2]       # feature values of the High patients
        if values.nunique() == 1:
            h, p = 0.0, 1.0   # constant feature in training: separates nothing (and kruskal would fail)
        else:
            h, p = kruskal(low, moderate, high)
        rows.append({"feature": col, "H": h, "p_value": p})
    return pd.DataFrame(rows).sort_values("H", ascending=False).reset_index(drop=True)


def roc_auc_ranking(X, y):
    """Returns a table with the one-vs-rest AUC of each feature, per class and the mean,
    sorted from the largest to the smallest mean. Uses max(AUC, 1 - AUC)."""
    classes = sorted(y.unique())
    rows = []
    for col in X.columns:
        row = {"feature": col}
        for c in classes:
            auc = roc_auc_score(y == c, X[col])   # class c (positive) vs the other two
            row[f"auc_{c}"] = max(auc, 1 - auc)
        row["auc_mean"] = (row["auc_0"] + row["auc_1"] + row["auc_2"]) / 3   # mean of the 3 classes
        rows.append(row)
    return pd.DataFrame(rows).sort_values("auc_mean", ascending=False).reset_index(drop=True)


def rank_features(X, y, method="kw"):
    """List of features from best to worst, according to "kw" or "auc"."""
    if method == "kw":
        return kruskal_wallis_ranking(X, y)["feature"].tolist()
    if method == "auc":
        return roc_auc_ranking(X, y)["feature"].tolist()
    raise ValueError(f"method must be one of {METHODS}")


def correlation_filter(X, ranking, threshold=CORR_THRESHOLD):
    """Goes through the ranking from best to worst and discards the redundant features.

    Returns (kept, dropped):
    - kept: features that are kept, in ranking order;
    - dropped: {discarded feature: (already chosen feature it is correlated with, correlation)}.
    """
    corr = X[ranking].corr(method="spearman").abs()   # Spearman correlation between all features
    kept = []      # kept features (in ranking order)
    dropped = {}   # discarded features: {feature: (correlated feature, correlation)}
    for col in ranking:
        # the already chosen feature most correlated with this one
        if kept:
            most_similar = corr.loc[col, kept].idxmax()
            value = corr.loc[col, most_similar]
            if value > threshold:
                dropped[col] = (most_similar, round(value, 3))
                continue
        kept.append(col)
    return kept, dropped


def select_features(X_train, y_train, method="kw", k=None, corr_threshold=CORR_THRESHOLD):
    """Chooses the features using the training set only.

    1. ranks the features by Kruskal-Wallis ("kw") or ROC-AUC ("auc");
    2. removes the redundant ones (|correlation| > corr_threshold); None = remove none;
    3. keeps the k best (k=None = all remaining).
    Returns the list of columns to use in training, validation and test.
    """
    # 1. rank the features from best to worst
    ranking = rank_features(X_train, y_train, method)

    # 2. remove the redundant ones
    if corr_threshold is not None:
        ranking, _ = correlation_filter(X_train, ranking, corr_threshold)

    # 3. keep only the k best
    if k is not None:
        ranking = ranking[:k]

    return ranking


def make_knn():
    """Default classifier for the curse of dimensionality curve.
    kNN uses distances between patients, so it is among the most affected by useless features."""
    return KNeighborsClassifier(n_neighbors=15)


def performance_vs_k(X_train, y_train, X_val, y_val, ranking, make_clf=make_knn, ks=None):
    """Curse of dimensionality: trains with the top-k features of the ranking and measures on validation.

    Returns a table (k, f1_macro, roc_auc) with one row per value of k.
    f1_macro = mean F1 of the 3 classes (does not favour the majority class, Low).
    roc_auc  = one-vs-rest AUC, mean of the 3 classes.
    """
    if ks is None:
        ks = range(1, len(ranking) + 1)
    rows = []
    for k in ks:
        cols = ranking[:k]
        clf = make_clf().fit(X_train[cols], y_train)
        y_pred = clf.predict(X_val[cols])
        y_prob = clf.predict_proba(X_val[cols])
        rows.append({
            "k": k,
            "f1_macro": f1_score(y_val, y_pred, average="macro"),
            "roc_auc": roc_auc_score(y_val, y_prob, multi_class="ovr", average="macro"),
        })
    return pd.DataFrame(rows)

# This section of the code was developed with the help of Artificial Intelligence.

def curse_of_dimensionality(X, y, n_repeats=N_REPEATS, make_clf=make_knn, corr_threshold=CORR_THRESHOLD,
                            scaling="zscore"):
    """Repeats the performance-vs-k curve for several splits (seeds) and both rankings.
    In each seed, the pre-processing and the ranking are redone with that seed's training set only.
    Returns a table with all rows (seed, method, k, f1_macro, roc_auc).
    """
    results = []
    for seed, (X_train, X_val, X_test, y_train, y_val, _) in repeated_splits(X, y, n_repeats):
        X_train_p, X_val_p, _ = preprocess(X_train, X_val, X_test, scaling=scaling)
        for method in METHODS:
            ranking = select_features(X_train_p, y_train, method=method, corr_threshold=corr_threshold)
            curve = performance_vs_k(X_train_p, y_train, X_val_p, y_val, ranking, make_clf)
            curve["seed"] = seed
            curve["method"] = method
            results.append(curve)
    return pd.concat(results, ignore_index=True)


def threshold_sensitivity(X, y, thresholds=CORR_THRESHOLDS, n_repeats=N_REPEATS, make_clf=make_knn,
                          max_k=10, scaling="zscore"):
    """Impact of the correlation threshold on validation performance, for several splits.

    For each threshold, computes the performance-vs-k curve (Kruskal-Wallis ranking) up to max_k features.
    It only goes up to max_k because the best k is well below it (see the full curve).
    Returns a table (seed, threshold, n_features, k, f1_macro, roc_auc).
    "n_features" = how many features remain after the filter.
    """
    results = []
    for seed, (X_train, X_val, X_test, y_train, y_val, _) in repeated_splits(X, y, n_repeats):
        X_train_p, X_val_p, _ = preprocess(X_train, X_val, X_test, scaling=scaling)
        for t in thresholds:
            ranking = select_features(X_train_p, y_train, method="kw", corr_threshold=t)
            curve = performance_vs_k(X_train_p, y_train, X_val_p, y_val, ranking, make_clf,
                                     ks=range(1, max_k + 1))
            curve["seed"] = seed
            curve["threshold"] = "no filter" if t is None else f"{t:.2f}"   # text, for grouping
            curve["n_features"] = len(ranking)
            results.append(curve)
    return pd.concat(results, ignore_index=True)


METRIC_LABELS = {"f1_macro": "macro F1", "roc_auc": "ROC-AUC"}


def plot_curse(summary, metric="f1_macro", path=None):
    """Plot of the mean ± standard deviation (over seeds) of the metric versus k, one line per ranking."""

    colors = {"kw": "#257de0", "auc": "#f47230"}
    names = {"kw": "Kruskal-Wallis", "auc": "ROC-AUC"}
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for method in METHODS:
        s = summary[summary["method"] == method]
        ax.plot(s["k"], s["mean"], color=colors[method], lw=2, marker="o", ms=4, label=names[method])
        ax.fill_between(s["k"], s["mean"] - s["std"], s["mean"] + s["std"], color=colors[method], alpha=0.15, lw=0)
    # vertical line at the k with the best mean (of both rankings)
    best = summary.loc[summary["mean"].idxmax()]
    ax.axvline(best["k"], color="#999999", ls="--", lw=1)
    ax.annotate(f"best: k={int(best['k'])} ({best['mean']:.3f})", (best["k"], best["mean"]),
                xytext=(8, 4), textcoords="offset points", fontsize=9, color="#333333")
    ax.set_xlabel("Number of features (top-k of the ranking)")
    ax.set_ylabel(f"Validation {METRIC_LABELS.get(metric, metric)} (mean ± std)")
    ax.set_title(f"Curse of dimensionality — kNN (k=15), {summary['n_seeds'].iloc[0]} splits")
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
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y, seed=0)
    X_train_p, X_val_p, X_test_p = preprocess(X_train, X_val, X_test, scaling="zscore")
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("Features after pre-processing:", X_train_p.shape[1])

    # 1. and 2. Rankings (seed 0, training only)
    kw = kruskal_wallis_ranking(X_train_p, y_train)
    auc = roc_auc_ranking(X_train_p, y_train)
    ranks = kw[["feature", "H", "p_value"]].merge(auc[["feature", "auc_0", "auc_1", "auc_2", "auc_mean"]], on="feature")
    ranks["rank_kw"] = ranks["H"].rank(ascending=False).astype(int)
    ranks["rank_auc"] = ranks["auc_mean"].rank(ascending=False).astype(int)
    ranks.to_csv(TABLES_DIR / "feature_ranking_seed0.csv", index=False)

    with pd.option_context("display.width", 140, "display.max_rows", 100):
        print("\nRanking (Kruskal-Wallis and ROC-AUC, auc_c = class c vs rest):")
        print(ranks.round({"H": 1, "auc_0": 3, "auc_1": 3, "auc_2": 3, "auc_mean": 3}).to_string(index=False))

    # Do the two methods agree? (Spearman correlation between the two orders)
    print("\nAgreement between the rankings (Spearman):", round(ranks["rank_kw"].corr(ranks["rank_auc"], method="spearman"), 3))

    # 3. Correlation between features
    corr = X_train_p.corr(method="spearman").abs()
    pairs = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack()
    print("\nMost correlated feature pairs (Spearman |ρ|):")
    print(pairs.sort_values(ascending=False).head(10).round(3).to_string())

    kept, dropped = correlation_filter(X_train_p, kw["feature"].tolist())
    print(f"\nCorrelation filter (|ρ| > {CORR_THRESHOLD}): {len(kept)} of {X_train_p.shape[1]} kept")
    for col, (other, r) in dropped.items():
        print(f"  dropped {col}  (ρ={r} with {other})")

    # 4. Curse of dimensionality (N_REPEATS splits, validation metric)
    print(f"\nComputing the performance vs number of features curve ({N_REPEATS} splits)...")
    curve = curse_of_dimensionality(X, y, n_repeats=N_REPEATS)
    curve.to_csv(TABLES_DIR / "curse_of_dimensionality.csv", index=False)

    for metric in ["f1_macro", "roc_auc"]:
        summary = (curve.groupby(["method", "k"])[metric]
                   .agg(["mean", "std", "count"]).rename(columns={"count": "n_seeds"}).reset_index())
        plot_curse(summary, metric, FIGURES_DIR / f"curse_of_dimensionality_{metric}.png")
        print(f"\nValidation {metric} (mean ± std over seeds):")
        for method in METHODS:
            s = summary[summary["method"] == method].set_index("k")
            best = s["mean"].idxmax()
            print(f"  {method:>3}: best k={best} -> {s.loc[best, 'mean']:.3f} ± {s.loc[best, 'std']:.3f}"
                  f" | k=5: {s.loc[5, 'mean']:.3f} | k=10: {s.loc[10, 'mean']:.3f} | all (k={s.index.max()}): {s['mean'].iloc[-1]:.3f}")

    # 5. Impact of the correlation threshold
    print("\nFeatures kept with each threshold (seed 0):")
    for t in CORR_THRESHOLDS:
        if t is None:
            kept, dropped = kw["feature"].tolist(), {}
        else:
            kept, dropped = correlation_filter(X_train_p, kw["feature"].tolist(), t)
        name = "no filter" if t is None else f"{t:.2f}"
        print(f"  {name:>10}: {len(kept)} kept | top-3 = {kept[:3]} | dropped = {list(dropped)}")

    print(f"\nComputing the impact of the correlation threshold ({N_REPEATS} splits)...")
    thr_results = threshold_sensitivity(X, y)
    thr_results.to_csv(TABLES_DIR / "correlation_threshold.csv", index=False)

    thr_summary = thr_results.groupby(["threshold", "k"])["f1_macro"].agg(["mean", "std"]).reset_index()
    print("\nValidation macro F1 at the best k of each threshold (mean ± std over seeds):")
    for name, s in thr_summary.groupby("threshold"):
        best = s.loc[s["mean"].idxmax()]
        print(f"  {name:>10}: best k={int(best['k'])} -> {best['mean']:.3f} ± {best['std']:.3f}")

    print("\nTables in results/tables/ and figures in results/figures/")
