"""
Error analysis: confused classes, profile of the misclassified patients, limit of the
dataset (ideal classifier) and minimum-risk Bayes.

The formula that generated the dataset is only used here, to interpret the errors. No model sees it.
Run run_experiments.py first.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

# Must come before the "from src... import ..." lines.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.classifiers_statistical import make_bayes
from src.data_loading import CLASS_NAMES, PROJECT_ROOT, load_data
from src.evaluation import compute_metrics
from src.feature_extraction import add_features
from src.feature_selection import select_features
from src.partitioning import N_REPEATS, repeated_splits
from src.preprocessing import preprocess

# This section of the code was developed with the help of Artificial Intelligence.

TABLES_DIR = PROJECT_ROOT / "results" / "tables"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"
NOISE_STD = 1.5   # noise used in generate_dataset.py
PROFILE = ["fasting_blood_sugar", "hba1c_level", "age", "bmi"]


def error_types(pred):
    """For each model, % of test patients in each type of error (true -> predicted)."""
    models = [c for c in pred.columns if c not in ["seed", "patient", "y_true"]]
    rows = []
    for m in models:
        row = {"model": m, "errors_%": 100 * (pred[m] != pred["y_true"]).mean()}
        for t in range(3):
            for p in range(3):
                if t != p:
                    name = f"{CLASS_NAMES[t]}->{CLASS_NAMES[p]}"
                    row[name] = 100 * ((pred["y_true"] == t) & (pred[m] == p)).mean()
        rows.append(row)
    return pd.DataFrame(rows)


def count_wrong_models(pred):
    """Number of models that misclassify each patient."""
    models = [c for c in pred.columns if c not in ["seed", "patient", "y_true"]]
    return pred[models].ne(pred["y_true"], axis=0).sum(axis=1)


def error_profile(pred, X, model):
    """Median of the main features, by true and predicted class."""
    data = X.loc[pred["patient"], PROFILE].reset_index(drop=True)
    data["true"] = pred["y_true"].map(dict(enumerate(CLASS_NAMES))).to_numpy()
    data["pred"] = pred[model].map(dict(enumerate(CLASS_NAMES))).to_numpy()
    table = data.groupby(["true", "pred"])[PROFILE].median()
    table["n"] = data.groupby(["true", "pred"]).size()
    return table.loc[CLASS_NAMES]


def true_score(X):
    """Risk score of each patient from the generate_dataset.py formula, without the noise."""
    s = -12 + 0.03 * X["age"] + 0.05 * X["bmi"] + 0.5 * (X["family_history_diabetes"] == "Yes")
    s = s + 0.8 * X["hba1c_level"] + 0.005 * X["fasting_blood_sugar"]
    s = s + 0.001 * X["age"] * X["bmi"] + 0.005 * X["hba1c_level"] * X["fasting_blood_sugar"]
    return s


def class_limits(score):
    """Low/Moderate and Moderate/High limits: 60th and 85th percentiles of the noisy score.
    The original noise is not in the dataset, so it is simulated (20 times per patient)."""
    rng = np.random.default_rng(0)
    noisy = score.to_numpy() + rng.normal(0, NOISE_STD, size=(20, len(score)))
    return np.percentile(noisy, [60, 85])


def ideal_classifier(score, limits):
    """Probability of each class knowing the formula (only the noise is unknown)."""
    below_1 = norm.cdf((limits[0] - score) / NOISE_STD)
    below_2 = norm.cdf((limits[1] - score) / NOISE_STD)
    return np.column_stack([below_1, below_2 - below_1, 1 - below_2])


def plot_errors_by_score(pred, score, limits, model, path=None):
    """Error % of the model and of the ideal classifier versus the noise-free score."""
    s = score.loc[pred["patient"]].to_numpy()
    ideal = ideal_classifier(s, limits).argmax(axis=1)
    bins = np.arange(np.floor(np.percentile(s, 0.5)), np.ceil(np.percentile(s, 99.5)) + 0.5, 0.5)
    center = pd.cut(s, bins, labels=bins[:-1] + 0.25).astype(float)

    fig, ax = plt.subplots(figsize=(8, 4))
    for name, y_pred, color, style in [(model, pred[model], "#257de0", "-"), ("Ideal classifier", ideal, "#f47230", "--")]:
        error = pd.Series(100 * (np.asarray(y_pred) != pred["y_true"].to_numpy())).groupby(center).mean()
        ax.plot(error.index, error.values, color=color, ls=style, lw=2, marker="o", ms=4, label=name)
    for lim, name in zip(limits, ["Low | Moderate", "Moderate | High"]):
        ax.axvline(lim, color="#999999", ls=":", lw=1.2)
        ax.annotate(name, (lim, 1), xytext=(4, 0), textcoords="offset points", fontsize=8, color="#333333")
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Noise-free risk score (from the dataset generator)")
    ax.set_ylabel("Test error (%)")
    ax.set_title("Errors concentrate around the class limits")
    ax.grid(axis="y", color="#e5e5e5")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=150)
    return fig


def cost_matrix(c):
    """cost[i, k] = cost of deciding i when the true class is k (0 = Low, ..., 2 = High).
    Missing by one class costs 1 and by two costs 2; underestimating the risk costs c times more."""
    cost = np.zeros((3, 3))
    for i in range(3):
        for k in range(3):
            cost[i, k] = abs(i - k) * (c if i < k else 1)
    return cost


def minimum_risk(proba, c):
    """Chooses the class with the lowest expected risk: l_i = sum_k cost[i, k] * P(k | x)."""
    return (proba @ cost_matrix(c).T).argmin(axis=1)


def minimum_risk_experiment(X, y, costs=(1, 1.5, 2, 3), n_repeats=N_REPEATS):
    """Bayes with the 3 selected features: usual decision vs minimum risk, on validation and test."""
    rows = []
    X = add_features(X)
    for seed, (X_train, X_val, X_test, y_train, y_val, y_test) in repeated_splits(X, y, n_repeats):
        X_train, X_val, X_test = preprocess(X_train, X_val, X_test)
        cols = select_features(X_train, y_train, method="kw", k=3)
        bayes = make_bayes().fit(X_train[cols], y_train)
        for subset, Xc, yc in [("validation", X_val, y_val), ("test", X_test, y_test)]:
            proba = bayes.predict_proba(Xc[cols])
            rules = {"minimum error": proba.argmax(axis=1)}
            rules.update({f"minimum risk, c={c}": minimum_risk(proba, c) for c in costs})
            for name, y_pred in rules.items():
                rows.append({"seed": seed, "set": subset, "rule": name, **compute_metrics(yc, y_pred)})
    cols = ["f1_macro", "accuracy", "sensitivity_Low", "sensitivity_Moderate", "sensitivity_High", "specificity_High", "precision_High"]
    return pd.DataFrame(rows).groupby(["set", "rule"])[cols].agg(["mean", "std"])


if __name__ == "__main__":
    X, y = load_data()
    pred = pd.read_csv(TABLES_DIR / "predictions.csv")
    model = "Stacking"

    # 1. Error types
    types = error_types(pred)
    types.to_csv(TABLES_DIR / "error_types.csv", index=False)
    print("Error types (% of the test set):")
    print(types.round(1).to_string(index=False))

    n_models = pred.shape[1] - 3
    n_wrong = count_wrong_models(pred)
    print(f"\nCorrect for all {n_models} models: {100 * (n_wrong == 0).mean():.1f}% | wrong for all: {100 * (n_wrong == n_models).mean():.1f}%")
    print("% wrong for all models, by true class:")
    print((100 * (n_wrong == n_models).groupby(pred["y_true"]).mean()).round(1).rename(dict(enumerate(CLASS_NAMES))).to_string())

    # 2. Error profile
    profile = error_profile(pred, X, model)
    profile.to_csv(TABLES_DIR / "error_profile.csv")
    print(f"\nProfile (medians) by true and predicted class, {model}:")
    print(profile.round(1).to_string())

    # 3. Limit of the dataset
    score = true_score(X)
    limits = class_limits(score)
    ideal = ideal_classifier(score, limits)
    rows = []
    for seed, g in pred.groupby("seed"):
        p = ideal[g["patient"]]
        rows.append({"seed": seed, **compute_metrics(g["y_true"], p.argmax(axis=1), p)})
    cols = ["accuracy", "f1_macro", "sensitivity_macro", "roc_auc_macro"]
    limit = pd.DataFrame(rows)[cols].agg(["mean", "std"])
    limit.to_csv(TABLES_DIR / "ideal_limit.csv")
    print("\nIdeal classifier (knows the formula, not the noise):")
    print(limit.round(3).to_string())

    all_wrong = n_wrong == n_models
    ideal_wrong = ideal[pred["patient"]].argmax(axis=1) != pred["y_true"]
    print(f"\nOf the cases missed by all models, the ideal classifier also misses {100 * ideal_wrong[all_wrong].mean():.1f}%")
    plot_errors_by_score(pred, score, limits, model, FIGURES_DIR / "errors_vs_risk.png")

    # 4. Minimum risk
    risk = minimum_risk_experiment(X, y)
    risk.columns = [f"{m}_{e}" for m, e in risk.columns]
    risk.to_csv(TABLES_DIR / "minimum_risk.csv")
    print("\nBayes, usual decision vs minimum risk (means):")
    print(risk[[c for c in risk.columns if c.endswith("mean")]].round(3).to_string())
