"""
Per-class (one-vs-rest) and averaged (macro) metrics: sensitivity, specificity,
precision, F1 and ROC-AUC, plus accuracy. The macro sensitivity equals the BACC.

f1_macro is the mean F1 of the 3 classes; mf1_lectures uses the macro precision and sensitivity (lecture T2).
"""

import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_loading import CLASS_NAMES

# This section of the code was developed with the help of Artificial Intelligence.

METRICS = ["sensitivity", "specificity", "precision", "f1", "roc_auc"]


def get_scores(model, X):
    """Returns a matrix (n_samples x 3) with one score per class.

    Uses predict_proba if the model has it; otherwise decision_function (e.g. SVM).
    If it has neither, returns None (no ROC-AUC).
    """
    if hasattr(model, "predict_proba"):
        try:
            return model.predict_proba(X)
        except AttributeError:  # e.g. SVC with probability=False
            pass
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    return None


def compute_metrics(y_true, y_pred, scores=None, n_classes=len(CLASS_NAMES)):
    """Computes the per-class metrics and the macro average.

    Returns a dictionary, for example:
        {"accuracy": ..., "f1_macro": ..., "f1_Low": ..., "sensitivity_High": ..., ...}
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=range(n_classes))
    total = cm.sum()

    res = {"accuracy": accuracy_score(y_true, y_pred)}
    per_class = {m: [] for m in METRICS}

    for k in range(n_classes):
        tp = cm[k, k]
        fn = cm[k, :].sum() - tp      # were class k but were predicted as another
        fp = cm[:, k].sum() - tp      # were predicted as class k but were another
        tn = total - tp - fn - fp

        sens = tp / (tp + fn) if tp + fn > 0 else 0.0
        spec = tn / (tn + fp) if tn + fp > 0 else 0.0
        prec = tp / (tp + fp) if tp + fp > 0 else 0.0
        f1 = 2 * prec * sens / (prec + sens) if prec + sens > 0 else 0.0

        if scores is not None:
            auc = roc_auc_score(y_true == k, scores[:, k])
        else:
            auc = np.nan

        for m, v in zip(METRICS, [sens, spec, prec, f1, auc]):
            per_class[m].append(v)
            res[f"{m}_{CLASS_NAMES[k]}"] = v

    for m in METRICS:
        res[f"{m}_macro"] = np.mean(per_class[m])

    mpr, mss = res["precision_macro"], res["sensitivity_macro"]
    res["mf1_lectures"] = 2 * mpr * mss / (mpr + mss)

    return res


def iqr(x):
    """Interquartile range: Q3 - Q1."""
    return np.percentile(x, 75) - np.percentile(x, 25)


def summarize(results, group_cols=("variant", "model"), metrics=None):
    """Aggregates the results of the repeats.

    results: DataFrame with one row per (repeat, variant, model) and one column per metric.
    Returns, for each group and metric: mean, standard deviation, median and IQR.
    """
    group_cols = list(group_cols)
    if metrics is None:
        metrics = ["accuracy"] + [f"{m}_macro" for m in METRICS] + ["mf1_lectures"]

    summary = results.groupby(group_cols)[metrics].agg(["mean", "std", "median", iqr])
    # single-level columns: f1_macro_mean, f1_macro_std, ...
    summary.columns = [f"{m}_{stat}" for m, stat in summary.columns]
    return summary.reset_index()


def format_mean_std(summary, metric):
    """Text "mean ± std" of a metric, for the report tables."""
    return summary[f"{metric}_mean"].map("{:.3f}".format) + " ± " + summary[f"{metric}_std"].map("{:.3f}".format)


if __name__ == "__main__":
    # Small test with a hand-made example
    y_true = [0, 0, 0, 0, 1, 1, 1, 2, 2, 2]
    y_pred = [0, 0, 0, 1, 1, 1, 2, 2, 2, 0]
    print("Confusion matrix (rows = true, columns = predicted):")
    print(confusion_matrix(y_true, y_pred))

    m = compute_metrics(y_true, y_pred)
    for k, v in m.items():
        if not np.isnan(v):
            print(f"{k:22s} {v:.3f}")
