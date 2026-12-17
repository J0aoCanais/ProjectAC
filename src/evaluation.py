"""
Métricas por classe (one-vs-rest) e em média (macro): sensibilidade, especificidade,
precisão, F1 e ROC-AUC, mais a accuracy. A sensibilidade macro é igual à BACC.

f1_macro é a média do F1 das 3 classes; mf1_aulas usa a precisão e a sensibilidade macro (T2).
"""

import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_loading import CLASS_NAMES

# Esta secção de código foi desenvolvida com recurso a Inteligência Artificial.

METRICS = ["sensitivity", "specificity", "precision", "f1", "roc_auc"]


def get_scores(model, X):
    """Devolve uma matriz (n_exemplos x 3) com um score por classe.

    Usa predict_proba se o modelo tiver; senão usa decision_function (ex.: SVM).
    Se não tiver nenhum dos dois devolve None (fica sem ROC-AUC).
    """
    if hasattr(model, "predict_proba"):
        try:
            return model.predict_proba(X)
        except AttributeError:  # ex.: SVC com probability=False
            pass
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    return None


def compute_metrics(y_true, y_pred, scores=None, n_classes=len(CLASS_NAMES)):
    """Calcula as métricas por classe e a média macro.

    Devolve um dicionário, por exemplo:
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
        fn = cm[k, :].sum() - tp      # eram da classe k mas foram para outra
        fp = cm[:, k].sum() - tp      # foram para a classe k mas eram de outra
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
    res["mf1_aulas"] = 2 * mpr * mss / (mpr + mss)

    return res


def iqr(x):
    """Amplitude interquartil: Q3 - Q1."""
    return np.percentile(x, 75) - np.percentile(x, 25)


def summarize(results, group_cols=("variant", "model"), metrics=None):
    """Agrega os resultados das repetições.

    results: DataFrame com uma linha por (repetição, variante, modelo) e uma coluna por métrica.
    Devolve, para cada grupo e métrica: média, desvio padrão, mediana e IQR.
    """
    group_cols = list(group_cols)
    if metrics is None:
        metrics = ["accuracy"] + [f"{m}_macro" for m in METRICS] + ["mf1_aulas"]

    summary = results.groupby(group_cols)[metrics].agg(["mean", "std", "median", iqr])
    # colunas com um só nível: f1_macro_mean, f1_macro_std, ...
    summary.columns = [f"{m}_{stat}" for m, stat in summary.columns]
    return summary.reset_index()


def format_mean_std(summary, metric):
    """Texto "média ± std" de uma métrica, útil para as tabelas do relatório."""
    return summary[f"{metric}_mean"].map("{:.3f}".format) + " ± " + summary[f"{metric}_std"].map("{:.3f}".format)


if __name__ == "__main__":
    # Teste pequeno com um exemplo feito à mão
    y_true = [0, 0, 0, 0, 1, 1, 1, 2, 2, 2]
    y_pred = [0, 0, 0, 1, 1, 1, 2, 2, 2, 0]
    print("Matriz de confusão (linhas = verdadeiro, colunas = previsto):")
    print(confusion_matrix(y_true, y_pred))

    m = compute_metrics(y_true, y_pred)
    for k, v in m.items():
        if not np.isnan(v):
            print(f"{k:22s} {v:.3f}")
