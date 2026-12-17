"""
Análise de erros: classes confundidas, perfil dos pacientes mal classificados, limite do
dataset (classificador ideal) e Bayes de risco mínimo.

A fórmula que gerou o dataset só é usada aqui, para interpretar os erros. Nenhum modelo a vê.
Correr antes o run_experiments.py.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

# Tem de vir antes dos "from src... import ...".
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.classifiers_statistical import make_bayes
from src.data_loading import CLASS_NAMES, PROJECT_ROOT, load_data
from src.evaluation import compute_metrics
from src.feature_extraction import add_features
from src.feature_selection import select_features
from src.partitioning import N_REPEATS, repeated_splits
from src.preprocessing import preprocess

# Esta secção de código foi desenvolvida com recurso a Inteligência Artificial.

TABLES_DIR = PROJECT_ROOT / "results" / "tables"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"
NOISE_STD = 1.5   # ruído usado no generate_dataset.py
PROFILE = ["fasting_blood_sugar", "hba1c_level", "age", "bmi"]


def error_types(pred):
    """Para cada modelo, % de pacientes do teste em cada tipo de erro (verdadeira -> prevista)."""
    models = [c for c in pred.columns if c not in ["seed", "paciente", "y_true"]]
    rows = []
    for m in models:
        row = {"model": m, "errors_%": 100 * (pred[m] != pred["y_true"]).mean()}
        for t in range(3):
            for p in range(3):
                if t != p:
                    nome = f"{CLASS_NAMES[t]}->{CLASS_NAMES[p]}"
                    row[nome] = 100 * ((pred["y_true"] == t) & (pred[m] == p)).mean()
        rows.append(row)
    return pd.DataFrame(rows)


def count_wrong_models(pred):
    """Nº de modelos que falham cada paciente."""
    models = [c for c in pred.columns if c not in ["seed", "paciente", "y_true"]]
    return pred[models].ne(pred["y_true"], axis=0).sum(axis=1)


def error_profile(pred, X, model):
    """Mediana das features principais, por classe verdadeira e classe prevista."""
    dados = X.loc[pred["paciente"], PROFILE].reset_index(drop=True)
    dados["true"] = pred["y_true"].map(dict(enumerate(CLASS_NAMES))).to_numpy()
    dados["pred"] = pred[model].map(dict(enumerate(CLASS_NAMES))).to_numpy()
    tabela = dados.groupby(["true", "pred"])[PROFILE].median()
    tabela["n"] = dados.groupby(["true", "pred"]).size()
    return tabela.loc[CLASS_NAMES]


def true_score(X):
    """Risco de cada paciente pela fórmula do generate_dataset.py, sem o ruído."""
    s = -12 + 0.03 * X["age"] + 0.05 * X["bmi"] + 0.5 * (X["family_history_diabetes"] == "Yes")
    s = s + 0.8 * X["hba1c_level"] + 0.005 * X["fasting_blood_sugar"]
    s = s + 0.001 * X["age"] * X["bmi"] + 0.005 * X["hba1c_level"] * X["fasting_blood_sugar"]
    return s


def class_limits(score):
    """Limites Low/Moderate e Moderate/High: percentis 60 e 85 do risco com ruído.
    O ruído original não está no dataset, por isso simula-se (20 vezes por paciente)."""
    rng = np.random.default_rng(0)
    com_ruido = score.to_numpy() + rng.normal(0, NOISE_STD, size=(20, len(score)))
    return np.percentile(com_ruido, [60, 85])


def ideal_classifier(score, limits):
    """Probabilidade de cada classe conhecendo a fórmula (só o ruído é desconhecido)."""
    abaixo_1 = norm.cdf((limits[0] - score) / NOISE_STD)
    abaixo_2 = norm.cdf((limits[1] - score) / NOISE_STD)
    return np.column_stack([abaixo_1, abaixo_2 - abaixo_1, 1 - abaixo_2])


def plot_errors_by_score(pred, score, limits, model, path=None):
    """% de erro do modelo e do classificador ideal em função do risco sem ruído."""
    s = score.loc[pred["paciente"]].to_numpy()
    ideal = ideal_classifier(s, limits).argmax(axis=1)
    bins = np.arange(np.floor(np.percentile(s, 0.5)), np.ceil(np.percentile(s, 99.5)) + 0.5, 0.5)
    centro = pd.cut(s, bins, labels=bins[:-1] + 0.25).astype(float)

    fig, ax = plt.subplots(figsize=(8, 4))
    for nome, y_pred, cor, estilo in [(model, pred[model], "#257de0", "-"), ("Ideal classifier", ideal, "#f47230", "--")]:
        erro = pd.Series(100 * (np.asarray(y_pred) != pred["y_true"].to_numpy())).groupby(centro).mean()
        ax.plot(erro.index, erro.values, color=cor, ls=estilo, lw=2, marker="o", ms=4, label=nome)
    for lim, nome in zip(limits, ["Low | Moderate", "Moderate | High"]):
        ax.axvline(lim, color="#999999", ls=":", lw=1.2)
        ax.annotate(nome, (lim, 1), xytext=(4, 0), textcoords="offset points", fontsize=8, color="#333333")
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
    """custo[i, k] = custo de decidir i quando a classe verdadeira é k (0 = Low, ..., 2 = High).
    Errar por uma classe custa 1 e por duas custa 2; subestimar o risco custa c vezes mais."""
    custo = np.zeros((3, 3))
    for i in range(3):
        for k in range(3):
            custo[i, k] = abs(i - k) * (c if i < k else 1)
    return custo


def minimum_risk(proba, c):
    """Escolhe a classe com menor risco esperado: l_i = soma_k custo[i, k] * P(k | x)."""
    return (proba @ cost_matrix(c).T).argmin(axis=1)


def minimum_risk_experiment(X, y, costs=(1, 1.5, 2, 3), n_repeats=N_REPEATS):
    """Bayes com as 3 features selecionadas: decisão normal vs risco mínimo, na validação e no teste."""
    rows = []
    X = add_features(X)
    for seed, (X_train, X_val, X_test, y_train, y_val, y_test) in repeated_splits(X, y, n_repeats):
        X_train, X_val, X_test = preprocess(X_train, X_val, X_test)
        cols = select_features(X_train, y_train, method="kw", k=3)
        bayes = make_bayes().fit(X_train[cols], y_train)
        for conjunto, Xc, yc in [("validation", X_val, y_val), ("test", X_test, y_test)]:
            proba = bayes.predict_proba(Xc[cols])
            regras = {"minimum error": proba.argmax(axis=1)}
            regras.update({f"minimum risk, c={c}": minimum_risk(proba, c) for c in costs})
            for nome, y_pred in regras.items():
                rows.append({"seed": seed, "set": conjunto, "rule": nome, **compute_metrics(yc, y_pred)})
    cols = ["f1_macro", "accuracy", "sensitivity_Low", "sensitivity_Moderate", "sensitivity_High", "specificity_High", "precision_High"]
    return pd.DataFrame(rows).groupby(["set", "rule"])[cols].agg(["mean", "std"])


if __name__ == "__main__":
    X, y = load_data()
    pred = pd.read_csv(TABLES_DIR / "previsoes.csv")
    model = "Stacking"

    # 1. Tipos de erro
    tipos = error_types(pred)
    tipos.to_csv(TABLES_DIR / "erros_por_tipo.csv", index=False)
    print("Tipos de erro (% do teste):")
    print(tipos.round(1).to_string(index=False))

    n_models = pred.shape[1] - 3
    n_wrong = count_wrong_models(pred)
    print(f"\nAcertam todos os {n_models} modelos: {100 * (n_wrong == 0).mean():.1f}% | falham todos: {100 * (n_wrong == n_models).mean():.1f}%")
    print("% que falha em todos os modelos, por classe verdadeira:")
    print((100 * (n_wrong == n_models).groupby(pred["y_true"]).mean()).round(1).rename(dict(enumerate(CLASS_NAMES))).to_string())

    # 2. Perfil dos erros
    perfil = error_profile(pred, X, model)
    perfil.to_csv(TABLES_DIR / "erros_perfil.csv")
    print(f"\nPerfil (medianas) por classe verdadeira e prevista, {model}:")
    print(perfil.round(1).to_string())

    # 3. Limite do dataset
    score = true_score(X)
    limits = class_limits(score)
    ideal = ideal_classifier(score, limits)
    linhas = []
    for seed, g in pred.groupby("seed"):
        p = ideal[g["paciente"]]
        linhas.append({"seed": seed, **compute_metrics(g["y_true"], p.argmax(axis=1), p)})
    cols = ["accuracy", "f1_macro", "sensitivity_macro", "roc_auc_macro"]
    limite = pd.DataFrame(linhas)[cols].agg(["mean", "std"])
    limite.to_csv(TABLES_DIR / "limite_ideal.csv")
    print("\nClassificador ideal (conhece a fórmula, não o ruído):")
    print(limite.round(3).to_string())

    todos = n_wrong == n_models
    ideal_errado = ideal[pred["paciente"]].argmax(axis=1) != pred["y_true"]
    print(f"\nDos casos que falham em todos os modelos, o ideal também falha {100 * ideal_errado[todos].mean():.1f}%")
    plot_errors_by_score(pred, score, limits, model, FIGURES_DIR / "erros_vs_risco.png")

    # 4. Risco mínimo
    risco = minimum_risk_experiment(X, y)
    risco.columns = [f"{m}_{e}" for m, e in risco.columns]
    risco.to_csv(TABLES_DIR / "risco_minimo.csv")
    print("\nBayes, decisão normal vs risco mínimo (médias):")
    print(risco[[c for c in risco.columns if c.endswith("mean")]].round(3).to_string())
