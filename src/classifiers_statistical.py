"""
Classificadores estatísticos.

- Distância Mínima (Euclidiana e Mahalanobis).
- Fisher LDA.
- Bayes com gaussianas de covariância completa (QDA), não Naive.

1. Distância Mínima
   No treino, calcula a média (o "centro") de cada classe. Um paciente novo é atribuído
   à classe cujo centro está mais perto.
   - Euclidiana: distância "normal"; todas as features contam igual e as correlações
     entre features são ignoradas.
   - Mahalanobis: usa a matriz de covariância (comum às 3 classes, "pooled") para ter
     em conta a escala e a correlação entre features. Duas features muito correlacionadas
     (ex.: IMC e cintura) deixam de contar a dobrar.
   Não usa as probabilidades a priori das classes: ignora que Low é 60% dos pacientes.

2. Fisher LDA
   Projeta os dados nas direções que melhor separam as classes (as mesmas do LDA da
   feature_reduction.py; com 3 classes, no máximo 2) e, nesse espaço, aplica a Distância
   Mínima Euclidiana aos centros das classes. Como a projeção do LDA "normaliza" a
   dispersão dentro das classes, isto equivale a usar Mahalanobis no espaço projetado.

3. Bayes (QDA)
   Assume que cada classe segue uma gaussiana com média E matriz de covariância próprias
   (completa, ao contrário do Naive Bayes, que assume features independentes) e escolhe
   a classe com maior probabilidade a posteriori, usando também as probabilidades a
   priori (60/25/15). As fronteiras entre classes são quadráticas (curvas).
   reg_param: junta um pouco da identidade a cada covariância, (1 - r)·Σ + r·I, para
   evitar covariâncias (quase) singulares, por exemplo colunas one-hot quase constantes
   dentro de uma classe.

predict_proba na Distância Mínima: não é uma probabilidade "verdadeira". Usa-se
exp(-d²/2), normalizado para somar 1 (d = distância a cada centro): quanto mais perto do
centro, maior o valor. Serve para calcular a ROC-AUC.

Colinearidade: pulse_pressure = sistólica - diastólica. Com as três, a matriz de
covariância é singular (Mahalanobis, Fisher LDA e Bayes precisam de a inverter). Por isso,
antes destes classificadores usa-se drop_collinear(), que tira a pulse_pressure quando a
sistólica e a diastólica também estão presentes (é a menos discriminativa das três).

Uso:
    from src.classifiers_statistical import STATISTICAL_CLASSIFIERS, drop_collinear

    cols = drop_collinear(select_features(X_train_p, y_train, method="kw", k=3))
    clf = STATISTICAL_CLASSIFIERS["bayes"]().fit(X_train_p[cols], y_train)
    y_pred = clf.predict(X_val_p[cols])
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis

# Tem de vir antes dos "from src... import ...".
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_loading import load_data
from src.feature_extraction import add_features
from src.feature_selection import FIGURES_DIR, TABLES_DIR, performance_vs_k, select_features
from src.partitioning import N_REPEATS, repeated_splits, split_data
from src.preprocessing import preprocess

REG_PARAM = 1e-3   # regularização da covariância no Bayes (QDA)
BP_FEATURES = ["pulse_pressure", "blood_pressure_systolic", "blood_pressure_diastolic"]


# Esta secção de código foi desenvolvida com recurso a Inteligência Artificial.

class MinimumDistanceClassifier(ClassifierMixin, BaseEstimator):
    """Distância Mínima aos centros das classes, Euclidiana ou Mahalanobis.

    O BaseEstimator / ClassifierMixin do sklearn só servem para este classificador
    funcionar como os do sklearn.
    """

    def __init__(self, metric="euclidean"):
        self.metric = metric

    def fit(self, X, y):
        """Guarda o centro (média) de cada classe e, na Mahalanobis, a inversa da covariância."""
        if self.metric not in ["euclidean", "mahalanobis"]:
            raise ValueError('metric tem de ser "euclidean" ou "mahalanobis"')
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.means_ = np.array([X[y == c].mean(axis=0) for c in self.classes_])

        if self.metric == "mahalanobis":
            # Covariância "pooled": covariância de cada classe, pesada pelo nº de pacientes
            # (o atleast_2d é para funcionar também com uma só feature)
            soma = sum((np.sum(y == c) - 1) * np.atleast_2d(np.cov(X[y == c], rowvar=False))
                       for c in self.classes_)
            cov = soma / (len(y) - len(self.classes_))
            self.inv_cov_ = np.linalg.pinv(cov)   # pinv: funciona mesmo se a covariância for singular
        return self

    def _distances(self, X):
        """Distância (ao quadrado) de cada paciente ao centro de cada classe: tabela (pacientes x classes)."""
        X = np.asarray(X, dtype=float)
        d = np.empty((len(X), len(self.classes_)))
        for i, centro in enumerate(self.means_):
            diff = X - centro
            if self.metric == "euclidean":
                d[:, i] = (diff ** 2).sum(axis=1)
            else:
                d[:, i] = ((diff @ self.inv_cov_) * diff).sum(axis=1)
        return d

    def predict(self, X):
        """Classe do centro mais próximo."""
        return self.classes_[self._distances(X).argmin(axis=1)]

    def predict_proba(self, X):
        """exp(-d²/2) normalizado (ver docstring do módulo). Uma coluna por classe."""
        d = self._distances(X)
        d = d - d.min(axis=1, keepdims=True)   # evita exp de números muito negativos (dá 0)
        p = np.exp(-d / 2)
        return p / p.sum(axis=1, keepdims=True)


class FisherLDAClassifier(ClassifierMixin, BaseEstimator):
    """Fisher LDA: projeção LDA + Distância Mínima Euclidiana no espaço projetado."""

    def __init__(self, n_components=None):
        self.n_components = n_components   # None = o máximo possível (2 com 3 classes)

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
    """Bayes com gaussianas de covariância completa, uma por classe (QDA do sklearn)."""
    return QuadraticDiscriminantAnalysis(reg_param=reg_param)


# Para criar cada classificador pelo nome (ex.: STATISTICAL_CLASSIFIERS["bayes"]())
STATISTICAL_CLASSIFIERS = {
    "dist_min_euclidiana": lambda: MinimumDistanceClassifier("euclidean"),
    "dist_min_mahalanobis": lambda: MinimumDistanceClassifier("mahalanobis"),
    "fisher_lda": lambda: FisherLDAClassifier(),
    "bayes": lambda: make_bayes(),
}

NOMES = {
    "dist_min_euclidiana": "Min. distance (Euclidean)",
    "dist_min_mahalanobis": "Min. distance (Mahalanobis)",
    "fisher_lda": "Fisher LDA",
    "bayes": "Bayes (QDA)",
}

def drop_collinear(cols):
    """Se a pulse_pressure, a sistólica e a diastólica estiverem todas em cols, tira a pulse_pressure."""
    if all(c in cols for c in BP_FEATURES):
        return [c for c in cols if c != "pulse_pressure"]
    return list(cols)


def statistical_vs_k(X, y, n_repeats=N_REPEATS, scaling="zscore"):
    """Desempenho (validação) de cada classificador estatístico em função do nº de features.

    Usa o mesmo ranking da seleção (Kruskal-Wallis + filtro de correlação), sem a
    pulse_pressure quando há colinearidade. Tudo é ajustado só no treino de cada seed.
    Devolve uma tabela (seed, classifier, k, f1_macro, roc_auc).
    """
    results = []
    for seed, (X_train, X_val, X_test, y_train, y_val, _) in repeated_splits(X, y, n_repeats):
        X_train_p, X_val_p, _ = preprocess(X_train, X_val, X_test, scaling=scaling)
        ranking = drop_collinear(select_features(X_train_p, y_train, method="kw"))
        for nome, make_clf in STATISTICAL_CLASSIFIERS.items():
            curva = performance_vs_k(X_train_p, y_train, X_val_p, y_val, ranking, make_clf)
            curva["seed"] = seed
            curva["classifier"] = nome
            results.append(curva)
    return pd.concat(results, ignore_index=True)


def plot_statistical_vs_k(summary, path=None):
    """F1 macro (média ± std nas seeds) em função do nº de features, um traço por classificador."""
    cores = {
        "dist_min_euclidiana": "#257de0",
        "dist_min_mahalanobis": "#f47230",
        "fisher_lda": "#00b894",
        "bayes": "#f2a600",
    }
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for nome in STATISTICAL_CLASSIFIERS:
        s = summary[summary["classifier"] == nome]
        ax.plot(s["k"], s["mean"], color=cores[nome], lw=2, marker="o", ms=3, label=NOMES[nome])
        ax.fill_between(s["k"], s["mean"] - s["std"], s["mean"] + s["std"], color=cores[nome], alpha=0.15, lw=0)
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

    # 1. Verificação rápida (seed 0): as 3 features escolhidas na seleção e todas as features
    X_train, X_val, X_test, y_train, y_val, _ = split_data(X, y, seed=0)
    X_train_p, X_val_p, X_test_p = preprocess(X_train, X_val, X_test, scaling="zscore")
    top3 = drop_collinear(select_features(X_train_p, y_train, method="kw", k=3))
    todas = drop_collinear(select_features(X_train_p, y_train, method="kw"))

    print("Seed 0, validação. Top-3:", top3, f"| todas: {len(todas)} features")
    for cols, nome_cols in [(top3, "top-3"), (todas, "todas")]:
        for nome, make_clf in STATISTICAL_CLASSIFIERS.items():
            r = performance_vs_k(X_train_p, y_train, X_val_p, y_val, cols, make_clf, ks=[len(cols)])
            print(f"  {nome_cols:>6} | {NOMES[nome]:<27} F1 {r['f1_macro'].iloc[0]:.3f} | AUC {r['roc_auc'].iloc[0]:.3f}")

    # 2. Desempenho vs nº de features, para cada classificador (N_REPEATS partições)
    print(f"\nA calcular o desempenho vs nº de features ({N_REPEATS} partições)...")
    res = statistical_vs_k(X, y)
    res.to_csv(TABLES_DIR / "estatisticos_vs_k.csv", index=False)

    summary = res.groupby(["classifier", "k"])["f1_macro"].agg(["mean", "std"]).reset_index()
    plot_statistical_vs_k(summary, FIGURES_DIR / "estatisticos_vs_k.png")

    print("\nF1 macro na validação (média ± std nas seeds):")
    for nome in STATISTICAL_CLASSIFIERS:
        s = summary[summary["classifier"] == nome].set_index("k")
        melhor = s["mean"].idxmax()
        print(f"  {NOMES[nome]:<27} melhor k={melhor:>2} -> {s.loc[melhor, 'mean']:.3f} ± {s.loc[melhor, 'std']:.3f}"
              f" | k=3: {s.loc[3, 'mean']:.3f} | todas (k={s.index.max()}): {s['mean'].iloc[-1]:.3f}")

    print("\nTabelas em results/tables/ e gráficos em results/figures/")
