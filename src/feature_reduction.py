"""
Redução de dimensionalidade (fit só no treino).

- PCA: escolher o nº de componentes (variância explicada).
- LDA: no máximo 2 componentes (3 classes).

Recebe os dados já pré-processados (preprocessing.py): tudo numérico, sem NaN e normalizado.

Diferença entre seleção e redução:
- seleção (feature_selection.py): fica com algumas das features originais, tal como estão;
- redução (este ficheiro): cria features novas, que são combinações lineares de todas as
  originais.

1. PCA (não supervisionado: não usa as classes)
   Procura as direções em que os dados variam mais. PC1 é a direção com mais variância,
   PC2 a seguinte (perpendicular à PC1), etc. Escolhe-se o nº de componentes pela
   variância explicada acumulada (ex.: as primeiras n que juntas explicam 95%).
   Precisa dos dados normalizados: sem isso, as features com valores grandes 
   dominavam as que têm valores pequenos.
   Como mais variância não quer dizer mais útil para separar as classes,
   mede-se também o desempenho em função do nº de componentes.

2. LDA (supervisionado: usa as classes)
   Procura as direções que melhor separam as classes: afasta as médias das classes e,
   ao mesmo tempo, deixa cada classe o mais "apertada" possível. Com C classes há no
   máximo C - 1 direções úteis -> com 3 classes (Low/Moderate/High), no máximo 2.

Porquê fit só no treino: o PCA aprende as direções (e a média) e o LDA aprende as médias
e covariâncias das classes. Se usassem a validação ou o teste, a informação desses
pacientes "vazava" para o treino e os resultados ficavam otimistas.

Nota: pulse_pressure = sistólica - diastólica faz com que uma direção tenha variância 0.
O PCA simplesmente põe essa componente no fim (variância explicada ~0) e o LDA do
sklearn (solver "svd") lida com isso sem dar erro.

Uso:
    from src.feature_reduction import pca_reduce, lda_reduce

    X_train_r, X_val_r, X_test_r, pca = pca_reduce(X_train_p, X_val_p, X_test_p, n_components=0.95)
    X_train_r, X_val_r, X_test_r, lda = lda_reduce(X_train_p, y_train, X_val_p, X_test_p)
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

# Tem de vir antes dos "from src... import ...".
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_loading import CLASS_NAMES, load_data
from src.feature_extraction import add_features
from src.feature_selection import FIGURES_DIR, TABLES_DIR, make_knn, performance_vs_k
from src.partitioning import N_REPEATS, repeated_splits, split_data
from src.preprocessing import preprocess

VARIANCE_TARGET = 0.95   # fração da variância que o PCA deve guardar

# Cores das classes iguais às da EDA (01_eda.ipynb): um só tom (azul), claro -> escuro,
# porque as classes têm ordem (Low < Moderate < High)
CLASS_COLORS = {"Low": "#84b9f3", "Moderate": "#257de0", "High": "#0f4a96"}

def pca_reduce(X_train, X_val, X_test, n_components=VARIANCE_TARGET):
    """Ajusta o PCA no treino e aplica-o aos três conjuntos.
    n_components:
    - número inteiro (ex.: 10) = ficar com essas componentes;
    - número entre 0 e 1 (ex.: 0.95) = ficar com as componentes necessárias para
      explicar essa fração da variância.
    Devolve (X_train_r, X_val_r, X_test_r, pca), com colunas PC1, PC2, ...
    """
    pca = PCA(n_components=n_components).fit(X_train)
    colunas = [f"PC{i + 1}" for i in range(pca.n_components_)]

    X_train_r = pd.DataFrame(pca.transform(X_train), columns=colunas, index=X_train.index)
    X_val_r = pd.DataFrame(pca.transform(X_val), columns=colunas, index=X_val.index)
    X_test_r = pd.DataFrame(pca.transform(X_test), columns=colunas, index=X_test.index)
    return X_train_r, X_val_r, X_test_r, pca


def lda_reduce(X_train, y_train, X_val, X_test, n_components=2):
    """Ajusta o LDA no treino (com as classes) e aplica-o aos três conjuntos.

    Com 3 classes, n_components pode ser 1 ou 2.
    Devolve (X_train_r, X_val_r, X_test_r, lda), com colunas LD1, LD2.
    """
    lda = LinearDiscriminantAnalysis(n_components=n_components).fit(X_train, y_train)
    colunas = [f"LD{i + 1}" for i in range(n_components)]

    X_train_r = pd.DataFrame(lda.transform(X_train), columns=colunas, index=X_train.index)
    X_val_r = pd.DataFrame(lda.transform(X_val), columns=colunas, index=X_val.index)
    X_test_r = pd.DataFrame(lda.transform(X_test), columns=colunas, index=X_test.index)
    return X_train_r, X_val_r, X_test_r, lda


def explained_variance_table(pca):
    """Tabela com a variância explicada por cada componente e a acumulada."""
    tabela = pd.DataFrame({
        "componente": [f"PC{i + 1}" for i in range(pca.n_components_)],
        "variancia": pca.explained_variance_ratio_,
    })
    tabela["acumulada"] = tabela["variancia"].cumsum()
    return tabela


def n_components_for(pca, variance):
    """Nº mínimo de componentes para explicar pelo menos `variance` (ex.: 0.95) da variância."""
    acumulada = np.cumsum(pca.explained_variance_ratio_)
    return int(np.argmax(acumulada >= variance)) + 1   # argmax = primeira posição onde é True


def top_loadings(pca, feature_names, n_pcs=3, n_features=5):
    """Para as primeiras n_pcs componentes, as n_features originais com mais peso.
    Ajuda a perceber o que cada componente "representa"."""
    linhas = []
    for i in range(n_pcs):
        pesos = pd.Series(pca.components_[i], index=feature_names)
        maiores = pesos.abs().sort_values(ascending=False).head(n_features).index
        for f in maiores:
            linhas.append({"componente": f"PC{i + 1}", "feature": f, "peso": pesos[f]})
    return pd.DataFrame(linhas)

# Esta secção de código foi desenvolvida com recurso a Inteligência Artificial.

def plot_explained_variance(pca, path=None):
    """Variância explicada acumulada em função do nº de componentes, com as linhas de 90/95/99%."""
    acumulada = np.cumsum(pca.explained_variance_ratio_)
    n = np.arange(1, len(acumulada) + 1)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(n, acumulada, color="#257de0", lw=2, marker="o", ms=4)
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
    """Pacientes projetados nas 2 componentes do LDA, uma cor por classe."""
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for c, nome in enumerate(CLASS_NAMES):
        pontos = X_lda[y == c]
        ax.scatter(pontos["LD1"], pontos["LD2"], s=6, alpha=0.5, color=CLASS_COLORS[nome], label=nome)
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
    """Impacto da redução no desempenho (no conjunto de VALIDAÇÃO), para várias partições.

    Em cada seed (tudo ajustado só no treino dessa seed):
    - PCA com 1, 2, ..., todas as componentes;
    - LDA com 1 e 2 componentes;
    - sem redução (todas as features), para comparar.
    Devolve uma tabela (seed, method, k, f1_macro, roc_auc).
    """
    results = []
    for seed, (X_train, X_val, X_test, y_train, y_val, _) in repeated_splits(X, y, n_repeats):
        X_train_p, X_val_p, X_test_p = preprocess(X_train, X_val, X_test, scaling=scaling)

        # PCA: as componentes já vêm ordenadas (PC1 = mais variância), por isso
        # "top-k componentes" funciona como o top-k do ranking na seleção.
        X_train_r, X_val_r, _, _ = pca_reduce(X_train_p, X_val_p, X_test_p, n_components=None)
        curva = performance_vs_k(X_train_r, y_train, X_val_r, y_val, list(X_train_r.columns), make_clf)
        curva["method"] = "pca"
        curva["seed"] = seed
        results.append(curva)

        # LDA: 1 e 2 componentes
        X_train_r, X_val_r, _, _ = lda_reduce(X_train_p, y_train, X_val_p, X_test_p, n_components=2)
        curva = performance_vs_k(X_train_r, y_train, X_val_r, y_val, ["LD1", "LD2"], make_clf)
        curva["method"] = "lda"
        curva["seed"] = seed
        results.append(curva)

        # Sem redução: todas as features pré-processadas
        todas = list(X_train_p.columns)
        curva = performance_vs_k(X_train_p, y_train, X_val_p, y_val, todas, make_clf, ks=[len(todas)])
        curva["method"] = "nenhuma"
        curva["seed"] = seed
        results.append(curva)

    return pd.concat(results, ignore_index=True)


if __name__ == "__main__":
    X, y = load_data()
    X = add_features(X)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y, seed=0)
    X_train_p, X_val_p, X_test_p = preprocess(X_train, X_val, X_test, scaling="zscore")
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("Features depois do pré-processamento:", X_train_p.shape[1])

    # 1. PCA (seed 0, com todas as componentes para ver a variância)
    _, _, _, pca = pca_reduce(X_train_p, X_val_p, X_test_p, n_components=None)
    tabela = explained_variance_table(pca)
    tabela.to_csv(TABLES_DIR / "pca_variancia_explicada.csv", index=False)
    plot_explained_variance(pca, FIGURES_DIR / "pca_variancia_explicada.png")

    print("\nPCA - variância explicada (primeiras 10 componentes):")
    print(tabela.head(10).round(3).to_string(index=False))
    for v in [0.90, 0.95, 0.99]:
        print(f"Componentes para {int(v * 100)}% da variância: {n_components_for(pca, v)}")

    print("\nFeatures com mais peso nas 3 primeiras componentes:")
    print(top_loadings(pca, X_train_p.columns).round(3).to_string(index=False))

    # 2. LDA (seed 0)
    X_train_lda, _, _, lda = lda_reduce(X_train_p, y_train, X_val_p, X_test_p, n_components=2)
    plot_lda(X_train_lda, y_train, FIGURES_DIR / "lda_projecao.png")
    print("\nLDA - fração da separação entre classes em cada componente:",
          lda.explained_variance_ratio_.round(3).tolist())

    # 3. Impacto no desempenho (N_REPEATS partições, kNN, validação)
    print(f"\nA calcular o desempenho com PCA / LDA / sem redução ({N_REPEATS} partições)...")
    res = reduction_performance(X, y, n_repeats=N_REPEATS)
    res.to_csv(TABLES_DIR / "reducao_desempenho.csv", index=False)

    resumo = res.groupby(["method", "k"])[["f1_macro", "roc_auc"]].agg(["mean", "std"])
    pca_resumo = resumo.loc["pca"]
    melhor_k = pca_resumo[("f1_macro", "mean")].idxmax()

    print("\nF1 macro e ROC-AUC na validação (média ± std nas seeds), kNN (k=15):")
    linhas = [
        ("sem redução", resumo.loc["nenhuma"].iloc[0]),
        ("LDA, 1 componente", resumo.loc[("lda", 1)]),
        ("LDA, 2 componentes", resumo.loc[("lda", 2)]),
        (f"PCA, {melhor_k} componentes (melhor)", pca_resumo.loc[melhor_k]),
        (f"PCA, {n_components_for(pca, 0.95)} componentes (95% var., seed 0)", pca_resumo.loc[n_components_for(pca, 0.95)]),
    ]
    for nome, r in linhas:
        print(f"  {nome:<38} F1 {r[('f1_macro', 'mean')]:.3f} ± {r[('f1_macro', 'std')]:.3f}"
              f" | AUC {r[('roc_auc', 'mean')]:.3f} ± {r[('roc_auc', 'std')]:.3f}")

    print("\nTabelas em results/tables/ e gráficos em results/figures/")
