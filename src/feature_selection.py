"""
Seleção de features (calculada só no treino).

- Ranking pelo Kruskal-Wallis.
- Ranking pela ROC-AUC de cada feature (one-vs-rest).
- Correlação entre features: remover as redundantes.
- Curse of dimensionality: desempenho vs nº de features (top-k).

Recebe os dados já pré-processados (preprocessing.py), isto é, tudo numérico e sem NaN.

Porquê só no treino: escolher as features também é "aprender com os dados". Se o ranking
fosse feito com a validação ou o teste, a escolha já teria visto esses pacientes e o
desempenho medido depois ficava otimista (o mesmo raciocínio do scaler).

1. Kruskal-Wallis (filtro univariado)
   Para cada feature, testa se as 3 classes (Low/Moderate/High) vêm da mesma distribuição.
   Usa ranks em vez dos valores, por isso não assume normalidade e é robusto a outliers.
   Quanto maior a estatística H, mais a feature separa as classes. (O p-value é sempre
   minúsculo com 9000 pacientes, por isso ordena-se pelo H e não pelo p-value.)

2. ROC-AUC por feature (filtro univariado)
   Usa o próprio valor da feature como "score" para separar cada classe das outras duas
   (one-vs-rest) e calcula a AUC. Uma AUC de 0.3 separa tão bem como 0.7 (só está ao
   contrário), por isso usa-se max(AUC, 1 - AUC). Valor final = média das 3 classes.
   0.5 = a feature não ajuda nada; 1 = separa perfeitamente.

3. Correlação entre features (redundância)
   Os dois rankings olham para cada feature sozinha: duas features quase iguais ficam
   ambas no topo, mas a segunda não traz informação nova. Percorre-se o ranking do
   melhor para o pior e descarta-se uma feature se |correlação| > limiar com alguma
   feature já escolhida (fica a que tem melhor ranking).
   Usa-se a correlação de Spearman (baseada em ordens), como na EDA: várias features
   não seguem uma distribuição normal e há outliers.
   Atenção: pulse_pressure = sistólica - diastólica é uma combinação linear de duas
   features, e isso não aparece na correlação par a par. Para Fisher LDA / Mahalanobis /
   Bayes continua a ser preciso não usar as três ao mesmo tempo.

4. Curse of dimensionality
   Treina um classificador com as top-k features (k = 1, 2, ..., todas), mede no
   conjunto de VALIDAÇÃO e repete para várias partições (seeds). Mais features nem
   sempre é melhor: as features inúteis acrescentam ruído e "afastam" os pontos uns dos
   outros (pior para classificadores baseados em distâncias, como o kNN).
   O k escolhido aqui é depois usado no run_experiments.py; o teste só se usa no fim.

5. Impacto do limiar de correlação
   O limiar de 0.9 é uma escolha. Para ver o seu impacto, repete-se a curva para vários
   limiares (0.80, 0.85, 0.90, 0.95 e sem filtro) e compara-se o melhor desempenho de cada um.

Uso:
    from src.feature_selection import select_features

    cols = select_features(X_train_p, y_train, method="kw", k=10)
    X_train_s, X_val_s, X_test_s = X_train_p[cols], X_val_p[cols], X_test_p[cols]
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import kruskal
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.neighbors import KNeighborsClassifier

# Tem de vir antes dos "from src... import ...".
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_loading import load_data
from src.feature_extraction import add_features
from src.partitioning import N_REPEATS, repeated_splits, split_data
from src.preprocessing import preprocess

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TABLES_DIR = PROJECT_ROOT / "results" / "tables"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"

CORR_THRESHOLD = 0.9   # |correlação| acima disto = features redundantes
CORR_THRESHOLDS = [0.80, 0.85, 0.90, 0.95, None]   # limiares a comparar (None = sem filtro)
METHODS = ["kw", "auc"]


def kruskal_wallis_ranking(X, y):
    """Devolve uma tabela (feature, H, p_value) ordenada do H maior para o menor."""
    rows = []
    for col in X.columns:
        valores = X[col]
        low = valores[y == 0]        # valores da feature nos pacientes Low
        moderate = valores[y == 1]   # valores da feature nos pacientes Moderate
        high = valores[y == 2]       # valores da feature nos pacientes High
        if valores.nunique() == 1:
            h, p = 0.0, 1.0   # feature constante no treino: não separa nada (e o kruskal dava erro)
        else:
            h, p = kruskal(low, moderate, high)
        rows.append({"feature": col, "H": h, "p_value": p})
    return pd.DataFrame(rows).sort_values("H", ascending=False).reset_index(drop=True)


def roc_auc_ranking(X, y):
    """Devolve uma tabela com a AUC one-vs-rest de cada feature, por classe e a média,
    ordenada da média maior para a menor. Usa max(AUC, 1 - AUC)."""
    classes = sorted(y.unique())
    rows = []
    for col in X.columns:
        row = {"feature": col}
        for c in classes:
            auc = roc_auc_score(y == c, X[col])   # classe c (positivo) vs as outras duas
            row[f"auc_{c}"] = max(auc, 1 - auc)
        row["auc_mean"] = (row["auc_0"] + row["auc_1"] + row["auc_2"]) / 3   # média das 3 classes
        rows.append(row)
    return pd.DataFrame(rows).sort_values("auc_mean", ascending=False).reset_index(drop=True)


def rank_features(X, y, method="kw"):
    """Lista das features da melhor para a pior, segundo "kw" ou "auc"."""
    if method == "kw":
        return kruskal_wallis_ranking(X, y)["feature"].tolist()
    if method == "auc":
        return roc_auc_ranking(X, y)["feature"].tolist()
    raise ValueError(f"method tem de ser um de {METHODS}")


def correlation_filter(X, ranking, threshold=CORR_THRESHOLD):
    """Percorre o ranking do melhor para o pior e descarta as features redundantes.

    Devolve (kept, dropped):
    - kept: features que ficam, pela ordem do ranking;
    - dropped: {feature descartada: (feature já escolhida com que está correlacionada, correlação)}.
    """
    corr = X[ranking].corr(method="spearman").abs()   # correlação de Spearman entre todas as features
    kept = []      # features que ficam (pela ordem do ranking)
    dropped = {}   # features descartadas: {feature: (feature com que está correlacionada, correlação)}
    for col in ranking:
        # a feature já escolhida mais correlacionada com esta
        if kept:
            mais_parecida = corr.loc[col, kept].idxmax()
            valor = corr.loc[col, mais_parecida]
            if valor > threshold:
                dropped[col] = (mais_parecida, round(valor, 3))
                continue
        kept.append(col)
    return kept, dropped


def select_features(X_train, y_train, method="kw", k=None, corr_threshold=CORR_THRESHOLD):
    """Escolhe as features usando só o treino.

    1. ordena as features por Kruskal-Wallis ("kw") ou ROC-AUC ("auc");
    2. tira as redundantes (|correlação| > corr_threshold); None = não tirar nenhuma;
    3. fica com as k melhores (k=None = todas as que sobraram).
    Devolve a lista de colunas a usar no treino, validação e teste.
    """
    # 1. ordenar as features da melhor para a pior
    ranking = rank_features(X_train, y_train, method)

    # 2. tirar as redundantes 
    if corr_threshold is not None:
        ranking, _ = correlation_filter(X_train, ranking, corr_threshold)

    # 3. ficar só com as k melhores
    if k is not None:
        ranking = ranking[:k]

    return ranking


def make_knn():
    """Classificador usado por defeito na curva do curse of dimensionality.
    O kNN usa distâncias entre pacientes, por isso é dos mais afetados por features inúteis."""
    return KNeighborsClassifier(n_neighbors=15)


def performance_vs_k(X_train, y_train, X_val, y_val, ranking, make_clf=make_knn, ks=None):
    """Curse of dimensionality: treina com as top-k features do ranking e mede na validação.

    Devolve uma tabela (k, f1_macro, roc_auc) com uma linha por valor de k.
    f1_macro = média do F1 das 3 classes (não favorece a classe maioritária, Low).
    roc_auc  = AUC one-vs-rest, média das 3 classes.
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

# Esta secção de código foi desenvolvida com recurso a Inteligência Artificial.

def curse_of_dimensionality(X, y, n_repeats=N_REPEATS, make_clf=make_knn, corr_threshold=CORR_THRESHOLD,
                            scaling="zscore"):
    """Repete a curva desempenho-vs-k para várias partições (seeds) e para os dois rankings.
    Em cada seed, o pré-processamento e o ranking são refeitos só com o treino dessa seed.
    Devolve uma tabela com todas as linhas (seed, method, k, f1_macro, roc_auc).
    """
    results = []
    for seed, (X_train, X_val, X_test, y_train, y_val, _) in repeated_splits(X, y, n_repeats):
        X_train_p, X_val_p, _ = preprocess(X_train, X_val, X_test, scaling=scaling)
        for method in METHODS:
            ranking = select_features(X_train_p, y_train, method=method, corr_threshold=corr_threshold)
            curva = performance_vs_k(X_train_p, y_train, X_val_p, y_val, ranking, make_clf)
            curva["seed"] = seed
            curva["method"] = method
            results.append(curva)
    return pd.concat(results, ignore_index=True)


def threshold_sensitivity(X, y, thresholds=CORR_THRESHOLDS, n_repeats=N_REPEATS, make_clf=make_knn,
                          max_k=10, scaling="zscore"):
    """Impacto do limiar de correlação no desempenho (validação), para várias partições.

    Para cada limiar, faz a curva desempenho-vs-k (ranking Kruskal-Wallis) até max_k features.
    Só se vai até max_k porque o melhor k fica bem abaixo disso (ver a curva completa).
    Devolve uma tabela (seed, threshold, n_features, k, f1_macro, roc_auc).
    "n_features" = quantas features sobram depois do filtro.
    """
    results = []
    for seed, (X_train, X_val, X_test, y_train, y_val, _) in repeated_splits(X, y, n_repeats):
        X_train_p, X_val_p, _ = preprocess(X_train, X_val, X_test, scaling=scaling)
        for t in thresholds:
            ranking = select_features(X_train_p, y_train, method="kw", corr_threshold=t)
            curva = performance_vs_k(X_train_p, y_train, X_val_p, y_val, ranking, make_clf,
                                     ks=range(1, max_k + 1))
            curva["seed"] = seed
            curva["threshold"] = "sem filtro" if t is None else f"{t:.2f}"   # texto, para agrupar
            curva["n_features"] = len(ranking)
            results.append(curva)
    return pd.concat(results, ignore_index=True)


METRIC_LABELS = {"f1_macro": "macro F1", "roc_auc": "ROC-AUC"}


def plot_curse(summary, metric="f1_macro", path=None):
    """Gráfico da média ± desvio padrão (nas seeds) da métrica em função de k, um traço por ranking."""

    cores = {"kw": "#257de0", "auc": "#f47230"}
    nomes = {"kw": "Kruskal-Wallis", "auc": "ROC-AUC"}
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for method in METHODS:
        s = summary[summary["method"] == method]
        ax.plot(s["k"], s["mean"], color=cores[method], lw=2, marker="o", ms=4, label=nomes[method])
        ax.fill_between(s["k"], s["mean"] - s["std"], s["mean"] + s["std"], color=cores[method], alpha=0.15, lw=0)
    # linha vertical no k com a melhor média (dos dois rankings)
    melhor = summary.loc[summary["mean"].idxmax()]
    ax.axvline(melhor["k"], color="#999999", ls="--", lw=1)
    ax.annotate(f"best: k={int(melhor['k'])} ({melhor['mean']:.3f})", (melhor["k"], melhor["mean"]),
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

    print("Features depois do pré-processamento:", X_train_p.shape[1])

    # 1. e 2. Rankings (seed 0, só treino) 
    kw = kruskal_wallis_ranking(X_train_p, y_train)
    auc = roc_auc_ranking(X_train_p, y_train)
    ranks = kw[["feature", "H", "p_value"]].merge(auc[["feature", "auc_0", "auc_1", "auc_2", "auc_mean"]], on="feature")
    ranks["rank_kw"] = ranks["H"].rank(ascending=False).astype(int)
    ranks["rank_auc"] = ranks["auc_mean"].rank(ascending=False).astype(int)
    ranks.to_csv(TABLES_DIR / "feature_ranking_seed0.csv", index=False)

    with pd.option_context("display.width", 140, "display.max_rows", 100):
        print("\nRanking (Kruskal-Wallis e ROC-AUC, auc_c = classe c vs resto):")
        print(ranks.round({"H": 1, "auc_0": 3, "auc_1": 3, "auc_2": 3, "auc_mean": 3}).to_string(index=False))

    # Os dois métodos concordam? (correlação de Spearman entre as duas ordens)
    print("\nConcordância entre os rankings (Spearman):", round(ranks["rank_kw"].corr(ranks["rank_auc"], method="spearman"), 3))

    # 3. Correlação entre features 
    corr = X_train_p.corr(method="spearman").abs()
    pares = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack()
    print("\nPares de features mais correlacionados (|ρ| de Spearman):")
    print(pares.sort_values(ascending=False).head(10).round(3).to_string())

    kept, dropped = correlation_filter(X_train_p, kw["feature"].tolist())
    print(f"\nFiltro de correlação (|ρ| > {CORR_THRESHOLD}): ficam {len(kept)} de {X_train_p.shape[1]}")
    for col, (por, r) in dropped.items():
        print(f"  descartada {col}  (ρ={r} com {por})")

    # 4. Curse of dimensionality (N_REPEATS partições, métrica na validação)
    print(f"\nA calcular a curva desempenho vs nº de features ({N_REPEATS} partições)...")
    curva = curse_of_dimensionality(X, y, n_repeats=N_REPEATS)
    curva.to_csv(TABLES_DIR / "curse_of_dimensionality.csv", index=False)

    for metric in ["f1_macro", "roc_auc"]:
        summary = (curva.groupby(["method", "k"])[metric]
                   .agg(["mean", "std", "count"]).rename(columns={"count": "n_seeds"}).reset_index())
        plot_curse(summary, metric, FIGURES_DIR / f"curse_of_dimensionality_{metric}.png")
        print(f"\n{metric} na validação (média ± std nas seeds):")
        for method in METHODS:
            s = summary[summary["method"] == method].set_index("k")
            melhor = s["mean"].idxmax()
            print(f"  {method:>3}: melhor k={melhor} -> {s.loc[melhor, 'mean']:.3f} ± {s.loc[melhor, 'std']:.3f}"
                  f" | k=5: {s.loc[5, 'mean']:.3f} | k=10: {s.loc[10, 'mean']:.3f} | todas (k={s.index.max()}): {s['mean'].iloc[-1]:.3f}")

    # 5. Impacto do limiar de correlação
    print("\nFeatures que ficam com cada limiar (seed 0):")
    for t in CORR_THRESHOLDS:
        if t is None:
            kept, dropped = kw["feature"].tolist(), {}
        else:
            kept, dropped = correlation_filter(X_train_p, kw["feature"].tolist(), t)
        nome = "sem filtro" if t is None else f"{t:.2f}"
        print(f"  {nome:>10}: ficam {len(kept)} | top-3 = {kept[:3]} | descartadas = {list(dropped)}")

    print(f"\nA calcular o impacto do limiar de correlação ({N_REPEATS} partições)...")
    limiares = threshold_sensitivity(X, y)
    limiares.to_csv(TABLES_DIR / "limiar_correlacao.csv", index=False)

    resumo = limiares.groupby(["threshold", "k"])["f1_macro"].agg(["mean", "std"]).reset_index()
    print("\nF1 macro na validação, no melhor k de cada limiar (média ± std nas seeds):")
    for nome, s in resumo.groupby("threshold"):
        melhor = s.loc[s["mean"].idxmax()]
        print(f"  {nome:>10}: melhor k={int(melhor['k'])} -> {melhor['mean']:.3f} ± {melhor['std']:.3f}")

    print("\nTabelas em results/tables/ e gráficos em results/figures/")
