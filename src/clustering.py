"""
Clustering (extra): agrupa os pacientes sem usar a classe e compara os grupos com
Low/Moderate/High. Usa uma amostra de 3000 pacientes.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors

# Tem de vir antes dos "from src... import ...".
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_loading import CLASS_NAMES, NUMERIC_FEATURES, ORDINAL_FEATURES, PROJECT_ROOT, load_data
from src.preprocessing import Preprocessor

# Esta secção de código foi desenvolvida com recurso a Inteligência Artificial.

SEED = 0
N_SAMPLE = 3000
N_CLUSTERS = 3
LINKAGES = ["single", "complete", "average", "ward"]
TABLES_DIR = PROJECT_ROOT / "results" / "tables"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"


def prepare(X):
    """Normaliza e fica só com as features numéricas e ordinais."""
    Xp = Preprocessor("zscore").fit_transform(X)
    return Xp[NUMERIC_FEATURES + list(ORDINAL_FEATURES)].to_numpy()


def dbscan_labels(Z):
    """DBSCAN. min_samples = 2 x nº de features; eps = distância ao vizinho nº min_samples
    que cobre 90% dos pacientes (os restantes 10% são candidatos a ruído)."""
    min_samples = 2 * Z.shape[1]
    dist, _ = NearestNeighbors(n_neighbors=min_samples).fit(Z).kneighbors(Z)
    eps = np.percentile(dist[:, -1], 90)
    return DBSCAN(eps=eps, min_samples=min_samples).fit_predict(Z)


def cluster_all(Z):
    """Corre todos os algoritmos. Devolve {nome: grupo de cada paciente} (-1 = ruído)."""
    labels = {f"Hierarchical ({m})": fcluster(linkage(Z, method=m), N_CLUSTERS, criterion="maxclust")
              for m in LINKAGES}
    labels["kMeans"] = KMeans(N_CLUSTERS, n_init=10, random_state=SEED).fit_predict(Z)
    labels["GMM"] = GaussianMixture(N_CLUSTERS, n_init=5, random_state=SEED).fit_predict(Z)
    labels["DBSCAN"] = dbscan_labels(Z)
    return labels


def contingency(labels, y):
    """Nº de pacientes de cada classe em cada grupo."""
    tabela = pd.crosstab(pd.Series(labels, name="cluster"), pd.Series(np.asarray(y), name="class"))
    return tabela.rename(columns=dict(enumerate(CLASS_NAMES)))


def evaluate(labels, y):
    """Atribui a cada grupo a classe mais frequente e mede accuracy e BACC."""
    maioria = pd.Series(y).groupby(labels).agg(lambda s: s.mode()[0])
    y_pred = pd.Series(labels).map(maioria)
    return {
        "n_clusters": len(set(labels) - {-1}),
        "noise_%": 100 * np.mean(labels == -1),
        "largest_cluster_%": 100 * pd.Series(labels).value_counts(normalize=True).iloc[0],
        "accuracy": accuracy_score(y, y_pred),
        "bacc": balanced_accuracy_score(y, y_pred),
    }


def plot_dendrogram(Z, path=None):
    """Dendrograma (Ward), mostrando só as últimas 30 junções."""
    fig, ax = plt.subplots(figsize=(8, 3.8))
    dendrogram(linkage(Z, method="ward"), truncate_mode="lastp", p=30, ax=ax,
               leaf_font_size=7, color_threshold=0, above_threshold_color="#257de0")
    ax.set_xlabel("Cluster (number of patients)")
    ax.set_ylabel("Ward distance")
    ax.set_title(f"Hierarchical clustering — {len(Z)} patients")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=150)
    return fig


if __name__ == "__main__":
    X, y = load_data()
    amostra = X.sample(N_SAMPLE, random_state=SEED).index
    Z = prepare(X.loc[amostra])
    y = y.loc[amostra].to_numpy()

    labels = cluster_all(Z)
    tabela = pd.DataFrame([{"algorithm": nome, **evaluate(lab, y)} for nome, lab in labels.items()])
    tabela.to_csv(TABLES_DIR / "clustering.csv", index=False)
    print(tabela.round(3).to_string(index=False))

    for nome in ["Hierarchical (ward)", "kMeans", "GMM"]:
        print(f"\n{nome}: pacientes de cada classe por grupo")
        print(contingency(labels[nome], y))

    plot_dendrogram(Z, FIGURES_DIR / "clustering_dendrograma.png")
