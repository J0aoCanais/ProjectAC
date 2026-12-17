"""
Corre todas as experiências: partição -> features -> tuning na validação -> métricas no teste.

Variantes de features: original, extra (+ 4 features novas), extra_minmax (min-max em vez de
z-score), selecao (3 melhores do Kruskal-Wallis), pca (4 componentes) e lda (2 componentes).

Uso:
    python run_experiments.py                       # tudo, 10 repetições
    python run_experiments.py --repeats 2 --models kNN "Decision Tree" --variants extra
Com --models ou --variants os ficheiros em results/tables/ ficam só com essa parte.
"""

import argparse

import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.metrics import confusion_matrix

from src.classifiers_ml import get_models
from src.classifiers_statistical import NOMES, STATISTICAL_CLASSIFIERS, drop_collinear
from src.data_loading import CLASS_NAMES, PROJECT_ROOT, load_data
from src.evaluation import compute_metrics, get_scores
from src.feature_extraction import add_features
from src.feature_reduction import lda_reduce, pca_reduce
from src.feature_selection import select_features
from src.partitioning import N_REPEATS, split_data
from src.preprocessing import preprocess
from src.tuning import grid_search

# Esta secção de código foi desenvolvida com recurso a Inteligência Artificial.

TABLES_DIR = PROJECT_ROOT / "results" / "tables"
VARIANTS = ["original", "extra", "extra_minmax", "selecao", "pca", "lda"]
N_SELECTED = 3
N_PCA = 4
ERROR_VARIANT = "extra"   # variante cujas previsões se guardam para a análise de erros


def make_variant(variant, X_train, y_train, X_val, X_test):
    """Pré-processa os três conjuntos e aplica a variante de features."""
    if variant != "original":
        X_train, X_val, X_test = add_features(X_train), add_features(X_val), add_features(X_test)

    scaling = "minmax" if variant == "extra_minmax" else "zscore"
    X_train, X_val, X_test = preprocess(X_train, X_val, X_test, scaling=scaling)

    if variant == "selecao":
        cols = select_features(X_train, y_train, method="kw", k=N_SELECTED)
        return X_train[cols], X_val[cols], X_test[cols]
    if variant == "pca":
        return pca_reduce(X_train, X_val, X_test, n_components=N_PCA)[:3]
    if variant == "lda":
        return lda_reduce(X_train, y_train, X_val, X_test, n_components=2)[:3]
    return X_train, X_val, X_test


def all_models(seed):
    """Junta os classificadores estatísticos (sem hiperparâmetros a escolher) aos outros."""
    models = {NOMES[n]: (make(), {}) for n, make in STATISTICAL_CLASSIFIERS.items()}
    models.update(get_models(seed))
    return models


def run_one(X, y, seed, variant, model_names=None):
    """Uma repetição de uma variante, com todos os modelos."""
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y, seed=seed)
    X_train, X_val, X_test = make_variant(variant, X_train, y_train, X_val, X_test)

    results, tuning, confusions = [], [], []
    predictions = pd.DataFrame({"seed": seed, "paciente": X_test.index, "y_true": y_test.to_numpy()})

    for name, (model, grid) in all_models(seed).items():
        if model_names and name not in model_names:
            continue

        # os estatísticos precisam de inverter a covariância: tira-se a pulse_pressure
        cols = drop_collinear(X_train.columns) if name in NOMES.values() else list(X_train.columns)
        Xtr, Xva, Xte = X_train[cols], X_val[cols], X_test[cols]

        best, table = grid_search(model, grid, Xtr, y_train, Xva, y_val)

        # modelo final: melhores hiperparâmetros, treinado no treino, avaliado no teste
        final = clone(model).set_params(**best).fit(Xtr, y_train)
        y_pred = final.predict(Xte)
        metrics = compute_metrics(y_test, y_pred, get_scores(final, Xte))

        info = {"seed": seed, "variant": variant, "model": name}
        results.append({**info, **metrics, "f1_macro_val": table["f1_macro_val"].max(), "best_params": str(best)})
        tuning.append(table.assign(**info))
        predictions[name] = y_pred

        cm = confusion_matrix(y_test, y_pred, labels=range(len(CLASS_NAMES)))
        for i, true_name in enumerate(CLASS_NAMES):
            for j, pred_name in enumerate(CLASS_NAMES):
                confusions.append({**info, "true": true_name, "pred": pred_name, "count": cm[i, j]})

    print(f"seed {seed} | {variant} feito", flush=True)
    return results, tuning, confusions, predictions if variant == ERROR_VARIANT else None


def run(n_repeats=N_REPEATS, model_names=None, variants=None):
    """Corre tudo (repetições em paralelo) e guarda as tabelas."""
    X, y = load_data()
    jobs = [(seed, v) for seed in range(n_repeats) for v in (variants or VARIANTS)]
    out = Parallel(n_jobs=-1)(delayed(run_one)(X, y, seed, v, model_names) for seed, v in jobs)

    results = pd.DataFrame([row for o in out for row in o[0]])
    tuning = pd.concat([t for o in out for t in o[1]])
    confusions = pd.DataFrame([row for o in out for row in o[2]])
    predictions = [o[3] for o in out if o[3] is not None]

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(TABLES_DIR / "resultados_por_repeticao.csv", index=False)
    tuning.to_csv(TABLES_DIR / "tuning.csv", index=False)
    confusions = confusions.groupby(["variant", "model", "true", "pred"], as_index=False)["count"].sum()
    confusions.to_csv(TABLES_DIR / "confusao.csv", index=False)
    if predictions:
        pd.concat(predictions).to_csv(TABLES_DIR / "previsoes.csv", index=False)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=N_REPEATS)
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--variants", nargs="+", default=None, choices=VARIANTS)
    args = parser.parse_args()

    results = run(args.repeats, args.models, args.variants)
    print("\nF1 macro médio no teste:")
    print(results.pivot_table(index="model", columns="variant", values="f1_macro").round(3).to_string())
