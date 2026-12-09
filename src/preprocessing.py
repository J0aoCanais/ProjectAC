"""
Pré-processamento (fit SÓ no treino).

Passos (por esta ordem):
1. Valores em falta
   - ordinais (alcohol_consumption, income_bracket): preencher com a moda do treino
     e acrescentar uma coluna 0/1 "<feature>_missing" a dizer se o valor faltava;
   - nominais (smoking_status): categoria própria "Missing".
2. Encoding
   - ordinais -> inteiros pela ordem natural (ex.: Sedentary=0, Moderate=1, Active=2);
   - nominais -> one-hot (uma coluna 0/1 por categoria, sem a primeira, para evitar
     colunas redundantes, que dão problemas ao LDA / Mahalanobis / Bayes).
3. Normalização das numéricas e ordinais: "zscore" ou "minmax" (para comparar).

Porquê fit só no treino: a moda, as categorias e a média/desvio padrão (ou mín/máx)
são aprendidos no treino e depois aplicados tal e qual à validação e ao teste.
Se fossem calculados com todos os dados, a informação do teste "vazava" para o treino
e os resultados ficavam otimistas.

Features criadas na feature extraction (colunas que não estão nas listas de ordinais
e nominais) são tratadas automaticamente como numéricas.

Uso:
    from src.preprocessing import preprocess
    X_train_p, X_val_p, X_test_p = preprocess(X_train, X_val, X_test, scaling="zscore")
"""

import sys
from pathlib import Path

from sklearn.preprocessing import MinMaxScaler, StandardScaler

# Tem de vir antes dos "from src... import ...".
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_loading import NOMINAL_FEATURES, ORDINAL_FEATURES, load_data
from src.partitioning import split_data

SCALERS = {"zscore": StandardScaler, "minmax": MinMaxScaler}

# Esta secção de código foi desenvolvida com recurso a Inteligência Artificial.
class Preprocessor:
    """Prepara os dados para os classificadores.

    Primeiro olha para o treino e guarda o que precisa (fit).
    Depois usa isso para preparar o treino, a validação e o teste (transform).
    """

    def __init__(self, scaling="zscore"):
        """Escolhe o tipo de normalização: "zscore" ou "minmax". Dá erro se for outra coisa."""
        if scaling not in SCALERS:
            raise ValueError(f"scaling tem de ser um de {list(SCALERS)}")
        self.scaling = scaling

    def fit(self, X):
        """Olha para o conjunto de treino e guarda o que vai precisar depois:
        - que colunas são numéricas, ordinais e nominais;
        - o valor mais comum de cada ordinal (para preencher os valores em falta);
        - as categorias de cada nominal (para criar as colunas 0/1);
        - a média e o desvio padrão (z-score) ou o mínimo e o máximo (min-max) de cada coluna.
        """
        # Colunas numéricas = todas as que não são ordinais nem nominais
        self.numeric_cols = [c for c in X.columns if c not in ORDINAL_FEATURES and c not in NOMINAL_FEATURES]
        self.ordinal_cols = [c for c in ORDINAL_FEATURES if c in X.columns]
        self.nominal_cols = [c for c in NOMINAL_FEATURES if c in X.columns]

        # 1. Moda de cada ordinal e quais têm valores em falta (aprendido no treino)
        self.modes = {c: X[c].mode()[0] for c in self.ordinal_cols}
        self.missing_cols = [c for c in self.ordinal_cols if X[c].isna().any()]

        # 2. Categorias de cada nominal vistas no treino (a primeira é descartada)
        self.categories = {c: sorted(X[c].fillna("Missing").unique()) for c in self.nominal_cols}

        # 3. Scaler ajustado às numéricas + ordinais já codificadas
        to_scale = self.numeric_cols + self.ordinal_cols
        self.scaler = SCALERS[self.scaling]().fit(self._encode(X)[to_scale])
        return self

    def _encode(self, X):
        """Passos 1 e 2 (valores em falta + encoding), sem normalizar."""
        out = X[self.numeric_cols].copy()

        for c in self.ordinal_cols:
            if c in self.missing_cols:
                out[f"{c}_missing"] = X[c].isna().astype(int)
            order = ORDINAL_FEATURES[c]
            out[c] = X[c].fillna(self.modes[c]).map({v: i for i, v in enumerate(order)})

        for c in self.nominal_cols:
            values = X[c].fillna("Missing")
            # uma coluna 0/1 por categoria, exceto a primeira (fica representada por "tudo a 0")
            for cat in self.categories[c][1:]:
                out[f"{c}_{cat}"] = (values == cat).astype(int)

        return out

    def transform(self, X):
        """Prepara um conjunto de dados (treino, validação ou teste) usando o que o fit guardou:
        preenche os valores em falta, transforma as categorias em números e normaliza."""
        out = self._encode(X)
        to_scale = self.numeric_cols + self.ordinal_cols
        out[to_scale] = self.scaler.transform(out[to_scale])
        return out

    def fit_transform(self, X):
        """Atalho: faz o fit e o transform de uma vez. Só se usa no treino."""
        return self.fit(X).transform(X)


def preprocess(X_train, X_val, X_test, scaling="zscore"):
    """Ajusta o pré-processamento no treino e aplica-o aos três conjuntos."""
    pre = Preprocessor(scaling=scaling).fit(X_train)
    return pre.transform(X_train), pre.transform(X_val), pre.transform(X_test)


if __name__ == "__main__":

    X, y = load_data()
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y, seed=0)

    for scaling in ["zscore", "minmax"]:
        X_train_p, X_val_p, X_test_p = preprocess(X_train, X_val, X_test, scaling=scaling)
        num = ["age", "fasting_blood_sugar", "alcohol_consumption"]

        print(f"\n===== {scaling} =====")
        print("Colunas:", X_train.shape[1], "->", X_train_p.shape[1])
        print("Valores em falta depois:", int(X_train_p.isna().sum().sum()), int(X_val_p.isna().sum().sum()), int(X_test_p.isna().sum().sum()))
        print("\nTreino (média, desvio padrão, mín, máx):")
        print(X_train_p[num].agg(["mean", "std", "min", "max"]).round(2))
        print("\nValidação (não é exatamente 0/1, porque o scaler foi ajustado só no treino):")
        print(X_val_p[num].agg(["mean", "std", "min", "max"]).round(2))

    print("\nColunas finais:")
    print(list(X_train_p.columns))
