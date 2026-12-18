"""
Hyperparameter choice: trains each combination on the training set and keeps the one with the
highest validation macro F1.
"""

import sys
from pathlib import Path

import pandas as pd
from sklearn.base import clone
from sklearn.metrics import f1_score
from sklearn.model_selection import ParameterGrid

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# This section of the code was developed with the help of Artificial Intelligence.


def grid_search(model, grid, X_train, y_train, X_val, y_val):
    """Returns (best parameters, DataFrame with the result of each combination)."""
    combos = list(ParameterGrid(grid))  # empty grid -> a single combination, {}
    rows = []
    for params in combos:
        m = clone(model).set_params(**params)
        m.fit(X_train, y_train)
        y_pred = m.predict(X_val)
        row = dict(params)
        row["f1_macro_val"] = f1_score(y_val, y_pred, average="macro")
        row["f1_macro_train"] = f1_score(y_train, m.predict(X_train), average="macro")
        rows.append(row)

    table = pd.DataFrame(rows)
    best = table["f1_macro_val"].idxmax()
    return combos[best], table


if __name__ == "__main__":
    from sklearn.neighbors import KNeighborsClassifier

    from src.data_loading import load_data
    from src.partitioning import split_data
    from src.preprocessing import preprocess

    X, y = load_data()
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y, seed=0)
    X_train, X_val, X_test = preprocess(X_train, X_val, X_test)

    grid = {"n_neighbors": [1, 5, 15, 31, 51], "metric": ["euclidean", "manhattan"]}
    best, table = grid_search(KNeighborsClassifier(), grid, X_train, y_train, X_val, y_val)
    print(table.round(3).to_string(index=False))
    print("\nBest:", best)
