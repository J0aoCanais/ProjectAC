"""
Pre-processing: missing values, encoding of the categorical features and scaling (z-score or
min-max). Fitted on the training set only.
"""

import sys
from pathlib import Path

from sklearn.preprocessing import MinMaxScaler, StandardScaler

# Must come before the "from src... import ..." lines.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_loading import NOMINAL_FEATURES, ORDINAL_FEATURES, load_data
from src.partitioning import split_data

SCALERS = {"zscore": StandardScaler, "minmax": MinMaxScaler}

# This section of the code was developed with the help of Artificial Intelligence.
class Preprocessor:
    """Prepares the data for the classifiers.

    First looks at the training set and stores what it needs (fit).
    Then uses it to prepare the training, validation and test sets (transform).
    """

    def __init__(self, scaling="zscore"):
        """Chooses the scaling: "zscore" or "minmax". Raises an error otherwise."""
        if scaling not in SCALERS:
            raise ValueError(f"scaling must be one of {list(SCALERS)}")
        self.scaling = scaling

    def fit(self, X):
        """Looks at the training set and stores what it needs later:
        - which columns are numerical, ordinal and nominal;
        - the most frequent value of each ordinal feature (to fill in missing values);
        - the categories of each nominal feature (to create the 0/1 columns);
        - the mean and standard deviation (z-score) or the minimum and maximum (min-max) of each column.
        """
        # Numerical columns = all that are neither ordinal nor nominal
        self.numeric_cols = [c for c in X.columns if c not in ORDINAL_FEATURES and c not in NOMINAL_FEATURES]
        self.ordinal_cols = [c for c in ORDINAL_FEATURES if c in X.columns]
        self.nominal_cols = [c for c in NOMINAL_FEATURES if c in X.columns]

        # 1. Mode of each ordinal feature and which ones have missing values (learned on training)
        self.modes = {c: X[c].mode()[0] for c in self.ordinal_cols}
        self.missing_cols = [c for c in self.ordinal_cols if X[c].isna().any()]

        # 2. Categories of each nominal feature seen in training (the first is dropped)
        self.categories = {c: sorted(X[c].fillna("Missing").unique()) for c in self.nominal_cols}

        # 3. Scaler fitted to the numerical + encoded ordinal features
        to_scale = self.numeric_cols + self.ordinal_cols
        self.scaler = SCALERS[self.scaling]().fit(self._encode(X)[to_scale])
        return self

    def _encode(self, X):
        """Steps 1 and 2 (missing values + encoding), without scaling."""
        out = X[self.numeric_cols].copy()

        for c in self.ordinal_cols:
            if c in self.missing_cols:
                out[f"{c}_missing"] = X[c].isna().astype(int)
            order = ORDINAL_FEATURES[c]
            out[c] = X[c].fillna(self.modes[c]).map({v: i for i, v in enumerate(order)})

        for c in self.nominal_cols:
            values = X[c].fillna("Missing")
            # one 0/1 column per category, except the first (represented by "all 0")
            for cat in self.categories[c][1:]:
                out[f"{c}_{cat}"] = (values == cat).astype(int)

        return out

    def transform(self, X):
        """Prepares a data set (training, validation or test) using what fit stored:
        fills in missing values, turns the categories into numbers and scales."""
        out = self._encode(X)
        to_scale = self.numeric_cols + self.ordinal_cols
        out[to_scale] = self.scaler.transform(out[to_scale])
        return out

    def fit_transform(self, X):
        """Shortcut: fit and transform at once. Only used on the training set."""
        return self.fit(X).transform(X)


def preprocess(X_train, X_val, X_test, scaling="zscore"):
    """Fits the pre-processing on the training set and applies it to the three sets."""
    pre = Preprocessor(scaling=scaling).fit(X_train)
    return pre.transform(X_train), pre.transform(X_val), pre.transform(X_test)


if __name__ == "__main__":

    X, y = load_data()
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y, seed=0)

    for scaling in ["zscore", "minmax"]:
        X_train_p, X_val_p, X_test_p = preprocess(X_train, X_val, X_test, scaling=scaling)
        num = ["age", "fasting_blood_sugar", "alcohol_consumption"]

        print(f"\n===== {scaling} =====")
        print("Columns:", X_train.shape[1], "->", X_train_p.shape[1])
        print("Missing values after:", int(X_train_p.isna().sum().sum()), int(X_val_p.isna().sum().sum()), int(X_test_p.isna().sum().sum()))
        print("\nTraining (mean, standard deviation, min, max):")
        print(X_train_p[num].agg(["mean", "std", "min", "max"]).round(2))
        print("\nValidation (not exactly 0/1, because the scaler was fitted on training only):")
        print(X_val_p[num].agg(["mean", "std", "min", "max"]).round(2))

    print("\nFinal columns:")
    print(list(X_train_p.columns))
