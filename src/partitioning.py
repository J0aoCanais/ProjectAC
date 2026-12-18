"""
Stratified training/validation/test split (60/20/20), repeated with several seeds.
"""

import sys
from pathlib import Path

from sklearn.model_selection import train_test_split

# Must come BEFORE "from src.data_loading import ...".
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_loading import load_data

VAL_SIZE = 0.2
TEST_SIZE = 0.2
N_REPEATS = 10


def split_data(X, y, seed=0, val_size=VAL_SIZE, test_size=TEST_SIZE):
    """Splits (X, y) into training / validation / test, with stratification.

    With the default values: 60% training, 20% validation, 20% test.
    The same seed always gives the same split.
    """
    # 1st cut: separate the test set
    X_rest, X_test, y_rest, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed
    )
    # 2nd cut: separate the validation set from the rest.
    # 0.2 of the total = 0.25 of the remaining 80%.
    val_fraction = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_rest, y_rest, test_size=val_fraction, stratify=y_rest, random_state=seed
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def repeated_splits(X, y, n_repeats=N_REPEATS, val_size=VAL_SIZE, test_size=TEST_SIZE):
    """Generates n_repeats different splits, with seeds 0, 1, ..., n_repeats-1.

    Yields (seed, split) at each iteration, so it is known which seed each result came from.
    """
    for seed in range(n_repeats):
        yield seed, split_data(X, y, seed=seed, val_size=val_size, test_size=test_size)

if __name__ == "__main__":
    X, y = load_data()
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y, seed=0)

    print("Sizes:")
    for name, part in [("training:", y_train), ("validation:", y_val), ("test:", y_test)]:
        print(name, len(part), "patients")

    print("\nProportion of each class (0=Low, 1=Moderate, 2=High):")
    for name, part in [("total:", y), ("training:", y_train), ("validation:", y_val), ("test:", y_test)]:
        fractions = part.value_counts(normalize=True)   # fraction of each class
        fractions = fractions.sort_index()                 # sort by class 0, 1, 2
        percentages = (100 * fractions).round(1)        # to % with 1 decimal place
        print(name, percentages.tolist())             # tolist() = print on one line

    # No patient can be in two sets at the same time
    train_patients = set(X_train.index)
    val_patients = set(X_val.index)
    test_patients = set(X_test.index)

    # & = patients in both sets at the same time (must be empty)
    shared = (train_patients & val_patients) | (train_patients & test_patients) | (val_patients & test_patients)
    print("\nSets without patients in common:", len(shared) == 0)

    # | = union of the three sets (must give the 15 000 patients)
    all_patients = train_patients | val_patients | test_patients
    print("All patients used:", len(all_patients) == len(X))

    # Different seeds give different splits
    test_sets = []
    for seed, split in repeated_splits(X, y, n_repeats=3):
        X_test_seed = split[2]                      # split = (X_train, X_val, X_test, y_train, y_val, y_test)
        test_patients = set(X_test_seed.index)    # which patients ended up in the test set
        test_sets.append(test_patients)
    print("Seeds 0 and 1 give different test sets:", test_sets[0] != test_sets[1])
