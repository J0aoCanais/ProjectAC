"""
Reads the dataset, splits X (17 features) and y (Low=0, Moderate=1, High=2) and defines the
feature types. Missing values are handled in preprocessing.py.
"""

from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "diabetes_risk.csv"

ID_COL = "patient_id"
TARGET_COL = "diabetes_risk"

# Target encoding (natural order of the risk)
CLASS_NAMES = ["Low", "Moderate", "High"]
TARGET_MAP = {name: i for i, name in enumerate(CLASS_NAMES)}  # Low=0, Moderate=1, High=2

# --- Feature types -------------------------------------------------------
# Continuous / discrete numerical
NUMERIC_FEATURES = [
    "age",
    "bmi",
    "hours_sleep_per_night",
    "stress_level",  # integer scale 1-10, treated as numerical
    "fasting_blood_sugar",
    "hba1c_level",
    "blood_pressure_systolic",
    "blood_pressure_diastolic",
    "waist_circumference_cm",
]

# Categorical with a natural order -> list of categories in increasing order
ORDINAL_FEATURES = {
    "physical_activity_level": ["Sedentary", "Moderate", "Active"],
    "alcohol_consumption": ["Never", "Occasional", "Regular"],
    "income_bracket": ["Low", "Middle", "High"],
}

# Categorical without order (one-hot in pre-processing)
NOMINAL_FEATURES = [
    "gender",
    "city",
    "family_history_diabetes",
    "diet_type",
    "smoking_status",
]

ALL_FEATURES = NUMERIC_FEATURES + list(ORDINAL_FEATURES) + NOMINAL_FEATURES


def load_raw(path=DATA_PATH):
    """Reads the CSV as it is (includes patient_id and the target as text). Used in the EDA."""
    return pd.read_csv(path)


def load_data(path=DATA_PATH):
    """Returns (X, y).

    X: DataFrame with the 17 features (no patient_id), with NaN in the missing categoricals.
    y: Series of integers (Low=0, Moderate=1, High=2).
    """
    df = load_raw(path)

    unknown = set(df[TARGET_COL].unique()) - set(TARGET_MAP)
    if unknown:
        raise ValueError(f"Unknown classes in {TARGET_COL}: {unknown}")

    y = df[TARGET_COL].map(TARGET_MAP).astype(int).rename("y")
    X = df[ALL_FEATURES].copy()
    return X, y


if __name__ == "__main__":
    X, y = load_data()
    print("X:", X.shape, "| y:", y.shape)
    print("\nNumber of samples per class (0=Low, 1=Moderate, 2=High):")
    print(y.value_counts().sort_index())
    print("\nMissing values per column:")
    print(X.isna().sum())
