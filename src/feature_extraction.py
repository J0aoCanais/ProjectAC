"""
Creates 4 new features: pulse_pressure, waist_bmi_ratio, age_bmi and fbs_hba1c.
"""

import sys
from pathlib import Path

# Must come before the "from src... import ..." lines.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_loading import load_data

NEW_FEATURES = ["pulse_pressure", "waist_bmi_ratio", "age_bmi", "fbs_hba1c"]


def add_features(X):
    """Returns a copy of X with the 4 new features added at the end."""
    X = X.copy()
    X["pulse_pressure"] = X["blood_pressure_systolic"] - X["blood_pressure_diastolic"]
    X["waist_bmi_ratio"] = X["waist_circumference_cm"] / X["bmi"]
    X["age_bmi"] = X["age"] * X["bmi"]
    X["fbs_hba1c"] = X["fasting_blood_sugar"] * X["hba1c_level"]
    return X


if __name__ == "__main__":
    X, y = load_data()
    X_new = add_features(X)

    print("Columns:", X.shape[1], "->", X_new.shape[1])
    print("\nNew features (first 5 patients):")
    print(X_new[NEW_FEATURES].head().round(2))

    # Compare the relation with the risk: new features vs. the original ones they come from
    print("\nSpearman correlation with the risk (0=Low, 1=Moderate, 2=High):")
    compare = NEW_FEATURES + ["blood_pressure_systolic", "waist_circumference_cm", "bmi", "age",
                              "fasting_blood_sugar", "hba1c_level"]
    print(X_new[compare].corrwith(y, method="spearman").round(3).sort_values(ascending=False))
