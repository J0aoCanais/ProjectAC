"""
Carregamento do dataset (data/raw/diabetes_risk.csv).

- Ler o CSV, retirar `patient_id`, separar X (17 features) e y (`diabetes_risk`).
- Codificar y: Low=0, Moderate=1, High=2.
- Definir as listas de features numéricas, ordinais e nominais.

Os valores em falta NÃO são tratados aqui (ficam NaN); isso é feito em
preprocessing.py, com fit só no treino.

Uso:
    from src.data_loading import load_data
    X, y = load_data()
"""

from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "diabetes_risk.csv"

ID_COL = "patient_id"
TARGET_COL = "diabetes_risk"

# Codificação do alvo (ordem natural do risco)
CLASS_NAMES = ["Low", "Moderate", "High"]
TARGET_MAP = {name: i for i, name in enumerate(CLASS_NAMES)}  # Low=0, Moderate=1, High=2

# --- Tipos de features ---------------------------------------------------
# Numéricas contínuas / discretas
NUMERIC_FEATURES = [
    "age",
    "bmi",
    "hours_sleep_per_night",
    "stress_level",  # escala inteira 1-10, tratada como numérica
    "fasting_blood_sugar",
    "hba1c_level",
    "blood_pressure_systolic",
    "blood_pressure_diastolic",
    "waist_circumference_cm",
]

# Categóricas com ordem natural -> lista das categorias por ordem crescente
ORDINAL_FEATURES = {
    "physical_activity_level": ["Sedentary", "Moderate", "Active"],
    "alcohol_consumption": ["Never", "Occasional", "Regular"],
    "income_bracket": ["Low", "Middle", "High"],
}

# Categóricas sem ordem (one-hot no pré-processamento)
NOMINAL_FEATURES = [
    "gender",
    "city",
    "family_history_diabetes",
    "diet_type",
    "smoking_status",
]

ALL_FEATURES = NUMERIC_FEATURES + list(ORDINAL_FEATURES) + NOMINAL_FEATURES


def load_raw(path=DATA_PATH):
    """Lê o CSV tal como está (inclui patient_id e o alvo em texto). Útil para a EDA."""
    return pd.read_csv(path)


def load_data(path=DATA_PATH):
    """Devolve (X, y).

    X: DataFrame com as 17 features (sem patient_id), com NaN nas categóricas em falta.
    y: Series de inteiros (Low=0, Moderate=1, High=2).
    """
    df = load_raw(path)

    unknown = set(df[TARGET_COL].unique()) - set(TARGET_MAP)
    if unknown:
        raise ValueError(f"Classes desconhecidas em {TARGET_COL}: {unknown}")

    y = df[TARGET_COL].map(TARGET_MAP).astype(int).rename("y")
    X = df[ALL_FEATURES].copy()
    return X, y


if __name__ == "__main__":
    X, y = load_data()
    print("X:", X.shape, "| y:", y.shape)
    print("\nNúmero de exemplos por classe (0=Low, 1=Moderate, 2=High):")
    print(y.value_counts().sort_index())
    print("\nValores em falta por coluna:")
    print(X.isna().sum())
