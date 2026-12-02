"""
Feature extraction: criar features novas a partir das originais.

Features novas (todas numéricas):
- pulse_pressure   = sistólica - diastólica       (pressão de pulso, em mmHg)
- waist_bmi_ratio  = cintura / IMC                (distribuição da gordura)
- age_bmi          = idade x IMC                  (interação: ser mais velho E ter IMC alto)
- fbs_hba1c        = glicemia em jejum x HbA1c    (interação entre os dois marcadores de glicose)

O preprocessing.py trata estas colunas como numéricas e normaliza-as automaticamente.

Atenção: pulse_pressure é uma combinação linear da sistólica e da diastólica. Se as três
forem usadas ao mesmo tempo, a matriz de covariância fica singular (dá erro no Fisher LDA,
na distância de Mahalanobis e no Bayes). Nesses classificadores, usar só duas das três.

Uso:
    from src.feature_extraction import add_features
    X = add_features(X)
"""

import sys
from pathlib import Path

# Tem de vir ANTES dos "from src... import ...".
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_loading import load_data

NEW_FEATURES = ["pulse_pressure", "waist_bmi_ratio", "age_bmi", "fbs_hba1c"]


def add_features(X):
    """Devolve uma cópia de X com as 4 features novas acrescentadas no fim."""
    X = X.copy()
    X["pulse_pressure"] = X["blood_pressure_systolic"] - X["blood_pressure_diastolic"]
    X["waist_bmi_ratio"] = X["waist_circumference_cm"] / X["bmi"]
    X["age_bmi"] = X["age"] * X["bmi"]
    X["fbs_hba1c"] = X["fasting_blood_sugar"] * X["hba1c_level"]
    return X


if __name__ == "__main__":
    X, y = load_data()
    X_new = add_features(X)

    print("Colunas:", X.shape[1], "->", X_new.shape[1])
    print("\nFeatures novas (primeiros 5 pacientes):")
    print(X_new[NEW_FEATURES].head().round(2))

    # Comparar a relação com o risco: features novas vs. as originais de onde vêm
    print("\nCorrelação de Spearman com o risco (0=Low, 1=Moderate, 2=High):")
    compare = NEW_FEATURES + ["blood_pressure_systolic", "waist_circumference_cm", "bmi", "age",
                              "fasting_blood_sugar", "hba1c_level"]
    print(X_new[compare].corrwith(y, method="spearman").round(3).sort_values(ascending=False))
