"""
kNN, SVM (linear e RBF), Decision Tree, Random Forest, AdaBoost e Stacking.

Cada modelo vem com a grelha de hiperparâmetros usada no tuning.py.
Os SVM usam One-Against-One.
"""

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier, StackingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# Esta secção de código foi desenvolvida com recurso a Inteligência Artificial.


def get_models(seed=0):
    """Devolve {nome: (modelo, grelha de hiperparâmetros)}."""
    return {
        "kNN": (
            KNeighborsClassifier(),
            {"n_neighbors": [1, 5, 15, 31, 51, 101], "metric": ["euclidean", "manhattan", "chebyshev"]},
        ),
        "SVM linear": (
            SVC(kernel="linear"),
            {"C": [0.01, 0.1, 1]},
        ),
        "SVM RBF": (
            SVC(kernel="rbf"),
            {"C": [0.1, 1, 10], "gamma": [0.001, 0.01, 0.1]},
        ),
        "Decision Tree": (
            DecisionTreeClassifier(random_state=seed),
            {
                "criterion": ["gini", "entropy"],
                "max_depth": [3, 5, 8, 12, None],
                "min_samples_leaf": [1, 10, 50],
            },
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=seed),
            {"n_estimators": [100, 300], "max_depth": [5, 10, None], "max_features": ["sqrt", 0.5]},
        ),
        "AdaBoost": (
            AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1), random_state=seed),
            {"n_estimators": [100, 300], "learning_rate": [0.1, 0.5, 1.0], "estimator__max_depth": [1, 3]},
        ),
        "Stacking": (make_stacking(seed), {}),
    }


def make_stacking(seed=0):
    """Stacking: kNN + SVM RBF + Random Forest, com um LDA a combinar as saídas.

    Os modelos de base têm hiperparâmetros fixos, para não ficar demasiado lento.
    As saídas de cada um são obtidas com validação cruzada no treino (cv=5), para o
    classificador final não aprender com previsões feitas sobre dados que os modelos
    de base já viram.
    """
    base = [
        ("knn", KNeighborsClassifier(n_neighbors=31)),
        ("svm", SVC(kernel="rbf", C=1, gamma=0.01)),
        ("rf", RandomForestClassifier(n_estimators=100, max_depth=10, random_state=seed)),
    ]
    return StackingClassifier(estimators=base, final_estimator=LinearDiscriminantAnalysis(), cv=5)
