# Estrutura do Projeto

```
ProjectAC/
├── README.md
├── enunciado.md
├── tarefas.md
├── estrutura.md
├── requirements.txt
├── run_experiments.py              # João (+ Carolina na integração das features)
├── data/
│   ├── raw/
│   │   ├── diabetes_risk.csv       # dataset original
│   │   └── generate_dataset.py     # script que gerou o dataset sintético
│   └── processed/                  # dados pré-processados (se for preciso)
├── src/
│   ├── data_loading.py             # Carolina
│   ├── feature_extraction.py       # Carolina
│   ├── preprocessing.py            # Carolina
│   ├── partitioning.py             # Carolina
│   ├── feature_selection.py        # Carolina
│   ├── feature_reduction.py        # Carolina
│   ├── classifiers_statistical.py  # Carolina
│   ├── classifiers_ml.py           # João
│   ├── tuning.py                   # João
│   ├── evaluation.py               # João
│   ├── clustering.py               # João (extra)
│   ├── error_analysis.py           # Ambos
│   └── plots.py                    # Ambos
├── notebooks/
│   ├── 01_eda.ipynb                # Carolina
│   └── 02_resultados.ipynb         # João
└── results/
    ├── figures/
    └── tables/                       
```

## Responsabilidade por ficheiro

| Ficheiro | Responsável | O que faz |
|---|---|---|
| `src/data_loading.py` | Carolina | Lê o CSV, retira `patient_id`, separa X e y (`diabetes_risk`) |
| `src/feature_extraction.py` | Carolina | Criar features novas a partir das originais |
| `src/preprocessing.py` | Carolina | Encoding das categóricas, normalização z-score vs min-max (fit só no treino) |
| `src/partitioning.py` | Carolina | Split treino/validação/teste estratificado e repetições |
| `src/feature_selection.py` | Carolina | Kruskal-Wallis, ROC-AUC por feature, correlação |
| `src/feature_reduction.py` | Carolina | PCA, LDA |
| `src/classifiers_statistical.py` | Carolina | Distância Mínima (Euclidiana/Mahalanobis), Fisher LDA, Bayes |
| `notebooks/01_eda.ipynb` | Carolina | Análise exploratória e gráficos das features |
| `src/classifiers_ml.py` | João | kNN, SVM linear/RBF, DT, RF, AdaBoost, Stacking |
| `src/clustering.py` | João | Extra: kMeans, hierárquico, DBSCAN, GMM vs classes de risco |
| `src/tuning.py` | João | Hiperparâmetros com o conjunto de validação |
| `src/evaluation.py` | João | Métricas, matriz de confusão, média±std e mediana/IQR |
| `run_experiments.py` | João | Corre todas as combinações N vezes e guarda os resultados |
| `notebooks/02_resultados.ipynb` | João | Tabelas e gráficos dos resultados |
| `src/error_analysis.py` | Ambos | Casos mal classificados e confusões entre classes |
| `src/plots.py` | Ambos | Funções de gráficos partilhadas |
| `report/` | Ambos | Carolina: 3.1–3.3 · João: 3.4–3.5 · Ambos: intro, conclusão, IA |

## Regras

- Cada pessoa mexe só nos seus ficheiros. Nos ficheiros partilhados, avisar antes.
- Tudo o que é ajustado aos dados (scaler, PCA, LDA, seleção) faz fit **só no treino**.
- Usar seeds fixas para os resultados serem reprodutíveis.
