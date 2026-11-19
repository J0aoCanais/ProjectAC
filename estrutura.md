# Estrutura do Projeto

```
ProjectAC/
├── README.md
├── enunciado.md
├── tarefas.md
├── estrutura.md
├── requirements.txt
├── run_experiments.py              # Carolina (+ João na integração das features)
├── data/
│   ├── raw/
│   │   ├── diabetes_risk.csv       # dataset original
│   │   └── generate_dataset.py     # script que gerou o dataset sintético
│   └── processed/                  # dados pré-processados (se for preciso)
├── src/
│   ├── data_loading.py             # João
│   ├── preprocessing.py            # João
│   ├── partitioning.py             # João
│   ├── feature_selection.py        # João
│   ├── feature_reduction.py        # João
│   ├── classifiers_statistical.py  # João
│   ├── classifiers_ml.py           # Carolina
│   ├── tuning.py                   # Carolina
│   ├── evaluation.py               # Carolina
│   ├── error_analysis.py           # Ambos
│   └── plots.py                    # Ambos
├── notebooks/
│   ├── 01_eda.ipynb                # João
│   └── 02_resultados.ipynb         # Carolina
└── results/
    ├── figures/
    └── tables/                       
```

## Responsabilidade por ficheiro

| Ficheiro | Responsável | O que faz |
|---|---|---|
| `src/data_loading.py` | João | Lê o CSV, retira `patient_id`, separa X e y (`diabetes_risk`) |
| `src/preprocessing.py` | João | Encoding das categóricas, normalização (fit só no treino) |
| `src/partitioning.py` | João | Split treino/validação/teste estratificado e repetições |
| `src/feature_selection.py` | João | Kruskal-Wallis, ROC-AUC por feature, correlação |
| `src/feature_reduction.py` | João | PCA, LDA |
| `src/classifiers_statistical.py` | João | Distância Mínima, Fisher LDA, Bayes |
| `notebooks/01_eda.ipynb` | João | Análise exploratória e gráficos das features |
| `src/classifiers_ml.py` | Carolina | kNN, SVM linear/RBF, DT, RF, AdaBoost |
| `src/tuning.py` | Carolina | Hiperparâmetros com o conjunto de validação |
| `src/evaluation.py` | Carolina | Métricas, matriz de confusão, média±std e mediana/IQR |
| `run_experiments.py` | Carolina | Corre todas as combinações N vezes e guarda os resultados |
| `notebooks/02_resultados.ipynb` | Carolina | Tabelas e gráficos dos resultados |
| `src/error_analysis.py` | Ambos | Casos mal classificados e confusões entre classes |
| `src/plots.py` | Ambos | Funções de gráficos partilhadas |
| `report/` | Ambos | João: 3.1–3.3 · Carolina: 3.4–3.5 · Ambos: intro, conclusão, IA |

## Regras

- Cada pessoa mexe só nos seus ficheiros. Nos ficheiros partilhados, avisar antes.
- Tudo o que é ajustado aos dados (scaler, PCA, LDA, seleção) faz fit **só no treino**.
- Usar seeds fixas para os resultados serem reprodutíveis.
