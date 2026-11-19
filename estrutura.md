# Estrutura do Projeto

```
ProjectAC/
├── README.md
├── enunciado.md
├── tarefas.md
├── estrutura.md
├── requirements.txt
├── run_experiments.py              # B (+ A na integração das features)
├── data/
│   ├── raw/
│   │   ├── diabetes_risk.csv       # dataset original
│   │   └── generate_dataset.py     # script que gerou o dataset sintético
│   └── processed/                  # dados pré-processados (se for preciso)
├── src/
│   ├── data_loading.py             # A
│   ├── preprocessing.py            # A
│   ├── partitioning.py             # A
│   ├── feature_selection.py        # A
│   ├── feature_reduction.py        # A
│   ├── classifiers_statistical.py  # A
│   ├── classifiers_ml.py           # B
│   ├── tuning.py                   # B
│   ├── evaluation.py               # B
│   ├── error_analysis.py           # Ambos
│   └── plots.py                    # Ambos
├── notebooks/
│   ├── 01_eda.ipynb                # A
│   └── 02_resultados.ipynb         # B
├── results/
│   ├── figures/
│   └── tables/
└── report/                         # LaTeX (template LNCS)
```

## Responsabilidade por ficheiro

| Ficheiro | Responsável | O que faz |
|---|---|---|
| `src/data_loading.py` | A | Lê o CSV, retira `patient_id`, separa X e y (`diabetes_risk`) |
| `src/preprocessing.py` | A | Encoding das categóricas, normalização (fit só no treino) |
| `src/partitioning.py` | A | Split treino/validação/teste estratificado e repetições |
| `src/feature_selection.py` | A | Kruskal-Wallis, ROC-AUC por feature, correlação |
| `src/feature_reduction.py` | A | PCA, LDA |
| `src/classifiers_statistical.py` | A | Distância Mínima, Fisher LDA, Bayes |
| `notebooks/01_eda.ipynb` | A | Análise exploratória e gráficos das features |
| `src/classifiers_ml.py` | B | kNN, SVM linear/RBF, DT, RF, AdaBoost |
| `src/tuning.py` | B | Hiperparâmetros com o conjunto de validação |
| `src/evaluation.py` | B | Métricas, matriz de confusão, média±std e mediana/IQR |
| `run_experiments.py` | B | Corre todas as combinações N vezes e guarda os resultados |
| `notebooks/02_resultados.ipynb` | B | Tabelas e gráficos dos resultados |
| `src/error_analysis.py` | Ambos | Casos mal classificados e confusões entre classes |
| `src/plots.py` | Ambos | Funções de gráficos partilhadas |
| `report/` | Ambos | A: 3.1–3.3 · B: 3.4–3.5 · Ambos: intro, conclusão, IA |

## Regras

- Cada pessoa mexe só nos seus ficheiros. Nos ficheiros partilhados, avisar antes.
- Tudo o que é ajustado aos dados (scaler, PCA, LDA, seleção) faz fit **só no treino**.
- Usar seeds fixas para os resultados serem reprodutíveis.
