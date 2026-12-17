# ProjectAC — Diabetes Risk Prediction

Projeto de Aprendizagem Computacional 2026/2027: prever o risco de diabetes (Low, Moderate, High) a partir de dados demográficos, clínicos e de estilo de vida de 15 000 pacientes.

## Instalação

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Como correr

Correr a partir da pasta do projeto, por esta ordem:

```bash
python src/feature_selection.py         # rankings, correlação, curse of dimensionality
python src/feature_reduction.py         # PCA e LDA
python src/classifiers_statistical.py   # classificadores estatísticos vs nº de features
python run_experiments.py               # todos os classificadores (demora cerca de 35-40 min)
python src/error_analysis.py            # análise de erros (usa as previsões do anterior)
python src/clustering.py                # clustering (extra)
```

As tabelas ficam em `results/tables/` e os gráficos em `results/figures/`.

Para um teste rápido (substitui as tabelas das experiências, por isso convém voltar a correr tudo no fim):

```bash
python run_experiments.py --repeats 1 --models kNN "Fisher LDA" --variants selecao
```

Notebooks:
- `notebooks/01_eda.ipynb`: análise exploratória
- `notebooks/02_resultados.ipynb`: resultados (correr depois dos scripts)

## Inteligência Artificial

Partes do código foram desenvolvidas com recurso a Inteligência Artificial. Estão assinaladas nos ficheiros.
