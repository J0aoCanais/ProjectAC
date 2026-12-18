# ProjectAC — Diabetes Risk Prediction

Machine Learning project 2026/2027: predicting diabetes risk (Low, Moderate, High) from demographic, clinical and lifestyle data of 15 000 patients.

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## How to run

Run from the project folder, in this order:

```bash
python src/feature_selection.py         # rankings, correlation, curse of dimensionality
python src/feature_reduction.py         # PCA and LDA
python src/classifiers_statistical.py   # statistical classifiers vs number of features
python run_experiments.py               # all classifiers (takes about 35-40 min)
python src/error_analysis.py            # error analysis (uses the predictions of the previous step)
python src/clustering.py                # clustering (extra)
```

Tables are saved in `results/tables/` and figures in `results/figures/`.

For a quick test (it overwrites the experiment tables, so run everything again at the end):

```bash
python run_experiments.py --repeats 1 --models kNN "Fisher LDA" --variants selection
```

Notebooks:
- `notebooks/01_eda.ipynb`: exploratory data analysis
- `notebooks/02_results.ipynb`: results (run after the scripts)

A summary of the results is in `results/summary.md`.

## Artificial Intelligence

Parts of the code were developed with the help of Artificial Intelligence. They are marked in the files.
