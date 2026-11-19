# Divisão de Tarefas

**Carolina — Dados & Features (+ classificadores estatísticos)**
**João — Classificadores & Avaliação**

## Carolina

- [ ] Carregar o dataset e fazer a análise exploratória (distribuições, valores em falta, outliers, balanceamento das classes, inspeção gráfica)
- [ ] Feature extraction (ex.: pressão de pulso = sistólica − diastólica, rácio cintura/IMC)
- [ ] Pré-processamento (encoding de categóricas, normalização: z-score vs min-max)
- [ ] Partição treino / validação / teste estratificada + partições repetidas (seeds)
- [ ] Seleção de features: Kruskal-Wallis, ROC-AUC por feature, correlação
- [ ] Curse of dimensionality: desempenho vs nº de features
- [ ] Redução: PCA e LDA
- [ ] Classificadores: Distância Mínima (Euclidiana, Mahalanobis), Fisher LDA, Bayes (não Naive)

## João

- [ ] Módulo de métricas (sensibilidade, especificidade, precisão, F1, ROC-AUC; média±std, mediana/IQR)
- [ ] Script de experiências repetidas (`run_experiments.py`)
- [ ] Classificadores: kNN (várias métricas de distância), SVM linear, SVM RBF, Decision Tree
- [ ] Combinação de classificadores: Random Forest (bagging), AdaBoost (boosting), Stacking
- [ ] Escolha de hiperparâmetros com o conjunto de validação
- [ ] Extra: clustering (kMeans, hierárquico, DBSCAN, GMM) para comparar os grupos com as classes de risco
- [ ] Tabelas e gráficos de resultados


---

# Timeline

Entrega: **18 dez 2026**

| Semana | Datas | Carolina | João | Marco |
|---|---|---|---|---|
| 1 | 19 – 25 nov | Loading, EDA, feature extraction, pré-processamento, partição | Métricas, esqueleto de `run_experiments.py`, kNN de baseline | **25 nov:** dados + partição prontos |
| 2 | 26 nov – 2 dez | Seleção (KW, ROC-AUC, correlação), curse of dimensionality, PCA, LDA | SVM (linear + RBF), DT, RF, AdaBoost | **2 dez:** features prontas |
| 3 | 3 – 9 dez | Distância Mínima, Fisher LDA, Bayes | Stacking, tuning, correr todas as combinações, clustering (extra) | **9 dez:** todos os resultados |
| 4 | 10 – 15 dez | Análise de erros + iterações; escrever 3.1–3.3 | Análise de erros + iterações; escrever 3.4–3.5 | **15 dez:** rascunho do relatório |
| 5 | 16 – 18 dez | Revisão final (≤ 10 páginas), limpar o código | Revisão final, declaração de IA | **18 dez:** entrega |
