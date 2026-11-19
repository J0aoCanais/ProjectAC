# Divisão de Tarefas

**Pessoa A — Dados & Features (+ classificadores estatísticos)**
**Pessoa B — Classificadores & Avaliação**

## Pessoa A

- [ ] Carregar o dataset e fazer a análise exploratória (distribuições, valores em falta, outliers, balanceamento das classes)
- [ ] Pré-processamento (encoding de categóricas, normalização)
- [ ] Partição treino / validação / teste estratificada + partições repetidas (seeds)
- [ ] Seleção de features: Kruskal-Wallis, ROC-AUC por feature, correlação
- [ ] Redução: PCA e LDA
- [ ] Classificadores: Distância Mínima, Fisher LDA, Bayes (não Naive)
- [ ] Relatório: secções 3.1, 3.2, 3.3

## Pessoa B

- [ ] Módulo de métricas (sensibilidade, especificidade, precisão, F1, ROC-AUC; média±std, mediana/IQR)
- [ ] Script de experiências repetidas (`run_experiments.py`)
- [ ] Classificadores: kNN, SVM linear, SVM RBF, Decision Tree, Random Forest, AdaBoost
- [ ] Escolha de hiperparâmetros com o conjunto de validação
- [ ] Tabelas e gráficos de resultados
- [ ] Relatório: secções 3.4, 3.5

## Ambos

- [ ] Análise de erros (que casos falham e porquê) e iterar sobre o pré-processamento e as features
- [ ] Introdução, conclusão, declaração de uso de IA
- [ ] Revisão final do relatório e do código

---

# Timeline

Entrega: **18 dez 2026**

| Semana | Datas | Pessoa A | Pessoa B | Marco |
|---|---|---|---|---|
| 1 | 19 – 25 nov | Loading, EDA, pré-processamento, partição | Métricas, esqueleto de `run_experiments.py`, kNN de baseline | **25 nov:** dados + partição prontos |
| 2 | 26 nov – 2 dez | Seleção (KW, ROC-AUC, correlação), PCA, LDA | SVM (linear + RBF), DT, RF, AdaBoost | **2 dez:** features prontas |
| 3 | 3 – 9 dez | Distância Mínima, Fisher LDA, Bayes | Tuning de hiperparâmetros, correr todas as combinações | **9 dez:** todos os resultados |
| 4 | 10 – 15 dez | Análise de erros + iterações; escrever 3.1–3.3 | Análise de erros + iterações; escrever 3.4–3.5 | **15 dez:** rascunho do relatório |
| 5 | 16 – 18 dez | Revisão final (≤ 10 páginas), limpar o código | Revisão final, declaração de IA | **18 dez:** entrega |
