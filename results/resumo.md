# Resumo dos resultados

Valores no conjunto de teste (3000 pacientes), em média ± desvio padrão de 10 partições treino/validação/teste (60/20/20). Os hiperparâmetros e as features de cada modelo foram escolhidos na validação.

## Melhores modelos

| Métrica | Melhor modelo | Valor |
|---|---|---|
| Accuracy | SVM RBF | 0.793 ± 0.005 |
| F1 macro | Stacking | 0.746 ± 0.005 |
| BACC (sensibilidade macro) | Fisher LDA e Mahalanobis | 0.741 ± 0.006 |
| ROC-AUC | Random Forest | 0.913 ± 0.003 |

Dizer sempre "Low" já dá 0.60 de accuracy, por isso o F1 macro e a BACC são mais fiáveis.

## Todos os classificadores

| Classificador | Features | Accuracy | F1 macro | BACC | ROC-AUC |
|---|---|---|---|---|---|
| Stacking | extra (min-max) | 0.788 | **0.746** | 0.739 | 0.908 |
| AdaBoost | LDA | 0.787 | 0.744 | 0.733 | 0.883 |
| SVM RBF | originais | **0.793** | 0.744 | 0.728 | 0.893 |
| SVM linear | originais | 0.792 | 0.742 | 0.728 | 0.885 |
| Decision Tree | LDA | 0.787 | 0.742 | 0.731 | 0.907 |
| kNN | LDA | 0.788 | 0.740 | 0.726 | 0.912 |
| Random Forest | extra | 0.789 | 0.739 | 0.725 | **0.913** |
| Bayes (QDA) | PCA | 0.783 | 0.734 | 0.716 | 0.911 |
| Fisher LDA | seleção | 0.757 | 0.733 | **0.741** | 0.907 |
| Dist. mínima (Mahalanobis) | seleção | 0.757 | 0.733 | **0.741** | 0.907 |
| Dist. mínima (Euclidiana) | LDA | 0.746 | 0.726 | 0.735 | 0.911 |

Os primeiros sete têm F1 muito próximo (0.739 a 0.746), por isso nenhum é claramente melhor. O SVM linear é uma boa escolha por ser mais simples.

## Features

- As mais importantes são a glicemia em jejum e a HbA1c (e o produto das duas).
- Com só 3 features selecionadas (glicemia × HbA1c, idade × IMC e idade) o F1 já fica perto do melhor.
- Reduzir as features ajuda sobretudo o kNN (F1 de 0.670 com as originais para 0.740 com LDA) e o Bayes (de 0.664 para 0.734 com PCA).
- O min-max piora muito o kNN (0.484 contra 0.696 com z-score) e a distância Euclidiana (0.542 contra 0.697).

## Erros

- Quase todos os erros são entre classes vizinhas. No Stacking, só 1.4% dos pacientes High são classificados como Low.
- Moderate é a classe mais difícil (F1 de 0.60, contra 0.88 em Low e 0.76 em High).
- Os dados são sintéticos e têm ruído aleatório. Um classificador ideal, que conhece a fórmula do risco mas não o ruído, chega a 0.795 de accuracy e 0.746 de F1. Os nossos modelos já estão nesse limite.
- Com Bayes de risco mínimo (c = 1.5), a sensibilidade de High sobe de 0.63 para 0.67 e a de Moderate de 0.62 para 0.70, mas a de Low desce de 0.88 para 0.82.

## Clustering (extra)

Os grupos não coincidem com as classes de risco. O melhor foi o hierárquico com complete linkage (BACC de 0.49); dizer sempre "Low" dá 0.33.

## Conclusão

É possível prever o risco com cerca de 79% de accuracy, usando sobretudo a glicemia e a HbA1c. O que falta para acertar mais é ruído dos dados e não um problema dos modelos.
