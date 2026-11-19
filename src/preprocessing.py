"""
Pré-processamento (fit SÓ no treino).

Responsável: João

- Valores em falta (smoking_status, alcohol_consumption, income_bracket):
  imputar com a moda ou criar a categoria "Unknown".
- Encoding: ordinais -> inteiros, nominais -> one-hot.
- Normalização (StandardScaler) das numéricas.
"""
