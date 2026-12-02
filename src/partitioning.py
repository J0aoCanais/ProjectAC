"""
Partição treino / validação / teste.

- Split estratificado 60/20/20 (classes desequilibradas: 60/25/15).
- Gerar N partições com seeds diferentes para as repetições.

Papel de cada conjunto:
- treino:    ajustar os modelos (e o scaler, PCA, LDA, seleção de features);
- validação: escolher hiperparâmetros e variantes do pipeline;
- teste:     medir o desempenho final (usado só no fim).

Uso:
    from src.partitioning import split_data, repeated_splits

    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y, seed=0)

    for seed, (X_train, X_val, X_test, y_train, y_val, y_test) in repeated_splits(X, y, n_repeats=10):
        ...
"""

import sys
from pathlib import Path

from sklearn.model_selection import train_test_split

# Tem de vir ANTES do "from src.data_loading import ...".
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_loading import load_data

VAL_SIZE = 0.2
TEST_SIZE = 0.2
N_REPEATS = 10


def split_data(X, y, seed=0, val_size=VAL_SIZE, test_size=TEST_SIZE):
    """Divide (X, y) em treino / validação / teste, de forma estratificada.

    Com os valores por defeito: 60% treino, 20% validação, 20% teste.
    A mesma seed dá sempre a mesma partição.
    """
    # 1.º corte: separar o teste
    X_rest, X_test, y_rest, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed
    )
    # 2.º corte: separar a validação do que sobrou.
    # 0.2 do total = 0.25 dos 80% que sobraram.
    val_fraction = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_rest, y_rest, test_size=val_fraction, stratify=y_rest, random_state=seed
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def repeated_splits(X, y, n_repeats=N_REPEATS, val_size=VAL_SIZE, test_size=TEST_SIZE):
    """Gera n_repeats partições diferentes, com seeds 0, 1, ..., n_repeats-1.

    Devolve (seed, partição) em cada iteração, para se saber de que seed veio cada resultado.
    """
    for seed in range(n_repeats):
        yield seed, split_data(X, y, seed=seed, val_size=val_size, test_size=test_size)

if __name__ == "__main__":
    X, y = load_data()
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y, seed=0)

    print("Tamanhos:")
    for name, part in [("treino:", y_train), ("validação:", y_val), ("teste:", y_test)]:
        print(name, len(part), "pacientes")

    print("\nProporção de cada classe (0=Low, 1=Moderate, 2=High):")
    for name, part in [("total:", y), ("treino:", y_train), ("validação:", y_val), ("teste:", y_test)]:
        fracoes = part.value_counts(normalize=True)   # fração de cada classe 
        fracoes = fracoes.sort_index()                 # ordenar pelas classes 0, 1, 2
        percentagens = (100 * fracoes).round(1)        # passar a % com 1 casa decimal
        print(name, percentagens.tolist())             # tolist() = imprimir numa só linha

    # Nenhum paciente pode estar em dois conjuntos ao mesmo tempo
    pacientes_treino = set(X_train.index)
    pacientes_val = set(X_val.index)
    pacientes_teste = set(X_test.index)

    # & = pacientes que estão nos dois conjuntos ao mesmo tempo (tem de dar vazio)
    em_comum = (pacientes_treino & pacientes_val) | (pacientes_treino & pacientes_teste) | (pacientes_val & pacientes_teste)
    print("\nConjuntos sem pacientes em comum:", len(em_comum) == 0)

    # | = juntar os três conjuntos (tem de dar os 15 000 pacientes)
    todos = pacientes_treino | pacientes_val | pacientes_teste
    print("Todos os pacientes usados:", len(todos) == len(X))

    # Seeds diferentes dão partições diferentes
    test_sets = []
    for seed, split in repeated_splits(X, y, n_repeats=3):
        X_test_seed = split[2]                      # split = (X_train, X_val, X_test, y_train, y_val, y_test)
        pacientes_teste = set(X_test_seed.index)    # quais os pacientes que ficaram no teste
        test_sets.append(pacientes_teste)
    print("Seeds 0 e 1 dão testes diferentes:", test_sets[0] != test_sets[1])
