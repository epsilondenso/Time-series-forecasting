import numpy as np
from typing import Callable
from sklearn.metrics import mean_squared_error
from . import utils
from itertools import combinations
from . import train_test_val as ttv

dict_parejas = {f"{utils.nombres[i]} y {utils.nombres[j]}": (i, j)
                for i, j in combinations(range(len(utils.nombres)), 2)}


def make_bivariate_x_sequence(x_0: np.array, x_1:np.array) -> np.array:
    """
    Toma dos secuencias preparadas para los modelos univariados 
    y devuelve un array con el input de un modelo multivariado
    """
    n_samples = x_0.shape[0]
    n_steps = x_0.shape[1]
    n_features = 2*x_0.shape[2]
    bivariate = np.zeros((n_samples, n_steps, n_features))
    for i in range(n_samples):
        bivariate[i] = np.hstack([x_0[i], x_1[i]])
    return bivariate.astype(x_0.dtype)

def make_bivariate_y_sequence(y_0:np.array, y_1:np.array) -> np.array:
    return np.vstack([y_0.T, y_1.T]).T

def convert_to_matrix(lista_paramtros: list):
    def sucesion(x_0: int, A: int, n: int):
        return x_0 + A*n - ((n)*(n+1)//2)
    matrix = np.zeros((10, 10))
    for i in range(9):
        matrix[i][i+1:] = np.array(lista_paramtros[sucesion(0, 10, i):sucesion(8, 9, i)+1])
    return matrix

def tipo_pareja(index_pareja: tuple) -> str:

    if index_pareja[0] < 5 and index_pareja[1] < 5:

        tipo = "índices bursatiles"
    elif index_pareja[0] >= 5 and index_pareja[1] >= 5:

        tipo = "Criptomonedas"
    else:
        tipo = "Mixta"
    return tipo 

def get_rows_columns(list_of_tuples_with_indices: list[tuple]) -> tuple[list[int]]:

    """
    Toma una lista de tuplas (i, j) y devuelve una lista con todas las i y otra con todas 
    las j.
    """

    row_index = [i[0] for i in list_of_tuples_with_indices]
    column_index = [i[1] for i in list_of_tuples_with_indices]
    
    return (row_index, column_index)

def get_vec_error(biv_y_true: np.array, biv_y_pred: np.array, 
                      err_func: Callable = mean_squared_error) -> np.array:

    """
    Función pensada para calcular el error vectorial entre y_true & y_pred en los
    modelos bivariados
    """
    vec_error = np.zeros(biv_y_true.shape[1])

    for i in range(biv_y_true.shape[1]):
        vec_error[i] = err_func(biv_y_true[:, i], biv_y_pred[:, i])
    return vec_error


parejas_ib = []
parejas_cripto = []
parejas_mixtas = []
for pareja in dict_parejas:
    index_pareja = dict_parejas[pareja]
    tipo = tipo_pareja(index_pareja)
    if tipo == "índices bursatiles":
        parejas_ib.append(index_pareja)
    elif tipo == "Criptomonedas":
        parejas_cripto.append(index_pareja)
    else:
        parejas_mixtas.append(index_pareja)


