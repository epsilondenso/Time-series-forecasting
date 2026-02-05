import numpy as np
import pandas as pd
from itertools import combinations
from . import utils
from . import train_test_val as ttv
from .biv_models_tools import *
from . import paths as pths
from . import correlation_tools as cort 

dict_parejas = {f"{utils.nombres[i]} y {utils.nombres[j]}": (i, j)
                for i, j in combinations(range(len(utils.nombres)), 2)}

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

train_x, train_y = ttv.train_x_sequences, ttv.train_y_sequences
val_x, val_y = ttv.val_x_sequences, ttv.val_y_sequences
test_x, test_y = ttv.test_x_sequences, ttv.test_y_sequences

biv_x_train, biv_y_train = [], []
biv_x_val, biv_y_val = [], []
biv_x_test, biv_y_test = [], []

for pareja in dict_parejas:

    index_pareja = dict_parejas[pareja]

    biv_x_train.append(make_bivariate_x_sequence(train_x[index_pareja[0]], train_x[index_pareja[1]]))
    biv_y_train.append(make_bivariate_y_sequence(train_y[index_pareja[0]], train_y[index_pareja[1]]))

    biv_x_val.append(make_bivariate_x_sequence(val_x[index_pareja[0]], val_x[index_pareja[1]]))
    biv_y_val.append(make_bivariate_y_sequence(val_y[index_pareja[0]], val_y[index_pareja[1]]))

    biv_x_test.append(make_bivariate_x_sequence(test_x[index_pareja[0]], test_x[index_pareja[1]]))
    biv_y_test.append(make_bivariate_y_sequence(test_y[index_pareja[0]], test_y[index_pareja[1]]))

#Leemos el csv con los rendimientos, tomamos solo el periodo de entrenamiento
returns_path = pths.CLEAN_DATA_DIR / "nreturns.csv"
returns_trn_period = pd.read_csv(returns_path).iloc[:, 1:ttv.len_train]

#Calculamos las matrices de correlación usando solo el periodo de entrenamiento
pcc_trn_period = cort.PCC_matrix(returns_trn_period.to_numpy())
pcc_ib = pcc_trn_period[get_rows_columns(parejas_ib)[0], get_rows_columns(parejas_ib)[1]]
pcc_cripto = pcc_trn_period[get_rows_columns(parejas_cripto)[0], get_rows_columns(parejas_cripto)[1]]
pcc_mixto = pcc_trn_period[get_rows_columns(parejas_mixtas)[0], get_rows_columns(parejas_mixtas)[1]]


dcc_trn_period = cort.DCC_matrix(returns_trn_period.to_numpy())
dcc_ib = dcc_trn_period[get_rows_columns(parejas_ib)[0], get_rows_columns(parejas_ib)[1]]
dcc_cripto = dcc_trn_period[get_rows_columns(parejas_cripto)[0], get_rows_columns(parejas_cripto)[1]]
dcc_mixto = dcc_trn_period[get_rows_columns(parejas_mixtas)[0], get_rows_columns(parejas_mixtas)[1]]