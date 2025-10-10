# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd
#import matplotlib.pyplot as plt
#import seaborn as sns
from statsmodels.tsa.stattools import adfuller
import statsmodels.api as sm
from statsmodels.tsa.stattools import coint # ENGLE-GRANGER
from sklearn.preprocessing import MinMaxScaler

import tesis_funciones_v5_1 as mt

from statsmodels.tsa.vector_ar.vecm import coint_johansen

Precios = mt.Precios.T
Minmax = mt.Minmax.T

colores = mt.colores
COLORES = {}
for serie, color in zip(mt.Precios.index, colores):
    COLORES[serie] = color

listed_minmax = [mt.TimeSeries(ts.minmax(), ts.name, ts.color) for ts in mt.precios_time_series]

for s in Minmax.columns:
    if not mt.is_I1(Minmax[s].iloc[:]):
        Minmax.drop(s, axis=1, inplace=True)

def set_cl_name(name_1: str, name_2: str, slope: float, intercept: float):
    slope, intercept = -slope, -intercept
    slope_sign = "+" if slope >= 0 else ""
    intercept_sign = "+" if intercept >= 0 else ""
    return name_1 + slope_sign + str(round(slope, 3)) + "*" + name_2 + intercept_sign + str(round(intercept, 3))

linear_combinations = []
eg_coeficientes = []
eg_constant_terms = []
linear_combinations_names = []
linear_combinations_nicknames = []
for s1 in Minmax.columns:
    for s2 in Minmax.columns:
        if s1 != s2:
            if mt.are_cointegrated(Minmax[s1], Minmax[s2]):
                alpha, beta, cl = mt.EG_comb_lin(Minmax[s1], Minmax[s2], intercept=False)
                name = set_cl_name(s2, s1, beta, alpha)[:-2]
                linear_combinations.append(cl)
                eg_coeficientes.append(beta)
                eg_constant_terms.append(alpha)
                linear_combinations_names.append(name)
                linear_combinations_nicknames.append([s1, s2])

for s in range(len(linear_combinations)):
    linear_combinations[s].name = linear_combinations_names[s]

linear_combinations = pd.DataFrame(linear_combinations, index=[linear_combinations_names])

lc_colores_12 = ["#03033c","#4a0100","#7c0ace","#b200c2","#310ba9","#ffb400",
                 "#ce4e4e","#56d04b","#7bb1ee","#852062","#f6735b","#1e6c92"]
lin_comb_timeseries = []
for i in range(len(linear_combinations)):
    lin_comb_timeseries.append(mt.TimeSeries(linear_combinations.iloc[i], name=linear_combinations.index[i][0], color=lc_colores_12[i]))

dict_minmax = {}
for i in range(9):
    dict_minmax[mt.nombres[i]] = listed_minmax[i]

def are_johansen_coint(par_series: pd.DataFrame, print_nrel: bool = False, det_order: int = 0, k_ar_diff: int = 1):
    result = coint_johansen(par_series, det_order=det_order, k_ar_diff=k_ar_diff)
    estadisticos_traza = result.lr1
    crit_val_95 = result.cvt[:, 1]
    coint_relations = 0
    for i in range(len(estadisticos_traza)):
        if estadisticos_traza[i] > crit_val_95[i]:
            coint_relations += 1
    return coint_relations > 0, coint_relations, result

parejas_vistas = []
resultados = []
num_relaciones = []
for columna_1 in Minmax.columns:
    for columna_2 in Minmax.columns:
        if columna_1 != columna_2:
            are_coint12, n_relations, result = are_johansen_coint(Minmax[[columna_1, columna_2]], print_nrel=False)
            if are_coint12 and [columna_1, columna_2] not in parejas_vistas:
                resultados.append(result)
                num_relaciones.append(n_relations)
                parejas_vistas.append([columna_1, columna_2])

parejas_jcoint = parejas_vistas

coeficientes = [np.round(resultado.evec[:, :1] / resultado.evec[0, :1], 2) for resultado in resultados]

nombres_jcoint = [parejas_jcoint[i][0] + str(np.round(coeficientes[i][1][0], 3)) + "*" + parejas_jcoint[i][1] for i in range(24)]

def get_lin_comb(parejas_coint: list[str], coeficients_jtest, adftest: bool = False):
    lin_comb = Minmax[parejas_coint] @ coeficients_jtest
    return lin_comb

j_lin_comb = []
for i in range(len(parejas_vistas)):
    j_lin_comb.append(get_lin_comb(
        parejas_coint=parejas_vistas[i],
        coeficients_jtest=resultados[i].evec[:, :1] / resultados[i].evec[0, :1],
        adftest=True))

j_colores = ['#3e5f9a', '#f2a134', '#1bd2c6', '#b33f7f', '#5cda3e', '#7f99b2',
 '#214e8a', '#7f00ff', '#e34234', '#1abc9c', '#34495e', '#76ee00', '#3e5f9a', '#f2a134', '#1bd2c6', '#b33f7f', '#5cda3e', '#7f99b2',
 '#214e8a', '#7f00ff', '#e34234', '#1abc9c', '#34495e', '#76ee00' ]
j_lin_comb_timeseries = [mt.TimeSeries(j_lin_comb[i], nombres_jcoint[i], j_colores[i]) for i in range(24)]

pearson = np.corrcoef(mt.N_returns)
distance = mt.DCC_matrix(mt.N_returns.to_numpy())
name_num = {mt.nombres[i]: i for i in range(len(mt.nombres))}

pearson_jcoint = [pearson[name_num[parejas_jcoint[i][0]], name_num[parejas_jcoint[i][1]]] for i in range(12)]
distance_jcoint = [distance[name_num[parejas_jcoint[i][0]], name_num[parejas_jcoint[i][1]]] for i in range(12)]

johansen_corr_coeficients = pd.DataFrame(
    np.array([pearson_jcoint, distance_jcoint]).T,
    index=nombres_jcoint[:12],
    columns=["PCC", "DCC"]
)

dict_compartidas = {}
dict_eg = {linear_combinations_names[i]: i for i in range(len(linear_combinations_names))}
dict_j = {pareja[0] + "+" + pareja[1]: i for i, pareja in enumerate(parejas_vistas)}
for (i, pareja) in enumerate(linear_combinations_nicknames):
    if pareja in parejas_vistas:
        orden_1 = pareja[0] + "+" + pareja[1]
        orden_2 = pareja[1] + "+" + pareja[0]
        clave = orden_2
        dict_compartidas[linear_combinations_names[i]] = (dict_eg[linear_combinations_names[i]], dict_j[clave])

for indices in dict_compartidas.values():
    lin_comb_timeseries[indices[0]].name = lin_comb_timeseries[indices[0]].name + "(EG)"

result = coint_johansen(Minmax, det_order=0, k_ar_diff=1)

nine_coeficients_df = pd.DataFrame(result.evec[:, :2], index=Minmax.columns, columns=['CL_1', 'CL_2'])
nine_coeficients_df = np.round(nine_coeficients_df / nine_coeficients_df.iloc[0, 0:2], 2)

full_linear_combinations = Minmax @ nine_coeficients_df

for i in range(0, 2):
    cl = full_linear_combinations.iloc[:, i]
    p = adfuller(cl)[1]

diferencia_1 = full_linear_combinations.loc[:, "CL_1"].diff()
diferencia_2 = full_linear_combinations.loc[:, "CL_2"].diff()
Dates = []
for i in range(len(diferencia_1)):
    if np.sign(diferencia_1.iloc[i]) != np.sign(diferencia_2.iloc[i]):
        Dates.append(diferencia_1.index[i])

dict_flc_colors = {"CL_1": "#7a04eb", "CL_2": "#7fff00"}
full_lin_comb_timeseries = [mt.TimeSeries(full_linear_combinations[cl], name=cl,
                            color=dict_flc_colors[cl]) for cl in full_linear_combinations.columns]
