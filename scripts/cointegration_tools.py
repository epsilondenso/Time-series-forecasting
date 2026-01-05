import pandas as pd
import numpy as np
from statsmodels.tsa.stattools import adfuller
import statsmodels.api as sm
from statsmodels.tsa.stattools import coint #ENGLE-GRANGER
from statsmodels.tsa.vector_ar.vecm import coint_johansen


#-----------------#
#--COINTEGRACIÓN--#
#-----------------#

def is_stationary(series: pd.Series) -> bool:
    """
    Aplica el test de Dickey-Fuller aumentado para determinar si una serie es estacionaria.
    Retorna True si la serie es estacionaria y False en caso contrario.
    """
    result = adfuller(series)[1]
    return True if result < 0.05 else False

def is_I1(serie: pd.Series) -> bool:
  """
  Determina si una serie de tiempo es I(1) o no.
  Retorna True si la serie es I(1)y False en caso contrario.
  Requiere:
  from statsmodels.tsa.stattools import adfuller
  """
  precios = is_stationary(serie)
  diferencia = is_stationary(serie.diff().dropna())
  
  return True if not precios and diferencia else False 

def are_cointegrated(series1: pd.Series, series2: pd.Series) -> bool:
    """
   Aplica el test de Engle-Granger para determinar si dos series son cointegradas.
   Retorna True si las series son cointegradas y False en caso contrario.
   Requiere:
   from statsmodels.tsa.stattools import coint
    """
    pvalue= coint(series1, series2)[1]
    return  pvalue < 0.05

def EG_comb_lin(xt: pd.Series, yt: pd.Series, intercept: bool = True) ->  pd.Series:

  """
  Toma dos series de tiempo y devuelve
  la combinación lineal estacionaria (si la hay según el test EG).
  de la forma e_t = yt-(alpha + beta*xt)
  Requiere:

  """
  if not are_cointegrated(xt, yt):
    print("Las series no están cointegradas en ese sentido")
    return None
  else:
    x_const = sm.add_constant(xt) if intercept else xt  #De statsmodels.api (sm)

    # Hacemos la regresión: y = alpha + beta * x + errorb
    model = sm.OLS(yt, x_const)
    results = model.fit()
    if intercept:
      alpha = results.params.iloc[0]
      beta  = results.params.iloc[1]
    else:
      alpha = 0
      beta  = results.params.iloc[0]

    # Obtenemos los residuos = combinación lineal estacionaria
    cl = results.resid
    #alpha, beta  = np.round(results.params.iloc[0],2), np.round(results.params.iloc[1],2) #(alpha, beta)
    #cl_t = pd.Series(yt.values - ( alpha + beta*xt.values), index = mt.yt.index)

    return np.round(alpha,2), np.round(beta, 2), cl
  
def are_johansen_coint(par_series: pd.DataFrame, det_order: int = 0, k_ar_diff: int = 1):
    """
    Toma un par de series de tiempo y realiza el test de cointegración de Johansen.
    Devuelve:
    - True si están cointegradas (Valor crítico al 95%), False si no
    - El número de relaciones de cointegración
    - El resultado del test (Coeficientes, estadísticos de traza, etc.)
    """

    result = coint_johansen(par_series, det_order=det_order, k_ar_diff=k_ar_diff)
    estadisticos_traza = result.lr1
    crit_val_95 = result.cvt[:, 1]
    coint_relations = 0
    for i in range(len(estadisticos_traza)):
        if estadisticos_traza[i] > crit_val_95[i]:
            coint_relations += 1
    return coint_relations > 0, coint_relations, result