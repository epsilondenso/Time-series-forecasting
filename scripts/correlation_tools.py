import numpy as np
import pandas as pd
import dcor 

def DCC_matrix(M: np.array, Round = 2, **kwargs) -> np.array:
  """
  Toma una matriz con N renglones, devuelve una matriz
  NxN con los DCC (Distance Correlation Coeficient)
  entre cada una de las N series
  """
  N = M.shape[0]
  DCC_m = np.zeros((N,N))
  for i in range(0, N, 1):
    for j in range(0, N, 1):
      DCC_m[i,j] = dcor.distance_correlation(M[i][0:], M[j][0:], **kwargs)

  return np.round(DCC_m, Round)

def PCC_matrix(M: np.array, Round = 2, **kwargs) -> np.array:
   """
   Devuelde una matriz con los PCC redondeados(Perason Correlation Coeficient)
   entre las series de tiempo contenidas en M.
   """
   return np.round(np.corrcoef(M, **kwargs), 2)

def split_epochs(M: np.array, dt: int) -> np.array:
  """
  Toma una matriz NxT y la divide en submatrices Nxdt
  Devuelve int(t/dt) submatrices Nxdt y la matriz residual
  (si la hay)
  """
  N, t = M.shape
  n = int(t/dt)
  residuo = t - int(n*dt)
  Epocas = np.zeros((n, N, dt))
  for i in range(n):
    Epocas[i] = M[:, i*dt:(i+1)*dt]
  
  E_res = M[:, -residuo:]
  return Epocas, E_res

def split_epochs_df(M: pd.DataFrame, dt: int):
    
    """
    Toma un DataFrame con forma NxT (filas = N, columnas = T) 
    y lo divide en sub-DataFrames Nxdt.
    Devuelve una lista de n = int(T/dt) sub-DataFrames 
    y el DataFrame residual (si lo hay).
    """
    N, T = M.shape
    n = T // dt
    residuo = T - n * dt

    Epocas = []
    for i in range(n):
        sub_df = M.iloc[:, i*dt:(i+1)*dt]
        Epocas.append(sub_df)

    E_res = M.iloc[:, -residuo:] if residuo > 0 else pd.DataFrame()

    return Epocas, E_res