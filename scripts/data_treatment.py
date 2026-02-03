import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import typing as tp

def normalize_matrix(matrix: np.array) -> tuple[np.array]:
    """
    Resta el promedio y divide cada fila de un array en tre su desviavión estándar,
    devuelve el array transfomado
    """
    normalized = matrix.copy()
    means = np.zeros(matrix.shape[0])
    stds = means.copy()
    for stock in range(matrix.shape[0]):
        means[stock] = matrix[stock].mean()
        stds[stock]= matrix[stock].std()
        normalized[stock] = (matrix[stock] - means[stock])/stds[stock]
        
    return (normalized, means, stds)

def nreturns(s: pd.Series) -> pd.Series:
  """
  Toma una serie de tiempo y devuelve una serie con los
  rendimientos normales
  """
  S = s.values.astype(np.float32)
  rendimientos = np.zeros(len(S))
  for i in range(1, len(S)):
    rendimientos[i] = (S[i] - S[i-1])/S[i-1]
  nombre_base = s.name if s.name is not None else "sin_nombre"
  return pd.Series(rendimientos[1:], index = s.index[1:], name = nombre_base)# + "_nr")

def logreturns(S: pd.Series) -> pd.Series:
  """
Toma una serie de tiempo "S" y devuelve una serie con los rendimientos
logarítmicos
  """
  valores = S.values.astype(np.float32)
  logret = np.zeros(len(valores))
  for i in range(1, len(valores)):
      logret[i] = np.log(valores[i]/valores[i-1])
  nombre_base = S.name if S.name is not None else "sin_nombre"
  return pd.Series(logret[1:], index = S.index[1:], name = nombre_base) #+ "_lr")

def minmax(s: pd.Series, feature_range = (0, 1)) -> pd.Series:
  """
  Toma una serie de tiempo y la devuelve  normalizada usando el método MinMaxScaler
  """
  scaler = MinMaxScaler(feature_range = feature_range)
  scaled = scaler.fit_transform(s.values.reshape(-1, 1))
  nombre_base = s.name if s.name is not None else "sin_nombre"
  return pd.Series(scaled.flatten(), index = s.index, name = nombre_base) #+ "_mm")

def invertir_escala(arreglo: np.array, extremos: list[float] = [0, 1]) -> np.array:
   """
   Esta función está pensada para invertir la transformación que hace MinMaxScaler, 
   pues en los notebooks no tenemos acceso al escalador para hacer scaler.inverse_transfor()
   hacer esta función me pareció la mejor opciíon para deshacer la escala en las predicciones 
   cuando sea necesario, sin cambiar demasiado código.

   PARÁMETROS
    - arreglo: El arreglo que vamos a reescalar
    - extremos: Lista de extremos para reescalar, en la forma [mínimo, máximo]
   """
   minimo = extremos[0]
   maximo = extremos[1]
   invertido = (maximo-minimo)*arreglo + minimo 
   return invertido
   
def scaler(train_data , test_data, feature_range:tuple  = (0, 1)):

  scaler = MinMaxScaler(feature_range= feature_range)
  scaled_train = scaler.fit_transform(train_data.reshape(-1, 1)).flatten()
  scaled_test = scaler.transform(test_data.reshape(-1, 1)).flatten()
  return (scaled_train, scaled_test)

def full_scaler(data: pd.Series, separate: bool = False, pct: float = 0.9, feature_range:tuple  = (0, 1)):
  """
  Toma una serie de tiempo, la divide y escala la primera parte con MinMaxScaler, 
  usa el mismo escalador para la segunda parte.
  
  PARÁMETROS: 
  data: La serie de tiempo en cuestió

  separate: Si False (por defecto) devuelve una serie con la longitud original en una
  pandas.Series, si True, devuelve ambas partes por separado en una tupla de dos numpy.array.

  pct: Porcentaje de la serie que representa la primera parte.

  feature_range: Rango entre el que se escala la primera parte.
  """
  train_len = int(pct*len(data))
  train_data = data.iloc[:train_len].values
  test_data = data.iloc[train_len:].values

  scaler = MinMaxScaler(feature_range= feature_range)
  scaled_train = scaler.fit_transform(train_data.reshape(-1, 1)).flatten()
  scaled_test = scaler.transform(test_data.reshape(-1, 1)).flatten()

  scaled_data = pd.Series(np.concatenate((scaled_train, scaled_test)), name = data.name, index = data.index)

  return (scaled_train, scaled_test) if separate else scaled_data

def train_test(data: np.ndarray, p: float, validation:bool = False) -> tp.Tuple[np.ndarray, np.ndarray]:
    """
    Toma un conjunto de datos (data) y un parámetro (p)  entre 0 y 1.
    Divide los datos, tomando el 100p% de los datos para
    entrenamiento y el resto para prueba.
    Devuelve una tupla con dos arrays, (train y test).
    Si validation is True, toma del conjunto de entrenamiento una
    cantidad de datos igual a la longitud del conjunto de prueba para validación.
    Devuelve train, val y test
    """
    train = data[:int(len(data)*p)] #datos desde el 0 hasta el (100p)%
    test = data[int(len(data)*p):] #resto de los datos
    if validation:
       total_train_len = len(train)
       len_test = len(test)
       train_len = total_train_len-len_test
       train, val = train[:train_len], train[train_len:]
    return (train, val, test) if validation else (train, test)

def split_sequence(sequence: np.ndarray, n_steps: int) -> tp.Tuple[np.ndarray, np.ndarray]:
    """
    Divide un array de datos en subsecuencias de tamaño n_steps.
    Devuelve un array con las subsecuencias y otro con los  datos siguientes de cada subsecuencia en la original.
    """
    X, y = list(), list() #define listas vacías
    for i in range(len(sequence) - n_steps):
         # find the end of this pattern
        end_ix = i + n_steps
        # check if we are beyond the sequence
        #el ciclo for se rompe cuando el índice final de la i-ésima
        #subsecuencia es igual o más grande que el índice final de la sec. original
        if end_ix >= len(sequence):
            break
        # gather input and output parts of the pattern
        seq_x, seq_y = sequence[i:end_ix], sequence[end_ix]
        X.append(seq_x)
        y.append(seq_y)
    return(np.array(X), np.array(y))

def train_test(data: np.ndarray, p: float, validation:bool = False) -> tp.Tuple[np.ndarray, np.ndarray]:
    """
    Toma un conjunto de datos (data) y un parámetro (p)  entre 0 y 1.
    Divide los datos, tomando el 100p% de los datos para
    entrenamiento y el resto para prueba.
    Devuelve una tupla con dos arrays, (train y test).
    Si validation is True, toma del conjunto de entrenamiento una
    cantidad de datos igual a la longitud del conjunto de prueba para validación.
    Devuelve train, val y test
    """
    train = data[:int(len(data)*p)] #datos desde el 0 hasta el (100p)%
    test = data[int(len(data)*p):] #resto de los datos
    if validation:
       total_train_len = len(train)
       len_test = len(test)
       train_len = total_train_len-len_test
       train, val = train[:train_len], train[train_len:]
    return (train, val, test) if validation else (train, test)