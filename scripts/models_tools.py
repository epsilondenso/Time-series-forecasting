import numpy as np
import pandas as pd
from keras.models import Sequential
from keras.layers import Input
from keras.layers import LSTM
from keras.layers import Dense
from keras.layers import Dropout
from sklearn.metrics import mean_squared_error
import random
import os
import tensorflow as tf
from . import time_series as ts
from . import data_treatment as datat
from keras.models import Model
SEED = 42

# Semillas globales
os.environ['PYTHONHASHSEED'] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

n_steps = 5
n_features = 1

def create_model(n_steps:int = 5, n_features:int = 0, n_outputs:int = 1,  activation:str = "relu", seed:int = 42):
  os.environ['PYTHONHASHSEED'] = str(seed)
  random.seed(seed)
  np.random.seed(seed)
  tf.random.set_seed(seed)

  model = Sequential()
  #el modelo secuencial es util para una pila de capas simples, donde cada una tiene
  #solo un tensor de entrada y uno de salida

  #Input layer
  model.add(Input(shape=(n_steps, n_features)))
  #Hidden layer 1
  model.add(LSTM(64, activation=activation, return_sequences=True))
  #model.add(LSTM(64, activation='relu', return_sequences=True, input_shape=(n_steps, n_features)))
  #Hidden layer 2
  #model.add(Dropout(0.2))
  #Hidden layer 3
  model.add(LSTM(64, activation=activation))
  #Hidden layer 4
  model.add(Dropout(0.1))
  #Hidden layer 5
  model.add(Dense(32,activation=activation)) #para hacer una transción suave, transformación no-lineal para capturar más fluctuaciones
  #model.add(Dense(4,activation='relu'))
  #model.add(Dense(4,activation='relu'))
  #Output layer
  model.add(Dense(n_outputs))
  model.compile(optimizer='adam', loss='mse')
  return model

def get_train_test_TimeSeries(listed_TimeSeries:list[ts.TimeSeries], listed_colors:list[str], pct: float = 0.9):
  """
  Toma una lista de objetos ts.TimeSeries y hace todo el tratamiento (incluido el escalado)
  para obtener tres listas de objetos del mismo tipo, una con las TimeSeries de entrenamiento, otra con las de validación y otra con las de prueba.
  PARÁMETROS:
  - listed_TimeSeries: La lista con las TimeSeries a tratar
  - listed_colors: Los colores que se asignarán a cada TimeSeries, debe tener la misma longitud que listed_TimeSeries
  - pct: El porcentaje de datos que se utilizarán para entrenamiento, el resto se utilizará para prueba
  """
  len_train = int(len(listed_TimeSeries[0].data.values)*pct)
  len_test = len(listed_TimeSeries[0].data.values)-len_train
  len_train = len_train - len_test
  train_time_series = []
  val_time_series = []
  test_time_series = []
  minmaxes = []
  for i in range(len(listed_TimeSeries)):
    trains, val, test = datat.train_test(listed_TimeSeries[i].data.values, pct, validation=True)
    
    train, test = datat.scaler(trains, test)
    trains, val = datat.scaler(trains, val)

    train_time_series.append(ts.TimeSeries(pd.Series(train, index = ts.ref_time_series.data.index[:len_train]),
                                  listed_TimeSeries[i].name+"_trn", color = listed_colors[i]))

    val_time_series.append(ts.TimeSeries(pd.Series(val, index = ts.ref_time_series.data.index[len_train:-len_test]),
                                         listed_TimeSeries[i].name+"_val", color = listed_colors[i]))

    test_time_series.append(ts.TimeSeries(pd.Series(test, index = ts.ref_time_series.data.index[len_train+len_test:]),
                                        listed_TimeSeries[i].name+"_tst", color = listed_colors[i]))
  return (train_time_series, val_time_series, test_time_series)

def get_xy_sequences(listed_TimeSeries: list[ts.TimeSeries], n_steps: int = n_steps, n_features: int = n_features, split_func = datat.split_sequence):
  """
  Ejemplo de uso: si serie.values = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]) entonces
  x_sequence = np.array([[1,2,3,4,5], [2, 3, 4, 5, 6], [3, 4, 5, 6, 7], [4,5,6,7,8], [5,6,7,8,9]])
  y_sequence = np.array([6, 7, 8, 9, 10])
  Esta función toma una lista de objetos ts.TimeSeries y devuelve dos listas de numpy arrays, una con las x_sequences de cada item
  y otra con las y_sequences.
  """
  x_sequences = []
  y_sequences = []

  i = 0
  x_sequences = []
  y_sequences = []
  for time_series in listed_TimeSeries:
    #SPLIT
    x_and_y = split_func(time_series.data.values.astype(np.float32), n_steps)
    x_sequences.append(x_and_y[0])
    y_sequences.append(x_and_y[1])
    x_sequences[i] = x_sequences[i].reshape((x_sequences[i].shape[0], x_sequences[i].shape[1], n_features))
    i+=1
  return x_sequences, y_sequences

def create_train_models(x_sequences: list[np.ndarray], y_sequences: list[np.ndarray],
                        x_val: list[np.ndarray], y_val:list[np.ndarray], seed: int, n_steps:int = 5,
                        n_features:int = 1, n_outputs:int = 1, activation:str = "relu", **kwargs):
  """
  Crea y entrena len(x_sequences) modelos con create_model()
  Devuelve una lsita de modelos y otra con los historiales de entrenamiento.
  """
  models = []
  train_historys = []
  total_train_len = len(x_sequences[0])

  for i in range(len(x_sequences)):
    model_seed = seed + i  # o usar una lista predefinida de semillas si prefieres
    random.seed(model_seed)
    np.random.seed(model_seed)
    tf.random.set_seed(model_seed)
    nikkei_model = create_model(n_steps = n_steps, n_features = n_features, n_outputs = n_outputs,
                                activation = activation, seed = model_seed)
    nikkei_history = nikkei_model.fit(x_sequences[i], y_sequences[i],
                                      validation_data= (x_val[i], y_val[i]), **kwargs)
    models.append(nikkei_model)
    train_historys.append(nikkei_history)
  return models, train_historys

def get_the_train_curves(listed_models: list, listed_train_data: list[ts.TimeSeries], listed_x_sequences:list[np.ndarray], colores: list[str]):
  """
  Toma una lista de objetos ts.TimeSeries y hace predicciones sobre ellas con model.predict()
  Devuelve una lista de objetos ts.TimeSeries con las predicciones.
  PARÁMETROS:
  - listed_models: Una lista con los modelos que se usarán para hacer las predicciones.
  - listed_train_data: Una lista con los datos de entrenamiento que se usarán para hacer las predicciones, solo toma el nombre
    y los índices de cada ítem para asignarlos a las predicciones.
  - listed_x_sequences: Una lista con las secuencias de entrenamiento que se usarán para hacer las predicciones.
  - colores: Una lista con los colores que se usarán para las predicciones.
  """
  train_predictions = []
  for i in range(len(listed_models)):
    train_predict = listed_models[i].predict(listed_x_sequences[i], verbose=0).flatten()
    train_predictions.append(ts.TimeSeries(pd.Series(train_predict, index = listed_train_data[i].data.index[5:]), listed_train_data[i].name+"_modelo", color =colores[i]))
  return train_predictions

def get_the_errors(listed_real_data: list[np.ndarray], listed_predictions: list[np.ndarray], **kwargs)->pd.DataFrame:
  """
  Toma dos listas de objetos td.TimeSeries y encuantra la MSE entre items.
  Devuelve un dataframe con las MSEs.
  """
  training_mse = []
  for i in range(len(listed_predictions)):
    training_mse.append(mean_squared_error(listed_real_data[i], listed_predictions[i]))
  return pd.DataFrame(training_mse, **kwargs )

def recursive_predictions(model: Model, input_sequence: np.array) -> np.array:
    
    """
    Toma un modelo y lo usa para hacer predicciones de la forma:
    Pred_t = f(Pred_{t-1}, Pred_{t-2}, ... , Pred_{t-n_steps})
    La primera predicción se basa en los primeros n_steps elementos de input_sequence,
    la segunda en [input_sequence[1], .., input_sequence[n_steps-2], pred_0], hasta que eventualmente 
    la predicción actual se hace solo sobre predicciones pasadas, la cantidad de predicciones es igual a 
    input_sequence.shape[0]
    """
    
    predictions = []
    current_input = input_sequence.copy()    
    n_predictions = current_input.shape[0]
    n_steps = current_input.shape[1]
    for _ in range(n_predictions):
        pred = model.predict(current_input[0].reshape(1, n_steps, 1), verbose=0)
        predictions.append(pred[0, 0])
        current_input = np.roll(current_input, -1)
        current_input[-1] = pred
    return np.array(predictions) 