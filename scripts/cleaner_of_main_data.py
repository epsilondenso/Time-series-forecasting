from . import time_series as times
import pandas as pd
import numpy as np
from . import paths 



#------------------------------------------------#
#--TRATAMOS LOS DATOS Y GUARDAMOS EN DATAFRAMES--#
#------------------------------------------------#

start_date = '2017-11-09'
end_date = '2025-02-07'


rutas = ["Nikkei-2014-2025.csv", "SP500-2014-2025.csv", "DAX40-2014-2025.csv", "FTSE250-2014-2025.csv",
         "MEX-2014-2025.csv", "BTC-2014-2025.csv", "ETH-2014-2025.csv", "XRP-2014-2025.csv",
         "Doge-2014-2025.csv", "Tether-2014-2025.csv"]

rutas = [paths.RAW_DATA_DIR / ruta for ruta in rutas]

nombres = ["Nikkei225", "SP500", "DAX40", "FTSE250", "IPCMEX", "BTC", "ETH", "XRP", "DOGE", "USDT"]

colores = ['cyan', 'blue', 'teal', 'purple', 'royalblue', 'red', 'orangered', 'gold',  'crimson', 'darkorange']

precios_time_series = []

for i in range(len(rutas)):
  data = pd.read_csv(rutas[i]).iloc[0, 1:]
  ts = times.TimeSeries(data, nombres[i], colores[i])
  ts.data = ts.quitar_findes()
  ts.data = ts.cut(start_date, end_date)
  precios_time_series.append(ts)

precios_time_series = times.same_dates(precios_time_series, precios_time_series[5].data)
listed_nreturns = [times.TimeSeries(ts.nreturns(), ts.name, ts.color) for ts in precios_time_series]
listed_logreturns = [times.TimeSeries(ts.logreturns(), ts.name, ts.color) for ts in precios_time_series]


Precios = times.make_df(precios_time_series, index = precios_time_series[0].data.index)
N_returns = times.make_df(listed_nreturns, index = listed_nreturns[0].data.index)
Log_returns = times.make_df(listed_logreturns, index = listed_nreturns[0].data.index)
Minmax = times.make_df(precios_time_series,index = precios_time_series[0].data.index, trans = "minmax")

clean_dfs = [Precios, N_returns, Log_returns, Minmax]

rutas_clean_df = ["precios.csv", "nreturns.csv", "logreturns.csv", "minmax.csv"]

rutas_clean = [paths.CLEAN_DATA_DIR / (ruta) for ruta in rutas_clean_df]

for i in range(len(clean_dfs)):
  clean_dfs[i].to_csv(rutas_clean[i])