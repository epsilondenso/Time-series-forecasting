from . import utils
from . import data_treatment as datat
import pandas as pd
import numpy as np
from . import paths as pths

class TimeSeries:

    """
    Es una clase pensada para hacer gráficas de las series de tiempo, así como acceder rápidamente
    a sus rendimientos normales, logarítmicos e incluso reescalarlos con MimMaxScaler.
    ATRIBUTOS:
    .name: String con el nombre de la serie
    .color: String con el color que la serie tendrá al graficarla
    .data: Pandas Series con los datos.
    """

    def __init__(self, data:pd.Series, name:str, color:str):
        self.name = name
        self.color = color
        self.data  = data
        self.data.name = name

    # ---------------------------------------
    # Métodos de limpieza / preprocesamiento
    # ---------------------------------------

    def str_to_date(self) -> None:
        """Convierte los índices de .data a tipo datetime (modifica in place)."""
        self.data.index = pd.to_datetime(self.data.index)

    def quitar_findes(self) -> pd.Series:
        """Quita sábados y domingos de .data (modifica in place)."""
        self.str_to_date()
        self.data = self.data[self.data.index.weekday < 5]
        return self.data

    def cut(self, start_date: str, end_date: str) -> pd.Series:
        """Recorta .data  entre dos fechas (inclusive)."""
        self.data = self.data.loc[start_date:end_date]
        return self.data

    # --------------------------
    # Métodos de transformación
    # --------------------------


    def minmax(self, feature_range = (0, 1)) -> pd.Series:
      """
      Reescala .data entre el rango especificado (por defecto (0, 1)).
      Devuelve una pandas.Series con los datos reescalados.
      """
      return datat.minmax(self.data, feature_range)

    def nreturns(self, scaled:bool = False, feature_range = (0, 1)) -> pd.Series:
      """
      Calcula los rendimientos normales de .data, si scaled = True reescala los rendimientos
      entre el rango especificado (por defecto (0, 1)).
      Devuelve una pandas.Series con los rendimientos.
      """
      nret = datat.nreturns(self.data) if not scaled else datat.minmax(datat.nreturns(self.data))
      return nret


    def logreturns(self, scaled:bool = False, feature_range = (0, 1)) -> pd.Series:
      """
      Calcula los rendimientos logarítmicos de .data, si scaled = True reescala los rendimientos
      entre el rango especificado (por defecto (0, 1)).
      Devuelve una pandas.Series con los rendimientos.
      """

      nret = datat.logreturns(self.data) if not scaled else datat.minmax(datat.logreturns(self.data))

      return nret
    
def same_dates(series: list[TimeSeries], referencia: pd.Series) -> list:
  """
  Toma una lista (Series) de instancias de TimeSeries, y una pandas.Series de referencia.
  Busca índices en todos los elementos de "Series" que no estén en "referencia",
  remueve de cada elemento de Series los valores con todos esos índices.
  Retorna la lista modificada (todos los elementos tienen los mismos índices).

  """
  FALTANTES = []
  for I in series:
    #En la lista vacía guardamos los días que están las criptos pero no en los indices
    FALTANTES.append(referencia.index.difference(I.data.index))
    #Hacemos una lista con todos los días que no están en por lo menos uno de los indices
    #Hacemos un set para que no haya repetidos
  UFALTANTES = list(set(date for dif in FALTANTES for date in dif))

  for i in range(len(series)):
    for date in UFALTANTES:
      series[i].data = series[i].data.drop(date, errors='ignore')
  return series

def make_df(series_list: list[TimeSeries], index, trans: str = None, **kwargs) -> pd.DataFrame:
    """
    Organiza una lista de instancias de TimeSeries en un DataFrame,
    aplicando el método `trans` si se especifica.

    Parámetros:
    - series_list: lista de instancias de TimeSeries
    - trans: nombre del método (string) como 'nreturns', 'logreturns', etc.
    - kwargs: argumentos adicionales para el método

    Retorna:
    - DataFrame con cada serie como una fila
    """
    precios = {}

    for ts in series_list:
        if trans:
            metodo = getattr(ts, trans)
            serie = metodo(**kwargs)
        else:
            serie = ts.data

        precios[serie.name] = serie

    return pd.DataFrame(precios, index = index).T
ref_df = pd.read_csv(pths.CLEAN_DATA_DIR / "precios.csv", index_col=0)
ref_time_series = TimeSeries(ref_df.iloc[0], "Referencia", "#000000")

precios_time_series = [TimeSeries(ref_df.iloc[i], utils.nombres[i], utils.colores[i]) for i in range(len(utils.nombres))]