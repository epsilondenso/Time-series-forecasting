import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import adfuller, coint
from statsmodels.tsa.vector_ar.vecm import coint_johansen
from itertools import combinations


def adf_test(
    series: pd.Series,
    regression: str = "c",
    alpha: float = 0.05
) -> dict:
    """
    Aplica el test Dickey-Fuller Aumentado (ADF).

    Parámetros
    ----------
    series : pd.Series
        Serie temporal a evaluar.
    regression : str
        Especificación determinística:
        "c"  : constante
        "ct" : constante + tendencia
        "nc" : sin determinísticos
    alpha : float
        Nivel de significancia.

    Retorna
    -------
    dict con estadístico, p-value, valores críticos y decisión.
    """

    series = series.dropna()

    result = adfuller(
        series,
        regression=regression,
        autolag="AIC"
    )

    return {
        "statistic": result[0],
        "pvalue": result[1],
        "lags": result[2],
        "nobs": result[3],
        "critical_values": result[4],
        "is_stationary": result[1] < alpha
    }

def is_I1(
    series: pd.Series,
    regression: str = "c",
    alpha: float = 0.05
) -> dict:
    """
    Determina si una serie es I(1):

    - Niveles no estacionarios
    - Primera diferencia estacionaria

    Retorna un diccionario con todos los resultados.
    """

    level_test = adf_test(series, regression=regression, alpha=alpha)

    # En diferencias no incluimos determinísticos
    diff_test = adf_test(series.diff(), regression="n", alpha=alpha)

    is_I1_flag = (not level_test["is_stationary"]) and diff_test["is_stationary"]

    return {
        "is_I1": is_I1_flag,
        "level_test": level_test,
        "diff_test": diff_test
    }

def engle_granger_test(
    y: pd.Series,
    x: pd.Series,
    trend: str = "c",
    alpha: float = 0.05
) -> dict:
    """
    Test de cointegración Engle-Granger.

    Modelo:
        y_t = beta x_t + error_t

    Parámetros
    ----------
    y : variable dependiente
    x : variable explicativa
    trend : determinísticos ("c", "ct", "n")
    alpha : nivel de significancia
    """

    y, x = y.align(x, join="inner")

    stat, pvalue, crit = coint(y, x, trend=trend)

    return {
        "statistic": stat,
        "pvalue": pvalue,
        "critical_values": crit,
        "cointegrated": pvalue < alpha
    }

def estimate_cointegrating_relation(
    y: pd.Series,
    x: pd.Series,
    intercept: bool = True
) -> dict:
    """
    Estima la relación de largo plazo:

        y_t = alpha + beta x_t + u_t

    Retorna:
    - alpha
    - beta
    - residuos
    - R^2
    - objeto completo del modelo OLS
    """

    y, x = y.align(x, join="inner")

    if intercept:
        X = sm.add_constant(x)
    else:
        X = x

    model = sm.OLS(y, X)
    results = model.fit()

    if intercept:
        alpha = results.params.iloc[0]
        beta = results.params.iloc[1]
    else:
        alpha = 0.0
        beta = results.params.iloc[0]

    residuals = results.resid

    return {
        "alpha": alpha,
        "beta": beta,
        "residuals": residuals,
        "r_squared": results.rsquared,
        "model": results
    }

def select_var_lag_bic(
    series_pair,
    p_max=10,
    verbose=True
):
    """
    Selecciona el orden p de un VAR en niveles para una pareja de series
    usando el criterio BIC.

    PARÁMETROS
    ----------
    series_pair : DataFrame
        Pareja de series de tiempo (T x 2). Puede ser:
    p_max : int, opcional
        Máximo número de rezagos a evaluar.
    verbose : bool, opcional
        Si True, imprime el resultado de la selección.

    RETURNS
    -------
    p_opt : int
        Orden p del VAR seleccionado según BIC.
    """

    # Ajustar VAR y seleccionar rezagos
    model = VAR(series_pair)
    lag_order_results = model.select_order(p_max)

    p_opt = lag_order_results.selected_orders["bic"]

    if verbose:
        print(f"Según BIC, el orden óptimo p del VAR para {series_pair.columns} es: {p_opt}")

    return p_opt

def johansen_test(
    data: pd.DataFrame,
    det_order: int = 0,
    k_ar_diff: int = 1,
    alpha_index: int = 1
) -> dict:
    """
    Test de cointegración de Johansen (estadístico de traza).

    Parámetros
    ----------
    data : DataFrame con series (todas I(1))
    det_order : determinísticos
    k_ar_diff : número de rezagos en diferencias
    alpha_index :
        0 -> 90%
        1 -> 95%
        2 -> 99%

    Retorna
    -------
    dict con:
    - cointegrated (bool)
    - rank (número de relaciones)
    - estadísticos
    - vectores propios
    """

    data = data.dropna()

    result = coint_johansen(
        data,
        det_order=det_order,
        k_ar_diff=k_ar_diff
    )

    trace_stats = result.lr1
    crit_vals = result.cvt[:, alpha_index]

    coint_rank = sum(trace_stats > crit_vals)

    return {
        "cointegrated": coint_rank > 0,
        "rank": coint_rank,
        "trace_statistics": trace_stats,
        "critical_values": crit_vals,
        "eigenvectors": result.evec,
        "eigenvalues": result.eig
    }

def pairwise_johansen(time_series: pd.DataFrame, print_results: bool = True, **kwargs) -> tuple[list]:
    """ 
    Dado un DataFrame de series de tiempo (en las filas), aplica el test de cointegración de Johansen
    2 a 2. Devuelve una tupla con 
    """
    def dict_pair(time_series: pd.DataFrame) -> dict:
        dict = {f"{time_series.index[i]}-{time_series.index[j]}": (i, j) 
                for i, j in combinations(range(len(time_series.index)), 2)}
        return dict
    
    dict_parejas = dict_pair(time_series)

    johansen_coint_pairs = []
    evecs = []

    for pareja in dict_parejas.keys():
        
        columns = pareja.split("-")
        i, j = dict_parejas[pareja]
        
        all = johansen_test(time_series.T[columns], **kwargs)
        coint_flag = all['cointegrated']
        results = all['eigenvectors'][:, 0]
        
        if coint_flag:
            johansen_coint_pairs.append(pareja)
            evecs.append(results)
            if print:
                print(f"{pareja} está cointegrada bajo el test Johansen")

    return (johansen_coint_pairs, evecs)
