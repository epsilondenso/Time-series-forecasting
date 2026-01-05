import pandas as pd
import numpy as np


def indice_de_bin(x: np.array, n_bins: int = 5):
    bins = np.linspace(min(x), max(x), n_bins+1)
    idx = np.digitize(x, bins) -1
    idx = np.clip(idx, 0, n_bins-1)
    return idx

def bins_centers(x: np.array, n_bins: int = 5):
    bins = np.linspace(min(x), max(x), n_bins+1)
    centers = np.zeros(n_bins)
    for i in range(n_bins):
        centers[i] = (bins[i]+bins[i+1])/2
    return centers

def indices_por_bin(x_get_bins: np.array, n_bins: int = 5):
    idx = indice_de_bin(x_get_bins, n_bins)
    idx_por_bin = []
    for i in range(n_bins):
        idx_por_bin.append(np.where(idx == i)[0])
    counts = [len(elementos) for elementos in idx_por_bin]
    return (idx_por_bin, np.array(counts))

def stats_by_bin(x_get_bins: np.array, x_get_stats: np.array, n_bins: int = 5):
    idxs, counts = indices_por_bin(x_get_bins, n_bins)
    means = []
    stds = []
    for idx in idxs:
        means.append(np.mean(x_get_stats[idx]))
        stds.append(np.std(x_get_stats[idx]))
    sn = np.array(stds)/np.sqrt(counts)
    return (np.array(means), np.array(stds), counts, sn)

def list_stats_by_bin(parametros: list[np.array], **kwargs):

    params_means_no1, params_stds_no1, params_counts_no1 , sns = [], [], [], []
    for param in parametros:
        mean, std, count, sn = stats_by_bin(x_get_stats = param, **kwargs)
        params_means_no1.append(mean)
        params_stds_no1.append(std)
        params_counts_no1.append(count)
        sns.append(sn)
    return (params_means_no1, params_stds_no1, params_counts_no1, sns)

def bollinger_bands(serie: pd.Series, window = 20, n=2):
    """
    Calcula las bandas de Bollinger para una serie de tiempo.
    """
    media_movil = serie.rolling(window=window).mean()
    desv_estand = serie.rolling(window=window).std()
    upper_band = media_movil + n * desv_estand
    lower_band = media_movil - n * desv_estand
    return media_movil, upper_band, lower_band