import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import colorsys
import random
from . import data_analysis as dataa
from . import utils
from . import time_series as ts

def get_random_hex(seed=42):
    """
    Genera un color hexadecimal aleatorio.
    """
    random.seed(seed)
    r = random.randint(0, 255)
    g = random.randint(0, 255)
    b = random.randint(0, 255)
    return f'#{r:02X}{g:02X}{b:02X}'

def hex_to_rgb(hex_color):
    """Convierte un color hex (#RRGGBB) a una tupla RGB normalizada (0 a 1)."""
    hex_color = hex_color.lstrip('#')
    r, g, b = [int(hex_color[i:i+2], 16)/255.0 for i in (0, 2, 4)]
    return r, g, b

def rgb_to_hex(r, g, b):
    """Convierte un color RGB normalizado (0 a 1) a formato hex (#RRGGBB)."""
    return '#{:02X}{:02X}{:02X}'.format(int(r*255), int(g*255), int(b*255))

def hex_to_hsl(hex_color):
    """
    Convierte un color hexadecimal (#RRGGBB) a HSL.
    Regresa (h, s, l) con:
    h en grados [0, 360)
    s, l en porcentaje [0, 100]
    """
    hex_color = hex_color.lstrip("#")
    r = int(hex_color[0:2], 16) / 255.0
    g = int(hex_color[2:4], 16) / 255.0
    b = int(hex_color[4:6], 16) / 255.0

    h, l, s = colorsys.rgb_to_hls(r, g, b)

    return (
        h * 360,
        s * 100,
        l * 100
    )

def hsl_to_hex(hsl_values:tuple[int]):
    """
    Convierte HSL a color hexadecimal (#RRGGBB).
    h en grados [0, 360)
    s, l en porcentaje [0, 100]
    """
    h, s, l = hsl_values
    h = h / 360
    s = s / 100
    l = l / 100

    r, g, b = colorsys.hls_to_rgb(h, l, s)

    return "#{:02x}{:02x}{:02x}".format(
        int(round(r * 255)),
        int(round(g * 255)),
        int(round(b * 255))
    )

def mid_hue_hex(hex1: str, hex2: str) -> str:
    """
    Devuelve el color cuyo hue está en medio de dos colores hex,
    considerando la naturaleza circular del hue.
    La saturación y lightness se promedian.
    """
    h1, s1, l1 = hex_to_hsl(hex1)
    h2, s2, l2 = hex_to_hsl(hex2)

    # Diferencia mínima circular en hue
    dh = (h2 - h1) % 360
    if dh > 180:
        dh -= 360

    h_mid = (h1 + dh / 2) % 360
    s_mid = (s1 + s2) / 2
    l_mid = (l1 + l2) / 2

    return hsl_to_hex((h_mid, s_mid, l_mid))

def generar_paleta_triangulo(base_color: str) -> dict[str]:

    """
    Genera una paleta de colores basada en un color hexadecimal dado,
    utilizando un esquema de triángulo en el espacio HSL.
    """


    h, s, l = hex_to_hsl(base_color)

    h_contrast = (h + 120) % 360
    h_stand = (h - 45) % 360
    return {
        "base": hsl_to_hex((h, s, l)),
        "contrast": hsl_to_hex((h_contrast, s, l)),
        "stand": hsl_to_hex((h_stand, s, l))
    }

def generar_paleta(hex_base):
    r, g, b = hex_to_rgb(hex_base)
    h, l, s = colorsys.rgb_to_hls(r, g, b)

    # Colores análogos: hue +/- 30 grados (30/360 = 1/12)
    delta_h = 1/12.0

    # 1. Contraste: mismo hue, menos lightness, más saturación
    contraste = colorsys.hls_to_rgb(h, max(0, l - 0.2), min(1, s + 0.2))

    # 2. Análogo hacia la izquierda (verde)
    analog_izq = colorsys.hls_to_rgb((h - delta_h) % 1.0, l, s)

    # 3. Análogo hacia la derecha (azul)
    analog_der = colorsys.hls_to_rgb((h + delta_h) % 1.0, l, s)

    return {
        'base': hex_base.upper(),
        'contraste': rgb_to_hex(*contraste),
        'analog_izq': rgb_to_hex(*analog_izq),
        'analog_der': rgb_to_hex(*analog_der)
    }

def color_complementario(hex_code: str)-> str:
    """
    Toma el código hexadecimal de un color
    y devuelve el código hexadecimal del color complementario.
    """

    hex_code = hex_code.lstrip('#')

    # Convierte el código hex a componentes RGB
    r = int(hex_code[0:2], 16)
    g = int(hex_code[2:4], 16)
    b = int(hex_code[4:6], 16)

    # Calcula el complementario
    comp_r = 255 - r
    comp_g = 255 - g
    comp_b = 255 - b

    # Convierte de nuevo a formato hexadecimal
    return "#{:02X}{:02X}{:02X}".format(comp_r, comp_g, comp_b)

def plot_bb(serie:pd.Series, title:str = "Bandas de Bollinger", label: str = "Precios", bands = None,
                  ticks = 20, ROI: list = None, main_color:str = "#3CAEA3", *args, **kwargs):

    """
    Grafica las bandas de Bollinger de una serie de tiempo.
    ROI = [start_date, end_date], 'yyyy-mm-dd'
    bands = [Moving_averge, upper_band, lower_band]
    if bands is None, reutrns a moving average and the Bollinger bands for serie
    """
    plt.rcParams.update({'font.size': 12})
    paleta = generar_paleta(main_color)
    color_s = main_color
    color_ma = color_complementario(main_color)
    color_bu = paleta["analog_der"]
    color_bl =paleta["analog_der"]

    if bands is None:
       bb= dataa.bollinger_bands(serie, **kwargs)
       ma = bb[0]
       bu = bb[1]
       bl = bb[2]

    else:
      ma = bands[0]
      bu = bands[1]
      bl = bands[2]

    if ROI is None:

       plt.figure(figsize=(30,10))
       plt.title(title, fontsize=20)
       plt.fill_between(bu.index, bu, bl, color = color_bu ,alpha=0.1)
       BU, = plt.plot(bu, color = color_bu)
       BL, = plt.plot(bl,  color = color_bl)
       CA, = plt.plot(serie, color = color_s)
       MA, =plt.plot(ma, color=color_ma)
       plt.xticks(serie.index[::ticks], rotation=45)
       handles, labels = plt.gca().get_legend_handles_labels()

       #Reordenar los handles y labels (cambiamos el orden en que se muestran en la leyenda)
       plt.legend(handles=[CA, MA, BL], labels=[label, "MA", "Banda"], fontsize=20)
       plt.grid()
       plt.show()

    else:
       start_date = ROI[0]
       end_date = ROI[1]
       plt.figure(figsize=(30,10))
       plt.title(title, fontsize=20)
       plt.fill_between(bu[start_date:end_date].index, bu[start_date:end_date], bl[start_date:end_date],
                        color = color_bu, alpha=0.1)
       BU, = plt.plot(bu[start_date:end_date], color = color_bu)
       BL, = plt.plot(bl[start_date:end_date], color = color_bl)
       CA, = plt.plot(serie[start_date:end_date], color = color_s)
       MA, =plt.plot(ma[start_date:end_date], color=color_ma)
       plt.xticks(serie.loc[start_date:end_date].index[::ticks], rotation=45)
       handles, labels = plt.gca().get_legend_handles_labels()

       #Reordenar los handles y labels (cambiamos el orden en que se muestran en la leyenda)
       plt.legend(handles=[CA, MA, BL], labels=[label, "MA", "Banda"], fontsize=20)
       plt.grid()
       plt.show()
    return ma, bu, bl

def plot_the_losses(train_historys: list,
                    nombres: list[str] = utils.nombres,
                    colores: list[str] = utils.colores,
                    title: str = "Curvas de entrenamiento",
                    subplots: bool = True):
    """
    Grafica de Época vs Pérdida para cada modelo en train_historys.

    PARÁMETROS:
    - nombres: Una lista con las leyendas que se mostrarán en la gráfica.
    - colores: Una lista con los colores que se usarán en la gráfica.
    - subplots: Si True, cada curva se muestra en su propio subplot.
    """
    max_losses = [round(max(losses.history['loss']), 3) for losses in train_historys]
    min_losses = [round(min(losses.history['loss']), 3) for losses in train_historys]
    max_glob = max(max_losses)
    min_glob = min(min_losses)
    yticks = np.linspace(min_glob, max_glob, 15)

    if subplots:
        fig, axes = plt.subplots(1, len(train_historys),  figsize=(5*len(train_historys),6 ), sharex=True)
        if len(train_historys) == 1:
            axes = [axes]  # si es un solo subplot, lo meto en lista
        for i, ax in enumerate(axes):
            losses = train_historys[i].history['loss']
            ax.plot(losses, label=nombres[i], color=colores[i], marker='o', mfc="none")

            ax.set_title(f"{title} - {nombres[i]}", fontsize = 20)
            ax.set_ylabel("MSE", fontsize = 13)
            ax.set_yticks(yticks)
            ax.legend(fontsize = 15)
        axes[-1].set_xlabel("Época", fontsize = 13)  # solo en el último subplot
        plt.tight_layout()
    else:
        plt.figure(figsize=(15, 6))
        for i in range(len(train_historys)):
            losses = train_historys[i].history['loss']
            plt.plot(losses, label=nombres[i], color=colores[i])#, marker='o', mfc="none")
        plt.title(title, fontsize = 20)
        plt.xlabel("Época")
        plt.ylabel("MSE")
        plt.yticks(yticks, rotation=0)
        plt.xticks(np.arange(0, max([len(losses.history['loss']) for losses in train_historys])+1, 1)[::3])
        plt.legend()
        plt.show()

def plot_the_TimeSeries(list_of_ts: list[ts.TimeSeries], draw_xticks: bool = True,  xticks_step: int = 30 ,  
                        title: str = "Series de tiempo", figsize: tuple = (25, 6), ncol: int = 1, legend: bool = True, **kwargs):
  
  fig = plt.figure(figsize= figsize)
  plt.title(title, fontsize = 20)
  for ts in list_of_ts:
    plt.plot(ts.data, label = ts.name, color = ts.color, **kwargs)
  #s = list_of_ts[0].data.index[::xticks]
  #plt.xticks(pd.to_datetime(s), rotation = 45, fontsize = 13)
  #ticks = fig.get_axes()[0].get_xticks()[:40]
  if draw_xticks:
    plt.xticks( list_of_ts[0].data.index[::xticks_step], rotation = 45, fontsize = 13)
  else:
     plt.xticks([])

  plt.yticks(fontsize = 13)
  if legend:
    plt.legend(fontsize = 14, ncol = ncol)
  #plt.grid()
  plt.show()

def plot_cc_vs_mse(pccs, dccs, metrics, split_index: int = 50, write_xlabel: bool = True, write_title: bool = True,
                   titles: list[str] = ["Todos los modelos", "Entrenados con índices bursátiles", "Entrenados con criptomonedas"], y_label:str = "MSE"):
    """
    Genera una figura de 2x3 con diagramas de dispersión que comparan
    coeficientes de correlación (PCC y DCC) contra MSE para diferentes escenarios.

    Parámetros
    ----------
    x_data_list : list of array-like
        Lista con tres arreglos o listas correspondientes a:
        [valores PCC, valores DCC, índices de corte para separar subconjuntos].
    y_data : array-like
        Lista o arreglo con los valores de MSE.
    titles : list of str
        Lista con los títulos para cada subplot en la primera fila (3 elementos).
    """


    fig, axes = plt.subplots(nrows=1, ncols=3, figsize=(20, 5))

    if write_title:
      for i in range(3):
         axes[i].set_title(titles[i], fontsize = 15)
    axes[0].scatter(pccs, metrics, marker="^", facecolor="none", edgecolor="#0e73c0")
    axes[0].scatter(dccs, metrics, marker="v", facecolor="none", edgecolor="#f23b4f")
    axes[0].set_ylabel(y_label, fontsize = 12)
    axes[0].legend(["PCC", "DCC"], fontsize = 12)


    #axes[1].set_title(titles[1], fontsize = 15)
    axes[1].scatter(pccs[:split_index], metrics[:split_index], marker="^", facecolor="none", edgecolor="#0e73c0")
    axes[1].scatter(dccs[:split_index], metrics[:split_index], marker="v", facecolor="none", edgecolor="#f23b4f")
    axes[1].legend(["PCC", "DCC"], fontsize = 12)


    #axes[2].set_title(titles[2], fontsize = 15)
    axes[2].scatter(pccs[split_index:], metrics[split_index:], marker="^", facecolor="none", edgecolor="#0e73c0")
    axes[2].scatter(dccs[split_index:], metrics[split_index:], marker="v", facecolor="none", edgecolor="#f23b4f")
    axes[2].legend(["PCC", "DCC"], fontsize = 12)
    if write_xlabel:
       for ax in axes:
         ax.set_xlabel("Coeficiente de correlación", fontsize = 12)

    #plt.tight_layout()
    plt.show()

def plot_pcc_dcc(pcc_matrix, dcc_matrix, annot: bool = True, title_pcc="PCC", title_dcc="DCC", vmin=1, vmax=-1,
                  xticks: list[str] = utils.nombres, yticks: list[str] = utils.nombres, use_sup_tittle: bool = False, sup_tittle: str = "Título", 
                  xlabel: str = "Prueba", ylabel: str = "Entrenamiento"):
    """
    Genera una figura con dos mapas de calor lado a lado para visualizar
    matrices de correlación de tipo PCC y DCC.

    Parámetros
    ----------
    pcc_matrix : array-like
        Matriz de correlaciones PCC a graficar.
    dcc_matrix : array-like
        Matriz de correlaciones DCC a graficar.
    title_pcc : str, opcional
        Título del mapa de calor de PCC. Por defecto "PCC".
    title_dcc : str, opcional
        Título del mapa de calor de DCC. Por defecto "DCC".
    """
    fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(14.3, 5), facecolor = "#f4f4f4")
    if use_sup_tittle:
        plt.suptitle(sup_tittle, fontsize = 15)

    sns.heatmap(pcc_matrix, cmap='Spectral', annot=annot, vmin=vmin, vmax=vmax, ax=axes[0])
    axes[0].set_title(title_pcc, fontsize = 14)

    sns.heatmap(dcc_matrix, cmap='Spectral', annot=annot, vmin=vmin, vmax=vmax, ax=axes[1])
    axes[1].set_title(title_dcc, fontsize = 14)

    for ax in axes:
        ax.set_xticks(range(len(pcc_matrix)), xticks, rotation=90, ha="left")
        ax.set_xlabel(xlabel, fontsize = 14)
        ax.set_yticks(range(len(pcc_matrix)), xticks, rotation=0, ha="right")
        ax.set_aspect('equal')
    axes[0].set_yticks(range(len(pcc_matrix)), yticks, rotation=0, va="top")
    axes[0].set_ylabel(ylabel, fontsize = 14)
    
    #plt.tight_layout()
    plt.show()
    return fig, axes

def plot_mean_by_bin(means_pcc: list[np.array], means_dcc:list[np.array], centers_pcc: np.array, centers_dcc: np.array, yerr_pcc:list[np.array],
                      yerr_dcc: list[np.array], titles:list[str], ylabels: list[str], xlabels:list[str], 
                      sup_title:str, pcc_style: dict, dcc_style: dict, y_min: float, y_max: float, **kwargs):

    """
    Grafica el promedio por bin de alguna métrica en función de los coeficientes de correlación PCC y DCC,
    con barras de error, en una figura con múltiples subplots, está pensada para comparar Transfer Learning 
    con y sin fine tunning, por lo que, por defecto, los prinmeros dos subplots comparten eje Y.
    PARÁMETROS:
    - means_pcc: Lista de arreglos con los promedios por bin para PCC.
    - means_dcc: Lista de arreglos con los promedios por bin para DCC.
    - centers_pcc: Arreglo con los centros de los bins para PCC.
    - centers_dcc: Arreglo con los centros de los bins para DCC.
    - yerr_pcc: Lista de arreglos con los errores para means_pcc.
    - yerr_dcc: Lista de arreglos con los errores para means_dcc.
    - titles: Lista de títulos para cada subplot.
    - ylabels: Lista de etiquetas para el eje Y de cada subplot.
    - xlabels: Lista de etiquetas para el eje X de cada subplot.
    - sup_title: Título general para la figura.
    - pcc_style: Diccionario con estilos para las barras de error de PCC.
    - dcc_style: Diccionario con estilos para las barras de error de DCC.
    - y_min, y_max: Límites para el eje Y de los dos primeros subplots.
    - kwargs: Argumentos adicionales para plt.subplots (como figsize, nrows, ncols, etc.).
    """

    fig, axes = plt.subplots(**kwargs)
    axes = axes.flatten()
    if sup_title is not None:
       plt.suptitle(sup_title, fontsize = 16.5)
       
    for i in range(len(axes)):
        axes[i].plot(centers_pcc, means_pcc[i], alpha = 0.5, color = pcc_style["color"])
        axes[i].plot(centers_dcc, means_dcc[i], alpha = 0.5, color = dcc_style["color"])
        axes[i].errorbar(centers_pcc, means_pcc[i], yerr = yerr_pcc[i], **pcc_style)
        axes[i].errorbar(centers_dcc, means_dcc[i], yerr = yerr_dcc[i], **dcc_style)
        axes[i].set_ylabel(f"<{ylabels[i]}>", fontsize = 13.5)
        axes[i].set_title(titles[i], fontsize = 15)
        axes[i].set_xlabel(xlabels[i%3], fontsize = 13.5)
        axes[i].legend(fontsize = 14)
        if i < 2 :
            axes[i].set_ylim(y_min, y_max)
        if i in [1, 4]:
          axes[i].set_yticks([])

colores = [
    '#00FFFF',  # cyan
    '#0000FF',  # blue
    '#008080',  # teal
    '#800080',  # purple
    '#4169E1',  # royalblue
    '#FF0000',  # red
    '#FF4500',  # orangered
    '#FFD700',  # gold
    '#DC143C',  # crimson
    '#FF8C00',  # darkorange
           ]

dict_colores = {
    'cyan': '#00FFFF',
    'blue': '#0000FF',
    'teal': '#008080',
    'purple': '#800080',
    'royalblue': '#4169E1',
    'red': '#FF0000',
    'orangered': '#FF4500',
    'gold': '#FFD700',
    'crimson': '#DC143C',
    'darkorange': '#FF8C00'
}

colores_complementarios = [color_complementario(color) for color in colores]