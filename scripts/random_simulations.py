import random
import numpy as np
#Realizacion del proceso M_k para compañías en una misma rama

def simulate_random_returns(kappa_b: int = 1, p_b: float = 9/10, T: int = 500) -> np.ndarray:
    
    """Simula el proceso M_k(t) para kappa_b compañías en una misma rama durante T períodos de tiempo."""

    M = np.zeros([kappa_b, T])
    eta_b = np.random.normal(0,1)#el número aleatorio eta es el mismo para todas las compañías de la rama
    for k in range(kappa_b):
        for t in range(T):
            epsilon_k = np.random.normal(0,1) #Tomé M_k(t) como lo describe el artículo
            M[k][t] = (np.sqrt(p_b/(1+p_b)))*eta_b + np.sqrt(1/(1+p_b))*epsilon_k #epsilon depende de cada k compañía
    return M

def random_walk(n_steps: int = 1000, x_0: float = 0, mu: float = 0, sigma: float = 1) -> np.ndarray:
    """Genera una caminata aleatoria de n_steps pasos con media mu y desviación estándar sigma."""
    
    steps = np.random.normal(mu, sigma, n_steps)
    walk = np.zeros(n_steps)
    walk[0] = x_0
    for i in range(1, n_steps):
        walk[i] = walk[i-1] + steps[i]
    return walk