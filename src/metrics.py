import numpy as np

def log_likelihood(y, p):
    y = np.asarray(y)
    return np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))