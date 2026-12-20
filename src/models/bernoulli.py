import math
import numpy as np

# ============ BERNOULLI: one yes/no outcome per customer ============
def count_defaults(y):
    # Bernoulli needs only k (defaults) and N (customers)
    return y.sum(), len(y)

def bernoulli_pmf(y, p):
    # P(Y = y) = p^y * (1-p)^(1-y)     (y = 1 gives p, y = 0 gives 1-p)
    return p**y * (1 - p)**(1 - y)

def bernoulli_loglik(y, p):
    # l(p) = sum_i [ y_i ln p + (1 - y_i) ln(1 - p) ]
    # each customer adds ONE of the two terms, because y_i is 0 or 1
    terms = y * np.log(p) + (1 - y) * np.log(1 - p)
    return terms.sum()

def bernoulli_score(y, p):
    # dl/dp = sum_i [ y_i / p  -  (1 - y_i) / (1 - p) ]  =  k/p - (N - k)/(1 - p)
    return np.sum(y / p - (1 - y) / (1 - p))

def bernoulli_curvature(y, p):
    # d2l/dp2 = - sum_i [ y_i / p^2  +  (1 - y_i) / (1 - p)^2 ]   (always negative)
    return -np.sum(y / p**2 + (1 - y) / (1 - p)**2)

def bernoulli_mle(y):
    # score = 0:   k/p = (N - k)/(1 - p)
    #              k (1 - p) = (N - k) p
    #              k - k p = N p - k p
    #              p = k / N
    N = len(y)
    k = y.sum()
    return k / N

def bernoulli_grid(y, grid):
    # evaluate l(p) at every candidate, then take the position of the largest value
    ll = np.array([bernoulli_loglik(y, p) for p in grid])
    return grid[np.argmax(ll)], ll

# ============ CHECKS: does the code agree with the maths? ============

def check(loglik, score, curvature, mle_value, data):
    h = 1e-6
    num_slope = (loglik(data, mle_value + h) - loglik(data, mle_value - h)) / (2 * h)
    print("score at MLE (should be ~0):        ", score(data, mle_value))
    print("numerical slope at MLE (~0):        ", num_slope)
    print("curvature at MLE (should be < 0):   ", curvature(data, mle_value))
    mid = mle_value * 1.1
    num_slope_mid = (loglik(data, mid + h) - loglik(data, mid - h)) / (2 * h)
    print("score formula vs numerical slope at 1.1*MLE:", score(data, mid), num_slope_mid)