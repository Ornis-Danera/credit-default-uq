# ============ POISSON: a count K = 0, 1, 2, ... per customer ============

import math
import numpy as np


def count_late_months(pay):
    # pay: (n, 6) repayment status, one row per customer
    late = (pay >= 1)          # True where the month was late
    return late.sum(axis=1)    # add across the 6 months: K for each customer

def log_factorial(K):
    # ln(K!) = lgamma(K + 1); computed once per distinct value
    vals, inv = np.unique(K, return_inverse=True)
    return np.array([math.lgamma(v + 1) for v in vals])[inv]

def poisson_pmf(k, lam):
    # P(K = k) = lam^k e^(-lam) / k!
    return lam**k * math.exp(-lam) / math.factorial(k)

def poisson_loglik(K, lam):
    # l(lam) = sum_i [ K_i ln lam  -  lam  -  ln(K_i!) ]
    # the ln(K_i!) term does not contain lam, so it cannot move the peak
    terms = K * np.log(lam) - lam - log_factorial(K)
    return terms.sum()

def poisson_score(K, lam):
    # dl/dlam = sum_i [ K_i / lam  -  1 ]  =  (sum K_i)/lam - N
    return np.sum(K / lam - 1)

def poisson_curvature(K, lam):
    # d2l/dlam2 = - sum_i K_i / lam^2    (negative, so the peak is a maximum)
    return -np.sum(K / lam**2)

def poisson_mle(K):
    # score = 0:   (sum K_i)/lam = N   ->   lam = (sum K_i) / N
    N = len(K)
    return K.sum() / N

def poisson_grid(K, grid):
    ll = np.array([poisson_loglik(K, lam) for lam in grid])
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