import numpy as np


# ---------- Logistic regression ----------

def sigmoid(z):
    z = np.clip(z, -500, 500)          # stops exp from overflowing
    return 1.0 / (1.0 + np.exp(-z))


def linear_score(X, w, b):
    return X @ w + b                   # one score per customer, shape (N,)


def predict_proba(X, w, b):
    return sigmoid(linear_score(X, w, b))   # probability of default


def loglik(X, y, w, b):
    p = predict_proba(X, w, b)
    p = np.clip(p, 1e-12, 1 - 1e-12)   # avoids ln(0)
    return np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))


def gradient(X, y, w, b):
    p = predict_proba(X, w, b)
    error = y - p                      # how wrong each prediction is
    grad_w = X.T @ error               # sum of error_i * x_i
    grad_b = error.sum()
    return grad_w, grad_b


def step(X, y, w, b, lr, l2):
    # One gradient ascent step; b is not penalised
    grad_w, grad_b = gradient(X, y, w, b)
    N = len(y)
    w = w + lr * (grad_w / N - l2 * w)
    b = b + lr * (grad_b / N)
    return w, b


def fit(X, y, lr=0.5, n_iter=2000, l2=1e-4):
    w = np.zeros(X.shape[1])
    b = 0.0
    history = []                       # average log-likelihood per iteration
    for _ in range(n_iter):
        w, b = step(X, y, w, b, lr, l2)
        history.append(loglik(X, y, w, b) / len(y))
    return w, b, history


