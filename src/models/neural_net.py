import numpy as np
from src.models.logistic import sigmoid          # your own sigmoid


# ---------- Function 1: parameters ----------
def relu(z):
    return np.maximum(0, z)


def init_params(d, h, ybar, seed=0):
    rng = np.random.default_rng(seed)
    return {"W1": rng.normal(0, np.sqrt(2 / d), (d, h)),
            "b1": np.zeros(h),
            "W2": rng.normal(0, np.sqrt(1 / h), h),
            "b2": np.array(np.log(ybar / (1 - ybar)))}   # starts at the base rate


# ---------- Function 2: forward pass ----------
def forward(X, P):
    Z1 = X @ P["W1"] + P["b1"]        # (N, h) hidden scores
    A1 = relu(Z1)                     # (N, h) ReLU
    z = A1 @ P["W2"] + P["b2"]        # (N,) output score
    p = sigmoid(z)                    # (N,) probability of default
    return Z1, A1, z, p


# ---------- Function 3: loss ----------
def loss(X, y, P, l2=0.0):
    p = np.clip(forward(X, P)[3], 1e-12, 1 - 1e-12)      # avoids ln(0)
    nll = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    return nll + 0.5 * l2 * (np.sum(P["W1"] ** 2) + np.sum(P["W2"] ** 2))


# ---------- Function 4: backpropagation ----------
def backward(X, y, P, l2=0.0):
    N = len(y)
    Z1, A1, z, p = forward(X, P)
    dz = (p - y) / N                          # (N,)
    dW2 = A1.T @ dz + l2 * P["W2"]            # (h,)
    db2 = np.array(dz.sum())
    dA1 = np.outer(dz, P["W2"])               # (N, h)
    dZ1 = dA1 * (Z1 > 0)                      # ReLU mask
    dW1 = X.T @ dZ1 + l2 * P["W1"]            # (d, h)
    db1 = dZ1.sum(axis=0)                     # (h,)
    return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}


# ---------- Function 5: Adam update ----------
def adam_init(P):
    return ({k: np.zeros_like(v) for k, v in P.items()},
            {k: np.zeros_like(v) for k, v in P.items()}, 0)


def adam_step(P, G, m, v, t, lr, beta1=0.9, beta2=0.999, eps=1e-8):
    t += 1
    for k in P:
        m[k] = beta1 * m[k] + (1 - beta1) * G[k]          # running mean of gradient
        v[k] = beta2 * v[k] + (1 - beta2) * G[k] ** 2     # running mean of gradient squared
        m_hat = m[k] / (1 - beta1 ** t)                   # corrects the start at zero
        v_hat = v[k] / (1 - beta2 ** t)
        P[k] = P[k] - lr * m_hat / (np.sqrt(v_hat) + eps)
    return t


# ---------- Function 6: training loop ----------
def fit(X, y, hidden=16, lr=0.005, epochs=30, batch=256, l2=1e-4, seed=0):
    N, d = X.shape
    P = init_params(d, hidden, float(np.clip(y.mean(), 1e-3, 1 - 1e-3)), seed)
    m, v, t = adam_init(P)
    rng = np.random.default_rng(seed + 10_000)
    history = []
    for _ in range(epochs):
        order = rng.permutation(N)                        # shuffle each epoch
        for s in range(0, N, batch):
            idx = order[s:s + batch]
            G = backward(X[idx], y[idx], P, l2)
            t = adam_step(P, G, m, v, t, lr)              # one Adam step per batch
        history.append(loss(X, y, P, l2))
    return P, history


def predict_proba(X, P):
    return forward(X, P)[3]


# ---------- Function 7: checks (helpers, called from the notebook) ----------
def gradient_check(X, y, P, l2=0.0, h=1e-6, n_check=5):
    G = backward(X, y, P, l2)
    worst = 0.0
    for k in P:
        base = np.array(P[k], dtype=float)
        for i in range(min(base.size, n_check)):
            up, dn = base.copy().reshape(-1), base.copy().reshape(-1)
            up[i] += h
            dn[i] -= h
            P_up = {**P, k: up.reshape(base.shape)}
            P_dn = {**P, k: dn.reshape(base.shape)}
            num = (loss(X, y, P_up, l2) - loss(X, y, P_dn, l2)) / (2 * h)
            worst = max(worst, abs(num - np.asarray(G[k]).reshape(-1)[i]))
    return worst


def logloss(y, p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))