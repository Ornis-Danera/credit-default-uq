import numpy as np
from src.models.neural_net import fit, predict_proba      # the network's own fit and predict_proba


# ---------- Function 1: train the members (Maths 2 and 3) ----------
def fit_ensemble(X, y, M=5, seed=0, bootstrap=False, **kw):
    rng = np.random.default_rng(seed)
    members = []
    for m in range(M):
        # bootstrap=True: draw N rows with replacement; False: every member sees all rows
        idx = rng.integers(0, len(y), size=len(y)) if bootstrap else np.arange(len(y))
        P_m, _ = fit(X[idx], y[idx], seed=seed + m + 1, **kw)    # seed changes init and batch order
        members.append(P_m)
    return members


# ---------- Function 2: member predictions (Maths 2) ----------
def member_probs(X, members):
    return np.stack([predict_proba(X, P_m) for P_m in members])  # (M, N)


# ---------- Function 3: aleatoric / epistemic split (Maths 4) ----------
def decompose(Pm):                        # Pm: (M, N)
    pbar = Pm.mean(axis=0)                # average prediction
    aleatoric = (Pm * (1 - Pm)).mean(axis=0)
    epistemic = Pm.var(axis=0)            # 1/M, so the identity is exact
    return pbar, aleatoric, epistemic, pbar * (1 - pbar)