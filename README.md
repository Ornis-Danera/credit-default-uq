# Credit-Default Uncertainty Quantification (From Scratch)

A from-scratch study of credit-default prediction on the UCI *Default of Credit Card Clients* dataset (30,000 customers). Every model—from Bernoulli and Poisson baselines to logistic regression, a neural network, and neural-network ensembles—is written in NumPy without high-level ML libraries.

This project was built for the *Probability for AI* course and inspired by self-study of Sluijterman et al.'s chapter on **Bootstrapped Deep Ensembles (BDE)**.

---

## Stages & Files

| Stage | Maths | Code |
|---|---|---|
| Bernoulli baseline | `math/01_bernoulli_mle.md` | `src/models/bernoulli.py` |
| Poisson late months | `math/02_poisson.md` | `src/models/poisson.py` |
| Logistic regression | `math/02_logistic.md` | `src/models/logistic.py` |
| Neural network (16 hidden, ReLU, Adam) |  `neural_net.md ` | `src/models/neural_net.py` |
| Deep Ensemble & Naive Bootstrap | `math/ensemble.md` | `src/models/ensemble.py` |
| Worked example & overview table | `worked_math/ensemble_worked_example.md` | `math/deep ensembles & naive bootstrap and UQ overview table.md` |

**Notebook:** `notebook.ipynb` (run top to bottom to reproduce every number below).

---

## Results (test set, 6,001 customers)

| Model | Log loss | Accuracy | Mean epistemic variance |
|---|---|---|---|
| Bernoulli baseline ($p = 0.221$) | 0.529 | 77.87% | — |
| Logistic regression | 0.465 | 80.95% | — |
| Single neural network | 0.431 | 81.99% | — |
| **Deep Ensemble** ($M=5$, same data) | **0.4295** | 82.05% | 0.0010 |
| Naive Bootstrap ($M=5$, resampled rows) | 0.4319 | 82.05% | 0.0026 |

### Key findings
* **Logistic vs. baseline:** Training and test log loss match (`0.465`), with no sign of overfitting. Strongest feature: latest repayment status (`PAY_0`, default odds $\times 1.93$ per standard deviation).
* **Poisson baseline:** Poor fit to late-month counts—customers are not alike, which motivates using customer features.
* **Neural network:** Gradient check passed at $7.02 \times 10^{-11}$. Test log loss dropped to `0.4310` (`82.0%` accuracy).
* **Deep Ensemble vs. Naive Bootstrap:**
  * Deep Ensemble achieved the lowest log loss (`0.4295`, avg member `0.4331`).
  * Naive Bootstrap degraded individual members (avg member `0.4410`, ensemble `0.4319`) because resampling with replacement leaves each member with ~63.2% distinct rows.
  * Naive Bootstrap produced a 2.5× larger epistemic spread (`0.0026` vs. `0.0010`), consistent with Deep Ensembles missing shared finite-data ($\sigma^2_{\text{classical}}$) error.
* **Classification variance split:** Exact total-variance identity verified numerically ($\text{total} = \text{aleatoric} + \text{epistemic}$):
  $$\bar{p}(1 - \bar{p}) = \frac{1}{M}\sum_{m=1}^{M} p_m(1 - p_m) + \frac{1}{M}\sum_{m=1}^{M}(p_m - \bar{p})^2$$

---

## Scope & Next Steps

* **What this repo implements:** From-scratch probability baselines, logistic regression, a single-hidden-layer neural network, Deep Ensemble vs. Naive Bootstrap comparison, and a total-variance decomposition specialised to binary classification.
* **What it does *not* implement:** The paper's full *Bootstrapped Deep Ensembles* (BDE) algorithm. BDE is designed for **regression** (mean + variance outputs trained on a Gaussian likelihood, checkpointing at 70%, and retraining the final 30% on simulated targets). As the chapter notes, it does not directly translate to classification where only a single probability is given.
* **Planned next stage:** Apply this pipeline to a **regression** dataset and implement the faithful two-output Bootstrapped Deep Ensembles method with $t$-distribution confidence intervals.

---

## Run it

1. Download the data from the UCI repository (*Default of Credit Card Clients*) and place the `.xls` file at:
   `data_default+of+credit+card+clients/default of credit card clients.xls`
2. Install dependencies:
   ```bash
   pip install numpy pandas matplotlib python-calamine
