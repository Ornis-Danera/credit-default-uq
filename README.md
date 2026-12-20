# Credit-default uncertainty (work in progress)

A from-scratch study of credit-default prediction on the UCI "Default of Credit Card
Clients" data (30,000 customers). Every model is written in NumPy and fitted by maximum
likelihood. The long-term aim is to measure *when a prediction should not be trusted*.

## Start here: Stanford submission (complete)

| Stage | Maths | Code |
|---|---|---|
| Bernoulli baseline | `math/01_bernoulli_mle.md` | `src/models/bernoulli.py` |
| Poisson late months | `math/` (Poisson note) | `src/models/poisson.py` |
| Logistic regression | `math/02_logistic.md` | `src/models/logistic.py` |

Notebook: `notebook.ipynb` (run top to bottom reproduces every number below).

## Results (test set, 6,001 customers)

| Model | Log loss | Accuracy |
|---|---|---|
| Bernoulli baseline (p = 0.221) | 0.529 | 77.9% |
| Logistic regression | **0.465** | **81.0%** |

- Training and test log loss match (0.465), so there is no sign of overfitting.
- Strongest feature: latest repayment status, with odds of default x 1.93 per standard deviation.
- A Poisson model of late months per customer fits poorly: customers are not alike.

## Run it

1. Download the data from the UCI repository ("Default of Credit Card Clients") and place the
   `.xls` file at `data_default+of+credit+card+clients/default of credit card clients.xls`.
2. `pip install numpy pandas matplotlib python-calamine`
3. Open `notebook.ipynb` and run all cells.

## In progress (not part of the submission)

Neural network, bootstrapped ensembles, and the split of uncertainty into data noise
(aleatoric) and model ignorance (epistemic).

## Layout

```
data.py        loading and stratified split
metrics.py     shared metrics
models/        one file per model, each with its maths in math/
math/          the derivations, one note per model
```
