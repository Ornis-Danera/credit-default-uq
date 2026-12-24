# Ensembles: maths-to-code tables

Steps match `ensemble.py` (`fit_ensemble`, `member_probs`, `decompose`).

***

## Results so far

| Model    | Test log loss |
| :------- | :------------ |
| Baseline | 0.529         |
| Logistic | 0.465         |
| Network  | 0.431         |

Log loss is the fairer measure here, and it dropped by almost 0.1. It tells more than the ~77% accuracy, which the baseline nearly matches.

## Notes

* $\bar{p}$ is "p-bar", the average of the members' probabilities for one customer. $\bar{p}(1 - \bar{p})$ is the Bernoulli variance of that average, so it is the *total* uncertainty. The split into aleatoric and epistemic parts is in Table C.
* **Bootstrapped Deep Ensembles (the regression method) are skipped.** Our target is yes/no, so it does not apply. The simulated-data experiment (Part 6) was optional and is not needed for the submission.
* **The label-simulation extension is skipped, given the time.** It was about measuring uncertainty, not about beating the baseline's accuracy.
* **Poisson fitting poorly is a finding, not a failure.** It shows customers differ, which is the reason features matter.

***

## Table A: Deep Ensemble (same data, different random starts)

| Maths step                                                              | Code line                       | What it does                                                                  |
| :---------------------------------------------------------------------- | :------------------------------ | :---------------------------------------------------------------------------- |
| Choose $M$ networks, all trained on the same $D$                        | `M = 5`                         | Five networks that all see the same $N$ customers                             |
| Member $m$ starts from its own random weights                           | `fit(X, y, seed=seed+m+1, ...)` | Different starting point and batch order each time                            |
| Use all rows: $D_m = D$                                                 | `idx = np.arange(len(y))`       | No resampling; every member gets every customer                               |
| $p_m(x)$ = member $m$'s default probability                             | `predict_proba(X_te, P_m)`      | One probability per customer, from one network                                |
| Stack into an $M \times N$ matrix                                       | `Pm = np.stack([...])`          | Row = member, column = customer                                               |
| $\bar{p} = \frac{1}{M}\sum_m p_m$                                       | `pbar = Pm.mean(axis=0)`        | The ensemble's prediction                                                     |
| $\hat{\sigma}^2_{\text{optim}} = \frac{1}{M-1}\sum_m (p_m - \bar{p})^2$ | `Pm.var(axis=0, ddof=1)`        | Disagreement caused only by random start and batch order                      |
| $\sigma^2_{\text{classical}}$                                           | *(no line)*                     | Invisible here: all members share the same data, so they share its randomness |

***

## Table B: Naive bootstrap (resampled rows)

| Maths step                                                                                               | Code line                                 | What it does                                                                                                                     |
| :------------------------------------------------------------------------------------------------------- | :---------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------- |
| Draw $N$ row numbers with replacement: $i_1, \dots, i_N \sim \text{Uniform}\{1..N\}$                     | `idx = rng.integers(0, N, size=N)`        | A resampled dataset: some rows repeat, about 37% are missing                                                                     |
| Member data $D^*_m = \{(x_i, y_i) : i \in \text{idx}\}$                                                  | `X[idx], y[idx]`                          | The member's own training set                                                                                                    |
| Train member $m$ on $D^*_m$ with its own seed                                                            | `fit(X[idx], y[idx], seed=seed+m+1, ...)` | Different data and different start                                                                                               |
| $p_m(x)$ on the same **original** test customers                                                         | `predict_proba(X_te, P_m)`                | All members are scored on identical customers, not resampled ones                                                                |
| $\bar{p} = \frac{1}{M}\sum_m p_m$                                                                        | `pbar = Pm.mean(axis=0)`                  | The ensemble's prediction                                                                                                        |
| $\hat{\sigma}^2_{\text{NB}} = \frac{1}{M-1}\sum_m (p_m - \bar{p})^2$                                     | `Pm.var(axis=0, ddof=1)`                  | Disagreement from **both** resampled data and random start                                                                       |
| Fraction of distinct rows $\approx 1 - e^{-1} = 0.632$                                                   | `len(np.unique(idx)) / N`                 | Why each member is weaker: it sees only about 63% of the customers                                                               |
| $\hat{\sigma}^2_{\text{NB}} \approx \sigma^2_{\text{classical}} + \sigma^2_{\text{optim}}$ (one network) | *(do not divide by* $M$)                  | This spread describes a single network. The average's true variance is $\sigma^2_{\text{classical}} + \sigma^2_{\text{optim}}/M$ |

**Hand example.** Three NB members give $0.30,\ 0.50,\ 0.40$ for one customer.

* $\bar{p} = 0.40$, deviations $-0.1,\ +0.1,\ 0$.
* With $\frac{1}{M-1}$: $\frac{0.01 + 0.01 + 0}{2} = 0.010$
* With $\frac{1}{M}$: $\frac{0.02}{3} = 0.0067$

The only code difference from Table A is one line: `idx = rng.integers(0, N, size=N)` instead of `idx = np.arange(N)`. That line is the whole difference between the two methods.

***

## Table C: the uncertainty split (`decompose`)

| Maths step                                             | Code line                                   | What it does                                           |
| :----------------------------------------------------- | :------------------------------------------ | :----------------------------------------------------- |
| Input: $p_{m,i}$ for $m = 1..M$ and $i = 1..N$         | `Pm` (shape $M \times N$)                   | Every member's probability for every customer          |
| $\bar{p}_i = \frac{1}{M}\sum_m p_{m,i}$                | `pbar = Pm.mean(axis=0)`                    | The averaged probability                               |
| Total: $\bar{p}_i(1 - \bar{p}_i)$                      | `total = pbar * (1 - pbar)`                 | Bernoulli variance of the average: overall uncertainty |
| Aleatoric: $\frac{1}{M}\sum_m p_{m,i}(1 - p_{m,i})$    | `aleatoric = (Pm * (1 - Pm)).mean(axis=0)`  | Noise each member itself believes is in the outcome    |
| Epistemic: $\frac{1}{M}\sum_m (p_{m,i} - \bar{p}_i)^2$ | `epistemic = Pm.var(axis=0)`                | How much the members disagree                          |
| Total $=$ aleatoric $+$ epistemic                      | `np.allclose(total, aleatoric + epistemic)` | Confirms nothing is lost in the split                  |

