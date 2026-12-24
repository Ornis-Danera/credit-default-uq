# Ensembles and uncertainty: worked example

Steps match the functions in `ensemble.py` and the sections in `ensemble.md`.

***

## Maths 1: why the noise averages away (and why part of it does not)

Take illustrative values $\sigma^2_{\text{classical}} = 0.04$ and $\sigma^2_{\text{optim}} = 0.09$.

$$
\mathbb{V}(\hat{f}_*) = 0.04 + \frac{0.09}{M}
$$

| $M$      | $\mathbb{V}(\hat{f}_*)$ |
| :------- | :---------------------- |
| 1        | $0.04 + 0.09 = 0.13$    |
| 3        | $0.04 + 0.03 = 0.07$    |
| 9        | $0.04 + 0.01 = 0.05$    |
| $\infty$ | $0.04$                  |

The variance falls, but it stops at $0.04$. Extra members cannot remove the shared classical noise.

***

## Maths 2: deep ensemble spread

Three members give customer $x$ the probabilities $0.20,\ 0.60,\ 0.40$.

**Average:**

$$
\bar{p} = \frac{0.20 + 0.60 + 0.40}{3} = 0.40
$$

**Squared deviations:** $(0.20 - 0.40)^2 = 0.04$, $(0.60 - 0.40)^2 = 0.04$, $(0.40 - 0.40)^2 = 0$. Their sum is $0.08$.

**Spread with** $\frac{1}{M-1}$ (`ddof=1`):

$$
\hat{\sigma}^2_{\text{optim}} = \frac{0.08}{3 - 1} = 0.0400
$$

**Spread with** $\frac{1}{M}$ (`ddof=0`, used in `decompose`):

$$
\frac{0.08}{3} = 0.0267
$$

The ratio is $0.0400 / 0.0267 = 1.5 = \frac{M}{M-1}$.

***

## Maths 3: naive bootstrap draw

$N = 5$ rows, numbered 1 to 5. One draw with replacement: $(3,\ 1,\ 3,\ 5,\ 2)$.

* Row 3 appears twice.
* Row 4 is missing.
* Distinct rows seen: $\{1, 2, 3, 5\}$, so 4 of 5, which is 80%.

Chance that a given row is missing for $N = 5$:

$$
(0.8)^5 = 0.328
$$

As $N$ grows, this tends to $e^{-1} = 0.368$, so about 63.2% of distinct rows are seen.

***

## Maths 4: `decompose`, same three members

**Aleatoric**, the average of $p_m(1 - p_m)$:

* $0.20 \times 0.80 = 0.16$
* $0.60 \times 0.40 = 0.24$
* $0.40 \times 0.60 = 0.24$

$$
\text{aleatoric} = \frac{0.16 + 0.24 + 0.24}{3} = \frac{0.64}{3} = 0.2133
$$

**Epistemic**, the average squared deviation:

$$
\text{epistemic} = \frac{0.08}{3} = 0.0267
$$

**Total:**

$$
\bar{p}(1 - \bar{p}) = 0.40 \times 0.60 = 0.24
$$

**Check the identity:**

$$
0.2133 + 0.0267 = 0.2400 \quad \checkmark
$$

| $\bar{p}$ | aleatoric | epistemic | total |
| :-------- | :-------- | :-------- | :---- |
| 0.40      | 0.2133    | 0.0267    | 0.24  |

***

##
