## Logistic regression ($y_i \in \{0, 1\}$)

### Step 1: `sigmoid`

$$
\sigma(z) = \frac{1}{1 + e^{-z}}, \qquad \sigma'(z) = \sigma(z)\big(1 - \sigma(z)\big)
$$

### Step 2: `linear_score`

$$
z_i = \sum_{j=1}^{d} w_j x_{ij} + b, \qquad z = Xw + b
$$

### Step 3: `predict_proba`

$$
p_i = \sigma(z_i), \qquad P(y_i) = p_i^{\,y_i}(1 - p_i)^{1 - y_i}
$$

### Step 4: `loglik`

$$
\ell(w, b) = \sum_{i=1}^{N} \Big[ y_i \ln p_i + (1 - y_i)\ln(1 - p_i) \Big]
$$

Each customer adds one of the two terms: $\ln p_i$ if $y_i = 1$, $\ln(1 - p_i)$ if $y_i = 0$.

### Step 5: `gradient`

$$
\frac{\partial \ell}{\partial p_i} = \frac{y_i - p_i}{p_i(1 - p_i)}, \qquad \frac{\partial p_i}{\partial z_i} = p_i(1 - p_i)
$$

$$
\frac{\partial \ell}{\partial z_i} = y_i - p_i
$$

$$
\frac{\partial \ell}{\partial w} = \sum_{i=1}^{N} (y_i - p_i)\, x_i = X^\top (y - p), \qquad \frac{\partial \ell}{\partial b} = \sum_{i=1}^{N} (y_i - p_i)
$$

### Step 6: `step`

The penalised objective, with L2 penalty $\lambda_{\text{L2}}$ on $w$ only:

$$
J(w, b) = \frac{1}{N}\ell(w, b) - \frac{\lambda_{\text{L2}}}{2} w^\top w
$$

$$
\frac{\partial J}{\partial w} = \frac{1}{N} X^\top (y - p) - \lambda_{\text{L2}}\, w, \qquad \frac{\partial J}{\partial b} = \frac{1}{N} \sum_{i=1}^{N} (y_i - p_i)
$$

$$
w^{(t+1)} = w^{(t)} + \eta\Big(\tfrac{1}{N} X^\top (y - p) - \lambda_{\text{L2}}\, w^{(t)}\Big), \qquad b^{(t+1)} = b^{(t)} + \eta\,\tfrac{1}{N} \sum_{i=1}^{N} (y_i - p_i)
$$

Here $p$ is computed from $w^{(t)}$ and $b^{(t)}$. There is no closed form like $\hat{p} = k/N$, so we climb in small steps of size $\eta$.

### Step 7: `fit`

Start values:

$$
w^{(0)} = 0, \qquad b^{(0)} = 0
$$

Repeat Step 6 for $n_{\text{iter}}$ rounds, recording after each round:

$$
\text{history}_t = \frac{1}{N}\,\ell\big(w^{(t)}, b^{(t)}\big), \qquad t = 1, \dots, n_{\text{iter}}
$$

After $n_{\text{iter}}$ rounds, the slope should be near zero:

$$
\frac{1}{N} X^\top (y - p) - \lambda_{\text{L2}}\, w^{(n_{\text{iter}})} \approx 0, \qquad \sum_{i=1}^{N} (y_i - p_i) \approx 0
$$

