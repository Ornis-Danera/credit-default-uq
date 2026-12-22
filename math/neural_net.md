# Neural network: maths

Shapes: $N$ customers, $d$ features, $h$ hidden units. $\lambda_{\text{L2}}$ is the L2 penalty (`l2`), $\eta$ is `lr`.

Convention: logistic regression **maximised** $\ell$, so it added the gradient. Here we **minimise** $L = -\ell/N + \text{penalty}$, so we subtract the gradient.

***

## Maths 1: parameters

$$
W_1 \in \mathbb{R}^{d \times h}, \quad b_1 \in \mathbb{R}^{h}, \quad w_2 \in \mathbb{R}^{h}, \quad b_2 \in \mathbb{R}
$$

Weights are drawn with these variances (the code uses the square roots as standard deviations):

$$
\operatorname{Var}(W_1) = \frac{2}{d}, \qquad \operatorname{Var}(w_2) = \frac{1}{h}
$$

The output bias starts at the base rate, with $\bar{y}$ clipped into $[10^{-3},\, 1 - 10^{-3}]$:

$$
b_2 = \ln\frac{\bar{y}}{1 - \bar{y}}
$$

So the network begins by predicting the Bernoulli base rate for everyone.

$$
\text{ReLU}(z) = \max(0, z)
$$

***

## Maths 2: forward pass

$$
Z_1 = X W_1 + b_1, \qquad A_1 = \max(0, Z_1), \qquad z = A_1 w_2 + b_2, \qquad p = \sigma(z)
$$

ReLU keeps positive scores and sets negative ones to 0. That switching makes the model non-linear.

***

## Maths 3: loss

$$
L = -\frac{1}{N}\sum_{i=1}^{N}\Big[ y_i \ln p_i + (1 - y_i)\ln(1 - p_i) \Big] + \frac{\lambda_{\text{L2}}}{2}\Big( \lVert W_1 \rVert^2 + \lVert w_2 \rVert^2 \Big)
$$

The Bernoulli log-likelihood, negated and averaged, so lower is better.

***

## Maths 4: backpropagation

Output error, the same result as logistic regression:

$$
dz_i = \frac{\partial L}{\partial z_i} = \frac{p_i - y_i}{N}
$$

Output layer, with $A_1$ as the "features":

$$
\frac{\partial L}{\partial w_2} = A_1^\top dz + \lambda_{\text{L2}}\, w_2, \qquad \frac{\partial L}{\partial b_2} = \sum_i dz_i
$$

Send the error back to the hidden layer. Since $z_i = \sum_j A_{1,ij}\, w_{2,j} + b_2$:

$$
\frac{\partial L}{\partial A_1} = dz\, w_2^\top \quad (N \times h)
$$

Through ReLU, the slope is 1 where $Z_1 > 0$ and 0 where $Z_1 \le 0$:

$$
\frac{\partial L}{\partial Z_1} = \frac{\partial L}{\partial A_1} \odot \mathbf{1}[Z_1 > 0]
$$

First layer, with $X$ as the "features":

$$
\frac{\partial L}{\partial W_1} = X^\top \frac{\partial L}{\partial Z_1} + \lambda_{\text{L2}}\, W_1, \qquad \frac{\partial L}{\partial b_1} = \sum_i \frac{\partial L}{\partial Z_{1,i\cdot}}
$$

***

## Maths 5: Adam update

Plain descent is $\theta \leftarrow \theta - \eta g$. Adam keeps running averages of the gradient and its square:

$$
m \leftarrow \beta_1 m + (1 - \beta_1)\, g, \qquad v \leftarrow \beta_2 v + (1 - \beta_2)\, g^2
$$

$$
\hat{m} = \frac{m}{1 - \beta_1^{\,t}}, \qquad \hat{v} = \frac{v}{1 - \beta_2^{\,t}}, \qquad \theta \leftarrow \theta - \eta\, \frac{\hat{m}}{\sqrt{\hat{v}} + \varepsilon}
$$

with $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\varepsilon = 10^{-8}$. The $1 - \beta^t$ terms correct for $m$ and $v$ starting at zero.

***

## Maths 6: training loop

Each epoch, shuffle the customers and split them into batches $B$ of 256. For each batch, $L$ and its gradient use that batch only, so $N$ becomes $|B|$. One Adam step (Maths 5) follows, and $t$ keeps counting across batches and epochs:

$$
g = \nabla_\theta L_B(\theta), \qquad \theta \leftarrow \text{Adam}(\theta, g, t)
$$

After each epoch, record the loss on all of $X$:

$$
\text{history}_e = L\big(X, y;\ \theta^{(e)}\big), \qquad e = 1, \dots, \text{epochs}
$$

Prediction (`predict_proba`) is the forward pass (Maths 2):

$$
p = \sigma\big(\max(0,\, X W_1 + b_1)\, w_2 + b_2\big)
$$

***

## Maths 7: checks

Gradient check, for a parameter $\theta_k$:

$$
\frac{\partial L}{\partial \theta_k}\bigg|_{\text{backprop}} \approx \frac{L(\theta_k + h) - L(\theta_k - h)}{2h}
$$

`logloss` (no penalty term, used to compare models on the test set):

$$
\text{logloss}(y, p) = -\frac{1}{N}\sum_{i=1}^{N}\Big[ y_i \ln p_i + (1 - y_i)\ln(1 - p_i) \Big]
$$

The loss should fall over the epochs. On the test set, compare the log loss of the baseline ($p = \bar{y}$ for everyone), logistic regression and the network.
