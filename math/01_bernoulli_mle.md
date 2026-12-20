**Bernoulli** ($y_i\in\{0,1\}$, $k=\sum_i y_i$, $N$ customers)

`pmf`:

$P(Y=y)=p^{y}(1-p)^{1-y}$

`loglik`:

$\ell(p)=\sum_{i=1}^{N}\big[y_i\ln p+(1-y_i)\ln(1-p)\big]=k\ln p+(N-k)\ln(1-p)$

`score` (first derivative):

$\frac{d\ell}{dp}=\sum_{i=1}^{N}\Big[\frac{y_i}{p}-\frac{1-y_i}{1-p}\Big]=\frac{k}{p}-\frac{N-k}{1-p}$

`curvature` (second derivative):

$\frac{d^2\ell}{dp^2}=-\sum_{i=1}^{N}\Big[\frac{y_i}{p^2}+\frac{1-y_i}{(1-p)^2}\Big]<0$

`mle` (set the score to zero):

$\frac{k}{p}=\frac{N-k}{1-p}\;\Rightarrow\;k(1-p)=(N-k)p\;\Rightarrow\;k=Np\;\Rightarrow\;\hat p=\frac{k}{N}$

`grid_search`:

$\hat p_{\text{grid}}=\arg\max_{p_j}\ell(p_j),\qquad |\hat p_{\text{grid}}-\hat p|\le\delta$

