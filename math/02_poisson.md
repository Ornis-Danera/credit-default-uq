**Poisson** ($K_i\in\{0,1,2,\dots\}$)

`pmf`:

$P(K=k)=\frac{\lambda^{k}e^{-\lambda}}{k!}$

`loglik`:

$\ell(\lambda)=\sum_{i=1}^{N}\big[K_i\ln\lambda-\lambda-\ln(K_i!)\big]$

The term $\ln(K_i!)$ has no $\lambda$ in it, so it never moves the peak.

`score`:

$\frac{d\ell}{d\lambda}=\sum_{i=1}^{N}\Big[\frac{K_i}{\lambda}-1\Big]=\frac{\sum_i K_i}{\lambda}-N$

`curvature`:

$\frac{d^2\ell}{d\lambda^2}=-\sum_{i=1}^{N}\frac{K_i}{\lambda^2}<0$

`mle`:

$\frac{\sum_i K_i}{\lambda}=N\;\Rightarrow\;\hat\lambda=\frac{\sum_i K_i}{N}=\bar K$

`grid_search`:

$\hat\lambda_{\text{grid}}=\arg\max_{\lambda_j}\ell(\lambda_j),\qquad |\hat\lambda_{\text{grid}}-\bar K|\le\delta$

**The check function** tests two statements: the score at $\hat\theta$ is about 0, and the curvature there is negative. Together these confirm the point you found is a maximum.

