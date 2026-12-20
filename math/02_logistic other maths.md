## Part 1: Finding $\frac{\partial \ell_i}{\partial z_i} = y_i - p_i$

For one customer $i$, the log-likelihood is:

$$
\ell_i = y_i \ln(p_i) + (1 - y_i)\ln(1 - p_i)
$$

Because $p_i = \sigma(z_i)$, changing $z_i$ changes $p_i$, which changes $\ell_i$. By the Chain Rule:

$$
\frac{\partial \ell_i}{\partial z_i} = \frac{\partial \ell_i}{\partial p_i} \cdot \frac{\partial p_i}{\partial z_i}
$$

1. **Differentiate** $\ell_i$ with respect to $p_i$

   Using the basic derivative rule $\frac{d}{dx}\ln(x) = \frac{1}{x}$:

   $$
   \frac{\partial \ell_i}{\partial p_i} = \frac{y_i}{p_i} - \frac{1 - y_i}{1 - p_i}
   $$

   Combine these two fractions over a common denominator $p_i(1 - p_i)$:

   $$
   \frac{\partial \ell_i}{\partial p_i} = \frac{y_i(1 - p_i) - (1 - y_i)p_i}{p_i(1 - p_i)} = \frac{y_i - y_i p_i - p_i + y_i p_i}{p_i(1 - p_i)} = \frac{y_i - p_i}{p_i(1 - p_i)}
   $$

2. **Differentiate** $p_i$ with respect to $z_i$

   As noted in your Step 5, the sigmoid function has the special property $\sigma'(z) = \sigma(z)(1 - \sigma(z))$. Since $p_i = \sigma(z_i)$:

   $$
   \frac{\partial p_i}{\partial z_i} = p_i(1 - p_i)
   $$

   Let's break down the next two steps slowly without any notation jumps.

   **Step 2: Why** $\frac{\partial p_i}{\partial z_i} = p_i(1 - p_i)$

   Remember that $p_i$ is just the output of the sigmoid function:

   $$
   p_i = \sigma(z_i) = \frac{1}{1 + e^{-z_i}}
   $$

   Let's take the derivative of $\frac{1}{1 + e^{-z}}$ using the standard Power Rule $\frac{d}{dx}(u^{-1}) = -u^{-2} \cdot u'$:

   1. Rewrite the fraction with a negative exponent:

      $$
      \sigma(z) = (1 + e^{-z})^{-1}
      $$

   2. Bring the $-1$ down in front, subtract 1 from the power (making it $-2$), and multiply by the derivative of the inside ($1 + e^{-z}$, whose derivative is $-e^{-z}$):

      $$
      \sigma'(z) = -1 \cdot (1 + e^{-z})^{-2} \cdot (-e^{-z}) = \frac{e^{-z}}{(1 + e^{-z})^{2}}
      $$

   3. Split that fraction into two parts multiplied together:

      $$
      \sigma'(z) = \underbrace{\frac{1}{1 + e^{-z}}}_{\sigma(z)} \cdot \underbrace{\frac{e^{-z}}{1 + e^{-z}}}_{1 - \sigma(z)}
      $$

      (Why does the second fraction equal $1 - \sigma(z)$? Because $1 - \frac{1}{1 + e^{-z}} = \frac{(1 + e^{-z}) - 1}{1 + e^{-z}} = \frac{e^{-z}}{1 + e^{-z}}$.)

   Since we already named $\sigma(z_i)$ as $p_i$, replacing $\sigma(z_i)$ with $p_i$ gives:

   $$
   \frac{\partial p_i}{\partial z_i} = p_i(1 - p_i)
   $$

   **Step 3: Why They Multiply Together (The Chain Rule)**

   Imagine a chain of three gears connected together:

   $$
   \text{Change } z_i \longrightarrow \text{changes } p_i \longrightarrow \text{changes } \ell_i
   $$

   Suppose:

   * Nudging $z_i$ by 1 unit causes $p_i$ to move by 3 units ($\frac{\partial p_i}{\partial z_i} = 3$).
   * Nudging $p_i$ by 1 unit causes $\ell_i$ to move by 4 units ($\frac{\partial \ell_i}{\partial p_i} = 4$).

   How much does $\ell_i$ move when you nudge $z_i$ by 1 unit? You multiply the rates together: 4 × 3 = 12. That is all the Chain Rule says:

   $$
   \frac{\partial \ell_i}{\partial z_i} = \frac{\partial \ell_i}{\partial p_i} \times \frac{\partial p_i}{\partial z_i}
   $$

   Now plug in the two formulas we just found:

   * From Step 1: $\frac{\partial \ell_i}{\partial p_i} = \frac{y_i - p_i}{p_i(1 - p_i)}$
   * From Step 2: $\frac{\partial p_i}{\partial z_i} = p_i(1 - p_i)$

   Multiply them side by side:

   $$
   \frac{\partial \ell_i}{\partial z_i} = \frac{y_i - p_i}{p_i(1 - p_i)} \times p_i(1 - p_i)
   $$

   Because $p_i(1 - p_i)$ is in the bottom (denominator) of the first fraction and is multiplying on the top of the second, they divide out to 1 and disappear, leaving only $y_i - p_i$.

3. **Multiply them together (Chain Rule)**

   $$
   \frac{\partial \ell_i}{\partial z_i} = \frac{y_i - p_i}{\cancel{p_i(1 - p_i)}} \cdot \cancel{p_i(1 - p_i)} = \mathbf{y_i - p_i}
   $$

   The denominator and sigmoid derivative cancel out completely, leaving the clean error term $y_i - p_i$.

***

## Part 2: Finding $\frac{\partial \ell}{\partial w}$ and $\frac{\partial \ell}{\partial b}$

Now that we know how $\ell_i$ changes with $z_i$, we look back at Step 2:

$$
z_i = w_1 x_{i1} + w_2 x_{i2} + \dots + w_d x_{id} + b
$$

We apply the Chain Rule one more time to reach $w$ and $b$, then sum over all $N$ customers ($\ell = \sum_{i=1}^N \ell_i$).

**For a weight** $w_j$: In the formula for $z_i$, the number multiplying $w_j$ is simply $x_{ij}$, so $\frac{\partial z_i}{\partial w_j} = x_{ij}$:

$$
\frac{\partial \ell}{\partial w_j} = \sum_{i=1}^{N} \frac{\partial \ell_i}{\partial z_i} \cdot \frac{\partial z_i}{\partial w_j} = \sum_{i=1}^{N} (y_i - p_i)\, x_{ij}
$$

Doing this for all features $j = 1 \dots d$ simultaneously is written in matrix form as $X^\top (y - p)$.

**For the bias** $b$: $b$ stands alone with a coefficient of $1$, so $\frac{\partial z_i}{\partial b} = 1$:

$$
\frac{\partial \ell}{\partial b} = \sum_{i=1}^{N} \frac{\partial \ell_i}{\partial z_i} \cdot \frac{\partial z_i}{\partial b} = \sum_{i=1}^{N} (y_i - p_i) \cdot 1 = \sum_{i=1}^{N} (y_i - p_i)
$$

***

## Part 3: Where Step 6 Comes From

To maximize $\ell$, we add an L2 regularization penalty $-\frac{\lambda}{2}\sum w_j^2$ to the average log-likelihood $\frac{1}{N}\ell$:

$$
J(w, b) = \frac{1}{N}\ell(w, b) - \frac{\lambda}{2} w^\top w
$$

Taking the derivative with respect to $w$ gives $\frac{1}{N}\partial_w \ell - \lambda w$. Multiplying by the step size $\eta$ and adding it to $w$ moves you uphill toward the peak.
