# 00b · How many random labels fit in a single gradient step?

[One bit](00-one-bit.md) separated encoding a label from reducing its squared error. Keep the parameter count at **one** and add independent labels. We can now separate the information in a weight from the information the trained predictor can use. We can also prove a sharp limit on robust recovery.

## Setup

Fix $k\ge1$ inputs. Draw $Y=(Y_1,\ldots,Y_k)$ uniformly on $\{-1,1\}^k$. Each label is independent of the others and of the inputs. A differentiable program has a single real parameter $w$, known starting value $w_0$, and predictions $F(w)\in\mathbb R^k$. Use one full-batch gradient update with learning rate $\eta>0$ on half the sum of squared errors. Fix the derivative vector $x=F'(w_0)$ to have $\|x\|_2=1$. Without this normalization, rescaling the parameter can change the apparent robustness arbitrarily.

The chain rule gives

$$
w_1=c+\eta x^\top Y,\qquad c=w_0-\eta x^\top F(w_0).
$$

The inputs, learning rate, initialization and program are known to the observer. Only $Y$ is unknown. Define the **decoding radius** $R$ as half the smallest distance between weights produced by distinct label vectors. If any two collide, put $R=0$. Absolute perturbations strictly smaller than $R$ permit exact recovery for every label vector by nearest-neighbor decoding. At a midpoint, two possible labels are indistinguishable.

## Theorem 1 · Sharp robustness limit

For every program satisfying the assumptions above,

$$
R\le\eta\sqrt{\frac{3}{4^k-1}}.
$$

Equality is attainable with a linear program. Thus even the best possible tolerance to worst-case absolute error falls exponentially with the number of bits.

**Proof of the upper bound.** Put $N=2^k$. The $N$ possible weights are equally likely counting multiplicity. Their variance is $\eta^2$ by independence and $\|x\|_2=1$. Sort them as $z_1\le\cdots\le z_N$. Successive gaps are at least $2R$. The pairwise variance identity now gives

$$
\eta^2=\frac{1}{N^2}\sum_{i<j}(z_j-z_i)^2
\ge\frac{4R^2}{N^2}\sum_{i<j}(j-i)^2
=\frac{R^2(N^2-1)}{3}.
$$

The last equality uses the variance $(N^2-1)/12$ of a uniform integer from 1 to $N$. Rearranging proves the bound. $\square$

**Construction.** Let $C_k=\sqrt{(4^k-1)/3}$ and $x_i=2^{i-1}/C_k$. Since $\sum_i4^{i-1}=C_k^2$, the inputs have unit total squared norm. Take $F_i(w)=wx_i$, $w_0=0$. If $B_i=(Y_i+1)/2$, then

$$
w_1=\frac{\eta}{C_k}\left(2\sum_{i=1}^k 2^{i-1}B_i-(2^k-1)\right).
$$

The integer in the sum is the ordinary binary encoding of the label vector. The weights are equally spaced with gap $2\eta/C_k$, attaining the bound. Every label vector has a unique weight, so $I(Y;w_1)=k$ bits in exact arithmetic. This is an existence result for a specifically designed input distribution. Exact recovery of all $2^k$ possibilities requires at least $k$ bits of retained state even if the state is called a scalar.

## Theorem 2 · The predictor can still fit almost nothing

For the same linear model, the expected minimum training MSE is

$$
\mathbb E\left[\min_w \frac1k\|wx-Y\|^2\right]=1-\frac1k .
$$

**Proof.** Unit norm gives $w_* = x^\top Y$. The squared residual at the optimum is $\|Y\|^2-(x^\top Y)^2=k-(x^\top Y)^2$. The subtracted term has expectation 1 because $\mathbb E[YY^\top]=I$. Divide by $k$. Gradient descent with $\eta=1$ reaches this optimum in the same single step that encodes all the bits. $\square$

A decoder with access to the weight can read out the binary expansion. The linear predictor $w x_i$ cannot do that. All $x_i$ are positive, so its nonzero predictions even share a sign.

## Exact enumeration

At $\eta=1$ the following values come from enumerating every labeling for each size. We calculated the first gradient explicitly and compared the resulting gaps and losses to the formulas.

| Labels | Distinct weights | Decoding radius | Expected best MSE |
|---:|---:|---:|---:|
| 1 | 2 | 1 | 0 |
| 4 | 16 | 0.108465 | 0.75 |
| 8 | 256 | 0.006766 | 0.875 |
| 12 | 4,096 | 0.000423 | 0.916667 |

We checked 8,190 label vectors over $k=1,\ldots,12$. The proof covers arbitrary $k$ in exact arithmetic. The finite tests do not imply that hardware can store an unlimited number of bits. These are direct derivations for the stated model. No priority claim is intended.

[Enumeration code](../scalar_code.py) · [Results](../results/scalar_code.csv) · [Tests](../test_scalar_code.py) · [Research findings](../README.md)
