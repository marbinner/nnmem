# 09 · How hard is it to change the operation without spoiling the triples?

[Exact solutions](09-roots.md) · [Training comparison](09-transfer.md) · [Numerical checks](../test_roots.py)

The sign ambiguity has a quantitative consequence. In a **centered** version of the repeated left layer there are distinct regions of low triple error. Changing a single sign by any continuous route costs at least $1/(q-1)$ normalized squared error somewhere along the route, even if we are free to mix the modes on the way. This bound is sharp. A weaker positive barrier applies to changing any number of signs.

This is a further deduction following the [original predictions](09-predictions.md). It concerns error on the **whole** triple table and continuous paths in a specified model class. The finite training runs used partial observations and allowed an additional mean coordinate. A discrete optimizer can jump between disconnected regions.

## Coordinates and error

Put $d=q-1$. Use an orthonormal basis of nonconstant Walsh characters on the centered state space $V$. For each appended token $y$, let $A_y$ be an arbitrary real $d$ by $d$ matrix on that space. In these coordinates the true $U_y$ is diagonal with entries $\chi_i(P(y))$, $i=1,\ldots,d$. Let

$$
B_i=\frac1q\sum_y \chi_i(P(y)) A_y,\qquad i=0,\ldots,d,
$$

including the constant character. Let $E_i=e_i e_i^\top$ for $i>0$ and $E_0=0$. The normalized full-table triple error is $\varepsilon^2/d$, where

$$
\varepsilon^2
=\frac1{q^2}\sum_{y,z}\|A_z A_y-U_z U_y\|_F^2
=\sum_{i,j}\|B_i B_j-\delta_{ij} E_i\|_F^2 .
$$

The first formula averages over the initial one-hot input by using the Frobenius norm on $V$ and dividing by the centered target energy. The second is Parseval on the two appended tokens. The exact solutions are $B_i=s_i E_i$ with signs $s_i$ for $i>0$ and $B_0=0$.

## An exact barrier for odd sign changes

Stack $B_i$ vertically to form $M$, horizontally to form $N$, and stack the $E_i$ vertically to form $Q$. Then $Q^\top Q=I$, and $\varepsilon=\|MN-QQ^\top\|_F$. In particular

$$
\|(Q^\top M)(NQ)-I\|_{\rm op}\le\varepsilon.
$$

When $\varepsilon<1$, both square factors are invertible. Hence the sign of $\det(Q^\top M)$ cannot change along a continuous path satisfying that inequality. At an exact solution this determinant is $\prod_{i=1}^d s_i$. If two exact solutions differ at an odd number of coordinates, the path must reach $\varepsilon\ge1$.

Conversely vary one signed coefficient at a time from $+1$ to $-1$ or back. With current coefficient $b$ only one term contributes, giving $\varepsilon^2=(b^2-1)^2\le1$. This proves that the minimum possible maximum normalized triple error is exactly **$1/d$ for an odd number of flips** and at most that for any number.

## A stability estimate for every sign

Let $b_i=e_i^\top B_i e_i$ for $i>0$ and $b_0=0$. Define

$$
L=\sum_i\|B_i-b_i E_i\|_F^2.
$$

If $\varepsilon<\sqrt 2-1$ then

$$
L\le L_*=\frac{2\varepsilon^2(1+\varepsilon)}
               {(1-(1+\sqrt2)\varepsilon)^2},
\qquad
\min_{s_i=\pm1}\sum_i\|B_i-s_i E_i\|_F^2
\le L_*+(\varepsilon+L_*/2)^2.
$$

In particular at $\varepsilon\le1/4$ no $b_i$ with $i>0$ can be zero. Therefore a continuous path changing **any** signs must exceed normalized error $1/(16d)$. The low-error sublevel at this cutoff has at least $2^d$ path components. This bound leaves open the optimal barrier for even numbers of sign changes.

### Proof

Write $R_{ij}=B_iB_j-\delta_{ij}E_i$. Associativity of matrix multiplication gives

$$
\delta_{jk} B_i E_j-\delta_{ij} E_i B_k
=R_{ij}B_k-B_iR_{jk}.
$$

Squaring the left side in Frobenius norm and summing over $i,j,k$ gives exactly $2L$. The two square terms each sum to $\sum_i\|B_i\|_F^2$ and the inner products sum to $\sum_i b_i^2$. Let $D$ be the larger operator norm of $M$ and $N$. The two right-side arrays each have norm at most $D\varepsilon$, from multiplication by the appropriate stack. Consequently $\sqrt L\le\sqrt 2 D\varepsilon$.

Both stacks have norm at most $\max_i |b_i|+\sqrt L$ by separating their diagonal terms. Moreover

$$
|(B_i^2)_{ii}-b_i^2|
\le \frac12\|B_i-b_i E_i\|_F^2
$$

by pairing the off-diagonal row and column entries. Thus $|b_i|^2\le1+\varepsilon+L/2$ and

$$
\sqrt L\le\sqrt 2\varepsilon\left(\sqrt{1+\varepsilon}
+(1+1/\sqrt2)\sqrt L\right).
$$

Solving this inequality gives the bound on $L$. The vector of differences $b_i^2-1$ for $i>0$ has Euclidean norm at most $\varepsilon+L/2$, by the same diagonal estimate and the triangle inequality. Since $\big||b_i|-1\big|\le|b_i^2-1|$, rounding each to its nearest sign proves the second estimate. At $\varepsilon\le1/4$ the bound $\varepsilon+L_*/2$ is below one, excluding zero coefficients.

## What the bound controls

In the centered model, Parseval identifies the squared distance on the left of the second estimate, divided by $d$, with the binary normalized squared error relative to the nearest signed solution. That signed solution can have zero binary accuracy against the actual operation. The guarantee is about approaching **some** member of the solution set.

The tests perturb exact roots by dense noise, compare the coefficient formula to direct evaluation on the entire grid, verify the bounds when applicable and trace a one-sign path. For a layer with a mean coordinate, `projected_blocks` restricts the first input to $V$ and projects the output to $V$. A layer that reads or writes the mean can have a different original triple error. We do not apply the centered guarantee to that error.

[Computation](../experiments/roots.py) · [Research findings](../README.md)
