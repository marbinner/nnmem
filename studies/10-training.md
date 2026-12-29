# 10c · A redundant sign separates gradient descent times for a ReLU network

[Power networks](10-encoding.md) · [Numerical checks](../experiments/relu_bounds.py) · [Bound values](../results/relu_bounds.csv)

Consider exactly the same addition problem and the same trainable one-hidden-layer network in two runs. Both layers start at the same weights. They receive the same words and labels. The only change is filling one previously zero input coordinate with the product of the other two.

For a **specified initialization** and a common gradient descent rule, one training word per possible integer sum suffices to reach the right class on **every word** in polynomially many updates with the extra sign. With the two signs alone, even reaching population squared error $1/4$ requires exponentially many updates for large word lengths. A companion result covers constant-step population gradient descent.

There are real qualifications. The initialization builds in a way of counting the input digits. The distribution of test words is uniform. The lower bound concerns score error. An unrestricted-weight ReLU width lower bound, an efficient random initialization, and a claim about classification with arbitrarily small margins would all require more.

## Problem and model

For each of $k$ independent symbols, encode $g=0,1,2,3$ in order by the sign pairs $(u,v)=(+,+),(-,+),(-,-),(+,-)$. The two signs are independent and fair. Write the target as two real outputs in complex notation,

$$
T=i^{\sum_j g_j}=e^{-i\pi k/4}2^{-k/2}\prod_j(u_j+i v_j).
$$

A slot is **enriched** if its input is $(u,v,uv)$ and **bare** if it is $(u,v,0)$. Use $b$ bare slots and fix their positions in advance. Concatenate the $k$ inputs and one constant bias coordinate to form $x$. Put $M=3k+1$ and $D=\sqrt{M}$, so $\|x\|_2\le D$. A hidden unit has a trainable bias in its incoming row. There is no separate output bias.

$$
F(x)=V[Wx]_+=\sum_h v_h[w_h^\top x]_+,\qquad
R=\mathbb E_{\rm uniform}|F-T|^2.
$$

Here $w_h$ is a real row and $v_h$ a two-dimensional column. The positive part acts coordinatewise. For the parameter size and a rescaling-invariant cost define

$$
S=\|V\|_F^2+\|W\|_F^2,\qquad
P=\sum_h |v_h|\,\|w_h\|_1\ \le\ DS/2.
$$

## 1. Each missing coordinate has a quantifiable price

For every network, with no width constraint,

$$
\boxed{P\ge (1-\sqrt R)\,2^{b/2}.}
$$

Conversely some exact network has $P\le(1+18k^2)\,2^{b/2}$. Thus the exponential rate in the **number of bare slots** is sharp up to factors polynomial in $k$. An incoming row can be rescaled against its outgoing column to make their Euclidean lengths equal. This yields $S\le2P$ for the constructed network.

### Proof of the lower bound

Fix the enriched symbols. Across the remaining $b$ slots, arrange $T$ as a matrix with row indexed by the vector of $u$ signs and column indexed by the $v$ signs. With $n=2^b$ this matrix is a unit-modulus constant times the $b$-fold tensor power of

$$
\begin{pmatrix}1&-i\\i&-1\end{pmatrix}.
$$

Each singular value is $\sqrt n$. The absolute correlation of the target with a rectangle $\mathbf 1_A(u)\mathbf 1_B(v)$ is at most $\sqrt n\sqrt{|A||B|}/n^2\le 1/\sqrt n$, by the operator norm. This estimate holds as well for bounded row and column factors on the rectangle, with the same bound if their magnitudes are at most one.

A ReLU of the two sign vectors is an integral of rectangles,

$$
[a^\top u+c^\top v+d]_+=\int_{\mathbb R}
\mathbf1\{a^\top u>t\}\mathbf1\{c^\top v+d>-t\}\,dt .
$$

The interval that can contribute has length at most $\|a\|_1+\|c\|_1+|d|\le\|w_h\|_1$, since $d$ collects a bias and fixed symbols whose coordinates have magnitude at most one. Average over the fixed symbols and sum with the output weights. This proves $|\mathbb E\bar T F|\le P/\sqrt n$. Cauchy–Schwarz gives the other direction $1-\sqrt R\le|\mathbb E\bar T F|$. $\square$

### Proof of the upper bound

In an enriched slot the **ordinary integer** $g=3/2-v-uv/2$ is affine in the input. Expand the bare product $\prod (u_j+i v_j)$ into $2^b$ monomials with one selected sign $s_j$ per bare slot. Each term including the enriched product is, up to its complex coefficient of magnitude $2^{-b/2}$,

$$
i^t,\qquad t=\sum_{\rm enriched}g_j+\sum_{\rm bare}(1-s_j).
$$

The integer $t$ lies in $[0,L]$ with $L=3k-b$. Interpolate at the integers by the exact linear spline

$$
i^t=1+(i-1)[t]_+-2\sum_{j=1}^{L-1}i^j[t-j]_+ .
$$

It starts with slope $i-1$ and the successive slope changes are the second differences $-2i^j$. The constant is one ReLU of the bias. Each of the $L$ remaining rows has one-norm at most $L\le3k$ and each outgoing coefficient has magnitude at most two before scaling. Sum over the monomials. $\square$

## 2. How fast can training buy this cost?

Train both layers on half the average squared error, using any fixed set of training words with their correct unit targets. Write $J$ for the parameter Jacobian on this set, with the sample norm defined by **averaging** squared Euclidean errors. At a kink use derivative zero. The same size inequalities hold with any gate in $[0,1]$ at zero.

For gradient flow, degree-two homogeneity of the network in all its parameters gives

$$
\dot S=4\langle F,T-F\rangle_{\rm train}
=1-4\|F-T/2\|_{\rm train}^2\le1.
$$

This applies along any absolutely continuous solution satisfying the gradient equations almost everywhere. Consequently $R\le1/4$ requires time at least $2^{b/2}/D-S_0$. The trained set can be arbitrarily small or as large as the full distribution. The expression can be vacuous for small $b$.

For discrete gradient descent let $r=\|F-T\|_{\rm train}$. Differentiating in the two layers and applying Cauchy–Schwarz gives $\|J\|_{\rm op}\le D\sqrt S$. The size update is exactly

$$
S^+-S=4\eta\langle F,T-F\rangle_{\rm train}
       +\eta^2\|J^*(F-T)\|^2 .
$$

Whenever $\eta D^2 S\le1/8$, this is at most $\eta(4r-31r^2/8)\le 2\eta$. A common rule that ensures this condition is

$$
\boxed{\eta_t=\frac1{8M\max(S_0,S_t)}.}
$$

With $S_0\ge1$, we also have $(S^+)^2\le S^2+4\eta S+4\eta^2\le S^2+1/M$. To reach $R\le1/4$ on the uniform population, the network must have $S\ge 2^{b/2}/D$. Therefore its update count and total step size obey

$$
\boxed{t\ge 2^b-M S_0^2,\qquad
\sum_{j<t}\eta_j\ge\frac{2^{b/2}/D-S_0}{2}.}
$$

These bounds continue to hold for changing minibatches, since the size bound used only unit targets. The stronger exponent in the update count partly reflects the decreasing step size. The next two sections compare identical learning rules and separately address a fixed step.

## 3. A common initialization that works with all signs

Set $b=0$, so the integer sum $t$ in the spline is simply $\sum g_j$. Use the $M$ spline rows from Section 1, denoted by $W_*$, with bias coordinate included. Let $V_*$ be the stated readout. Its squared norm is $12k-1$. Define

$$
B^2=16M(12k-1),\qquad W_0=B W_*,\quad V_0=0,\qquad
A=V_*/B,\quad Q=\|A\|_F^2=\frac1{16M}.
$$

Only the incoming counting directions and integer thresholds are built in. Both matrices receive all gradient updates. The readout $A$ is used in the proof only. It shows $A[W_0x]_+=T$ on every word. The same initial weights are valid on bare inputs, whose third coordinates are zero.

**Training set.** Pick one arbitrary word of each integer sum $0,\ldots,3k$. Train uniformly on these $M$ words. Stop at training MSE at most $Q$. The following holds for the adaptive rule above and for the **fixed** step $\eta=1/(8MS_0)$.

**Claim.** Within $\lceil32MS_0\rceil$ steps the stopping condition holds. Every word then has Euclidean prediction error at most $1/4+1/(4\sqrt M)\le3/8$, hence population MSE below $1/4$ and correct nearest-root classification everywhere. Here

$$
S_0=B^2\left(1+\frac{15k^2}4+\frac{3k((3k)^2+2)}{12}\right)=O(k^5).
$$

### Proof that training reaches the comparator

Write $d_t=\|V_t-A\|_F$ and $e_t=\|A[W_t x]_+-T\|_{\rm train}$. Until the first hit we prove by induction that $d_t\le\sqrt Q$ and $\|W_t-W_0\|_F\le\sqrt Q$. These inequalities hold at zero. They imply

- $\|V_t\|_F\le2\sqrt Q$ and $S_t\le 2 S_0$, since $S_0\ge16Q$.
- $1/(16MS_0)\le\eta_t\le1/(8MS_0)$ for either rule.
- $e_t\le D Q=\sqrt Q/4$ by the Lipschitz property of ReLU.

For the readout update use linearity in $V$ with the current hidden features. If $r_t^2>Q$, then

$$
\begin{aligned}
d_{t+1}^2
&\le d_t^2-2\eta_t r_t^2+2\eta_t r_t e_t
+\eta_t^2 D^2\|W_t\|_F^2 r_t^2\\
&\le d_t^2-\tfrac12\eta_t r_t^2 .
\end{aligned}
$$

The last estimate uses $e_t<r_t/4$ and $\eta_t D^2\|W_t\|_F^2\le 1/4$. Summing before the hit gives $\sum \eta_t r_t^2\le2Q$, hence $\sum\eta_t<2$ over any nonempty prefix of those updates. The cumulative motion of the incoming matrix satisfies

$$
\|W_{t+1}-W_0\|_F
\le 2D\sqrt Q\sum_{j\le t}\eta_j r_j
\le 4D Q\le\sqrt Q .
$$

This closes the induction, including the first hitting iterate. If no hit occurred by the claimed count then the lower bound on each step would give total step size at least two, a contradiction.

At the hit each training word has error at most $\sqrt{MQ}=1/4$. Every other word shares its integer sum with one of those examples. They have identical initial hidden features. The difference in their current predictions is bounded by $2D\|V_t\|_F\|W_t-W_0\|_F\le4D Q$. This proves the claim. $\square$

The same adaptive algorithm and training set on **all bare inputs** require at least $2^k-MS_0^2$ steps for the population criterion. The comparison makes no assumption about whether bare training achieves low training loss. The exponential lower bound concerns transfer to all the words. A full-population comparison follows next.

## 4. A fixed learning rate on the population

One possible concern is that an adaptive learning rate itself creates the separation. With all words used for training, an exponential time bound holds under a **constant** learning rate as well.

We first control target correlation with a ReLU gate. Condition on the enriched symbols as before. Sort the $n=2^b$ columns by their contribution to the preactivation. In each row the active set is a prefix. Each prefix decomposes into aligned dyadic intervals with at most one interval of each length $1,2,\ldots,2^b$ in powers of two. At a fixed length, group rows that use the same interval. The resulting rectangles have disjoint row sets and disjoint column sets. The sum of $\sqrt{|A||B|}$ over this family is at most $n$ by Cauchy–Schwarz. Thus the total correlation of a gate with $T$ is at most $(b+1)/\sqrt n$. Multiplying the gate by any single input coordinate preserves the bound because each is fixed, a row sign or a column sign. This argument uses a fixed strict gate at equality.

Define $\beta=D(b+1)/\sqrt n$. The bound on each incoming derivative, together with the earlier rectangle integral for the readout, gives $\|J^*T\|^2\le\beta^2 S$. In the size update split the gradient into $J^*F-J^*T$ and use $\|a-b\|^2\le2\|a\|^2+2\|b\|^2$. While $S\le2S_0$ and $\eta\le 1/(8MS_0)$, the negative term in $\|F\|^2$ absorbs the first part. For the cross term use $|\mathbb E\bar T F|\le DS/(2\sqrt n)$. We obtain

$$
S^+\le S\left[1+2\eta(D/\sqrt n+\eta\beta^2)\right].
$$

If $2S_0<\sqrt n/D$, reaching $R\le1/4$ requires more than doubling the initial size, so

$$
t\eta\ge \frac{\log 2}{2(D/\sqrt n+\eta\beta^2)}.
$$

For the matching upper bound on the **enriched** population take the same $W_0,V_0$ and the constant step $\eta=1/(8MS_0)$. The comparator proof through the first hit applies to every training distribution because its initial fit is pointwise exact. When the training distribution is the full population the first hit directly ensures $R\le Q$. In particular both the objective and the constant learning rate can be identical across encodings.

## Numerical checks

The [bound table](../results/relu_bounds.csv) evaluates the formulas through length 256. Its numbers are theoretical bounds. For example at $k=128$ the enriched upper bound is $5.57\times10^{17}$ updates. For all bare inputs the adaptive lower bound is $3.40\times10^{38}$ updates, and the fixed-step population lower bound is $4.54\times10^{34}$. The large values reflect very conservative step sizes and a large initial scale. A zero lower bound in the file means the estimate gives no restriction.

For short lengths we actually ran both learning rate rules. The representative with integer sum $t$ fills the leftmost slots with threes, then any remainder, then zeros. We stopped when the enriched network reached the training criterion and compared the bare network after the **same number** of updates. The adaptive results are below. The [fixed-step results](../results/relu_gd.csv) agree on hitting times and have almost identical errors. Every population value averages over the full grid, including the training rows.

| Length | Training words | Updates | Enriched population MSE | Bare population MSE | Enriched classes correct | Bare classes correct |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4 | 9,370 | 0.01562 | 0.50000 | 4/4 | 1/4 |
| 2 | 7 | 155,580 | 0.00855 | 0.88889 | 16/16 | 7/16 |
| 3 | 10 | 920,164 | 0.00489 | 1.08334 | 64/64 | 20/64 |
| 4 | 13 | 3,420,570 | 0.00312 | 1.12847 | 256/256 | 73/256 |
| 5 | 16 | 9,699,643 | 0.00229 | 1.12497 | 1,024/1,024 | 272/1,024 |

Accuracy uses a strict nearest-root margin. Near ties, especially on the one-symbol bare case, are sensitive to roundoff. The short lengths check the upper construction. None is large enough for the exponential lower bounds on update count to be positive at this initialization. At length five the incoming weights moved only $2.85\times10^{-5}$ in Frobenius norm on enriched inputs. The large counting features are almost fixed, even though both layers are trainable. In particular the short-run comparison cannot separate the input effect from the strong preference of the initialization for the enriched count.

Run `python -m experiments.relu_bounds` for the formulas and add `--gd` for the simultaneous double-precision updates with a C++17 compiler. The [tests](../test_relu_bounds.py) compare the [compiled steps](../experiments/relu_step.cpp) to a matrix implementation, evaluate spline outputs on all words and partial enrichment counts through length five, and test the gate inequalities and sizes. The checks are deterministic.

## Scope and context

The estimates isolate a source of difficulty even when the input contains the full answer in principle. Achieving small error requires large parameters before it requires any particular optimizer. The positive result uses structure in the initialization and the negative result is independent of that design. Polynomial training sizes or bounds here can still have very large constants. Hyperparameter growth, unbounded initial weights, distinct architectures, and optimization of a classification loss can alter the comparison.

This is a finite-symbol version of questions studied in [Daniely's depth separation work](https://proceedings.mlr.press/v65/daniely17a.html) and [Safran et al.'s bounded-weight separation](https://proceedings.mlr.press/v291/safran25a.html). [Marchetti et al.](https://proceedings.mlr.press/v306/marchetti26a.html) study sequential products and the benefit of depth. Here we change an input coordinate at fixed depth, count the effect of partially enriching the sequence and use the same fully trainable ReLU architecture on both sides.

[Research findings](../README.md)
