# 11 · The cost of learning a group product from one-symbol geometry

[Encoding examples](11-encodings.md) · [Initialization and training](11-initialization.md) · [Numerical verification](11-calculation.md) · [Four-symbol case](10-training.md)

A sequence of $k$ symbols has exponentially many possible words. How much of the cost of predicting its product can be determined by studying just one symbol?

For a shallow ReLU model we obtain an **exact exponential rate** for each irreducible representation of any fixed finite group, under the encoding assumptions below. The same number governs the first population gradient under one structured random initialization. The rate quantifies parameter cost. The optimization allows any finite number of neurons.

## Takeaways

- To find the rate, maximize the norm of a small matrix computed by averaging over a single symbol. Neither the dimension of this matrix nor the domain of the optimization grows with word length.
- A representation of dimension $d>1$ costs at least order $d^{k/2}$ up to constants depending on the group and encoding. For many groups the exponential base is exactly $\sqrt d$.
- Even a one-dimensional output can cost exponentially much. Equal-length multisets of input symbols with the same **vector sum** but different answers force exponential cost. This obstruction applies to arbitrary weights at each position. In particular the network does not have to use a common sum.
- For algebraic coordinates in the one-dimensional case, absence of that obstruction suffices for a polynomial-cost exact network and a polynomial-sample one-step learning rule. The [next study](11-encodings.md) classifies these encodings.

## Model and statement

Draw $g_1,\ldots,g_k$ independently and uniformly from a fixed finite group $G$. Use a fixed real encoding $x_g\in\mathbb R^p$. Assume left translations, right translations and inversion of symbols act by orthogonal transformations on the encoding. Centered one-hot vectors satisfy this condition, as do the real and imaginary coordinates of selected characters of an abelian group. Work in the span of the centered coordinates.

A complex unitary irreducible representation $\pi$ of dimension $d$ assigns a matrix to each symbol, satisfying $\pi(gh)=\pi(g)\pi(h)$ with no proper nonzero common invariant subspace. Fix a nontrivial one. A character below means a one-dimensional representation. The output is

$$
T=\pi(g_1\cdots g_k),\qquad \mathbb E\|T\|_F^2=d .
$$

Complex entries stand for pairs of real outputs. For one hidden layer, write

$$
F=\sum_h B_h [b_h+\sum_{j=1}^k w_{hj}^\top x_{g_j}]_+,\qquad
R(F)=d^{-1}\mathbb E\|F-T\|_F^2 .
$$

All hidden weights are real, all $B_h$ are matrix readouts. Charge each unit the product of its outgoing and incoming Euclidean lengths, including its bias. This is unchanged by reciprocal positive rescaling,

$$
P(F;\theta)=\sum_h\|B_h\|_F\left(b_h^2+\sum_j\|w_{hj}\|^2\right)^{1/2}.
$$

Let $P_k(\delta)$ be the infimum over finite networks of any width with $R(F)\le\delta$, for fixed $0\le\delta<1$. This cost differs from the incoming one-norm convention of [Study 10c](10-training.md) by at most a polynomial factor.

**Theorem.** Define the one-symbol matrix and coefficient

$$
C(v)=\frac1{|G|}\sum_{g\in G}e^{iv^\top x_g}\pi(g),\qquad
\kappa=\sup_{v\in\mathbb R^p}\|C(v)\|_{\rm op}.
$$

Then

$$
\boxed{\lim_{k\to\infty} P_k(\delta)^{1/k}=1/\kappa,\qquad
0\le\kappa\le 1/\sqrt d.}
$$

When $\kappa=0$, the target has zero correlation with every unit for $k\ge2$ and the infimum is infinite. The group, coordinates, representation and error tolerance stay fixed in the limit. The result applies equally to the minimum total squared Euclidean parameter norm, up to the exact factor two from balancing the two layers neuron by neuron.

## Lower bound from a single ridge function

For unit vectors $a,b$ the average of $|a^*\pi(g)b|^2$ equals $1/d$. Indeed averaging $\pi(g)bb^*\pi(g)^*$ gives a commuting Hermitian matrix, hence a scalar by irreducibility, and its trace is one. Cauchy–Schwarz gives $\kappa\le 1/\sqrt d$.

Take one unit $h=[L]_+$ with $L=b+\sum_j w_j^\top x_{g_j}$ and define $A=\max_{j,g}|w_j^\top x_g|$. The mean of $\pi(g)$ is zero since the average projects onto the invariant vectors. Thus for $k\ge2$ the target is orthogonal to every affine function of the concatenated inputs.

For a real scalar $z$ use the identity

$$
[z]_+=\frac z2+\frac1{\pi_{\rm c}}\int_0^\infty
\frac{1-\cos(tz)}{t^2}\,dt ,
$$

where $\pi_{\rm c}=3.14159\ldots$ denotes the circle constant. For example, substitute $t^{-2}=\int_0^\infty s e^{-st}\,ds$ and integrate the nonnegative integrand first in $t$. The result is $\int_0^\infty z^2/(s^2+z^2)\,ds=\pi_{\rm c}|z|/2$.

Independence preserves the order of matrix multiplication and gives

$$
\mathbb E[T e^{itL}]=e^{itb}\prod_{j=1}^k C(t w_j).
$$

Each factor has operator norm at most $\min(tA,\kappa)$ for positive $t$, by subtracting the zero mean and using $|e^{is}-1|\le |s|$. The same bound holds at $-t$, so it applies to the cosine. Splitting the integral at $t=\kappa/A$ yields

$$
\boxed{\|\mathbb E[Th]\|_{\rm op}
\le\frac{k}{\pi_{\rm c}(k-1)} A\,\kappa^{k-1}.}
$$

If either factor is zero the correlation is zero directly. Let $X=\max_g\|x_g\|$. For a network with $R\le\delta$, its real Frobenius inner product with $T$ in expectation is at least $d(1-\sqrt\delta)$. Summing the unit bounds, using $\|M\|_F\le\sqrt d\|M\|_{\rm op}$, gives

$$
d(1-\sqrt\delta)\le
\frac{k\sqrt d\,X}{\pi_{\rm c}(k-1)}\,\kappa^{k-1}P(F;\theta).
$$

This part used no symmetry of the encoding.

## A matching construction

### Find one neuron with enough signal

Choose any fixed $v$ with $c=\|C(v)\|_{\rm op}>0$. Make the unshifted preactivation

$$
L_0=\sum_{j\ {\rm odd}} v^\top x_{g_j}
-\sum_{j\ {\rm even}} v^\top x_{g_j^{-1}} .
$$

By the assumption on inversion, these are allowed linear features. The matrix factors for $e^{iL_0}$ alternate between $C(v)$ and $C(v)^*$. The ordered product has operator norm exactly $c^k$, by the singular value decomposition. This is the reason for alternating the two choices.

Put $A=X\|v\|$. On $[-kA,kA]$ any twice differentiable $f$ is an affine function plus $\int_{-kA}^{kA} f''(t)[z-t]_+dt$. Apply this to $e^{iz}$. Affine terms vanish in correlation. Some $t$ in this interval therefore gives a unit $h=[L_0-t]_+$ with

$$
M_h=\mathbb E[Th],\qquad \|M_h\|_F\ge c^k/(2kA).
$$

### Convert the signal into an exact network

Introduce $k+1$ independent uniform group elements $a_0,\ldots,a_k$. Write

$$
y_j=a_{j-1}^{-1}g_j a_j,\qquad h_a(g)=h(y_1,\ldots,y_k).
$$

The transformed unit is another allowed neuron of identical incoming norm. For any matrix $B$,

$$
\mathbb E_a\, h_a(g)\pi(a_0)B\pi(a_k)^*
=\frac{\operatorname{tr}(B M_h^*)}{d}\,T(g).
$$

**Proof.** Fix $g$ of product $p$. Changing variables from the $a$'s to $(a_0,y_1,\ldots,y_k)$ is a bijection. The new variables are independent and uniform, and $a_k=p^{-1}a_0 y_1\cdots y_k$. Thus the average over $a_0$ conjugates $B\pi(y_1\cdots y_k)^*$ uniformly and multiplies by $\pi(p)$ on the right. Uniform conjugation replaces any matrix by its trace times $I/d$ by irreducibility. Now average over $y$. $\square$

Set $B=d M_h/\|M_h\|_F^2$ and expand the expectation as a finite sum of neurons. Each coefficient includes its averaging probability. Their total output norm is $d/\|M_h\|_F$. The incoming norm is at most $\sqrt{k\|v\|^2+k^2 A^2}$. The exact network has cost at most a polynomial in $k$ times $c^{-k}$. Take the upper limit of $k$th roots and then take $c$ arbitrarily close to $\kappa$. The lower bound proves the stated limit.

This proof allows up to $|G|^{k+1}$ units in the upper bound. Bounding total cost does not establish a matching minimum **width** at fixed error.

## What differs between groups?

With all centered symbol lookups available, any unit phase function can be written $e^{iv^\top x_g}$ up to a common phase. Indeed choose one argument per symbol and subtract their mean. It follows that

$$
\kappa=\max_{\|a\|=\|b\|=1}\mathbb E|a^*\pi(g)b|.
$$

The optimum reaches $1/\sqrt d$ exactly when some choice has $|a^*\pi(g)b|=1/\sqrt d$ for every symbol. For instance this holds whenever the matrices permute coordinates up to phases in a common basis. Take a coordinate vector for $a$ and a vector with equal coordinate magnitudes for $b$. Such representations are called monomial. In particular dihedral two-dimensional representations can use diagonal rotations and a reflection swapping coordinates.

For a fixed nonabelian group some representation has dimension at least two. If the target is a centered one-hot product, a fixed linear projection recovers each nontrivial representation matrix. Thus exact solution of the full task has exponential cost, as does approximation at sufficiently small fixed squared error. Conversely [the encoding analysis](11-encodings.md) gives polynomial ReLU cost for all outputs of a fixed abelian group with all centered lookups. The test for each representation refines this distinction.

The proof uses standard representation orthogonality and Fourier factorization, as in [finite-group mixing](https://arxiv.org/abs/0710.3877). Its neural motivation is [sequential group composition](https://proceedings.mlr.press/v306/marchetti26a.html). Compare [depth separation via distributions and frequencies](https://proceedings.mlr.press/v65/daniely17a.html). Here the activation is ReLU, the input set is finite and we optimize a specified norm over all exact or approximate fits.

[Next, the algebra of encodings](11-encodings.md) · [Research findings](../README.md)
