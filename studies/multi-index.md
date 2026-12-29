# Multi-index models · Research plan and a solvable baseline

## Why this belongs here

The [Learning Mechanics tutorial by Eshaan Nichani](https://learningmechanics.pub/multi-index-feature-learning/) asks how an input distribution with low-dimensional structure affects learning a target that also uses few features. This is a natural extension of the memorization experiments. Give every example a predictable part and an independent random sign. A network can fit the training labels perfectly while failing to recover the predictable part.

A multi-index target has the form $g(Ux)$, with many fewer rows in $U$ than input coordinates. Related work already studies [anisotropic Gaussian single-index learning with SGD](https://arxiv.org/abs/2503.23642) and [what a second gradient step can recover in two-layer networks](https://arxiv.org/abs/2605.17767). The calculation below is a baseline derived from Gaussian moments. It is not a novelty claim or a solution to the general feature-learning question.

## Start with one index, then two

Take a rank-$r$ orthogonal projector $P$ in $d$ dimensions, $2\le r\le d$. Draw $X=PZ$ for $Z\sim\mathcal N(0,I_d)$. Choose orthonormal $u,v$ in the range of $P$. Let $S$ be an independent fair sign, sampled once per training example. Use the targets

$$
g_1(X)=u^\top X,\quad
g_2(X)=(u^\top X)(v^\top X),\quad
Y=g_j(X)+\sigma S.
$$

Both clean targets have zero mean and unit variance. For any fixed sample of size $n$, the residual signs contribute exactly $n$ independent bits conditional on the inputs and known teacher when $\sigma>0$. For noisy test labels, the Bayes MSE is $\sigma^2$. Measure error against the clean teacher separately.

## Exact baseline · Which directions are visible?

**Claim.** For the one-index target, $\mathbb E[YX]=u$. For the two-index target, $\mathbb E[YX]=0$, but

$$
M=\mathbb E[Y(XX^\top-P)]=uv^\top+vu^\top .
$$

**Proof.** The first identity follows from $Pu=u$ and independence. For two indices the first moment vanishes by the symmetry $X\mapsto-X$. In an orthonormal basis of the input subspace starting with $u,v$, the coordinates are independent standard Gaussians. In the matrix expectation only entries $(1,2)$ and $(2,1)$ have all coordinates to even powers. Both equal $\mathbb E[X_1^2 X_2^2]=1$ in this basis. The independent label noise has mean zero. $\square$

This is also an exact gradient calculation. Train the full matrix $A$ in the predictor $\langle A,xx^\top-P\rangle_F$ on half the mean squared error. Its negative gradient at zero is the empirical matrix $\hat M$. The population matrix has eigenvectors $(u\pm v)/\sqrt 2$ with eigenvalues $\pm1$ and vanishes on the complement. Thus its nonzero eigenspace is exactly the teacher plane. The first gradient of a zero-initialized linear predictor misses both directions in the population. This comparison uses fixed features and does not prove a neural network recovers the plane.

### How much noise enters this gradient?

Compare $\hat M$ to its clean counterpart on the same $n$ inputs. Then

$$
\mathbb E\|\hat M_{\rm noisy}-\hat M_{\rm clean}\|_F^2=
\frac{\sigma^2}{n}r(r+1).
$$

Indeed the difference is $\sigma n^{-1}\sum_i S_i(X_iX_i^\top-P)$. Independence cancels cross terms. A single squared matrix norm is $\|X\|^4-2\|X\|^2+r$. Its expectation is $r(r+2)-2r+r=r(r+1)$ by Gaussian second and fourth moments. This isolates only the extra variation from the random labels. It is not a sample-complexity threshold.

The [numerical check](../test_multi_index.py) uses three-point Gaussian quadrature on each axis for randomly rotated subspaces of ranks 2–5 inside eight dimensions. It checks both linear moments, the quadratic matrix, and the single-sample second moment underlying the noise calculation.

## What would test the mechanism?

1. Begin at $P=I$, train the linear and quadratic baselines, and check the population calculation and finite-sample variance. Vary $r$ at fixed $d$. On exact subspace data, also train in known $r$-dimensional coordinates to control for a trivial rotation.
2. Compare a trainable two-layer network against its frozen first-order approximation using identical initial predictions, data and loss. Track training MSE, independent clean test MSE and the two principal angles between the teacher plane and the leading two directions of the first-layer weight change. Report both angles so recovery of one direction cannot masquerade as recovery of two.
3. Use identical examples with paired independent sign draws. Measure how much changing a residual sign affects that example's prediction. Compare fixed signs across epochs to refreshed signs at the same number of gradient evaluations. Refreshing changes the task and is a control, not another measure of the same memorization time.
4. Leave the exactly low-rank setting by adding weak orthogonal Gaussian variation and then a curved data manifold. Predefine the held-out seeds and parameter sweep before looking for discrepancies.

**Question.** When do networks learn the teacher plane before fitting the fixed residual signs? Does changing the surrounding data geometry move those events independently? A useful result would predict a separation on an untested family of distributions, survive controls for scale and basis, and withstand a separate literature check.

[Findings and open questions](../README.md)
