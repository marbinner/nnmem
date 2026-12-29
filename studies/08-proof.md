# 08 · Proofs for learning a randomly signed operation

[Experiments](08-composition.md) · [Prospective statements](https://github.com/marbinner/nnmem/blob/eae23e8/studies/08-predictions.md) · [Checks](../test_composition.py)

## Setup

Choose any known binary operation $\circ$ on $m$ symbols. Give each ordered pair an independent, hidden fair sign $\sigma_{ij}$. Use the operation

$$
(i,a)*(j,b)=(i\circ j,ab\,\sigma_{ij}),\qquad a,b\in\{-1,1\}.
$$

This is a general binary operation. Associativity is not assumed. A left-grouped triple with three positive input signs has final sign $Y_{ijk}=\sigma_{ij}\sigma_{i\circ j,k}$. Allowing other known input signs only multiplies the answer by their product.

Use $n=m^2$ vertices indexed by pairs. There are $N=m^3$ possible labeled edges, one for each triple $e=(i,j,k)$ with endpoints

$$
u(e)=(i,j),\qquad v(e)=(i\circ j,k).
$$

The edges are indexed separately even if they join the same unordered pair. Ignore direction when taking components or graph distances. Retain each edge independently with probability $p=c/m$, $0\le c<m$. Call the retained set $S$. The test question picks a uniform edge, conditions it to be absent and leaves everything else distributed as before. Accuracy averages over the hidden signs. All statements about estimators assume that their only information about these signs comes from $Y_S$.

## 1. Information and optimal test accuracy

For a fixed mask $S$, write $K(S)$ for the number of components, including isolated vertices, and $r(S)=H(Y_S)$ for entropy in bits with this mask fixed. Then

$$
r(S)=n-K(S).
$$

Indeed, the signs in a connected component are fixed by a root sign and the labels along paths from it. Every component can be flipped independently, producing exactly $2^{K(S)}$ sign tables for each possible transcript. All these tables are equiprobable. Consequently an absent edge's label is determined if its endpoints are connected, including any loop. With distinct components its conditional distribution is fair, since flipping one component reverses the answer.

Define $h_m(c)=\mathbb E_S r(S)/n$. Write $A_m(c)$ for optimal expected test accuracy under the query convention above. Then

$$
A_m(c)=1-\tfrac12 h_m'(c).
$$

**Proof.** Give the $N$ edges independent retention probabilities. The expected rank is affine in each probability separately. The derivative in a single probability equals the expected extra rank contributed by that edge with the others independently retained. This increment is one for disconnected endpoints, zero otherwise. On the diagonal $p=c/m$, summing the partial derivatives and dividing by $mn=N$ gives exactly the probability that the test endpoints are disconnected. This also proves $h_m$ is concave, since the probability of disconnection decreases with $c$. At zero take the right derivative. The argument is a special case of an [erasure area identity](https://arxiv.org/abs/cs/0511039).

There are two natural finite-mask averages. The expectation of $1/2$ plus the **number** of connected absent edges divided by $2N(1-p)$ equals $A_m(c)$. On a particular mask, sampling uniformly among its absent rows gives $1/2$ plus that number divided by $2(N-|S|)$. They have the same limit in Section 3. At finite size the second average weights masks equally. The first corresponds to the stated uniform query conditioned on absence.

## 2. Exact polynomial degree and a lower bound on time

Condition on any mask. Consider a polynomial in the observed labels with real coefficients depending arbitrarily on the mask, query and known operation. For a queried edge the minimum mean squared prediction error at degree at most $d$ is

$$
\begin{cases}
0 & \text{if }\operatorname{dist}_S(u,v)\le d,\\
1 & \text{otherwise.}
\end{cases}
$$

**Proof.** A path of length $\ell$ recovers the endpoint product by multiplying its $\ell$ labels. The empty path gives one. Conversely, every label monomial reduces to a product of hidden signs, one for each vertex of odd degree in the chosen edges, after deleting repeated factors in pairs. To have exactly two distinct odd vertices $u,v$, these vertices must lie in the same component of those edges, so a path of length at most the monomial degree must exist. Distinct products of fair independent signs are orthogonal. If no path is short enough, every monomial and hence the polynomial is orthogonal to the target. The zero prediction attains minimum error one. For disconnected endpoints the formula holds at every finite degree.

This assertion concerns the real polynomial score and its squared error. Taking an arbitrary nonlinear function of a score changes the class. For example, sign thresholding a polynomial does not generally preserve degree.

Call the table **balanced** if each base output occurs exactly $m$ times. Each vertex then has $m$ incoming and $m$ outgoing potential edges, counting a loop twice. There is at most one directed edge between any ordered pair of vertices. For a uniform absent query the chance of a loop is at most $1/m$. For distinct endpoints, at most $(2m)^{\ell-1}2$ indexed simple paths of length $\ell$ connect them. There are at most two choices for the final edge. Each path avoiding the query is present with probability $(c/m)^\ell$. Therefore

$$
\Pr\{\operatorname{dist}_S(u,v)\le d\}
\le \frac{1+\sum_{\ell=1}^d(2c)^\ell}{m}.
$$

In particular when $2c>1$ and $d\le(1-\epsilon)\log_{2c}m$ for fixed $\epsilon>0$, the best such polynomial still has limiting MSE one. Section 3 shows that the unrestricted optimum has strictly smaller MSE in this regime. Section 5 gives a related **accuracy** lower bound on the number of steps of a specific gradient algorithm.

## 3. A common transfer threshold for all balanced operations

Let $s$ be the largest solution in $[0,1]$ of $s=1-e^{-2cs}$. For **every** sequence of balanced operations, at each fixed $c\ge0$,

$$
h_m(c)\longrightarrow s+c(1-s)^2,\qquad
A_m(c)\longrightarrow \frac{1+s^2}{2}.
$$

The value of $s$ is zero for $c\le1/2$, and strictly positive for $c>1/2$. Thus an expected $cm^2$ examples can give a positive limiting advantage with a vanishing fraction $c/m$ of the triples. These limits do not require a single large component.

### Proof by counting components

Choose a uniform root $U$ and let $C(U)$ be its component in the retained graph. Counting the vertices in each component gives

$$
\mathbb E[K(S)]/n=\mathbb E[1/|C(U)|].
$$

For every fixed $b$ we can explore from the root until either the component is exhausted or $b$ vertices have been discovered. While below that cutoff, each newly processed vertex has $2m-O(b)$ potential edge incidences to undiscovered vertices. Their retention events are independent of the exploration so far. Incidences to previously discovered vertices, including loops, account for the $O(b)$ term by the multiplicity bound. Two fresh incidences can lead to the same vertex. The probability of any such double success at this step is at most $m(c/m)^2$. Consequently the number of new vertices, stopped at the cutoff, converges to a Poisson variable of mean $2c$ with the same cutoff. One can expose all fresh incidences of a vertex at once and truncate its count to the remaining budget. The error tends to zero uniformly over the at most $b$ steps. This proves convergence of the truncated exploration to a Poisson branching process.

Write $T$ for its total progeny with $1/\infty=0$. The contribution of any larger finite component to the reciprocal is at most $1/b$. Letting $b$ grow gives

$$
\lim_m \mathbb E[K(S)]/n=\mathbb E[1/T].
$$

For $0<t<1$ let $B(t)=\mathbb E[t^T\mathbf 1_{\{T<\infty\}}]$. Independence of the root's children gives $B=t\exp(2c(B-1))$. The extinction probability $q=B(1-)$ is the smallest fixed point of $q=\exp(2c(q-1))$, by iterating from zero for extinction within successive generations. Thus $q=1-s$. Integrating the series term by term and substituting $x=B(t)$ gives

$$
\mathbb E[1/T]=\int_0^1 \frac{B(t)}t\,dt
=\int_0^q (1-2cx)\,dx=q-cq^2.
$$

The information limit follows. Above the threshold, implicit differentiation of $q$ in $h(c)=1-q+cq^2$ gives $h'(c)=2q-q^2=1-s^2$. Below the threshold $h(c)=c$. At the threshold $s$ tends to zero continuously and both slopes approach one. The concave functions $h_m$ converge pointwise to the differentiable $h$. Bounding their derivatives between backward and forward secants and then shrinking the interval proves convergence of derivatives at every interior point. At $c=0$ use the loop bound. Section 1 now gives the accuracy formula.

**Near the threshold.** For $c=1/2+\delta$ with $\delta>0$ small, expand $-\log(1-s)/s=2c$. Then $s=4\delta+O(\delta^2)$. The advantage above guessing starts at $8\delta^2+O(\delta^3)$. Finite tables need not have this sharp onset.

### Why global connectivity can mislead

For $i\circ j=i$ all retained edges stay inside a row of $m$ vertices. The largest component is at most a fraction $1/m$ of the graph for **any** mask. But the table is balanced. It has the same limiting test accuracy as a group table. A query also lies within a row, so whole-graph connectivity between two independent uniform vertices answers a different question.

## 4. Unbalanced operations and typical masks

For $i\circ j=0$ the $m$ vertices $(0,k)$ are hubs. The other $m^2-m$ vertices have only outgoing edges to these hubs. Each such vertex with any observed incident edge contributes at least one rank, since one edge per active vertex forms a forest. Including all the hubs adds at most $m$ to this bound. Each non-hub is active with probability $1-(1-c/m)^m$. Hence

$$
h_m(c)\to1-e^{-c},\qquad A_m(c)\to1-\tfrac12e^{-c}.
$$

Again use concavity for the derivative. At zero the fraction of loops tends to zero. This gives an advantage for every fixed $c>0$.

### From expected to typical behavior

For both classes the normalized information of a single random mask converges in probability to its stated limit $h(c)$. Indeed, changing one retention indicator changes the rank by at most one. Resampling that indicator changes it with probability at most $2p(1-p)$. The variance bound by independent resampling gives $\operatorname{Var}(r(S))\le Np(1-p)=O(m^2)$, compared with $n^2=m^4$.

Even the optimal accuracy averaged over the absent rows of **one** random mask converges in probability. To see this, let $D(S)$ count all edges with disconnected endpoints. They must all be absent. Let $Z=D(S)/(N(1-p))$. We know $\mathbb E Z=h_m'(c)$. Increase $c$ to $c+\epsilon$ by independently adding each absent edge with probability $\epsilon/[m(1-p)]$. Call the enlarged mask $S'$. The new rank increase is at most the number of newly added edges counted in $D(S)$, so

$$
Z\ge \frac{\mathbb E[r(S')\mid S]-r(S)}{\epsilon n}.
$$

The right side converges in mean square to $(h(c+\epsilon)-h(c))/\epsilon$ by the variance bound and conditional expectation. Taking small $\epsilon$ controls the lower tail of $Z$ below $h'(c)$. Its mean converges to $h'(c)$ and $Z$ is bounded by $1/(1-p)$, so the upper tail vanishes too. Finally $(N-|S|)/(N(1-p))$ converges in probability to one. The actual mask's optimal accuracy $1-D(S)/(2(N-|S|))$ consequently has the same limit, on the event that at least one row is absent, whose probability tends to one.

The polynomial lower bound and the typical-mask argument are further deductions beyond the [prospective statements](08-predictions.md).

## 5. The entire gradient trajectory in expectation

Initialize independent standard Gaussian $w_v$ and perform full-batch gradient descent on the signed consistency loss

$$
\mathcal L(w)=\frac12\sum_{e\in S}(w_u-Y_e w_v)^2.
$$

Predict $\operatorname{sign}(w_u w_v)$. Write $L$ for the unsigned multigraph Laplacian, ignoring loops, and set $\eta=1/(2\max(1,d_{\max}))$ using the largest observed nonloop degree. Define $P=I-\eta L$. Conditionally on this graph and on any realized hidden signs, the probability of a correct prediction after $t$ steps, over initialization, is

$$
\frac12+\frac1\pi\arcsin
\frac{(P^{2t})_{uv}}{\sqrt{(P^{2t})_{uu}(P^{2t})_{vv}}}.
$$

**Proof.** Put $z_v=\sigma_v w_v$ in the analysis. The learner never receives $\sigma$. Then $\mathcal L=\frac12 z^\top L z$, and the orthogonal change of signs preserves gradient descent and the initial law. Hence $z_t=P^t z_0$ is Gaussian with covariance $P^{2t}$. Correctness means the two transformed coordinates have equal signs. Two unit vectors with inner product $\rho$ make an angle $\arccos\rho$. Their inner products with a rotationally symmetric Gaussian disagree in sign on a proportion $\arccos(\rho)/\pi$ of directions in their plane. The formula includes coincident vectors by continuity.

Here $P$ is symmetric and stochastic, with diagonal at least $1/2$ and positive entries along the retained nonloop edges. Therefore $(P^{2t})_{uv}>0$ exactly when the graph distance is at most $2t$. This proves chance accuracy beyond that distance. The path count in Section 2 gives a vanishing limiting accuracy advantage whenever $2t\le(1-\epsilon)\log_{2c} m$ and $2c>1$ for balanced tables. This is only a lower bound. Small positive covariance can still give near-chance accuracy.

On a component $P^t$ converges to averaging. This follows by diagonalizing $L$, whose nonzero eigenvalues are positive and at most $2d_{\max}$, with constant vectors spanning the kernel on each component. The limiting component average is a nonzero Gaussian almost surely. Accordingly every connected pair is predicted correctly in the limit, and distinct components have independent fair limiting signs. Averaged over initializations the method attains optimal accuracy. The zero vector also minimizes this loss and cannot make those predictions. Initialization, the choice of readout, and use of exact real arithmetic in the limit matter.

This calculation uses the known wiring of the task. It extends the intuition of [signed consensus](https://people.isy.liu.se/en/rt/claal20/Publications/bipartite_consensus.pdf) with a finite-step test prediction using the [random hyperplane identity](https://www.cs.princeton.edu/courses/archive/fall05/cos521/sdpround.pdf). It gives no performance guarantee for a network that must infer the wiring or for a different training loss.

[Experiments and related work](08-composition.md) · [Research findings](../README.md)
