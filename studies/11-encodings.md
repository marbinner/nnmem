# 11b · Which frequencies make addition easy for a shallow ReLU network?

[Cost theorem](11-rates.md) · [One-step learning](11-initialization.md) · [All 39 groups](../results/phase_groups.csv) · [Exact enumeration](../experiments/phase_groups.py)

Consider addition modulo 12. One sine–cosine pair tracing a regular dodecagon identifies **every symbol**. It also directly supplies the frequency we want to predict. Yet predicting that same frequency of the sum to fixed small error costs exponentially much in word length. Five different real input coordinates suffice for polynomial cost. They can omit the target frequency entirely.

The criterion is whether the encoding permits two equal-length words with the **same sum of input vectors** and different target phases. Remarkably this test still gives a lower bound when each position has its own unconstrained trainable weights.

Here “polynomial” and “exponential” refer to the sum of products of weight norms in [Study 11](11-rates.md), as word length $k$ grows at fixed alphabet and encoding. Polynomial cases below also have polynomial-width exact networks. The lower bound allows arbitrary width and rules out any network with both polynomial width and polynomial weight magnitudes. The general learning result uses a specified random initialization.

## 1. An exact criterion for any fixed abelian group

Take a nontrivial character $\chi:G\to\mathbb C$ of unit modulus and target $\prod_j\chi(g_j)$. A multiset of symbols is represented by its nonnegative integer counts. Call $\chi$ **compatible** with the encoding $x$ if every pair of equal-length multisets with the same sum of encoded vectors has the same product of phases. Equivalently, for every vector of integers $r$,

$$
\sum_g r_g=0,\qquad \sum_g r_g x_g=0
\quad\Longrightarrow\quad \prod_g\chi(g)^{r_g}=1 .
$$

The positive and negative parts of $r$ are the two multisets. With real algebraic coordinates the following alternatives are exhaustive.

**If a conflict exists, the cost is exponential or prediction is impossible.** To see this, suppose $\kappa=1$ in [the one-symbol formula](11-rates.md). Along a maximizing sequence, the phases $e^{iv^\top x_g}\chi(g)$ must all approach a common unit value after passing to a convergent subsequence on the finite product of circles. Raising them to the powers $r_g$ and multiplying would yield one. But the product is fixed at $\prod_g\chi(g)^{r_g}\ne1$. Thus $\kappa<1$. The exponential lower bound needs neither algebraic coordinates nor a common weight across positions.

**If there is no conflict, the cost is polynomial.** The target is a function of the aggregate vector $z=\sum_j x_{g_j}$. The number $N$ of distinct aggregates is at most $\binom{k+q-1}{q-1}$ for $q=|G|$. Distinct aggregates are separated by at least an inverse polynomial in $k$. Here and below the exponent can depend on the alphabet and the encoding.

To justify separation, take a number field of fixed degree $D_0$ containing all coordinates. Multiply by a fixed common positive integer making them algebraic integers. Some coordinate of the difference of any two distinct scaled aggregates is nonzero. Each conjugate has magnitude at most a constant times $k$. The product over the embeddings is a nonzero integer, so the original coordinate has magnitude at least $c k^{1-D_0}$. Dividing out the common scale changes only the constant.

A bounded direction $v$ projects the aggregates onto a line while preserving an inverse-polynomial minimum gap. Indeed, for standard Gaussian $v$ and any difference of length at least $s$, the probability of a projected gap at most $\varepsilon$ is at most $\sqrt{2/\pi}\,\varepsilon/s$. Take $\varepsilon=c s/N^2$ for a small constant and use a union bound. A fixed ball in the fixed dimension contains, say, 90% of the Gaussian mass. A positive constant probability remains for directions in that ball with every gap large enough.

Piecewise linear interpolation of the target on the sorted projected sums now has at most $N$ knots and polynomial slopes. Each slope change is one ReLU, with a constant and an affine part implemented by at most three more units. All incoming lengths and outgoing weights are polynomial. This proves sufficiency constructively. A [randomized version](11-initialization.md) also learns from samples in one gradient step. In particular $\kappa=1$ in the compatible case.

## 2. Cyclic groups have a simple frequency rule

Take $G=C_q$ with symbols $g=0,\ldots,q-1$. Use some real Fourier coordinates. A channel of order $d$ consists of the real and imaginary parts of $e^{2\pi i a g/d}$ with $\gcd(a,d)=1$ and $d>1$ dividing $q$. Order two needs just one real sign. Let $\mathcal D$ be the set of orders included. Define

$$
m=\prod_{\substack{d\in\mathcal D\\d=p^j\ {\rm for\ a\ prime}\ p}}p.
$$

Each **distinct prime-power order** contributes its prime once. The target character $g\mapsto e^{2\pi i \ell g/q}$ is compatible exactly when its order $q/\gcd(q,\ell)$ divides $m$.

For the fundamental frequency $\ell=1$, this requires one channel of **every** prime-power order dividing $q$. Including multiple channels of one order buys no additional compatibility. This does not say their finite-length optimization behavior is identical.

| Alphabet | One primitive plane sufficient for polynomial cost? | Orders sufficient for every character | Minimum real coordinates |
|---|---|---|---:|
| $C_3$ | Yes | 3 | 2 |
| $C_4$ | No | 2, 4 | 3 |
| $C_5$ | Yes | 5 | 2 |
| $C_6$ | No | 2, 3 | 3 |
| $C_8$ | No | 2, 4, 8 | 5 |
| $C_{12}$ | No | 2, 3, 4 | 5 |
| $C_{30}$ | No | 2, 3, 5 | 5 |

For a **single** primitive sine–cosine plane this gives a prime versus composite split. For composite $q$, take a proper prime divisor $p$. The two lists $jq/p$ and $1+jq/p$ for $0\le j<p$ both sum to zero as plane vectors. The two answers differ by $p$ modulo $q$. At prime $q$ no nonzero equal-length count difference can have zero plane sum. As a separate comparison, at prime $q\ge5$ the same two coordinates still require exponential **width** with a polynomial activation of degree $k$ by [Study 10](10-encoding.md).

### Proof of the rule

Write $r(z)=\sum_{g=0}^{q-1}r_g z^g$. Equal lengths mean $r(1)=0$. Equal aggregates require $r$ to vanish at the selected roots of unity. The [cyclotomic polynomial $\Phi_d$ is irreducible over the rationals](https://math.stanford.edu/~conrad/121Page/handouts/cyclotomic.pdf), so these conditions are equivalent to divisibility in $\mathbb Z[z]$ by the monic product

$$
A(z)=(z-1)\prod_{d\in\mathcal D}\Phi_d(z).
$$

The difference of the answer sums is $r'(1)$. Every such derivative is a multiple of $A'(1)=\prod_{d\in\mathcal D}\Phi_d(1)=m$. Here $\Phi_{p^j}(1)=p$ and $\Phi_d(1)=1$ for other $d>1$. One proof evaluates $(z^d-1)/(z-1)=\prod_{e\mid d,e>1}\Phi_e(z)$ at one and uses induction, since the prime powers already contribute the full product $d$.

If $\deg A<q$, $A$ itself supplies a count difference with derivative $m$. If $\deg A=q$, all factors occur, $A=z^q-1$, $m=q$ and only the zero relation fits. This proves the criterion. $\square$

## 3. Minimum real dimension for every abelian group

A real Fourier encoding selects any collection of nonconstant characters, taking the two real coordinates of a complex-conjugate pair or one coordinate for a sign. Arbitrary nonzero coordinate scales leave the test unchanged. Write $\Omega(n)$ for the number of prime factors counted with multiplicity. Let $r_2=\dim_{\mathbb F_2}(G/2G)$, the number of even-order factors in a direct product of cyclic groups.

**Theorem.** The smallest real dimension of a Fourier encoding for which **every** output character has polynomial ReLU cost is

$$
\boxed{2\Omega(|G|)-r_2.}
$$

For example the five abelian groups of order 16 are all equally large. Their minima range from four to seven coordinates.

| Group | Minimum | Injective selections | Selections compatible with every character |
|---|---:|---:|---:|
| $C_2^4$ | 4 | 31,232 | 31,232 |
| $C_4\times C_2^2$ | 5 | 1,792 | 1,179 |
| $C_4^2$ | 6 | 432 | 208 |
| $C_8\times C_2$ | 6 | 88 | 26 |
| $C_{16}$ | 7 | 8 | 1 |

The counts take one representative of each rational conjugacy class of characters as an available channel. Different groups have different numbers of channels and hence different search spaces. The minimum is an encoding property. It makes no prediction of a specific generalization percentage in the [separate neural experiment](07-unseen.md).

### Proof

**Upper bound.** Write $G$ as a product of cyclic prime-power groups. On each $C_{p^a}$ take the $a$ channels of orders $p,p^2,\ldots,p^a$. The cyclic rule makes all characters of each factor compatible. Each product character is compatible too. Each channel costs two real dimensions except for the order-two channel on each even factor. This attains the formula.

**A quotient seen by sums.** Let $\Lambda$ be the additive subgroup generated over the integers by the differences $x_g-x_0$. Write $U_a$ for the action of translation by $a$. It preserves $\Lambda$ because it sends a difference to another difference. Form the finite quotient

$$
Q=\Lambda\Big/\sum_{a\in G}(U_a-I)\Lambda .
$$

It is finite because $g\mapsto[x_g-x_0]$ is a surjective group homomorphism from $G$. Indeed $x_{a+g}-x_0=U_a(x_g-x_0)+(x_a-x_0)$. A character is compatible precisely when it factors through this homomorphism. In the forward direction, assigning $x_g-x_0\mapsto\chi(g)$ defines a homomorphism on $\Lambda$ by the count relation criterion, and the assignment is invariant under translations. The converse follows by applying the quotient to any such relation. Thus there are exactly $|Q|$ compatible characters, including the trivial one. This uses the elementary fact that a finite abelian group has as many characters as elements.

**What can one channel contribute?** Project $\Lambda$ to any subset of coordinates with a translation-invariant kernel. For a surjection $L\to L'$ of such modules with kernel $K$, the quotient $L_G=L/\sum_a(U_a-I)L$ maps onto $L'_G$, and the kernel is the image of $K_G$. To see the latter statement, lift the terms of any sum of differences from $L'$ to $L$ and subtract those differences. Thus $|L_G|$ divides $|K_G||L'_G|$ when these are finite. Repeating this argument bounds the contributions of successive channels.

In one channel of order $d$ identify the coordinates with powers of $\zeta_d=e^{2\pi i/d}$ inside $\mathbb Q(\zeta_d)$. A nonzero remaining subgroup $L$ of that channel is finitely generated and invariant under multiplication by $\zeta_d$. Its rational span is the full field, because the multiples of a single nonzero element by the powers of $\zeta_d$ span it. It is free abelian of the field degree. Its translation differences generate $(\zeta_d-1)L$. The index is the absolute determinant of multiplication by $\zeta_d-1$, namely $\Phi_d(1)$ by the conjugate roots. A zero subgroup contributes a factor one. Hence each channel of prime-power order adds at most one factor of that prime to $|Q|$. A mixed-prime order adds none.

**Count real dimensions.** Project first to all $s$ sign channels. Their quotient size divides $2^s$ by the preceding argument and $2^{r_2}$ because this projection factors through $G/2G$. With $c$ other channels we obtain $\Omega(|Q|)\le\min(s,r_2)+c$. If all characters are compatible, $|Q|=|G|$, so $s+2c\ge2\Omega(|G|)-r_2$. This proves optimality. $\square$

## 4. Exact enumeration

We evaluated all **66,980** selections in [39 fixed groups](../results/phase_groups.csv). Of these, 62,766 separate every pair of symbols and 39,056 are compatible with all targets. The minimum dimension agreed with the theorem in every group. These counts describe this finite collection, which heavily weights groups with many candidate channels.

The [implementation](../experiments/phase_groups.py) represents each root of unity as an integer vector in the cyclotomic power basis. It stacks all chosen coordinate constraints and the equal-length row, then computes a basis of the integer kernel by invertible integer column operations. Each target character is tested on those relations. Neither a floating-point threshold nor the dimension formula is used to decide compatibility. Channels that generate the same cyclic subgroup in the dual have the same integer kernel by conjugacy. The enumeration retains one representative per such orbit.

Run `python -m experiments.phase_groups` and `python -m unittest test_phase_groups`. The dimension theorem is about full frequency blocks. It does not preclude improvements using arbitrary encodings that break the group action, or networks with extra layers.

[One-step learning](11-initialization.md) · [Try all channel sets through order 30](https://marbinner.github.io/nnmem/algebra.html#encoding) · [Research findings](../README.md)
