# 10 · One redundant sign changes an exponential width bound

[Exact constructions](../results/encoding_exact.csv) · [Bounds up to length 128](../results/encoding_width.csv) · [Code](../experiments/encoding.py) · [Cost of cancellation](10-cancellation.md) · [ReLU training](10-training.md)

Add $k$ symbols modulo four. Encode each one using two signs. Append their product as a third coordinate. This changes neither the information in the input nor the function we ask the network to predict.

At length 32, **23,936 units suffice** with the extra coordinate. At this same width, the original representation leaves at least **99.9858%** of the zero predictor's squared error. Exact fitting there needs **at least 601,080,390 units**. These are lower and upper bounds on a one-hidden-layer network. Neither bound is claimed optimal.

## The controlled change

| Symbol $g$ | $u$ | $v$ | $uv$ | Target for one symbol |
|---:|---:|---:|---:|---|
| 0 | 1 | 1 | 1 | $(1,0)$ |
| 1 | −1 | 1 | −1 | $(0,1)$ |
| 2 | −1 | −1 | 1 | $(−1,0)$ |
| 3 | 1 | −1 | −1 | $(0,−1)$ |

Use independent uniform symbols. Identify the two output coordinates with a complex number. With $i^2=-1$ put

$$
z(g)=i^g=e^{-i\pi/4}(u+iv)/\sqrt2,\qquad
T=\prod_{j=1}^k z(g_j),\qquad R=\mathbb E|F-T|^2 .
$$

The target has energy one. We use real hidden units, a real two-coordinate readout written in complex notation, and no restrictions on weight magnitudes.

$$
F=\sum_{h=1}^H w_h\left(\sum_{j=1}^k a_{hj}^\top x(g_j)\right)^k .
$$

For the comparison take $x=(u,v,0)$ or $x=(u,v,uv)$. The same width then has the same parameter count. Either input uniquely identifies $g$. Rescaling the active coordinates to unit input norm changes none of these expressivity bounds. Indeed any nonzero scale on the third sign suffices. It can be absorbed by its incoming weight.

| Length | Two signs, necessary width for exact scores | Three signs, sufficient width | Lower bound on error with two signs at the sufficient width |
|---:|---:|---:|---:|
| 12 | 924 | 1,456 | 0 |
| 14 | 3,432 | 2,240 | 0.165894 |
| 16 | 12,870 | 3,264 | 0.574554 |
| 20 | 184,756 | 6,160 | 0.923561 |
| 24 | 2,704,156 | 10,400 | 0.989185 |
| 32 | 601,080,390 | 23,936 | 0.999858 |

Zero in the last column means the bound is silent. The result concerns squared error on scores over the full distribution. Classification, fitting a subset, random initialization and learning dynamics are separate questions.

## Lower bound with two coordinates

Even if each unit uses its own polynomial of degree at most $k$ and an affine bias,

$$
\boxed{R\ \ge\ 2^{-k}\sum_{r=0}^k\left[\binom{k}{r}-H\right]_+.}
$$

In particular exact fitting needs $H\ge\binom{k}{\lfloor k/2\rfloor}$. The easier estimate $R\ge 1-(k+1)H/2^k$ shows any subexponential width leaves error at least $1-o(1)$.

**Proof.** The $2k$ scalar signs are independent, so their square-free monomials are orthonormal. For each $r$ form a matrix with rows given by $r$-subsets $I$ of the positions and columns by $(k-r)$-subsets $J$. The entry of $M_F$ is

$$
\mathbb E\left[F\,\prod_{j\in I}u_j\prod_{j\in J}v_j\right].
$$

**Allow overlap.** If $j$ is in both sets, the probe uses two independent signs at position $j$. Every entry still has degree exactly $k$. A unit with preactivation $b+\sum_j(A_j u_j+B_j v_j)$ contributes just

$$
c_k k!\prod_{j\in I} A_j\prod_{j\in J} B_j
$$

times its readout, where $c_k$ is its leading coefficient. This is rank at most one. A lower power or repeated variable cannot cover all $k$ distinct signs.

For $T$ the only nonzero entries have $J=I^c$. Each has magnitude $2^{-k/2}$. The target matrix is a scaled permutation with phases. Any rank-$H$ approximation leaves squared Frobenius error at least $2^{-k}[\binom{k}{r}-H]_+$, by projecting onto its column space. The probes for all entries across **all** $r$ are distinct. Summing their squared errors gives at most $R$ by orthogonality. $\square$

The extra coordinate invalidates the rank argument in exactly the overlapping entries. A single degree-one lookup can supply both signs there. It also makes every centered function of one symbol a linear lookup. The next construction exploits that freedom.

## Upper bound with all centered lookups

Consider an alphabet of size $q\ge3$. Assume that every mean-zero real function of one symbol is linear in its encoding. Let $T$ be any vector-valued target invariant under permuting slots $2,\ldots,k$ with mean zero over slot one at each fixed tail. Then **bias-free powers** suffice with

$$
\boxed{H\le q\binom{k+q-2}{q-1}.}
$$

This covers every fixed finite abelian group with a full centered encoding and any centered output function of its product. Width grows polynomially in $k$ at fixed $q$. The degree of this polynomial grows with the alphabet. For four symbols the signs $u,v,uv$ form an orthonormal basis of centered functions.

**Proof by interpolation.** Write $n=k-1$. Index the tail histograms by $h\in\mathbb N_0^q$ with $\sum h_i=n$. Use one neuron for each pair $(a,h)$ of a symbol and a histogram, with preactivation

$$
q\,\mathbf 1\{g_1=a\}-1+\sum_{j=2}^k(qh_{g_j}-n).
$$

Each term is centered in its own symbol. For input with first symbol $b$ and actual tail counts $x$, the sum over the tail is $s=q h^\top x-n^2$. The change in the hidden value when the first symbol matches is

$$
K_{xh}=(s+q-1)^k-(s-1)^k .
$$

This matrix is strictly positive definite. Indeed, $s$ is a Gram inner product of vectors $\sqrt q(h-n\mathbf 1/q)$. Its polynomial in $K$ has strictly positive coefficients at every degree $0,\ldots,n$, since $q-1>1$. The corresponding polynomial features span every function on the histogram grid. A degree-$n$ polynomial selecting just histogram $h$ is

$$
L_h(x)=\prod_{i=1}^q\binom{x_i}{h_i}.
$$

It vanishes unless every count is at least its counterpart in $h$, which forces equality because the totals agree. Centered counts are an affine change of variables on this grid. These selectors prove full rank.

Solve $K w_a=T(a,\cdot)$ for each first symbol with vector readouts. Centering gives $\sum_a w_a=0$. Therefore the common $(s-1)^k$ contributions cancel at each $h$ and exactly $(K w_b)(x)=T(b,x)$ remains. $\square$

For $q=2$, take sign inputs and parity as the target. The statistic $s=\sum_{j=2}^k z_j/z_1$ has $k$ possible values. The target divided by $z_1^k$ is a function of $s$. The $k+1$ translates $(t+s)^k$ for distinct real $t$ span polynomials of degree at most $k$ by the Vandermonde determinant. Select $k$ independent evaluation columns and multiply back by $z_1^k$. This gives width at most $k$. Applying this separately to every nonconstant sign character of a binary vector group gives width at most $(q-1)k$ for all its centered outputs.

## The same lower bound on larger regular polygons

For any $q\ge4$, use $z(g)=e^{2\pi i g/q}$ and only its two real coordinates in the input. The displayed lower bound remains valid. Here is the additional step for $q\ge5$, where the coordinates are dependent.

In each slot independently rotate the coordinates by $\phi\in\{0,\pi/4\}$ and set $u+iv=\sqrt2 e^{i\phi}z$. For the four patterns of membership in $(I,J)$ use probes

$$
1,\quad u,\quad v,\quad 2uv .
$$

The single probes have unit norm. The last is orthogonal to all degree-one functions, and its inner product with $(Au+Bv)^2/2$ is $AB$. This follows by averaging the second and fourth harmonics, which vanish for $q\ge5$. Thus the same rank computation holds at every rotation. The target still has a scaled permutation matrix, with a common phase shift.

The last probe has squared norm two. Its two choices are orthogonal, spanning the second harmonics. Consequently the average of the sum of outer products of these four probes is the orthogonal projector onto harmonics $0,\pm1,\pm2$. Take tensor products, average over independent rotations, and discard the unused nonnegative squared correlations. The expected sum of the selected squared errors is at most $R$, giving the same bound. For $q=3$ the two coordinates already span all centered lookups and the polynomial upper bound applies.

## Verification and limitations

[Exact integer checks](../results/encoding_exact.csv) evaluate a centered indicator of cyclic sum zero. Rotating the first-symbol readout gives every other indicator, hence the complex target by a linear combination. Every checked class represents one first symbol and one tail histogram. These cover all words because both target and construction are symmetric in the tail. For length 32 we solved for the rational weights with a 737-bit common denominator. The 23,936 classes cover $4^{32}=18{,}446{,}744{,}073{,}709{,}551{,}616$ words. For speed, the checker first verifies that cyclically shifting all tail symbols by one permutes every readout by $k-1$ modulo $q$. It then evaluates one representative of each of 1,496 tail orbits for all four first symbols. This is a symmetry-reduced verification. A separate test uses all raw words on short sequences.

The [reference solver](../experiments/encoding.py) uses fraction-free elimination. For $q=4$ a [faster exact solver](../experiments/simplex.py) factors $K=V D V^\top$ where $V$ evaluates monomials in the three sums of signs, and $D$ contains the expanded polynomial coefficients. Finite differences invert the histogram evaluation, followed by changing variables to the three signs.

The [tests](../test_encoding.py) compare both solvers, evaluate the raw sign network on every word through length four, and check the probe identities on four polygon sizes. Run `python -m experiments.encoding` to regenerate both CSVs and `python -m unittest test_encoding` for the short checks. Large powers make catastrophic cancellation possible. [The companion analysis](10-cancellation.md) measures it and proves a tradeoff between width and the sum of absolute contributions.

## Relation to sequential group composition

[Marchetti et al., ICML 2026](https://proceedings.mlr.press/v306/marchetti26a.html) motivate this question. Their [Section 4.3, equations 17–18 and Remark B.7](https://arxiv.org/pdf/2602.03655) construct a sufficient width by expressing products as sums of powers. A polynomial identity on all real inputs has to work on a larger set than the finite group orbit. The histogram construction uses this distinction. The exponential construction remains sufficient. A universal exponential **necessity** claim for representing these finite abelian orbits would fail.

The two signs are a rotated and scaled first Fourier pair. The third is the remaining nonconstant real character. Both are centered cyclic shift orbits up to changes of coordinates, with unused dimensions padded by zero. The enriched construction can also return its own three-coordinate group orbit, matching an input-equals-output encoding convention. The table above holds the two-coordinate target fixed to isolate the input change. This study does not address the paper's alternating training dynamics. For related rank tests on other domains see [Zhu and Ren, Section 2.2, rank-one matrix test](https://arxiv.org/abs/2612.41251).

[Explore the width gap](https://marbinner.github.io/nnmem/algebra.html#gradient) · [Research findings](../README.md)
