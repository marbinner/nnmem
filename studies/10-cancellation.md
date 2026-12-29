# 10b · The cheapest exact sum of powers throws away the extra sign

[One redundant sign](10-encoding.md) · [Values and direct checks](../results/cancellation.csv) · [Code](../experiments/cancellation.py)

The four-symbol task has an exact shallow solution of width $O(k^3)$. Does that solution also minimize how much the individual terms have to cancel?

**No. Every minimum-cost exact solution discards the coordinate that made the polynomial width possible.** For $k\ge4$ it must have at least $2^k$ units. Here the cost is defined below. It describes a particular measure of cancellation, with no presumption that a training algorithm minimizes it.

## A sharp error versus cost curve

Use both independent signs $u_j,v_j$ and allow their product as an extra input. Use the unit-modulus target $T$ and risk $R$ from [Study 10](10-encoding.md). For $k\ge2$ write

$$
F=\sum_h w_h\ell_h^k,\qquad
\ell_h=d_h+\sum_j(a_{hj}u_j+b_{hj}v_j+c_{hj}u_jv_j),
\qquad
A=\mathbb E\sum_h |w_h||\ell_h|^k .
$$

The quantity $A$ sums the lengths of the individual output vectors before they cancel and averages over words. It is invariant to rescaling a hidden unit and compensating at the readout. With unrestricted width, the least $A$ at error at most $0\le\delta<1$ is

$$
\boxed{(1-\sqrt\delta)M_k,\qquad
M_k=\frac{2^{k/2}}{k!}\mathbb E|S_k|^k
=\frac{\sum_{r=0}^k\binom{k}{r}|k-2r|^k}{2^{k/2}k!}.}
$$

Here $S_k$ sums $k$ independent fair signs. Just the two extreme values give $M_k\ge 2(k/\sqrt2)^k/k!$, so this cost is exponential. At $k=16$ the minimum for zero error is about 30,471. At $k=32$ it is about **4.00 billion**.

## Proof

Fix one unit and drop its index. Set $\rho_j=\sqrt{a_j^2+b_j^2}$. The target averages to zero over each slot. In the expansion of $\ell^k$ every slot must occur at least once for a nonzero correlation, hence exactly once. The product sign is orthogonal to the target's single-symbol character. Consequently

$$
|\mathbb E\bar T\ell^k|=k!\,2^{-k/2}\prod_j\rho_j.
$$

We lower-bound the cost of this correlation in three steps.

1. **Remove the redundant features and the bias.** Flip both signs in every slot at once. The first-harmonic sum $L=\sum_j(a_j u_j+b_j v_j)$ changes sign, while $D=d+\sum_j c_j u_jv_j$ is fixed. Averaging $|L+D|^k$ and $|L-D|^k$ gives at least $|L|^k$ by strict convexity, with equality only if $D=0$. Thus equality in expectation requires $d=c_1=\cdots=c_k=0$.

2. **Replace each pair by a single sign.** Conditional on the sum $x$ from all other slots, average over a symmetric variable with squared value $t$. Its contribution is
   $$\phi_x(t)=\frac{|x+\sqrt t|^k+|x-\sqrt t|^k}{2}.$$
   This is convex in $t$ for integer $k\ge2$. Indeed, with $f(x)=|x|^k$ and $r=\sqrt t>0$ its derivative in $t$ equals half the average of $f''$ over $[x-r,x+r]$. The average of a convex function on such an interval increases with radius, by pairing points equidistant from the center. Here $f''(x)=k(k-1)|x|^{k-2}$ is convex, and strictly convex for $k\ge4$. The result extends to $t=0$ by continuity. Apply Jensen to $t=(a_j u_j+b_j v_j)^2$ with mean $\rho_j^2$. Replacing that slot by $\rho_j$ times a fair sign can only decrease the expected cost. When $k\ge4$, equality requires $a_j b_j=0$.

3. **Equalize amplitudes.** The expectation $\mathbb E|\sum_j \rho_j s_j|^k$ over fair signs is convex and permutation invariant in $\rho$. Averaging all permutations and using arithmetic mean at least geometric mean gives
   $$\mathbb E|\ell|^k\ge\left(\frac{\sum_j\rho_j}{k}\right)^k\mathbb E|S_k|^k\ge\left(\prod_j\rho_j\right)\mathbb E|S_k|^k.$$

Combine the unit bounds and apply the triangle and Cauchy–Schwarz inequalities,

$$
A\ge M_k|\mathbb E\bar T F|\ge M_k(1-\sqrt R).
$$

**Attainment.** Expand $T=e^{-i\pi k/4}2^{-k/2}\prod_j(u_j+i v_j)$ into $2^k$ monomials. For each choice of one sign $s_j$ per slot use

$$
\prod_j s_j=\frac{1}{2^{k-1}k!}
\sum_{\epsilon_1=1,\ \epsilon_2,\ldots,\epsilon_k=\pm1}
\left(\prod_j\epsilon_j\right)\left(\sum_j\epsilon_j s_j\right)^k .
$$

Expanding the powers leaves only terms with every slot present once. The summed absolute contribution of each monomial, including its coefficient, is $2^{-k/2}\mathbb E|S_k|^k/k!$. Multiplying the whole network by $1-\sqrt\delta$ attains both desired values.

**Rigidity.** Equality forces every active unit to have zero coefficients on the extra signs by step 1. For $k\ge4$ it must choose just one sign in each slot by steps 2 and 3. Also $F=(1-\sqrt\delta)T$ by equality in the final bound. Each neuron covers only one of its $2^k$ nonzero, mutually orthogonal degree-$k$ monomials. Thus the required width is at least $2^k$. The construction uses $2^{2k-1}$ units. Determining the minimum width at optimal cost remains open. $\square$

## What numerical problems should we expect?

The theorem gives an average absolute sum for the complex target. For the [histogram implementation](../results/encoding_exact.csv) we record a second diagnostic. Its scalar output is $q\mathbf1\{\text{sum}=0\}-1$. For each fixed tail, sum the absolute contributions across the $q$ choices of first symbol and divide by the summed absolute target $2(q-1)$. Report the **maximum** of this ratio over tails. It reaches $9.62\times10^{33}$ at $q=4,k=16$ and $6.90\times10^{88}$ at $k=32$. This diagnostic and the complex average in the theorem use different targets and aggregations.

The certificate uses exact integers. The large absolute sums expose the implementation to rounding, although they do not determine the realized error of any particular evaluation order. They also give no lower bound on the optimal cost for a ReLU model. Our proof uses the degree restriction when evaluating the target correlation.

Run `python -m experiments.cancellation` to reproduce the bounds and enumerate all words and units of the attaining construction at lengths two through six. The polarization identity also appears in [Marchetti et al., equation 17](https://arxiv.org/pdf/2602.03655). Here it supplies the equality case for the cost inequality.

[Research findings](../README.md)
