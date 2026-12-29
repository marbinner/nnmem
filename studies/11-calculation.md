# 11d · Verifying a 17-order gap in the first gradient

[Theorem](11-initialization.md) · [Full values](../results/phase_response.csv) · [Interval certificates](../results/phase_certificates.csv)

At length 32, changing the **joint** law of the incoming weights while keeping their Gaussian distribution at each position and their full covariance fixed changes the mean squared population readout gradient by a factor of **$1.21224898206\times10^{17}$** on four-symbol addition. The width, activation, inputs, targets and zero readout are identical. This is a calculation of an expectation before learning. A training speedup of that magnitude does not follow from it.

## What we calculated

Take $x_g=(u_g,v_g,u_gv_g)/2$, using the [four sign pairs](10-encoding.md), and $T(g)=i^{\sum_j g_j}$. These are centered simplex coordinates since $x_g^\top x_h=\mathbf1\{g=h\}-1/4$. Compare the two [initializations](11-initialization.md). In the shared law we use its character variant, with **one common direction** before independent uniform rotations of the alphabet in each slot. Bias standard deviation is $k$ in both laws. We also report the alternating version through length 16 and the analogous comparison on just the first two coordinates.

For a single ReLU $h$ compute $\lambda=\mathbb E_h|\mathbb E_g T(g)h(g)|^2$. This is an expectation of a square. A signed gradient averaged over random rotations would vanish. In the next table the last column is the ratio of the first two numerical columns in reverse order.

| Length | Independent positions | Shared direction | Shared / independent |
|---:|---:|---:|---:|
| 2 | 0.003457 | 0.006578 | 1.90 |
| 4 | $2.488\times10^{-5}$ | $3.603\times10^{-4}$ | 14.49 |
| 8 | $2.516\times10^{-8}$ | $4.686\times10^{-5}$ | 1,862 |
| 12 | $4.970\times10^{-11}$ | $1.572\times10^{-5}$ | 316,305 |
| 16 | $1.231\times10^{-13}$ | $7.384\times10^{-6}$ | 59,972,519 |
| 24 | $1.018\times10^{-18}$ | $2.588\times10^{-6}$ | $2.542\times10^{12}$ |
| 32 | $1.023\times10^{-23}$ | $1.240\times10^{-6}$ | $1.212\times10^{17}$ |

The ratio of root mean squares at 32 is about $3.48\times10^8$. The absolute size of the larger squared signal is still small. For example, the calibrated population step in [11c](11-initialization.md) would multiply the **average** over units by about 806,613. Finite width and sample fluctuations matter. The theorem is an asymptotic existence guarantee with potentially high polynomial costs.

There is an important interaction with the input geometry. On the two-sign plane at length 32 the corresponding values were $1.027\times10^{-23}$ and $3.162\times10^{-15}$. With independent positions, adding the third coordinate actually **slightly reduced** the squared signal at each checked length. With the shared direction, adding the same coordinate raised the length-32 signal by roughly 392 million times.

## Integrating out the random weights

For two zero-mean Gaussian preactivations with variances $A,B$ and covariance $C$, the expected product of their positive parts is

$$
K(A,B,C)=\frac{\sqrt{AB-C^2}+C(\pi-\arccos(C/\sqrt{AB}))}{2\pi}.
$$

This is the [first-order arc-cosine kernel](https://papers.nips.cc/paper/2009/file/5751ec3e9a4feab575962e78e006250d-Paper.pdf) with the normalization for an unscaled ReLU. Thus $\lambda$ averages $K$ over **two independent words**, weighted by the real part of the phase difference. The affine kernel term $C/2$ integrates to zero for $k\ge2$ by the zero means on each input line.

**Independent positions.** Conditioning on one word, a matching slot contributes one phase and all three mismatching symbols together contribute minus one. Conditional on a given number of mismatches, the covariance is fixed. Thus

$$
\lambda_{\rm ind}=4^{-k}\sum_{r=0}^k(-1)^r\binom{k}{r}K(V,V,V-r),
\qquad V=k^2+3k/4 .
$$

For the two-sign input $V=k^2+k/2$ instead. The phase-weighted polynomial in the number of flipped signs at one slot is $1-z^2$, since the two one-flip phases cancel and flipping both contributes minus one. Each flip subtracts $1/2$ from covariance, yielding the same formula with this new $V$.

**Shared direction.** Translating an input uniformly only rotates the full-table gradient, leaving its length fixed. Without the translations there is one Gaussian vector multiplying the sum of encoded symbols. For a histogram $m$ of all $k$ symbols, the multiplicity is $k!/\prod_j m_j!$ and its target is $i^{\sum_j j m_j}$. For two histograms $m,n$ the preactivation covariance is $3k^2/4+m^\top n$, including the bias. This gives a double sum over 6,545 histograms at length 32. The [general implementation](../experiments/phase_response.py) instead convolves the target phase into integer vector sums, also covering the two-sign and alternating cases.

## Why trust a number this small?

- The standard calculation uses 75 and 110 decimal digits for the alternating difference on the independent side. The two values round to the same binary64 number. The shared sum uses integer Gram entries and extended precision after dropping the vanishing affine term.
- A [separate implementation](../experiments/phase_certificate.py) uses direct multinomial counts and the full kernel, including the affine term. It evaluates both expectations and their ratio with 224-bit Arb ball arithmetic. It checks that the resulting balls lie inside the stated integer intervals times powers of ten. It groups by simultaneous cyclic rotations and identical pairs of inner product and norm. The certificate covers the **three-coordinate, common-direction case** at the eight lengths in the CSV.
- At length 32 the lower and upper endpoints for the ratio are $1{,}212{,}248{,}982{,}062\times10^5$ and $1{,}212{,}248{,}982{,}065\times10^5$. The [test suite](../test_phase_groups.py) verifies the reported values against these intervals. It independently builds the entire word-by-word Gaussian kernel through length four for all six combinations of input and initialization.

Run `python -m experiments.phase_response` with `mpmath==1.3.0`. The independent verifier needs the optional `python-flint==0.8.0` and runs with `python -m experiments.phase_certificate`. Run `python -m unittest test_phase_groups` for the short checks. Higher precision matters because these are differences of positive kernel values many orders larger than the answer.

[Compare the gradient curves](https://marbinner.github.io/nnmem/algebra.html#gradient) · [Research findings](../README.md)
