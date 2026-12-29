# 03 · A speedup that stops growing

[Proof of the limits](03-proof.md) · [Instability test](03-stability.md) · [Interactive results](https://marbinner.github.io/nnmem/?study=gap#experiments)

The [predictions recorded before these runs](https://github.com/marbinner/nnmem/blob/b07dbbf/studies/03-predictions.md) compare two observations and a trainable tanh network with a fixed hidden shift. Shrinking the input gap and the shift together provides a stringent test of an initial-gradient explanation. Every point on a curve below uses **the same** initialization in the two tasks.

## What changed

Take $c=\sqrt{1-\delta^2}$. A fits opposite labels on $(c,\delta)$ and $(c,-\delta)$. B flips the second input and its label, so the labels agree but the inputs are nearly opposite. This preserves even the joint second moments of the inputs and labels. There is only one independent label bit in either task. The model has no output bias. Both layers train.

The frozen model is the actual linearization at the shared initialization, with a zero readout and mirrored hidden weights in groups of four. At that point only the readout contributes to the gradient. For $b=\delta^{3/4}$ the frozen model predicts a diverging speed ratio. Before training, we predicted a limiting ratio of two for nonlinear flow.

| Gap parameter | Median frozen ratio | Median flow ratio | Range of flow ratios |
|---|---:|---:|---:|
| $2^{-6}$ | 8.57 | 1.905 | 1.473–2.366 |
| $2^{-10}$ | 31.30 | 1.847 | 1.539–2.062 |
| $2^{-14}$ | 122.19 | 1.873 | 1.619–2.020 |
| $2^{-18}$ | 485.77 | 1.898 | 1.681–2.016 |
| $2^{-22}$ | 1,940.10 | 1.916 | 1.727–2.016 |
| $2^{-26}$ | 7,757.39 | 1.928 | 1.762–2.015 |
| $2^{-30}$ | 31,026.57 | 1.937 | 1.789–2.013 |

Each ratio is time in A divided by time in B to reach MSE 0.05. Rows summarize three widths (4, 16, 64) × eight initial draws. The same seed identifiers occur across widths and gaps. This is a deterministic grid check, not 24 independent datasets. A falling ratio relative to the frozen model does not imply that A becomes fast in absolute time. Both problems become slow.

### The crossover

For $b=C\sqrt{\delta/\sqrt m}$ the [proposed integral](03-predictions.md) predicts a constant for $2\delta T_B/\sqrt m$. The maximum absolute relative error across all three values of $C$, widths and starts fell from **25.5%** at $j=6$ to **0.0055% or less** at $j=30$, where $\delta=2^{-j}$. The normalized power-law times can converge much more slowly than these crossover values. See [all numerical results](../results/shrinking_summary.csv). For `power` rows the B columns compare log-normalized time against its predicted limit. For `critical` they compare time without the log divisor against the integral.

## Why a small gap is numerically delicate

We integrate the **nonlinear** flow. Sign symmetry of the initial hidden units makes the two predictions multiples of their label pattern. Each neuron then has an effective common coordinate $u$, contrast $z$, and output weight $a$. After removing the fixed sign of the initial contrast, write

$$
\psi(u,z)=\frac{\tanh(u+z)-\tanh(u-z)}{2}
=\frac{\sinh z\cosh z}{1+\sinh^2 u+\sinh^2 z}.
$$

The second expression avoids subtracting two almost equal numbers. For $F=m^{-1/2}\sum a_i\psi_i$, introduce the time differential $ds=(1-F)dt/\sqrt m$. The exact equations become

$$
\frac{da_i}{ds}=\psi_i,\qquad
\frac{dz_i}{ds}=\delta^2 a_i\partial_z\psi_i,\qquad
\frac{du_i}{ds}=c^2 a_i\partial_u\psi_i .
$$

The [solver](../experiments/shrinking.py) integrates in a constant rescaling of physical time. It evolves the logarithmic attenuation of $\sinh^2 u_i$ to handle its rapid decay. It never inserts the predicted speed ratio or integral into the flow. Sampling only two inputs allows a stringent independent check.

- [Checks](../results/shrinking_checks.csv) against tighter tolerances on 96 runs gave a maximum relative change of $4.21\times10^{-9}$ or less.
- For 48 of these cases with $j=4,6,10$, a separate implicit Radau integration of the **unreduced weights** agreed within $4.33\times10^{-9}$ relative error. An early attempt using a numerical Jacobian stalled on the stiff cases. The final implementation supplies the full analytic Hessian. Both comparisons concern continuous flow, not finite steps.

## An unexpected failure of ordinary summation

We also trained the four-neuron model by simultaneous gradient descent at rate 0.1 in double precision. A direct implementation sums four output terms. We compared `(a+b)+(c+d)` with `((a+b)+c)+d`, using the exact same terms, hidden unit order and initialization.

| $j$ | Tree timeouts | Serial timeouts | Serial runs with large orthogonal output |
|---:|---:|---:|---:|
| 6 | 0/64 | 0/64 | 32/64 |
| 10 | 0/64 | 0/64 | 64/64 |
| 14 | 0/64 | 64/64 | 64/64 |

A timeout means the MSE had not reached 0.05 by six million steps. No inference about eventual convergence follows. Large means the absolute prediction component perpendicular to the target, $|(f_1+f_2)/2|$ in A or $|(f_1-f_2)/2|$ in B, exceeded 0.01 at least once. Each row counts two tasks, four shift settings and eight seeds. At $j=6$ two shift settings coincide. The 0.01 diagnostic and comparison of summation orders are exploratory.

At $j=10$, median serial time divided by flow time was 16.99 in A and 49.46 in B. The symmetric tree stayed within **0.13%** of flow time across all three gaps, with the orthogonal component exactly zero throughout. The tree respects the specific mirrored ordering. It is not a general recommendation for stable neural network training. Different compilers, hardware, summation orders and initializations may give different results. The contrast warrants a [separate prediction about transverse stability](03-stability-predictions.md).

## Reproduce

Use the repository's Python environment and a C++17 compiler for the discrete run. The discrete implementation was tested with GCC 13.3, contraction disabled and no fast math. The flow calculations used NumPy 1.26.4 and SciPy 1.14.1.

```sh
python -m experiments.shrinking
python -m experiments.discrete
python -m experiments.validate_shrinking
python -m experiments.summary03
python -m unittest test_shrinking
```

[Flow runs](../results/shrinking_flow.csv) · [Discrete runs](../results/shrinking_gd.csv) · [Discrete summary](../results/shrinking_gd_summary.csv) · [C++ kernel](../experiments/pair_gd.cpp) · [Research findings](../README.md)
