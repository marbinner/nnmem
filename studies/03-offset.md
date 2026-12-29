# 03c · How much does the delay of each neuron explain?

[Predeclared comparison](https://github.com/marbinner/nnmem/blob/6449109/studies/03-offset-predictions.md) · [Proof](03-proof.md) · [Code](../experiments/offset.py) · [Flow](../results/offset_flow.csv) · [Descent](../results/offset_gd.csv)

A leading logarithm for the time to fit two examples misses a finite delay. Accounting for it improved the prediction in **all 672 flow runs and all 288 discrete runs** on the original pair. On the sign-flipped pair it helped in 498/672 and 210/288. For one entire bias schedule the simpler prediction was closer.

## Prediction and control

In problem A the inputs are $(\sqrt{1-\delta^2},\pm\delta)$ with opposite labels. B negates the second input and label. Both use the mirrored tanh initialization of [03](03-proof.md#results-and-assumptions). Let $m$ be the width, $h=1-\sqrt{0.05}$, and $T$ the time to mean squared error 0.05. For descent, time equals updates times 0.1. Write $u_i$ for a neuron's common preactivation and $r_i$ for the absolute contrast divided by $\delta$ at initialization, in the sign-adjusted coordinates of that study.

$$
D_i=\sinh^2(u_i)\int_0^\infty \exp(-2r_i^2\sinh^2 v)\,dv,\qquad
J=m^{-1}\sum_i r_i^2e^{-2D_i}.
$$

Use zero contribution when $r_i=0$. The predicted normalized time is

$$
\frac{2\delta T}{\sqrt m}\ \approx\
\log\!\left(\frac{4h}{(1-h)\sqrt m\,\delta J}\right).
$$

The delay captures time spent with a weak response from the nonlinearity. The control sets $D_i=0$. Both predictions use only the initial state. [Result 3 in the proof](03-proof.md#results-and-assumptions) gives a vanishing additive error for the corrected formula under the stated limiting conditions. The theorem does not assert that the correction helps in every finite run.

## Measured errors

Widths 8, 32, 128, seeds 3700–3707, shifts $\delta^\gamma$ with $\gamma$ equal to 0.625, 0.875, 1 or 1.5, and $\delta=2^{-j}$. Each line pools 192 outcomes. Signed error is measured normalized time minus prediction. The last column gives the median absolute error of the control.

| Method | $j$ | Median signed | Median absolute | 95th percentile absolute | Maximum absolute | Control |
|---|---:|---:|---:|---:|---:|---:|
| Flow | 8 | −0.02383 | 0.02383 | 0.5512 | 0.5972 | 0.3846 |
| Flow | 12 | −0.001396 | 0.001396 | 0.3551 | 0.5483 | 0.3823 |
| Flow | 16 | −0.00008661 | 0.00008661 | 0.1898 | 0.3546 | 0.3749 |
| Flow | 20 | −5.41e−6 | 5.41e−6 | 0.09475 | 0.1898 | 0.3749 |
| Flow | 24 | −3.37e−7 | 3.37e−7 | 0.04652 | 0.09475 | 0.3749 |
| Flow | 28 | −2.09e−8 | 2.09e−8 | 0.02285 | 0.04652 | 0.3749 |
| Flow | 32 | −2.23e−9 | 2.23e−9 | 0.01128 | 0.02285 | 0.3749 |
| Descent | 8 | −0.02377 | 0.02377 | 0.5511 | 0.5972 | 0.3846 |
| Descent | 12 | −0.001388 | 0.001388 | 0.3551 | 0.5483 | 0.3823 |
| Descent | 16 | −0.00008596 | 0.00008596 | 0.1898 | 0.3546 | 0.3749 |

On B with $\gamma=0.625$ the correction lost in **all 168 flow and 72 discrete comparisons**. Here $r_i$ grows, the delays shrink toward zero and the transition parameter $\sqrt m\,\delta^{2\gamma-1}$ vanishes slowly. Both formulas share the same limit in this regime. Six other losses per method occurred for B at $j=8$, $\gamma=0.875$. The large upper tail explains why the tiny median alone gives an incomplete picture. The smallest errors also approach the numerical tolerance of the flow solver.

## Checks

Run `python -m experiments.offset` and `python -m experiments.offset --gd`. The latter compiles [the C++17 solver](../experiments/offset_step.cpp) and can take hours. It computes simultaneous updates on the invariant trajectory, combines duplicate modes, uses a small-argument tanh polynomial and zeroes common coordinates below $10^{-14}$, where their effect on the even response is quadratic. The longest run took 43,796,058 updates. `python -m unittest test_offset` checks the delay by numerical integration, the arithmetic in both tables and the solver against uncompressed updates at a larger gap.

These calculations enforce the symmetry. [Unrestricted training](03-stability.md) can leave this trajectory.

[Research findings](../README.md)
