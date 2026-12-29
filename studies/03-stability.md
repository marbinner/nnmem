# 03b · A rate that separates two floating-point outcomes

[Prospective test](https://github.com/marbinner/nnmem/blob/f1b2a15/studies/03-stability-predictions.md) · [Proof](03-proof.md) · [First observation](03-numerics.md#an-unexpected-failure-of-ordinary-summation)

A calculation that respects symmetry can conceal a very sharp direction. This helps explain why changing the order of four additions affected training in [F17](../README.md). At a higher rate, a tiny perturbation made some runs miss the target by the deadline. Exact symmetry hid the problem even at that rate.

## The prediction

At the first crossing of MSE 0.05 in the symmetric flow, let $\lambda$ be the largest eigenvalue of the full loss Hessian. Put $h=1-\sqrt{0.05}$ and

$$
w=\sqrt{h^2+K^2/4}-K/2,\qquad
\eta_c=\frac{2\delta\sqrt m}{w}.
$$

Use A with shift $\delta^{3/4}$ and $K=0$, and B with shift $C\sqrt{\delta/\sqrt m}$ and $K=C^2$ for $C=1,2$. The [theorem](03-proof.md#full-curvature) says $\delta\sqrt m\,\lambda\to w$ as $\delta\to0$. A perturbation in the leading direction is multiplied locally by approximately $1-2R$ at learning rate $R\eta_c$. For $R=0.75$ the predicted multiplier is $-0.5$. For $R=1.5$ it is $-2$. Both reverse the signed disturbance. The second increases its magnitude.

We tested this after observing [the original summation effect](03-numerics.md), using fresh seeds 3400–3407, different gaps and new rates. We reconstruct the full parameters from the nonlinear flow at crossing, evaluate the unreduced Hessian and compute its top eigenvector. The results below include all three conditions, two widths (4 and 16) and eight draws per gap.

| $j$ in $\delta=2^{-j}$ | Largest relative error of predicted curvature, using $w$ as denominator |
|---:|---:|
| 7 | 2.7671% |
| 9 | 0.6981% |
| 11 | 0.1749% |
| 15 | 0.01094% |
| 19 | 0.000684% |
| 23 | 0.0000428% |

Across **288** Hessians, the absolute cosine between the top eigenvector and the gradient of the orthogonal output was at least **0.9999986**. A finite-difference estimate of the signed gain agreed with $1-\eta\lambda$ to within $1.08\times10^{-10}$ in all 576 checks. That comparison tests the derivative calculation. The table above tests the limiting formula.

## Actual discrete training

We ran the original four-neuron gradient descent implementation at $j=7,9,11$. The total budget was twice each symmetric flow time divided by the chosen rate, rounded up to whole steps. For each combination of rate and method there were 72 runs.

| How the four outputs were summed | Rate relative to $\eta_c$ | Orthogonal output exceeded 0.01 | Missed the target by the cap |
|---|---:|---:|---:|
| Tree | 0.75 | 0/72 | 0/72 |
| Serial | 0.75 | 0/72 | 0/72 |
| Tree with one weight perturbed | 0.75 | 0/72 | 0/72 |
| Tree | 1.50 | 0/72 | 0/72 |
| Serial | 1.50 | **72/72** | 51/72 |
| Tree with one weight perturbed | 1.50 | **72/72** | 51/72 |

The tree computes $(a+b)+(c+d)$ in a mirrored unit order. Serial computes $((a+b)+c)+d$. In the perturbed condition we add $10^{-10}$ to the first hidden weight on the common axis before using the tree. The orthogonal output is $(f_1+f_2)/2$ in A and $(f_1-f_2)/2$ in B. We recorded its maximum absolute value until stopping. In every flagged run it exceeded **2.26**, far above the prespecified threshold. In all other runs it stayed below $9\times10^{-12}$.

The 432 runs reuse parameter draws and are **not independent trials**. Large excursions did not always cause a timeout. A timeout gives a lower bound on time to target. The test does not establish divergence, a universal learning-rate boundary, or which summation order to use in general. It probes one small network in double precision. Platform-specific numerical effects can change the outcome.

The phenomenon relates to [Cohen et al. on the edge of stability](https://arxiv.org/abs/2103.00065) and [Damian et al. on self-stabilization](https://arxiv.org/abs/2209.15594). Here the coefficient of the sharp direction can be computed from the gap, bias, width and requested fit. Its effect depends on leaving the symmetry-preserving trajectory.

## Reproduce

Run `python -m experiments.transverse` from the repository root with the normal Python requirements and a C++17 compiler. The recorded runs used GCC 13.3, disabled floating-point contraction and no fast math. The code uses a cap specific to each case. In the discrete table `steps = -1` indicates a timeout.

[Local calculations](../results/transverse_local.csv) · [Discrete runs](../results/transverse_gd.csv) · [Study code](../experiments/transverse.py) · [Research log](../README.md)
