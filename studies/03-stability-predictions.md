# 03b · A prediction for instability away from symmetry

This is a follow-up to [03](03-predictions.md). It was written **after** observing sensitivity to addition order at rate 0.1 in the original four-neuron checks. In the following test the seeds, gaps and learning rates are new.

## Prediction

Let $h=1-\sqrt{0.05}$. Take problem A with $b=\delta^{3/4}$, and problem B with $b=C\sqrt{\delta/\sqrt m}$, for $C=1,2$. Set $K=0$ in A and $K=C^2$ in B. Define

$$
w(K,h)=\sqrt{h^2+K^2/4}-K/2,\qquad
\eta_c=\frac{2\delta\sqrt m}{w(K,h)}.
$$

**Local conjecture.** At the target crossing in the invariant subspace, the top eigenvalue of the full loss Hessian, multiplied by $\delta\sqrt m$, tends to $w(K,h)$ as $\delta$ vanishes at fixed width. Its leading direction changes the output component orthogonal to the target pattern. The signed one-step gain in that direction at rate $R\eta_c$ therefore approaches $1-2R$. This is a local prediction about a linearized perturbation. It does not imply a specific time for a noisy run to leave the subspace.

**Motivation.** The output weights grow as the two inputs get closer to a collision or antipodes. A change in the strong input coordinate can then move the orthogonal output component much faster than the fitted component. A fixed learning rate may be too large in that direction even when the restricted trajectory remains smooth.

## Checks

- Estimate the full Hessian from the actual parameters at the first crossing in the symmetric flow. Use widths 4 and 16, seeds 3400–3407 and $j=7,9,11,15,19,23$ with $\delta=2^{-j}$. Report the relative error in normalized curvature and the absolute cosine between the leading eigenvector and the orthogonal output gradient. Cross-check the smooth local prediction with directional finite differences.
- In the original four-neuron discrete implementation, test rates $0.75\eta_c$ and $1.5\eta_c$, seeds 3400–3407, $j=7,9,11$ and the same three cases. Compare a balanced summation tree, serial summation and a balanced tree with the first common-axis initial weight offset by $10^{-10}$. Stop at twice the predicted **flow** time rounded up to whole steps. Record the maximum magnitude of the orthogonal prediction and timeouts. A larger fraction of serial runs with orthogonal magnitude above 0.01 at the higher rate would support the mechanism. We do not assume any ordering for the perturbed initializations because a perturbation can contract before the unstable part begins.
- Investigate the phenomenon outside this deliberately symmetric setup separately. Do not use hardware-dependent floating-point behavior to infer universal mathematical statements.

This test isolates conditioning transverse to a special trajectory. Sharpness near $2/\eta$ in gradient descent is a known phenomenon. See [Cohen et al.](https://arxiv.org/abs/2103.00065) and [Damian et al.](https://arxiv.org/abs/2209.15594). The proposed prediction here concerns an explicit coefficient for this family.
