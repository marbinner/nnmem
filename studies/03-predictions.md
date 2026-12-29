# 03 · Does a vanishing bias change the cost of memorization?

**Prospective predictions.** This file fixes the primary mathematical and numerical questions before runs of this experiment. It follows [the sign-flip observation](02-sign-symmetry.md), which used 32 pairs, independently random labels and a fixed bias. New analyses will be linked separately.

## The intervention

Let $0<\delta<1$, $c=\sqrt{1-\delta^2}$ and draw a fair sign $S$. Use two observations.

| Problem | First observation | Second observation |
|---|---|---|
| A | $(c,\delta), S$ | $(c,-\delta), -S$ |
| B | $(c,\delta), S$ | $(-c,\delta), S$ |

B flips one input together with its label. The two augmented data matrices have identical column Gram matrices. The inputs of A are distance $2\delta$ apart. B has the opposite geometry. The two labels share one random bit. In B the labels are constant. The shared sign makes this a one-bit benchmark. The goal is to isolate one direction, then test the mechanism with many independent labels.

Use $f(x)=m^{-1/2}\sum_j a_j\tanh(p_jx_1+q_jx_2+b)$ and half the **mean** squared loss. The shift $b$ is fixed, all $a_j,p_j,q_j$ train. Initialize $a=0$ and take sign quartets $(\pm p,\pm q)$ with all four combinations. Write $T_A,T_B$ for gradient-flow time to MSE 0.05, or step count multiplied by learning rate for ordinary gradient descent. The symmetry makes both predictions scalar multiples of their targets. We can set $S=1$ by symmetry in $a$. Start the same parameters in both problems.

## Competing predictions

**Frozen initial gradient model.** Because $a=0$, the tangent model is just the initial hidden features with trainable readout. For fixed width and bounded nonzero $p,q$ magnitudes, the target eigenvalue scales like $\delta^2$ in A and $\delta^2+b^2$ in B. If $b=\delta^{3/4}$, it predicts an unbounded $T_A/T_B$ of order $\delta^{-1/2}$.

**Moving features.** My hypothesis is that a small initial output can grow through multiplicative feedback between the output and input weights. At fixed width with the start above, I predict

$$
\lim_{\delta\to 0}\frac{2\delta T_A}{\sqrt m\log(1/\delta)}=1,\qquad
\lim_{\delta\to 0}\frac{2\delta T_B}{\sqrt m\log(1/\delta)}
=\min(1,\max(0,2\gamma-1))
$$

for $b=\delta^\gamma$ and $\gamma>0$. In particular I predict a **finite ratio of 2** at $\gamma=3/4$.

A sharper, riskier prediction probes the transition. Put $b=C\sqrt{\delta/\sqrt m}$, $C>0$, and $h=1-\sqrt{0.05}$. I predict

$$
\frac{2\delta T_B}{\sqrt m}\longrightarrow
\int_0^h\frac{df}{(1-f)\sqrt{f^2+C^4/4}}.
$$

The proposed limit has no fitted constant. A motivation is to approximate each neuron's odd contrast by its argument once the common preactivation shrinks. Hyperbolic growth then gives this integral. The validity of this approximation is part of the question. It must not be assumed in the solver.

## Numerical checks

- Primary flow grid. Use widths 4, 16 and 64. Draw $p$ magnitudes uniformly on $[1/4,1]$, $q$ magnitudes on $[1/2,3/2]$ with NumPy default generators seeded 3000–3007. Reuse the draws across interventions. Use $\delta=2^{-j}$, $j\in\{6,10,14,18,22,26,30\}$. Test $\gamma\in\{1/4,1/2,3/4,1,5/4\}$ and $C\in\{1/2,1,2\}$. Report finite-gap errors as well as trends. A finite grid cannot certify a limit.
- Cross-check the reduced dynamics against direct gradients on the two observations. Compare ordinary simultaneous gradient descent with step 0.1 at least at $m=4$, $j=6,10,14$, for the three $C$ values and $\gamma=3/4$. Report all disagreements and numerical failures.
- Challenge the assumptions. Break the quartet initialization, use a nonzero random readout, vary the activation and optimizer, and test many pairs. These are separate exploratory questions. A failure there limits generality even if the proof for the symmetric case is correct.

## Scope

A theorem about a special initialization or continuous flow is not evidence for arbitrary neural networks. No new result is claimed by this protocol. We will give direct proofs where possible, cite prior work and distinguish analytic statements from exploratory extensions.
