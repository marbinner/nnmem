# 03 · How a weak feature grows in a trainable tanh network

[Problem and predictions](03-predictions.md) · [Numerical study](03-numerics.md) · [Stability prediction](03-stability-predictions.md) · [Additive prediction](03-offset-predictions.md) · [Measurements](03-offset.md)

A feature of size $\delta$ at initialization can make a fixed readout take order $\delta^{-2}$ time. Training the features creates a second mechanism. The readout grows in proportion to the feature, while the feature grows in proportion to the readout. This can turn slow linear growth into exponential growth on a time scale of order $\delta^{-1}$. We can calculate both the growth and a cost of this acceleration in a small nonlinear network.

## Results and assumptions

Take the two tasks in [the protocol](03-predictions.md). In A the input rows are $(c,\pm\delta)$ with $c=\sqrt{1-\delta^2}$ and labels $(1,-1)$. In B the second row and label both flip. A common random label sign does not affect the times. Use half the **mean** squared error and

$$
f(x)=\frac{1}{\sqrt m}\sum_{i=1}^m a_i\tanh(p_i x_1+q_i x_2+b).
$$

Fix the width $m$, initialize the readout to zero, and use quartets $(\pm p,\pm q)$ with fixed finite strictly positive magnitudes. Train all three weights of each unit, keeping the shift $b$ fixed. Let $T$ be the first time the MSE reaches or drops below $(1-h)^2$, for fixed $0<h<1$. In the experiments $h=1-\sqrt{0.05}$.

The statements hold for gradient flow and for simultaneous gradient descent in **exact arithmetic**, counting steps times the learning rate. For each run any fixed $0<\eta\le 1$ is allowed, including rates that depend on $\delta$. All limits below take $\delta\downarrow0$. The results are for this initialization and fixed width. They need no limit of an infinite network.

**1. The speed ratio.** If $b=\delta^\gamma$ with $\gamma>0$,

$$
\frac{2\delta T_A}{\sqrt m\log(1/\delta)}\longrightarrow 1,\qquad
\frac{2\delta T_B}{\sqrt m\log(1/\delta)}\longrightarrow
\min(1,\max(0,2\gamma-1)).
$$

In particular at $\gamma=3/4$ the nonlinear speed ratio tends to **2**. The actual tangent model frozen at initialization has a ratio of order $\delta^{-1/2}$.

**2. The transition.** If $b\to0$ and $\sqrt m\, b^2/\delta\to K\in(0,\infty]$, then in B

$$
b^2T_B \longrightarrow \int_0^h \frac{df}{(1-f)\sqrt{1+4f^2/K^2}} .
$$

At $b=C\sqrt{\delta/\sqrt m}$ this gives the [predicted integral](03-predictions.md) after multiplication by $2/C^2$. At $K=\infty$ the limit is $-\log(1-h)$.

**3. The missing constant.** In A for any $b\to0$, or in B for $\sqrt m\, b^2/\delta\to0$, use the initial coordinates

| Task | $u_i(0)$ | $z_i(0)$ |
|---|---|---|
| A | $c p_i+b$ | $\delta\lvert q_i\rvert$ |
| B | $c p_i$ | $\lvert\delta q_i+b\rvert$ |

Set $r_i=z_i(0)/\delta$. Define

$$
D_i=\sinh^2(u_i(0))\int_0^\infty \exp(-2r_i^2\sinh^2 v)\,dv,\qquad
J=\frac1m\sum_i r_i^2 e^{-2D_i}.
$$

When $r_i=0$ the summand is zero. The following error tends to zero even **without** dividing by a logarithm,

$$
\frac{2\delta T}{\sqrt m}=\log\frac{4h}{(1-h)\sqrt m\,\delta J}+o(1).
$$

**4. Curvature away from the trajectory.** In cases 2 and 3 with finite $K$, using $K=0$ for case 3, let $\lambda$ be the largest eigenvalue of the **full** loss Hessian at the first crossing. Then

$$
\delta\sqrt m\,\lambda\longrightarrow w(K,h)=\sqrt{h^2+K^2/4}-K/2 .
$$

The leading eigenvector approaches the line spanned by the gradient of the output orthogonal to the target. The signed gain of the derivative of one descent step in this eigenvector tends to $1-2R$ at rate $2R\delta\sqrt m/w(K,h)$. This is a local result at a particular time. [Separate checks](03-stability.md) measure what happens to actual perturbed trajectories.

## Proof

### Exact reduction

Write $y$ for the two labels and $y_\perp=(1,-y_2)$. Let $F=y^\top f/2$ and $G=y_\perp^\top f/2$, where $f$ now denotes the two outputs. The loss is $((1-F)^2+G^2)/2$. In A the involution exchanging partners and negating $q,a$ preserves loss and fixes the initial parameters. In B exchange partners and negate $p$. These orthogonal symmetries commute with gradient steps and flow. On the fixed set $G=0$.

For each neuron let $u$ be the common coordinate in the table and start with the signed contrast $\delta q$ in A, $\delta q+b$ in B. Multiply both the contrast and the readout by the initial sign of that contrast. Write $z,a$ for the resulting nonnegative variables. A zero initial contrast gives a stationary unit with zero readout. Oddness of tanh gives

$$
F=\frac1{\sqrt m}\sum_i a_i\psi(u_i,z_i),\qquad
\psi(u,z)=\frac{\tanh(u+z)-\tanh(u-z)}{2}
=\frac{\sinh z\cosh z}{1+\sinh^2u+\sinh^2 z}.
$$

Use $d\tau=(1-F)dt/\sqrt m$ in flow, or $\Delta\tau=\eta(1-F)/\sqrt m$ evaluated at the start of each step. With this convention the exact flow equations, or the **left-endpoint increments** in descent, are

$$
da=\psi\,d\tau,\qquad dz=\delta^2 a\psi_z\,d\tau,\qquad du=c^2 a\psi_u\,d\tau .
$$

The factors $c^2,\delta^2$ are from taking the gradient in the actual trainable weights. At initialization the hidden weight derivatives of the output vanish. By symmetry the target eigenvalue of the normalized initial kernel is $m^{-1}\sum_i\psi_i(0)^2$. It is of order $\delta^2$ in A and $\delta^2+b^2$ in B, by the quartets and bounded initial $u$. This proves the frozen comparison since its residual is exponential in flow and geometric in descent.

### Bounds used in both limits

For $z\ge0$ we have $0\le\psi\le z$, $0<\psi_z\le1$ and

$$
\psi_u=-\beta u\psi,\qquad
\beta=\frac{2\sinh(2u)}{u(\cosh(2u)+\cosh(2z))}\in(0,2].
$$

Use continuous extensions at zero throughout. Before crossing $a,z$ increase weakly and $|u|$ decreases. Indeed in a discrete step the fractional decrease of $u$ is at most $2\eta F(1-F)\le1/2$. These facts also make $F$ monotone up to and including the first crossing.

On the bounded initial range of $u$ and $0\le z\le1$, each of $\psi/z,\psi_z,\beta$ has a positive lower bound. The first two differ from 1 by at most $C(u^2+z^2)$, by smoothness and evenness. There are constants $C,k>0$ such that

$$
|u|\le C\exp(-k a^2).
$$

In flow use $d\log|u|=-c^2\beta a\,da$. In discrete descent use $\log(1-x)\le-x$ and $2\sum a\,\Delta a=a_{\rm end}^2-\sum(\Delta a)^2$. Since $\Delta a\le1$, the subtracted sum is at most $a_{\rm end}$. All constants can be chosen uniformly for sufficiently small $\delta$. The next estimates justify the range $z\le1$ by stopping at its first possible exit.

### The regime of exponential growth

In A take $R_0=\delta$, in B take $R_0=\max(\delta,|b|)$. Suppose $Q=\sqrt m\,R_0^2/\delta\to0$. Put

$$
s=\delta\tau,\qquad X=\delta a/R_0,\qquad Y=z/R_0,\qquad
dX=gY\,ds,\quad dY=lX\,ds,\quad g=\psi/z,\quad l=\psi_z .
$$

Each $Y(0)$ is bounded and at least one is bounded below by a positive constant, by the signed quartets. We can work along any subsequence where $R_0/\delta$ and every $Y(0)$ converge in the extended reals. Call indices with positive limiting $Y(0)$ active for this argument.

Let $L=\log(1/Q)$. Up to the crossing or $s=L/2+D$ for an arbitrary fixed $D$, positivity gives $X+Y\le Y(0)e^s$ in both methods. Thus $z^2\le C R_0^2 e^{2s}=O(e^{2D}\delta/\sqrt m)=o(1)$, including the next step. The integral of $z^2$ over this interval also tends to zero, by the exponential bound. Here and below an integral over the discrete clock means a sum with weights $\Delta s$ at the left endpoints.

For active indices $a\ge k(R_0/\delta)s$, so $\int u^2\,ds$ is bounded independently of $D$ and has uniformly small tails. Write $V=X+Y$ and $\mu=(gY+lX)/V$. Then $dV=\mu V\,ds$ and $0\le1-\mu\le C(u^2+z^2)$. Hence $V\ge k'e^s$ for active indices. In discrete time the total logarithmic expansion error is $O(\max\Delta s\cdot s)=o(1)$ since $\max\Delta s\le\delta$ and $L=O(\log(1/\delta))$.

Both $X$ and $Y$ are comparable to $V$ at late times. More precisely, $P=(Y-X)/V$ obeys $dP/ds=-2P+O(u^2+z^2)$. For descent the same increment formula has an additional $O((\Delta s)^2)$ term by division by $1+\mu\Delta s$. Exponential contraction, vanishing tails of $u^2$ and small $z$ imply $P=o(1)$ as $s\to\infty$ on the intervals considered. This follows by splitting the integral or sum at any fixed late time and then sending that time to infinity.

Now $F=Q\,m^{-1}\sum_i g_i X_iY_i$. The upper bound $F\le C Q e^{2s}$ prevents an early crossing. The lower bound $F\ge k' Q e^{2s}$ at late times forces a crossing for sufficiently large fixed $D$. The constants in the latter bound can be taken independent of $D$ because the integrated $z^2$ error tends to zero for every fixed $D$. Thus $s_*=L/2+O(1)$. At the crossing $F=h+o(1)$ even in descent. Indeed the active $V$ change by a relative $O(\delta)$ in one step, $g\to1$, $P\to0$, and inactive indices contribute $o(1)$ by the upper bound.

### The constant for each neuron

For each active neuron we claim $\int_0^{s_*}(1-\mu)\,ds=D_i+o(1)$. If $r_i\to\infty$, the bound on $a$ just proved gives $\int u^2\,ds=O(\delta/R_0+\max\Delta s)=o(1)$, and $D_i\to0$ by $\sinh v\ge v$.

Otherwise pass to a limit $r_i\to r\in(0,\infty)$, $u_i(0)\to u_0$. On any fixed interval of $s$, the variables $a,\xi=z/\delta,u$ converge to the solution of

$$
\dot a=\xi\operatorname{sech}^2u,\qquad
\dot \xi=a\operatorname{sech}^2u,\qquad
\dot u=-2a\xi\operatorname{sech}^2u\tanh u .
$$

Dots denote derivatives in $s$. This is ordinary continuous dependence on bounded sets, also for Euler steps since their mesh tends to zero. Both $g,l$ tend to $\operatorname{sech}^2 u$. In this system $\sinh^2u=\sinh^2u_0\,e^{-2a^2}$ and $a=r\sinh v,\ \xi=r\cosh v$ with $dv/ds=\operatorname{sech}^2u$. Substituting into $\int(1-\operatorname{sech}^2u)\,ds$ gives exactly the displayed delay. The uniform integral tail bounds extend convergence to the crossing. The optional Bessel expression follows from $2\sinh^2v=\cosh(2v)-1$ and the integral representation of $K_0$.

It follows that $V_i(s_*)=Y_i(0)e^{s_*-D_i}(1+o(1))$ for active indices. The rest have $V_i=o(e^{s_*})$ and $Y_i(0)^2 e^{-2D_i}=o(1)$. Since $P\to0$ on the active indices,

$$
h=(1+o(1))\frac{\sqrt m\,\delta}{4}\,e^{2s_*}J .
$$

For each fixed $v\ge0$, the same estimates give $F(s_*-v)\to h e^{-2v}$, using the preceding mesh point in descent. Convert to physical time by

$$
\frac{\delta T}{\sqrt m}=s_*+\int_0^{s_*}\frac{F}{1-F}\,ds .
$$

The last integral tends to $-\tfrac12\log(1-h)$ by dominated convergence, using $F\le C e^{2(s-s_*)}$ and the pre-crossing bound $1-F\ge1-h$. This proves result 3. The argument applies along a further subsequence of every sequence, so holds without a convergence assumption on the initial ratios.

### The transition and larger shifts

It suffices to consider positive shifts for B, since the quartets also give identical times after changing the sign of $b$. Let $K_\delta=\sqrt m\, b^2/\delta\to K\in(0,\infty]$. Change variables to

$$
r=\sqrt m\, b^2\tau,\quad X=\sqrt m\, b a,\quad Y=z/b,\quad
dX=gY\,dr,\qquad dY=K_\delta^{-2}lX\,dr.
$$

Now $Y(0)\to1$. On any bounded interval stopped at the crossing, a linear growth bound gives bounded $X,Y$ and $z=o(1)$. Also $X\ge kr$, so $a\to\infty$ and $u\to0$ uniformly away from $r=0$. Thus the integrated errors from replacing $g,l$ by 1 vanish. With $\max\Delta r\le b^2$, the integral equations and Gronwall's inequality give uniform convergence to $X=K\sinh(r/K)$, $Y=\cosh(r/K)$, with limits $r,1$ at infinite $K$. This also gives uniform convergence of $F=m^{-1}\sum_i g_i X_iY_i$ to $f=XY$, since $X=O(r)$ near zero. The limit increases strictly through $h$, so the same stopped comparison brackets the crossing and the overshoot vanishes.

Here $df/dr=\sqrt{1+4f^2/K^2}$ and $b^2dt=dr/(1-F)$. This proves result 2. Combining results 2 and 3 with $s_*=L/2+O(1)$ gives result 1.

### Full curvature

Set $D=\delta\sqrt m$. At crossing in the exponential regime we have $a_i=O(D^{-1/2})$ and $z_i=O(\sqrt{\delta/\sqrt m})$. For active indices $z_i/(\delta a_i)\to1$ since $P\to0$. The others have $D a_i^2\to0$. Therefore $D\,m^{-1}\sum a_i^2\to h$. In the transition with $0<K<\infty$ the same quantity tends to $X^2/K$. The identities $XY=h$ and $Y^2-X^2/K^2=1$ give $X^2/K=w(K,h)$. The bounds on $a_i,z_i$ continue to hold.

At $G=0$ the full Hessian is

$$
\nabla F\nabla F^\top+\nabla G\nabla G^\top+(F-1)\nabla^2 F .
$$

The derivative of $G$ with respect to $p_i$ has magnitude $c a_i\psi_z/\sqrt m$ in the sign-adjusted coordinates. All units contributing nonvanishing $D a_i^2$ have $u_i,z_i\to0$. The readout derivatives are bounded and $q_i$ derivatives carry a factor $\delta$. Hence $D\|\nabla G\|^2\to w$. For $F$, the $p_i$ derivatives carry $\psi_u=O(z_i)$ and the other two groups have the same bounds as for $G$. Thus $D\|\nabla F\|^2\to0$. The remaining Hessian term has norm at most a constant times $(1+\max_i a_i)/\sqrt m$ by bounded first and second derivatives of tanh and the neuron block structure.

After scaling by $D$ the Hessian therefore differs in operator norm by $o(1)$ from a rank-one matrix whose eigenvalue tends to $w>0$. The Rayleigh quotient gives both the eigenvalue and the leading eigenvector claim. The update derivative is $I-\eta\nabla^2 L$, proving result 4. $\square$

## Relation to prior work

Hyperbolic growth and learning times in factorized systems have classical precedents, including [Saxe, McClelland and Ganguli](https://arxiv.org/abs/1312.6120). [Jacot, Gabriel and Hongler](https://papers.nips.cc/paper_files/paper/2018/hash/5a4be1fa34e62bb8a6ec6b91d2462f5a-Abstract.html) introduced the neural tangent kernel, and [Chizat, Oyallon and Bach](https://arxiv.org/abs/1812.07956) study when linearization is appropriate. The calculation here concerns the exact finite-width tanh dynamics, the neuron-specific delay, a simultaneous limit of bias and gap, and the curvature in a direction absent from the reduced dynamics. No priority claim is intended.

[Findings](../README.md) · [How instability was tested](03-stability.md)
