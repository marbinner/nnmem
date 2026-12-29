# 00 · How does one bit enter a differentiable program?

## One scalar, one random label

Take a single constant input. Draw a fair sign $S\in\{-1,+1\}$ **once** and keep it fixed. Train the scalar program $f_\theta=\theta$ from $\theta_0=0$ by full-batch gradient descent with step size $0<\eta<1$ on $\tfrac12(\theta-S)^2$. We give the observer the input, algorithm and initialization, but withhold the label.

**Proposition 1.** The first update contains the whole label bit. Squared error can remain arbitrarily close to its initial value.

**Proof.** The update is $\theta_{t+1}=(1-\eta)\theta_t+\eta S$. Subtract $S$ on both sides and iterate. Thus

$$
\theta_t=[1-(1-\eta)^t]S,\qquad (\theta_t-S)^2=(1-\eta)^{2t}.
$$

At step zero the parameter is constant. At every positive step its sign determines $S$, so $I(S;\theta_t)=H(S)-H(S\mid\theta_t)=1$ bit. Yet $(1-\eta)^2\to 1$ as $\eta\to 0^+$. At $\eta=0.05$ the first step records the bit, while reaching squared error $0.05$ takes 30 steps. $\square$

The result assumes exact arithmetic and an exact observation. The random variable $\theta_t$ takes only two values, even though its numerical type is real. A small separation between these values matters when the observer has finite precision.

## The first update of any differentiable program

Now let $X$ be the known inputs, $F:\mathbb R^d\to\mathbb R^n$ the vector of predictions on $X$, and $b$ a known vector of $n$ signs. The entire target is $Y=S b$. This is still only **one random bit**. We condition throughout on $X,b$ and a known initialization $\theta_0$ independent of the fair bit. Suppose $F(\theta_0)=0$. Write $J_0$ for its parameter Jacobian, $v=b/\sqrt n$ for the unit target direction and

$$
\lambda_b=\|J_0^\top v\|^2 = v^\top J_0J_0^\top v.
$$

This is a directional sensitivity. It need not be an eigenvalue. Use the loss $L=\tfrac12\|F-Y\|^2$ and a positive learning rate.

**Proposition 2.** If $\lambda_b=0$, deterministic full-batch gradient descent remains at initialization for either label and records zero bits. Otherwise the first parameter update contains exactly one bit.

**Proof.** By the chain rule,

$$
\theta_1-\theta_0 = -\eta J_0^\top(F(\theta_0)-S b)
                   = \eta S\sqrt n\, J_0^\top v.
$$

In the zero case, repeating the same computation gives zero at every step. Otherwise the inner product of the update with $J_0^\top v$ has sign $S$. $\square$

This statement is about the **parameters**. A decoder can observe them even when the program's output is a poor numerical estimate of its target. A nonlinear model can also be expressive enough to fit a task but unable to start. For example, $f_{a,c}=ac$ at $(0,0)$ represents either sign elsewhere and has zero gradient at the origin.

### Noisy observation gives a graded notion of memory

Suppose the observer sees $W=\theta_1+Z$, where $Z\sim\mathcal N(0,\sigma^2 I_d)$ is independent and $\sigma>0$. This adds noise to the observation only. Let $\Phi$ denote the standard normal CDF.

**Proposition 3.** The best possible decoding error for the bit is

$$
p_e = \Phi\left(-\frac{\eta\sqrt{n\lambda_b}}{\sigma}\right).
$$

**Proof.** Write $a=\eta\sqrt n\,J_0^\top v$. The two conditional means are $\theta_0\pm a$. Subtracting the two log densities gives $2a^\top(W-\theta_0)/\sigma^2$. Equal priors make its sign the optimal decision. Under $S=+1$ the projection on the unit vector along $a$ has mean $\|a\|$ and variance $\sigma^2$. Symmetry gives the same error under $S=-1$. Equal means give error $1/2$. $\square$

The hard sign decision is a binary symmetric channel with error $p_e$, so it carries $1-h_2(p_e)$ bits. The full noisy vector carries **at least** this much information by data processing. The scale depends on the parameterization and the units in which noise is added. We hold both fixed in comparisons.

## How much information does a low loss require?

Here we change the distribution. Draw $k$ independent fair signs $S_1,\ldots,S_k$. Let $C$ be side information independent of those signs, and $W$ the retained state available to a decoder. Let predictions $\hat S_i$ depend only on $(W,C)$. Define $D=k^{-1}\sum_i\mathbb E[(S_i-\hat S_i)^2]$ and write $h_2$ for binary entropy in bits.

**Proposition 4.** For $0\le D\le 1$,

$$
I(S_1,\ldots,S_k;W\mid C)\ \ge
 k\left[1-h_2\left(\frac{1-\sqrt{1-D}}{2}\right)\right].
$$

**Proof.** Put $m_i=\mathbb E[S_i\mid W,C]$. By the conditional mean squared-error decomposition, $\mathbb E[1-m_i^2]\le\mathbb E[(S_i-\hat S_i)^2]$. Define

$$
g(d)=h_2\left(\frac{1-\sqrt{1-d}}2\right)
=1-\frac{1}{\ln 2}\sum_{j=1}^{\infty}
\frac{(1-d)^j}{2j(2j-1)} .
$$

The series follows by integrating the power series for $\operatorname{atanh}$ and using continuity at the endpoints. Each summand with the minus sign is increasing and concave on $[0,1]$, so $g$ is increasing and concave. Conditional subadditivity, the two-point posterior and Jensen's inequality give

$$
H(S_1,\ldots,S_k\mid W,C)
\le \sum_i\mathbb E[g(1-m_i^2)]
\le k\,g\left(k^{-1}\sum_i\mathbb E[1-m_i^2]\right)
\le k\,g(D).
$$

Subtract from $H(S_1,\ldots,S_k\mid C)=k$. $\square$

**Sharpness.** Send each bit independently through a binary symmetric channel with error $p=(1-\sqrt{1-D})/2$. Decode each received sign multiplied by $1-2p$. Its squared error in expectation is $1-(1-2p)^2=D$ and the mutual information is $k(1-h_2(p))$. This is an information bound for arbitrary encoders. It does not say gradient descent attains it.

At expected MSE 0.05 the state must retain at least **0.902 bits per independent sign**. If it has only $B$ bits of storage, its conditional information is at most $B$. For two labels linked by a known copy-or-flip rule, $k=1$, not 2. One can project the two predictions onto the common sign by averaging them after undoing the flip. Jensen's inequality bounds the projected MSE by the per-example MSE. A single observed training run cannot establish the expectation over random labels.

## What changes after step one?

For a continuously differentiable program along the update segment, let $e_t=F(\theta_t)-Y$, $J_t=J(\theta_t)$ and $\Delta_t=-\eta J_t^\top e_t$. The fundamental theorem of calculus gives the exact identity

$$
e_{t+1}=\left[I-\eta\left(\int_0^1 J(\theta_t+s\Delta_t)\,ds\right)J_t^\top\right]e_t.
$$

For a fixed linear readout the Jacobian is constant, so the identity reduces to an ordinary matrix power. In general the matrix changes over time and need not be symmetric. This is one reason the initial gradient geometry alone may fail to predict training time.

[One scalar, many labels](00b-scalar-code.md) · [Two inputs with the same information content](01-two-inputs.md) · [Research log](../README.md)
