# 05 · One initial kernel, two incompatible training times

[Predictions committed before training](https://github.com/marbinner/nnmem/blob/6449109/studies/05-predictions.md) · [Code](../experiments/product.py) · [Flow integrals](../results/product_flow.csv) · [All dense runs](../results/product_gd.csv)

A fixed three-factor network trained on two rotated copies of the same input geometry took **128,681 steps on one and 490 on the other**. The datasets have identical labels, identical input Gram matrices, identical joint second moments and the same initial gradient kernel. Even the first parameter update and the predictions immediately after it are identical in exact arithmetic.

This is a constructed example. The point of the construction is that one can explain exactly **which information the initial kernel lost**. The two times diverge at different rates. We give a proof for gradient flow and for actual gradient descent. It is possible to recover the missing information from the second time derivative of the kernel in this family.

## The experiment

Use the [two matrices specified here](05-predictions.md#two-datasets-and-the-same-program). For each block of eight examples, a fair sign determines an alternating pattern of labels. We train all three vectors in

$$
f(x)=(w_1^\top x)(w_2^\top x)(w_3^\top x).
$$

The first vector starts at zero. Each other vector has two possible roles. A feature of size $e$ paired with another of size $e$ gives the same product as a feature of size 1 paired with one of size $e^2$. We keep the initial products fixed at $e^2$ on **every** row. Task A has some rows with two factors of size $e$. Task B spreads the energy so every row has one large and one small factor. The model parameters are the same across tasks. A rotation of the data changes which components they see.

Use half the **sum** of squared errors, simultaneous gradient descent at rate 0.05, and stop at the first step when every example has squared error at most 0.05.

| $e$ | A steps | B steps | A / B | A steps to mean error | B steps to mean error |
|---:|---:|---:|---:|---:|---:|
| $2^{-2}$ | 119 | 88 | 1.35 | 116 | 88 |
| $2^{-4}$ | 498 | 170 | 2.93 | 495 | 170 |
| $2^{-6}$ | 2,008 | 250 | 8.03 | 2,004 | 250 |
| $2^{-8}$ | 8,041 | 330 | 24.37 | 8,037 | 330 |
| $2^{-10}$ | 32,170 | 410 | 78.46 | 32,166 | 410 |
| $2^{-12}$ | 128,681 | 490 | **262.61** | 128,677 | 490 |

In every row, all 16 checks gave the same counts. We used one and four blocks, four independent draws of label patterns and common rotations, and both the original and rotated coordinates. The full implementation trains the parameters with matrix operations. No row decomposition is used in these updates. The checks probe numerical implementation of a deterministic identity. They are not estimates of a frequency in random neural networks.

The continuous model shows the same separation. At $e=2^{-24}$ integrating the scalar equations below gives times **26,353,589 vs 47.59**, a ratio of about **553,805**. This last comparison uses quadrature, not an execution of hundreds of millions of discrete steps.

## What is matched?

Let $X$ have one example per row. Following the [construction](05-predictions.md), denote by $b_A,c_A$ and $b_B,c_B$ the two columns of the eight-row block before the alternating signs are applied. Each column sums to zero. Each pair has inner product $8e^2$. Each column's squared norm is $2(1+e^2)^2$, using $d^2+e^4/d^2=(1+e^2)^2/2$ in B. Thus an orthogonal transformation $O$ fixes the ones vector and maps the first pair of columns to the second. Extend blockwise. Our code uses two reflections per block.

Write $R$ for the diagonal matrix of alternating signs. Then $X_A=R$, $X_B=RO$ and $y=Rs$ with $s$ constant within each block. This gives

$$
X_A X_A^\top=X_B X_B^\top=I,\qquad
X_A^\top X_A=X_B^\top X_B=I,\qquad
X_A^\top y=X_B^\top y=s .
$$

Thus even the augmented column Gram matrices agree. Under half squared loss, **any linear predictor** has identical loss as a function of its parameters on the two datasets. The same is true for any network whose output is linear in $x$ for all parameters.

For the product network at initialization $f=0$ and the only nonzero block of the Jacobian is $e^2 X$. The Jacobians differ. Their kernels $JJ^\top=e^4I$ coincide, as do the loss gradients $(-e^2s,0,0)$. A step at rate $\eta$ gives the same weights and predictions $\eta e^4 y$ for both. Freezing the initial Jacobian predicts exactly equal learning curves. This example concerns the limits of that approximation at finite size, outside any regime where it is guaranteed to be exact.

## The missing quantity

Orthogonality of the rows makes the three projections of the weights onto each row evolve independently of every other row. Absorb the label sign and the initial signs of the two nonzero projections into the coordinates. Our target becomes 1 and the three coordinates $a,B,C$ start at $(0,b,c)$ with $b,c>0,\ bc=e^2$. For prediction $p=aBC$ the exact equations are

$$
\dot a=(1-p)BC,\qquad \dot B=(1-p)aC,\qquad \dot C=(1-p)aB.
$$

The same right-hand sides, multiplied by $\eta$, give the simultaneous discrete increments. This reduction also works with one independent random label **per row**. The equality of $X^\top y$ and of the parameter gradients between tasks then need not hold. The per-row times and identical initial kernels still hold.

In flow, $B^2-a^2=b^2$ and $C^2-a^2=c^2$. Hence with $S=b^2+c^2$,

$$
p(a)=a\sqrt{a^4+Sa^2+e^4},\qquad
\dot p=(1-p)\lambda,\qquad
\lambda=3a^4+2Sa^2+e^4 .
$$

Here $\lambda$ is precisely the row's diagonal entry of the evolving gradient kernel. The cross entries remain zero by orthogonality. In this family

$$
\lambda(0)=e^4,\qquad \dot\lambda(0)=0,\qquad
\ddot\lambda(0)=4Se^4 .
$$

**Consequences.** Even the entire first derivative of the kernel agrees. The mean of its second derivative agrees because the column norms match. Its **per-row** second derivative supplies the missing sum of squares $S$. Together with the initial kernel it determines $b^2,c^2$ up to exchange, hence the whole prediction trajectory, including for discrete updates. This sufficiency statement uses orthogonal examples and the three-factor parameterization.

There is also a strict ordering. At fixed $p>0$ and fixed $e$, put $u=a^2$ so $p^2=u^3+Su^2+e^4u$. Differentiation gives

$$
\left.\frac{\partial\lambda}{\partial S}\right|_p
=2u-\frac{(6u+2S)u^2}{3u^2+2Su+e^4}
=\frac{2u(Su+e^4)}{3u^2+2Su+e^4}>0.
$$

Thus in flow the row with two equal factors is the slowest at any positive target. More imbalance at the same initial product makes the row faster.

## Proof of the asymptotic separation

Let $0<h<1$ be the desired prediction. The experiment uses $h=1-\sqrt{0.05}$. Let $a_h$ solve $p(a_h)=h$. In flow the exact time to $h$ is

$$
T(b,c)=\int_0^{a_h}\frac{da}{(1-p(a))\sqrt{(a^2+b^2)(a^2+c^2)}} .
$$

The piece added by replacing 1 in the numerator with $1/(1-p)$ in the otherwise unweighted integral is $\int_0^{a_h} a/(1-p(a))\,da=O(1)$ since $a_h\le1$. Also $a_h$ stays bounded below for the bounded initial factors here.

- At $b=c=e$ the unweighted integral is $e^{-1}\arctan(a_h/e)$. Thus $e T_A\to\pi/2$.
- For $b\to b_0>0,c=e^2/b$ replacing $1/\sqrt{a^2+b^2}$ by $1/b$ adds a bounded error since their difference is $O(a^2)$. The resulting integral is $b^{-1}\operatorname{asinh}(a_h/c)$, giving $T/\log(1/e)\to2/b_0$.

In B, $d\to1/\sqrt2$, so the limit is $2\sqrt2$. In A the four imbalanced rows take only logarithmic time. The ratio therefore diverges as $\pi/(4\sqrt2\,e\log(1/e))$. Both leading terms are unchanged for the MSE criterion in the experiment. Indeed, half of A consists of identical slow rows, so the MSE crossing is bracketed by their crossings of $1-\sqrt{0.10}$ and $1-\sqrt{0.05}$.

### Fixed-step descent

Take $0<\eta\le0.05$, fixed. Write $t=\eta(1-p)$ at the start of a step and use $+$ for the state afterward. Up to the target the variables are nonnegative, and

$$
B_+^2-a_+^2=(B^2-a^2)(1-t^2 C^2),\qquad
C_+^2-a_+^2=(C^2-a^2)(1-t^2 B^2).
$$

Induction gives $0\le B^2-a^2\le b^2$, $0\le C^2-a^2\le c^2$. Indeed before crossing we then have $a<1$ and $B,C\le\sqrt2$, making the displayed multipliers positive. No step overshoots 1. Expanding $p_+-p$ gives

$$
t[(BC)^2+(aC)^2+(aB)^2]+t^2p(a^2+B^2+C^2)+t^3p^2
\le t(8+5\eta+\eta^2)<1-p .
$$

Here and below we can continue past $h$ with the same bounds for every $p<1$.

For the balanced row $B=C$. Stop first at $a\ge r$ for a small fixed $r>0$ well before $h$. For pre-crossing values of $a$,

$$
B^2-a^2=e^2\prod_{i<k}(1-t_i^2C_i^2)\ge e^2(1-\eta a)
$$

because $\sum t_i C_i^2=a$. Thus $\Delta a=\eta(a^2+e^2)(1+O(r))$ for $e\le r$. On one increment the denominator $a^2+e^2$ changes by a relative $O(r)$. Integrating $1/(a^2+e^2)$ over the increments up to $a\ge r$ gives $\eta N_r(1+O(r))$. The integral times $e$ tends to $\pi/2$ for every fixed $r$. The remaining number of steps is bounded at fixed $r$ since each increment before $h$ is at least $\eta(1-h)r^2$. Send $r\downarrow0$ to obtain $e\eta N_A\to\pi/2$.

For an imbalanced row take the larger factor to be $B$ with initial value $b\to b_0>0$. Now $b\le B\le\sqrt{b^2+a^2}$ and

$$
a_++C_+=(a+C)(1+tB).
$$

Before $a\ge r$, the log growth per step is $\log(1+\eta b)+O(r^2)$ when $c\le r$. The sum starts at $c=e^2/b$ and first reaches a value between $r$ and a constant times $r$ at that crossing. The number of subsequent steps to $h$ is bounded at fixed $r$, since $BC\ge br$. First send $e\to0$ and then $r\to0$. We obtain $N/\log(1/e)\to2/\log(1+\eta b_0)$. In particular

$$
e\eta N_A\to\pi/2,\qquad
N_B/\log(1/e)\to2/\log(1+\eta/\sqrt 2).
$$

This proves the separation at the rate used in the experiment. $\square$

## Checks and limitations

- The largest entrywise absolute discrepancy in any equality checked at initialization or immediately after step one was below $1.56\times10^{-15}$ in the 96 paired cases.
- An independent integration of every trainable weight at $j=2,4,6$ gave times within $1.88\times10^{-11}$ relative error of the reduced calculation, including both thresholds. No dense descent run timed out.
- A different step rule, input correlations, or a nonzero first factor can change the result. A common rotation of data and parameters checks the implementation. It leaves the same relative geometry. There is no claim that a random rotation at a standard initialization typically produces these gaps.
- The $e$ parameter changes the common initialization **between** rows of the table of experiments. Within each pair initialization is identical. Changing $e$ also changes the initial kernel scale. The separation concerns A versus B at the same $e$.

The conservation of squared-weight differences and scale-dependent learning times have close relatives in [deep linear dynamics](https://arxiv.org/abs/1312.6120) and [diagonal linear networks](https://papers.neurips.cc/paper_files/paper/2023/hash/17a9ab4190289f0e1504bbb98d1d111a-Abstract-Conference.html). The purpose here is to isolate the missing variable with matched datasets and a finite-step proof. We make no claim of priority.

Run `python -m experiments.product` to regenerate the results. In `product_gd.csv` empty direct-flow fields mark settings outside the cross-check grid. In `product_flow.csv`, at large separations the already-fitted rows contribute below $10^{-30}$ squared error at the MSE crossing, so `mean_A` uses the slow-row lower bracket to machine precision.

[Research findings](../README.md) · [Next study on products of categorical features](06-predictions.md)
