# 11c · Identical Gaussian marginals, exponentially different first gradients

[Single-symbol rate](11-rates.md) · [Which symbols are compatible?](11-encodings.md) · [Certified example](11-calculation.md)

Take two random initializations of a shallow ReLU network. In both, the weights at **each individual position are standard Gaussian**. Both have identity joint covariance on the incoming symbol weights. In one, the positions are independent. In the other, they come from the same random direction transformed by the group. The second law is not jointly Gaussian.

For every compatible character on an algebraic encoding, the second law allows **one gradient step with polynomially many samples and hidden units** to reach any fixed positive squared-error tolerance with high probability, with a scalar calibration. At the independent initialization, even a label-dependent readout with polynomial norm and polynomially many of these fixed features has asymptotically at least the error of predicting zero, with high probability.

The statement is about one step with a zero readout. Later movement of the hidden features in the independent model is an open question. The structured law requires knowledge of the group action on the symbol coordinates. It can be used without knowing which output representation will be tested.

## The two laws

Use the setup of [Study 11](11-rates.md). Take the ambient input space to be exactly the real span of the centered coordinates. In particular the only vector invariant under all left translations is zero. To check this, average a spanning vector $x_g$ over left translations. Its average is the mean of all symbols, which vanishes. The same holds for right translations.

For each unit independently sample a bias $b\sim N(0,k^2)$ with standard deviation $k$, independent of all other draws. Use it in either of these two ways.

1. **Independent positions.** Draw each $w_j$ independently from $N(0,I)$ and use $h(g)=[b+\sum_j w_j^\top x_{g_j}]_+$.
2. **Shared direction and translations.** Draw just one $v\sim N(0,I)$ and $k+1$ independent uniform group elements $a_0,\ldots,a_k$. Put $y_j=a_{j-1}^{-1}g_j a_j$ and evaluate
   $$h_a(g)=\left[b+\sum_{j\ {\rm odd}}v^\top x_{y_j}
   -\sum_{j\ {\rm even}}v^\top x_{y_j^{-1}}\right]_+.$$

All transformations of the incoming directions are orthogonal. Each $w_j$ in the second law therefore has exactly the same marginal Gaussian distribution as in the first. For any two distinct positions, condition on the common direction and all group elements except one endpoint used only by the first of the two positions. Averaging that endpoint makes the first weight zero in expectation and leaves the second unchanged. Thus their cross covariance vanishes even for adjacent positions.

## What does one step learn?

Write $M_h=\mathbb E_g T(g)h(g)$ for the population readout gradient up to sign. The loss is half the mean squared Frobenius error. Initialize every readout matrix at zero, so every incoming gradient vanishes on the first step even when all weights are trainable. Define

$$
\lambda_k=\mathbb E_h\|M_h\|_F^2/d .
$$

In both laws the average population step at learning rate $1/H$, where $H$ denotes the number of hidden units, gives precisely $\lambda_k T(g)$.

**Proof.** For a fixed base unit $h$, random group elements as above give $M_{h_a}=\pi(a_0)M_h\pi(a_k)^*$ by a change of variables in the uniform training distribution. Apply the [averaging identity](11-rates.md#convert-the-signal-into-an-exact-network) with $B=M_h$. It gives $\mathbb E_a h_a(g)M_{h_a}=\|M_h\|_F^2 T(g)/d$. This proves the assertion for the shared law. Independent Gaussian rows are invariant in law under the same transformations, so one may insert extra independent translations in that law without changing the result. $\square$

## Two exact exponential rates

Let $C(v)$ and $\kappa$ be the one-symbol matrix and its supremum in [Study 11](11-rates.md). For $W\sim N(0,I)$ define

$$
a(s)^2=d^{-1}\mathbb E_W\|C(sW)\|_F^2,\qquad a_*=\sup_{s>0} a(s).
$$

Then

$$
\boxed{\lim_{k\to\infty}\lambda_{k,\rm shared}^{1/(2k)}
       =\kappa,\qquad
       \lim_{k\to\infty}\lambda_{k,\rm independent}^{1/(2k)}
       =a_*\le 1/\sqrt2.}
$$

At the centered simplex $x_g=e_g-\mathbf1/q$, **$a_*=1/\sqrt q$ for every nontrivial representation**. In contrast, $\kappa=1$ for all characters there and $\kappa=1/\sqrt d$ for monomial irreducible representations. With independent positions the initial rates on this encoding coincide even though the minimum costs can differ exponentially.

### Shared directions

The single-unit bound gives the upper limit immediately since the maximum slot magnitude is bounded by $X\|v\|$ and has finite second moment, where $X=\max_g\|x_g\|$.

For the lower bound, fix any $0<c<\kappa$. There is a bounded open ball of directions of positive Gaussian probability on which $\|C(v)\|_{\rm op}>c$. On that ball the linear part of the preactivation $L$ without the constant is in $[-Bk,Bk]$ for fixed $B$. The alternation gives $\|\mathbb E_g T(g)e^{iL(g)}\|_{\rm op}\ge c^k$. The exponential integral identity in [Study 11](11-rates.md#find-one-neuron-with-enough-signal) and Cauchy–Schwarz imply

$$
\int_{-Bk}^{Bk}\left\|\mathbb E_g T(g)[L(g)-t]_+\right\|_F^2dt
\ge c^{2k}/(2Bk).
$$

The bias density there is at least a positive constant times $1/k$. Integrating over the ball gives $\lambda_{k,\rm shared}\ge c_B c^{2k}/k^2$ with a fixed positive constant. Taking $c$ up to the supremum proves the limit.

### Independent directions

By simultaneous left translation and Gaussian invariance, $\mathbb E C(sW)C(sW)^*$ commutes with the representation, so it is $a(s)^2 I$. Successive conditioning over independent positions gives

$$
\frac1d\,\mathbb E\left\|\prod_{j=1}^k C(sw_j)\right\|_F^2=a(s)^{2k}.
$$

For $d\ge2$, $a(s)\le\kappa\le1/\sqrt d$. For a character,

$$
a(s)^2=\mathbb E_{g,g'}\operatorname{Re}[\chi(g)\overline{\chi(g')}]\,
e^{-s^2\|x_g-x_{g'}\|^2/2}\le1/2.
$$

Indeed the real factor has mean zero and lies in $[-1,1]$, the exponential is in $[0,1]$, and $\max(0,z)\le(1+z)/2$ on this interval. For the centered simplex the exponential is one on the diagonal and $e^{-s^2}$ everywhere else. Since $\sum_g\pi(g)=0$, the matrix identity then gives $a(s)^2=(1-e^{-s^2})/q$ for any $d$.

Apply the cosine integral for ReLU and the triangle inequality in the space of square-integrable random matrices. The root mean square of the Fourier integrand before division by $s^2$ is at most $a(s)^k$ in normalized Frobenius norm, including a bias of modulus-one phase. Also $a(s)\le s X\sqrt{\mathbb E\|W\|^2}$ by subtracting the zero mean. Integrating the smaller of the two bounds gives $\sqrt{\lambda_{k,\rm independent}}\le C a_*^{k-1}$ for fixed $C$ and $k\ge2$.

For the reverse bound fix $s>0$ with $a(s)>0$. Restrict the random directions to $X\sum_j\|w_j\|\le Bk$. The excluded probability is at most $\exp(-Bk)(\mathbb E e^{X\|W\|})^k$ by Markov's inequality. Choose $B$ large enough for this to be $o(a(s)^{2k})$. The product of Fourier matrices has operator norm at most one. Thus the retained event still contributes at least $a(s)^{2k}/2$ in normalized mean square for all large $k$. Repeat the preceding threshold integration on that event with $e^{isL}$, paying only a fixed factor $s^4$ from the squared second derivative. The resulting lower bound is a positive constant times $a(s)^{2k}/k^2$. Take the supremum over $s$. Both zero-rate cases follow directly from the upper bounds.

## When does the shared signal remain polynomial?

For a compatible character with algebraic coordinates we can strengthen the rate-one limit. By the [projected histogram gap argument](11-encodings.md#1-an-exact-criterion-for-any-fixed-abelian-group), with fixed positive probability a bounded Gaussian direction separates all distinct aggregate vectors by $\Delta$ at least inverse polynomial. For characters we can also **use the same direction in all slots**, taking $L=\sum_j v^\top x_{g_j}$ before translations.

This last choice has the same marginal and joint covariance properties. For a character the signed alternation is optional for the rate proof because $|C(v)^k|=|C(v)|^k$. The polynomial bound also holds for the alternating choice. Map each even symbol to its inverse and give its encoded vector a minus sign. The aggregate becomes a signed count sum, with total signed length fixed by $k$. Equal signed aggregates give a zero-total integer relation and compatibility makes their signed products coincide. Their number is at most $(2k+1)^q$, and the same separation proof applies.

For either choice, on a separating direction let $s_j$ be the projected aggregates, $p_j$ their probabilities and $\chi_j$ the common target on each. The threshold-dependent correlation is

$$
f(t)=\sum_j p_j\chi_j[s_j-t]_+.
$$

It has slope jump $p_j\chi_j$ at $s_j$. In disjoint intervals of radius $r=\min(1,\Delta/3)$ around these knots its squared integral is at least $r^3\sum_j p_j^2/24$. To check the constant, a hinge with unit slope jump on $[-r,r]$ differs from $|t|/2$ by an affine function. The least squared error of $|t|/2$ against an affine function is $r^3/24$, by removing its mean. Summing and using $\sum_j p_j^2\ge1/N$ for $N$ aggregates, then applying the bias density bound, gives $\lambda_{k,\rm shared}\ge c r^3/(kN)$. This is at least inverse polynomial.

## A finite-sample statement

For $m$ independent labeled words $z_i$ and $H$ independent units, use learning rate $1/(H\lambda_k)$ with $\lambda_k>0$. The resulting predictor after the first update is

$$
\widehat F(g)=\frac{1}{Hm\lambda_k}\sum_{h,i} h(g)h(z_i)T(z_i).
$$

It is unbiased. For either law, the normalized second moment of each unscaled summand is at most $C k^4$ uniformly in $g,i$, by Cauchy–Schwarz and fourth moments of the bias and the sum of slot magnitudes. Two summands sharing neither sample nor neuron are independent for fixed $g$. The fraction sharing at least one index is at most $1/H+1/m$. Hence

$$
\boxed{\mathbb E R(\widehat F)\ \le\
\frac{Ck^4}{\lambda_k^2}\left(\frac1H+\frac1m\right).}
$$

With a compatible algebraic character under the shared law this suffices for any fixed error tolerance and failure probability by Markov's inequality, at polynomial sample size and width. The constants may depend strongly on the fixed group and encoding. For two-coordinate phase classification, multiplying all outputs by a common positive scalar preserves the nearest-root prediction. A rate of $1/H$ then needs no knowledge of $\lambda_k$. The squared-error claim uses that scalar calibration.

For the independent law, the sum of squared unit correlations over a polynomial width tends to zero exponentially in expectation. Markov's inequality and Cauchy–Schwarz over the readout columns imply that **every polynomial-norm readout on those features** has vanishing target alignment with high probability. This statement allows the readout to depend arbitrarily on training labels. It gives a limitation on squared error and on positive margins. Classification by infinitesimal differences and later feature learning can evade that conclusion.

[Research findings](../README.md)
