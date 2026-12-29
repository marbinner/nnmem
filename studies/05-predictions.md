# 05 · What can two matched gradient kernels conceal?

This prediction precedes the study 05 experiments. It proposes an exact construction. We want a quantitative separation that grows without bound even after matching several common diagnostics of memorization. A deliberately small multiplicative model makes it possible to track every changing feature.

## Two datasets and the same program

Write $e\in(0,1)$ for a small parameter. Use blocks of eight orthonormal rows. Each block receives one independent random bit $S$, with prescribed label signs $r=(+,-,+,-,+,-,+,-)$, so $y_i=S r_i$. Use one scalar prediction per row,

$$
f(x)=(w_1^\top x)(w_2^\top x)(w_3^\top x).
$$

All three vectors train. Minimize half the **sum** of squared errors by gradient flow or simultaneous gradient descent. At initialization $w_1=0$. In each block define two columns $b,c$ by the following rows. The entries ± are simultaneous signs, so each displayed pair specifies two rows.

| Rows | A | B |
|---|---|---|
| 1–2 | $\pm(e,e)$ | $\pm(d,e^2/d)$ |
| 3–4 | $\pm(e,e)$ | $\pm(e^2/d,d)$ |
| 5–6 | $\pm(1,e^2)$ | $\pm(d,e^2/d)$ |
| 7–8 | $\pm(e^2,1)$ | $\pm(e^2/d,d)$ |

Take $d^2$ to be the larger root of $t+e^4/t=(1+e^2)^2/2$. Both column pairs have the same Gram matrix and are orthogonal to the ones vector. Set $w_2=b_A,\ w_3=c_A$ for **both** datasets. Let $O$ be any block orthogonal matrix that maps $b_A,c_A$ to $b_B,c_B$ and fixes the ones in each block. Use $X_A=\operatorname{diag}(r)$ and $X_B=\operatorname{diag}(r)O$, repeating the blocks as needed.

**Checks.** The two input row Gram matrices match, the augmented column Gram matrices match, the labels match exactly, and the initial model outputs, loss gradients and full empirical neural tangent kernels match. The common kernel $JJ^\top$ is $e^4 I$. The Jacobian matrices themselves differ. The first gradient step has the same parameters and predictions. The pairing of the two nonzero hidden factors changes. We will also do a common dense orthogonal change of input coordinates and weights to test the implementation.

## Quantitative predictions

Measure the first time at which **every** individual squared error is at most 0.05. For gradient flow I predict

$$
eT_A\to\frac{\pi}{2},\qquad
\frac{T_B}{\log(1/e)}\to 2\sqrt 2 .
$$

For discrete descent at fixed rate $\eta=0.05$, in steps $N$ I predict

$$
e\eta N_A\to\frac{\pi}{2},\qquad
\frac{N_B}{\log(1/e)}\to \frac{2}{\log(1+\eta/\sqrt2)}.
$$

The linearized model predicts equal times. The hypothesis is that balancing two weak factors makes their initial growth slow, while an unequal pair with the same product can grow exponentially. The formula for B may converge slowly because growth at large output takes finite additional time.

## Validation plan

- Use $e=2^{-j}$ for $j=2,4,6,8,10,12,14,16,20,24$ in a per-row calculation of gradient flow. Cross-check direct full-parameter integration at $j=2,4,6$ with one and four blocks. Also check the first time the **mean** squared error drops to 0.05.
- Run direct dense gradient descent at $j=2,4,6,8,10,12$ with one and four blocks, seeds 5500–5503, both in the displayed coordinates and after a common random rotation. Use double precision. Cap at $100/e$ steps and log failures. Retain results by seed. These draws test algebra and implementation. They cannot establish how often this occurs at random initialization.
- Investigate independent bits per **row**, broken orthogonality, perturbations to the zero factor, and other architectures separately. Identify which equalities and speed differences survive. The blocks give independent bits without assuming that all random labelings preserve the augmented moments.

[Research index](../README.md)
