# 07d · Recovering the hidden rule one query at a time

[Predictions before the runs](https://github.com/marbinner/nnmem/blob/2db83cf/studies/07-reference-plan.md) · [All 432 fits](../results/references.csv) · [Summary](../results/references_summary.csv) · [Code](../experiments/references.py)

Ask a network trained on four-bit addition one new question. Its highest score gave the right answer **2.59%** of the time. Ask related questions, combine the numbers it returns and take the largest component. With 16 balanced reference triples the same networks reached **71.36%**. The method needs only the query, a vocabulary and a callable predictor. The weights stay fixed. It needs no additional answers, split mask, batch of test examples or knowledge of the group operation.

These are 12 new seeds of the primary ReLU experiment. With a single block of self-attention trained on the same task the corresponding numbers were **2.24% and 6.95%**, close to the uniform baseline of 6.25% after correction. Both sets of models got every training answer right.

## How to ask

Take class scores $F(x,y,z)$. For one reference triple $(a,b,c)$ compute

$$
\begin{aligned}
D_{abc}F={}&F(x,y,z)-F(a,y,z)-F(x,b,z)-F(x,y,c)\\
           &+F(a,b,z)+F(a,y,c)+F(x,b,c)-F(a,b,c).
\end{aligned}
$$

Average these vectors over the chosen references before taking the argmax. Any contribution ignoring at least one of the three inputs cancels in every difference. If references are uniform on the cube, the expectation is $PF$ from [07b](07-scores.md), the full three-way interaction. For an operation with every answer occurring once on each input line, the centered target $Y$ satisfies $PY=Y$. This explains the choice of statistic. It does not force the learned scores to contain useful information.

**Independent references** are sampled uniformly with replacement. **Balanced references** use 16 rows with a separate independent random permutation of the vocabulary in each column. Each symbol occurs once in each slot and each triple is marginally uniform. The reference lists are drawn before inspecting scores. The sample code for a single request is `query` in [references.py](../experiments/references.py). A list of length $M$ costs at most $1+7M$ model calls. Calls can include inputs that happened to occur in training. The [07c residual](07-unseen.md) instead uses only unseen scores but requires their whole batch and the split.

## What changed in the primary condition?

Mean and sample standard deviation across the twelve models. Test columns use all 3,072 missing entries per model. Deviation is squared distance from $PF$ over **all** 4,096 inputs, divided by the squared norm of $PF$. Each seed uses one random list of each kind. The independent lists are nested prefixes.

| Scores | Calls up to | Mean unseen accuracy | SD in points | Expected deviation | Measured deviation |
|---|---:|---:|---:|---:|---:|
| Original | 1 | 2.59% | 0.71 | — | — |
| One reference | 8 | 14.11% | 1.21 | 7 | 7.515 |
| 4 independent | 29 | 36.93% | 6.87 | 1.750 | 1.794 |
| 16 independent | 113 | 64.89% | 9.99 | 0.4375 | 0.444 |
| 16 balanced | 113 | **71.36%** | 9.33 | 0.2622 | 0.253 |
| 64 independent | 449 | 78.64% | 8.73 | 0.1094 | 0.106 |
| Center all scores $PF$ | 4,096 | 83.58% | 8.11 | 0 | 0 |

Balancing at 16 references improved both accuracy and deviation in 12/12 primary pairs. Across the entire grid, deviation improved in 431/432 runs and accuracy in 333/432. Outcomes within one seed are dependent. The expected deviations are fixed by algebra, without any assumption about the trained function. The mean over all 432 was 0.4304 for independent and 0.2564 for balanced at 16. These expectations average random lists. Individual fixed lists can give higher or lower values.

## What changed across models and tasks?

All models trained for 600 full-batch cross-entropy updates on the same 25% subset within a seed. Training passed only the observed rows and answers to the optimizer. The slot and output names were independently randomized. Use the six setups in the [protocol](07-reference-plan.md), including a PyTorch implementation and initialization distinct from 07c. The numbers below are test percentages over seeds 7300–7311, with all terms evaluated at the final step. $NF$ fits away pair effects using only unseen scores and the mask. $L$ is the minimum-norm extension of the observed labels satisfying zero line sums. On four-bit addition its mean accuracy was 23.56%.

| Model on four-bit addition | Original | 16 balanced | $PF$ | $NF$ | Normalized error of $L+NF/8$ |
|---|---:|---:|---:|---:|---:|
| One ReLU layer, no bias | 2.59 | 71.36 | 83.58 | 78.71 | 0.631 |
| One ReLU layer, biased | 3.55 | 77.41 | 88.82 | **84.87** | **0.594** |
| Biased GELU | 0.15 | 8.87 | 9.04 | 8.25 | 1.022 |
| Two biased ReLU layers | 0.77 | 22.20 | 26.04 | 22.36 | 1.089 |
| Biased ReLU with momentum SGD | 3.11 | 68.63 | 80.92 | 75.81 | 0.702 |
| One transformer block | 2.24 | 6.95 | 7.05 | 6.27 | 4.679 |

All 432 fits achieved perfect training accuracy by step 456 and at step 600. A failure to fit the training set cannot explain these differences. The transformer has different embeddings, width and parameterization. Its result applies to this one training recipe. The cleanest comparison changes the biased one-layer model's activation alone. It motivates a [longer test and a swap at fixed parameters](07-activation-plan.md).

Here is the same comparison across tasks for **unseen-only residual accuracy**. All groups have order 16. Addition on four bits means coordinatewise addition modulo two. $D_8$ has eight elements. [Mixed R](06-parentheses.md) is Latin and nonassociative. The shuffle preserves label counts and breaks the line property.

| Task | ReLU | With bias | GELU | Two layers | SGD | Attention |
|---|---:|---:|---:|---:|---:|---:|
| Four-bit addition | 78.71 | 84.87 | 8.25 | 22.36 | 75.81 | 6.27 |
| Addition modulo 16 | 20.12 | 19.92 | 6.94 | 9.87 | 17.02 | 5.70 |
| $D_8\times C_2$ | 43.35 | 46.43 | 7.34 | 13.88 | 39.01 | 6.11 |
| $Q_8\times C_2$ | 33.35 | 36.76 | 7.27 | 12.94 | 33.65 | 5.82 |
| Mixed R | 9.70 | 10.03 | 6.62 | 7.95 | 8.85 | 5.98 |
| Balanced shuffle | 6.23 | 6.43 | 6.08 | 6.10 | 6.16 | 6.06 |

All the numerical predictions in the protocol passed. In the primary model $L$ by itself had normalized error 0.9287 on four-bit addition. The scale chosen after 07c lowered this to 0.6305, below 0.75. The same $L+NF/8$ scored 1.0547 on Mixed R, worse than predicting zero. Four-bit addition beat cyclic addition by mean residual accuracy in all six settings, with margins from 0.57 to 64.95 points. For shuffled answers every mean $PF$ accuracy was below 6.5%.

The $D_8$ versus $Q_8$ difference was exploratory. With one ReLU layer the former won in 11/12 pairs each for bias-free, biased and momentum training. With GELU the mean margin was only 0.07 points. The tasks have the same numbers of real one-dimensional characters. Counting those characters alone misses a difference that depends on training.

## Exact error of the query estimator

Let $q\ge2$ be the number of symbols, $k$ the number of slots and $h=PF$. Assume $h\ne0$ and use the uniform squared norm over inputs, summing over output coordinates. For a reference $a$ define $R_{a,j}$ by substituting $a_j$ into slot $j$ and $D_a=\prod_j(I-R_{a,j})$. This is the top [anchored decomposition](https://web.maths.unsw.edu.au/~fkuo/pubs/ksww09-decomp.pdf). Since each term in $F-h$ ignores a slot, $D_a F=D_a h$. Averaging over the reference replaces each $R$ by a line average, giving $h$ exactly.

The expansion of $D_a h$ contains one term per subset of replaced slots. For independent uniform inputs and one independent uniform reference, each term has expected squared norm $\|h\|^2$. Distinct subsets give orthogonal terms in expectation. Average over the query coordinate appearing only in one term, using the zero line sums of $h$. Thus $\mathbb E\|D_aF\|^2=2^k\|h\|^2$. For $M$ independent draws the relative mean squared deviation is

$$
\frac{\mathbb E\|M^{-1}\sum_a D_a F-h\|^2}{\|h\|^2}=\frac{2^k-1}{M}.
$$

For a balanced list of $q$ references, take **two distinct** rows. Each column is a pair of uniform distinct symbols. Averaging the second value of a centered line given the first multiplies that first value by $-1/(q-1)$. Different columns are independent. Therefore the expected inner product for a common replaced subset of size $s$ is $(-1/(q-1))^s\|h\|^2$. Terms for different subsets still vanish. Summing the $q$ diagonal and $q(q-1)$ off-diagonal pairs yields the relative deviation

$$
\boxed{\frac{2^k+(q-1)(1-1/(q-1))^k}{q}-1}.
$$

This sampling scheme is a discrete form of [Latin hypercube sampling](https://doi.org/10.1080/00401706.1979.10489755). Neither formula refers to top-one accuracy or a test-only norm.

## Reproduction

Use PyTorch 2.9.1 CPU, NumPy and SciPy with one thread. Run `python -m experiments.references` and `python -m unittest test_references`. Use `--summarize` to validate the stored grid. [Checks](../test_references.py) enumerate all balanced lists at three symbols through three slots, compare the single-query and batched calculations and recompute the 36 summaries. The [next study](12-plan.md) asks whether any method, including one that chooses queries adaptively, can use fewer calls for a given worst-case error.

[Interactive 07c examples](https://marbinner.github.io/nnmem/algebra.html#scores) · [Research findings](../README.md)
