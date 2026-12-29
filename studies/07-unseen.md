# 07c · Recovering the rule from unseen scores alone

[Plan before confirmation](https://github.com/marbinner/nnmem/blob/9a20e28/studies/07-transfer-plan.md) · [All 1,056 checkpoints](../results/unseen.csv) · [Means](../results/unseen_summary.csv) · [Code](../experiments/unseen.py)

An ordinary ReLU MLP learned four-bit addition from a quarter of a table. At step 600 it got **100% on the training triples and 3.10% on new triples**. Uniform guessing gets 6.25%. With the very same weights, a projection of its **unseen scores alone** reached **86.22%**, ranging from 76.66% to 94.73% over 12 new seeds. The shuffled-label control got 6.02% after projection.

Training saw the training answers. The projection received the input grid, the split and the vectors of class scores at unseen locations. It received **no answer labels or training-location scores**. This is a transductive diagnostic. It uses a known property of the task and processes all unseen locations jointly.

## Why do this?

[Earlier](07-scores.md) we found that centering the logits along each axis revealed a surprisingly good classifier. But centering mixes in scores at training examples. A network that only stored the observed answers might get help from the projection itself.

To eliminate that route, assume each input line runs through every answer once. For instance, fixing two operands in $x+y+z$ on a finite group makes the third operand determine the answer bijectively. Let $Y$ be one-hot answers minus $1/q$ in each class. Write $S$ for the observed rows and $U$ for their complement.

Find the closest array of scores to the unseen logits which is zero on $S$ and sums to zero along every input line. Equivalently, **subtract the least-squares fit of every effect that can be explained by one or two operands, fitted on unseen rows only**.

For the equivalence, extend the residual by zero on $S$. Its inner product with a function of any two operands is zero precisely when its sums along the remaining axis vanish. The same holds for each choice of axis. Thus this is the residual of additive regression on the three sets of pair indicators, including an intercept and the one-operand effects in their span. No group-specific features enter this regression.

## An exact null prediction

Write $P=(I-\mathbf1\mathbf1^\top/q)^{\otimes3}$. The projection and a label-only control are

$$
N=P-P_{:S}P_{SS}^{+}P_{S:},\qquad L=P_{:S}P_{SS}^{+}Y_S .
$$

$L$ is the minimum-norm extension of the observations subject to the line constraints. For all Latin tasks $Y=L+NY$. Since the columns of $N$ on $S$ vanish, $NF$ needs only $F_U$. In the [experiment with independent input renamings](07-moments.md), **every predictor affine in the observed answers**, with coefficients independent of the answers and hidden permutations given the mask, satisfies

$$
\mathbb E\langle NF,Y\rangle=0.
$$

Indeed $\operatorname{Cov}(\operatorname{vec}Y)$ is proportional to $P\otimes (I-\mathbf1\mathbf1^\top/q)$ and $NP_{:S}=0$. The statement covers fixed squared-loss kernels at predetermined steps. It makes no zero prediction for top-one accuracy or cosine. A useful score can have a poor scale. We report classification separately.

## A controlled family of eleven tasks

Use $q=16$, independent uniform renamings in the three slots and output, a random mask of 1,024 training and 3,072 test inputs, identical splits, renamings and initial weights across tasks within a seed. The model has 256 ReLUs, concatenated one-hot inputs, no biases, a linear readout, full-batch cross entropy, Adam at 0.005 and no decay. Use seeds 7200–7211 and the planned final step of 600. Every one of the 132 models fit all training labels. The task names and [constructors](../experiments/operations.py) use $D_m$ for the dihedral group **of order $m$**.

Accuracies below are percentages, averaged over models. Scores have their class mean removed at each input. This leaves the argmax unchanged. The maximum gets fractional credit for ties within $10^{-10}$.

| Operation | Raw | All scores $PF$ | Label control $L$ | Unseen scores $NF$ | $L+NF$ | Positive residual alignment |
|---|---:|---:|---:|---:|---:|---:|
| $C_2^4$ | 3.10 | **90.05** | 23.60 | **86.22** | 88.26 | 12/12 |
| $C_4\times C_2^2$ | 1.26 | 55.98 | 23.78 | 50.30 | 53.59 | 12/12 |
| $C_4^2$ | 0.68 | 35.71 | 23.55 | 30.69 | 33.75 | 12/12 |
| $C_8\times C_2$ | 0.75 | 34.51 | 23.47 | 29.73 | 32.70 | 12/12 |
| $C_{16}$ | 0.47 | 24.79 | 23.48 | 21.02 | 23.60 | 12/12 |
| $D_{16}$ | 0.65 | 30.85 | 23.70 | 26.62 | 29.34 | 12/12 |
| $D_8\times C_2$ | 1.16 | 52.41 | 23.69 | 46.81 | 50.29 | 12/12 |
| $Q_8\times C_2$ | 0.96 | 40.64 | 23.23 | 35.53 | 38.76 | 12/12 |
| Signed octonion units | 0.93 | 40.64 | 23.47 | 35.64 | 38.91 | 12/12 |
| [Mixed R](06-parentheses.md) | 0.32 | 11.90 | 23.63 | 9.77 | 11.29 | 12/12 |
| Balanced shuffle | 6.42 | 5.99 | 6.42 | 6.02 | 6.00 | 4/12 |

On $C_2^4$ simply setting training logits to zero and applying $P$ gave 33.09%. Keeping only the training logits gave 13.28%. Both procedures differ from $N$ because the final scores are allowed to spill onto the training set. The mean residual alignment $\langle NF,Y\rangle/\|Y_U\|^2$ was 2.334 for $C_2^4$, and −0.004 on the shuffled control. It can exceed one because logits are unbounded. The mean cosine against $NY$ was 0.615 and −0.0015 respectively.

The full scores are poorly calibrated. For example $NF$ on $C_2^4$ had normalized squared error 11.81 despite its excellent ranking. As an **exploratory** scale check chosen after seeing these runs, $L+NF/8$ gave 0.587 against 0.929 for $L$ alone. The same rescaling gave 1.046 on Mixed R. The [independent follow-up](07-references.md) tests this scaling. It can be reproduced as `linear_error - residual_alignment/4 + residual_power/64` for Latin tasks, since $L$ and $NF$ are orthogonal.

## When does this emerge?

These are all saved checkpoints on $C_2^4$.

| Step | Training | Raw unseen | All scores $PF$ | Unseen only $NF$ |
|---:|---:|---:|---:|---:|
| 0 | 6.26 | 6.16 | 6.16 | 6.13 |
| 10 | 17.92 | 3.26 | 6.96 | 6.35 |
| 25 | 26.11 | 2.16 | 8.87 | 7.67 |
| 50 | 62.96 | 1.11 | 18.71 | 15.72 |
| 100 | 100 | 1.17 | 54.56 | 48.41 |
| 200 | 100 | 1.96 | 78.08 | 72.30 |
| 400 | 100 | 2.73 | 86.95 | 82.44 |
| 600 | 100 | 3.10 | 90.05 | 86.22 |

By step 100 every training answer is correct. From 100 to 600, unseen-only accuracy gains another 37.81 points while uncorrected test accuracy stays below chance.

## What distinguishes the algebras?

Among the five abelian groups, the number of nonconstant real sign characters is 15, 7, 3, 3 and 1 in table order. The large accuracy differences track this count. The two groups with three each differ by just 0.96 points in mean unseen-only accuracy, with a paired standard deviation of 6.23 points. The direction favored $C_4^2$ in 7/12 pairs.

The count alone is incomplete. $D_8\times C_2$ and $Q_8\times C_2$ both have seven nonconstant sign characters. The former won in 10/12 pairs by 11.28 points on average. Conversely, the nonassociative signed octonion task was within 0.11 points of $Q_8\times C_2$ on average, with a paired standard deviation of 7.57 points. These exploratory comparisons motivate tests of how much individual representation components contribute to the logits.

All directional predictions in the [plan](07-transfer-plan.md) passed. The 120 structured cases share masks and initializations within seeds. Their positive residual alignments are descriptive counts, without an independent-trials interpretation. The affine expectation is a mathematical benchmark. Positive results on a finite collection of seeds do not identify a unique learning algorithm. The shuffled labels do not satisfy the Latin assumption.

## Reproduction and audit

Use a single BLAS thread. The tests compare the implicit solver against dense projections including singular cases, perturb training logits and the label control while holding unseen logits fixed, and change every withheld answer in a short training run. The resulting training trajectory stays bit-for-bit identical. They also check associativity where expected, the quaternion subtable of the octonion loop, a Moufang identity, and the means from all 1,056 rows.

```sh
python -m experiments.unseen
python -m unittest test_unseen
```

The projection connects to [functional ANOVA](https://proceedings.mlr.press/v108/lengerich20a.html), [restricted loss for modular addition](https://arxiv.org/abs/2301.05217) and [readout probes](https://arxiv.org/abs/2610.22593). Its pair-indicator space depends only on the domain and mask. See [07d](07-references.md) for new architectures, an inductive variant using a small set of reference inputs and a preselected scale.

[Inspect a real prediction](https://marbinner.github.io/nnmem/algebra.html#scores) · [Research findings](../README.md)
