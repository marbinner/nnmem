# 07 · Can we explain learning below chance?

[Motivating results](06-mlp.md) · [Related work on kernel lower bounds](https://arxiv.org/abs/2407.12332)

A ReLU MLP trained on 25% of the Mixed R table obtained 100% training accuracy and just 1.36% unseen accuracy, below the 6.25% expected from guessing. The following tests were designed after that observation. We separate limitations of **linear prediction in the labels** from behavior of the trained nonlinear network.

## A prediction about all Latin tables

For a Latin task with $k$ input slots and $q$ symbols, each line formed by varying one slot lists each output exactly once. Put $n=q^k$, $D=(q-1)^k$ and $C=I-\mathbf 1\mathbf 1^\top/q$. Let $P=C^{\otimes k}$ project the input grid onto tensors with every line sum zero. Use centered one-hot outputs $Y$.

Scramble the input symbols by an independent uniform hidden permutation in every slot. For any fixed mask $S$ with $m<n$ entries, I predict that the least possible expected normalized squared error on its complement among affine functions of all observed label coordinates is exactly

$$
\frac{n}{n-m}\left(1-\frac{\operatorname{rank}P_{SS}}D\right).
$$

This should imply that all Latin tables have identical expected squared loss for every fixed linear predictor given the same observation pattern and hidden renaming scheme. It makes no direct prediction of argmax accuracy. We will check the covariance and risk by direct averaging over renamings at small sizes, and compare with the earlier neural results. The label moments through degree three should be identical, with differences possible at degree four.

## A mechanism for the ReLU result

For fitted scores $F$, decompose $F=PF+H$. The residual $H$ contains only terms each missing at least one operand. With $S$ the training set and $U$ the test set, $\langle H_S,Y_S\rangle=-\langle H_U,Y_U\rangle$ exactly on every Latin table.

How much of the network's failure can that identity explain? We will compare the original scores with $PF$, $H$, $-H$ and $-F$. Every transform is evaluated on the full input grid without looking at any test answers. Also test a correction using knowledge of the Latin property. Exclude from each unseen row's guesses every symbol already observed on any of its coordinate lines. This cannot exclude its true answer on a Latin table, but may artificially improve accuracy even for a random guesser. Report the uniform baseline among the remaining choices, and how often the original guess was already excluded. For the non-Latin control, a classifier with no remaining choices falls back to the original score and the baseline to uniform.

## Fixed runs

Use the ordinary width-256 ReLU network in [06b](06-training-plan.md). Train on 25% of all 4,096 triples with paired seeds **7100–7107**. Compare squared loss at rates 0.005 and 0.025 and cross entropy at 0.005, each for 600 full-batch Adam steps with the same initialization and mask protocol. Test six rules on the same triples.

- Left and right Mixed as in [06](06-parentheses.md).
- Addition in four bit coordinates, addition modulo 16, and the dihedral group with 16 elements, on three successive operands.
- A uniform random shuffle of a balanced list of 4,096 labels, freshly sampled by seed. It preserves class counts and usually breaks the line constraints.

Report every condition, including the random control. The main comparisons are for Mixed R with squared loss at rate 0.005.

1. Predict mean training accuracy above 99%, mean unseen accuracy below 3%, and positive training correlation of $H$ with the centered labels in every run.
2. Predict that removing $H$ increases mean unseen accuracy by at least two percentage points. This is uncertain because the full interaction component can contain other artifacts of fitting the observed rows.
3. Predict that more than 75% of unseen top guesses violate an already observed line constraint. Compare with the same quantity for uniform predictions.
4. Treat the other tasks, rates, loss and corrections as exploratory. Generalization measured after using a Latin constraint has access to extra prior knowledge. Compare like with like.

Repetitions estimate variation from initialization and splits, and in the random control from the labels. No example outside the training mask may affect a gradient.

[Research findings](../README.md)
