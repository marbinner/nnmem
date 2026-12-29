# 07c · Does a projected network know more than the labels alone imply?

[First predictions](07-predictions.md) · [Initial study's raw results](../results/below_chance.csv)

## Reason for another test

On the 07 exploratory cross-entropy panel, removing logit terms that depend on fewer than three operands changed accuracy from 2.86% to 88.83% on Mixed L, and from 2.64% to 85.81% on four-bit addition. The two tasks are the same up to independent slot renamings. They are one family of evidence. On Mixed R the change was just 0.24% to 11.86%. Projecting the observed one-hot labels with zeros elsewhere already gives about 21% on all these tasks.

A natural objection is that centering all predictions mixes scores at observed and unobserved locations. It could transfer information directly from the training locations. The following intervention uses **only scores at unseen locations**, requires no correct labels as input, and tests for correlation beyond a sharp affine baseline.

## Algebra of the test

Use $q=16$, $C=I-\mathbf1\mathbf1^\top/q$ and $P=C^{\otimes3}$. Write $S$ for the training rows and $U$ for their complement. Define the minimum-norm completion and the remaining orthogonal projector by

$$
L=P_{:S}P_{SS}^{+}Y_S,\qquad N=P-P_{:S}P_{SS}^{+}P_{S:}.
$$

The range of $N$ consists exactly of functions zero on $S$ with zero sum on each line of the input cube. The rows and columns of $N$ on $S$ are zero. If $F$ denotes network logits, $NF$ ignores their values on $S$. For centered Latin targets $Y$, $Y=L+NY$. Under independent random renamings in each slot any predictor affine in the available labels, with coefficients fixed independently of the renamings and labels conditional on the mask, satisfies $\mathbb E\langle NF,Y\rangle=0$. This claim concerns **unnormalized** inner products. The corresponding statement need not hold for a nonlinear normalization of $F$ or its argmax.

We will record accuracy, squared error, $\langle NF,Y\rangle/\|Y_U\|^2$, and cosine against $NY$ as an evaluation measure. Other controls include $F$, $PF$, $L$, projections of just the training or just the unseen scores with the other entries zeroed, and $L+NF$. We subtract the per-row mean logit from every class for these comparisons. This common offset cannot change an argmax. The data-independent operator $N$ uses the domain, the mask and the assumed line structure. It is a transductive diagnostic.

## Tasks and training

Independently permute the input symbols in each of three slots and use a fresh permutation of the 16 output names as well. Use common permutations, a common random training subset of 1,024 triples and a common weight initialization within each seed. Evaluate **ten** algebraic tasks plus one control.

- The five abelian groups of order 16, namely $C_2^4$, $C_4\times C_2^2$, $C_4^2$, $C_8\times C_2$ and $C_{16}$.
- The dihedral groups of orders 16 and 8 (the latter times $C_2$), the quaternion group of order eight times $C_2$, the 16-element loop of signed octonion units, and the Mixed R operation of [06](06-parentheses.md). All except Mixed R use left grouping.
- A fresh random balanced shuffle of output symbols over all triples. Its line sums need not vanish. Its $L$ is a formal baseline, and the Latin prediction guarantees do not apply.

Use seeds 7200–7211, the ordinary width-256 ReLU MLP from [06b](06-training-plan.md), 600 full-batch float32 Adam steps at rate 0.005, cross entropy and no weight decay. Save the measurements at steps 0, 10, 25, 50, 100, 200, 400 and 600. Use the final checkpoint for the stated comparisons, with all runs included. The panel contains 132 trained networks. A later design can change the architecture, optimizer, table size or training intervention.

## Predictions before confirmation

1. On $C_2^4$ at step 600 I predict mean uncorrected test accuracy below 5%, projected accuracy from $PF$ above 75%, and at least ten of twelve seeds with positive $\langle NF,Y\rangle$.
2. I predict **mean accuracy above 55% from $NF$ alone** on this same task. If the gain requires all the training predictions, this prediction could fail.
3. I predict that $C_2^4$ has higher average accuracy from $NF$ than $C_{16}$, that shuffled labels stay below 10% from $NF$, and that at least one of the other algebraic tasks shows over 30 percentage points of improvement from $F$ to $PF$.
4. Explore the ordering by number of real characters, associativity, and decomposition of the underlying rule. Do not treat the ten hand-selected operations as independent samples of all algebras. Report all exceptions.

No unseen label affects training, projection of scores or checkpoint selection. The earlier 07 panel motivated these tests. It is not part of the new sample.

[Research findings](../README.md)
