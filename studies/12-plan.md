# 12 · How many calls to the trained model does it take?

[Earlier estimator](07-reference-plan.md) · [Target projection](07-scores.md)

In the completed 07d panel, the bias-free ReLU on four-bit addition got 64.89% mean unseen accuracy using 16 independent reference triples. Giving each input symbol equal coverage in each slot raised that to 71.36%. We now ask how much we can recover using a fixed number of calls to a frozen predictor per query. This plan precedes the new training runs.

## A sharper design

The goal is the pure three-way interaction $PF$ of the real-valued scores on the whole product grid. For each query $x$ and slot, leave the actual symbol out of the reference vocabulary. Randomly permute the other 15. With $M\le 15$, evaluate

$$
\left(\frac{15}{16}\right)^3\frac{1}{M}\sum_{j=1}^M
(I-R_{1j})(I-R_{2j})(I-R_{3j})F(x)
$$

where $R_{ij}$ replaces slot $i$ with its $j$th alternative. This costs $1+7M$ distinct calls, including the original query. We can share randomness across all queries by permuting the nonzero displacements modulo 16 once per slot and adding them to that query's symbols. Addition here is on visible token numbers. No hidden symbol map enters the estimator.

Test $M=1,2,4,8,15$. Also test $M=30,60,225$ using triples of indices $(a,a+t,a+2t)$ modulo 15 with $0\le a<15$ and $0\le t<M/15$. For 225, also allowable as a single Latin square, the triples use every pair exactly once. Cache repeated points or count them once, giving $46+4M$ distinct calls for the last three settings. The complete projection uses 4,096 positions.

For $M\le15$ the predicted expected squared deviation, divided by the energy of $PF$ **over all queries**, is exactly $(15/16)^3(1+7/M)-1$. For the longer lists replace $7/M$ by $3/15+4/M$. We believe these are the optimal unbiased risks even for adaptive queries under a worst-case relative squared-error criterion with unrestricted lower-order terms. The prediction of a mean over random lists says nothing exact about top-one accuracy.

## New panel

Use the 07d bias-free one-layer ReLU on **seeds 7500–7511** for four-bit addition, cyclic addition modulo 16, $D_8\times C_2$, $Q_8\times C_2$, Mixed R and the balanced random shuffle. Reuse the 25% split procedure, independent input and output permutations, width 256, default initialization and 600 full-batch Adam updates at 0.005. Pair the lists, masks and initial parameters across tasks within seed. Keep all 72 fits regardless of outcome.

Report raw training, raw unseen, fully centered and all eight single-query unseen accuracies. Use four independent random lists per seed and average them **after computing each accuracy**. This estimates performance of the stated per-query budget. Also test 15 independent uniform references as in 07d without the exclusions and compare normalized deviations on the full domain. Report a second, full-domain score measure for the scaled estimator that minimizes worst-case risk when we allow bias.

1. On four-bit addition predict mean raw accuracy below 10%, above 45% at $M=8$ and above 65% at $M=15$ with the new design.
2. At $M=15$ predict a gain of at least three accuracy points on four-bit addition relative to 15 independent references. Predict smaller full-domain normalized deviation with the new design in each of the six task averages.
3. At $M=225$ predict mean accuracy within two points of full centering on each task. Expect the shuffled control to stay below 10% with every list size.

[Research findings](../README.md)
