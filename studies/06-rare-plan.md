# 06c · Which features cause the extreme scores on unseen triples?

The [operator panel](06-training.md#a-second-panel-across-six-operations) found much worse generalization on Quarter than Mixed at product width 64. In Quarter the test error averaged 135.13 times the error of predicting zero. Every run was above 90. Our next question is whether a learned feature can place most of its output on locations where the optimizer saw no labels.

## A measurable quantity

For the frozen hidden product feature $F_j(x,y,z)=a_j(x)b_j(y)c_j(z)$, let $S$ be the observed triples, $U$ the rest, $p$ the observed fraction, and

$$
v_j=\frac{\sum_{i\in S}F_j(i)^2}{\sum_{i\in S\cup U} F_j(i)^2}.
$$

The denominator is $\|a_j\|^2\|b_j\|^2\|c_j\|^2$. Every sign-valued feature in the [exact solution](06-parentheses.md) has $v_j=p$. A near-zero value means that the feature has little squared amplitude on labeled rows. The quantity uses the known input grid and a training mask. It never requires an answer outside $S$. Its connection to transfer is a hypothesis.

In diagnostic reruns we saw large contributions from features with very small $v_j$. On three additional development seeds (26–28), dropping such terms or fitting a new linear readout often helped on Quarter. Results varied on other operations. This informed the following choices.

## A test of interventions

Hold the trained hidden factors fixed. Write $G_S=F_S^\top F_S$ and $G_U=F_U^\top F_U$. Refit a linear readout by minimizing

$$
\|F_S W-Y_S\|_F^2+\lambda\,\mathrm{tr}(W^\top B W).
$$

Use $\lambda=0.1$. Compare the original output with the following choices. All scales and the cutoff below are fixed for these runs.

| Name | Change |
|---|---|
| Drop | Delete terms with $v_j<p/2$, leave all other weights unchanged |
| Ordinary | $B$ is the identity times the mean diagonal of $G_U$ |
| Observed | $B=(1-p)\operatorname{diag}(G_S)/p$ |
| Whole | $B=(1-p)\operatorname{diag}(G_S+G_U)$ |
| Missing | $B=\operatorname{diag}(G_U)$ |
| Joint | $B=G_U$ |
| Clip | Keep the original prediction direction and cap its norm at $\sqrt{15/16}$ for each triple |

Here $\operatorname{diag}$ zeroes off-diagonal entries. Use the minimum-norm solution for a singular system. This is a comparison of elementary forms of regularization, including one that uses unlabeled locations. Diagonal penalties are related to [adaptive regularization from dropout](https://arxiv.org/abs/1307.1493). We make no claim that these methods are new.

## Predictions before the follow-up

Use the [previous training setup](06-training-plan.md), with fresh paired seeds 6160–6175. Train on 25% of the triples for each of Half, Quarter and Mixed, R only, widths 64 and 256, 600 Adam steps at rate 0.025. Use a common permutation and initialization across operations for each seed and width. Compare every intervention on the same 96 frozen networks.

1. **Primary.** On Quarter at width 64, Missing should reduce the median unseen error by at least a factor of ten relative to the unmodified network (median of paired ratios) and raise mean unseen accuracy by at least 10 percentage points.
2. **Mechanism.** On Quarter at width 64, we predict higher median unseen error after Observed than after Missing. Compare with Whole and Ordinary too. The advantage of separating the missing locations from the entire grid is an open question.
3. **Analytic check.** For Joint the unseen output norm should be at most $\|Y_S\|_F/(2\sqrt\lambda)$, so unseen normalized error is bounded by $(1+\sqrt{p/(4\lambda(1-p))})^2$, irrespective of the task, feature magnitudes or optimization history. This bound allows poor classification.
4. **Limits.** Look for cases where any intervention harms either metric. In particular, a penalty can reduce test error by shrinking output magnitudes without correcting any classes. Report sign changes, accuracy, train and test error, inactive or low-coverage feature counts, and a measure of concentration of the error across test rows.

These runs use the same operations that generated the hypothesis, so success would validate an initialization-and-split effect within this setting. It would not establish transfer to other algebras.

[Research index](../README.md)
