# 09 · Can solving triples determine what happens on pairs?

[Prior experiment](06-training.md) · [Underlying task](06-parentheses.md) · [Related sequential composition study](https://proceedings.mlr.press/v306/marchetti26a.html)

A shared binary network can reuse its operation to evaluate arbitrarily long words. What if its operation is **wrong** and using it twice hides the error? This study separates correctness on the supervised length from recovering the operation, and mathematical identifiability from learning by gradient descent.

## Deductions to check

- For an operation $x*y=x+P(y)$ on four-bit symbols, adding the same symbol $a$ to the result of every binary step has no effect on any odd-length left-grouped word. It changes every answer at every even length if $a$ is nonzero. With a uniformly random hidden $a$, even complete access to all odd lengths leaves the correct output of each even word uniform over 16 possibilities.
- More generally, consider a real bilinear map on one-hot symbols which preserves sums of coordinates on pairs of unit-mass inputs. Require equality of the **entire** left-grouped triple output vector with the correct one-hot answer everywhere. I predict precisely $2^{15}$ possible binary maps, corresponding to independent signs on the 15 nonconstant Walsh characters. Requiring nonnegative intermediate outputs reduces this to 16. Reversing the parentheses should tie the allowed signs together according to a graph determined by $P$.
- With a known grouping and a Latin operation, a single true binary answer and a perfect triple oracle suffice to reconstruct the entire binary table. For L, if $a*b=r$ then first obtain $r*y=T(a,b,y)$ for every $y$. Then $(r*y)*z=T(r,y,z)$ supplies every row since $r*y$ runs through every symbol. This uses only the categorical oracle. The analogous R procedure obtains a column and then all columns.

These are claims about exact maps. The training architecture in [06b](06-training-plan.md) passes soft intermediate vectors without constraining the coordinate sum. We also test what happens for its actual learned weights.

## What informed this design

In the previous experiment the matching tree learned nearly exact left-grouped triple scores with partial coverage. In exploratory runs with seeds 0–2 at widths 32 and 64, its learned binary operation often looked like a sum of signed Walsh terms, with some terms missing under full supervision. Its binary accuracy could be zero. Removing one triple was not a reliable fix at 600 steps. This motivated the predictions below. We have not scored length transfer or the interventions on the reserved seeds.

## Fixed neural comparison

Use Mixed at 25% coverage with seeds **9100–9163**. Use the matching Tree L and Tree R at width 32 for L and R respectively. Keep the [06b](06-training-plan.md) initialization, training masks and 600 full-batch Adam steps at rate 0.025, squared loss, no decay. Draw one random anchor pair per seed uniformly from the 256 ordered pairs. Compare these conditions on the same initialization and training triples.

1. **No anchor.** Use the previously defined triple training alone.
2. **One anchor in the loss.** Add 0.1 times the single anchor's half squared vector error divided by $1-1/16$ to the average triple training objective, from step zero.
3. **One anchor after training.** Take the unmodified network from condition 1 as a discrete triple oracle. Reconstruct the binary table by the two calls above, where each call can be batched. If more than one row or column maps to the same index, average the proposed one-hot answers and take the smallest maximizing index. If no proposal exists use index zero. Report collisions. Evaluate the resulting discrete operation by repeated application.

The first two conditions use soft recurrence at evaluation, applying the learned centered bilinear map and adding the uniform vector after each application. For all three conditions evaluate every binary pair, all training and unseen triples, and 8,192 uniform random words per seed at each length 4, 5, 6 and 7. Pair words between all conditions. Also report accuracy on the other 255 pairs excluding the anchor. Measure distance to the signed Walsh family for L, including a version permitting missing modes. Do not drop bad fits when aggregating.

## Prospective comparisons

For L without an anchor I predict mean held-out triple and length-five accuracies both above 95%, but length-two and length-four accuracies each below 25%. Mean binary accuracy is an average over potentially near-all-or-none runs. A symmetry argument predicts 1/16 in expectation under exact permutation-equivariant training and a uniform mask. The finite runs need not give exactly this mean.

For L with the post-training decoder I predict average binary accuracy excluding the anchor above 99% and length-six accuracy above 95%. The comparison with adding one example to the loss is open. A unique exact solution need not be reached by gradient descent. Report R even if the decoder has lower accuracy, because each wrong triple can propagate through the construction.

Record native predictions and decoded results separately. Use no intermediate expressions from the test set as training data. All results concern these finite tasks, networks and initializations. A sample of 8,192 words within one model is not 8,192 trained models.

[Research findings](../README.md)
