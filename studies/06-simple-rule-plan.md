# 06d · Which predictions did the readout recover?

This question arose from the [06c intervention](06-rare-plan.md). At width 64 on Quarter, a penalized readout shifted accuracy on unseen triples from 64.03% to 80.63%. The intervention succeeded on average but could have removed a real feature of the operation. We have not examined the models' agreement with the following simpler rule.

## A rival rule

The right-bracketed task uses $x+P(y+P(z))$. Let $A$ denote the **Linear** permutation on all 16 symbols from the [task list](06-predictions.md#tasks). Write $s=y+P(z)$. Consider a model that keeps the correct inner permutation and changes the outer one only,

$$
\hat t=x+A(s).
$$

Here $P$ and $A$ agree on exactly 13 of 16 symbols. They differ only when the high two bits encode 3 and the low two bits are nonzero. The rival has accuracy 81.25% across the full table. It can be implemented with 15 product units, since $A$ distributes over addition. A model that learned only this simpler rule would never solve any of the 768 exceptional triples. Thus matching 81.25% by itself is inconclusive.

## Predictions

Keep [the 06c setup](06-rare-plan.md) and use width 64 on the Quarter R task with new seeds 6200–6215. At 25% coverage and after the Missing readout fit I predict, as averages over the 16 draws,

- at least 95% of all unseen argmax predictions agree with the rival,
- fewer than 15% of unseen exceptions are classified correctly,
- more than 90% of training exceptions were classified correctly by the original model before the readout change.

Report the same measures for every intervention and 50% training coverage. These questions were chosen after seeing the aggregate change reported above.

## Intervention on the labels

For each split of 25%, also train width 64 under three changes to the **observed labels only**, keeping initialization and the data split fixed.

1. **Replace** each exceptional training answer by the rival. This supplies a fully consistent simple task.
2. **Move** the same list of nonzero corrections to random training rows. Choose a uniform subset of training rows of the same size without replacement, independently shuffle the original differences between true labels and rival labels, and add them there. All other training labels follow the rival. This preserves the count and multiset of differences but breaks the systematic connection to the operands.
3. **Shuffle** the list of nonzero corrections over the original exceptional training locations. The locations still depend on the operands.

The last two do not define the original algebra. They probe how the structure of rare departures affects memorization. Score all settings against the original unchanged unseen triples and also against the rival. Compare training accuracy on the changed labels, feature concentration and the generalization changes before and after readout regularization. Do not count this as an independent test of a different operation.

[Research index](../README.md)
