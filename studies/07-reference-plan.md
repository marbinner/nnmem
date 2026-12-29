# 07d · Can the rule be recovered for a single query?

[Evidence that prompted this test](07-unseen.md) · [Algebraic controls](07-moments.md)

The 07c result used scores at all unseen inputs, plus the mask. Here we ask what happens with no mask at inference, no other test examples supplied and a small, independently sampled set of **reference symbols**. We also change the code, initialization, depth, activation, optimizer and architecture. This plan was written after seeing 07c and before running the panel below.

## Single-query estimator

Given any function $f$ of three symbols and one reference triple $a$, let $R_j$ replace only slot $j$ with $a_j$. Compute

$$
D_a f(x)=(I-R_1)(I-R_2)(I-R_3)f(x).
$$

Expand the product, giving one evaluation at the actual query and at most seven additional calls. Average this expression over a preselected list of $M$ independent uniform reference triples. The list is fixed for the whole model and independent of its labels and scores. The evaluator needs the input vocabulary and a callable predictor. It can synthesize inputs that happen to be training examples. No additional labels, training mask, test batch, fitted auxiliary parameters or group law enter this rule. It differs from the strictly unseen-only projection in 07c.

Every function ignoring one or more slots cancels in **each** difference. The average over references is $Pf$ for the full interaction projector $P$. For uniform independent query and references, the expected squared distance of the sample average from $Pf$ should be $7\|Pf\|^2/M$ with the norm averaged over all inputs. This prediction is for squared distance on all inputs. It implies no particular top-one accuracy or test-only error.

Compare $M=1,4,16,64$ from the same list. Also use a list of 16 triples given by independent random permutations of the vocabulary in each column. Each symbol occurs once per slot. We expect the more even coverage to reduce the average squared estimation error.

## New neural panel

Use new seeds 7300–7311, three independently renamed slots, renamed outputs and the same 25% mask design as 07c. Pair the masks, reference lists, shuffles and initializations across tasks at a given seed. Use four-bit addition, addition modulo 16, $D_8\times C_2$, $Q_8\times C_2$, Mixed R and a balanced random shuffle. Train on **only the materialized training rows** with PyTorch in float32 on one CPU thread. Use 600 full-batch updates of cross entropy with no weight decay or dropout.

| Setting | Model | Optimizer |
|---|---|---|
| ReLU | One hidden layer, width 256, no bias, default linear initialization | Adam 0.005 |
| Biased | Same with biases | Adam 0.005 |
| GELU | As Biased, GELU activation | Adam 0.005 |
| Deep | Two hidden ReLU layers of width 256, biases | Adam 0.005 |
| SGD | As Biased | SGD 0.2, momentum 0.9 |
| Attention | Symbol and position embeddings, one pre-norm transformer encoder block of width 32, four heads and a 64-unit GELU feedforward, final layer norm, flattened linear classifier | Adam 0.005 |

There are 432 fits. Use standard PyTorch initializations. Evaluate the planned step 600 even when the model has yet to fit. Keep every outcome. For each report training accuracy, raw, fully centered and unseen-only accuracy, the label-only completion $L$, all five reference estimates, the squared distances to $Pf$ and the calibrated squared error of $L+NF/8$. The scaling was selected after 07c. It is fixed for the new panel.

## Predictions

1. On four-bit addition with the first setting, mean raw test accuracy below 10%, full projection above 70%, unseen-only above 60%, and mean normalized error for $L+NF/8$ below 0.75. At this setting expect the same calibrated error above 0.9 for Mixed R.
2. In that same primary condition, mean test accuracy above **50% at 16 independent references** and above 65% at 64 references. Expect mean squared deviation from $Pf$ smaller with the balanced 16 references than with the independent 16.
3. Expect four-bit addition to beat addition modulo 16 in unseen-only accuracy in at least four of the six settings. Expect the shuffle to stay below 10% in mean fully projected accuracy in every setting.
4. Explore the optimizer, architecture and $D_8$ versus $Q_8$ comparisons. There is no prediction that every architecture learns the same hidden rule. In particular check whether a fitting failure explains a weak result.

These tests concern transfer across training choices in the **same** product-domain problem. Strong performance here would leave open transfer to incomplete vocabularies, unequal input frequencies, continuous data or natural sequences.

[Research findings](../README.md)
