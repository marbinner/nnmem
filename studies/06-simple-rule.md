# 06d · A gain in accuracy that erased the exceptions

[Prediction before the new runs](https://github.com/marbinner/nnmem/blob/daf09a8/studies/06-simple-rule-plan.md) · [Earlier intervention](06-readout.md) · [All results](../results/simple_rule.csv)

On fresh splits, an output-layer change improved unseen accuracy from **63.38% to 80.68%**. On the subset where the actual rule disagrees with a simpler rule, unseen accuracy fell from **16.19% to 0.91%**. We had specified the rival rule before looking at these runs. After the change, **98.92%** of predictions on unseen triples agreed with it.

All labels come from the algebraic task. The exceptions in this experiment are entirely deterministic. Treating them as noise erases a real part of the rule.

## The two rules

Take symbols consisting of two pairs of bits, encoded as $4a+b$. Let $A$ act on each two-bit coordinate by the permutation $(0,2,3,1)$ in lookup order. The Quarter permutation $P$ does the same thing, except that when $a=3$ it applies that permutation **twice** to $b$. Only three of the 16 symbols differ, since zero stays zero.

For $s=y+P(z)$ compare

$$
\text{actual answer}=x+P(s),\qquad \text{rival}=x+A(s).
$$

Each symbol occurs equally often as $s$. The rival gets exactly 81.25% of the entire table right and gets every exception wrong. It uses the correct operation on the inner pair. It is simpler because $A$ is linear over the binary coordinates. Thus $x+A(y+P(z))=x+A(y)+A(P(z))$ and 15 product units give exact centered scores by the [character construction](06-parentheses.md). Exact scores for the true answer require 99 units. The trained network has 64.

## The three predictions

Use 16 fresh starts and masks (6200–6215), 25% coverage and the same 600 full-batch Adam steps as [before](06-training-plan.md). Then freeze the hidden features and refit the output matrix with the [Missing diagonal penalty](06-readout.md#intervene-on-the-trained-model). It uses only the observed answers and the known input grid. The learner receives no annotation identifying the exceptional triples.

| Quantity | Prediction | Observed mean |
|---|---:|---:|
| Agreement with the rival on unseen triples after refit | ≥95% | **98.92%** |
| Correct on unseen exceptions after refit | <15% | **0.91%** |
| Correct on training exceptions before refit | >90% | **99.87%** |

The means give each seed equal weight. Training and unseen splits have slightly different fractions of exceptions across seeds. The design and comparisons were informed by the earlier aggregate recovery near 81%.

| Coverage | Output weights | All unseen correct | Common cases correct | Exceptions correct | Training exceptions correct | Unseen answers matching rival |
|---|---|---:|---:|---:|---:|---:|
| 25% | Original | 63.38% | 74.31% | 16.19% | 99.87% | 73.57% |
| 25% | Refit | **80.68%** | **99.14%** | **0.91%** | **3.24%** | **98.92%** |
| 50% | Original | 81.67% | 92.76% | 33.97% | 87.07% | 85.45% |
| 50% | Refit | 84.34% | 97.74% | 26.75% | 66.24% | 91.57% |

This effect weakens with more coverage. Even at 25%, these are behavioral comparisons. They do not show that a particular neuron implements the simpler rule, or that the original network had learned a clean decomposition internally.

## Intervening on the labels

At 25% coverage we also changed the **training** answers while keeping the test cases and ground truth fixed. The quantities below are averages of the original network outputs before the readout intervention. A correction is the coordinatewise binary difference between the two answers.

| Observed answers | Training accuracy on supplied answers | Correct on true unseen triples | Unseen error | Mean number of low-coverage units |
|---|---:|---:|---:|---:|
| True rule | 99.98% | 63.38% | 129.14 | 40.25 |
| Rival only | 100% | 81.21% | 0.40 | 7.81 |
| Shuffle nonzero corrections on exceptional rows | 99.97% | 61.16% | 190.89 | 43.88 |
| Move the same corrections to random rows | 98.59% | 57.06% | 670.19 | 47.38 |

A low-coverage unit has less than half the nominal fraction of its squared amplitude on the training set. The shuffled and moved conditions preserve the multiset of corrections, but change their relation to the input symbols. Moving the corrections is especially damaging in this grid. It does not imply that every unstructured target has higher test error than every structured one.

The model trained on the rival alone matched it on **every** unseen triple. This controls for the ability of this architecture and optimizer to learn the rival at this coverage. The 81.21% figure is its accuracy against the true rule on the sampled test splits. The [complete table of results](../results/simple_rule_summary.csv) includes seven interventions besides the original network.

## Reproduce

Run `python -m experiments.simple_rule` and `python -m unittest test_readout` using a single-threaded numerical environment. There are 80 training runs, 640 scored variants and 40 summary rows. The `match_observed_exceptions` field uses the rows where the **original** rule disagrees with the rival, evaluated against the supplied training labels. Test rows always use the original unchanged operation.

[Code](../experiments/simple_rule.py) · [Research findings](../README.md)
