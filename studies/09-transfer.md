# 09 · Perfect on triples, wrong on every pair

[Try the length comparison](https://marbinner.github.io/nnmem/?study=words#experiments) · [Predictions before the runs](https://github.com/marbinner/nnmem/blob/9e1bc76/studies/09-predictions.md) · [Exact solutions](09-roots.md) · [Error barriers](09-stability.md)

In 61 of 64 runs a network trained on left-grouped triples got **all 256 binary answers wrong**. Yet the same networks as a group averaged **99.93% on unseen triples** and **99.95% on five-symbol words**. A single labeled pair was enough to recover almost the entire operation, depending on how we used it.

## What did the network learn?

Use 16 symbols, represented as four-bit vectors. The true rule is $x*y=x+P(y)$ for a fixed [Mixed permutation](06-predictions.md#tasks), with bitwise addition. The network learns one bilinear layer with width 32 and reuses it. On L it combines the first two symbols first. On R it combines the last two first. We always give it the correct grouping. It sees one-hot symbols and the final answers of a random 25% of the 4,096 triples. The network receives no bit coordinates or permutation table.

At test time we apply the learned layer successively at new lengths, passing its soft outputs directly to the next step. This tests whether the learned map is a good binary operation. Every binary pair is evaluated. At length three we score all 3,072 unseen inputs per run. At each longer length we sample 8,192 uniform words per seed. All percentages are means over 64 paired seeds.

| Grouping | Extra information | Pairs | Triples | Length 4 | Length 5 | Length 6 | Length 7 |
|---|---|---:|---:|---:|---:|---:|---:|
| L | None | **2.75%** | **99.93%** | 2.72% | 99.95% | 2.73% | 99.96% |
| L | One pair in loss | 13.75% | 99.65% | 15.16% | 99.37% | 16.19% | 99.07% |
| L | One pair to decode | 99.95% | 99.89% | 99.86% | 99.82% | 99.76% | 99.71% |
| R | None | 41.20% | 99.99% | 46.42% | 99.93% | 46.84% | 99.68% |
| R | One pair in loss | 61.54% | 99.74% | 71.70% | 99.13% | 72.75% | 97.54% |
| R | One pair to decode | 100% | 100% | 100% | 100% | 100% | 100% |

Without anchors both models got every training answer right in all runs. With an anchor in the loss, mean training accuracy on triples was 99.74% on L and 99.84% on R. Full error, missed modes and all other recorded quantities are available in the [per-seed data](../results/word_transfer.csv) and [summary](../results/word_transfer_summary.csv).

**The mean hides extreme outcomes.** Without extra information the L model got every pair wrong in 61 runs, every pair right in one, and a mixture in two. R got every pair wrong in 34 runs and every pair right in 26. The independent unit here is a trained model. The many test words share its learned operation. The 2.75% observed average on L is below the symmetry prediction of 6.25% in expectation over initialization and masks. We do not infer systematic below-chance performance from this finite difference.

## Why every other length?

One way to be wrong is to append a constant symbol $a$ after each binary operation, replacing $x*y$ by $x+P(y)+a$. In a left-grouped triple the two copies of $a$ cancel. In a word of even length they do not. With a uniform hidden shift, **all possible odd-length labels together leave four bits unknown**. Even a learner that knows the permutation cannot recover those bits from the odd lengths.

There are more possibilities when the network can pass a vector. The [characterization](09-roots.md) shows that the unit-mass layer may multiply any subset of 15 Walsh coordinates by $-1$. Each sign is applied twice on triples. The resulting 32,768 binary maps all solve every left-grouped triple exactly. The result extends to the unconstrained recurrence used here, with an additional choice for the uniform coordinate that leaves rankings unaffected.

To check this description on trained networks, project each learned binary score tensor onto the nearest signed solution with unit mass. The median **squared distance** normalized by the centered binary target energy was $3.61\times10^{-6}$ for L without anchors. The median number of negative coefficients after rounding to the nearest of $-1,0,1$ was eight. Two imperfect runs raised the mean squared distance to 0.0103. The characterization of exact solutions alone would not imply that training arrives near one.

For R, coefficients obey extra constraints. Only **two** unit-mass vector solutions survive on Mixed. One has the right answers, and the other negates every nonconstant mode. In the latter solution the correct binary class has the **lowest** score on every pair. Only one of the two maps passes actual symbols. The 41.20% observed binary accuracy averages over learned approximate maps. Counting solutions by itself does not predict the probabilities of finding them.

## What a single pair buys

Use the same random labeled pair $a*b=r$ in two ways.

- **One pair in loss.** Train from the same initial weights on the same triples, adding 0.1 times the normalized half squared error on this pair. The learned layer gets its anchor right in 64/64 runs for each grouping.
- **One pair to decode.** Keep the original triple predictor fixed. For L, query $T(a,b,y)$ for all 16 symbols, obtaining guesses for $v_y=r*y$. Then query $T(r,y,z)$ to fill the table entry $(v_y,z)$. Repeat the reconstructed discrete rule at new lengths. For R, reverse the input order and transpose the reconstructed operation.

The second method uses the **Latin property** that every row and column is a permutation. If the oracle is perfect it recovers the binary rule for any such operation with known grouping. It needs at most 272 model predictions and **one** actual pair label. The evaluation uses the model's predicted classes, including on triples that had no training label. No unseen triple answer is supplied. The decoder introduces an explicit structural assumption and does extra computation. It does not change the trained parameters.

| Grouping | Use of the anchor | Accuracy on other 255 pairs | All 256 correct | Only anchor correct |
|---|---|---:|---:|---:|
| L | Loss | 13.41% | 5/64 | **47/64** |
| L | Decode | **99.95%** | **62/64** | 0/64 |
| R | Loss | 61.39% | 37/64 | 16/64 |
| R | Decode | **100%** | **64/64** | 0/64 |

There were zero repeated row or column indices in these reconstructions. On R the decoder recovered all pairs even in the four runs with some mistaken triple predictions. Only the queried triples matter. A different task or choice of anchor could place errors on those queries.

## Prediction record and limits

All six directional predictions in the [plan](09-predictions.md) passed. For unanchored L the two odd accuracies exceeded 95% and the two even accuracies were below 25%. For decoded L the other pairs exceeded 99% and length six exceeded 95%. The loss-versus-decoding comparison and R results were open. The sign pattern hypothesis came from earlier development runs on the same task family.

The [stability result](09-stability.md) proves a positive error barrier for continuous changes between different signed solutions in the centered full-table problem. It does not identify the cause of any particular optimizer's failure here. In particular the anchored model might use partial coverage to fit the anchor locally. Other weights, curricula and representations remain to be tested.

## Reproduce

Use the [06b protocol](06-training-plan.md) with seeds 9100–9163, Adam rate 0.025, width 32 and 600 updates. We train in float32, then evaluate the final factors in float64 to reduce error from repeated application. The two trainable conditions per order give 256 training runs. The 128 decoders bring the total to 384 result rows. Use single-threaded BLAS.

```sh
python -m experiments.roots
python -m experiments.word_transfer
python -m unittest test_roots test_word_transfer
```

[Network implementation](../experiments/table_fit.py) · [Experiment](../experiments/word_transfer.py) · [Research findings](../README.md)
