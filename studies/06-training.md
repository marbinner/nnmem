# 06b · When perfect recall hides a generalization gap

[Follow-up with ordinary ReLU and cubic MLPs](06-mlp.md)

[Fixed training plan](https://github.com/marbinner/nnmem/blob/57c9f47/studies/06-training-plan.md) · [Earlier predictions](https://github.com/marbinner/nnmem/blob/c39c499/studies/06-predictions.md) · [Exact width theorem](06-parentheses.md) · [Paired results](../results/brackets_paired.csv)

We trained on **one quarter of the 4,096 triples** in the Mixed operation. Two widths of the same product network achieved 100% training accuracy on every seed. The 64-unit network scored **94.58%** on unseen right-bracketed triples. The 256-unit network scored **32.22%**. The smaller model won on all 12 paired draws. It took longer to memorize the training labels and lacked the capacity to reproduce all the correct score vectors.

The effect was specific to the bracketing and data coverage. On left-bracketed triples, both widths generalized perfectly at that coverage. On right-bracketed triples with **half** the data, the wider network generalized perfectly. One of our main predictions failed.

## What was held fixed

The symbols are four-bit vectors. Addition means coordinatewise addition modulo two, and $x*y=x+P(y)$ uses the [fixed Mixed permutation](06-predictions.md#tasks). L means $(x*y)*z$. R means $x*(y*z)$. Each input appears once in the full table. For a pair of runs the initialization, ordering of inputs and assignment of triples to training and test are matched. A test triple never appears in training. A **pair** of input symbols can occur in both splits. A stricter split is a separate question.

The network receives one categorical input per position. It has no access to $P$, the arithmetic, any Fourier vectors, or intermediate answers. We compare two sums of products and two models that each learn one binary layer and reuse it twice. Tree L combines $x,y$ first. Tree R combines $y,z$ first. Each binary layer has width 32 and transmits 16 real numbers. No discrete decision occurs in the intermediate layer. The tree models differ from one another only in the direction they read the same three slots. They also have fewer parameters than either shallow product model.

We trained with full-batch Adam for 600 updates, rate 0.025, no weight decay. Accuracy counts correct largest coordinates. Error means squared Euclidean distance to the centered one-hot target averaged over rows, divided by $15/16$. Zero prediction gives error 1. The loss for training is half that value. In particular **accuracy and error measure different things**. All reported final results use step 600, without choosing a checkpoint from test performance.

## Two predictions tested

1. **Supported.** At width 64 with the full table, L reached normalized error 0.05 by the deadline in 12/12 runs. The median first hit was step 29. R reached it in 0/12. The proved lower bound for R is $17/60\approx0.28333$. Its observed mean final error was 0.28576. Both tasks nevertheless ended with 100% training accuracy.
2. **Failed.** At width 256 with 50% coverage, we predicted strictly better average test accuracy on L. The result was a tie. Every one of the 12 paired differences was exactly zero at 100% accuracy. A development run had already suggested a ceiling effect. We kept the original prediction and criterion.

## What surprised us

The contrasts below are secondary or exploratory comparisons within the fixed grid. We chose the headline after seeing the results. Each entry is a mean across seeds 6100–6111. The seeds sample weights and sets of triples for **one operation**.

| Model | L at 25% | R at 25% | L at 50% | R at 50% |
|---|---:|---:|---:|---:|
| Product, width 64 | 100% | **94.58%** | 100% | 98.41% |
| Product, width 256 | 100% | **32.22%** | 100% | 100% |
| Tree L, width 32 | 100% | 7.86% | 100% | 26.67% |
| Tree R, width 32 | 89.47% | **99.98%** | 96.07% | 100% |

Uniform independent guessing gives expected accuracy 6.25%. The 25% split has 1,024 training and 3,072 unseen triples. The 50% split has 2,048 of each.

### Faster fitting, poorer transfer

For R at 25% coverage, width 256 first classified all training rows correctly in a median **14 steps**. Width 64 took **51.5 steps**. Every pair favored the smaller model on final unseen accuracy by between **50.98 and 68.88 percentage points**. Its mean advantage was **62.35 points**. The wider model had much smaller training error.

| Product width | Final train accuracy | Train error | Mean test error | Median test error | Range of test accuracy |
|---|---:|---:|---:|---:|---:|
| 64 | 100% | 0.17436 | 1.29126 | 0.60503 | 93.13–96.13% |
| 256 | 100% | 0.000050 | 2.55348 | 2.56873 | 26.01–42.15% |

The smaller model's mean test error **exceeds 1** despite high accuracy. Its worst seed had test error 4.58. Predicting the correct class often can coexist with poor vector predictions. The smaller model's training error below $17/60$ is feasible because that bound applies to the entire table.

### The architecture can reverse the ranking

At 25% coverage the matching tree won on each task. On R the advantage of Tree R over Tree L ranged from **91.21 to 93.20 percentage points**. The mismatched Tree L got only 63.83% training accuracy on average, so this contrast includes a fitting failure. Its full-data error of 0.84643 is consistent with the [proved lower bound of 11/15](06-parentheses.md#three-consequences-for-learning-experiments). The matching Tree R averaged 100% training accuracy and 99.98% unseen accuracy. Good answers alone cannot show that its intermediate state represents the intended operation.

### More observations sometimes hurt optimization

One result deserves a separate investigation. On L the matching Tree L ended at average normalized error **0.33334** with the full table. It reached the 0.05 target in **0/12** runs. With half the rows it reached the target in **12/12** runs and had average **test** error below 0.000005. Both conditions ended with 100% training accuracy. This is a change in the quality of the output vectors at a fixed budget. It is not evidence that removing examples improves classification in general.

## A second panel across six operations

We repeated the width-64 comparison on every [specified operation](06-predictions.md#tasks), using eight new draws per condition (seeds 6120–6127). Each entry below is an average for **R**. The first two error columns refer to training on the **full table**. The last four columns refer to training on just **25%** of it. The two kinds of error have different denominators and answer different questions.

| Operation | Full error floor | Full error observed | 25% train error | 25% train accuracy | Unseen accuracy | Unseen error |
|---|---:|---:|---:|---:|---:|---:|
| Identity | 0 | <0.00001 | <0.00001 | 100% | 100% | 0.00001 |
| Linear | 0 | <0.00001 | <0.00001 | 100% | 100% | 0.00001 |
| Shear | 0 | 0.00208 | <0.00001 | 100% | 100% | 0.00002 |
| Half | 0 | 0.00208 | <0.00001 | 100% | 99.92% | 0.00816 |
| Quarter | 0.14583 | 0.17760 | 0.00313 | 99.96% | **63.22%** | **135.13** |
| Mixed | 0.28333 | 0.28333 | 0.17163 | 100% | **94.90%** | **0.938** |

The lower bound organized the full-table error quite well, but the last two tasks **reversed order on generalization**. Quarter needs 99 units for exact scores and Mixed needs 132. On the observed quarter of the table, Quarter fit much better by squared error. Off the training set its errors were extreme in every seed, ranging from 92.70 to 191.10. The result is not explained by a single outlier run. At half coverage, unseen accuracy improved to 83.23% for Quarter and 98.30% for Mixed. All six L tasks had 100% unseen accuracy at both fractions.

The names Quarter and Half refer to which inputs the operation treats differently. They are independent of the sampling fraction. Identity is associative, while the other five have the same rate of associativity. The sharp reversal and the unusually large unseen errors are observations selected after examining this panel. They require an independent follow-up.

[All 288 runs](../results/brackets_operators.csv) · [All checkpoints](../results/brackets_operators_history.csv) · [36 conditions](../results/brackets_operators_summary.csv)

## What remains to explain

Finite width changes both representational constraints and optimization. The initialization scale also depends on width to keep initial output scale comparable. The paired observations do not identify which cause explains the gap. We need tests varying width, initialization, regularization, optimizer, corruption, split design and operation. The central question is when the network uses extra capacity to fit individual training rows before learning transferable interactions.

## Reproduce and audit

Set the numerical library thread count to one for the reference CPU runs. From the repository root run

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m experiments.brackets primary
python -m experiments.summary06 primary
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m experiments.brackets operators
python -m experiments.summary06 operators
python -m unittest test_algebra
```

[All 288 runs](../results/brackets_primary.csv) · [2,592 checkpoints](../results/brackets_primary_history.csv) · [24 conditions](../results/brackets_primary_summary.csv) · [Paired comparisons](../results/brackets_paired.csv) · [Training code](../experiments/table_fit.py) · [Validation and aggregation](../experiments/summary06.py)

The `index` field joins runs and checkpoints within a panel. The `steps` column gives the budget. The `step` column gives the checkpoint. First-hit fields equal to $-1$ are right-censored. Empty test metrics mean full coverage. The `second_half` fields evaluate a fixed subset, including in runs where those rows were used for training. The headline uses only the unseen complement. Tests compare all network gradients with finite differences, train with changed held-out labels to check for leakage and verify an exact solution in each tied tree architecture.

[Research index](../README.md)
