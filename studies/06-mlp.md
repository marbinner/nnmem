# 06b · When a network performs below chance on unseen triples

[Predictions and training details](https://github.com/marbinner/nnmem/blob/57c9f47/studies/06-training-plan.md) · [Task](06-parentheses.md) · [Runs](../results/brackets_mlp.csv) · [Checkpoints](../results/brackets_mlp_history.csv) · [Summary](../results/brackets_mlp_summary.csv)

At a quarter of the table, one ordinary ReLU network setting got **every training label right in all eight runs**. On unseen triples its accuracy ranged from **1.04% to 1.86%**. Uniform guessing has expected accuracy **6.25%**.

The results below include the final 144 runs of the [training comparison](06-training.md). We use the same two 16-symbol tasks, with the same input encoding, targets and initial weights within each pair. Only the order of composition changes. L is $(x*y)*z$ and R is $x*(y*z)$, where $x*y=x+P(y)$ and $P$ is the Mixed permutation.

## Same answers scored at two learning rates

One hidden layer receives three concatenated one-hot vectors. Each hidden unit computes a ReLU or cube of the **sum** of three lookups. There is a learned vector readout and no bias. Width is 256, training is full-batch Adam for 600 updates on centered one-hot targets. The cube here is the ordinary activation $u^3$. The exact width calculation for a [corrected cubic](06-parentheses.md) does not characterize this network's entire output.

The columns below give mean top-one accuracy over eight fresh paired seeds (6140–6147). The percentages in the headers refer to the fraction of the 4,096 examples used for training. The test set is the complement of that seed's training subset. At full coverage every triple is a training example.

| Model | Task | 25% train | 25% test | 50% train | 50% test | 100% train |
|---|---|---:|---:|---:|---:|---:|
| ReLU · 0.025 | L | 99.58% | 46.94% | 82.82% | 75.76% | 20.95% |
| ReLU · 0.025 | R | 95.76% | 2.87% | 33.37% | 10.11% | 9.74% |
| ReLU · 0.005 | L | 100% | 13.03% | 100% | 99.99% | 100% |
| ReLU · 0.005 | R | 100% | **1.36%** | 99.99% | 14.38% | 100% |
| Cubic · 0.025 | L | 100% | **100%** | 100% | 100% | 100% |
| Cubic · 0.025 | R | 100% | **6.49%** | 100% | 100% | 100% |

**Memorization and transfer.** The cubic model at 25% coverage makes the distinction particularly clear. It needed a median of 12 and 15 updates to first fit every observed label on L and R respectively. Both got every observed label correct at step 600. One solved every unseen triple, the other was close to the average accuracy of uniform guessing. At 50% coverage the same model solved every unseen triple on both tasks.

**A tradeoff in the ReLU results.** On L at 25% coverage the lower rate improved training accuracy but reduced average test accuracy by almost 34 percentage points. At 50% coverage the same rate change helped on both splits. On R at 25% coverage every run at both rates was below guessing on the unseen set. These observations are exploratory. The table uses a selected operation, the eight draws resample only masks and initialization, and the held-out predictions of a single trained model are dependent.

## Did more data hurt?

Here we score a **fixed** subset, the last 2,048 entries in the permutation of each seed. The model with 50% coverage did not see any of these labels. The model with 100% coverage trained on all of them. Count an inactive unit if its activation is zero on **every** possible input after training. For a ReLU with three lookup vectors $a,b,c$, the exact test is $\max a+\max b+\max c\le 0$.

| ReLU rate | Task | Fixed rows, half shown | Fixed rows, all shown | Mean inactive at half | Mean inactive at all |
|---|---|---:|---:|---:|---:|
| 0.025 | L | **75.76%** | 20.90% | 217.1 | 246.6 |
| 0.025 | R | 10.11% | 9.63% | 216.9 | 248.4 |
| 0.005 | L | 99.99% | 100% | 0 | 0 |
| 0.005 | R | 14.38% | 100% | 0 | 0 |

At the high rate, L did better on the fixed rows when those rows were **excluded from training**, in all eight pairs. R had a much smaller difference with five wins. The full-table failure coincided with at least 240 inactive units in every high-rate run across both orders. Reducing the rate left all units active somewhere and gave perfect full-table classification every time. This supports the two exploratory predictions. The rate changes the whole trajectory, so this experiment alone cannot identify the causal contribution of unit inactivity.

## Why below chance is possible

For any centered Latin table $Y$ each line obtained by varying one operand sums to zero. Therefore **any** score function $A$ that is a sum of terms each ignoring at least one operand satisfies

$$
\sum_{i\in S}\langle A_i,Y_i\rangle = -\sum_{i\notin S}\langle A_i,Y_i\rangle.
$$

To prove it, sum each term along its missing coordinate. Thus a positive training correlation for that part of a model necessarily produces a negative correlation on the rest. A ReLU MLP can also have terms involving all three inputs. This identity suggests a mechanism to test, with two caveats. It does not give an argmax accuracy bound and does not tell us how much of a particular network's prediction lies in each part.

## Reproduce

Run `python -m experiments.brackets mlp`, then `python -m experiments.summary06 mlp` in a single-threaded numerical environment. The validator checks configurations, all checkpoint counts, full versus split accuracy and the common evaluation rows. The summary also includes training and unseen normalized squared errors. A failure to hit a target by step 600 is recorded as `-1` in the run table.

[Network code](../experiments/table_fit.py) · [Main training study](06-training.md) · [Research findings](../README.md)
