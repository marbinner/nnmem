# 07b · A network can score the right answer below chance and still contain a useful rule

[Predictions before the runs](https://github.com/marbinner/nnmem/blob/9e1bc76/studies/07-predictions.md) · [Theory](07-moments.md) · [All 144 runs](../results/below_chance.csv) · [Summary](../results/below_chance_summary.csv)

An ordinary ReLU network fit every training answer on a three-symbol operation. On unseen inputs it got **2.86%** right, below a uniform guess at **6.25%**. Subtracting means along the three input axes raised accuracy to **88.83%**. No gradient step or unseen answer was used in that transformation.

This was an **exploratory cross-entropy result**. Our main prediction was for another operation with squared loss. That gain was far smaller, from **1.28% to 8.49%**. On the harder task even a simple completion using the training labels alone did better. We report both.

## The intervention

Suppose varying any one operand cycles through all possible answers. We know this property of the task, but the model is not given a multiplication table. For class scores $F(x,y,z,w)$, compute

```python
scores = logits.astype("float64")
for axis in (0, 1, 2):
    scores -= scores.mean(axis=axis, keepdims=True)
guesses = scores.argmax(axis=-1)
```

The input to this code contains one vector for **each possible triple**, including the training inputs. Each step subtracts that axis's mean, separately for each class and each choice of the other two operands. This is a transductive calculation. It requires evaluating the trained function on the input cube. It can use information held in the model's predictions on the training rows.

Let $P=C\otimes C\otimes C$ with $C=I-\mathbf1\mathbf1^\top/q$. This code computes $PF$, the full three-way interaction in the [functional ANOVA decomposition](https://proceedings.mlr.press/v108/lengerich20a.html) on the uniform product grid. The remainder $H=F-PF$ is a sum of functions, each ignoring at least one operand. The centered one-hot targets satisfy $PY=Y$. Thus for the training subset $S$ and its complement $U$,

$$
\langle H_U,Y_U\rangle=-\langle H_S,Y_S\rangle.
$$

This follows by summing along the coordinate each term ignores. If the lower-order part has positive training alignment it has **negative** unseen alignment. Removing it also weakly decreases squared error **over the whole table** by orthogonality. Neither argument guarantees an improvement of top-one accuracy on the missing rows.

## Main test

Use the [Mixed R](06-parentheses.md) operation, $x+P_{\rm mix}(y+P_{\rm mix}(z))$, and train for 600 steps with Adam at 0.005 on 25% of the table. In this section the loss is squared error. Average eight fresh splits and initializations (7100–7107). The model has 256 ReLU units on three concatenated one-hot vectors, with no bias.

| Prediction | Result |
|---|---:|
| Mean training accuracy above 99% | 100% |
| Mean unseen accuracy below 3% | 1.28% |
| Positive training alignment of $H$ in all eight runs | 8/8 |
| Mean improvement after projection of at least 2 percentage points | +7.21 points |
| More than 75% of unseen guesses already ruled out by a line | 92.42% |

All passed. For interpretability define alignment on a split as the sum of inner products with the target divided by total target energy on that split. In the primary condition $H$ contributed **+0.5294** on training rows and **−0.1765** on unseen rows, matching the 1 to 3 split. The three-way score gave **+0.0294** on unseen rows. Their sum, **−0.1470**, explains the negative alignment of the original network. Predicting its **least** preferred class instead gave 9.41% unseen accuracy.

For any missing row, a label already observed along one of its three lines is impossible on a Latin task. Uniform guessing violates a known line on 54.29% of missing rows in the main setting. Excluding all such classes raised network accuracy to 17.03%, compared with 14.80% for uniform guessing among the remaining candidates. This correction specifically uses training answers.

## Which operations show the largest recovery?

Values are mean unseen accuracy in percent, before and after projection. Within a row and rate, all tasks use the same eight initializations and random subsets. The 1,024 training triples and 3,072 unseen triples per run are disjoint. The first five tasks are Latin. The last shuffles a balanced list of class names at random. It preserves counts, without imposing line structure.

| Task | Squared 0.005 | Projected | Squared 0.025 | Projected | Cross entropy 0.005 | Projected |
|---|---:|---:|---:|---:|---:|---:|
| Mixed R | 1.28 | 8.49 | 2.87 | 8.59 | 0.24 | 11.86 |
| Mixed L | 11.23 | 57.87 | 52.10 | 82.94 | 2.86 | **88.83** |
| Four-bit addition | 9.35 | 53.41 | 47.42 | 83.00 | 2.64 | **85.81** |
| Addition modulo 16 | 1.82 | 13.26 | 3.65 | 11.47 | 0.49 | 22.00 |
| Dihedral group of order 16 | 2.22 | 14.66 | 5.08 | 16.70 | 0.59 | 28.17 |
| Shuffled | 6.00 | 6.34 | 6.26 | 6.08 | 6.24 | 6.11 |

Projection improved accuracy on **120 of 120** trained Latin cases across the five tasks and three settings. Those are matched and dependent observations. Mixed L and four-bit addition are equivalent under renaming the second and third input slots. Their success is evidence for the same kind of rule. All cross-entropy runs had 100% training accuracy. Scores learned by cross entropy need not be calibrated to the centered one-hot vectors. We do not treat their raw squared error as a measure of classification performance.

## How much could the postprocessing supply on its own?

After seeing the network results we added two controls on identical masks. **Lookup** writes the centered training labels into a tensor, leaves the other rows zero and applies $P$. **Minimum norm** interpolates the training labels subject to zero line sums and minimizes total squared score norm. It is the [optimal affine predictor in the randomly renamed experiment](07-moments.md). We break score ties by giving fractional credit to all maximizers within $10^{-10}$.

| Task | Lookup | Minimum norm | Projected cross-entropy model |
|---|---:|---:|---:|
| Mixed R | 20.66% | 23.18% | 11.86% |
| Mixed L | 20.82% | 23.39% | **88.83%** |
| Four-bit addition | 20.71% | 23.38% | **85.81%** |
| Addition modulo 16 | 20.99% | 23.92% | 22.00% |
| Dihedral group of order 16 | 20.97% | 23.64% | 28.17% |
| Shuffled | 6.15% | 6.17% | 6.11% |

The minimum-norm method had unseen normalized squared error between 0.92865 and 0.92886 across the five structured tasks when averaged by task. Its class accuracy far exceeds guessing even with that modest reduction in squared loss.

On cyclic addition a gain from 0.49% to 22.00% can sound impressive while still falling short of a label-only control. On four-bit addition the same comparison leaves a large gap in favor of the trained network. The [next test](07-transfer-plan.md) removes access to **all training-row scores** and independently renames the slots, extending the task set to every abelian group of order 16 and several other structures.

## Interpretation and reproduction

Related work has separated useful from distracting components through [Fourier analysis of grokking](https://arxiv.org/abs/2301.05217) and probed [learned features with a refitted readout](https://arxiv.org/abs/2610.22593). Here the transform needs a product domain and a line-sum prior. It uses no frequencies selected from the correct rule and no fitted auxiliary parameters. We have not established when it is preferable to imposing the constraint during training.

Run `python -m experiments.below_chance`, `python -m experiments.lookup` and `python -m unittest test_label_moments`. Training is float32. Score decomposition and baseline fits use float64. The table of runs also gives accuracy of $H,-H,-F$ and the effect of excluding observed classes on every line. For shuffled labels such exclusion can rule out a true answer. If all choices are excluded, the code falls back to the original score or a uniform guess for the corresponding baseline.

[Score code](../experiments/below_chance.py) · [Baseline code](../experiments/lookup.py) · [96 controls](../results/lookup.csv) · [Research findings](../README.md)
