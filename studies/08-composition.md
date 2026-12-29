# 08 · A generalization threshold without a giant component

[Interactive comparison](https://marbinner.github.io/nnmem/?study=threshold#experiments) · [Predictions before the checks](https://github.com/marbinner/nnmem/blob/eae23e8/studies/08-predictions.md) · [Full proofs](08-proof.md) · [Code](../experiments/composition.py)

How well could a learner possibly generalize if we hid an independent random bit in every entry of an operation table? In this model, the answer depends on which bits occur together. At 256 symbols two tasks tied within 0.2 percentage points of optimal accuracy, even though the largest connected set of bits covered **79.76%** of one table and **0.35%** of the other.

The result holds asymptotically for every balanced base operation, including every finite group. It is a statement about optimal prediction with the composition rule supplied. How quickly a particular learner gets there is a separate, measurable question.

## An algebra with hidden bits

Start with any known table $i\circ j$ on $m$ symbols. Give each pair an independent random sign $\sigma_{ij}$, drawn once. An object now has a base symbol and a sign. Define

$$
(i,a)*(j,b)=(i\circ j,ab\,\sigma_{ij}).
$$

We show the final sign of some left-grouped triples with positive inputs. For example, with addition modulo five the label of $(1,2,0)$ is $\sigma_{12}\sigma_{30}$. The triple $(3,0,4)$ reveals $\sigma_{30}\sigma_{34}$. Multiplying the two gives $\sigma_{12}\sigma_{34}$, the label for an unseen $(1,2,4)$. The learner knows how to locate the two relevant hidden signs but never observes one directly.

Make each hidden sign a vertex. Each revealed triple connects two vertices. Two hidden signs have a known product exactly when a path of revealed examples connects them. Each component can be flipped independently without changing any observed answer.

> **Example.** With four vertices and a path of two edges sharing the middle vertex, the learner knows two independent bits. It can also deduce the relation between the ends of the path. The fourth vertex remains isolated, so every relation from that vertex to the path is a fair guess.

## From memorized bits to generalization

Reveal each triple independently with probability $c/m$, for $cm^2$ examples on average. Let $h_m(c)$ be the expected number of independent observed bits divided by $m^2$. Pick a uniform query conditioned to have been withheld. Then

$$
\text{independent bits}=m^2-\text{number of components},\qquad
\text{optimal accuracy}=1-\tfrac12 h_m'(c).
$$

The derivative measures how often a new example would provide an independent bit. When it does, no estimator can predict it above chance on average. When it does not, an estimator can answer it exactly.

A table is **balanced** here if each output occurs exactly $m$ times across all its entries. At fixed $c$ as $m$ grows, let $s$ be the largest solution in $[0,1]$ to $s=1-e^{-2cs}$. The [limit theorem](08-proof.md#3-a-common-transfer-threshold-for-all-balanced-operations) gives

| Base table | Limiting bits per hidden sign | Limiting optimal accuracy |
|---|---:|---:|
| Any balanced operation | $s+c(1-s)^2$ | $(1+s^2)/2$ |
| Constant operation | $1-e^{-c}$ | $1-e^{-c}/2$ |

For a balanced table the accuracy stays at chance up to $c=1/2$, then rises. At $c=1/4$ the constant rule does better, 61.06% vs 50%. At $c=2$ the ranking reverses, 93.23% vs 98.04%. Both tasks have $m^2$ fair signs and the same expected number of examples.

**Why a giant component is optional.** With left projection, $i\circ j=i$, every edge stays within one of $m$ disjoint rows. The largest component occupies at most $1/m$ of the whole graph. Every possible test question also stays within a row. For balanced tables the local exploration from a vertex converges to branching with a Poisson number of children of mean $2c$. Counting components through their reciprocal sizes gives the limit without assuming any global mixing of the graph. The proof also gives convergence in probability for the optimal accuracy of a typical mask.

## Checks on finite tables

At $m=2$ we enumerated **all 256 masks and 16 sign tables** per base operation for three operations. Posterior counting agreed with the component calculation in every case. Direct differentiation of the mask sum gave the same expected accuracy to within $10^{-12}$ at all twelve evaluated settings.

For the larger experiment we used 16 paired masks per size and density, with six operations, six sizes and ten densities. The following are means at $m=256$, $c=1$, using just **1/256** of all triples in expectation. The standard errors use the 16 independent masks.

| Base operation | Bits per hidden sign | Optimal accuracy ± SE (percentage points) | Largest component |
|---|---:|---:|---:|
| Cyclic addition | 0.8390 | 81.76% ± 0.03 | 79.76% |
| Dihedral group | 0.8394 | 81.82% ± 0.03 | 79.84% |
| Addition with second operand permuted | 0.8394 | 81.83% ± 0.05 | 79.85% |
| Left projection | 0.8334 | 81.59% ± 0.06 | **0.35%** |
| Right projection | 0.8394 | 81.84% ± 0.04 | 79.86% |
| Constant | 0.6350 | 81.68% ± 0.02 | 63.50% |

The predicted limiting accuracy is 81.75% for the first five rows and 81.61% for the last one. Agreement at this single density would be weak evidence for a common law. The full curves differ. At the balanced threshold $c=0.5$, the finite-size values for cyclic addition, left projection and the constant are 50.07%, 51.93% and 69.73%, respectively. These comparisons are graph calculations. They do not require fitting any weights.

[All graph results](../results/composition_graph.csv) · [Means and standard errors](../results/composition_graph_summary.csv) · [Small exact enumeration](../results/composition_small.csv)

## Which learner can use the information?

The [minimum polynomial degree](08-proof.md#2-exact-polynomial-degree-and-a-lower-bound-on-time) of an exact label prediction equals the shortest observed path between its endpoints. At any smaller degree the best mean squared error over hidden signs equals one, the error of predicting zero. Above threshold and at fixed $c$, **no fixed degree** has a positive limiting advantage in squared error on balanced operations. This holds even though a more general predictor has strictly positive advantage.

For a direct optimization experiment, give each hidden position one trainable scalar $w_u$. Start with independent standard Gaussians. Use only the observed edges and optimize

$$
\mathcal L=\tfrac12\sum_{(u,v)\text{ observed}}(w_u-Y_{uv}w_v)^2,\qquad
\hat Y_{uv}=\operatorname{sign}(w_u w_v).
$$

This is a signed consistency loss with a bilinear prediction. The zero solution also minimizes the loss. The result below depends on initialization. Set $P=I-\eta L$ for the **unsigned** Laplacian $L$ and rate $1/(2\max(1,d_{\max}))$. The [exact expected accuracy](08-proof.md#5-the-entire-gradient-trajectory-in-expectation) on a given query after $t$ updates is

$$
\frac12+\frac1\pi\arcsin
\frac{(P^{2t})_{uv}}{\sqrt{(P^{2t})_{uu}(P^{2t})_{vv}}}.
$$

The accuracy equals chance beyond graph distance $2t$ and reaches the optimum as $t$ tends to infinity. The gap at a fixed finite budget can be large. For $m=16,c=1$ the following compare four paired masks and 256 starts per mask.

| Base | Predicted test at step 32 | Predicted test at step 256 | Measured test at step 256 | Optimal test |
|---|---:|---:|---:|---:|
| Cyclic addition | 52.27% | 65.78% | 66.47% | 80.90% |
| Left projection | 67.17% | 79.61% | 79.62% | 80.27% |

Across all 144 mask-operation settings and ten checkpoints, the mean absolute difference between the predicted and measured accuracies was **0.193 percentage points on training edges and 0.210 on unseen edges**. Signed differences (measured minus predicted) were +0.034 and +0.045 points. Each comparison averages the starts first. Queries on a graph and successive checkpoints are dependent. The algorithm has a specialized loss and the correct wiring. Learning the structure itself is a harder experiment.

[Training runs](../results/composition_learning.csv) · [Trajectory summaries](../results/composition_learning_summary.csv)

## Connections and limits

The task is inspired by [Sequential Group Composition](https://arxiv.org/abs/2602.03655). We separate the known algebraic wiring from independent hidden information by adding random signs, which can break associativity. The graph interpretation relates to [information percolation in spin synchronization](https://arxiv.org/abs/1806.03227) and [graphical reconstruction](https://arxiv.org/abs/1806.04195). The proofs use classical ideas from [erasure area theorems](https://arxiv.org/abs/cs/0511039), [branching processes](https://sites.math.duke.edu/~rtd/DoG/BookGamma.pdf), and [signed consensus](https://people.isy.liu.se/en/rt/claal20/Publications/bipartite_consensus.pdf). Our aim here is a self-contained calculation for this composition task. No priority claim is intended.

## Reproduce

Use single-threaded BLAS. The graph records store both `accuracy_contribution`, whose average estimates the conditional query probability, and `accuracy_fixed_mask` for a uniform absent row within each particular mask. The learning records use the latter convention because the trajectory compares predictions on each fixed graph.

```sh
python -m experiments.composition small
python -m experiments.composition graph
python -m experiments.composition learning
python -m experiments.summary08
python -m unittest test_composition
```

[Proofs](08-proof.md) · [Research findings](../README.md)
