# 06c · Where did the network put its largest features?

[Predictions before these runs](https://github.com/marbinner/nnmem/blob/7e3525b/studies/06-rare-plan.md) · [First observation](06-training.md#a-second-panel-across-six-operations) · [All results](../results/rare.csv) · [Summary](../results/rare_summary.csv)

A product network fit almost every training label on a 16-symbol operation, yet some wrong predictions on unseen triples had enormous magnitudes. Its largest hidden term typically put only **0.045%** of its squared amplitude on the **25%** of inputs used for training.

Freezing the features and changing only the linear output weights brought mean unseen accuracy from **64.03% to 80.63%** and reduced normalized test error by a median factor of **296** across 16 matched runs. Training accuracy fell to 82.33%. A simpler penalty using the whole input grid worked nearly as well. One purpose of this study is to distinguish smaller errors, more correct labels and better retention of training labels.

## Diagnose the failure without unseen answers

The task is the [right-bracketed operation](06-parentheses.md) at 25% coverage. Put the trained hidden features in a matrix $F$, one row per triple. The prediction is $FW$. A column is a product of three scalar features $F_j(x,y,z)=a_j(x)b_j(y)c_j(z)$. Write $S$ for the training rows and $U$ for all other possible inputs. For each column compute

$$
v_j=\frac{\sum_{i\in S}F_{ij}^2}{\|a_j\|^2\|b_j\|^2\|c_j\|^2}.
$$

This is the fraction of the feature's squared amplitude on training inputs. It is unchanged by rescaling a column and inversely rescaling its readout. Each feature of the [algebraic construction](06-parentheses.md) has $v_j=0.25$. A small value is a warning that the feature can change unseen predictions substantially while having little effect on training predictions. It does not establish that the feature is harmful.

In the Quarter operation at width 64, the median number of features below $v_j=0.125$ was **40 of 64**. Those features contributed a median **98.25%** of the sum of individual term energies, defined as $\sum_j \|F_j\|^2\|W_{j,:}\|^2$. This sum excludes cross terms. Each run's largest term by this measure had median $v_j$ about 0.00045 across runs. The worst 1% of unseen rows accounted for a median **61.1%** of squared test error.

## Intervene on the trained model

Use $G_S=F_S^\top F_S,\ G_U=F_U^\top F_U$. For five refits solve

$$
\min_W\ \|F_S W-Y_S\|_F^2 + 0.1\,\mathrm{tr}(W^\top B W).
$$

All answers here are from $S$. The missing **input locations** are known. The full feature Gram matrix factors exactly as

$$
G_S+G_U=(A^\top A)\odot(B_{\rm in}^\top B_{\rm in})\odot(C^\top C)
$$

for the three lookup matrices $A,B_{\rm in},C$. This permits computing these penalties without enumerating missing inputs or seeing their labels. The evaluation code does enumerate the input grid to score the resulting predictors.

- **Ordinary** uses a scalar times the identity with scalar equal to the mean diagonal of $G_U$.
- **Observed**, **Whole**, and **Missing** use the diagonals of $3G_S$, $0.75(G_S+G_U)$, and $G_U$ respectively. These scales agree on features uniformly distributed over the grid. Diagonal regularization is related to [dropout as adaptive regularization](https://arxiv.org/abs/1307.1493).
- **Joint** uses all of $G_U$, including cross terms. It penalizes squared prediction norm on the missing inputs.
- **Drop** simply deletes features with $v_j<0.125$. **Clip** independently caps the length of each predicted vector at the target norm, preserving every argmax.

The following are averages on the 16 fresh Quarter runs at width 64, except the final column, which uses the median of the 16 ratios of original to modified error.

| Method | Training accuracy | Unseen accuracy | Unseen normalized error | Paired error reduction |
|---|---:|---:|---:|---:|
| Original | 99.99% | 64.03% | 120.852 | 1× |
| Clip | 99.99% | 64.03% | 0.722 | 161.8× |
| Drop | 82.35% | 79.37% | 1.250 | 111.0× |
| Ordinary | 82.12% | 77.82% | 0.775 | 153.4× |
| Observed | 94.07% | 69.11% | 22.239 | 5.1× |
| Whole | 82.48% | 80.21% | 0.430 | 285.6× |
| Missing | 82.33% | **80.63%** | **0.415** | **295.8×** |
| Joint | 82.40% | 79.92% | 0.427 | 289.0× |

**Prediction checks.** Missing exceeded the announced tenfold error reduction and ten-point accuracy improvement. It improved both metrics in 16/16 paired runs. Observed had higher median error than Missing, 20.65 against 0.413. The differences between Whole, Missing and Joint were small by comparison. Much of the change in error alone was obtainable even by clipping, which never corrects a class. These observations support a role for highly concentrated features, with no evidence that the specific Missing regularizer is uniquely effective.

### Does it always help?

| Operation | Width | Original unseen accuracy | Missing | Joint |
|---|---:|---:|---:|---:|
| Half | 64 | 100% | 100% | 100% |
| Half | 256 | 97.22% | 98.97% | 98.36% |
| Quarter | 64 | 64.03% | 80.63% | 79.92% |
| Quarter | 256 | 80.75% | 84.33% | 83.44% |
| Mixed | 64 | 94.76% | 95.52% | 96.12% |
| Mixed | 256 | 33.56% | 45.57% | 44.38% |

On Half at width 64 the mean error **worsened** from 0.00031 to 0.05934 under Missing. On Mixed at width 64 the mean accuracy improvement hides six losses in 16 pairs. On Mixed at width 256, Missing recovered only part of the transfer gap relative to the narrower model. These are interventions on selected operators, not a performance claim for tensor completion in general.

## A guarantee on magnitude

Let $\lambda>0$. For Joint, taking the inner product of the normal equations with the fitted $W$ gives

$$
\lambda\|F_UW\|_F^2=\langle F_SW,Y_S\rangle-\|F_SW\|_F^2
=\tfrac14\|Y_S\|_F^2-\|F_SW-Y_S/2\|_F^2 .
$$

Thus $\|F_UW\|_F\le\|Y_S\|_F/(2\sqrt\lambda)$. This argument also works if the solution is nonunique. For targets with equal norm and training fraction $p$, the triangle inequality yields

$$
\frac{\|F_UW-Y_U\|_F^2}{\|Y_U\|_F^2}
\le \left(1+\sqrt{\frac{p}{4\lambda(1-p)}}\right)^2 .
$$

At $p=0.25$ and $\lambda=0.1$ the bound is below 3.66. All 96 refits passed the stronger norm inequality. The constant in the norm inequality can be attained in one dimension with $F_S=1$ and $F_U=1/\sqrt{\lambda}$. A bound on magnitude alone gives no guarantee of improvement in label accuracy.

## Reproduce

Run `python -m experiments.rare` and `python -m unittest test_readout` with single-threaded BLAS. Every intervention is applied to the same hidden features per run. Scores are recomputed in double precision after float32 training. The 96 networks combine seeds 6160–6175 with three tasks and two widths. A development sweep informed this design. The test resamples weights and masks on these same tasks. The [next study](06-simple-rule.md) measures agreement with a simpler rule that ignores systematic exceptions.

[Code](../experiments/rare.py) · [Checks](../test_readout.py) · [Research findings](../README.md)
