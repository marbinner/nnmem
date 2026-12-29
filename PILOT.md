# Pilot · What makes a label easy to memorize?

The most useful comparison in this pilot involved the **same 128 images and the same number of random binary choices**. When similar images got matching labels, training was faster and individual labels were easier to predict from other examples. Assigning opposite labels reversed both effects. Pairing images at random made the speed difference much smaller.

These are small, exploratory experiments. They support a specific interaction between similarity and label assignment in a one-hidden-layer network. They do not establish a universal ranking of datasets.

![Four experiments on memorization speed, pair similarity and predictability from initial gradients](results/memorization.png)

## Three questions to measure separately

- **How fast can the model fit arbitrary labels?** Record steps to a fixed training loss and to first perfect classification, using labels chosen once and kept fixed. A correct sign can be very close to zero.
- **How much does one example matter for its own prediction?** Train with and without its loss term and compare how often the two models get that label right. An example with many useful neighbors may be easy to fit and have little individual influence.
- **Does the model learn a rule that transfers?** Evaluate the real task on held-out examples. Random-label accuracy alone cannot answer this. The pilot also leaves retention after further training and minimum parameter requirements open.

## 1. Start with an exact prediction

Consider two unit feature vectors with inner product $r$ and a linear readout trained from zero. For half the sum of squared errors, full-batch gradient descent with step size $0<\eta<1/2$ gives

$$
e_{t+1}=(I-\eta K)e_t, \qquad
K=\begin{pmatrix}1&r\\r&1\end{pmatrix}.
$$

Here $e_t$ is the vector of predictions minus targets. The shared target $(1,1)$ has eigenvalue $1+r$. The conflicting target $(1,-1)$ has eigenvalue $1-r$. For $0\le r<1$, the steps needed to reach a fraction $0<q<1$ of initial squared loss are therefore

$$
T_\pm(q) = \left\lceil \frac{\log q}{2\log(1-\eta(1\pm r))} \right\rceil .
$$

The same geometry speeds up agreement and slows down disagreement. As $r$ approaches 1, the conflicting task takes roughly $1/(1-r)$ times a constant at fixed $q$ and $\eta$. At $r=1$ the conflicting inputs are identical in feature space and this readout cannot fit both. The linear model gets both signs correct in **one** step for either task when $r<1$. This is why the choice of metric matters.

### Test in a trainable ReLU network

We drew a random orthonormal basis in 64 dimensions and used 32 pairs $(u_i, r u_i+\sqrt{1-r^2}v_i)$ with zero cross-pair dot products. Each first member got a random sign, balanced across pairs. The second copied or flipped it. Both assignments have the same number of possible labelings. The cross-pair orthogonality is in input space. A ReLU network can couple these pairs.

| Input cosine | Matching labels | Opposite labels |
|---:|---:|---:|
| 0 | 37.5 | 36.5 |
| 0.5 | 28 | 54.5 |
| 0.9 | 20.5 | 173.5 |
| 0.99 | 18.5 | 1,026.5 |

Values are median full-batch updates to training mean squared error (MSE) at most 0.05, across 20 seeds. For the hardest row with opposite labels, median time to first perfect classification was only 57 updates. The exact formula above applies to fixed features. The table tests its qualitative prediction in a finite network learning both layers.

## 2. Separate memorization from generalization on digits

We used [scikit-learn's 8×8 handwritten digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html). For each seed we sampled 64 even and 64 odd digits for training and held out the remaining 1,669. We subtracted the training mean and normalized each image to unit length. The inputs at mixing level $s$ were $\operatorname{unit}(\sqrt{1-s}\,x+\sqrt{s}\,z)$ with $z$ a normalized Gaussian vector per image, held fixed across levels. The same mixing rule applied to held-out images. At $s=1$ no image information remains.

| Training inputs and labels | Steps to MSE ≤ 0.05 | Steps to all signs correct | Held-out parity accuracy at MSE threshold |
|---|---:|---:|---:|
| Digits, true parity | 44 | 23 | 94.0% |
| Digits, shuffled parity | 158.5 | 88.5 | 50.0% |
| Random directions, same shuffled labels | 65 | 31.5 | 50.6% |

Medians across 20 matched seeds at width 256. Random directions required fewer steps than real images for the same shuffled labels in every seed. This intervention changes many properties at once, including how examples cluster. The next experiment isolates the role of label assignment on fixed images.

## 3. Predict a result on fixed images, then change the training procedure

We predicted that forcing similar images to have opposite labels would slow fitting compared with imposing that same constraint on random pairs. With 20 fresh seeds we split 128 images into two halves. We used either a random bijection or a one-to-one matching maximizing summed cosine similarity across the halves. The median average cosines were 0.005 and 0.614 respectively. For each seed the first half received one balanced vector of random signs. Labels in the other half copied or flipped their partners' signs. The model saw individual images, with no pair IDs.

The first two numeric columns use minibatch SGD and independent Gaussian initialization. We fixed the images, initial weights and minibatch order within each seed. The last column is a separate retraining experiment.

| Pairing and labels | Epochs to binary cross-entropy ≤ 0.1 | Epochs to all signs correct | Accuracy drop when omitted |
|---|---:|---:|---:|
| Random, matching | 174.5 | 131.5 | 55.6 points |
| Random, opposite | 179.5 | 114.5 | 53.1 points |
| Similar, matching | 137 | 105.5 | 35.6 points |
| Similar, opposite | 207 | 122.5 | 60.6 points |

Opposite labels took longer to reach the loss threshold on similar pairs than on random pairs in **20 of 20** comparisons, and longer to reach perfect classification in **11 of 20**. The median within-seed difference in the opposite-versus-matching loss penalty between similar and random pairs was 63.5 epochs. This is a paired estimate, so it can differ from subtracting the four table medians.

### Dependence on individual labels

We sampled the same eight training positions per seed across all four conditions. For each position, we retrained from the same initialization with that example's loss removed. We kept the centering, pairing, other labels and update count fixed. These runs used full-batch squared loss for 300 steps at width 256 to simplify the comparison. This estimates the effect of including a **label at fixed inputs**. It differs from measuring what happens if an image disappears before preprocessing and matching.

All 160 probed labels per condition were correct with their training term included. On similar pairs, removal left 64.4% correct for agreeing labels and 39.4% for opposing labels. The difference in removal penalties between opposite and agreeing labels was 25 percentage points on similar pairs and −2.5 on random pairs. The resulting interaction was 27.5 points, with a descriptive 95% bootstrap interval of 10.6 to 45.0 points. We resampled the 20 seeds as paired blocks 10,000 times. The subsets can overlap across seeds. This interval reflects run variability on this dataset, with only eight probes per run.

## 4. How far can initialization predict training?

For a nonlinear model, use the gradient of each output with respect to the parameters as its initial feature vector. Stack these rows in $J_0$. Freezing the gradients gives the linearized model with $K_0=J_0J_0^\top$. If $K_0$ has eigenpairs $(\lambda_j,v_j)$ and the network starts at zero output, its linearized training MSE at step $t$ is

$$
\frac1n\sum_j (v_j^\top y)^2(1-\eta\lambda_j)^{2t}.
$$

A hard target has substantial weight along directions with small eigenvalues. The spectrum alone misses which directions the labels require. We computed predicted threshold times from this formula before updating weights, with no fitted coefficients. We then trained both layers normally.

| Hidden units | Median predicted steps | Median actual steps | Median absolute percentage error |
|---:|---:|---:|---:|
| 64 | 375 | 129 | 181.3% |
| 256 | 208.5 | 158.5 | 29.2% |
| 1,024 | 170.5 | 178.5 | 3.0% |
| 4,096 | 171 | 183 | 6.9% |

On shuffled digit labels the approximation overestimated the time in all 20 runs at width 64 and underestimated it in all 20 at 4,096. The errors above are computed within runs first. Their nonmonotonicity is worth investigating. Widening also changed actual fit time under this parameterization. Prediction error alone cannot identify which changes in the gradients were responsible.

## What to test next

1. **Explain the signed error.** Save gradients at several early checkpoints. Predict remaining time using either the initial matrix, a rescaled initial matrix or a newly measured matrix. If rescaling suffices, the overall rate of change matters more than a rotation of the learned directions. Repeat at half the learning rate to test sensitivity to discretization.
2. **Make the model part of the prediction.** On the same CIFAR-10 images, compare a multilayer perceptron with a convolutional network. Find pairs that one model treats as similar and the other treats as dissimilar using their initial output gradients. Predict which architecture incurs the larger penalty when those pairs get opposite labels. Evaluate on fresh seeds and report runs missing a fixed budget.
3. **Move to natural labels.** Compare [CIFAR-10N and CIFAR-100N human annotations](https://www.yliuu.com/web-cifarN/index.html) with synthetic flips matched on error rate and class transitions. Check whether local conflict predicts difficulty after controlling for class and frequency. Compare against [published CIFAR-100 and ImageNet influence estimates](https://pluskid.github.io/influence-memorization/) for the original labels, allowing for the different architectures and training procedures.

## Related results

- [Zhang et al., ICLR 2017, Fig. 1 and §2.1](https://arxiv.org/pdf/1611.03530#page=4) observed earlier convergence on Gaussian or independently pixel-permuted inputs than on CIFAR-10 images with random labels. They suggested separation as an explanation.
- [Arpit et al., ICML 2017](https://proceedings.mlr.press/v70/arpit17a.html) studied the effect of noise, capacity and dataset size on fitting MNIST and CIFAR-10. Shared patterns change the cost of adding more examples.
- [Jacot et al., NeurIPS 2018](https://proceedings.neurips.cc/paper/2018/hash/5a4be1fa34e62bb8a6ec6b91d2462f5a-Abstract.html), [Arora et al., ICML 2019](https://proceedings.mlr.press/v97/arora19a.html) and [Lee et al., NeurIPS 2019](https://papers.nips.cc/paper_files/paper/2019/hash/0d1a9651497a38d8b1c3871c84528bd4-Abstract.html) motivate the gradient-based prediction and explain when linearization can be useful.
- [Feldman and Zhang, NeurIPS 2020](https://papers.nips.cc/paper_files/paper/2020/hash/1e14bfe2714193e7af5abc64ecbd6b46-Abstract.html) estimated how much including a training example changes predictions on itself and on test examples. Memorizing atypical examples can improve generalization.
- [Becker et al., 2026](https://arxiv.org/abs/2607.11541) propose attaching auxiliary random-label heads at different depths to study where a model can fit arbitrary assignments.

## Reproduce

Use Python 3.12 and a virtual environment. The digits dataset ships with scikit-learn. No additional dataset downloads or GPU are required.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest -v
.venv/bin/python pilot.py
.venv/bin/python check_pairs.py
.venv/bin/python omission.py
.venv/bin/python summarize.py
```

The network is $f(x)=a^\top\operatorname{ReLU}(W^\top x)/\sqrt{m}$ with no bias or regularization. The full-batch runs use step size 0.05 on half the **sum** of squared errors and signed targets. Initialization duplicates half of the Gaussian hidden weights with opposite output weights so the initial function is zero. The cross-entropy runs use independent standard Gaussian parameters, batch size 32 and learning rate 4 on the **mean** batch loss. Thresholds are first crossings. All runs reached both thresholds within the budgets of 5,000 full-batch steps or 2,000 SGD epochs.

The pilot uses seeds 0–19, and the matching and removal experiments use 20–39. The raw data are in [runs.csv](results/runs.csv), [matched_digits.csv](results/matched_digits.csv) and [omission.csv](results/omission.csv). See [summary.csv](results/summary.csv) for quartiles and [omission_summary.csv](results/omission_summary.csv) for paired removal results. Four numerical tests cover geometry, labels, the gradient and linearized dynamics, and removal of a label. Exact thresholds may vary slightly with numerical libraries.
