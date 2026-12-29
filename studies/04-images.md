# 04 · Randomly negating images made random labels easier to memorize

[Predictions before confirmation](https://github.com/marbinner/nnmem/blob/f19bb7c/studies/04-confirmation-plan.md) · [6,144 MLP runs](../results/vision_confirm_mlp.csv) · [All comparisons](../results/vision_confirm_mlp_summary.csv) · [Training code](../experiments/sign_vision.py)

Give 256 images ten independent uniform random classes. For each image flip a fair coin. On heads replace the input vector by its negative. **Keep every label unchanged**. Repeat the same training run with the same sample, initial weights, minibatches and optimizer. In the primary test, the randomly signed inputs won **48 of 48** comparisons on time to cross-entropy 0.1.

On CIFAR-10 none of the 16 original runs reached the threshold in 120 epochs. All 16 signed runs did. In a longer replay the original and signed median times were **166.5 and 77.5 epochs**. Subtract the sample mean image before normalizing and both medians drop to **11 epochs**.

These experiments concern memorization of invented answers. They tell us nothing about improved recognition of the images' true classes. The datasets supply input geometry. They are [MNIST](https://github.com/cvdfoundation/mnist), [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) and [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html).

## Why these are a controlled comparison

Let $X$ contain the images as rows, $D$ be diagonal with the sampled signs and $Y$ the random labels. The new inputs are $DX$. Each row norm, the input covariance **without centering** $X^\top X/n$ and the entire singular spectrum stay fixed. The sample mean vector and signs of pairwise inner products can change. Since the random signs use no label information, $H(Y\mid X,D)=256\log_2 10$ bits in both settings. The experiment pairs each particular assignment of answers.

The model uses a 128-unit hidden ReLU layer with biases, Adam at 0.001, batches of 64 and PyTorch's default initialization. Scale each example to root mean square pixel value one after any centering. A sign flip multiplies every input coordinate by $-1$. It is different from subtracting each pixel from one. The model receives one fixed version per row throughout training. Each epoch contains four updates. Check the loss and accuracy on the entire sample after every epoch.

We selected this primary comparison after [development](04-confirmation-plan.md). In confirmation, each seed samples from the reserved last 40,000 training images of each MNIST dataset or the 50,000 training images of CIFAR-10. The initial search used only the first 20,000 of each MNIST dataset. Confirmation samples can overlap across seeds. Settings share seeds. Counts are descriptive paired outcomes.

## Primary result

The prespecified endpoint is the first epoch with loss at most 0.1. A miss by epoch 120 contributes 121. Each row uses 16 paired runs. Times are medians and the ratio is the median of **paired** original divided by signed times. Wins count strict reductions. The last column is the mean number of updates saved using the restricted times.

| Data | Center first | Original | Signed | Ratio | Signed wins | Misses, original / signed | Updates saved |
|---|---|---:|---:|---:|---:|---:|---:|
| MNIST | No | 38 | 34 | 1.121 | 16 | 0 / 0 | 15.75 |
| Fashion-MNIST | No | 78.5 | 60.5 | 1.280 | 16 | 0 / 0 | 71.00 |
| CIFAR-10 | No | 121 | 77.5 | 1.561 | 16 | 16 / 0 | 170.25 |
| MNIST | Yes | 27 | 25 | 1.101 | 16 | 0 / 0 | 10.75 |
| Fashion-MNIST | Yes | 35 | 31 | 1.121 | 16 | 0 / 0 | 15.25 |
| CIFAR-10 | Yes | 11 | 11 | 1.000 | 3 | 0 / 0 | 0.25 |

All three uncentered ratios exceeded the predicted 1.05, with more than eight wins each. As predicted, centering reduced the gain on at least two datasets. It did so on all three, sharply on CIFAR-10. Centering changes several properties together, including distances and the subsequent normalization of each image. It does not isolate a unique cause.

The [Maxcut heuristic](04-confirmation-plan.md#sample-and-interventions) improves a criterion based on the two-layer ReLU tangent kernel. Against random signs its median paired advantage on uncentered inputs was just 1.029, 1.017 and 1.019 in dataset order. The prediction that it would improve by at most 10% held. Random signs cost one draw and one row multiplication per example. The heuristic also builds a full Gram matrix and performs up to eight sweeps over the sign assignments. None of these preprocessing costs are included in the update counts. No wall-clock speedup is claimed.

### What happened after the cutoff?

After seeing the censored results we [replayed all four interventions](../experiments/vision_extend.py) in the uncentered primary CIFAR-10 condition, changing just the cap to 1,200 epochs. We verified the hit status of every threshold at the original cap for all 64 runs and the original epoch for every early hit. This is a follow-up on the **same seeds**, separate from the prespecified result.

| Endpoint | Original median | Random median | Median paired ratio | Random wins |
|---|---:|---:|---:|---:|
| 90% training accuracy | 74 | 30.5 | 2.543 | 16/16 |
| 100% training accuracy | 137 | 60.5 | 2.452 | 16/16 |
| Loss ≤ 0.1 | 166.5 | 77.5 | **2.225** | 16/16 |

All thresholds were reached. On loss, random signing saved 408.75 updates on average. Original times ranged from 150 to 236 epochs. Signed times ranged from 68 to 91. See [all longer runs](../results/vision_extend.csv) and [their summaries](../results/vision_extend_summary.csv).

## Broader grid and a failed control

The full MLP grid includes two optimizers, four architectures and two objectives. The ten-class setting changes inputs only. For binary random signs it jointly negates images and answers, thereby preserving even the uncentered second moments of the concatenated input and label rows. We also include a greedy search in each direction on the sign criterion. All 6,144 training runs produced finite values. At 120 epochs, 623 had yet to hit loss 0.1, 648 had never achieved perfect accuracy and 326 had yet to achieve 90%. These counts overlap.

The table gives wins / ties / losses for random signs against original **on time to loss 0.1**, pooled over the two optimizers, three datasets and 16 seeds. Every cell contains 96 comparisons. Ties include joint misses. The [full table](../results/vision_confirm_mlp_summary.csv) gives losses, both accuracy thresholds, individual settings, non-hits and comparisons to each sign heuristic.

| Architecture | Ten classes raw | Ten classes centered | Binary raw | Binary centered |
|---|---:|---:|---:|---:|
| One ReLU layer | 81 / 15 / 0 | 66 / 27 / 3 | 92 / 4 / 0 | 61 / 32 / 3 |
| One GELU layer | 84 / 12 / 0 | 68 / 24 / 4 | 96 / 0 / 0 | 63 / 25 / 8 |
| Three ReLU layers | 94 / 2 / 0 | 64 / 25 / 7 | 83 / 8 / 5 | 47 / 43 / 6 |
| Bias-free tanh | 36 / 43 / 17 | 43 / 27 / 26 | 1 / 95 / 0 | 0 / 96 / 0 |

For the binary tanh case our prediction of identical hitting epochs **failed once in 192 pairs**. For any odd network the margin $yf_\theta(x)$ is unchanged by a joint flip. The exact loss and gradients of $\log(1+\exp(-yf_\theta(x)))$ are identical. The implementation used binary cross entropy with logits and targets $(1+y)/2$. Finite arithmetic can evaluate its gradient differently for the two signs.

### One exception in detail

The exception used original CIFAR-10 inputs, seed 10015, SGD at 0.02 with momentum 0.9. We [replayed both paths](../experiments/odd_replay.py) for 480 updates including the portion after either would ordinarily stop. We repeated with float64 and with the equivalent `logaddexp(0, -y*f)` expression. Entries are first epochs to loss 0.1, with maximum absolute differences across parameters or signed training margins.

| Precision | Loss implementation | Original | Signed | Weight gap after one step | Largest recorded margin gap |
|---|---|---:|---:|---:|---:|
| float32 | Binary cross entropy | 112 | 80 | $1.86\times10^{-9}$ | 8.579 |
| float32 | Direct margin | 71 | 71 | 0 | 0 |
| float64 | Binary cross entropy | 84 | 79 | $6.94\times10^{-18}$ | 8.813 |
| float64 | Direct margin | Miss | Miss | 0 | 0 |

The margin implementation gave identical weights, gradients and signed margins within each pair at every recorded step. Float64 alone moved the first recorded margin discrepancy over 0.1 from update 128 to 260. This particular example is highly sensitive to arithmetic. The replay changes the calculation repeatedly and was selected after seeing a discrepancy. The [first-minibatch experiment](04-rounding.md) isolates the effect of changing just one update on 16 new seeds.

## Reproduction and scope

Use the [protocol](04-confirmation-plan.md#reproduction) and CPU PyTorch 2.9.1. Raw images stay in the ignored local data directory. `python -m experiments.vision_grid mlp confirm --summarize` and `python -m experiments.vision_extend --check` require only the published numbers. Use `python -m experiments.vision_extend` for the longer training runs and `python -m experiments.odd_replay` for the [precision replay](../results/odd_replay.csv). `python -m unittest test_vision` rechecks the stored grid, summaries and control. Floating point paths, particularly in the replay, can depend on hardware and software.

## Convolutional follow-up and stopping point

The 6,144-run fully connected grid is complete. The secondary 3,072-run convolutional grid stopped at the end of the first dataset for this report, before completing MNIST or starting CIFAR-10. The [raw prefix](../results/vision_confirm_cnn.csv) includes all 1,024 Fashion-MNIST fits and one unmatched MNIST run. The latter has no paired comparator and is excluded from all following estimates. The cutoff follows dataset order. The two remaining dataset comparisons are untested.

On Fashion-MNIST, with the same uncentered ten-class Adam setting as the primary comparison, random signs yielded **1.023×** median paired speedup for a two-convolution ReLU network and **1.059×** with batch normalization. The corresponding MLP factor was 1.280×. In the table each cell gives strict random-sign wins, ties and losses for first passage to loss 0.1, with 16 pairs per cell. Binary targets are jointly flipped as in the MLP comparison.

| Network | Optimizer | Binary raw | Binary centered | Ten classes raw | Ten classes centered |
|---|---|---:|---:|---:|---:|
| CNN | Adam | 8 / 3 / 5 | 11 / 1 / 4 | 10 / 1 / 5 | 15 / 0 / 1 |
| CNN | Momentum | 13 / 0 / 3 | 13 / 0 / 3 | 13 / 1 / 2 | 13 / 1 / 2 |
| CNN with batch normalization | Adam | 7 / 1 / 8 | 8 / 0 / 8 | 12 / 2 / 2 | 16 / 0 / 0 |
| CNN with batch normalization | Momentum | 7 / 1 / 8 | 11 / 2 / 3 | 7 / 0 / 9 | 14 / 2 / 0 |

Every original and random-sign run on Fashion-MNIST hit loss 0.1. [All 192 comparisons](../results/vision_confirm_cnn_fashion_summary.csv) include the other sign methods and both accuracy thresholds. Use `python -m experiments.vision_grid cnn confirm --summarize --fashion-only` for the saved prefix or omit `--summarize` to rerun the complete dataset separately.

[Research findings](../README.md)
