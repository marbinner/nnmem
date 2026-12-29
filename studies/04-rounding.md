# 04c · A numerical difference in just one minibatch

[Plan before the runs](https://github.com/marbinner/nnmem/blob/cf56d68/studies/04-rounding-plan.md) · [Code](../experiments/first_batch.py) · [64 pairs](../results/first_batch_summary.csv) · [All 7,808 checkpoints](../results/first_batch.csv)

Does the [tanh discrepancy](04-images.md#one-exception-in-detail) require repeated perturbations? We changed **only the first minibatch**. Both paths got exactly the same data and arithmetic for the next 479 updates. On raw CIFAR-10 inputs a margin gap larger than 0.1 appeared in **16 of 16 pairs at float32 and 16 of 16 at float64**. With centered float32 inputs the largest recorded gap in any pair was below 0.000004.

## Why the real-number updates agree

A bias-free tanh network with linear output is odd, so $yf_\theta(x)=(-y)f_\theta(-x)$ for all weights. The real-valued binary cross entropy with logit $z$ and target $(1+y)/2$ equals $\log(1+\exp(-yz))$. Joint sign flips leave the objective identical everywhere and leave every gradient identical.

The two floating point paths started from the same weights. One saw random joint sign flips in the first minibatch. Both used binary cross entropy with logits on this batch, except in the direct-margin control where both used `logaddexp(0, -y*f)`. The latter evaluates identical signed margins using the same expression. After the first step both paths used the original images and labels and the direct-margin loss. Differences can propagate through the weights and SGD momentum.

## Results

Each condition used the same 16 new seeds, 10100–10115. Each sample contained 256 images from the CIFAR-10 training pool and independent fair signs. Training used a 128-unit hidden layer, minibatches of 64, SGD at 0.02 and momentum 0.9. We checked the original training inputs at step 0, step 1 and every four updates. For each pair the gap at a checkpoint is the maximum absolute difference in signed margins over the 256 inputs. Peak is the maximum over recorded steps. Entries below give medians over pairs, with crossing step restricted to pairs that crossed.

| Inputs and first loss | Precision | Gap at step 1 | Peak gap | First step over 0.1 | Pairs over 0.1 |
|---|---|---:|---:|---:|---:|
| Raw, binary cross entropy | float32 | $1.19\times10^{-7}$ | 4.597 | 122 | 16/16 |
| Centered, binary cross entropy | float32 | $1.19\times10^{-7}$ | $2.86\times10^{-6}$ | — | 0/16 |
| Raw, binary cross entropy | float64 | $2.22\times10^{-16}$ | 4.173 | 222 | 16/16 |
| Raw, direct margin | float32 | 0 | 0 | — | 0/16 |

All directional predictions passed. Switching to double precision delayed divergence. Centering changed the later response despite essentially identical initial float32 discrepancies. Computing the margin directly gave matching weights, buffers and margins at every recorded step in the control.

**Did fitting times change?** On raw inputs 15 pairs per condition missed loss 0.1 on both paths. Of the remaining pairs, only one path reached it in the float32 cross-entropy pair. Both reached it at different epochs in the float64 pair and at the same epoch in the direct-margin control. With centering all 16 pairs hit at identical epochs. Large score differences in this unstable setting provide much stronger evidence of path sensitivity than of any systematic speedup.

Run `python -m experiments.first_batch` with CPU PyTorch 2.9.1 or append `--summarize` for the recorded paths. The test depends on precision, implementation and hardware. No particular floating point path is identified as the exact trajectory.

[Research findings](../README.md)
