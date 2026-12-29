# 07e · Can a test-time activation swap recover the rule?

[Plan before training](https://github.com/marbinner/nnmem/blob/510b870/studies/07-activation-plan.md) · [Code](../experiments/activation.py) · [All 1,836 measurements](../results/activation.csv) · [Means](../results/activation_summary.csv)

All 60 networks reached perfect training accuracy at least once by step 106. At step 4,800 the [unseen-score diagnostic](07-unseen.md) reached **96.44%** for a single ReLU layer and **10.57%** for the same architecture trained with GELU. Switch the trained GELU's activation to ReLU without moving the weights and the result is **10.09%**. Switch the trained ReLU to GELU and it still gets **83.42%**. Every one of these final combinations still fits every training label.

The difference survives a common evaluation function. The parameters found by training are a major part of the effect. The best average diagnostic score, **98.08%**, came from a smooth activation close to ReLU.

## What the percentages measure

Use bitwise addition modulo two for three four-bit numbers. As in [07d](07-references.md), rename the inputs independently in each slot and rename the output. Train on a quarter of the 4,096 triples and evaluate on the other 3,072. Each of twelve fresh seeds 7400–7411 fixes a split and initial parameter values shared by the four single-hidden-layer models. Use width 256 with biases, PyTorch initialization, cross entropy and full-batch Adam at 0.005. The depth control has an additional 256-unit biased ReLU layer.

For unseen logits remove the least-squares fit of the three sets of pair indicators, fitted jointly using only the unseen positions. The remaining scores $NF$ use the whole unseen batch and the split. The true answers only score the resulting predictions. The projection incorporates the prior that the centered correct scores sum to zero on every line. Chance accuracy is 6.25%. Raw accuracy is the argmax before correction.

Compare $\sigma_b(t)=t\Phi(bt)$ with $\Phi$ the standard normal CDF. The cases $b=1$ and $b=\infty$ denote GELU and ReLU. The intermediate settings increase the steepness of the transition. The code computes $\mathrm{GELU}(bt)/b$.

## During training

Mean unseen accuracy after removing pair effects, in percent, using the training activation at evaluation.

| Step | GELU | $b=4$ | $b=16$ | ReLU | Two ReLU layers |
|---:|---:|---:|---:|---:|---:|
| 0 | 6.29 | 6.23 | 6.07 | 6.06 | 6.28 |
| 25 | 6.05 | 6.22 | 8.35 | 7.79 | 8.11 |
| 50 | 5.87 | 7.73 | 19.59 | 14.44 | 13.96 |
| 100 | 6.10 | 21.70 | 61.14 | 46.88 | 17.50 |
| 200 | 6.99 | 41.66 | 82.47 | 72.12 | 19.03 |
| 600 | 7.94 | 63.93 | 92.36 | 86.75 | 22.30 |
| 1,200 | 8.66 | 74.09 | 95.16 | 91.35 | 24.56 |
| 2,400 | 9.52 | 82.25 | 96.87 | 94.34 | 26.83 |
| 4,800 | 10.57 | 88.85 | 98.08 | 96.44 | 29.52 |

| At step 4,800 | Median step to perfect fit | Training accuracy | Raw unseen | Unseen residual | Full centering $PF$ |
|---|---:|---:|---:|---:|---:|
| GELU | 102 | 100% | 0.11% | 10.57% | 12.03% |
| $b=4$ | 77.5 | 100% | 3.75% | 88.85% | 91.99% |
| $b=16$ | 82 | 100% | 9.51% | 98.08% | 98.93% |
| ReLU | 87.5 | 100% | 7.22% | 96.44% | 97.86% |
| Two ReLU layers | 42 | 100% | 0.92% | 29.52% | 33.99% |

The fastest fit had two layers. Its final raw training cross entropy was about $1.9\times10^{-6}$, the smallest here. Meanwhile a slower one-layer model reached much higher corrected accuracy. Full centering additionally uses the model outputs on training locations.

## Switch the activation after training

Rows denote training. Columns denote evaluation on the identical parameters. Each cell gives mean residual accuracy in percent at step 600 followed by step 4,800.

| Trained with | Evaluate GELU | Evaluate $b=4$ | Evaluate $b=16$ | Evaluate ReLU |
|---|---:|---:|---:|---:|
| GELU | 7.94 → 10.57 | 7.64 → 9.93 | 7.68 → 10.08 | 7.70 → 10.09 |
| $b=4$ | 44.06 → 71.37 | 63.93 → 88.85 | 63.92 → 88.89 | 63.71 → 88.69 |
| $b=16$ | 64.33 → 84.82 | 90.73 → 97.59 | 92.36 → 98.08 | 92.04 → 98.00 |
| ReLU | 60.63 → 83.42 | 84.24 → 95.48 | 86.59 → 96.38 | 86.75 → 96.44 |

At step 600 the $b=16$ and ReLU models evaluated with GELU each retained perfect training accuracy on 9/12 seeds. Every other cell had 12/12. By step 4,800 every cell had 12/12. Swapping only at evaluation can cost many points and still leave strong performance. The opposite intervention on the GELU-trained weights recovers very little.

All prespecified numerical predictions passed. The paired ReLU advantage over GELU was 78.81 points at step 600 and 85.87 at step 4,800, with paired sample standard deviations 5.07 and 2.30. ReLU won all twelve pairs both times. In the exploratory monotonicity check $b=16$ beat ReLU on 11/12 pairs at step 600 and 10/12 at 4,800. Thus the mean performance did not increase monotonically with steepness. The comparison does not identify an optimal activation outside the tested grid.

## One mathematical distinction

A hidden preactivation on concatenated one-hot triples has form $t=a_i+b_j+c_l+d$. All terms of degree at most two in $t$ omit at least one operand after expansion. Both $N$ and $P$ annihilate them. For fixed finite $b$ and a small positive scale $\epsilon$,

$$
\sigma_b(\epsilon t)=\epsilon t/2+
\frac{b\epsilon^2 t^2}{\sqrt{2\pi}}-
\frac{b^3\epsilon^4 t^4}{6\sqrt{2\pi}}+O(\epsilon^6).
$$

This follows by integrating the Taylor series for the normal density. On a fixed finite grid the projected response is $O(\epsilon^4)$, while ReLU scales exactly as $\epsilon$ and may have a nonzero projected response. For example the three-fold mixed difference at binary inputs of $[i+j+l-2]_+$ has magnitude one. This calculation concerns a fixed feature near the origin. It offers a candidate mechanism and does not by itself explain the learned weights after Adam.

Run `python -m experiments.activation` with PyTorch 2.9.1 CPU or append `--summarize` to reuse the measurements. [Tests](../test_activation.py) check initialization matching and the training path of each endpoint against the independent 07d implementation.

[Research findings](../README.md)
