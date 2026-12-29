# nnmem

**What makes a dataset easy to memorize?** We start with one bit, one parameter and one gradient step. Each study adds a controlled change to the data, model or optimizer. We make a prediction, prove what we can and measure how the prediction fails.

## Findings

The numbers below are stable references. **Proved** means the result follows under the assumptions in the linked study. **Measured** means it was observed in the specified setup. Ratios computed per seed can differ from ratios of medians.

### Information and optimization

| ID | Evidence | Finding |
|---|---|---|
| F01 | [Proved](studies/00-one-bit.md#one-scalar-one-random-label) | **Recording a bit and fitting it to low error can happen at different times.** From zero, a scalar records a fair sign in one exact gradient step. At learning rate 0.05 it needs 30 steps to reach squared error 0.05. |
| F02 | [Proved](studies/00-one-bit.md#the-first-update-of-any-differentiable-program) | For a known zero-output initialization and a known target pattern multiplied by one random sign, **initial sensitivity along that pattern decides whether learning starts**. Zero sensitivity traps full-batch descent. Otherwise the first exact update contains the bit. The proof also gives the optimal decoding error under Gaussian observation noise. |
| F03 | [Proved](studies/00-one-bit.md#how-much-information-does-a-low-loss-require) | Predicting independent fair signs with expected MSE at most 0.05 requires retaining **at least 0.902 bits per independent sign** conditional on independent side information. This counts independent bits, which can be fewer than the number of rows. |

### Geometry, features and symmetry

| ID | Evidence | Finding |
|---|---|---|
| F04 | [Proved and checked](studies/01-two-inputs.md) | **Switching label agreement reverses the faster representation.** At cosine 0.8 and rate 0.05, linear vs quadratic features needed 16 vs 18 steps on matching targets and 150 vs 83 on opposite targets. All 1,088 finite predictions matched training. |
| F05 | [Proved and checked](studies/01-two-inputs.md) | **Changing only the learning rate can also reverse the winner.** For matching labels, the linear and quadratic contraction factors cross at $2/(2+r+r^2)$ for cosine $0<r<1$. At cosine 0.8 and rate 0.9, quadratic won in 3 steps vs 4. |
| F06 | [Proved and checked](studies/02-sign-symmetry.md#prediction) | **Odd networks cannot distinguish a joint input-label sign flip** under squared loss with matched updates. All 63 bias-free tanh comparisons ended with identical weights. |
| F07 | [Measured](studies/02-sign-symmetry.md#independent-numerical-experiment) | **Identical joint second moments can hide a 22.90× difference.** At pair cosine 0.99, the median paired speedup after flipping one member of each pair was 22.90× for ReLU and 6.84× for shifted tanh across 21 seeds. Both sped up on 21/21 seeds. |
| F08 | [Proved counterexample](studies/02-sign-symmetry.md#a-rigorous-counterexample-to-a-universal-speedup) | Breaking odd symmetry does **not** guarantee a speedup. A fixed ReLU representation gives opposite effects for matching and conflicting labels. |

### Pilot observations

| ID | Evidence | Finding |
|---|---|---|
| F09 | [Measured](PILOT.md#1-start-with-an-exact-prediction) | For synthetic pairs at cosine 0.99, a trainable ReLU network needed median 18.5 steps for matching labels vs 1,026.5 for opposite labels. The latter took only 57 steps to first perfect sign accuracy. |
| F10 | [Measured](PILOT.md#2-separate-memorization-from-generalization-on-digits) | Replacing digits with random directions made the same shuffled labels faster to fit in 20/20 runs. Median steps fell from 158.5 to 65. Held-out parity accuracy stayed near chance. |
| F11 | [Measured](PILOT.md#dependence-on-individual-labels) | Removing a label from training on similar digit pairs reduced accuracy on that point by 35.6 percentage points for matching pairs vs 60.6 for opposite pairs. |
| F12 | [Measured](PILOT.md#4-how-far-can-initialization-predict-training) | On shuffled digits, median absolute error in time predicted by the initial gradient kernel fell from 181.3% at width 64 to 3.0% at 1,024, then rose to 6.9% at 4,096. The prediction error changed sign. |

## Open questions

- **Q01 · From the first step to the whole trajectory.** Can evolving directional sensitivity explain the signed prediction error in F12? Compare a constant kernel, a scalar rescaling and a freshly measured kernel at matched checkpoints.
- **Q02 · From one pair to interacting pairs.** Which cross-pair correlations invalidate F04? Keep the random bits fixed while tuning the cross-pair inner products.
- **Q03 · Symmetry breaking.** Can the even part of a model's response predict the speedup in F07? Vary the bias continuously and hold the input distribution fixed.

## Reproduce the studies

Use Python 3.12 and install `requirements.txt` in a virtual environment. No GPU is needed.

| Study | Method | Code and results |
|---|---|---|
| [00 · One bit](studies/00-one-bit.md) | Scalar descent, noisy decoding and a sharp information bound | Analytic proofs |
| [01 · Two inputs](studies/01-two-inputs.md) | Exact feature maps and explicit parameter updates | [exact_pairs.py](exact_pairs.py) · [1,152 checks](results/exact_pairs.csv) |
| [02 · Sign symmetry](studies/02-sign-symmetry.md) | 32 pairs, 64 independent labels, three activations | [symmetry.py](symmetry.py) · [189 paired runs](results/symmetry.csv) |
| [Pilot](PILOT.md) | Trainable ReLU networks, input noise, label dependence and width | [Reproduction instructions](PILOT.md#reproduce) · [All results](results/) |

```sh
python -m unittest -v
python exact_pairs.py
python symmetry.py
```

## Interactive explorer

Open [the live explorer](https://marbinner.github.io/nnmem/) or open `docs/index.html` locally. The two simplest studies compute curves from their equations in the browser. The others plot results from the CSV files. Run `python build_site.py` after editing this index or regenerating measurements. The site has no third-party scripts or tracking.

## Updating the research record

For every release, add new findings to this README with a stable ID, evidence type, assumptions and a link to the derivation or measurements. Preserve counterexamples and discrepancies. If a finding changes, correct its entry and link to the new evidence. Keep untested predictions under open questions.
