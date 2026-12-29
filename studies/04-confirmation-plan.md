# 04 · Confirmation on natural inputs with random answers

[Original search plan](04-search-plan.md) · [Training code](../experiments/sign_vision.py) · [Data loader](../experiments/vision_data.py)

Can changing only the signs of input rows make independent random labels easier to memorize? We are testing a property of the training procedure. There is no test-set signal in these labels. This study uses public image datasets as sources of structured input geometry.

## Development and selection

We used six development seeds (26–31), the first 20,000 training images each of MNIST and Fashion-MNIST, two label settings, two optimizers, six architectures, two preprocessing choices and four row-sign choices. That gave 2,304 runs. In this grid **simple random signing** was often about as effective as trying to optimize a kernel criterion. In particular with a single hidden ReLU layer, ten classes, Adam and uncentered images, a random input sign reduced epochs to loss 0.1 in 12/12 comparisons. Median paired ratios were about 1.15 on MNIST and 1.29 on Fashion-MNIST. Some convolutional effects were much smaller.

The confirmation retains all of these combinations, including the weak ones. The comparison above is chosen after development. We have not evaluated the held-out data on these runs.

## Sample and interventions

For seeds 10000–10015 and each dataset, sample 256 distinct training images uniformly without replacement from the reserved last 40,000 training images of MNIST or Fashion-MNIST, or all 50,000 CIFAR-10 training images. Sampling is independent between seed identifiers. The samples may overlap across seeds. Skip all semantic labels. Draw either independent fair signs or independent uniform ten-class targets. Hold everything fixed within the comparison, including the model initialization and order of minibatches.

Either use raw pixels in $[0,1]$ or subtract the sample mean image. Scale each example to unit root mean squared pixel value. Use four row signs, all computed without labels.

1. **Original** uses all $+1$.
2. **Random** uses independent fair signs.
3. **Maxcut** starts with those same random signs. For the cosine Gram matrix $G$ of the preprocessed inputs, define

$$
O=G/2,\qquad E=(\sqrt{1-G^2}/2+G\arcsin(G))/\pi.
$$

   All operations here are elementwise. Set $W=O\odot E$ with diagonal zero. Up to eight greedy sweeps decrease $s^\top W s$ by flipping one sign at a time. This is the sign-dependent term in the squared Frobenius norm of the two-layer ReLU tangent kernel $O+\operatorname{diag}(s) E\operatorname{diag}(s)$ with adjusted targets. The criterion is a heuristic outside that setting.
4. **Mincut** runs the same update in the increasing direction. The names describe local searches. They do not guarantee a global optimum.

With **ten classes**, multiply the input alone by its sign, keeping every target unchanged. With **binary labels**, multiply both image and label by the same sign as in [02](02-sign-symmetry.md). Uniform random binary labels remain independent given the inputs. Joint signing preserves all empirical second moments of the concatenated rows before any subsequent recentering. It also preserves the exact logistic loss of an odd network.

## Training

Use the same single-threaded CPU implementation throughout. Test one biased hidden layer with ReLU or GELU, three biased hidden layers with ReLU, a bias-free one-layer tanh model, and a two-convolution ReLU network with or without batch normalization. Fully connected hidden layers have width 128. Use default PyTorch initialization, Adam at 0.001 or SGD with momentum 0.9 at 0.02, batch size 64, float32, and at most 120 epochs. Use binary logistic loss or ten-class cross entropy. Evaluate the full sample after each epoch with batch-normalization statistics frozen. Stop once both the loss threshold and perfect accuracy have been reached at least once. Count first hits separately. No learning rates are selected from held-out performance.

There are **9,216 planned training runs** (6,144 MLP, 3,072 convolutional). A run is one model initialization, image sample and setting trained once. A group of four runs shares all inputs except the designated intervention. These are dependent comparisons across combinations.

## Predictions

- **Primary.** With one biased hidden ReLU layer, Adam, uncentered images and ten unchanged random classes, predict a median paired ratio of original to random epochs to loss 0.1 greater than 1.05 **separately on each of the three datasets**, and more than eight strict wins out of 16 on each. This extends the claim to an unseen dataset. Report the full three-way outcome.
- **Negative control.** Predict identical integer epochs to binary loss 0.1 for original and joint random flips in the bias-free tanh network for both preprocessing choices and optimizers on all datasets. Exact equality of losses holds in real arithmetic. Rounding may affect implementations.
- **Mechanism.** Within the primary settings, predict a smaller relative gain from random signing after centering on at least two datasets. We do not expect Maxcut to improve the median paired ratio relative to Random by over 10% on any of the three uncentered primary settings.
- **Scope.** Report all sign comparisons and counts of wins, losses, ties and non-hits, including convolutional models, other activations and optimizers. The secondary metrics are first 90% and 100% training accuracy. One epoch is four updates. Compare numbers of training updates and report preprocessing separately.

If a run misses a threshold treat it as censored, record `-1` and compute a ratio of restricted epochs (minimum of the true time and 121, with a miss contributing 121). Always report the number of misses. Count two misses as a tie for this restricted metric. If nonfinite training occurs, report it separately and do not silently drop it. Do not use held-out data to redesign this study.

## Reproduction

Use the repository requirements and the CPU build of PyTorch 2.9.1. Images are downloaded into the ignored data directory only. Run `python -m experiments.vision_data --download` to fetch and check the public training files. Then run `python -m experiments.vision_grid mlp dev` and `python -m experiments.vision_grid cnn dev` to reproduce the development rows. Replace `dev` by `confirm` for the reserved panels. Use `--resume` to continue a consistent interrupted prefix, or `--summarize` to validate the saved grid and recompute summaries.

[Grid code](../experiments/vision_grid.py) · [Development MLP](../results/vision_dev_mlp.csv) · [Development CNN](../results/vision_dev_cnn.csv) · [Research findings](../README.md)
