# 04 · Searching for architecture-dependent changes in memorization

**Discovery plan.** Small theoretical examples can exaggerate effects. We will also look for interventions that work across datasets with no constructed near-duplicate pairs. This is a search protocol. A separate confirmation protocol will fix selected choices before evaluating held-out cases.

## Starting questions

1. Can row signs chosen without labels change the speed of memorizing independent random bits on ordinary inputs? Compare the original data to $(s_i x_i,s_i y_i)$ with $s_i\in\{-1,1\}$. This keeps every second moment of the augmented rows before centering. The setting does change the input distribution, and the transformed label is evaluated in the transformed task.
2. Is there a cheap way to predict which signing is faster before training? Try input geometry, parity components of the initial tangent kernel, and deliberately simple controls.
3. Can we induce the opposite response in two models with similar training accuracy at baseline? Include exactly invariant models, such as an odd predictor with no biases, as controls.
4. What if we keep labels completely unchanged, or train with real semantic labels? Faster training can also reflect a shortcut, particularly if a transformation uses the labels. Separate training loss from transfer and total work.

## Data separation

Use fresh independent labels chosen once per run. Fix the random number stream across every matched comparison, including sampling and parameter initialization. Keep each random assignment for the entire training run.

- **Development** uses synthetic data, the public small digits dataset and the first 20,000 examples of the MNIST and Fashion-MNIST training sets in storage order. Use seed identifiers below 1000. These runs can inform the design. They do not count as confirmation.
- **Held out** for the first confirmation are the last 40,000 training images in each of MNIST and Fashion-MNIST, all of CIFAR-10 and seed identifiers 10000–19999. Reserve their results until the follow-up protocol is committed. We may download and verify the file formats beforehand.
- A later task using semantic labels must have its own held-out evaluation. Use the official test set only to evaluate a frozen choice. No source images will be published in this repository.

## Controls and reporting

Test standard weight initializations, feature learning vs fixed representations, multiple depths, and changes of optimization algorithm. Include random signing, the unmodified data and simple preprocessing such as mean subtraction. Match learning rates and training budgets within comparisons. Distinguish thresholds in error, loss and margins. Publish paired times, failure counts, seed choices and negative or weak controls. Do not turn a selected maximum into an estimate of a typical effect.

Data sources include [MNIST](https://github.com/cvdfoundation/mnist), [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) and [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html). The interventions concern fitting on subsets and are not scores on the standard benchmarks.
