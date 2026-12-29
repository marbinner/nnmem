# 04c · Can a sign change on just the first minibatch change the training outcome?

[Original comparison](04-confirmation-plan.md) · [Symmetry argument](02-sign-symmetry.md)

One of 192 comparisons with binary labels and a bias-free tanh MLP disagreed on its first epoch to loss 0.1. At CIFAR-10 seed 10015 with raw inputs and momentum SGD, the original and jointly signed runs took 112 and 80 epochs. A replay with a single expression for both signs of the margin gave identical trajectories at the recorded checkpoints. We use this observation to design the following test.

## A single intervention

Draw 256 CIFAR-10 training images and independent fair labels on each of 16 new seeds 10100–10115. This is a **new draw** from the same image pool, with overlap possible. Use the 04 data pipeline, bias-free tanh width 128, PyTorch initialization, minibatches of 64 and SGD with learning rate 0.02 and momentum 0.9. Run all models for 480 updates. Use the same order and initial weights in each pair.

1. At the first update only, give one network the original images and labels, the other the same minibatch with random joint sign flips. Both optimize binary cross entropy with logits, using targets $(1+y)/2$.
2. At every subsequent update, give both networks **exactly the same unsigned data**. Use `logaddexp(0, -y*f)` in both. The two paths can differ only because of the state stored in parameters and the momentum buffer after the first step.
3. Measure the maximum absolute difference in signed training margins, parameters and momentum buffers after the first step and every four updates. Measure full training loss and accuracy on the original inputs at each of those times. Include every pair, even those which never fit.

Compare uncentered float32, uncentered float64, and sample-centered float32. Include a fourth control with uncentered float32 where even the first update uses the margin expression in both paths, with the same random sign intervention. This totals 64 pairs. The float64 model casts the standard float32 initialization to float64 as before.

## Predictions

- On uncentered float32 inputs using binary cross entropy at the first step, at least 8 of 16 pairs will differ in a margin by more than 0.1 at some saved checkpoint. Median maximum margin difference immediately after the first step will lie below $10^{-5}$.
- Centering will reduce the median peak margin difference by at least a factor of ten relative to the previous condition. The margin-expression control will agree in margins at every saved checkpoint.
- For float64, expect a smaller median initial discrepancy than float32. Explore whether that translates into agreement after 480 steps. Report how often the two paths agree on the first epoch to loss 0.1, with joint misses reported separately.

This tests numerical stability of a particular optimization procedure. The random signs preserve the real-valued mathematical objective, and neither path is the ground truth of the real-number dynamics.

[Research findings](../README.md)
