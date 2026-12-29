# 06b · Fixed training test on the parenthesis tasks

[Original predictions](https://github.com/marbinner/nnmem/blob/c39c499/studies/06-predictions.md) · [Network implementation](../experiments/table_fit.py)

## What was seen in development

The algebraic predictions held exactly in the six selected tables. We ran 600-step training pilots on Mixed with seed 0. At half coverage the 256-unit product network got every unseen top-one answer right in both orders. The original directional prediction for this setting may fail through a ceiling effect. We keep it as the primary comparison. At width 64 the harder order still classified most unseen examples correctly with substantial squared error. An unexpectedly weak ReLU result on **more** training data at a high learning rate led to separate exploratory follow-ups with seeds below 1000. Lowering the learning rate rescued the full-data pilot.

## Primary comparisons

Use the [Mixed](06-predictions.md) operation, fresh seeds **6100–6111**, and pair L and R with the same initial parameters and input indices. For every seed test the two orders, widths 64 and 256 of the product model, both 32-unit tied binary trees, and training fractions 0.25, 0.50 and 1.00. That gives 288 runs. Use the first exact fraction of a uniform permutation without replacement. Each smaller subset is contained in the larger one. Evaluate on the full complement, excluding training rows. A full-data run has no held-out fields.

- **Primary 1.** On the full table, compare counts of hitting normalized error at most 0.05 in 600 steps at product width 64. L should succeed more often. R cannot meet this criterion under the proved bound. Record times of first hits without using a timeout as a hit.
- **Primary 2.** Compare the mean paired difference in final held-out accuracy L minus R for the product model at width 256 and coverage 0.50. The original prediction is strictly positive. A tie or negative mean fails this prediction.
- **Secondary.** At 0.25 coverage the model may interpolate without generalization. Compare accuracies against uniform chance 1/16, time to first perfect training accuracy and actual normalized squared error. Compare the two computation trees on both orders. For R, a tree forced to merge the first two symbols can only transmit 16 coordinates across that cut. Its full-table normalized error must be at least 11/15. Report any violations.

## Further tests

- **Varying the operation.** With each of the six operations, both orders and seeds 6120–6127, train a width-64 product network on 0.25, 0.50 and 1.00 of the table. Report all 288 runs. We expect the exact loss floor to be informative about full-table error. It need not determine held-out accuracy.
- **MLP controls.** On Mixed, seeds 6140–6147, test both orders at 0.25, 0.50 and 1.00 coverage, for ReLU at learning rates 0.025 and 0.005, and the ordinary cubic at 0.025. All three networks have width 256 and no explicit bias. In addition to split metrics evaluate every run on the same designated second half of each seed's permutation, including for models trained on all entries. Those rows are held out only when excluded from training. Count units with zero ReLU activation on every one of the 4,096 triples at step 600. We expect the high-rate full-data failure to coincide with more inactive neurons, and the lower rate to reduce the failure. This is an exploratory mechanism test on new seeds.
- Keep structured omissions, alternative task families, the effects of explicit intermediate supervision and behavior beyond 600 updates separate.

## Training and reporting

Each run uses 600 full-batch Adam steps in float32 with learning rate 0.025 unless specified above, moment coefficients 0.9 and 0.999, denominator offset $10^{-8}$, no decay, no clipping and no stopping on test metrics. Optimize half the mean squared vector error divided by $1-1/q$. Report the normalized squared error **without** the half. Argmax gives top-one accuracy. Save checkpoints 0, 1, 10, 25, 50, 100, 200, 500 and 600. A first-hit field of $-1$ means no hit by step 600. If a nonfinite value occurs, report it and inspect the cause before making comparisons.

All factors are independent normal draws with standard deviations given by `initialize` in the linked code. For $s=\sqrt{qH}$ these are $(0.1/s)^{1/4}$ for product units, $(0.65/s)^{1/3}$ for the three tied binary factors, $(0.1/s)^{1/2}$ for ReLU, and $(0.1/(s\sqrt{405}))^{1/4}$ for cubic units. The model sees separate categorical slots. It receives no group structure, lookup table of the operation, Fourier features, or intermediate labels. The tied tree gets a grouping of input positions and reuses its learned bilinear map twice. Its intermediate output receives a uniform offset $1/q$ to convert a centered prediction to input coordinates. No normalization or hard decision is made between layers.

All results are conditional on these finite tables, hyperparameters and budgets. Random seeds resample initialization and split. They are not different algebraic objects. We will disclose selection from development and compare against the registered predictions even where a result is a tie.

[Research index](../README.md)
