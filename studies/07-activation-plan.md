# 07e · What if we let the smooth network keep training?

[Motivating comparison](07-reference-plan.md) · [Definition of the unseen residual](07-unseen.md)

In the first twelve 07d runs of each kind on four-bit addition, changing one hidden layer from biased ReLU to biased GELU took mean unseen-only accuracy from about 85% to 8%, even though both fit the training set. Here are the tests we fixed after that observation, before running the panel below.

## Model and interventions

Keep the 07d four-bit task and 25% split procedure. Use **new seeds 7400–7411**, default PyTorch initialization with biases, one 256-unit hidden layer, full-batch Adam at 0.005 and cross entropy. Within a seed use identical initial parameter values, 1,024 training rows, input and output renamings, and held-out triples. Compare four pointwise activations

$$
\sigma_b(t)=t\Phi(bt), \qquad b=1,4,16,\infty
$$

where $\Phi$ is the standard normal CDF. The endpoints are GELU and ReLU. At 0 give ReLU derivative zero as in PyTorch. Include the previous two-hidden-layer ReLU model as a depth control with its own default second layer and readout. This gives 60 fits.

Evaluate steps 0, 25, 50, 100, 200, 600, 1200, 2400 and 4800. Record first perfect fit, cross entropy, raw training and test accuracy, full interaction $PF$ and unseen-only residual $NF$. On each trained one-layer model additionally evaluate **all four** activations holding every parameter fixed. The test-time swap is a diagnostic. The swapped network need no longer fit the training answers. Record its training accuracy too.

## Predictions

- At 600 and 4800 updates expect the one-layer ReLU to exceed GELU by **at least 30 percentage points** in mean $NF$ accuracy. Expect at least eleven of twelve fits of each to be perfect on training inputs at each of those times.
- At 600 updates expect $b=16$ to beat $b=1$ by over 20 points on the same residual metric. Test monotonicity across the four choices descriptively.
- If the difference reflects learned features, changing a trained GELU to a ReLU at evaluation alone should recover little. At step 600 predict the swapped mean $NF$ accuracy will be **below 35%** and below the ReLU trained as ReLU. Explore the reverse swap and the depth control without a prediction.

## Rationale and limits

For small inputs, $\sigma_b(t)=t/2+b t^2/\sqrt{2\pi}+O(b^3 t^4)$. On concatenated one-hot triples the constant, linear and quadratic terms all vanish under either projection. A hidden ReLU can produce three-way interactions at first order in the weight scale. These facts concern the forward function at fixed parameters. Neither forces a particular outcome under Adam, which can change both the features and their scale. We are testing whether the distinction persists after fitting and whether it is reversible at inference.

[Research findings](../README.md)
