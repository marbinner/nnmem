# 02 · When is a sign flip invisible to training?

## Prediction

Let $D$ be diagonal with entries in $\{-1,1\}$. Compare a dataset $(X,y)$ with $(DX,Dy)$, where examples are rows. Both have the same input norms and singular values. In fact even the **joint** feature and label second moments are preserved. Writing $A=[X\ y]$ gives $(DA)^\top DA=A^\top A$.

**Proposition.** If a deterministic scalar model is odd in its input for every parameter value, then the squared loss is identical as a function of the parameters on both datasets. For identical initial optimizer state and the same sequence of batch indices, every deterministic gradient-based update is identical wherever gradients exist.

**Proof.** For each row, $f_\theta(d_i x_i)-d_i y_i=d_i(f_\theta(x_i)-y_i)$. Squaring removes the sign. The two loss functions agree term by term, so their derivatives agree. Induct on the optimizer state and parameters. This also covers any per-example loss invariant under jointly flipping prediction and target. For models with internal state the state updates must also respect the symmetry. $\square$

Bias-free linear layers and tanh are odd, and composition preserves oddness. For squared loss the condition is necessary for invariance for *all* single-example datasets with both label signs allowed. To see this, subtract the equality for $y=-1$ from that for $y=1$. The left side gives $-4f_\theta(x)$ and the flipped side gives $4f_\theta(-x)$. This converse concerns equality of losses, which is stronger than equality of gradients.

## A rigorous counterexample to a universal speedup

Consider a fixed ReLU representation $\phi(x)=(\operatorname{ReLU}(x),\operatorname{ReLU}(-x))$ and a trainable linear readout. Take $x_1=(1,0)$ and $x_2=(r,\sqrt{1-r^2})$ with $0<r<1$. The two feature vectors are unit vectors with dot product $r$. After jointly negating the second input and label, the new dot product is zero because their supports are disjoint.

By [the two-input formula](01-two-inputs.md), the original target has eigenvalue $1+r$ for matching labels and $1-r$ for opposite labels. The transformed target has eigenvalue 1 in both cases. From zero at $0<\eta\le 1/2$, the flip accelerates contraction for opposite labels and slows it for matching labels. So breaking odd symmetry alone cannot predict the sign of the effect. This example is a fixed representation. The next test trains both layers.

## Independent numerical experiment

Draw a uniformly rotated orthonormal basis $(u_1,\ldots,u_{32},v_1,\ldots,v_{32})$ in 64 dimensions by Gaussian QR with sign correction. For pair $i$, use $u_i$ and $r u_i+\sqrt{1-r^2}v_i$. Sample 64 independent fair label signs, once per seed. Flip the second input and label of every pair. The transformed distribution still has 64 independent bits conditional on the inputs.

Train $f(x)=a^\top h(W^\top x)/\sqrt{128}$ with both layers trainable and either tanh, ReLU or $h(z)=\tanh(z+0.5)$ with the shift held fixed. Duplicate the initial Gaussian hidden weights with opposite output weights so initial predictions vanish. Both datasets start from identical weights. Use full-batch gradient descent with learning rate 0.05 on half the sum of squared errors. Record steps to MSE ≤ 0.05, with a budget of 5,000. ReLU uses zero derivative at zero. All runs reached the threshold.

| Cosine | Activation | Original median | Flipped median | Median paired ratio | Flipped faster |
|---:|---|---:|---:|---:|---:|
| 0 | tanh | 38 | 38 | 1.00× | 0/21 |
| 0 | ReLU | 39 | 39 | 1.00× | 6/21 |
| 0 | shifted tanh | 42 | 42 | 1.02× | 11/21 |
| 0.9 | tanh | 158 | 158 | 1.00× | 0/21 |
| 0.9 | ReLU | 148 | 42 | 3.58× | 21/21 |
| 0.9 | shifted tanh | 166 | 93 | 1.78× | 21/21 |
| 0.99 | tanh | 779 | 779 | 1.00× | 0/21 |
| 0.99 | ReLU | 904 | 40 | 22.90× | 21/21 |
| 0.99 | shifted tanh | 831 | 118 | 6.84× | 21/21 |

The ratio is original steps divided by flipped steps **within each seed**, then the median over seeds 100–120. The same seeds are reused across settings. All 63 bias-free tanh comparisons ended with exactly equal weights. The symmetry theorem predicts that equality. The speed ratios for the other activations are empirical and specific to this setup.

## A geometric clue

In the original dataset a conflicting pair at distance $\sqrt{2(1-r)}$ requires any exact interpolant to have Lipschitz constant at least $2/\sqrt{2(1-r)}$. After the transformation, the distance within each pair is $\sqrt{2(1+r)}$ and across pairs it is $\sqrt 2$. Thus the minimum distance obstruction disappears for unrestricted functions. For an odd model, the original constraints remain implicit even after the transformation. Neither distance bound is a theorem about optimization time.

Run `python symmetry.py` after installing [the dependencies](../requirements.txt). See [code](../symmetry.py), [paired measurements](../results/symmetry.csv) and [invariance tests](../test_symmetry.py).

[Research findings](../README.md)
