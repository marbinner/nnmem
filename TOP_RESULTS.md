# Three things a perfect training score can hide

[Try these results in the algebra explorer](https://marbinner.github.io/nnmem/algebra.html) · [Full findings index](README.md#findings) · [Reproduction guide](README.md#reproduce-the-studies)

**Which facts about a learning problem survive when we hold the information in the data fixed?** Here are the three results I would build the next experiments around. The first links representation to training dynamics. The second is a controlled neural experiment with a mathematical baseline. The third combines an identifiability theorem and an intervention on trained networks.

| What changed? | What stayed fixed? | Main result |
|---|---|---|
| [One redundant input coordinate](#1-one-redundant-sign-changes-the-width-by-orders-of-magnitude) | The four symbols, their information and the target | At length 32, at least **601,080,390** hidden units versus at most **23,936** |
| [How we read the scores](#2-the-rule-is-in-the-scores-even-when-the-model-predicts-below-chance) | All network weights and all training examples | **3.10% → 86.22%** on unseen triples, using unseen scores alone |
| [The length of the expression](#3-a-network-can-get-every-binary-answer-wrong-and-nearly-every-triple-right) | The learned binary layer reused at every step | **61 of 64** models missed every pair, yet the group averaged **99.93%** on unseen triples |

These are our strongest results by the size of the controlled change, the strength of the evidence and how much of the effect we can explain. They are research notes. The claims below are limited to the stated models and distributions. No claim of priority is implied.

## 1. One redundant sign changes the width by orders of magnitude

**Proved, with exact integer checks.** Add $k$ independent uniform symbols modulo four. The two input signs $(u,v)$ take the successive values $(+,+),(-,+),(-,-),(+,-)$. They already identify the symbol. The target is the point on the unit circle at the resulting multiple of 90 degrees. Compare $(u,v,0)$ with $(u,v,uv)$. Both carry exactly two bits per symbol.

Use one hidden layer with real activation $t^k$ and a linear readout. For the **two-sign input**, every width-$H$ network has mean squared error at least

$$
2^{-k}\sum_{r=0}^k\left[\binom{k}{r}-H\right]_+ .
$$

For the **three-sign input**, $4\binom{k+2}{3}$ units suffice for zero error. At length 32, the latter width leaves at least **99.9858% of the zero predictor's error** in the original encoding. The enriched construction was checked with rational arithmetic on classes covering every one of the $4^{32}$ words.

**Why this works.** The original $2k$ signs are independent. Collect correlations with products of $r$ first signs and $k-r$ second signs into a matrix. Each hidden unit gives rank at most one. The target gives a scaled permutation matrix with $\binom{k}{r}$ equal singular values. Adding the product sign breaks the rank restriction and makes every centered single-symbol lookup available. A network can interpolate on the first symbol and counts of the remaining symbols. That construction works for any fixed finite abelian group with all centered lookups.

**The catch is cancellation.** The compact formulas can involve enormous terms that nearly cancel. If we minimize the expected sum of absolute neuron contributions over all exact solutions, every minimizer ignores the extra sign. For $k\ge4$ those solutions need at least $2^k$ units. We have a sharp optimum for this particular cost. It would take separate evidence to conclude an optimizer prefers it.

**Does this extend to ordinary ReLUs?** A [separate result](studies/10-training.md) gives an exponential versus polynomial gradient descent time separation with a shared, deliberately structured initialization. With the extra sign, one example per possible integer sum suffices for correct classification of every word. At length five the enriched model trained on 16 words got all 1,024 right. The two-sign model got 272 right after the same 9,699,643 updates. Both layers trained, but the counting features hardly moved. The short runs check the construction. The separation at large lengths comes from the proof.

**What predicts the cost on other groups?** For ReLU networks we can [compute the exponential rate of the minimum weight cost from a one-symbol matrix](studies/11-rates.md). For cyclic addition this gives a simple test. A regular polygon alone allows polynomial cost exactly at prime alphabet sizes. Modulo 12 one Fourier channel at each of orders 2, 3 and 4 suffices, even without the target frequency of order 12. [Enumeration across 39 groups](studies/11-encodings.md) confirmed the more general dimension formula.

**Can initialization unlock the extra coordinate?** In the four-symbol example at length 32, changing how weight vectors at different positions share a direction increased the expected squared population readout gradient by a [certified factor of $1.21\times10^{17}$](studies/11-calculation.md). Every position still has the same Gaussian distribution and the full covariance is the same. This ratio measures initial signal. The [one-step learning proof](studies/11-initialization.md) assumes access to the group action and polynomial resources that can be large.

[Compare both curves](https://marbinner.github.io/nnmem/algebra.html#gradient) · [Width proof](studies/10-encoding.md) · [Cancellation theorem](studies/10-cancellation.md) · [Certificates](results/encoding_exact.csv) · [Tests](test_encoding.py)

**Context.** [Marchetti et al.](https://proceedings.mlr.press/v306/marchetti26a.html) give an exponential sufficient construction for sequential group composition using an identity valid on real inputs. A finite orbit admits extra identities. Our lower and upper bounds show how much the encoding matters when interpreting necessity. These width statements concern squared-error representation, with no guarantee that a given initialization or training procedure discovers the solution.

## 2. The rule is in the scores even when the model predicts below chance

**Measured on new seeds after a public prediction.** Train a width-256 ReLU MLP to predict three-input operations on 16 symbols. Randomly rename the symbols independently in each slot and in the output. Show 1,024 of the 4,096 possible triples, train by full-batch Adam on cross entropy for 600 steps, and evaluate all 3,072 unseen triples. All 132 networks across eleven tasks reached perfect training accuracy.

On four-bit addition, the model's most likely answer was right **3.10%** of the time, below the uniform baseline of 6.25%. Freeze the weights. On the unseen inputs, regress each class score on indicators for every possible pair of operands. Subtract that fit. Take the highest remaining score. Accuracy rose to **86.22%**, ranging from 76.66% to 94.73% over 12 seeds.

| Operation | Raw | Training labels alone, minimum-norm extension | Unseen scores alone, residual | Center all scores |
|---|---:|---:|---:|---:|
| Four-bit addition | 3.10% | 23.60% | **86.22%** | 90.05% |
| $C_4\times C_2^2$ | 1.26% | 23.78% | 50.30% | 55.98% |
| Addition modulo 16 | 0.47% | **23.48%** | 21.02% | 24.79% |
| Mixed, right grouping | 0.32% | **23.63%** | 9.77% | 11.90% |
| Balanced shuffled answers | 6.42% | 6.42% | 6.02% | 5.99% |

**Why test this residual?** Each structured task has the Latin property. Varying one input while fixing the others runs through all answers once. Its centered target sums to zero along every such line. Pair effects can align with the training answers only by having the opposite total alignment on unseen inputs. The residual keeps the part of the unseen predictions orthogonal to all pair effects. Under the random renamings, every predictor affine in the observed labels with independently fixed coefficients has **zero expected unnormalized residual alignment**. We measured positive alignment on all 120 structured runs.

**What it costs.** This diagnostic uses the domain, the split, the line constraint and a batch of unseen inputs. It uses neither answer labels nor training-row logits at projection time. The model itself learned from labeled examples. The control shows that the residual can lose to a simpler label-based method. The theorem concerns alignment, with no top-one guarantee.

**One question at a time.** A [fresh panel of 432 fits](studies/07-references.md) tested a related correction without the split mask or a test batch. Compare the query to 16 balanced reference triples by replacing each subset of its inputs and alternating signs. On four-bit addition, mean accuracy rose from **2.59% to 71.36%** for the bias-free ReLU. This costs up to 113 model calls, some potentially at training inputs. All six training recipes fit every training answer. On the unseen-only diagnostic, changing only the activation of a biased one-layer network from ReLU to GELU took accuracy from **84.87% to 8.25%**.

A [second experiment and minimax proof](studies/12-budget.md) give a more efficient choice of calls. On new seeds, excluding the actual query symbol and avoiding repeated alternatives reached 74.20% with 106 calls, against 65.01% for independent references and 2.43% raw. The optimality result is for estimating the full interaction with unrestricted lower-order effects. The observed accuracies depend on the task and trained model.

**Does longer training close the gap?** In [60 fresh fits](studies/07-activation.md) all networks had achieved perfect training accuracy by step 106. At step 4,800 the unseen-only correction gave **96.44%** for ReLU and **10.57%** for GELU. Switching the trained GELU to ReLU at inference gave just 10.09%. The reverse swap retained 83.42%. All four settings still fit every training label. Training had changed the information the weights made available to the same readout procedure.

[Change an individual prediction](https://marbinner.github.io/nnmem/algebra.html#scores) · [Predictions recorded before training](https://github.com/marbinner/nnmem/blob/9a20e28/studies/07-transfer-plan.md) · [All eleven operations](studies/07-unseen.md) · [Proof](studies/07-moments.md) · [Per-seed data](results/unseen.csv) · [Leakage checks](test_unseen.py)

**Context.** This connects [functional ANOVA](https://proceedings.mlr.press/v108/lengerich20a.html) and [restricted loss in grokking](https://arxiv.org/abs/2301.05217). The regression uses the known product domain. We did not use a list of frequencies extracted from the true rule.

## 3. A network can get every binary answer wrong and nearly every triple right

**Proved ambiguity and measured its consequences.** Learn one width-32 bilinear layer and reuse it twice to predict $(x*y)*z$. The hidden 16-symbol operation is $x*y=x+P(y)$, where $+$ is four-bit addition and $P$ is a fixed permutation. The network sees one-hot symbols and the final answers of a random quarter of all triples.

Across 64 runs it averaged **99.93% on unseen triples**. In **61 runs it got all 256 pairs wrong**. Reusing the same learned layer on longer expressions gave a striking alternation.

| Word length | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|
| Mean accuracy | 2.75% | 99.93% | 2.72% | 99.95% | 2.73% | 99.96% |

**Why this is possible.** Add a fixed four-bit shift after each binary step. Two copies cancel on a triple. Any odd length hides the shift and every even length exposes it. A uniform hidden shift leaves exactly four bits undetermined even after observing every odd-length answer, given the rest of the operation. The vector-valued network has a larger ambiguity. Each of 15 nonconstant Walsh coordinates can independently flip sign. We characterized all **32,768** unit-mass signed solutions of the full left-grouped score equations. Changing the grouping to $x*(y*z)$ leaves just **two** for the same operation.

**One more label.** Adding a single known pair to the training loss gave **13.41%** on the other pairs. Using that same pair with a decoder gave **99.95%**. If $a*b=r$ and $T$ is a perfect left-triple oracle, then $T(a,b,y)=r*y$ enumerates every possible left operand $v_y$. The query $T(r,y,z)$ gives $v_y*z$. That reconstructs the whole binary table in at most 272 oracle calls. It uses the Latin property, the known grouping and extra computation. With the actual learned oracle it recovered every pair in 62/64 runs.

[Interactive length experiment](https://marbinner.github.io/nnmem/?study=words#experiments) · [Evidence](studies/09-transfer.md) · [All solutions](studies/09-roots.md) · [Error barriers](studies/09-stability.md) · [Raw outcomes](results/word_transfer.csv)

**Context.** Work on [group multiplication circuits](https://proceedings.mlr.press/v235/stander24a.html) studies how a model implements an operation. Here even an exact answer on every training-length word can leave the internal operation unidentified. This makes testing new expression lengths particularly informative.

---

**The common lesson** is to measure three things separately. How expensive is the rule to represent? Where does its signal appear in the learned function? Which parts of the rule could the training answers possibly identify? On these tasks, answering just one question can give a misleading account of the other two.
