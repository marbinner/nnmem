# nnmem

[**Top three results**](TOP_RESULTS.md) · [Interactive experiments](https://marbinner.github.io/nnmem/) · [Algebra explorer](https://marbinner.github.io/nnmem/algebra.html) · [Highlights](#strongest-results) · [Full index](#findings) · [Open questions](#open-questions) · [Reproduce](#reproduce-the-studies)

**What makes a dataset easy to memorize?** We start with one bit, one parameter and one gradient step. Each study adds a controlled change to the data, model or optimizer. We make a prediction, prove what we can and measure how the prediction fails.

## Strongest results

**A perfect training score leaves three questions open.** How expensive was the rule to represent? How quickly could training find it? Which part of it did the data identify? The clearest experiments below hold the answers, information content or even the first update fixed while changing just one part of the problem.

### Three results to start with

1. **An extra sign can change the cost of computing the same function from exponential to polynomial.** Add 32 symbols modulo four. Two signs already encode every symbol. With one hidden layer of real 32nd powers, fitting the exact output scores needs **at least 601,080,390 units**. Append the product of those same two signs and **23,936 suffice**. At that smaller width the two-sign model retains at least 99.9858% of the squared error of predicting zero. The compact construction can suffer severe cancellation. [Proof and exact checks](studies/10-encoding.md) · [ReLU extension](studies/10-training.md) · [Explore the bounds](https://marbinner.github.io/nnmem/algebra.html#gradient)
2. **A network predicting below chance had learned a useful rule.** On renamed four-bit addition, 12 ReLU networks fit all 1,024 observed triples. They got **3.10%** correct on 3,072 unseen triples, below the 6.25% guessing baseline. Subtracting the part of each score explained by pairs lifted accuracy to **86.22%**. This used the whole unseen batch and the split, with no labels or training logits in the correction. On shuffled answers it gave 6.02%. On a separate panel the same diagnostic gave 84.87% for biased ReLU and only 8.25% for GELU. [All eleven tasks](studies/07-unseen.md) · [432-model check](studies/07-references.md) · [Inspect a prediction](https://marbinner.github.io/nnmem/algebra.html#scores)
3. **Nearly perfect triples can coexist with every pair wrong.** A model reused the same binary layer twice. On a 16-symbol operation, **61 of 64** runs got all 256 pairs wrong, yet mean unseen triple accuracy was **99.93%**. Two hidden shifts can cancel, leaving four bits unidentifiable even from every odd-length answer. One known pair used in a decoder raised accuracy on other pairs to **99.95%**. Adding the same pair to the loss gave 13.41%. [Proof](studies/09-roots.md) · [Measured recovery](studies/09-transfer.md) · [Explore word lengths](https://marbinner.github.io/nnmem/?study=words#experiments)

### What else survived a controlled test?

| Question | Strongest evidence | Where the claim stops |
|---|---|---|
| Can we predict the cost from the algebra? | [Proved](studies/11-rates.md) that a one-symbol matrix gives the exact exponential rate of the minimum shallow ReLU weight cost. For cyclic sums a regular polygon alone permits polynomial cost exactly at prime alphabet sizes. [66,980 encoding checks](studies/11-encodings.md) | This concerns score approximation with a particular norm. It need not rank top-one accuracy or training times. |
| Does matching the weight distribution at every position fix the gradient? | [Certified](studies/11-calculation.md) a **1.21 × 10¹⁷** ratio in the expected squared first readout gradient at length 32. Both initializations have identical Gaussian marginals and full covariance. | The shared initialization uses the group action. The ratio measures initial signal. |
| Does matching the initial gradient kernel fix training time? | [Proved and measured](studies/05-matched.md) **128,681 versus 490 steps** in a three-factor model with identical input geometry, labels, initial kernel and first update. | A controlled factorization exposes an imbalance the initial kernel misses. |
| Can just moving parentheses change generalization? | [Proved](studies/06-parentheses.md) that exact width in a product model changes from **15 to 132**. A [tied binary network](studies/06-training.md) grouping the right pair first got **99.98%** on unseen Mixed R triples. Grouping the other pair first gave 7.86%. | The exact width and training results use different model classes. |
| Can a smaller model transfer better after both fit? | [Measured](studies/06-training.md#faster-fitting-poorer-transfer) **94.58% versus 32.22%** unseen accuracy at widths 64 and 256 on the same quarter of a table. The smaller network won all 12 pairs. | The strict ordering disappeared at half coverage. |
| When is transfer possible at all? | [Proved](studies/08-proof.md) a common threshold of **half an observation per hidden sign** for a balanced family of random composition tasks. The shortest observed path gives the exact polynomial degree for a missing sign product. | This is a limit for a particular distribution and known wiring. Finite-time learners still differ. |
| What can a fixed linear learner miss? | [Proved](studies/07-moments.md) that independently renamed Latin operations share their first three label moments. Every fixed affine learner has the same expected squared error across them. | At quarter coverage the best affine normalized error is at least 0.92879. This concerns scores, with no corresponding top-one bound. |
| Can we read out the rule one question at a time? | [Proved and measured](studies/12-budget.md) a sharp cost for estimating a full interaction. On fresh four-bit runs, **106 calls reached 74.20%** versus 2.43% raw and 84.30% using all 4,096 inputs. | The theorem optimizes worst-case squared error of a score estimate. The accuracy gains are empirical. |
| Does geometry still matter on ordinary images? | [Measured](studies/04-images.md) faster memorization in **48 of 48** primary comparisons after randomly negating images, with unchanged ten-class random labels. A longer CIFAR-10 replay gave a **2.22×** median paired speedup. | After centering CIFAR-10 inputs first, both medians were 11 epochs. This measures fitting random answers. |
| Does storing information mean the network can use it? | [Proved](studies/00b-scalar-code.md) that a single gradient step in one scalar can encode every one of $k$ random bits, even while the best prediction error is $1-1/k$. | Exact storage can be fragile. The largest guaranteed decoding radius shrinks exponentially. |

These are the results we find most informative under their stated assumptions. The links give the derivations, procedures, controls and limits. No claim of research priority is implied.

## Findings

The numbers below are stable references. **Proved** means the result follows under the assumptions in the linked study. **Measured** means it was observed in the specified setup. Ratios computed per seed can differ from ratios of medians.

### Information and optimization

| ID | Evidence | Finding |
|---|---|---|
| F01 | [Proved](studies/00-one-bit.md#one-scalar-one-random-label) | **Recording a bit and fitting it to low error can happen at different times.** From zero, a scalar records a fair sign in one exact gradient step. At learning rate 0.05 it needs 30 steps to reach squared error 0.05. |
| F02 | [Proved](studies/00-one-bit.md#the-first-update-of-any-differentiable-program) | For a known zero-output initialization and a known target pattern multiplied by one random sign, **initial sensitivity along that pattern decides whether learning starts**. Zero sensitivity traps full-batch descent. Otherwise the first exact update contains the bit. The proof also gives the optimal decoding error under Gaussian observation noise. |
| F03 | [Proved](studies/00-one-bit.md#how-much-information-does-a-low-loss-require) | Predicting independent fair signs with expected MSE at most 0.05 requires retaining **at least 0.902 bits per independent sign** conditional on independent side information. This counts independent bits, which can be fewer than the number of rows. |
| F13 | [Proved and checked](studies/00b-scalar-code.md) | **One gradient update to one exact scalar can encode all k independent label bits, yet the expected best training MSE can be 1 − 1/k.** A decoder can recover every label even though the trained linear predictor can only output one sign. |
| F14 | [Proved and checked](studies/00b-scalar-code.md) | **Robust decoding has a sharp limit.** With a unit-norm derivative vector and learning rate η, the largest worst-case decoding radius after one scalar update is η√(3/(4ᵏ − 1)). Normalized powers of two attain it. We enumerated 8,190 label vectors. |

### Geometry, features and symmetry

| ID | Evidence | Finding |
|---|---|---|
| F04 | [Proved and checked](studies/01-two-inputs.md) | **Switching label agreement reverses the faster representation.** At cosine 0.8 and rate 0.05, linear vs quadratic features needed 16 vs 18 steps on matching targets and 150 vs 83 on opposite targets. All 1,088 finite predictions matched training. |
| F05 | [Proved and checked](studies/01-two-inputs.md) | **Changing only the learning rate can also reverse the winner.** For matching labels, the linear and quadratic contraction factors cross at $2/(2+r+r^2)$ for cosine $0<r<1$. At cosine 0.8 and rate 0.9, quadratic won in 3 steps vs 4. |
| F06 | [Proved and checked](studies/02-sign-symmetry.md#prediction) | **Odd networks cannot distinguish a joint input-label sign flip** under squared loss with matched updates. All 63 bias-free tanh comparisons ended with identical weights. |
| F07 | [Measured](studies/02-sign-symmetry.md#independent-numerical-experiment) | **Identical joint second moments can hide a 22.90× difference.** At pair cosine 0.99, the median paired speedup after flipping one member of each pair was 22.90× for ReLU and 6.84× for shifted tanh across 21 seeds. Both sped up on 21/21 seeds. |
| F08 | [Proved counterexample](studies/02-sign-symmetry.md#a-rigorous-counterexample-to-a-universal-speedup) | Breaking odd symmetry does **not** guarantee a speedup. A fixed ReLU representation gives opposite effects for matching and conflicting labels. |
| F16 | [Proved and checked](studies/03-proof.md) | **A speedup that stops growing.** At δ = 2⁻³⁰ and bias δ⁰·⁷⁵ the median frozen-gradient speed ratio was 31,027×. Nonlinear tanh flow gave 1.94× in the mirrored two-example setup. The limiting ratio is 2× for flow and exact symmetric descent. |
| F17 | [Measured](studies/03-numerics.md#an-unexpected-failure-of-ordinary-summation) | **The order of four additions changed the training outcome.** At δ = 2⁻¹⁴ and rate 0.1, all 64 symmetry-preserving runs met the target. All 64 serial-sum runs hit the six-million-step cap. This is a special initialization in double precision. |
| F18 | [Proved and checked](studies/03-stability.md) | **The loss develops a sharp direction invisible on the symmetric trajectory.** We derived its limiting curvature and used it to select two learning rates. Large deviations appeared in 0/72 serial runs below the predicted local threshold and 72/72 above it. This split is empirical. |
| F19 | [Proved and checked](studies/05-matched.md) | **Same labels, input geometry, initial kernel and first update, yet 128,681 vs 490 steps.** In a three-factor network, two matched problems take inverse vs logarithmic time. The kernel's second derivative per example recovers the missing factor imbalance. |

### Memorizing random labels on images

| ID | Evidence | Finding |
|---|---|---|
| F55 | [Measured](studies/04-images.md#primary-result) | **Negating images at random accelerated memorization in 48 of 48 pairs.** With fixed random ten-class labels, a one-layer ReLU and Adam, the restricted median paired speedups on uncentered MNIST, Fashion-MNIST and CIFAR-10 were 1.12×, 1.28× and 1.56×. After centering, the CIFAR-10 ratio was 1.00×. |
| F56 | [Measured](studies/04-images.md#what-happened-after-the-cutoff) | **All 16 unsigned CIFAR-10 models missed the loss target in 120 epochs.** All signed models hit it. In a longer replay the original median was 166.5 epochs versus 77.5 with random signs, a paired median speedup of 2.22×. No semantic labels were used. |
| F57 | [Measured](studies/04-images.md#one-exception-in-detail) | **A numerical symmetry check failed in 1 of 192 pairs.** Jointly signing images and binary labels should leave a bias-free tanh model unchanged. On one seed, binary cross entropy took 112 versus 80 epochs. Computing the same loss from the signed margin gave 71 versus 71 and identical recorded weights. |

### Pilot observations

| ID | Evidence | Finding |
|---|---|---|
| F09 | [Measured](PILOT.md#1-start-with-an-exact-prediction) | For synthetic pairs at cosine 0.99, a trainable ReLU network needed median 18.5 steps for matching labels vs 1,026.5 for opposite labels. The latter took only 57 steps to first perfect sign accuracy. |
| F10 | [Measured](PILOT.md#2-separate-memorization-from-generalization-on-digits) | Replacing digits with random directions made the same shuffled labels faster to fit in 20/20 runs. Median steps fell from 158.5 to 65. Held-out parity accuracy stayed near chance. |
| F11 | [Measured](PILOT.md#dependence-on-individual-labels) | Removing a label from training on similar digit pairs reduced accuracy on that point by 35.6 percentage points for matching pairs vs 60.6 for opposite pairs. |
| F12 | [Measured](PILOT.md#4-how-far-can-initialization-predict-training) | On shuffled digits, median absolute error in time predicted by the initial gradient kernel fell from 181.3% at width 64 to 3.0% at 1,024, then rose to 6.9% at 4,096. The prediction error changed sign. |

### Feature learning

| ID | Evidence | Finding |
|---|---|---|
| F15 | [Proved baseline](studies/multi-index.md) | For a product of two orthogonal Gaussian features, the population linear gradient at zero vanishes. The centered quadratic gradient reveals the teacher plane. With independent ±σ residuals, the extra expected squared Frobenius error of the empirical gradient is σ²r(r+1)/n for input rank r and n samples. |

### Algebra and composition

| ID | Evidence | Finding |
|---|---|---|
| F20 | [Proved and checked](studies/06-parentheses.md) | **Changing only the parentheses can raise the exact width from 15 to 132.** For six operations on 16 symbols we derived the entire squared-error curve for a sum of products and a corrected cubic MLP. Five operations have identical associativity rates. Their required widths differ almost ninefold. |
| F21 | [Proved and checked](studies/06-parentheses.md#three-consequences-for-learning-experiments) | **Perfect classification can be far cheaper than perfect scores.** On the 132-unit problem a 28-unit construction classifies all 4,096 triples correctly. A shared binary layer of width 15 applied twice gives the exact scores. Compressing the wrong pair first to 16 coordinates forces at least 73.33% normalized squared error with a bilinear readout. |
| F22 | [Measured](studies/06-training.md#faster-fitting-poorer-transfer) | **A smaller network fit more slowly and generalized better.** On 25% of the Mixed right-bracketed triples, widths 64 and 256 both memorized every label. Unseen accuracy averaged 94.58% vs 32.22%. Width 64 won all 12 pairs. At 50% coverage width 256 got 100% in both orders, contradicting the predicted strict ordering. |
| F23 | [Measured](studies/06-training.md#the-architecture-can-reverse-the-ranking) | **Where the network puts the parentheses can decide whether it transfers.** At 25% coverage, a tied binary network combining the correct pair first got 99.98% unseen accuracy on Mixed R. Combining the other pair first gave 7.86%. The winning tree reversed on L. |
| F24 | [Measured](studies/06-training.md#more-observations-sometimes-hurt-optimization) | **Fewer examples led to more accurate scores.** With all Mixed L triples the matching tree reached the squared-error target in 0/12 runs by step 600. With half the triples it succeeded in 12/12 and had mean unseen error below 0.000005. Top-one training accuracy was perfect in both conditions. |
| F25 | [Measured](studies/06-training.md#a-second-panel-across-six-operations) | **The ranking by exact width reversed on unseen data.** With 25% of right-bracketed triples and width 64, Quarter needed only 99 units for exact scores but generalized at 63.22%. Mixed needed 132 and generalized at 94.90%. Quarter had lower training error and much larger unseen error. |
| F26 | [Measured](studies/06-readout.md) | **Where a feature fires can predict a failure of transfer.** The largest term on Quarter R had a median of just 0.045% of its squared amplitude on the 25% observed inputs. Refitting only the output weights reduced unseen error by a median factor of 296, while training accuracy fell from 99.99% to 82.33%. |
| F27 | [Measured](studies/06-simple-rule.md) | **Higher accuracy hid a failure to learn the exceptions.** On 16 fresh splits, accuracy on unseen triples rose from 63.38% to 80.68% after the refit. Accuracy on systematic exceptions fell from 16.19% to 0.91%. The new predictions agreed with a specific simpler rival rule on 98.92% of unseen triples. |
| F28 | [Measured](studies/06-mlp.md) | **Perfect training accuracy with unseen accuracy far below guessing.** On 25% of Mixed R, an ordinary ReLU MLP fit every label in eight runs. Average unseen accuracy was 1.36% against 6.25% for uniform guessing. A cubic MLP got 6.49% on R and 100% on L. |
| F29 | [Measured](studies/06-mlp.md#did-more-data-hurt) | **A ReLU MLP did better on the examples it never saw.** On Mixed L at rate 0.025, excluding half the triples raised accuracy on that same half from 20.90% to 75.76%. Full-table training left at least 240 of 256 units inactive. At rate 0.005 all units activated somewhere and full-table accuracy reached 100%. |
| F30 | [Proved and checked](studies/08-composition.md#from-memorized-bits-to-generalization) | **A threshold for predicting hidden random signs.** Each triple reveals a product of two signs from a table of m² hidden bits. For every balanced base operation with known wiring, the limiting optimal accuracy rises above 50% only when the expected number of examples exceeds m²/2 by a positive fraction of m². |
| F31 | [Proved and checked](studies/08-proof.md#3-a-common-transfer-threshold-for-all-balanced-operations) | **A giant connected component is optional.** At 256 symbols with 1/256 of triples shown in expectation, the largest component covered 79.76% of the hidden signs for cyclic addition and 0.35% for left projection. Optimal unseen accuracy was 81.76% and 81.59%. The two limits agree. |
| F32 | [Proved and checked](studies/08-proof.md#2-exact-polynomial-degree-and-a-lower-bound-on-time) | **The shortest observed path is the exact polynomial degree needed** to predict a missing product of signs. Every lower degree gives at best the MSE of zero. For balanced operations above threshold, the best fixed degree has no limiting squared-error advantage even when optimal prediction does. |
| F33 | [Proved and checked](studies/08-composition.md#which-learner-can-use-the-information) | **Same limiting transfer, different learning speed.** With signed gradient descent at 16 symbols, cyclic addition and left projection achieved 66.47% and 79.62% after 256 steps at one example per hidden sign in expectation. A covariance formula predicted unseen accuracy to 0.21 percentage points on average across the grid. |
| F34 | [Proved and checked](studies/09-roots.md) | **The same triples can hide 32,768 binary maps.** On Mixed, all these unit-mass signed maps solve the left-grouped scores exactly. Just two solve the right grouping. If each intermediate must be a symbol the counts are 16 and one. A single known pair and a perfect triple oracle recover any Latin rule with known grouping. |
| F35 | [Measured](studies/09-transfer.md) | **Every binary pair was wrong in 61 of 64 runs.** The repeated left-grouped model averaged 99.93% on unseen triples and 99.95% on length five, but just 2.75% on pairs and 2.72% on length four. These are model-level means on Mixed at 25% coverage. |
| F36 | [Measured](studies/09-transfer.md#what-a-single-pair-buys) | **One example can teach very different amounts.** Adding a labeled pair to the loss produced 13.41% accuracy on other pairs for L. A discrete decoder using the same pair, the Latin property and at most 272 triple predictions reached 99.95%. On R it reached 100% in all 64 runs. |
| F37 | [Proved and checked](studies/09-stability.md) | **An exact error barrier separates alternative operations.** For a centered repeated layer on the full left-grouped bit table, continuously flipping an odd number of internal signs costs at least 1/(q − 1) normalized triple error somewhere along the path. Flipping one sign at a time attains this bound. |
| F38 | [Proved and checked](studies/07-moments.md) | **Fixed linear prediction cannot rank independently renamed Latin tasks by expected squared error.** The first three joint label moments agree. For 16-symbol triples at quarter coverage, any fixed affine predictor of the scores has expected normalized error at least 0.92879. A rank formula gives the exact optimum for any mask. |
| F39 | [Proved and checked](studies/07-moments.md#a-fourth-order-statistic-with-an-operational-meaning) | **A repeat collision separates tasks at the fourth moment.** If two uniform prefixes agree at one uniform suffix, their chance of agreeing again at an independent suffix is 100% on Mixed L and 22.66% on Mixed R. A fourth-power sum of the coefficients from F20 gives the exact probability. |
| F40 | [Measured](studies/07-scores.md#main-test) | **A network repeatedly guessed impossible answers.** On 25% of Mixed R at rate 0.005 with squared loss, 92.42% of unseen top guesses violated a known line constraint. Removing the lower-order terms raised unseen accuracy from 1.28% to 8.49%. A minimum-norm fit to the labels alone got 23.18%. |
| F41 | [Measured](studies/07-scores.md#which-operations-show-the-largest-recovery) | **Centering the logits along three axes raised accuracy from 2.86% to 88.83%.** This exploratory result used a cross-entropy ReLU MLP on Mixed L and the full input grid, without unseen labels. Four-bit addition went from 2.64% to 85.81%, while shuffled labels stayed near chance. |
| F45 | [Measured](studies/07-unseen.md) | **Unseen scores alone give 86.22% versus 3.10% raw.** On four-bit addition with renamed symbols, 12 fresh ReLU models fit all training answers. Removing all effects explainable by pairs from only the unseen logits gave 76.66–94.73% with no labels in the projection. Shuffled labels averaged 6.02%. |
| F46 | [Measured](studies/07-unseen.md#what-distinguishes-the-algebras) | **The same projection varies across all five abelian groups of order 16.** Unseen-only accuracy was 86.22%, 50.30%, 30.69%, 29.73% and 21.02% as the number of nonconstant real characters fell from 15 to one. The last lost to a label-only control. Two nonabelian groups with seven such characters differed by 11.28 points. |
| F53 | [Proved and checked](studies/07-references.md#exact-error-of-the-query-estimator) | **A single prediction can be corrected without a split mask or test batch.** Sixteen balanced reference triples gave 71.36% unseen accuracy versus 2.59% raw for a bias-free ReLU on four-bit addition, using up to 113 model calls. The exact relative mean squared deviation from full centering falls from 0.4375 for independent references to 0.2622 with balance. |
| F54 | [Measured](studies/07-references.md) | **Perfect training accuracy, radically different hidden predictions.** All 432 networks fit every training answer. On four-bit addition, unseen-only residual accuracy was 84.87% for a biased ReLU, 8.25% for the same network with GELU, 22.36% for a second ReLU layer and 6.27% for one transformer block. |
| F58 | [Proved and checked](studies/12-budget.md#the-optimal-risk) | **Fewer than 2ᵏ calls cannot beat predicting zero** for worst-case relative squared error when estimating the top interaction of k inputs with unrestricted lower-order terms. This includes adaptive queries. Randomized differences attain the optimal error at an explicit sequence of budgets. |
| F59 | [Measured](studies/12-budget.md#what-happened-in-trained-models) | **On four-bit addition, 106 calls reached 74.20% accuracy versus 65.01% with independent references at the same maximum budget.** The new design won 12/12 paired comparisons on each of five structured tasks. At 946 calls it reached 84.21% versus 84.30% with complete centering. |

### Encodings and depth

| ID | Evidence | Finding |
|---|---|---|
| F42 | [Proved and checked](studies/10-encoding.md) | **One redundant sign changes an exponential width requirement to a polynomial upper bound.** To add 32 symbols modulo four, a shallow power network with two sign coordinates needs at least 601,080,390 units for exact scores. Appending the product of the signs gives an exact construction with 23,936. At that width the original inputs force at least 99.9858% of zero-predictor MSE. |
| F43 | [Proved and checked](studies/10-encoding.md#upper-bound-with-all-centered-lookups) | **Every fixed finite abelian group admits a polynomial-width construction** with all centered symbol lookups available. At alphabet size q ≥ 3, q times the number of possible tail histograms suffices. This is an existence theorem for powers of degree equal to word length. |
| F44 | [Proved and checked](studies/10-cancellation.md) | **Minimizing cancellation removes the width advantage.** On the four-symbol task every exact power network minimizing the expected sum of absolute neuron contributions ignores the extra sign. For length k ≥ 4 it requires at least 2ᵏ units. The minimum cost is explicit for every squared-error tolerance. |
| F47 | [Proved and checked](studies/10-training.md) | **Each missing sign has an exponential price in a shallow ReLU network.** With b positions lacking the redundant sign, exact scores cost at least 2^(b/2) in the sum of output lengths times incoming one-norms. A construction matches the exponential base. |
| F48 | [Proved and checked](studies/10-training.md#numerical-checks) | **Polynomial versus exponential gradient descent time with the same initialized ReLU network.** A structured counting initialization and one example per integer sum suffice with all extra signs. At length five, training on 16 words gave 1,024/1,024 correct versus 272/1,024 after the same 9,699,643 steps. The asymptotic result is proved separately. |
| F49 | [Proved and checked](studies/11-rates.md) | **One symbol determines the exponential rate of ReLU parameter cost.** For every nontrivial irreducible group representation of dimension d, the minimum product-of-norms cost grows with an exponential base of at least √d. A matrix average over the symbol alphabet gives the exact base under the stated symmetries. |
| F50 | [Proved and checked](studies/11-encodings.md) | **A polygon alone permits polynomial ReLU cost for cyclic sums exactly at prime alphabet sizes.** More generally one Fourier channel per prime-power order dividing the alphabet size suffices and is necessary for every frequency. The minimum real Fourier dimension for all outputs on any finite abelian group matched 66,980 channel selections across 39 groups. |
| F51 | [Proved and checked](studies/11-initialization.md) | **Gaussian weights at each position and the entire covariance still leave the first gradient undetermined.** On compatible character tasks, one structured initialization admits polynomial-sample learning in one calibrated step. Independent Gaussian positions give exponentially small initial alignment. The structured law uses the group action. |
| F52 | [Proved and checked](studies/11-calculation.md) | **A certified factor of 1.21 × 10¹⁷ in expected squared gradient.** At length 32 on the four-symbol simplex, the two initializations in F51 give 1.02 × 10⁻²³ versus 1.24 × 10⁻⁶. A second implementation verified the ratio with 224-bit interval arithmetic. This compares initial signal, with no measured speedup implied. |

## Open questions

Work in progress · [03c · An additive time prediction](studies/03-offset-predictions.md) · [04 · Convolutional controls](studies/04-confirmation-plan.md) · [04c · First-batch rounding](studies/04-rounding-plan.md) · [07e · Activation swaps](studies/07-activation-plan.md)

- **Q01 · From the first step to the whole trajectory.** Can evolving directional sensitivity explain the signed prediction error in F12? Compare a constant kernel, a scalar rescaling and a freshly measured kernel at matched checkpoints.
- **Q02 · From one pair to interacting pairs.** Which cross-pair correlations invalidate F04? Keep the random bits fixed while tuning the cross-pair inner products.
- **Q03 · Symmetry breaking.** Can the even part of a model's response predict the speedup in F07? Vary the bias continuously and hold the input distribution fixed.
- **Q04 · [Multi-index feature learning](studies/multi-index.md).** When do networks recover a hidden two-dimensional rule before memorizing fixed label noise? Separate input rank, teacher dimension and residual bits. Start with Gaussian moments and test what breaks beyond the linear subspace setting.
- **Q05 · [Algebraic structure](studies/06-parentheses.md).** Which costs of composition predict fitting and generalization under gradient descent? Compare different groups, quasigroups, expression trees and ways of withholding examples. Separate exact scores from top-one labels.

## Reproduce the studies

Use Python 3.12 and install `requirements.txt` in a virtual environment. No GPU is needed.

| Study | Method | Code and results |
|---|---|---|
| [00 · One bit](studies/00-one-bit.md) | Scalar descent, noisy decoding and a sharp information bound | Analytic proofs |
| [00b · One scalar, many labels](studies/00b-scalar-code.md) | Sharp decoding radius and optimal prediction loss | [scalar_code.py](scalar_code.py) · [Exhaustive checks](results/scalar_code.csv) |
| [01 · Two inputs](studies/01-two-inputs.md) | Exact feature maps and explicit parameter updates | [exact_pairs.py](exact_pairs.py) · [1,152 checks](results/exact_pairs.csv) |
| [02 · Sign symmetry](studies/02-sign-symmetry.md) | 32 pairs, 64 independent labels, three activations | [symmetry.py](symmetry.py) · [189 paired runs](results/symmetry.csv) |
| [03 · Shrinking bias](studies/03-numerics.md) | Nonlinear flow and sensitivity to summation order | [Protocol](studies/03-predictions.md) · [Code](experiments/shrinking.py) · [1,344 pairs](results/shrinking_flow.csv) |
| [03b · Stability](studies/03-stability.md) | Full Hessians and perturbed descent | [Proof](studies/03-proof.md) · [Code](experiments/transverse.py) · [288 Hessians](results/transverse_local.csv) · [432 runs](results/transverse_gd.csv) |
| [04 · Image geometry](studies/04-images.md) | Fixed random answers on three image datasets, with a numerical control | [Protocol](studies/04-confirmation-plan.md) · [Code](experiments/vision_grid.py) · [6,144 fits](results/vision_confirm_mlp.csv) · [64 longer runs](results/vision_extend.csv) · [Precision replay](results/odd_replay.csv) |
| [05 · Matched kernels](studies/05-matched.md) | Train a product of three linear features on matched rotated inputs | [Protocol](studies/05-predictions.md) · [Code](experiments/product.py) · [96 pairs](results/product_gd.csv) · [Integrals](results/product_flow.csv) |
| [06 · Parentheses](studies/06-parentheses.md) | Matched algebraic tasks, exact width–error tradeoff and classification | [Protocol](studies/06-predictions.md) · [Code](experiments/algebra.py) · [12 tasks](results/brackets_exact.csv) · [192 checks](results/brackets_curves.csv) |
| [06b · Learning from partial tables](studies/06-training.md) | Paired training and transfer across widths, trees and coverage | [Protocol](studies/06-training-plan.md) · [Code](experiments/brackets.py) · [288 primary](results/brackets_primary.csv) · [288 across operations](results/brackets_operators.csv) |
| [06b · Ordinary MLPs](studies/06-mlp.md) | Vary activation and rate on the same examples | [Protocol](studies/06-training-plan.md) · [144 runs](results/brackets_mlp.csv) · [Summary](results/brackets_mlp_summary.csv) |
| [06c · Extreme predictions](studies/06-readout.md) | Refit readouts, bound the norm and test concentrated features | [Protocol](studies/06-rare-plan.md) · [Code](experiments/rare.py) · [768 outcomes](results/rare.csv) |
| [06d · Learning a simpler rule](studies/06-simple-rule.md) | Test the rival rule and intervene on exceptional training answers | [Protocol](studies/06-simple-rule-plan.md) · [Code](experiments/simple_rule.py) · [640 outcomes](results/simple_rule.csv) |
| [07 · Label moments](studies/07-moments.md) | Affine prediction limits, third moments and repeated collisions | [Protocol](studies/07-predictions.md) · [Code](experiments/label_moments.py) · [Checks](results/label_moments.csv) · [Collisions](results/collisions.csv) |
| [07b · Learning below chance](studies/07-scores.md) | Decompose three-way interactions in a ReLU network | [Code](experiments/below_chance.py) · [144 runs](results/below_chance.csv) · [96 controls](results/lookup.csv) |
| [07c · Unseen scores alone](studies/07-unseen.md) | Ten algebras, a balanced shuffle and a test for nonlinear transfer | [Protocol](studies/07-transfer-plan.md) · [Code](experiments/unseen.py) · [132 networks](results/unseen.csv) · [Summary](results/unseen_summary.csv) |
| [07d · Single-query recovery](studies/07-references.md) | Exact reference variance and six training recipes | [Protocol](studies/07-reference-plan.md) · [Code](experiments/references.py) · [432 fits](results/references.csv) · [Summary](results/references_summary.csv) |
| [08 · Random signs in composition](studies/08-composition.md) | Entropy, optimal generalization and a gradient trajectory | [Protocol](studies/08-predictions.md) · [Proofs](studies/08-proof.md) · [Code](experiments/composition.py) · [5,760 graph records](results/composition_graph.csv) · [1,440 checkpoints](results/composition_learning.csv) |
| [09 · New word lengths](studies/09-transfer.md) | Binary ambiguity, sign barriers and decoding from one anchor | [Protocol](studies/09-predictions.md) · [Proof](studies/09-roots.md) · [Code](experiments/word_transfer.py) · [384 outcomes](results/word_transfer.csv) · [Root counts](results/roots.csv) |
| [10 · Redundant sign](studies/10-encoding.md) | Exact rational networks, width bounds and the cost of cancellation | [Code](experiments/encoding.py) · [17 certificates](results/encoding_exact.csv) · [Width](results/encoding_width.csv) · [Cost](studies/10-cancellation.md) · [Values](results/cancellation.csv) |
| [10c · ReLU training time](studies/10-training.md) | Parameter cost, gradient bounds and a matching training design | [Code](experiments/relu_bounds.py) · [256 bound values](results/relu_bounds.csv) · [20 short fits](results/relu_gd.csv) |
| [11 · Group product rates](studies/11-rates.md) | Fourier cost and minimum encoding dimension | [Encoding theorem](studies/11-encodings.md) · [Enumeration](experiments/phase_groups.py) · [39 groups](results/phase_groups.csv) |
| [11c · Joint initialization](studies/11-initialization.md) | Correlated versus independent Gaussian weights, one-step learning | [Calculations](studies/11-calculation.md) · [Code](experiments/phase_response.py) · [30 comparisons](results/phase_response.csv) · [Intervals](results/phase_certificates.csv) |
| [12 · Query budgets](studies/12-budget.md) | Sharp minimax risk for extracting an interaction and a frozen-network experiment | [Protocol](studies/12-plan.md) · [Code](experiments/query_budget.py) · [72 fits](results/query_budget.csv) · [Summary](results/query_budget_summary.csv) |
| [Pilot](PILOT.md) | Trainable ReLU networks, input noise, label dependence and width | [Reproduction instructions](PILOT.md#reproduce) · [All results](results/) |

```sh
python -m unittest -v
python scalar_code.py
python exact_pairs.py
python symmetry.py
```

## Interactive explorer

Open [the live explorer](https://marbinner.github.io/nnmem/) or open `docs/index.html` locally. The one-bit, scalar-code and two-input studies compute curves from their equations in the browser. The other panels plot results from the CSV files. The [algebra explorer](https://marbinner.github.io/nnmem/algebra.html) generates conflicts between encoded sums and recomputes the unseen-score projection in your browser. Use `python -m experiments.score_field` to regenerate its 3,072 [score vectors](results/score_field.csv). Run `python build_site.py` after editing this index or regenerating measurements. The site has no third-party scripts or tracking.

## Updating the research record

For every release, add new findings to this README with a stable ID, evidence type, assumptions and a link to the derivation or measurements. Preserve counterexamples and discrepancies. If a finding changes, correct its entry and link to the new evidence. Keep untested predictions under open questions.

After reviewing the intended files, regenerate the public data, run the tests and inspect the staged diff and commit metadata for private content. Publish the reviewed source on `main`. GitHub Pages serves the root of `gh-pages`, which contains only the `docs` subtree. To release the site from a reviewed main commit, run `git subtree push --prefix docs origin gh-pages`.
