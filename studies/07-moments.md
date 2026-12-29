# 07 · What can a fixed linear learner see in the algebra?

[Prior predictions](https://github.com/marbinner/nnmem/blob/9e1bc76/studies/07-predictions.md) · [Neural results](07-scores.md) · [Code](../experiments/label_moments.py) · [Checks](../results/label_moments.csv)

Take any operation table where changing just one operand while holding the others fixed cycles through every answer once. Hide the symbol names independently in each input slot. In this experiment **every such table has exactly the same expected squared loss under any fixed predictor affine in the training labels**, for every choice of observed rows. This includes a group, a highly nonassociative quasigroup, and the [two orders of composition](06-parentheses.md) whose ordinary neural networks generalized very differently.

We can compute the best achievable error in this class, including the cost of redundant observations. Even the third joint moments agree. The fourth moments have a simple way to distinguish operations.

## Experiment and scope

Let $T:[q]^k\to[q]$ be Latin, meaning that each line is a permutation. Write $n=q^k$, $D=(q-1)^k$, $C=I-\mathbf 1\mathbf 1^\top/q$, and $P=C^{\otimes k}$. Use independent, uniform hidden permutations in each of the $k$ input slots. Set

$$
Y_x=e_{T(\pi_1 x_1,\ldots,\pi_k x_k)}-\mathbf1/q .
$$

Every row has squared norm $1-1/q$. We may also uniformly permute the output names. Let $S$ contain $m<n$ observed locations, chosen independently of the permutations. Write $U$ for the others.

An affine predictor may mix all observed rows and output coordinates and may include an offset. Its coefficients can depend on the mask, input geometry, model initialization and independent randomness. They must be fixed independently of the realized permutations and labels given the mask. This includes kernel ridge regression with a fixed kernel and penalty, or any fixed number of squared-loss gradient steps in a fixed feature space. Choosing a stopping time using the labels or fitting new features by the labels can leave this class. An argmax also leaves the class.

The loss here is expected test squared error divided by $(n-m)(1-1/q)$. This is a question about full scores. The theorem does not bound top-one accuracy, or single out kernels as the only possible learners. It is related to work on [kernel limitations in modular addition](https://arxiv.org/abs/2407.12332).

## Exact covariance and a sharp error law

For fixed input locations $x,x'$ let $h$ be their Hamming distance. Then

$$
\mathbb E Y_x=0,\qquad
\mathbb E[Y_x Y_{x'}^\top]=\frac{C}{q}\left(-\frac1{q-1}\right)^h.
$$

**Proof.** The answer at $x$ is uniform. Condition on its renamed inputs. At every differing coordinate the second input is independently uniform over all symbols except the first choice at that coordinate. Summing over all choices of that coordinate gives zero by the Latin property. The conditional average over the remaining symbols therefore applies a factor $-1/(q-1)$ at each differing coordinate. Finally average $Y_x Y_x^\top$ over its uniform output.

Equivalently, vectorizing by rows,

$$
\operatorname{Cov}(\operatorname{vec}Y)=\frac{n}{Dq}\,P\otimes C.
$$

The equality follows from the diagonal and off-diagonal entries of $C$. Since the expected squared loss of any fixed affine predictor uses only these first two moments, it is identical for every Latin table of this size.

### The optimal predictor

Let $r=\operatorname{rank}(P_{SS})$ and use $+$ as a superscript for the Moore–Penrose inverse. The optimal affine prediction on all rows, followed by its restriction to the test set, is

$$
L=P_{:S}P_{SS}^+Y_S .
$$

It achieves exactly

$$
\boxed{\ \mathbb E\frac{\|Y_U-L_U\|_F^2}{(n-m)(1-1/q)}
=\frac{n}{n-m}\left(1-\frac rD\right)\ }.
$$

**Proof.** $P$ is an orthogonal projector of rank $D$ onto arrays with zero sums on every line. Its columns indexed by $S$ span a subspace whose projector is $B=P_{:S}P_{SS}^+P_{S:}$, by the Gram matrix formula. Each column of $Y$ lies in the range of $P$, so $L=BY$. Put $N=P-B$, an orthogonal projector of rank $D-r$ whose rows and columns on $S$ vanish. Thus $L_S=Y_S$ and $Y-L=NY$.

The covariance above gives zero covariance between the residual and every entry of $Y_S$, since $NP=N$ and $N_{:S}=0$. The centered residual is therefore orthogonal in expectation to every permitted affine prediction. This proves optimality even with arbitrary mixing of output coordinates. Taking the trace of the residual covariance gives expected squared norm $n(D-r)(q-1)/(Dq)$, all on $U$. Dividing proves the formula.

**Lower bound from count alone.** Because $r\le m$, with 16 symbols and three slots at 25% coverage the minimum expected error is at least **0.92879**. At 50% it is at least **0.78637**. If all observed rows convey linearly independent constraints, equality holds. Even unlimited computation on a fixed kernel cannot lower this expected error within the affine class. At $q=2$ a single observation suffices because $D=1$.

**A diagnostic for nonlinear transfer.** For affine $F$ as above,

$$
\mathbb E\langle NF,Y\rangle=\mathbb E\langle F,NY\rangle=0.
$$

Computing $NF$ needs only $F_U$ and the mask. Thus it removes the part fixed by the observations, even when the observed logits themselves are very large. This identity suggests a [further neural test](07-transfer-plan.md). It does not imply that the **normalized** correlation or top-one accuracy is task-independent.

## Even third moments agree

For $q>2$, let $v_a=e_a-\mathbf1/q$, $J_3=\sum_a v_a^{\otimes3}$ and $\gamma=(q-1)(q-2)/q^2$. Group the three copies by corresponding input slot and place the output last. Then

$$
\mathbb E[Y^{\otimes3}]=
\gamma^{-k}\, J_3^{\otimes k}\otimes (J_3/q).
$$

**Proof.** For one slot, invariance under permutations means that a coordinate triple depends only on which entries are equal. It can have one value for all equal, three values for the possible equal pairs and one value for all distinct. Requiring each coordinate sum to vanish forces all three pair values to equal the negative of the all-equal value divided by $q-1$, and then fixes the all-distinct value. This one-dimensional space is spanned by $J_3$, whose all-equal entry is $\gamma$. Apply this in each independently renamed slot, holding all other indices fixed. When all three input rows coincide the remaining output third moment is $J_3/q$, giving the coefficient. For $q=2$ the third moment vanishes, by the sign reversal from swapping the two symbols in a single input slot.

As a result the expected **inner product** with the target for a given quadratic function of the training labels is identical across tasks. Its expected squared norm can already involve fourth moments. The affine risk result does not automatically extend to quadratic predictors.

## A fourth-order statistic with an operational meaning

Take three inputs, write $a=(x,y)$ for a prefix and $z$ for the last token. Draw $a,a',z,z'$ independently and uniformly, **with replacement**. Ask

$$
R=\Pr\{T(a,z')=T(a',z')\mid T(a,z)=T(a',z)\}.
$$

The probability of the conditioning event is $1/q$. The probability of both equalities is a fourth-degree moment of the one-hot indicators, unchanged by independent symbol renamings. For a matrix $A_{a,(z,w)}=\mathbf 1_{\{T(a,z)=w\}}$, the entry $(AA^\top)_{a,a'}$ counts agreements across suffixes. Consequently

$$
R=q^{-5}\|AA^\top\|_F^2 .
$$

For the [bracket family](06-parentheses.md) the uncentered matrix adds a constant singular value $q$ to the nonconstant values $q|M_{ij}|$ proved there. Therefore $R=(1+\sum_{ij} M_{ij}^4)/q$. For L take $M=I$ on nonconstant coordinates. For R use the actual Walsh transition matrix of $P(y)$ from that study, where $P(y)$ denotes the symbol permutation, distinct from the projection used here.

| Task | L repeat probability | R repeat probability |
|---|---:|---:|
| Identity | 100% | 100% |
| Linear | 100% | 100% |
| Shear | 100% | 62.50% |
| Half | 100% | 43.75% |
| Quarter | 100% | 50.78% |
| Mixed | 100% | **22.66%** |

For L a collision at one suffix identifies the same inner result by cancellation, so it persists at every suffix. For R the probability is one if we instead group the last two operands and vary the first. These are exact [counts over complete tables](../results/collisions.csv). They concern a single collision pattern, with possible repeated rows and coordinates. A query conditioned to be unseen has a different sampling law.

## Checks and reproduction

At sizes two through four the [checks](../results/label_moments.csv) average over all independent input renamings for binary and ternary cyclic sums and, at size four, bitwise sums. We verify the full covariance, eight contractions of the third moment per task and the optimal risk on each selected mask. The small grids with up to nine rows use every mask with a nonempty test set, including dependent observed rows. Larger grids use random and structured masks. The maximum absolute discrepancy in risk was below $4\times10^{-15}$. We also count the collision statistic directly and check its spectral formula on all twelve bracket tasks.

Run `python -m experiments.label_moments` and `python -m unittest test_label_moments`. See [the neural study](07-scores.md) for how much information a model can put into its predictions even when its raw top-one accuracy is below guessing.

[Research findings](../README.md)
