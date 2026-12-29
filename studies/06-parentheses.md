# 06 · The cost of parentheses

[Task definitions and prior predictions](https://github.com/marbinner/nnmem/blob/c39c499/studies/06-predictions.md) · [Training plan](06-training-plan.md) · [Exact checks](../results/brackets_exact.csv) · [Width curves](../results/brackets_curves.csv)

**Take a fixed operation on 16 symbols. Change only the parentheses in a three-symbol expression.** One order requires 15 hidden product units to give the exact answer vector on every input. The other requires **132**. Both tasks have 4,096 examples and exactly the same input rows. In both, knowing any two symbols gives zero information about the answer under uniform sampling.

The gap depends on the architecture and the definition of success. A binary layer of width 15, applied twice in the right order, solves either task exactly. And even in the original shallow model, **28 units suffice for perfect classification** on the 132-unit problem.

These are statements about existence and impossibility. We give an exact error curve, individual weights, and numerical checks. [The separate training study](06-training-plan.md) asks whether an optimizer can discover good solutions from partial observations.

## A family of operations with the same binary difficulty

Write a symbol as a vector of $d$ bits. Let $q=2^d$ and let addition be coordinatewise modulo two. For a permutation $P$ of the symbols define

$$
x*y=x+P(y).
$$

The multiplication table is a Latin square. Each row and each column contains every symbol exactly once. Such an operation is called a quasigroup. The binary task is just addition with a renamed right input. In a network with a separate lookup table per input position, permuting the corresponding initial rows and examples conjugates training exactly for full-batch gradient descent. The same holds for coordinatewise Adam with matched optimizer states. Arbitrary weight sharing across the two slots can break that equivalence.

On triples there are two tasks,

$$
L=(x*y)*z=x+P(y)+P(z),\qquad
R=x*(y*z)=x+P(y+P(z)).
$$

The input distribution is uniform. In either task fixing two inputs turns the map from the third to the answer into a permutation. In particular each answer has four bits of entropy at $q=16$, even conditional on any two symbols. The answer is deterministic given all three. These are structured labels, with **no** independent residual bits.

**How nonassociative is the operation?** Put $D(s)=P(s)+s$. The condition $L=R$ is $D(y)=D(y+P(z))$. The two arguments are independent uniform symbols, so

$$
\Pr[L=R]=\sum_t \Pr[D(y)=t]^2\ \ge\ 1/q .
$$

Equality holds precisely when $D$ is a permutation. This has a useful consequence. Within our family the five nonidentity operations below all have the smallest possible agreement, yet their exact network widths vary nearly ninefold. An associativity count cannot explain those differences.

## Results

The network predicts a vector with $q$ coordinates using a sum of products of learned scalar features. This is also called a real CP decomposition of a tensor. A single unit has an independent lookup for each position and a learned vector readout,

$$
f_H(x,y,z)=\sum_{i=1}^H a_i(x)b_i(y)c_i(z)d_i .
$$

For answer $w_*$ the target is the centered vector $e_{w_*}-\mathbf1/q$. Normalize the mean squared Euclidean error by $1-1/q$, so zero prediction has error one. The exact width is the smallest $H$ achieving zero error. Classification only requires the largest coordinate to be correct.

| Operation | Agreement | Exact width L | Exact width R | Best R error at width 64 | Sufficient R width for perfect classification |
|---|---:|---:|---:|---:|---:|
| Identity | 100% | 15 | 15 | 0 | 4 |
| Linear | 6.25% | 15 | 15 | 0 | 4 |
| Shear | 6.25% | 15 | 39 | 0 | 7 |
| Half | 6.25% | 15 | 51 | 0 | 10 |
| Quarter | 6.25% | 15 | 99 | 0.14583 | 18 |
| Mixed | 6.25% | 15 | **132** | **0.28333** | **28** |

[All six permutations are given explicitly here](06-predictions.md#tasks). The first five columns were determined by the algebra. The classification construction was added after the exact-width predictions. The final column gives upper bounds only. It makes no minimality claim.

## The theorem

Use the real characters $\chi_u(x)=(-1)^{u\cdot x}$, with the dot product evaluated modulo two. A character turns addition into multiplication. Define the $(q-1)\times(q-1)$ matrix

$$
M_{uv}=\frac{1}{q}\sum_s \chi_u(P(s))\chi_v(s),\qquad u,v\ne 0.
$$

Every row shows how one output character expands in input characters after the intermediate permutation. It is an orthogonal change of basis on the mean-zero functions. In particular $\sum_{u,v} M_{uv}^2=q-1$. Order its entries by decreasing magnitude, denoting their squared values by $s_1\ge s_2\ge\cdots$.

**Claim.** For R the smallest possible normalized error at width $H$ is exactly

$$
E_H=\frac{\sum_{j>H}s_j}{q-1}.
$$

For L the identical formula holds with $M=I$. Thus the answer for R depends on the number and strength of the individual entries of $M$. All these matrices have the **same singular values**. The relevant singular values come from a different matrix below.

### Proof

Treat the output coordinate $w$ as a fourth index. Orthogonality of the characters gives

$$
T_R(x,y,z,w)=[R(x,y,z)=w]-1/q
=\frac1q\sum_{u,v\ne0} M_{uv}
\chi_u(x)\chi_v(y)\chi_v(P(z))\chi_u(w).
$$

Indeed, write the centered indicator as a sum of the nonconstant characters evaluated at $R+w$. Expand $\chi_u(P(y+P(z)))$ in the character basis and factor each character of the sum. For L the expansion is

$$
T_L(x,y,z,w)=\frac1q\sum_{u\ne0}
\chi_u(x)\chi_u(P(y))\chi_u(P(z))\chi_u(w).
$$

The upper bound follows by keeping the largest terms. Each is a product of functions of the four separate indices.

For the lower bound reshape the tensor into a matrix with row $(x,y)$ and column $(z,w)$. Each product unit has matrix rank at most one. In the R expansion the row vectors $\chi_u(x)\chi_v(y)/q$ are orthonormal over the pair $(x,y)$, as are the column vectors $\chi_v(P(z))\chi_u(w)/q$. This is a singular value decomposition after absorbing signs. Its singular values are **$q|M_{uv}|$**, one per entry, plus zeros. The best rank-$H$ squared matrix error is the sum of the omitted squared singular values. This follows by projecting onto any $H$-dimensional column space, which can capture at most the sum of the largest $H$ squared singular values. Dividing by $q^2(q-1)$ gives $E_H$. The L proof uses the same argument on its diagonal expansion. $\square$

For Mixed there are 36 coefficients of magnitude $1/2$ and 96 of magnitude $1/4$. With 64 units we can keep all 36 large terms and 28 small ones. Dropping the remaining 68 gives normalized error $68/(16\cdot15)=17/60$. This conclusion applies even to a learner with perfect knowledge of the task.

**When is R as cheap as L?** Orthogonality implies at least one nonzero entry per row. Equality in the width bound $H\ge q-1$ holds exactly when every row has one entry, equal to $+1$ or $-1$. Thus every coordinate character of $P(s)$ is a signed character of $s$, so every coordinate is an affine binary function. Conversely every affine permutation has this property. The minimum-width cases are **precisely the affine permutations**. Many of these have the lowest possible associativity agreement.

## Three consequences for learning experiments

### 1 · A familiar additive hidden layer can attain the same curve

For any one-hidden-layer MLP with a polynomial activation of degree at most three on the concatenated categorical inputs, the same $E_H$ is a **lower bound**. To see this, subtract the mean along each of the three input axes in turn. This orthogonal projection preserves the target because of the Latin property. It kills every term missing one of the inputs. In a cubic of $a(x)+b(y)+c(z)$, only a multiple of the product of the three centered functions survives. The projected model therefore has product width at most $H$, and projection cannot increase squared error.

For the activation $\phi(t)=(t^3-7t)/6$ the bound is attained. Whenever $a,b,c$ are signs,

$$
\phi(a+b+c)=abc .
$$

This follows by expanding the cube and using $a^2=b^2=c^2=1$. Every term of our optimal construction has sign-valued input factors. Thus the entire curve is exact for this additive MLP too. An ordinary cubic without the linear correction has the lower bound. The argument does not give the same bound for ReLU.

### 2 · Changing the task from exact scores to correct labels matters

Choose $d$ linearly independent output indices $u$. In the R expansion keep their **entire rows** of $M$. The score for class $w$ is now the sum of the $d$ signs $\chi_u(R+w)$ divided by $q$. It is $d/q$ for the true answer. A different answer flips at least one sign by independence, so the correct score wins by at least $2/q$. Picking inexpensive independent rows gives the last column of the table. For Mixed, indices 4, 9, 1 and 2 cost $4+4+10+10=28$ terms. For L, any basis costs four terms. This is a sufficient construction for top-one prediction, not one for matching the target vector.

### 3 · A correctly grouped binary layer removes the extra cost

Write $H$ here for the $q\times(q-1)$ matrix of nonconstant characters and $H_P$ for its rows indexed by $P$. For centered symbol vectors $s,t$ define the single shared bilinear map

$$
B(s,t)=\frac1q H\left((H^\top s)\odot(H_P^\top t)\right).
$$

On inputs representing $x$ and $y$ this returns exactly the centered vector for $x+P(y)$. The same $q-1$ units therefore suffice at each merge of **any** expression tree, for any permutation. The same weights can be reused. This is an existence result and uses no associativity.

A wrong grouping can be expensive even if the binary layer is made arbitrarily wide. If a network first compresses $(x,y)$ into a $q$-dimensional state and then combines that state **linearly for each fixed $z$**, the $(x,y)$ versus $(z,w)$ matrix has rank at most $q$. This includes a second bilinear layer and allows an arbitrary first compression. Therefore on Mixed R its error is at least $E_{16}=11/15$. Explicit extra output offsets can add a rank and must be accounted for. A nonlinear readout on the compressed state is outside this argument.

## Numerical verification

We checked the operation tables by direct indexing and enumerated every triple. In each of the 12 problems the full-width product construction and the shared binary layer reconstructed all centered targets exactly in double precision. Replacing products by the corrected cubic gave identical outputs. The classification code always had minimum margin 0.125. We independently decomposed each dense $256\times256$ target matrix. The largest difference between a singular value divided by 16 and its predicted magnitude was below $2.4\times10^{-15}$. All **192** tested width settings agreed with the optimal error formula to within $10^{-12}$.

Run `python -m experiments.algebra` and `python -m unittest test_algebra`. The [code](../experiments/algebra.py) includes the explicit weights. The [CSV files](../results/brackets_exact.csv) are deterministic algebra checks and contain no trained accuracies.

## Scope and related work

[Marchetti et al.](https://arxiv.org/abs/2602.03655) analyze sequential products of group elements with Fourier methods. Their work distinguishes direct interactions and architectures that combine local products. [Learning Words in Groups](https://arxiv.org/abs/2509.06931) connects tensor structure to learning operations in finite groups. [Mapping the Solution-Set Structure of Grokking on Latin Squares](https://arxiv.org/abs/2610.35036) studies partial binary tables up to relabeling. [Grokking Finite-Dimensional Algebra](https://proceedings.mlr.press/v306/notsawo26a.html) studies algebraic properties and training. Tensor flattening has been used to analyze architectures, including by [Cohen, Sharir and Shashua](https://proceedings.mlr.press/v49/cohen16.html).

The question here is why a relabeling that costs nothing on a binary table can matter inside a nested expression. The proof gives a complete width–error curve on one explicit family of quasigroups. It does not identify the minimum rank for general group operations, prove that training reaches an optimum, or imply a ranking of all algebras. The construction and related literature do not establish a claim of priority.

[Research log](../README.md) · [Training protocol](06-training-plan.md)
