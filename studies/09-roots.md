# 09 · How many binary operations give the same triples?

[Experiment](09-transfer.md) · [Prediction](https://github.com/marbinner/nnmem/blob/9e1bc76/studies/09-predictions.md) · [Code](../experiments/roots.py) · [Enumeration](../results/roots.csv)

Consider a network which learns **one** binary operation and applies it repeatedly. We observe its results only on expressions of length three. We ask which operations give every supervised output **vector** exactly, including the scores of all wrong classes. The distinction from merely matching the highest-scoring class matters throughout.

Our concrete example uses $q=2^b$ symbols and $x*y=x+P(y)$, with bitwise addition and a fixed permutation $P$. This is the family in [06](06-parentheses.md). The categorical version of each operation is Latin, meaning that each row and column lists each symbol once.

## How much information is missing?

Replace the binary rule by

$$
x*_a y=x+P(y)+a.
$$

A left-grouped word of length $k$ now differs by $(k-1)a$. All odd-length answers are unchanged. Every even-length answer changes for $a\ne0$.

Suppose $a$ is uniform and hidden, with the observation design independent of $a$. No collection of left-grouped odd-length answers gives information about $a$. Conditional on all of them, the output of any fixed even-length word remains uniform over $q$ symbols. The best accuracy is $1/q$. One known binary answer resolves all $\log_2 q$ missing bits if the rest of the rule is known.

There is also an exact result for a **fixed** $P$ and a learner with no hidden shift in its data generator. Assume the training examples consist of left-grouped triples and their correct labels, and the distribution of the mask is invariant under common permutations of slots two and three. Assume the learned right-input lookup can be permuted by relabeling both these slots, with exchangeable initialization and equivariant updates. Then on an independent uniform test word of any fixed even length, expected top-one accuracy is $1/q$.

To prove it, set $\pi_a(y)=P^{-1}(P(y)+a)$. Applying this to both trailing operands preserves the triple target, since the two shifts cancel. The distribution of learned predictions is therefore unchanged by $\pi_a$ applied to **every** trailing operand of a test word. This symmetry holds for the separate right-input lookup of the tied left tree, including gradient descent or coordinatewise Adam in exact arithmetic. For every fixed word $w$, the law of the predicted class on $\pi_a w$ is the same for all $a$, while the true classes range over all $q$ possibilities. Thus the mean of the $q$ correctness probabilities is $1/q$. This is enough for the reported average over all binary pairs and the independently sampled uniform longer words. No concentration across words in a single run follows.

## Characterizing all solutions of the tied layer

Let $e_i$ be the standard basis vectors, $u=\mathbf 1/q$, $J=u\mathbf 1^\top$, $C=I-J$, $V=\operatorname{im} C$. For a left-grouped expression the correct merge with symbol $y$ is a permutation matrix $U_y$ acting on the preceding state. For a right-grouped expression read from right to left and let $U_y$ prepend $y$. Thus

$$
U_y e_x=e_{x*y}\quad\text{on L},\qquad U_y e_x=e_{y*x}\quad\text{on R}.
$$

All $U_y$ preserve $u$ and $V$. The family is transitive on basis vectors by the Latin property. We reuse $U_y$ for its restriction to $V$ when the domain is clear.

The trained [layer](../experiments/table_fit.py) applies the same map $v\mapsto A_y v+u$ at every step. Its unshifted scores are bilinear in $v$ and the current symbol's one-hot vector. We place no a priori constraint on the learned matrices. Exact triple prediction is equivalent to

$$
A_z(A_y+J)=U_zU_y C\qquad\text{for all }z,y.
$$

### Theorem

Every solution on a Latin table has the form

$$
A_y=S U_y C-\epsilon J,
\qquad S:V\to V\ \text{invertible},\qquad
S U_y S=U_y\ \text{on }V,\qquad \epsilon\in\{0,1\}.
$$

The same $S$ and the same $\epsilon$ work for every $y$. Conversely every such choice solves the equations. The branch $\epsilon=0$ gives unit-mass intermediates. The other branch alternates intermediate masses between zero and one. Both give the same class rankings at every length.

### Proof

1. On $V$, $A_z A_y=U_zU_y$ is bijective. The images $A_y V$ have dimension $q-1$. Let $W$ be their span. Every $A_z$ maps $W$ into $V$. If $W$ were the whole space then $A_z V$ would be contained in $V$ for all $z$, contradicting that span. Thus all images equal one common hyperplane $W$ and $A_zW=V$.
2. Suppose $W\ne V$. Each $A_z$ then maps $V+W$ onto $W+V$, hence is invertible. Applying the original equations to $u$ gives $A_y u=-u$. Consequently $u\notin W$. Write $W$ as the graph of a linear functional $\ell$ on $V$, so $A_y v=B_y v+u\ell(B_y v)$ for $v\in V$, with $B_y$ invertible on $V$. The mean-zero part of the two-step equation gives $B_zB_y=U_zU_y$ and its mean gives $\ell B_z=\ell$ for every $z$. Thus $\ell U_zU_y=\ell$. A linear functional invariant under all these products vanishes on $V$. Indeed extend it by zero on $u$, fix $y$ and vary $z$. Every basis vector can be sent to every other one. This contradiction proves $W=V$.
3. Put $B_y=A_y|_V$. We have $B_zB_y=U_zU_y$, so $B_y U_y^{-1}=B_z^{-1}U_z=S$ independently of both operands. This proves the stated condition.
4. The vectors $g_y=A_yu+u$ are in the common kernel of all $A_z$. If all vanish we obtain $\epsilon=1$. Otherwise every $A_z$ is singular and its image equals $V$, since the restriction to $V$ is bijective. All $g_y$ have mass one. They are the same vector since any two differ by a common kernel element in $V$. Write $g_y=u+b$ with $b\in V$. Then $B_z b=-b$ for all $z$, making $b$ invariant under all $U_zU_y$. As above this forces $b=0$. This is the branch $\epsilon=0$.

Substitution proves the converse. The mean-zero part evolves independently of the mass, while the output mass follows $m\mapsto1-\epsilon m$. This proves the ranking statement. The result for unconstrained masses extends the originally planned unit-mass calculation.

## The two orders give different answers

Write $T_a$ for translation by $a$ on the bit vectors and $\Pi$ for the permutation matrix of $P$.

### Left grouping

Here $U_y=T_{P(y)}$. The family contains the identity. Therefore $S^2=I$ and $S$ commutes with every translation. The common eigenvectors of all translations are the Walsh characters $\chi_r(x)=(-1)^{r^\top x}$, with distinct eigenvalue patterns as $a$ varies. The constant character is absent on $V$. Thus on $V$ we can and must choose one sign per nonconstant character, giving **exactly $2^{q-1}$ choices**.

In particular, with unit-mass intermediates a single merge gives

$$
B(x,y)_w=\frac1q+\frac1q\sum_{r\ne0}s_r\chi_r(x)\chi_r(P(y))\chi_r(w).
$$

This realizes all choices with $q-1$ product units. The additional mean branch can be realized by one more constant term. On odd words all solutions are exact. On even words the centered answer has the same sign transformation $S$ at every location. If the intermediate must be a probability vector, it has unit mass and the same Euclidean norm as a one-hot vector. Hence it must be one-hot. A permutation commuting with every translation is itself a translation, since its value at zero fixes all its other values. This leaves $q$ choices.

### Right grouping

Now $U_y=T_y\Pi$. The equation $S U_y S=U_y$ implies that $S$ commutes with every $U_y U_0^{-1}=T_y$. It is diagonal in the same basis with real nonzero entries $s_r$, but need not initially be an involution. The condition at zero becomes $S\Pi S=\Pi$. In the Walsh basis this says

$$
s_r s_t=1 \qquad\text{whenever}\qquad
M_{rt}=\frac1q\sum_y \chi_r(P(y))\chi_t(y)\ne0.
$$

Connect $r$ and $t$ whenever either directed entry is nonzero. On a connected component with an odd cycle, including a loop, the only choices are a common $+1$ or a common $-1$. On a bipartite component one side can use any nonzero real scale, with the reciprocal on the other side. Conversely all choices satisfy the conditions. With two bits and $P$ swapping the bits, the two singleton-coordinate characters form such a bipartite component. There is then a continuum of exact soft solutions.

With nonnegative unit-mass intermediate predictions the binary map must again be a permutation. One proof also covering nonorthogonal $S$ uses the invertible stochastic binary matrices. Their two-step products are permutations, so the inverse of each is nonnegative too. An invertible nonnegative matrix with nonnegative inverse is a permutation times a positive diagonal matrix, by the zero off-diagonals of their product. The column sums fix the diagonal. The extension of $S$ fixing $u$ must therefore be a permutation commuting with all translations. Its shift $a$ must satisfy $P(y+a)=P(y)+a$ for every $y$.

### Counts on the original tasks

| Task | L unit-mass maps | R unit-mass maps | L categorical | R categorical |
|---|---:|---:|---:|---:|
| Identity | 32,768 | 32,768 | 16 | 16 |
| Linear | 32,768 | 32 | 16 | 1 |
| Shear | 32,768 | 4 | 16 | 1 |
| Half | 32,768 | 4 | 16 | 1 |
| Quarter | 32,768 | 4 | 16 | 1 |
| Mixed | 32,768 | **2** | 16 | **1** |

All components in these six right-grouping graphs contain odd cycles. [Enumeration](../experiments/roots.py) checks all sign vectors against the integer support equations, compares counts to graph traversal, tests all categorical shifts, and evaluates representative score maps on all 4,096 triples. Counts refer to distinct **binary maps**, ignoring their many neural parameterizations. Allowing arbitrary intermediate mass doubles the first two columns.

The same matrix $M$ controls the [shallow representation cost](06-parentheses.md) and the ambiguity of a repeated layer. More nonzero entries demand more exact product units in the shallow model. In the repeated layer more edges can tie formerly independent signs together, reducing ambiguity. The edge count alone does not determine the components.

## Other groups and training lengths

Consider a true Latin operation with a right identity $e$, and left-grouped expressions. Restrict first to ordinary categorical operations, or to linear state updates preserving mass. Write $U_y$ for the permutation of appending $y$, and $D_y$ for a learned linear operator on the **full** state space. Suppose all products agree on every word of length $k\ge2$. With $t=k-1$, substituting $e$ at every step gives $S^t=I$ for $S=D_e$. Substituting just one $y$ at the first or last step gives

$$
D_y=U_y S=S U_y.
$$

The converse follows by commuting the factors. For several supervised lengths the exact condition is that $S$ commutes with every $U_y$ and $S^g=I$ where $g$ is the greatest common divisor of the values $k-1$. In particular any two consecutive supervised lengths identify the operation. This statement concerns linear state updates. It also covers the unit-mass branch above, since on unit-mass inputs the affine update agrees with a linear one after adding $J$ to its matrix.

On a group, a categorical map commuting with all right translations is left multiplication by some $a$ because its value at the identity determines it. The candidate rules are exactly $x*_a y=axy$ with $a^g=e$. With triples alone these choices are the elements squaring to the identity. If we additionally require the learned operation to be associative, $a$ must be central, as seen by expanding both triple products. The same centrality condition comes from requiring the right-grouped triples to match as well.

## One labeled pair determines the rest

There is a direct reconstruction for **every** Latin operation with known grouping. No coordinates, characters or identity element are needed. Given one anchor $a*b=r$ and a perfect L oracle $T$, compute

$$
v_y=T(a,b,y)=r*y,\qquad v_y*z=T(r,y,z).
$$

The first list is a permutation. The second fills the row indexed by $v_y$ for each $y$, so it gives the entire binary table. Reverse the arguments to obtain the R version. This uses at most $q+q^2$ triple predictions. It queries the learned function, without asking for more true labels.

If the oracle is perfect in classification this works even when its hidden vectors are badly wrong. It can fail when triple errors affect those particular queries. For example, a wrong index $v_y$ can put an entire row at the wrong location. For the **vector** solutions on our bit tasks, one full one-hot binary target also fixes every sign or scale because a centered one-hot vector has nonzero coefficient along every nonconstant character. Matching the anchor just by argmax carries less information about arbitrary real scores.

This question is related to classical work on [higher-arity groups](https://publi.math.unideb.hu/paper/2888/download/) and [reducible quasigroups](https://arxiv.org/abs/math/0607284). We derive the constraints directly for a learned repeated layer, including arbitrary signed intermediate vectors.

[Training results](09-transfer.md) · [Stability of the sign choices](09-stability.md) · [Research findings](../README.md)
