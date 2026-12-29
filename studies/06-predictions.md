# 06 · Does changing only the parentheses change what a network learns?

This study starts from [Marchetti et al., Sequential Group Composition](https://arxiv.org/abs/2602.03655). Their group product is associative. We want to change the way intermediate outputs feed back as inputs, independently of the number of symbols, the number of sequences, the label histogram and even the fraction of triples on which associativity holds.

[Related work on binary Latin squares](https://arxiv.org/abs/2610.35036) already treats independent relabeling of input and output axes, and [work on words in groups](https://arxiv.org/abs/2509.06931) studies tensor decompositions of algebraic tasks. The experiment here asks what happens **inside** a three-symbol expression. It also builds on the use of tensor factorizations in [Cohen, Sharir and Shashua](https://proceedings.mlr.press/v49/cohen16.html).

## Tasks

Use $q=16$ symbols, identified with four binary coordinates. Addition means coordinatewise addition modulo 2. For a permutation $P$, define

$$
x*y=x+P(y),\qquad L(x,y,z)=(x*y)*z,\qquad R(x,y,z)=x*(y*z).
$$

The learner receives three separate categorical inputs and predicts the result. Both bracketings have the same operator, exactly the same input rows, and every symbol occurs equally often even after conditioning on any two inputs. There are 4,096 triples. The binary task differs from addition only by a relabeling of the right input.

Use $x=4a+b$ with $a,b$ encoded by two bits each. On two bits take $A=(0,2,3,1)$ in lookup-table order. Test the following permutations, chosen by inspecting their algebra before running any networks on these tasks.

| Name | Definition of $P$ | Predicted minimum real product width for R |
|---|---|---:|
| Identity | $(a,b)$ | 15 |
| Linear | $(Aa,Ab)$ | 15 |
| Shear | $(Aa,Ab+[a=3])$ | 39 |
| Half | $(Aa,A^2 b)$ if $a\ge 2$, else $(Aa,Ab)$ | 51 |
| Quarter | $(Aa,A^2 b)$ if $a=3$, else $(Aa,Ab)$ | 99 |
| Mixed | Lookup vector below | 132 |

`Mixed = [0,2,13,4,10,7,15,11,5,12,1,3,6,9,8,14]`

Mixed was the first solution of a small randomized backtracking search (seed 0) requiring $P(0)=0$ and $P(s)+s$ to be a permutation. Every row except Identity has this latter property. All five therefore have the same associativity rate, $1/16$. For any such $P$, the L and R targets disagree on exactly 3,840 triples. We predict width **15** for L in every row.

## Architecture and a quantitative prediction

Start with a sum of products of three learned scalar features, with learned vector readouts,

$$
f(x,y,z)=\sum_{i=1}^H a_i(x)b_i(y)c_i(z)d_i .
$$

Use centered one-hot targets $e_{y_{\rm true}}-\mathbf 1/q$. Normalize mean squared vector error by $1-1/q$, so that zero output scores 1. Width refers to exact prediction of these vectors on the entire cube. It does not mean width for 100% top-one accuracy.

Write $\chi_u(s)=(-1)^{u\cdot s}$ and $M_{uv}=q^{-1}\sum_s\chi_u(P(s))\chi_v(s)$ for nonzero $u,v$. **Prediction.** The minimal normalized error on R is the fraction of squared matrix entries outside the $H$ largest magnitudes. This gives an entire width curve and the widths in the table above. For L use the same rule with the identity matrix. A learned binary composition layer with width 15 has an exact solution for both bracketings when applied twice in the correct order. We will prove the claims and check them independently by dense singular value calculations and reconstruction of the targets.

## Neural tests

The following predictions precede network training on these tasks. We will report finite optimizer failures separately from representation bounds.

1. In direct, full-table training on Mixed at width 64, L should reach normalized error below 0.05 sooner than R. R should have a nonzero error floor. At width 256, both have enough width in principle. Whether optimization succeeds there is open.
2. At 50% independent training coverage, a wide product model should transfer better to unseen L triples than R triples for Mixed. The hypothesis is directional and about mean final test accuracy over paired draws. A low error floor alone cannot imply this ordering.
3. The linear control should be exactly equivalent to addition in both orders after relabeling the initial lookup rows and data. With unpaired random initializations it need only agree in distribution.
4. A key challenge is to get a model to learn the local operation and reuse it without revealing the intermediate labels. Compare against direct product features, an ordinary MLP and a model trained with the intermediate labels given. Mark any extra supervision.

Use seeds below 1000 for development and reserve 6100–6299 for confirmation. Hold out further permutations, alphabet sizes and group families until their own protocol. Fix exact optimizer choices, budgets, validation splits, stopping rules and diagnostics before confirmation. Report fit times as censored when needed. Keep the identities of inputs, labels and operations explicit. There is no label noise in the basic task, so training accuracy measures table recall and cannot on its own distinguish rule learning from memorization.

## Longer-term controls

- Compare cyclic groups, products, dihedral groups, quaternion groups, permutation groups, loops and quasigroups. Include cases where input position, cancellation or representation type matters. Use several orders with different examples at the same order.
- Test larger sequence lengths and alternative expression trees. A model that learns one bracketing can still fail at a different length. Reserve whole input combinations as well as individual examples.
- Include controls for random label tables, random symbol names, independent label corruption and balanced unstructured targets. Control accuracy baselines on operations with nonuniform output frequencies. Compare storage of injected bits, table completion, and performance on previously unseen expressions.

[Research index](../README.md)
