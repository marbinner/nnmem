# 12 · The exact price of isolating an interaction

[Plan before training](https://github.com/marbinner/nnmem/blob/9c59152/studies/12-plan.md) · [Code](../experiments/query_budget.py) · [72 networks](../results/query_budget.csv) · [Means and SDs](../results/query_budget_summary.csv)

How many times do we need to call a frozen model to read the part of its score that depends jointly on every input? With $k$ inputs, fewer than $2^k$ calls cannot beat zero in a worst-case squared-error problem. This holds even if each new query depends on the previous answers. At $2^k$ calls, a randomized contrast gives a strict improvement. We obtain the exact error at a sequence of larger budgets.

On a separate test of **classification**, a ReLU network trained to add three four-bit symbols got **2.43%** right on unseen examples. Our method reached **74.20%** with 106 calls for a single question. Independent references at the same maximum budget gave 65.01%. The proof concerns estimation of the network's interaction scores. Classification also depends on what the network learned.

## A concrete recipe for three inputs

Fix the query $(x,y,z)$ on 16 symbols. Independently in each slot randomly order the other 15 symbols. For each row of these three lists use the [eight-corner difference](07-references.md#how-to-ask). Average the differences and multiply by $(15/16)^3$. The original query is shared, so there are $1+7\cdot15=106$ distinct calls. They may include training locations. No mask or labels enter this calculation. The scalar multiplier can be omitted for top-one classification.

Why exclude the query symbol? Replacing a symbol by itself makes the entire difference zero. Why avoid repeats in a slot? Every subset of replacements must carry a fixed amount of signed weight. Repeated locations concentrate this weight and increase the squared error. We can make this precise even for competitors that use a nonlinear function of their observations.

## The optimal risk

Take $n=q^k$ locations, $q\ge2$, $k\ge1$, $C=I-\mathbf1\mathbf1^\top/q$ and $P=C^{\otimes k}$. The interaction $h=Pf$ is the component of a score table $f$ with zero sums along every axis. The remaining component is an arbitrary sum of terms each omitting at least one slot. Put $\alpha=P_{xx}=(1-1/q)^k$.

A procedure receives a uniform query $x$, has independent random coins, can ask for up to $m$ entries of $f$, then returns a scalar $A$. Reading $f(x)$ also costs a call. No prior access to the table is available. The loss is

$$
\mathcal R(A)=\sup_{f:Pf\ne0}
\frac{\mathbb E_{x,\mathrm{coins}}(A-h_x)^2}{\|h\|_2^2/n}.
$$

The denominator uses the entire interaction. The omitted lower-order terms can be arbitrarily large. Define

$$
R_m=\max_{\substack{Pc=c,\ c\ne0\\ |\mathrm{supp}(c)|\le m}}\frac{c_x^2}{\|c\|_2^2}
$$

with value zero for an empty set. The choice of $x$ is immaterial by symmetry. Equivalently maximize over supports $V$ of size at most $m$ the squared length of the orthogonal projection of $e_x$ onto the space of zero-line-sum tables supported on $V$.

**Theorem.** Over all measurable procedures, including adaptive queries,

$$
\boxed{\ \inf_A\mathcal R(A)=1-R_m/\alpha,\qquad
\inf_{\text{unbiased }A}\mathcal R(A)=\alpha/R_m-1.\ }
$$

Unbiased means $\mathbb E_{\mathrm{coins}} A=h_x$ for every $x,f$. If $R_m=0$ there is no unbiased procedure with finite risk. Vector scores with a common budget of vector calls have the same values under summed squared error. Apply the upper bound coordinatewise with shared queries and restrict to a single nonzero output for the lower bound.

### Why adaptivity cannot improve this bound

Independently draw $h\sim N(0,P)$ and $z\sim N(0,\tau^2(I-P))$, and take $f=h+z$. Then $Pf=h$ and $\mathbb E\|h\|^2/n=\alpha$. A worst-case relative risk bound implies the same bound on the ratio of these expected losses. We send $\tau$ to infinity so the lower-order terms have no useful scale restriction.

For a fixed $x$ and observed set $V$, Gaussian conditioning gives explained variance

$$
r_\tau(V)=\max_{\|v\|_2=1,\ \mathrm{supp}(v)\subseteq V}
\frac{(v^\top P e_x)^2}{\|Pv\|^2+\tau^2\|(I-P)v\|^2}.
$$

This is the squared covariance with a linear observation divided by its variance, optimized over linear combinations of observed entries. For no observations set it to zero. The conditional variance is $\alpha-r_\tau(V)$. The same variance holds on each adaptive transcript. Condition first on the coins and $x$. At each step the next coordinate is known given the preceding observations. Conditioning on its value updates a Gaussian by the usual fixed-coordinate formula. Stopping or choosing the next index from the observed values supplies no additional information once those values are given.

For $\tau\ge1$ the denominator is at least one. Along any convergent subsequence of maximizers, if the limit lies outside the range of $P$ the quotient tends to zero. Otherwise its limit superior is bounded by the squared projection length on $V$. Testing vectors in that subspace gives the matching lower bound. There are finitely many supports, so $r_\tau(V)\le R_m+o(1)$ uniformly. Writing $B$ for the conditional mean of $h_x$ given the transcript, this gives $\mathbb E B^2\le R_m+o(1)$. No estimate beats the conditional mean in expected squared error, giving the first lower bound.

For an unbiased procedure of finite risk, $\mathbb E[AB]=\mathbb E[A h_x]=\alpha$. Cauchy–Schwarz gives $\mathbb E A^2\ge\alpha^2/(R_m+o(1))$. Subtract $\alpha$ to obtain expected squared error and divide by $\alpha$. This gives the second lower bound. The conditioning argument is related to [optimal algorithms for Gaussian linear problems](https://doi.org/10.1216/RMJ-1986-16-4-727).

### How to attain both bounds

Fix $x_0$ and a maximizing support. Take $c$ to be the projection of $e_{x_0}$ onto its zero-line-sum space. Then $c_{x_0}=\|c\|^2=R_m$. Independently in each slot choose a uniform symbol permutation taking $x_0$ to the query $x$ in that slot. Let $b$ be the correspondingly permuted $c$ and return $A=b^\top f$.

The conditional mean of $b$ is $(R_m/\alpha)Pe_x$. Indeed it has value $R_m$ at $x$ and is invariant under all permutations fixing $x$. Zero line sums then force a factor $-1/(q-1)$ for each slot away from $x$. Averaging also over uniform $x$ makes the permutations uniform without restrictions. The same symmetry applied to each column of $\mathbb E[bb^\top]$ makes it a multiple of $P$. The trace is $R_m$, hence the multiple is $R_m/(n\alpha)$.

Consequently $\mathbb E A^2=\mathbb E[A h_x]=(R_m/\alpha)\|h\|^2/n$. This attains the first risk for every $f$. Multiplying $A$ by $\alpha/R_m$ when $R_m>0$ attains the unbiased risk. Both rules have the same classification ranking.

## Which supports attain the optimum?

For every subset $S$ of the $k$ positions, group the locations differing from $x$ in **exactly** $S$. The sum of $c$ on that group is $(-1)^{|S|}c_x$, by summing over alternatives one slot at a time. Thus if $c_x\ne0$ all $2^k$ groups must be represented. Write $n_S$ for the number of nonzero entries in a group and $\ell=q-1$. Cauchy–Schwarz gives

$$
\frac{\|c\|^2}{c_x^2}\ge\sum_S\frac1{n_S},
\qquad 1\le n_S\le\ell^{|S|},\qquad\sum_S n_S\le m .
$$

At budgets $m=\sum_S\min(M,\ell^{|S|})$ this sum is minimized by $n_S=\min(M,\ell^{|S|})$. Moving a unit from a count greater than $M$ to a deficient count lowers the sum. Equality within each group requires equal coefficients there.

Choose $M$ rows of alternative-symbol indices, each with $k$ columns. Average the $M$ corresponding differences. For every $S$, if the projected rows on the columns of $S$ have $\min(M,\ell^{|S|})$ distinct values with equal multiplicities, both inequalities are tight. Each difference is a tensor product of zero-sum contrasts. Their average has value one at $x$. Randomly permuting the alternatives independently in each column and multiplying by $\alpha$ gives the optimal unbiased estimator above.

- **Any $q,k$ and $1\le M\le\ell$.** Repeat the same index in every slot of a row and use different indices across rows. Then $m=1+(2^k-1)M$ and the optimal unbiased relative error is $\alpha(1+(2^k-1)/M)-1$.
- **Three slots and odd $\ell$**, including our $\ell=15$. For $M=\ell j$, $1\le j\le\ell$, use $(a,a+t,a+2t)$ modulo $\ell$ for all $a$ and $0\le t<j$. Every single column is balanced and every pair determines $a,t$ since 2 is invertible. Then $m=1+3\ell+4M$.
- **Three slots up to the full table.** For $M=\ell^2j$, use $(a,b,a+b+t)$ for all $a,b$ and $0\le t<j\le\ell$. All pair projections are balanced and triples distinct. This reaches $m=q^3$ at $j=\ell$.

The support characterization covers intermediate budgets too. These constructions give explicit values at the stated budgets. This analysis assumes arbitrary score functions, unrestricted lower-order nuisance terms and a uniform query. Model-specific structure, cached offline calls and restricting queries to unseen locations give different problems.

## What happened in trained models?

Use the [07d](07-references.md) bias-free 256-ReLU setup, now with seeds 7500–7511. All 72 models fit every training label. We report mean unseen accuracy in percent over twelve fits per task. For randomized estimates we take four lists per fit, averaging **accuracies**, with no pooling of scores. Each list supplies one prediction at the indicated budget. The 15 independent references cost at most 106 calls. Other counts are exact. Independent per-slot permutations of nonzero displacements from each visible symbol allow batching and give the required conditional distribution at each query.

| Task | Original | 15 independent references (≤106 calls) | 57 calls | 106 calls | 946 calls | All 4,096 |
|---|---:|---:|---:|---:|---:|---:|
| Four-bit addition | 2.43 | 65.01 | 61.18 | **74.20** | 84.21 | 84.30 |
| Addition modulo 16 | 0.43 | 17.43 | 16.68 | 19.54 | 22.09 | 22.14 |
| $D_8\times C_2$ | 1.04 | 33.91 | 32.15 | 39.24 | 45.58 | 45.68 |
| $Q_8\times C_2$ | 0.77 | 28.74 | 27.08 | 32.79 | 38.03 | 38.03 |
| Mixed R | 0.28 | 9.99 | 9.89 | 10.81 | 11.43 | 11.45 |
| Balanced shuffle | 6.23 | 6.23 | 6.26 | 6.22 | 6.20 | 6.18 |

At 106 calls the new design gained 9.19 percentage points over independent references on four-bit addition. The sample standard deviation of paired gains was 1.26 points. It won 12/12 pairs on each structured task. All quantitative predictions in the [plan](12-plan.md) passed. Scores below use the entire grid and average equally over all tasks, networks and lists. The last two columns use the best worst-case scalar shrinkage $R_m/\alpha$ applied to the unbiased estimate.

| Calls | Unbiased theory | Measured | With shrinkage theory | Measured |
|---:|---:|---:|---:|---:|
| 8 | 5.591797 | 5.596107 | 0.848296 | 0.848148 |
| 15 | 2.707886 | 2.705447 | 0.730305 | 0.730706 |
| 29 | 1.265930 | 1.265201 | 0.558680 | 0.559035 |
| 57 | 0.544952 | 0.545013 | 0.352731 | 0.352506 |
| 106 | 0.208496 | 0.208797 | 0.172525 | 0.172649 |
| 166 | 0.098633 | 0.098610 | 0.089778 | 0.089755 |
| 286 | 0.043701 | 0.043687 | 0.041871 | 0.041848 |
| 946 | 0.003418 | 0.003422 | 0.003406 | 0.003410 |

Run `python -m experiments.query_budget` with CPU PyTorch 2.9.1 or append `--summarize` to reuse the published rows. The [tests](../test_query_budget.py) enumerate small supports, average over all alternative permutations on a ternary cube and check literal query counts against batched estimates. The experiment code also checks an individual query against its batch in each run and design. These methods concern label-free estimation of a frozen score function. They do not give a general lower bound on learning the operation from training labels.

[Research findings](../README.md)
