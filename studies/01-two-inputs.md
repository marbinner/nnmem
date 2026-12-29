# 01 · Two inputs, one bit, two representations

Can a model choice reverse which fit is faster if the data always convey exactly one random bit? We compare time to a fixed loss. Parameter bits, sign accuracy and training speed are different quantities even for [one scalar](00-one-bit.md).

## Sampling law

Independently draw an angle $A$ uniformly on $[0,2\pi)$ and a fair sign $S$. Put $u=(\cos A,\sin A)$ and $v=(-\sin A,\cos A)$. For fixed similarity $0\le r\le1$ and known relation $s\in\{-1,+1\}$, set

$$
x_1=u,\quad x_2=ru+\sqrt{1-r^2}v,\qquad y=(S,sS).
$$

Conditional on the inputs and relation there is one fair bit. The second label is predictable from the first given the relation. This is a controlled model of a target direction, not two independent labels. In all comparisons the learner gets only the two input-label pairs.

## Two fixed feature maps

Use either $\phi_1(x)=x$ or $\phi_2(x)=\operatorname{vec}(xx^\top)$. Train $f_w(x)=w^\top\phi_p(x)$ from zero by full-batch gradient descent on half the sum of squared errors with $0<\eta<1$. Both maps have unit norm on unit inputs. The quadratic map uses four coordinates for a two-dimensional input. We compare updates, not equal parameter counts or wall time.

**Proposition.** For $t\ge1$ the mean squared error equals $|1-\eta(1+s r^p)|^{2t}$. At step zero it is 1.

**Proof.** The quadratic inner product is $\operatorname{tr}(xx^\top zz^\top)=(x^\top z)^2$. With feature rows in $\Psi$, the prediction residual $e_t=\Psi w_t-y$ obeys $e_{t+1}=(I-\eta\Psi\Psi^\top)e_t$. The feature Gram matrix has unit diagonal and off-diagonal $r^p$. The initial residual $-y$ is its eigenvector with eigenvalue $1+s r^p$. Iterating and using $\|y\|^2/2=1$ proves the formula. $\square$

For target $0<q<1$ and contraction factor $c=|1-\eta(1+s r^p)|$ in $(0,1)$ the first crossing is

$$
T(q)=\left\lceil\frac{\log q}{2\log c}\right\rceil.
$$

A zero factor takes one step. A factor of one means the target cannot be reached. For example, $r=1$ with conflicting labels forces the same prediction at the two inputs.

**Corollary.** For $0<r<1$ and $0<\eta\le1/2$, the linear map contracts faster on matching labels. The quadratic map contracts faster on opposing labels. This follows from $r>r^2$ and nonnegative update factors. Integer crossing times may tie.

**The optimizer matters too.** For matching labels the difference of the squared contraction factors, linear minus quadratic, is

$$
\eta(r-r^2)\,[\eta(2+r+r^2)-2].
$$

Thus even on fixed matching labels the ranking reverses above $\eta=2/(2+r+r^2)$. Overshooting the target can slow a direction with a larger eigenvalue. This comparison holds at a shared learning rate. With a separate rate tuned to the one active mode, either map can take one step whenever the eigenvalue is positive and its reciprocal is allowed.

## Prediction checked against explicit weight updates

| Cosine | Labels | Rate | Linear steps | Quadratic steps |
|---:|---|---:|---:|---:|
| 0.8 | Matching | 0.05 | 16 | 18 |
| 0.8 | Opposite | 0.05 | 150 | 83 |
| 0.8 | Matching | 0.90 | 4 | 3 |

The [implementation](../exact_pairs.py) uses explicit weight gradients independently of the formula. We swept nine cosines, four rates, two label relationships, two feature maps and eight random rotations and signs. All 1,088 finite predictions matched. The 64 contradictory duplicate cases remained above target through 5,000 steps. Their impossibility follows from identical inputs, not the timeout. Blank count fields in the [raw results](../results/exact_pairs.csv) mark these cases. The threshold was mean squared error 0.05 throughout.

Reproduce with `python exact_pairs.py` and `python -m unittest test_exact_pairs` after installing NumPy. The eight rotations check implementation invariance. They are not independent evidence for a general deep network law.

[Research log](../README.md)
