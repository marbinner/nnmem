# 08 · How many random operation values can a learner infer?

This is a prospective study of sequential composition. We plant an independent bit at **each ordered pair** of base symbols. Training never reveals a pair's hidden bit on its own. Instead a triple reveals the product of two of them. This gives a way to separate intrinsic information limits from the efficiency of a learning algorithm.

## Task

Choose a known binary operation $\circ$ on $m$ symbols. Independently draw $m^2$ fair signs $s_{ij}$ once. Make a new operation on $2m$ symbols,

$$
(i,a)*(j,b)=(i\circ j, ab\,s_{ij}),\qquad a,b\in\{-1,1\}.
$$

Use all base triples with input signs set to $+1$. The target is the final sign of the left-bracketed product,

$$
Y_{ijk}=s_{ij}s_{i\circ j,k}.
$$

Changing a known input sign just multiplies the answer. This convention keeps identical information from leaking across splits. The learner is told $\circ$ and how the signs compose. The only missing information is the realized sign table. This is a deliberate comparison with the unstructured categorical learners in [06](06-parentheses.md).

Form a graph with one vertex per ordered pair. The observed triple $(i,j,k)$ links $(i,j)$ to $(i\circ j,k)$. Its label is their sign product. For a Bernoulli training mask of probability $p=c/m$, let $h_m(c)$ be the expected number of independent observed label bits divided by $m^2$. For accuracy choose a uniform query and condition its entry to be absent. All other entries retain their independent mask law.

## Predictions

1. **Exact graph law.** The training labels contain $m^2$ minus the number of connected components, in bits conditional on the mask. The optimal expected query accuracy is $1-h_m'(c)/2$. This is an instance of the relation between conditional entropy and erasures, related to [area theorems in information theory](https://arxiv.org/abs/cs/0511039).
2. **Balanced operations.** Suppose each symbol occurs exactly $m$ times in the base operation table. Let $s$ be the largest solution in $[0,1]$ of $s=1-\exp(-2cs)$. As $m$ grows at fixed $c$, we predict

$$
h_m(c)\to s+c(1-s)^2,\qquad
\mathrm{accuracy}\to \frac{1+s^2}{2}.
$$

This predicts chance-level inference up through $c=1/2$ and a strictly positive advantage above it. The claim includes base operations that ignore one input, even if no single connected component can contain a positive fraction of all vertices.
3. **An unbalanced control.** For the constant operation we predict $h_m(c)\to1-e^{-c}$, accuracy $\to1-e^{-c}/2$. Check the contrast even at the same number of hidden bits and same observation probability.
4. **Learning dynamics.** Initialize one independent standard Gaussian parameter per vertex. Train on the observed edges with loss $\frac12\sum_{(u,v)}(w_u-Y_{uv}w_v)^2$ at rate $1/(2\max(1,d_{\max}))$ where $d_{\max}$ is the largest observed nonloop degree, counting repeated edges. Predict $\operatorname{sign}(w_u w_v)$. For the unsigned graph Laplacian $L$, write $P=I-\eta L$. The predicted expected accuracy on each edge after $t$ updates is

$$
\frac12+\frac{1}{\pi}\arcsin\left(
\frac{(P^{2t})_{uv}}{\sqrt{(P^{2t})_{uu}(P^{2t})_{vv}}}
\right).
$$

We predict convergence to optimal accuracy on average over starts, and exactly chance accuracy at time $t$ when graph distance exceeds $2t$. Compare with [signed consensus dynamics](https://people.isy.liu.se/en/rt/claal20/Publications/bipartite_consensus.pdf). The convex surrogate has a zero solution. The readout uses the signs of the converged components, so initialization and numerical precision matter.

## Fixed checks

- Test cyclic addition, dihedral multiplication, a permuted-right-input cyclic operation, left projection, right projection and the constant operation. For each use $m=8,16,32,64,128,256$ and $c=0.1,0.25,0.4,0.5,0.6,0.75,1,1.5,2,3$. Use 16 masks per cell, seeds 8100–8115. Share the same triples across operations. These are graph-based calculations, not neural training runs. Retain the observed rank, component counts, largest component and number of inferable held-out triples.
- At $m=2$ enumerate every mask for addition, left projection and the constant operation, and enumerate all 16 latent sign tables. Check both entropy and accuracy from direct posterior counting. Verify the derivative formula independently.
- For learned predictions use $m=8,16$, each of the six operations, $c=0.5,1,2$, seeds 8200–8203 and steps $0,1,2,4,8,16,32,64,128,256$. With 256 Gaussian starts per mask compare direct parameter updates with the predicted accuracies. Report signed and absolute deviations aggregated by mask. Do not count the many test edges on one graph as independent trials.
- Keep other departures, including withheld input patterns, ordinary squared-error output training and methods without access to $\circ$, separate from these predictions.

[Research findings](../README.md)
