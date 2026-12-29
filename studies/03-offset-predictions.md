# 03c · Can we predict individual runs beyond the leading logarithm?

In [03](03-numerics.md) the leading growth law describes a limit well beyond some of the numerically accessible gaps. We now ask for an **additive** approximation. The earlier results informed this proposal. The test grid and the seeds below are new.

## Prediction

Use the same model, initialization scheme and target $h=1-\sqrt{0.05}$ as in [03](03-predictions.md). Put $u_i=cp_i+b,\ r_i=|q_i|$ in A and $u_i=cp_i,\ r_i=|q_i+b/\delta|$ in B. For each hidden unit compute

$$
D_i=\sinh^2(u_i)\int_0^\infty e^{-2r_i^2\sinh^2(v)}\,dv,
\qquad J=\frac{1}{m}\sum_i r_i^2 e^{-2D_i}.
$$

Set the summand to zero when $r_i=0$. For positive $r_i$ the integral is $e^{r_i^2}K_0(r_i^2)/2$, where $K_0$ is the modified Bessel function of the second kind. I predict that at fixed width, for both tasks with bias $b=\delta^\gamma$ and $\gamma>1/2$,

$$
\frac{2\delta T}{\sqrt m}
-\log\frac{4h}{(1-h)\sqrt m\,\delta J} \longrightarrow 0 .
$$

The motivation is to measure the time each neuron spends at low initial sensitivity. The leading approximation predicts only an error that stays bounded. The neuron-specific correction predicts an error that vanishes. It contains no fitted parameter.

## Test

- Test widths 8, 32, 128, seeds 3700–3707, exponents $j=8,12,16,20,24,28,32$ with $\delta=2^{-j}$ and $\gamma=0.625,0.875,1,1.5$. Use the original reduced flow solver. Publish the signed errors and their distribution by gap.
- As a control, set all $D_i=0$ while keeping the initial contrasts. Compare absolute errors across all tasks and separately in A and B. An improvement in A is expected. In B some delays tend to zero on their own.
- For $j=8,12,16$ check the same approximation against discrete symmetric updates with $\eta=0.1$. These checks stay on the invariant trajectory by construction. They provide no evidence of numerical stability in unrestricted training.

[Research index](../README.md)
