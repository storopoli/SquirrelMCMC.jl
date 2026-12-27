# Method

SQUIRREL estimates the probability ``P(x_j \le q)`` for one unconstrained parameter ``x_j`` and solves for the ``q`` at which it equals the wanted level. The paper that introduces it, *SQUIRREL: posterior quantiles and credible intervals from the gradients that Hamiltonian Monte Carlo already computes* ([arXiv: TODO](https://arxiv.org/abs/TODO)), is not published yet. The package follows it step by step and uses its constants.

## The identity

Let ``p`` be the posterior density on the unconstrained scale and ``s = \nabla \log p`` its gradient. Choose a density ``\rho`` on the line, the *reference*, with distribution function ``F`` and score ``r = (\log \rho)'``, and a vector field ``u`` with ``u_j = 1``, the *direction*. With

```math
f_q(x) = \frac{F(\min(x, q)) - F(x) F(q)}{\rho(x)}
```

the probability is

```math
P(x_j \le q) = F(q) - \mathbb{E}\left[f_q(x_j) \, (u \cdot s + \operatorname{div} u - r(x_j))\right].
```

This holds for every reference and direction, under conditions on the tails. If the reference is close to the marginal density of ``x_j`` and the direction is a good one, the bracket is small at every draw, and the average over the draws has a small variance.

## The steps

1. **Split.** Each chain is cut into two halves. One is used to fit the reference and the direction, the other to average. Then they swap roles.
2. **Fit.** One ridge regression of the gradient ``s_j`` on the other gradients and on functions of ``x_j`` gives the direction and the score of the reference together. There are three sets of direction terms, two sets of functions and three penalties. The fitting half is cut in two again to choose among them.
3. **Integrate.** The reference comes from its score by the trapezoid rule on a grid.
4. **Average.** The identity is averaged over the other half.
5. **Safeguard.** The correction gets a weight between 0, the plain estimate, and 1. It is computed inside the fitting half from the variances of the two estimates.
6. **Error bar.** The variance comes from batch means.
7. **Quantile.** The estimate of ``P(x_j \le q)`` is solved for ``q``, starting from the sample quantile. The standard error is that of the probability divided by the density of the reference at the solution.

A chain uses the corrected quantile only if it estimates a smaller variance for it and if the share of its draws below the corrected quantile is within 5 standard errors of the wanted probability. Otherwise it keeps its sample quantile.

## What the package adds

The estimate for several chains is the mean of the quantiles of the chains, on the unconstrained scale, and its standard error is the root of the sum of their squared standard errors divided by the number of chains. A warning is given if the chains disagree by more than 5 of their standard errors. If no chain uses the correction, the estimate is the sample quantile of all draws together.

The grid causes an error of up to ``5 \cdot 10^{-5}`` standard deviations of the parameter, which is the same in every chain. The package adds it to the standard error. It only shows if the correction removes nearly all of the Monte Carlo error.

The standard error of the plain quantile is that of the share of draws below it, from batch means, turned into a distance with the sample quantiles on both sides.
