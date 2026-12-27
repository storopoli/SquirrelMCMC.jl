# Limits

## Chains that have not mixed

The correction uses the draws it gets. If the chains have missed a mode, the corrected quantiles miss it too, and their small standard errors do not show it. Check convergence first. `squirrel` computes the split R-hat of every parameter and gives a warning if one is above 1.05. It gives a second warning if the quantiles of the chains are much further apart than their standard errors allow (5 times). This finds a chain that got stuck even if R-hat is still small.

## Jumps in the density

The density must be continuous on the unconstrained scale. A jump makes the corrected quantiles biased, with standard errors that are too small, because the gradients contain no trace of the jump. `squirrel` cannot detect this.

In Turing, a jump comes from code such as `if β > 0; @addlogprob! -Inf; end`, or from a likelihood that changes suddenly when a parameter passes some value. Bounds in the prior are safe: Turing transforms a parameter with the prior `Uniform(0, 100)` to the whole line, and there its density is smooth. Divergent transitions, and corrected quantiles many standard errors away from the plain ones, are signs of a jump.

## Heavy tails

If the gradients have an infinite variance or no mean, so do the corrected values, and their standard errors cannot be trusted. This happens in centred hierarchical models, such as `θ[k] ~ Normal(μ, τ)` with a `τ` that can be close to zero. The non-centred form, `z[k] ~ Normal()` with `θ[k] = μ + τ * z[k]`, avoids it and is easier to sample when the data say little about `τ`.

Heavy tails of the posterior itself reduce the gain. For a posterior with an infinite variance there is no gain.

## Small gains

The gain depends on how well the regression explains the gradients. It is large for regressions and other posteriors that are nearly normal. In hierarchical models the standard deviations of the groups often gain little. The `se` and `plain se` in the table show it for each quantile.

## Few draws or many parameters

The gradients are fitted with half of a chain, and the choice of the terms uses half of that. With 1,000 draws per chain, the largest set of terms is available up to 50 parameters and the smallest up to 250. Beyond that the smallest set is still used, but this has not been tested. Use longer chains instead. The time for each parameter grows with the square of the number of parameters. Fewer than 200 draws per chain give a warning, and fewer than 20 an error.
