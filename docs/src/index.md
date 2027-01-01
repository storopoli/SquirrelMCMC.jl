# SquirrelMCMC.jl

SquirrelMCMC.jl corrects the posterior quantiles of a Markov chain with the gradients of the log density at its draws. The corrected quantiles usually have a much smaller Monte Carlo error than the sample quantiles of the same draws.

For a Turing model, pass the model and its chain to [`squirrel`](@ref). [Turing models](turing.md) has the details. For any other sampler, pass the draws and the gradients.

## Installation

```julia
using Pkg
Pkg.add("SquirrelMCMC")
```

It needs Julia 1.10 or later. The Turing support is a package extension, which loads together with Turing.

## Draws and gradients

Both are arrays of size (draws, chains, parameters), without the warm-up. They must be on the scale the sampler works on, where the parameters have no bounds, and the log density must include the Jacobian terms of the transformations to that scale.

Here the target is a normal distribution with two correlated parameters. The draws are independent, so there is nothing to sample:

```@example arrays
using SquirrelMCMC, StableRNGs

rng = StableRNG(1)
L = [1.0 0.0; 0.8 0.6]
draws = zeros(1000, 4, 2)
gradients = zeros(1000, 4, 2)
for chain in 1:4, i in 1:1000
    z = randn(rng, 2)
    draws[i, chain, :] = L * z
    gradients[i, chain, :] = -(L' \ z)
end
squirrel(draws, gradients; names=["a", "b"])
```

The exact 5% quantile of both parameters is −1.644854. For a normal distribution the correction removes all of the Monte Carlo error, and the error that is left comes from the numerical integration. Other posteriors keep some of it.

## Reading the table

`quantile` is the corrected estimate and `se` its Monte Carlo standard error. `plain` and `plain se` are the sample quantile of all draws and its standard error. `corrected` counts the chains in which the correction was used. A `note` says why a parameter was not corrected, or gives the R-hat of chains that have not mixed, or says that the chains disagree.

The rows are named tuples, so the usual functions for vectors work:

```@example arrays
table = squirrel(draws, gradients; names=["a", "b"], probs=[0.05, 0.95])
[row.quantile for row in table if row.parameter == "b"]
```

## Draws from Stan

CmdStan writes the unconstrained draws and the gradients to a file if `diagnostic_file` is set. CmdStanR and CmdStanPy call the option `save_latent_dynamics`. The gradients in that file (the columns whose names start with `g_`) have the opposite sign, so change it before the call. `squirrel` gives an error if the signs are wrong. The quantiles are then on the unconstrained scale. Map them back with the inverse of the transformation of each parameter, for example `exp` for a parameter with a lower bound of zero.
