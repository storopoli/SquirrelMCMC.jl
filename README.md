# SquirrelMCMC.jl

[![Stable docs](https://img.shields.io/badge/docs-stable-blue.svg)](https://storopoli.github.io/SquirrelMCMC.jl/stable/)
[![Dev docs](https://img.shields.io/badge/docs-dev-blue.svg)](https://storopoli.github.io/SquirrelMCMC.jl/dev/)
[![CI](https://github.com/storopoli/SquirrelMCMC.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/storopoli/SquirrelMCMC.jl/actions/workflows/CI.yml)
[![Coverage](https://codecov.io/gh/storopoli/SquirrelMCMC.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/storopoli/SquirrelMCMC.jl)

SquirrelMCMC.jl makes the quantiles and credible intervals of a [Turing.jl](https://turinglang.org) chain more precise without more draws. It computes the gradient of the log density once at every draw and uses it to correct the quantiles of one parameter at a time. The method is SQUIRREL, short for score-corrected quantiles and intervals by reusing recorded log-density gradients. It is described in the paper *SQUIRREL: posterior quantiles and credible intervals from the gradients that Hamiltonian Monte Carlo already computes* ([arXiv: TODO](https://arxiv.org/abs/TODO)).

## Installation

```julia
using Pkg
Pkg.add("SquirrelMCMC")
```

It needs Julia 1.10 or later.

## A regression

Sample the model as usual, then pass the model and the chain to `squirrel`:

```julia
using Turing, SquirrelMCMC, Random, LinearAlgebra

@model function regression(x, y)
    α ~ Normal(0, 5)
    β ~ Normal(0, 5)
    σ ~ truncated(Normal(0, 2); lower=0)
    y ~ MvNormal(α .+ β .* x, σ^2 * I)
end

Random.seed!(1)
x = randn(50)
y = 1 .+ 2 .* x .+ randn(50)
model = regression(x, y)
chain = sample(model, NUTS(), MCMCThreads(), 1000, 4)
```

```
julia> squirrel(model, chain)
QuantileTable with 9 rows
  parameter  prob  quantile        se   plain  plain se  corrected
  α          0.05  1.029592  0.000076  1.0196    0.0043        4/4
  α           0.5  1.255383  0.000025  1.2565    0.0024        4/4
  α          0.95  1.481100  0.000097  1.4858    0.0058        4/4
  β          0.05  1.723268  0.000066  1.7231    0.0051        4/4
  β           0.5  1.933403  0.000022  1.9330    0.0027        4/4
  β          0.95  2.143389  0.000067  2.1450    0.0055        4/4
  σ          0.05   0.80774   0.00030  0.8129    0.0022        4/4
  σ           0.5   0.94881   0.00011  0.9499    0.0017        4/4
  σ          0.95   1.13611   0.00036  1.1385    0.0033        4/4
```

`quantile` is the corrected estimate and `se` its Monte Carlo standard error. `plain` is the sample quantile of all draws, with the standard error `plain se`. The last column says in how many of the chains the correction was used. The estimates are on the scale of the model, so `σ` is a standard deviation and not its logarithm.

The chain itself stays as it is, and everything else you do with it works as before.

## A hierarchical model

Some parameters gain a lot and others hardly at all, as in this model of eight schools:

```julia
@model function schools(y, s)
    μ ~ Normal(0, 5)
    τ ~ truncated(Cauchy(0, 5); lower=0)
    z ~ filldist(Normal(), length(y))
    θ := μ .+ τ .* z
    y ~ MvNormal(θ, Diagonal(s .^ 2))
end

y = [28, 8, -3, 7, -1, 1, 18, 12]
s = [15, 10, 16, 11, 9, 11, 10, 18]
model = schools(y, s)
chain = sample(model, NUTS(), MCMCThreads(), 1000, 4)
```

```
julia> squirrel(model, chain, [@varname(μ), @varname(τ), @varname(θ[1])])
QuantileTable with 9 rows
  parameter  prob  quantile     se  plain  plain se  corrected  note
  μ          0.05    -1.093  0.024  -0.81      0.12        4/4
  μ           0.5     4.408  0.012  4.479     0.053        4/4
  μ          0.95     9.833  0.016   9.66      0.12        4/4
  τ          0.05     0.233  0.024  0.248     0.025        4/4
  τ           0.5     2.726  0.054  2.713     0.060        4/4
  τ          0.95      9.87   0.19   9.94      0.24        4/4
  θ[1]       0.05     -1.47   0.13  -1.47      0.13        0/4  not a function of one coordinate
  θ[1]        0.5     5.601  0.093  5.601     0.093        0/4  not a function of one coordinate
  θ[1]       0.95     16.40   0.40  16.40      0.40        0/4  not a function of one coordinate
```

The effect `θ[1]` depends on three parameters. Only quantities that follow from one parameter, such as `σ^2` from `σ`, can be corrected, so `θ[1]` keeps its plain quantiles.

The result is a vector of named tuples and also a table for packages that use Tables.jl, for example `DataFrame(squirrel(model, chain))`. Pass `probs` for other quantiles, and `adtype` for another automatic differentiation backend.

## How much it gains

The [benchmark of the paper](https://github.com/storopoli/squirrel-benchmarks) runs 69 posteriors from [posteriordb](https://github.com/stan-dev/posteriordb) with Turing. On the 61 that NUTS samples well, the median gain for a single chain of 1,000 draws is about 6,000 for linear regressions, 27 for hierarchical models and 3,000 for the others. A gain of 27 means that the plain quantile needs 27 times as many draws for the same precision. The gain differs a lot between the parameters of one model, so look at the standard errors in the table.

## Other samplers and languages

`squirrel(draws, gradients)` works without Turing. Both arguments are arrays of size (draws, chains, parameters) on the unconstrained scale, for example from the `diagnostic_file` of CmdStan. That file has the gradients with the opposite sign, so change it first.

## When not to use it

- The chains must have mixed. A mode that they missed is also missing from the corrected quantiles. `squirrel` warns if R-hat is above 1.05 or if the chains give clearly different quantiles.
- The log density must have no jumps, such as those from `@addlogprob! -Inf` or an `if` on a parameter. The corrected quantiles are then biased, and their standard errors do not show it. Bounds that come from a prior, as in `Uniform(0, 1)`, are fine.
- Discrete parameters are not supported. The entries of a simplex or a correlation matrix keep their plain quantiles.
- Group effects and their standard deviations often gain little. In centred models they can have gradients without a mean, and then neither the correction nor its standard error can be trusted. Use the non-centred form if you can.

The [documentation](https://storopoli.github.io/SquirrelMCMC.jl/stable/) describes the [method](https://storopoli.github.io/SquirrelMCMC.jl/stable/method/) and its [limits](https://storopoli.github.io/SquirrelMCMC.jl/stable/limits/).

## Use of AI

The code, the tests and the documentation were written with AI models by Anthropic, through Claude Code.

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this package by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
