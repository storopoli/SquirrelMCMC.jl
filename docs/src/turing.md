# Turing models

```julia
using Turing, SquirrelMCMC

chain = sample(model, NUTS(), MCMCThreads(), 1000, 4)
squirrel(model, chain)
squirrel(model, chain, @varname(β); probs=[0.025, 0.975])
```

`squirrel(model, chain)` returns the quantiles of every variable in the chain. The third argument is a variable, a part of one such as `@varname(β[2])`, or a vector of them. The keywords are

- `probs`: the probabilities, with the default `(0.05, 0.5, 0.95)`;
- `adtype`: how to compute the gradients, with the default `AutoForwardDiff()`. For models with many parameters a reverse-mode backend is faster, as it is for the sampler, for example `AutoMooncake()` after `import Mooncake`.

## What it computes

A chain from Turing does not contain the gradients that NUTS computed, so `squirrel` computes them again, one for each draw. NUTS computes several for each draw, and this takes a fraction of the sampling time. The draws are first mapped to the unconstrained scale, and at the end the quantiles are mapped back to the scale of the model.

The chain can be a `FlexiChain`, which is Turing's default, a chain from MCMCChains.jl, or the output that Turing 0.50 will return. It can come from any sampler, as long as all parameters are continuous.

The model must be the one that produced the chain, with the same data. `squirrel` compares its log joint density at every draw with the one stored in the chain and gives an error if they differ.

## Which quantities are corrected

A variable is corrected if each of its entries is a monotone function of one unconstrained parameter. That holds for

- scalars with a prior on a fixed interval, a half-line or the whole line, such as `Normal`, `Beta`, `Exponential` or `truncated(Normal(); lower=0)`;
- vectors and matrices of these, such as `MvNormal` and `filldist(Exponential(1), 3)`;
- functions of one of them, such as `σ² := σ^2`.

Other variables keep their plain quantiles, with a note in the table. These are

- simplexes, ordered vectors, and correlation or covariance matrices, such as `Dirichlet` and `LKJCholesky`;
- parameters whose bounds depend on other parameters, such as `u ~ Uniform(0, b)`;
- functions of several parameters, such as `θ := μ .+ τ .* z`.

`squirrel` finds this out from the draws, by comparing their order with that of each unconstrained parameter, and then checks the match by evaluating the model.
