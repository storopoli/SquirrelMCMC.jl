const DEFAULT_PROBS = (0.05, 0.5, 0.95)

"""
    squirrel(draws, gradients; probs=(0.05, 0.5, 0.95), names=nothing)

Quantiles of every parameter from the draws of a gradient-based sampler and the gradients of
the log density at the same draws, as a [`QuantileTable`](@ref).

`draws` and `gradients` are arrays of size (draws, chains, parameters), or matrices of size
(draws, parameters) for one chain. Both must be on the scale the sampler works on, where the
parameters have no bounds, and the log density must include the Jacobian terms of the
transformations to that scale. Rows of warm-up must be left out. `names` is a vector with a
name for each parameter; the default is its number.

A quantile keeps its order under an increasing transformation, so the quantile of
`exp(x)` is `exp` of the quantile of `x`. Transform the standard errors with the derivative.

Each chain is corrected on its own, and only if it estimates a smaller variance for the
corrected quantile and the two estimates are not more than 5 standard errors apart.
The estimate is the mean over the chains.

    squirrel(model, chain; probs=(0.05, 0.5, 0.95), adtype=AutoForwardDiff())
    squirrel(model, chain, variables; kwargs...)

The same for a Turing model and the chain sampled from it, on the scale of the model.
Available once Turing is loaded. The gradients are computed again, one at each draw, with
the backend `adtype`. `variables` is a `VarName` or a vector of them; the default is every
variable in the chain. A variable that is not a function of one unconstrained parameter,
such as a simplex, keeps its plain quantiles.
"""
function squirrel(
    draws::AbstractArray{<:Real,3},
    gradients::AbstractArray{<:Real,3};
    probs=DEFAULT_PROBS,
    names=nothing,
)
    ps = check_probs(probs)
    chains = Chains(draws, gradients)
    d = size(draws, 3)
    labels = isnothing(names) ? collect(1:d) : collect(names)
    length(labels) == d ||
        throw(DimensionMismatch("there are $(length(labels)) names for $d parameters"))
    quantities = map(1:d) do j
        return Quantity(labels[j], j, false, identity, Matrix{Float64}(draws[:, :, j]), "")
    end
    return estimate_quantities(chains, quantities, ps)
end

function squirrel(
    draws::AbstractMatrix{<:Real}, gradients::AbstractMatrix{<:Real}; kwargs...
)
    size(draws) == size(gradients) || throw(
        DimensionMismatch(
            "the draws have size $(size(draws)) and the gradients $(size(gradients))"
        ),
    )
    n, d = size(draws)
    return squirrel(reshape(draws, n, 1, d), reshape(gradients, n, 1, d); kwargs...)
end
