# `squirrel(model, chain)` for the models of Turing. A finished chain does not store the
# gradients, so they are computed again, one at each draw.
module SquirrelMCMCDynamicPPLExt

using ADTypes: ADTypes, AutoForwardDiff
using AbstractMCMC: AbstractMCMC
using AbstractPPL: AbstractPPL, VarName, subsumes, varname_and_value_leaves
using Distributions: Distributions
using DynamicPPL:
    DynamicPPL,
    InitFromParams,
    LinkAll,
    LogDensityFunction,
    Model,
    OnlyAccsVarInfo,
    ParamsWithStats,
    PriorDistributionAccumulator,
    VectorValueAccumulator,
    getlogjoint_internal,
    get_priors,
    init!!
using LogDensityProblems: logdensity_and_gradient
using SquirrelMCMC: SquirrelMCMC, Chains, Quantity, squirrel

# Largest difference between the stored log joint and the recomputed one, as in
# BayesFactors.jl: relative, but at most 1e-4 log units.
tolerance(s) = min(1e-8 * max(1, abs(s)), 1e-4)

# Share of the range of a quantity by which its order may differ from that of a coordinate,
# and by which it may differ after going back from the coordinate.
const ROUNDING = 1e-8
const BACK_ERROR = 1e-6

function SquirrelMCMC.squirrel(model::Model, chain; kwargs...)
    return squirrel(model, chain, nothing; kwargs...)
end

function SquirrelMCMC.squirrel(model::Model, chain, variable::VarName; kwargs...)
    return squirrel(model, chain, [variable]; kwargs...)
end

function SquirrelMCMC.squirrel(
    model::Model,
    chain,
    variables::Union{Nothing,AbstractVector{<:VarName},Tuple{Vararg{VarName}}};
    probs=SquirrelMCMC.DEFAULT_PROBS,
    adtype::ADTypes.AbstractADType=AutoForwardDiff(),
)
    ps = SquirrelMCMC.check_probs(probs)
    draws = read_draws(model, chain)
    ldf = log_density(model, first(draws), adtype)
    X, G = unconstrained(ldf, draws)
    chains = Chains(X, G)
    quantities = reduce(
        vcat,
        [variable_quantities(ldf, draws, X, vn) for vn in keys(first(draws).params)];
        init=Quantity[],
    )
    if !isnothing(variables)
        for v in variables
            any(q -> subsumes(v, q.name), quantities) ||
                throw(ArgumentError("the chain has no variable `$v`"))
        end
        filter!(q -> any(v -> subsumes(v, q.name), variables), quantities)
    end
    isempty(quantities) && throw(ArgumentError("the chain has no parameters"))
    return SquirrelMCMC.estimate_quantities(chains, quantities, ps)
end

# The draws as an iterations × chains matrix of `ParamsWithStats`, for every type of chain
# that DynamicPPL can read: FlexiChains, MCMCChains, and `AbstractMCMC.SamplingOutput`.
function read_draws(model, chain)
    samples = if chain isa AbstractMCMC.SamplingOutput
        chain.samples
    elseif applicable(AbstractMCMC.to_samples, ParamsWithStats, chain, model)
        AbstractMCMC.to_samples(ParamsWithStats, chain, model)
    else
        throw(
            ArgumentError(
                "cannot read the draws of a $(nameof(typeof(chain))). Pass the chain that " *
                "`sample` returned, or call squirrel(draws, gradients) with arrays",
            ),
        )
    end
    draws = [with_stats(s) for s in samples]
    isempty(draws) && throw(ArgumentError("the chain has no draws"))
    return reshape(draws, size(draws, 1), :)
end

with_stats(draw::ParamsWithStats) = draw
with_stats(params::DynamicPPL.VarNamedTuple) = ParamsWithStats(params, (;))
function with_stats(draw)
    return throw(
        ArgumentError(
            "the draws in the chain are of type $(nameof(typeof(draw))), without the names " *
            "of the variables",
        ),
    )
end

# The log density on the unconstrained scale, with the Jacobian terms. Its layout comes from
# the first draw, so that nothing is drawn from the prior.
function log_density(model, draw, adtype)
    accs = OnlyAccsVarInfo(VectorValueAccumulator(), PriorDistributionAccumulator())
    _, vi = with_model_errors() do
        return init!!(model, accs, InitFromParams(draw.params, nothing), LinkAll())
    end
    discrete = [
        vn for (vn, prior) in pairs(get_priors(vi)) if
        prior isa Distributions.Distribution{<:Any,Distributions.Discrete}
    ]
    isempty(discrete) || throw(
        ArgumentError(
            "the model has discrete parameters ($(join(discrete, ", "))), which have no " *
            "gradient. Sum them out of the model",
        ),
    )
    return LogDensityFunction(model, getlogjoint_internal, vi; adtype)
end

function with_model_errors(f)
    return try
        f()
    catch e
        e isa Union{ErrorException,ArgumentError,DimensionMismatch,KeyError} || rethrow()
        throw(
            ArgumentError(
                "the model cannot be evaluated at the draws of the chain. Was the chain " *
                "sampled from this model? The error was: $(sprint(showerror, e))",
            ),
        )
    end
end

# The draws on the unconstrained scale and the gradients there, as arrays of size
# (draws, chains, parameters). Fails if the log joint is not the one that the chain stores.
function unconstrained(ldf, draws)
    n, m = size(draws)
    x = unconstrained(ldf, first(draws))
    X = Array{Float64,3}(undef, n, m, length(x))
    G = similar(X)
    rejected = 0
    for c in 1:m, i in 1:n
        x = unconstrained(ldf, draws[i, c])
        X[i, c, :] = x
        G[i, c, :] = last(logdensity_and_gradient(ldf, x))
        rejected += !same_logjoint(ldf, x, draws[i, c].stats)
    end
    rejected == 0 || throw(
        ArgumentError(
            "the log joint of the model differs from the one stored in the chain at " *
            "$rejected of $(n * m) draws. The chain was sampled from another model, or " *
            "with other data",
        ),
    )
    return X, G
end

function unconstrained(ldf, draw::ParamsWithStats)
    return with_model_errors() do
        return rand(ldf, InitFromParams(draw.params, nothing))
    end
end

function same_logjoint(ldf, x, stats)
    stored = get(stats, :logjoint, missing)
    stored isa Real || return true
    computed = ParamsWithStats(x, ldf; include_colon_eq=false).stats.logjoint
    return abs(computed - stored) <= tolerance(stored)
end

# The quantities of one variable: a number, or the entries of an array. They are corrected
# if each is a monotone function of one unconstrained coordinate, as for all scalar priors
# with fixed bounds. Otherwise, as for a simplex or a correlation matrix, the result would
# depend on the order of the entries, and the whole variable keeps its plain quantiles.
function variable_quantities(ldf, draws, X, vn)
    leaves = [
        (name, x) for (name, x) in varname_and_value_leaves(vn, first(draws).params[vn])
    ]
    all(leaf -> last(leaf) isa Real, leaves) || return Quantity[]
    values = [Matrix{Float64}(undef, size(draws)) for _ in leaves]
    for i in eachindex(draws)
        entries = varname_and_value_leaves(vn, draws[i].params[vn])
        count = 0
        for (k, (_, x)) in enumerate(entries)
            count = k
            k <= length(leaves) && (values[k][i] = x)
        end
        count == length(leaves) ||
            throw(ArgumentError("the size of `$vn` is not the same at all draws"))
    end
    back(x, k) = nth_entry(ParamsWithStats(x, ldf; include_log_probs=false), vn, k)
    sources = [find_coordinate(values[k], X, x -> back(x, k)) for k in eachindex(leaves)]
    constant = [all(==(first(v)), v) for v in values]
    corrected = all(k -> constant[k] || !isnothing(sources[k]), eachindex(leaves))
    start = X[1, 1, :]
    return map(eachindex(leaves)) do k
        name = first(leaves[k])
        if constant[k] || !corrected
            note = "not a function of one coordinate"
            return Quantity(name, 0, false, identity, values[k], note)
        end
        j, decreasing = sources[k]
        from_unconstrained(q) = back(replaced(start, j, q), k)
        return Quantity(name, j, decreasing, from_unconstrained, values[k], "")
    end
end

function nth_entry(draw, vn, k)
    entries = varname_and_value_leaves(vn, draw.params[vn])
    return Float64(last(first(Iterators.drop(entries, k - 1))))
end

replaced(x, j, value) = (y=copy(x); y[j]=value; y)

# The coordinate that `values` is a monotone function of, and whether it is decreasing, or
# `nothing`. Two sets of draws in the same order over all draws are candidates. The function
# is then checked by moving that coordinate alone between its two extreme draws.
function find_coordinate(values, X, back)
    lo, hi = extrema(values)
    lo == hi && return nothing
    slack = ROUNDING * (hi - lo)
    for j in axes(X, 3)
        x = view(X, :, :, j)
        for decreasing in (false, true)
            same_order(values, x, decreasing ? -1 : 1, slack) || continue
            a, b = argmin(x), argmax(x)
            moved = (back(replaced(X[a, :], j, x[b])), back(replaced(X[b, :], j, x[a])))
            error = max(abs(moved[1] - values[b]), abs(moved[2] - values[a]))
            error <= BACK_ERROR * (hi - lo) && return (j, decreasing)
        end
    end
    return nothing
end

function same_order(values, x, sign, slack)
    # Most coordinates fail within a few draws, which avoids the sort.
    for i in 2:min(length(x), 20)
        a, b = x[i - 1] <= x[i] ? (i - 1, i) : (i, i - 1)
        sign * (values[b] - values[a]) >= -slack || return false
    end
    order = sortperm(vec(x))
    return all(2:length(order)) do i
        return sign * (values[order[i]] - values[order[i - 1]]) >= -slack
    end
end

end
