# From the chains to one row of the table: checks, the plain quantile, and the average of the
# corrected quantiles of the chains.

const MIN_DRAWS = 20
const FEW_DRAWS = 200
const MAX_RHAT = 1.05
# The estimates of the chains may spread by this many times their standard errors. In the
# benchmark of the paper with Turing, chains that had mixed stayed below 2.
const MAX_SPREAD = 5

# The draws and gradients of each chain on the unconstrained scale, as d × n matrices.
struct Chains
    draws::Vector{Matrix{Float64}}
    gradients::Vector{Matrix{Float64}}
end

# From arrays of size (draws, chains, parameters), after checking them.
function Chains(draws::AbstractArray{<:Real,3}, gradients::AbstractArray{<:Real,3})
    size(draws) == size(gradients) || throw(
        DimensionMismatch(
            "the draws have size $(size(draws)) and the gradients $(size(gradients)); " *
            "both must be (draws, chains, parameters)",
        ),
    )
    n, m, d = size(draws)
    m >= 1 && d >= 1 || throw(ArgumentError("there are no chains or no parameters"))
    n >= MIN_DRAWS ||
        throw(ArgumentError("each chain needs at least $MIN_DRAWS draws, but there are $n"))
    all(isfinite, draws) || throw(ArgumentError("a draw is not finite"))
    all(isfinite, gradients) || throw(ArgumentError("a gradient is not finite"))
    check_sign(draws, gradients)
    n >= FEW_DRAWS ||
        @warn "Each chain has only $n draws. The standard errors are not reliable."
    per_chain(A) = [permutedims(Matrix{Float64}(view(A, :, c, :))) for c in 1:m]
    return Chains(per_chain(draws), per_chain(gradients))
end

# The mean of (x − E x) ∂log π/∂x is −1 for a smooth density, whatever it is, so a positive
# value for most parameters means gradients of the negative log density.
function check_sign(draws, gradients)
    products = map(axes(draws, 3)) do j
        x = view(draws, :, :, j)
        return mean((x .- mean(x)) .* view(gradients, :, :, j))
    end
    median(products) <= 0 || throw(
        ArgumentError(
            "the gradients have the wrong sign: they must be those of the log density, " *
            "not of the negative log density",
        ),
    )
    return nothing
end

# One quantity to report: its draws on the scale of the model, and how that scale follows
# from one unconstrained coordinate. `coordinate` is 0 if there is no such coordinate; the
# quantity then keeps its plain quantiles.
struct Quantity{N,F}
    name::N
    coordinate::Int
    decreasing::Bool
    from_unconstrained::F
    values::Matrix{Float64}  # draws × chains
    note::String
end

# Split R-hat: every chain is cut in two, and the variance between the pieces is compared
# with that within them.
function split_rhat(values)
    n = size(values, 1) ÷ 2
    pieces = reduce(
        vcat,
        [[view(x, 1:n), view(x, (length(x) - n + 1):length(x))] for x in eachcol(values)],
    )
    within = mean(var, pieces)
    between = var(map(mean, pieces))
    return sqrt((n - 1) / n + between / within)
end

# The p-quantile of all draws together, and its standard error: that of the share of draws
# below it, by batch means, carried to the scale of the draws by the sample quantiles on both
# sides. If a chain that did not move for a while makes these two equal, they are taken
# further apart, so that the error is 0 only if all draws are equal.
function plain_quantile(values, p)
    n, m = size(values)
    x = sort!(vec(copy(values)))
    q = quantile(x, p; sorted=true)
    v = sum(max(mean_variance(indicator(c, q)), p * (1 - p) / n) for c in eachcol(values))
    s = sqrt(v) / m
    first(x) == last(x) && return (; value=q, se=0.0)
    width = s
    while true
        lo, hi = max(p - width, 0), min(p + width, 1)
        distance = quantile(x, hi; sorted=true) - quantile(x, lo; sorted=true)
        distance > 0 && return (; value=q, se=s * distance / (hi - lo))
        width *= 2
    end
end

# For one quantity, the note on it and, for each probability, the plain quantile and, if at
# least one chain is corrected, the estimate on the unconstrained scale.
function estimate_quantity(chains::Chains, quantity::Quantity, probs)
    values = quantity.values
    j = quantity.coordinate
    moves = any(!=(first(values)), values)
    plain = map(p -> plain_quantile(values, p), probs)
    note = moves ? quantity.note : "constant"
    if isempty(note)
        rhat = split_rhat(values)
        rhat <= MAX_RHAT || (note = "R-hat $(round(rhat; digits=3))")
    end
    j > 0 && moves || return (; note, plain, average=map(Returns(nothing), probs))
    fits = [halves(X, G, j) for (X, G) in zip(chains.draws, chains.gradients)]
    average = map(probs) do p
        return average_quantile(chains, fits, j, quantity.decreasing ? 1 - p : p)
    end
    return (; note, plain, average)
end

# The mean over the chains of the quantile of coordinate j, corrected in the chains where
# the rule allows it. `nothing` if no chain is corrected. The chains disagree if their
# estimates are further apart than the standard errors allow, which shows a stuck chain that
# R-hat has missed.
function average_quantile(chains, fits, j, p)
    corrected = 0
    results = map(fits, chains.draws) do H, X
        x = X[j, :]
        result = corrected_quantile(H, p, x)
        isnothing(result) && return plain_quantile(reshape(x, :, 1), p)
        corrected += 1
        return result
    end
    corrected == 0 && return nothing
    m = length(results)
    values = [r.value for r in results]
    variance = sum(r -> r.se^2, results) / m
    grid = GRID_ERROR * maximum(X -> std(view(X, j, :)), chains.draws)
    disagree = m > 1 && std(values) > MAX_SPREAD * hypot(sqrt(variance), grid)
    return (; value=mean(values), se=hypot(sqrt(variance / m), grid), corrected, disagree)
end

# The table for all quantities. The estimates are shared among the threads. The functions
# back to the scale of the model run one after the other, because they may evaluate the
# model, which need not be safe to run in parallel.
function estimate_quantities(chains::Chains, quantities, probs)
    results = Vector{Any}(undef, length(quantities))
    Threads.@threads for i in eachindex(quantities)
        results[i] = estimate_quantity(chains, quantities[i], probs)
    end
    m = length(chains.draws)
    rows = [
        table_row(quantity, p, plain, average, result.note, m) for
        (quantity, result) in zip(quantities, results) for
        (p, plain, average) in zip(probs, result.plain, result.average)
    ]
    warn_on(rows, "R-hat", "R-hat is above $MAX_RHAT")
    warn_on(rows, DISAGREE, "The chains give different quantiles")
    return QuantileTable(rows)
end

const DISAGREE = "chains disagree"

function warn_on(rows, note, problem)
    parameters = unique(r.parameter for r in rows if startswith(r.note, note))
    isempty(parameters) ||
        @warn "$problem, so the chains have not mixed, and the correction does not repair " *
            "that. Parameters: $(join(parameters, ", "))"
    return nothing
end

function table_row(quantity, prob, plain, average, note, chains)
    corrected = 0
    value, se = plain.value, plain.se
    if !isnothing(average)
        f = quantity.from_unconstrained
        corrected = average.corrected
        value = f(average.value)
        se = abs(f(average.value + average.se) - f(average.value - average.se)) / 2
        isempty(note) && average.disagree && (note = DISAGREE)
    end
    return (;
        parameter=quantity.name,
        prob,
        quantile=value,
        se,
        plain=plain.value,
        plain_se=plain.se,
        corrected,
        chains,
        note,
    )
end

function check_probs(probs)
    ps = Float64[p for p in probs]
    isempty(ps) && throw(ArgumentError("`probs` is empty"))
    all(p -> 0 < p < 1, ps) ||
        throw(ArgumentError("`probs` must lie strictly between 0 and 1"))
    return ps
end
