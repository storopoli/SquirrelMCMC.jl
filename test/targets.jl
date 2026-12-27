# Draws from targets with known quantiles, without a sampler: autocorrelated standard normal
# variables z, transformed one by one, and then mixed by a matrix.

using LinearAlgebra, StableRNGs

# x = h(z) with its score ∂log π/∂x, and an increasing h, so that the quantiles are h(z_p).
const SHAPES = (
    normal=(z -> z, z -> -z),
    # Lighter tails than the normal.
    light=(asinh, z -> -z * sqrt(1 + z^2) + z / sqrt(1 + z^2)),
    # Lognormal: skewed, with a score that is not linear.
    skewed=(z -> exp(z / 2), z -> -(2z + 1) * exp(-z / 2)),
)

# Quantiles of the standard normal distribution.
const NORMAL_QUANTILES = Dict(
    0.001 => -3.090232306167813,
    0.05 => -1.6448536269514722,
    0.25 => -0.6744897501960817,
    0.5 => 0.0,
    0.75 => 0.6744897501960817,
    0.95 => 1.6448536269514722,
)

# One autoregressive chain of n draws in d dimensions, with stationary law N(0, I).
function autoregressive(rng, d, n; correlation=0.5)
    Z = randn(rng, d, n)
    for t in 2:n
        Z[:, t] = correlation * Z[:, t - 1] + sqrt(1 - correlation^2) * Z[:, t]
    end
    return Z
end

# d × n matrices of draws and scores, coordinate k with shape `shapes[k]`.
function independent(rng, shapes, n; kwargs...)
    Z = autoregressive(rng, length(shapes), n; kwargs...)
    X, G = similar(Z), similar(Z)
    for (k, shape) in enumerate(shapes)
        h, score = SHAPES[shape]
        X[k, :] = h.(Z[k, :])
        G[k, :] = score.(Z[k, :])
    end
    return X, G
end

# The same after the linear map x ↦ L x.
mixed(L, (X, G)) = (L * X, L' \ G)

# Independent chains as arrays of size (draws, chains, parameters).
function chains(rng, shapes, n, m; kwargs...)
    parts = [independent(rng, shapes, n; kwargs...) for _ in 1:m]
    X = permutedims(stack(first.(parts)), (2, 3, 1))
    G = permutedims(stack(last.(parts)), (2, 3, 1))
    return X, G
end

# The inputs of the comparison with the code of the paper.
function reference_cases()
    rng = StableRNG(20261227)
    shapes = (:skewed, :normal, :light)
    cases = Tuple{Int,Matrix{Float64},Matrix{Float64}}[]
    for d in (1, 2, 3, 12), n in (21, 100, 401, 1000)
        L = LowerTriangular([i == j ? 1.0 : 0.6 / (1 + i - j) for i in 1:d, j in 1:d])
        X, G = mixed(L, independent(rng, [shapes[mod1(k, 3)] for k in 1:d], n))
        push!(cases, (length(cases) + 1, X, G))
        # Noise in the gradients makes the correction partial.
        push!(cases, (length(cases) + 1, X, G .+ 0.4 .* randn(rng, d, n)))
    end
    return cases
end
const REFERENCE_PROBS = (0.001, 0.05, 0.5, 0.95)
