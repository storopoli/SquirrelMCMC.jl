# Step 2 of the method: one ridge regression that fits the direction and the score of the
# reference together. Throughout, `X` and `G` are d × n matrices with the draws of one chain
# and the gradients of the log density at them, both on the unconstrained scale, and `j` is
# the coordinate whose quantiles are wanted. The constants come from the paper.

# Direction terms for each coordinate k ≠ j in the small, the middle and the large set.
const DIRECTION_SETS = (1, 3, 5)
# Functions of z_j in the small and the large set for the score of the reference.
const FUNCTION_SETS = (2, 5)
const RIDGES = (1e-6, 1e-3, 1e-1)
const FUNCTION_RIDGE = 1e-9
# The coefficient of z_j must be below this for the reference to be a density.
const MAX_SLOPE = -1e-3

struct Configuration
    directions::Int
    functions::Int
    ridge::Float64
end

struct Fit
    coordinate::Int
    directions::Int
    center::Vector{Float64}
    scale::Vector{Float64}
    # Coefficients of the direction terms, and of the functions of z_j.
    direction::Vector{Float64}
    score::Vector{Float64}
end

@inline score_functions(z) = (1.0, z, tanh(z), 1 / (1 + z^2), z / (1 + z^2))

center_and_scale(X) = (vec(mean(X; dims=2)), vec(std(X; dims=2)) .+ 1e-300)

# The regression at the draws `X`: the response t_j, the matrix of all terms with the
# direction terms first, and the standardised draws z_j. The terms of a smaller set of
# directions are the first columns of a larger one.
function design(X, G, j, directions, center, scale)
    d, n = size(X)
    p = directions * (d - 1)
    A = Matrix{Float64}(undef, n, p + maximum(FUNCTION_SETS))
    z = (view(X, j, :) .- center[j]) ./ scale[j]
    c = 0
    for k in 1:d
        k == j && continue
        c += 1
        @inbounds for i in 1:n
            t = scale[k] * G[k, i]
            A[i, c] = t
            directions >= 3 || continue
            g = 1 + t * (X[k, i] - center[k]) / scale[k]
            A[i, (d - 1) + c] = g
            A[i, 2(d - 1) + c] = t * z[i]
            directions >= 5 || continue
            A[i, 3(d - 1) + c] = g * z[i]
            A[i, 4(d - 1) + c] = t * (z[i]^2 - 1)
        end
    end
    @inbounds for i in 1:n, (k, v) in enumerate(score_functions(z[i]))
        A[i, p + k] = v
    end
    return (; response=scale[j] .* view(G, j, :), terms=A, z, ndirections=p)
end

# Columns of `design` that belong to the sets of a configuration.
function columns(D, d, directions, functions)
    return [1:(directions * (d - 1)); D.ndirections .+ (1:functions)]
end

# Ridge regression from the normal equations, with columns scaled to unit mean square. The
# first `p` columns have the penalty `ridge`. `NaN` if the equations cannot be solved; the
# correction is then not used.
function ridge_solve(gram, rhs, p, ridge, n)
    s = [gram[i, i] > 0 ? sqrt(gram[i, i] / n) : 1.0 for i in axes(gram, 1)]
    H = gram ./ (s .* s')
    for i in axes(H, 1)
        H[i, i] += n * (i <= p ? ridge : FUNCTION_RIDGE)
    end
    C = cholesky!(Symmetric(H); check=false)
    issuccess(C) || return fill(NaN, length(rhs))
    return (C \ (rhs ./ s)) ./ s
end

function build_fit(β, j, d, config, center, scale)
    p = config.directions * (d - 1)
    score = zeros(maximum(FUNCTION_SETS))
    score[1:(config.functions)] = β[(p + 1):end]
    # Without a negative slope the reference need not be a density: use the normal one.
    if score[2] >= MAX_SLOPE
        score .= 0
        score[2] = -1
    end
    return Fit(j, config.directions, center, scale, β[1:p], score)
end

# Trains every combination of the sets and the ridge on the first part of the draws, keeps
# the one with the smallest squared error on the second part, and fits it to all of them.
function choose_and_fit(X, G, j)
    d, n = size(X)
    h = n ÷ 2
    center, scale = center_and_scale(X)
    allowed = [l for l in DIRECTION_SETS if !(d == 1 && l > 1) && l * (d - 1) < h]
    D = design(X, G, j, isempty(allowed) ? 1 : maximum(allowed), center, scale)
    train, test = 1:h, (h + 1):n
    A₁, A₂ = D.terms[train, :], D.terms[test, :]
    y₁, y₂ = D.response[train], D.response[test]
    gram, rhs = A₁' * A₁, A₁' * y₁
    best = Configuration(1, 2, 1e-6)
    smallest = Inf
    prediction = similar(y₂)
    for directions in allowed, functions in FUNCTION_SETS
        c = columns(D, d, directions, functions)
        p = directions * (d - 1)
        for ridge in RIDGES
            β = ridge_solve(gram[c, c], rhs[c], p, ridge, h)
            mul!(prediction, view(A₂, :, c), β)
            loss = mean(abs2, y₂ .- prediction)
            if loss < smallest && β[p + 2] < MAX_SLOPE
                smallest = loss
                best = Configuration(directions, functions, ridge)
            end
        end
    end
    c = columns(D, d, best.directions, best.functions)
    β = ridge_solve(
        gram[c, c] .+ view(A₂, :, c)' * view(A₂, :, c),
        rhs[c] .+ view(A₂, :, c)' * y₂,
        best.directions * (d - 1),
        best.ridge,
        n,
    )
    return best, build_fit(β, j, d, best, center, scale)
end

# Fits a given configuration to the draws.
function fit_configuration(X, G, j, config)
    d, n = size(X)
    center, scale = center_and_scale(X)
    D = design(X, G, j, config.directions, center, scale)
    c = columns(D, d, config.directions, config.functions)
    A = D.terms[:, c]
    β = ridge_solve(A' * A, A' * D.response, config.directions * (d - 1), config.ridge, n)
    return build_fit(β, j, d, config, center, scale)
end

# The bracket u⋅s + div u − r(x_j) of the identity at each draw, and the standardised x_j.
function residuals(f::Fit, X, G)
    D = design(X, G, f.coordinate, f.directions, f.center, f.scale)
    return D.response .- D.terms * [f.direction; f.score], D.z
end
