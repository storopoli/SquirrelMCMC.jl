# Step 3 of the method: the reference density and its distribution function, from the fitted
# score, on a grid in standardised units.

const GRID_END = 12.0
const GRID_POINTS = 2401
# Error of a quantile from the grid, in standard deviations: half the squared step. It is
# the same in all chains, so more draws do not reduce it. It only shows if the correction
# removes nearly all of the Monte Carlo error, as for a normal posterior.
const GRID_ERROR = (2GRID_END / (GRID_POINTS - 1))^2 / 2

struct Reference
    step::Float64
    density::Vector{Float64}
    lower::Vector{Float64}  # F
    upper::Vector{Float64}  # 1 − F, integrated from the right to keep its precision
end

function Reference(f::Fit)
    n = GRID_POINTS
    h = 2GRID_END / (n - 1)
    r = [sum(f.score .* score_functions(-GRID_END + (i - 1) * h)) for i in 1:n]
    logdensity = zeros(n)
    for i in 2:n
        logdensity[i] = logdensity[i - 1] + h * (r[i - 1] + r[i]) / 2
    end
    ρ = exp.(logdensity .- maximum(logdensity))
    lower, upper = zeros(n), zeros(n)
    for i in 2:n
        lower[i] = lower[i - 1] + h * (ρ[i - 1] + ρ[i]) / 2
    end
    for i in (n - 1):-1:1
        upper[i] = upper[i + 1] + h * (ρ[i] + ρ[i + 1]) / 2
    end
    total = lower[end]
    return Reference(h, ρ ./ total, lower ./ total, upper ./ total)
end

# Linear interpolation of `values` on the grid. Points outside move to its nearer end.
@inline function interpolate(r::Reference, values, z)
    t = (clamp(z, -GRID_END, GRID_END) + GRID_END) / r.step
    k = clamp(floor(Int, t) + 1, 1, length(values) - 1)
    w = t - (k - 1)
    return @inbounds (1 - w) * values[k] + w * values[k + 1]
end
