# Steps 1 and 4 to 7 of the method, and the rule for when to use the result, for one
# coordinate of one chain.

# Number of standard errors of the plain estimate that the corrected one may be away.
const MAX_DISTANCE = 5
# The solver moves in steps of the chain's standard deviation over this.
const STEPS_PER_SD = 20
const MAX_STEPS = 400

# Values whose mean is the corrected estimate of P(x_j ≤ q). `e` and `z` come from
# `residuals`.
function corrected_values(f::Fit, r::Reference, q, e, z)
    ζ = standardise(f, q)
    F, F̄ = interpolate(r, r.lower, ζ), interpolate(r, r.upper, ζ)
    return map(e, z) do eᵢ, zᵢ
        # The solution of the Stein equation, without differences of nearly equal numbers.
        s = zᵢ <= ζ ? interpolate(r, r.lower, zᵢ) * F̄ : interpolate(r, r.upper, zᵢ) * F
        return F - eᵢ * s / max(interpolate(r, r.density, zᵢ), 1e-280)
    end
end

standardise(f::Fit, q) = (q - f.center[f.coordinate]) / f.scale[f.coordinate]

indicator(x, q) = Float64.(x .<= q)

# F(q)(1 − F(q)) under the reference: the variance of the indicator of x_j ≤ q.
function indicator_variance(f::Fit, r::Reference, q)
    ζ = standardise(f, q)
    return interpolate(r, r.lower, ζ) * interpolate(r, r.upper, ζ)
end

batch_length(n) = max(5, isqrt(n))

function batch_means(v)
    b = batch_length(length(v))
    return [mean(view(v, ((i - 1) * b + 1):(i * b))) for i in 1:(length(v) ÷ b)]
end

# Variance of the mean of an autocorrelated series, by batch means.
function mean_variance(v)
    B = batch_means(v)
    return var(B) / length(B)
end

# Everything that one half of a chain contributes: the fit on that half, a trial fit on the
# first part of it, and the draws at which each of the two is evaluated.
struct Half
    fit::Fit
    reference::Reference
    x::Vector{Float64}
    e::Vector{Float64}
    z::Vector{Float64}
    trial::Fit
    trial_reference::Reference
    trial_x::Vector{Float64}
    trial_e::Vector{Float64}
    trial_z::Vector{Float64}
end

# Fits on the draws `fitting`, to be averaged over the draws `averaging`.
function Half(X, G, j, fitting, averaging)
    h = length(fitting) ÷ 2
    train, judge = fitting[1:h], fitting[(h + 1):end]
    config, fit = choose_and_fit(X[:, fitting], G[:, fitting], j)
    trial = fit_configuration(X[:, train], G[:, train], j, config)
    e, z = residuals(fit, X[:, averaging], G[:, averaging])
    trial_e, trial_z = residuals(trial, X[:, judge], G[:, judge])
    return Half(
        fit,
        Reference(fit),
        X[j, averaging],
        e,
        z,
        trial,
        Reference(trial),
        X[j, judge],
        trial_e,
        trial_z,
    )
end

function halves(X, G, j)
    n = size(X, 2)
    a, b = 1:(n ÷ 2), (n ÷ 2 + 1):n
    return (Half(X, G, j, a, b), Half(X, G, j, b, a))
end

# The safeguard: the weight of the correction at q, judged on draws of the fitting half that
# the trial fit has not seen. 1 if the variance is below a quarter of the plain one, and
# otherwise the weight in [0, 1] that minimises the variance of the batch means.
function weight(H::Half, q)
    plain = indicator(H.trial_x, q)
    corrected = corrected_values(H.trial, H.trial_reference, q, H.trial_e, H.trial_z)
    P, C = batch_means(plain), batch_means(corrected)
    length(P) > 1 || return 0.0
    expected =
        indicator_variance(H.trial, H.trial_reference, q) / batch_length(length(plain))
    var(C) < max(var(P), expected) / 4 && return 1.0
    δ = P .- C
    w = sum((P .- mean(P)) .* (δ .- mean(δ))) / (length(P) - 1) / var(δ)
    return isfinite(w) ? clamp(w, 0.0, 1.0) : 0.0
end

# The plain values moved by the weight `w` towards the corrected ones. With w = 0 these are
# the plain values, even if a corrected value is not a number.
function weighted_values(H::Half, q, w)
    plain = indicator(H.x, q)
    w == 0 && return plain
    return plain .- w .* (plain .- corrected_values(H.fit, H.reference, q, H.e, H.z))
end

halfmean(f, H) = (f(H[1]) + f(H[2])) / 2

function probability(H, w, q)
    return (mean(weighted_values(H[1], q, w[1])) + mean(weighted_values(H[2], q, w[2]))) / 2
end

# The plain variance has a lower bound, because it is too small, or zero, if few draws lie
# on one side of q.
function bounded_plain_variance(h::Half, q)
    bound = indicator_variance(h.fit, h.reference, q) / length(h.x)
    return max(mean_variance(indicator(h.x, q)), bound)
end

# The marginal density of x_j at q, by the fitted references of the two halves.
function marginal_density(H, q)
    return halfmean(H) do h
        ζ = standardise(h.fit, q)
        return interpolate(h.reference, h.reference.density, ζ) /
               h.fit.scale[h.fit.coordinate]
    end
end

# Solves P̂(q) = p from the plain quantile q₀, with the weights fixed at their values there.
# `NaN` if there is no solution within 20 standard deviations, and `q₀` if there is nothing
# to correct.
function solve_quantile(H, p, q₀, σ)
    q₀ + σ / STEPS_PER_SD == q₀ && return q₀
    w = map(h -> weight(h, q₀), H)
    all(iszero, w) && return q₀
    below(q) = probability(H, w, q) < p
    up = below(q₀)
    δ = up ? σ / STEPS_PER_SD : -σ / STEPS_PER_SD
    a, b = q₀, q₀ + δ
    steps = 1
    while below(b) == up
        steps += 1
        steps > MAX_STEPS && return NaN
        a = b
        b += δ
    end
    for _ in 1:40
        m = (a + b) / 2
        below(m) == up ? (a = m) : (b = m)
    end
    return (a + b) / 2
end

# The p-quantile of the draws `x` of one chain, corrected if the rule allows it: the chain
# estimates a smaller variance for the correction, and the share of the draws below the
# corrected quantile is within 5 standard errors of p. `nothing` if it does not.
function corrected_quantile(H, p, x)
    q₀ = quantile(x, p)
    w = map(h -> weight(h, q₀), H)
    plain = halfmean(h -> mean_variance(indicator(h.x, q₀)), H)
    corrected =
        (
            mean_variance(weighted_values(H[1], q₀, w[1])) +
            mean_variance(weighted_values(H[2], q₀, w[2]))
        ) / 2
    plain / corrected > 1 || return nothing
    q = solve_quantile(H, p, q₀, std(x))
    isnan(q) && return nothing
    se = sqrt(halfmean(h -> bounded_plain_variance(h, q₀), H) / 2)
    abs(mean(<=(q), x) - p) < MAX_DISTANCE * se || return nothing
    return (; value=q, se=quantile_error(H, q))
end

# Standard error of the corrected quantile q: that of the probability at q over the density.
function quantile_error(H, q)
    v = halfmean(h -> mean_variance(weighted_values(h, q, weight(h, q))), H)
    return sqrt(v / 2) / marginal_density(H, q)
end
