# Writes paper.tsv with the programs of the paper, from a clone of the repository
# squirrel-benchmarks: julia --project=test test/fixtures/generate.jl <clone>
# Columns: case, coordinate, probability, quantile, standard error (NaN if the rule keeps the
# plain quantile).
include(joinpath(@__DIR__, "..", "targets.jl"))
include(joinpath(abspath(ARGS[1]), "estimator", "invert.jl"))

function standard_error(H, q)
    density = mean(H) do o
        ζ = (q - o.f.m[o.f.j]) / o.f.σ[o.f.j]
        return Est.at(o.r, o.r.ρ, ζ) / o.f.σ[o.f.j]
    end
    return compare(H, q).se_corrected / density
end

open(joinpath(@__DIR__, "paper.tsv"), "w") do io
    for (id, X, G) in reference_cases(), j in unique((1, size(X, 1))), p in REFERENCE_PROBS
        H = halves(X, G, j)
        q = squirrel(H, p, X[j, :])
        se = q == quantile(X[j, :], p) ? NaN : standard_error(H, q)
        println(io, join((id, j, p, q, se), '\t'))
    end
end
