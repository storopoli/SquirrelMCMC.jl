# Estimates against exact quantiles. An estimate may be 5 standard errors away, and the
# standard error itself has an upper bound, so that a large one cannot hide an error.

exact(shape, p) = SHAPES[shape][1](NORMAL_QUANTILES[p])

@testset "known quantiles" begin
    shapes = (:normal, :light, :skewed)
    X, G = chains(StableRNG(11), shapes, 1000, 4)
    probs = (0.05, 0.25, 0.5, 0.95)
    for r in squirrel(X, G; probs)
        q = exact(shapes[r.parameter], r.prob)
        @test abs(r.quantile - q) <= 5 * r.se
        @test abs(r.plain - q) <= 5 * r.plain_se
        @test r.corrected == 4
        @test r.se < r.plain_se
        @test r.parameter > 1 || r.se < r.plain_se / 50
        @test isempty(r.note)
    end
end

@testset "known quantiles with correlated parameters" begin
    L = [1.0 0 0 0; 0.9 0.4 0 0; -0.5 0.3 1 0; 0.2 0.2 0.2 2]
    X, G = chains(StableRNG(12), (:normal, :normal, :normal, :normal), 1000, 2)
    Y, F = similar(X), similar(G)
    for c in 1:2
        y, f = mixed(L, (permutedims(X[:, c, :]), permutedims(G[:, c, :])))
        Y[:, c, :], F[:, c, :] = permutedims(y), permutedims(f)
    end
    for r in squirrel(Y, F)
        q = norm(L[r.parameter, :]) * NORMAL_QUANTILES[r.prob]
        @test abs(r.quantile - q) <= 5 * r.se
        @test r.se < r.plain_se / 50
    end
end

@testset "the standard errors describe the errors" begin
    z = Float64[]
    for seed in 1:60
        X, G = chains(StableRNG(1000 + seed), (:skewed, :light), 500, 1)
        for r in squirrel(X, G; probs=(0.05, 0.5))
            push!(z, (r.quantile - exact((:skewed, :light)[r.parameter], r.prob)) / r.se)
        end
    end
    @test abs(mean(z)) < 0.4
    @test 0.6 < sqrt(mean(abs2, z)) < 1.6
end

@testset "useless gradients leave the plain quantiles" begin
    # The gradients of an independent chain: right law, but unrelated to the draws. The
    # estimate must stay close to the plain one.
    X, _ = chains(StableRNG(13), (:normal, :normal), 1000, 4)
    _, G = chains(StableRNG(14), (:normal, :normal), 1000, 4)
    G .-= 0.05 .* X  # keep the sign check quiet
    for r in squirrel(X, G)
        @test abs(r.quantile - NORMAL_QUANTILES[r.prob]) <= 5 * r.plain_se
        @test r.se > r.plain_se / 3
    end
end
