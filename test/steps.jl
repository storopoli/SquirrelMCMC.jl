const S = SquirrelMCMC

@testset "the reference is a distribution" begin
    # A score with a negative slope and all five functions.
    f = S.Fit(1, 1, [0.0], [1.0], Float64[], [0.3, -1.2, 0.5, 0.4, -0.3])
    r = S.Reference(f)
    @test all(>=(0), r.density)
    @test issorted(r.lower)
    @test issorted(r.upper; rev=true)
    @test r.lower .+ r.upper ≈ ones(length(r.lower))
    # The score −z is the standard normal distribution.
    normal = S.Reference(S.Fit(1, 1, [0.0], [1.0], Float64[], [0.0, -1.0, 0.0, 0.0, 0.0]))
    for (p, z) in NORMAL_QUANTILES
        @test S.interpolate(normal, normal.lower, z) ≈ p atol = S.GRID_ERROR
        @test S.interpolate(normal, normal.upper, -z) ≈ p atol = S.GRID_ERROR
    end
    # Points beyond the grid move to its ends.
    @test S.interpolate(normal, normal.lower, -1e3) == 0
    @test S.interpolate(normal, normal.lower, 1e3) == 1
end

@testset "the normal reference if the fitted slope is not negative" begin
    config = S.Configuration(1, 2, 1e-6)
    f = S.build_fit([0.2, 0.7, 0.1], 1, 2, config, zeros(2), ones(2))
    @test f.score == [0, -1, 0, 0, 0]
    @test f.direction == [0.2]
end

@testset "the fit recovers a normal posterior exactly" begin
    L = LowerTriangular([1.0 0 0; 0.5 1 0; 0.3 -0.8 1])
    X, G = mixed(L, independent(StableRNG(1), (:normal, :normal, :normal), 400))
    for j in 1:3
        _, f = S.choose_and_fit(X, G, j)
        e, _ = S.residuals(f, X, G)
        @test maximum(abs, e) < 1e-3
    end
end

@testset "a smaller design is part of a larger one" begin
    X, G = independent(StableRNG(2), (:normal, :skewed, :light), 50)
    m, s = S.center_and_scale(X)
    large = S.design(X, G, 2, 5, m, s)
    for l in (1, 3)
        small = S.design(X, G, 2, l, m, s)
        for b in (2, 5)
            @test small.terms[:, S.columns(small, 3, l, b)] ==
                large.terms[:, S.columns(large, 3, l, b)]
        end
    end
end

@testset "the fit does not see the draws it is averaged over" begin
    X, G = independent(StableRNG(3), (:skewed, :normal), 200)
    H = S.halves(X, G, 1)
    # Other draws in the second half: the fit on the first half stays.
    Y, F = copy(X), copy(G)
    Y[:, 101:200], F[:, 101:200] = independent(StableRNG(4), (:skewed, :normal), 100)
    K = S.halves(Y, F, 1)
    @test H[1].fit.score == K[1].fit.score
    @test H[1].fit.direction == K[1].fit.direction
    @test H[1].x == X[1, 101:200]
    @test H[2].fit.score != K[2].fit.score
end

@testset "a correction that is not a number is not used" begin
    X, G = independent(StableRNG(5), (:normal, :normal), 200)
    H = S.halves(X, G, 1)[1]
    broken = S.Half(
        H.fit,
        H.reference,
        H.x,
        fill(NaN, 100),
        H.z,
        H.trial,
        H.trial_reference,
        H.trial_x,
        fill(NaN, 50),
        H.trial_z,
    )
    @test S.weight(H, 0.0) > 0
    @test S.weight(broken, 0.0) == 0
    @test S.weighted_values(broken, 0.0, 0.0) == S.indicator(H.x, 0.0)
    @test isnothing(S.corrected_quantile((broken, broken), 0.5, X[1, :]))
end

@testset "batch means" begin
    @test S.batch_length(1000) == 31
    @test S.batch_length(20) == 5
    v = randn(StableRNG(6), 10_000)
    @test S.mean_variance(v) ≈ 1e-4 rtol = 0.3
    # An autoregressive chain with correlation 0.5 has three times the variance.
    x = autoregressive(StableRNG(7), 1, 40_000)[1, :]
    @test S.mean_variance(x) ≈ 3 / 40_000 rtol = 0.3
end

@testset "split R-hat" begin
    x = randn(StableRNG(8), 1000, 4)
    @test S.split_rhat(x) ≈ 1 atol = 0.01
    @test S.split_rhat(x .+ [0 0 0 1]) > 1.05
    # A trend within the chains counts too.
    @test S.split_rhat(x .+ range(0, 2; length=1000)) > 1.05
end
