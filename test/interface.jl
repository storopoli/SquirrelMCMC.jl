@testset "arrays and names" begin
    X, G = chains(StableRNG(21), (:normal, :skewed), 400, 2)
    t = squirrel(X, G)
    @test t isa QuantileTable
    @test t isa AbstractVector{<:NamedTuple}
    @test length(t) == 6
    @test [r.parameter for r in t] == [1, 1, 1, 2, 2, 2]
    @test [r.prob for r in t] == repeat([0.05, 0.5, 0.95], 2)
    @test all(r -> r.chains == 2, t)
    @test isconcretetype(eltype(t))
    @test [r.parameter for r in squirrel(X, G; probs=0.5, names=["a", "b"])] == ["a", "b"]
    # A matrix is one chain.
    @test squirrel(X[:, 1, :], G[:, 1, :]) == squirrel(X[:, 1:1, :], G[:, 1:1, :])
    # Other number types.
    single = squirrel(Float32.(X), Float32.(G))
    @test all(k -> isapprox(single[k].quantile, t[k].quantile; atol=1e-3), 1:6)
    # The arguments are not changed, and the result does not depend on the threads.
    X₀, G₀ = copy(X), copy(G)
    @test squirrel(X, G) == t
    @test X == X₀ && G == G₀
end

@testset "a change of units changes only the units" begin
    X, G = chains(StableRNG(22), (:normal, :skewed), 400, 2)
    a, b = 3.0, 100.0
    for (r, s) in zip(squirrel(X, G), squirrel(a .+ b .* X, G ./ b))
        @test s.quantile ≈ a + b * r.quantile atol = 1e-6 * b
        @test s.se ≈ b * r.se rtol = 1e-3
        @test s.plain ≈ a + b * r.plain
    end
end

@testset "decreasing functions of a coordinate" begin
    X, G = chains(StableRNG(23), (:skewed, :normal), 400, 2)
    c = SquirrelMCMC.Chains(X, G)
    up = SquirrelMCMC.Quantity("x", 1, false, identity, X[:, :, 1], "")
    down = SquirrelMCMC.Quantity("-x", 1, true, x -> -x, -X[:, :, 1], "")
    t = SquirrelMCMC.estimate_quantities(c, [up, down], [0.05, 0.95])
    @test t[3].quantile ≈ -t[2].quantile
    @test t[4].quantile ≈ -t[1].quantile
    @test t[3].plain ≈ -t[2].plain
    @test t[3].se ≈ t[2].se
end

@testset "wrong input" begin
    X, G = chains(StableRNG(24), (:normal, :skewed), 300, 2)
    @test_throws DimensionMismatch squirrel(X, G[:, :, 1:1])
    @test_throws DimensionMismatch squirrel(X[:, 1, :], G[1:10, 1, :])
    @test_throws DimensionMismatch squirrel(X, G; names=["a"])
    @test_throws "at least 20 draws" squirrel(X[1:19, :, :], G[1:19, :, :])
    @test_throws "wrong sign" squirrel(X, -G)
    @test_throws "no parameters" squirrel(X[:, :, 1:0], G[:, :, 1:0])
    for bad in (NaN, Inf)
        Y = copy(X)
        Y[5] = bad
        @test_throws "a draw is not finite" squirrel(Y, G)
        @test_throws "a gradient is not finite" squirrel(X, Y)
    end
    @test_throws "`probs`" squirrel(X, G; probs=[0.5, 1.0])
    @test_throws "`probs`" squirrel(X, G; probs=0)
    @test_throws "`probs`" squirrel(X, G; probs=Float64[])
end

@testset "warnings" begin
    X, G = chains(StableRNG(25), (:normal, :skewed), 300, 2)
    @test_logs squirrel(X, G)
    @test_logs (:warn, r"only 100 draws") match_mode = :any squirrel(
        X[1:100, :, :], G[1:100, :, :]
    )
    # The chains are in different places for the second parameter only.
    Y = copy(X)
    Y[:, 2, 2] .+= 2
    t = @test_logs (:warn, r"Parameters: 2") squirrel(Y, G)
    @test all(r -> isempty(r.note) == (r.parameter == 1), t)
    @test startswith(t[4].note, "R-hat")
end

@testset "chains that disagree although R-hat is small" begin
    # One of eight chains is off by half a standard deviation in all its draws.
    X, G = chains(StableRNG(29), (:normal, :skewed), 1000, 8)
    @test_logs squirrel(X, G)
    X[:, 3, 1] .+= 0.5
    t = @test_logs (:warn, r"different quantiles.*Parameters: 1$") squirrel(X, G)
    @test all(r -> r.note == (r.parameter == 1 ? "chains disagree" : ""), t)
end

@testset "a parameter that never moves" begin
    X, G = chains(StableRNG(26), (:normal, :skewed), 300, 2)
    X[:, :, 2] .= 0.1
    t = squirrel(X, G)
    @test all(r -> r.corrected == 2, t[1:3])
    for r in t[4:6]
        @test r.quantile == r.plain ≈ 0.1
        @test r.se == 0
        @test r.corrected == 0
        @test r.note == "constant"
    end
    # One stuck chain keeps its plain quantile.
    X, G = chains(StableRNG(26), (:normal, :skewed), 300, 2)
    X[:, 2, 1] .= 3.0
    t = @test_logs (:warn, r"R-hat") match_mode = :any squirrel(X, G; probs=0.5)
    @test t[1].corrected <= 1
    @test isfinite(t[1].quantile)
end

@testset "a chain that is stuck for a while" begin
    x = randn(StableRNG(28), 1000, 4)
    x[301:900, 2] .= 0.0
    # The draws equal to 0 are 15% of all, more than two standard errors.
    plain = SquirrelMCMC.plain_quantile(x, 0.5)
    @test plain.value == 0
    @test 0.01 < plain.se < 0.5
    @test SquirrelMCMC.plain_quantile(ones(100, 2), 0.5) == (; value=1.0, se=0.0)
end

@testset "the smallest chains" begin
    X, G = chains(StableRNG(27), (:normal, :skewed, :light), 20, 1)
    t = @test_logs (:warn,) match_mode = :any squirrel(X, G)
    @test all(r -> isfinite(r.quantile) && isfinite(r.se) && r.se > 0, t)
end

@testset "printing" begin
    row(; quantile, se, note="") = (;
        parameter="β[1]",
        prob=0.05,
        quantile,
        se,
        plain=1.0,
        plain_se=0.1,
        corrected=3,
        chains=4,
        note,
    )
    text(t; kwargs...) = sprint(show, MIME("text/plain"), t; kwargs...)
    t = QuantileTable([row(; quantile=-1.23456, se=0.0123)])
    @test text(t) == """
        QuantileTable with 1 row
          parameter  prob  quantile     se  plain  plain se  corrected
          β[1]       0.05    -1.235  0.012   1.00      0.10        3/4"""
    @test occursin(
        "note", text(QuantileTable([row(; quantile=1.0, se=0.1, note="constant")]))
    )
    long = QuantileTable([row(; quantile=1.0, se=0.1) for _ in 1:50])
    limited = text(long; context=(:limit => true, :displaysize => (20, 80)))
    @test endswith(limited, "(36 more rows)")
    @test count('\n', text(long)) == 51
    @test SquirrelMCMC.show_estimate(-0.001, 0.02) == ("-0.001", "0.020")
    @test SquirrelMCMC.show_estimate(123456.7, 250.0) == ("123457.0", "250.0")
    @test SquirrelMCMC.show_estimate(9.9999, 0.01) == ("10.000", "0.010")
    @test SquirrelMCMC.show_estimate(1.0, 0.0) == ("1.0", "0.0")
end
