# Quantiles of chains from NUTS.

@model function gaussian(y)
    μ ~ Normal(0, 2)
    return y ~ filldist(Normal(μ, 1), length(y))
end

@model function counts(y)
    λ ~ Gamma(2, 1)
    for i in eachindex(y)
        y[i] ~ Poisson(λ)
    end
end

@testset "known posteriors" begin
    y = [0.3, 1.2, -0.4, 2.0, 0.9]
    s² = 1 / (1 / 4 + length(y))
    k = [3, 1, 4, 1, 5]
    for (model, posterior) in (
        (gaussian(y), Normal(s² * sum(y), sqrt(s²))),
        (counts(k), Gamma(2 + sum(k), 1 / (1 + length(k)))),
    )
        chain = draw(model, 1000, 4)
        for r in squirrel(model, chain; probs=(0.05, 0.25, 0.5, 0.95))
            q = quantile(posterior, r.prob)
            @test abs(r.quantile - q) <= 5 * r.se
            @test abs(r.plain - q) <= 5 * r.plain_se
            @test r.corrected == 4
            @test r.se < r.plain_se / 3
        end
    end
end

# Models with every kind of parameter, and quantities computed from the parameters. They are
# two because the time to compile a model grows fast with its number of variables.
@model function scalars(y)
    μ ~ Normal(0, 5)
    σ ~ truncated(Normal(0, 2); lower=0)
    p ~ Beta(2, 3)
    negative ~ truncated(Normal(0, 1); upper=0)
    bound ~ Exponential(1)
    below ~ Uniform(0, bound)
    variance := σ^2
    opposite := -μ
    total := μ + p
    fixed := 3.0
    return y ~ MvNormal(fill(μ, length(y)), σ^2 * I)
end

@model function arrays(y, group)
    β ~ MvNormal(zeros(3), I)
    scale ~ filldist(Exponential(1), 2)
    weights ~ Dirichlet(3, 2.0)
    Ω ~ LKJCholesky(3, 2.0)
    return y ~ MvNormal(β[group], I)
end

rows(table, name) = [r for r in table if startswith(string(r.parameter), name)]

function is_corrected(rows)
    return sum(r -> r.corrected, rows) > 0 &&
           all(r -> r.note == "" || startswith(r.note, "R-hat"), rows)
end

function is_plain(rows, note)
    return !isempty(rows) &&
           all(r -> r.quantile == r.plain && r.corrected == 0 && r.note == note, rows)
end

@testset "scalar parameters" begin
    model = scalars(1 .+ randn(StableRNG(5), 30))
    chain = draw(model, 500, 2)
    table = squirrel(model, chain)
    for name in ("μ", "σ", "p", "negative", "bound", "variance", "opposite")
        @test length(rows(table, name)) == 3
        @test is_corrected(rows(table, name))
    end
    @test is_plain(rows(table, "below"), "not a function of one coordinate")
    @test is_plain(rows(table, "total"), "not a function of one coordinate")
    @test is_plain(rows(table, "fixed"), "constant")
    # Functions of a parameter have the quantiles that follow from it.
    for (a, b) in zip(rows(table, "σ"), rows(table, "variance"))
        @test a.quantile^2 ≈ b.quantile rtol = 1e-6
    end
    for (a, b) in zip(rows(table, "μ"), reverse(rows(table, "opposite")))
        @test a.quantile ≈ -b.quantile atol = 1e-6
        @test a.se ≈ b.se rtol = 1e-6
    end
end

@testset "arrays of parameters" begin
    group = repeat(1:3, 10)
    model = arrays(0.5 .* group .+ randn(StableRNG(6), 30), group)
    chain = draw(model, 500, 2)
    table = squirrel(model, chain)
    for name in ("β[1]", "β[3]", "scale[2]")
        @test length(rows(table, name)) == 3
        @test is_corrected(rows(table, name))
    end
    @test length(rows(table, "weights")) == 9
    @test is_plain(rows(table, "weights"), "not a function of one coordinate")
    @test is_plain(rows(table, "Ω.L[2, 1]"), "not a function of one coordinate")
    @test is_plain(rows(table, "Ω.L[1, 1]"), "constant")
    # Some of the variables only, in the same way.
    @test squirrel(model, chain, @varname(β[2])) == rows(table, "β[2]")
    @test squirrel(model, chain, [@varname(scale), @varname(β)]) ==
        [rows(table, "β"); rows(table, "scale")]
    @test_throws "no variable `γ`" squirrel(model, chain, @varname(γ))
    # The result is a table.
    @test Tables.istable(table)
    @test Tables.columntable(table).quantile == [r.quantile for r in table]
end

@testset "variables filled in a loop" begin
    @model function schools(y, s)
        μ ~ Normal(0, 5)
        τ ~ truncated(Cauchy(0, 5); lower=0)
        θ = Vector{Real}(undef, length(y))
        for i in eachindex(y)
            θ[i] ~ Normal(μ, τ)
            y[i] ~ Normal(θ[i], s[i])
        end
    end
    y = [28.0, 8, -3, 7, -1, 1, 18, 12]
    model = schools(y, [15.0, 10, 16, 11, 9, 11, 10, 18])
    table = squirrel(model, draw(model, 500, 2), @varname(θ))
    @test length(table) == 24
    @test sum(r -> r.corrected, table) > 24
end
