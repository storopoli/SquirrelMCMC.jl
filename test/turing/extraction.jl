# From a chain to the draws and gradients on the unconstrained scale.

@model function regression(x, y)
    α ~ Normal(0, 5)
    β ~ Normal(0, 5)
    σ ~ truncated(Normal(0, 2); lower=0)
    return y ~ MvNormal(α .+ β .* x, σ^2 * I)
end

const X_DATA = randn(StableRNG(1), 40)
const Y_DATA = 1 .+ 2 .* X_DATA .+ randn(StableRNG(2), 40)
const REGRESSION = regression(X_DATA, Y_DATA)
const CHAIN = draw(REGRESSION, 200, 2)

@testset "the gradients are those of the sampler" begin
    kept = [NamedTuple[] for _ in 1:2]
    function keep(rng, model, sampler, transition, state, i; chain_number=1, kwargs...)
        push!(kept[chain_number], (; x=copy(state.z.θ), g=-state.z.ℓπ.gradient))
        return nothing
    end
    chain = draw(REGRESSION, 200, 2; callback=keep)
    draws = EXT.read_draws(REGRESSION, chain)
    ldf = EXT.log_density(REGRESSION, first(draws), AutoForwardDiff())
    X, G = EXT.unconstrained(ldf, draws)
    @test size(X) == size(G) == (200, 2, 3)
    for c in 1:2, i in 1:200
        @test X[i, c, :] ≈ kept[c][i].x rtol = 1e-10
        @test G[i, c, :] ≈ kept[c][i].g rtol = 1e-10
    end
end

@testset "types of chains" begin
    table = squirrel(REGRESSION, CHAIN)
    same(t) = all(
        ((a, b),) ->
            string(a.parameter) == string(b.parameter) &&
            isapprox(a.quantile, b.quantile; rtol=1e-8) &&
            isapprox(a.se, b.se; rtol=1e-6),
        zip(t, table),
    )
    mcmcchain = draw(REGRESSION, 200, 2; chain_type=MCMCChains.Chains)
    @test same(squirrel(REGRESSION, mcmcchain))
    # What Turing 0.50 returns.
    samples = Matrix(AbstractMCMC.to_samples(ParamsWithStats, CHAIN, REGRESSION))
    @test same(squirrel(REGRESSION, AbstractMCMC.SamplingOutput(samples)))
    # Draws without statistics.
    params = [s.params for s in samples]
    @test same(squirrel(REGRESSION, AbstractMCMC.SamplingOutput(params)))
    # One chain, sampled without `MCMCThreads`.
    single = sample(StableRNG(1), REGRESSION, NUTS(), 200; verbose=false)
    @test all(r -> r.chains == 1, squirrel(REGRESSION, single))
end

@testset "the random numbers of the session are left alone" begin
    Random.seed!(1)
    a = rand()
    Random.seed!(1)
    squirrel(REGRESSION, CHAIN)
    @test rand() == a
end

@testset "wrong input" begin
    other = regression(X_DATA, reverse(Y_DATA))
    @test_throws "differs from the one stored" squirrel(other, CHAIN)
    @test_throws "cannot be evaluated" squirrel(gaussian(Y_DATA), CHAIN)
    @test_throws "cannot read the draws" squirrel(REGRESSION, randn(10, 3))
    unnamed = AbstractMCMC.SamplingOutput(randn(10, 3))
    @test_throws "without the names" squirrel(REGRESSION, unnamed)
    @test_throws "`probs`" squirrel(REGRESSION, CHAIN; probs=2)

    @model function mixture(y)
        k ~ Categorical([0.3, 0.7])
        μ ~ Normal(0, 1)
        return y ~ Normal(μ + k, 1)
    end
    model = mixture(1.0)
    chain = sample(StableRNG(1), model, MH(), 50; verbose=false)
    @test_throws "discrete parameters (k)" squirrel(model, chain)
end

@testset "a model with tilde statements in threads" begin
    @model function threaded(y)
        μ ~ Normal(0, 2)
        Threads.@threads for i in eachindex(y)
            y[i] ~ Normal(μ, 1)
        end
    end
    y = [0.3, 1.2, -0.4, 2.0, 0.9]
    plain = gaussian(y)
    chain = draw(plain, 200, 1)
    a = squirrel(setthreadsafe(threaded(y), true), chain)
    @test [r.quantile for r in a] ≈ [r.quantile for r in squirrel(plain, chain)]
end
