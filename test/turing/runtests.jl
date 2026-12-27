# Tests of the Turing extension. Run from the repository root, after
# `julia --project=test/turing -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'`:
#     julia --project=test/turing test/turing/runtests.jl

using Turing
using SquirrelMCMC
using AbstractMCMC: AbstractMCMC
using Aqua
using DynamicPPL: DynamicPPL, ParamsWithStats
using LinearAlgebra: I
using MCMCChains: MCMCChains
using Random: Random
using StableRNGs: StableRNG
using Statistics: mean, quantile
using Tables: Tables
using Test

Turing.setprogress!(false)

const EXT = Base.get_extension(SquirrelMCMC, :SquirrelMCMCDynamicPPLExt)

function draw(model, n, m; seed=1, kwargs...)
    return sample(
        StableRNG(seed), model, NUTS(), MCMCThreads(), n, m; verbose=false, kwargs...
    )
end

@testset "SquirrelMCMC Turing extension" begin
    @testset "Loading" begin
        @test EXT isa Module
        # `using Turing, SquirrelMCMC` is enough: Turing loads every trigger. Checked in a
        # fresh process, because this file imports some of them itself.
        code = """
            using Turing, SquirrelMCMC
            print(Base.get_extension(SquirrelMCMC, :SquirrelMCMCDynamicPPLExt) isa Module)
            """
        project = dirname(Base.active_project())
        cmd = `$(Base.julia_cmd()) --startup-file=no --project=$project -e $code`
        @test read(cmd, String) == "true"
    end
    include("quantiles.jl")
    include("extraction.jl")
    @testset "Ambiguities and piracy" begin
        # Aqua checks ambiguities in a fresh process that does not load the extension.
        @test isempty(Test.detect_ambiguities(SquirrelMCMC, EXT; recursive=true))
        Aqua.test_piracies(EXT; treat_as_own=[squirrel])
        Aqua.test_unbound_args(EXT)
        Aqua.test_undefined_exports(EXT)
    end
end
