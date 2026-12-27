using Aqua
using DelimitedFiles
using LinearAlgebra
using SquirrelMCMC
using StableRNGs
using Statistics
using Test

include("targets.jl")

@testset "SquirrelMCMC" begin
    @testset "Aqua" begin
        Aqua.test_all(SquirrelMCMC)
    end
    @testset "$file" for file in ("paper.jl", "steps.jl", "accuracy.jl", "interface.jl")
        include(file)
    end
end
