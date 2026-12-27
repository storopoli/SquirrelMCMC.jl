# The package must give the numbers of the programs behind the paper.

@testset "same quantiles as the code of the paper" begin
    expected = readdlm(joinpath(@__DIR__, "fixtures", "paper.tsv"), '\t', Float64)
    row = 0
    corrected = 0
    for (id, X, G) in reference_cases(), j in unique((1, size(X, 1)))
        H = SquirrelMCMC.halves(X, G, j)
        for p in REFERENCE_PROBS
            row += 1
            @test expected[row, 1:3] == [id, j, p]
            result = SquirrelMCMC.corrected_quantile(H, p, X[j, :])
            q, se = expected[row, 4:5]
            @test isnothing(result) == isnan(se)
            if isnothing(result)
                @test quantile(X[j, :], p) ≈ q
            else
                corrected += 1
                @test result.value ≈ q atol = 1e-6 * std(X[j, :])
                @test result.se ≈ se rtol = 1e-4
            end
        end
    end
    @test row == size(expected, 1)
    # Both outcomes of the rule occur.
    @test row / 4 < corrected < row
end
