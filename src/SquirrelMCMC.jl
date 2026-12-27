"""
    SquirrelMCMC

Corrected posterior quantiles and credible intervals from the gradients of the log density
at the draws, by the SQUIRREL method: score-corrected quantiles and intervals by reusing
recorded log-density gradients.

The one function is [`squirrel`](@ref). It takes draws and gradients, or, with Turing
loaded, a model and the chain sampled from it, and returns a [`QuantileTable`](@ref).
"""
module SquirrelMCMC

using LinearAlgebra: Symmetric, cholesky!, issuccess, mul!
using Statistics: mean, median, quantile, std, var

export squirrel, QuantileTable

include("fit.jl")
include("reference.jl")
include("correction.jl")
include("chains.jl")
include("table.jl")
include("squirrel.jl")

end
