using Documenter
using SquirrelMCMC

makedocs(;
    modules=[SquirrelMCMC],
    sitename="SquirrelMCMC.jl",
    authors="Jose Storopoli",
    format=Documenter.HTML(;
        canonical="https://storopoli.github.io/SquirrelMCMC.jl", edit_link="main"
    ),
    pages=[
        "Home" => "index.md",
        "Turing models" => "turing.md",
        "Method" => "method.md",
        "Limits" => "limits.md",
        "API" => "api.md",
    ],
    checkdocs=:exports,
)

deploydocs(; repo="github.com/storopoli/SquirrelMCMC.jl", devbranch="main")
