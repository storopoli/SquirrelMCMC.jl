# AGENTS.md

Instructions for coding agents working in this repository.

## What this is

A Julia package for SQUIRREL: posterior quantiles corrected with the gradients of the log
density at the draws. `squirrel(draws, gradients)` is the method on arrays, and
`squirrel(model, chain)` applies it to a Turing model.

Read `docs/src/method.md` and `docs/src/limits.md` before changing numerical code.

- `src/fit.jl`, `src/reference.jl`, `src/correction.jl`: the method of the paper for one
  coordinate of one chain.
- `src/chains.jl`: checks, several chains, the plain quantiles, one row for each quantile.
- `src/squirrel.jl`, `src/table.jl`: the function for arrays, and its result.
- `ext/SquirrelMCMCDynamicPPLExt.jl`: everything that knows Turing.

## Commands

Run from the repository root.

- Core tests: `julia --project -e 'using Pkg; Pkg.test()'`
- Turing tests, once per clone: `julia --project=test/turing -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'`
- Turing tests: `julia --threads=2 --project=test/turing test/turing/runtests.jl`
- Format: `julia -e 'using JuliaFormatter; format(".")'`, with JuliaFormatter 2 in the
  default environment. CI uses JuliaFormatter 2.
- Docs, once per clone: `julia --project=docs -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'`
- Docs: `julia --project=docs docs/make.jl`

On newer Julia versions (seen on 1.13.5), `Pkg.develop(path=...)` writes a `[sources]`
section into the environment's `Project.toml`. Do not commit it.

If a command here does not match the repository, fix this file in the same pull request.

## Hard constraints

- The constants and the steps of the method come from the paper. Do not tune, simplify or
  extend them, even if a test or an example would look better. A change of the method
  starts in the paper and its benchmark, and needs the owner's approval.
- `test/paper.jl` compares the package with the programs of the paper. If it fails, the
  package is wrong. Do not regenerate `test/fixtures/paper.tsv` to make it pass. The script
  `test/fixtures/generate.jl` needs a clone of the repository squirrel-benchmarks.
- Nothing in `src/` may load Turing, DynamicPPL or a package for chains. All Turing support
  lives in `ext/`. The core depends on standard libraries only.
- The extension reads chains through `ParamsWithStats`, so that it works with every type of
  chain that DynamicPPL knows. Do not add a trigger for one type of chain.
- Julia floor is 1.10. Do not use `[sources]`, workspaces or the `public` keyword.
- Do not add, remove or loosen a dependency without the owner's approval.
- Every dependency, weak dependency and test dependency has an upper-bounded `[compat]`
  entry.

## Numerics

- The correction is optional. If a fit, a weight or a quantile is not finite, keep the plain
  quantile. Never return a plausible number from a degenerate input.
- The draws that a fit has seen are never averaged with that fit.
- The gradients are those of the log density, not of the potential energy, which has the
  opposite sign.

## Tests

- Stochastic tests use `StableRNGs`. No hard-coded values from a random stream, except in
  the comparison with the paper.
- Accuracy assertions have the form `abs(estimate - exact) <= 5 * se`, plus an upper bound
  on `se`, so that an inflated error cannot make a test pass.
- Do not test only with normal targets. The method is exact for them.
- Each warning and each error has a test in which it fires, and each warning one in which it
  stays quiet.
- Turing tests sample with `MCMCThreads`. With Turing 0.49 and Julia 1.13, `MCMCSerial` and
  some models, such as one with `filldist(Exponential(1), 2)`, compile without end.
- `Aqua.test_all` must pass.

## Style

- JuliaFormatter, Blue style. CI checks formatting.
- Every exported name has a docstring. Documenter runs with `checkdocs = :exports`.
- README and docs prose is plain and short. No marketing language.
- State the limits of the method wherever its gains are stated.

## Git and pull requests

- One branch and one pull request per change. Do not push to `main`.
- Commit subjects are imperative and under 72 characters.
- Do not create tags or releases unless the owner asks. After a version is registered,
  TagBot creates them.
- Do not post the Registrator comment. The owner does that.
- Use the authenticated `gh` CLI for GitHub operations.
