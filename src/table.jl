"""
    QuantileTable

The result of [`squirrel`](@ref): a vector with one row, a `NamedTuple`, for each parameter
and probability. It is also a table for every package that uses Tables.jl, for example
`DataFrame(table)`. The fields of a row are

  - `parameter`: the name of the parameter;
  - `prob`: the probability of the quantile;
  - `quantile`: the estimate, corrected if at least one chain allowed it;
  - `se`: its Monte Carlo standard error;
  - `plain`: the sample quantile of all draws, without a correction;
  - `plain_se`: the Monte Carlo standard error of `plain`;
  - `corrected`: the number of chains whose quantile was corrected;
  - `chains`: the number of chains;
  - `note`: empty, or why the parameter was not corrected, or a warning on it.
"""
struct QuantileTable{R<:NamedTuple} <: AbstractVector{R}
    rows::Vector{R}
end

Base.size(t::QuantileTable) = size(t.rows)
Base.@propagate_inbounds Base.getindex(t::QuantileTable, i::Int) = t.rows[i]
Base.IndexStyle(::Type{<:QuantileTable}) = IndexLinear()

# An estimate rounded to the second digit of its standard error, and that error.
function show_estimate(x, se)
    isfinite(x) && isfinite(se) && se > 0 || return (string(x), string(se))
    digits = 1 - floor(Int, log10(se))
    if !(0 <= digits <= 12)
        return (string(round(x; sigdigits=6)), string(round(se; sigdigits=2)))
    end
    return (fixed(x, digits), fixed(se, digits))
end

# `x` with exactly `digits` decimals.
function fixed(x, digits)
    abs(x) < 1e15 || return string(x)
    n = round(BigInt, big(abs(x)) * big(10)^digits)
    s = lpad(string(n), digits + 1, '0')
    sign = x < 0 && n > 0 ? "-" : ""
    digits == 0 && return sign * s
    return string(sign, s[1:(end - digits)], ".", s[(end - digits + 1):end])
end

function Base.show(io::IO, ::MIME"text/plain", t::QuantileTable)
    notes = any(r -> !isempty(r.note), t)
    header = ["parameter", "prob", "quantile", "se", "plain", "plain se", "corrected"]
    notes && push!(header, "note")
    shown = length(t)
    if get(io, :limit, false)
        shown = min(shown, max(displaysize(io)[1] - 6, 1))
    end
    cells = [header]
    for r in view(t.rows, 1:shown)
        q, se = show_estimate(r.quantile, r.se)
        plain, plain_se = show_estimate(r.plain, r.plain_se)
        row = [string(r.parameter), string(r.prob), q, se, plain, plain_se]
        push!(row, "$(r.corrected)/$(r.chains)")
        notes && push!(row, r.note)
        push!(cells, row)
    end
    widths = [maximum(textwidth(row[k]) for row in cells) for k in eachindex(header)]
    pad(text, k) = (k == 1 || k == 8) ? rpad(text, widths[k]) : lpad(text, widths[k])
    print(io, "QuantileTable with ", length(t), length(t) == 1 ? " row" : " rows")
    for row in cells
        print(io, "\n  ", rstrip(join([pad(row[k], k) for k in eachindex(row)], "  ")))
    end
    shown < length(t) && print(io, "\n  ⋮ (", length(t) - shown, " more rows)")
    return nothing
end
