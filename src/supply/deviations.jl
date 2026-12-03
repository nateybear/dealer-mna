#### BBL deviations: a class (which prices move) × a strategy (which quarters they move in)

# A submodule so the class names don't collide with the `Random` stdlib and Distributions.Uniform
# that Supply already binds.
module Deviations

import ..SIM_SIZE, ..COORDINATED_SHIFTS

abstract type AbstractDeviationClass end
# Residual-demand draw K: product j's price × `_PRICE_SEEDS[][j, K]`.
struct Random{K} <: AbstractDeviationClass end
# Every price × Frac, one of `COORDINATED_SHIFTS`.
struct Uniform{Frac} <: AbstractDeviationClass end

abstract type AbstractDeviationStrategy end
struct Oneshot <: AbstractDeviationStrategy end     # the window's first quarter, then the policy
struct Persistent <: AbstractDeviationStrategy end  # every quarter of the window

const CLASSES = (
    Tuple(Random{K}() for K in 1:SIM_SIZE)..., Tuple(Uniform{α}() for α in COORDINATED_SHIFTS)...
)
# Deviation n is scenario row n + 1 of BBLMatrices (row 1 is the policy); classes vary fastest.
# A tuple of singletons (zero bytes) so `ALL[n]` indexes the map stripe.
const ALL = Tuple((a, c) for (c, a) in Iterators.product(CLASSES, (Oneshot(), Persistent())))

@inline persists(::Oneshot) = false
@inline persists(::Persistent) = true

# Row of a record's draw matrices the class plays.
@inline row(::Random{K}) where {K} = K
@generated row(::Uniform{Frac}) where {Frac} = findfirst(==(Frac), COORDINATED_SHIFTS)

@inline draws(::Random, rec) = (rec.perturbation_prices, rec.perturbation_demands)
@inline draws(::Uniform, rec) = (rec.coordinated_prices, rec.coordinated_demands)

# (price, demand) of product i at a record under class c.
@inline function deviated(c::AbstractDeviationClass, rec, i)
    prices, demands = draws(c, rec)
    return prices[row(c), i], demands[row(c), i]
end
@inline total_demand(c::AbstractDeviationClass, rec) = sum(@view last(draws(c, rec))[row(c), :])

label(::Oneshot) = :oneshot
label(::Persistent) = :persistent
label(::Random) = :random
label(::Uniform) = :uniform
label((a, c)::Tuple{AbstractDeviationStrategy, AbstractDeviationClass}) =
    Symbol(label(a), :_, label(c))

# Contiguous runs of `ALL` sharing a label: [(label, deviation range)].
function blocks()
    out = Tuple{Symbol, UnitRange{Int}}[]
    for (n, d) in enumerate(ALL)
        if !isempty(out) && first(out[end]) == label(d)
            out[end] = (label(d), first(last(out[end])):n)
        else
            push!(out, (label(d), n:n))
        end
    end
    return out
end

end
