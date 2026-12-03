module Supply

using Memoize
using UUIDs

using ..Demand
import ..Demand: QuarterKey, VehicleKey

include("state.jl")
include("deviations.jl")
include("xgboost.jl")
include("simulation.jl")
include("panel.jl")
include("nonparametric.jl")

const MC_DEMOGRAPHICS = [:share_urban, :inv_median_earnings]
const DEMOGRAPHICS_DEGREE = 8

using StatsBase: ecdf
using Polyester: @batch
using LoopVectorization: vmapreduce

struct Bernstein{K, i} end
Base.BroadcastStyle(::Type{<:Bernstein}) = Broadcast.Style{Bernstein}()
eval_at(::Bernstein{K, i}, x) where {K, i} = binomial(K, i) * x ^ i * (1-x) ^ (K - i)

export make_demographics_polynomial
function make_demographics_polynomial(dealer_demographics)
    X = mapreduce(hcat, MC_DEMOGRAPHICS) do demo_col
        col = @view dealer_demographics[:. demo_col]
        F = ecdf(col)
        quantile_vec = F.(col)
        return reshape(quantile_vec, :, 1)
    end
    N, D = size(X)
    K = DEMOGRAPHICS_DEGREE
    tensor_idxs = Iterators.product(ntuple(_ -> 0:K, D)...)
    poly_idxs = [i for i in tensor_idxs if 0 < sum(i) ≤ K] # size should be binomial(K + D, D) ± 1 or so
    out = zeros(N, length(poly_idxs))
    @batch for (iout, poly_index) in enumerate(poly_idxs)
        out[:, iout] .= vmapreduce(prod, enumerate(poly_idx)) do (i_demo, degree)
            return eval_at.(Bernstein{K, degree}(), @view X[:, i_demo])
        end
    end
    return out
end

end
