using DealerMnA
using .Demand

using SparseArrays
using LogExpFunctions: logistic

const β = 0.95^0.25

const Deviations = Supply.Deviations
const N_DEVIATIONS = length(Deviations.ALL)

# -----------------------------------------------------------------------------
# BBLIndex: canonical row/column orderings shared across every (fe_type,
# policy) matrix pair. Every field is deterministic — derived from the
# filtered Counterfactual + usable_vks + Supply.T_START, all identical across
# sim seeds.
# -----------------------------------------------------------------------------
struct BBLIndex
    tf_rows::Vector{Tuple{QuarterKey, UUID}}
    dealer_cols::Vector{UUID}
    vehicle_cols::Vector{VehicleKey}
    quarter_cols::Vector{Int}
    tf_row_index::Dict{Tuple{QuarterKey, UUID}, Int}
    dealer_col_index::Dict{UUID, Int}
    vehicle_col_index::Dict{VehicleKey, Int}
end

function BBLIndex(dealers::AbstractVector{UUID}, usable_vks)
    tf_rows = [(t, f) for t in Supply.T_START for f in dealers]
    dealer_cols = collect(dealers)
    vehicle_cols = sort(collect(usable_vks))
    quarter_cols = [1, 2, 3, 4]
    return BBLIndex(
        tf_rows,
        dealer_cols,
        vehicle_cols,
        quarter_cols,
        Dict(k => i for (i, k) in enumerate(tf_rows)),
        Dict(k => i for (i, k) in enumerate(dealer_cols)),
        Dict(k => i for (i, k) in enumerate(vehicle_cols)),
    )
end

# Outer matrix structure:
# Rows are the different scenarios (perturbations)
# Columns are the simulations (1-100)
# Inner matrix structure:
# Unique tf combos are rows
# "basis functions" (indicator functions) are columns
const V = Vector{Float32}
const M = SparseMatrixCSC{Float32}
const Stratum = NamedTuple{(:scen, :tf_idx, :t, :model_year), Tuple{Int, Int, QuarterKey, Int}}
struct BBLMatrices
    index::BBLIndex
    R_f::Matrix{V}
    C_f::Matrix{M}
    R_t::Matrix{V}
    C_t::Matrix{M}
    R_j::Matrix{V}
    C_j::Matrix{M}
    # One column, Σ_k β^k Pr(ι_{t0+k}) per row: the coefficient on the lump-sum target bonus B.
    C_b::Matrix{M}
    # (quarter, model year) strata where scenario `scen`'s history moves row tf_idx's demand off
    # the policy's, in any sim: what each moment row samples, for bbl_estimation's sample weights.
    strata::Vector{Stratum}
end

@inline played(class, outcome, i_j, deviated) =
    deviated ? Deviations.deviated(class, outcome, i_j) : (outcome.prices[i_j], outcome.q[i_j])

# Pr(ι_t) = σ((Q_t − φ_t)/τ), the compliance model's link, at the demand the step plays. The seed
# quarter (no φ) and a dealer that sat the quarter out keep the record's ι, as in the sim.
function compliance_prob(class, outcome, deviated, τ)
    (isnan(outcome.phi) || isempty(outcome.assortment)) && return Float64(outcome.iota)
    Q = sum(last(played(class, outcome, i_j, deviated)) for i_j in eachindex(outcome.assortment))
    return logistic((Q - outcome.phi) / τ)
end

function BBLMatrices(idx::BBLIndex, simulations, branch_files, τ)
    ### construction helpers
    # Row 1     = observed policy (the simulated spine)
    # Row n + 1 = deviation n of Supply.Deviations.ALL
    outerM = N_DEVIATIONS + 1
    outerN = length(simulations)
    filled(T, closure) =
        let out = Array{T}(undef, outerM, outerN)
            for (m, n) in Iterators.product(1:outerM, 1:outerN)
                out[m, n] = closure()
            end
            out
        end
    newV() = filled(V, () -> zeros(Float32, length(idx.tf_rows)))
    newM(J) = filled(M, () -> spzeros(Float32, length(idx.tf_rows), J))

    ### aggregate helpers
    j_lookup((_, _, j)) = idx.vehicle_col_index[j]
    t_lookup(((_, q), _, _)) = q
    f_lookup((_, f, _)) = idx.dealer_col_index[f]
    stratum_cols = Iterators.product(
        sort(unique(t for t0 in Supply.T_START for t in Supply.window_quarters(t0))),
        sort(unique(j[3] for j in idx.vehicle_cols)),
    )
    stratum_col_index = Dict(k => i for (i, k) in enumerate(stratum_cols))
    stratum_lookup((t, _, j)) = stratum_col_index[(t, j[3])]

    aggregator(col_lookup) = (tf, tup) -> (idx.tf_row_index[tf], col_lookup(tup))

    # (quarter, outcome, deviated) for each quarter of tf's window along deviation n's history
    # (0 = observed policy). Off-spine outcomes come from the sim's branch nodes.
    function history_steps(tf, n, sim, branches)
        (t0, f) = tf
        quarters = Supply.window_quarters(t0)
        spine = [(t, sim[(t, f)], false) for t in quarters]
        n == 0 && return spine
        first_step = (t0, spine[1][2], true)
        path = branches.histories[tf].paths[n]
        # Only a one-shot deviation that leaves ι_t0 alone has an empty path.
        isempty(path) && return vcat([first_step], spine[2:end])
        node(key) = isempty(key[2]) ? sim[(key[1], f)] : branches.nodes[f][key]
        persists = Deviations.persists(first(Deviations.ALL[n]))
        return vcat(
            [first_step], [(quarters[k + 1], node(key), persists) for (k, key) in enumerate(path)]
        )
    end

    R_f = newV()
    C_f = newM(length(idx.dealer_cols))
    R_t = newV()
    C_t = newM(4)
    R_j = newV()
    C_j = newM(length(idx.vehicle_cols))
    R_s = newV()
    C_s = newM(length(stratum_cols))
    C_b = newM(1)

    containers_and_lookups = (
        (f_lookup, R_f, C_f),
        (t_lookup, R_t, C_t),
        (j_lookup, R_j, C_j),
        (stratum_lookup, R_s, C_s),
    )

    # C goes through triplets and one `sparse` call: setindex! shifts the whole CSC on every new
    # entry, ~200× slower at these sizes.
    function fill_cell!(n, isim, sim, branches)
        class = n == 0 ? nothing : last(Deviations.ALL[n])
        triplets = [(Int[], Int[], Float64[]) for _ in containers_and_lookups]
        bonus = zeros(length(idx.tf_rows))
        for tf in idx.tf_rows
            steps = history_steps(tf, n, sim, branches)
            for ((lookup, Rs, _), ijv) in zip(containers_and_lookups, triplets)
                aggregate!(aggregator(lookup), tf, class, steps, Rs[n + 1, isim], ijv)
            end
            bonus[idx.tf_row_index[tf]] = sum(
                β^(fwd - 1) * compliance_prob(class, outcome, deviated, τ) for
                (fwd, (_, outcome, deviated)) in enumerate(steps)
            )
        end
        for ((_, _, Cs), (I, J, V)) in zip(containers_and_lookups, triplets)
            Cs[n + 1, isim] = sparse(I, J, V, size(Cs[n + 1, isim])...)
        end
        C_b[n + 1, isim] = sparse(reshape(bonus, :, 1))
        return nothing
    end

    for (isim, (simfile, branch_file)) in enumerate(zip(simulations, branch_files))
        sim = JLD2.load_object(simfile)
        branches = JLD2.load_object(branch_file)
        # Each deviation owns cell (n + 1, isim) of every container and only reads sim and
        # branches, so the tasks need no lock.
        Threads.@threads for n in 0:N_DEVIATIONS
            fill_cell!(n, isim, sim, branches)
        end
        @info "Aggregated sim" isim
    end

    # Same accumulation order on both sides, so an untouched stratum cancels exactly.
    found = [Set{Stratum}() for _ in 1:N_DEVIATIONS]
    Threads.@threads for n in 1:N_DEVIATIONS
        for isim in 1:outerN
            D = C_s[1, isim] - C_s[n + 1, isim]
            for (c, (t, y)) in enumerate(stratum_cols), k in nzrange(D, c)
                nonzeros(D)[k] == 0 && continue
                push!(found[n], (; scen = n, tf_idx = rowvals(D)[k], t, model_year = y))
            end
        end
    end
    strata = [s for set in found for s in set]
    return BBLMatrices(idx, R_f, C_f, R_t, C_t, R_j, C_j, C_b, strata)
end

# for a given (t,f) tuple, walk its history `steps` forward a year and add its contribution to
# our average W (from BBL). fun takes the (t, f) row and a (t, f, j) tuple and returns i, the
# index in C, pushed with its value onto the (I, J, V) triplets `ijv`. A deviated step plays
# `class`'s price and demand, an undeviated one the policy's.
# Rows in C correspond to positions in R, just a unique index for each (t,f) combination
# Columns in C correspond to positions for different fixed effect indicators
function aggregate!(fun, tf, class, steps, R::AbstractVector, (I, J, V))
    (_, f) = tf
    for (fwd, (new_t, outcome, deviated)) in enumerate(steps)
        fwd -= 1 # number of periods ahead we are
        for (i_j, j) in enumerate(outcome.assortment)
            p, D = played(class, outcome, i_j, deviated)
            row, col = fun(tf, (new_t, f, j))
            R[row] += (β^fwd) * D * p  # βᵗ D(p) * p
            push!(I, row)
            push!(J, col)
            push!(V, -(β^fwd) * D) # - βᵗ D(p) (and a slot for a component of mc_{jft})
        end
    end
    return nothing
end

function (@main)(_)
    snakemake!()
    with_logging() do
        # ---------------------------------------------------------------------
        # Load — subset of bbl_forward_simulation.jl:22-38 needed to reproduce
        # the eviction + usable_vks passes. No compliance / sales_targets /
        # price_table / residual_demand here — those drive sim-time draws but
        # don't affect which (t, f, j) survive the two eviction passes.
        # ---------------------------------------------------------------------
        model = Demand.DemandModel(;
            JLD2.load_object(snakemake.input["model_frames"])...
        )
        params = JLD2.load_object(snakemake.input["demand_estimates"]).minimizer
        cf = Demand.Counterfactual(
            model, params; decomp_path = snakemake.input["delta_decomp"]
        )
        price_densities = JLD2.load_object(snakemake.input["price_densities"])
        state_transition = JLD2.load_object(snakemake.input["state_transition"])

        # ---------------------------------------------------------------------
        # First eviction — mirrors bbl_forward_simulation.jl:39-74. Products
        # whose dealer_uid or vehicleid has no identifiable FE in regout are
        # removed so sweep_δ! / pred_regout doesn't hit `missing` fe values.
        # ---------------------------------------------------------------------
        fe_df = cf.regout.fe
        identifiable_vehicleids = Set{String}(
            row.vehicleid for row in eachrow(fe_df) if !ismissing(row.fe_vehicleid)
        )
        identifiable_dealers = Set{UUID}(
            row.dealer_uid for row in eachrow(fe_df) if !ismissing(row.fe_dealer_uid)
        )
        vk_to_vehicleid(vk) = string(vk[2], "_", vk[3], "_", Float32(vk[4]))

        for (tjf_key, _) in collect(pairs(cf.model.product_lookup.tjf))
            (t_key, j_key, f_key) = tjf_key
            bad_dealer = f_key ∉ identifiable_dealers
            bad_vk = vk_to_vehicleid(j_key) ∉ identifiable_vehicleids
            (bad_dealer || bad_vk) || continue
            apply!(
                cf, Demand.ModelDelete(vehicle = j_key, quarter = t_key, dealer_uid = f_key)
            )
        end
        Supply.invalidate_tf_to_j_lookup!()
        # Ackerberg-Rysman correction: J_t shrank, so pred_regout's log(J)
        # covariate makes every stored δ stale. Sweep every quarter before any
        # downstream expected_demand / residual_demand read runs.
        for t_sweep in unique(k[1] for k in keys(cf.model.product_lookup.tjf))
            Demand.sweep_δ!(cf, t_sweep)
        end
        Demand.refresh!(cf)

        # Snapshot state_lookup HERE — mirrors bbl_forward_simulation.jl:79-80,
        # captured after first eviction but before the usable_vks eviction so
        # that `dealers` below matches the sim's `dealers` set exactly.
        intermed = Supply.tf_to_j_lookup(model)
        state_lookup = Dict(k => i for (i, k) in enumerate(keys(intermed)))

        # ---------------------------------------------------------------------
        # usable_vks — mirrors bbl_forward_simulation.jl:167-183. Simplified
        # because keys(price_mean_boosters) == keys(price_var_boosters) ==
        # keys(price_densities) (the bootup loop assigns both unconditionally),
        # and likewise for state_transition's int/own boosters.
        # ---------------------------------------------------------------------
        T::Vector{QuarterKey} = [(y, q) for y in 2017:2019 for q in 1:4]
        max_model_year = maximum(y for (y, _) in T)
        usable_vks = intersect(
            Set(keys(price_densities)),
            Set(keys(state_transition)),
            Set(keys(model.product_lookup.j)),
        )
        filter!(vk -> vk[3] <= max_model_year, usable_vks)

        # ---------------------------------------------------------------------
        # Second eviction — mirrors bbl_forward_simulation.jl:193-205. Persist-
        # ently removes non-usable VKs so the DemandModel's live universe
        # matches the sim's sampling universe.
        # ---------------------------------------------------------------------
        for (tjf_key, _) in collect(pairs(cf.model.product_lookup.tjf))
            (t_key, j_key, f_key) = tjf_key
            j_key ∈ usable_vks && continue
            apply!(
                cf, Demand.ModelDelete(vehicle = j_key, quarter = t_key, dealer_uid = f_key)
            )
        end
        Supply.invalidate_tf_to_j_lookup!()
        # AR correction — see first-eviction sweep above.
        for t_sweep in unique(k[1] for k in keys(cf.model.product_lookup.tjf))
            Demand.sweep_δ!(cf, t_sweep)
        end
        Demand.refresh!(cf)

        # ---------------------------------------------------------------------
        # dealers — mirrors bbl_forward_simulation.jl:207. Read off the
        # first-eviction state_lookup so this matches the sim byte-for-byte.
        # ---------------------------------------------------------------------
        t₀ = T[1]
        dealers = sort(UUID[f for ((t, f), _) in state_lookup if t == t₀])
        @info "BBLIndex derivation" n_dealers = length(dealers) n_usable_vks = length(
            usable_vks
        )

        idx = BBLIndex(dealers, usable_vks)

        # Fail loud if the sim is missing any (t, f) the forward walk in
        # `aggregate!` will read. Check the union of window_quarters(t) —
        # not just tf_rows — since aggregate! looks up sim[(new_t, f)] for
        # new_t past T_START.
        sim0 = JLD2.load_object(snakemake.input["simulations"][1])
        expected = Set(
            (new_t, f) for (t, f) in idx.tf_rows for new_t in Supply.window_quarters(t)
        )
        missing_keys = [k for k in expected if !haskey(sim0, k)]
        if !isempty(missing_keys)
            @error "sim missing (t, f) that aggregate! will read" n_missing = length(
                missing_keys
            ) example = missing_keys[1]
            error("Regenerate sim files: snakemake -F data/bbl_simulation/seed_{1..100}.jld2")
        end

        sims = snakemake.input["simulations"]
        branch_files = snakemake.input["branches"]
        branches0 = JLD2.load_object(branch_files[1])
        missing_rows = [tf for tf in idx.tf_rows if !haskey(branches0.histories, tf)]
        isempty(missing_rows) || error(
            "$(length(missing_rows)) BBL rows have no simulated histories, " *
            "e.g. $(first(missing_rows)); regenerate the branch files",
        )
        _, τ = JLD2.load_object(snakemake.input["sales_targets"])
        JLD2.save_object(snakemake.output["matrix"], BBLMatrices(idx, sims, branch_files, τ))
    end
    return nothing
end
