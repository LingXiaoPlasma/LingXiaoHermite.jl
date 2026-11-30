# ==============================================================================
# Explicit Runge-Kutta Time Integrators (SSP-RK3, BS32, RK4, RKF45)
# ==============================================================================

"""
    compute_cfl_dt(sim; cfl = sim.cfl) -> Float64

Compute a stable explicit time step from:
- Electromagnetic wave speed `c = 1`
- Maximum AW Hermite streaming eigenvalue `λ_max` of each species
- Artificial collision rate `max(coll_rate)`
"""
function compute_cfl_dt(sim; cfl::Real = sim.cfl)::Float64
    grid = sim.grid
    ND = ndim_spatial(grid)
    P = grid.P
    inv_dx = AMReX.inv_cell_sizes(grid, grid.coupling_level)
    dg_fac = Float64(2 * (P - 1) + 1)

    max_rate = dg_fac * sum(d -> inv_dx[d], 1:ND) # EM waves (c = 1)
    max_coll = 0.0
    for st in sim.species_states
        sp = st.species
        r_s = dg_fac * sum(d -> Float64(sp.lambda_max[d]) * inv_dx[d], 1:ND)
        max_rate = max(max_rate, r_s)
        if !isempty(sp.coll_rate)
            max_coll = max(max_coll, Float64(maximum(sp.coll_rate)))
        end
    end

    dt = Float64(cfl) / max(max_rate, 1.0e-30)
    if max_coll > 0.0
        dt = min(dt, 1.5 / max_coll)
    end
    return dt
end

# ---- Helpers for EM MultiFabs and SpeciesState arrays ----
@inline _em_tuple(f::MaxwellFields) = (f.Ex, f.Ey, f.Ez, f.Bx, f.By, f.Bz)
@inline _em0_tuple(f::MaxwellFields) = (f.Ex0, f.Ey0, f.Ez0, f.Bx0, f.By0, f.Bz0)
@inline _em_rhs_tuple(f::MaxwellFields) = (f.rhs_Ex, f.rhs_Ey, f.rhs_Ez, f.rhs_Bx, f.rhs_By, f.rhs_Bz)

function _save_base_state!(sim)
    em = _em_tuple(sim.fields)
    em0 = _em0_tuple(sim.fields)
    nn = sim.fields.n_nodes
    for c in 1:6
        AMReX.copy!(em0[c], em[c], 0, 0, nn, 0)
    end
    for st in sim.species_states, patch in st.patches
        copyto!(patch.C0, patch.C)
    end
    return nothing
end

@muladd @inline function _combine_em_fab!(
        u, u0, r,
        rx::UnitRange{Int}, ry::UnitRange{Int}, rz::UnitRange{Int},
        nn::Int, a::Float64, b::Float64, c_dt::Float64,
    )
    @inbounds for s in 1:nn, k in rz, j in ry, i in rx
        u[i, j, k, s] = a * u0[i, j, k, s] + b * u[i, j, k, s] + c_dt * r[i, j, k, s]
    end
    return nothing
end

function _combine_species_stage!(
        C::Array{FT, 7}, C0::Array{FT, 7}, R::Array{FT, 7},
        af::FT, bf::FT, cf::FT,
    ) where {FT}
    n = length(C)
    if n >= 4096
        @_cpu_batch for idx in 1:n
            C[idx] = muladd(cf, R[idx], muladd(bf, C[idx], af * C0[idx]))
        end
    else
        @inbounds @simd for idx in 1:n
            C[idx] = muladd(cf, R[idx], muladd(bf, C[idx], af * C0[idx]))
        end
    end
    return nothing
end

# U = a * U0 + b * U + c * dt * RHS
function _stage_combine!(sim, a::Float64, b::Float64, c_dt::Float64)
    em = _em_tuple(sim.fields)
    em0 = _em0_tuple(sim.fields)
    rhs = _em_rhs_tuple(sim.fields)
    nn = sim.fields.n_nodes
    AMReX.each_fab(em[1]) do mfi, vbx, ex
        rx, ry, rz = AMReX.bounds(vbx)
        _combine_em_fab!(ex, AMReX.array4(em0[1], mfi), AMReX.array4(rhs[1], mfi), rx, ry, rz, nn, a, b, c_dt)
        _combine_em_fab!(AMReX.array4(em[2], mfi), AMReX.array4(em0[2], mfi), AMReX.array4(rhs[2], mfi), rx, ry, rz, nn, a, b, c_dt)
        _combine_em_fab!(AMReX.array4(em[3], mfi), AMReX.array4(em0[3], mfi), AMReX.array4(rhs[3], mfi), rx, ry, rz, nn, a, b, c_dt)
        _combine_em_fab!(AMReX.array4(em[4], mfi), AMReX.array4(em0[4], mfi), AMReX.array4(rhs[4], mfi), rx, ry, rz, nn, a, b, c_dt)
        _combine_em_fab!(AMReX.array4(em[5], mfi), AMReX.array4(em0[5], mfi), AMReX.array4(rhs[5], mfi), rx, ry, rz, nn, a, b, c_dt)
        _combine_em_fab!(AMReX.array4(em[6], mfi), AMReX.array4(em0[6], mfi), AMReX.array4(rhs[6], mfi), rx, ry, rz, nn, a, b, c_dt)
    end
    for st in sim.species_states, patch in st.patches
        C = patch.C
        FT = eltype(C)
        _combine_species_stage!(C, patch.C0, patch.rhs, FT(a), FT(b), FT(c_dt))
    end
    return nothing
end

# Reusable multi-stage RK buffer cache (lazily populated on first step)
struct RKStageCache{FT <: AbstractFloat}
    k_em::Vector{NTuple{6, AMReX.JlMultiFabAllocated}}
    k_sp::Vector{Vector{Vector{Array{FT, 7}}}}
    err_buf::Vector{Float64}
    fsal_valid::Base.RefValue{Bool}
    fsal_step::Base.RefValue{Int}
    fsal_t::Base.RefValue{Float64}
end

RKStageCache{FT}() where {FT <: AbstractFloat} =
    RKStageCache{FT}(
        NTuple{6, AMReX.JlMultiFabAllocated}[],
        Vector{Vector{Array{FT, 7}}}[],
        zeros(Float64, 2),
        Ref(false), Ref(-1), Ref(NaN),
    )

# Clone a 6-tuple of MultiFabs and per-species arrays for multi-stage RK methods
function _alloc_em_stage(grid::HermiteGrid, nn::Int)
    return ntuple(_ -> _alloc_em_mf(grid, nn, 0), Val(6))
end

function _alloc_sp_stage(species_states)
    return [[similar(p.C) for p in st.patches] for st in species_states]
end

function _ensure_rk_stages!(sim, n::Int)
    cache = sim.rk_cache
    while length(cache.k_em) < n
        push!(cache.k_em, _alloc_em_stage(sim.grid, sim.fields.n_nodes))
        push!(cache.k_sp, _alloc_sp_stage(sim.species_states))
    end
    return cache.k_em, cache.k_sp
end

function _copy_rhs_to_stage!(k_em, k_sp, sim)
    rhs = _em_rhs_tuple(sim.fields)
    nn = sim.fields.n_nodes
    for c in 1:6
        AMReX.copy!(k_em[c], rhs[c], 0, 0, nn, 0)
    end
    for (s, st) in enumerate(sim.species_states), (p, patch) in enumerate(st.patches)
        copyto!(k_sp[s][p], patch.rhs)
    end
    return nothing
end

@inline _accum_em_stages(acc::Float64, k_arrs::Tuple{}, ws::Tuple{}, i::Int, j::Int, k::Int, s::Int) = acc
@inline function _accum_em_stages(acc::Float64, k_arrs::Tuple, ws::Tuple, i::Int, j::Int, k::Int, s::Int)
    @inbounds acc2 = muladd(ws[1], k_arrs[1][i, j, k, s], acc)
    return _accum_em_stages(acc2, Base.tail(k_arrs), Base.tail(ws), i, j, k, s)
end

@inline function _set_em_fab!(
        u, u0, k_arrs::NTuple{M, Any}, ws::NTuple{M, Float64},
        rx::UnitRange{Int}, ry::UnitRange{Int}, rz::UnitRange{Int}, nn::Int,
    ) where {M}
    @inbounds for s in 1:nn, k in rz, j in ry, i in rx
        u[i, j, k, s] = _accum_em_stages(u0[i, j, k, s], k_arrs, ws, i, j, k, s)
    end
    return nothing
end

@inline _accum_sp_stages(acc::FT, ks::Tuple{}, ws::Tuple{}, idx::Int) where {FT} = acc
@inline function _accum_sp_stages(acc::FT, ks::Tuple, ws::Tuple, idx::Int) where {FT}
    @inbounds acc2 = muladd(ws[1], ks[1][idx], acc)
    return _accum_sp_stages(acc2, Base.tail(ks), Base.tail(ws), idx)
end

function _set_species_from_stages!(
        C::Array{FT, 7}, C0::Array{FT, 7},
        ks::NTuple{M, Array{FT, 7}}, ws::NTuple{M, FT},
    ) where {M, FT}
    n = length(C)
    if n >= 4096
        @_cpu_batch for idx in 1:n
            C[idx] = _accum_sp_stages(C0[idx], ks, ws, idx)
        end
    else
        @inbounds @simd for idx in 1:n
            C[idx] = _accum_sp_stages(C0[idx], ks, ws, idx)
        end
    end
    return nothing
end

# Set U = U0 + sum_m (w_m * dt) * k_m
function _set_from_stages!(sim, dt::Float64, weights::NTuple{M, Float64}, k_em_list, k_sp_list) where {M}
    em = _em_tuple(sim.fields)
    em0 = _em0_tuple(sim.fields)
    nn = sim.fields.n_nodes
    ws_f64 = ntuple(m -> weights[m] * dt, Val(M))
    AMReX.each_fab(em[1]) do mfi, vbx, ex
        rx, ry, rz = AMReX.bounds(vbx)
        _set_em_fab!(ex, AMReX.array4(em0[1], mfi), ntuple(m -> AMReX.array4(k_em_list[m][1], mfi), Val(M)), ws_f64, rx, ry, rz, nn)
        _set_em_fab!(AMReX.array4(em[2], mfi), AMReX.array4(em0[2], mfi), ntuple(m -> AMReX.array4(k_em_list[m][2], mfi), Val(M)), ws_f64, rx, ry, rz, nn)
        _set_em_fab!(AMReX.array4(em[3], mfi), AMReX.array4(em0[3], mfi), ntuple(m -> AMReX.array4(k_em_list[m][3], mfi), Val(M)), ws_f64, rx, ry, rz, nn)
        _set_em_fab!(AMReX.array4(em[4], mfi), AMReX.array4(em0[4], mfi), ntuple(m -> AMReX.array4(k_em_list[m][4], mfi), Val(M)), ws_f64, rx, ry, rz, nn)
        _set_em_fab!(AMReX.array4(em[5], mfi), AMReX.array4(em0[5], mfi), ntuple(m -> AMReX.array4(k_em_list[m][5], mfi), Val(M)), ws_f64, rx, ry, rz, nn)
        _set_em_fab!(AMReX.array4(em[6], mfi), AMReX.array4(em0[6], mfi), ntuple(m -> AMReX.array4(k_em_list[m][6], mfi), Val(M)), ws_f64, rx, ry, rz, nn)
    end
    for (s, st) in enumerate(sim.species_states), (p, patch) in enumerate(st.patches)
        C = patch.C
        FT = eltype(C)
        ks = ntuple(m -> k_sp_list[m][s][p], Val(M))
        ws = ntuple(m -> FT(ws_f64[m]), Val(M))
        _set_species_from_stages!(C, patch.C0, ks, ws)
    end
    return nothing
end

"""
    ssprk3_step!(sim, dt)

Advance `sim` by `dt` using the 3-stage 3rd-order Strong-Stability-Preserving
Runge-Kutta (Shu-Osher) method.
"""
function ssprk3_step!(
        sim,
        dt::Float64;
        ext_em_bc_cb = nothing,
        ext_trace_bc_cb = nothing,
        rhs_post_cb = nothing,
        active_mask::Union{Nothing, AMReX.JliMultiFab} = nothing,
    )
    _save_base_state!(sim)

    # Stage 1: U^(1) = U^n + dt * F(U^n)
    compute_rhs!(sim; ext_em_bc_cb = ext_em_bc_cb, ext_trace_bc_cb = ext_trace_bc_cb, rhs_post_cb = rhs_post_cb, active_mask = active_mask)
    _stage_combine!(sim, 1.0, 0.0, dt)

    # Stage 2: U^(2) = 3/4 U^n + 1/4 U^(1) + 1/4 dt * F(U^(1))
    compute_rhs!(sim; ext_em_bc_cb = ext_em_bc_cb, ext_trace_bc_cb = ext_trace_bc_cb, rhs_post_cb = rhs_post_cb, active_mask = active_mask)
    _stage_combine!(sim, 0.75, 0.25, 0.25 * dt)

    # Stage 3: U^(n+1) = 1/3 U^n + 2/3 U^(2) + 2/3 dt * F(U^(2))
    compute_rhs!(sim; ext_em_bc_cb = ext_em_bc_cb, ext_trace_bc_cb = ext_trace_bc_cb, rhs_post_cb = rhs_post_cb, active_mask = active_mask)
    _stage_combine!(sim, 1.0 / 3.0, 2.0 / 3.0, (2.0 / 3.0) * dt)

    sim.rk_cache.fsal_valid[] = false
    sim.t += dt
    sim.step += 1
    return dt
end

"""
    bs32_step!(sim, dt; adaptive=false, rtol=1e-5, atol=1e-8) -> dt_next

Advance `sim` using the 3rd-order Bogacki-Shampine RK3(2) integrator
(Koshkarov et al. 2020, Sec. 6). When `adaptive = true`, uses the embedded
2nd-order estimate to reject/accept and return the recommended next time step.
"""
@inline function _em_fab_err_norm(
        u, u0, a1, a2, a3, a4,
        rx::UnitRange{Int}, ry::UnitRange{Int}, rz::UnitRange{Int},
        nn::Int, dt_try::Float64, rtol::Float64, atol::Float64,
        e1::Float64, e2::Float64, e3::Float64, e4::Float64,
    )::Float64
    s_err2 = 0.0
    @inbounds for s in 1:nn, k in rz, j in ry, i in rx
        err = dt_try * (e1 * a1[i, j, k, s] + e2 * a2[i, j, k, s] + e3 * a3[i, j, k, s] + e4 * a4[i, j, k, s])
        sc = atol + rtol * max(abs(u0[i, j, k, s]), abs(u[i, j, k, s]))
        r = err / sc
        s_err2 += r * r
    end
    return s_err2
end

@noinline function _bs32_adaptive_error_norm(
        sim,
        dt_try::Float64,
        rtol::Float64,
        atol::Float64,
        k1_em, k2_em, k3_em,
        k1_sp, k2_sp, k3_sp;
        ext_em_bc_cb = nothing,
        ext_trace_bc_cb = nothing,
        rhs_post_cb = nothing,
        active_mask::Union{Nothing, AMReX.JliMultiFab} = nothing,
    )::Float64
    compute_rhs!(sim; ext_em_bc_cb = ext_em_bc_cb, ext_trace_bc_cb = ext_trace_bc_cb, rhs_post_cb = rhs_post_cb, active_mask = active_mask)
    rhs_em = _em_rhs_tuple(sim.fields)
    em = _em_tuple(sim.fields)
    em0 = _em0_tuple(sim.fields)
    nn = sim.fields.n_nodes

    err_buf = sim.rk_cache.err_buf
    err_buf[1] = 0.0
    err_buf[2] = 0.0
    e1, e2, e3, e4 = -5.0 / 72.0, 1.0 / 12.0, 1.0 / 9.0, -1.0 / 8.0
    AMReX.each_fab(em[1]) do mfi, vbx, ex
        rx, ry, rz = AMReX.bounds(vbx)
        s_err2 = _em_fab_err_norm(
            ex, AMReX.array4(em0[1], mfi),
            AMReX.array4(k1_em[1], mfi), AMReX.array4(k2_em[1], mfi),
            AMReX.array4(k3_em[1], mfi), AMReX.array4(rhs_em[1], mfi),
            rx, ry, rz, nn, dt_try, rtol, atol, e1, e2, e3, e4,
        )
        s_err2 += _em_fab_err_norm(
            AMReX.array4(em[2], mfi), AMReX.array4(em0[2], mfi),
            AMReX.array4(k1_em[2], mfi), AMReX.array4(k2_em[2], mfi),
            AMReX.array4(k3_em[2], mfi), AMReX.array4(rhs_em[2], mfi),
            rx, ry, rz, nn, dt_try, rtol, atol, e1, e2, e3, e4,
        )
        s_err2 += _em_fab_err_norm(
            AMReX.array4(em[3], mfi), AMReX.array4(em0[3], mfi),
            AMReX.array4(k1_em[3], mfi), AMReX.array4(k2_em[3], mfi),
            AMReX.array4(k3_em[3], mfi), AMReX.array4(rhs_em[3], mfi),
            rx, ry, rz, nn, dt_try, rtol, atol, e1, e2, e3, e4,
        )
        s_err2 += _em_fab_err_norm(
            AMReX.array4(em[4], mfi), AMReX.array4(em0[4], mfi),
            AMReX.array4(k1_em[4], mfi), AMReX.array4(k2_em[4], mfi),
            AMReX.array4(k3_em[4], mfi), AMReX.array4(rhs_em[4], mfi),
            rx, ry, rz, nn, dt_try, rtol, atol, e1, e2, e3, e4,
        )
        s_err2 += _em_fab_err_norm(
            AMReX.array4(em[5], mfi), AMReX.array4(em0[5], mfi),
            AMReX.array4(k1_em[5], mfi), AMReX.array4(k2_em[5], mfi),
            AMReX.array4(k3_em[5], mfi), AMReX.array4(rhs_em[5], mfi),
            rx, ry, rz, nn, dt_try, rtol, atol, e1, e2, e3, e4,
        )
        s_err2 += _em_fab_err_norm(
            AMReX.array4(em[6], mfi), AMReX.array4(em0[6], mfi),
            AMReX.array4(k1_em[6], mfi), AMReX.array4(k2_em[6], mfi),
            AMReX.array4(k3_em[6], mfi), AMReX.array4(rhs_em[6], mfi),
            rx, ry, rz, nn, dt_try, rtol, atol, e1, e2, e3, e4,
        )
        err_buf[1] += s_err2
        err_buf[2] += Float64(6 * nn * length(rx) * length(ry) * length(rz))
    end
    loc_err2 = err_buf[1]
    loc_n = err_buf[2]
    for (s, st) in enumerate(sim.species_states), (p, patch) in enumerate(st.patches)
        C, C0, R = patch.C, patch.C0, patch.rhs
        s1, s2, s3 = k1_sp[s][p], k2_sp[s][p], k3_sp[s][p]
        sp_err2 = 0.0
        @inbounds @simd for idx in eachindex(C)
            err = dt_try * (e1 * Float64(s1[idx]) + e2 * Float64(s2[idx]) + e3 * Float64(s3[idx]) + e4 * Float64(R[idx]))
            sc = atol + rtol * max(abs(Float64(C0[idx])), abs(Float64(C[idx])))
            r = err / sc
            sp_err2 += r * r
        end
        loc_err2 += sp_err2
        loc_n += Float64(length(C))
    end

    tot_err2 = Float64(AMReX.parallel_reduce_sum_real(loc_err2))
    tot_n = max(1.0, Float64(AMReX.parallel_reduce_sum_real(loc_n)))
    return sqrt(tot_err2 / tot_n)
end

@inline function _em_fab_err_norm5(
        u, u0, a1, a3, a4, a5, a6,
        rx::UnitRange{Int}, ry::UnitRange{Int}, rz::UnitRange{Int},
        nn::Int, dt_try::Float64, rtol::Float64, atol::Float64,
        e1::Float64, e3::Float64, e4::Float64, e5::Float64, e6::Float64,
    )::Float64
    s_err2 = 0.0
    @inbounds for s in 1:nn, k in rz, j in ry, i in rx
        err = dt_try * (
            e1 * a1[i, j, k, s] + e3 * a3[i, j, k, s] +
                e4 * a4[i, j, k, s] + e5 * a5[i, j, k, s] + e6 * a6[i, j, k, s]
        )
        sc = atol + rtol * max(abs(u0[i, j, k, s]), abs(u[i, j, k, s]))
        r = err / sc
        s_err2 += r * r
    end
    return s_err2
end

@noinline function _rkf45_error_norm(
        sim, dt_try::Float64, rtol::Float64, atol::Float64,
        k1_em, k3_em, k4_em, k5_em, k6_em,
        k1_sp, k3_sp, k4_sp, k5_sp, k6_sp,
    )::Float64
    em = _em_tuple(sim.fields)
    em0 = _em0_tuple(sim.fields)
    nn = sim.fields.n_nodes
    err_buf = sim.rk_cache.err_buf
    err_buf[1] = 0.0
    err_buf[2] = 0.0
    e1, e3, e4, e5, e6 = 1.0 / 360.0, -128.0 / 4275.0, -2197.0 / 75240.0, 1.0 / 50.0, 2.0 / 55.0
    AMReX.each_fab(em[1]) do mfi, vbx, ex
        rx, ry, rz = AMReX.bounds(vbx)
        s_err2 = _em_fab_err_norm5(
            ex, AMReX.array4(em0[1], mfi),
            AMReX.array4(k1_em[1], mfi), AMReX.array4(k3_em[1], mfi),
            AMReX.array4(k4_em[1], mfi), AMReX.array4(k5_em[1], mfi), AMReX.array4(k6_em[1], mfi),
            rx, ry, rz, nn, dt_try, rtol, atol, e1, e3, e4, e5, e6,
        )
        for comp in 2:6
            s_err2 += _em_fab_err_norm5(
                AMReX.array4(em[comp], mfi), AMReX.array4(em0[comp], mfi),
                AMReX.array4(k1_em[comp], mfi), AMReX.array4(k3_em[comp], mfi),
                AMReX.array4(k4_em[comp], mfi), AMReX.array4(k5_em[comp], mfi), AMReX.array4(k6_em[comp], mfi),
                rx, ry, rz, nn, dt_try, rtol, atol, e1, e3, e4, e5, e6,
            )
        end
        err_buf[1] += s_err2
        err_buf[2] += Float64(6 * nn * length(rx) * length(ry) * length(rz))
    end
    loc_err2 = err_buf[1]
    loc_n = err_buf[2]
    for (s, st) in enumerate(sim.species_states), (p, patch) in enumerate(st.patches)
        C, C0 = patch.C, patch.C0
        s1, s3, s4, s5, s6 = k1_sp[s][p], k3_sp[s][p], k4_sp[s][p], k5_sp[s][p], k6_sp[s][p]
        sp_err2 = 0.0
        @inbounds @simd for idx in eachindex(C)
            err = dt_try * (
                e1 * Float64(s1[idx]) + e3 * Float64(s3[idx]) +
                    e4 * Float64(s4[idx]) + e5 * Float64(s5[idx]) + e6 * Float64(s6[idx])
            )
            sc = atol + rtol * max(abs(Float64(C0[idx])), abs(Float64(C[idx])))
            r = err / sc
            sp_err2 += r * r
        end
        loc_err2 += sp_err2
        loc_n += Float64(length(C))
    end
    tot_err2 = Float64(AMReX.parallel_reduce_sum_real(loc_err2))
    tot_n = max(1.0, Float64(AMReX.parallel_reduce_sum_real(loc_n)))
    return sqrt(tot_err2 / tot_n)
end

function bs32_step!(
        sim,
        dt::Float64;
        adaptive::Bool = false,
        rtol::Float64 = 1.0e-5,
        atol::Float64 = 1.0e-8,
        ext_em_bc_cb = nothing,
        ext_trace_bc_cb = nothing,
        rhs_post_cb = nothing,
        active_mask::Union{Nothing, AMReX.JliMultiFab} = nothing,
    )::Float64
    k_em, k_sp = _ensure_rk_stages!(sim, 3)
    k1_em, k2_em, k3_em = k_em[1], k_em[2], k_em[3]
    k1_sp, k2_sp, k3_sp = k_sp[1], k_sp[2], k_sp[3]
    cache = sim.rk_cache
    no_cbs = ext_em_bc_cb === nothing && ext_trace_bc_cb === nothing && rhs_post_cb === nothing && active_mask === nothing
    can_fsal = adaptive && no_cbs && cache.fsal_valid[] && cache.fsal_step[] == sim.step && cache.fsal_t[] == sim.t

    _save_base_state!(sim)
    if !can_fsal
        compute_rhs!(sim; ext_em_bc_cb = ext_em_bc_cb, ext_trace_bc_cb = ext_trace_bc_cb, rhs_post_cb = rhs_post_cb, active_mask = active_mask)
        _copy_rhs_to_stage!(k1_em, k1_sp, sim)
    end

    dt_try = dt
    while true
        # Stage 2: U2 = U0 + (1/2) dt * k1
        _set_from_stages!(sim, dt_try, (0.5,), (k1_em,), (k1_sp,))
        compute_rhs!(sim; ext_em_bc_cb = ext_em_bc_cb, ext_trace_bc_cb = ext_trace_bc_cb, rhs_post_cb = rhs_post_cb, active_mask = active_mask)
        _copy_rhs_to_stage!(k2_em, k2_sp, sim)

        # Stage 3: U3 = U0 + (3/4) dt * k2
        _set_from_stages!(sim, dt_try, (0.75,), (k2_em,), (k2_sp,))
        compute_rhs!(sim; ext_em_bc_cb = ext_em_bc_cb, ext_trace_bc_cb = ext_trace_bc_cb, rhs_post_cb = rhs_post_cb, active_mask = active_mask)
        _copy_rhs_to_stage!(k3_em, k3_sp, sim)

        # 3rd-order solution: U_new = U0 + dt * (2/9 k1 + 1/3 k2 + 4/9 k3)
        _set_from_stages!(
            sim, dt_try, (2.0 / 9.0, 1.0 / 3.0, 4.0 / 9.0),
            (k1_em, k2_em, k3_em), (k1_sp, k2_sp, k3_sp)
        )

        if !adaptive
            cache.fsal_valid[] = false
            sim.t += dt_try
            sim.step += 1
            return dt_try
        end

        # Stage 4 (FSAL) for embedded 2nd-order error estimate:
        # err = U3 - U2 = dt * (-5/72 k1 + 1/12 k2 + 1/9 k3 - 1/8 k4)
        err_norm = _bs32_adaptive_error_norm(
            sim, dt_try, rtol, atol,
            k1_em, k2_em, k3_em, k1_sp, k2_sp, k3_sp;
            ext_em_bc_cb = ext_em_bc_cb, ext_trace_bc_cb = ext_trace_bc_cb, rhs_post_cb = rhs_post_cb,
            active_mask = active_mask,
        )

        if err_norm <= 1.0 || dt_try <= 1.0e-12
            sim.t += dt_try
            sim.step += 1
            if no_cbs
                _copy_rhs_to_stage!(k1_em, k1_sp, sim)
                cache.fsal_valid[] = true
                cache.fsal_step[] = sim.step
                cache.fsal_t[] = sim.t
            else
                cache.fsal_valid[] = false
            end
            fac = err_norm == 0.0 ? 2.0 : clamp(0.9 * err_norm^(-1.0 / 3.0), 0.2, 2.0)
            return dt_try * fac
        else
            fac = clamp(0.9 * err_norm^(-1.0 / 3.0), 0.1, 0.5)
            dt_try *= fac
        end
    end
    return
end

"""
    rk4_step!(sim, dt)

Advance `sim` by `dt` using the classic 4-stage 4th-order Runge-Kutta method.
"""
function rk4_step!(
        sim,
        dt::Float64;
        ext_em_bc_cb = nothing,
        ext_trace_bc_cb = nothing,
        rhs_post_cb = nothing,
        active_mask::Union{Nothing, AMReX.JliMultiFab} = nothing,
    )
    k_em, k_sp = _ensure_rk_stages!(sim, 4)
    k1_em, k2_em, k3_em, k4_em = k_em[1], k_em[2], k_em[3], k_em[4]
    k1_sp, k2_sp, k3_sp, k4_sp = k_sp[1], k_sp[2], k_sp[3], k_sp[4]

    _save_base_state!(sim)

    compute_rhs!(sim; ext_em_bc_cb = ext_em_bc_cb, ext_trace_bc_cb = ext_trace_bc_cb, rhs_post_cb = rhs_post_cb, active_mask = active_mask)
    _copy_rhs_to_stage!(k1_em, k1_sp, sim)

    _set_from_stages!(sim, dt, (0.5,), (k1_em,), (k1_sp,))
    compute_rhs!(sim; ext_em_bc_cb = ext_em_bc_cb, ext_trace_bc_cb = ext_trace_bc_cb, rhs_post_cb = rhs_post_cb, active_mask = active_mask)
    _copy_rhs_to_stage!(k2_em, k2_sp, sim)

    _set_from_stages!(sim, dt, (0.5,), (k2_em,), (k2_sp,))
    compute_rhs!(sim; ext_em_bc_cb = ext_em_bc_cb, ext_trace_bc_cb = ext_trace_bc_cb, rhs_post_cb = rhs_post_cb, active_mask = active_mask)
    _copy_rhs_to_stage!(k3_em, k3_sp, sim)

    _set_from_stages!(sim, dt, (1.0,), (k3_em,), (k3_sp,))
    compute_rhs!(sim; ext_em_bc_cb = ext_em_bc_cb, ext_trace_bc_cb = ext_trace_bc_cb, rhs_post_cb = rhs_post_cb, active_mask = active_mask)
    _copy_rhs_to_stage!(k4_em, k4_sp, sim)

    _set_from_stages!(
        sim, dt, (1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0),
        (k1_em, k2_em, k3_em, k4_em), (k1_sp, k2_sp, k3_sp, k4_sp),
    )

    sim.rk_cache.fsal_valid[] = false
    sim.t += dt
    sim.step += 1
    return dt
end

"""
    rkf45_step!(sim, dt; adaptive=false, rtol=1e-5, atol=1e-8) -> dt_next

Advance `sim` by `dt` using the 6-stage 5th-order Runge-Kutta-Fehlberg method
(Koshkarov et al. 2020, Sec. 6 & Sec. 8.1), with optional embedded 5(4) adaptive step control.
"""
function rkf45_step!(
        sim,
        dt::Float64;
        adaptive::Bool = false,
        rtol::Float64 = 1.0e-5,
        atol::Float64 = 1.0e-8,
        ext_em_bc_cb = nothing,
        ext_trace_bc_cb = nothing,
        rhs_post_cb = nothing,
        active_mask::Union{Nothing, AMReX.JliMultiFab} = nothing,
    )::Float64
    k_em, k_sp = _ensure_rk_stages!(sim, 6)
    k1_em, k2_em, k3_em, k4_em, k5_em, k6_em = k_em[1], k_em[2], k_em[3], k_em[4], k_em[5], k_em[6]
    k1_sp, k2_sp, k3_sp, k4_sp, k5_sp, k6_sp = k_sp[1], k_sp[2], k_sp[3], k_sp[4], k_sp[5], k_sp[6]
    sim.rk_cache.fsal_valid[] = false

    _save_base_state!(sim)

    compute_rhs!(sim; ext_em_bc_cb = ext_em_bc_cb, ext_trace_bc_cb = ext_trace_bc_cb, rhs_post_cb = rhs_post_cb, active_mask = active_mask)
    _copy_rhs_to_stage!(k1_em, k1_sp, sim)

    dt_try = dt
    while true
        _set_from_stages!(sim, dt_try, (1.0 / 4.0,), (k1_em,), (k1_sp,))
        compute_rhs!(sim; ext_em_bc_cb = ext_em_bc_cb, ext_trace_bc_cb = ext_trace_bc_cb, rhs_post_cb = rhs_post_cb, active_mask = active_mask)
        _copy_rhs_to_stage!(k2_em, k2_sp, sim)

        _set_from_stages!(sim, dt_try, (3.0 / 32.0, 9.0 / 32.0), (k1_em, k2_em), (k1_sp, k2_sp))
        compute_rhs!(sim; ext_em_bc_cb = ext_em_bc_cb, ext_trace_bc_cb = ext_trace_bc_cb, rhs_post_cb = rhs_post_cb, active_mask = active_mask)
        _copy_rhs_to_stage!(k3_em, k3_sp, sim)

        _set_from_stages!(
            sim, dt_try, (1932.0 / 2197.0, -7200.0 / 2197.0, 7296.0 / 2197.0),
            (k1_em, k2_em, k3_em), (k1_sp, k2_sp, k3_sp)
        )
        compute_rhs!(sim; ext_em_bc_cb = ext_em_bc_cb, ext_trace_bc_cb = ext_trace_bc_cb, rhs_post_cb = rhs_post_cb, active_mask = active_mask)
        _copy_rhs_to_stage!(k4_em, k4_sp, sim)

        _set_from_stages!(
            sim, dt_try, (439.0 / 216.0, -8.0, 3680.0 / 513.0, -845.0 / 4104.0),
            (k1_em, k2_em, k3_em, k4_em), (k1_sp, k2_sp, k3_sp, k4_sp)
        )
        compute_rhs!(sim; ext_em_bc_cb = ext_em_bc_cb, ext_trace_bc_cb = ext_trace_bc_cb, rhs_post_cb = rhs_post_cb, active_mask = active_mask)
        _copy_rhs_to_stage!(k5_em, k5_sp, sim)

        _set_from_stages!(
            sim, dt_try, (-8.0 / 27.0, 2.0, -3544.0 / 2565.0, 1859.0 / 4104.0, -11.0 / 40.0),
            (k1_em, k2_em, k3_em, k4_em, k5_em), (k1_sp, k2_sp, k3_sp, k4_sp, k5_sp)
        )
        compute_rhs!(sim; ext_em_bc_cb = ext_em_bc_cb, ext_trace_bc_cb = ext_trace_bc_cb, rhs_post_cb = rhs_post_cb, active_mask = active_mask)
        _copy_rhs_to_stage!(k6_em, k6_sp, sim)

        # 5th-order weights: 16/135 k1 + 6656/12825 k3 + 28561/56430 k4 - 9/50 k5 + 2/55 k6
        _set_from_stages!(
            sim, dt_try,
            (16.0 / 135.0, 6656.0 / 12825.0, 28561.0 / 56430.0, -9.0 / 50.0, 2.0 / 55.0),
            (k1_em, k3_em, k4_em, k5_em, k6_em),
            (k1_sp, k3_sp, k4_sp, k5_sp, k6_sp),
        )

        if !adaptive
            sim.t += dt_try
            sim.step += 1
            return dt_try
        end

        err_norm = _rkf45_error_norm(
            sim, dt_try, rtol, atol,
            k1_em, k3_em, k4_em, k5_em, k6_em,
            k1_sp, k3_sp, k4_sp, k5_sp, k6_sp,
        )
        if err_norm <= 1.0 || dt_try <= 1.0e-12
            sim.t += dt_try
            sim.step += 1
            fac = err_norm == 0.0 ? 2.0 : clamp(0.9 * err_norm^(-0.2), 0.2, 2.0)
            return dt_try * fac
        else
            dt_try *= clamp(0.9 * err_norm^(-0.2), 0.1, 0.5)
        end
    end
end
