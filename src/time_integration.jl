# ==============================================================================
# Explicit Runge-Kutta Time Integrators (SSP-RK3, BS32, RK4, RKF45)
# ==============================================================================

"""
    compute_cfl_dt(sim; cfl = sim.cfl, include_plasma_stiffness = true) -> Float64

Compute a stable explicit time step from:
- Electromagnetic wave speed `max(1, glm_ch, glm_ce)`
- Maximum AW Hermite streaming eigenvalue `λ_max` of each species
- Plasma frequency `ω_p`, cyclotron–Hermite rotation `Ω_c * N_v`, and electric/drift
  acceleration stiffness (when `include_plasma_stiffness = true`)
- Artificial collision rate `max(coll_rate)` and GLM damping rate
"""
function _scan_max_EB2!(buf::Vector{Float64}, fields::MaxwellFields)
    buf[1] = 0.0
    buf[2] = 0.0
    nn = fields.n_nodes
    AMReX.each_fab(fields.Ex) do mfi, vbx, ex
        ey = AMReX.array4(fields.Ey, mfi)
        ez = AMReX.array4(fields.Ez, mfi)
        bx = AMReX.array4(fields.Bx, mfi)
        by = AMReX.array4(fields.By, mfi)
        bz = AMReX.array4(fields.Bz, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        e2m = 0.0
        b2m = 0.0
        @inbounds for s in 1:nn, k in rz, j in ry, i in rx
            exv = ex[i, j, k, s]; eyv = ey[i, j, k, s]; ezv = ez[i, j, k, s]
            bxv = bx[i, j, k, s]; byv = by[i, j, k, s]; bzv = bz[i, j, k, s]
            e2 = exv * exv + eyv * eyv + ezv * ezv
            b2 = bxv * bxv + byv * byv + bzv * bzv
            e2 > e2m && (e2m = e2)
            b2 > b2m && (b2m = b2)
        end
        e2m > buf[1] && (buf[1] = e2m)
        b2m > buf[2] && (buf[2] = b2m)
    end
    return sqrt(buf[1]), sqrt(buf[2])
end

function _scan_max_EB2!(
        buf::Vector{Float64},
        fields::MaxwellFields{ND},
        grid::HermiteGrid{ND},
        basis_f64,
        body::Union{Nothing, BodyConfig},
    ) where {ND}
    has_B0 = fields.has_B0[]
    if !has_B0 && body === nothing
        return _scan_max_EB2!(buf, fields)
    end
    buf[1] = 0.0
    buf[2] = 0.0
    nn = fields.n_nodes
    check_body = body !== nothing
    dx = AMReX.cell_sizes(grid, grid.coupling_level)
    rb = body !== nothing ? body.R_body : 0.0
    fallback = [0.0, 0.0, 0.0]
    AMReX.each_fab(fields.Ex) do mfi, vbx, ex
        ey = AMReX.array4(fields.Ey, mfi)
        ez = AMReX.array4(fields.Ez, mfi)
        bx = AMReX.array4(fields.Bx, mfi)
        by = AMReX.array4(fields.By, mfi)
        bz = AMReX.array4(fields.Bz, mfi)
        b0x = has_B0 ? AMReX.array4(fields.B0x, mfi) : bx
        b0y = has_B0 ? AMReX.array4(fields.B0y, mfi) : by
        b0z = has_B0 ? AMReX.array4(fields.B0z, mfi) : bz
        rx, ry, rz = AMReX.bounds(vbx)
        e2m = 0.0; b2m = 0.0
        e2a = fallback[1]; b2a = fallback[2]; any_ext = fallback[3]
        @inbounds for s in 1:nn, k in rz, j in ry, i in rx
            exv = ex[i, j, k, s]; eyv = ey[i, j, k, s]; ezv = ez[i, j, k, s]
            bxv = bx[i, j, k, s] + (has_B0 ? b0x[i, j, k, s] : 0.0)
            byv = by[i, j, k, s] + (has_B0 ? b0y[i, j, k, s] : 0.0)
            bzv = bz[i, j, k, s] + (has_B0 ? b0z[i, j, k, s] : 0.0)
            e2 = exv * exv + eyv * eyv + ezv * ezv
            b2 = bxv * bxv + byv * byv + bzv * bzv
            e2 > e2a && (e2a = e2)
            b2 > b2a && (b2a = b2)
            if check_body
                x, y, z = _node_xyz(grid, basis_f64.ξ, dx, i, j, k, s)
                _body_radius(x, y, z, body, Val(ND)) <= rb && continue
            end
            any_ext = 1.0
            e2 > e2m && (e2m = e2)
            b2 > b2m && (b2m = b2)
        end
        fallback[1] = e2a; fallback[2] = b2a; fallback[3] = any_ext
        e2m > buf[1] && (buf[1] = e2m)
        b2m > buf[2] && (buf[2] = b2m)
    end
    if check_body && fallback[3] == 0.0
        buf[1] = fallback[1]
        buf[2] = fallback[2]
    end
    return sqrt(buf[1]), sqrt(buf[2])
end

function _scan_max_c000_body(
        st::AbstractSpeciesState{ND, FT},
        grid::HermiteGrid{ND},
        basis_f64::GLLBasis{P, Float64},
        i000::Int,
        body::Union{Nothing, BodyConfig},
    ) where {ND, FT, P}
    c000_max = 0.0
    nn = P^ND
    if body === nothing
        stride = n_hermite(st.species)
        for patch in st.patches
            C = patch.C
            ncells = length(patch.rx) * length(patch.ry) * length(patch.rz)
            total_nodes = nn * ncells
            @inbounds for k in 0:(total_nodes - 1)
                v = Float64(C[i000 + k * stride])
                v > c000_max && (c000_max = v)
            end
        end
        return c000_max
    end
    stride = n_hermite(st.species)
    dx = AMReX.cell_sizes(grid, grid.coupling_level)
    rb = body.R_body
    ξ = basis_f64.ξ
    any_ext = false
    c_all = 0.0
    for patch in st.patches
        C = patch.C
        rx, ry, rz = patch.rx, patch.ry, patch.rz
        nx, ny, nz = length(rx), length(ry), length(rz)
        ix0, jy0, kz0 = first(rx) - 1, first(ry) - 1, first(rz) - 1
        @inbounds for kz in 1:nz, jy in 1:ny, ix in 1:nx
            cell_lin = (ix - 1) + nx * ((jy - 1) + ny * (kz - 1))
            ig, jg, kg = ix0 + ix, jy0 + jy, kz0 + kz
            for s in 1:nn
                node_idx = cell_lin * nn + (s - 1)
                v = Float64(C[i000 + node_idx * stride])
                v > c_all && (c_all = v)
                x, y, z = _node_xyz(grid, ξ, dx, ig, jg, kg, s)
                _body_radius(x, y, z, body, Val(ND)) <= rb && continue
                any_ext = true
                v > c000_max && (c000_max = v)
            end
        end
    end
    return any_ext ? c000_max : c_all
end

function compute_cfl_dt(sim; cfl::Real = sim.cfl, include_plasma_stiffness::Bool = true)::Float64
    grid = sim.grid
    ND = ndim_spatial(grid)
    P = grid.P
    inv_dx = AMReX.inv_cell_sizes(grid, grid.coupling_level)
    dg_fac = Float64(2 * (P - 1) + 1)

    c_wave = max(1.0, sim.glm_ch, sim.glm_ce)
    max_rate = dg_fac * c_wave * sum(d -> inv_dx[d], 1:ND) # EM + GLM waves
    max_coll = 0.0
    if sim.glm_ch > 0.0 || sim.glm_ce > 0.0
        dx_min = minimum(d -> 1.0 / inv_dx[d], 1:ND)
        sim.glm_ch > 0.0 && (max_coll = max(max_coll, sim.glm_ch / (sim.glm_cr * dx_min)))
        sim.glm_ce > 0.0 && (max_coll = max(max_coll, sim.glm_ce / (sim.glm_ce_cr * dx_min)))
    end

    for st in sim.species_states
        sp = st.species
        r_s = dg_fac * sum(d -> Float64(sp.lambda_max[d]) * inv_dx[d], 1:ND)
        max_rate = max(max_rate, r_s)
        if st isa SparseSpeciesState
            !isempty(st.coll_rate_1d) && (max_coll = max(max_coll, Float64(maximum(st.coll_rate_1d))))
        elseif !isempty(sp.coll_rate)
            max_coll = max(max_coll, Float64(maximum(sp.coll_rate)))
        end
    end

    dt = Float64(cfl) / max(max_rate, 1.0e-30)

    if include_plasma_stiffness
        max_E, max_B = grid.is_gpu ? _gpu_scan_max_EB(grid, sim.fields) : _scan_max_EB2!(sim.rk_cache.cfl_buf, sim.fields, grid, sim.basis_f64, sim.body)
        inv_om = 1.0 / max(sim.wpe_wce, 1.0e-30)
        wp2_sum = 0.0
        max_rot = 0.0
        max_acc = 0.0

        for st in sim.species_states
            sp = st.species
            qs = Float64(sp.q)
            ms = Float64(sp.m)
            αx, αy, αz = Float64(sp.alpha[1]), Float64(sp.alpha[2]), Float64(sp.alpha[3])
            ux, uy, uz = Float64(sp.u[1]), Float64(sp.u[2]), Float64(sp.u[3])
            αvol = αx * αy * αz
            Nvx, Nvy, Nvz = sp.Nv

            c000_max = 0.0
            i000 = st isa SparseSpeciesState ? st.table.idx_000 : 1
            if i000 > 0
                if grid.is_gpu
                    c000_max = _gpu_max_c000(grid, st, i000)
                else
                    c000_max = _scan_max_c000_body(st, grid, sim.basis_f64, i000, sim.body)
                end
            end
            n_s_max = αvol * c000_max
            wp2_sum += (qs * qs / ms) * n_s_max

            qom_abs = abs(qs / ms) * inv_om
            Ω_cs = qom_abs * max_B
            if Ω_cs > 0.0
                deg_rot = max(
                    0.5 * (αy / αz + αz / αy) * sqrt(Float64(Nvy * Nvz)),
                    0.5 * (αx / αz + αz / αx) * sqrt(Float64(Nvx * Nvz)),
                    0.5 * (αx / αy + αy / αx) * sqrt(Float64(Nvx * Nvy)),
                )
                r_rot = Ω_cs * deg_rot
                r_rot > max_rot && (max_rot = r_rot)
            end

            nv_max = max(Nvx, Nvy, Nvz)
            if nv_max > 0
                u_norm = sqrt(ux * ux + uy * uy + uz * uz)
                α_min = min(αx, αy, αz)
                a_stiff = (qom_abs * (max_E + u_norm * max_B) / α_min) * sqrt(2.0 * Float64(nv_max))
                a_stiff > max_acc && (max_acc = a_stiff)
            end
        end

        max_stiff = max(sqrt(max(0.0, wp2_sum)), max_rot, max_acc)
        if AMReX.parallel_nprocs() > 1
            max_stiff = Float64(AMReX.parallel_reduce_max_real(max_stiff))
        end
        if max_stiff > 0.0
            dt = min(dt, Float64(cfl) / max_stiff)
        end
    end

    if max_coll > 0.0
        dt = min(dt, 1.5 / max_coll)
    end
    return dt
end

# ---- Helpers for EM MultiFabs and SpeciesState arrays ----
@inline _em_tuple(f::MaxwellFields) = (f.Ex, f.Ey, f.Ez, f.Bx, f.By, f.Bz)
@inline _em0_tuple(f::MaxwellFields) = (f.Ex0, f.Ey0, f.Ez0, f.Bx0, f.By0, f.Bz0)
@inline _em_rhs_tuple(f::MaxwellFields) = (f.rhs_Ex, f.rhs_Ey, f.rhs_Ez, f.rhs_Bx, f.rhs_By, f.rhs_Bz)
@inline _glm_tuple(f::MaxwellFields) = (f.psi_B, f.phi_E)
@inline _glm0_tuple(f::MaxwellFields) = (f.psi_B0, f.phi_E0)
@inline _glm_rhs_tuple(f::MaxwellFields) = (f.rhs_psi_B, f.rhs_phi_E)

function _save_base_state!(sim)
    em = _em_tuple(sim.fields)
    em0 = _em0_tuple(sim.fields)
    nn = sim.fields.n_nodes
    for c in 1:6
        AMReX.copy!(em0[c], em[c], 0, 0, nn, 0)
    end
    if sim.glm_ch > 0.0 || sim.glm_ce > 0.0
        glm = _glm_tuple(sim.fields)
        glm0 = _glm0_tuple(sim.fields)
        AMReX.copy!(glm0[1], glm[1], 0, 0, nn, 0)
        AMReX.copy!(glm0[2], glm[2], 0, 0, nn, 0)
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
        C::AbstractArray{FT}, C0::AbstractArray{FT}, R::AbstractArray{FT},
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
    if sim.grid.is_gpu
        _gpu_stage_combine!(sim.grid, sim, a, b, c_dt)
        return nothing
    end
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
    if sim.glm_ch > 0.0 || sim.glm_ce > 0.0
        glm = _glm_tuple(sim.fields)
        glm0 = _glm0_tuple(sim.fields)
        grhs = _glm_rhs_tuple(sim.fields)
        AMReX.each_fab(glm[1]) do mfi, vbx, psi
            rx, ry, rz = AMReX.bounds(vbx)
            _combine_em_fab!(psi, AMReX.array4(glm0[1], mfi), AMReX.array4(grhs[1], mfi), rx, ry, rz, nn, a, b, c_dt)
            _combine_em_fab!(AMReX.array4(glm[2], mfi), AMReX.array4(glm0[2], mfi), AMReX.array4(grhs[2], mfi), rx, ry, rz, nn, a, b, c_dt)
        end
    end
    for st in sim.species_states, patch in st.patches
        C = patch.C
        FT = eltype(C)
        _combine_species_stage!(C, patch.C0, patch.rhs, FT(a), FT(b), FT(c_dt))
    end
    return nothing
end

# Reusable multi-stage RK buffer cache (lazily populated on first step)
struct RKStageCache{FT <: AbstractFloat, ArrT <: AbstractArray{FT}}
    k_em::Vector{NTuple{6, AMReX.JlMultiFabAllocated}}
    k_glm::Vector{NTuple{2, AMReX.JlMultiFabAllocated}}
    k_sp::Vector{Vector{Vector{ArrT}}}
    err_buf::Vector{Float64}
    cfl_buf::Vector{Float64}
    fsal_valid::Base.RefValue{Bool}
    fsal_step::Base.RefValue{Int}
    fsal_t::Base.RefValue{Float64}
end

RKStageCache{FT, ArrT}() where {FT <: AbstractFloat, ArrT <: AbstractArray{FT}} =
    RKStageCache{FT, ArrT}(
        NTuple{6, AMReX.JlMultiFabAllocated}[],
        NTuple{2, AMReX.JlMultiFabAllocated}[],
        Vector{Vector{ArrT}}[],
        zeros(Float64, 2),
        zeros(Float64, 4),
        Ref(false), Ref(-1), Ref(NaN),
    )

RKStageCache{FT}() where {FT <: AbstractFloat} = RKStageCache{FT, Array{FT, 7}}()

# Clone a 6-tuple of MultiFabs and per-species arrays for multi-stage RK methods
function _alloc_em_stage(grid::HermiteGrid, nn::Int)
    return ntuple(_ -> _alloc_em_mf(grid, nn, 0), Val(6))
end

function _alloc_glm_stage(grid::HermiteGrid, nn::Int)
    return ntuple(_ -> _alloc_em_mf(grid, nn, 0), Val(2))
end

function _alloc_sp_stage(species_states::Vector{SpeciesState{ND, FT, A7, A6}}) where {ND, FT, A7, A6}
    return Vector{A7}[A7[similar(p.C) for p in st.patches] for st in species_states]
end

function _alloc_sp_stage(species_states::Vector{SparseSpeciesState{ND, FT, A5, A4}}) where {ND, FT, A5, A4}
    return Vector{A5}[A5[similar(p.C) for p in st.patches] for st in species_states]
end

function _alloc_sp_stage(species_states::AbstractVector{<:AbstractSpeciesState{ND, FT}}) where {ND, FT}
    return Vector{AbstractArray{FT}}[AbstractArray{FT}[similar(p.C) for p in st.patches] for st in species_states]
end

function _ensure_rk_stages!(sim, n::Int)
    cache = sim.rk_cache
    while length(cache.k_em) < n
        push!(cache.k_em, _alloc_em_stage(sim.grid, sim.fields.n_nodes))
        push!(cache.k_sp, _alloc_sp_stage(sim.species_states))
    end
    if sim.glm_ch > 0.0 || sim.glm_ce > 0.0
        while length(cache.k_glm) < n
            push!(cache.k_glm, _alloc_glm_stage(sim.grid, sim.fields.n_nodes))
        end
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

function _copy_glm_rhs_to_stage!(k_glm, sim)
    grhs = _glm_rhs_tuple(sim.fields)
    nn = sim.fields.n_nodes
    AMReX.copy!(k_glm[1], grhs[1], 0, 0, nn, 0)
    AMReX.copy!(k_glm[2], grhs[2], 0, 0, nn, 0)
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
        C::AbstractArray{FT}, C0::AbstractArray{FT},
        ks::Tuple, ws::NTuple{M, FT},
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
    if sim.grid.is_gpu
        _gpu_set_from_stages!(sim.grid, sim, dt, weights, k_em_list, k_sp_list)
        return nothing
    end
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

function _set_glm_from_stages!(sim, dt::Float64, weights::NTuple{M, Float64}, k_glm_list) where {M}
    if sim.grid.is_gpu
        _gpu_set_glm_from_stages!(sim.grid, sim, dt, weights, k_glm_list)
        return nothing
    end
    glm = _glm_tuple(sim.fields)
    glm0 = _glm0_tuple(sim.fields)
    nn = sim.fields.n_nodes
    ws_f64 = ntuple(m -> weights[m] * dt, Val(M))
    AMReX.each_fab(glm[1]) do mfi, vbx, psi
        rx, ry, rz = AMReX.bounds(vbx)
        _set_em_fab!(psi, AMReX.array4(glm0[1], mfi), ntuple(m -> AMReX.array4(k_glm_list[m][1], mfi), Val(M)), ws_f64, rx, ry, rz, nn)
        _set_em_fab!(AMReX.array4(glm[2], mfi), AMReX.array4(glm0[2], mfi), ntuple(m -> AMReX.array4(k_glm_list[m][2], mfi), Val(M)), ws_f64, rx, ry, rz, nn)
    end
    return nothing
end

"""
    ssprk3_step!(sim, dt)

Advance `sim` by `dt` using the 3-stage 3rd-order Strong-Stability-Preserving
Runge-Kutta (Shu-Osher) method.
"""
function _ssprk3_step_impl!(
        sim,
        dt::Float64,
        ext_em_bc_cb,
        ext_trace_bc_cb,
        rhs_post_cb,
        active_mask::Union{Nothing, AMReX.JliMultiFab},
    )::Float64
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

function ssprk3_step!(
        sim,
        dt::Float64;
        ext_em_bc_cb = nothing,
        ext_trace_bc_cb = nothing,
        rhs_post_cb = nothing,
        active_mask::Union{Nothing, AMReX.JliMultiFab} = nothing,
    )::Float64
    if sim.grid.is_gpu && !_IN_GPU_STREAM[]
        return _with_gpu_stream(sim.grid; sync_on_exit = true) do
            _ssprk3_step_impl!(sim, dt, ext_em_bc_cb, ext_trace_bc_cb, rhs_post_cb, active_mask)
        end
    end
    return _ssprk3_step_impl!(sim, dt, ext_em_bc_cb, ext_trace_bc_cb, rhs_post_cb, active_mask)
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
    if sim.grid.is_gpu
        return _gpu_bs32_adaptive_error_norm(
            sim.grid, sim, dt_try, rtol, atol,
            k1_em, k2_em, k3_em, k1_sp, k2_sp, k3_sp,
        )
    end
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
    if sim.grid.is_gpu
        return _gpu_rkf45_error_norm(
            sim.grid, sim, dt_try, rtol, atol,
            k1_em, k3_em, k4_em, k5_em, k6_em,
            k1_sp, k3_sp, k4_sp, k5_sp, k6_sp,
        )
    end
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
    if sim.grid.is_gpu && !_IN_GPU_STREAM[]
        return _with_gpu_stream(sim.grid; sync_on_exit = true) do
            _bs32_step_impl!(sim, dt, adaptive, rtol, atol, ext_em_bc_cb, ext_trace_bc_cb, rhs_post_cb, active_mask)
        end
    end
    return _bs32_step_impl!(sim, dt, adaptive, rtol, atol, ext_em_bc_cb, ext_trace_bc_cb, rhs_post_cb, active_mask)
end

function _bs32_step_impl!(
        sim,
        dt::Float64,
        adaptive::Bool,
        rtol::Float64,
        atol::Float64,
        ext_em_bc_cb,
        ext_trace_bc_cb,
        rhs_post_cb,
        active_mask::Union{Nothing, AMReX.JliMultiFab},
    )::Float64
    k_em, k_sp = _ensure_rk_stages!(sim, 3)
    k1_em, k2_em, k3_em = k_em[1], k_em[2], k_em[3]
    k1_sp, k2_sp, k3_sp = k_sp[1], k_sp[2], k_sp[3]
    use_glm = sim.glm_ch > 0.0 || sim.glm_ce > 0.0
    k_glm = sim.rk_cache.k_glm
    cache = sim.rk_cache
    no_cbs = ext_em_bc_cb === nothing && ext_trace_bc_cb === nothing && rhs_post_cb === nothing && active_mask === nothing
    can_fsal = adaptive && no_cbs && cache.fsal_valid[] && cache.fsal_step[] == sim.step && cache.fsal_t[] == sim.t

    _save_base_state!(sim)
    if !can_fsal
        compute_rhs!(sim; ext_em_bc_cb = ext_em_bc_cb, ext_trace_bc_cb = ext_trace_bc_cb, rhs_post_cb = rhs_post_cb, active_mask = active_mask)
        _copy_rhs_to_stage!(k1_em, k1_sp, sim)
        use_glm && _copy_glm_rhs_to_stage!(k_glm[1], sim)
    end

    dt_try = dt
    while true
        # Stage 2: U2 = U0 + (1/2) dt * k1
        _set_from_stages!(sim, dt_try, (0.5,), (k1_em,), (k1_sp,))
        use_glm && _set_glm_from_stages!(sim, dt_try, (0.5,), (k_glm[1],))
        compute_rhs!(sim; ext_em_bc_cb = ext_em_bc_cb, ext_trace_bc_cb = ext_trace_bc_cb, rhs_post_cb = rhs_post_cb, active_mask = active_mask)
        _copy_rhs_to_stage!(k2_em, k2_sp, sim)
        use_glm && _copy_glm_rhs_to_stage!(k_glm[2], sim)

        # Stage 3: U3 = U0 + (3/4) dt * k2
        _set_from_stages!(sim, dt_try, (0.75,), (k2_em,), (k2_sp,))
        use_glm && _set_glm_from_stages!(sim, dt_try, (0.75,), (k_glm[2],))
        compute_rhs!(sim; ext_em_bc_cb = ext_em_bc_cb, ext_trace_bc_cb = ext_trace_bc_cb, rhs_post_cb = rhs_post_cb, active_mask = active_mask)
        _copy_rhs_to_stage!(k3_em, k3_sp, sim)
        use_glm && _copy_glm_rhs_to_stage!(k_glm[3], sim)

        # 3rd-order solution: U_new = U0 + dt * (2/9 k1 + 1/3 k2 + 4/9 k3)
        _set_from_stages!(
            sim, dt_try, (2.0 / 9.0, 1.0 / 3.0, 4.0 / 9.0),
            (k1_em, k2_em, k3_em), (k1_sp, k2_sp, k3_sp)
        )
        use_glm && _set_glm_from_stages!(sim, dt_try, (2.0 / 9.0, 1.0 / 3.0, 4.0 / 9.0), (k_glm[1], k_glm[2], k_glm[3]))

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
                use_glm && _copy_glm_rhs_to_stage!(k_glm[1], sim)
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
    )::Float64
    if sim.grid.is_gpu && !_IN_GPU_STREAM[]
        return _with_gpu_stream(sim.grid; sync_on_exit = true) do
            _rk4_step_impl!(sim, dt, ext_em_bc_cb, ext_trace_bc_cb, rhs_post_cb, active_mask)
        end
    end
    return _rk4_step_impl!(sim, dt, ext_em_bc_cb, ext_trace_bc_cb, rhs_post_cb, active_mask)
end

function _rk4_step_impl!(
        sim,
        dt::Float64,
        ext_em_bc_cb,
        ext_trace_bc_cb,
        rhs_post_cb,
        active_mask::Union{Nothing, AMReX.JliMultiFab},
    )::Float64
    k_em, k_sp = _ensure_rk_stages!(sim, 4)
    k1_em, k2_em, k3_em, k4_em = k_em[1], k_em[2], k_em[3], k_em[4]
    k1_sp, k2_sp, k3_sp, k4_sp = k_sp[1], k_sp[2], k_sp[3], k_sp[4]
    use_glm = sim.glm_ch > 0.0 || sim.glm_ce > 0.0
    k_glm = sim.rk_cache.k_glm

    _save_base_state!(sim)

    compute_rhs!(sim; ext_em_bc_cb = ext_em_bc_cb, ext_trace_bc_cb = ext_trace_bc_cb, rhs_post_cb = rhs_post_cb, active_mask = active_mask)
    _copy_rhs_to_stage!(k1_em, k1_sp, sim)
    use_glm && _copy_glm_rhs_to_stage!(k_glm[1], sim)

    _set_from_stages!(sim, dt, (0.5,), (k1_em,), (k1_sp,))
    use_glm && _set_glm_from_stages!(sim, dt, (0.5,), (k_glm[1],))
    compute_rhs!(sim; ext_em_bc_cb = ext_em_bc_cb, ext_trace_bc_cb = ext_trace_bc_cb, rhs_post_cb = rhs_post_cb, active_mask = active_mask)
    _copy_rhs_to_stage!(k2_em, k2_sp, sim)
    use_glm && _copy_glm_rhs_to_stage!(k_glm[2], sim)

    _set_from_stages!(sim, dt, (0.5,), (k2_em,), (k2_sp,))
    use_glm && _set_glm_from_stages!(sim, dt, (0.5,), (k_glm[2],))
    compute_rhs!(sim; ext_em_bc_cb = ext_em_bc_cb, ext_trace_bc_cb = ext_trace_bc_cb, rhs_post_cb = rhs_post_cb, active_mask = active_mask)
    _copy_rhs_to_stage!(k3_em, k3_sp, sim)
    use_glm && _copy_glm_rhs_to_stage!(k_glm[3], sim)

    _set_from_stages!(sim, dt, (1.0,), (k3_em,), (k3_sp,))
    use_glm && _set_glm_from_stages!(sim, dt, (1.0,), (k_glm[3],))
    compute_rhs!(sim; ext_em_bc_cb = ext_em_bc_cb, ext_trace_bc_cb = ext_trace_bc_cb, rhs_post_cb = rhs_post_cb, active_mask = active_mask)
    _copy_rhs_to_stage!(k4_em, k4_sp, sim)
    use_glm && _copy_glm_rhs_to_stage!(k_glm[4], sim)

    _set_from_stages!(
        sim, dt, (1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0),
        (k1_em, k2_em, k3_em, k4_em), (k1_sp, k2_sp, k3_sp, k4_sp),
    )
    use_glm && _set_glm_from_stages!(
        sim, dt, (1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0),
        (k_glm[1], k_glm[2], k_glm[3], k_glm[4]),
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
    if sim.grid.is_gpu && !_IN_GPU_STREAM[]
        return _with_gpu_stream(sim.grid; sync_on_exit = true) do
            _rkf45_step_impl!(sim, dt, adaptive, rtol, atol, ext_em_bc_cb, ext_trace_bc_cb, rhs_post_cb, active_mask)
        end
    end
    return _rkf45_step_impl!(sim, dt, adaptive, rtol, atol, ext_em_bc_cb, ext_trace_bc_cb, rhs_post_cb, active_mask)
end

function _rkf45_step_impl!(
        sim,
        dt::Float64,
        adaptive::Bool,
        rtol::Float64,
        atol::Float64,
        ext_em_bc_cb,
        ext_trace_bc_cb,
        rhs_post_cb,
        active_mask::Union{Nothing, AMReX.JliMultiFab},
    )::Float64
    k_em, k_sp = _ensure_rk_stages!(sim, 6)
    k1_em, k2_em, k3_em, k4_em, k5_em, k6_em = k_em[1], k_em[2], k_em[3], k_em[4], k_em[5], k_em[6]
    k1_sp, k2_sp, k3_sp, k4_sp, k5_sp, k6_sp = k_sp[1], k_sp[2], k_sp[3], k_sp[4], k_sp[5], k_sp[6]
    use_glm = sim.glm_ch > 0.0 || sim.glm_ce > 0.0
    k_glm = sim.rk_cache.k_glm
    sim.rk_cache.fsal_valid[] = false

    _save_base_state!(sim)

    compute_rhs!(sim; ext_em_bc_cb = ext_em_bc_cb, ext_trace_bc_cb = ext_trace_bc_cb, rhs_post_cb = rhs_post_cb, active_mask = active_mask)
    _copy_rhs_to_stage!(k1_em, k1_sp, sim)
    use_glm && _copy_glm_rhs_to_stage!(k_glm[1], sim)

    dt_try = dt
    while true
        _set_from_stages!(sim, dt_try, (1.0 / 4.0,), (k1_em,), (k1_sp,))
        use_glm && _set_glm_from_stages!(sim, dt_try, (1.0 / 4.0,), (k_glm[1],))
        compute_rhs!(sim; ext_em_bc_cb = ext_em_bc_cb, ext_trace_bc_cb = ext_trace_bc_cb, rhs_post_cb = rhs_post_cb, active_mask = active_mask)
        _copy_rhs_to_stage!(k2_em, k2_sp, sim)
        use_glm && _copy_glm_rhs_to_stage!(k_glm[2], sim)

        _set_from_stages!(sim, dt_try, (3.0 / 32.0, 9.0 / 32.0), (k1_em, k2_em), (k1_sp, k2_sp))
        use_glm && _set_glm_from_stages!(sim, dt_try, (3.0 / 32.0, 9.0 / 32.0), (k_glm[1], k_glm[2]))
        compute_rhs!(sim; ext_em_bc_cb = ext_em_bc_cb, ext_trace_bc_cb = ext_trace_bc_cb, rhs_post_cb = rhs_post_cb, active_mask = active_mask)
        _copy_rhs_to_stage!(k3_em, k3_sp, sim)
        use_glm && _copy_glm_rhs_to_stage!(k_glm[3], sim)

        _set_from_stages!(
            sim, dt_try, (1932.0 / 2197.0, -7200.0 / 2197.0, 7296.0 / 2197.0),
            (k1_em, k2_em, k3_em), (k1_sp, k2_sp, k3_sp)
        )
        use_glm && _set_glm_from_stages!(
            sim, dt_try, (1932.0 / 2197.0, -7200.0 / 2197.0, 7296.0 / 2197.0),
            (k_glm[1], k_glm[2], k_glm[3]),
        )
        compute_rhs!(sim; ext_em_bc_cb = ext_em_bc_cb, ext_trace_bc_cb = ext_trace_bc_cb, rhs_post_cb = rhs_post_cb, active_mask = active_mask)
        _copy_rhs_to_stage!(k4_em, k4_sp, sim)
        use_glm && _copy_glm_rhs_to_stage!(k_glm[4], sim)

        _set_from_stages!(
            sim, dt_try, (439.0 / 216.0, -8.0, 3680.0 / 513.0, -845.0 / 4104.0),
            (k1_em, k2_em, k3_em, k4_em), (k1_sp, k2_sp, k3_sp, k4_sp)
        )
        use_glm && _set_glm_from_stages!(
            sim, dt_try, (439.0 / 216.0, -8.0, 3680.0 / 513.0, -845.0 / 4104.0),
            (k_glm[1], k_glm[2], k_glm[3], k_glm[4]),
        )
        compute_rhs!(sim; ext_em_bc_cb = ext_em_bc_cb, ext_trace_bc_cb = ext_trace_bc_cb, rhs_post_cb = rhs_post_cb, active_mask = active_mask)
        _copy_rhs_to_stage!(k5_em, k5_sp, sim)
        use_glm && _copy_glm_rhs_to_stage!(k_glm[5], sim)

        _set_from_stages!(
            sim, dt_try, (-8.0 / 27.0, 2.0, -3544.0 / 2565.0, 1859.0 / 4104.0, -11.0 / 40.0),
            (k1_em, k2_em, k3_em, k4_em, k5_em), (k1_sp, k2_sp, k3_sp, k4_sp, k5_sp)
        )
        use_glm && _set_glm_from_stages!(
            sim, dt_try, (-8.0 / 27.0, 2.0, -3544.0 / 2565.0, 1859.0 / 4104.0, -11.0 / 40.0),
            (k_glm[1], k_glm[2], k_glm[3], k_glm[4], k_glm[5]),
        )
        compute_rhs!(sim; ext_em_bc_cb = ext_em_bc_cb, ext_trace_bc_cb = ext_trace_bc_cb, rhs_post_cb = rhs_post_cb, active_mask = active_mask)
        _copy_rhs_to_stage!(k6_em, k6_sp, sim)
        use_glm && _copy_glm_rhs_to_stage!(k_glm[6], sim)

        # 5th-order weights: 16/135 k1 + 6656/12825 k3 + 28561/56430 k4 - 9/50 k5 + 2/55 k6
        _set_from_stages!(
            sim, dt_try,
            (16.0 / 135.0, 6656.0 / 12825.0, 28561.0 / 56430.0, -9.0 / 50.0, 2.0 / 55.0),
            (k1_em, k3_em, k4_em, k5_em, k6_em),
            (k1_sp, k3_sp, k4_sp, k5_sp, k6_sp),
        )
        use_glm && _set_glm_from_stages!(
            sim, dt_try,
            (16.0 / 135.0, 6656.0 / 12825.0, 28561.0 / 56430.0, -9.0 / 50.0, 2.0 / 55.0),
            (k_glm[1], k_glm[3], k_glm[4], k_glm[5], k_glm[6]),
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

# ------------------------------------------------------------------------------
# Stiff IMEX ARS(2,2,2) and Strang-IMEX Split Integrators
# ------------------------------------------------------------------------------

function _set_imex_em!(
        sim, dt::Float64,
        w_em::NTuple{M, Float64}, k_em_list,
        k_glm_list, use_glm::Bool,
    ) where {M}
    _set_from_stages!(sim, dt, w_em, k_em_list, ())
    if use_glm
        _set_glm_from_stages!(sim, dt, w_em, k_glm_list)
    end
    return nothing
end

@inline function _set_species_only_from_stages!(
        species_states, dt::Float64,
        ks_list, ws::NTuple{M, Float64},
    ) where {M}
    ws_f64 = ntuple(m -> ws[m] * dt, Val(M))
    for (s, st) in enumerate(species_states), (p, patch) in enumerate(st.patches)
        C = patch.C
        FT = eltype(C)
        ks = ntuple(m -> ks_list[m][s][p], Val(M))
        w_ft = ntuple(m -> FT(ws_f64[m]), Val(M))
        _set_species_from_stages!(C, patch.C0, ks, w_ft)
    end
    return nothing
end

"""
    imex_ars222_step!(sim, dt; ...) -> dt

Advance `sim` by `dt` using the 2nd-order L-stable Ascher–Ruuth–Spiteri IMEX
Runge-Kutta scheme `ARS(2,2,2)`. Spatial Maxwell DG and Vlasov streaming terms
are integrated explicitly while node-local stiff Lorentz acceleration `(E + v × B)`
and artificial collisions are integrated implicitly per GLL node with zero MPI
communication inside the implicit solves.
"""
function _imex_diff_scale!(
        grid::HermiteGrid, K::AbstractArray{FT}, C::AbstractArray{FT}, inv_ft::FT,
    ) where {FT}
    if grid.is_gpu
        _gpu_imex_diff_scale!(grid, K, C, Float64(inv_ft))
        return nothing
    end
    @inbounds @simd for idx in eachindex(C)
        K[idx] = (C[idx] - K[idx]) * inv_ft
    end
    return nothing
end

function _imex_add_save!(
        grid::HermiteGrid, C::AbstractArray{FT}, K::AbstractArray{FT}, R::AbstractArray{FT}, dt1g_ft::FT,
    ) where {FT}
    if grid.is_gpu
        _gpu_imex_add_save!(grid, C, K, R, Float64(dt1g_ft))
        return nothing
    end
    @inbounds @simd for idx in eachindex(C)
        c_rhs = C[idx] + dt1g_ft * K[idx]
        C[idx] = c_rhs
        R[idx] = c_rhs
    end
    return nothing
end

function _imex_add2!(
        grid::HermiteGrid, C::AbstractArray{FT}, K1::AbstractArray{FT}, K2::AbstractArray{FT}, w1::FT, w2::FT,
    ) where {FT}
    if grid.is_gpu
        _gpu_imex_add2!(grid, C, K1, K2, Float64(w1), Float64(w2))
        return nothing
    end
    @inbounds @simd for idx in eachindex(C)
        C[idx] += w1 * K1[idx] + w2 * K2[idx]
    end
    return nothing
end

function _strang_midpoint_update!(grid::HermiteGrid, C::AbstractArray{FT}, C0::AbstractArray{FT}) where {FT}
    if grid.is_gpu
        _gpu_strang_midpoint_update!(grid, C, C0)
        return nothing
    end
    @inbounds @simd for idx in eachindex(C)
        C[idx] = 2 * C[idx] - C0[idx]
    end
    return nothing
end

function _strang_sdirk_update!(grid::HermiteGrid, C::AbstractArray{FT}, C0::AbstractArray{FT}, f_ft::FT) where {FT}
    if grid.is_gpu
        _gpu_strang_sdirk_update!(grid, C, C0, Float64(f_ft))
        return nothing
    end
    @inbounds @simd for idx in eachindex(C)
        C[idx] = C0[idx] + f_ft * (C[idx] - C0[idx])
    end
    return nothing
end

function imex_ars222_step!(
        sim,
        dt::Float64;
        ext_em_bc_cb = nothing,
        ext_trace_bc_cb = nothing,
        rhs_post_cb = nothing,
        active_mask::Union{Nothing, AMReX.JliMultiFab} = nothing,
    )::Float64
    if sim.grid.is_gpu && !_IN_GPU_STREAM[]
        return _with_gpu_stream(sim.grid; sync_on_exit = true) do
            _imex_ars222_step_impl!(sim, dt, ext_em_bc_cb, ext_trace_bc_cb, rhs_post_cb, active_mask)
        end
    end
    return _imex_ars222_step_impl!(sim, dt, ext_em_bc_cb, ext_trace_bc_cb, rhs_post_cb, active_mask)
end

function _imex_ars222_step_impl!(
        sim,
        dt::Float64,
        ext_em_bc_cb,
        ext_trace_bc_cb,
        rhs_post_cb,
        active_mask::Union{Nothing, AMReX.JliMultiFab},
    )::Float64
    γ = 1.0 - inv(sqrt(2.0))
    δ = 1.0 - 1.0 / (2.0 * γ)
    use_glm = sim.glm_ch > 0.0 || sim.glm_ce > 0.0
    grid = sim.grid

    k_em, k_sp = _ensure_rk_stages!(sim, 5)
    kE1_em, kE2_em, kE3_em = k_em[1], k_em[2], k_em[3]
    kE1_sp, kE2_sp, kE3_sp = k_sp[1], k_sp[2], k_sp[3]
    kI1_sp, kI2_sp = k_sp[4], k_sp[5]
    k_glm = sim.rk_cache.k_glm

    _save_base_state!(sim)

    # 1. Explicit RHS at U^n
    compute_explicit_rhs!(
        sim; ext_em_bc_cb = ext_em_bc_cb, ext_trace_bc_cb = ext_trace_bc_cb,
        rhs_post_cb = rhs_post_cb, active_mask = active_mask,
    )
    _copy_rhs_to_stage!(kE1_em, kE1_sp, sim)
    use_glm && _copy_glm_rhs_to_stage!(k_glm[1], sim)

    # 2. Implicit Stage 1: EM^(1) = EM0 + γ dt kE1_EM; (I - γ dt L_local) C^(1) = C0 + γ dt kE1_C
    _set_from_stages!(sim, dt, (γ,), (kE1_em,), (kE1_sp,))
    use_glm && _set_glm_from_stages!(sim, dt, (γ,), (k_glm[1],))
    dt_g = γ * dt
    inv_dt_g = inv(dt_g)
    for (s, st) in enumerate(sim.species_states)
        for (p, patch) in enumerate(st.patches)
            copyto!(kI1_sp[s][p], patch.C)
        end
        _solve_vlasov_local_implicit!(st, sim.fields, grid, dt_g; wpe_wce = sim.wpe_wce, active_mask = active_mask)
        for (p, patch) in enumerate(st.patches)
            C = patch.C
            _imex_diff_scale!(grid, kI1_sp[s][p], C, eltype(C)(inv_dt_g))
        end
    end

    # 3. Explicit RHS at U^(1)
    compute_explicit_rhs!(
        sim; ext_em_bc_cb = ext_em_bc_cb, ext_trace_bc_cb = ext_trace_bc_cb,
        rhs_post_cb = rhs_post_cb, active_mask = active_mask,
    )
    _copy_rhs_to_stage!(kE2_em, kE2_sp, sim)
    use_glm && _copy_glm_rhs_to_stage!(k_glm[2], sim)

    # 4. Implicit Stage 2:
    #    EM^(2) = EM0 + dt (δ kE1 + (1 - δ) kE2)
    #    C_rhs^(2) = C0 + dt (δ kE1 + (1 - δ) kE2 + (1 - γ) kI1)
    _set_from_stages!(
        sim, dt, (δ, 1.0 - δ),
        (kE1_em, kE2_em), (kE1_sp, kE2_sp),
    )
    use_glm && _set_glm_from_stages!(sim, dt, (δ, 1.0 - δ), (k_glm[1], k_glm[2]))
    dt_1g = (1.0 - γ) * dt
    for (s, st) in enumerate(sim.species_states)
        for (p, patch) in enumerate(st.patches)
            C = patch.C
            _imex_add_save!(grid, C, kI1_sp[s][p], kI2_sp[s][p], eltype(C)(dt_1g))
        end
        _solve_vlasov_local_implicit!(st, sim.fields, grid, dt_g; wpe_wce = sim.wpe_wce, active_mask = active_mask)
        for (p, patch) in enumerate(st.patches)
            C = patch.C
            _imex_diff_scale!(grid, kI2_sp[s][p], C, eltype(C)(inv_dt_g))
        end
    end

    # 5. Stiffly accurate final update using F_E(U^(2))
    compute_explicit_rhs!(
        sim; ext_em_bc_cb = ext_em_bc_cb, ext_trace_bc_cb = ext_trace_bc_cb,
        rhs_post_cb = rhs_post_cb, active_mask = active_mask,
    )
    _copy_rhs_to_stage!(kE3_em, kE3_sp, sim)
    use_glm && _copy_glm_rhs_to_stage!(k_glm[3], sim)

    _set_from_stages!(
        sim, dt, (1.0 - γ, γ),
        (kE2_em, kE3_em), (kE2_sp, kE3_sp),
    )
    use_glm && _set_glm_from_stages!(sim, dt, (1.0 - γ, γ), (k_glm[2], k_glm[3]))
    for (s, st) in enumerate(sim.species_states), (p, patch) in enumerate(st.patches)
        C = patch.C
        FT = eltype(C)
        _imex_add2!(grid, C, kI1_sp[s][p], kI2_sp[s][p], FT((1.0 - γ) * dt), FT(γ * dt))
    end

    sim.rk_cache.fsal_valid[] = false
    sim.t += dt
    sim.step += 1
    return dt
end

function _explicit_half_heun!(
        sim, dt_half::Float64, k_em, k_sp, k_glm, use_glm::Bool;
        ext_em_bc_cb = nothing,
        ext_trace_bc_cb = nothing,
        rhs_post_cb = nothing,
        active_mask::Union{Nothing, AMReX.JliMultiFab} = nothing,
    )
    _save_base_state!(sim)
    compute_explicit_rhs!(
        sim; ext_em_bc_cb = ext_em_bc_cb, ext_trace_bc_cb = ext_trace_bc_cb,
        rhs_post_cb = rhs_post_cb, active_mask = active_mask,
    )
    _copy_rhs_to_stage!(k_em[1], k_sp[1], sim)
    use_glm && _copy_glm_rhs_to_stage!(k_glm[1], sim)

    _set_from_stages!(sim, dt_half, (1.0,), (k_em[1],), (k_sp[1],))
    use_glm && _set_glm_from_stages!(sim, dt_half, (1.0,), (k_glm[1],))
    compute_explicit_rhs!(
        sim; ext_em_bc_cb = ext_em_bc_cb, ext_trace_bc_cb = ext_trace_bc_cb,
        rhs_post_cb = rhs_post_cb, active_mask = active_mask,
    )
    _copy_rhs_to_stage!(k_em[2], k_sp[2], sim)
    use_glm && _copy_glm_rhs_to_stage!(k_glm[2], sim)

    _set_from_stages!(sim, dt_half, (0.5, 0.5), (k_em[1], k_em[2]), (k_sp[1], k_sp[2]))
    use_glm && _set_glm_from_stages!(sim, dt_half, (0.5, 0.5), (k_glm[1], k_glm[2]))
    return nothing
end

"""
    strang_imex_step!(sim, dt; local_scheme=:midpoint, ...) -> dt

Advance `sim` by `dt` via symmetric Strang splitting:
`L_explicit(dt/2) ∘ L_local_implicit(dt) ∘ L_explicit(dt/2)`,
using 2nd-order SSP-RK2 (Heun) for Maxwell + Vlasov streaming and an
unconditionally A-stable node-local implicit solver (`:midpoint`, `:sdirk2`, or
`:backward_euler`) for stiff cyclotron rotation and collisions.
"""
function strang_imex_step!(
        sim,
        dt::Float64;
        local_scheme::Symbol = :midpoint,
        ext_em_bc_cb = nothing,
        ext_trace_bc_cb = nothing,
        rhs_post_cb = nothing,
        active_mask::Union{Nothing, AMReX.JliMultiFab} = nothing,
    )::Float64
    if sim.grid.is_gpu && !_IN_GPU_STREAM[]
        return _with_gpu_stream(sim.grid; sync_on_exit = true) do
            _strang_imex_step_impl!(sim, dt, local_scheme, ext_em_bc_cb, ext_trace_bc_cb, rhs_post_cb, active_mask)
        end
    end
    return _strang_imex_step_impl!(sim, dt, local_scheme, ext_em_bc_cb, ext_trace_bc_cb, rhs_post_cb, active_mask)
end

function _strang_imex_step_impl!(
        sim,
        dt::Float64,
        local_scheme::Symbol,
        ext_em_bc_cb,
        ext_trace_bc_cb,
        rhs_post_cb,
        active_mask::Union{Nothing, AMReX.JliMultiFab},
    )::Float64
    local_scheme in (:midpoint, :sdirk2, :backward_euler) ||
        throw(ArgumentError("Unsupported local_scheme :$local_scheme (use :midpoint, :sdirk2, or :backward_euler)"))
    use_glm = sim.glm_ch > 0.0 || sim.glm_ce > 0.0
    k_em, k_sp = _ensure_rk_stages!(sim, 2)
    k_glm = sim.rk_cache.k_glm

    # 1. Explicit half-step
    _explicit_half_heun!(
        sim, 0.5 * dt, k_em, k_sp, k_glm, use_glm;
        ext_em_bc_cb = ext_em_bc_cb, ext_trace_bc_cb = ext_trace_bc_cb,
        rhs_post_cb = rhs_post_cb, active_mask = active_mask,
    )

    # 2. Node-local implicit full step
    grid = sim.grid
    if local_scheme === :backward_euler
        for st in sim.species_states
            _solve_vlasov_local_implicit!(st, sim.fields, grid, dt; wpe_wce = sim.wpe_wce, active_mask = active_mask)
        end
    elseif local_scheme === :midpoint
        for st in sim.species_states
            for patch in st.patches
                copyto!(patch.C0, patch.C)
            end
            _solve_vlasov_local_implicit!(st, sim.fields, grid, 0.5 * dt; wpe_wce = sim.wpe_wce, active_mask = active_mask)
            for patch in st.patches
                _strang_midpoint_update!(grid, patch.C, patch.C0)
            end
        end
    else # :sdirk2
        γ = 1.0 - inv(sqrt(2.0))
        fac_1g = (1.0 - γ) / γ
        for st in sim.species_states
            for patch in st.patches
                copyto!(patch.C0, patch.C)
            end
            _solve_vlasov_local_implicit!(st, sim.fields, grid, γ * dt; wpe_wce = sim.wpe_wce, active_mask = active_mask)
            for patch in st.patches
                C = patch.C
                _strang_sdirk_update!(grid, C, patch.C0, eltype(C)(fac_1g))
            end
            _solve_vlasov_local_implicit!(st, sim.fields, grid, γ * dt; wpe_wce = sim.wpe_wce, active_mask = active_mask)
        end
    end

    # 3. Explicit half-step
    _explicit_half_heun!(
        sim, 0.5 * dt, k_em, k_sp, k_glm, use_glm;
        ext_em_bc_cb = ext_em_bc_cb, ext_trace_bc_cb = ext_trace_bc_cb,
        rhs_post_cb = rhs_post_cb, active_mask = active_mask,
    )

    sim.rk_cache.fsal_valid[] = false
    sim.t += dt
    sim.step += 1
    return dt
end
