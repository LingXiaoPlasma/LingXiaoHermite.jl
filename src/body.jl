# ==============================================================================
# Conducting / Planetary Body Core + Reservoir Collar Configuration
# ==============================================================================

"""
    BodyConfig(; center=(0,0,0), R_body=1.0, R_collar=R_body, tau_core=1e-12,
               tau_collar_species=Float64[], c0_collar=Float64[], C_collar=[],
               sigma_par_collar=0.0, filter_strength=0.0,
               filter_strength_fields=filter_strength, n_floor=0.0)

Smooth immersed-body core and atmospheric/ionospheric reservoir collar for
global planetary magnetosphere simulations in `LingXiaoHermite`.

Inside `r <= R_body`, EM perturbations (`E`, `B1`, `ψ`, `φ`) and higher Hermite
moments are damped on timescale `tau_core` while species Hermite moments relax
toward `C_collar[s]` (or `c000 -> c0_collar[s]` when `C_collar[s]` is empty).
Across the collar `R_body < r < R_collar`, a smooth cosine taper
`w(r) = 0.5 * (1 + cos(π * (r - R_body) / (R_collar - R_body)))` relaxes species
moments toward the stationary reservoir Maxwellian and damps parallel electric
fields `E_∥` at rate `sigma_par_collar * w(r)`. When `filter_strength > 0`
(for species) or `filter_strength_fields > 0` (for Maxwell fields) and
`P >= 2`, applies an edge-preserving exponential modal DG filter each step.
When `n_floor > 0`, enforces a post-step minimum species number density `n_floor`.
"""
struct BodyConfig
    center::NTuple{3, Float64}
    R_body::Float64
    R_collar::Float64
    tau_core::Float64
    tau_collar_species::Vector{Float64}
    c0_collar::Vector{Float64}
    sigma_par_collar::Float64
    filter_strength::Float64
    filter_strength_fields::Float64
    C_collar::Vector{Vector{Float64}}
    n_floor::Float64
end

function BodyConfig(;
        center::NTuple{3, Real} = (0.0, 0.0, 0.0),
        R_body::Real = 1.0,
        R_collar::Real = R_body,
        tau_core::Real = 1.0e-12,
        tau_collar_species::AbstractVector{<:Real} = Float64[],
        c0_collar::AbstractVector{<:Real} = Float64[],
        C_collar::AbstractVector{<:AbstractVector{<:Real}} = Vector{Vector{Float64}}(),
        sigma_par_collar::Real = 0.0,
        filter_strength::Real = 0.0,
        filter_strength_fields::Real = filter_strength,
        n_floor::Real = 0.0,
    )
    rb = Float64(R_body)
    rc = Float64(R_collar)
    tc = Float64(tau_core)
    nf = Float64(n_floor)
    rb >= 0.0 || throw(ArgumentError("R_body must be >= 0, got $rb"))
    rc >= rb || throw(ArgumentError("R_collar ($rc) must be >= R_body ($rb)"))
    tc > 0.0 || throw(ArgumentError("tau_core must be > 0, got $tc"))
    nf >= 0.0 || throw(ArgumentError("n_floor must be >= 0, got $nf"))
    c_targets = Vector{Vector{Float64}}(undef, length(C_collar))
    for i in eachindex(C_collar)
        c_targets[i] = Float64[Float64(x) for x in C_collar[i]]
    end
    return BodyConfig(
        (Float64(center[1]), Float64(center[2]), Float64(center[3])),
        rb, rc, tc,
        Float64[Float64(x) for x in tau_collar_species],
        Float64[Float64(x) for x in c0_collar],
        Float64(sigma_par_collar),
        Float64(filter_strength),
        Float64(filter_strength_fields),
        c_targets,
        nf,
    )
end

@inline function _node_xyz(
        grid::HermiteGrid{ND}, ξ::SVector{P, Float64}, dx::NTuple{3, Float64},
        i::Int, j::Int, k::Int, s::Int,
    ) where {ND, P}
    plo = grid.prob_lo
    if ND == 1
        x = cell_node_coord(plo[1], dx[1], i, ξ[s])
        return (x, 0.0, 0.0)
    elseif ND == 2
        ax = (s - 1) % P + 1
        ay = (s - 1) ÷ P + 1
        x = cell_node_coord(plo[1], dx[1], i, ξ[ax])
        y = cell_node_coord(plo[2], dx[2], j, ξ[ay])
        return (x, y, 0.0)
    else
        ax = (s - 1) % P + 1
        rem = (s - 1) ÷ P
        ay = rem % P + 1
        az = rem ÷ P + 1
        x = cell_node_coord(plo[1], dx[1], i, ξ[ax])
        y = cell_node_coord(plo[2], dx[2], j, ξ[ay])
        z = cell_node_coord(plo[3], dx[3], k, ξ[az])
        return (x, y, z)
    end
end

@inline function _body_radius(x::Float64, y::Float64, z::Float64, body::BodyConfig, ::Val{1})
    return abs(x - body.center[1])
end
@inline function _body_radius(x::Float64, y::Float64, z::Float64, body::BodyConfig, ::Val{2})
    return hypot(x - body.center[1], y - body.center[2])
end
@inline function _body_radius(x::Float64, y::Float64, z::Float64, body::BodyConfig, ::Val{3})
    dx = x - body.center[1]
    dy = y - body.center[2]
    dz = z - body.center[3]
    return sqrt(dx * dx + dy * dy + dz * dz)
end

function _apply_body_fields!(
        fields::MaxwellFields{ND},
        grid::HermiteGrid{ND},
        basis_f64::GLLBasis{P, Float64},
        dx::NTuple{3, Float64},
        body::BodyConfig,
        dt::Float64;
        use_glm_B::Bool = false,
        use_glm_E::Bool = false,
    ) where {ND, P}
    nn = P^ND
    ξ = basis_f64.ξ
    rb = body.R_body
    rc = body.R_collar
    inv_span = rc > rb ? 1.0 / (rc - rb) : 0.0
    f_core = exp(-dt / body.tau_core)
    sigma_par = body.sigma_par_collar
    has_B0 = fields.has_B0[]

    AMReX.each_fab(fields.Ex) do mfi, vbx, ex
        ey = AMReX.array4(fields.Ey, mfi)
        ez = AMReX.array4(fields.Ez, mfi)
        bx = AMReX.array4(fields.Bx, mfi)
        by = AMReX.array4(fields.By, mfi)
        bz = AMReX.array4(fields.Bz, mfi)
        b0x = has_B0 ? AMReX.array4(fields.B0x, mfi) : bx
        b0y = has_B0 ? AMReX.array4(fields.B0y, mfi) : by
        b0z = has_B0 ? AMReX.array4(fields.B0z, mfi) : bz
        psi = use_glm_B ? AMReX.array4(fields.psi_B, mfi) : nothing
        phi = use_glm_E ? AMReX.array4(fields.phi_E, mfi) : nothing
        rx, ry, rz = AMReX.bounds(vbx)

        @inbounds for k in rz, j in ry, i in rx, s in 1:nn
            x, y, z = _node_xyz(grid, ξ, dx, i, j, k, s)
            r = _body_radius(x, y, z, body, Val(ND))
            if r <= rb
                ex[i, j, k, s] *= f_core
                ey[i, j, k, s] *= f_core
                ez[i, j, k, s] *= f_core
                bx[i, j, k, s] *= f_core
                by[i, j, k, s] *= f_core
                bz[i, j, k, s] *= f_core
                psi !== nothing && (psi[i, j, k, s] *= f_core)
                phi !== nothing && (phi[i, j, k, s] *= f_core)
            elseif sigma_par > 0.0 && r < rc && inv_span > 0.0
                w = 0.5 * (1.0 + cos(Float64(pi) * (r - rb) * inv_span))
                bx_t = bx[i, j, k, s] + (has_B0 ? b0x[i, j, k, s] : 0.0)
                by_t = by[i, j, k, s] + (has_B0 ? b0y[i, j, k, s] : 0.0)
                bz_t = bz[i, j, k, s] + (has_B0 ? b0z[i, j, k, s] : 0.0)
                b2 = bx_t * bx_t + by_t * by_t + bz_t * bz_t
                if b2 > 1.0e-24
                    ex_v = ex[i, j, k, s]
                    ey_v = ey[i, j, k, s]
                    ez_v = ez[i, j, k, s]
                    e_dot_b = (ex_v * bx_t + ey_v * by_t + ez_v * bz_t) / b2
                    dfac = 1.0 - exp(-w * sigma_par * dt)
                    ex[i, j, k, s] = ex_v - dfac * e_dot_b * bx_t
                    ey[i, j, k, s] = ey_v - dfac * e_dot_b * by_t
                    ez[i, j, k, s] = ez_v - dfac * e_dot_b * bz_t
                end
            end
        end
    end
    return nothing
end

function _apply_body_species!(
        st::AbstractSpeciesState{ND, FT},
        grid::HermiteGrid{ND},
        basis_f64::GLLBasis{P, Float64},
        dx::NTuple{3, Float64},
        body::BodyConfig,
        dt::Float64,
        tau_collar::Float64,
        c0_target::Float64,
        C_target::Union{Nothing, Vector{Float64}} = nothing,
    ) where {ND, FT <: AbstractFloat, P}
    nn = P^ND
    ξ = basis_f64.ξ
    rb = body.R_body
    rc = body.R_collar
    inv_span = rc > rb ? 1.0 / (rc - rb) : 0.0
    f_core = exp(-dt / body.tau_core)
    nh = st isa SparseSpeciesState ? st.table.n_modes : n_hermite(st.species)
    i000 = st isa SparseSpeciesState ? st.table.idx_000 : 1
    has_full_target = C_target !== nothing && length(C_target) == nh

    for patch in st.patches
        C = patch.C
        rx, ry, rz = patch.rx, patch.ry, patch.rz
        nx, ny, nz = length(rx), length(ry), length(rz)
        ix0 = first(rx) - 1
        jy0 = first(ry) - 1
        kz0 = first(rz) - 1
        n_cells = nx * ny * nz

        @_cpu_batch for cell_id in 1:n_cells
            rem1 = cell_id - 1
            ix = rem1 % nx + 1
            rem2 = rem1 ÷ nx
            jy = rem2 % ny + 1
            kz = rem2 ÷ ny + 1
            ig = ix0 + ix
            jg = jy0 + jy
            kg = kz0 + kz
            cell_off = (cell_id - 1) * nn * nh
            @inbounds for s in 1:nn
                x, y, z = _node_xyz(grid, ξ, dx, ig, jg, kg, s)
                r = _body_radius(x, y, z, body, Val(ND))
                s_off = cell_off + (s - 1) * nh
                if r <= rb
                    if has_full_target
                        for h in 1:nh
                            val = Float64(C[s_off + h])
                            targ = C_target[h]
                            C[s_off + h] = FT(targ + f_core * (val - targ))
                        end
                    else
                        for h in 1:nh
                            val = Float64(C[s_off + h])
                            if h == i000
                                C[s_off + h] = FT(c0_target + f_core * (val - c0_target))
                            else
                                C[s_off + h] = FT(f_core * val)
                            end
                        end
                    end
                elseif tau_collar > 0.0 && r < rc && inv_span > 0.0
                    w = 0.5 * (1.0 + cos(Float64(pi) * (r - rb) * inv_span))
                    f_w = exp(-w * dt / tau_collar)
                    if has_full_target
                        for h in 1:nh
                            val = Float64(C[s_off + h])
                            targ = C_target[h]
                            C[s_off + h] = FT(targ + f_w * (val - targ))
                        end
                    else
                        for h in 1:nh
                            val = Float64(C[s_off + h])
                            if h == i000
                                C[s_off + h] = FT(c0_target + f_w * (val - c0_target))
                            else
                                C[s_off + h] = FT(f_w * val)
                            end
                        end
                    end
                end
            end
        end
    end
    return nothing
end

function _gll_modal_filter_1d(basis_f64::GLLBasis{P, Float64}, strength::Float64) where {P}
    V = zeros(Float64, P, P)
    ξ = basis_f64.ξ
    @inbounds for i in 1:P
        x = Float64(ξ[i])
        V[i, 1] = 1.0
        P >= 2 && (V[i, 2] = x)
        for k in 2:(P - 1)
            V[i, k + 1] = ((2 * k - 1) * x * V[i, k] - (k - 1) * V[i, k - 1]) / k
        end
    end
    # Damping applied to highest polynomial modes while keeping mode 0 exact (sigma[1] == 1)
    σ = Float64[m == 1 ? 1.0 : (1.0 - strength * ((m - 1) / (P - 1))^2) for m in 1:P]
    F = V * Diagonal(σ) * inv(V)
    return SMatrix{P, P, Float64}(F)
end

function _apply_modal_filter!(sim, strength_species::Float64, strength_fields::Float64 = strength_species)
    grid = sim.grid
    P = grid.P
    (P >= 2 && (strength_species > 0.0 || strength_fields > 0.0)) || return nothing
    ND = ndim_spatial(grid)

    if ND == 2
        if strength_fields > 0.0
            F_eb = _gll_modal_filter_1d(sim.basis_f64, clamp(strength_fields, 0.0, 1.0))
            AMReX.each_fab(sim.fields.Ex) do mfi, vbx, ex
                ey = AMReX.array4(sim.fields.Ey, mfi)
                ez = AMReX.array4(sim.fields.Ez, mfi)
                bx = AMReX.array4(sim.fields.Bx, mfi)
                by = AMReX.array4(sim.fields.By, mfi)
                bz = AMReX.array4(sim.fields.Bz, mfi)
                rx, ry, rz = AMReX.bounds(vbx)
                k = first(rz)
                for mf_a in (ex, ey, ez, bx, by, bz)
                    @inbounds for j in ry, i in rx
                        tmp = MVector{P * P, Float64}(undef)
                        for ay in 1:P, ax in 1:P
                            acc = 0.0
                            for m in 1:P
                                acc += F_eb[ax, m] * Float64(mf_a[i, j, k, node_index_2d(m, ay, P)])
                            end
                            tmp[node_index_2d(ax, ay, P)] = acc
                        end
                        for ay in 1:P, ax in 1:P
                            acc = 0.0
                            for m in 1:P
                                acc += F_eb[ay, m] * tmp[node_index_2d(ax, m, P)]
                            end
                            mf_a[i, j, k, node_index_2d(ax, ay, P)] = acc
                        end
                    end
                end
            end
        end
        if strength_species > 0.0
            F_c = _gll_modal_filter_1d(sim.basis_f64, clamp(strength_species, 0.0, 1.0))
            nt = Threads.maxthreadid()
            for st in sim.species_states
                FT = eltype(first(st.patches).C)
                nh = st isa SparseSpeciesState ? st.table.n_modes : n_hermite(st.species)
                tmps = [Vector{Float64}(undef, P * P * nh) for _ in 1:nt]
                for patch in st.patches
                    C = patch.C
                    n_cells = length(patch.rx) * length(patch.ry) * length(patch.rz)
                    @_cpu_batch for cell_id in 1:n_cells
                        cell_off = (cell_id - 1) * (P * P) * nh
                        tmp = tmps[Threads.threadid()]
                        @inbounds begin
                            for ay in 1:P, ax in 1:P
                                dst_off = (node_index_2d(ax, ay, P) - 1) * nh
                                for h in 1:nh
                                    acc = 0.0
                                    for m in 1:P
                                        src_off = cell_off + (node_index_2d(m, ay, P) - 1) * nh
                                        acc += F_c[ax, m] * Float64(C[src_off + h])
                                    end
                                    tmp[dst_off + h] = acc
                                end
                            end
                            for ay in 1:P, ax in 1:P
                                dst_off = cell_off + (node_index_2d(ax, ay, P) - 1) * nh
                                for h in 1:nh
                                    acc = 0.0
                                    for m in 1:P
                                        t_off = (node_index_2d(ax, m, P) - 1) * nh
                                        acc += F_c[ay, m] * tmp[t_off + h]
                                    end
                                    C[dst_off + h] = FT(acc)
                                end
                            end
                        end
                    end
                end
            end
        end
    end
    return nothing
end

function _apply_density_floor!(sim, n_floor::Float64)
    n_floor > 0.0 || return nothing
    grid = sim.grid
    nn = grid.P^ndim_spatial(grid)
    for st in sim.species_states
        sp = st.species
        αvol = Float64(sp.alpha[1] * sp.alpha[2] * sp.alpha[3])
        c0_min = n_floor / αvol
        nh = st isa SparseSpeciesState ? st.table.n_modes : n_hermite(sp)
        i000 = st isa SparseSpeciesState ? st.table.idx_000 : 1
        FT = eltype(first(st.patches).C)
        c0_min_ft = FT(c0_min)
        for patch in st.patches
            C = patch.C
            n_cells = length(patch.rx) * length(patch.ry) * length(patch.rz)
            @_cpu_batch for cell_id in 1:n_cells
                cell_off = (cell_id - 1) * nn * nh
                @inbounds for s in 1:nn
                    s_off = cell_off + (s - 1) * nh
                    c0 = Float64(C[s_off + i000])
                    if c0 < c0_min
                        scale = clamp(c0 > 0.0 ? (c0 / c0_min) : 0.0, 0.0, 1.0)
                        for h in 1:nh
                            if h != i000
                                C[s_off + h] = FT(Float64(C[s_off + h]) * scale)
                            end
                        end
                        C[s_off + i000] = c0_min_ft
                    end
                end
            end
        end
    end
    return nothing
end

"""
    apply_body_post_step!(sim, body::BodyConfig, dt::Float64)

Apply solid-core damping, atmospheric collar relaxation, optional modal DG filtering,
and optional density positivity floor to `sim.fields` and `sim.species_states` after a
time step of length `dt`.
"""
function apply_body_post_step!(sim, body::BodyConfig, dt::Float64)
    dt <= 0.0 && return nothing
    grid = sim.grid
    if grid.is_gpu
        throw(ErrorException("BodyConfig post-step is currently implemented for CPU execution"))
    end
    dx = AMReX.cell_sizes(grid, grid.coupling_level)
    _apply_body_fields!(
        sim.fields, grid, sim.basis_f64, dx, body, dt;
        use_glm_B = sim.glm_ch > 0.0, use_glm_E = sim.glm_ce > 0.0,
    )
    for (si, st) in enumerate(sim.species_states)
        tau_s = si <= length(body.tau_collar_species) ? body.tau_collar_species[si] : 0.0
        c0_s = si <= length(body.c0_collar) ? body.c0_collar[si] : 0.0
        C_t = (si <= length(body.C_collar) && !isempty(body.C_collar[si])) ? body.C_collar[si] : nothing
        _apply_body_species!(st, grid, sim.basis_f64, dx, body, dt, tau_s, c0_s, C_t)
    end
    (body.filter_strength > 0.0 || body.filter_strength_fields > 0.0) &&
        _apply_modal_filter!(sim, body.filter_strength, body.filter_strength_fields)
    body.n_floor > 0.0 && _apply_density_floor!(sim, body.n_floor)
    return nothing
end
