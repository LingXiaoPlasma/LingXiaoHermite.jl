# ==============================================================================
# Conducting / Planetary Body Core + Reservoir Collar Configuration
# ==============================================================================

"""
    BodyConfig(; center=(0,0,0), R_body=1.0, R_collar=R_body, tau_core=1e-12,
               tau_collar_species=Float64[], c0_collar=Float64[],
               sigma_par_collar=0.0, filter_strength=0.0)

Smooth immersed-body core and atmospheric/ionospheric reservoir collar for
global planetary magnetosphere simulations in `LingXiaoHermite`.

Inside `r <= R_body`, EM perturbations (`E`, `B1`, `ψ`, `φ`) and higher Hermite
moments are damped on timescale `tau_core` while `c000` relaxes toward `c0_collar`.
Across the collar `R_body < r < R_collar`, a smooth cosine taper
`w(r) = 0.5 * (1 + cos(π * (r - R_body) / (R_collar - R_body)))` relaxes species
moments toward a cold stationary Maxwellian of strength `c0_collar` and damps
parallel electric fields `E_∥` at rate `sigma_par_collar * w(r)`.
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
end

function BodyConfig(;
        center::NTuple{3, Real} = (0.0, 0.0, 0.0),
        R_body::Real = 1.0,
        R_collar::Real = R_body,
        tau_core::Real = 1.0e-12,
        tau_collar_species::AbstractVector{<:Real} = Float64[],
        c0_collar::AbstractVector{<:Real} = Float64[],
        sigma_par_collar::Real = 0.0,
        filter_strength::Real = 0.0,
    )
    rb = Float64(R_body)
    rc = Float64(R_collar)
    tc = Float64(tau_core)
    rb >= 0.0 || throw(ArgumentError("R_body must be >= 0, got $rb"))
    rc >= rb || throw(ArgumentError("R_collar ($rc) must be >= R_body ($rb)"))
    tc > 0.0 || throw(ArgumentError("tau_core must be > 0, got $tc"))
    return BodyConfig(
        (Float64(center[1]), Float64(center[2]), Float64(center[3])),
        rb, rc, tc,
        Float64[Float64(x) for x in tau_collar_species],
        Float64[Float64(x) for x in c0_collar],
        Float64(sigma_par_collar),
        Float64(filter_strength),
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
    ) where {ND, FT <: AbstractFloat, P}
    nn = P^ND
    ξ = basis_f64.ξ
    rb = body.R_body
    rc = body.R_collar
    inv_span = rc > rb ? 1.0 / (rc - rb) : 0.0
    f_core = exp(-dt / body.tau_core)
    nh = st isa SparseSpeciesState ? st.table.n_modes : n_hermite(st.species)
    i000 = st isa SparseSpeciesState ? st.table.idx_000 : 1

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
                    for h in 1:nh
                        val = Float64(C[s_off + h])
                        if h == i000
                            C[s_off + h] = FT(c0_target + f_core * (val - c0_target))
                        else
                            C[s_off + h] = FT(f_core * val)
                        end
                    end
                elseif tau_collar > 0.0 && r < rc && inv_span > 0.0
                    w = 0.5 * (1.0 + cos(Float64(pi) * (r - rb) * inv_span))
                    f_w = exp(-w * dt / tau_collar)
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
    return nothing
end

"""
    apply_body_post_step!(sim, body::BodyConfig, dt::Float64)

Apply solid-core damping and atmospheric collar relaxation to `sim.fields` and
`sim.species_states` after an explicit or Strang-IMEX time step of length `dt`.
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
        _apply_body_species!(st, grid, sim.basis_f64, dx, body, dt, tau_s, c0_s)
    end
    return nothing
end
