# ==============================================================================
# High-Level HermiteSimulation Driver & Koshkarov (2020) Benchmark Initializers
# ==============================================================================

"""
    HermiteSimulation{ND, FT, P}

Top-level simulation container for `LingXiaoHermite`, bundling the AMReX-backed
`HermiteGrid`, `GLLBasis`, `MaxwellFields`, per-species `SpeciesState`s,
time-stepping parameters, and `TimerOutput`.
"""
mutable struct HermiteSimulation{ND, FT <: AbstractFloat, P, M, M64, U <: AbstractUnitSystem, SS <: AbstractSpeciesState{ND, FT}, ArrT <: AbstractArray{FT}} <: AbstractPlasmaSimulation
    const grid::HermiteGrid{ND}
    const basis::GLLBasis{P, FT, M}
    const basis_f64::GLLBasis{P, Float64, M64}
    fields::MaxwellFields{ND}
    species_states::Vector{SS}
    t::Float64
    step::Int
    dt::Float64
    cfl::Float64
    wpe_wce::Float64
    stepper::Symbol
    maxwell_flux::Symbol
    bc_type::Symbol
    adaptive_dt::Bool
    rtol::Float64
    atol::Float64
    glm_ch::Float64
    glm_cr::Float64
    glm_ce::Float64
    glm_ce_cr::Float64
    bc_config::Union{Nothing, BoundaryConfig{ND}}
    body::Union{Nothing, BodyConfig}
    const chunk_h::Int
    const units::U
    const rk_cache::RKStageCache{FT, ArrT}
    const timer::TimerOutput
end

function HermiteSimulation(
        grid::HermiteGrid{ND};
        species::Vector{HermiteSpecies{FT}},
        wpe_wce::Real = 1.0,
        cfl::Real = 0.4,
        stepper::Symbol = :bs32,
        maxwell_flux::Symbol = :central,
        bc_type::Symbol = :outflow,
        bc_config::Union{Nothing, BoundaryConfig} = nothing,
        body::Union{Nothing, BodyConfig} = nothing,
        adaptive_dt::Bool = false,
        rtol::Real = 1.0e-5,
        atol::Real = 1.0e-8,
        glm_ch::Real = 0.0,
        glm_cr::Real = 0.18,
        glm_ce::Real = 0.0,
        glm_ce_cr::Real = 0.18,
        chunk_h::Int = 64,
        units::AbstractUnitSystem = NormalizedUnits(),
    ) where {ND, FT <: AbstractFloat}
    stepper in (:ssprk3, :bs32, :rk4, :rkf45, :imex_ars222, :strang_imex) ||
        throw(ArgumentError("Unsupported stepper :$stepper (use :ssprk3, :bs32, :rk4, :rkf45, :imex_ars222, or :strang_imex)"))
    maxwell_flux in (:central, :upwind) ||
        throw(ArgumentError("Unsupported maxwell_flux :$maxwell_flux (use :central or :upwind)"))
    bc_type in (:outflow, :perfect_conductor, :reflect) ||
        throw(ArgumentError("Unsupported bc_type :$bc_type (use :outflow, :perfect_conductor, or :reflect)"))
    glm_cr > 0 || throw(ArgumentError("glm_cr must be > 0, got $glm_cr"))
    glm_ce_cr > 0 || throw(ArgumentError("glm_ce_cr must be > 0, got $glm_ce_cr"))
    if bc_type in (:perfect_conductor, :reflect)
        for ax in 1:ND
            grid.is_periodic[ax] && continue
            all(sp -> iszero(sp.u[ax]), species) || throw(
                ArgumentError("Reflecting bc_type :$bc_type on non-periodic axis $ax requires zero bulk shift u[$ax] for all species")
            )
        end
    end
    !isempty(species) || throw(ArgumentError("At least one HermiteSpecies is required"))

    P = grid.P
    basis = gll_basis(Val(P), FT)
    basis_f64 = gll_basis(Val(P), Float64)
    fields = MaxwellFields(grid)
    all_dense = all(sp -> sp.mode_table === nothing, species)
    all_sparse = all(sp -> sp.mode_table !== nothing, species)
    if grid.is_gpu
        if all_dense
            st1 = _gpu_make_species_state(grid, species[1], chunk_h)
            ST = typeof(st1)
            states = ST[i == 1 ? st1 : _gpu_make_species_state(grid, species[i], chunk_h) for i in eachindex(species)]
            ArrT = fieldtype(eltype(st1.patches), :C)
        elseif all_sparse
            st1 = _gpu_make_sparse_species_state(grid, species[1], chunk_h)
            ST = typeof(st1)
            states = ST[i == 1 ? st1 : _gpu_make_sparse_species_state(grid, species[i], chunk_h) for i in eachindex(species)]
            ArrT = fieldtype(eltype(st1.patches), :C)
        else
            states = AbstractSpeciesState{ND, FT}[_make_species_state(grid, sp; chunk_h = chunk_h) for sp in species]
            ArrT = AbstractArray{FT}
        end
    else
        if all_dense
            states = SpeciesState{ND, FT, Array{FT, 7}, Array{FT, 6}}[
                _cpu_make_species_state(grid, sp, chunk_h) for sp in species
            ]
            ArrT = Array{FT, 7}
        elseif all_sparse
            states = SparseSpeciesState{ND, FT, Array{FT, 5}, Array{FT, 4}}[
                _cpu_make_sparse_species_state(grid, sp, chunk_h) for sp in species
            ]
            ArrT = Array{FT, 5}
        else
            states = AbstractSpeciesState{ND, FT}[_make_species_state(grid, sp; chunk_h = chunk_h) for sp in species]
            ArrT = AbstractArray{FT}
        end
    end
    SS = eltype(states)

    bc_typed = bc_config === nothing ? nothing :
        (bc_config isa BoundaryConfig{ND} ? bc_config : throw(ArgumentError("bc_config dimension mismatch")))

    sim = HermiteSimulation{ND, FT, P, typeof(basis.D), typeof(basis_f64.D), typeof(units), SS, ArrT}(
        grid, basis, basis_f64, fields, states,
        0.0, 0, 0.0, Float64(cfl), Float64(wpe_wce),
        stepper, maxwell_flux, bc_type, adaptive_dt,
        Float64(rtol), Float64(atol),
        Float64(glm_ch), Float64(glm_cr), Float64(glm_ce), Float64(glm_ce_cr),
        bc_typed, body,
        chunk_h, units, RKStageCache{FT, ArrT}(), TimerOutput(),
    )
    sim.dt = compute_cfl_dt(sim)
    return sim
end

function HermiteSimulation(;
        dim::Int = 1,
        N_cells::Union{Int, Tuple} = (dim == 1 ? (32,) : dim == 2 ? (16, 16) : (8, 8, 8)),
        x_bounds::Union{Tuple{Real, Real}, Tuple} = (
            dim == 1 ? ((0.0, 2π),) :
                dim == 2 ? ((0.0, 2π), (0.0, 2π)) :
                ((0.0, 2π), (0.0, 2π), (0.0, 2π))
        ),
        species::Vector{HermiteSpecies{FT}},
        P::Int = 3,
        max_grid_size::Union{Int, NTuple{3, Int}} = 16,
        periodic = nothing,
        wpe_wce::Real = 1.0,
        cfl::Real = 0.4,
        stepper::Symbol = :bs32,
        maxwell_flux::Symbol = :central,
        bc_type::Symbol = :outflow,
        bc_config::Union{Nothing, BoundaryConfig} = nothing,
        body::Union{Nothing, BodyConfig} = nothing,
        adaptive_dt::Bool = false,
        rtol::Real = 1.0e-5,
        atol::Real = 1.0e-8,
        glm_ch::Real = 0.0,
        glm_cr::Real = 0.18,
        glm_ce::Real = 0.0,
        glm_ce_cr::Real = 0.18,
        chunk_h::Int = 64,
        units::AbstractUnitSystem = NormalizedUnits(),
    ) where {FT <: AbstractFloat}
    nc = N_cells isa Int ? ntuple(_ -> N_cells, Val(dim)) : N_cells
    xb = (x_bounds isa Tuple{Real, Real}) ? ntuple(_ -> x_bounds, Val(dim)) : x_bounds
    per = if periodic === nothing
        ntuple(_ -> true, Val(dim))
    elseif periodic isa Bool
        ntuple(_ -> periodic, Val(dim))
    else
        periodic
    end

    grid = HermiteGrid{dim}(
        nc, xb;
        P = P, is_periodic = per, max_level = 0, max_grid_size = max_grid_size,
    )
    return HermiteSimulation(
        grid;
        species = species, wpe_wce = wpe_wce, cfl = cfl,
        stepper = stepper, maxwell_flux = maxwell_flux, bc_type = bc_type,
        bc_config = bc_config, body = body,
        adaptive_dt = adaptive_dt, rtol = rtol, atol = atol,
        glm_ch = glm_ch, glm_cr = glm_cr, glm_ce = glm_ce, glm_ce_cr = glm_ce_cr,
        chunk_h = chunk_h, units = units,
    )
end

LingXiaoBase.units(sim::HermiteSimulation) = sim.units

function LingXiaoBase.reallocate_fields!(sim::HermiteSimulation)
    grid = sim.grid
    grid.geoms = cache_level_geometries(grid.amr)
    fin_lev = Int(AMReX.finest_level(grid.amr))
    grid.coupling_level = min(grid.coupling_level, fin_lev)
    geom = grid.geoms[grid.coupling_level + 1]
    grid.dom_bounds = AMReX.bounds(AMReX.domain(geom))
    grid.n_cells = (length(grid.dom_bounds[1]), length(grid.dom_bounds[2]), length(grid.dom_bounds[3]))
    sim.fields = MaxwellFields(grid)
    sim.species_states = eltype(sim.species_states)[_make_species_state(grid, st.species; chunk_h = sim.chunk_h) for st in sim.species_states]
    empty!(sim.rk_cache.k_em)
    empty!(sim.rk_cache.k_sp)
    sim.rk_cache.fsal_valid[] = false
    return sim
end

"""
    step!(sim::HermiteSimulation; dt = nothing, ext_em_bc_cb = nothing, ext_trace_bc_cb = nothing, rhs_post_cb = nothing, active_mask = nothing) -> Float64

Advance `sim` by a single time step using `sim.stepper`.
"""
function apply_local_maxwellian_collisions!(
        sim::HermiteSimulation,
        dt::Real;
        active_mask::Union{Nothing, AMReX.JliMultiFab} = nothing,
    )
    has_lm = any(st -> st.species.collisions isa LocalMaxwellianCollisions, sim.species_states)
    has_lm || return nothing
    if sim.grid.is_gpu
        throw(ErrorException("LocalMaxwellianCollisions is currently implemented for CPU execution"))
    end
    dt_f = Float64(dt)
    for st in sim.species_states
        apply_local_maxwellian_collisions!(st, dt_f; active_mask = active_mask)
    end
    sim.rk_cache.fsal_valid[] = false
    return nothing
end

function _step_impl!(
        sim::HermiteSimulation,
        dt::Union{Nothing, Real},
        ext_em_bc_cb,
        ext_trace_bc_cb,
        rhs_post_cb,
        active_mask::Union{Nothing, AMReX.JliMultiFab},
    )::Float64
    dt_use = dt === nothing ? (sim.dt > 0.0 ? sim.dt : compute_cfl_dt(sim)) : Float64(dt)
    has_lm = any(st -> st.species.collisions isa LocalMaxwellianCollisions, sim.species_states)
    if has_lm
        apply_local_maxwellian_collisions!(sim, 0.5 * dt_use; active_mask = active_mask)
    end
    if sim.stepper === :ssprk3
        dt_next = ssprk3_step!(sim, dt_use; ext_em_bc_cb = ext_em_bc_cb, ext_trace_bc_cb = ext_trace_bc_cb, rhs_post_cb = rhs_post_cb, active_mask = active_mask)
    elseif sim.stepper === :bs32
        dt_next = bs32_step!(sim, dt_use; adaptive = sim.adaptive_dt, rtol = sim.rtol, atol = sim.atol, ext_em_bc_cb = ext_em_bc_cb, ext_trace_bc_cb = ext_trace_bc_cb, rhs_post_cb = rhs_post_cb, active_mask = active_mask)
    elseif sim.stepper === :rk4
        dt_next = rk4_step!(sim, dt_use; ext_em_bc_cb = ext_em_bc_cb, ext_trace_bc_cb = ext_trace_bc_cb, rhs_post_cb = rhs_post_cb, active_mask = active_mask)
    elseif sim.stepper === :rkf45
        dt_next = rkf45_step!(sim, dt_use; adaptive = sim.adaptive_dt, rtol = sim.rtol, atol = sim.atol, ext_em_bc_cb = ext_em_bc_cb, ext_trace_bc_cb = ext_trace_bc_cb, rhs_post_cb = rhs_post_cb, active_mask = active_mask)
    elseif sim.stepper === :imex_ars222
        dt_next = imex_ars222_step!(sim, dt_use; ext_em_bc_cb = ext_em_bc_cb, ext_trace_bc_cb = ext_trace_bc_cb, rhs_post_cb = rhs_post_cb, active_mask = active_mask)
    elseif sim.stepper === :strang_imex
        dt_next = strang_imex_step!(sim, dt_use; ext_em_bc_cb = ext_em_bc_cb, ext_trace_bc_cb = ext_trace_bc_cb, rhs_post_cb = rhs_post_cb, active_mask = active_mask)
    else
        throw(ArgumentError("Unsupported stepper :$(sim.stepper)"))
    end
    if has_lm
        apply_local_maxwellian_collisions!(sim, 0.5 * dt_use; active_mask = active_mask)
    end
    if sim.body !== nothing
        apply_body_post_step!(sim, sim.body, dt_use)
    end
    sim.dt = dt_next
    return dt_next
end

function LingXiaoBase.step!(
        sim::HermiteSimulation;
        dt::Union{Nothing, Real} = nothing,
        ext_em_bc_cb = nothing,
        ext_trace_bc_cb = nothing,
        rhs_post_cb = nothing,
        active_mask::Union{Nothing, AMReX.JliMultiFab} = nothing,
    )::Float64
    if sim.grid.is_gpu
        return _with_gpu_stream(sim.grid; sync_on_exit = true) do
            _step_impl!(sim, dt, ext_em_bc_cb, ext_trace_bc_cb, rhs_post_cb, active_mask)
        end
    end
    return _step_impl!(sim, dt, ext_em_bc_cb, ext_trace_bc_cb, rhs_post_cb, active_mask)
end

"""
    run_simulation!(sim::HermiteSimulation, t_end::Real;
                    dt = nothing, callbacks = AbstractCallback[], max_steps = typemax(Int),
                    ext_em_bc_cb = nothing, ext_trace_bc_cb = nothing, rhs_post_cb = nothing,
                    active_mask = nothing)

Integrate `sim` from `sim.t` up to `t_end`, invoking any `callbacks` at each step.
"""
function run_simulation!(
        sim::HermiteSimulation,
        t_end::Real;
        dt::Union{Nothing, Real} = nothing,
        callbacks::Union{Tuple, AbstractVector{<:AbstractCallback}} = (),
        max_steps::Int = typemax(Int),
        ext_em_bc_cb = nothing,
        ext_trace_bc_cb = nothing,
        rhs_post_cb = nothing,
        active_mask::Union{Nothing, AMReX.JliMultiFab} = nothing,
    )
    t_target = Float64(t_end)
    for cb in callbacks
        cb(sim; force = true)
    end
    while sim.t < t_target - 1.0e-14 && sim.step < max_steps
        dt_cand = dt === nothing ? (sim.dt > 0.0 ? sim.dt : compute_cfl_dt(sim)) : Float64(dt)
        dt_step = min(dt_cand, t_target - sim.t)
        dt_next = step!(
            sim;
            dt = dt_step,
            ext_em_bc_cb = ext_em_bc_cb,
            ext_trace_bc_cb = ext_trace_bc_cb,
            rhs_post_cb = rhs_post_cb,
            active_mask = active_mask,
        )
        if dt === nothing && sim.adaptive_dt
            sim.dt = min(dt_next, compute_cfl_dt(sim; cfl = 1.0))
        elseif dt !== nothing
            sim.dt = Float64(dt)
        end
        for cb in callbacks
            cb(sim)
        end
    end
    for cb in callbacks
        cb(sim; force = true)
    end
    return sim
end

# ------------------------------------------------------------------------------
# Field & Species Initialization Helpers
# ------------------------------------------------------------------------------
@inline _eval_spatial(val::Real, x::Float64, y::Float64, z::Float64) = Float64(val)
@inline _eval_spatial(f::Function, x::Float64, y::Float64, z::Float64) = Float64(f(x, y, z))

function _init_single_field!(
        mf::AMReX.JlMultiFab,
        fn::F,
        grid::HermiteGrid{ND},
        ξ::SVector{P, Float64},
        dx::NTuple{3, Float64},
    ) where {F, ND, P}
    if grid.is_gpu
        if fn isa Real
            AMReX.set_val!(mf, Float64(fn))
        else
            _gpu_init_single_field!(grid, mf, fn, ξ, dx)
        end
        return nothing
    end
    nn = P^ND
    AMReX.each_fab(mf) do _, vbx, arr
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for k in rz, j in ry, i in rx, s in 1:nn
            x, y, z = _node_xyz(grid, ξ, dx, i, j, k, s)
            arr[i, j, k, s] = _eval_spatial(fn, x, y, z)
        end
    end
    return nothing
end

"""
    init_fields!(sim; Ex=0, Ey=0, Ez=0, Bx=0, By=0, Bz=0)

Initialize electromagnetic fields from scalars or functions `(x, y, z) -> val`.
"""
function init_fields!(
        sim::HermiteSimulation{ND, FT, P};
        Ex = 0.0, Ey = 0.0, Ez = 0.0,
        Bx = 0.0, By = 0.0, Bz = 0.0,
    ) where {ND, FT, P}
    grid = sim.grid
    dx = AMReX.cell_sizes(grid, grid.coupling_level)
    ξ = sim.basis_f64.ξ
    _init_single_field!(sim.fields.Ex, Ex, grid, ξ, dx)
    _init_single_field!(sim.fields.Ey, Ey, grid, ξ, dx)
    _init_single_field!(sim.fields.Ez, Ez, grid, ξ, dx)
    _init_single_field!(sim.fields.Bx, Bx, grid, ξ, dx)
    _init_single_field!(sim.fields.By, By, grid, ξ, dx)
    _init_single_field!(sim.fields.Bz, Bz, grid, ξ, dx)
    AMReX.set_val!(sim.fields.psi_B, 0.0)
    AMReX.set_val!(sim.fields.phi_E, 0.0)
    fill_em_ghosts!(sim.fields, grid; bc_type = sim.bc_type, bc_config = sim.bc_config, glm_B = sim.glm_ch > 0.0, glm_E = sim.glm_ce > 0.0)
    sim.rk_cache.fsal_valid[] = false
    return sim
end

function _init_maxwellian_patch!(
        C::Array{FT, 7},
        cx::Vector{Float64},
        cy::Vector{Float64},
        cz::Vector{Float64},
        grid::HermiteGrid{ND},
        ξ::SVector{P, Float64},
        dx::NTuple{3, Float64},
        rx::UnitRange{Int},
        ry::UnitRange{Int},
        rz::UnitRange{Int},
        sp::HermiteSpecies{FT},
        dens_f::FD,
        vx_f::FVX,
        vy_f::FVY,
        vz_f::FVZ,
        vtx_f::FTX,
        vty_f::FTY,
        vtz_f::FTZ,
    ) where {ND, FT <: AbstractFloat, P, FD, FVX, FVY, FVZ, FTX, FTY, FTZ}
    Mx, My, Mz = sp.M
    nn = P^ND
    nx, ny, nz = length(rx), length(ry), length(rz)
    ux, uy, uz = Float64(sp.u[1]), Float64(sp.u[2]), Float64(sp.u[3])
    αx, αy, αz = Float64(sp.alpha[1]), Float64(sp.alpha[2]), Float64(sp.alpha[3])

    @inbounds for kz in 1:nz, jy in 1:ny, ix in 1:nx
        ig = first(rx) + ix - 1
        jg = first(ry) + jy - 1
        kg = first(rz) + kz - 1
        for s in 1:nn
            x, y, z = _node_xyz(grid, ξ, dx, ig, jg, kg, s)
            dens = _eval_spatial(dens_f, x, y, z)
            _fill_maxwellian_1d_coeffs!(cx, Mx, _eval_spatial(vx_f, x, y, z), _eval_spatial(vtx_f, x, y, z), ux, αx)
            _fill_maxwellian_1d_coeffs!(cy, My, _eval_spatial(vy_f, x, y, z), _eval_spatial(vty_f, x, y, z), uy, αy)
            _fill_maxwellian_1d_coeffs!(cz, Mz, _eval_spatial(vz_f, x, y, z), _eval_spatial(vtz_f, x, y, z), uz, αz)
            for p in 1:Mz, m in 1:My
                d_cp_cm = dens * cz[p] * cy[m]
                for n in 1:Mx
                    C[n, m, p, s, ix, jy, kz] = FT(d_cp_cm * cx[n])
                end
            end
        end
    end
    return nothing
end

function _init_maxwellian_patch!(
        C::Array{FT, 5},
        cx::Vector{Float64},
        cy::Vector{Float64},
        cz::Vector{Float64},
        grid::HermiteGrid{ND},
        ξ::SVector{P, Float64},
        dx::NTuple{3, Float64},
        rx::UnitRange{Int},
        ry::UnitRange{Int},
        rz::UnitRange{Int},
        sp::HermiteSpecies{FT},
        tbl::SparseModeTable,
        dens_f::FD,
        vx_f::FVX,
        vy_f::FVY,
        vz_f::FVZ,
        vtx_f::FTX,
        vty_f::FTY,
        vtz_f::FTZ,
    ) where {ND, FT <: AbstractFloat, P, FD, FVX, FVY, FVZ, FTX, FTY, FTZ}
    Mx, My, Mz = sp.M
    nn = P^ND
    nx, ny, nz = length(rx), length(ry), length(rz)
    ux, uy, uz = Float64(sp.u[1]), Float64(sp.u[2]), Float64(sp.u[3])
    αx, αy, αz = Float64(sp.alpha[1]), Float64(sp.alpha[2]), Float64(sp.alpha[3])
    nm = tbl.n_modes
    modes = tbl.modes

    @inbounds for kz in 1:nz, jy in 1:ny, ix in 1:nx
        ig = first(rx) + ix - 1
        jg = first(ry) + jy - 1
        kg = first(rz) + kz - 1
        for s in 1:nn
            x, y, z = _node_xyz(grid, ξ, dx, ig, jg, kg, s)
            dens = _eval_spatial(dens_f, x, y, z)
            _fill_maxwellian_1d_coeffs!(cx, Mx, _eval_spatial(vx_f, x, y, z), _eval_spatial(vtx_f, x, y, z), ux, αx)
            _fill_maxwellian_1d_coeffs!(cy, My, _eval_spatial(vy_f, x, y, z), _eval_spatial(vty_f, x, y, z), uy, αy)
            _fill_maxwellian_1d_coeffs!(cz, Mz, _eval_spatial(vz_f, x, y, z), _eval_spatial(vtz_f, x, y, z), uz, αz)
            for h in 1:nm
                n, m, p = modes[h]
                C[h, s, ix, jy, kz] = FT(dens * cz[p + 1] * cy[m + 1] * cx[n + 1])
            end
        end
    end
    return nothing
end

"""
    init_maxwellian!(sim, species_idx::Int; density=1.0, Vx=0.0, Vy=0.0, Vz=0.0, vTx=nothing, vTy=nothing, vTz=nothing)

Initialize species `species_idx` to a (possibly spatially varying) shifted
anisotropic Maxwellian using `maxwellian_hermite_coeff` (Koshkarov Eq. 104).
Defaults `vT_β = alpha_β / √2`.
"""
function init_maxwellian!(
        sim::HermiteSimulation{ND, FT, P},
        species_idx::Int;
        density = 1.0,
        Vx = 0.0, Vy = 0.0, Vz = 0.0,
        vTx = nothing, vTy = nothing, vTz = nothing,
    ) where {ND, FT, P}
    grid = sim.grid
    dx = AMReX.cell_sizes(grid, grid.coupling_level)
    ξ = sim.basis_f64.ξ
    st = sim.species_states[species_idx]
    sp = st.species
    Mx, My, Mz = sp.M
    cx = Vector{Float64}(undef, Mx)
    cy = Vector{Float64}(undef, My)
    cz = Vector{Float64}(undef, Mz)
    vTx_f = vTx === nothing ? Float64(sp.alpha[1]) / sqrt(2.0) : vTx
    vTy_f = vTy === nothing ? Float64(sp.alpha[2]) / sqrt(2.0) : vTy
    vTz_f = vTz === nothing ? Float64(sp.alpha[3]) / sqrt(2.0) : vTz

    if st isa SpeciesState
        for patch in st.patches
            if grid.is_gpu
                C_host = Array{FT, 7}(undef, size(patch.C))
                _init_maxwellian_patch!(
                    C_host, cx, cy, cz, grid, ξ, dx, patch.rx, patch.ry, patch.rz, sp,
                    density, Vx, Vy, Vz, vTx_f, vTy_f, vTz_f,
                )
                copyto!(patch.C, C_host)
            else
                _init_maxwellian_patch!(
                    patch.C, cx, cy, cz, grid, ξ, dx, patch.rx, patch.ry, patch.rz, sp,
                    density, Vx, Vy, Vz, vTx_f, vTy_f, vTz_f,
                )
            end
        end
    else
        tbl = st.table
        for patch in st.patches
            if grid.is_gpu
                C_host = Array{FT, 5}(undef, size(patch.C))
                _init_maxwellian_patch!(
                    C_host, cx, cy, cz, grid, ξ, dx, patch.rx, patch.ry, patch.rz, sp, tbl,
                    density, Vx, Vy, Vz, vTx_f, vTy_f, vTz_f,
                )
                copyto!(patch.C, C_host)
            else
                _init_maxwellian_patch!(
                    patch.C, cx, cy, cz, grid, ξ, dx, patch.rx, patch.ry, patch.rz, sp, tbl,
                    density, Vx, Vy, Vz, vTx_f, vTy_f, vTz_f,
                )
            end
        end
    end
    sim.rk_cache.fsal_valid[] = false
    return sim
end

"""
    reverse_time_state!(sim)

Apply the Vlasov-Maxwell time-reversal transformation (Koshkarov Sec. 8.1):
`f^s(x, v) -> f^s(x, -v)` (exact when `u^s == 0`, flipping sign of modes with
odd `n + m + p`) and `B -> -B`.
"""
function reverse_time_state!(sim::HermiteSimulation)
    for st in sim.species_states
        sp = st.species
        all(iszero, sp.u) || throw(ArgumentError("reverse_time_state! requires u == (0,0,0) for species :$(sp.name)"))
        if sim.grid.is_gpu
            _gpu_reverse_time_species!(sim.grid, st)
        elseif st isa SpeciesState
            Mx, My, Mz = sp.M
            for patch in st.patches
                C = patch.C
                nx, ny, nz = length(patch.rx), length(patch.ry), length(patch.rz)
                @inbounds for kz in 1:nz, jy in 1:ny, ix in 1:nx, s in 1:patch.n_nodes
                    for p in 1:Mz, m in 1:My, n in 1:Mx
                        if isodd((n - 1) + (m - 1) + (p - 1))
                            C[n, m, p, s, ix, jy, kz] = -C[n, m, p, s, ix, jy, kz]
                        end
                    end
                end
            end
        else
            modes = st.table.modes
            nm = st.table.n_modes
            for patch in st.patches
                C = patch.C
                nx, ny, nz = length(patch.rx), length(patch.ry), length(patch.rz)
                @inbounds for kz in 1:nz, jy in 1:ny, ix in 1:nx, s in 1:patch.n_nodes, h in 1:nm
                    n, m, p = modes[h]
                    if isodd(n + m + p)
                        C[h, s, ix, jy, kz] = -C[h, s, ix, jy, kz]
                    end
                end
            end
        end
    end
    AMReX.scale!(sim.fields.Bx, -1.0)
    AMReX.scale!(sim.fields.By, -1.0)
    AMReX.scale!(sim.fields.Bz, -1.0)
    sim.rk_cache.fsal_valid[] = false
    return sim
end

"""
    remap_species_basis!(sim::HermiteSimulation, sp_idx::Int, u_new::NTuple{3, Real}, alpha_new::NTuple{3, Real})

Conservatively transform the AW Hermite coefficients of species `sp_idx` from its
current `(u, alpha)` basis to `(u_new, alpha_new)` using separable exact 1D Hermite
basis-change matrices, and update `sp.A_pos`, `sp.A_neg`, `sp.lambda_max` in place.
"""
function remap_species_basis!(
        sim::HermiteSimulation{ND, FT},
        sp_idx::Int,
        u_new::NTuple{3, Real},
        alpha_new::NTuple{3, Real},
    ) where {ND, FT <: AbstractFloat}
    st = sim.species_states[sp_idx]
    sp = st.species
    Mx, My, Mz = sp.M
    Tx = hermite_basis_transform_matrix(Mx, sp.u[1], sp.alpha[1], u_new[1], alpha_new[1], Float64)
    Ty = hermite_basis_transform_matrix(My, sp.u[2], sp.alpha[2], u_new[2], alpha_new[2], Float64)
    Tz = hermite_basis_transform_matrix(Mz, sp.u[3], sp.alpha[3], u_new[3], alpha_new[3], Float64)

    buf1 = zeros(Float64, Mx, My, Mz)
    buf2 = zeros(Float64, Mx, My, Mz)
    if sim.grid.is_gpu
        _gpu_remap_species_basis!(sim.grid, st, Tx, Ty, Tz)
    elseif st isa SpeciesState
        for patch in st.patches
            C = patch.C
            nx, ny, nz = length(patch.rx), length(patch.ry), length(patch.rz)
            nn = patch.n_nodes
            @inbounds for kz in 1:nz, jy in 1:ny, ix in 1:nx, s in 1:nn
                for p in 1:Mz, m in 1:My, n2 in 1:Mx
                    acc = 0.0
                    for n1 in 1:Mx
                        acc += Tx[n2, n1] * Float64(C[n1, m, p, s, ix, jy, kz])
                    end
                    buf1[n2, m, p] = acc
                end
                for p in 1:Mz, m2 in 1:My, n in 1:Mx
                    acc = 0.0
                    for m1 in 1:My
                        acc += Ty[m2, m1] * buf1[n, m1, p]
                    end
                    buf2[n, m2, p] = acc
                end
                for p2 in 1:Mz, m in 1:My, n in 1:Mx
                    acc = 0.0
                    for p1 in 1:Mz
                        acc += Tz[p2, p1] * buf2[n, m, p1]
                    end
                    C[n, m, p2, s, ix, jy, kz] = FT(acc)
                end
            end
        end
    else
        tbl = st.table
        modes = tbl.modes
        nm = tbl.n_modes
        buf0 = zeros(Float64, Mx, My, Mz)
        for patch in st.patches
            C = patch.C
            nx, ny, nz = length(patch.rx), length(patch.ry), length(patch.rz)
            nn = patch.n_nodes
            @inbounds for kz in 1:nz, jy in 1:ny, ix in 1:nx, s in 1:nn
                fill!(buf0, 0.0)
                for h in 1:nm
                    n, m, p = modes[h]
                    buf0[n + 1, m + 1, p + 1] = Float64(C[h, s, ix, jy, kz])
                end
                for p in 1:Mz, m in 1:My, n2 in 1:Mx
                    acc = 0.0
                    for n1 in 1:Mx
                        acc += Tx[n2, n1] * buf0[n1, m, p]
                    end
                    buf1[n2, m, p] = acc
                end
                for p in 1:Mz, m2 in 1:My, n in 1:Mx
                    acc = 0.0
                    for m1 in 1:My
                        acc += Ty[m2, m1] * buf1[n, m1, p]
                    end
                    buf2[n, m2, p] = acc
                end
                for p2 in 1:Mz, m in 1:My, n in 1:Mx
                    acc = 0.0
                    for p1 in 1:Mz
                        acc += Tz[p2, p1] * buf2[n, m, p1]
                    end
                    buf1[n, m, p2] = acc
                end
                for h in 1:nm
                    n, m, p = modes[h]
                    C[h, s, ix, jy, kz] = FT(buf1[n + 1, m + 1, p + 1])
                end
            end
        end
    end

    update_species_basis!(sp, u_new, alpha_new)
    if st isa SparseSpeciesState
        ap_fib, an_fib = build_fiber_streaming_matrices(sp.M, sp.u, sp.alpha)
        st.A_pos_fib = ap_fib
        st.A_neg_fib = an_fib
    end
    sim.rk_cache.fsal_valid[] = false
    return sim
end

"""
    adapt_hermite_basis!(sim::HermiteSimulation;
                          delta_u = 0.25, delta_alpha = 0.2, min_alpha = 1e-6,
                          adapt_u = true, adapt_alpha = true) -> Int

Evaluate the global MPI-reduced bulk drift `⟨v⟩` and thermal width `α_target = √2 v_th`
of each species in `sim`. Whenever `|⟨v_d⟩ - u_d| > delta_u * α_d` or
`|α_target,d / α_d - 1| > delta_alpha`, remap the species via [`remap_species_basis!`](@ref).
Returns the number of species remapped.
"""
function adapt_hermite_basis!(
        sim::HermiteSimulation{ND, FT};
        delta_u::Real = 0.25,
        delta_alpha::Real = 0.2,
        min_alpha::Real = 1.0e-6,
        adapt_u::Bool = true,
        adapt_alpha::Bool = true,
    )::Int where {ND, FT <: AbstractFloat}
    grid = sim.grid
    dx = AMReX.cell_sizes(grid, grid.coupling_level)
    vol_x = prod(d -> dx[d] * 0.5, 1:ND)
    w_sp = spatial_node_weights(sim.basis_f64, Val(ND))
    nn = grid.P^ND
    inv_sqrt2 = inv(sqrt(2.0))
    sqrt2 = sqrt(2.0)

    du_tol = Float64(delta_u)
    da_tol = Float64(delta_alpha)
    a_min = Float64(min_alpha)
    n_remapped = 0

    for (si, st) in enumerate(sim.species_states)
        sp = st.species
        Mx, My, Mz = sp.M
        ux, uy, uz = Float64(sp.u[1]), Float64(sp.u[2]), Float64(sp.u[3])
        αx, αy, αz = Float64(sp.alpha[1]), Float64(sp.alpha[2]), Float64(sp.alpha[3])
        αvol = αx * αy * αz

        loc_N = 0.0
        loc_vx = 0.0; loc_vy = 0.0; loc_vz = 0.0
        loc_v2x = 0.0; loc_v2y = 0.0; loc_v2z = 0.0

        if grid.is_gpu
            loc_N, loc_vx, loc_vy, loc_vz, loc_v2x, loc_v2y, loc_v2z =
                _gpu_species_basis_moments(grid, st, w_sp, vol_x)
        elseif st isa SpeciesState
            for patch in st.patches
                C = patch.C
                nx, ny, nz = length(patch.rx), length(patch.ry), length(patch.rz)
                @inbounds for kz in 1:nz, jy in 1:ny, ix in 1:nx, s in 1:nn
                    ws = w_sp[s] * vol_x * αvol
                    c000 = Float64(C[1, 1, 1, s, ix, jy, kz])
                    c100 = Mx >= 2 ? Float64(C[2, 1, 1, s, ix, jy, kz]) : 0.0
                    c010 = My >= 2 ? Float64(C[1, 2, 1, s, ix, jy, kz]) : 0.0
                    c001 = Mz >= 2 ? Float64(C[1, 1, 2, s, ix, jy, kz]) : 0.0
                    c200 = Mx >= 3 ? Float64(C[3, 1, 1, s, ix, jy, kz]) : 0.0
                    c020 = My >= 3 ? Float64(C[1, 3, 1, s, ix, jy, kz]) : 0.0
                    c002 = Mz >= 3 ? Float64(C[1, 1, 3, s, ix, jy, kz]) : 0.0

                    loc_N += ws * c000
                    loc_vx += ws * (ux * c000 + αx * inv_sqrt2 * c100)
                    loc_vy += ws * (uy * c000 + αy * inv_sqrt2 * c010)
                    loc_vz += ws * (uz * c000 + αz * inv_sqrt2 * c001)
                    loc_v2x += ws * ((ux * ux + 0.5 * αx * αx) * c000 + sqrt2 * ux * αx * c100 + αx * αx * inv_sqrt2 * c200)
                    loc_v2y += ws * ((uy * uy + 0.5 * αy * αy) * c000 + sqrt2 * uy * αy * c010 + αy * αy * inv_sqrt2 * c020)
                    loc_v2z += ws * ((uz * uz + 0.5 * αz * αz) * c000 + sqrt2 * uz * αz * c001 + αz * αz * inv_sqrt2 * c002)
                end
            end
        else
            tbl = st.table
            i000, i100, i010, i001 = tbl.idx_000, tbl.idx_100, tbl.idx_010, tbl.idx_001
            i200, i020, i002 = tbl.idx_200, tbl.idx_020, tbl.idx_002
            for patch in st.patches
                C = patch.C
                nx, ny, nz = length(patch.rx), length(patch.ry), length(patch.rz)
                @inbounds for kz in 1:nz, jy in 1:ny, ix in 1:nx, s in 1:nn
                    ws = w_sp[s] * vol_x * αvol
                    c000 = i000 > 0 ? Float64(C[i000, s, ix, jy, kz]) : 0.0
                    c100 = i100 > 0 ? Float64(C[i100, s, ix, jy, kz]) : 0.0
                    c010 = i010 > 0 ? Float64(C[i010, s, ix, jy, kz]) : 0.0
                    c001 = i001 > 0 ? Float64(C[i001, s, ix, jy, kz]) : 0.0
                    c200 = i200 > 0 ? Float64(C[i200, s, ix, jy, kz]) : 0.0
                    c020 = i020 > 0 ? Float64(C[i020, s, ix, jy, kz]) : 0.0
                    c002 = i002 > 0 ? Float64(C[i002, s, ix, jy, kz]) : 0.0

                    loc_N += ws * c000
                    loc_vx += ws * (ux * c000 + αx * inv_sqrt2 * c100)
                    loc_vy += ws * (uy * c000 + αy * inv_sqrt2 * c010)
                    loc_vz += ws * (uz * c000 + αz * inv_sqrt2 * c001)
                    loc_v2x += ws * ((ux * ux + 0.5 * αx * αx) * c000 + sqrt2 * ux * αx * c100 + αx * αx * inv_sqrt2 * c200)
                    loc_v2y += ws * ((uy * uy + 0.5 * αy * αy) * c000 + sqrt2 * uy * αy * c010 + αy * αy * inv_sqrt2 * c020)
                    loc_v2z += ws * ((uz * uz + 0.5 * αz * αz) * c000 + sqrt2 * uz * αz * c001 + αz * αz * inv_sqrt2 * c002)
                end
            end
        end

        if AMReX.parallel_nprocs() > 1
            tot_N = Float64(AMReX.parallel_reduce_sum_real(loc_N))
            tot_vx = Float64(AMReX.parallel_reduce_sum_real(loc_vx))
            tot_vy = Float64(AMReX.parallel_reduce_sum_real(loc_vy))
            tot_vz = Float64(AMReX.parallel_reduce_sum_real(loc_vz))
            tot_v2x = Float64(AMReX.parallel_reduce_sum_real(loc_v2x))
            tot_v2y = Float64(AMReX.parallel_reduce_sum_real(loc_v2y))
            tot_v2z = Float64(AMReX.parallel_reduce_sum_real(loc_v2z))
        else
            tot_N, tot_vx, tot_vy, tot_vz = loc_N, loc_vx, loc_vy, loc_vz
            tot_v2x, tot_v2y, tot_v2z = loc_v2x, loc_v2y, loc_v2z
        end

        tot_N > 1.0e-30 || continue
        Vx = tot_vx / tot_N; Vy = tot_vy / tot_N; Vz = tot_vz / tot_N
        if sim.bc_type in (:perfect_conductor, :reflect)
            (!grid.is_periodic[1]) && (Vx = 0.0)
            (ND >= 2 && !grid.is_periodic[2]) && (Vy = 0.0)
            (ND == 3 && !grid.is_periodic[3]) && (Vz = 0.0)
        end

        ax_t = max(a_min, sqrt(2.0 * max(0.0, tot_v2x / tot_N - Vx * Vx)))
        ay_t = max(a_min, sqrt(2.0 * max(0.0, tot_v2y / tot_N - Vy * Vy)))
        az_t = max(a_min, sqrt(2.0 * max(0.0, tot_v2z / tot_N - Vz * Vz)))

        u_tgt = adapt_u ? (Vx, Vy, Vz) : (ux, uy, uz)
        α_tgt = adapt_alpha ? (ax_t, ay_t, az_t) : (αx, αy, αz)
        u_old = (ux, uy, uz)
        α_old = (αx, αy, αz)

        need_u = adapt_u && any(d -> abs(u_tgt[d] - u_old[d]) > du_tol * α_old[d], 1:3)
        need_α = adapt_alpha && any(d -> abs(α_tgt[d] / α_old[d] - 1.0) > da_tol, 1:3)

        if need_u || need_α
            remap_species_basis!(sim, si, u_tgt, α_tgt)
            n_remapped += 1
        end
    end
    return n_remapped
end

# ------------------------------------------------------------------------------
# Koshkarov et al. (2020) Section 8 Standard Benchmarks
# ------------------------------------------------------------------------------

"""
    init_whistler_1d3v!(; Nx=50, P=3, Nv=(9,9,9), nu=1.0, maxwell_flux=:central, stepper=:bs32, kwargs...)

Construct and initialize the 1D3V Whistler temperature-anisotropy instability
benchmark from Koshkarov et al. (2020), Sec. 8.2:
- `Lx = 2π`, `Bx = 1`, `ωpe/ωce = 4`, `mi/me = 1836`
- `vTe = (0.056, 0.125, 0.125)`, `vTi = 0.125 / √1836`
- Electron current perturbation `jxe(x) = 1e-3 cos(x)` via `C_{1,0,0}^e`
- Theoretical linear growth rate `γ ≈ 0.035`.
"""
function init_whistler_1d3v!(;
        Nx::Int = 50,
        P::Int = 3,
        Nv::NTuple{3, Int} = (9, 9, 9),
        nu::Real = 1.0,
        max_grid_size::Int = 32,
        maxwell_flux::Symbol = :central,
        stepper::Symbol = :bs32,
        FT::Type{<:AbstractFloat} = Float64,
        eps_j::Real = 1.0e-3,
    )
    mi_me = 1836.0
    vTe = (0.056, 0.125, 0.125)
    vTi = (0.125 / sqrt(mi_me), 0.125 / sqrt(mi_me), 0.125 / sqrt(mi_me))
    αe = ntuple(d -> sqrt(2.0) * vTe[d], Val(3))
    αi = ntuple(d -> sqrt(2.0) * vTi[d], Val(3))
    coll = nu > 0 ? KoshkarovCubicCollisions(nu) : NoCollisions()

    sp_e = HermiteSpecies(:e; q = -1.0, m = 1.0, Nv = Nv, alpha = αe, collisions = coll, FT = FT)
    sp_i = HermiteSpecies(:i; q = 1.0, m = mi_me, Nv = Nv, alpha = αi, collisions = coll, FT = FT)

    sim = HermiteSimulation(;
        dim = 1, N_cells = (Nx,), x_bounds = ((0.0, 2π),),
        species = [sp_e, sp_i], P = P, max_grid_size = max_grid_size,
        wpe_wce = 4.0, stepper = stepper, maxwell_flux = maxwell_flux,
    )

    init_fields!(sim; Bx = 1.0)
    init_maxwellian!(sim, 1; density = 1.0)
    init_maxwellian!(sim, 2; density = 1.0)

    # Seed transverse electron current perturbation j_y^e(x) = eps_j * cos(x) via C_{0,1,0}^e
    # to excite right-hand circularly polarized electromagnetic Whistler modes along x.
    # J_y^e = q_e * α_x α_y α_z * (α_y / √2) * C_{0,1,0}^e
    st_e = sim.species_states[1]
    dx = AMReX.cell_sizes(sim.grid, sim.grid.coupling_level)
    ξ = sim.basis_f64.ξ
    c010_amp = Float64(eps_j) * sqrt(2.0) / (Float64(sp_e.q) * αe[1] * αe[2] * αe[2] * αe[3])
    if sim.grid.is_gpu
        _gpu_set_whistler_c010!(sim.grid, st_e, ξ, dx, c010_amp)
    else
        for patch in st_e.patches
            C = patch.C
            rx = patch.rx
            @inbounds for ix in 1:length(rx), s in 1:P
                x = cell_node_coord(sim.grid.prob_lo[1], dx[1], first(rx) + ix - 1, ξ[s])
                C[1, 2, 1, s, ix, 1, 1] = FT(c010_amp * cos(x))
            end
        end
    end
    compute_moments!(sim.fields, sim.species_states, sim.grid)
    return sim
end

"""
    init_tearing_2d3v!(; Nx=128, Ny=36, P=3, Nv=(9,9,9), nu=1.0, kwargs...)

Construct and initialize the 2D3V double Harris-sheet tearing instability
benchmark from Koshkarov et al. (2020), Sec. 8.3 (4 species: `e1, e2, i1, i2`).
"""
function init_tearing_2d3v!(;
        Nx::Int = 64,
        Ny::Int = 24,
        P::Int = 3,
        Nv::NTuple{3, Int} = (5, 5, 5),
        nu::Real = 1.0,
        mi_me::Real = 256.0,
        wpe_wce::Real = 2.0,
        λ::Real = 16.0 / sqrt(3.0),
        Lx::Real = 200.0,
        δB::Real = 1.0e-3,
        max_grid_size::Int = 16,
        maxwell_flux::Symbol = :central,
        stepper::Symbol = :bs32,
        FT::Type{<:AbstractFloat} = Float64,
    )
    mi_me_f = Float64(mi_me)
    wpe_wce_f = Float64(wpe_wce)
    λ_f = Float64(λ)
    Lx_f = Float64(Lx)
    Ly_f = 4.0 * pi * λ_f
    # Harris sheet equilibrium (Ti/Te = 2, vTi/(ωci λ) = 1, Jz = (1/wpe_wce) ∂x By):
    # At sheet center ∂x By = 1/λ => Vzi1 - Vze1 = 1 / (wpe_wce * λ), with Vzi1 / (-Vze1) = Ti/Te = 2
    # Note: for Koshkarov's defaults (wpe_wce=2, λ=16/√3), this gives exact Vze1=-1/(32√3), Vzi1=1/(16√3)
    # when scaling by the paper's sheet current normalization (1/3, 2/3) / (wpe_wce * λ) * (3/2) ->
    # Wait: in paper Eq. (95), By = tanh((x-0.25Lx)/λ) - tanh((x-0.75Lx)/λ) - 1, so ∂x By = sech^2 / λ.
    # Jz = (1/wpe_wce) ∂x By => Vzi - Vze = 1/(wpe_wce * λ) with Ti/Te=2 => Vze = -1/(3*wpe_wce*λ), Vzi = 2/(3*wpe_wce*λ)
    # (for paper defaults wpe_wce=2, λ=16/√3: 1/(3*2*16/√3) = √3/96 = 1/(32√3), exact match!).
    Vze1 = -1.0 / (3.0 * wpe_wce_f * λ_f)
    Vze2 = -Vze1
    Vzi1 = 2.0 / (3.0 * wpe_wce_f * λ_f)
    Vzi2 = -Vzi1
    ωci = 1.0 / (mi_me_f * wpe_wce_f)
    vTi = ωci * λ_f
    vTe = vTi * sqrt(mi_me_f / 2.0)
    αe = (sqrt(2.0) * vTe, sqrt(2.0) * vTe, sqrt(2.0) * vTe)
    αi = (sqrt(2.0) * vTi, sqrt(2.0) * vTi, sqrt(2.0) * vTi)
    coll = nu > 0 ? KoshkarovCubicCollisions(nu) : NoCollisions()

    sp_e1 = HermiteSpecies(:e1; q = -1.0, m = 1.0, Nv = Nv, u = (0.0, 0.0, Vze1), alpha = αe, collisions = coll, FT = FT)
    sp_e2 = HermiteSpecies(:e2; q = -1.0, m = 1.0, Nv = Nv, u = (0.0, 0.0, Vze2), alpha = αe, collisions = coll, FT = FT)
    sp_i1 = HermiteSpecies(:i1; q = 1.0, m = mi_me_f, Nv = Nv, u = (0.0, 0.0, Vzi1), alpha = αi, collisions = coll, FT = FT)
    sp_i2 = HermiteSpecies(:i2; q = 1.0, m = mi_me_f, Nv = Nv, u = (0.0, 0.0, Vzi2), alpha = αi, collisions = coll, FT = FT)

    sim = HermiteSimulation(;
        dim = 2, N_cells = (Nx, Ny), x_bounds = ((0.0, Lx_f), (0.0, Ly_f)),
        species = [sp_e1, sp_e2, sp_i1, sp_i2], P = P, max_grid_size = max_grid_size,
        wpe_wce = wpe_wce_f, stepper = stepper, maxwell_flux = maxwell_flux,
    )

    kx = 2π / Lx_f
    ky = 2π / Ly_f
    dB = Float64(δB)
    init_fields!(
        sim;
        Bx = (x, y, z) -> -dB * ky * sin(kx * x) * sin(ky * y),
        By = (x, y, z) -> tanh((x - 0.25 * Lx_f) / λ_f) - tanh((x - 0.75 * Lx_f) / λ_f) - 1.0 - dB * kx * cos(kx * x) * cos(ky * y),
        Bz = 1.0,
    )
    n1 = (x, y, z) -> sech((x - 0.25 * Lx_f) / λ_f)^2
    n2 = (x, y, z) -> sech((x - 0.75 * Lx_f) / λ_f)^2
    init_maxwellian!(sim, 1; density = n1, Vz = Vze1)
    init_maxwellian!(sim, 2; density = n2, Vz = Vze2)
    init_maxwellian!(sim, 3; density = n1, Vz = Vzi1)
    init_maxwellian!(sim, 4; density = n2, Vz = Vzi2)
    compute_moments!(sim.fields, sim.species_states, sim.grid)
    return sim
end

"""
    init_orszag_tang_2d3v!(; Nx=64, Ny=64, P=3, Nv=(7,7,7), nu=1.0, kwargs...)

Construct and initialize the 2D3V Orszag-Tang magnetized plasma turbulence
benchmark from Koshkarov et al. (2020), Sec. 8.4.
"""
function init_orszag_tang_2d3v!(;
        Nx::Int = 64,
        Ny::Int = 64,
        P::Int = 3,
        Nv::NTuple{3, Int} = (7, 7, 7),
        nu::Real = 1.0,
        Lx::Real = 50.0,
        Ly::Real = 50.0,
        max_grid_size::Int = 16,
        maxwell_flux::Symbol = :central,
        stepper::Symbol = :bs32,
        FT::Type{<:AbstractFloat} = Float64,
    )
    mi_me = 25.0
    wpe_wce = 2.0
    va = 0.1
    δB = 0.2
    αe = (0.25, 0.25, 0.25)
    αi = (0.05, 0.05, 0.05)
    coll = nu > 0 ? KoshkarovCubicCollisions(nu) : NoCollisions()

    sp_e = HermiteSpecies(:e; q = -1.0, m = 1.0, Nv = Nv, alpha = αe, collisions = coll, FT = FT)
    sp_i = HermiteSpecies(:i; q = 1.0, m = mi_me, Nv = Nv, alpha = αi, collisions = coll, FT = FT)

    sim = HermiteSimulation(;
        dim = 2, N_cells = (Nx, Ny), x_bounds = ((0.0, Float64(Lx)), (0.0, Float64(Ly))),
        species = [sp_e, sp_i], P = P, max_grid_size = max_grid_size,
        wpe_wce = wpe_wce, stepper = stepper, maxwell_flux = maxwell_flux,
    )

    kx = 2π / Float64(Lx)
    ky = 2π / Float64(Ly)
    init_fields!(
        sim;
        Bx = (x, y, z) -> -δB * sin(ky * y + 4.1),
        By = (x, y, z) -> δB * sin(2.0 * kx * x + 2.3),
        Bz = 1.0,
    )
    Vxe = (x, y, z) -> -δB * va * sin(ky * y + 0.5)
    Vye = (x, y, z) -> δB * va * sin(kx * x + 1.4)
    Vze = (x, y, z) -> -(δB / wpe_wce) * (2.0 * kx * cos(2.0 * kx * x + 2.3) + ky * cos(ky * y + 4.1))
    init_maxwellian!(sim, 1; density = 1.0, Vx = Vxe, Vy = Vye, Vz = Vze)
    init_maxwellian!(sim, 2; density = 1.0, Vx = Vxe, Vy = Vye, Vz = 0.0)
    compute_moments!(sim.fields, sim.species_states, sim.grid)
    return sim
end
