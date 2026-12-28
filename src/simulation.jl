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

struct _SimConfig{ND, U <: AbstractUnitSystem}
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
    chunk_h::Int
    units::U
end

function _finalize_hermite_simulation(
        grid::HermiteGrid{ND},
        basis::GLLBasis{P, FT, M},
        basis_f64::GLLBasis{P, Float64, M64},
        fields::MaxwellFields{ND},
        states::Vector{SS},
        ::Type{ArrT},
        cfg::_SimConfig{ND, U},
    ) where {ND, FT <: AbstractFloat, P, M, M64, U <: AbstractUnitSystem, SS <: AbstractSpeciesState{ND, FT}, ArrT <: AbstractArray{FT}}
    sim = HermiteSimulation{ND, FT, P, M, M64, U, SS, ArrT}(
        grid, basis, basis_f64, fields, states,
        0.0, 0, 0.0, cfg.cfl, cfg.wpe_wce,
        cfg.stepper, cfg.maxwell_flux, cfg.bc_type, cfg.adaptive_dt,
        cfg.rtol, cfg.atol, cfg.glm_ch, cfg.glm_cr, cfg.glm_ce, cfg.glm_ce_cr,
        cfg.bc_config, cfg.body,
        cfg.chunk_h, cfg.units, RKStageCache{FT, ArrT}(), TimerOutput(),
    )
    sim.dt = compute_cfl_dt(sim)
    return sim
end

function _build_sparse_cpu_sim(grid, basis, basis_f64, fields, species, cfg)
    ND = ndim_spatial(grid)
    FT = eltype(species[1].u)
    states = SparseSpeciesState{ND, FT, Array{FT, 5}, Array{FT, 4}}[
        _cpu_make_sparse_species_state(grid, sp, cfg.chunk_h) for sp in species
    ]
    return _finalize_hermite_simulation(grid, basis, basis_f64, fields, states, Array{FT, 5}, cfg)
end

function _build_mixed_cpu_sim(grid, basis, basis_f64, fields, species, cfg)
    ND = ndim_spatial(grid)
    FT = eltype(species[1].u)
    states = AbstractSpeciesState{ND, FT}[_make_species_state(grid, sp; chunk_h = cfg.chunk_h) for sp in species]
    return _finalize_hermite_simulation(grid, basis, basis_f64, fields, states, AbstractArray{FT}, cfg)
end

function _build_gpu_sim(grid, basis, basis_f64, fields, species, all_dense::Bool, all_sparse::Bool, cfg)
    ND = ndim_spatial(grid)
    FT = eltype(species[1].u)
    chunk_h = cfg.chunk_h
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
    return _finalize_hermite_simulation(grid, basis, basis_f64, fields, states, ArrT, cfg)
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
    bc_typed = bc_config === nothing ? nothing :
        (bc_config isa BoundaryConfig{ND} ? bc_config : throw(ArgumentError("bc_config dimension mismatch")))
    cfg = _SimConfig{ND, typeof(units)}(
        Float64(cfl), Float64(wpe_wce),
        stepper, maxwell_flux, bc_type, adaptive_dt,
        Float64(rtol), Float64(atol),
        Float64(glm_ch), Float64(glm_cr), Float64(glm_ce), Float64(glm_ce_cr),
        bc_typed, body, chunk_h, units,
    )

    if !grid.is_gpu && all_dense
        states = SpeciesState{ND, FT, Array{FT, 7}, Array{FT, 6}}[
            _cpu_make_species_state(grid, sp, chunk_h) for sp in species
        ]
        return _finalize_hermite_simulation(grid, basis, basis_f64, fields, states, Array{FT, 7}, cfg)
    elseif !grid.is_gpu && all_sparse
        return (Base.inferencebarrier(_build_sparse_cpu_sim)::Function)(
            grid, basis, basis_f64, fields, species, cfg,
        )
    elseif !grid.is_gpu
        return (Base.inferencebarrier(_build_mixed_cpu_sim)::Function)(
            grid, basis, basis_f64, fields, species, cfg,
        )
    else
        return (Base.inferencebarrier(_build_gpu_sim)::Function)(
            grid, basis, basis_f64, fields, species, all_dense, all_sparse, cfg,
        )
    end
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
@inline LingXiaoBase.simulation_time(sim::HermiteSimulation) = sim.t
@inline LingXiaoBase.simulation_step(sim::HermiteSimulation) = sim.step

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

# Lazy zero-alloc stepper entry points (dt_use passed via sim.rk_cache.step_dt[],
# dt_next stored in sim.dt) so calling `step!(sim)` compiles ONLY the active stepper
# instead of all 6 integrators + optional collisions/body handlers.
function _step_entry_ssprk3!(sim, ext_em_bc_cb, ext_trace_bc_cb, rhs_post_cb, active_mask)
    sim.dt = ssprk3_step!(
        sim, sim.rk_cache.step_dt[];
        ext_em_bc_cb = ext_em_bc_cb, ext_trace_bc_cb = ext_trace_bc_cb,
        rhs_post_cb = rhs_post_cb, active_mask = active_mask,
    )
    return nothing
end

function _step_entry_bs32!(sim, ext_em_bc_cb, ext_trace_bc_cb, rhs_post_cb, active_mask)
    sim.dt = bs32_step!(
        sim, sim.rk_cache.step_dt[];
        adaptive = sim.adaptive_dt, rtol = sim.rtol, atol = sim.atol,
        ext_em_bc_cb = ext_em_bc_cb, ext_trace_bc_cb = ext_trace_bc_cb,
        rhs_post_cb = rhs_post_cb, active_mask = active_mask,
    )
    return nothing
end

function _step_entry_rk4!(sim, ext_em_bc_cb, ext_trace_bc_cb, rhs_post_cb, active_mask)
    sim.dt = rk4_step!(
        sim, sim.rk_cache.step_dt[];
        ext_em_bc_cb = ext_em_bc_cb, ext_trace_bc_cb = ext_trace_bc_cb,
        rhs_post_cb = rhs_post_cb, active_mask = active_mask,
    )
    return nothing
end

function _step_entry_rkf45!(sim, ext_em_bc_cb, ext_trace_bc_cb, rhs_post_cb, active_mask)
    sim.dt = rkf45_step!(
        sim, sim.rk_cache.step_dt[];
        adaptive = sim.adaptive_dt, rtol = sim.rtol, atol = sim.atol,
        ext_em_bc_cb = ext_em_bc_cb, ext_trace_bc_cb = ext_trace_bc_cb,
        rhs_post_cb = rhs_post_cb, active_mask = active_mask,
    )
    return nothing
end

function _step_entry_imex_ars222!(sim, ext_em_bc_cb, ext_trace_bc_cb, rhs_post_cb, active_mask)
    sim.dt = imex_ars222_step!(
        sim, sim.rk_cache.step_dt[];
        ext_em_bc_cb = ext_em_bc_cb, ext_trace_bc_cb = ext_trace_bc_cb,
        rhs_post_cb = rhs_post_cb, active_mask = active_mask,
    )
    return nothing
end

function _step_entry_strang_imex!(sim, ext_em_bc_cb, ext_trace_bc_cb, rhs_post_cb, active_mask)
    sim.dt = strang_imex_step!(
        sim, sim.rk_cache.step_dt[];
        ext_em_bc_cb = ext_em_bc_cb, ext_trace_bc_cb = ext_trace_bc_cb,
        rhs_post_cb = rhs_post_cb, active_mask = active_mask,
    )
    return nothing
end

function _step_entry_lm_collisions!(sim, active_mask)
    apply_local_maxwellian_collisions!(sim, 0.5 * sim.rk_cache.step_dt[]; active_mask = active_mask)
    return nothing
end

function _step_entry_body_post!(sim, body)
    apply_body_post_step!(sim, body, sim.rk_cache.step_dt[])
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
    sim.rk_cache.step_dt[] = dt_use
    has_lm = false
    for st in sim.species_states
        if st.species.collisions isa LocalMaxwellianCollisions
            has_lm = true
            break
        end
    end
    if has_lm
        _cold_call!(_step_entry_lm_collisions!, sim, active_mask)
    end
    stepper = sim.stepper
    if stepper === :ssprk3
        _cold_call!(_step_entry_ssprk3!, sim, ext_em_bc_cb, ext_trace_bc_cb, rhs_post_cb, active_mask)
    elseif stepper === :bs32
        _cold_call!(_step_entry_bs32!, sim, ext_em_bc_cb, ext_trace_bc_cb, rhs_post_cb, active_mask)
    elseif stepper === :rk4
        _cold_call!(_step_entry_rk4!, sim, ext_em_bc_cb, ext_trace_bc_cb, rhs_post_cb, active_mask)
    elseif stepper === :rkf45
        _cold_call!(_step_entry_rkf45!, sim, ext_em_bc_cb, ext_trace_bc_cb, rhs_post_cb, active_mask)
    elseif stepper === :imex_ars222
        _cold_call!(_step_entry_imex_ars222!, sim, ext_em_bc_cb, ext_trace_bc_cb, rhs_post_cb, active_mask)
    elseif stepper === :strang_imex
        _cold_call!(_step_entry_strang_imex!, sim, ext_em_bc_cb, ext_trace_bc_cb, rhs_post_cb, active_mask)
    else
        throw(ArgumentError("Unsupported stepper :$stepper"))
    end
    if has_lm
        sim.rk_cache.step_dt[] = dt_use
        _cold_call!(_step_entry_lm_collisions!, sim, active_mask)
    end
    body = sim.body
    if body !== nothing
        sim.rk_cache.step_dt[] = dt_use
        _cold_call!(_step_entry_body_post!, sim, body)
    end
    return sim.dt
end

"""
    step!(sim::HermiteSimulation; dt = nothing, ext_em_bc_cb = nothing, ext_trace_bc_cb = nothing, rhs_post_cb = nothing, active_mask = nothing) -> Float64

Advance `sim` by a single time step using `sim.stepper`.
"""
function LingXiaoBase.step!(
        sim::HermiteSimulation;
        dt::Union{Nothing, Real} = nothing,
        ext_em_bc_cb = nothing,
        ext_trace_bc_cb = nothing,
        rhs_post_cb = nothing,
        active_mask::Union{Nothing, AMReX.JliMultiFab} = nothing,
    )::Float64
    return _run_step_with_stream(sim) do
        _step_impl!(sim, dt, ext_em_bc_cb, ext_trace_bc_cb, rhs_post_cb, active_mask)
    end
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

@inline function _write_maxwellian_node!(
        C::Array{FT, 7}, ::Nothing, s::Int, ix::Int, jy::Int, kz::Int,
        dens::Float64, cx::Vector{Float64}, cy::Vector{Float64}, cz::Vector{Float64},
        Mx::Int, My::Int, Mz::Int,
    ) where {FT <: AbstractFloat}
    @inbounds for p in 1:Mz, m in 1:My
        d_cp_cm = dens * cz[p] * cy[m]
        for n in 1:Mx
            C[n, m, p, s, ix, jy, kz] = FT(d_cp_cm * cx[n])
        end
    end
    return nothing
end

@inline function _write_maxwellian_node!(
        C::Array{FT, 5}, tbl::SparseModeTable, s::Int, ix::Int, jy::Int, kz::Int,
        dens::Float64, cx::Vector{Float64}, cy::Vector{Float64}, cz::Vector{Float64},
        ::Int, ::Int, ::Int,
    ) where {FT <: AbstractFloat}
    modes = tbl.modes
    @inbounds for h in 1:tbl.n_modes
        n, m, p = modes[h]
        C[h, s, ix, jy, kz] = FT(dens * cz[p + 1] * cy[m + 1] * cx[n + 1])
    end
    return nothing
end

function _init_maxwellian_patch!(
        C::Array{FT},
        tbl::Union{Nothing, SparseModeTable},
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
            _write_maxwellian_node!(C, tbl, s, ix, jy, kz, dens, cx, cy, cz, Mx, My, Mz)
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
    tbl = st isa SparseSpeciesState ? st.table : nothing

    for patch in st.patches
        if grid.is_gpu
            C_host = Array{FT}(undef, size(patch.C))
            _init_maxwellian_patch!(
                C_host, tbl, cx, cy, cz, grid, ξ, dx, patch.rx, patch.ry, patch.rz, sp,
                density, Vx, Vy, Vz, vTx_f, vTy_f, vTz_f,
            )
            copyto!(patch.C, C_host)
        else
            _init_maxwellian_patch!(
                patch.C, tbl, cx, cy, cz, grid, ξ, dx, patch.rx, patch.ry, patch.rz, sp,
                density, Vx, Vy, Vz, vTx_f, vTy_f, vTz_f,
            )
        end
    end
    sim.rk_cache.fsal_valid[] = false
    return sim
end

# ------------------------------------------------------------------------------
# General Non-Maxwellian VDF Initialization & Mean Field / Coefficient Helpers
# ------------------------------------------------------------------------------

function _host_mf_0(mf::AMReX.JlMultiFab)
    return AMReX.is_device_accessible(mf) ?
        AMReX.copy_mf_to_host!(AMReX.pinned_multifab(mf; nghost = 0), mf; nghost = 0, sync = true) :
        mf
end

function _infer_mean_B(sim::HermiteSimulation{ND, FT, P})::NTuple{3, Float64} where {ND, FT, P}
    grid = sim.grid
    grid.is_gpu && AMReX.sync_julia_stream!()
    dx = AMReX.cell_sizes(grid, grid.coupling_level)
    vol_x = prod(d -> dx[d] * 0.5, 1:ND)
    w_sp = spatial_node_weights(sim.basis_f64, Val(ND))
    nn = P^ND
    has_b0 = sim.fields.has_B0[]
    bx_mf = _host_mf_0(sim.fields.Bx)
    by_mf = _host_mf_0(sim.fields.By)
    bz_mf = _host_mf_0(sim.fields.Bz)
    b0x_mf = has_b0 ? _host_mf_0(sim.fields.B0x) : bx_mf
    b0y_mf = has_b0 ? _host_mf_0(sim.fields.B0y) : by_mf
    b0z_mf = has_b0 ? _host_mf_0(sim.fields.B0z) : bz_mf
    loc_vol = 0.0
    loc_bx = 0.0
    loc_by = 0.0
    loc_bz = 0.0
    AMReX.each_fab(bx_mf) do mfi, vbx, bx
        by = AMReX.array4(by_mf, mfi)
        bz = AMReX.array4(bz_mf, mfi)
        b0x = has_b0 ? AMReX.array4(b0x_mf, mfi) : bx
        b0y = has_b0 ? AMReX.array4(b0y_mf, mfi) : by
        b0z = has_b0 ? AMReX.array4(b0z_mf, mfi) : bz
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for k in rz, j in ry, i in rx, s in 1:nn
            wt = w_sp[s] * vol_x
            loc_vol += wt
            loc_bx += wt * (bx[i, j, k, s] + (has_b0 ? b0x[i, j, k, s] : 0.0))
            loc_by += wt * (by[i, j, k, s] + (has_b0 ? b0y[i, j, k, s] : 0.0))
            loc_bz += wt * (bz[i, j, k, s] + (has_b0 ? b0z[i, j, k, s] : 0.0))
        end
    end
    if Int(AMReX.parallel_nprocs()) > 1
        tot_vol = Float64(AMReX.parallel_reduce_sum_real(loc_vol))
        tot_bx = Float64(AMReX.parallel_reduce_sum_real(loc_bx))
        tot_by = Float64(AMReX.parallel_reduce_sum_real(loc_by))
        tot_bz = Float64(AMReX.parallel_reduce_sum_real(loc_bz))
    else
        tot_vol, tot_bx, tot_by, tot_bz = loc_vol, loc_bx, loc_by, loc_bz
    end
    tot_vol > 1.0e-30 || return (0.0, 0.0, 0.0)
    return (tot_bx / tot_vol, tot_by / tot_vol, tot_bz / tot_vol)
end

function _resolve_b_hat(
        sim::HermiteSimulation,
        b_hat::Union{Nothing, NTuple{3, Real}},
    )::NTuple{3, Float64}
    if b_hat !== nothing
        bv = SVector{3, Float64}(Float64(b_hat[1]), Float64(b_hat[2]), Float64(b_hat[3]))
        bn = norm(bv)
        bn > 0.0 || throw(ArgumentError("b_hat must be nonzero, got $b_hat"))
        return (bv[1] / bn, bv[2] / bn, bv[3] / bn)
    end
    bm = _infer_mean_B(sim)
    bn = norm(SVector{3, Float64}(bm[1], bm[2], bm[3]))
    if bn > 1.0e-30
        return (bm[1] / bn, bm[2] / bn, bm[3] / bn)
    end
    return (0.0, 0.0, 1.0)
end

function _mean_species_coeffs(
        sim::HermiteSimulation{ND, FT, P},
        species_idx::Int,
    )::Array{Float64, 3} where {ND, FT, P}
    grid = sim.grid
    grid.is_gpu && AMReX.sync_julia_stream!()
    st = sim.species_states[species_idx]
    sp = st.species
    Mx, My, Mz = sp.M
    dx = AMReX.cell_sizes(grid, grid.coupling_level)
    vol_x = prod(d -> dx[d] * 0.5, 1:ND)
    w_sp = spatial_node_weights(sim.basis_f64, Val(ND))
    nn = P^ND
    loc_vol = 0.0
    loc_C = zeros(Float64, Mx, My, Mz)

    if st isa SpeciesState
        for patch in st.patches
            C = grid.is_gpu ? Array(patch.C) : patch.C
            nx, ny, nz = length(patch.rx), length(patch.ry), length(patch.rz)
            @inbounds for kz in 1:nz, jy in 1:ny, ix in 1:nx, s in 1:nn
                wt = w_sp[s] * vol_x
                loc_vol += wt
                for p in 1:Mz, m in 1:My, n in 1:Mx
                    loc_C[n, m, p] += wt * Float64(C[n, m, p, s, ix, jy, kz])
                end
            end
        end
    else
        modes = st.table.modes
        nm = st.table.n_modes
        for patch in st.patches
            C = grid.is_gpu ? Array(patch.C) : patch.C
            nx, ny, nz = length(patch.rx), length(patch.ry), length(patch.rz)
            @inbounds for kz in 1:nz, jy in 1:ny, ix in 1:nx, s in 1:nn
                wt = w_sp[s] * vol_x
                loc_vol += wt
                for h in 1:nm
                    n, m, p = modes[h]
                    loc_C[n + 1, m + 1, p + 1] += wt * Float64(C[h, s, ix, jy, kz])
                end
            end
        end
    end

    if Int(AMReX.parallel_nprocs()) > 1
        tot_vol = Float64(AMReX.parallel_reduce_sum_real(loc_vol))
        for idx in eachindex(loc_C)
            loc_C[idx] = Float64(AMReX.parallel_reduce_sum_real(loc_C[idx]))
        end
    else
        tot_vol = loc_vol
    end
    tot_vol > 1.0e-30 && (loc_C ./= tot_vol)
    return loc_C
end

@inline function _write_proto_node!(
        C::Array{FT, 7}, ::Nothing, s::Int, ix::Int, jy::Int, kz::Int,
        dens::Float64, C_proto::Array{Float64, 3}, Mx::Int, My::Int, Mz::Int,
    ) where {FT <: AbstractFloat}
    @inbounds for p in 1:Mz, m in 1:My, n in 1:Mx
        C[n, m, p, s, ix, jy, kz] = FT(dens * C_proto[n, m, p])
    end
    return nothing
end

@inline function _write_proto_node!(
        C::Array{FT, 5}, tbl::SparseModeTable, s::Int, ix::Int, jy::Int, kz::Int,
        dens::Float64, C_proto::Vector{Float64}, ::Int, ::Int, ::Int,
    ) where {FT <: AbstractFloat}
    @inbounds for h in 1:tbl.n_modes
        C[h, s, ix, jy, kz] = FT(dens * C_proto[h])
    end
    return nothing
end

function _init_vdf_patch!(
        C::Array{FT},
        tbl::Union{Nothing, SparseModeTable},
        C_proto,
        grid::HermiteGrid{ND},
        ξ::SVector{P, Float64},
        dx::NTuple{3, Float64},
        rx::UnitRange{Int},
        ry::UnitRange{Int},
        rz::UnitRange{Int},
        sp::HermiteSpecies{FT},
        dens_f::FD,
    ) where {ND, FT <: AbstractFloat, P, FD}
    Mx, My, Mz = sp.M
    nn = P^ND
    nx, ny, nz = length(rx), length(ry), length(rz)
    @inbounds for kz in 1:nz, jy in 1:ny, ix in 1:nx
        ig = first(rx) + ix - 1
        jg = first(ry) + jy - 1
        kg = first(rz) + kz - 1
        for s in 1:nn
            x, y, z = _node_xyz(grid, ξ, dx, ig, jg, kg, s)
            dens = _eval_spatial(dens_f, x, y, z)
            _write_proto_node!(C, tbl, s, ix, jy, kz, dens, C_proto, Mx, My, Mz)
        end
    end
    return nothing
end

"""
    init_vdf!(sim::HermiteSimulation, species_idx::Int, C_proto::AbstractArray{<:Real}; density = 1.0)
    init_vdf!(sim::HermiteSimulation, species_idx::Int, f::Function; density = 1.0, method = :sw, kwargs...)
    init_vdf!(sim::HermiteSimulation, species_idx::Int, vx, vy, vz, F::AbstractArray{<:Real, 3}; density = 1.0, method = :aw, kwargs...)
    init_vdf!(sim::HermiteSimulation, species_idx::Int, v_perp, v_para, F::AbstractMatrix{<:Real}; b_hat = nothing, density = 1.0, method = :sw, kwargs...)

Initialize species `species_idx` from a precomputed Hermite coefficient prototype
`C_proto`, a 3D callable `f(vx, vy, vz)`, a 3D Cartesian table `(vx, vy, vz, F)`,
or a 2D gyrotropic table `(v_perp, v_para, F)` (auto-inferring `b_hat` from the
volume-weighted mean magnetic field in `sim.fields`, falling back to `(0, 0, 1)`
when the mean field vanishes), modulated by scalar or spatial function
`density(x, y, z)`.

When `PlasmaPopulations` (or `PlasmaBO`) is loaded, `init_vdf!` also accepts
`PlasmaPopulations.AbstractVDF`, `PlasmaPopulations.Population`, and
`PlasmaBO.HermiteVDF`.
"""
function init_vdf!(
        sim::HermiteSimulation{ND, FT, P},
        species_idx::Int,
        C_proto::AbstractArray{<:Real};
        density = 1.0,
    ) where {ND, FT, P}
    grid = sim.grid
    dx = AMReX.cell_sizes(grid, grid.coupling_level)
    ξ = sim.basis_f64.ξ
    st = sim.species_states[species_idx]
    sp = st.species
    tbl = st isa SparseSpeciesState ? st.table : nothing
    C_dense = _unpack_species_coeffs(C_proto, sp)
    proto_use = tbl === nothing ? C_dense : Float64[C_dense[n + 1, m + 1, p + 1] for (n, m, p) in tbl.modes]

    for patch in st.patches
        if grid.is_gpu
            C_host = Array{FT}(undef, size(patch.C))
            _init_vdf_patch!(C_host, tbl, proto_use, grid, ξ, dx, patch.rx, patch.ry, patch.rz, sp, density)
            copyto!(patch.C, C_host)
        else
            _init_vdf_patch!(patch.C, tbl, proto_use, grid, ξ, dx, patch.rx, patch.ry, patch.rz, sp, density)
        end
    end
    sim.rk_cache.fsal_valid[] = false
    return sim
end

function init_vdf!(
        sim::HermiteSimulation,
        species_idx::Int,
        f::Function;
        density = 1.0,
        method::Symbol = :sw,
        kwargs...,
    )
    sp = sim.species_states[species_idx].species
    C_proto = project_vdf(f, sp; method = method, kwargs...)
    return init_vdf!(sim, species_idx, C_proto; density = density)
end

function init_vdf!(
        sim::HermiteSimulation,
        species_idx::Int,
        vx::AbstractVector,
        vy::AbstractVector,
        vz::AbstractVector,
        F::AbstractArray{<:Real, 3};
        density = 1.0,
        method::Symbol = :aw,
        kwargs...,
    )
    sp = sim.species_states[species_idx].species
    C_proto = project_vdf(vx, vy, vz, F, sp; method = method, kwargs...)
    return init_vdf!(sim, species_idx, C_proto; density = density)
end

function init_vdf!(
        sim::HermiteSimulation,
        species_idx::Int,
        v_perp::AbstractVector,
        v_para::AbstractVector,
        F::AbstractMatrix{<:Real};
        b_hat::Union{Nothing, NTuple{3, Real}} = nothing,
        density = 1.0,
        method::Symbol = :sw,
        kwargs...,
    )
    sp = sim.species_states[species_idx].species
    bh = _resolve_b_hat(sim, b_hat)
    C_proto = project_gyrotropic_vdf(v_perp, v_para, F, sp; b_hat = bh, method = method, kwargs...)
    return init_vdf!(sim, species_idx, C_proto; density = density)
end

"""
    to_plasma(sim::HermiteSimulation; b_hat = nothing, B0 = nothing)
    to_plasma(sim::HermiteSimulation, ::Val{:hermite}; b_hat = nothing, B0 = nothing, N_para = nothing, N_perp = nothing)

Construct a physical SI `PlasmaPopulations.Plasma` from `sim` using
`LingXiaoBase.HermiteUnits`. Requires loading `PlasmaPopulations` (and `PlasmaBO`
for `Val(:hermite)`).
"""
function to_plasma end

"""
    to_hermite_vdf(C_slice, sp::HermiteSpecies; b_hat = (0.0, 0.0, 1.0), v_scale = 1.0, ...)

Convert a 3D dense or 1D sparse AW Hermite coefficient slice into a gyrotropic
`PlasmaBO.HermiteVDF`. Requires loading `PlasmaBO` and `PlasmaPopulations`.
"""
function to_hermite_vdf end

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

@inline function _apply_basis_transform_3d!(
        buf1::Array{Float64, 3}, buf2::Array{Float64, 3}, src::Array{Float64, 3},
        Tx::Matrix{Float64}, Ty::Matrix{Float64}, Tz::Matrix{Float64},
        Mx::Int, My::Int, Mz::Int,
    )
    @inbounds begin
        for p in 1:Mz, m in 1:My, n2 in 1:Mx
            acc = 0.0
            for n1 in 1:Mx
                acc += Tx[n2, n1] * src[n1, m, p]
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
    end
    return nothing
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

    buf0 = zeros(Float64, Mx, My, Mz)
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
                for p in 1:Mz, m in 1:My, n in 1:Mx
                    buf0[n, m, p] = Float64(C[n, m, p, s, ix, jy, kz])
                end
                _apply_basis_transform_3d!(buf1, buf2, buf0, Tx, Ty, Tz, Mx, My, Mz)
                for p in 1:Mz, m in 1:My, n in 1:Mx
                    C[n, m, p, s, ix, jy, kz] = FT(buf1[n, m, p])
                end
            end
        end
    else
        tbl = st.table
        modes = tbl.modes
        nm = tbl.n_modes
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
                _apply_basis_transform_3d!(buf1, buf2, buf0, Tx, Ty, Tz, Mx, My, Mz)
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
        else
            mi = _moment_indices(st)
            stride = mi.nh
            i000, i100, i010, i001 = mi.i000, mi.i100, mi.i010, mi.i001
            i200, i020, i002 = mi.i200, mi.i020, mi.i002
            ux2_a = ux * ux + 0.5 * αx * αx
            uy2_a = uy * uy + 0.5 * αy * αy
            uz2_a = uz * uz + 0.5 * αz * αz
            s2_uxa = sqrt2 * ux * αx
            s2_uya = sqrt2 * uy * αy
            s2_uza = sqrt2 * uz * αz
            a2_x = αx * αx * inv_sqrt2
            a2_y = αy * αy * inv_sqrt2
            a2_z = αz * αz * inv_sqrt2
            for patch in st.patches
                C = patch.C
                ncells = length(patch.rx) * length(patch.ry) * length(patch.rz)
                @inbounds for cell_lin in 0:(ncells - 1)
                    cell_base = cell_lin * nn
                    for s in 1:nn
                        base_off = (cell_base + (s - 1)) * stride
                        ws = w_sp[s] * vol_x * αvol
                        c000 = _get_moment(C, base_off, i000)
                        c100 = _get_moment(C, base_off, i100)
                        c010 = _get_moment(C, base_off, i010)
                        c001 = _get_moment(C, base_off, i001)
                        c200 = _get_moment(C, base_off, i200)
                        c020 = _get_moment(C, base_off, i020)
                        c002 = _get_moment(C, base_off, i002)

                        loc_N += ws * c000
                        loc_vx += ws * (ux * c000 + αx * inv_sqrt2 * c100)
                        loc_vy += ws * (uy * c000 + αy * inv_sqrt2 * c010)
                        loc_vz += ws * (uz * c000 + αz * inv_sqrt2 * c001)
                        loc_v2x += ws * (ux2_a * c000 + s2_uxa * c100 + a2_x * c200)
                        loc_v2y += ws * (uy2_a * c000 + s2_uya * c010 + a2_y * c020)
                        loc_v2z += ws * (uz2_a * c000 + s2_uza * c001 + a2_z * c002)
                    end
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
    coll = nu > 0 ? CubicCollisions(nu) : NoCollisions()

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
    coll = nu > 0 ? CubicCollisions(nu) : NoCollisions()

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
    coll = nu > 0 ? CubicCollisions(nu) : NoCollisions()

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
