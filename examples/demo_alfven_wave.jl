# LingXiaoHermite.jl Demonstration 4: Circularly Polarized Alfvén Wave Propagation
# Ported from LingXiaoBoltzX.jl/examples/demo_alfven_wave.jl
#
# Physics: Finite-amplitude circularly polarized Alfvén wave propagating along
# a uniform guide field Bx = B0 in a 1D3V two-species (electron + ion) plasma.

include(joinpath(@__DIR__, "example_utils.jl"))

using AMReX
using LingXiaoHermite

function setup_alfven_wave(;
        Nx::Integer = 16,
        Nv::NTuple{3, Integer} = (4, 4, 4),
        deltaB::Real = 0.1,
        B0::Real = 1.0,
        mi_me::Real = 25.0,
        wpe_wce::Real = 2.0,
        P::Integer = 3,
        max_grid_size::Integer = 8,
        FT::Type = Float64,
    )
    Lx = 2π
    va = (Float64(B0) / Float64(wpe_wce)) / sqrt(Float64(mi_me))
    vTi = 0.5 * va
    vTe = vTi * sqrt(Float64(mi_me))
    αe = ntuple(_ -> sqrt(2.0) * vTe, Val(3))
    αi = ntuple(_ -> sqrt(2.0) * vTi, Val(3))
    coll = KoshkarovCubicCollisions(0.5)

    sp_e = HermiteSpecies(:e; q = -1.0, m = 1.0, Nv = (Int(Nv[1]), Int(Nv[2]), Int(Nv[3])), alpha = αe, collisions = coll, FT = FT)
    sp_i = HermiteSpecies(:i; q =  1.0, m = Float64(mi_me), Nv = (Int(Nv[1]), Int(Nv[2]), Int(Nv[3])), alpha = αi, collisions = coll, FT = FT)

    sim = HermiteSimulation(;
        dim = 1, N_cells = (Int(Nx),), x_bounds = ((0.0, Lx),),
        species = [sp_e, sp_i], P = Int(P), max_grid_size = Int(max_grid_size),
        wpe_wce = Float64(wpe_wce), stepper = :ssprk3, maxwell_flux = :central,
    )

    k = 2π / Lx
    dB = Float64(deltaB)
    # Alfvén eigenmode: δu_⊥ = -va * (δB_⊥ / B0), E_⊥ = -u_⊥ × B0
    init_fields!(
        sim;
        Bx = Float64(B0),
        By = (x, y, z) -> dB * cos(k * x),
        Bz = (x, y, z) -> dB * sin(k * x),
        Ey = (x, y, z) -> -va * dB * sin(k * x),
        Ez = (x, y, z) ->  va * dB * cos(k * x),
    )
    uy_fn = (x, y, z) -> -va * (dB / Float64(B0)) * cos(k * x)
    uz_fn = (x, y, z) -> -va * (dB / Float64(B0)) * sin(k * x)
    init_maxwellian!(sim, 1; density = 1.0, Vy = uy_fn, Vz = uz_fn)
    init_maxwellian!(sim, 2; density = 1.0, Vy = uy_fn, Vz = uz_fn)
    compute_moments!(sim.fields, sim.species_states, sim.grid)
    return sim
end

function run_demo_alfven_wave(; t_end::Real = 1.0, dt::Union{Real, Nothing} = nothing, kwargs...)
    sim = setup_alfven_wave(; kwargs...)
    dt_use = dt === nothing ? min(0.01, compute_cfl_dt(sim; cfl = 0.35)) : Float64(dt)
    n_steps = example_steps(max(1, ceil(Int, Float64(t_end) / dt_use)))
    dt_use = smoke_mode() ? dt_use : Float64(t_end) / n_steps

    x, By0 = extract_1d_field(sim.fields.By, sim.basis_f64, sim.grid)
    _, Bz0 = extract_1d_field(sim.fields.Bz, sim.basis_f64, sim.grid)
    d0 = compute_diagnostics(sim)

    for _ in 1:n_steps
        step!(sim; dt = dt_use)
    end

    d1 = compute_diagnostics(sim)
    _, By = extract_1d_field(sim.fields.By, sim.basis_f64, sim.grid)
    _, Bz = extract_1d_field(sim.fields.Bz, sim.basis_f64, sim.grid)

    return (
        sim = sim, x = x, By0 = By0, Bz0 = Bz0, By = By, Bz = Bz,
        t_final = sim.t, dE_rel = abs(d1.total_energy - d0.total_energy) / d0.total_energy,
    )
end

if abspath(PROGRAM_FILE) == @__FILE__
    !AMReX.amrex_initialized() && AMReX.amrex_init(false)
    try
        res = run_demo_alfven_wave()
        println("Alfvén wave demo finished at t = $(round(res.t_final, digits = 3)), ΔE/E0 = $(round(res.dE_rel, sigdigits = 3)).")
    finally
        AMReX.amrex_finalize()
    end
end
