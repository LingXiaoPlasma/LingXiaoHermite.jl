# LingXiaoHermite.jl Demonstration 2: Collisionless Kinetic Landau Damping
# Ported from LingXiaoBoltzX.jl/examples/demo_landau_damping.jl
#
# Physics: Electrostatic Langmuir wave damping in 1D1V (exact Vlasov-Poisson via
# 1D Ampère's law ∂t Ex = -Jx with immobile neutralizing background).
# Reference: ω_r ≈ 1.4156, γ_L ≈ -0.1533 for k = 0.5, v_th = 1.0.

include(joinpath(@__DIR__, "example_utils.jl"))

using AMReX
using LingXiaoHermite

function setup_landau_damping(;
        Nx::Integer = 16,
        Nvx::Integer = 32,
        k::Real = 0.5,
        alpha::Real = 0.05,
        vth::Real = 1.0,
        nu::Real = 0.5,
        P::Integer = 4,
        FT::Type = Float64,
    )
    L = 2π / Float64(k)
    coll = nu > 0 ? KoshkarovCubicCollisions(nu) : NoCollisions()
    sp_e = HermiteSpecies(
        :e; q = -1.0, m = 1.0,
        Nv = (Int(Nvx), 0, 0),
        alpha = (sqrt(2.0) * Float64(vth), 1.0, 1.0),
        collisions = coll,
        FT = FT,
    )
    sim = HermiteSimulation(;
        dim = 1, N_cells = (Int(Nx),), x_bounds = ((0.0, L),),
        species = [sp_e], P = Int(P), max_grid_size = max(4, Int(Nx) ÷ 2),
        wpe_wce = 1.0, stepper = :ssprk3, maxwell_flux = :central,
    )
    # Gauss's law: ∂x Ex = ρ = -(n_e - 1) = -α cos(k x) => Ex(x, 0) = -(α / k) sin(k x)
    init_fields!(sim; Ex = (x, y, z) -> -(Float64(alpha) / Float64(k)) * sin(Float64(k) * x))
    init_maxwellian!(
        sim, 1;
        density = (x, y, z) -> 1.0 + Float64(alpha) * cos(Float64(k) * x),
        vTx = vth, vTy = 1.0 / sqrt(2.0), vTz = 1.0 / sqrt(2.0),
    )
    compute_moments!(sim.fields, sim.species_states, sim.grid)
    return sim
end

function run_demo_landau_damping(; t_end::Real = 10.0, dt::Union{Real, Nothing} = nothing, kwargs...)
    sim = setup_landau_damping(; kwargs...)
    dt_use = dt === nothing ? min(0.01, compute_cfl_dt(sim; cfl = 0.35)) : Float64(dt)
    n_steps = example_steps(max(1, ceil(Int, Float64(t_end) / dt_use)))
    dt_use = smoke_mode() ? dt_use : Float64(t_end) / n_steps

    _, E_initial = extract_1d_field(sim.fields.Ex, sim.basis_f64, sim.grid)
    times = Float64[sim.t]
    E_history = Float64[maximum(abs, E_initial)]
    E_mid = copy(E_initial)

    for s in 1:n_steps
        step!(sim; dt = dt_use)
        _, Ex_now = extract_1d_field(sim.fields.Ex, sim.basis_f64, sim.grid)
        push!(times, sim.t)
        push!(E_history, maximum(abs, Ex_now))
        if s == div(n_steps, 2)
            E_mid = copy(Ex_now)
        end
    end

    _, E_final = extract_1d_field(sim.fields.Ex, sim.basis_f64, sim.grid)
    x_ps, vx_nodes, f_phase = extract_1d_phase_space(sim, 1; vx_grid = range(-6.0, 6.0, length = 129))

    return (
        sim = sim, x = x_ps, vx = vx_nodes,
        times = times, E_history = E_history,
        E_initial = E_initial, E_mid = E_mid, E_final = E_final,
        f_phase = f_phase, gamma_theory = 0.1533, t_final = sim.t,
    )
end

if abspath(PROGRAM_FILE) == @__FILE__
    !AMReX.amrex_initialized() && AMReX.amrex_init(false)
    try
        res = run_demo_landau_damping()
        println("Landau damping demo finished at t = $(round(res.t_final, digits = 2)), |Ex|_0 = $(round(res.E_history[1], sigdigits = 3)), |Ex|_end = $(round(res.E_history[end], sigdigits = 3)).")
    finally
        AMReX.amrex_finalize()
    end
end
