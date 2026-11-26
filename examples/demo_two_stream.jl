# LingXiaoHermite.jl Demonstration 3: Counter-Streaming Beam (Two-Stream) Instability
# Ported from LingXiaoBoltzX.jl/examples/demo_two_stream.jl
#
# Physics: Electrostatic two-stream instability producing exponential electric field
# energy growth, nonlinear saturation, and a phase-space BGK vortex hole in f(x, vx).

include(joinpath(@__DIR__, "example_utils.jl"))

using AMReX
using LingXiaoHermite

function setup_two_stream(;
        Nx::Integer = 20,
        Nvx::Integer = 36,
        k::Real = 0.5,
        v0::Real = 1.3,
        vth::Real = 0.35,
        alpha::Real = 0.05,
        nu::Real = 1.0,
        P::Integer = 4,
        FT::Type = Float64,
    )
    L = 2π / Float64(k)
    coll = nu > 0 ? KoshkarovCubicCollisions(nu) : NoCollisions()
    # Center the Hermite basis at u = 0 with α_x covering both ±v0 beams and the BGK vortex
    αx = sqrt(2.0) * 0.85
    sp_e = HermiteSpecies(
        :e; q = -1.0, m = 1.0,
        Nv = (Int(Nvx), 0, 0),
        alpha = (αx, 1.0, 1.0),
        collisions = coll,
        FT = FT,
    )
    sim = HermiteSimulation(;
        dim = 1, N_cells = (Int(Nx),), x_bounds = ((0.0, L),),
        species = [sp_e], P = Int(P), max_grid_size = max(4, Int(Nx) ÷ 2),
        wpe_wce = 1.0, stepper = :ssprk3, maxwell_flux = :central,
    )

    # Gauss's law: Ex(x, 0) = -(α / k) sin(k x)
    init_fields!(sim; Ex = (x, y, z) -> -(Float64(alpha) / Float64(k)) * sin(Float64(k) * x))

    # Project sum of two counter-streaming Maxwellian beams at ±v0 onto the AW Hermite basis
    st = sim.species_states[1]
    dx = AMReX.cell_sizes(sim.grid, 0)
    ξ = sim.basis_f64.ξ
    vT = (Float64(vth), 1.0 / sqrt(2.0), 1.0 / sqrt(2.0))
    c_beam = [
        0.5 * (
            maxwellian_hermite_coeff(n, 0, 0, 1.0, (Float64(v0), 0.0, 0.0), vT, sp_e.u, sp_e.alpha) +
                maxwellian_hermite_coeff(n, 0, 0, 1.0, (-Float64(v0), 0.0, 0.0), vT, sp_e.u, sp_e.alpha)
        ) for n in 0:Int(Nvx)
    ]
    for patch in st.patches
        C = patch.C
        rx = patch.rx
        @inbounds for ix in 1:length(rx), s in 1:Int(P)
            x = cell_node_coord(sim.grid.prob_lo[1], dx[1], first(rx) + ix - 1, ξ[s])
            pert = 1.0 + Float64(alpha) * cos(Float64(k) * x)
            for n in 1:(Int(Nvx) + 1)
                C[n, 1, 1, s, ix, 1, 1] = FT(pert * c_beam[n])
            end
        end
    end
    compute_moments!(sim.fields, sim.species_states, sim.grid)
    return sim
end

function run_demo_two_stream(; t_end::Real = 13.8, dt::Union{Real, Nothing} = nothing, kwargs...)
    sim = setup_two_stream(; kwargs...)
    dt_use = dt === nothing ? min(0.01, compute_cfl_dt(sim; cfl = 0.35)) : Float64(dt)
    n_steps = example_steps(max(1, ceil(Int, Float64(t_end) / dt_use)))
    dt_use = smoke_mode() ? dt_use : Float64(t_end) / n_steps

    times = Float64[sim.t]
    WE_history = Float64[compute_diagnostics(sim).electric_energy]

    for _ in 1:n_steps
        step!(sim; dt = dt_use)
        push!(times, sim.t)
        push!(WE_history, compute_diagnostics(sim).electric_energy)
    end

    x_ps, vx_nodes, f_phase = extract_1d_phase_space(sim, 1; vx_grid = range(-4.0, 4.0, length = 129))
    _, rho_final = extract_1d_field(sim.fields.rho, sim.basis_f64, sim.grid)

    return (
        sim = sim, x = x_ps, vx = vx_nodes,
        times = times, WE_history = WE_history,
        f_phase = f_phase, n_final = -rho_final,
        t_final = sim.t,
    )
end

if abspath(PROGRAM_FILE) == @__FILE__
    !AMReX.amrex_initialized() && AMReX.amrex_init(false)
    try
        res = run_demo_two_stream()
        println("Two-stream demo finished at t = $(round(res.t_final, digits = 2)), max W_E = $(round(maximum(res.WE_history), sigdigits = 3)).")
    finally
        AMReX.amrex_finalize()
    end
end
