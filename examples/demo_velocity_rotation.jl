# LingXiaoHermite.jl Demonstration 1: Velocity Space Rotation & Gyration
# Ported from LingXiaoBoltzX.jl/examples/demo_velocity_rotation.jl
#
# Physics: An off-center Maxwellian ion beam in (vx, vy) gyrates under a uniform
# perpendicular magnetic field B = (0, 0, B0) at cyclotron frequency Ω = q B0 / m.

include(joinpath(@__DIR__, "example_utils.jl"))

using AMReX
using LingXiaoHermite

function _vlasov_only_ssprk3_step!(sim::HermiteSimulation, dt::Float64)
    st = sim.species_states[1]
    for patch in st.patches
        copyto!(patch.C0, patch.C)
    end
    # Stage 1: C^(1) = C^0 + dt * L(C^0)
    vlasov_rhs!(st, sim.fields, sim.grid, sim.basis; wpe_wce = sim.wpe_wce, bc_type = sim.bc_type)
    for patch in st.patches
        @. patch.C = patch.C0 + dt * patch.rhs
    end
    # Stage 2: C^(2) = 3/4 C^0 + 1/4 C^(1) + 1/4 dt * L(C^(1))
    vlasov_rhs!(st, sim.fields, sim.grid, sim.basis; wpe_wce = sim.wpe_wce, bc_type = sim.bc_type)
    for patch in st.patches
        @. patch.C = 0.75 * patch.C0 + 0.25 * patch.C + (0.25 * dt) * patch.rhs
    end
    # Stage 3: C^(n+1) = 1/3 C^0 + 2/3 C^(2) + 2/3 dt * L(C^(2))
    vlasov_rhs!(st, sim.fields, sim.grid, sim.basis; wpe_wce = sim.wpe_wce, bc_type = sim.bc_type)
    for patch in st.patches
        @. patch.C = (1.0 / 3.0) * patch.C0 + (2.0 / 3.0) * patch.C + (2.0 / 3.0 * dt) * patch.rhs
    end
    sim.t += dt
    sim.step += 1
    return sim
end

function setup_velocity_rotation(;
        Nx::Integer = 1,
        Nv::NTuple{3, Integer} = (14, 14, 0),
        u0::Real = 1.5,
        vth::Real = 0.6,
        B0::Real = 1.0,
        P::Integer = 2,
        FT::Type = Float64,
    )
    # Choose α slightly wider than √2 vth so the gyrating off-center beam (r = u0)
    # is spectrally well resolved throughout the full 2π cyclotron orbit.
    α_perp = sqrt(2.0) * max(Float64(vth), 0.75)
    sp = HermiteSpecies(
        :i; q = 1.0, m = 1.0,
        Nv = (Int(Nv[1]), Int(Nv[2]), Int(Nv[3])),
        alpha = (α_perp, α_perp, sqrt(2.0) * Float64(vth)),
        FT = FT,
    )
    sim = HermiteSimulation(;
        dim = 1, N_cells = (Int(Nx),), x_bounds = ((0.0, 1.0),),
        species = [sp], P = Int(P), max_grid_size = max(1, Int(Nx)),
        wpe_wce = 1.0, stepper = :ssprk3,
    )
    init_fields!(sim; Bz = Float64(B0))
    init_maxwellian!(sim, 1; density = 1.0, Vx = Float64(u0), vTx = vth, vTy = vth, vTz = vth)
    return sim
end

function run_demo_velocity_rotation(; t_end::Real = 2π, u0::Real = 1.5, dt::Real = 0.01, kwargs...)
    sim = setup_velocity_rotation(; u0 = u0, kwargs...)
    t_end = smoke_mode() ? Float64(dt) * example_steps(3) : Float64(t_end)

    s0 = extract_vdf_slice_vx_vy(sim)
    s1 = s0; s2 = s0; s3 = s0
    for (idx, target) in enumerate((0.25 * t_end, 0.5 * t_end, t_end))
        while sim.t < target - 1.0e-12
            step_dt = min(Float64(dt), target - sim.t)
            _vlasov_only_ssprk3_step!(sim, step_dt)
        end
        sl = extract_vdf_slice_vx_vy(sim)
        if idx == 1
            s1 = sl
        elseif idx == 2
            s2 = sl
        else
            s3 = sl
        end
    end

    d = compute_diagnostics(sim)
    ux_final = d.momentum_f[1] / d.particle_numbers[1]
    uy_final = d.momentum_f[2] / d.particle_numbers[1]

    return (
        sim = sim, u0 = Float64(u0),
        vx = s0.vx, vy = s0.vy,
        f0 = s0.slice, f1 = s1.slice, f2 = s2.slice, f3 = s3.slice,
        ux_final = ux_final, uy_final = uy_final,
    )
end

if abspath(PROGRAM_FILE) == @__FILE__
    !AMReX.amrex_initialized() && AMReX.amrex_init(false)
    try
        res = run_demo_velocity_rotation()
        println("Velocity rotation demo finished at t = $(round(res.sim.t, digits = 3)): (ux, uy) = ($(round(res.ux_final, digits = 5)), $(round(res.uy_final, digits = 5))), expected ($(round(res.u0 * cos(res.sim.t), digits = 5)), $(round(-res.u0 * sin(res.sim.t), digits = 5))).")
    finally
        AMReX.amrex_finalize()
    end
end
