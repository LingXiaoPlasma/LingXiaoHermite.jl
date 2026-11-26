# ==============================================================================
# Koshkarov et al. (2020) Sec. 8.2: 1D3V Whistler Instability Benchmark
# ==============================================================================
# Exact paper parameters: Lx = 2π, Nx = 50, P = 3 (N_DG = 2), Nv = (9, 9, 9),
# mi/me = 1836, ωpe/ωce = 4, ν = 1.0, Δt = 0.02, T = 300.
# Monitors |B̂z(k=1)| (theoretical linear growth rate γ ≈ 0.035) and relative
# energy partition ΔE_EB/E(0), ΔE_kin^e/E(0), ΔE_kin^i/E(0), ΔE/E(0) (Fig. 5).

include(joinpath(@__DIR__, "example_utils.jl"))

using AMReX
using LingXiaoHermite
using Printf

function _bz_fourier_k1(sim::HermiteSimulation{1, FT, P}) where {FT, P}
    grid = sim.grid
    dx = AMReX.cell_sizes(grid, 0)[1]
    plo = grid.prob_lo[1]
    w = sim.basis_f64.w
    acc = 0.0 + 0.0im
    nx_tot = grid.n_cells[1]
    AMReX.each_fab(sim.fields.Bz) do _, vbx, arr
        rx, _, _ = AMReX.bounds(vbx)
        @inbounds for i in rx
            xc = plo + (i + 0.5) * dx
            bavg = 0.0
            for a in 1:P
                bavg += 0.5 * w[a] * arr[i, 0, 0, a]
            end
            acc += bavg * cis(xc)
        end
    end
    return abs(acc) / nx_tot
end

function run_demo_whistler_1d3v(;
        Nx::Int = 50,
        P::Int = 3,
        Nv::NTuple{3, Int} = (9, 9, 9),
        nu::Real = 1.0,
        t_end::Real = 300.0,
        dt::Real = 0.02,
        sample_every::Int = 100,
        maxwell_flux::Symbol = :central,
        stepper::Symbol = :bs32,
        verbose::Bool = false,
    )
    sim = init_whistler_1d3v!(;
        Nx = Nx, P = P, Nv = Nv, nu = nu,
        max_grid_size = max(1, Nx ÷ 2), maxwell_flux = maxwell_flux, stepper = stepper,
    )
    n_steps = example_steps(max(1, round(Int, Float64(t_end) / Float64(dt))))
    d0 = compute_diagnostics(sim)
    E0 = d0.total_energy
    E_em0 = d0.electric_energy + d0.magnetic_energy
    E_ke0 = d0.kinetic_energies[1]
    E_ki0 = d0.kinetic_energies[2]

    t_hist = Float64[0.0]
    bz_k1 = Float64[_bz_fourier_k1(sim)]
    dE_em = Float64[0.0]
    dE_ke = Float64[0.0]
    dE_ki = Float64[0.0]
    dE_tot = Float64[0.0]

    for s in 1:n_steps
        step!(sim; dt = Float64(dt))
        if s % sample_every == 0 || s == n_steps
            d = compute_diagnostics(sim)
            push!(t_hist, sim.t)
            push!(bz_k1, _bz_fourier_k1(sim))
            push!(dE_em, (d.electric_energy + d.magnetic_energy - E_em0) / E0)
            push!(dE_ke, (d.kinetic_energies[1] - E_ke0) / E0)
            push!(dE_ki, (d.kinetic_energies[2] - E_ki0) / E0)
            push!(dE_tot, (d.total_energy - E0) / E0)
            if verbose && (s % (5 * sample_every) == 0 || s == n_steps)
                @printf(
                    "step=%6d  t=%8.2f  |B̂z(1)|=%9.3e  ΔE_EB/E0=%10.3e  ΔE/E0=%9.2e\n",
                    s, sim.t, bz_k1[end], dE_em[end], dE_tot[end]
                )
            end
        end
    end
    x, By_final = extract_1d_field(sim.fields.By, sim.basis_f64, sim.grid)
    _, Bz_final = extract_1d_field(sim.fields.Bz, sim.basis_f64, sim.grid)
    return (;
        sim, t = t_hist, bz_k1, dE_em, dE_ke, dE_ki, dE_tot,
        x, By_final, Bz_final, gamma_theory = 0.035, t_final = sim.t,
    )
end

if abspath(PROGRAM_FILE) == @__FILE__
    !AMReX.amrex_initialized() && AMReX.amrex_init(false)
    try
        res = run_demo_whistler_1d3v(; verbose = true)
        println("Whistler demo finished at t = $(round(res.t_final, digits = 1)): max |B̂z(1)| = $(round(maximum(res.bz_k1), sigdigits = 3)), |ΔE/E0| = $(round(maximum(abs, res.dE_tot), sigdigits = 2)).")
    finally
        AMReX.amrex_finalize()
    end
end
