# ==============================================================================
# Koshkarov et al. (2020) Sec. 8.4: 2D3V Orszag-Tang Vortex Turbulence Benchmark
# ==============================================================================
# Exact paper physical parameters: Lx = Ly = 50, mi/me = 25, ωpe/ωce = 2,
# va = 0.1 (Alfvén time t_A = Lx/va = 500), δB = 0.2, αe = 0.25, αi = 0.05, ν = 1.
# Uses a fast demo grid (Nx = Ny = 32, P = 2 [N_DG = 1], Nv = (4,4,4)) to reach
# one full Alfvén time t = 500 in ~25-30 s, showing thin current-sheet formation
# (Fig. 8), omnidirectional magnetic spectrum (Fig. 10), and E_pert-normalized
# energy partition (Fig. 11).

include(joinpath(@__DIR__, "example_utils.jl"))

using AMReX
using LingXiaoHermite
using Printf

function _extract_2d_avg_ot(mf::AMReX.JlMultiFab, basis::GLLBasis{P, Float64}, grid::HermiteGrid{2}) where {P}
    nx, ny, _ = grid.n_cells
    dx = AMReX.cell_sizes(grid, 0)
    plo = grid.prob_lo
    xs = [plo[1] + (i - 0.5) * dx[1] for i in 1:nx]
    ys = [plo[2] + (j - 0.5) * dx[2] for j in 1:ny]
    w_sp = spatial_node_weights(basis, Val(2))
    nn = P * P
    out = zeros(Float64, nx, ny)
    AMReX.each_fab(mf) do _, vbx, arr
        rx, ry, _ = AMReX.bounds(vbx)
        @inbounds for j in ry, i in rx
            acc = 0.0
            for s in 1:nn
                acc += w_sp[s] * arr[i, j, 0, s]
            end
            out[i + 1, j + 1] = 0.25 * acc
        end
    end
    return xs, ys, out
end

function _dft2d(A::Matrix{Float64})
    nx, ny = size(A)
    Wx = [cis(-2π * (k - 1) * (j - 1) / nx) for k in 1:nx, j in 1:nx]
    Wy = [cis(-2π * (k - 1) * (j - 1) / ny) for k in 1:ny, j in 1:ny]
    return (Wx * A * transpose(Wy)) ./ (nx * ny)
end

# Omnidirectional magnetic fluctuation power spectrum P_B(k) (Koshkarov Fig. 10)
function _omnidirectional_B_spectrum(Bx::Matrix{Float64}, By::Matrix{Float64}, Bz::Matrix{Float64}, Lx::Float64, Ly::Float64)
    nx, ny = size(Bx)
    bz_fluc = Bz .- (sum(Bz) / length(Bz))
    fbx = _dft2d(Bx)
    fby = _dft2d(By)
    fbz = _dft2d(bz_fluc)
    dkx = 2π / Lx
    dky = 2π / Ly
    k_bins = Float64[]
    p_bins = Float64[]
    kmax = div(min(nx, ny), 2)
    dk = dkx
    for ik in 1:kmax
        k_lo = (ik - 0.5) * dk
        k_hi = (ik + 0.5) * dk
        acc = 0.0
        for iy in 1:ny, ix in 1:nx
            kx_i = (ix - 1 <= nx ÷ 2 ? ix - 1 : ix - 1 - nx) * dkx
            ky_i = (iy - 1 <= ny ÷ 2 ? iy - 1 : iy - 1 - ny) * dky
            kmag = hypot(kx_i, ky_i)
            if k_lo <= kmag < k_hi
                acc += abs2(fbx[ix, iy]) + abs2(fby[ix, iy]) + abs2(fbz[ix, iy])
            end
        end
        if acc > 0.0
            push!(k_bins, ik * dk)
            push!(p_bins, acc / dk)
        end
    end
    return k_bins, p_bins
end

function run_demo_orszag_tang_2d3v(;
        Nx::Int = 32,
        Ny::Int = 32,
        P::Int = 2,
        Nv::NTuple{3, Int} = (4, 4, 4),
        nu::Real = 1.0,
        t_end::Real = 500.0,
        dt::Union{Real, Nothing} = nothing,
        sample_every::Int = 100,
        maxwell_flux::Symbol = :central,
        stepper::Symbol = :bs32,
        verbose::Bool = false,
    )
    sim = init_orszag_tang_2d3v!(;
        Nx = Nx, Ny = Ny, P = P, Nv = Nv, nu = nu,
        max_grid_size = 16, maxwell_flux = maxwell_flux, stepper = stepper,
    )
    dt_use = dt === nothing ? min(0.08, compute_cfl_dt(sim; cfl = 0.35)) : Float64(dt)
    n_steps = example_steps(max(1, ceil(Int, Float64(t_end) / dt_use)))
    dt_use = smoke_mode() ? dt_use : Float64(t_end) / n_steps

    d0 = compute_diagnostics(sim)
    # Initial perturbation energy E_pert = E_B_perp(0) + E_bulk_flow(0) (Koshkarov Fig. 11)
    # Guide field Bz = 1 energy = 0.5 / wpe_wce^2 * Lx * Ly = 0.5 / 4 * 2500 = 312.5
    Lx = sim.grid.prob_hi[1] - sim.grid.prob_lo[1]
    Ly = sim.grid.prob_hi[2] - sim.grid.prob_lo[2]
    E_guide = 0.5 / (sim.wpe_wce^2) * Lx * Ly
    E_pert = max(d0.magnetic_energy - E_guide, 1.0e-12)

    E_em0 = d0.electric_energy + d0.magnetic_energy
    E_ke0 = d0.kinetic_energies[1]
    E_ki0 = d0.kinetic_energies[2]
    E_tot0 = d0.total_energy

    t_hist = Float64[0.0]
    dE_em = Float64[0.0]
    dE_ke = Float64[0.0]
    dE_ki = Float64[0.0]
    dE_tot = Float64[0.0]

    for s in 1:n_steps
        step!(sim; dt = dt_use)
        if s % sample_every == 0 || s == n_steps
            d = compute_diagnostics(sim)
            push!(t_hist, sim.t)
            push!(dE_em, (d.electric_energy + d.magnetic_energy - E_em0) / E_pert)
            push!(dE_ke, (d.kinetic_energies[1] - E_ke0) / E_pert)
            push!(dE_ki, (d.kinetic_energies[2] - E_ki0) / E_pert)
            push!(dE_tot, (d.total_energy - E_tot0) / E_pert)
            if verbose && (s % (10 * sample_every) == 0 || s == n_steps)
                @printf(
                    "step=%6d  t=%7.1f  ΔE_EB/E_p=%8.3f  ΔE_ke/E_p=%8.3f  ΔE_ki/E_p=%8.3f  ΔE/E_p=%9.2e\n",
                    s, sim.t, dE_em[end], dE_ke[end], dE_ki[end], dE_tot[end]
                )
            end
        end
    end

    compute_moments!(sim.fields, sim.species_states, sim.grid)
    xs, ys, Jz = _extract_2d_avg_ot(sim.fields.Jz, sim.basis_f64, sim.grid)
    _, _, Bx = _extract_2d_avg_ot(sim.fields.Bx, sim.basis_f64, sim.grid)
    _, _, By = _extract_2d_avg_ot(sim.fields.By, sim.basis_f64, sim.grid)
    _, _, Bz = _extract_2d_avg_ot(sim.fields.Bz, sim.basis_f64, sim.grid)
    k_spec, P_B = _omnidirectional_B_spectrum(Bx, By, Bz, Lx, Ly)

    return (;
        sim, x = xs, y = ys, Jz, Bperp = hypot.(Bx, By),
        k_spec, P_B,
        t = t_hist, dE_em, dE_ke, dE_ki, dE_tot, t_final = sim.t,
    )
end

if abspath(PROGRAM_FILE) == @__FILE__
    !AMReX.amrex_initialized() && AMReX.amrex_init(false)
    try
        res = run_demo_orszag_tang_2d3v(; verbose = true)
        println("Orszag-Tang 2D3V demo finished at t = $(round(res.t_final, digits = 1)) (1 Alfvén time = 500): max |Jz| = $(round(maximum(abs, res.Jz), sigdigits = 3)), |ΔE/E_pert| = $(round(maximum(abs, res.dE_tot), sigdigits = 2)).")
    finally
        AMReX.amrex_finalize()
    end
end
