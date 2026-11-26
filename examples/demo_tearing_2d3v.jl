# ==============================================================================
# Koshkarov et al. (2020) Sec. 8.3: 2D3V Double Harris-Sheet Tearing Benchmark
# ==============================================================================
# Uses a fast reduced-scale Harris equilibrium (mi/me = 25, λ = 2.0, Lx = 32,
# Ly = 4π λ ≈ 25.1, Nx = 32, Ny = 16, P = 2, Nv = (4,4,4), δB = 0.05) so
# exponential tearing growth of the half-domain mode B̂(0, 1) and magnetic
# reconnection X-point formation in Jz(x, y) complete in ~25 seconds.
# Pass `mi_me = 256.0, λ = 16/sqrt(3), Lx = 200.0, δB = 1e-3, Nx = 128, Ny = 36,
# P = 3, Nv = (9,9,9), t_end = 1e5` to run the full Koshkarov Sec. 8.3 setup.

include(joinpath(@__DIR__, "example_utils.jl"))

using AMReX
using LingXiaoHermite
using Printf

function _extract_2d_avg(mf::AMReX.JlMultiFab, basis::GLLBasis{P, Float64}, grid::HermiteGrid{2}) where {P}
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

# Half-domain Fourier mode B̂(kx=0, ky=1) on [0, Lx/2] × [0, Ly] (Koshkarov Sec. 8.3)
function _tearing_mode_01(sim::HermiteSimulation{2})
    _, ys, Bx = _extract_2d_avg(sim.fields.Bx, sim.basis_f64, sim.grid)
    _, _, By = _extract_2d_avg(sim.fields.By, sim.basis_f64, sim.grid)
    _, _, Bz = _extract_2d_avg(sim.fields.Bz, sim.basis_f64, sim.grid)
    nx, ny = size(Bx)
    nhalf = nx ÷ 2
    Ly = sim.grid.prob_hi[2] - sim.grid.prob_lo[2]
    ky = 2π / Ly
    bx_h = 0.0 + 0.0im; by_h = 0.0 + 0.0im; bz_h = 0.0 + 0.0im
    for j in 1:ny
        e = cis(ky * ys[j])
        for i in 1:nhalf
            bx_h += Bx[i, j] * e
            by_h += By[i, j] * e
            bz_h += Bz[i, j] * e
        end
    end
    return sqrt(abs2(bx_h) + abs2(by_h) + abs2(bz_h)) / (nhalf * ny)
end

# Out-of-plane magnetic flux function ψ(x, y) with ∂y ψ = Bx, -∂x ψ = By
function _compute_flux_psi(Bx::Matrix{Float64}, By::Matrix{Float64}, dx::Float64, dy::Float64)
    nx, ny = size(Bx)
    psi = zeros(Float64, nx, ny)
    for i in 2:nx
        psi[i, 1] = psi[i - 1, 1] - 0.5 * dx * (By[i - 1, 1] + By[i, 1])
    end
    for i in 1:nx, j in 2:ny
        psi[i, j] = psi[i, j - 1] + 0.5 * dy * (Bx[i, j - 1] + Bx[i, j])
    end
    return psi
end

function run_demo_tearing_2d3v(;
        Nx::Int = 32,
        Ny::Int = 16,
        P::Int = 2,
        Nv::NTuple{3, Int} = (4, 4, 4),
        nu::Real = 1.0,
        mi_me::Real = 25.0,
        λ::Real = 2.0,
        Lx::Real = 32.0,
        δB::Real = 0.05,
        t_end::Real = 250.0,
        dt::Union{Real, Nothing} = nothing,
        sample_every::Int = 50,
        maxwell_flux::Symbol = :central,
        stepper::Symbol = :bs32,
        verbose::Bool = false,
    )
    sim = init_tearing_2d3v!(;
        Nx = Nx, Ny = Ny, P = P, Nv = Nv, nu = nu,
        mi_me = mi_me, λ = λ, Lx = Lx, δB = δB,
        max_grid_size = 16, maxwell_flux = maxwell_flux, stepper = stepper,
    )
    dt_use = dt === nothing ? min(0.08, compute_cfl_dt(sim; cfl = 0.35)) : Float64(dt)
    n_steps = example_steps(max(1, ceil(Int, Float64(t_end) / dt_use)))
    dt_use = smoke_mode() ? dt_use : Float64(t_end) / n_steps

    xs, ys, Jz0 = _extract_2d_avg(sim.fields.Jz, sim.basis_f64, sim.grid)
    _, _, Bx0 = _extract_2d_avg(sim.fields.Bx, sim.basis_f64, sim.grid)
    _, _, By0 = _extract_2d_avg(sim.fields.By, sim.basis_f64, sim.grid)
    dx, dy, _ = AMReX.cell_sizes(sim.grid, 0)
    psi0 = _compute_flux_psi(Bx0, By0, dx, dy)

    d0 = compute_diagnostics(sim)
    t_hist = Float64[0.0]
    B01_hist = Float64[_tearing_mode_01(sim)]
    E_em = Float64[d0.electric_energy + d0.magnetic_energy]
    E_kin = Float64[sum(d0.kinetic_energies)]
    E_tot = Float64[d0.total_energy]

    for s in 1:n_steps
        step!(sim; dt = dt_use)
        if s % sample_every == 0 || s == n_steps
            d = compute_diagnostics(sim)
            push!(t_hist, sim.t)
            push!(B01_hist, _tearing_mode_01(sim))
            push!(E_em, d.electric_energy + d.magnetic_energy)
            push!(E_kin, sum(d.kinetic_energies))
            push!(E_tot, d.total_energy)
            if verbose && (s % (10 * sample_every) == 0 || s == n_steps)
                @printf(
                    "step=%6d  t=%7.2f  B̂(0,1)=%9.3e  ΔE/E0=%9.2e\n",
                    s, sim.t, B01_hist[end], (d.total_energy - d0.total_energy) / d0.total_energy
                )
            end
        end
    end
    compute_moments!(sim.fields, sim.species_states, sim.grid)
    _, _, Jz = _extract_2d_avg(sim.fields.Jz, sim.basis_f64, sim.grid)
    _, _, Bx = _extract_2d_avg(sim.fields.Bx, sim.basis_f64, sim.grid)
    _, _, By = _extract_2d_avg(sim.fields.By, sim.basis_f64, sim.grid)
    psi = _compute_flux_psi(Bx, By, dx, dy)

    return (;
        sim, x = xs, y = ys, Jz0, psi0, Jz, Bx, By, psi,
        t = t_hist, B01 = B01_hist, E_em, E_kin, E_tot, t_final = sim.t,
    )
end

if abspath(PROGRAM_FILE) == @__FILE__
    !AMReX.amrex_initialized() && AMReX.amrex_init(false)
    try
        res = run_demo_tearing_2d3v(; verbose = true)
        println("Tearing 2D3V demo finished at t = $(round(res.t_final, digits = 1)): B̂(0,1) $(round(res.B01[1], sigdigits = 3)) -> $(round(maximum(res.B01), sigdigits = 3)).")
    finally
        AMReX.amrex_finalize()
    end
end
