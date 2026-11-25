# Automated figure generation pipeline for HermiteDG.jl documentation
# Executes all 5 ported LingXiaoXDG.jl demos + 3 Koshkarov (2020) benchmarks
# and renders publication-quality figures with CairoMakie.
#
# Run from HermiteDG.jl/:
#   OMP_NUM_THREADS=1 julia --threads=auto --project=docs docs/generate_figures.jl

using AMReX
using HermiteDG
using CairoMakie
using Statistics: mean

include(joinpath(@__DIR__, "plotting.jl"))
using .PlottingRecipes

const FIGS_DIR = joinpath(@__DIR__, "src", "assets", "figures")
mkpath(FIGS_DIR)

const _OWN_AMREX = !AMReX.amrex_initialized()
_OWN_AMREX && AMReX.amrex_init(false)

# Helper: gather cell-averaged 2D field array (Nx, Ny) and cell-center coordinates
function extract_2d_cell_avg(mf::AMReX.JlMultiFab, basis::GLLBasis{P, Float64}, grid::HermiteGrid{2}) where {P}
    nx, ny, _ = grid.n_cells
    dx = AMReX.cell_sizes(grid, 0)
    plo = grid.prob_lo
    xs = [plo[1] + (i - 0.5) * dx[1] for i in 1:nx]
    ys = [plo[2] + (j - 0.5) * dx[2] for j in 1:ny]
    w_sp = spatial_node_weights(basis, Val(2))
    inv_vol = 0.25
    nn = P * P
    out = zeros(Float64, nx, ny)
    AMReX.each_fab(mf) do _, vbx, arr
        rx, ry, _ = AMReX.bounds(vbx)
        @inbounds for j in ry, i in rx
            acc = 0.0
            for s in 1:nn
                acc += w_sp[s] * arr[i, j, 0, s]
            end
            out[i + 1, j + 1] = acc * inv_vol
        end
    end
    return xs, ys, out
end

# Helper: ion bulk uy(x) and global P_perp / P_par for 1D3V PCAI
function _pcai_ion_observables(sim::HermiteSimulation{1, FT, P}) where {FT, P}
    grid = sim.grid
    st = sim.species_states[2] # ions
    sp = st.species
    αx, αy, αz = Float64(sp.alpha[1]), Float64(sp.alpha[2]), Float64(sp.alpha[3])
    αvol = αx * αy * αz
    inv_sqrt2 = inv(sqrt(2.0))
    dx = AMReX.cell_sizes(grid, 0)[1]
    plo = grid.prob_lo[1]
    ξ = sim.basis_f64.ξ
    w = sim.basis_f64.w

    xs = Float64[]
    uys = Float64[]
    P_par = 0.0
    P_perp = 0.0
    for patch in st.patches
        C = patch.C
        rx = patch.rx
        for ix in 1:length(rx), s in 1:P
            ig = first(rx) + ix - 1
            push!(xs, cell_node_coord(plo, dx, ig, ξ[s]))
            c000 = Float64(C[1, 1, 1, s, ix, 1, 1])
            c100 = Float64(C[2, 1, 1, s, ix, 1, 1])
            c010 = Float64(C[1, 2, 1, s, ix, 1, 1])
            c001 = Float64(C[1, 1, 2, s, ix, 1, 1])
            c200 = Float64(C[3, 1, 1, s, ix, 1, 1])
            c020 = Float64(C[1, 3, 1, s, ix, 1, 1])
            c002 = Float64(C[1, 1, 3, s, ix, 1, 1])

            n_loc = αvol * c000
            ux = (αx * inv_sqrt2 * c100) / max(c000, 1.0e-30)
            uy = (αy * inv_sqrt2 * c010) / max(c000, 1.0e-30)
            uz = (αz * inv_sqrt2 * c001) / max(c000, 1.0e-30)
            push!(uys, uy)

            wt = w[s] * 0.5 * dx
            pxx = αvol * (0.5 * αx^2 * c000 + αx^2 * inv_sqrt2 * c200) - n_loc * ux^2
            pyy = αvol * (0.5 * αy^2 * c000 + αy^2 * inv_sqrt2 * c020) - n_loc * uy^2
            pzz = αvol * (0.5 * αz^2 * c000 + αz^2 * inv_sqrt2 * c002) - n_loc * uz^2
            P_par += wt * pxx
            P_perp += wt * 0.5 * (pyy + pzz)
        end
    end
    perm = sortperm(xs)
    return xs[perm], uys[perm], P_perp / max(P_par, 1.0e-30)
end

try
    println("="^75)
    println("HermiteDG.jl Documentation Figure Generation Pipeline")
    println("Target output directory: ", FIGS_DIR)
    println("="^75)

    println("\n[1/8] Demo 1: Velocity Space Gyration...")
    include(joinpath(@__DIR__, "..", "examples", "demo_velocity_rotation.jl"))
    res_rot = run_demo_velocity_rotation()
    plot_demo_velocity_rotation(res_rot, joinpath(FIGS_DIR, "fig_demo_velocity_rotation.png"))
    println("  ✓ fig_demo_velocity_rotation.png")

    println("\n[2/8] Demo 2: Collisionless Kinetic Landau Damping...")
    include(joinpath(@__DIR__, "..", "examples", "demo_landau_damping.jl"))
    res_ld = run_demo_landau_damping(; t_end = 10.0)
    plot_demo_landau_damping(res_ld, joinpath(FIGS_DIR, "fig_demo_landau_damping.png"))
    println("  ✓ fig_demo_landau_damping.png")

    println("\n[3/8] Demo 3: Two-Stream Instability...")
    include(joinpath(@__DIR__, "..", "examples", "demo_two_stream.jl"))
    res_ts = run_demo_two_stream(; t_end = 13.8)
    plot_demo_two_stream(res_ts, joinpath(FIGS_DIR, "fig_demo_two_stream.png"))
    println("  ✓ fig_demo_two_stream.png")

    println("\n[4/8] Demo 4: Circularly Polarized Alfvén Wave...")
    include(joinpath(@__DIR__, "..", "examples", "demo_alfven_wave.jl"))
    res_alf = run_demo_alfven_wave(; t_end = 1.0)
    plot_demo_alfven_wave(res_alf, joinpath(FIGS_DIR, "fig_demo_alfven_wave.png"))
    println("  ✓ fig_demo_alfven_wave.png")

    println("\n[5/8] Demo 5: Proton Cyclotron Anisotropy Instability (PCAI)...")
    include(joinpath(@__DIR__, "..", "examples", "demo_pcai.jl"))
    res_pcai = run_demo_pcai()
    println("  |δB⊥| peak = $(round(maximum(res_pcai.dB), sigdigits = 3)), P⊥/P∥: $(round(res_pcai.aniso[1], digits = 2)) -> $(round(res_pcai.aniso[end], digits = 2))")
    plot_demo_pcai(res_pcai, joinpath(FIGS_DIR, "fig_demo_pcai.png"))
    println("  ✓ fig_demo_pcai.png")

    println("\n[6/8] Demo 6: Koshkarov Sec. 8.2 — 1D3V Whistler Instability...")
    sim_w = init_whistler_1d3v!(; Nx = 50, P = 3, Nv = (9, 9, 9), nu = 1.0, max_grid_size = 25, maxwell_flux = :central, stepper = :bs32)
    dw0 = compute_diagnostics(sim_w)
    tw = Float64[sim_w.t]
    wb_perp = Float64[0.0]
    w_em = Float64[dw0.electric_energy + dw0.magnetic_energy]
    w_kin = Float64[sum(dw0.kinetic_energies)]
    w_tot = Float64[dw0.total_energy]
    B0_energy = dw0.magnetic_energy
    for s in 1:15000
        step!(sim_w; dt = 0.02)
        if s % 100 == 0
            d = compute_diagnostics(sim_w)
            push!(tw, sim_w.t)
            push!(wb_perp, max(d.magnetic_energy - B0_energy, 0.0))
            push!(w_em, d.electric_energy + d.magnetic_energy)
            push!(w_kin, sum(d.kinetic_energies))
            push!(w_tot, d.total_energy)
        end
    end
    xw, Byw = extract_1d_field(sim_w.fields.By, sim_w.basis_f64, sim_w.grid)
    _, Bzw = extract_1d_field(sim_w.fields.Bz, sim_w.basis_f64, sim_w.grid)
    plot_demo_whistler_1d3v((t = tw, WB_perp = wb_perp, E_EM = w_em, E_kin = w_kin, E_tot = w_tot, x = xw, By_final = Byw, Bz_final = Bzw),
                            joinpath(FIGS_DIR, "fig_demo_whistler_1d3v.png"))
    println("  ✓ fig_demo_whistler_1d3v.png")

    println("\n[7/8] Demo 7: Koshkarov Sec. 8.3 — 2D3V Double Harris-Sheet Tearing...")
    sim_tr = init_tearing_2d3v!(; Nx = 64, Ny = 24, P = 3, Nv = (5, 5, 5), nu = 1.0, max_grid_size = 16, maxwell_flux = :central, stepper = :bs32)
    dtr0 = compute_diagnostics(sim_tr)
    t_tr = Float64[sim_tr.t]
    tr_em = Float64[dtr0.electric_energy + dtr0.magnetic_energy]
    tr_kin = Float64[sum(dtr0.kinetic_energies)]
    tr_tot = Float64[dtr0.total_energy]
    for s in 1:200
        step!(sim_tr; dt = 0.05)
        if s % 10 == 0
            d = compute_diagnostics(sim_tr)
            push!(t_tr, sim_tr.t)
            push!(tr_em, d.electric_energy + d.magnetic_energy)
            push!(tr_kin, sum(d.kinetic_energies))
            push!(tr_tot, d.total_energy)
        end
    end
    compute_moments!(sim_tr.fields, sim_tr.species_states, sim_tr.grid)
    x_tr, y_tr, Jz_tr = extract_2d_cell_avg(sim_tr.fields.Jz, sim_tr.basis_f64, sim_tr.grid)
    _, _, Bx_tr = extract_2d_cell_avg(sim_tr.fields.Bx, sim_tr.basis_f64, sim_tr.grid)
    plot_demo_tearing_2d3v((x = x_tr, y = y_tr, Jz = Jz_tr, Bx = Bx_tr, t = t_tr, E_EM = tr_em, E_kin = tr_kin, E_tot = tr_tot, t_final = sim_tr.t),
                           joinpath(FIGS_DIR, "fig_demo_tearing_2d3v.png"))
    println("  ✓ fig_demo_tearing_2d3v.png")

    println("\n[8/8] Demo 8: Koshkarov Sec. 8.4 — 2D3V Orszag–Tang Turbulence...")
    sim_ot = init_orszag_tang_2d3v!(; Nx = 64, Ny = 64, P = 3, Nv = (7, 7, 7), nu = 1.0, max_grid_size = 16, maxwell_flux = :central, stepper = :bs32)
    dot0 = compute_diagnostics(sim_ot)
    t_ot = Float64[sim_ot.t]
    ot_em = Float64[dot0.electric_energy + dot0.magnetic_energy]
    ot_kin = Float64[sum(dot0.kinetic_energies)]
    ot_tot = Float64[dot0.total_energy]
    for s in 1:200
        step!(sim_ot; dt = 0.05)
        if s % 10 == 0
            d = compute_diagnostics(sim_ot)
            push!(t_ot, sim_ot.t)
            push!(ot_em, d.electric_energy + d.magnetic_energy)
            push!(ot_kin, sum(d.kinetic_energies))
            push!(ot_tot, d.total_energy)
        end
    end
    compute_moments!(sim_ot.fields, sim_ot.species_states, sim_ot.grid)
    x_ot, y_ot, Jz_ot = extract_2d_cell_avg(sim_ot.fields.Jz, sim_ot.basis_f64, sim_ot.grid)
    _, _, Bx_ot = extract_2d_cell_avg(sim_ot.fields.Bx, sim_ot.basis_f64, sim_ot.grid)
    _, _, By_ot = extract_2d_cell_avg(sim_ot.fields.By, sim_ot.basis_f64, sim_ot.grid)
    Bperp_ot = hypot.(Bx_ot, By_ot)
    plot_demo_orszag_tang_2d3v((x = x_ot, y = y_ot, Jz = Jz_ot, Bperp = Bperp_ot, t = t_ot, E_EM = ot_em, E_kin = ot_kin, E_tot = ot_tot, t_final = sim_ot.t),
                               joinpath(FIGS_DIR, "fig_demo_orszag_tang_2d3v.png"))
    println("  ✓ fig_demo_orszag_tang_2d3v.png")

    println("\nAll 8 HermiteDG.jl figures generated successfully!")
finally
    GC.gc()
    if _OWN_AMREX && AMReX.amrex_initialized()
        AMReX.amrex_finalize()
    end
end
