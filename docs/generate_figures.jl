# Automated figure generation pipeline for LingXiaoHermite.jl documentation
# Executes all 5 ported LingXiaoBoltzX.jl demos + 3 Koshkarov (2020) benchmarks
# and renders publication-quality figures with CairoMakie.
#
# Run from LingXiaoHermite.jl/:
#   OMP_NUM_THREADS=1 julia --threads=auto --project=docs docs/generate_figures.jl

using AMReX
using LingXiaoHermite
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
    println("LingXiaoHermite.jl Documentation Figure Generation Pipeline")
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

    println("\n[6/9] Demo 6: Koshkarov Sec. 8.1 — Time-Reversal Spatial Convergence...")
    include(joinpath(@__DIR__, "..", "examples", "demo_time_reversal_convergence.jl"))
    res_conv = run_demo_time_reversal_convergence()
    plot_demo_time_reversal_convergence(res_conv, joinpath(FIGS_DIR, "fig_demo_time_reversal_convergence.png"))
    println("  ✓ fig_demo_time_reversal_convergence.png")

    println("\n[7/9] Demo 7: Koshkarov Sec. 8.2 — 1D3V Whistler Instability...")
    include(joinpath(@__DIR__, "..", "examples", "demo_whistler_1d3v.jl"))
    res_w = run_demo_whistler_1d3v()
    plot_demo_whistler_1d3v(res_w, joinpath(FIGS_DIR, "fig_demo_whistler_1d3v.png"))
    println("  ✓ fig_demo_whistler_1d3v.png")

    println("\n[8/9] Demo 8: Koshkarov Sec. 8.3 — 2D3V Double Harris-Sheet Tearing...")
    include(joinpath(@__DIR__, "..", "examples", "demo_tearing_2d3v.jl"))
    res_tr = run_demo_tearing_2d3v()
    plot_demo_tearing_2d3v(res_tr, joinpath(FIGS_DIR, "fig_demo_tearing_2d3v.png"))
    println("  ✓ fig_demo_tearing_2d3v.png")

    println("\n[9/9] Demo 9: Koshkarov Sec. 8.4 — 2D3V Orszag–Tang Turbulence (t = 500)...")
    include(joinpath(@__DIR__, "..", "examples", "demo_orszag_tang_2d3v.jl"))
    res_ot = run_demo_orszag_tang_2d3v()
    plot_demo_orszag_tang_2d3v(res_ot, joinpath(FIGS_DIR, "fig_demo_orszag_tang_2d3v.png"))
    println("  ✓ fig_demo_orszag_tang_2d3v.png")

    println("\nAll 9 LingXiaoHermite.jl figures generated successfully!")
finally
    GC.gc()
    if _OWN_AMREX && AMReX.amrex_initialized()
        AMReX.amrex_finalize()
    end
end
