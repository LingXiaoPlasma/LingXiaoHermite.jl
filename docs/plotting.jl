# CairoMakie plotting recipes for LingXiaoHermite.jl documentation figures
# Mirrors LingXiaoBoltzX.jl/docs/plotting.jl + adds Koshkarov (2020) benchmark plots.

module PlottingRecipes

using CairoMakie
using Statistics: mean

const SET2 = Makie.to_colormap(:Set2_8)

export plot_demo_velocity_rotation, plot_demo_alfven_wave,
    plot_demo_landau_damping, plot_demo_two_stream,
    plot_demo_pcai, plot_demo_time_reversal_convergence,
    plot_demo_whistler_1d3v, plot_demo_tearing_2d3v,
    plot_demo_orszag_tang_2d3v

function _edges(v)
    n = length(v)
    n >= 2 || return [v[1] - 0.5, v[1] + 0.5]
    e = Vector{Float64}(undef, n + 1)
    e[1] = v[1] - (v[2] - v[1]) / 2
    for i in 2:n
        e[i] = (v[i - 1] + v[i]) / 2
    end
    e[n + 1] = v[n] + (v[n] - v[n - 1]) / 2
    return e
end

function plot_demo_velocity_rotation(res, output_png::String)
    fig = Figure(size = (1260, 370), fontsize = 17)
    vx, vy = res.vx, res.vy
    r_orbit = res.u0
    theta = range(0, 2π, length = 100)
    xc = r_orbit .* cos.(theta)
    yc = r_orbit .* sin.(theta)
    max_f = maximum(res.f0)

    ax1 = Axis(fig[1, 1], title = L"(a) $t = 0.00\,\tau_{ci}$", xlabel = L"v_x", ylabel = L"v_y", xlabelsize = 20, ylabelsize = 20, aspect = DataAspect())
    heatmap!(ax1, vx, vy, res.f0, colormap = :thermal, colorrange = (0.0, max_f))
    lines!(ax1, xc, yc, color = :white, linestyle = :dash, linewidth = 1.5)

    ax2 = Axis(fig[1, 2], title = L"(b) $t = 0.25\,\tau_{ci}$", xlabel = L"v_x", ylabel = L"v_y", xlabelsize = 20, ylabelsize = 20, aspect = DataAspect())
    heatmap!(ax2, vx, vy, res.f1, colormap = :thermal, colorrange = (0.0, max_f))
    lines!(ax2, xc, yc, color = :white, linestyle = :dash, linewidth = 1.5)

    ax3 = Axis(fig[1, 3], title = L"(c) $t = 0.50\,\tau_{ci}$", xlabel = L"v_x", ylabel = L"v_y", xlabelsize = 20, ylabelsize = 20, aspect = DataAspect())
    heatmap!(ax3, vx, vy, res.f2, colormap = :thermal, colorrange = (0.0, max_f))
    lines!(ax3, xc, yc, color = :white, linestyle = :dash, linewidth = 1.5)

    ax4 = Axis(fig[1, 4], title = L"(d) $t = 1.00\,\tau_{ci}$ (Full Orbit)", xlabel = L"v_x", ylabel = L"v_y", xlabelsize = 20, ylabelsize = 20, aspect = DataAspect())
    hm4 = heatmap!(ax4, vx, vy, res.f3, colormap = :thermal, colorrange = (0.0, max_f))
    lines!(ax4, xc, yc, color = :white, linestyle = :dash, linewidth = 1.5)
    Colorbar(fig[1, 5], hm4, label = L"f(v_x, v_y)", labelsize = 19)

    mkpath(dirname(output_png))
    save(output_png, fig, px_per_unit = 2)
    return output_png
end

function plot_demo_alfven_wave(res, output_png::String)
    fig = Figure(size = (1100, 340), fontsize = 14)
    x = res.x

    ax1 = Axis(fig[1, 1], title = L"(a) Transverse Field $B_y(x)$", xlabel = L"x", ylabel = L"B_y / B_0")
    lines!(ax1, x, res.By0, color = :gray50, linestyle = :dash, linewidth = 2.0, label = L"t = 0")
    lines!(ax1, x, res.By, color = SET2[2], linewidth = 2.6, label = L"t = %$(round(res.t_final, digits = 2))")
    axislegend(ax1, position = :rt, backgroundcolor = (:white, 0.75))

    ax2 = Axis(fig[1, 2], title = L"(b) Transverse Field $B_z(x)$", xlabel = L"x", ylabel = L"B_z / B_0")
    lines!(ax2, x, res.Bz0, color = :gray50, linestyle = :dash, linewidth = 2.0, label = L"t = 0")
    lines!(ax2, x, res.Bz, color = SET2[3], linewidth = 2.6, label = L"t = %$(round(res.t_final, digits = 2))")
    axislegend(ax2, position = :rt, backgroundcolor = (:white, 0.75))

    ax3 = Axis(fig[1, 3], title = L"(c) Transverse Hodogram $(B_y, B_z)$", xlabel = L"B_y / B_0", ylabel = L"B_z / B_0", aspect = DataAspect())
    lines!(ax3, res.By0, res.Bz0, color = :gray50, linestyle = :dash, linewidth = 1.5, label = L"t = 0")
    lines!(ax3, res.By, res.Bz, color = SET2[1], linewidth = 2.6, label = "Final Helix")
    axislegend(ax3, position = :lt, backgroundcolor = (:white, 0.75))

    mkpath(dirname(output_png))
    save(output_png, fig, px_per_unit = 2)
    return output_png
end

function plot_demo_landau_damping(res, output_png::String)
    fig = Figure(size = (1260, 400), fontsize = 16)

    ax1 = Axis(
        fig[1, 1], title = L"(a) Landau Damping $|E_x(t)|$",
        xlabel = L"Time $t / \omega_{p}^{-1}$", ylabel = L"|E_x(t)|", yscale = log10
    )
    lines!(ax1, res.times, max.(res.E_history, 1.0e-10), color = SET2[3], linewidth = 2.6, label = "LingXiaoHermite")
    theory_line = [res.E_history[1] * exp(-res.gamma_theory * t) for t in res.times]
    lines!(ax1, res.times, theory_line, color = SET2[2], linestyle = :dash, linewidth = 2.2, label = L"Theory ($\gamma_L = %$(res.gamma_theory)$)")
    axislegend(ax1, position = :rt, backgroundcolor = (:white, 0.75))

    ax2 = Axis(
        fig[1, 2], title = L"(b) Kinetic Phase Space $f(x, v_x)$",
        xlabel = L"x", ylabel = L"v_x / v_{\mathrm{th}}"
    )
    hm2 = heatmap!(ax2, res.x, res.vx, res.f_phase, colormap = :thermal)
    Colorbar(fig[1, 3], hm2, label = L"f(x, v_x)")

    ax3 = Axis(
        fig[1, 4], title = L"(c) Electrostatic Wave $E_x(x)$",
        xlabel = L"x", ylabel = L"E_x"
    )
    lines!(ax3, res.x, res.E_initial, color = (:gray, 0.7), linestyle = :dash, label = L"$t = 0$ (Initial)")
    mid_idx = div(length(res.times), 2)
    lines!(ax3, res.x, res.E_mid, color = SET2[2], linewidth = 2.2, label = L"t = %$(round(res.times[mid_idx], digits = 1))")
    lines!(ax3, res.x, res.E_final, color = SET2[4], linewidth = 2.6, label = L"$t = %$(round(res.t_final, digits = 1))$ (Damped)")
    axislegend(ax3, position = :rt, backgroundcolor = (:white, 0.75))

    mkpath(dirname(output_png))
    save(output_png, fig, px_per_unit = 2)
    return output_png
end

function plot_demo_two_stream(res, output_png::String)
    fig = Figure(size = (1260, 400), fontsize = 16)

    ax1 = Axis(
        fig[1, 1], title = L"(a) Phase-Space Vortex $f(x, v_x)$",
        xlabel = L"x", ylabel = L"v_x"
    )
    hm1 = heatmap!(ax1, res.x, res.vx, res.f_phase, colormap = :thermal)
    Colorbar(fig[1, 2], hm1, label = L"f(x, v_x)")

    ax2 = Axis(
        fig[1, 3], title = L"(b) Field Energy $W_E(t)$",
        xlabel = L"Time $t / \omega_{p}^{-1}$", ylabel = L"W_E(t)", yscale = log10
    )
    lines!(ax2, res.times, max.(res.WE_history, 1.0e-12), color = SET2[4], linewidth = 2.6, label = L"Field Energy $W_E$")
    axislegend(ax2, position = :rb, backgroundcolor = (:white, 0.75))

    ax3 = Axis(
        fig[1, 4], title = L"(c) Final Density $n(x)$",
        xlabel = L"x", ylabel = L"n / n_0"
    )
    lines!(ax3, res.x, res.n_final, color = SET2[1], linewidth = 2.6, label = L"t = %$(round(res.t_final, digits = 1))")
    axislegend(ax3, position = :rt, backgroundcolor = (:white, 0.75))

    mkpath(dirname(output_png))
    save(output_png, fig, px_per_unit = 2)
    return output_png
end

function _linear_overlay!(ax, t, y, gamma; label = "", t_anchor = 10.0)
    idx0 = argmin(abs.(t .- t_anchor))
    y0 = max(y[idx0], 1.0e-8)
    t0 = t[idx0]
    theory = y0 .* exp.(gamma .* (t .- t0))
    cap = 2.5 * maximum(y)
    mask = (theory .<= cap) .& (theory .>= 0.2 * minimum(max.(y, 1.0e-8)))
    any(mask) || return nothing
    lines!(ax, t[mask], theory[mask], color = :black, linestyle = :dash, linewidth = 1.8, label = label)
    return nothing
end

function plot_demo_pcai(res, output_png::String)
    fig = Figure(size = (1120, 860), fontsize = 16)

    ax1 = Axis(
        fig[1, 1], title = L"(a) Ion velocity $u_y(x, t)$",
        xlabel = L"t \; [\Omega_{ci}^{-1}]", ylabel = L"x \; [d_i]"
    )
    uy = hcat(res.uy...)
    lim = max(maximum(abs, uy), 1.0e-6)
    hm = heatmap!(
        ax1, _edges(res.t), _edges(res.x), transpose(uy),
        colormap = Reverse(:RdBu), colorrange = (-lim, lim)
    )
    Colorbar(fig[1, 2], hm, label = L"u_y / v_A")

    ax2 = Axis(
        fig[1, 3], title = L"(b) Ion velocity $|\delta U_i|$",
        xlabel = L"t \; [\Omega_{ci}^{-1}]", ylabel = L"|\delta U_i| / v_A", yscale = log10
    )
    lines!(ax2, res.t, max.(res.dU, 1.0e-8), color = SET2[3], linewidth = 2.4, label = "LingXiaoHermite")
    _linear_overlay!(ax2, res.t, res.dU, res.gamma_ref; label = L"linear theory: $\gamma = %$(res.gamma_ref)$")
    axislegend(ax2, position = :rb, backgroundcolor = (:white, 0.78))

    ax3 = Axis(
        fig[2, 1], title = "(c) Pressure anisotropy relaxation",
        xlabel = L"t \; [\Omega_{ci}^{-1}]", ylabel = L"P_\perp / P_\parallel"
    )
    lines!(ax3, res.t, res.aniso, color = SET2[2], linewidth = 2.6, label = L"P_\perp / P_\parallel")
    hlines!(ax3, [3.0], color = :black, linestyle = :dot, linewidth = 1.2, label = "initial 3.0")
    hlines!(ax3, [1.8], color = :gray, linestyle = :dash, linewidth = 1.2, label = "marginal 1.80 (PlasmaBO)")
    axislegend(ax3, position = :lb, framevisible = true, backgroundcolor = (:white, 0.78))

    ax4 = Axis(
        fig[2, 3], title = L"(d) Transverse magnetic field $|\delta B_\perp|$",
        xlabel = L"t \; [\Omega_{ci}^{-1}]", ylabel = L"|\delta B_\perp| / B_0", yscale = log10
    )
    lines!(ax4, res.t, max.(res.dB, 1.0e-8), color = SET2[1], linewidth = 2.4, label = "LingXiaoHermite")
    _linear_overlay!(ax4, res.t, res.dB, res.gamma_ref; label = L"linear theory: $\gamma = %$(res.gamma_ref)$")
    axislegend(ax4, position = :rb, backgroundcolor = (:white, 0.78))

    fig[0, :] = Label(
        fig, L"Proton cyclotron anisotropy instability: $\beta_\parallel = 1$, $T_\perp / T_\parallel = 3$, $k d_i = 2\pi/10.5$, $m_i/m_e = 25$",
        fontsize = 17, font = :bold
    )

    mkpath(dirname(output_png))
    save(output_png, fig, px_per_unit = 2)
    return output_png
end

function plot_demo_time_reversal_convergence(res, output_png::String)
    fig = Figure(size = (1260, 720), fontsize = 14)
    markers = [:circle, :rect, :diamond, :utriangle]
    colors = [SET2[1], SET2[2], SET2[3], SET2[4]]

    for (row, flux) in enumerate((:central, :upwind))
        flux_lbl = flux === :central ? "Central Flux (Fig. 3)" : "Upwind Flux (Fig. 4)"
        specs = (
            (:err_fe, :ord_fe, L"$f_e$ $L_2$ Error"),
            (:err_E, :ord_E, L"$\mathbf{E}$ $L_2$ Error"),
            (:err_B, :ord_B, L"$\mathbf{B}$ $L_2$ Error"),
        )
        for (col, (efield, ofield, ylbl)) in enumerate(specs)
            ax = Axis(
                fig[row, col],
                title = col == 2 ? "$flux_lbl — $(col == 2 ? "Electric Field" : "")" :
                    (col == 1 ? "$flux_lbl — Electron VDF" : "$flux_lbl — Magnetic Field"),
                xlabel = "Spatial DOFs (Nx · P)",
                ylabel = ylbl,
                xscale = log10,
                yscale = log10,
            )
            for (idx, P) in enumerate(res.P_list)
                r = res.results[(flux, P)]
                errs = max.(getfield(r, efield), 1.0e-16)
                ord = round(getfield(r, ofield), digits = 2)
                scatterlines!(
                    ax, r.dofs, errs,
                    color = colors[idx], marker = markers[idx], linewidth = 2.2, markersize = 8,
                    label = "N_DG=$(P - 1) (ord=$ord)",
                )
            end
            axislegend(ax, position = :lb, labelsize = 11, backgroundcolor = (:white, 0.8))
        end
    end

    fig[0, :] = Label(
        fig, L"Koshkarov (2020) Sec. 8.1: Time-Reversal Spatial Convergence ($N_v = 3^3$, RKF45, $m_i/m_e = 1836$)",
        fontsize = 16, font = :bold
    )

    mkpath(dirname(output_png))
    save(output_png, fig, px_per_unit = 2)
    return output_png
end

function plot_demo_whistler_1d3v(res, output_png::String)
    fig = Figure(size = (1260, 400), fontsize = 15)

    ax1 = Axis(
        fig[1, 1], title = L"(a) Fourier Mode $|\hat{B}_z(k=1)|$ (Fig. 5 left)",
        xlabel = L"t \; [\omega_{ce}^{-1}]", ylabel = L"|\hat{B}_z(1)|", yscale = log10
    )
    b1 = max.(res.bz_k1, 1.0e-12)
    lines!(ax1, res.t, b1, color = SET2[1], linewidth = 2.5, label = "LingXiaoHermite (N_DG=2)")
    idx_ref = argmin(abs.(res.t .- 110.0))
    t_lin = res.t[(res.t .>= 50.0) .& (res.t .<= 175.0)]
    b_lin = b1[idx_ref] .* exp.(res.gamma_theory .* (t_lin .- res.t[idx_ref]))
    lines!(ax1, t_lin, b_lin, color = :black, linestyle = :dash, linewidth = 2.0, label = L"Theory ($\gamma = %$(res.gamma_theory)$)")
    axislegend(ax1, position = :rb, backgroundcolor = (:white, 0.8))

    ax2 = Axis(
        fig[1, 2], title = "(b) Energy Partition (Fig. 5 right)",
        xlabel = L"t \; [\omega_{ce}^{-1}]", ylabel = L"\Delta E / E(0)"
    )
    lines!(ax2, res.t, res.dE_em, color = SET2[1], linewidth = 2.4, label = L"\Delta E_{EB} / E(0)")
    lines!(ax2, res.t, res.dE_ke, color = SET2[2], linewidth = 2.4, label = L"\Delta E_{\mathrm{kin}}^e / E(0)")
    lines!(ax2, res.t, res.dE_ki, color = SET2[3], linewidth = 2.0, linestyle = :dot, label = L"\Delta E_{\mathrm{kin}}^i / E(0)")
    lines!(ax2, res.t, res.dE_tot, color = :black, linestyle = :dash, linewidth = 2.0, label = L"\Delta E / E(0)")
    axislegend(ax2, position = :lc, backgroundcolor = (:white, 0.8))

    ax3 = Axis(
        fig[1, 3], title = L"(c) Final Transverse Fields $B_y, B_z(x)$",
        xlabel = L"x", ylabel = L"B_\perp"
    )
    lines!(ax3, res.x, res.By_final, color = SET2[2], linewidth = 2.4, label = L"B_y")
    lines!(ax3, res.x, res.Bz_final, color = SET2[3], linewidth = 2.4, label = L"B_z")
    axislegend(ax3, position = :rt, backgroundcolor = (:white, 0.8))

    fig[0, :] = Label(
        fig, L"Koshkarov (2020) Sec. 8.2: 1D3V Whistler Instability ($m_i/m_e = 1836$, $N_v = 9^3$, $\Delta t = 0.02$)",
        fontsize = 16, font = :bold
    )

    mkpath(dirname(output_png))
    save(output_png, fig, px_per_unit = 2)
    return output_png
end

function plot_demo_tearing_2d3v(res, output_png::String)
    fig = Figure(size = (1280, 420), fontsize = 15)
    nx = length(res.x)
    nhalf = nx ÷ 2
    xh = res.x[1:nhalf]

    ax1 = Axis(
        fig[1, 1], title = L"(a) Unstable Mode $\hat{B}(0, 1)$ (Fig. 6)",
        xlabel = L"t \; [\omega_{ce}^{-1}]", ylabel = L"\hat{B}(0, 1)", yscale = log10
    )
    lines!(ax1, res.t, max.(res.B01, 1.0e-12), color = SET2[1], linewidth = 2.6, label = L"\hat{B}(0, 1)")
    axislegend(ax1, position = :rb, backgroundcolor = (:white, 0.8))

    ax2 = Axis(
        fig[1, 2], title = L"(b) Initial $J_z(x, y)$ & $\psi$ ($t = 0$)",
        xlabel = L"x", ylabel = L"y"
    )
    jlim = max(maximum(abs, res.Jz), maximum(abs, res.Jz0), 1.0e-6)
    heatmap!(ax2, xh, res.y, res.Jz0[1:nhalf, :], colormap = Reverse(:RdBu), colorrange = (-jlim, jlim))
    contour!(ax2, xh, res.y, res.psi0[1:nhalf, :], levels = 10, color = :forestgreen, linewidth = 1.2)

    ax3 = Axis(
        fig[1, 3], title = L"(c) Reconnected $J_z(x, y)$ ($t = %$(round(res.t_final, digits=0))$, Fig. 7)",
        xlabel = L"x", ylabel = L"y"
    )
    hm3 = heatmap!(ax3, xh, res.y, res.Jz[1:nhalf, :], colormap = Reverse(:RdBu), colorrange = (-jlim, jlim))
    contour!(ax3, xh, res.y, res.psi[1:nhalf, :], levels = 10, color = :forestgreen, linewidth = 1.2)
    Colorbar(fig[1, 4], hm3, label = L"J_z")

    fig[0, :] = Label(
        fig, L"Koshkarov (2020) Sec. 8.3: 2D3V Double Harris-Sheet Tearing (Half-Domain $[0, L_x/2]$, 4 species)",
        fontsize = 16, font = :bold
    )

    mkpath(dirname(output_png))
    save(output_png, fig, px_per_unit = 2)
    return output_png
end

function plot_demo_orszag_tang_2d3v(res, output_png::String)
    fig = Figure(size = (1280, 420), fontsize = 15)

    ax1 = Axis(
        fig[1, 1], title = L"(a) Current $J_z(x, y)$ at $t = %$(round(res.t_final, digits=0))$ (Fig. 8)",
        xlabel = L"x", ylabel = L"y", aspect = DataAspect()
    )
    jlim = max(maximum(abs, res.Jz), 1.0e-6)
    hm1 = heatmap!(ax1, res.x, res.y, res.Jz, colormap = Reverse(:RdBu), colorrange = (-jlim, jlim))
    Colorbar(fig[1, 2], hm1, label = L"J_z")

    ax2 = Axis(
        fig[1, 3], title = "(b) Magnetic Spectrum (Fig. 10)",
        xlabel = L"k", ylabel = L"P_B(k)", xscale = log10, yscale = log10
    )
    lines!(ax2, res.k_spec, max.(res.P_B, 1.0e-16), color = SET2[1], linewidth = 2.5, label = L"t = %$(round(res.t_final, digits=0))")
    # Kolmogorov k^(-5/3) reference slope
    if length(res.k_spec) >= 3
        kref = res.k_spec[2:min(8, end)]
        pref = res.P_B[2] .* (kref ./ kref[1]) .^ (-5.0 / 3.0)
        lines!(ax2, kref, pref, color = :black, linestyle = :dash, linewidth = 1.6, label = L"k^{-5/3}")
    end
    axislegend(ax2, position = :lb, backgroundcolor = (:white, 0.8))

    ax3 = Axis(
        fig[1, 4], title = "(c) Energy Partition (Fig. 11)",
        xlabel = L"t \; [\omega_{ce}^{-1}]", ylabel = L"\Delta E / E_{\mathrm{pert}}"
    )
    lines!(ax3, res.t, res.dE_em, color = SET2[1], linewidth = 2.4, label = L"\Delta E_{EB}")
    lines!(ax3, res.t, res.dE_ke, color = SET2[2], linewidth = 2.4, label = L"\Delta E_{\mathrm{kin}}^e")
    lines!(ax3, res.t, res.dE_ki, color = SET2[3], linewidth = 2.4, label = L"\Delta E_{\mathrm{kin}}^i")
    lines!(ax3, res.t, res.dE_tot, color = :black, linestyle = :dash, linewidth = 1.8, label = L"\Delta E_{\mathrm{tot}}")
    axislegend(ax3, position = :lb, backgroundcolor = (:white, 0.8))

    fig[0, :] = Label(
        fig, L"Koshkarov (2020) Sec. 8.4: 2D3V Orszag–Tang Vortex ($t_A = L_x/v_A = 500$, $m_i/m_e = 25$)",
        fontsize = 16, font = :bold
    )

    mkpath(dirname(output_png))
    save(output_png, fig, px_per_unit = 2)
    return output_png
end

end # module PlottingRecipes
