# CairoMakie plotting recipes for HermiteDG.jl documentation figures
# Mirrors LingXiaoXDG.jl/docs/plotting.jl + adds Koshkarov (2020) benchmark plots.

module PlottingRecipes

using CairoMakie
using Statistics: mean

const SET2 = Makie.to_colormap(:Set2_8)

export plot_demo_velocity_rotation, plot_demo_alfven_wave,
       plot_demo_landau_damping, plot_demo_two_stream,
       plot_demo_pcai, plot_demo_whistler_1d3v,
       plot_demo_tearing_2d3v, plot_demo_orszag_tang_2d3v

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

    ax1 = Axis(fig[1, 1], title = L"(a) Landau Damping $|E_x(t)|$",
        xlabel = L"Time $t / \omega_{p}^{-1}$", ylabel = L"|E_x(t)|", yscale = log10)
    lines!(ax1, res.times, max.(res.E_history, 1.0e-10), color = SET2[3], linewidth = 2.6, label = "HermiteDG")
    theory_line = [res.E_history[1] * exp(-res.gamma_theory * t) for t in res.times]
    lines!(ax1, res.times, theory_line, color = SET2[2], linestyle = :dash, linewidth = 2.2, label = L"Theory ($\gamma_L = %$(res.gamma_theory)$)")
    axislegend(ax1, position = :rt, backgroundcolor = (:white, 0.75))

    ax2 = Axis(fig[1, 2], title = L"(b) Kinetic Phase Space $f(x, v_x)$",
        xlabel = L"x", ylabel = L"v_x / v_{\mathrm{th}}")
    hm2 = heatmap!(ax2, res.x, res.vx, res.f_phase, colormap = :thermal)
    Colorbar(fig[1, 3], hm2, label = L"f(x, v_x)")

    ax3 = Axis(fig[1, 4], title = L"(c) Electrostatic Wave $E_x(x)$",
        xlabel = L"x", ylabel = L"E_x")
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

    ax1 = Axis(fig[1, 1], title = L"(a) Phase-Space Vortex $f(x, v_x)$",
        xlabel = L"x", ylabel = L"v_x")
    hm1 = heatmap!(ax1, res.x, res.vx, res.f_phase, colormap = :thermal)
    Colorbar(fig[1, 2], hm1, label = L"f(x, v_x)")

    ax2 = Axis(fig[1, 3], title = L"(b) Field Energy $W_E(t)$",
        xlabel = L"Time $t / \omega_{p}^{-1}$", ylabel = L"W_E(t)", yscale = log10)
    lines!(ax2, res.times, max.(res.WE_history, 1.0e-12), color = SET2[4], linewidth = 2.6, label = L"Field Energy $W_E$")
    axislegend(ax2, position = :rb, backgroundcolor = (:white, 0.75))

    ax3 = Axis(fig[1, 4], title = L"(c) Final Density $n(x)$",
        xlabel = L"x", ylabel = L"n / n_0")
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

    ax1 = Axis(fig[1, 1], title = L"(a) Ion velocity $u_y(x, t)$",
        xlabel = L"t \; [\Omega_{ci}^{-1}]", ylabel = L"x \; [d_i]")
    uy = hcat(res.uy...)
    lim = max(maximum(abs, uy), 1.0e-6)
    hm = heatmap!(ax1, _edges(res.t), _edges(res.x), transpose(uy),
        colormap = Reverse(:RdBu), colorrange = (-lim, lim))
    Colorbar(fig[1, 2], hm, label = L"u_y / v_A")

    ax2 = Axis(fig[1, 3], title = L"(b) Ion velocity $|\delta U_i|$",
        xlabel = L"t \; [\Omega_{ci}^{-1}]", ylabel = L"|\delta U_i| / v_A", yscale = log10)
    lines!(ax2, res.t, max.(res.dU, 1.0e-8), color = SET2[3], linewidth = 2.4, label = "HermiteDG")
    _linear_overlay!(ax2, res.t, res.dU, res.gamma_ref; label = L"linear theory: $\gamma = %$(res.gamma_ref)$")
    axislegend(ax2, position = :rb, backgroundcolor = (:white, 0.78))

    ax3 = Axis(fig[2, 1], title = "(c) Pressure anisotropy relaxation",
        xlabel = L"t \; [\Omega_{ci}^{-1}]", ylabel = L"P_\perp / P_\parallel")
    lines!(ax3, res.t, res.aniso, color = SET2[2], linewidth = 2.6, label = L"P_\perp / P_\parallel")
    hlines!(ax3, [3.0], color = :black, linestyle = :dot, linewidth = 1.2, label = "initial 3.0")
    hlines!(ax3, [1.8], color = :gray, linestyle = :dash, linewidth = 1.2, label = "marginal 1.80 (PlasmaBO)")
    axislegend(ax3, position = :lb, framevisible = true, backgroundcolor = (:white, 0.78))

    ax4 = Axis(fig[2, 3], title = L"(d) Transverse magnetic field $|\delta B_\perp|$",
        xlabel = L"t \; [\Omega_{ci}^{-1}]", ylabel = L"|\delta B_\perp| / B_0", yscale = log10)
    lines!(ax4, res.t, max.(res.dB, 1.0e-8), color = SET2[1], linewidth = 2.4, label = "HermiteDG")
    _linear_overlay!(ax4, res.t, res.dB, res.gamma_ref; label = L"linear theory: $\gamma = %$(res.gamma_ref)$")
    axislegend(ax4, position = :rb, backgroundcolor = (:white, 0.78))

    fig[0, :] = Label(fig, L"Proton cyclotron anisotropy instability: $\beta_\parallel = 1$, $T_\perp / T_\parallel = 3$, $k d_i = 2\pi/10.5$, $m_i/m_e = 25$",
        fontsize = 17, font = :bold)

    mkpath(dirname(output_png))
    save(output_png, fig, px_per_unit = 2)
    return output_png
end

function plot_demo_whistler_1d3v(res, output_png::String)
    fig = Figure(size = (1260, 400), fontsize = 15)

    ax1 = Axis(fig[1, 1], title = L"(a) Transverse Magnetic Energy $\Delta W_{B_\perp}(t)$",
        xlabel = L"t \; [\omega_{ce}^{-1}]", ylabel = L"\Delta W_{B_\perp}", yscale = log10)
    dWB = max.(res.WB_perp, 1.0e-12)
    lines!(ax1, res.t, dWB, color = SET2[1], linewidth = 2.5, label = "HermiteDG")
    # Overlay linear growth rate 2γ ≈ 0.070 anchored in the linear regime (t ≈ 100)
    idx_ref = argmin(abs.(res.t .- 100.0))
    t_lin = res.t[(res.t .>= 50.0) .& (res.t .<= 175.0)]
    w_lin = dWB[idx_ref] .* exp.(2.0 * 0.035 .* (t_lin .- res.t[idx_ref]))
    lines!(ax1, t_lin, w_lin, color = :black, linestyle = :dash, linewidth = 2.0, label = L"Theory ($\gamma \approx 0.035$)")
    axislegend(ax1, position = :rb, backgroundcolor = (:white, 0.8))

    ax2 = Axis(fig[1, 2], title = L"(b) Final Transverse Fields $B_y, B_z(x)$",
        xlabel = L"x", ylabel = L"B_\perp")
    lines!(ax2, res.x, res.By_final, color = SET2[2], linewidth = 2.4, label = L"B_y")
    lines!(ax2, res.x, res.Bz_final, color = SET2[3], linewidth = 2.4, label = L"B_z")
    axislegend(ax2, position = :rt, backgroundcolor = (:white, 0.8))

    ax3 = Axis(fig[1, 3], title = "(c) Energy Exchange & Conservation",
        xlabel = L"t \; [\omega_{ce}^{-1}]", ylabel = L"\Delta E")
    lines!(ax3, res.t, res.E_EM .- res.E_EM[1], color = SET2[1], linewidth = 2.4, label = L"\Delta E_{\mathrm{EM}}")
    lines!(ax3, res.t, res.E_kin .- res.E_kin[1], color = SET2[2], linewidth = 2.4, label = L"\Delta E_{\mathrm{kin}}")
    lines!(ax3, res.t, res.E_tot .- res.E_tot[1], color = :black, linestyle = :dash, linewidth = 2.0, label = L"\Delta E_{\mathrm{tot}}")
    axislegend(ax3, position = :lc, backgroundcolor = (:white, 0.8))

    fig[0, :] = Label(fig, L"Koshkarov (2020) Sec. 8.2: 1D3V Whistler Instability ($m_i/m_e = 1836$, $N_v = 9^3$)",
        fontsize = 16, font = :bold)

    mkpath(dirname(output_png))
    save(output_png, fig, px_per_unit = 2)
    return output_png
end

function plot_demo_tearing_2d3v(res, output_png::String)
    fig = Figure(size = (1260, 400), fontsize = 15)

    ax1 = Axis(fig[1, 1], title = L"(a) Out-of-Plane Current $J_z(x, y)$ at $t = %$(round(res.t_final, digits=1))$",
        xlabel = L"x", ylabel = L"y")
    jlim = max(maximum(abs, res.Jz), 1.0e-6)
    hm1 = heatmap!(ax1, res.x, res.y, res.Jz, colormap = Reverse(:RdBu), colorrange = (-jlim, jlim))
    Colorbar(fig[1, 2], hm1, label = L"J_z")

    ax2 = Axis(fig[1, 3], title = L"(b) Reconnecting Field $B_x(x, y)$",
        xlabel = L"x", ylabel = L"y")
    blim = max(maximum(abs, res.Bx), 1.0e-6)
    hm2 = heatmap!(ax2, res.x, res.y, res.Bx, colormap = Reverse(:RdBu), colorrange = (-blim, blim))
    Colorbar(fig[1, 4], hm2, label = L"B_x")

    ax3 = Axis(fig[1, 5], title = "(c) Energy Exchange",
        xlabel = L"t \; [\omega_{ce}^{-1}]", ylabel = L"\Delta E")
    lines!(ax3, res.t, res.E_EM .- res.E_EM[1], color = SET2[1], linewidth = 2.4, label = L"\Delta E_{\mathrm{EM}}")
    lines!(ax3, res.t, res.E_kin .- res.E_kin[1], color = SET2[2], linewidth = 2.4, label = L"\Delta E_{\mathrm{kin}}")
    lines!(ax3, res.t, res.E_tot .- res.E_tot[1], color = :black, linestyle = :dash, linewidth = 2.0, label = L"\Delta E_{\mathrm{tot}}")
    axislegend(ax3, position = :lb, backgroundcolor = (:white, 0.8))

    fig[0, :] = Label(fig, L"Koshkarov (2020) Sec. 8.3: 2D3V Double Harris-Sheet Tearing ($64 \times 24$, 4 species, $N_v = 5^3$)",
        fontsize = 16, font = :bold)

    mkpath(dirname(output_png))
    save(output_png, fig, px_per_unit = 2)
    return output_png
end

function plot_demo_orszag_tang_2d3v(res, output_png::String)
    fig = Figure(size = (1260, 420), fontsize = 15)

    ax1 = Axis(fig[1, 1], title = L"(a) Out-of-Plane Current $J_z(x, y)$ at $t = %$(round(res.t_final, digits=1))$",
        xlabel = L"x", ylabel = L"y", aspect = DataAspect())
    jlim = max(maximum(abs, res.Jz), 1.0e-6)
    hm1 = heatmap!(ax1, res.x, res.y, res.Jz, colormap = Reverse(:RdBu), colorrange = (-jlim, jlim))
    Colorbar(fig[1, 2], hm1, label = L"J_z")

    ax2 = Axis(fig[1, 3], title = L"(b) In-Plane Field $|B_\perp|(x, y)$",
        xlabel = L"x", ylabel = L"y", aspect = DataAspect())
    hm2 = heatmap!(ax2, res.x, res.y, res.Bperp, colormap = :viridis)
    Colorbar(fig[1, 4], hm2, label = L"\sqrt{B_x^2 + B_y^2}")

    ax3 = Axis(fig[1, 5], title = "(c) Energy Exchange",
        xlabel = L"t \; [\omega_{ce}^{-1}]", ylabel = L"\Delta E")
    lines!(ax3, res.t, res.E_EM .- res.E_EM[1], color = SET2[1], linewidth = 2.4, label = L"\Delta E_{\mathrm{EM}}")
    lines!(ax3, res.t, res.E_kin .- res.E_kin[1], color = SET2[2], linewidth = 2.4, label = L"\Delta E_{\mathrm{kin}}")
    lines!(ax3, res.t, res.E_tot .- res.E_tot[1], color = :black, linestyle = :dash, linewidth = 2.0, label = L"\Delta E_{\mathrm{tot}}")
    axislegend(ax3, position = :rt, backgroundcolor = (:white, 0.8))

    fig[0, :] = Label(fig, L"Koshkarov (2020) Sec. 8.4: 2D3V Orszag–Tang Turbulence ($64 \times 64$, $P=3$, $N_v = 7^3$)",
        fontsize = 16, font = :bold)

    mkpath(dirname(output_png))
    save(output_png, fig, px_per_unit = 2)
    return output_png
end

end # module PlottingRecipes
