using Test
using AMReX
using LingXiaoHermite

# Compute transverse k=1 Fourier envelope √(|B̂y(1)|² + |B̂z(1)|²) (eliminates phase oscillation)
function _bperp_mode1(sim)
    grid = sim.grid
    P = grid.P
    dx = AMReX.cell_sizes(grid, 0)
    w = sim.basis_f64.w
    ry_loc = 0.0; iy_loc = 0.0
    rz_loc = 0.0; iz_loc = 0.0
    AMReX.each_fab(sim.fields.By) do mfi, vbx, by
        bz = AMReX.array4(sim.fields.Bz, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for k in rz, j in ry, i in rx
            xc = grid.prob_lo[1] + (i + 0.5) * dx[1]
            c = cos(xc); s_ang = sin(xc)
            by_avg = 0.0; bz_avg = 0.0
            for s in 1:P
                wt = 0.5 * w[s]
                by_avg += wt * by[i, j, k, s]
                bz_avg += wt * bz[i, j, k, s]
            end
            ry_loc += by_avg * c; iy_loc += by_avg * s_ang
            rz_loc += bz_avg * c; iz_loc += bz_avg * s_ang
        end
    end
    ry_g = Float64(AMReX.parallel_reduce_sum_real(ry_loc))
    iy_g = Float64(AMReX.parallel_reduce_sum_real(iy_loc))
    rz_g = Float64(AMReX.parallel_reduce_sum_real(rz_loc))
    iz_g = Float64(AMReX.parallel_reduce_sum_real(iz_loc))
    return sqrt(ry_g^2 + iy_g^2 + rz_g^2 + iz_g^2) / grid.n_cells[1]
end

@testset "1D3V Whistler Instability (Koshkarov Sec. 8.2)" begin
    sim = init_whistler_1d3v!(;
        Nx = 24, P = 3, Nv = (5, 5, 5), nu = 1.0,
        max_grid_size = 12, maxwell_flux = :central, stepper = :bs32,
    )
    d0 = compute_diagnostics(sim)
    dt = 0.02
    ts = Float64[]
    b1s = Float64[]

    # Run to t = 100 (clean linear exponential growth window [40, 100])
    nsteps = round(Int, 100.0 / dt)
    for step_i in 1:nsteps
        step!(sim; dt = dt)
        if step_i % 50 == 0
            push!(ts, sim.t)
            push!(b1s, _bperp_mode1(sim))
        end
    end
    d1 = compute_diagnostics(sim)

    # Fit linear growth rate γ on t ∈ [40, 100]
    idx = findall(t -> 40.0 <= t <= 100.0, ts)
    t_fit = ts[idx]
    y_fit = log.(b1s[idx])
    t_mean = sum(t_fit) / length(t_fit)
    y_mean = sum(y_fit) / length(y_fit)
    gamma = sum((t_fit .- t_mean) .* (y_fit .- y_mean)) / sum((t_fit .- t_mean) .^ 2)

    # Theoretical linear growth rate from Koshkarov Sec. 8.2 is γ = 0.035
    @test 0.03 < gamma < 0.042
    @test b1s[end] > 5.0 * b1s[1]
    @test abs(d1.particle_numbers[1] - d0.particle_numbers[1]) / d0.particle_numbers[1] < 1.0e-12
    @test abs(d1.total_energy - d0.total_energy) / d0.total_energy < 1.0e-5
end
