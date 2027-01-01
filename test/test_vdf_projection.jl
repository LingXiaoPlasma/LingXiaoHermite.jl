using Test
using LinearAlgebra
using AMReX
using LingXiaoBase: HermiteUnits
using LingXiaoHermite
using PlasmaPopulations

@testset "VDF Projection, init_vdf! & PlasmaPopulations Extension" begin
    @testset "maxwellian_sum_coeffs (dense & sparse)" begin
        sp = HermiteSpecies(:e; q = -1.0, m = 1.0, Nv = (12, 4, 4), alpha = (sqrt(2.0) * 0.85, 1.0, 1.0))
        v0 = 1.3
        vT = (0.35, 1.0 / sqrt(2.0), 1.0 / sqrt(2.0))
        comps = ((0.5, (v0, 0.0, 0.0), vT), (0.5, (-v0, 0.0, 0.0), vT))
        C = maxwellian_sum_coeffs(comps, sp)
        @test size(C) == sp.M
        for n in 0:12
            ref = 0.5 * (
                maxwellian_hermite_coeff(n, 0, 0, 1.0, (v0, 0.0, 0.0), vT, sp.u, sp.alpha) +
                    maxwellian_hermite_coeff(n, 0, 0, 1.0, (-v0, 0.0, 0.0), vT, sp.u, sp.alpha)
            )
            @test isapprox(C[n + 1, 1, 1], ref; atol = 1.0e-14)
        end

        sp_td = HermiteSpecies(:e; q = -1.0, m = 1.0, mode_set = TotalDegreeModes(6), alpha = (0.5, 0.5, 0.5))
        c_vec = maxwellian_sum_coeffs(((0.6, (0.1, 0.0, 0.0), (0.25, 0.3, 0.3)), (0.4, (-0.15, 0.0, 0.0), (0.25, 0.3, 0.3))), sp_td)
        @test length(c_vec) == n_hermite(sp_td)
        @test isapprox(prod(sp_td.alpha) * c_vec[1], 1.0; atol = 1.0e-13)
    end

    @testset "project_vdf_1d (:sw, :aw, :gauss_hermite)" begin
        u, α = 0.1, 0.8
        v_drift, vT = 0.3, 0.5
        f_maxw(v) = exp(-((v - v_drift)^2) / (2 * vT^2)) / (sqrt(2π) * vT)
        c_exact = zeros(12)
        fill_maxwellian_1d_coeffs!(c_exact, 12, v_drift, vT, u, α)
        for method in (:sw, :aw, :gauss_hermite)
            c_num = project_vdf_1d(f_maxw, 12, u, α; method = method)
            tol = method === :sw ? 1.0e-8 : 1.0e-12
            @test isapprox(c_num, c_exact; atol = tol)
        end

        # Two-stream 1D projection
        f_ts(v) = 0.5 * (
            exp(-((v - 0.9)^2) / (2 * 0.4^2)) / (sqrt(2π) * 0.4) +
                exp(-((v + 0.9)^2) / (2 * 0.4^2)) / (sqrt(2π) * 0.4)
        )
        c_ts = project_vdf_1d(f_ts, 16, 0.0, 1.0; method = :sw)
        @test isapprox(1.0 * c_ts[1], 1.0; atol = 1.0e-5)
        @test abs(c_ts[2]) < 1.0e-12

        # Heavy-tailed 1D kappa (κ = 4): :sw stays smooth and recovers unit density
        κ = 4.0
        θ = 0.6
        f_kap(v) = (1.0 + v^2 / (κ * θ^2))^(-(κ + 1) / 2)
        Z_kap = sum(f_kap(v) for v in range(-40.0, 40.0; step = 0.05)) * 0.05
        f_kap_norm(v) = f_kap(v) / Z_kap
        c_kap = project_vdf_1d(f_kap_norm, 12, 0.0, 1.0; method = :sw, v_half_width = 16.0)
        @test isapprox(c_kap[1], 1.0; atol = 1.0e-2)
        @test all(isfinite, c_kap)
    end

    @testset "3D Tabulated & Callable project_vdf" begin
        α = (0.4, 0.35, 0.45)
        u = (0.05, -0.02, 0.0)
        V = (0.12, 0.03, -0.05)
        vT = (0.26, 0.22, 0.28)
        sp = HermiteSpecies(:e; q = -1.0, m = 1.0, Nv = (6, 6, 6), u = u, alpha = α)
        f_3d(vx, vy, vz) = exp(
            -((vx - V[1])^2 / (2 * vT[1]^2) + (vy - V[2])^2 / (2 * vT[2]^2) + (vz - V[3])^2 / (2 * vT[3]^2))
        ) / (sqrt(2π)^3 * vT[1] * vT[2] * vT[3])

        vx = collect(range(u[1] - 6 * α[1], u[1] + 6 * α[1]; length = 61))
        vy = collect(range(u[2] - 6 * α[2], u[2] + 6 * α[2]; length = 61))
        vz = collect(range(u[3] - 6 * α[3], u[3] + 6 * α[3]; length = 61))
        F = [f_3d(x, y, z) for x in vx, y in vy, z in vz]

        C_tab_aw = project_vdf(vx, vy, vz, F, sp; method = :aw)
        C_tab_sw = project_vdf(vx, vy, vz, F, sp; method = :sw)
        C_call = project_vdf(f_3d, sp; method = :sw)
        C_exact = maxwellian_sum_coeffs(((1.0, V, vT),), sp)

        @test isapprox(C_tab_aw, C_exact; atol = 1.0e-7)
        @test isapprox(C_tab_sw, C_exact; atol = 1.0e-3)
        @test isapprox(C_call, C_exact; atol = 1.0e-3)
    end

    @testset "Gyrotropic Projection & SW <-> AW Round-Trip" begin
        wp, wl, vdl, vr = 0.3, 0.4, 0.1, 0.0
        for bh in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (0.0, 0.0, -1.0))
            d_para = findfirst(x -> abs(x) > 0.5, collect(bh))
            α_t = ntuple(d -> d == d_para ? wl : wp, Val(3))
            u_t = ntuple(d -> d == d_para ? bh[d] * vdl : 0.0, Val(3))
            sp = HermiteSpecies(:e; q = -1.0, m = 1.0, Nv = (6, 6, 6), u = u_t, alpha = α_t)

            # Non-Maxwellian parallel SW mode (unit density)
            c_in = zeros(5, 3)
            c_in[1, 1] = 0.9
            c_in[3, 1] = inv(sqrt(2.0)) * 0.1 # keep unit density
            c_in[5, 1] = 0.05
            c_in[1, 3] = 0.04
            C_aw = project_sw_gyrotropic_coeffs(c_in, wp, wl, vdl, vr, sp; b_hat = bh)
            res = extract_gyrotropic_sw_coeffs(C_aw, sp; b_hat = bh, w_perp = wp, w_para = wl, vd_para = vdl, N_para = 4, N_perp = 2, normalize = false)
            @test isapprox(res.coefficients, c_in; atol = 1.0e-5)
        end

        # Oblique b_hat round-trip on bi-Maxwellian
        bh_obl = (1.0, 1.0, 1.0) ./ sqrt(3.0)
        sp_obl = HermiteSpecies(:e; q = -1.0, m = 1.0, Nv = (12, 12, 12), alpha = (0.4, 0.4, 0.4))
        c_bm = ones(1, 1)
        C_obl = project_sw_gyrotropic_coeffs(c_bm, 0.25, 0.35, 0.08, 0.0, sp_obl; b_hat = bh_obl)
        res_obl = extract_gyrotropic_sw_coeffs(C_obl, sp_obl; b_hat = bh_obl, N_para = 2, N_perp = 2)
        @test isapprox(res_obl.density, 1.0; atol = 1.0e-4)
        @test isapprox(res_obl.vd_para, 0.08; atol = 1.0e-4)
        @test isapprox(res_obl.w_para, 0.35; atol = 1.0e-3)
        @test isapprox(res_obl.w_perp, 0.25; atol = 1.0e-3)
    end

    @testset "init_vdf! & Auto-Inferred b_hat" begin
        sp_e = HermiteSpecies(:e; q = -1.0, m = 1.0, Nv = (6, 6, 6), alpha = (0.3, 0.2, 0.2))
        sim = HermiteSimulation(;
            dim = 1, N_cells = (8,), x_bounds = ((0.0, 2π),),
            species = [sp_e], P = 2, max_grid_size = 4, wpe_wce = 2.0,
        )
        # Zero-field fallback is (0, 0, 1)
        init_fields!(sim; Bx = 0.0, By = 0.0, Bz = 0.0)
        @test LingXiaoHermite._resolve_b_hat(sim, nothing) == (0.0, 0.0, 1.0)
        # With Bx = 1.0, auto-inferred b_hat is (1, 0, 0)
        init_fields!(sim; Bx = 1.0, By = 0.0, Bz = 0.0)
        bh = LingXiaoHermite._resolve_b_hat(sim, nothing)
        @test isapprox(collect(bh), [1.0, 0.0, 0.0]; atol = 1.0e-14)

        # Gyrotropic table init_vdf! with spatial density modulation
        v_perp = collect(range(0.0, 2.0; length = 81))
        v_para = collect(range(-2.5, 2.5; length = 121))
        wp, wl, vd = 0.2, 0.3, 0.05
        F_gyro = [exp(-(x / wp)^2) / (pi * wp^2) * exp(-((z - vd) / wl)^2) / (sqrt(pi) * wl) for x in v_perp, z in v_para]
        init_vdf!(sim, 1, v_perp, v_para, F_gyro; density = (x, y, z) -> 1.0 + 0.1 * cos(x))
        compute_moments!(sim.fields, sim.species_states, sim.grid)
        d = compute_diagnostics(sim)
        @test isapprox(d.particle_numbers[1], 2π; rtol = 1.0e-3)
        # Parallel drift aligned with auto-inferred +x axis
        @test isapprox(d.momentum_f[1] / d.particle_numbers[1], vd; atol = 1.0e-3)
        @test abs(d.momentum_f[2] / d.particle_numbers[1]) < 1.0e-8
        @test abs(d.momentum_f[3] / d.particle_numbers[1]) < 1.0e-8
    end

    @testset "PlasmaPopulations Extension" begin
        # 1. NormalizedUnits: exact BiMaxwellian, GyrotropicGridVDF, CartesianGridVDF,
        #    ProductBiKappa, DoryGuestHarris, GaussianRing, Oriented
        sp = HermiteSpecies(:e; q = -1.0, m = 1.0, Nv = (8, 8, 8), alpha = (0.3, 0.2, 0.2))
        sim = HermiteSimulation(;
            dim = 1, N_cells = (4,), x_bounds = ((0.0, 2π),),
            species = [sp], P = 2, max_grid_size = 4, wpe_wce = 4.0,
        )
        init_fields!(sim; Bx = 1.0)

        bm = BiMaxwellian(; vth_perp = 0.2, vth_para = 0.3, vd_para = 0.04)
        init_vdf!(sim, 1, bm)
        d_bm = compute_diagnostics(sim)
        @test isapprox(d_bm.particle_numbers[1], 2π; rtol = 1.0e-12)
        @test isapprox(d_bm.momentum_f[1] / d_bm.particle_numbers[1], 0.04; atol = 1.0e-12)

        # to_plasma preserves dimensionless ratios
        pl = to_plasma(sim)
        @test length(pl.populations) == 1
        u = HermiteUnits(; wpe_wce = 4.0)
        @test isapprox(pl.B0, u.B0; rtol = 1.0e-12)
        @test isapprox(pl.populations[1].n, u.n0; rtol = 1.0e-12)
        @test isapprox(pl.populations[1].vdf.vth_perp / u.U0, 0.2; rtol = 1.0e-10)
        @test isapprox(pl.populations[1].vdf.vth_para / u.U0, 0.3; rtol = 1.0e-10)
        @test isapprox(pl.populations[1].vdf.vd_para / u.U0, 0.04; rtol = 1.0e-10)

        # Oriented VDF aligned along +y
        ori = Oriented(bm, (0.0, 1.0, 0.0))
        init_vdf!(sim, 1, ori)
        d_ori = compute_diagnostics(sim)
        @test isapprox(d_ori.particle_numbers[1], 2π; rtol = 1.0e-4)
        @test isapprox(d_ori.momentum_f[2] / d_ori.particle_numbers[1], 0.04; atol = 1.0e-3)
        @test_throws ArgumentError init_vdf!(sim, 1, ori; b_hat = (1.0, 0.0, 0.0))

        # ProductBiKappa, DoryGuestHarris, GaussianRing
        for vdf in (
                ProductBiKappa(; vth_perp = 0.2, vth_para = 0.3, kappa_perp = 5.0, kappa_para = 5.0),
                DoryGuestHarris(; vth_perp = 0.2, vth_para = 0.3, loss_cone = 1),
                GaussianRing(; vr_perp = 0.15, w_perp = 0.12, vth_para = 0.3),
            )
            C = project_vdf(vdf, sp; b_hat = (1.0, 0.0, 0.0))
            @test isapprox(prod(sp.alpha) * C[1, 1, 1], 1.0; rtol = 2.0e-2)
        end

        # GyrotropicGridVDF (or GridVDF on PlasmaPopulations 0.2) and CartesianGridVDF (0.3+)
        vp = range(0.0, 1.8; length = 121)
        vz = range(-2.4, 2.4; length = 161)
        GyroGridT = isdefined(PlasmaPopulations, :GyrotropicGridVDF) ?
            PlasmaPopulations.GyrotropicGridVDF : PlasmaPopulations.GridVDF
        gv = GyroGridT(vp, vz, [PlasmaPopulations.pdf(bm, x, z) for x in vp, z in vz])
        C_g = project_vdf(gv, sp; b_hat = (1.0, 0.0, 0.0))
        @test isapprox(prod(sp.alpha) * C_g[1, 1, 1], 1.0; rtol = 2.0e-3)

        if isdefined(PlasmaPopulations, :CartesianGridVDF)
            vx_c = range(-1.8, 1.8; length = 37)
            vy_c = range(-1.4, 1.4; length = 37)
            vz_c = range(-1.4, 1.4; length = 37)
            cv = PlasmaPopulations.CartesianGridVDF(
                vx_c, vy_c, vz_c,
                [PlasmaPopulations.pdf(bm, hypot(y, z), x) for x in vx_c, y in vy_c, z in vz_c],
            )
            C_c = project_vdf(cv, sp)
            @test isapprox(prod(sp.alpha) * C_c[1, 1, 1], 1.0; rtol = 1.0e-4)
        end

        # 2. HermiteUnits + Population density/velocity scaling
        u_si = HermiteUnits(; wpe_wce = 4.0)
        sim_si = HermiteSimulation(;
            dim = 1, N_cells = (4,), x_bounds = ((0.0, 2π),),
            species = [sp], P = 2, max_grid_size = 4, wpe_wce = 4.0, units = u_si,
        )
        init_fields!(sim_si; Bx = 1.0)
        pop_si = Population(Electron, BiMaxwellian(; vth_perp = 0.2 * u_si.U0, vth_para = 0.3 * u_si.U0); n = 1.5 * u_si.n0)
        init_vdf!(sim_si, 1, pop_si)
        d_si = compute_diagnostics(sim_si)
        @test isapprox(d_si.particle_numbers[1], 1.5 * 2π; rtol = 1.0e-12)
    end

    @testset "_ring_norm_factor exact closed form" begin
        @test LingXiaoHermite._ring_norm_factor(0.0) == 1.0
        @test_throws ArgumentError LingXiaoHermite._ring_norm_factor(-0.1)
        for b_s in (0.5, 1.0, 2.0, 5.0)
            xs = range(0.0, b_s + 12.0; length = 20_001)
            h = step(xs)
            n = length(xs)
            simp = sum(
                (i == 1 || i == n ? 1.0 : (iseven(i) ? 4.0 : 2.0)) *
                    (2.0 * x * exp(-(x - b_s)^2))
                for (i, x) in enumerate(xs)
            ) * (h / 3.0)
            @test isapprox(LingXiaoHermite._ring_norm_factor(b_s), simp; rtol = 1.0e-12)
        end
    end
end
