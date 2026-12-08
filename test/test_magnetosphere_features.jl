@testset "Magnetosphere Features: B0 Splitting, BoundaryConfig, BodyConfig, Strang-IMEX" begin
    @testset "init_background_B! Lorentz Coupling Without B1" begin
        grid = HermiteGrid{2}((4, 4), ((-4.0, 4.0), (-4.0, 4.0)); P = 2, is_periodic = (true, true))
        sp = HermiteSpecies(:i; q = 1.0, m = 1.0, Nv = (2, 2, 2), alpha = (1.0, 1.0, 1.0))
        sim = HermiteSimulation(
            grid;
            species = [sp],
            wpe_wce = 1.0,
            cfl = 0.2,
            stepper = :ssprk3,
        )
        @test !sim.fields.has_B0[]
        init_background_B!(sim.fields, sim.grid, sim.basis_f64; Bx = 0.0, By = -2.0, Bz = 0.0)
        @test sim.fields.has_B0[]
        init_maxwellian!(sim, 1; density = 1.0, Vx = 1.5, Vy = 0.0, Vz = 0.0, vTx = 0.5, vTy = 0.5, vTz = 0.5)

        vlasov_local_rhs!(sim.species_states[1], sim.fields, sim.grid; wpe_wce = sim.wpe_wce)
        rhs = sim.species_states[1].patches[1].rhs
        @test maximum(abs, rhs) > 1.0e-3

        maxwell_rhs!(sim.fields, sim.grid, sim.basis_f64; wpe_wce = sim.wpe_wce, bc_type = :outflow)
        AMReX.each_fab(sim.fields.Bx) do _, vbx, bx
            rx, ry, rz = AMReX.bounds(vbx)
            @test maximum(abs, view(bx, rx, ry, rz, :)) == 0.0
        end
    end

    @testset "BoundaryConfig Shielded Inflow & Corner Precedence" begin
        grid = HermiteGrid{2}((6, 4), ((-12.0, 12.0), (-8.0, 8.0)); P = 2, is_periodic = (false, false))
        sp = HermiteSpecies(
            :i; q = 1.0, m = 1.0, mode_set = TotalDegreeModes(3),
            alpha = (0.5, 0.5, 0.5), collisions = HyperCollisions(0.1, 4),
        )
        tbl = sp.mode_table
        nh = tbl.n_modes
        cx = Vector{Float64}(undef, sp.M[1])
        cy = Vector{Float64}(undef, sp.M[2])
        cz = Vector{Float64}(undef, sp.M[3])
        fill_maxwellian_1d_coeffs!(cx, sp.M[1], 1.5, 0.25, 0.0, 0.5)
        fill_maxwellian_1d_coeffs!(cy, sp.M[2], 0.0, 0.25, 0.0, 0.5)
        fill_maxwellian_1d_coeffs!(cz, sp.M[3], 0.0, 0.25, 0.0, 0.5)
        c_in = [cx[m[1] + 1] * cy[m[2] + 1] * cz[m[3] + 1] for m in tbl.modes]
        @test length(c_in) == nh

        b_imf = (0.0, -1.0, 0.0)
        e_sw = (0.0, 0.0, 1.5)
        bc_cfg = BoundaryConfig{2}(
            ;
            x_lo = FaceBoundary(:inflow; E_ext = e_sw, B_ext = b_imf, shield_B0 = true, C_in = [c_in]),
            x_hi = FaceBoundary(:outflow),
            y_lo = FaceBoundary(:outflow),
            y_hi = FaceBoundary(:outflow),
        )
        sim = HermiteSimulation(
            grid;
            species = [sp],
            wpe_wce = 2.0,
            cfl = 0.25,
            stepper = :strang_imex,
            maxwell_flux = :upwind,
            bc_type = :outflow,
            bc_config = bc_cfg,
        )
        init_background_B!(sim.fields, sim.grid, sim.basis_f64; Bx = 0.25, By = 0.75, Bz = 0.0)
        init_fields!(sim; Ex = 0.0, Ey = 0.0, Ez = e_sw[3], Bx = 0.0, By = b_imf[2], Bz = 0.0)
        init_maxwellian!(sim, 1; density = 1.0, Vx = 1.5, Vy = 0.0, Vz = 0.0, vTx = 0.25, vTy = 0.25, vTz = 0.25)

        fill_em_ghosts!(sim.fields, sim.grid; bc_config = bc_cfg, glm_B = false, glm_E = false)
        AMReX.each_fab(sim.fields.By) do mfi, vbx, by
            ez = AMReX.array4(sim.fields.Ez, mfi)
            b0y = AMReX.array4(sim.fields.B0y, mfi)
            rx, ry, _ = AMReX.bounds(vbx)
            if first(rx) == first(sim.grid.dom_bounds[1])
                ix_g = first(rx) - 1
                ii = first(rx)
                for j in first(ry):last(ry), ay in 1:2
                    ss = node_index_2d(1, ay, 2)
                    sd = node_index_2d(2, ay, 2)
                    @test ez[ix_g, j, 0, sd] ≈ e_sw[3] atol = 1.0e-12
                    @test by[ix_g, j, 0, sd] + b0y[ii, j, 0, ss] ≈ b_imf[2] atol = 1.0e-12
                end
            end
            if first(ry) == first(sim.grid.dom_bounds[2])
                jg = first(ry) - 1
                ji = first(ry)
                for i in first(rx):last(rx), axn in 1:2
                    ss = node_index_2d(axn, 1, 2)
                    sd = node_index_2d(axn, 2, 2)
                    @test ez[i, jg, 0, sd] ≈ ez[i, ji, 0, ss] atol = 1.0e-12
                end
            end
        end
    end

    @testset "BodyConfig Core Clamping, Collar Relaxation, E_par Damping & CFL Exclusion" begin
        grid = HermiteGrid{2}((12, 12), ((-12.0, 12.0), (-12.0, 12.0)); P = 2, is_periodic = (false, false))
        sp = HermiteSpecies(
            :i; q = 1.0, m = 4.0, mode_set = TotalDegreeModes(3),
            alpha = (0.5, 0.5, 0.5), collisions = HyperCollisions(0.1, 4),
        )
        c0_res = 2.0 # density = alpha^3 * c0_res = 0.25
        body = BodyConfig(
            ;
            center = (0.0, 0.0, 0.0),
            R_body = 3.0,
            R_collar = 6.0,
            tau_core = 1.0e-12,
            tau_collar_species = [0.2],
            c0_collar = [c0_res],
            sigma_par_collar = 20.0,
        )
        sim_body = HermiteSimulation(grid; species = [sp], wpe_wce = 2.0, cfl = 0.3, stepper = :strang_imex, body = body)
        sim_nob = HermiteSimulation(grid; species = [sp], wpe_wce = 2.0, cfl = 0.3, stepper = :strang_imex)

        b0x_fn(x, y, z) = hypot(x, y) <= 2.5 ? -200.0 * x * y / max(hypot(x, y)^4, 0.25) : -4.0 * x * y / max(hypot(x, y)^4, 1.0)
        b0y_fn(x, y, z) = hypot(x, y) <= 2.5 ? 100.0 / max(hypot(x, y)^2, 0.25) : 2.0 / max(hypot(x, y)^2, 1.0)
        for s in (sim_body, sim_nob)
            init_background_B!(s.fields, s.grid, s.basis_f64; Bx = b0x_fn, By = b0y_fn, Bz = 0.0)
            init_fields!(s; Ex = 0.0, Ey = 1.0, Ez = 0.0, Bx = 0.0, By = 0.0, Bz = 0.0)
            init_maxwellian!(s, 1; density = 1.0, Vx = 0.0, Vy = 0.0, Vz = 0.0, vTx = 0.35, vTy = 0.35, vTz = 0.35)
        end

        dt_body = compute_cfl_dt(sim_body)
        dt_nob = compute_cfl_dt(sim_nob)
        @test dt_body > 5.0 * dt_nob

        apply_body_post_step!(sim_body, body, 0.1)
        dx = AMReX.cell_sizes(grid, grid.coupling_level)
        ξ = sim_body.basis_f64.ξ
        found_core = false
        found_collar = false
        AMReX.each_fab(sim_body.fields.Ey) do mfi, vbx, ey
            rx, ry, rz = AMReX.bounds(vbx)
            b0x = AMReX.array4(sim_body.fields.B0x, mfi)
            b0y = AMReX.array4(sim_body.fields.B0y, mfi)
            ex = AMReX.array4(sim_body.fields.Ex, mfi)
            for k in rz, j in ry, i in rx, s in 1:4
                x, y, z = LingXiaoHermite._node_xyz(grid, ξ, dx, i, j, k, s)
                r = hypot(x, y)
                if r <= 3.0
                    found_core = true
                    @test abs(ey[i, j, k, s]) < 1.0e-12
                elseif 3.2 < r < 5.2
                    found_collar = true
                    bmag = hypot(b0x[i, j, k, s], b0y[i, j, k, s])
                    epar = abs(ex[i, j, k, s] * b0x[i, j, k, s] + ey[i, j, k, s] * b0y[i, j, k, s]) / max(bmag, 1.0e-12)
                    # E_par damped relative to unit |E_y|=1 initial field
                    @test epar < abs(b0y[i, j, k, s]) / max(bmag, 1.0e-12)
                end
            end
        end
        @test found_core
        @test found_collar
    end

    @testset "Small 2D :strang_imex Magnetosphere Stability" begin
        grid = HermiteGrid{2}((10, 8), ((-20.0, 20.0), (-16.0, 16.0)); P = 2, is_periodic = (false, false))
        sp_e = HermiteSpecies(
            :e; q = -1.0, m = 1.0, mode_set = TotalDegreeModes(4),
            alpha = (0.3, 0.3, 0.3), collisions = HyperCollisions(0.2, 4),
        )
        sp_i = HermiteSpecies(
            :i; q = 1.0, m = 25.0, mode_set = TotalDegreeModes(4),
            alpha = (0.2, 0.2, 0.2), collisions = HyperCollisions(0.2, 4),
        )
        function _inflow_vec(sp, Vx, vT)
            tbl = sp.mode_table
            cx = Vector{Float64}(undef, sp.M[1])
            cy = Vector{Float64}(undef, sp.M[2])
            cz = Vector{Float64}(undef, sp.M[3])
            fill_maxwellian_1d_coeffs!(cx, sp.M[1], Vx, vT, 0.0, Float64(sp.alpha[1]))
            fill_maxwellian_1d_coeffs!(cy, sp.M[2], 0.0, vT, 0.0, Float64(sp.alpha[2]))
            fill_maxwellian_1d_coeffs!(cz, sp.M[3], 0.0, vT, 0.0, Float64(sp.alpha[3]))
            return [cx[m[1] + 1] * cy[m[2] + 1] * cz[m[3] + 1] for m in tbl.modes]
        end
        c_in_e = _inflow_vec(sp_e, 0.15, 0.2)
        c_in_i = _inflow_vec(sp_i, 0.15, 0.05)

        b_imf = (0.0, -1.0, 0.0)
        e_sw = (0.0, 0.0, 0.15)
        bc_cfg = BoundaryConfig{2}(
            ;
            x_lo = FaceBoundary(:inflow; E_ext = e_sw, B_ext = b_imf, shield_B0 = true, C_in = [c_in_e, c_in_i]),
            x_hi = FaceBoundary(:outflow),
            y_lo = FaceBoundary(:inflow; E_ext = e_sw, B_ext = b_imf, shield_B0 = false, C_in = [c_in_e, c_in_i]),
            y_hi = FaceBoundary(:inflow; E_ext = e_sw, B_ext = b_imf, shield_B0 = false, C_in = [c_in_e, c_in_i]),
        )
        body = BodyConfig(
            ;
            R_body = 3.2, R_collar = 5.6, tau_core = 1.0e-12,
            tau_collar_species = [1.0, 1.0],
            c0_collar = [1.0 / (0.3^3), 1.0 / (0.2^3)],
            sigma_par_collar = 5.0,
        )
        sim = HermiteSimulation(
            grid;
            species = [sp_e, sp_i],
            wpe_wce = 3.3333333333333335,
            cfl = 0.25,
            stepper = :strang_imex,
            maxwell_flux = :upwind,
            bc_config = bc_cfg,
            body = body,
            glm_ch = 1.0,
        )
        m_dip = 120.0
        b0x_dip(x, y, z) = -2.0 * m_dip * x * y / max(x * x + y * y, 2.56)^2
        b0y_dip(x, y, z) = m_dip * (x * x - y * y) / max(x * x + y * y, 2.56)^2
        init_background_B!(sim.fields, sim.grid, sim.basis_f64; Bx = b0x_dip, By = b0y_dip, Bz = 0.0)
        init_fields!(sim; Ex = 0.0, Ey = 0.0, Ez = e_sw[3], Bx = 0.0, By = b_imf[2], Bz = 0.0)
        init_maxwellian!(sim, 1; density = 1.0, Vx = 0.15, Vy = 0.0, Vz = 0.0, vTx = 0.2, vTy = 0.2, vTz = 0.2)
        init_maxwellian!(sim, 2; density = 1.0, Vx = 0.15, Vy = 0.0, Vz = 0.0, vTx = 0.05, vTy = 0.05, vTz = 0.05)
        apply_body_post_step!(sim, body, 1.0)

        for _ in 1:4
            step!(sim)
        end
        @test sim.step == 4
        @test all(isfinite, sim.species_states[1].patches[1].C)
        @test all(isfinite, sim.species_states[2].patches[1].C)
        diag = compute_diagnostics(sim)
        @test isfinite(diag.total_energy)
        @test diag.total_energy > 0.0
    end

    @testset "BodyConfig C_collar Cold Temperature & B0-Aware :outflow" begin
        # 1. Cold C_collar target preserves target T_body even when alpha >> sqrt(2)*vT and u != 0
        sp = HermiteSpecies(
            :i; q = 1.0, m = 25.0, mode_set = TotalDegreeModes(4),
            u = (0.10, 0.0, 0.0), alpha = (0.15, 0.15, 0.15),
            collisions = HyperCollisions(1.0, 4; min_mode = 4),
        )
        tbl = sp.mode_table
        vT_cold = 0.02
        n_cold = 0.35
        cx = Vector{Float64}(undef, sp.M[1])
        cy = Vector{Float64}(undef, sp.M[2])
        cz = Vector{Float64}(undef, sp.M[3])
        fill_maxwellian_1d_coeffs!(cx, sp.M[1], 0.0, vT_cold, 0.10, 0.15)
        fill_maxwellian_1d_coeffs!(cy, sp.M[2], 0.0, vT_cold, 0.0, 0.15)
        fill_maxwellian_1d_coeffs!(cz, sp.M[3], 0.0, vT_cold, 0.0, 0.15)
        C_cold = [n_cold * cx[m[1] + 1] * cy[m[2] + 1] * cz[m[3] + 1] for m in tbl.modes]

        body_cold = BodyConfig(
            ;
            R_body = 3.0, R_collar = 5.0, tau_core = 1.0e-12,
            tau_collar_species = [0.2], C_collar = [C_cold],
        )
        grid_b = HermiteGrid{2}((8, 8), ((-8.0, 8.0), (-8.0, 8.0)); P = 1, is_periodic = (false, false))
        sim_b = HermiteSimulation(grid_b; species = [sp], wpe_wce = 3.3333333333333335, body = body_cold)
        init_maxwellian!(sim_b, 1; density = 1.0, Vx = 0.21, Vy = 0.0, Vz = 0.0, vTx = 0.05, vTy = 0.05, vTz = 0.05)
        apply_body_post_step!(sim_b, body_cold, 1.0)
        st_b = sim_b.species_states[1]
        c_core = st_b.patches[1].C
        # Check the node near (0, 0) in cell (4, 4)
        idx_c = ((4 - 1) + 8 * (4 - 1)) * length(C_cold)
        for h in eachindex(C_cold)
            @test c_core[idx_c + h] ≈ C_cold[h] atol = 1.0e-10
        end

        # n_floor clamps negative/sub-floor density up to n_floor while keeping denser cells intact
        body_fl = BodyConfig(; R_body = 0.5, n_floor = 0.05)
        st_b.patches[1].C[1] = -0.1 / (0.15^3) # cell (1,1): n = -0.1 < 0.05
        n_ok_ref = 0.8 / (0.15^3)
        idx_ok = ((8 - 1) + 8 * (8 - 1)) * length(C_cold) + 1
        st_b.patches[1].C[idx_ok] = n_ok_ref
        apply_body_post_step!(sim_b, body_fl, 0.1)
        @test st_b.patches[1].C[1] ≈ 0.05 / (0.15^3) atol = 1.0e-12
        @test st_b.patches[1].C[idx_ok] ≈ n_ok_ref atol = 1.0e-12

        # 2. B0-aware :outflow preserves uniform B_tot = B_imf + spatially varying B0 at P=1 and P=2
        b_imf = (0.0, -1.0, 0.0)
        dip_x(x, y, z) = -2.0 * 400.0 * x * y / max(x * x + y * y, 2.56)^2
        dip_y(x, y, z) = 400.0 * (x * x - y * y) / max(x * x + y * y, 2.56)^2
        for P_ord in (1, 2)
            g_em = HermiteGrid{2}((6, 6), ((-36.0, -24.0), (-32.0, -20.0)); P = P_ord, is_periodic = (false, false))
            bc_em = BoundaryConfig{2}(
                ;
                x_lo = FaceBoundary(:inflow; E_ext = (0.0, 0.0, 0.21), B_ext = b_imf, shield_B0 = true),
                x_hi = FaceBoundary(:outflow),
                y_lo = FaceBoundary(:outflow),
                y_hi = FaceBoundary(:outflow),
            )
            f_em = MaxwellFields(g_em)
            init_background_B!(f_em, g_em, (x, y, z) -> (dip_x(x, y, z), dip_y(x, y, z), 0.0))
            basis_em = gll_basis(Val(P_ord), Float64)
            plo = g_em.prob_lo
            dx = AMReX.cell_sizes(AMReX.geometry(g_em, g_em.coupling_level))
            AMReX.each_fab(f_em.Bx) do mfi, vbx, bx_a
                by_a = AMReX.array4(f_em.By, mfi)
                ez_a = AMReX.array4(f_em.Ez, mfi)
                b0x_a = AMReX.array4(f_em.B0x, mfi)
                b0y_a = AMReX.array4(f_em.B0y, mfi)
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx, s in 1:(P_ord * P_ord)
                    bx_a[i, j, k, s] = b_imf[1] - b0x_a[i, j, k, s]
                    by_a[i, j, k, s] = b_imf[2] - b0y_a[i, j, k, s]
                    ez_a[i, j, k, s] = 0.21
                end
            end
            AMReX.set_val!(f_em.Jx, 0.0); AMReX.set_val!(f_em.Jy, 0.0); AMReX.set_val!(f_em.Jz, 0.0)
            fill_em_ghosts!(f_em, g_em; bc_config = bc_em)
            AMReX.each_fab(f_em.Bx) do mfi, vbx, bx_a
                by_a = AMReX.array4(f_em.By, mfi)
                b0x_a = AMReX.array4(f_em.B0x, mfi)
                b0y_a = AMReX.array4(f_em.B0y, mfi)
                rx, ry, rz = AMReX.bounds(vbx)
                k = first(rz)
                for j in ry, ay in 1:P_ord
                    sd_hi = node_index_2d(1, ay, P_ord)
                    @test bx_a[last(rx) + 1, j, k, sd_hi] + b0x_a[last(rx) + 1, j, k, sd_hi] ≈ b_imf[1] atol = 1.0e-13
                    @test by_a[last(rx) + 1, j, k, sd_hi] + b0y_a[last(rx) + 1, j, k, sd_hi] ≈ b_imf[2] atol = 1.0e-13
                end
                for i in rx, ax in 1:P_ord
                    sd_lo = node_index_2d(ax, P_ord, P_ord)
                    sd_hi = node_index_2d(ax, 1, P_ord)
                    @test bx_a[i, first(ry) - 1, k, sd_lo] + b0x_a[i, first(ry) - 1, k, sd_lo] ≈ b_imf[1] atol = 1.0e-13
                    @test by_a[i, first(ry) - 1, k, sd_lo] + b0y_a[i, first(ry) - 1, k, sd_lo] ≈ b_imf[2] atol = 1.0e-13
                    @test bx_a[i, last(ry) + 1, k, sd_hi] + b0x_a[i, last(ry) + 1, k, sd_hi] ≈ b_imf[1] atol = 1.0e-13
                    @test by_a[i, last(ry) + 1, k, sd_hi] + b0y_a[i, last(ry) + 1, k, sd_hi] ≈ b_imf[2] atol = 1.0e-13
                end
            end
            maxwell_rhs!(f_em, g_em, basis_em; flux = :upwind, bc_config = bc_em)
            AMReX.each_fab(f_em.rhs_Bx) do mfi, vbx, rbx
                rby = AMReX.array4(f_em.rhs_By, mfi)
                rez = AMReX.array4(f_em.rhs_Ez, mfi)
                rx, ry, rz = AMReX.bounds(vbx)
                if P_ord >= 2
                    @test maximum(abs, view(rbx, rx, ry, rz, :)) < 1.0e-12
                    @test maximum(abs, view(rby, rx, ry, rz, :)) < 1.0e-12
                    @test maximum(abs, view(rez, rx, ry, rz, :)) < 5.0e-3
                else
                    @test maximum(abs, view(rbx, rx, ry, rz, :)) < 2.0e-3
                    @test maximum(abs, view(rby, rx, ry, rz, :)) < 5.0e-3
                    @test maximum(abs, view(rez, rx, ry, rz, :)) < 2.0e-3
                end
            end
        end

        # 3. Modal filter_strength vs filter_strength_fields decoupling at P=2
        g_mf = HermiteGrid{2}((4, 4), ((-4.0, 4.0), (-4.0, 4.0)); P = 2, is_periodic = (false, false))
        sp_mf = HermiteSpecies(:i; q = 1.0, m = 25.0, mode_set = TotalDegreeModes(3), u = (0.0, 0.0, 0.0), alpha = (0.2, 0.2, 0.2))
        body_mf = BodyConfig(; center = (100.0, 100.0, 0.0), R_body = 0.0, R_collar = 0.0, filter_strength = 0.05, filter_strength_fields = 0.0)
        sim_mf = HermiteSimulation(g_mf; species = [sp_mf], wpe_wce = 3.0, body = body_mf)
        init_fields!(sim_mf; Ex = (x, y, z) -> 0.5 * x, By = (x, y, z) -> -1.0 + 0.2 * y)
        init_maxwellian!(sim_mf, 1; density = (x, y, z) -> 1.0 + 0.3 * x, Vx = 0.0, vTx = 0.1)
        ex_before = Float64[]
        by_before = Float64[]
        AMReX.each_fab(sim_mf.fields.Ex) do mfi, vbx, ex_a
            by_a = AMReX.array4(sim_mf.fields.By, mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            k = first(rz)
            for j in ry, i in rx, s in 1:4
                push!(ex_before, Float64(ex_a[i, j, k, s]))
                push!(by_before, Float64(by_a[i, j, k, s]))
            end
        end
        c_before = copy(sim_mf.species_states[1].patches[1].C)
        apply_body_post_step!(sim_mf, body_mf, 0.1)
        ex_after = Float64[]
        by_after = Float64[]
        AMReX.each_fab(sim_mf.fields.Ex) do mfi, vbx, ex_a
            by_a = AMReX.array4(sim_mf.fields.By, mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            k = first(rz)
            for j in ry, i in rx, s in 1:4
                push!(ex_after, Float64(ex_a[i, j, k, s]))
                push!(by_after, Float64(by_a[i, j, k, s]))
            end
        end
        @test ex_after == ex_before
        @test by_after == by_before
        c_after = sim_mf.species_states[1].patches[1].C
        @test maximum(abs, c_after .- c_before) > 1.0e-3
    end

    @testset "LocalMaxwellianCollisions Validation, Invariance, Conservation, and Decay" begin
        @test_throws ArgumentError LocalMaxwellianCollisions(-1.0)
        @test_throws ArgumentError LocalMaxwellianCollisions(NaN)
        @test_throws ArgumentError LocalMaxwellianCollisions(Inf)
        @test_throws ArgumentError LocalMaxwellianCollisions(1.0; power = -1)
        @test_throws ArgumentError LocalMaxwellianCollisions(1.0; min_mode = -1)
        @test_throws ArgumentError LocalMaxwellianCollisions(1.0; t_floor = 0.0)
        @test_throws ArgumentError LocalMaxwellianCollisions(1.0; r2_max = -1.0)
        @test_throws ArgumentError LocalMaxwellianCollisions(1.0; delta_max = 0.0)

        lm = LocalMaxwellianCollisions(4.0; power = 2, min_mode = 3)
        @test all(iszero, build_collision_rates((4, 4, 4), lm, Float64))

        for ms in (TotalDegreeModes(4), TensorProductModes((4, 4, 4)))
            g_lm = HermiteGrid{2}((4, 4), ((-4.0, 4.0), (-4.0, 4.0)); P = 2, is_periodic = (true, true))
            sp_lm = HermiteSpecies(
                :i; q = 1.0, m = 25.0, mode_set = ms,
                u = (0.12, 0.0, 0.0), alpha = (0.16, 0.16, 0.16), collisions = lm,
            )
            sim_lm = HermiteSimulation(
                g_lm; species = [sp_lm], wpe_wce = 3.0, stepper = :imex_ars222,
            )
            # Cold shifted anisotropic Maxwellian far from global (u, alpha)
            init_maxwellian!(
                sim_lm, 1;
                density = 1.25, Vx = 0.21, Vy = -0.02, Vz = 0.01,
                vTx = 0.02, vTy = 0.03, vTz = 0.025,
            )
            C_ref = copy(sim_lm.species_states[1].patches[1].C)
            apply_local_maxwellian_collisions!(sim_lm, 0.25)
            @test maximum(abs, sim_lm.species_states[1].patches[1].C .- C_ref) < 1.0e-13

            # Perturb a deg >= 3 mode by delta_c; verify moments deg <= 2 conserved and perturbation decays exponentially
            st_lm = sim_lm.species_states[1]
            C_p = st_lm.patches[1].C
            h_300 = st_lm isa SparseSpeciesState ?
                findfirst(==((3, 0, 0)), st_lm.table.modes) :
                CartesianIndex(4, 1, 1, 1, 1, 1, 1)
            @test h_300 !== nothing
            delta_c = 0.05
            if st_lm isa SparseSpeciesState
                C_p[h_300, 1, 2, 2, 1] += delta_c
            else
                C_p[4, 1, 1, 1, 2, 2, 1] += delta_c
            end

            m_mfs() = ntuple(_ -> AMReX.MultiFab(AMReX.box_array(g_lm, 0), AMReX.dist_map(g_lm, 0), 4, 0), 10)
            mfs_b = m_mfs()
            extract_hermite_moments!(mfs_b..., sim_lm.species_states, g_lm)
            vals_before = Float64[]
            for mf in mfs_b
                AMReX.each_fab(mf) do _, vbx, arr
                    rx, ry, rz = AMReX.bounds(vbx)
                    append!(vals_before, vec(Float64.(view(arr, rx, ry, rz, :))))
                end
            end

            dt_rel = 0.2
            apply_local_maxwellian_collisions!(sim_lm, dt_rel)
            d_exact = exp(-4.0 * (3.0 / 4.0)^2 * dt_rel)
            c_new = st_lm isa SparseSpeciesState ? C_p[h_300, 1, 2, 2, 1] : C_p[4, 1, 1, 1, 2, 2, 1]
            c_ref_val = st_lm isa SparseSpeciesState ? C_ref[h_300, 1, 2, 2, 1] : C_ref[4, 1, 1, 1, 2, 2, 1]
            @test c_new ≈ c_ref_val + d_exact * delta_c atol = 1.0e-13

            mfs_a = m_mfs()
            extract_hermite_moments!(mfs_a..., sim_lm.species_states, g_lm)
            vals_after = Float64[]
            for mf in mfs_a
                AMReX.each_fab(mf) do _, vbx, arr
                    rx, ry, rz = AMReX.bounds(vbx)
                    append!(vals_after, vec(Float64.(view(arr, rx, ry, rz, :))))
                end
            end
            @test vals_after ≈ vals_before atol = 1.0e-12

            # Clean step! execution under IMEX ARS(2,2,2)
            init_fields!(sim_lm; By = -1.0, Ez = 0.21)
            step!(sim_lm; dt = 0.05)
            @test sim_lm.step == 1
        end

        # L^2-convergence clamping safety test (r2 = 3.0 > 1.0 would diverge as r2^3 without clamping)
        g_hot = HermiteGrid{2}((4, 4), ((-4.0, 4.0), (-4.0, 4.0)); P = 2, is_periodic = (true, true))
        lm_hot = LocalMaxwellianCollisions(10.0; power = 2, min_mode = 3, r2_max = 0.85, delta_max = 1.5)
        sp_hot = HermiteSpecies(:e; q = -1.0, m = 1.0, mode_set = TotalDegreeModes(6), alpha = (0.3, 0.3, 0.3), collisions = lm_hot)
        sim_hot = HermiteSimulation(g_hot; species = [sp_hot], wpe_wce = 3.0, stepper = :imex_ars222)
        init_maxwellian!(sim_hot, 1; density = 1.0, Vx = 0.0, vTx = sqrt(2.0) * 0.3, vTy = sqrt(2.0) * 0.3, vTz = sqrt(2.0) * 0.3)
        C_hot = sim_hot.species_states[1].patches[1].C
        i0_hot = sim_hot.species_states[1].table.idx_000
        @test maximum(abs, C_hot) / abs(C_hot[i0_hot, 1, 1, 1, 1]) > 10.0

        m_hot() = ntuple(_ -> AMReX.MultiFab(AMReX.box_array(g_hot, 0), AMReX.dist_map(g_hot, 0), 4, 0), 10)
        mfs_hb = m_hot(); mfs_ha = m_hot()
        extract_hermite_moments!(mfs_hb..., sim_hot.species_states, g_hot)
        apply_local_maxwellian_collisions!(sim_hot, 1.0)
        tbl_hot = sim_hot.species_states[1].table
        hi_idx = [h for (h, m) in enumerate(tbl_hot.modes) if sum(m) >= 3]
        @test maximum(abs, view(C_hot, hi_idx, :, :, :, :)) / abs(C_hot[i0_hot, 1, 1, 1, 1]) < 1.0
        extract_hermite_moments!(mfs_ha..., sim_hot.species_states, g_hot)
        for m in 1:10
            vals_hb = Float64[]; vals_ha = Float64[]
            AMReX.each_fab(mfs_hb[m]) do _, vbx, arr
                rx, ry, rz = AMReX.bounds(vbx); append!(vals_hb, vec(Float64.(view(arr, rx, ry, rz, :))))
            end
            AMReX.each_fab(mfs_ha[m]) do _, vbx, arr
                rx, ry, rz = AMReX.bounds(vbx); append!(vals_ha, vec(Float64.(view(arr, rx, ry, rz, :))))
            end
            @test vals_ha ≈ vals_hb atol = 1.0e-12
        end

        # Mixed-order species (H_e = 4, H_i = 6) stepping cleanly via step!
        sp_mix_e = HermiteSpecies(:e; q = -1.0, m = 1.0, mode_set = TotalDegreeModes(4), u = (0.10, 0.0, 0.0), alpha = (0.44, 0.44, 0.44), collisions = lm)
        sp_mix_i = HermiteSpecies(:i; q = 1.0, m = 25.0, mode_set = TotalDegreeModes(6), u = (0.12, 0.0, 0.0), alpha = (0.18, 0.18, 0.18), collisions = lm)
        sim_mix = HermiteSimulation(g_hot; species = [sp_mix_e, sp_mix_i], wpe_wce = 3.33, stepper = :imex_ars222)
        init_fields!(sim_mix; By = -1.0, Ez = 0.21)
        init_maxwellian!(sim_mix, 1; density = 1.0, Vx = 0.21, vTx = 0.18)
        init_maxwellian!(sim_mix, 2; density = 1.0, Vx = 0.21, vTx = 0.02)
        step!(sim_mix; dt = 0.05)
        @test sim_mix.step == 1
        @test all(isfinite, sim_mix.species_states[1].patches[1].C)
        @test all(isfinite, sim_mix.species_states[2].patches[1].C)
    end

    @testset "BoundaryConfig :absorbing Characteristic EM Absorption" begin
        # 1. Exact equilibrium preservation with shield_B0 = true on :absorbing y faces
        g_eq = HermiteGrid{2}((6, 6), ((-36.0, -24.0), (-32.0, -20.0)); P = 2, is_periodic = (false, false))
        b_imf = (0.0, -1.0, 0.0)
        e_sw = (0.0, 0.0, 0.21)
        dip_x(x, y, z) = -2.0 * 400.0 * x * y / max(x * x + y * y, 2.56)^2
        dip_y(x, y, z) = 400.0 * (x * x - y * y) / max(x * x + y * y, 2.56)^2
        bc_abs = BoundaryConfig{2}(
            ;
            x_lo = FaceBoundary(:inflow; E_ext = e_sw, B_ext = b_imf, shield_B0 = true),
            x_hi = FaceBoundary(:outflow),
            y_lo = FaceBoundary(:absorbing; E_ext = e_sw, B_ext = b_imf, shield_B0 = true),
            y_hi = FaceBoundary(:absorbing; E_ext = e_sw, B_ext = b_imf, shield_B0 = true),
        )
        f_eq = MaxwellFields(g_eq)
        init_background_B!(f_eq, g_eq, (x, y, z) -> (dip_x(x, y, z), dip_y(x, y, z), 0.0))
        AMReX.each_fab(f_eq.Bx) do mfi, vbx, bx_a
            by_a = AMReX.array4(f_eq.By, mfi)
            ez_a = AMReX.array4(f_eq.Ez, mfi)
            b0x_a = AMReX.array4(f_eq.B0x, mfi)
            b0y_a = AMReX.array4(f_eq.B0y, mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            for k in rz, j in ry, i in rx, s in 1:4
                bx_a[i, j, k, s] = b_imf[1] - b0x_a[i, j, k, s]
                by_a[i, j, k, s] = b_imf[2] - b0y_a[i, j, k, s]
                ez_a[i, j, k, s] = e_sw[3]
            end
        end
        maxwell_rhs!(f_eq, g_eq, gll_basis(Val(2), Float64); flux = :upwind, bc_config = bc_abs)
        AMReX.each_fab(f_eq.rhs_Bx) do mfi, vbx, rbx
            rby = AMReX.array4(f_eq.rhs_By, mfi)
            rez = AMReX.array4(f_eq.rhs_Ez, mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            @test maximum(abs, view(rbx, rx, ry, rz, :)) < 1.0e-12
            @test maximum(abs, view(rby, rx, ry, rz, :)) < 1.0e-12
            @test maximum(abs, view(rez, rx, ry, rz, :)) < 5.0e-3
        end

        # 2. 1D outgoing TEM wave pulse exits :absorbing face with minimal reflection
        g_wv = HermiteGrid{1}((40,), ((0.0, 20.0),); P = 2, is_periodic = (false,))
        sp_wv = HermiteSpecies(:i; q = 1.0, m = 25.0, mode_set = TotalDegreeModes(2), alpha = (0.2, 0.2, 0.2))
        bc_wv = BoundaryConfig{1}(
            ;
            x_lo = FaceBoundary(:absorbing),
            x_hi = FaceBoundary(:absorbing),
        )
        sim_wv = HermiteSimulation(
            g_wv; species = [sp_wv], wpe_wce = 1.0, cfl = 0.25,
            stepper = :ssprk3, maxwell_flux = :upwind, bc_config = bc_wv,
        )
        init_maxwellian!(sim_wv, 1; density = 0.0)
        pulse(x, y, z) = exp(-((x - 12.0) / 1.5)^2)
        init_fields!(sim_wv; Ey = pulse, Bz = pulse)
        dt_wv = min(compute_cfl_dt(sim_wv; include_plasma_stiffness = false), 0.1)
        while sim_wv.t < 13.0 - 1.0e-12
            step!(sim_wv; dt = min(dt_wv, 13.0 - sim_wv.t))
        end
        ey_max = AMReX.norm0(sim_wv.fields.Ey, Int32(0), Int32(0))
        bz_max = AMReX.norm0(sim_wv.fields.Bz, Int32(0), Int32(0))
        @test ey_max < 0.02
        @test bz_max < 0.02
    end
end
