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
end
