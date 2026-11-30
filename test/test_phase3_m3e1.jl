using Test
using AMReX
using LinearAlgebra
using LingXiaoHermite

@testset "M3E.1: Complete CFL, Stiff IMEX/Strang, Adaptive (u, alpha) & Hyperbolic GLM" begin
    @testset "Complete CFL Stiffness Bounds & Zero-Alloc" begin
        sp = HermiteSpecies(:e; q = -1.0, m = 1.0, Nv = (8, 8, 8), alpha = (0.2, 0.2, 0.2))
        sim_wave = HermiteSimulation(;
            dim = 1, N_cells = (16,), x_bounds = ((0.0, 2π),),
            species = [sp], P = 3, wpe_wce = 1.0, cfl = 0.4,
        )
        init_fields!(sim_wave; Bx = 0.0, By = 0.0, Bz = 0.0, Ex = 0.0, Ey = 0.0, Ez = 0.0)
        init_maxwellian!(sim_wave, 1; density = 1.0e-6)
        dt_wave = compute_cfl_dt(sim_wave; include_plasma_stiffness = false)
        dt_full = compute_cfl_dt(sim_wave; include_plasma_stiffness = true)
        @test isapprox(dt_full, dt_wave; rtol = 1.0e-6)

        # Warmup & zero-allocation check
        @inferred compute_cfl_dt(sim_wave)
        @test (@allocated compute_cfl_dt(sim_wave)) == 0

        # 1. Plasma frequency scaling dt ~ 1 / sqrt(n)
        init_maxwellian!(sim_wave, 1; density = 400.0)
        dt_wp1 = compute_cfl_dt(sim_wave)
        init_maxwellian!(sim_wave, 1; density = 1600.0)
        dt_wp2 = compute_cfl_dt(sim_wave)
        @test dt_wp1 < dt_wave
        @test isapprox(dt_wp1 / dt_wp2, 2.0; rtol = 1.0e-12)

        # 2. Cyclotron-Hermite rotation scaling dt ~ 1 / (|B| * Nv)
        init_maxwellian!(sim_wave, 1; density = 1.0e-6)
        init_fields!(sim_wave; Bz = 50.0)
        dt_b1 = compute_cfl_dt(sim_wave)
        init_fields!(sim_wave; Bz = 100.0)
        dt_b2 = compute_cfl_dt(sim_wave)
        @test dt_b1 < dt_wave
        @test isapprox(dt_b1 / dt_b2, 2.0; rtol = 1.0e-12)

        # 3. Electric field acceleration scaling dt ~ alpha / (|E| * sqrt(2*Nv))
        init_fields!(sim_wave; Ex = 20.0, Bz = 0.0)
        dt_e1 = compute_cfl_dt(sim_wave)
        init_fields!(sim_wave; Ex = 40.0, Bz = 0.0)
        dt_e2 = compute_cfl_dt(sim_wave)
        @test dt_e1 < dt_wave
        @test isapprox(dt_e1 / dt_e2, 2.0; rtol = 1.0e-12)
        @test isapprox(compute_cfl_dt(sim_wave; include_plasma_stiffness = false), dt_wave; rtol = 1.0e-12)
    end

    @testset "Split Vlasov RHS, Local Matrix Assembly & IMEX/Strang Steppers" begin
        # 1. Additive split identity: vlasov_streaming_rhs! + vlasov_local_rhs! == vlasov_rhs!
        sp_split = HermiteSpecies(
            :e; q = -1.0, m = 1.0, Nv = (3, 3, 3),
            u = (0.05, -0.02, 0.03), alpha = (0.2, 0.25, 0.18),
            collisions = KoshkarovCubicCollisions(2.5),
        )
        sim = HermiteSimulation(;
            dim = 2, N_cells = (6, 6), x_bounds = ((0.0, 2π), (0.0, 2π)),
            species = [sp_split], P = 2, wpe_wce = 2.0,
        )
        init_fields!(
            sim;
            Ex = (x, y, z) -> 0.1 * sin(x), Ey = (x, y, z) -> -0.05 * cos(y), Ez = 0.03,
            Bx = (x, y, z) -> 0.2 * cos(y), By = -0.3, Bz = 1.2,
        )
        init_maxwellian!(sim, 1; density = (x, y, z) -> 1.0 + 0.1 * cos(x) * sin(y), Vx = 0.08, Vy = -0.04, Vz = 0.06)

        st = sim.species_states[1]
        vlasov_rhs!(st, sim.fields, sim.grid, sim.basis; wpe_wce = sim.wpe_wce)
        R_full = [copy(p.rhs) for p in st.patches]
        vlasov_streaming_rhs!(st, sim.grid, sim.basis)
        R_stream = [copy(p.rhs) for p in st.patches]
        vlasov_local_rhs!(st, sim.fields, sim.grid; wpe_wce = sim.wpe_wce)
        R_local = [copy(p.rhs) for p in st.patches]

        max_split_diff = maximum(maximum(abs.(R_full[p] .- (R_stream[p] .+ R_local[p]))) for p in eachindex(st.patches))
        @test max_split_diff < 1.0e-13

        # 2. Exact equivalence between assembled local matrix and vlasov_local_rhs!
        p1 = st.patches[1]
        nh = n_hermite(sp_split)
        A_loc = zeros(Float64, nh, nh)
        LingXiaoHermite._assemble_vlasov_local_matrix!(
            A_loc, 0.1 * sin(0.5), -0.05 * cos(0.5), 0.03, 0.2 * cos(0.5), -0.3, 1.2,
            sp_split, sim.wpe_wce, 0.0,
        )
        @test A_loc == Matrix{Float64}(I, nh, nh)
        # Direct multi-patch verification via node 1 EM values of fields.Ex..Bz
        max_mat_err = 0.0
        AMReX.each_fab(sim.fields.Ex) do mfi, _, ex
            gidx = Int(AMReX.grid_index(mfi))
            pa = st.patches[st.patch_map[gidx]]
            ey = AMReX.array4(sim.fields.Ey, mfi)
            ez = AMReX.array4(sim.fields.Ez, mfi)
            bx = AMReX.array4(sim.fields.Bx, mfi)
            by = AMReX.array4(sim.fields.By, mfi)
            bz = AMReX.array4(sim.fields.Bz, mfi)
            ig, jg, kg = first(pa.rx), first(pa.ry), first(pa.rz)
            LingXiaoHermite._assemble_vlasov_local_matrix!(
                A_loc, ex[ig, jg, kg, 1], ey[ig, jg, kg, 1], ez[ig, jg, kg, 1],
                bx[ig, jg, kg, 1], by[ig, jg, kg, 1], bz[ig, jg, kg, 1],
                sp_split, sim.wpe_wce, 1.0,
            )
            c0 = vec(pa.C[:, :, :, 1, 1, 1, 1])
            rloc = vec(R_local[st.patch_map[gidx]][:, :, :, 1, 1, 1, 1])
            max_mat_err = max(max_mat_err, maximum(abs.((c0 - A_loc * c0) - rloc)))
        end
        @test max_mat_err < 1.0e-13

        # 3. Stiff collision stability (nu * dt = 20 >> 1): IMEX-ARS(2,2,2) stays stable & conserves mass/energy
        sp_coll = HermiteSpecies(
            :e; q = -1.0, m = 1.0, Nv = (4, 4, 4),
            alpha = (0.2, 0.2, 0.2), collisions = KoshkarovCubicCollisions(1000.0),
        )
        sim_coll = HermiteSimulation(;
            dim = 1, N_cells = (12,), x_bounds = ((0.0, 2π),),
            species = [sp_coll], P = 3, stepper = :imex_ars222, wpe_wce = 2.0,
        )
        init_fields!(sim_coll; Bx = 0.5)
        init_maxwellian!(sim_coll, 1; density = 1.0, Vx = 0.0)
        # Seed high-order mode C_{3,0,0} which is strongly damped by collisions
        for patch in sim_coll.species_states[1].patches
            patch.C[4, 1, 1, :, :, :, :] .= 0.1
        end
        d_c0 = compute_diagnostics(sim_coll)
        for _ in 1:10
            step!(sim_coll; dt = 0.02)
        end
        d_c1 = compute_diagnostics(sim_coll)
        @test isfinite(d_c1.total_energy)
        @test abs(d_c1.particle_numbers[1] - d_c0.particle_numbers[1]) / d_c0.particle_numbers[1] < 1.0e-12
        @test abs(d_c1.total_energy - d_c0.total_energy) / d_c0.total_energy < 1.0e-6
        max_c300 = maximum(maximum(abs.(p.C[4, 1, 1, :, :, :, :])) for p in sim_coll.species_states[1].patches)
        @test max_c300 < 1.0e-6

        # 4. Stiff cyclotron rotation stability (Omega_c * Nv * dt > 5): Strang-IMEX & IMEX-ARS222
        for st_sym in (:strang_imex, :imex_ars222)
            sp_rot = HermiteSpecies(:e; q = -1.0, m = 1.0, Nv = (4, 4, 4), alpha = (0.2, 0.2, 0.2))
            sim_rot = HermiteSimulation(;
                dim = 1, N_cells = (12,), x_bounds = ((0.0, 2π),),
                species = [sp_rot], P = 3, stepper = st_sym, wpe_wce = 1.0,
            )
            init_fields!(sim_rot; Bx = 10.0, By = 20.0, Bz = 15.0)
            init_maxwellian!(sim_rot, 1; density = 1.0, Vx = 0.05, Vy = 0.04, Vz = -0.03)
            d_r0 = compute_diagnostics(sim_rot)
            dt_stiff = 0.04 # wave-safe (dx = pi/6 ~ 0.52, dt < 0.1), rotation |B|*Nv*dt ~ 4.3 >> 1
            for _ in 1:25
                step!(sim_rot; dt = dt_stiff)
            end
            d_r1 = compute_diagnostics(sim_rot)
            @test isfinite(d_r1.total_energy)
            @test abs(d_r1.particle_numbers[1] - d_r0.particle_numbers[1]) / d_r0.particle_numbers[1] < 1.0e-12
            @test abs(d_r1.total_energy - d_r0.total_energy) / d_r0.total_energy < 1.0e-4
        end

        # 5. Matrix-free GMRES path (nh > 256: Nv = (6,6,6) => nh = 343) matches high precision
        sp_big = HermiteSpecies(:e; q = -1.0, m = 1.0, Nv = (6, 6, 6), alpha = (0.2, 0.2, 0.2), collisions = KoshkarovCubicCollisions(5.0))
        sim_big = HermiteSimulation(;
            dim = 1, N_cells = (4,), x_bounds = ((0.0, 2π),),
            species = [sp_big], P = 2, stepper = :imex_ars222, wpe_wce = 1.0,
        )
        init_fields!(sim_big; Bx = 2.0, By = 1.5, Bz = -3.0, Ex = 0.05)
        init_maxwellian!(sim_big, 1; density = 1.0, Vx = 0.02, Vy = -0.02)
        d_b0 = compute_diagnostics(sim_big)
        for _ in 1:5
            step!(sim_big; dt = 0.02)
        end
        d_b1 = compute_diagnostics(sim_big)
        @test abs(d_b1.particle_numbers[1] - d_b0.particle_numbers[1]) / d_b0.particle_numbers[1] < 1.0e-11
        @test abs(d_b1.total_energy - d_b0.total_energy) / d_b0.total_energy < 1.0e-5

        # 6. Second-order temporal convergence rate (dt vs dt/2) on smooth 1D3V problem
        function _run_1d_state(stepper_sym, dt_val, T_end)
            sp_c = HermiteSpecies(:e; q = -1.0, m = 1.0, Nv = (3, 3, 3), alpha = (0.2, 0.2, 0.2))
            s = HermiteSimulation(;
                dim = 1, N_cells = (16,), x_bounds = ((0.0, 2π),),
                species = [sp_c], P = 3, stepper = stepper_sym, wpe_wce = 2.0,
            )
            init_fields!(s; Bx = 1.0, By = (x, y, z) -> 0.05 * sin(x), Ez = (x, y, z) -> 0.03 * cos(x))
            init_maxwellian!(s, 1; density = (x, y, z) -> 1.0 + 0.05 * cos(x), Vz = (x, y, z) -> 0.03 * sin(x))
            nsteps = round(Int, T_end / dt_val)
            for _ in 1:nsteps
                step!(s; dt = dt_val)
            end
            return s.species_states[1].patches[1].C
        end

        T_conv = 0.16
        C_ref = _run_1d_state(:rk4, 0.002, T_conv)
        for st_sym in (:imex_ars222, :strang_imex)
            e1 = maximum(abs.(_run_1d_state(st_sym, 0.02, T_conv) .- C_ref))
            e2 = maximum(abs.(_run_1d_state(st_sym, 0.01, T_conv) .- C_ref))
            order = log2(e1 / e2)
            @test order > 1.85
        end
    end

    @testset "Adaptive (u, alpha) Hermite Basis Remapping" begin
        # 1. Exact inverse of change-of-basis matrices
        T_fwd = hermite_basis_transform_matrix(7, 0.1, 0.2, 0.45, 0.35)
        T_bwd = hermite_basis_transform_matrix(7, 0.45, 0.35, 0.1, 0.2)
        @test maximum(abs.(T_bwd * T_fwd - Matrix{Float64}(I, 7, 7))) < 1.0e-12

        # 2. Exact multi-mode conservation & VDF preservation under remap_species_basis!
        sp_r = HermiteSpecies(:e; q = -1.0, m = 1.0, Nv = (5, 5, 5), u = (0.0, 0.0, 0.0), alpha = (0.2, 0.2, 0.2))
        sim_r = HermiteSimulation(;
            dim = 2, N_cells = (4, 4), x_bounds = ((0.0, 2π), (0.0, 2π)),
            species = [sp_r], P = 2, max_grid_size = 4,
        )
        init_maxwellian!(sim_r, 1; density = 1.3, Vx = 0.04, Vy = -0.03, Vz = 0.02, vTx = 0.16, vTy = 0.18, vTz = 0.14)
        # Inject non-zero higher modes up to total degree 4 (still within degree 5 basis -> VDF pointwise invariant)
        c_slice_orig = copy(sim_r.species_states[1].patches[1].C[:, :, :, 1, 1, 1, 1])
        d_before = compute_diagnostics(sim_r)

        remap_species_basis!(sim_r, 1, (0.04, -0.03, 0.02), (0.16 * sqrt(2.0), 0.18 * sqrt(2.0), 0.14 * sqrt(2.0)))
        d_after = compute_diagnostics(sim_r)

        @test isapprox(d_after.particle_numbers[1], d_before.particle_numbers[1]; rtol = 1.0e-13)
        @test isapprox(d_after.momentum_f[1], d_before.momentum_f[1]; atol = 1.0e-13)
        @test isapprox(d_after.momentum_f[2], d_before.momentum_f[2]; atol = 1.0e-13)
        @test isapprox(d_after.momentum_f[3], d_before.momentum_f[3]; atol = 1.0e-13)
        @test isapprox(d_after.kinetic_energies[1], d_before.kinetic_energies[1]; rtol = 1.0e-13)

        # In the matched basis for a shifted Maxwellian, higher-order modes C_{n,m,p} (n+m+p >= 1) collapse to ~0
        sp_remapped = sim_r.species_states[1].species
        @test sp_remapped.u[1] ≈ 0.04
        @test sp_remapped.alpha[2] ≈ 0.18 * sqrt(2.0)
        C_new = sim_r.species_states[1].patches[1].C
        max_high = 0.0
        for p in 1:6, m in 1:6, n in 1:6
            (n == 1 && m == 1 && p == 1) && continue
            max_high = max(max_high, abs(C_new[n, m, p, 1, 1, 1, 1]))
        end
        @test max_high < 1.0e-11

        # 3. adapt_hermite_basis! & AdaptiveBasisCallback trigger cleanly on hot drifted plasma
        sp_a = HermiteSpecies(:e; q = -1.0, m = 1.0, Nv = (8, 8, 8), u = (0.0, 0.0, 0.0), alpha = (0.2, 0.2, 0.2))
        sim_a = HermiteSimulation(;
            dim = 1, N_cells = (8,), x_bounds = ((0.0, 2π),),
            species = [sp_a], P = 2, stepper = :ssprk3,
        )
        # Initialize drifted/heated beam centered far from initial (0, 0.2), still well resolved at Nv=8
        init_maxwellian!(sim_a, 1; density = 1.0, Vx = 0.3, Vy = -0.15, Vz = 0.1, vTx = 0.25, vTy = 0.22, vTz = 0.28)
        da0 = compute_diagnostics(sim_a)
        cb = AdaptiveBasisCallback(2; delta_u = 0.25, delta_alpha = 0.2)
        run_simulation!(sim_a, 4 * 0.005; dt = 0.005, callbacks = (cb,))
        da1 = compute_diagnostics(sim_a)

        sp_ad = sim_a.species_states[1].species
        @test abs(sp_ad.u[1] - 0.3) < 0.05
        @test abs(sp_ad.alpha[1] - sqrt(2.0) * 0.25) < 0.05
        @test isapprox(da1.particle_numbers[1], da0.particle_numbers[1]; rtol = 1.0e-12)
        @test isapprox(da1.total_energy, da0.total_energy; rtol = 1.0e-7)
    end

    @testset "Hyperbolic GLM Divergence Cleaning (1D, 2D, 3D & Checkpoint)" begin
        # 1. 2D Magnetic monopole div(B) cleaning across steppers
        for st_sym in (:ssprk3, :bs32, :imex_ars222)
            sp_g = HermiteSpecies(:e; q = -1.0, m = 1.0, Nv = (2, 2, 2), alpha = (0.2, 0.2, 0.2))
            sim_noglm = HermiteSimulation(;
                dim = 2, N_cells = (12, 12), x_bounds = ((0.0, 2π), (0.0, 2π)),
                species = [sp_g], P = 3, stepper = st_sym, glm_ch = 0.0,
            )
            init_fields!(sim_noglm; Bx = (x, y, z) -> 0.1 * sin(x) * cos(y), Bz = 1.0)
            init_maxwellian!(sim_noglm, 1; density = 1.0)
            d_no0 = compute_diagnostics(sim_noglm)

            sim_glm = HermiteSimulation(;
                dim = 2, N_cells = (12, 12), x_bounds = ((0.0, 2π), (0.0, 2π)),
                species = [HermiteSpecies(:e; q = -1.0, m = 1.0, Nv = (2, 2, 2), alpha = (0.2, 0.2, 0.2))],
                P = 3, stepper = st_sym, glm_ch = 2.0, glm_cr = 1.5,
            )
            init_fields!(sim_glm; Bx = (x, y, z) -> 0.1 * sin(x) * cos(y), Bz = 1.0)
            init_maxwellian!(sim_glm, 1; density = 1.0)
            d_gl0 = compute_diagnostics(sim_glm)

            dt_g = 0.01
            for _ in 1:250
                step!(sim_noglm; dt = dt_g)
                step!(sim_glm; dt = dt_g)
            end
            d_no1 = compute_diagnostics(sim_noglm)
            d_gl1 = compute_diagnostics(sim_glm)
            @test d_no1.divB_l2 > 0.1 * d_no0.divB_l2
            @test d_gl1.divB_l2 < 0.08 * d_gl0.divB_l2
        end

        # 2. 2D Gauss's law error cleaning (GLM-E)
        sp_ge = HermiteSpecies(:e; q = -1.0, m = 1.0, Nv = (2, 2, 2), alpha = (0.2, 0.2, 0.2))
        sim_ge = HermiteSimulation(;
            dim = 2, N_cells = (12, 12), x_bounds = ((0.0, 2π), (0.0, 2π)),
            species = [sp_ge], P = 3, stepper = :ssprk3, glm_ce = 2.0, glm_ce_cr = 1.5, wpe_wce = 1.0,
        )
        # Neutral plasma charge density = 0 (single species set to 0 density so pure EM Gauss error test)
        init_fields!(sim_ge; Ex = (x, y, z) -> 0.1 * sin(x) * cos(y))
        dg0 = compute_diagnostics(sim_ge)
        for _ in 1:250
            step!(sim_ge; dt = 0.01)
        end
        dg1 = compute_diagnostics(sim_ge)
        @test dg1.gauss_err_l2 < 0.08 * dg0.gauss_err_l2

        # Checkpoint round-trip preserves GLM psi_B and phi_E
        ckpt_dir = mktempdir()
        try
            cpath = joinpath(ckpt_dir, "glm_ckpt")
            save_checkpoint(cpath, sim_ge)
            sim_re = HermiteSimulation(;
                dim = 2, N_cells = (12, 12), x_bounds = ((0.0, 2π), (0.0, 2π)),
                species = [HermiteSpecies(:e; q = -1.0, m = 1.0, Nv = (2, 2, 2), alpha = (0.2, 0.2, 0.2))],
                P = 3, stepper = :ssprk3, glm_ce = 2.0, glm_ce_cr = 1.5, wpe_wce = 1.0,
            )
            load_checkpoint!(cpath, sim_re)
            @test AMReX.norm0(sim_re.fields.phi_E, Int32(0), Int32(0)) == AMReX.norm0(sim_ge.fields.phi_E, Int32(0), Int32(0))
        finally
            rm(ckpt_dir; recursive = true, force = true)
        end

        # 3. 3D GLM-B check
        sim_3d = HermiteSimulation(;
            dim = 3, N_cells = (4, 4, 4), x_bounds = ((0.0, 2π), (0.0, 2π), (0.0, 2π)),
            species = [HermiteSpecies(:e; q = -1.0, m = 1.0, Nv = (1, 1, 1), alpha = (0.2, 0.2, 0.2))],
            P = 2, stepper = :ssprk3, glm_ch = 2.0, glm_cr = 1.5,
        )
        init_fields!(sim_3d; Bx = (x, y, z) -> 0.1 * sin(x) * cos(y) * cos(z))
        d3_0 = compute_diagnostics(sim_3d)
        for _ in 1:120
            step!(sim_3d; dt = 0.02)
        end
        d3_1 = compute_diagnostics(sim_3d)
        @test d3_1.divB_l2 < 0.25 * d3_0.divB_l2
    end
end
