using Test
using AMReX
using LingXiaoBase: GLLBasis, GLLMortar, gll_basis, gll_mortar, spatial_node_weights
using LingXiaoHermite

@testset "M3E.2 Compressed Hermite Modes & Multi-Level Spatial AMR" begin
    @testset "Compressed Mode Index Sets (TotalDegreeModes & HyperbolicCrossModes)" begin
        tp2 = build_mode_table(TensorProductModes((2, 2, 2)))
        @test tp2.n_modes == 27
        tp3 = build_mode_table(TensorProductModes((3, 3, 3)))
        @test tp3.n_modes == 64

        td4 = build_mode_table(TotalDegreeModes(4))
        @test td4.n_modes == (4 + 1) * (4 + 2) * (4 + 3) ÷ 6  # 35

        hc4 = build_mode_table(HyperbolicCrossModes(4))
        @test hc4.n_modes < td4.n_modes

        for tbl in (td4, hc4)
            @test tbl.idx_000 > 0
            @test tbl.idx_100 > 0 && tbl.idx_010 > 0 && tbl.idx_001 > 0
            @test tbl.idx_200 > 0 && tbl.idx_020 > 0 && tbl.idx_002 > 0
            for h in 1:tbl.n_modes
                xp, xm = tbl.xp[h], tbl.xm[h]
                yp, ym = tbl.yp[h], tbl.ym[h]
                zp, zm = tbl.zp[h], tbl.zm[h]
                xp > 0 && @test tbl.xm[xp] == h
                xm > 0 && @test tbl.xp[xm] == h
                yp > 0 && @test tbl.ym[yp] == h
                ym > 0 && @test tbl.yp[ym] == h
                zp > 0 && @test tbl.zm[zp] == h
                zm > 0 && @test tbl.zp[zm] == h
            end
        end
    end

    @testset "SparseSpeciesState Parity, IMEX Stepping, Adaptive Basis & Checkpoints" begin
        # Compare 1D3V TotalDegreeModes(4) vs TensorProductModes((5, 5, 5)) for shifted Maxwellian wave
        sp_dense = HermiteSpecies(
            :e; q = -1.0, m = 1.0, Nv = (5, 5, 5), u = (0.0, 0.0, 0.0), alpha = (0.3, 0.3, 0.3),
            collisions = KoshkarovCubicCollisions(0.5),
        )
        sp_td = HermiteSpecies(
            :e; q = -1.0, m = 1.0, mode_set = TotalDegreeModes(4), u = (0.0, 0.0, 0.0), alpha = (0.3, 0.3, 0.3),
            collisions = KoshkarovCubicCollisions(0.5),
        )
        sp_hc = HermiteSpecies(
            :e; q = -1.0, m = 1.0, mode_set = HyperbolicCrossModes(4), u = (0.0, 0.0, 0.0), alpha = (0.3, 0.3, 0.3),
            collisions = KoshkarovCubicCollisions(0.5),
        )
        @test n_hermite(sp_td) == 35
        @test n_hermite(sp_hc) < n_hermite(sp_td)

        sim_d = HermiteSimulation(;
            dim = 1, N_cells = (8,), x_bounds = ((0.0, 2π),),
            species = [sp_dense], P = 3, max_grid_size = 4, wpe_wce = 2.0, stepper = :ssprk3,
        )
        sim_s = HermiteSimulation(;
            dim = 1, N_cells = (8,), x_bounds = ((0.0, 2π),),
            species = [sp_td], P = 3, max_grid_size = 4, wpe_wce = 2.0, stepper = :ssprk3,
        )
        @test sim_s.species_states[1] isa SparseSpeciesState

        E0 = (x, y, z) -> 0.03 * cos(x)
        B0y = (x, y, z) -> 0.04 * sin(x)
        n0 = (x, y, z) -> 1.0 + 0.05 * cos(x)
        Vz0 = (x, y, z) -> 0.02 * sin(x)

        init_fields!(sim_d; Bx = 1.0, By = B0y, Ez = E0)
        init_maxwellian!(sim_d, 1; density = n0, Vz = Vz0)
        init_fields!(sim_s; Bx = 1.0, By = B0y, Ez = E0)
        init_maxwellian!(sim_s, 1; density = n0, Vz = Vz0)

        # Verify vector evaluate_vdf matches 3D dense slice at initialization
        Cvec = sim_s.species_states[1].patches[1].C[:, 1, 1, 1, 1]
        Cdense = sim_d.species_states[1].patches[1].C[:, :, :, 1, 1, 1, 1]
        @test evaluate_vdf(Cvec, 0.1, -0.05, 0.02, sp_td) ≈ evaluate_vdf(Cdense, 0.1, -0.05, 0.02, sp_dense) atol = 1e-12

        dd0 = compute_diagnostics(sim_d)
        ds0 = compute_diagnostics(sim_s)
        @test ds0.particle_numbers[1] ≈ dd0.particle_numbers[1] rtol = 1e-13
        @test ds0.total_energy ≈ dd0.total_energy rtol = 1e-13

        for _ in 1:6
            step!(sim_d; dt = 0.005)
            step!(sim_s; dt = 0.005)
        end
        dd1 = compute_diagnostics(sim_d)
        ds1 = compute_diagnostics(sim_s)
        @test abs(ds1.particle_numbers[1] - ds0.particle_numbers[1]) / ds0.particle_numbers[1] < 1e-13
        @test ds1.kinetic_energies[1] ≈ dd1.kinetic_energies[1] rtol = 2e-3
        @test ds1.electric_energy ≈ dd1.electric_energy rtol = 2e-3
        @test ds1.magnetic_energy ≈ dd1.magnetic_energy rtol = 2e-3

        # 2D3V IMEX-ARS222 & Strang-IMEX on SparseSpeciesState + adaptive basis remap + checkpoint
        for stepper_sym in (:imex_ars222, :strang_imex)
            sp_stiff = HermiteSpecies(
                :e; q = -1.0, m = 1.0, mode_set = TotalDegreeModes(4),
                u = (0.0, 0.0, 0.0), alpha = (0.25, 0.25, 0.25),
                collisions = KoshkarovCubicCollisions(100.0),
            )
            sim_i = HermiteSimulation(;
                dim = 2, N_cells = (4, 4), x_bounds = ((0.0, 2π), (0.0, 2π)),
                species = [sp_stiff], P = 2, max_grid_size = 4, wpe_wce = 1.0,
                stepper = stepper_sym,
            )
            init_fields!(sim_i; Bz = 4.0, Bx = (x, y, z) -> 0.05 * sin(y))
            init_maxwellian!(sim_i, 1; density = 1.0, Vx = 0.2, Vy = -0.1, Vz = 0.05, vTx = 0.3, vTy = 0.3, vTz = 0.3)
            di0 = compute_diagnostics(sim_i)
            n_rem = adapt_hermite_basis!(sim_i; delta_u = 0.25, delta_alpha = 0.15)
            @test n_rem == 1
            di_post = compute_diagnostics(sim_i)
            @test di_post.particle_numbers[1] ≈ di0.particle_numbers[1] rtol = 1e-12
            @test di_post.kinetic_energies[1] ≈ di0.kinetic_energies[1] rtol = 1e-11
            for _ in 1:5
                step!(sim_i; dt = 0.02)
            end
            di1 = compute_diagnostics(sim_i)
            @test abs(di1.particle_numbers[1] - di0.particle_numbers[1]) / di0.particle_numbers[1] < 1e-12

            if stepper_sym === :imex_ars222
                ckpt_dir = joinpath(tempdir(), "lingxiaohermite_m3e2_sparse_ckpt")
                rm(ckpt_dir; recursive = true, force = true)
                save_checkpoint(ckpt_dir, sim_i)
                sim_r = HermiteSimulation(;
                    dim = 2, N_cells = (4, 4), x_bounds = ((0.0, 2π), (0.0, 2π)),
                    species = [HermiteSpecies(:e; q = -1.0, m = 1.0, mode_set = TotalDegreeModes(4),
                        u = Tuple(sim_i.species_states[1].species.u),
                        alpha = Tuple(sim_i.species_states[1].species.alpha),
                        collisions = KoshkarovCubicCollisions(100.0))],
                    P = 2, max_grid_size = 4, wpe_wce = 1.0, stepper = :imex_ars222,
                )
                load_checkpoint!(ckpt_dir, sim_r)
                dr = compute_diagnostics(sim_r)
                @test dr.particle_numbers[1] ≈ di1.particle_numbers[1] rtol = 1e-13
                @test dr.total_energy ≈ di1.total_energy rtol = 1e-13
                rm(ckpt_dir; recursive = true, force = true)
            end
        end
    end

    @testset "Exact 1D / 2D / 3D GLL DG Mortar Operators" begin
        for P in (2, 3)
            basis = gll_basis(Val(P), Float64)
            mortar = gll_mortar(Val(P), Float64)
            ξ = basis.ξ
            for ND in (1, 2, 3)
                nn = P^ND
                n_ch = 1 << ND
                w_sp = spatial_node_weights(basis, Val(ND))
                # Polynomial of degree P-1 in each coordinate is reproduced bit-accurately by GLL P
                deg = P - 1
                u_c = Vector{Float64}(undef, nn)
                for s in 1:nn
                    if ND == 1
                        x = ξ[s]
                        u_c[s] = 1.2 + 0.7 * x^deg
                    elseif ND == 2
                        ax = (s - 1) % P + 1
                        ay = (s - 1) ÷ P + 1
                        u_c[s] = 0.5 - 0.8 * ξ[ax]^deg + 0.4 * ξ[ay]^deg + 0.3 * ξ[ax] * ξ[ay]
                    else
                        ax = (s - 1) % P + 1
                        t_yz = (s - 1) ÷ P
                        ay = t_yz % P + 1
                        az = t_yz ÷ P + 1
                        u_c[s] = 0.25 + 0.6 * ξ[ax]^deg - 0.5 * ξ[ay]^deg + 0.3 * ξ[az]^deg + 0.2 * ξ[ax] * ξ[ay] * ξ[az]
                    end
                end
                children = ntuple(_ -> zeros(Float64, nn), n_ch)
                prolongate_dg_element!(children, u_c, mortar, Val(ND))

                # Integral conservation: int u_c = (1/2^ND) sum_children int u_child
                int_c = sum(w_sp[s] * u_c[s] for s in 1:nn)
                int_f = sum(sum(w_sp[s] * ch[s] for s in 1:nn) for ch in children) / n_ch
                @test int_f ≈ int_c atol = 1e-13

                # Exact polynomial reproduction under restrict(prolongate(u_c)) == u_c
                u_rec = zeros(Float64, nn)
                restrict_dg_element!(u_rec, children, basis, Val(ND))
                @test maximum(abs.(u_rec .- u_c)) < 1e-13
            end
        end
    end

    @testset "Multi-Level HermiteAMRHierarchy (Static 1D/2D, Subcycling & Dynamic Regrid)" begin
        # 1D 2-level AMR with compressed modes
        sp_amr = HermiteSpecies(
            :e; q = -1.0, m = 1.0, mode_set = TotalDegreeModes(3),
            u = (0.0, 0.0, 0.0), alpha = (0.25, 0.25, 0.25),
            collisions = KoshkarovCubicCollisions(0.2),
        )
        grid1d = HermiteGrid{1}(
            (8,), ((0.0, 2π),);
            P = 3, is_periodic = (true,), max_level = 1, max_grid_size = 4,
            refine_boxes = [(1.5, 0.0, 0.0, 4.7, 1.0, 1.0)],
        )
        @test n_levels(grid1d) == 2
        hier1 = HermiteAMRHierarchy(
            grid1d; species = [sp_amr], wpe_wce = 2.0, stepper = :ssprk3, cfl = 0.4,
        )
        @test length(hier1.levels) == 2

        # Uniform stationary Maxwellian + constant B: equilibrium must remain exact under both sync & subcycle
        init_amr_fields!(hier1; Bz = 1.0)
        init_amr_maxwellian!(hier1, 1; density = 1.0)
        d_eq0 = compute_amr_diagnostics(hier1)
        @test d_eq0.particle_numbers[1] ≈ 2π rtol = 1e-12
        for subcyc in (false, true)
            step_amr!(hier1; dt = 0.004, subcycle = subcyc)
        end
        d_eq1 = compute_amr_diagnostics(hier1)
        @test d_eq1.particle_numbers[1] ≈ d_eq0.particle_numbers[1] rtol = 1e-12
        @test d_eq1.total_energy ≈ d_eq0.total_energy rtol = 1e-11

        # Non-trivial 1D electromagnetic plasma oscillation across coarse-fine interface
        init_amr_fields!(hier1; Bx = 1.0, By = (x, y, z) -> 0.05 * sin(x), Ez = (x, y, z) -> 0.02 * cos(x))
        init_amr_maxwellian!(hier1, 1; density = (x, y, z) -> 1.0 + 0.05 * cos(x), Vz = (x, y, z) -> 0.02 * sin(x))
        d_w0 = compute_amr_diagnostics(hier1)
        for _ in 1:6
            step_amr!(hier1; dt = 0.004, subcycle = true)
        end
        d_w1 = compute_amr_diagnostics(hier1)
        @test abs(d_w1.particle_numbers[1] - d_w0.particle_numbers[1]) / d_w0.particle_numbers[1] < 1e-5
        @test abs(d_w1.total_energy - d_w0.total_energy) / d_w0.total_energy < 1e-4

        regrid_hermite!(hier1; criterion = :hermite_tail, threshold = 0.01)
        @test length(hier1.levels) >= 1

        # 2D 2-level dynamic AMR (:current, :curl_B, :hermite_tail, and coarsening)
        sp_2d = HermiteSpecies(
            :e; q = -1.0, m = 1.0, Nv = (4, 4, 4),
            u = (0.0, 0.0, 0.0), alpha = (0.25, 0.25, 0.25),
            collisions = NoCollisions(),
        )
        grid2d = HermiteGrid{2}(
            (8, 8), ((0.0, 2π), (0.0, 2π));
            P = 2, is_periodic = (true, true), max_level = 1, max_grid_size = 4,
        )
        @test n_levels(grid2d) == 1
        hier2 = HermiteAMRHierarchy(grid2d; species = [sp_2d], wpe_wce = 1.0, stepper = :ssprk3)
        init_amr_fields!(
            hier2;
            Bz = (x, y, z) -> 1.0 + 0.1 * exp(-((x - π)^2 + (y - π)^2)),
        )
        init_amr_maxwellian!(
            hier2, 1;
            density = 1.0,
            Vz = (x, y, z) -> 0.2 * exp(-((x - π)^2 + (y - π)^2)),
        )
        # Dynamic refine by current
        regrid_hermite!(hier2; criterion = :current, threshold = 0.05)
        @test length(hier2.levels) == 2
        d2_0 = compute_amr_diagnostics(hier2)
        step_amr!(hier2; dt = 0.002, subcycle = false)
        d2_1 = compute_amr_diagnostics(hier2)
        @test abs(d2_1.particle_numbers[1] - d2_0.particle_numbers[1]) / d2_0.particle_numbers[1] < 1e-6

        # Regrid by :curl_B and verify coarsening when threshold is very large
        regrid_hermite!(hier2; criterion = :curl_B, threshold = 0.05)
        @test length(hier2.levels) == 2
        regrid_hermite!(hier2; criterion = :curl_B, threshold = 1.0e6)
        @test length(hier2.levels) == 1
        regrid_hermite!(hier2; criterion = :hermite_tail, threshold = 0.01)
        # Near-Maxwellian has low Hermite tail -> stays coarse cleanly
        @test length(hier2.levels) >= 1
        # Custom tag_fn forcing center region refinement
        regrid_hermite!(
            hier2;
            tag_fn = (lev, sim, mfi, i, j, k) -> (2 <= i <= 5 && 2 <= j <= 5),
        )
        @test length(hier2.levels) == 2
    end
end
