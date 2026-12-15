using Test
using AMReX
using LingXiaoHermite

# 2-rank MPI parity test (launched via AMReX's active jlamrex_jll / MPIPreferences mpiexec -n 2)
if !AMReX.amrex_initialized()
    AMReX.amrex_init(false)
end

try
    nprocs = Int(AMReX.parallel_nprocs())
    rank = Int(AMReX.parallel_myproc())

    @testset "LingXiaoHermite MPI Parity (nprocs = $nprocs, rank = $rank)" begin
        # 1D3V multi-patch run distributed across MPI ranks
        sp_e = HermiteSpecies(
            :e; q = -1.0, m = 1.0, Nv = (4, 4, 4), alpha = (0.2, 0.2, 0.2),
            collisions = KoshkarovCubicCollisions(0.5)
        )
        sim1 = HermiteSimulation(;
            dim = 1, N_cells = (16,), x_bounds = ((0.0, 2π),),
            species = [sp_e], P = 3, max_grid_size = 4,
            wpe_wce = 2.0, stepper = :ssprk3, maxwell_flux = :central,
        )
        init_fields!(sim1; Bx = 1.0, By = (x, y, z) -> 0.05 * sin(x), Ez = (x, y, z) -> 0.02 * cos(x))
        init_maxwellian!(sim1, 1; density = (x, y, z) -> 1.0 + 0.05 * cos(x), Vz = (x, y, z) -> 0.02 * sin(x))
        d0 = compute_diagnostics(sim1)
        for _ in 1:20
            step!(sim1; dt = 0.005)
        end
        d1 = compute_diagnostics(sim1)

        @test abs(d1.particle_numbers[1] - d0.particle_numbers[1]) / d0.particle_numbers[1] < 1.0e-13
        @test abs(d1.total_energy - d0.total_energy) / d0.total_energy < 1.0e-6

        # 2D3V multi-patch run distributed across MPI ranks
        sim2 = HermiteSimulation(;
            dim = 2, N_cells = (8, 8), x_bounds = ((0.0, 2π), (0.0, 2π)),
            species = [sp_e], P = 2, max_grid_size = 4,
            wpe_wce = 2.0, stepper = :ssprk3, maxwell_flux = :central,
        )
        init_fields!(sim2; Bz = 1.0, Bx = (x, y, z) -> 0.02 * sin(y), By = (x, y, z) -> 0.02 * sin(x))
        init_maxwellian!(sim2, 1; density = 1.0, Vz = (x, y, z) -> 0.01 * cos(x) * cos(y))
        d2_0 = compute_diagnostics(sim2)
        for _ in 1:10
            step!(sim2; dt = 0.005)
        end
        d2_1 = compute_diagnostics(sim2)

        @test abs(d2_1.particle_numbers[1] - d2_0.particle_numbers[1]) / d2_0.particle_numbers[1] < 1.0e-13
        @test abs(d2_1.total_energy - d2_0.total_energy) / d2_0.total_energy < 1.0e-5

        # Collective MPI write_vtk_fields writes a complete rectilinear grid file from rank 0
        vtk_dir = joinpath(tempdir(), "lingxiaohermite_mpi_vtk_test")
        rank == 0 && mkpath(vtk_dir)
        AMReX.parallel_barrier()
        vtk_base = joinpath(vtk_dir, "fields_mpi")
        write_vtk_fields(vtk_base, sim2)
        is_ok = rank != 0 || isfile(vtk_base * ".vtr")
        @test is_ok
        AMReX.parallel_barrier()
        rank == 0 && rm(vtk_dir; recursive = true, force = true)

        # M3E.1: IMEX-ARS(2,2,2), adaptive (u, alpha) basis remapping, and GLM cleaning on 2 MPI ranks
        sp_imex = HermiteSpecies(
            :e; q = -1.0, m = 1.0, Nv = (4, 4, 4), u = (0.0, 0.0, 0.0), alpha = (0.2, 0.2, 0.2),
            collisions = KoshkarovCubicCollisions(200.0),
        )
        sim_m3e1 = HermiteSimulation(;
            dim = 2, N_cells = (8, 8), x_bounds = ((0.0, 2π), (0.0, 2π)),
            species = [sp_imex], P = 2, max_grid_size = 4,
            wpe_wce = 1.0, stepper = :imex_ars222, glm_ch = 2.0, glm_cr = 1.5,
        )
        init_fields!(sim_m3e1; Bx = (x, y, z) -> 0.1 * sin(x) * cos(y), Bz = 5.0)
        init_maxwellian!(sim_m3e1, 1; density = 1.0, Vx = 0.25, Vy = -0.1, Vz = 0.05, vTx = 0.25, vTy = 0.25, vTz = 0.25)
        dm0 = compute_diagnostics(sim_m3e1)
        n_rem = adapt_hermite_basis!(sim_m3e1; delta_u = 0.25, delta_alpha = 0.2)
        @test n_rem == 1
        for _ in 1:250
            step!(sim_m3e1; dt = 0.01)
        end
        dm1 = compute_diagnostics(sim_m3e1)
        @test abs(dm1.particle_numbers[1] - dm0.particle_numbers[1]) / dm0.particle_numbers[1] < 1.0e-12
        @test dm1.divB_l2 < 0.25 * dm0.divB_l2

        # M3E.2: Compressed SparseSpeciesState & 2-level HermiteAMRHierarchy on 2 MPI ranks
        sp_sparse = HermiteSpecies(
            :e; q = -1.0, m = 1.0, mode_set = TotalDegreeModes(4),
            u = (0.0, 0.0, 0.0), alpha = (0.25, 0.25, 0.25),
            collisions = KoshkarovCubicCollisions(0.5),
        )
        sim_sp = HermiteSimulation(;
            dim = 1, N_cells = (8,), x_bounds = ((0.0, 2π),),
            species = [sp_sparse], P = 3, max_grid_size = 4, wpe_wce = 2.0, stepper = :ssprk3,
        )
        init_fields!(sim_sp; Bx = 1.0, By = (x, y, z) -> 0.04 * sin(x), Ez = (x, y, z) -> 0.02 * cos(x))
        init_maxwellian!(sim_sp, 1; density = (x, y, z) -> 1.0 + 0.04 * cos(x), Vz = (x, y, z) -> 0.02 * sin(x))
        dsp0 = compute_diagnostics(sim_sp)
        for _ in 1:6
            step!(sim_sp; dt = 0.005)
        end
        dsp1 = compute_diagnostics(sim_sp)
        @test abs(dsp1.particle_numbers[1] - dsp0.particle_numbers[1]) / dsp0.particle_numbers[1] < 1.0e-12
        @test abs(dsp1.total_energy - dsp0.total_energy) / dsp0.total_energy < 1.0e-5

        grid_amr = HermiteGrid{2}(
            (8, 8), ((0.0, 2π), (0.0, 2π));
            P = 2, is_periodic = (true, true), max_level = 1, max_grid_size = 4,
            refine_boxes = [(1.5, 1.5, 0.0, 4.7, 4.7, 1.0)],
        )
        sp_amr_dense = HermiteSpecies(
            :e; q = -1.0, m = 1.0, Nv = (4, 4, 4),
            u = (0.0, 0.0, 0.0), alpha = (0.25, 0.25, 0.25),
        )
        hier = HermiteAMRHierarchy(grid_amr; species = [sp_amr_dense], wpe_wce = 1.0, stepper = :ssprk3)
        init_amr_fields!(hier; Bz = 1.0, By = (x, y, z) -> 0.02 * sin(x))
        init_amr_maxwellian!(hier, 1; density = 1.0, Vz = (x, y, z) -> 0.02 * cos(x) * cos(y))
        damr0 = compute_amr_diagnostics(hier)
        @test length(hier.levels) == 2
        step_amr!(hier; dt = 0.002, subcycle = true)
        damr1 = compute_amr_diagnostics(hier)
        @test abs(damr1.particle_numbers[1] - damr0.particle_numbers[1]) / damr0.particle_numbers[1] < 1.0e-6
        regrid_hermite!(hier; criterion = :current, threshold = 1.0e6)
        @test length(hier.levels) == 1
    end
finally
    AMReX.amrex_finalize()
end
