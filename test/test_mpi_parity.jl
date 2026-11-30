using Test
using AMReX
using LingXiaoHermite

# 2-rank MPI parity test (launched via AMReX_jll.MPICH_jll.mpiexec() -n 2)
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
    end
finally
    AMReX.amrex_finalize()
end
