using Test
using LingXiaoHermite

@testset "Conservation Laws & Multi-Dimensional Sanity" begin
    @testset "1D3V Particle & Energy Conservation (Central Maxwell + Cubic Collisions)" begin
        sp_e = HermiteSpecies(
            :e; q = -1.0, m = 1.0, Nv = (5, 5, 5), alpha = (0.2, 0.2, 0.2),
            collisions = KoshkarovCubicCollisions(0.5)
        )
        sp_i = HermiteSpecies(
            :i; q = 1.0, m = 25.0, Nv = (5, 5, 5), alpha = (0.04, 0.04, 0.04),
            collisions = KoshkarovCubicCollisions(0.5)
        )
        sim = HermiteSimulation(;
            dim = 1, N_cells = (16,), x_bounds = ((0.0, 2π),),
            species = [sp_e, sp_i], P = 3, max_grid_size = 8,
            wpe_wce = 2.0, stepper = :rk4, maxwell_flux = :central,
        )
        init_fields!(sim; Bx = 1.0, By = (x, y, z) -> 0.05 * sin(x), Ez = (x, y, z) -> 0.02 * cos(x))
        init_maxwellian!(sim, 1; density = (x, y, z) -> 1.0 + 0.05 * cos(x), Vz = (x, y, z) -> 0.02 * sin(x))
        init_maxwellian!(sim, 2; density = 1.0)

        d0 = compute_diagnostics(sim)
        dt = 0.005
        for _ in 1:40
            step!(sim; dt = dt)
        end
        d1 = compute_diagnostics(sim)

        # Particle number conserved to machine precision
        @test abs(d1.particle_numbers[1] - d0.particle_numbers[1]) / d0.particle_numbers[1] < 1.0e-13
        @test abs(d1.particle_numbers[2] - d0.particle_numbers[2]) / d0.particle_numbers[2] < 1.0e-13

        # Total energy conserved very tightly with central Maxwell flux & RK4
        @test abs(d1.total_energy - d0.total_energy) / d0.total_energy < 1.0e-7
    end

    @testset "2D3V & 3D3V Smoke + Conservation (Multi-Patch)" begin
        for dim in (2, 3)
            nc = dim == 2 ? (8, 8) : (4, 4, 4)
            xb = dim == 2 ? ((0.0, 2π), (0.0, 2π)) : ((0.0, 2π), (0.0, 2π), (0.0, 2π))
            sp_e = HermiteSpecies(:e; q = -1.0, m = 1.0, Nv = (3, 3, 3), alpha = (0.2, 0.2, 0.2))
            sim = HermiteSimulation(;
                dim = dim, N_cells = nc, x_bounds = xb,
                species = [sp_e], P = 2, max_grid_size = 4,
                wpe_wce = 2.0, stepper = :ssprk3, maxwell_flux = :central,
            )
            init_fields!(sim; Bz = 1.0, Bx = (x, y, z) -> 0.02 * sin(y), By = (x, y, z) -> 0.02 * sin(x))
            init_maxwellian!(sim, 1; density = 1.0, Vz = (x, y, z) -> 0.01 * cos(x) * cos(y))

            d0 = compute_diagnostics(sim)
            dt = min(0.01, compute_cfl_dt(sim; cfl = 0.25))
            for _ in 1:5
                step!(sim; dt = dt)
            end
            d1 = compute_diagnostics(sim)

            @test isfinite(d1.total_energy)
            @test abs(d1.particle_numbers[1] - d0.particle_numbers[1]) / d0.particle_numbers[1] < 1.0e-13
            @test abs(d1.total_energy - d0.total_energy) / d0.total_energy < 1.0e-5
        end
    end

    @testset "Adaptive BS32 Time Stepper" begin
        sp_e = HermiteSpecies(:e; q = -1.0, m = 1.0, Nv = (3, 3, 3), alpha = (0.2, 0.2, 0.2))
        sim = HermiteSimulation(;
            dim = 1, N_cells = (12,), x_bounds = ((0.0, 2π),),
            species = [sp_e], P = 3, wpe_wce = 2.0,
            stepper = :bs32, adaptive_dt = true, rtol = 1.0e-5, atol = 1.0e-8,
        )
        init_fields!(sim; Bx = 1.0, By = (x, y, z) -> 0.02 * sin(x))
        init_maxwellian!(sim, 1; density = 1.0)
        d0 = compute_diagnostics(sim)
        run_simulation!(sim, 0.2)
        d1 = compute_diagnostics(sim)
        @test isapprox(sim.t, 0.2; atol = 1.0e-12)
        @test abs(d1.particle_numbers[1] - d0.particle_numbers[1]) / d0.particle_numbers[1] < 1.0e-13
    end
end
