using Test
using AMReX
using LingXiaoHermite

function _measure_allocs_perf(f::F) where {F}
    f()
    return @allocated f()
end

@testset "Type Stability & Minimal Heap Allocations" begin
    @testset "1D3V Periodic Hot Paths & Steppers" begin
        for stepper in (:ssprk3, :bs32, :rk4, :rkf45)
            sim = init_whistler_1d3v!(; Nx = 20, P = 3, Nv = (5, 5, 5), stepper = stepper, max_grid_size = 10)
            st = sim.species_states[1]
            dt = sim.dt

            # Warmup
            @inferred step!(sim; dt = dt)
            @inferred compute_rhs!(sim)
            @inferred compute_moments!(sim.fields, sim.species_states, sim.grid)
            @inferred maxwell_rhs!(sim.fields, sim.grid, sim.basis_f64)
            @inferred vlasov_rhs!(st, sim.fields, sim.grid, sim.basis)
            @inferred exchange_face_traces!(st, sim.grid)
            @inferred fill_em_ghosts!(sim.fields, sim.grid)
            @inferred compute_cfl_dt(sim)

            @test _measure_allocs_perf(() -> compute_moments!(sim.fields, sim.species_states, sim.grid)) == 0
            @test _measure_allocs_perf(() -> maxwell_rhs!(sim.fields, sim.grid, sim.basis_f64)) == 0
            @test _measure_allocs_perf(() -> fill_em_ghosts!(sim.fields, sim.grid)) == 0
            @test _measure_allocs_perf(() -> exchange_face_traces!(st, sim.grid)) == 0
            @test _measure_allocs_perf(() -> vlasov_rhs!(st, sim.fields, sim.grid, sim.basis)) == 0
            @test _measure_allocs_perf(() -> compute_rhs!(sim)) == 0
            @test _measure_allocs_perf(() -> compute_cfl_dt(sim)) == 0
            @test _measure_allocs_perf(() -> step!(sim; dt = dt)) == 0
        end
    end

    @testset "Adaptive BS32, run_simulation!, & MPI Trace Chunk" begin
        sim = init_whistler_1d3v!(; Nx = 16, P = 3, Nv = (5, 5, 5), stepper = :bs32, max_grid_size = 8)
        sim.adaptive_dt = true
        st = sim.species_states[1]
        geom = AMReX.geometry(sim.grid, 0)
        nh = n_hermite(st.species)

        @inferred bs32_step!(sim, sim.dt; adaptive = true)
        @inferred LingXiaoHermite._exchange_trace_chunk!(st, st.trace_mf, geom, 1, 1, st.chunk_h, st.chunk_h, sim.grid.P, 1, nh)
        @inferred run_simulation!(sim, sim.t + sim.dt; dt = sim.dt)

        @test _measure_allocs_perf(() -> bs32_step!(sim, sim.dt; adaptive = true)) == 0
        @test _measure_allocs_perf(() -> run_simulation!(sim, sim.t + sim.dt; dt = sim.dt)) == 0
        @test _measure_allocs_perf(() -> LingXiaoHermite._exchange_trace_chunk!(st, st.trace_mf, geom, 1, 1, st.chunk_h, st.chunk_h, sim.grid.P, 1, nh)) == 0
    end

    @testset "2D3V Non-Periodic BCs, Diagnostics, & Initialization" begin
        sp = HermiteSpecies(:e; q = -1.0, m = 1.0, Nv = (5, 5, 5), alpha = (0.2, 0.2, 0.2))
        sim = HermiteSimulation(;
            dim = 2, N_cells = (12, 12), x_bounds = ((0.0, 2π), (0.0, 2π)),
            species = [sp], P = 3, periodic = false, bc_type = :reflect, max_grid_size = 6,
        )
        st = sim.species_states[1]

        @inferred fill_em_ghosts!(sim.fields, sim.grid; bc_type = :perfect_conductor)
        @inferred exchange_face_traces!(st, sim.grid; bc_type = :reflect)
        @inferred compute_rhs!(sim)
        @inferred compute_diagnostics(sim)

        @test _measure_allocs_perf(() -> fill_em_ghosts!(sim.fields, sim.grid; bc_type = :perfect_conductor)) == 0
        @test _measure_allocs_perf(() -> exchange_face_traces!(st, sim.grid; bc_type = :reflect)) == 0
        @test _measure_allocs_perf(() -> compute_rhs!(sim)) == 0

        # compute_diagnostics only allocates its tiny returned vectors (no per-cell Core.Box)
        @test _measure_allocs_perf(() -> compute_diagnostics(sim)) < 1024

        # init_maxwellian! with spatial closures allocates only the tiny per-patch 1D buffers
        fn_n(x, y, z) = 1.0 + 0.1 * cos(x)
        fn_vx(x, y, z) = 0.05 * sin(y)
        @test _measure_allocs_perf(() -> init_maxwellian!(sim, 1; density = fn_n, Vx = fn_vx)) < 4096
    end

    @testset "GLM, BoundaryConfig, & BodyConfig Zero-Alloc Hot Paths" begin
        sp = HermiteSpecies(:e; q = -1.0, m = 1.0, Nv = (3, 3, 3), alpha = (0.2, 0.2, 0.2))
        sim_glm = HermiteSimulation(;
            dim = 2, N_cells = (8, 8), x_bounds = ((0.0, 2π), (0.0, 2π)),
            species = [sp], P = 2, max_grid_size = 4, stepper = :ssprk3,
            glm_ch = 1.0, glm_ce = 1.0,
        )
        @inferred maxwell_rhs!(sim_glm.fields, sim_glm.grid, sim_glm.basis_f64; glm_ch = 1.0, glm_ce = 1.0)
        @test _measure_allocs_perf(() -> maxwell_rhs!(sim_glm.fields, sim_glm.grid, sim_glm.basis_f64; glm_ch = 1.0, glm_ce = 1.0)) == 0
        @test _measure_allocs_perf(() -> step!(sim_glm; dt = 1.0e-4)) == 0

        fb_in = FaceBoundary(:inflow; E_ext = (0.0, 0.0, 0.0), B_ext = (0.0, 0.0, 1.0))
        fb_out = FaceBoundary(:outflow)
        bc_cfg = BoundaryConfig{2}(; x_lo = fb_in, x_hi = fb_out, y_lo = fb_out, y_hi = fb_out)
        sim_bc = HermiteSimulation(;
            dim = 2, N_cells = (8, 8), x_bounds = ((0.0, 2π), (0.0, 2π)),
            species = [sp], P = 2, periodic = false, bc_config = bc_cfg, max_grid_size = 4, stepper = :ssprk3,
        )
        st_bc = sim_bc.species_states[1]
        @inferred fill_em_ghosts!(sim_bc.fields, sim_bc.grid; bc_config = bc_cfg)
        @inferred exchange_face_traces!(st_bc, sim_bc.grid; bc_config = bc_cfg, species_idx = 1)
        @test _measure_allocs_perf(() -> fill_em_ghosts!(sim_bc.fields, sim_bc.grid; bc_config = bc_cfg)) == 0
        @test _measure_allocs_perf(() -> exchange_face_traces!(st_bc, sim_bc.grid; bc_config = bc_cfg, species_idx = 1)) == 0
        @test _measure_allocs_perf(() -> step!(sim_bc; dt = 1.0e-4)) == 0

        body = BodyConfig(;
            center = (π, π, 0.0), R_body = 0.5, R_collar = 1.0,
            tau_core = 0.1, tau_collar_species = [0.5], c0_collar = [1.0],
        )
        sim_body = HermiteSimulation(;
            dim = 2, N_cells = (8, 8), x_bounds = ((0.0, 2π), (0.0, 2π)),
            species = [sp], P = 2, max_grid_size = 4, stepper = :ssprk3, body = body,
        )
        @inferred compute_cfl_dt(sim_body)
        @test _measure_allocs_perf(() -> compute_cfl_dt(sim_body)) == 0
        @test _measure_allocs_perf(() -> step!(sim_body; dt = 1.0e-4)) == 0
    end
end
