using Test
using AMReX
using LingXiaoHermite

@testset "I/O, Checkpoints, VTK & Callbacks" begin
    sp_e = HermiteSpecies(:e; q = -1.0, m = 1.0, Nv = (3, 3, 3), alpha = (0.2, 0.2, 0.2))
    sim = HermiteSimulation(;
        dim = 1, N_cells = (12,), x_bounds = ((0.0, 2π),),
        species = [sp_e], P = 3, max_grid_size = 6,
        wpe_wce = 2.0, stepper = :ssprk3,
    )
    init_fields!(sim; Bx = 1.0, By = (x, y, z) -> 0.05 * sin(x))
    init_maxwellian!(sim, 1; density = (x, y, z) -> 1.0 + 0.05 * cos(x))
    step!(sim; dt = 0.01)

    mktempdir() do tmp
        # 1. Native AMReX plotfile
        plt_dir = joinpath(tmp, "plt00001")
        write_hermite_plotfile(plt_dir, sim)
        @test isfile(joinpath(plt_dir, "Header"))

        # 2. VTK export
        vtk_base = joinpath(tmp, "fields")
        write_vtk_fields(vtk_base, sim)
        @test isfile(vtk_base * ".vtr")

        # 3. JLD2 checkpoint save & restore
        chk_file = joinpath(tmp, "chk.jld2")
        save_checkpoint(chk_file, sim)
        d_ref = compute_diagnostics(sim)

        # Mutate state then restore
        AMReX.set_val!(sim.fields.By, 0.0)
        sim.species_states[1].patches[1].C .= 0.0
        sim.t = 0.0; sim.step = 0

        load_checkpoint!(chk_file, sim)
        d_restored = compute_diagnostics(sim)
        @test sim.t == d_ref.t
        @test sim.step == d_ref.step
        @test isapprox(d_restored.total_energy, d_ref.total_energy; rtol = 1.0e-14)
        @test isapprox(d_restored.particle_numbers[1], d_ref.particle_numbers[1]; rtol = 1.0e-14)

        # 4. Callbacks
        io_buf = IOBuffer()
        cbs = AbstractCallback[
            SummaryCallback(1; io = io_buf),
            PlotfileCallback(joinpath(tmp, "cb_plt_"), 2),
            CheckpointCallback(joinpath(tmp, "cb_chk_"), 2),
        ]
        run_simulation!(sim, sim.t + 0.02; dt = 0.01, callbacks = cbs)
        @test !isempty(String(take!(io_buf)))
    end

    @testset "M1B regressions: BC unification, callbacks, BS32 FSAL, & adaptive RKF45" begin
        # 1. bc_type validation & nonzero u rejection on reflecting non-periodic axis
        sp_ok = HermiteSpecies(:e; q = -1.0, m = 1.0, Nv = (3, 3, 3), alpha = (0.2, 0.2, 0.2))
        sp_drift = HermiteSpecies(:e; q = -1.0, m = 1.0, Nv = (3, 3, 3), alpha = (0.2, 0.2, 0.2), u = (0.1, 0.0, 0.0))
        @test_throws ArgumentError HermiteSimulation(;
            dim = 1, N_cells = (8,), species = [sp_ok], periodic = false, bc_type = :invalid_bc,
        )
        @test_throws ArgumentError HermiteSimulation(;
            dim = 1, N_cells = (8,), species = [sp_drift], periodic = false, bc_type = :reflect,
        )
        @test_throws ArgumentError HermiteSimulation(;
            dim = 1, N_cells = (8,), species = [sp_drift], periodic = false, bc_type = :perfect_conductor,
        )

        # 2. run_simulation! forwards coupling callbacks (ext_em_bc_cb, ext_trace_bc_cb, rhs_post_cb)
        sim_cb = HermiteSimulation(;
            dim = 1, N_cells = (8,), x_bounds = ((0.0, 2π),),
            species = [sp_ok], P = 3, max_grid_size = 8, stepper = :ssprk3,
        )
        init_fields!(sim_cb; Bx = 1.0)
        init_maxwellian!(sim_cb, 1; density = 1.0)
        cb_counts = [0, 0, 0]
        run_simulation!(
            sim_cb, 0.02;
            dt = 0.01,
            ext_em_bc_cb = (f, g) -> (cb_counts[1] += 1; LingXiaoHermite.fill_em_ghosts!(f, g)),
            ext_trace_bc_cb = (st, g) -> (cb_counts[2] += 1; LingXiaoHermite.exchange_face_traces!(st, g)),
            rhs_post_cb = s -> (cb_counts[3] += 1),
        )
        @test cb_counts[1] > 0 && cb_counts[2] > 0 && cb_counts[3] > 0

        # 3. BS32 FSAL caching reuses k1 and produces valid adaptive steps
        sim_bs = HermiteSimulation(;
            dim = 1, N_cells = (8,), x_bounds = ((0.0, 2π),),
            species = [sp_ok], P = 3, max_grid_size = 8,
            stepper = :bs32, adaptive_dt = true, rtol = 1.0e-5, atol = 1.0e-8,
        )
        init_fields!(sim_bs; Bx = 1.0, By = (x, y, z) -> 0.02 * sin(x))
        init_maxwellian!(sim_bs, 1; density = (x, y, z) -> 1.0 + 0.02 * cos(x))
        @test !sim_bs.rk_cache.fsal_valid[]
        dt1 = step!(sim_bs; dt = 0.01)
        @test sim_bs.rk_cache.fsal_valid[]
        @test sim_bs.rk_cache.fsal_step[] == sim_bs.step
        dt2 = step!(sim_bs; dt = 0.01)
        @test dt1 > 0.0 && dt2 > 0.0 && sim_bs.step == 2
        init_fields!(sim_bs; Bx = 1.0)
        @test !sim_bs.rk_cache.fsal_valid[]

        # 4. Adaptive RKF45 error controller
        sim_rkf = HermiteSimulation(;
            dim = 1, N_cells = (8,), x_bounds = ((0.0, 2π),),
            species = [sp_ok], P = 3, max_grid_size = 8,
            stepper = :rkf45, adaptive_dt = true, rtol = 1.0e-6, atol = 1.0e-9,
        )
        init_fields!(sim_rkf; Bx = 1.0, By = (x, y, z) -> 0.02 * sin(x))
        init_maxwellian!(sim_rkf, 1; density = (x, y, z) -> 1.0 + 0.02 * cos(x))
        dt_next = step!(sim_rkf; dt = 0.01)
        @test dt_next > 0.0 && sim_rkf.step == 1 && isfinite(sim_rkf.dt)
    end
end
