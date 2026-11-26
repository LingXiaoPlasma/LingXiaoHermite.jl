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
end
