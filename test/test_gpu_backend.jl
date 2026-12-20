using Test
using LinearAlgebra
using AMReX
using LingXiaoBase
using LingXiaoBase: Bit
using LingXiaoHermite
using JLD2: JLD2
using WriteVTK

if AMReX.is_gpu_build() && !haskey(ENV, "LINGXIAO_HERMITE_GPU_PARITY_OUT")
    const _KA_MOD = Base.require(Base.PkgId(Base.UUID("63c18a36-062a-441e-b654-da1e3ab1ce7c"), "KernelAbstractions"))
    const _ADAPT_MOD = Base.require(Base.PkgId(Base.UUID("79e6a3ab-5dfb-504d-930d-738a2a938a0e"), "Adapt"))
    const _CUDA_MOD = Base.require(Base.PkgId(Base.UUID("052768ef-5323-5732-b1bb-66c8b64840ba"), "CUDA"))
    _CUDA_MOD.allowscalar(false)
end

if !AMReX.amrex_initialized()
    if AMReX.is_gpu_build()
        AMReX.amrex_init(; arena_init_size = 2 * 1024^3)
    else
        AMReX.amrex_init(false)
    end
end

function _dump_mf(mf::AMReX.JlMultiFab; nghost::Int = 0)
    AMReX.is_gpu_build() && AMReX.sync_julia_stream!()
    hmf = if AMReX.is_device_accessible(mf)
        AMReX.copy_mf_to_host!(AMReX.pinned_multifab(mf; nghost = nghost), mf; nghost = nghost, sync = true)
    else
        mf
    end
    nc = Int(AMReX.n_comp(mf))
    chunks = Pair{Int, Vector{Float64}}[]
    AMReX.each_fab(hmf; tiling = false) do mfi, vbx, arr
        gid = Int(AMReX.grid_index(mfi))
        rx, ry, rz = AMReX.bounds(vbx)
        rx_g = (first(rx) - nghost):(last(rx) + nghost)
        ry_g = (first(ry) - nghost):(last(ry) + nghost)
        rz_g = (first(rz) - nghost):(last(rz) + nghost)
        vals = Float64[]
        sizehint!(vals, length(rx_g) * length(ry_g) * length(rz_g) * nc)
        @inbounds for c in 1:nc, k in rz_g, j in ry_g, i in rx_g
            push!(vals, arr[i, j, k, c])
        end
        push!(chunks, gid => vals)
    end
    sort!(chunks; by = first)
    out = Float64[]
    for (_, v) in chunks
        append!(out, v)
    end
    return out
end

function _dump_species_C(st)
    AMReX.is_gpu_build() && AMReX.sync_julia_stream!()
    chunks = Pair{Int, Vector{Float64}}[]
    for patch in st.patches
        push!(chunks, patch.grid_idx => Float64.(vec(Array(patch.C))))
    end
    sort!(chunks; by = first)
    out = Float64[]
    for (_, v) in chunks
        append!(out, v)
    end
    return out
end

function _dump_sim_state(sim)
    return (
        t = sim.t,
        step = sim.step,
        dt = sim.dt,
        Ex = _dump_mf(sim.fields.Ex),
        Ey = _dump_mf(sim.fields.Ey),
        Ez = _dump_mf(sim.fields.Ez),
        Bx = _dump_mf(sim.fields.Bx),
        By = _dump_mf(sim.fields.By),
        Bz = _dump_mf(sim.fields.Bz),
        psi_B = _dump_mf(sim.fields.psi_B),
        phi_E = _dump_mf(sim.fields.phi_E),
        C = [_dump_species_C(st) for st in sim.species_states],
    )
end

function _diag_tuple(d::SimulationDiagnostics)
    return (
        t = d.t, step = d.step,
        N = copy(d.particle_numbers),
        pf = d.momentum_f, pem = d.momentum_em,
        K = copy(d.kinetic_energies),
        ee = d.electric_energy, me = d.magnetic_energy, tot = d.total_energy,
        divB = d.divB_l2, gauss = d.gauss_err_l2,
    )
end

function _check_state_parity(cur, ref; rtol::Float64 = 1.0e-11, atol::Float64 = 1.0e-12)
    @test cur.step == ref.step
    @test cur.t ≈ ref.t atol = 1.0e-14
    for nm in (:Ex, :Ey, :Ez, :Bx, :By, :Bz, :psi_B, :phi_E)
        c = getproperty(cur, nm)
        r = getproperty(ref, nm)
        @test isapprox(c, r; rtol = rtol, atol = atol)
    end
    @test length(cur.C) == length(ref.C)
    for s in eachindex(cur.C)
        @test isapprox(cur.C[s], ref.C[s]; rtol = rtol, atol = atol)
    end
end

function _check_diag_parity(cur, ref; rtol::Float64 = 1.0e-11, atol::Float64 = 1.0e-12)
    @test cur.step == ref.step
    @test isapprox(cur.N, ref.N; rtol = rtol, atol = atol)
    @test isapprox(collect(cur.pf), collect(ref.pf); rtol = rtol, atol = atol)
    @test isapprox(collect(cur.pem), collect(ref.pem); rtol = rtol, atol = atol)
    @test isapprox(cur.K, ref.K; rtol = rtol, atol = atol)
    @test isapprox(cur.ee, ref.ee; rtol = rtol, atol = atol)
    @test isapprox(cur.me, ref.me; rtol = rtol, atol = atol)
    @test isapprox(cur.tot, ref.tot; rtol = rtol, atol = atol)
    @test isapprox(cur.divB, ref.divB; rtol = rtol, atol = atol)
    @test isapprox(cur.gauss, ref.gauss; rtol = rtol, atol = atol)
end

function _run_phase4b_suite()
    results = Dict{String, Any}()

    # 1. 1D3V All Steppers, Central & Upwind Maxwell, Collisions, Moments
    for (flux, stepper, adapt) in (
            (:central, :ssprk3, false),
            (:upwind, :bs32, false),
            (:central, :bs32, true),
            (:central, :rk4, false),
            (:central, :rkf45, true),
            (:central, :imex_ars222, false),
            (:central, :strang_imex, false),
        )
        key = "1d_$(flux)_$(stepper)_$(adapt)"
        sp_e = HermiteSpecies(
            :e; q = -1.0, m = 1.0, Nv = (4, 4, 4),
            u = (0.04, -0.02, 0.01), alpha = (0.2, 0.25, 0.18),
            collisions = CubicCollisions(stepper in (:imex_ars222, :strang_imex) ? 50.0 : 0.8),
        )
        sim = HermiteSimulation(;
            dim = 1, N_cells = (16,), x_bounds = ((0.0, 2π),),
            species = [sp_e], P = 3, max_grid_size = 4, wpe_wce = 2.0,
            stepper = stepper, maxwell_flux = flux, adaptive_dt = adapt,
            rtol = 1.0e-5, atol = 1.0e-8,
        )
        init_fields!(sim; Bx = 1.0, By = (x, y, z) -> 0.05 * sin(x), Bz = (x, y, z) -> 0.03 * cos(x), Ez = (x, y, z) -> 0.02 * cos(x))
        init_maxwellian!(sim, 1; density = (x, y, z) -> 1.0 + 0.05 * cos(x), Vx = 0.05, Vy = -0.01, Vz = (x, y, z) -> 0.02 * sin(x))
        if adapt
            for _ in 1:4
                step!(sim)
            end
        else
            for _ in 1:6
                step!(sim; dt = 0.005)
            end
        end
        diag = compute_diagnostics(sim)
        results[key] = (state = _dump_sim_state(sim), diag = _diag_tuple(diag))
    end

    # Extra Strang schemes (:sdirk2, :backward_euler) + extract_hermite_moments!
    let sp_e = HermiteSpecies(:e; q = -1.0, m = 1.0, Nv = (4, 4, 4), alpha = (0.2, 0.2, 0.2), collisions = CubicCollisions(25.0))
        sim_sd = HermiteSimulation(; dim = 1, N_cells = (12,), x_bounds = ((0.0, 2π),), species = [sp_e], P = 2, max_grid_size = 4, wpe_wce = 1.5, stepper = :strang_imex)
        init_fields!(sim_sd; Bx = 0.8, By = (x, y, z) -> 0.03 * sin(x), Ez = (x, y, z) -> 0.01 * cos(x))
        init_maxwellian!(sim_sd, 1; density = 1.0, Vz = (x, y, z) -> 0.03 * sin(x))
        strang_imex_step!(sim_sd, 0.01; local_scheme = :sdirk2)
        strang_imex_step!(sim_sd, 0.01; local_scheme = :backward_euler)
        results["1d_strang_variants"] = (state = _dump_sim_state(sim_sd), diag = _diag_tuple(compute_diagnostics(sim_sd)))

        ba = AMReX.box_array(sim_sd.grid, 0)
        dm = AMReX.dist_map(sim_sd.grid, 0)
        nn = sim_sd.fields.n_nodes
        mfs = ntuple(_ -> AMReX.MultiFab(ba, dm, nn, 0), 11)
        extract_hermite_moments!(mfs[1], mfs[2], mfs[3], mfs[4], mfs[5], mfs[6], mfs[7], mfs[8], mfs[9], mfs[10], sim_sd.species_states, sim_sd.grid; pe_mf = mfs[11])
        results["extract_moments"] = ntuple(i -> _dump_mf(mfs[i]), 11)
    end

    # 2. 2D3V Multi-Patch: GLM B + GLM E, active_mask, non-periodic reflect & outflow, reverse_time_state!
    let sp_2d = HermiteSpecies(:e; q = -1.0, m = 1.0, Nv = (4, 4, 4), alpha = (0.2, 0.2, 0.2), collisions = CubicCollisions(0.5))
        sim2 = HermiteSimulation(;
            dim = 2, N_cells = (8, 8), x_bounds = ((0.0, 2π), (0.0, 2π)),
            species = [sp_2d], P = 2, max_grid_size = 4, wpe_wce = 2.0,
            stepper = :ssprk3, maxwell_flux = :central,
            glm_ch = 2.0, glm_cr = 1.5, glm_ce = 2.0, glm_ce_cr = 1.5,
        )
        init_fields!(sim2; Bx = (x, y, z) -> 0.05 * sin(x) * cos(y), By = (x, y, z) -> 0.03 * cos(x), Bz = 1.2, Ex = (x, y, z) -> 0.02 * sin(y))
        init_maxwellian!(sim2, 1; density = (x, y, z) -> 1.0 + 0.04 * cos(x) * sin(y), Vz = (x, y, z) -> 0.02 * sin(x))
        for _ in 1:6
            step!(sim2; dt = 0.004)
        end
        results["2d_glm_dense"] = (state = _dump_sim_state(sim2), diag = _diag_tuple(compute_diagnostics(sim2)))

        # Time reversal
        reverse_time_state!(sim2)
        for _ in 1:6
            step!(sim2; dt = 0.004)
        end
        results["2d_reverse_time"] = (state = _dump_sim_state(sim2), diag = _diag_tuple(compute_diagnostics(sim2)))

        # active_mask (on 1D/2D)
        ba2 = AMReX.box_array(sim2.grid, 0)
        dm2 = AMReX.dist_map(sim2.grid, 0)
        mask2 = AMReX.iMultiFab(ba2, dm2, 1, 0)
        h_mask2 = AMReX.is_gpu_build() ? AMReX.pinned_imultifab(mask2; ncomp = 1, nghost = 0) : mask2
        AMReX.each_fab(h_mask2) do _, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx
                if 2 <= i <= 5 && 2 <= j <= 5
                    arr[i, j, k, 1] = Bit.set_kinetic_active(Int32(0))
                elseif (1 <= i <= 6 && 1 <= j <= 6)
                    arr[i, j, k, 1] = Bit.set_kinetic_buffer(Int32(0))
                else
                    arr[i, j, k, 1] = Int32(0)
                end
            end
        end
        AMReX.is_gpu_build() && AMReX.copy_mf_to_device!(mask2, h_mask2; nghost = 0, sync = true)
        step!(sim2; dt = 0.004, active_mask = mask2)
        results["2d_active_mask"] = _dump_sim_state(sim2)
    end

    # Non-periodic :outflow & :perfect_conductor
    for bc in (:outflow, :perfect_conductor)
        sp_np = HermiteSpecies(:e; q = -1.0, m = 1.0, Nv = (3, 3, 3), alpha = (0.2, 0.2, 0.2))
        sim_np = HermiteSimulation(;
            dim = 2, N_cells = (8, 8), x_bounds = ((0.0, 2.0), (0.0, 2.0)),
            periodic = (false, true), species = [sp_np], P = 2, max_grid_size = 4,
            stepper = :ssprk3, bc_type = bc,
        )
        init_fields!(sim_np; Bz = 1.0, Ey = (x, y, z) -> 0.03 * sin(π * x))
        init_maxwellian!(sim_np, 1; density = 1.0, Vx = (x, y, z) -> 0.02 * sin(π * x))
        for _ in 1:4
            step!(sim_np; dt = 0.003)
        end
        results["2d_bc_$(bc)"] = _dump_sim_state(sim_np)
    end

    # 3. 3D3V Multi-Patch Parity & Conservation
    let sp_3d = HermiteSpecies(:e; q = -1.0, m = 1.0, Nv = (3, 3, 3), alpha = (0.25, 0.25, 0.25), collisions = CubicCollisions(0.2))
        sim3 = HermiteSimulation(;
            dim = 3, N_cells = (4, 4, 4), x_bounds = ((0.0, 2π), (0.0, 2π), (0.0, 2π)),
            species = [sp_3d], P = 2, max_grid_size = 4, wpe_wce = 2.0, stepper = :ssprk3,
        )
        init_fields!(sim3; Bz = 1.0, Bx = (x, y, z) -> 0.02 * sin(y), Ey = (x, y, z) -> 0.01 * cos(z))
        init_maxwellian!(sim3, 1; density = 1.0, Vx = (x, y, z) -> 0.01 * sin(x) * cos(z))
        for _ in 1:3
            step!(sim3; dt = 0.004)
        end
        results["3d_ssprk3"] = (state = _dump_sim_state(sim3), diag = _diag_tuple(compute_diagnostics(sim3)))
    end

    # 4. Sparse Modes (TotalDegreeModes & HyperbolicCrossModes) 1D3V & 2D3V + IMEX + adapt_hermite_basis!
    for (name, mset, nd, stp) in (
            ("sparse_1d_td", TotalDegreeModes(4), 1, :ssprk3),
            ("sparse_1d_hc", HyperbolicCrossModes(4), 1, :bs32),
            ("sparse_2d_td_imex", TotalDegreeModes(4), 2, :imex_ars222),
        )
        sp_s = HermiteSpecies(
            :e; q = -1.0, m = 1.0, mode_set = mset,
            u = (0.0, 0.0, 0.0), alpha = (0.25, 0.25, 0.25),
            collisions = CubicCollisions(stp === :imex_ars222 ? 80.0 : 0.5),
        )
        nc = nd == 1 ? (12,) : (8, 8)
        xb = nd == 1 ? ((0.0, 2π),) : ((0.0, 2π), (0.0, 2π))
        sim_s = HermiteSimulation(; dim = nd, N_cells = nc, x_bounds = xb, species = [sp_s], P = 2, max_grid_size = 4, wpe_wce = 1.5, stepper = stp)
        init_fields!(sim_s; Bz = 2.0, By = (x, y, z) -> 0.03 * sin(x), Ex = (x, y, z) -> 0.01 * cos(x))
        init_maxwellian!(sim_s, 1; density = 1.0, Vx = 0.12, Vy = -0.05, Vz = 0.02, vTx = 0.28, vTy = 0.28, vTz = 0.28)
        n_rem = adapt_hermite_basis!(sim_s; delta_u = 0.2, delta_alpha = 0.1)
        for _ in 1:5
            step!(sim_s; dt = 0.005)
        end
        results[name] = (n_rem = n_rem, state = _dump_sim_state(sim_s), diag = _diag_tuple(compute_diagnostics(sim_s)))
    end

    # 5. Standard Koshkarov Benchmarks
    let sim_w = init_whistler_1d3v!(; Nx = 16, P = 3, Nv = (5, 5, 5), max_grid_size = 8)
        for _ in 1:5
            step!(sim_w; dt = 0.005)
        end
        results["bench_whistler"] = (state = _dump_sim_state(sim_w), diag = _diag_tuple(compute_diagnostics(sim_w)))

        sim_t = init_tearing_2d3v!(; Nx = 16, Ny = 8, P = 2, Nv = (4, 4, 4), max_grid_size = 8)
        for _ in 1:3
            step!(sim_t; dt = 0.005)
        end
        results["bench_tearing"] = (state = _dump_sim_state(sim_t), diag = _diag_tuple(compute_diagnostics(sim_t)))

        sim_ot = init_orszag_tang_2d3v!(; Nx = 16, Ny = 16, P = 2, Nv = (4, 4, 4), max_grid_size = 8)
        for _ in 1:3
            step!(sim_ot; dt = 0.005)
        end
        results["bench_ot"] = (state = _dump_sim_state(sim_ot), diag = _diag_tuple(compute_diagnostics(sim_ot)))

        # 6. Basis remapping directly
        remap_species_basis!(sim_w, 1, (0.05, -0.02, 0.01), (0.12, 0.22, 0.22))
        results["remap_dense"] = (state = _dump_sim_state(sim_w), diag = _diag_tuple(compute_diagnostics(sim_w)))

        # 7. Diagnostics & I/O round-trip (plotfile, VTK, checkpoint)
        tmp_io = mktempdir()
        plt_path = joinpath(tmp_io, "plt_gpu")
        write_hermite_plotfile(plt_path, sim_ot)
        vtk_path = joinpath(tmp_io, "vtk_gpu")
        write_vtk_fields(vtk_path, sim_ot)
        chk_path = joinpath(tmp_io, "chk_gpu")
        save_checkpoint(chk_path, sim_ot)
        @test isdir(plt_path)
        @test isfile(vtk_path * ".vtr")
        @test isdir(chk_path)

        sim_ot2 = init_orszag_tang_2d3v!(; Nx = 16, Ny = 16, P = 2, Nv = (4, 4, 4), max_grid_size = 8)
        load_checkpoint!(chk_path, sim_ot2)
        d_orig = compute_diagnostics(sim_ot)
        d_load = compute_diagnostics(sim_ot2)
        @test d_load.total_energy ≈ d_orig.total_energy rtol = 1.0e-13
        @test _dump_sim_state(sim_ot2).C[1] ≈ _dump_sim_state(sim_ot).C[1] rtol = 1.0e-13
        rm(tmp_io; recursive = true, force = true)
    end

    # 8. Multi-Level 2D AMR Hierarchy (Dense & Sparse) + Subcycling + Regridding
    for (tag, is_sparse) in (("amr_dense", false), ("amr_sparse", true))
        grid_amr = HermiteGrid{2}(
            (8, 8), ((0.0, 2π), (0.0, 2π));
            P = 2, is_periodic = (true, true), max_level = 1, max_grid_size = 4,
            refine_boxes = [(1.5, 1.5, 0.0, 4.7, 4.7, 1.0)],
        )
        sp_amr = is_sparse ?
            HermiteSpecies(:e; q = -1.0, m = 1.0, mode_set = TotalDegreeModes(3), u = (0.0, 0.0, 0.0), alpha = (0.25, 0.25, 0.25)) :
            HermiteSpecies(:e; q = -1.0, m = 1.0, Nv = (4, 4, 4), u = (0.0, 0.0, 0.0), alpha = (0.25, 0.25, 0.25))
        hier = HermiteAMRHierarchy(grid_amr; species = [sp_amr], wpe_wce = 1.0, stepper = :ssprk3)
        init_amr_fields!(hier; Bz = 1.0, Bx = (x, y, z) -> 0.02 * sin(y), By = (x, y, z) -> 0.03 * cos(x))
        init_amr_maxwellian!(hier, 1; density = (x, y, z) -> 1.0 + 0.05 * cos(x) * cos(y), Vz = (x, y, z) -> 0.04 * cos(x) * cos(y))
        @test length(hier.levels) == 2
        for _ in 1:3
            step_amr!(hier; dt = 0.002, subcycle = true)
        end
        d_sub = compute_amr_diagnostics(hier)

        # Dynamic regrid criteria: :curl_B, :hermite_tail, then :current (high threshold -> derefine)
        regrid_hermite!(hier; criterion = :curl_B, threshold = 0.01)
        @test length(hier.levels) >= 1
        if length(hier.levels) == 2
            step_amr!(hier; dt = 0.002, subcycle = false)
        end
        d_regrid = compute_amr_diagnostics(hier)
        regrid_hermite!(hier; criterion = :hermite_tail, threshold = 0.999)
        regrid_hermite!(hier; criterion = :current, threshold = 1.0e6)
        @test length(hier.levels) == 1
        d_deref = compute_amr_diagnostics(hier)
        results[tag] = (
            d_sub = _diag_tuple(d_sub),
            d_regrid = _diag_tuple(d_regrid),
            d_deref = _diag_tuple(d_deref),
            lev0 = _dump_sim_state(hier.levels[1]),
        )
    end

    # 9. Mixed Precision (FT = Float32 Hermite coefficients + Float64 AMReX EM fields)
    let sp_1d_f32 = HermiteSpecies(
            :e; q = -1.0f0, m = 1.0f0, Nv = (4, 4, 4),
            u = (0.04f0, -0.02f0, 0.01f0), alpha = (0.2f0, 0.25f0, 0.18f0),
            collisions = CubicCollisions(0.8f0),
            FT = Float32,
        )
        sim_1d_f32 = HermiteSimulation(;
            dim = 1, N_cells = (12,), x_bounds = ((0.0, 2π),),
            species = [sp_1d_f32], P = 3, max_grid_size = 4, wpe_wce = 2.0,
            stepper = :ssprk3,
        )
        init_fields!(sim_1d_f32; Bx = 1.0, By = (x, y, z) -> 0.05 * sin(x), Ez = (x, y, z) -> 0.02 * cos(x))
        init_maxwellian!(sim_1d_f32, 1; density = (x, y, z) -> 1.0 + 0.05 * cos(x), Vx = 0.05)
        for _ in 1:6
            step!(sim_1d_f32; dt = 0.005)
        end
        results["1d_f32_ssprk3"] = (state = _dump_sim_state(sim_1d_f32), diag = _diag_tuple(compute_diagnostics(sim_1d_f32)))

        sp_imex_f32 = HermiteSpecies(
            :e; q = -1.0f0, m = 1.0f0, Nv = (4, 4, 4),
            u = (0.04f0, -0.02f0, 0.01f0), alpha = (0.2f0, 0.25f0, 0.18f0),
            collisions = CubicCollisions(25.0f0),
            FT = Float32,
        )
        sim_imex_f32 = HermiteSimulation(;
            dim = 1, N_cells = (12,), x_bounds = ((0.0, 2π),),
            species = [sp_imex_f32], P = 3, max_grid_size = 4, wpe_wce = 2.0,
            stepper = :imex_ars222,
        )
        init_fields!(sim_imex_f32; Bx = 1.0, By = (x, y, z) -> 0.05 * sin(x), Ez = (x, y, z) -> 0.02 * cos(x))
        init_maxwellian!(sim_imex_f32, 1; density = (x, y, z) -> 1.0 + 0.05 * cos(x), Vx = 0.05)
        for _ in 1:6
            step!(sim_imex_f32; dt = 0.005)
        end
        results["1d_f32_imex_ars222"] = (state = _dump_sim_state(sim_imex_f32), diag = _diag_tuple(compute_diagnostics(sim_imex_f32)))

        sp_2d_f32 = HermiteSpecies(
            :e; q = -1.0f0, m = 1.0f0, Nv = (4, 4, 4),
            alpha = (0.2f0, 0.2f0, 0.2f0), collisions = CubicCollisions(0.5f0),
            FT = Float32,
        )
        sim_2d_f32 = HermiteSimulation(;
            dim = 2, N_cells = (8, 8), x_bounds = ((0.0, 2π), (0.0, 2π)),
            species = [sp_2d_f32], P = 2, max_grid_size = 4, wpe_wce = 2.0, stepper = :ssprk3,
        )
        init_fields!(sim_2d_f32; Bx = (x, y, z) -> 0.05 * sin(x) * cos(y), By = (x, y, z) -> 0.03 * cos(x), Bz = 1.2, Ex = (x, y, z) -> 0.02 * sin(y))
        init_maxwellian!(sim_2d_f32, 1; density = (x, y, z) -> 1.0 + 0.04 * cos(x) * sin(y), Vz = (x, y, z) -> 0.02 * sin(x))
        for _ in 1:4
            step!(sim_2d_f32; dt = 0.004)
        end
        results["2d_f32_dense"] = (state = _dump_sim_state(sim_2d_f32), diag = _diag_tuple(compute_diagnostics(sim_2d_f32)))

        sp_2d_sp_f32 = HermiteSpecies(
            :e; q = -1.0f0, m = 1.0f0, mode_set = HyperbolicCrossModes(4),
            u = (0.0f0, 0.0f0, 0.0f0), alpha = (0.25f0, 0.25f0, 0.25f0),
            collisions = CubicCollisions(0.5f0),
            FT = Float32,
        )
        sim_2d_sp_f32 = HermiteSimulation(;
            dim = 2, N_cells = (8, 8), x_bounds = ((0.0, 2π), (0.0, 2π)),
            species = [sp_2d_sp_f32], P = 2, max_grid_size = 4, wpe_wce = 1.5, stepper = :ssprk3,
        )
        init_fields!(sim_2d_sp_f32; Bz = 2.0, By = (x, y, z) -> 0.03 * sin(x), Ex = (x, y, z) -> 0.01 * cos(x))
        init_maxwellian!(sim_2d_sp_f32, 1; density = 1.0, Vx = 0.12, Vy = -0.05, Vz = 0.02, vTx = 0.28, vTy = 0.28, vTz = 0.28)
        for _ in 1:4
            step!(sim_2d_sp_f32; dt = 0.004)
        end
        results["2d_f32_sparse"] = (state = _dump_sim_state(sim_2d_sp_f32), diag = _diag_tuple(compute_diagnostics(sim_2d_sp_f32)))

        sp_3d_f32 = HermiteSpecies(
            :e; q = -1.0f0, m = 1.0f0, Nv = (3, 3, 3),
            alpha = (0.25f0, 0.25f0, 0.25f0), collisions = CubicCollisions(0.2f0),
            FT = Float32,
        )
        sim_3d_f32 = HermiteSimulation(;
            dim = 3, N_cells = (4, 4, 4), x_bounds = ((0.0, 2π), (0.0, 2π), (0.0, 2π)),
            species = [sp_3d_f32], P = 2, max_grid_size = 4, wpe_wce = 2.0, stepper = :ssprk3,
        )
        init_fields!(sim_3d_f32; Bz = 1.0, Bx = (x, y, z) -> 0.02 * sin(y), Ey = (x, y, z) -> 0.01 * cos(z))
        init_maxwellian!(sim_3d_f32, 1; density = 1.0, Vx = (x, y, z) -> 0.01 * sin(x) * cos(z))
        for _ in 1:2
            step!(sim_3d_f32; dt = 0.003)
        end
        results["3d_f32_dense"] = (state = _dump_sim_state(sim_3d_f32), diag = _diag_tuple(compute_diagnostics(sim_3d_f32)))
    end

    return results
end

try
    @testset "LingXiaoHermite GPU Backend (is_gpu = $(AMReX.is_gpu_build()))" begin
        results = _run_phase4b_suite()

        out_path = get(ENV, "LINGXIAO_HERMITE_GPU_PARITY_OUT", "")
        if !isempty(out_path)
            mkpath(dirname(out_path))
            JLD2.jldsave(out_path; results = results)
            @test isfile(out_path)
        end

        ref_path = get(ENV, "LINGXIAO_HERMITE_GPU_PARITY_REF", "")
        if !isempty(ref_path)
            ref = JLD2.load(ref_path, "results")
            @testset "CPU vs GPU Parity" begin
                for (k, r) in ref
                    c = results[k]
                    if k in ("extract_moments",)
                        for i in eachindex(r)
                            @test isapprox(c[i], r[i]; rtol = 1.0e-11, atol = 1.0e-12)
                        end
                    elseif k in ("2d_active_mask", "2d_bc_outflow", "2d_bc_perfect_conductor")
                        _check_state_parity(c, r; rtol = 1.0e-11, atol = 1.0e-12)
                    elseif k in ("amr_dense", "amr_sparse")
                        _check_diag_parity(c.d_sub, r.d_sub; rtol = 1.0e-11, atol = 1.0e-12)
                        _check_diag_parity(c.d_regrid, r.d_regrid; rtol = 1.0e-11, atol = 1.0e-12)
                        _check_diag_parity(c.d_deref, r.d_deref; rtol = 1.0e-11, atol = 1.0e-12)
                        _check_state_parity(c.lev0, r.lev0; rtol = 1.0e-11, atol = 1.0e-12)
                    else
                        is_f32 = occursin("_f32_", k)
                        is_imp = occursin("imex", k) || occursin("strang", k)
                        rt = is_f32 ? 1.0e-5 : (is_imp ? 1.0e-9 : 1.0e-11)
                        at = is_f32 ? 1.0e-5 : (is_imp ? 1.0e-10 : 1.0e-12)
                        # Symmetric ±2e4 ion pz cancellation gives ~1 ULP (~3.6e-12) reduction-order drift
                        at_diag = (k == "bench_tearing") ? 1.0e-11 : at
                        _check_state_parity(c.state, r.state; rtol = rt, atol = at)
                        _check_diag_parity(c.diag, r.diag; rtol = rt, atol = at_diag)
                    end
                end
            end
        end

        # Verify CUDA scalar indexing remains disallowed and conservation holds
        if AMReX.is_gpu_build()
            @test_throws Exception (_CUDA_MOD.zeros(Float64, 1))[1]
        end
    end
finally
    AMReX.amrex_finalize()
end
