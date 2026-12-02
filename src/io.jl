# ==============================================================================
# MPI-Reduced Diagnostics, AMReX Plotfiles, JLD2 Checkpoints, VTK & Callbacks
# ==============================================================================

"""
    SimulationDiagnostics

Global MPI-reduced conservation and energy diagnostics (Koshkarov Eqs. 70-71, 90-91).
"""
struct SimulationDiagnostics
    t::Float64
    step::Int
    particle_numbers::Vector{Float64}
    momentum_f::NTuple{3, Float64}
    momentum_em::NTuple{3, Float64}
    kinetic_energies::Vector{Float64}
    electric_energy::Float64
    magnetic_energy::Float64
    total_energy::Float64
    divB_l2::Float64
    gauss_err_l2::Float64
end

mutable struct _DiagEMAcc
    ee::Float64
    me::Float64
    pemx::Float64
    pemy::Float64
    pemz::Float64
    divB2::Float64
    gauss2::Float64
end

"""
    compute_diagnostics(sim) -> SimulationDiagnostics

Compute global MPI-reduced per-species particle numbers, plasma & EM momenta,
kinetic / electric / magnetic / total energies, and `∇·B` / Gauss's law L2 errors.
"""
function compute_diagnostics(sim)::SimulationDiagnostics
    if sim.grid.is_gpu
        return _gpu_compute_diagnostics(sim.grid, sim)
    end
    grid = sim.grid
    ND = ndim_spatial(grid)
    P = grid.P
    dx = AMReX.cell_sizes(grid, grid.coupling_level)
    inv_dx = AMReX.inv_cell_sizes(grid, grid.coupling_level)
    vol_x = prod(d -> dx[d] * 0.5, 1:ND)
    w_sp = spatial_node_weights(sim.basis_f64, Val(ND))
    nn = P^ND
    Ω = sim.wpe_wce
    inv_Ω2 = 1.0 / (Ω * Ω)
    inv_sqrt2 = inv(sqrt(2.0))
    sqrt2 = sqrt(2.0)

    ns = length(sim.species_states)
    part_nums = zeros(Float64, ns)
    kin_es = zeros(Float64, ns)
    loc_px = 0.0; loc_py = 0.0; loc_pz = 0.0

    for (si, st) in enumerate(sim.species_states)
        sp = st.species
        Mx, My, Mz = sp.M
        ms = Float64(sp.m)
        αx, αy, αz = Float64(sp.alpha[1]), Float64(sp.alpha[2]), Float64(sp.alpha[3])
        ux, uy, uz = Float64(sp.u[1]), Float64(sp.u[2]), Float64(sp.u[3])
        αvol = αx * αy * αz

        loc_N = 0.0
        loc_K = 0.0
        if st isa SpeciesState
            for patch in st.patches
                C = patch.C
                nx, ny, nz = length(patch.rx), length(patch.ry), length(patch.rz)
                @inbounds for kz in 1:nz, jy in 1:ny, ix in 1:nx
                    for s in 1:nn
                        ws = w_sp[s] * vol_x * αvol
                        c000 = Float64(C[1, 1, 1, s, ix, jy, kz])
                        c100 = Mx >= 2 ? Float64(C[2, 1, 1, s, ix, jy, kz]) : 0.0
                        c010 = My >= 2 ? Float64(C[1, 2, 1, s, ix, jy, kz]) : 0.0
                        c001 = Mz >= 2 ? Float64(C[1, 1, 2, s, ix, jy, kz]) : 0.0
                        c200 = Mx >= 3 ? Float64(C[3, 1, 1, s, ix, jy, kz]) : 0.0
                        c020 = My >= 3 ? Float64(C[1, 3, 1, s, ix, jy, kz]) : 0.0
                        c002 = Mz >= 3 ? Float64(C[1, 1, 3, s, ix, jy, kz]) : 0.0

                        loc_N += ws * c000
                        vx_m = ux * c000 + αx * inv_sqrt2 * c100
                        vy_m = uy * c000 + αy * inv_sqrt2 * c010
                        vz_m = uz * c000 + αz * inv_sqrt2 * c001
                        loc_px += ms * ws * vx_m
                        loc_py += ms * ws * vy_m
                        loc_pz += ms * ws * vz_m

                        v2_x = (ux^2 + 0.5 * αx^2) * c000 + sqrt2 * ux * αx * c100 + αx^2 * inv_sqrt2 * c200
                        v2_y = (uy^2 + 0.5 * αy^2) * c000 + sqrt2 * uy * αy * c010 + αy^2 * inv_sqrt2 * c020
                        v2_z = (uz^2 + 0.5 * αz^2) * c000 + sqrt2 * uz * αz * c001 + αz^2 * inv_sqrt2 * c002
                        loc_K += 0.5 * ms * ws * (v2_x + v2_y + v2_z)
                    end
                end
            end
        else
            tbl = st.table
            i000, i100, i010, i001 = tbl.idx_000, tbl.idx_100, tbl.idx_010, tbl.idx_001
            i200, i020, i002 = tbl.idx_200, tbl.idx_020, tbl.idx_002
            for patch in st.patches
                C = patch.C
                nx, ny, nz = length(patch.rx), length(patch.ry), length(patch.rz)
                @inbounds for kz in 1:nz, jy in 1:ny, ix in 1:nx
                    for s in 1:nn
                        ws = w_sp[s] * vol_x * αvol
                        c000 = i000 > 0 ? Float64(C[i000, s, ix, jy, kz]) : 0.0
                        c100 = i100 > 0 ? Float64(C[i100, s, ix, jy, kz]) : 0.0
                        c010 = i010 > 0 ? Float64(C[i010, s, ix, jy, kz]) : 0.0
                        c001 = i001 > 0 ? Float64(C[i001, s, ix, jy, kz]) : 0.0
                        c200 = i200 > 0 ? Float64(C[i200, s, ix, jy, kz]) : 0.0
                        c020 = i020 > 0 ? Float64(C[i020, s, ix, jy, kz]) : 0.0
                        c002 = i002 > 0 ? Float64(C[i002, s, ix, jy, kz]) : 0.0

                        loc_N += ws * c000
                        vx_m = ux * c000 + αx * inv_sqrt2 * c100
                        vy_m = uy * c000 + αy * inv_sqrt2 * c010
                        vz_m = uz * c000 + αz * inv_sqrt2 * c001
                        loc_px += ms * ws * vx_m
                        loc_py += ms * ws * vy_m
                        loc_pz += ms * ws * vz_m

                        v2_x = (ux^2 + 0.5 * αx^2) * c000 + sqrt2 * ux * αx * c100 + αx^2 * inv_sqrt2 * c200
                        v2_y = (uy^2 + 0.5 * αy^2) * c000 + sqrt2 * uy * αy * c010 + αy^2 * inv_sqrt2 * c020
                        v2_z = (uz^2 + 0.5 * αz^2) * c000 + sqrt2 * uz * αz * c001 + αz^2 * inv_sqrt2 * c002
                        loc_K += 0.5 * ms * ws * (v2_x + v2_y + v2_z)
                    end
                end
            end
        end
        part_nums[si] = Float64(AMReX.parallel_reduce_sum_real(loc_N))
        kin_es[si] = Float64(AMReX.parallel_reduce_sum_real(loc_K))
    end

    # Ensure rho is up to date for Gauss's law diagnostic
    compute_moments!(sim.fields, sim.species_states, grid)

    acc = _DiagEMAcc(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    D = sim.basis_f64.D

    AMReX.each_fab(sim.fields.Ex) do mfi, vbx, ex
        ey = AMReX.array4(sim.fields.Ey, mfi)
        ez = AMReX.array4(sim.fields.Ez, mfi)
        bx = AMReX.array4(sim.fields.Bx, mfi)
        by = AMReX.array4(sim.fields.By, mfi)
        bz = AMReX.array4(sim.fields.Bz, mfi)
        rho = AMReX.array4(sim.fields.rho, mfi)
        rx, ry, rz = AMReX.bounds(vbx)

        f_ee = 0.0; f_me = 0.0
        f_pemx = 0.0; f_pemy = 0.0; f_pemz = 0.0
        f_divB2 = 0.0; f_gauss2 = 0.0

        @inbounds for k in rz, j in ry, i in rx
            for s in 1:nn
                wt = w_sp[s] * vol_x
                Exv, Eyv, Ezv = ex[i, j, k, s], ey[i, j, k, s], ez[i, j, k, s]
                Bxv, Byv, Bzv = bx[i, j, k, s], by[i, j, k, s], bz[i, j, k, s]
                f_ee += 0.5 * inv_Ω2 * wt * (Exv^2 + Eyv^2 + Ezv^2)
                f_me += 0.5 * inv_Ω2 * wt * (Bxv^2 + Byv^2 + Bzv^2)
                f_pemx += inv_Ω2 * wt * (Eyv * Bzv - Ezv * Byv)
                f_pemy += inv_Ω2 * wt * (Ezv * Bxv - Exv * Bzv)
                f_pemz += inv_Ω2 * wt * (Exv * Byv - Eyv * Bxv)
            end

            # Local element-interior divergence diagnostics (for P >= 2)
            if P >= 2
                for s in 1:nn
                    wt = w_sp[s] * vol_x
                    if ND == 1
                        ax = s
                        dEx = 0.0; dBx = 0.0
                        for g in 1:P
                            dg = 2.0 * inv_dx[1] * D[ax, g]
                            dEx += dg * ex[i, j, k, g]
                            dBx += dg * bx[i, j, k, g]
                        end
                        f_divB2 += wt * dBx^2
                        f_gauss2 += wt * (dEx - Ω * rho[i, j, k, s])^2
                    elseif ND == 2
                        ax = (s - 1) % P + 1
                        ay = (s - 1) ÷ P + 1
                        divE = 0.0; divB = 0.0
                        for g in 1:P
                            dgx = 2.0 * inv_dx[1] * D[ax, g]
                            dgy = 2.0 * inv_dx[2] * D[ay, g]
                            sgx = node_index_2d(g, ay, P)
                            sgy = node_index_2d(ax, g, P)
                            divE += dgx * ex[i, j, k, sgx] + dgy * ey[i, j, k, sgy]
                            divB += dgx * bx[i, j, k, sgx] + dgy * by[i, j, k, sgy]
                        end
                        f_divB2 += wt * divB^2
                        f_gauss2 += wt * (divE - Ω * rho[i, j, k, s])^2
                    else
                        ax = (s - 1) % P + 1
                        rem = (s - 1) ÷ P
                        ay = rem % P + 1
                        az = rem ÷ P + 1
                        divE = 0.0; divB = 0.0
                        for g in 1:P
                            dgx = 2.0 * inv_dx[1] * D[ax, g]
                            dgy = 2.0 * inv_dx[2] * D[ay, g]
                            dgz = 2.0 * inv_dx[3] * D[az, g]
                            divE += dgx * ex[i, j, k, node_index_3d(g, ay, az, P)] +
                                dgy * ey[i, j, k, node_index_3d(ax, g, az, P)] +
                                dgz * ez[i, j, k, node_index_3d(ax, ay, g, P)]
                            divB += dgx * bx[i, j, k, node_index_3d(g, ay, az, P)] +
                                dgy * by[i, j, k, node_index_3d(ax, g, az, P)] +
                                dgz * bz[i, j, k, node_index_3d(ax, ay, g, P)]
                        end
                        f_divB2 += wt * divB^2
                        f_gauss2 += wt * (divE - Ω * rho[i, j, k, s])^2
                    end
                end
            end
        end

        acc.ee += f_ee
        acc.me += f_me
        acc.pemx += f_pemx
        acc.pemy += f_pemy
        acc.pemz += f_pemz
        acc.divB2 += f_divB2
        acc.gauss2 += f_gauss2
    end

    ee = Float64(AMReX.parallel_reduce_sum_real(acc.ee))
    me = Float64(AMReX.parallel_reduce_sum_real(acc.me))
    tot_e = ee + me + sum(kin_es)

    return SimulationDiagnostics(
        sim.t, sim.step,
        part_nums,
        (
            Float64(AMReX.parallel_reduce_sum_real(loc_px)),
            Float64(AMReX.parallel_reduce_sum_real(loc_py)),
            Float64(AMReX.parallel_reduce_sum_real(loc_pz)),
        ),
        (
            Float64(AMReX.parallel_reduce_sum_real(acc.pemx)),
            Float64(AMReX.parallel_reduce_sum_real(acc.pemy)),
            Float64(AMReX.parallel_reduce_sum_real(acc.pemz)),
        ),
        kin_es, ee, me, tot_e,
        sqrt(Float64(AMReX.parallel_reduce_sum_real(acc.divB2))),
        sqrt(Float64(AMReX.parallel_reduce_sum_real(acc.gauss2))),
    )
end

"""
    write_hermite_plotfile(filename::AbstractString, sim; hdf5::Bool = false)

Write cell-averaged electromagnetic fields (`Ex, Ey, Ez, Bx, By, Bz, Jx, Jy, Jz, rho`)
and per-species density & bulk velocity (`n_<name>, ux_<name>, uy_<name>, uz_<name>`)
to a native AMReX (or HDF5) plotfile.
"""
function write_hermite_plotfile(filename::AbstractString, sim; hdf5::Bool = false)
    grid = sim.grid
    ND = ndim_spatial(grid)
    P = grid.P
    nn = P^ND
    w_sp = spatial_node_weights(sim.basis_f64, Val(ND))
    inv_vol_ref = 1.0 / (2.0^ND)
    inv_sqrt2 = inv(sqrt(2.0))

    compute_moments!(sim.fields, sim.species_states, grid)

    varnames = String["Ex", "Ey", "Ez", "Bx", "By", "Bz", "Jx", "Jy", "Jz", "rho"]
    for st in sim.species_states
        nm = String(st.species.name)
        append!(varnames, ["n_$nm", "ux_$nm", "uy_$nm", "uz_$nm"])
    end

    ba = AMReX.box_array(grid, grid.coupling_level)
    dm = AMReX.dist_map(grid, grid.coupling_level)
    geom = AMReX.geometry(grid, grid.coupling_level)
    plt = AMReX.MultiFab(ba, dm, length(varnames), 0)

    mfs10 = (
        sim.fields.Ex, sim.fields.Ey, sim.fields.Ez,
        sim.fields.Bx, sim.fields.By, sim.fields.Bz,
        sim.fields.Jx, sim.fields.Jy, sim.fields.Jz,
        sim.fields.rho,
    )

    if grid.is_gpu
        _gpu_fill_hermite_plotfile!(grid, plt, sim, w_sp, inv_vol_ref)
    else
        AMReX.each_fab(plt) do mfi, vbx, dst
            gidx = Int(AMReX.grid_index(mfi))
            rx, ry, rz = AMReX.bounds(vbx)
            srcs = ntuple(c -> AMReX.array4(mfs10[c], mfi), Val(10))
            @inbounds for k in rz, j in ry, i in rx
                for c in 1:10
                    acc = 0.0
                    for s in 1:nn
                        acc += w_sp[s] * srcs[c][i, j, k, s]
                    end
                    dst[i, j, k, c] = acc * inv_vol_ref
                end
            end

            comp0 = 10
            for st in sim.species_states
                sp = st.species
                patch = st.patches[st.patch_map[gidx]]
                C = patch.C
                Mx, My, Mz = sp.M
                αx, αy, αz = Float64(sp.alpha[1]), Float64(sp.alpha[2]), Float64(sp.alpha[3])
                ux, uy, uz = Float64(sp.u[1]), Float64(sp.u[2]), Float64(sp.u[3])
                αvol = αx * αy * αz
                nx, ny, nz = length(patch.rx), length(patch.ry), length(patch.rz)
                @inbounds for kz in 1:nz, jy in 1:ny, ix in 1:nx
                    ig = first(patch.rx) + ix - 1
                    jg = first(patch.ry) + jy - 1
                    kg = first(patch.rz) + kz - 1
                    n_acc = 0.0; vx_acc = 0.0; vy_acc = 0.0; vz_acc = 0.0
                    for s in 1:nn
                        wt = w_sp[s] * inv_vol_ref * αvol
                        if st isa SpeciesState
                            c000 = Float64(C[1, 1, 1, s, ix, jy, kz])
                            c100 = Mx >= 2 ? Float64(C[2, 1, 1, s, ix, jy, kz]) : 0.0
                            c010 = My >= 2 ? Float64(C[1, 2, 1, s, ix, jy, kz]) : 0.0
                            c001 = Mz >= 2 ? Float64(C[1, 1, 2, s, ix, jy, kz]) : 0.0
                        else
                            tbl = st.table
                            c000 = tbl.idx_000 > 0 ? Float64(C[tbl.idx_000, s, ix, jy, kz]) : 0.0
                            c100 = tbl.idx_100 > 0 ? Float64(C[tbl.idx_100, s, ix, jy, kz]) : 0.0
                            c010 = tbl.idx_010 > 0 ? Float64(C[tbl.idx_010, s, ix, jy, kz]) : 0.0
                            c001 = tbl.idx_001 > 0 ? Float64(C[tbl.idx_001, s, ix, jy, kz]) : 0.0
                        end
                        n_acc += wt * c000
                        vx_acc += wt * (ux * c000 + αx * inv_sqrt2 * c100)
                        vy_acc += wt * (uy * c000 + αy * inv_sqrt2 * c010)
                        vz_acc += wt * (uz * c000 + αz * inv_sqrt2 * c001)
                    end
                    dst[ig, jg, kg, comp0 + 1] = n_acc
                    inv_n = abs(n_acc) > 1.0e-30 ? inv(n_acc) : 0.0
                    dst[ig, jg, kg, comp0 + 2] = vx_acc * inv_n
                    dst[ig, jg, kg, comp0 + 3] = vy_acc * inv_n
                    dst[ig, jg, kg, comp0 + 4] = vz_acc * inv_n
                end
                comp0 += 4
            end
        end
    end

    if hdf5
        LingXiaoIO.write_amrex_plotfile_hdf5(filename, plt, geom; varnames = varnames, time = sim.t, step = sim.step)
    else
        LingXiaoIO.write_amrex_plotfile(filename, plt, geom; varnames = varnames, time = sim.t, step = sim.step)
    end
    return filename
end

"""
    save_checkpoint(dir::AbstractString, sim)

Save simulation time, step, AMR hierarchy, EM `MultiFab`s (`VisMF`), and per-box species
Hermite coefficients into a rank-independent directory `dir`.
"""
function save_checkpoint(dir::AbstractString, sim)
    d = String(dir)
    nlev = n_levels(sim.grid)
    clev = sim.grid.coupling_level
    LingXiaoIO.save_amr_hierarchy(d, sim.grid.amr; n_levels = nlev)

    for (nm, mf) in (
            (:Ex, sim.fields.Ex), (:Ey, sim.fields.Ey), (:Ez, sim.fields.Ez),
            (:Bx, sim.fields.Bx), (:By, sim.fields.By), (:Bz, sim.fields.Bz),
        )
        LingXiaoIO.write_level_mfs!(d, mf, String(nm); lev = clev)
    end
    if sim.glm_ch > 0.0
        LingXiaoIO.write_level_mfs!(d, sim.fields.psi_B, "psi_B"; lev = clev)
    end
    if sim.glm_ce > 0.0
        LingXiaoIO.write_level_mfs!(d, sim.fields.phi_E, "phi_E"; lev = clev)
    end

    if !isempty(sim.species_states)
        st1 = sim.species_states[1]
        for patch1 in st1.patches
            gidx = patch1.grid_idx
            sp_C = [Array(st.patches[st.patch_map[gidx]].C) for st in sim.species_states]
            LingXiaoIO.save_checkpoint(joinpath(d, "species_box_$(gidx).jld2"), "species_C" => sp_C)
        end
    end

    if AMReX.parallel_ioprocessor()
        LingXiaoIO.save_checkpoint(
            joinpath(d, "meta.jld2"),
            "t" => sim.t,
            "step" => sim.step,
            "dt" => sim.dt,
            "coupling_level" => clev,
            "n_species" => length(sim.species_states),
        )
    end
    AMReX.parallel_barrier()
    return d
end

"""
    load_checkpoint!(path::AbstractString, sim; restore_hierarchy = true)

Restore simulation time, step, EM fields, and per-box Hermite coefficients into `sim` from
a rank-independent checkpoint directory (or legacy `.jld2` file).
"""
function load_checkpoint!(path::AbstractString, sim; restore_hierarchy::Bool = true)
    d = String(path)
    meta_path = joinpath(d, "meta.jld2")

    if isdir(d) && isfile(meta_path)
        meta = LingXiaoIO.load_checkpoint(meta_path)
        saved_clev = Int(meta["coupling_level"])
        if isfile(joinpath(d, "AMRHierarchy"))
            if restore_hierarchy
                LingXiaoIO.restore_amr_hierarchy!(sim.grid.amr, d)
                sim.grid.coupling_level = saved_clev
            end
            reallocate_fields!(sim)
        end
        clev = sim.grid.coupling_level
        for (nm, mf) in (
                (:Ex, sim.fields.Ex), (:Ey, sim.fields.Ey), (:Ez, sim.fields.Ez),
                (:Bx, sim.fields.Bx), (:By, sim.fields.By), (:Bz, sim.fields.Bz),
            )
            LingXiaoIO.read_level_mfs!(mf, d, String(nm); lev = clev)
        end
        if isdir(joinpath(d, "Level_$(clev)", "psi_B")) || isfile(joinpath(d, "Level_$(clev)", "psi_B_H")) || isdir(joinpath(d, "psi_B"))
            try
                LingXiaoIO.read_level_mfs!(sim.fields.psi_B, d, "psi_B"; lev = clev)
            catch
                AMReX.set_val!(sim.fields.psi_B, 0.0)
            end
        else
            AMReX.set_val!(sim.fields.psi_B, 0.0)
        end
        if isdir(joinpath(d, "Level_$(clev)", "phi_E")) || isfile(joinpath(d, "Level_$(clev)", "phi_E_H")) || isdir(joinpath(d, "phi_E"))
            try
                LingXiaoIO.read_level_mfs!(sim.fields.phi_E, d, "phi_E"; lev = clev)
            catch
                AMReX.set_val!(sim.fields.phi_E, 0.0)
            end
        else
            AMReX.set_val!(sim.fields.phi_E, 0.0)
        end
        fill_em_ghosts!(sim.fields, sim.grid; bc_type = sim.bc_type, glm_B = sim.glm_ch > 0.0, glm_E = sim.glm_ce > 0.0)

        if !isempty(sim.species_states)
            st1 = sim.species_states[1]
            for patch1 in st1.patches
                gidx = patch1.grid_idx
                box_path = joinpath(d, "species_box_$(gidx).jld2")
                isfile(box_path) || throw(ArgumentError("Missing Hermite box checkpoint: $box_path"))
                sp_C = LingXiaoIO.load_checkpoint(box_path)["species_C"]
                for (s, st) in enumerate(sim.species_states)
                    copyto!(st.patches[st.patch_map[gidx]].C, sp_C[s])
                end
            end
        end

        sim.t = Float64(meta["t"])
        sim.step = Int(meta["step"])
        sim.dt = Float64(meta["dt"])
        sim.rk_cache.fsal_valid[] = false
        return sim
    end

    # Legacy single/per-rank .jld2 checkpoint fallback
    nprocs = Int(AMReX.parallel_nprocs())
    rank = Int(AMReX.parallel_myproc())
    fpath = isfile(d) ? d : (nprocs > 1 ? "$(d).rank$(rank).jld2" : d)
    data = LingXiaoIO.load_checkpoint(fpath)
    sim.t = Float64(data["t"])
    sim.step = Int(data["step"])
    sim.dt = Float64(data["dt"])
    em_data = data["em"]

    if sim.grid.is_gpu
        _gpu_load_legacy_em_mfs!(sim.grid, sim.fields, em_data)
    else
        for (nm, mf) in (
                (:Ex, sim.fields.Ex), (:Ey, sim.fields.Ey), (:Ez, sim.fields.Ez),
                (:Bx, sim.fields.Bx), (:By, sim.fields.By), (:Bz, sim.fields.Bz),
            )
            arrs = em_data[nm]
            idx = 0
            AMReX.each_fab(mf) do _, vbx, arr
                idx += 1
                rx, ry, rz = AMReX.bounds(vbx)
                arr[rx, ry, rz, :] .= arrs[idx]
            end
        end
    end

    sp_data = data["species_C"]
    for (s, st) in enumerate(sim.species_states), (p, patch) in enumerate(st.patches)
        copyto!(patch.C, sp_data[s][p])
    end
    sim.rk_cache.fsal_valid[] = false
    return sim
end

"""
    write_vtk_fields(filename::AbstractString, sim)

Export cell-averaged electromagnetic fields across all MPI ranks on a uniform grid to
a VTK rectilinear grid (`.vtr`) file via `LingXiaoIO.write_vtk_rectilinear` (written on the
I/O processor).
"""
function write_vtk_fields(filename::AbstractString, sim)
    grid = sim.grid
    ND = ndim_spatial(grid)
    P = grid.P
    nn = P^ND
    w_sp = spatial_node_weights(sim.basis_f64, Val(ND))
    inv_vol_ref = 1.0 / (2.0^ND)
    nx, ny, nz = grid.n_cells
    dx = AMReX.cell_sizes(grid, grid.coupling_level)
    plo = grid.prob_lo

    xs = [plo[1] + (i - 0.5) * dx[1] for i in 1:nx]
    ys = [plo[2] + (j - 0.5) * dx[2] for j in 1:ny]
    zs = [plo[3] + (k - 0.5) * dx[3] for k in 1:nz]

    function _gather_avg(mf)
        if grid.is_gpu
            return _gpu_gather_cell_avg(grid, mf, w_sp, inv_vol_ref)
        end
        out = zeros(Float64, nx, ny, nz)
        AMReX.each_fab(mf) do _, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx
                acc = 0.0
                for s in 1:nn
                    acc += w_sp[s] * arr[i, j, k, s]
                end
                out[i + 1, j + 1, k + 1] = acc * inv_vol_ref
            end
        end
        AMReX.parallel_reduce_sum_real_vec!(vec(out))
        return out
    end

    ex_arr = _gather_avg(sim.fields.Ex)
    ey_arr = _gather_avg(sim.fields.Ey)
    ez_arr = _gather_avg(sim.fields.Ez)
    bx_arr = _gather_avg(sim.fields.Bx)
    by_arr = _gather_avg(sim.fields.By)
    bz_arr = _gather_avg(sim.fields.Bz)

    if AMReX.parallel_ioprocessor()
        LingXiaoIO.write_vtk_rectilinear(
            String(filename),
            (xs, ys, zs),
            [
                "Ex" => ex_arr, "Ey" => ey_arr, "Ez" => ez_arr,
                "Bx" => bx_arr, "By" => by_arr, "Bz" => bz_arr,
            ],
        )
    end
    AMReX.parallel_barrier()
    return filename
end

# ------------------------------------------------------------------------------
# Callbacks (backed by LingXiaoIO.EventSchedule, subtyping LingXiaoBase.AbstractCallback)
# ------------------------------------------------------------------------------

"Print periodic diagnostic summaries (`t, dt, E_tot, E_EM, E_kin, divB`) according to `schedule`."
struct SummaryCallback{IOType <: IO} <: AbstractCallback
    schedule::LingXiaoIO.EventSchedule
    io::IOType
    SummaryCallback(
        interval::Int = 50;
        io::IOType = stdout,
        schedule::LingXiaoIO.EventSchedule = LingXiaoIO.EventSchedule(; dn = interval),
    ) where {IOType <: IO} = new{IOType}(schedule, io)
end

function (cb::SummaryCallback)(sim; force::Bool = false)
    if LingXiaoIO.should_trigger!(cb.schedule, sim.step, sim.t; force = force)
        d = compute_diagnostics(sim)
        if AMReX.parallel_ioprocessor()
            @printf(
                cb.io,
                "step=%6d  t=%10.4f  dt=%9.3e  E_tot=%12.6e  E_EM=%12.6e  E_kin=%12.6e  divB=%9.2e\n",
                d.step, d.t, sim.dt, d.total_energy, d.electric_energy + d.magnetic_energy,
                sum(d.kinetic_energies), d.divB_l2,
            )
            flush(cb.io)
        end
    end
    return nothing
end

"Write native or HDF5 AMReX plotfiles according to `schedule`."
struct PlotfileCallback <: AbstractCallback
    prefix::String
    schedule::LingXiaoIO.EventSchedule
    hdf5::Bool
    PlotfileCallback(
        prefix::AbstractString = "plt",
        interval::Int = 100;
        hdf5::Bool = false,
        schedule::LingXiaoIO.EventSchedule = LingXiaoIO.EventSchedule(; dn = interval),
    ) = new(String(prefix), schedule, hdf5)
end

function (cb::PlotfileCallback)(sim; force::Bool = false)
    if LingXiaoIO.should_trigger!(cb.schedule, sim.step, sim.t; force = force)
        fname = @sprintf("%s%06d", cb.prefix, sim.step)
        write_hermite_plotfile(fname, sim; hdf5 = cb.hdf5)
    end
    return nothing
end

"Save rank-independent directory checkpoints according to `schedule`."
struct CheckpointCallback <: AbstractCallback
    prefix::String
    schedule::LingXiaoIO.EventSchedule
    CheckpointCallback(
        prefix::AbstractString = "chk",
        interval::Int = 500;
        schedule::LingXiaoIO.EventSchedule = LingXiaoIO.EventSchedule(; dn = interval),
    ) = new(String(prefix), schedule)
end

function (cb::CheckpointCallback)(sim; force::Bool = false)
    if LingXiaoIO.should_trigger!(cb.schedule, sim.step, sim.t; force = force)
        fname = @sprintf("%s%06d", cb.prefix, sim.step)
        save_checkpoint(fname, sim)
    end
    return nothing
end

"""
    AdaptiveBasisCallback(interval = 20; delta_u = 0.25, delta_alpha = 0.2,
                          min_alpha = 1e-6, adapt_u = true, adapt_alpha = true,
                          schedule = LingXiaoIO.EventSchedule(; dn = interval))

Periodically check global species drift and thermal spreads and conservatively
remap Hermite basis parameters `(u, alpha)` via [`adapt_hermite_basis!`](@ref).
"""
struct AdaptiveBasisCallback <: AbstractCallback
    schedule::LingXiaoIO.EventSchedule
    delta_u::Float64
    delta_alpha::Float64
    min_alpha::Float64
    adapt_u::Bool
    adapt_alpha::Bool
    function AdaptiveBasisCallback(
            interval::Int = 20;
            delta_u::Real = 0.25,
            delta_alpha::Real = 0.2,
            min_alpha::Real = 1.0e-6,
            adapt_u::Bool = true,
            adapt_alpha::Bool = true,
            schedule::LingXiaoIO.EventSchedule = LingXiaoIO.EventSchedule(; dn = interval),
        )
        return new(schedule, Float64(delta_u), Float64(delta_alpha), Float64(min_alpha), adapt_u, adapt_alpha)
    end
end

function (cb::AdaptiveBasisCallback)(sim; force::Bool = false)
    if !force && LingXiaoIO.should_trigger!(cb.schedule, sim.step, sim.t; force = false)
        adapt_hermite_basis!(
            sim;
            delta_u = cb.delta_u, delta_alpha = cb.delta_alpha,
            min_alpha = cb.min_alpha, adapt_u = cb.adapt_u, adapt_alpha = cb.adapt_alpha,
        )
    end
    return nothing
end
