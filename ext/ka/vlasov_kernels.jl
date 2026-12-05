# CUDA/KA kernels for SpeciesState & SparseSpeciesState allocation,
# face-trace exchange (D2D local copies, chunked MPI trace_mf, domain BCs),
# AW Hermite-DG Vlasov RHS, and node-local stiff implicit IMEX/Strang solvers.

# ---------------------------------------------------------------------------
# Species State Allocation on GPU + Uncovered Face Detection
# ---------------------------------------------------------------------------

function _gpu_build_uncovered_faces(
        grid::LH.HermiteGrid{ND},
        patches::AbstractVector{<:LH._AbstractSpeciesPatch{ND}},
        pmap::Dict{Int, Int},
        ba::AMReX.JlBoxArray,
        dm::AMReX.JlDistributionMapping,
        geom::AMReX.JlGeometry,
    )::Vector{LH._UncoveredFace} where {ND}
    faces = LH._UncoveredFace[]
    cover_mf = AMReX.MultiFab(ba, dm, 1, 1)
    AMReX.set_val!(cover_mf, 0.0)
    LH._gpu_fill_valid_const!(grid, cover_mf, 1.0)
    AMReX.fill_boundary!(cover_mf, geom)

    h_cov = AMReX.pinned_multifab(cover_mf)
    AMReX.copy_mf_to_host!(h_cov, cover_mf; scomp = 0, dcomp = 0, ncomp = 1, nghost = -1, sync = true)
    AMReX.each_fab(h_cov) do mfi, vbx, arr
        p_idx = pmap[Int(AMReX.grid_index(mfi))]
        _ = patches[p_idx]
        rx, ry, rz = AMReX.bounds(vbx)
        nx, ny, nz = length(rx), length(ry), length(rz)
        @inbounds begin
            for t2 in 1:nz, t1 in 1:ny
                jg = first(ry) + t1 - 1
                kg = first(rz) + t2 - 1
                arr[first(rx) - 1, jg, kg, 1] < 0.5 && push!(faces, LH._UncoveredFace(p_idx, 1, false, t1, t2))
                arr[last(rx) + 1, jg, kg, 1] < 0.5 && push!(faces, LH._UncoveredFace(p_idx, 1, true, t1, t2))
            end
            if ND >= 2
                for t2 in 1:nz, t1 in 1:nx
                    ig = first(rx) + t1 - 1
                    kg = first(rz) + t2 - 1
                    arr[ig, first(ry) - 1, kg, 1] < 0.5 && push!(faces, LH._UncoveredFace(p_idx, 2, false, t1, t2))
                    arr[ig, last(ry) + 1, kg, 1] < 0.5 && push!(faces, LH._UncoveredFace(p_idx, 2, true, t1, t2))
                end
            end
            if ND == 3
                for t2 in 1:ny, t1 in 1:nx
                    ig = first(rx) + t1 - 1
                    jg = first(ry) + t2 - 1
                    arr[ig, jg, first(rz) - 1, 1] < 0.5 && push!(faces, LH._UncoveredFace(p_idx, 3, false, t1, t2))
                    arr[ig, jg, last(rz) + 1, 1] < 0.5 && push!(faces, LH._UncoveredFace(p_idx, 3, true, t1, t2))
                end
            end
        end
    end
    return faces
end

function _alloc_gpu_dense_patch(
        backend, gidx::Int, rx::UnitRange{Int}, ry::UnitRange{Int}, rz::UnitRange{Int},
        P::Int, nn::Int, nf::Int, Mx::Int, My::Int, Mz::Int, ::Type{FT}, ::Val{ND},
    ) where {ND, FT <: AbstractFloat}
    nx, ny, nz = length(rx), length(ry), length(rz)
    C = KA.zeros(backend, FT, Mx, My, Mz, nn, nx, ny, nz)
    C0 = KA.zeros(backend, FT, Mx, My, Mz, nn, nx, ny, nz)
    rhs = KA.zeros(backend, FT, Mx, My, Mz, nn, nx, ny, nz)
    x_lo = KA.zeros(backend, FT, Mx, My, Mz, nf, ny, nz)
    x_hi = KA.zeros(backend, FT, Mx, My, Mz, nf, ny, nz)
    y_lo = ND >= 2 ? KA.zeros(backend, FT, Mx, My, Mz, nf, nx, nz) : KA.zeros(backend, FT, 0, 0, 0, 0, 0, 0)
    y_hi = ND >= 2 ? KA.zeros(backend, FT, Mx, My, Mz, nf, nx, nz) : KA.zeros(backend, FT, 0, 0, 0, 0, 0, 0)
    z_lo = ND == 3 ? KA.zeros(backend, FT, Mx, My, Mz, nf, nx, ny) : KA.zeros(backend, FT, 0, 0, 0, 0, 0, 0)
    z_hi = ND == 3 ? KA.zeros(backend, FT, Mx, My, Mz, nf, nx, ny) : KA.zeros(backend, FT, 0, 0, 0, 0, 0, 0)
    return LH.SpeciesPatch{ND, FT}(
        gidx, rx, ry, rz, P, nn, nf, C, C0, rhs, x_lo, x_hi, y_lo, y_hi, z_lo, z_hi,
    )
end

function LH._gpu_make_species_state(
        grid::LH.HermiteGrid{ND},
        species::LH.HermiteSpecies{FT},
        chunk_h::Int,
    )::LH.SpeciesState{ND, FT} where {ND, FT <: AbstractFloat}
    P = grid.P
    nn = P^ND
    nf = ND == 1 ? 1 : P^(ND - 1)
    Mx, My, Mz = species.M
    nh = Mx * My * Mz
    ch = min(nh, max(1, chunk_h))

    ba = AMReX.box_array(grid, grid.coupling_level)
    dm = AMReX.dist_map(grid, grid.coupling_level)
    trace_mf = AMReX.MultiFab(ba, dm, 2 * nf * ch, 1)
    AMReX.set_val!(trace_mf, 0.0)
    backend = _ensure_grid_backend(grid, trace_mf)

    raw = AMReX._collect_raw_fab_batch(trace_mf)
    PT = typeof(_alloc_gpu_dense_patch(backend, 0, 1:0, 1:0, 1:0, P, nn, nf, Mx, My, Mz, FT, Val(ND)))
    patches = Vector{PT}(undef, length(raw))
    pmap = Dict{Int, Int}()
    for k in eachindex(raw)
        e = raw[k]
        rx = Int(e.valid_lo0):(Int(e.valid_lo0) + Int(e.valid_nx) - 1)
        ry = Int(e.valid_lo1):(Int(e.valid_lo1) + Int(e.valid_ny) - 1)
        rz = Int(e.valid_lo2):(Int(e.valid_lo2) + Int(e.valid_nz) - 1)
        pk = _alloc_gpu_dense_patch(backend, Int(e.gid), rx, ry, rz, P, nn, nf, Mx, My, Mz, FT, Val(ND))
        patches[k] = pk
        pmap[pk.grid_idx] = k
    end

    local_copies = LH._build_local_face_copies(patches, grid)
    geom = AMReX.geometry(grid, grid.coupling_level)
    uncovered = _gpu_build_uncovered_faces(grid, patches, pmap, ba, dm, geom)
    return LH.SpeciesState{ND, FT}(species, patches, pmap, ch, trace_mf, local_copies, uncovered)
end

function _alloc_gpu_sparse_patch(
        backend, gidx::Int, rx::UnitRange{Int}, ry::UnitRange{Int}, rz::UnitRange{Int},
        P::Int, nn::Int, nf::Int, nm::Int, ::Type{FT}, ::Val{ND},
    ) where {ND, FT <: AbstractFloat}
    nx, ny, nz = length(rx), length(ry), length(rz)
    C = KA.zeros(backend, FT, nm, nn, nx, ny, nz)
    C0 = KA.zeros(backend, FT, nm, nn, nx, ny, nz)
    rhs = KA.zeros(backend, FT, nm, nn, nx, ny, nz)
    x_lo = KA.zeros(backend, FT, nm, nf, ny, nz)
    x_hi = KA.zeros(backend, FT, nm, nf, ny, nz)
    y_lo = ND >= 2 ? KA.zeros(backend, FT, nm, nf, nx, nz) : KA.zeros(backend, FT, 0, 0, 0, 0)
    y_hi = ND >= 2 ? KA.zeros(backend, FT, nm, nf, nx, nz) : KA.zeros(backend, FT, 0, 0, 0, 0)
    z_lo = ND == 3 ? KA.zeros(backend, FT, nm, nf, nx, ny) : KA.zeros(backend, FT, 0, 0, 0, 0)
    z_hi = ND == 3 ? KA.zeros(backend, FT, nm, nf, nx, ny) : KA.zeros(backend, FT, 0, 0, 0, 0)
    return LH.SparseSpeciesPatch{ND, FT}(
        gidx, rx, ry, rz, P, nn, nf, C, C0, rhs, x_lo, x_hi, y_lo, y_hi, z_lo, z_hi,
    )
end

function LH._gpu_make_sparse_species_state(
        grid::LH.HermiteGrid{ND},
        species::LH.HermiteSpecies{FT},
        chunk_h::Int,
    )::LH.SparseSpeciesState{ND, FT} where {ND, FT <: AbstractFloat}
    tbl = species.mode_table
    tbl === nothing && throw(ArgumentError("SparseSpeciesState requires species built with a compressed mode_set"))
    P = grid.P
    nn = P^ND
    nf = ND == 1 ? 1 : P^(ND - 1)
    nm = tbl.n_modes
    ch = min(nm, max(1, chunk_h))

    ba = AMReX.box_array(grid, grid.coupling_level)
    dm = AMReX.dist_map(grid, grid.coupling_level)
    trace_mf = AMReX.MultiFab(ba, dm, 2 * nf * ch, 1)
    AMReX.set_val!(trace_mf, 0.0)
    backend = _ensure_grid_backend(grid, trace_mf)

    raw = AMReX._collect_raw_fab_batch(trace_mf)
    PT = typeof(_alloc_gpu_sparse_patch(backend, 0, 1:0, 1:0, 1:0, P, nn, nf, nm, FT, Val(ND)))
    patches = Vector{PT}(undef, length(raw))
    pmap = Dict{Int, Int}()
    for k in eachindex(raw)
        e = raw[k]
        rx = Int(e.valid_lo0):(Int(e.valid_lo0) + Int(e.valid_nx) - 1)
        ry = Int(e.valid_lo1):(Int(e.valid_lo1) + Int(e.valid_ny) - 1)
        rz = Int(e.valid_lo2):(Int(e.valid_lo2) + Int(e.valid_nz) - 1)
        pk = _alloc_gpu_sparse_patch(backend, Int(e.gid), rx, ry, rz, P, nn, nf, nm, FT, Val(ND))
        patches[k] = pk
        pmap[pk.grid_idx] = k
    end

    local_copies = LH._build_local_face_copies(patches, grid)
    geom = AMReX.geometry(grid, grid.coupling_level)
    uncovered = _gpu_build_uncovered_faces(grid, patches, pmap, ba, dm, geom)
    crates_1d = FT[species.coll_rate[n + 1, m + 1, p + 1] for (n, m, p) in tbl.modes]
    ap_fib, an_fib = LH.build_fiber_streaming_matrices(species.M, species.u, species.alpha)
    return LH.SparseSpeciesState{ND, FT}(
        species, tbl, patches, pmap, ch, trace_mf, local_copies, uncovered,
        crates_1d, ap_fib, an_fib,
    )
end

# ---------------------------------------------------------------------------
# Face-Trace Exchange (D2D Local Copies, MPI MultiFab Halo, Domain BCs)
# ---------------------------------------------------------------------------

@kernel function _local_face_copy_kernel!(
        dst_nbr, @Const(C_src),
        @Const(axis::Int), @Const(side::Int),
        @Const(P::Int), @Const(nf::Int), @Const(nh::Int), @Const(nn::Int),
        @Const(n1::Int), @Const(n2::Int),
        @Const(d1_0::Int), @Const(s1_0::Int),
        @Const(d2_0::Int), @Const(s2_0::Int),
        @Const(sc::Int),
        @Const(nx_s::Int), @Const(ny_s::Int),
        @Const(d_nt1::Int),
        ::Val{ND},
    ) where {ND}
    tid = Int(@index(Global, Linear))
    tot = nh * nf * n1 * n2
    if tid <= tot
        h = (tid - 1) % nh + 1
        rem1 = (tid - 1) ÷ nh
        f = rem1 % nf + 1
        rem2 = rem1 ÷ nf
        j1 = rem2 % n1 + 1
        j2 = rem2 ÷ n1 + 1
        sp_src = _face_to_vol_node_gpu(axis, side, f, P, Val(ND))
        src_cell_lin = if axis == 1
            (sc - 1) + nx_s * ((s1_0 + j1 - 1) + ny_s * (s2_0 + j2 - 1))
        elseif axis == 2
            (s1_0 + j1 - 1) + nx_s * ((sc - 1) + ny_s * (s2_0 + j2 - 1))
        else
            (s1_0 + j1 - 1) + nx_s * ((s2_0 + j2 - 1) + ny_s * (sc - 1))
        end
        src_idx = ((sp_src - 1) + nn * src_cell_lin) * nh + h
        dst_idx = ((f - 1) + nf * ((d1_0 + j1 - 1) + d_nt1 * (d2_0 + j2 - 1))) * nh + h
        @inbounds dst_nbr[dst_idx] = C_src[src_idx]
    end
end

@kernel function _pack_trace_chunk_kernel!(
        @Const(mf_e), @Const(fab_idx::Int), @Const(C),
        @Const(rx_lo::Int), @Const(ry_lo::Int), @Const(rz_lo::Int),
        @Const(nx::Int), @Const(ny::Int), @Const(nz::Int),
        @Const(axis::Int), @Const(c0::Int), @Const(nc::Int), @Const(hi_offset::Int),
        @Const(P::Int), @Const(nf::Int), @Const(nh::Int), @Const(nn::Int),
        ::Val{ND},
    ) where {ND}
    tid = Int(@index(Global, Linear))
    n1 = axis == 1 ? ny : nx
    n2 = axis == 3 ? ny : nz
    tot = nc * nf * n1 * n2
    if tid <= tot
        h_loc = (tid - 1) % nc + 1
        rem1 = (tid - 1) ÷ nc
        f = rem1 % nf + 1
        rem2 = rem1 ÷ nf
        j1 = rem2 % n1 + 1
        j2 = rem2 ÷ n1 + 1
        sp_lo = _face_to_vol_node_gpu(axis, 1, f, P, Val(ND))
        sp_hi = _face_to_vol_node_gpu(axis, P, f, P, Val(ND))
        h_abs = c0 + h_loc - 1
        base_lo = (f - 1) * nc + h_loc
        base_hi = hi_offset + base_lo
        arr = @inbounds mf_e[fab_idx].arr

        if axis == 1
            jg = ry_lo + j1 - 1
            kg = rz_lo + j2 - 1
            yz_off = nx * ((j1 - 1) + ny * (j2 - 1))
            c_lo_idx = ((sp_lo - 1) + nn * yz_off) * nh + h_abs
            c_hi_idx = ((sp_hi - 1) + nn * ((nx - 1) + yz_off)) * nh + h_abs
            @inbounds begin
                arr[rx_lo, jg, kg, base_lo] = Float64(C[c_lo_idx])
                arr[rx_lo + nx - 1, jg, kg, base_hi] = Float64(C[c_hi_idx])
            end
        elseif axis == 2
            ig = rx_lo + j1 - 1
            kg = rz_lo + j2 - 1
            lo_off = (j1 - 1) + nx * (ny * (j2 - 1))
            hi_off = (j1 - 1) + nx * ((ny - 1) + ny * (j2 - 1))
            c_lo_idx = ((sp_lo - 1) + nn * lo_off) * nh + h_abs
            c_hi_idx = ((sp_hi - 1) + nn * hi_off) * nh + h_abs
            @inbounds begin
                arr[ig, ry_lo, kg, base_lo] = Float64(C[c_lo_idx])
                arr[ig, ry_lo + ny - 1, kg, base_hi] = Float64(C[c_hi_idx])
            end
        else
            ig = rx_lo + j1 - 1
            jg = ry_lo + j2 - 1
            lo_off = (j1 - 1) + nx * (j2 - 1)
            hi_off = lo_off + nx * ny * (nz - 1)
            c_lo_idx = ((sp_lo - 1) + nn * lo_off) * nh + h_abs
            c_hi_idx = ((sp_hi - 1) + nn * hi_off) * nh + h_abs
            @inbounds begin
                arr[ig, jg, rz_lo, base_lo] = Float64(C[c_lo_idx])
                arr[ig, jg, rz_lo + nz - 1, base_hi] = Float64(C[c_hi_idx])
            end
        end
    end
end

@kernel function _unpack_trace_chunk_kernel!(
        lo_nbr, hi_nbr, @Const(mf_e), @Const(fab_idx::Int),
        @Const(rx_lo::Int), @Const(ry_lo::Int), @Const(rz_lo::Int),
        @Const(nx::Int), @Const(ny::Int), @Const(nz::Int),
        @Const(axis::Int), @Const(c0::Int), @Const(nc::Int), @Const(hi_offset::Int),
        @Const(nf::Int), @Const(nh::Int),
        ::Type{FT},
    ) where {FT}
    tid = Int(@index(Global, Linear))
    n1 = axis == 1 ? ny : nx
    n2 = axis == 3 ? ny : nz
    tot = nc * nf * n1 * n2
    if tid <= tot
        h_loc = (tid - 1) % nc + 1
        rem1 = (tid - 1) ÷ nc
        f = rem1 % nf + 1
        rem2 = rem1 ÷ nf
        j1 = rem2 % n1 + 1
        j2 = rem2 ÷ n1 + 1
        nbr_idx = ((f - 1) + nf * ((j1 - 1) + n1 * (j2 - 1))) * nh + c0 + h_loc - 1
        base_lo = (f - 1) * nc + h_loc
        base_hi = hi_offset + base_lo
        arr = @inbounds mf_e[fab_idx].arr

        if axis == 1
            jg = ry_lo + j1 - 1
            kg = rz_lo + j2 - 1
            @inbounds begin
                lo_nbr[nbr_idx] = FT(arr[rx_lo - 1, jg, kg, base_hi])
                hi_nbr[nbr_idx] = FT(arr[rx_lo + nx, jg, kg, base_lo])
            end
        elseif axis == 2
            ig = rx_lo + j1 - 1
            kg = rz_lo + j2 - 1
            @inbounds begin
                lo_nbr[nbr_idx] = FT(arr[ig, ry_lo - 1, kg, base_hi])
                hi_nbr[nbr_idx] = FT(arr[ig, ry_lo + ny, kg, base_lo])
            end
        else
            ig = rx_lo + j1 - 1
            jg = ry_lo + j2 - 1
            @inbounds begin
                lo_nbr[nbr_idx] = FT(arr[ig, jg, rz_lo - 1, base_hi])
                hi_nbr[nbr_idx] = FT(arr[ig, jg, rz_lo + nz, base_lo])
            end
        end
    end
end

@kernel function _fill_domain_trace_dense_kernel!(
        nbr, @Const(C),
        @Const(cell_fixed::Int), @Const(axis::Int), @Const(side::Int),
        @Const(P::Int), @Const(nf::Int), @Const(nx::Int), @Const(ny::Int), @Const(nz::Int),
        @Const(Mx::Int), @Const(My::Int), @Const(Mz::Int),
        @Const(is_ref::Bool), ::Val{ND}, ::Type{FT},
    ) where {ND, FT}
    tid = Int(@index(Global, Linear))
    nh = Mx * My * Mz
    n1 = axis == 1 ? ny : nx
    n2 = axis == 3 ? ny : nz
    tot = nh * nf * n1 * n2
    if tid <= tot
        h = (tid - 1) % nh + 1
        rem1 = (tid - 1) ÷ nh
        f = rem1 % nf + 1
        rem2 = rem1 ÷ nf
        j1 = rem2 % n1 + 1
        j2 = rem2 ÷ n1 + 1

        n = (h - 1) % Mx + 1
        remh = (h - 1) ÷ Mx
        m = remh % My + 1
        p = remh ÷ My + 1
        sgn = if is_ref && ((axis == 1 && iseven(n)) || (axis == 2 && iseven(m)) || (axis == 3 && iseven(p)))
            -one(FT)
        else
            one(FT)
        end
        sp = _face_to_vol_node_gpu(axis, side, f, P, Val(ND))
        @inbounds if axis == 1
            nbr[n, m, p, f, j1, j2] = sgn * C[n, m, p, sp, cell_fixed, j1, j2]
        elseif axis == 2
            nbr[n, m, p, f, j1, j2] = sgn * C[n, m, p, sp, j1, cell_fixed, j2]
        else
            nbr[n, m, p, f, j1, j2] = sgn * C[n, m, p, sp, j1, j2, cell_fixed]
        end
    end
end

@kernel function _fill_domain_trace_sparse_kernel!(
        nbr, @Const(C), @Const(modes),
        @Const(cell_fixed::Int), @Const(axis::Int), @Const(side::Int),
        @Const(P::Int), @Const(nf::Int), @Const(nh::Int),
        @Const(nx::Int), @Const(ny::Int), @Const(nz::Int),
        @Const(is_ref::Bool), ::Val{ND}, ::Type{FT},
    ) where {ND, FT}
    tid = Int(@index(Global, Linear))
    n1 = axis == 1 ? ny : nx
    n2 = axis == 3 ? ny : nz
    tot = nh * nf * n1 * n2
    if tid <= tot
        h = (tid - 1) % nh + 1
        rem1 = (tid - 1) ÷ nh
        f = rem1 % nf + 1
        rem2 = rem1 ÷ nf
        j1 = rem2 % n1 + 1
        j2 = rem2 ÷ n1 + 1
        md = @inbounds modes[h]
        sgn = if is_ref && isodd(Int(md[axis]))
            -one(FT)
        else
            one(FT)
        end
        sp = _face_to_vol_node_gpu(axis, side, f, P, Val(ND))
        @inbounds if axis == 1
            nbr[h, f, j1, j2] = sgn * C[h, sp, cell_fixed, j1, j2]
        elseif axis == 2
            nbr[h, f, j1, j2] = sgn * C[h, sp, j1, cell_fixed, j2]
        else
            nbr[h, f, j1, j2] = sgn * C[h, sp, j1, j2, cell_fixed]
        end
    end
end

function LH._gpu_exchange_face_traces!(
        grid::LH.HermiteGrid{ND},
        state::LH.AbstractSpeciesState{ND, FT},
        bc_type::Symbol,
        ext_trace_bc_cb,
    )::Nothing where {ND, FT <: AbstractFloat}
    backend = _ensure_grid_backend(grid, state.trace_mf)
    P = grid.P
    nf = ND == 1 ? 1 : P^(ND - 1)
    nh = state isa LH.SpeciesState ? LH.n_hermite(state.species) : state.table.n_modes
    per = grid.is_periodic

    _with_ext_stream(; sync_on_exit = false) do
        if Int(AMReX.parallel_nprocs()) == 1
            patches = state.patches
            for d in state.local_copies
                dst_p = patches[d.dst_patch]
                src_p = patches[d.src_patch]
                n1 = length(d.dst_t1)
                n2 = length(d.dst_t2)
                tot = nh * nf * n1 * n2
                tot == 0 && continue
                nx_s, ny_s = length(src_p.rx), length(src_p.ry)
                d_nt1 = d.axis == 1 ? length(dst_p.ry) : length(dst_p.rx)
                nbr = if d.axis == 1
                    d.dst_is_hi ? dst_p.x_hi_nbr : dst_p.x_lo_nbr
                elseif d.axis == 2
                    d.dst_is_hi ? dst_p.y_hi_nbr : dst_p.y_lo_nbr
                else
                    d.dst_is_hi ? dst_p.z_hi_nbr : dst_p.z_lo_nbr
                end
                side = d.dst_is_hi ? 1 : P
                _local_face_copy_kernel!(backend, 256)(
                    nbr, src_p.C, d.axis, side, P, nf, nh, dst_p.n_nodes,
                    n1, n2, first(d.dst_t1) - 1, first(d.src_t1) - 1,
                    first(d.dst_t2) - 1, first(d.src_t2) - 1,
                    d.src_cell, nx_s, ny_s, d_nt1, Val(ND);
                    ndrange = tot,
                )
            end
        else
            ch = state.chunk_h
            geom = AMReX.geometry(grid, grid.coupling_level)
            mf = state.trace_mf
            d_mf = _get_desc(mf)
            gid_map = _gid_to_fab_map(mf)
            for ax in 1:ND
                c0 = 1
                while c0 <= nh
                    c1 = min(nh, c0 + ch - 1)
                    nc = c1 - c0 + 1
                    hi_offset = nf * nc
                    for patch in state.patches
                        fab_idx = gid_map[patch.grid_idx]
                        nx, ny, nz = length(patch.rx), length(patch.ry), length(patch.rz)
                        n1 = ax == 1 ? ny : nx
                        n2 = ax == 3 ? ny : nz
                        tot = nc * nf * n1 * n2
                        tot == 0 && continue
                        _pack_trace_chunk_kernel!(backend, 256)(
                            d_mf.entries, fab_idx, patch.C,
                            first(patch.rx), first(patch.ry), first(patch.rz),
                            nx, ny, nz, ax, c0, nc, hi_offset, P, nf, nh, patch.n_nodes, Val(ND);
                            ndrange = tot,
                        )
                    end
                    AMReX.fill_boundary!(mf, geom)
                    for patch in state.patches
                        fab_idx = gid_map[patch.grid_idx]
                        nx, ny, nz = length(patch.rx), length(patch.ry), length(patch.rz)
                        n1 = ax == 1 ? ny : nx
                        n2 = ax == 3 ? ny : nz
                        tot = nc * nf * n1 * n2
                        tot == 0 && continue
                        lo_nbr = ax == 1 ? patch.x_lo_nbr : (ax == 2 ? patch.y_lo_nbr : patch.z_lo_nbr)
                        hi_nbr = ax == 1 ? patch.x_hi_nbr : (ax == 2 ? patch.y_hi_nbr : patch.z_hi_nbr)
                        _unpack_trace_chunk_kernel!(backend, 256)(
                            lo_nbr, hi_nbr, d_mf.entries, fab_idx,
                            first(patch.rx), first(patch.ry), first(patch.rz),
                            nx, ny, nz, ax, c0, nc, hi_offset, nf, nh, FT;
                            ndrange = tot,
                        )
                    end
                    c0 = c1 + 1
                end
            end
        end

        if ext_trace_bc_cb !== nothing
            ext_trace_bc_cb(state, grid)
        elseif !all(per)
            drx, dry, drz = grid.dom_bounds
            xlo, xhi = first(drx), last(drx)
            ylo, yhi = first(dry), last(dry)
            zlo, zhi = first(drz), last(drz)
            is_ref = (bc_type === :reflect || bc_type === :perfect_conductor)
            if state isa LH.SpeciesState
                Mx, My, Mz = state.species.M
                for ax in 1:ND
                    per[ax] && continue
                    for patch in state.patches
                        rx, ry, rz = patch.rx, patch.ry, patch.rz
                        nx, ny, nz = length(rx), length(ry), length(rz)
                        n1 = ax == 1 ? ny : nx
                        n2 = ax == 3 ? ny : nz
                        tot = nh * nf * n1 * n2
                        tot == 0 && continue
                        r_ax = ax == 1 ? rx : (ax == 2 ? ry : rz)
                        alo = ax == 1 ? xlo : (ax == 2 ? ylo : zlo)
                        ahi = ax == 1 ? xhi : (ax == 2 ? yhi : zhi)
                        n_ax = ax == 1 ? nx : (ax == 2 ? ny : nz)
                        lo_nbr = ax == 1 ? patch.x_lo_nbr : (ax == 2 ? patch.y_lo_nbr : patch.z_lo_nbr)
                        hi_nbr = ax == 1 ? patch.x_hi_nbr : (ax == 2 ? patch.y_hi_nbr : patch.z_hi_nbr)
                        if first(r_ax) == alo
                            _fill_domain_trace_dense_kernel!(backend, 256)(
                                lo_nbr, patch.C, 1, ax, 1, P, nf, nx, ny, nz, Mx, My, Mz, is_ref, Val(ND), FT;
                                ndrange = tot,
                            )
                        end
                        if last(r_ax) == ahi
                            _fill_domain_trace_dense_kernel!(backend, 256)(
                                hi_nbr, patch.C, n_ax, ax, P, P, nf, nx, ny, nz, Mx, My, Mz, is_ref, Val(ND), FT;
                                ndrange = tot,
                            )
                        end
                    end
                end
            else
                sc = _get_sparse_species_gpu_cache(backend, state)
                for ax in 1:ND
                    per[ax] && continue
                    for patch in state.patches
                        rx, ry, rz = patch.rx, patch.ry, patch.rz
                        nx, ny, nz = length(rx), length(ry), length(rz)
                        n1 = ax == 1 ? ny : nx
                        n2 = ax == 3 ? ny : nz
                        tot = nh * nf * n1 * n2
                        tot == 0 && continue
                        r_ax = ax == 1 ? rx : (ax == 2 ? ry : rz)
                        alo = ax == 1 ? xlo : (ax == 2 ? ylo : zlo)
                        ahi = ax == 1 ? xhi : (ax == 2 ? yhi : zhi)
                        n_ax = ax == 1 ? nx : (ax == 2 ? ny : nz)
                        lo_nbr = ax == 1 ? patch.x_lo_nbr : (ax == 2 ? patch.y_lo_nbr : patch.z_lo_nbr)
                        hi_nbr = ax == 1 ? patch.x_hi_nbr : (ax == 2 ? patch.y_hi_nbr : patch.z_hi_nbr)
                        if first(r_ax) == alo
                            _fill_domain_trace_sparse_kernel!(backend, 256)(
                                lo_nbr, patch.C, sc.modes, 1, ax, 1, P, nf, nh, nx, ny, nz, is_ref, Val(ND), FT;
                                ndrange = tot,
                            )
                        end
                        if last(r_ax) == ahi
                            _fill_domain_trace_sparse_kernel!(backend, 256)(
                                hi_nbr, patch.C, sc.modes, n_ax, ax, P, P, nf, nh, nx, ny, nz, is_ref, Val(ND), FT;
                                ndrange = tot,
                            )
                        end
                    end
                end
            end
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------
# AW Hermite-DG Vlasov RHS Kernels (Dense & Sparse; Full/Streaming/Local)
# ---------------------------------------------------------------------------

@kernel function _vlasov_dense_patch_kernel!(
        rhs, @Const(C),
        @Const(crates), @Const(sidx),
        @Const(x_lo_nbr), @Const(x_hi_nbr),
        @Const(y_lo_nbr), @Const(y_hi_nbr),
        @Const(z_lo_nbr), @Const(z_hi_nbr),
        @Const(Axp), @Const(Axn),
        @Const(Ayp), @Const(Ayn),
        @Const(Azp), @Const(Azn),
        @Const(ex_e), @Const(ey_e), @Const(ez_e),
        @Const(bx_e), @Const(by_e), @Const(bz_e),
        @Const(b0x_e), @Const(b0y_e), @Const(b0z_e),
        @Const(mask_e), @Const(fab_idx::Int),
        @Const(pr::LH._VlasovKernelParams{FT, M}),
        @Const(Mx::Int), @Const(My::Int), @Const(Mz::Int),
        ::Val{ND}, ::Val{P}, ::Val{Mode},
    ) where {ND, FT <: AbstractFloat, M, P, Mode}
    nn = P^ND
    nh = Mx * My * Mz
    MxMy = Mx * My
    nx, ny, nz = pr.nx, pr.ny, pr.nz
    tid = Int(@index(Global, Linear))
    tot = nh * nn * nx * ny * nz
    if tid <= tot
        h = (tid - 1) % nh + 1
        rem1 = (tid - 1) ÷ nh
        s = rem1 % nn + 1
        cell_lin = rem1 ÷ nn
        ix = cell_lin % nx + 1
        rem2 = cell_lin ÷ nx
        jy = rem2 % ny + 1
        kz = rem2 ÷ ny + 1
        ig = pr.ix0 + ix
        jg = pr.jy0 + jy
        kg = pr.kz0 + kz

        active = true
        if mask_e !== nothing
            st_val = @inbounds mask_e[fab_idx].arr[ig, jg, kg, 1]
            active = Bit.is_kinetic_active(st_val) || Bit.is_kinetic_buffer(st_val)
        end

        cell_off = cell_lin * nn * nh
        s_off = cell_off + (s - 1) * nh
        @inbounds if !active
            rhs[s_off + h] = zero(FT)
        else
            n = (h - 1) % Mx + 1
            remh = (h - 1) ÷ Mx
            m = remh % My + 1
            p = remh ÷ My + 1

            acc = zero(FT)
            if Mode === :full || Mode === :local
                Ex = FT(ex_e[fab_idx].arr[ig, jg, kg, s]) * pr.qm_om
                Ey = FT(ey_e[fab_idx].arr[ig, jg, kg, s]) * pr.qm_om
                Ez = FT(ez_e[fab_idx].arr[ig, jg, kg, s]) * pr.qm_om
                Bx_raw = FT(bx_e[fab_idx].arr[ig, jg, kg, s]) + (b0x_e !== nothing ? FT(b0x_e[fab_idx].arr[ig, jg, kg, s]) : zero(FT))
                By_raw = FT(by_e[fab_idx].arr[ig, jg, kg, s]) + (b0y_e !== nothing ? FT(b0y_e[fab_idx].arr[ig, jg, kg, s]) : zero(FT))
                Bz_raw = FT(bz_e[fab_idx].arr[ig, jg, kg, s]) + (b0z_e !== nothing ? FT(b0z_e[fab_idx].arr[ig, jg, kg, s]) : zero(FT))
                Bx = Bx_raw * pr.qm_om
                By = By_raw * pr.qm_om
                Bz = Bz_raw * pr.qm_om

                sqrt2 = FT(sqrt(2.0))
                Ex_eff = (Ex + pr.uy * Bz - pr.uz * By) * pr.inv_αx
                Ey_eff = (Ey + pr.uz * Bx - pr.ux * Bz) * pr.inv_αy
                Ez_eff = (Ez + pr.ux * By - pr.uy * Bx) * pr.inv_αz

                idx_s = s_off + h
                acc = -crates[h] * C[idx_s]
                n > 1 && (acc += (sqrt2 * sidx[n] * Ex_eff) * C[idx_s - 1])
                m > 1 && (acc += (sqrt2 * sidx[m] * Ey_eff) * C[idx_s - Mx])
                p > 1 && (acc += (sqrt2 * sidx[p] * Ez_eff) * C[idx_s - MxMy])

                if Bx != zero(FT)
                    if m > 1 && p > 1 && pr.diff_zy != zero(FT)
                        acc += Bx * (sidx[m] * sidx[p] * pr.diff_zy) * C[idx_s - Mx - MxMy]
                    end
                    if m > 1 && p < Mz
                        acc += Bx * (sidx[m] * sidx[p + 1] * pr.r_zy) * C[idx_s - Mx + MxMy]
                    end
                    if m < My && p > 1
                        acc -= Bx * (sidx[m + 1] * sidx[p] * pr.r_yz) * C[idx_s + Mx - MxMy]
                    end
                end
                if By != zero(FT)
                    if n > 1 && p > 1 && pr.diff_xz != zero(FT)
                        acc += By * (sidx[n] * sidx[p] * pr.diff_xz) * C[idx_s - 1 - MxMy]
                    end
                    if n < Mx && p > 1
                        acc += By * (sidx[n + 1] * sidx[p] * pr.r_xz) * C[idx_s + 1 - MxMy]
                    end
                    if n > 1 && p < Mz
                        acc -= By * (sidx[n] * sidx[p + 1] * pr.r_zx) * C[idx_s - 1 + MxMy]
                    end
                end
                if Bz != zero(FT)
                    if n > 1 && m > 1 && pr.diff_yx != zero(FT)
                        acc += Bz * (sidx[n] * sidx[m] * pr.diff_yx) * C[idx_s - 1 - Mx]
                    end
                    if n > 1 && m < My
                        acc += Bz * (sidx[n] * sidx[m + 1] * pr.r_yx) * C[idx_s - 1 + Mx]
                    end
                    if n < Mx && m > 1
                        acc -= Bz * (sidx[n + 1] * sidx[m] * pr.r_xy) * C[idx_s + 1 - Mx]
                    end
                end
            end

            if Mode !== :local
                ax, ay, az = _decode_node(s, Val(ND), Val(P))

                # ---- Axis x streaming ----
                if P > 1
                    vol_x = zero(FT)
                    ax_lo = n > 1 ? pr.αx_sh * sidx[n] : zero(FT)
                    ax_hi = n < Mx ? pr.αx_sh * sidx[n + 1] : zero(FT)
                    for g in 1:P
                        sg = _encode_node(g, ay, az, Val(ND), Val(P))
                        ig_off = cell_off + (sg - 1) * nh + h
                        fx = pr.ux * C[ig_off]
                        n > 1 && (fx += ax_lo * C[ig_off - 1])
                        n < Mx && (fx += ax_hi * C[ig_off + 1])
                        vol_x += FT(pr.D[ax, g]) * fx
                    end
                    acc -= pr.two_inv_dx * vol_x
                end

                nf_x = ND == 1 ? 1 : P^(ND - 1)
                fx_id = ND == 1 ? 1 : (ND == 2 ? ay : ay + P * (az - 1))
                xn_base = ((fx_id - 1) + nf_x * ((jy - 1) + ny * (kz - 1))) * nh + (m - 1) * Mx + (p - 1) * MxMy
                c_base = s_off + (m - 1) * Mx + (p - 1) * MxMy
                if ax == P
                    has_xr = ix < nx
                    s_lo_x = _encode_node(1, ay, az, Val(ND), Val(P))
                    rc_base = (cell_lin + 1) * nn * nh + (s_lo_x - 1) * nh + (m - 1) * Mx + (p - 1) * MxMy
                    pen_r = zero(FT)
                    for n2 in 1:Mx
                        cr = has_xr ? C[rc_base + n2] : x_hi_nbr[xn_base + n2]
                        diff_r = -pr.fac_x_hi * (cr - C[c_base + n2])
                        pen_r += Axn[n, n2] * diff_r
                    end
                    acc += pen_r
                end
                if ax == 1
                    has_xl = ix > 1
                    s_hi_x = _encode_node(P, ay, az, Val(ND), Val(P))
                    lc_base = (cell_lin - 1) * nn * nh + (s_hi_x - 1) * nh + (m - 1) * Mx + (p - 1) * MxMy
                    pen_l = zero(FT)
                    for n2 in 1:Mx
                        cl = has_xl ? C[lc_base + n2] : x_lo_nbr[xn_base + n2]
                        diff_l = pr.fac_x_lo * (cl - C[c_base + n2])
                        pen_l += Axp[n, n2] * diff_l
                    end
                    acc += pen_l
                end

                # ---- Axis y streaming (ND >= 2) ----
                if ND >= 2 && y_lo_nbr !== nothing && y_hi_nbr !== nothing && Ayp !== nothing && Ayn !== nothing
                    if P > 1
                        vol_y = zero(FT)
                        ay_lo = m > 1 ? pr.αy_sh * sidx[m] : zero(FT)
                        ay_hi = m < My ? pr.αy_sh * sidx[m + 1] : zero(FT)
                        for g in 1:P
                            sg = _encode_node(ax, g, az, Val(ND), Val(P))
                            ig_off = cell_off + (sg - 1) * nh + h
                            fy = pr.uy * C[ig_off]
                            m > 1 && (fy += ay_lo * C[ig_off - Mx])
                            m < My && (fy += ay_hi * C[ig_off + Mx])
                            vol_y += FT(pr.D[ay, g]) * fy
                        end
                        acc -= pr.two_inv_dy * vol_y
                    end

                    nf_y = P^(ND - 1)
                    fy_id = ND == 2 ? ax : ax + P * (az - 1)
                    yn_base = ((fy_id - 1) + nf_y * ((ix - 1) + nx * (kz - 1))) * nh + (n - 1) + (p - 1) * MxMy
                    cy_base = s_off + (n - 1) + (p - 1) * MxMy
                    if ay == P
                        has_yr = jy < ny
                        s_lo_y = _encode_node(ax, 1, az, Val(ND), Val(P))
                        rcy_base = (cell_lin + nx) * nn * nh + (s_lo_y - 1) * nh + (n - 1) + (p - 1) * MxMy
                        pen_r = zero(FT)
                        for m2 in 1:My
                            mo = 1 + (m2 - 1) * Mx
                            cr = has_yr ? C[rcy_base + mo] : y_hi_nbr[yn_base + mo]
                            diff_r = -pr.fac_y_hi * (cr - C[cy_base + mo])
                            pen_r += Ayn[m, m2] * diff_r
                        end
                        acc += pen_r
                    end
                    if ay == 1
                        has_yl = jy > 1
                        s_hi_y = _encode_node(ax, P, az, Val(ND), Val(P))
                        lcy_base = (cell_lin - nx) * nn * nh + (s_hi_y - 1) * nh + (n - 1) + (p - 1) * MxMy
                        pen_l = zero(FT)
                        for m2 in 1:My
                            mo = 1 + (m2 - 1) * Mx
                            cl = has_yl ? C[lcy_base + mo] : y_lo_nbr[yn_base + mo]
                            diff_l = pr.fac_y_lo * (cl - C[cy_base + mo])
                            pen_l += Ayp[m, m2] * diff_l
                        end
                        acc += pen_l
                    end
                end

                # ---- Axis z streaming (ND == 3) ----
                if ND == 3 && z_lo_nbr !== nothing && z_hi_nbr !== nothing && Azp !== nothing && Azn !== nothing
                    if P > 1
                        vol_z = zero(FT)
                        az_lo = p > 1 ? pr.αz_sh * sidx[p] : zero(FT)
                        az_hi = p < Mz ? pr.αz_sh * sidx[p + 1] : zero(FT)
                        for g in 1:P
                            sg = node_index_3d(ax, ay, g, P)
                            ig_off = cell_off + (sg - 1) * nh + h
                            fz = pr.uz * C[ig_off]
                            p > 1 && (fz += az_lo * C[ig_off - MxMy])
                            p < Mz && (fz += az_hi * C[ig_off + MxMy])
                            vol_z += FT(pr.D[az, g]) * fz
                        end
                        acc -= pr.two_inv_dz * vol_z
                    end

                    nf_z = P * P
                    fz_id = ax + P * (ay - 1)
                    zn_base = ((fz_id - 1) + nf_z * ((ix - 1) + nx * (jy - 1))) * nh + (n - 1) + (m - 1) * Mx
                    cz_base = s_off + (n - 1) + (m - 1) * Mx
                    if az == P
                        has_zr = kz < nz
                        s_lo_z = node_index_3d(ax, ay, 1, P)
                        rcz_base = (cell_lin + nx * ny) * nn * nh + (s_lo_z - 1) * nh + (n - 1) + (m - 1) * Mx
                        pen_r = zero(FT)
                        for p2 in 1:Mz
                            po = 1 + (p2 - 1) * MxMy
                            cr = has_zr ? C[rcz_base + po] : z_hi_nbr[zn_base + po]
                            diff_r = -pr.fac_z_hi * (cr - C[cz_base + po])
                            pen_r += Azn[p, p2] * diff_r
                        end
                        acc += pen_r
                    end
                    if az == 1
                        has_zl = kz > 1
                        s_hi_z = node_index_3d(ax, ay, P, P)
                        lcz_base = (cell_lin - nx * ny) * nn * nh + (s_hi_z - 1) * nh + (n - 1) + (m - 1) * Mx
                        pen_l = zero(FT)
                        for p2 in 1:Mz
                            po = 1 + (p2 - 1) * MxMy
                            cl = has_zl ? C[lcz_base + po] : z_lo_nbr[zn_base + po]
                            diff_l = pr.fac_z_lo * (cl - C[cz_base + po])
                            pen_l += Azp[p, p2] * diff_l
                        end
                        acc += pen_l
                    end
                end
            end

            rhs[s_off + h] = acc
        end
    end
end

@kernel function _vlasov_sparse_patch_kernel!(
        rhs, @Const(C),
        @Const(crates), @Const(sidx), @Const(modes),
        @Const(xm), @Const(xp), @Const(ym), @Const(yp), @Const(zm), @Const(zp),
        @Const(mm_yz), @Const(mp_yz), @Const(pm_yz),
        @Const(mm_xz), @Const(np_xz), @Const(pm_xz),
        @Const(mm_yx), @Const(nm_yx), @Const(mn_yx),
        @Const(x_lo_nbr), @Const(x_hi_nbr),
        @Const(y_lo_nbr), @Const(y_hi_nbr),
        @Const(z_lo_nbr), @Const(z_hi_nbr),
        @Const(mfib_x), @Const(mpos_x), @Const(foff_x), @Const(fidx_x), @Const(fmo_x), @Const(Ap_x), @Const(An_x),
        @Const(mfib_y), @Const(mpos_y), @Const(foff_y), @Const(fidx_y), @Const(fmo_y), @Const(Ap_y), @Const(An_y),
        @Const(mfib_z), @Const(mpos_z), @Const(foff_z), @Const(fidx_z), @Const(fmo_z), @Const(Ap_z), @Const(An_z),
        @Const(ex_e), @Const(ey_e), @Const(ez_e),
        @Const(bx_e), @Const(by_e), @Const(bz_e),
        @Const(b0x_e), @Const(b0y_e), @Const(b0z_e),
        @Const(mask_e), @Const(fab_idx::Int),
        @Const(pr::LH._VlasovKernelParams{FT, M}),
        @Const(nh::Int),
        ::Val{ND}, ::Val{P}, ::Val{Mode},
    ) where {ND, FT <: AbstractFloat, M, P, Mode}
    nn = P^ND
    nx, ny, nz = pr.nx, pr.ny, pr.nz
    tid = Int(@index(Global, Linear))
    tot = nh * nn * nx * ny * nz
    if tid <= tot
        h = (tid - 1) % nh + 1
        rem1 = (tid - 1) ÷ nh
        s = rem1 % nn + 1
        cell_lin = rem1 ÷ nn
        ix = cell_lin % nx + 1
        rem2 = cell_lin ÷ nx
        jy = rem2 % ny + 1
        kz = rem2 ÷ ny + 1
        ig = pr.ix0 + ix
        jg = pr.jy0 + jy
        kg = pr.kz0 + kz

        active = true
        if mask_e !== nothing
            st_val = @inbounds mask_e[fab_idx].arr[ig, jg, kg, 1]
            active = Bit.is_kinetic_active(st_val) || Bit.is_kinetic_buffer(st_val)
        end

        cell_off = cell_lin * nn * nh
        s_off = cell_off + (s - 1) * nh
        @inbounds if !active
            rhs[s_off + h] = zero(FT)
        else
            md = modes[h]
            n = Int(md[1]); m = Int(md[2]); p = Int(md[3])
            acc = zero(FT)

            if Mode === :full || Mode === :local
                Ex = FT(ex_e[fab_idx].arr[ig, jg, kg, s]) * pr.qm_om
                Ey = FT(ey_e[fab_idx].arr[ig, jg, kg, s]) * pr.qm_om
                Ez = FT(ez_e[fab_idx].arr[ig, jg, kg, s]) * pr.qm_om
                Bx_raw = FT(bx_e[fab_idx].arr[ig, jg, kg, s]) + (b0x_e !== nothing ? FT(b0x_e[fab_idx].arr[ig, jg, kg, s]) : zero(FT))
                By_raw = FT(by_e[fab_idx].arr[ig, jg, kg, s]) + (b0y_e !== nothing ? FT(b0y_e[fab_idx].arr[ig, jg, kg, s]) : zero(FT))
                Bz_raw = FT(bz_e[fab_idx].arr[ig, jg, kg, s]) + (b0z_e !== nothing ? FT(b0z_e[fab_idx].arr[ig, jg, kg, s]) : zero(FT))
                Bx = Bx_raw * pr.qm_om
                By = By_raw * pr.qm_om
                Bz = Bz_raw * pr.qm_om

                sqrt2 = FT(sqrt(2.0))
                Ex_eff = (Ex + pr.uy * Bz - pr.uz * By) * pr.inv_αx
                Ey_eff = (Ey + pr.uz * Bx - pr.ux * Bz) * pr.inv_αy
                Ez_eff = (Ez + pr.ux * By - pr.uy * Bx) * pr.inv_αz
                c_ex0 = sqrt2 * Ex_eff
                c_ey0 = sqrt2 * Ey_eff
                c_ez0 = sqrt2 * Ez_eff

                acc = -crates[h] * C[s_off + h]
                xm[h] > 0 && (acc += (c_ex0 * sidx[n + 1]) * C[s_off + Int(xm[h])])
                ym[h] > 0 && (acc += (c_ey0 * sidx[m + 1]) * C[s_off + Int(ym[h])])
                zm[h] > 0 && (acc += (c_ez0 * sidx[p + 1]) * C[s_off + Int(zm[h])])
                if Bx != zero(FT)
                    if mm_yz[h] > 0 && pr.diff_zy != zero(FT)
                        acc += Bx * (sidx[m + 1] * sidx[p + 1] * pr.diff_zy) * C[s_off + Int(mm_yz[h])]
                    end
                    mp_yz[h] > 0 && (acc += Bx * (sidx[m + 1] * sidx[p + 2] * pr.r_zy) * C[s_off + Int(mp_yz[h])])
                    pm_yz[h] > 0 && (acc -= Bx * (sidx[m + 2] * sidx[p + 1] * pr.r_yz) * C[s_off + Int(pm_yz[h])])
                end
                if By != zero(FT)
                    if mm_xz[h] > 0 && pr.diff_xz != zero(FT)
                        acc += By * (sidx[n + 1] * sidx[p + 1] * pr.diff_xz) * C[s_off + Int(mm_xz[h])]
                    end
                    np_xz[h] > 0 && (acc += By * (sidx[n + 2] * sidx[p + 1] * pr.r_xz) * C[s_off + Int(np_xz[h])])
                    pm_xz[h] > 0 && (acc -= By * (sidx[n + 1] * sidx[p + 2] * pr.r_zx) * C[s_off + Int(pm_xz[h])])
                end
                if Bz != zero(FT)
                    if mm_yx[h] > 0 && pr.diff_yx != zero(FT)
                        acc += Bz * (sidx[n + 1] * sidx[m + 1] * pr.diff_yx) * C[s_off + Int(mm_yx[h])]
                    end
                    nm_yx[h] > 0 && (acc += Bz * (sidx[n + 1] * sidx[m + 2] * pr.r_yx) * C[s_off + Int(nm_yx[h])])
                    mn_yx[h] > 0 && (acc -= Bz * (sidx[n + 2] * sidx[m + 1] * pr.r_xy) * C[s_off + Int(mn_yx[h])])
                end
            end

            if Mode !== :local
                ax, ay, az = _decode_node(s, Val(ND), Val(P))

                # ---- Axis x streaming ----
                if P > 1
                    vol_x = zero(FT)
                    xmh = Int(xm[h]); xph = Int(xp[h])
                    sx_lo = pr.αx_sh * sidx[n + 1]
                    sx_hi = pr.αx_sh * sidx[n + 2]
                    for g in 1:P
                        sg = _encode_node(g, ay, az, Val(ND), Val(P))
                        sg_off = cell_off + (sg - 1) * nh
                        fx = pr.ux * C[sg_off + h]
                        xmh > 0 && (fx += sx_lo * C[sg_off + xmh])
                        xph > 0 && (fx += sx_hi * C[sg_off + xph])
                        vol_x += FT(pr.D[ax, g]) * fx
                    end
                    acc -= pr.two_inv_dx * vol_x
                end

                nf_x = ND == 1 ? 1 : P^(ND - 1)
                fx_id = ND == 1 ? 1 : (ND == 2 ? ay : ay + P * (az - 1))
                xn_off = ((fx_id - 1) + nf_x * ((jy - 1) + ny * (kz - 1))) * nh
                fid_x = Int(mfib_x[h]); a_x = Int(mpos_x[h])
                idx0_x = Int(foff_x[fid_x]) - 1
                L_x = Int(foff_x[fid_x + 1]) - Int(foff_x[fid_x])
                moff_x = Int(fmo_x[fid_x])
                if ax == P
                    has_xr = ix < nx
                    s_lo_x = _encode_node(1, ay, az, Val(ND), Val(P))
                    r_cell_off = (cell_lin + 1) * nn * nh + (s_lo_x - 1) * nh
                    pen_r = zero(FT)
                    for b in 1:L_x
                        hb = Int(fidx_x[idx0_x + b])
                        cr = has_xr ? C[r_cell_off + hb] : x_hi_nbr[xn_off + hb]
                        diff_r = -pr.fac_x_hi * (cr - C[s_off + hb])
                        pen_r += An_x[moff_x + a_x + (b - 1) * L_x] * diff_r
                    end
                    acc += pen_r
                end
                if ax == 1
                    has_xl = ix > 1
                    s_hi_x = _encode_node(P, ay, az, Val(ND), Val(P))
                    l_cell_off = (cell_lin - 1) * nn * nh + (s_hi_x - 1) * nh
                    pen_l = zero(FT)
                    for b in 1:L_x
                        hb = Int(fidx_x[idx0_x + b])
                        cl = has_xl ? C[l_cell_off + hb] : x_lo_nbr[xn_off + hb]
                        diff_l = pr.fac_x_lo * (cl - C[s_off + hb])
                        pen_l += Ap_x[moff_x + a_x + (b - 1) * L_x] * diff_l
                    end
                    acc += pen_l
                end

                # ---- Axis y streaming (ND >= 2) ----
                if ND >= 2 && y_lo_nbr !== nothing && y_hi_nbr !== nothing && Ap_y !== nothing
                    if P > 1
                        vol_y = zero(FT)
                        ymh = Int(ym[h]); yph = Int(yp[h])
                        sy_lo = pr.αy_sh * sidx[m + 1]
                        sy_hi = pr.αy_sh * sidx[m + 2]
                        for g in 1:P
                            sg = _encode_node(ax, g, az, Val(ND), Val(P))
                            sg_off = cell_off + (sg - 1) * nh
                            fy = pr.uy * C[sg_off + h]
                            ymh > 0 && (fy += sy_lo * C[sg_off + ymh])
                            yph > 0 && (fy += sy_hi * C[sg_off + yph])
                            vol_y += FT(pr.D[ay, g]) * fy
                        end
                        acc -= pr.two_inv_dy * vol_y
                    end

                    nf_y = P^(ND - 1)
                    fy_id = ND == 2 ? ax : ax + P * (az - 1)
                    yn_off = ((fy_id - 1) + nf_y * ((ix - 1) + nx * (kz - 1))) * nh
                    fid_y = Int(mfib_y[h]); a_y = Int(mpos_y[h])
                    idx0_y = Int(foff_y[fid_y]) - 1
                    L_y = Int(foff_y[fid_y + 1]) - Int(foff_y[fid_y])
                    moff_y = Int(fmo_y[fid_y])
                    if ay == P
                        has_yr = jy < ny
                        s_lo_y = _encode_node(ax, 1, az, Val(ND), Val(P))
                        r_cell_off = (cell_lin + nx) * nn * nh + (s_lo_y - 1) * nh
                        pen_r = zero(FT)
                        for b in 1:L_y
                            hb = Int(fidx_y[idx0_y + b])
                            cr = has_yr ? C[r_cell_off + hb] : y_hi_nbr[yn_off + hb]
                            diff_r = -pr.fac_y_hi * (cr - C[s_off + hb])
                            pen_r += An_y[moff_y + a_y + (b - 1) * L_y] * diff_r
                        end
                        acc += pen_r
                    end
                    if ay == 1
                        has_yl = jy > 1
                        s_hi_y = _encode_node(ax, P, az, Val(ND), Val(P))
                        l_cell_off = (cell_lin - nx) * nn * nh + (s_hi_y - 1) * nh
                        pen_l = zero(FT)
                        for b in 1:L_y
                            hb = Int(fidx_y[idx0_y + b])
                            cl = has_yl ? C[l_cell_off + hb] : y_lo_nbr[yn_off + hb]
                            diff_l = pr.fac_y_lo * (cl - C[s_off + hb])
                            pen_l += Ap_y[moff_y + a_y + (b - 1) * L_y] * diff_l
                        end
                        acc += pen_l
                    end
                end

                # ---- Axis z streaming (ND == 3) ----
                if ND == 3 && z_lo_nbr !== nothing && z_hi_nbr !== nothing && Ap_z !== nothing
                    if P > 1
                        vol_z = zero(FT)
                        zmh = Int(zm[h]); zph = Int(zp[h])
                        sz_lo = pr.αz_sh * sidx[p + 1]
                        sz_hi = pr.αz_sh * sidx[p + 2]
                        for g in 1:P
                            sg = node_index_3d(ax, ay, g, P)
                            sg_off = cell_off + (sg - 1) * nh
                            fz = pr.uz * C[sg_off + h]
                            zmh > 0 && (fz += sz_lo * C[sg_off + zmh])
                            zph > 0 && (fz += sz_hi * C[sg_off + zph])
                            vol_z += FT(pr.D[az, g]) * fz
                        end
                        acc -= pr.two_inv_dz * vol_z
                    end

                    nf_z = P * P
                    fz_id = ax + P * (ay - 1)
                    zn_off = ((fz_id - 1) + nf_z * ((ix - 1) + nx * (jy - 1))) * nh
                    fid_z = Int(mfib_z[h]); a_z = Int(mpos_z[h])
                    idx0_z = Int(foff_z[fid_z]) - 1
                    L_z = Int(foff_z[fid_z + 1]) - Int(foff_z[fid_z])
                    moff_z = Int(fmo_z[fid_z])
                    if az == P
                        has_zr = kz < nz
                        s_lo_z = node_index_3d(ax, ay, 1, P)
                        r_cell_off = (cell_lin + nx * ny) * nn * nh + (s_lo_z - 1) * nh
                        pen_r = zero(FT)
                        for b in 1:L_z
                            hb = Int(fidx_z[idx0_z + b])
                            cr = has_zr ? C[r_cell_off + hb] : z_hi_nbr[zn_off + hb]
                            diff_r = -pr.fac_z_hi * (cr - C[s_off + hb])
                            pen_r += An_z[moff_z + a_z + (b - 1) * L_z] * diff_r
                        end
                        acc += pen_r
                    end
                    if az == 1
                        has_zl = kz > 1
                        s_hi_z = node_index_3d(ax, ay, P, P)
                        l_cell_off = (cell_lin - nx * ny) * nn * nh + (s_hi_z - 1) * nh
                        pen_l = zero(FT)
                        for b in 1:L_z
                            hb = Int(fidx_z[idx0_z + b])
                            cl = has_zl ? C[l_cell_off + hb] : z_lo_nbr[zn_off + hb]
                            diff_l = pr.fac_z_lo * (cl - C[s_off + hb])
                            pen_l += Ap_z[moff_z + a_z + (b - 1) * L_z] * diff_l
                        end
                        acc += pen_l
                    end
                end
            end

            rhs[s_off + h] = acc
        end
    end
end

function _build_vlasov_params(
        patch, sp::LH.HermiteSpecies{FT}, basis::GLLBasis{P, FT},
        inv_dx::NTuple{3, Float64}, wpe_wce::Float64, ::Val{ND},
    ) where {ND, FT <: AbstractFloat, P}
    rx, ry, rz = patch.rx, patch.ry, patch.rz
    nx, ny, nz = length(rx), length(ry), length(rz)
    ix0, jy0, kz0 = first(rx) - 1, first(ry) - 1, first(rz) - 1
    ux, uy, uz = sp.u[1], sp.u[2], sp.u[3]
    αx, αy, αz = sp.alpha[1], sp.alpha[2], sp.alpha[3]
    inv_sqrt2 = FT(inv(sqrt(2.0)))
    αx_sh, αy_sh, αz_sh = αx * inv_sqrt2, αy * inv_sqrt2, αz * inv_sqrt2
    inv_αx, inv_αy, inv_αz = inv(αx), inv(αy), inv(αz)
    r_zy = αz * inv_αy; r_yz = αy * inv_αz; diff_zy = r_zy - r_yz
    r_xz = αx * inv_αz; r_zx = αz * inv_αx; diff_xz = r_xz - r_zx
    r_yx = αy * inv_αx; r_xy = αx * inv_αy; diff_yx = r_yx - r_xy

    qm_om = FT((Float64(sp.q) / Float64(sp.m)) / wpe_wce)
    w1_inv = basis.w_inv[1]
    wP_inv = basis.w_inv[P]
    two_inv_dx = FT(2.0 * inv_dx[1])
    two_inv_dy = ND >= 2 ? FT(2.0 * inv_dx[2]) : zero(FT)
    two_inv_dz = ND == 3 ? FT(2.0 * inv_dx[3]) : zero(FT)
    return LH._VlasovKernelParams(
        nx, ny, nz, ix0, jy0, kz0,
        ux, uy, uz, αx_sh, αy_sh, αz_sh, inv_αx, inv_αy, inv_αz,
        r_zy, r_yz, diff_zy, r_xz, r_zx, diff_xz, r_yx, r_xy, diff_yx,
        qm_om, two_inv_dx, two_inv_dy, two_inv_dz,
        two_inv_dx * w1_inv, two_inv_dx * wP_inv,
        two_inv_dy * w1_inv, two_inv_dy * wP_inv,
        two_inv_dz * w1_inv, two_inv_dz * wP_inv,
        basis.D,
    )
end

function LH._gpu_vlasov_rhs!(
        grid::LH.HermiteGrid{ND},
        state::LH.AbstractSpeciesState{ND, FT},
        fields::Union{Nothing, LH.MaxwellFields{ND}},
        basis::GLLBasis{P, FT},
        wpe_wce::Float64,
        active_mask::Union{Nothing, AMReX.JliMultiFab},
        ::Val{Mode},
    )::Nothing where {ND, FT <: AbstractFloat, P, Mode}
    backend = _ensure_grid_backend(grid, state.trace_mf)
    inv_dx = AMReX.inv_cell_sizes(grid, grid.coupling_level)
    sp = state.species

    ex_e = fields !== nothing ? _get_desc(fields.Ex).entries : nothing
    ey_e = fields !== nothing ? _get_desc(fields.Ey).entries : nothing
    ez_e = fields !== nothing ? _get_desc(fields.Ez).entries : nothing
    bx_e = fields !== nothing ? _get_desc(fields.Bx).entries : nothing
    by_e = fields !== nothing ? _get_desc(fields.By).entries : nothing
    bz_e = fields !== nothing ? _get_desc(fields.Bz).entries : nothing
    has_B0 = fields !== nothing && fields.has_B0[]
    b0x_e = has_B0 ? _get_desc(fields.B0x).entries : nothing
    b0y_e = has_B0 ? _get_desc(fields.B0y).entries : nothing
    b0z_e = has_B0 ? _get_desc(fields.B0z).entries : nothing
    mask_e = active_mask !== nothing ? _get_desc(active_mask).entries : nothing

    ref_mf = fields !== nothing ? fields.Ex : (active_mask !== nothing ? active_mask : state.trace_mf)
    gid_map = _gid_to_fab_map(ref_mf)

    _with_ext_stream(; sync_on_exit = false) do
        if state isa LH.SpeciesState
            sp_c = _get_species_gpu_cache(backend, sp)
            Mx, My, Mz = sp.M
            nh = Mx * My * Mz
            Ayp = ND >= 2 ? sp_c.A_pos[2] : nothing
            Ayn = ND >= 2 ? sp_c.A_neg[2] : nothing
            Azp = ND == 3 ? sp_c.A_pos[3] : nothing
            Azn = ND == 3 ? sp_c.A_neg[3] : nothing
            for patch in state.patches
                pr = _build_vlasov_params(patch, sp, basis, inv_dx, wpe_wce, Val(ND))
                tot = nh * patch.n_nodes * pr.nx * pr.ny * pr.nz
                tot == 0 && continue
                fab_idx = gid_map[patch.grid_idx]
                yln = ND >= 2 ? patch.y_lo_nbr : nothing
                yhn = ND >= 2 ? patch.y_hi_nbr : nothing
                zln = ND == 3 ? patch.z_lo_nbr : nothing
                zhn = ND == 3 ? patch.z_hi_nbr : nothing
                _vlasov_dense_patch_kernel!(backend, 256)(
                    patch.rhs, patch.C, sp_c.coll_rate, sp_c.sqrt_idx,
                    patch.x_lo_nbr, patch.x_hi_nbr, yln, yhn, zln, zhn,
                    sp_c.A_pos[1], sp_c.A_neg[1], Ayp, Ayn, Azp, Azn,
                    ex_e, ey_e, ez_e, bx_e, by_e, bz_e,
                    b0x_e, b0y_e, b0z_e,
                    mask_e, fab_idx, pr, Mx, My, Mz, Val(ND), Val(P), Val(Mode);
                    ndrange = tot,
                )
            end
        else
            sp_c = _get_sparse_species_gpu_cache(backend, state)
            nh = state.table.n_modes
            fx = sp_c.fibers[1]
            fy = ND >= 2 ? sp_c.fibers[2] : nothing
            fz = ND == 3 ? sp_c.fibers[3] : nothing
            mfib_y = fy !== nothing ? fy.mode_fib : nothing; mpos_y = fy !== nothing ? fy.mode_pos : nothing
            foff_y = fy !== nothing ? fy.fib_off : nothing; fidx_y = fy !== nothing ? fy.fib_idx : nothing
            fmo_y = fy !== nothing ? fy.fib_mat_off : nothing; Ap_y = fy !== nothing ? fy.Ap_flat : nothing; An_y = fy !== nothing ? fy.An_flat : nothing
            mfib_z = fz !== nothing ? fz.mode_fib : nothing; mpos_z = fz !== nothing ? fz.mode_pos : nothing
            foff_z = fz !== nothing ? fz.fib_off : nothing; fidx_z = fz !== nothing ? fz.fib_idx : nothing
            fmo_z = fz !== nothing ? fz.fib_mat_off : nothing; Ap_z = fz !== nothing ? fz.Ap_flat : nothing; An_z = fz !== nothing ? fz.An_flat : nothing

            for patch in state.patches
                pr = _build_vlasov_params(patch, sp, basis, inv_dx, wpe_wce, Val(ND))
                tot = nh * patch.n_nodes * pr.nx * pr.ny * pr.nz
                tot == 0 && continue
                fab_idx = gid_map[patch.grid_idx]
                yln = ND >= 2 ? patch.y_lo_nbr : nothing
                yhn = ND >= 2 ? patch.y_hi_nbr : nothing
                zln = ND == 3 ? patch.z_lo_nbr : nothing
                zhn = ND == 3 ? patch.z_hi_nbr : nothing
                _vlasov_sparse_patch_kernel!(backend, 256)(
                    patch.rhs, patch.C, sp_c.coll_rate_1d, sp_c.sqrt_idx, sp_c.modes,
                    sp_c.xm, sp_c.xp, sp_c.ym, sp_c.yp, sp_c.zm, sp_c.zp,
                    sp_c.mm_yz, sp_c.mp_yz, sp_c.pm_yz,
                    sp_c.mm_xz, sp_c.np_xz, sp_c.pm_xz,
                    sp_c.mm_yx, sp_c.nm_yx, sp_c.mn_yx,
                    patch.x_lo_nbr, patch.x_hi_nbr, yln, yhn, zln, zhn,
                    fx.mode_fib, fx.mode_pos, fx.fib_off, fx.fib_idx, fx.fib_mat_off, fx.Ap_flat, fx.An_flat,
                    mfib_y, mpos_y, foff_y, fidx_y, fmo_y, Ap_y, An_y,
                    mfib_z, mpos_z, foff_z, fidx_z, fmo_z, Ap_z, An_z,
                    ex_e, ey_e, ez_e, bx_e, by_e, bz_e,
                    b0x_e, b0y_e, b0z_e,
                    mask_e, fab_idx, pr, nh, Val(ND), Val(P), Val(Mode);
                    ndrange = tot,
                )
            end
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Node-Local Stiff Implicit Solver (Diagonal / Forward Sub / Restarted GMRES)
# ---------------------------------------------------------------------------

@inline function _apply_dense_local_op!(
        w, bid::Int, x, col_src::Int,
        crates, sidx,
        Mx::Int, My::Int, Mz::Int,
        Ex::Float64, Ey::Float64, Ez::Float64,
        Bx::Float64, By::Float64, Bz::Float64,
        ux::Float64, uy::Float64, uz::Float64,
        inv_ax::Float64, inv_ay::Float64, inv_az::Float64,
        r_zy::Float64, r_yz::Float64, diff_zy::Float64,
        r_xz::Float64, r_zx::Float64, diff_xz::Float64,
        r_yx::Float64, r_xy::Float64, diff_yx::Float64,
        dt_gamma::Float64,
    )
    MxMy = Mx * My
    sqrt2 = sqrt(2.0)
    Ex_eff = (Ex + uy * Bz - uz * By) * inv_ax
    Ey_eff = (Ey + uz * Bx - ux * Bz) * inv_ay
    Ez_eff = (Ez + ux * By - uy * Bx) * inv_az
    c_ex = sqrt2 * Ex_eff
    has_Bx = Bx != 0.0
    has_By = By != 0.0
    has_Bz = Bz != 0.0

    @inbounds for p in 1:Mz
        sp1 = Float64(sidx[p])
        sp0 = Float64(sidx[p + 1])
        c_ez = p > 1 ? (sqrt2 * sp1) * Ez_eff : 0.0
        c_by_mm = (has_By && p > 1 && diff_xz != 0.0) ? By * (sp1 * diff_xz) : 0.0
        c_by_np = (has_By && p > 1) ? By * (sp1 * r_xz) : 0.0
        c_by_pm = (has_By && p < Mz) ? -By * (sp0 * r_zx) : 0.0

        for m in 1:My
            sm1 = Float64(sidx[m])
            sm0 = Float64(sidx[m + 1])
            o_c = Mx * ((m - 1) + My * (p - 1))
            c_ey = m > 1 ? (sqrt2 * sm1) * Ey_eff : 0.0
            c_bx_mm = (has_Bx && m > 1 && p > 1 && diff_zy != 0.0) ? Bx * (sm1 * sp1 * diff_zy) : 0.0
            c_bx_mp = (has_Bx && m > 1 && p < Mz) ? Bx * (sm1 * sp0 * r_zy) : 0.0
            c_bx_pm = (has_Bx && m < My && p > 1) ? -Bx * (sm0 * sp1 * r_yz) : 0.0
            c_bz_mm = (has_Bz && m > 1 && diff_yx != 0.0) ? Bz * (sm1 * diff_yx) : 0.0
            c_bz_nm = (has_Bz && m < My) ? Bz * (sm0 * r_yx) : 0.0
            c_bz_mn = (has_Bz && m > 1) ? -Bz * (sm1 * r_xy) : 0.0

            for n in 1:Mx
                idx = o_c + n
                xv = col_src == 0 ? x[bid, idx] : x[bid, idx]
                _ = xv
                lx = -Float64(crates[idx]) * x[bid, idx]
                c_ey != 0.0 && (lx += c_ey * x[bid, idx - Mx])
                c_ez != 0.0 && (lx += c_ez * x[bid, idx - MxMy])
                c_bx_mm != 0.0 && (lx += c_bx_mm * x[bid, idx - Mx - MxMy])
                c_bx_mp != 0.0 && (lx += c_bx_mp * x[bid, idx - Mx + MxMy])
                c_bx_pm != 0.0 && (lx += c_bx_pm * x[bid, idx + Mx - MxMy])
                if Mx >= 2
                    if n > 1
                        sn = Float64(sidx[n])
                        c_ex != 0.0 && (lx += c_ex * sn * x[bid, idx - 1])
                        c_by_mm != 0.0 && (lx += c_by_mm * sn * x[bid, idx - MxMy - 1])
                        c_by_pm != 0.0 && (lx += c_by_pm * sn * x[bid, idx + MxMy - 1])
                        c_bz_mm != 0.0 && (lx += c_bz_mm * sn * x[bid, idx - Mx - 1])
                        c_bz_nm != 0.0 && (lx += c_bz_nm * sn * x[bid, idx + Mx - 1])
                    end
                    if n < Mx
                        sn1 = Float64(sidx[n + 1])
                        c_by_np != 0.0 && (lx += c_by_np * sn1 * x[bid, idx - MxMy + 1])
                        c_bz_mn != 0.0 && (lx += c_bz_mn * sn1 * x[bid, idx - Mx + 1])
                    end
                end
                w[bid, idx] = x[bid, idx] - dt_gamma * lx
            end
        end
    end
    return nothing
end

@inline function _apply_sparse_local_op!(
        w, bid::Int, x,
        crates, sidx, modes,
        xm, ym, zm,
        mm_yz, mp_yz, pm_yz,
        mm_xz, np_xz, pm_xz,
        mm_yx, nm_yx, mn_yx,
        nh::Int,
        Ex::Float64, Ey::Float64, Ez::Float64,
        Bx::Float64, By::Float64, Bz::Float64,
        ux::Float64, uy::Float64, uz::Float64,
        inv_ax::Float64, inv_ay::Float64, inv_az::Float64,
        r_zy::Float64, r_yz::Float64, diff_zy::Float64,
        r_xz::Float64, r_zx::Float64, diff_xz::Float64,
        r_yx::Float64, r_xy::Float64, diff_yx::Float64,
        dt_gamma::Float64,
    )
    sqrt2 = sqrt(2.0)
    c_ex0 = sqrt2 * (Ex + uy * Bz - uz * By) * inv_ax
    c_ey0 = sqrt2 * (Ey + uz * Bx - ux * Bz) * inv_ay
    c_ez0 = sqrt2 * (Ez + ux * By - uy * Bx) * inv_az
    has_Bx = Bx != 0.0; has_By = By != 0.0; has_Bz = Bz != 0.0

    @inbounds for h in 1:nh
        md = modes[h]
        n = Int(md[1]); m = Int(md[2]); p = Int(md[3])
        lx = -Float64(crates[h]) * x[bid, h]
        xm[h] > 0 && c_ex0 != 0.0 && (lx += c_ex0 * Float64(sidx[n + 1]) * x[bid, Int(xm[h])])
        ym[h] > 0 && c_ey0 != 0.0 && (lx += c_ey0 * Float64(sidx[m + 1]) * x[bid, Int(ym[h])])
        zm[h] > 0 && c_ez0 != 0.0 && (lx += c_ez0 * Float64(sidx[p + 1]) * x[bid, Int(zm[h])])
        if has_Bx
            mm_yz[h] > 0 && diff_zy != 0.0 && (lx += Bx * Float64(sidx[m + 1] * sidx[p + 1]) * diff_zy * x[bid, Int(mm_yz[h])])
            mp_yz[h] > 0 && (lx += Bx * Float64(sidx[m + 1] * sidx[p + 2]) * r_zy * x[bid, Int(mp_yz[h])])
            pm_yz[h] > 0 && (lx -= Bx * Float64(sidx[m + 2] * sidx[p + 1]) * r_yz * x[bid, Int(pm_yz[h])])
        end
        if has_By
            mm_xz[h] > 0 && diff_xz != 0.0 && (lx += By * Float64(sidx[n + 1] * sidx[p + 1]) * diff_xz * x[bid, Int(mm_xz[h])])
            np_xz[h] > 0 && (lx += By * Float64(sidx[n + 2] * sidx[p + 1]) * r_xz * x[bid, Int(np_xz[h])])
            pm_xz[h] > 0 && (lx -= By * Float64(sidx[n + 1] * sidx[p + 2]) * r_zx * x[bid, Int(pm_xz[h])])
        end
        if has_Bz
            mm_yx[h] > 0 && diff_yx != 0.0 && (lx += Bz * Float64(sidx[n + 1] * sidx[m + 1]) * diff_yx * x[bid, Int(mm_yx[h])])
            nm_yx[h] > 0 && (lx += Bz * Float64(sidx[n + 1] * sidx[m + 2]) * r_yx * x[bid, Int(nm_yx[h])])
            mn_yx[h] > 0 && (lx -= Bz * Float64(sidx[n + 2] * sidx[m + 1]) * r_xy * x[bid, Int(mn_yx[h])])
        end
        w[bid, h] = x[bid, h] - dt_gamma * lx
    end
    return nothing
end

@kernel function _solve_local_implicit_dense_kernel!(
        C, @Const(crates), @Const(sidx),
        @Const(ex_e), @Const(ey_e), @Const(ez_e),
        @Const(bx_e), @Const(by_e), @Const(bz_e),
        @Const(b0x_e), @Const(b0y_e), @Const(b0z_e),
        @Const(mask_e), @Const(fab_idx::Int),
        V, H, cs, sn, g, y,
        w, z, r, inv_d, x, b,
        @Const(node0::Int), @Const(n_chunk::Int), @Const(mmax::Int),
        @Const(nx::Int), @Const(ny::Int), @Const(nn::Int),
        @Const(ix0::Int), @Const(jy0::Int), @Const(kz0::Int),
        @Const(Mx::Int), @Const(My::Int), @Const(Mz::Int),
        @Const(qm_om::Float64),
        @Const(ux::Float64), @Const(uy::Float64), @Const(uz::Float64),
        @Const(inv_ax::Float64), @Const(inv_ay::Float64), @Const(inv_az::Float64),
        @Const(r_zy::Float64), @Const(r_yz::Float64), @Const(diff_zy::Float64),
        @Const(r_xz::Float64), @Const(r_zx::Float64), @Const(diff_xz::Float64),
        @Const(r_yx::Float64), @Const(r_xy::Float64), @Const(diff_yx::Float64),
        @Const(dt_gamma::Float64),
        ::Type{FT},
    ) where {FT}
    bid = Int(@index(Global, Linear))
    nh = Mx * My * Mz
    MxMy = Mx * My
    if bid <= n_chunk
        gnode = node0 + bid
        s = (gnode - 1) % nn + 1
        cell_lin = (gnode - 1) ÷ nn
        ix = cell_lin % nx + 1
        rem_c = cell_lin ÷ nx
        jy = rem_c % ny + 1
        kz = rem_c ÷ ny + 1
        ig = ix0 + ix
        jg = jy0 + jy
        kg = kz0 + kz

        active = true
        if mask_e !== nothing
            st_val = @inbounds mask_e[fab_idx].arr[ig, jg, kg, 1]
            active = Bit.is_kinetic_active(st_val) || Bit.is_kinetic_buffer(st_val)
        end

        @inbounds if active
            s_off = (gnode - 1) * nh
            Ex_r = Float64(ex_e[fab_idx].arr[ig, jg, kg, s])
            Ey_r = Float64(ey_e[fab_idx].arr[ig, jg, kg, s])
            Ez_r = Float64(ez_e[fab_idx].arr[ig, jg, kg, s])
            Bx_r = Float64(bx_e[fab_idx].arr[ig, jg, kg, s]) + (b0x_e !== nothing ? Float64(b0x_e[fab_idx].arr[ig, jg, kg, s]) : 0.0)
            By_r = Float64(by_e[fab_idx].arr[ig, jg, kg, s]) + (b0y_e !== nothing ? Float64(b0y_e[fab_idx].arr[ig, jg, kg, s]) : 0.0)
            Bz_r = Float64(bz_e[fab_idx].arr[ig, jg, kg, s]) + (b0z_e !== nothing ? Float64(b0z_e[fab_idx].arr[ig, jg, kg, s]) : 0.0)
            sqrt2 = sqrt(2.0)

            if Bx_r == 0.0 && By_r == 0.0 && Bz_r == 0.0
                if Ex_r == 0.0 && Ey_r == 0.0 && Ez_r == 0.0
                    for idx in 1:nh
                        C[s_off + idx] /= FT(1.0 + dt_gamma * Float64(crates[idx]))
                    end
                else
                    Ex_eff = (Ex_r * qm_om) * inv_ax
                    Ey_eff = (Ey_r * qm_om) * inv_ay
                    Ez_eff = (Ez_r * qm_om) * inv_az
                    c_ex = sqrt2 * Ex_eff
                    for p in 1:Mz
                        c_ez = p > 1 ? sqrt2 * Float64(sidx[p]) * Ez_eff : 0.0
                        for m in 1:My
                            c_ey = m > 1 ? sqrt2 * Float64(sidx[m]) * Ey_eff : 0.0
                            o_c = Mx * ((m - 1) + My * (p - 1))
                            o_mp = s_off + o_c
                            for n in 1:Mx
                                rhs_val = Float64(C[o_mp + n])
                                sum_off = 0.0
                                n > 1 && c_ex != 0.0 && (sum_off += c_ex * Float64(sidx[n]) * Float64(C[o_mp + n - 1]))
                                m > 1 && c_ey != 0.0 && (sum_off += c_ey * Float64(C[o_mp - Mx + n]))
                                p > 1 && c_ez != 0.0 && (sum_off += c_ez * Float64(C[o_mp - MxMy + n]))
                                C[o_mp + n] = FT((rhs_val + dt_gamma * sum_off) / (1.0 + dt_gamma * Float64(crates[o_c + n])))
                            end
                        end
                    end
                end
            else
                Ex = Ex_r * qm_om; Ey = Ey_r * qm_om; Ez = Ez_r * qm_om
                Bx = Bx_r * qm_om; By = By_r * qm_om; Bz = Bz_r * qm_om
                bnorm2 = 0.0
                for idx in 1:nh
                    bv = Float64(C[s_off + idx])
                    b[bid, idx] = bv
                    bnorm2 += bv * bv
                    idv = 1.0 / (1.0 + dt_gamma * Float64(crates[idx]))
                    inv_d[bid, idx] = idv
                    x[bid, idx] = bv * idv
                end
                thr = 1.0e-12 * max(1.0, sqrt(bnorm2))
                converged = false
                restarts = 1
                while restarts <= 20 && !converged
                    _apply_dense_local_op!(
                        w, bid, x, 0, crates, sidx, Mx, My, Mz,
                        Ex, Ey, Ez, Bx, By, Bz, ux, uy, uz,
                        inv_ax, inv_ay, inv_az, r_zy, r_yz, diff_zy, r_xz, r_zx, diff_xz, r_yx, r_xy, diff_yx,
                        dt_gamma,
                    )
                    r2 = 0.0
                    for idx in 1:nh
                        rv = b[bid, idx] - w[bid, idx]
                        r[bid, idx] = rv
                        r2 += rv * rv
                    end
                    beta = sqrt(r2)
                    if beta <= thr
                        converged = true
                    else
                        g[bid, 1] = beta
                        for k in 2:(mmax + 1)
                            g[bid, k] = 0.0
                        end
                        inv_b = inv(beta)
                        for idx in 1:nh
                            V[bid, idx, 1] = r[bid, idx] * inv_b
                        end

                        k_last = 0
                        j = 1
                        done_inner = false
                        while j <= mmax && !done_inner
                            for idx in 1:nh
                                z[bid, idx] = V[bid, idx, j] * inv_d[bid, idx]
                            end
                            _apply_dense_local_op!(
                                w, bid, z, 0, crates, sidx, Mx, My, Mz,
                                Ex, Ey, Ez, Bx, By, Bz, ux, uy, uz,
                                inv_ax, inv_ay, inv_az, r_zy, r_yz, diff_zy, r_xz, r_zx, diff_xz, r_yx, r_xy, diff_yx,
                                dt_gamma,
                            )
                            for i in 1:j
                                sdot = 0.0
                                for idx in 1:nh
                                    sdot += V[bid, idx, i] * w[bid, idx]
                                end
                                H[bid, i, j] = sdot
                                for idx in 1:nh
                                    w[bid, idx] -= sdot * V[bid, idx, i]
                                end
                            end
                            wn2 = 0.0
                            for idx in 1:nh
                                wn2 += w[bid, idx] * w[bid, idx]
                            end
                            hn = sqrt(wn2)
                            H[bid, j + 1, j] = hn
                            if hn > 1.0e-30
                                inv_h = inv(hn)
                                for idx in 1:nh
                                    V[bid, idx, j + 1] = w[bid, idx] * inv_h
                                end
                            end
                            for i in 1:(j - 1)
                                h1 = H[bid, i, j]; h2 = H[bid, i + 1, j]
                                H[bid, i, j] = cs[bid, i] * h1 + sn[bid, i] * h2
                                H[bid, i + 1, j] = -sn[bid, i] * h1 + cs[bid, i] * h2
                            end
                            hjj = H[bid, j, j]; hj1 = H[bid, j + 1, j]
                            denom = hypot(hjj, hj1)
                            c_j = denom > 0.0 ? hjj / denom : 1.0
                            s_j = denom > 0.0 ? hj1 / denom : 0.0
                            cs[bid, j] = c_j; sn[bid, j] = s_j
                            H[bid, j, j] = c_j * hjj + s_j * hj1
                            H[bid, j + 1, j] = 0.0
                            g1 = g[bid, j]
                            g[bid, j] = c_j * g1
                            g[bid, j + 1] = -s_j * g1
                            k_last = j
                            if abs(g[bid, j + 1]) <= thr
                                done_inner = true
                            else
                                j += 1
                            end
                        end

                        for i in k_last:-1:1
                            sback = g[bid, i]
                            for l in (i + 1):k_last
                                sback -= H[bid, i, l] * y[bid, l]
                            end
                            y[bid, i] = sback / H[bid, i, i]
                        end
                        for jj in 1:k_last
                            yj = y[bid, jj]
                            for idx in 1:nh
                                x[bid, idx] += yj * V[bid, idx, jj] * inv_d[bid, idx]
                            end
                        end
                        if abs(g[bid, k_last + 1]) <= thr
                            converged = true
                        else
                            restarts += 1
                        end
                    end
                end
                for idx in 1:nh
                    C[s_off + idx] = FT(x[bid, idx])
                end
            end
        end
    end
end

@kernel function _solve_local_implicit_sparse_kernel!(
        C, @Const(crates), @Const(sidx), @Const(modes),
        @Const(xm), @Const(ym), @Const(zm),
        @Const(mm_yz), @Const(mp_yz), @Const(pm_yz),
        @Const(mm_xz), @Const(np_xz), @Const(pm_xz),
        @Const(mm_yx), @Const(nm_yx), @Const(mn_yx),
        @Const(ex_e), @Const(ey_e), @Const(ez_e),
        @Const(bx_e), @Const(by_e), @Const(bz_e),
        @Const(b0x_e), @Const(b0y_e), @Const(b0z_e),
        @Const(mask_e), @Const(fab_idx::Int),
        V, H, cs, sn, g, y,
        w, z, r, inv_d, x, b,
        @Const(node0::Int), @Const(n_chunk::Int), @Const(mmax::Int),
        @Const(nx::Int), @Const(ny::Int), @Const(nn::Int), @Const(nh::Int),
        @Const(ix0::Int), @Const(jy0::Int), @Const(kz0::Int),
        @Const(qm_om::Float64),
        @Const(ux::Float64), @Const(uy::Float64), @Const(uz::Float64),
        @Const(inv_ax::Float64), @Const(inv_ay::Float64), @Const(inv_az::Float64),
        @Const(r_zy::Float64), @Const(r_yz::Float64), @Const(diff_zy::Float64),
        @Const(r_xz::Float64), @Const(r_zx::Float64), @Const(diff_xz::Float64),
        @Const(r_yx::Float64), @Const(r_xy::Float64), @Const(diff_yx::Float64),
        @Const(dt_gamma::Float64),
        ::Type{FT},
    ) where {FT}
    bid = Int(@index(Global, Linear))
    if bid <= n_chunk
        gnode = node0 + bid
        s = (gnode - 1) % nn + 1
        cell_lin = (gnode - 1) ÷ nn
        ix = cell_lin % nx + 1
        rem_c = cell_lin ÷ nx
        jy = rem_c % ny + 1
        kz = rem_c ÷ ny + 1
        ig = ix0 + ix
        jg = jy0 + jy
        kg = kz0 + kz

        active = true
        if mask_e !== nothing
            st_val = @inbounds mask_e[fab_idx].arr[ig, jg, kg, 1]
            active = Bit.is_kinetic_active(st_val) || Bit.is_kinetic_buffer(st_val)
        end

        @inbounds if active
            s_off = (gnode - 1) * nh
            Ex_r = Float64(ex_e[fab_idx].arr[ig, jg, kg, s])
            Ey_r = Float64(ey_e[fab_idx].arr[ig, jg, kg, s])
            Ez_r = Float64(ez_e[fab_idx].arr[ig, jg, kg, s])
            Bx_r = Float64(bx_e[fab_idx].arr[ig, jg, kg, s]) + (b0x_e !== nothing ? Float64(b0x_e[fab_idx].arr[ig, jg, kg, s]) : 0.0)
            By_r = Float64(by_e[fab_idx].arr[ig, jg, kg, s]) + (b0y_e !== nothing ? Float64(b0y_e[fab_idx].arr[ig, jg, kg, s]) : 0.0)
            Bz_r = Float64(bz_e[fab_idx].arr[ig, jg, kg, s]) + (b0z_e !== nothing ? Float64(b0z_e[fab_idx].arr[ig, jg, kg, s]) : 0.0)
            sqrt2 = sqrt(2.0)

            if Bx_r == 0.0 && By_r == 0.0 && Bz_r == 0.0
                if Ex_r == 0.0 && Ey_r == 0.0 && Ez_r == 0.0
                    for h in 1:nh
                        C[s_off + h] /= FT(1.0 + dt_gamma * Float64(crates[h]))
                    end
                else
                    c_ex0 = sqrt2 * (Ex_r * qm_om) * inv_ax
                    c_ey0 = sqrt2 * (Ey_r * qm_om) * inv_ay
                    c_ez0 = sqrt2 * (Ez_r * qm_om) * inv_az
                    for h in 1:nh
                        md = modes[h]
                        n = Int(md[1]); m = Int(md[2]); p = Int(md[3])
                        sum_off = 0.0
                        xm[h] > 0 && c_ex0 != 0.0 && (sum_off += c_ex0 * Float64(sidx[n + 1]) * Float64(C[s_off + Int(xm[h])]))
                        ym[h] > 0 && c_ey0 != 0.0 && (sum_off += c_ey0 * Float64(sidx[m + 1]) * Float64(C[s_off + Int(ym[h])]))
                        zm[h] > 0 && c_ez0 != 0.0 && (sum_off += c_ez0 * Float64(sidx[p + 1]) * Float64(C[s_off + Int(zm[h])]))
                        C[s_off + h] = FT((Float64(C[s_off + h]) + dt_gamma * sum_off) / (1.0 + dt_gamma * Float64(crates[h])))
                    end
                end
            else
                Ex = Ex_r * qm_om; Ey = Ey_r * qm_om; Ez = Ez_r * qm_om
                Bx = Bx_r * qm_om; By = By_r * qm_om; Bz = Bz_r * qm_om
                bnorm2 = 0.0
                for idx in 1:nh
                    bv = Float64(C[s_off + idx])
                    b[bid, idx] = bv
                    bnorm2 += bv * bv
                    idv = 1.0 / (1.0 + dt_gamma * Float64(crates[idx]))
                    inv_d[bid, idx] = idv
                    x[bid, idx] = bv * idv
                end
                thr = 1.0e-12 * max(1.0, sqrt(bnorm2))
                converged = false
                restarts = 1
                while restarts <= 20 && !converged
                    _apply_sparse_local_op!(
                        w, bid, x, crates, sidx, modes,
                        xm, ym, zm, mm_yz, mp_yz, pm_yz, mm_xz, np_xz, pm_xz, mm_yx, nm_yx, mn_yx,
                        nh, Ex, Ey, Ez, Bx, By, Bz, ux, uy, uz,
                        inv_ax, inv_ay, inv_az, r_zy, r_yz, diff_zy, r_xz, r_zx, diff_xz, r_yx, r_xy, diff_yx,
                        dt_gamma,
                    )
                    r2 = 0.0
                    for idx in 1:nh
                        rv = b[bid, idx] - w[bid, idx]
                        r[bid, idx] = rv
                        r2 += rv * rv
                    end
                    beta = sqrt(r2)
                    if beta <= thr
                        converged = true
                    else
                        g[bid, 1] = beta
                        for k in 2:(mmax + 1)
                            g[bid, k] = 0.0
                        end
                        inv_b = inv(beta)
                        for idx in 1:nh
                            V[bid, idx, 1] = r[bid, idx] * inv_b
                        end

                        k_last = 0
                        j = 1
                        done_inner = false
                        while j <= mmax && !done_inner
                            for idx in 1:nh
                                z[bid, idx] = V[bid, idx, j] * inv_d[bid, idx]
                            end
                            _apply_sparse_local_op!(
                                w, bid, z, crates, sidx, modes,
                                xm, ym, zm, mm_yz, mp_yz, pm_yz, mm_xz, np_xz, pm_xz, mm_yx, nm_yx, mn_yx,
                                nh, Ex, Ey, Ez, Bx, By, Bz, ux, uy, uz,
                                inv_ax, inv_ay, inv_az, r_zy, r_yz, diff_zy, r_xz, r_zx, diff_xz, r_yx, r_xy, diff_yx,
                                dt_gamma,
                            )
                            for i in 1:j
                                sdot = 0.0
                                for idx in 1:nh
                                    sdot += V[bid, idx, i] * w[bid, idx]
                                end
                                H[bid, i, j] = sdot
                                for idx in 1:nh
                                    w[bid, idx] -= sdot * V[bid, idx, i]
                                end
                            end
                            wn2 = 0.0
                            for idx in 1:nh
                                wn2 += w[bid, idx] * w[bid, idx]
                            end
                            hn = sqrt(wn2)
                            H[bid, j + 1, j] = hn
                            if hn > 1.0e-30
                                inv_h = inv(hn)
                                for idx in 1:nh
                                    V[bid, idx, j + 1] = w[bid, idx] * inv_h
                                end
                            end
                            for i in 1:(j - 1)
                                h1 = H[bid, i, j]; h2 = H[bid, i + 1, j]
                                H[bid, i, j] = cs[bid, i] * h1 + sn[bid, i] * h2
                                H[bid, i + 1, j] = -sn[bid, i] * h1 + cs[bid, i] * h2
                            end
                            hjj = H[bid, j, j]; hj1 = H[bid, j + 1, j]
                            denom = hypot(hjj, hj1)
                            c_j = denom > 0.0 ? hjj / denom : 1.0
                            s_j = denom > 0.0 ? hj1 / denom : 0.0
                            cs[bid, j] = c_j; sn[bid, j] = s_j
                            H[bid, j, j] = c_j * hjj + s_j * hj1
                            H[bid, j + 1, j] = 0.0
                            g1 = g[bid, j]
                            g[bid, j] = c_j * g1
                            g[bid, j + 1] = -s_j * g1
                            k_last = j
                            if abs(g[bid, j + 1]) <= thr
                                done_inner = true
                            else
                                j += 1
                            end
                        end

                        for i in k_last:-1:1
                            sback = g[bid, i]
                            for l in (i + 1):k_last
                                sback -= H[bid, i, l] * y[bid, l]
                            end
                            y[bid, i] = sback / H[bid, i, i]
                        end
                        for jj in 1:k_last
                            yj = y[bid, jj]
                            for idx in 1:nh
                                x[bid, idx] += yj * V[bid, idx, jj] * inv_d[bid, idx]
                            end
                        end
                        if abs(g[bid, k_last + 1]) <= thr
                            converged = true
                        else
                            restarts += 1
                        end
                    end
                end
                for idx in 1:nh
                    C[s_off + idx] = FT(x[bid, idx])
                end
            end
        end
    end
end

function LH._gpu_solve_vlasov_local_implicit!(
        grid::LH.HermiteGrid{ND},
        state::LH.AbstractSpeciesState{ND, FT},
        fields::LH.MaxwellFields{ND},
        dt_gamma::Float64,
        wpe_wce::Float64,
        active_mask::Union{Nothing, AMReX.JliMultiFab},
    )::Nothing where {ND, FT <: AbstractFloat}
    backend = _ensure_grid_backend(grid, fields.Ex)
    sp = state.species
    Mx, My, Mz = sp.M
    nh = state isa LH.SpeciesState ? Mx * My * Mz : state.table.n_modes
    nn = grid.P^ND

    qm_om = (Float64(sp.q) / Float64(sp.m)) / wpe_wce
    ux, uy, uz = Float64(sp.u[1]), Float64(sp.u[2]), Float64(sp.u[3])
    αx, αy, αz = Float64(sp.alpha[1]), Float64(sp.alpha[2]), Float64(sp.alpha[3])
    inv_αx, inv_αy, inv_αz = inv(αx), inv(αy), inv(αz)
    r_zy = αz * inv_αy; r_yz = αy * inv_αz; diff_zy = r_zy - r_yz
    r_xz = αx * inv_αz; r_zx = αz * inv_αx; diff_xz = r_xz - r_zx
    r_yx = αy * inv_αx; r_xy = αx * inv_αy; diff_yx = r_yx - r_xy

    ex_e = _get_desc(fields.Ex).entries
    ey_e = _get_desc(fields.Ey).entries
    ez_e = _get_desc(fields.Ez).entries
    bx_e = _get_desc(fields.Bx).entries
    by_e = _get_desc(fields.By).entries
    bz_e = _get_desc(fields.Bz).entries
    has_B0 = fields.has_B0[]
    b0x_e = has_B0 ? _get_desc(fields.B0x).entries : nothing
    b0y_e = has_B0 ? _get_desc(fields.B0y).entries : nothing
    b0z_e = has_B0 ? _get_desc(fields.B0z).entries : nothing
    mask_e = active_mask !== nothing ? _get_desc(active_mask).entries : nothing
    gid_map = _gid_to_fab_map(fields.Ex)

    max_patch_nodes = maximum(p -> p.n_nodes * length(p.rx) * length(p.ry) * length(p.rz), state.patches; init = 0)
    max_patch_nodes == 0 && return nothing
    g_sc = _get_gmres_gpu_scratch(backend, nh, max_patch_nodes)

    _with_ext_stream(; sync_on_exit = false) do
        if state isa LH.SpeciesState
            sp_c = _get_species_gpu_cache(backend, sp)
            for patch in state.patches
                nx, ny, nz = length(patch.rx), length(patch.ry), length(patch.rz)
                tot_nodes = patch.n_nodes * nx * ny * nz
                tot_nodes == 0 && continue
                fab_idx = gid_map[patch.grid_idx]
                ix0, jy0, kz0 = first(patch.rx) - 1, first(patch.ry) - 1, first(patch.rz) - 1
                node0 = 0
                while node0 < tot_nodes
                    n_chunk = min(g_sc.B, tot_nodes - node0)
                    _solve_local_implicit_dense_kernel!(backend, 64)(
                        patch.C, sp_c.coll_rate, sp_c.sqrt_idx,
                        ex_e, ey_e, ez_e, bx_e, by_e, bz_e,
                        b0x_e, b0y_e, b0z_e, mask_e, fab_idx,
                        g_sc.V, g_sc.H, g_sc.cs, g_sc.sn, g_sc.g, g_sc.y,
                        g_sc.w, g_sc.z, g_sc.r, g_sc.inv_diag, g_sc.x, g_sc.b,
                        node0, n_chunk, g_sc.mmax, nx, ny, nn, ix0, jy0, kz0, Mx, My, Mz,
                        qm_om, ux, uy, uz, inv_αx, inv_αy, inv_αz,
                        r_zy, r_yz, diff_zy, r_xz, r_zx, diff_xz, r_yx, r_xy, diff_yx,
                        dt_gamma, FT;
                        ndrange = n_chunk,
                    )
                    node0 += n_chunk
                end
            end
        else
            sp_c = _get_sparse_species_gpu_cache(backend, state)
            for patch in state.patches
                nx, ny, nz = length(patch.rx), length(patch.ry), length(patch.rz)
                tot_nodes = patch.n_nodes * nx * ny * nz
                tot_nodes == 0 && continue
                fab_idx = gid_map[patch.grid_idx]
                ix0, jy0, kz0 = first(patch.rx) - 1, first(patch.ry) - 1, first(patch.rz) - 1
                node0 = 0
                while node0 < tot_nodes
                    n_chunk = min(g_sc.B, tot_nodes - node0)
                    _solve_local_implicit_sparse_kernel!(backend, 64)(
                        patch.C, sp_c.coll_rate_1d, sp_c.sqrt_idx, sp_c.modes,
                        sp_c.xm, sp_c.ym, sp_c.zm,
                        sp_c.mm_yz, sp_c.mp_yz, sp_c.pm_yz,
                        sp_c.mm_xz, sp_c.np_xz, sp_c.pm_xz,
                        sp_c.mm_yx, sp_c.nm_yx, sp_c.mn_yx,
                        ex_e, ey_e, ez_e, bx_e, by_e, bz_e,
                        b0x_e, b0y_e, b0z_e, mask_e, fab_idx,
                        g_sc.V, g_sc.H, g_sc.cs, g_sc.sn, g_sc.g, g_sc.y,
                        g_sc.w, g_sc.z, g_sc.r, g_sc.inv_diag, g_sc.x, g_sc.b,
                        node0, n_chunk, g_sc.mmax, nx, ny, nn, nh, ix0, jy0, kz0,
                        qm_om, ux, uy, uz, inv_αx, inv_αy, inv_αz,
                        r_zy, r_yz, diff_zy, r_xz, r_zx, diff_xz, r_yx, r_xy, diff_yx,
                        dt_gamma, FT;
                        ndrange = n_chunk,
                    )
                    node0 += n_chunk
                end
            end
        end
    end
    return nothing
end
