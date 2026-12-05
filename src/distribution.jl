# ==============================================================================
# Per-Patch Contiguous Hermite Distribution Storage & MPI Face-Trace Exchange
# ==============================================================================

"Abstract supertype for per-species multi-patch Hermite distribution states."
abstract type AbstractSpeciesState{ND, FT <: AbstractFloat} end

abstract type _AbstractSpeciesPatch{ND, FT <: AbstractFloat} end

"""
    SpeciesPatch{ND, FT}

Contiguous per-AMReX-patch storage for a single species' AW Hermite coefficients
`C_{n,m,p}^s` on spatial DG cells `(i, j, k) ∈ rx × ry × rz`.

Layout:
- `C`, `C0`, `rhs`: `Array{FT, 7}` of shape `(Mx, My, Mz, P^ND, nx, ny, nz)`
  with Hermite velocity indices `(n+1, m+1, p+1)` innermost for SIMD locality in
  Lorentz force and streaming kernels.
- Neighbor face-trace buffers `x_lo_nbr`, `x_hi_nbr` (and `y_*`, `z_*` in 2D/3D)
  hold the exterior face values at patch boundaries populated by
  `exchange_face_traces!`.
"""
struct SpeciesPatch{
        ND, FT <: AbstractFloat, A7 <: AbstractArray{FT, 7}, A6 <: AbstractArray{FT, 6},
    } <: _AbstractSpeciesPatch{ND, FT}
    grid_idx::Int
    rx::UnitRange{Int}
    ry::UnitRange{Int}
    rz::UnitRange{Int}
    P::Int
    n_nodes::Int
    n_face::Int
    C::A7
    C0::A7
    rhs::A7
    # Exterior face traces at patch boundaries: (Mx, My, Mz, n_face, n_t1, n_t2)
    x_lo_nbr::A6
    x_hi_nbr::A6
    y_lo_nbr::A6
    y_hi_nbr::A6
    z_lo_nbr::A6
    z_hi_nbr::A6
end

function SpeciesPatch{ND, FT}(
        grid_idx::Int,
        rx::UnitRange{Int},
        ry::UnitRange{Int},
        rz::UnitRange{Int},
        P::Int,
        n_nodes::Int,
        n_face::Int,
        C::A7,
        C0::A7,
        rhs::A7,
        x_lo_nbr::A6,
        x_hi_nbr::A6,
        y_lo_nbr::A6,
        y_hi_nbr::A6,
        z_lo_nbr::A6,
        z_hi_nbr::A6,
    ) where {ND, FT <: AbstractFloat, A7 <: AbstractArray{FT, 7}, A6 <: AbstractArray{FT, 6}}
    return SpeciesPatch{ND, FT, A7, A6}(
        grid_idx, rx, ry, rz, P, n_nodes, n_face, C, C0, rhs,
        x_lo_nbr, x_hi_nbr, y_lo_nbr, y_hi_nbr, z_lo_nbr, z_hi_nbr,
    )
end

# Precomputed direct patch-to-patch face copy descriptor for single-rank runs
struct _FaceCopyDesc
    dst_patch::Int
    src_patch::Int
    axis::Int
    dst_is_hi::Bool
    src_cell::Int
    dst_t1::UnitRange{Int}
    src_t1::UnitRange{Int}
    dst_t2::UnitRange{Int}
    src_t2::UnitRange{Int}
end

# Boundary face descriptor on uncovered physical or coarse-fine patch boundaries
struct _UncoveredFace
    patch_idx::Int
    axis::Int
    is_hi::Bool
    t1::Int
    t2::Int
end

"""
    SpeciesState{ND, FT}

Full multi-patch MPI state of one plasma species on `HermiteGrid{ND}`, pairing
a `HermiteSpecies{FT}` descriptor with per-patch `SpeciesPatch` storage and a
reusable chunked AMReX face-trace `MultiFab` for inter-patch/MPI communication.
"""
struct SpeciesState{
        ND, FT <: AbstractFloat, A7 <: AbstractArray{FT, 7}, A6 <: AbstractArray{FT, 6},
    } <: AbstractSpeciesState{ND, FT}
    species::HermiteSpecies{FT}
    patches::Vector{SpeciesPatch{ND, FT, A7, A6}}
    patch_map::Dict{Int, Int}
    chunk_h::Int
    trace_mf::AMReX.JlMultiFabAllocated
    local_copies::Vector{_FaceCopyDesc}
    uncovered_faces::Vector{_UncoveredFace}
end

function SpeciesState{ND, FT}(
        species::HermiteSpecies{FT},
        patches::Vector{SpeciesPatch{ND, FT, A7, A6}},
        patch_map::Dict{Int, Int},
        chunk_h::Int,
        trace_mf::AMReX.JlMultiFabAllocated,
        local_copies::Vector{_FaceCopyDesc},
        uncovered_faces::Vector{_UncoveredFace},
    ) where {ND, FT <: AbstractFloat, A7 <: AbstractArray{FT, 7}, A6 <: AbstractArray{FT, 6}}
    return SpeciesState{ND, FT, A7, A6}(
        species, patches, patch_map, chunk_h, trace_mf, local_copies, uncovered_faces,
    )
end

function _build_local_face_copies(patches::AbstractVector, grid::HermiteGrid{ND}) where {ND}
    descs = _FaceCopyDesc[]
    Int(AMReX.parallel_nprocs()) == 1 || return descs

    drx, dry, drz = grid.dom_bounds
    dom_lo = (first(drx), first(dry), first(drz))
    dom_hi = (last(drx), last(dry), last(drz))
    per = grid.is_periodic

    @inline _patch_ranges(p) = (p.rx, p.ry, p.rz)
    @inline _transverse_axes(ax::Int) = ax == 1 ? (2, 3) : (ax == 2 ? (1, 3) : (1, 2))

    for (dp, p) in enumerate(patches)
        pr = _patch_ranges(p)
        for ax in 1:ND
            t1_ax, t2_ax = _transverse_axes(ax)
            for dst_is_hi in (false, true)
                nbr_c = dst_is_hi ? last(pr[ax]) + 1 : first(pr[ax]) - 1
                if nbr_c < dom_lo[ax]
                    per[ax] || continue
                    nbr_c = dom_hi[ax]
                elseif nbr_c > dom_hi[ax]
                    per[ax] || continue
                    nbr_c = dom_lo[ax]
                end

                for (sp_idx, q) in enumerate(patches)
                    qr = _patch_ranges(q)
                    nbr_c in qr[ax] || continue
                    ov1 = Base.intersect(pr[t1_ax], qr[t1_ax])
                    isempty(ov1) && continue
                    ov2 = Base.intersect(pr[t2_ax], qr[t2_ax])
                    isempty(ov2) && continue

                    src_cell = nbr_c - first(qr[ax]) + 1
                    dst_t1 = (first(ov1) - first(pr[t1_ax]) + 1):(last(ov1) - first(pr[t1_ax]) + 1)
                    src_t1 = (first(ov1) - first(qr[t1_ax]) + 1):(last(ov1) - first(qr[t1_ax]) + 1)
                    dst_t2 = (first(ov2) - first(pr[t2_ax]) + 1):(last(ov2) - first(pr[t2_ax]) + 1)
                    src_t2 = (first(ov2) - first(qr[t2_ax]) + 1):(last(ov2) - first(qr[t2_ax]) + 1)
                    push!(descs, _FaceCopyDesc(dp, sp_idx, ax, dst_is_hi, src_cell, dst_t1, src_t1, dst_t2, src_t2))
                end
            end
        end
    end
    return descs
end

function _cpu_make_species_state(
        grid::HermiteGrid{ND},
        species::HermiteSpecies{FT},
        chunk_h::Int,
    ) where {ND, FT <: AbstractFloat}
    P = grid.P
    nn = P^ND
    nf = ND == 1 ? 1 : P^(ND - 1)
    Mx, My, Mz = species.M
    nh = Mx * My * Mz
    ch = min(nh, max(1, chunk_h))

    ba = AMReX.box_array(grid, grid.coupling_level)
    dm = AMReX.dist_map(grid, grid.coupling_level)
    # 2 faces (lo, hi) * nf face nodes * ch Hermite modes per chunk
    trace_mf = AMReX.MultiFab(ba, dm, 2 * nf * ch, 1)
    AMReX.set_val!(trace_mf, 0.0)

    patches = SpeciesPatch{ND, FT, Array{FT, 7}, Array{FT, 6}}[]
    pmap = Dict{Int, Int}()
    AMReX.each_fab(trace_mf) do mfi, vbx, _
        gidx = Int(AMReX.grid_index(mfi))
        rx, ry, rz = AMReX.bounds(vbx)
        nx, ny, nz = length(rx), length(ry), length(rz)
        C = zeros(FT, Mx, My, Mz, nn, nx, ny, nz)
        C0 = zeros(FT, Mx, My, Mz, nn, nx, ny, nz)
        rhs = zeros(FT, Mx, My, Mz, nn, nx, ny, nz)

        x_lo = zeros(FT, Mx, My, Mz, nf, ny, nz)
        x_hi = zeros(FT, Mx, My, Mz, nf, ny, nz)
        y_lo = ND >= 2 ? zeros(FT, Mx, My, Mz, nf, nx, nz) : zeros(FT, 0, 0, 0, 0, 0, 0)
        y_hi = ND >= 2 ? zeros(FT, Mx, My, Mz, nf, nx, nz) : zeros(FT, 0, 0, 0, 0, 0, 0)
        z_lo = ND == 3 ? zeros(FT, Mx, My, Mz, nf, nx, ny) : zeros(FT, 0, 0, 0, 0, 0, 0)
        z_hi = ND == 3 ? zeros(FT, Mx, My, Mz, nf, nx, ny) : zeros(FT, 0, 0, 0, 0, 0, 0)

        push!(
            patches, SpeciesPatch{ND, FT, Array{FT, 7}, Array{FT, 6}}(
                gidx, rx, ry, rz, P, nn, nf, C, C0, rhs,
                x_lo, x_hi, y_lo, y_hi, z_lo, z_hi,
            )
        )
        pmap[gidx] = length(patches)
    end

    local_copies = _build_local_face_copies(patches, grid)
    geom = AMReX.geometry(grid, grid.coupling_level)
    uncovered = _build_uncovered_faces(patches, pmap, ba, dm, geom)
    return SpeciesState{ND, FT, Array{FT, 7}, Array{FT, 6}}(
        species, patches, pmap, ch, trace_mf, local_copies, uncovered,
    )
end

function SpeciesState(
        grid::HermiteGrid{ND},
        species::HermiteSpecies{FT};
        chunk_h::Int = 64,
    ) where {ND, FT <: AbstractFloat}
    if grid.is_gpu
        return _gpu_make_species_state(grid, species, chunk_h)
    end
    return _cpu_make_species_state(grid, species, chunk_h)
end

function _build_uncovered_faces(
        patches::AbstractVector{<:_AbstractSpeciesPatch{ND}},
        pmap::Dict{Int, Int},
        ba::AMReX.JlBoxArray,
        dm::AMReX.JlDistributionMapping,
        geom::AMReX.JlGeometry,
    ) where {ND}
    faces = _UncoveredFace[]
    cover_mf = AMReX.MultiFab(ba, dm, 1, 1)
    AMReX.each_fab(cover_mf) do _, vbx, arr
        @inbounds for k in axes(arr, 3), j in axes(arr, 2), i in axes(arr, 1)
            arr[i, j, k, 1] = 0.0
        end
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for k in rz, j in ry, i in rx
            arr[i, j, k, 1] = 1.0
        end
    end
    AMReX.fill_boundary!(cover_mf, geom)
    AMReX.each_fab(cover_mf) do mfi, vbx, arr
        p_idx = pmap[Int(AMReX.grid_index(mfi))]
        _ = patches[p_idx]
        rx, ry, rz = AMReX.bounds(vbx)
        nx, ny, nz = length(rx), length(ry), length(rz)
        @inbounds begin
            for t2 in 1:nz, t1 in 1:ny
                jg = first(ry) + t1 - 1
                kg = first(rz) + t2 - 1
                arr[first(rx) - 1, jg, kg, 1] < 0.5 && push!(faces, _UncoveredFace(p_idx, 1, false, t1, t2))
                arr[last(rx) + 1, jg, kg, 1] < 0.5 && push!(faces, _UncoveredFace(p_idx, 1, true, t1, t2))
            end
            if ND >= 2
                for t2 in 1:nz, t1 in 1:nx
                    ig = first(rx) + t1 - 1
                    kg = first(rz) + t2 - 1
                    arr[ig, first(ry) - 1, kg, 1] < 0.5 && push!(faces, _UncoveredFace(p_idx, 2, false, t1, t2))
                    arr[ig, last(ry) + 1, kg, 1] < 0.5 && push!(faces, _UncoveredFace(p_idx, 2, true, t1, t2))
                end
            end
            if ND == 3
                for t2 in 1:ny, t1 in 1:nx
                    ig = first(rx) + t1 - 1
                    jg = first(ry) + t2 - 1
                    arr[ig, jg, first(rz) - 1, 1] < 0.5 && push!(faces, _UncoveredFace(p_idx, 3, false, t1, t2))
                    arr[ig, jg, last(rz) + 1, 1] < 0.5 && push!(faces, _UncoveredFace(p_idx, 3, true, t1, t2))
                end
            end
        end
    end
    return faces
end

# Face node index mapping: given spatial axis `ax`, side `side ∈ {1, P}`, and
# linear face index `f ∈ 1:P^(ND-1)`, return the volume node index `sp ∈ 1:P^ND`.
@inline function _face_to_vol_node(ax::Int, side::Int, f::Int, P::Int, ::Val{1})::Int
    return side
end

@inline function _face_to_vol_node(ax::Int, side::Int, f::Int, P::Int, ::Val{2})::Int
    return ax == 1 ? node_index_2d(side, f, P) : node_index_2d(f, side, P)
end

@inline function _face_to_vol_node(ax::Int, side::Int, f::Int, P::Int, ::Val{3})::Int
    f1 = (f - 1) % P + 1
    f2 = (f - 1) ÷ P + 1
    if ax == 1
        return node_index_3d(side, f1, f2, P)
    elseif ax == 2
        return node_index_3d(f1, side, f2, P)
    else
        return node_index_3d(f1, f2, side, P)
    end
end

function _exchange_trace_chunk!(
        state::SpeciesState{ND, FT},
        mf::AMReX.JlMultiFabAllocated,
        geom,
        ax::Int,
        c0::Int,
        nc::Int,
        hi_offset::Int,
        P::Int,
        nf::Int,
        nh::Int,
    ) where {ND, FT <: AbstractFloat}
    # 1. Pack patch boundary cells' lo-face (side=1) and hi-face (side=P) into trace_mf
    AMReX.each_fab(mf) do mfi, _, arr
        gidx = Int(AMReX.grid_index(mfi))
        patch = state.patches[state.patch_map[gidx]]
        rx, ry, rz = patch.rx, patch.ry, patch.rz
        nx, ny, nz = length(rx), length(ry), length(rz)
        nn = patch.n_nodes
        C = patch.C
        @inbounds if ax == 1
            i_lo_g = first(rx)
            i_hi_g = last(rx)
            for kz in 1:nz, jy in 1:ny
                kg = first(rz) + kz - 1
                jg = first(ry) + jy - 1
                yz_off = nx * ((jy - 1) + ny * (kz - 1))
                for f in 1:nf
                    sp_lo = _face_to_vol_node(1, 1, f, P, Val(ND))
                    sp_hi = _face_to_vol_node(1, P, f, P, Val(ND))
                    base_C_lo = ((sp_lo - 1) + nn * yz_off) * nh + (c0 - 1)
                    base_C_hi = ((sp_hi - 1) + nn * ((nx - 1) + yz_off)) * nh + (c0 - 1)
                    base_lo = (f - 1) * nc
                    base_hi = hi_offset + base_lo
                    for h in 1:nc
                        arr[i_lo_g, jg, kg, base_lo + h] = Float64(C[base_C_lo + h])
                        arr[i_hi_g, jg, kg, base_hi + h] = Float64(C[base_C_hi + h])
                    end
                end
            end
        elseif ax == 2
            j_lo_g = first(ry)
            j_hi_g = last(ry)
            for kz in 1:nz, ix in 1:nx
                kg = first(rz) + kz - 1
                ig = first(rx) + ix - 1
                lo_off = (ix - 1) + nx * (ny * (kz - 1))
                hi_off = (ix - 1) + nx * ((ny - 1) + ny * (kz - 1))
                for f in 1:nf
                    sp_lo = _face_to_vol_node(2, 1, f, P, Val(ND))
                    sp_hi = _face_to_vol_node(2, P, f, P, Val(ND))
                    base_C_lo = ((sp_lo - 1) + nn * lo_off) * nh + (c0 - 1)
                    base_C_hi = ((sp_hi - 1) + nn * hi_off) * nh + (c0 - 1)
                    base_lo = (f - 1) * nc
                    base_hi = hi_offset + base_lo
                    for h in 1:nc
                        arr[ig, j_lo_g, kg, base_lo + h] = Float64(C[base_C_lo + h])
                        arr[ig, j_hi_g, kg, base_hi + h] = Float64(C[base_C_hi + h])
                    end
                end
            end
        else
            k_lo_g = first(rz)
            k_hi_g = last(rz)
            for jy in 1:ny, ix in 1:nx
                jg = first(ry) + jy - 1
                ig = first(rx) + ix - 1
                lo_off = (ix - 1) + nx * (jy - 1)
                hi_off = lo_off + nx * ny * (nz - 1)
                for f in 1:nf
                    sp_lo = _face_to_vol_node(3, 1, f, P, Val(ND))
                    sp_hi = _face_to_vol_node(3, P, f, P, Val(ND))
                    base_C_lo = ((sp_lo - 1) + nn * lo_off) * nh + (c0 - 1)
                    base_C_hi = ((sp_hi - 1) + nn * hi_off) * nh + (c0 - 1)
                    base_lo = (f - 1) * nc
                    base_hi = hi_offset + base_lo
                    for h in 1:nc
                        arr[ig, jg, k_lo_g, base_lo + h] = Float64(C[base_C_lo + h])
                        arr[ig, jg, k_hi_g, base_hi + h] = Float64(C[base_C_hi + h])
                    end
                end
            end
        end
    end

    # 2. MPI + inter-patch + periodic halo exchange via AMReX
    AMReX.fill_boundary!(mf, geom)

    # 3. Unpack neighbor ghost cells into patch.*_nbr buffers
    AMReX.each_fab(mf) do mfi, _, arr
        gidx = Int(AMReX.grid_index(mfi))
        patch = state.patches[state.patch_map[gidx]]
        rx, ry, rz = patch.rx, patch.ry, patch.rz
        nx, ny, nz = length(rx), length(ry), length(rz)
        @inbounds if ax == 1
            ilo_nbr = first(rx) - 1
            ihi_nbr = last(rx) + 1
            xlo = patch.x_lo_nbr
            xhi = patch.x_hi_nbr
            for kz in 1:nz, jy in 1:ny
                kg = first(rz) + kz - 1
                jg = first(ry) + jy - 1
                yz_off = (jy - 1) + ny * (kz - 1)
                for f in 1:nf
                    base_nbr = ((f - 1) + nf * yz_off) * nh + (c0 - 1)
                    base_lo = (f - 1) * nc
                    base_hi = hi_offset + base_lo
                    for h in 1:nc
                        # Left neighbor cell's right face is in hi_offset slot
                        xlo[base_nbr + h] = FT(arr[ilo_nbr, jg, kg, base_hi + h])
                        # Right neighbor cell's left face is in lo slot
                        xhi[base_nbr + h] = FT(arr[ihi_nbr, jg, kg, base_lo + h])
                    end
                end
            end
        elseif ax == 2
            jlo_nbr = first(ry) - 1
            jhi_nbr = last(ry) + 1
            ylo = patch.y_lo_nbr
            yhi = patch.y_hi_nbr
            for kz in 1:nz, ix in 1:nx
                kg = first(rz) + kz - 1
                ig = first(rx) + ix - 1
                xz_off = (ix - 1) + nx * (kz - 1)
                for f in 1:nf
                    base_nbr = ((f - 1) + nf * xz_off) * nh + (c0 - 1)
                    base_lo = (f - 1) * nc
                    base_hi = hi_offset + base_lo
                    for h in 1:nc
                        ylo[base_nbr + h] = FT(arr[ig, jlo_nbr, kg, base_hi + h])
                        yhi[base_nbr + h] = FT(arr[ig, jhi_nbr, kg, base_lo + h])
                    end
                end
            end
        else
            klo_nbr = first(rz) - 1
            khi_nbr = last(rz) + 1
            zlo = patch.z_lo_nbr
            zhi = patch.z_hi_nbr
            for jy in 1:ny, ix in 1:nx
                jg = first(ry) + jy - 1
                ig = first(rx) + ix - 1
                xy_off = (ix - 1) + nx * (jy - 1)
                for f in 1:nf
                    base_nbr = ((f - 1) + nf * xy_off) * nh + (c0 - 1)
                    base_lo = (f - 1) * nc
                    base_hi = hi_offset + base_lo
                    for h in 1:nc
                        zlo[base_nbr + h] = FT(arr[ig, jg, klo_nbr, base_hi + h])
                        zhi[base_nbr + h] = FT(arr[ig, jg, khi_nbr, base_lo + h])
                    end
                end
            end
        end
    end
    return nothing
end

function _exchange_local_face_traces!(
        state::SpeciesState{ND, FT},
        P::Int,
        nf::Int,
        nh::Int,
    ) where {ND, FT <: AbstractFloat}
    patches = state.patches
    for d in state.local_copies
        dst_p = patches[d.dst_patch]
        src_p = patches[d.src_patch]
        C_src = src_p.C
        Mx, My, Mz = size(C_src, 1), size(C_src, 2), size(C_src, 3)
        side = d.dst_is_hi ? 1 : P
        n1 = length(d.dst_t1)
        n2 = length(d.dst_t2)
        d1_0, s1_0 = first(d.dst_t1) - 1, first(d.src_t1) - 1
        d2_0, s2_0 = first(d.dst_t2) - 1, first(d.src_t2) - 1
        sc = d.src_cell

        @inbounds if d.axis == 1
            nbr = d.dst_is_hi ? dst_p.x_hi_nbr : dst_p.x_lo_nbr
            for k in 1:n2, j in 1:n1, f in 1:nf
                sp_src = _face_to_vol_node(1, side, f, P, Val(ND))
                for p in 1:Mz, m in 1:My, n in 1:Mx
                    nbr[n, m, p, f, d1_0 + j, d2_0 + k] = C_src[n, m, p, sp_src, sc, s1_0 + j, s2_0 + k]
                end
            end
        elseif d.axis == 2
            nbr = d.dst_is_hi ? dst_p.y_hi_nbr : dst_p.y_lo_nbr
            for k in 1:n2, i in 1:n1, f in 1:nf
                sp_src = _face_to_vol_node(2, side, f, P, Val(ND))
                for p in 1:Mz, m in 1:My, n in 1:Mx
                    nbr[n, m, p, f, d1_0 + i, d2_0 + k] = C_src[n, m, p, sp_src, s1_0 + i, sc, s2_0 + k]
                end
            end
        else
            nbr = d.dst_is_hi ? dst_p.z_hi_nbr : dst_p.z_lo_nbr
            for j in 1:n2, i in 1:n1, f in 1:nf
                sp_src = _face_to_vol_node(3, side, f, P, Val(3))
                for p in 1:Mz, m in 1:My, n in 1:Mx
                    nbr[n, m, p, f, d1_0 + i, d2_0 + j] = C_src[n, m, p, sp_src, s1_0 + i, s2_0 + j, sc]
                end
            end
        end
    end
    return nothing
end

"""
    exchange_face_traces!(state::SpeciesState{ND, FT}, grid::HermiteGrid{ND}; bc_type=:outflow, ext_trace_bc_cb=nothing)

Exchange boundary face traces of `state` across AMReX patches, periodic wraps,
and MPI ranks using `AMReX.fill_boundary!` on the chunked face-trace `MultiFab`,
then apply non-periodic physical domain boundary conditions (`:outflow`, `:reflect`,
or an external coupling callback `ext_trace_bc_cb(state, grid)`).
"""
function exchange_face_traces!(
        state::SpeciesState{ND, FT},
        grid::HermiteGrid{ND};
        bc_type::Symbol = :outflow,
        bc_config::Union{Nothing, BoundaryConfig{ND}} = nothing,
        species_idx::Int = 1,
        ext_trace_bc_cb = nothing,
    ) where {ND, FT <: AbstractFloat}
    if grid.is_gpu
        _gpu_exchange_face_traces!(grid, state, bc_type, ext_trace_bc_cb)
        return nothing
    end
    P = grid.P
    nf = ND == 1 ? 1 : P^(ND - 1)
    sp = state.species
    Mx, My, Mz = sp.M
    nh = Mx * My * Mz
    per = grid.is_periodic

    if Int(AMReX.parallel_nprocs()) == 1
        _exchange_local_face_traces!(state, P, nf, nh)
    else
        ch = state.chunk_h
        geom = AMReX.geometry(grid, grid.coupling_level)
        mf = state.trace_mf
        for ax in 1:ND
            c0 = 1
            while c0 <= nh
                c1 = min(nh, c0 + ch - 1)
                nc = c1 - c0 + 1
                hi_offset = nf * nc
                _exchange_trace_chunk!(state, mf, geom, ax, c0, nc, hi_offset, P, nf, nh)
                c0 = c1 + 1
            end
        end
    end

    # 4. External coupling boundary callback or non-periodic physical domain BCs
    if ext_trace_bc_cb !== nothing
        ext_trace_bc_cb(state, grid)
    elseif bc_config !== nothing && !all(per)
        drx, dry, drz = grid.dom_bounds
        xlo, xhi = first(drx), last(drx)
        ylo, yhi = first(dry), last(dry)
        zlo, zhi = first(drz), last(drz)
        for ax in 1:ND
            per[ax] && continue
            fb_lo = bc_config.faces[2 * ax - 1]
            fb_hi = bc_config.faces[2 * ax]
            c_lo = (fb_lo.kind === :inflow || fb_lo.kind === :open) && 1 <= species_idx <= length(fb_lo.C_in) && !isempty(fb_lo.C_in[species_idx]) ? fb_lo.C_in[species_idx] : nothing
            c_hi = (fb_hi.kind === :inflow || fb_hi.kind === :open) && 1 <= species_idx <= length(fb_hi.C_in) && !isempty(fb_hi.C_in[species_idx]) ? fb_hi.C_in[species_idx] : nothing
            for patch in state.patches
                rx, ry, rz = patch.rx, patch.ry, patch.rz
                nx, ny, nz = length(rx), length(ry), length(rz)
                C = patch.C
                if ax == 1
                    if first(rx) == xlo
                        if c_lo !== nothing
                            _fill_domain_trace_const_dense!(patch.x_lo_nbr, c_lo)
                        else
                            _fill_domain_trace_x!(patch.x_lo_nbr, C, 1, 1, P, ny, nz, Val(ND), fb_lo.kind)
                        end
                    end
                    if last(rx) == xhi
                        if c_hi !== nothing
                            _fill_domain_trace_const_dense!(patch.x_hi_nbr, c_hi)
                        else
                            _fill_domain_trace_x!(patch.x_hi_nbr, C, nx, P, P, ny, nz, Val(ND), fb_hi.kind)
                        end
                    end
                elseif ax == 2
                    if first(ry) == ylo
                        if c_lo !== nothing
                            _fill_domain_trace_const_dense!(patch.y_lo_nbr, c_lo)
                        else
                            _fill_domain_trace_y!(patch.y_lo_nbr, C, 1, 1, P, nx, nz, Val(ND), fb_lo.kind)
                        end
                    end
                    if last(ry) == yhi
                        if c_hi !== nothing
                            _fill_domain_trace_const_dense!(patch.y_hi_nbr, c_hi)
                        else
                            _fill_domain_trace_y!(patch.y_hi_nbr, C, ny, P, P, nx, nz, Val(ND), fb_hi.kind)
                        end
                    end
                else
                    if first(rz) == zlo
                        if c_lo !== nothing
                            _fill_domain_trace_const_dense!(patch.z_lo_nbr, c_lo)
                        else
                            _fill_domain_trace_z!(patch.z_lo_nbr, C, 1, 1, P, nx, ny, fb_lo.kind)
                        end
                    end
                    if last(rz) == zhi
                        if c_hi !== nothing
                            _fill_domain_trace_const_dense!(patch.z_hi_nbr, c_hi)
                        else
                            _fill_domain_trace_z!(patch.z_hi_nbr, C, nz, P, P, nx, ny, fb_hi.kind)
                        end
                    end
                end
            end
        end
    elseif !all(per)
        drx, dry, drz = grid.dom_bounds
        xlo, xhi = first(drx), last(drx)
        ylo, yhi = first(dry), last(dry)
        zlo, zhi = first(drz), last(drz)
        for ax in 1:ND
            per[ax] && continue
            for patch in state.patches
                rx, ry, rz = patch.rx, patch.ry, patch.rz
                nx, ny, nz = length(rx), length(ry), length(rz)
                C = patch.C
                if ax == 1
                    if first(rx) == xlo
                        _fill_domain_trace_x!(patch.x_lo_nbr, C, 1, 1, P, ny, nz, Val(ND), bc_type)
                    end
                    if last(rx) == xhi
                        _fill_domain_trace_x!(patch.x_hi_nbr, C, nx, P, P, ny, nz, Val(ND), bc_type)
                    end
                elseif ax == 2
                    if first(ry) == ylo
                        _fill_domain_trace_y!(patch.y_lo_nbr, C, 1, 1, P, nx, nz, Val(ND), bc_type)
                    end
                    if last(ry) == yhi
                        _fill_domain_trace_y!(patch.y_hi_nbr, C, ny, P, P, nx, nz, Val(ND), bc_type)
                    end
                else
                    if first(rz) == zlo
                        _fill_domain_trace_z!(patch.z_lo_nbr, C, 1, 1, P, nx, ny, bc_type)
                    end
                    if last(rz) == zhi
                        _fill_domain_trace_z!(patch.z_hi_nbr, C, nz, P, P, nx, ny, bc_type)
                    end
                end
            end
        end
    end
    return nothing
end

function _fill_domain_trace_const_dense!(nbr::Array{FT, 6}, c_in::Vector{Float64}) where {FT}
    Mx, My, Mz, nf, n1, n2 = size(nbr)
    nh = Mx * My * Mz
    @inbounds for j2 in 1:n2, j1 in 1:n1, f in 1:nf
        off = ((j2 - 1) * n1 + (j1 - 1)) * nf * nh + (f - 1) * nh
        for h in 1:nh
            nbr[off + h] = FT(c_in[h])
        end
    end
    return nothing
end

function _fill_domain_trace_const_sparse!(nbr::Array{FT, 4}, c_in::Vector{Float64}) where {FT}
    nh, nf, n1, n2 = size(nbr)
    @inbounds for j2 in 1:n2, j1 in 1:n1, f in 1:nf
        for h in 1:nh
            nbr[h, f, j1, j2] = FT(c_in[h])
        end
    end
    return nothing
end

function _fill_domain_trace_x!(nbr::Array{FT, 6}, C::Array{FT, 7}, ix::Int, side::Int, P::Int, ny::Int, nz::Int, ::Val{ND}, bc_type::Symbol) where {FT, ND}
    Mx, My, Mz, nf = size(nbr, 1), size(nbr, 2), size(nbr, 3), size(nbr, 4)
    is_ref = (bc_type === :reflect || bc_type === :perfect_conductor)
    @inbounds for kz in 1:nz, jy in 1:ny, f in 1:nf
        sp = _face_to_vol_node(1, side, f, P, Val(ND))
        for p in 1:Mz, m in 1:My, n in 1:Mx
            sgn = (is_ref && iseven(n)) ? -one(FT) : one(FT) # n-1 odd -> flip sign under vx -> -vx
            nbr[n, m, p, f, jy, kz] = sgn * C[n, m, p, sp, ix, jy, kz]
        end
    end
    return nothing
end

function _fill_domain_trace_y!(nbr::Array{FT, 6}, C::Array{FT, 7}, jy::Int, side::Int, P::Int, nx::Int, nz::Int, ::Val{ND}, bc_type::Symbol) where {FT, ND}
    Mx, My, Mz, nf = size(nbr, 1), size(nbr, 2), size(nbr, 3), size(nbr, 4)
    is_ref = (bc_type === :reflect || bc_type === :perfect_conductor)
    @inbounds for kz in 1:nz, ix in 1:nx, f in 1:nf
        sp = _face_to_vol_node(2, side, f, P, Val(ND))
        for p in 1:Mz, m in 1:My, n in 1:Mx
            sgn = (is_ref && iseven(m)) ? -one(FT) : one(FT)
            nbr[n, m, p, f, ix, kz] = sgn * C[n, m, p, sp, ix, jy, kz]
        end
    end
    return nothing
end

function _fill_domain_trace_z!(nbr::Array{FT, 6}, C::Array{FT, 7}, kz::Int, side::Int, P::Int, nx::Int, ny::Int, bc_type::Symbol) where {FT}
    Mx, My, Mz, nf = size(nbr, 1), size(nbr, 2), size(nbr, 3), size(nbr, 4)
    is_ref = (bc_type === :reflect || bc_type === :perfect_conductor)
    @inbounds for jy in 1:ny, ix in 1:nx, f in 1:nf
        sp = _face_to_vol_node(3, side, f, P, Val(3))
        for p in 1:Mz, m in 1:My, n in 1:Mx
            sgn = (is_ref && iseven(p)) ? -one(FT) : one(FT)
            nbr[n, m, p, f, ix, jy] = sgn * C[n, m, p, sp, ix, jy, kz]
        end
    end
    return nothing
end

# ------------------------------------------------------------------------------
# Compressed SparseSpeciesPatch & SparseSpeciesState (TotalDegree / HyperbolicCross)
# ------------------------------------------------------------------------------

"""
    SparseSpeciesPatch{ND, FT}

Contiguous per-AMReX-patch storage for compressed AW Hermite modes `(1:n_modes)`
with 5D array shape `(n_modes, P^ND, nx, ny, nz)`.
"""
struct SparseSpeciesPatch{
        ND, FT <: AbstractFloat, A5 <: AbstractArray{FT, 5}, A4 <: AbstractArray{FT, 4},
    } <: _AbstractSpeciesPatch{ND, FT}
    grid_idx::Int
    rx::UnitRange{Int}
    ry::UnitRange{Int}
    rz::UnitRange{Int}
    P::Int
    n_nodes::Int
    n_face::Int
    C::A5
    C0::A5
    rhs::A5
    x_lo_nbr::A4
    x_hi_nbr::A4
    y_lo_nbr::A4
    y_hi_nbr::A4
    z_lo_nbr::A4
    z_hi_nbr::A4
end

function SparseSpeciesPatch{ND, FT}(
        grid_idx::Int,
        rx::UnitRange{Int},
        ry::UnitRange{Int},
        rz::UnitRange{Int},
        P::Int,
        n_nodes::Int,
        n_face::Int,
        C::A5,
        C0::A5,
        rhs::A5,
        x_lo_nbr::A4,
        x_hi_nbr::A4,
        y_lo_nbr::A4,
        y_hi_nbr::A4,
        z_lo_nbr::A4,
        z_hi_nbr::A4,
    ) where {ND, FT <: AbstractFloat, A5 <: AbstractArray{FT, 5}, A4 <: AbstractArray{FT, 4}}
    return SparseSpeciesPatch{ND, FT, A5, A4}(
        grid_idx, rx, ry, rz, P, n_nodes, n_face, C, C0, rhs,
        x_lo_nbr, x_hi_nbr, y_lo_nbr, y_hi_nbr, z_lo_nbr, z_hi_nbr,
    )
end

"""
    SparseSpeciesState{ND, FT} <: AbstractSpeciesState{ND, FT}

Full multi-patch MPI state for a species using a compressed [`SparseModeTable`](@ref)
(e.g., `TotalDegreeModes` or `HyperbolicCrossModes`).
"""
mutable struct SparseSpeciesState{
        ND, FT <: AbstractFloat, A5 <: AbstractArray{FT, 5}, A4 <: AbstractArray{FT, 4},
    } <: AbstractSpeciesState{ND, FT}
    const species::HermiteSpecies{FT}
    const table::SparseModeTable
    const patches::Vector{SparseSpeciesPatch{ND, FT, A5, A4}}
    const patch_map::Dict{Int, Int}
    const chunk_h::Int
    const trace_mf::AMReX.JlMultiFabAllocated
    const local_copies::Vector{_FaceCopyDesc}
    const uncovered_faces::Vector{_UncoveredFace}
    const coll_rate_1d::Vector{FT}
    A_pos_fib::NTuple{3, Vector{Matrix{FT}}}
    A_neg_fib::NTuple{3, Vector{Matrix{FT}}}
end

function SparseSpeciesState{ND, FT}(
        species::HermiteSpecies{FT},
        table::SparseModeTable,
        patches::Vector{SparseSpeciesPatch{ND, FT, A5, A4}},
        patch_map::Dict{Int, Int},
        chunk_h::Int,
        trace_mf::AMReX.JlMultiFabAllocated,
        local_copies::Vector{_FaceCopyDesc},
        uncovered_faces::Vector{_UncoveredFace},
        coll_rate_1d::Vector{FT},
        A_pos_fib::NTuple{3, Vector{Matrix{FT}}},
        A_neg_fib::NTuple{3, Vector{Matrix{FT}}},
    ) where {ND, FT <: AbstractFloat, A5 <: AbstractArray{FT, 5}, A4 <: AbstractArray{FT, 4}}
    return SparseSpeciesState{ND, FT, A5, A4}(
        species, table, patches, patch_map, chunk_h, trace_mf, local_copies, uncovered_faces,
        coll_rate_1d, A_pos_fib, A_neg_fib,
    )
end

function _cpu_make_sparse_species_state(
        grid::HermiteGrid{ND},
        species::HermiteSpecies{FT},
        chunk_h::Int,
    ) where {ND, FT <: AbstractFloat}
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

    patches = SparseSpeciesPatch{ND, FT, Array{FT, 5}, Array{FT, 4}}[]
    pmap = Dict{Int, Int}()
    AMReX.each_fab(trace_mf) do mfi, vbx, _
        gidx = Int(AMReX.grid_index(mfi))
        rx, ry, rz = AMReX.bounds(vbx)
        nx, ny, nz = length(rx), length(ry), length(rz)
        C = zeros(FT, nm, nn, nx, ny, nz)
        C0 = zeros(FT, nm, nn, nx, ny, nz)
        rhs = zeros(FT, nm, nn, nx, ny, nz)

        x_lo = zeros(FT, nm, nf, ny, nz)
        x_hi = zeros(FT, nm, nf, ny, nz)
        y_lo = ND >= 2 ? zeros(FT, nm, nf, nx, nz) : zeros(FT, 0, 0, 0, 0)
        y_hi = ND >= 2 ? zeros(FT, nm, nf, nx, nz) : zeros(FT, 0, 0, 0, 0)
        z_lo = ND == 3 ? zeros(FT, nm, nf, nx, ny) : zeros(FT, 0, 0, 0, 0)
        z_hi = ND == 3 ? zeros(FT, nm, nf, nx, ny) : zeros(FT, 0, 0, 0, 0)

        push!(
            patches, SparseSpeciesPatch{ND, FT, Array{FT, 5}, Array{FT, 4}}(
                gidx, rx, ry, rz, P, nn, nf, C, C0, rhs,
                x_lo, x_hi, y_lo, y_hi, z_lo, z_hi,
            )
        )
        pmap[gidx] = length(patches)
    end

    local_copies = _build_local_face_copies(patches, grid)
    geom = AMReX.geometry(grid, grid.coupling_level)
    uncovered = _build_uncovered_faces(patches, pmap, ba, dm, geom)
    crates_1d = FT[species.coll_rate[n + 1, m + 1, p + 1] for (n, m, p) in tbl.modes]
    ap_fib, an_fib = build_fiber_streaming_matrices(species.M, species.u, species.alpha)
    return SparseSpeciesState{ND, FT, Array{FT, 5}, Array{FT, 4}}(
        species, tbl, patches, pmap, ch, trace_mf, local_copies, uncovered,
        crates_1d, ap_fib, an_fib,
    )
end

function SparseSpeciesState(
        grid::HermiteGrid{ND},
        species::HermiteSpecies{FT};
        chunk_h::Int = 64,
    ) where {ND, FT <: AbstractFloat}
    if grid.is_gpu
        return _gpu_make_sparse_species_state(grid, species, chunk_h)
    end
    return _cpu_make_sparse_species_state(grid, species, chunk_h)
end

@inline function _make_species_state(
        grid::HermiteGrid{ND},
        species::HermiteSpecies{FT};
        chunk_h::Int = 64,
    ) where {ND, FT <: AbstractFloat}
    return species.mode_table === nothing ?
        SpeciesState(grid, species; chunk_h = chunk_h) :
        SparseSpeciesState(grid, species; chunk_h = chunk_h)
end

function _exchange_trace_chunk!(
        state::SparseSpeciesState{ND, FT},
        mf::AMReX.JlMultiFabAllocated,
        geom,
        ax::Int,
        c0::Int,
        nc::Int,
        hi_offset::Int,
        P::Int,
        nf::Int,
        nh::Int,
    ) where {ND, FT <: AbstractFloat}
    AMReX.each_fab(mf) do mfi, _, arr
        gidx = Int(AMReX.grid_index(mfi))
        patch = state.patches[state.patch_map[gidx]]
        rx, ry, rz = patch.rx, patch.ry, patch.rz
        nx, ny, nz = length(rx), length(ry), length(rz)
        nn = patch.n_nodes
        C = patch.C
        @inbounds if ax == 1
            i_lo_g = first(rx)
            i_hi_g = last(rx)
            for kz in 1:nz, jy in 1:ny
                kg = first(rz) + kz - 1
                jg = first(ry) + jy - 1
                yz_off = nx * ((jy - 1) + ny * (kz - 1))
                for f in 1:nf
                    sp_lo = _face_to_vol_node(1, 1, f, P, Val(ND))
                    sp_hi = _face_to_vol_node(1, P, f, P, Val(ND))
                    base_C_lo = ((sp_lo - 1) + nn * yz_off) * nh + (c0 - 1)
                    base_C_hi = ((sp_hi - 1) + nn * ((nx - 1) + yz_off)) * nh + (c0 - 1)
                    base_lo = (f - 1) * nc
                    base_hi = hi_offset + base_lo
                    for h in 1:nc
                        arr[i_lo_g, jg, kg, base_lo + h] = Float64(C[base_C_lo + h])
                        arr[i_hi_g, jg, kg, base_hi + h] = Float64(C[base_C_hi + h])
                    end
                end
            end
        elseif ax == 2
            j_lo_g = first(ry)
            j_hi_g = last(ry)
            for kz in 1:nz, ix in 1:nx
                kg = first(rz) + kz - 1
                ig = first(rx) + ix - 1
                lo_off = (ix - 1) + nx * (ny * (kz - 1))
                hi_off = (ix - 1) + nx * ((ny - 1) + ny * (kz - 1))
                for f in 1:nf
                    sp_lo = _face_to_vol_node(2, 1, f, P, Val(ND))
                    sp_hi = _face_to_vol_node(2, P, f, P, Val(ND))
                    base_C_lo = ((sp_lo - 1) + nn * lo_off) * nh + (c0 - 1)
                    base_C_hi = ((sp_hi - 1) + nn * hi_off) * nh + (c0 - 1)
                    base_lo = (f - 1) * nc
                    base_hi = hi_offset + base_lo
                    for h in 1:nc
                        arr[ig, j_lo_g, kg, base_lo + h] = Float64(C[base_C_lo + h])
                        arr[ig, j_hi_g, kg, base_hi + h] = Float64(C[base_C_hi + h])
                    end
                end
            end
        else
            k_lo_g = first(rz)
            k_hi_g = last(rz)
            for jy in 1:ny, ix in 1:nx
                jg = first(ry) + jy - 1
                ig = first(rx) + ix - 1
                lo_off = (ix - 1) + nx * (jy - 1)
                hi_off = lo_off + nx * ny * (nz - 1)
                for f in 1:nf
                    sp_lo = _face_to_vol_node(3, 1, f, P, Val(ND))
                    sp_hi = _face_to_vol_node(3, P, f, P, Val(ND))
                    base_C_lo = ((sp_lo - 1) + nn * lo_off) * nh + (c0 - 1)
                    base_C_hi = ((sp_hi - 1) + nn * hi_off) * nh + (c0 - 1)
                    base_lo = (f - 1) * nc
                    base_hi = hi_offset + base_lo
                    for h in 1:nc
                        arr[ig, jg, k_lo_g, base_lo + h] = Float64(C[base_C_lo + h])
                        arr[ig, jg, k_hi_g, base_hi + h] = Float64(C[base_C_hi + h])
                    end
                end
            end
        end
    end

    AMReX.fill_boundary!(mf, geom)

    AMReX.each_fab(mf) do mfi, _, arr
        gidx = Int(AMReX.grid_index(mfi))
        patch = state.patches[state.patch_map[gidx]]
        rx, ry, rz = patch.rx, patch.ry, patch.rz
        nx, ny, nz = length(rx), length(ry), length(rz)
        @inbounds if ax == 1
            ilo_nbr = first(rx) - 1
            ihi_nbr = last(rx) + 1
            xlo = patch.x_lo_nbr
            xhi = patch.x_hi_nbr
            for kz in 1:nz, jy in 1:ny
                kg = first(rz) + kz - 1
                jg = first(ry) + jy - 1
                yz_off = (jy - 1) + ny * (kz - 1)
                for f in 1:nf
                    base_nbr = ((f - 1) + nf * yz_off) * nh + (c0 - 1)
                    base_lo = (f - 1) * nc
                    base_hi = hi_offset + base_lo
                    for h in 1:nc
                        xlo[base_nbr + h] = FT(arr[ilo_nbr, jg, kg, base_hi + h])
                        xhi[base_nbr + h] = FT(arr[ihi_nbr, jg, kg, base_lo + h])
                    end
                end
            end
        elseif ax == 2
            jlo_nbr = first(ry) - 1
            jhi_nbr = last(ry) + 1
            ylo = patch.y_lo_nbr
            yhi = patch.y_hi_nbr
            for kz in 1:nz, ix in 1:nx
                kg = first(rz) + kz - 1
                ig = first(rx) + ix - 1
                xz_off = (ix - 1) + nx * (kz - 1)
                for f in 1:nf
                    base_nbr = ((f - 1) + nf * xz_off) * nh + (c0 - 1)
                    base_lo = (f - 1) * nc
                    base_hi = hi_offset + base_lo
                    for h in 1:nc
                        ylo[base_nbr + h] = FT(arr[ig, jlo_nbr, kg, base_hi + h])
                        yhi[base_nbr + h] = FT(arr[ig, jhi_nbr, kg, base_lo + h])
                    end
                end
            end
        else
            klo_nbr = first(rz) - 1
            khi_nbr = last(rz) + 1
            zlo = patch.z_lo_nbr
            zhi = patch.z_hi_nbr
            for jy in 1:ny, ix in 1:nx
                jg = first(ry) + jy - 1
                ig = first(rx) + ix - 1
                xy_off = (ix - 1) + nx * (jy - 1)
                for f in 1:nf
                    base_nbr = ((f - 1) + nf * xy_off) * nh + (c0 - 1)
                    base_lo = (f - 1) * nc
                    base_hi = hi_offset + base_lo
                    for h in 1:nc
                        zlo[base_nbr + h] = FT(arr[ig, jg, klo_nbr, base_hi + h])
                        zhi[base_nbr + h] = FT(arr[ig, jg, khi_nbr, base_lo + h])
                    end
                end
            end
        end
    end
    return nothing
end

function _exchange_local_face_traces!(
        state::SparseSpeciesState{ND, FT},
        P::Int,
        nf::Int,
        nh::Int,
    ) where {ND, FT <: AbstractFloat}
    patches = state.patches
    for d in state.local_copies
        dst_p = patches[d.dst_patch]
        src_p = patches[d.src_patch]
        C_src = src_p.C
        side = d.dst_is_hi ? 1 : P
        n1 = length(d.dst_t1)
        n2 = length(d.dst_t2)
        d1_0, s1_0 = first(d.dst_t1) - 1, first(d.src_t1) - 1
        d2_0, s2_0 = first(d.dst_t2) - 1, first(d.src_t2) - 1
        sc = d.src_cell

        @inbounds if d.axis == 1
            nbr = d.dst_is_hi ? dst_p.x_hi_nbr : dst_p.x_lo_nbr
            for k in 1:n2, j in 1:n1, f in 1:nf
                sp_src = _face_to_vol_node(1, side, f, P, Val(ND))
                for h in 1:nh
                    nbr[h, f, d1_0 + j, d2_0 + k] = C_src[h, sp_src, sc, s1_0 + j, s2_0 + k]
                end
            end
        elseif d.axis == 2
            nbr = d.dst_is_hi ? dst_p.y_hi_nbr : dst_p.y_lo_nbr
            for k in 1:n2, i in 1:n1, f in 1:nf
                sp_src = _face_to_vol_node(2, side, f, P, Val(ND))
                for h in 1:nh
                    nbr[h, f, d1_0 + i, d2_0 + k] = C_src[h, sp_src, s1_0 + i, sc, s2_0 + k]
                end
            end
        else
            nbr = d.dst_is_hi ? dst_p.z_hi_nbr : dst_p.z_lo_nbr
            for j in 1:n2, i in 1:n1, f in 1:nf
                sp_src = _face_to_vol_node(3, side, f, P, Val(3))
                for h in 1:nh
                    nbr[h, f, d1_0 + i, d2_0 + j] = C_src[h, sp_src, s1_0 + i, s2_0 + j, sc]
                end
            end
        end
    end
    return nothing
end

function _fill_domain_trace_sparse!(
        nbr::Array{FT, 4}, C::Array{FT, 5}, cell_fixed::Int, axis::Int, side::Int,
        P::Int, n1::Int, n2::Int, ::Val{ND}, modes::Vector{NTuple{3, Int}}, bc_type::Symbol,
    ) where {FT, ND}
    nm = size(nbr, 1)
    nf = size(nbr, 2)
    is_ref = (bc_type === :reflect || bc_type === :perfect_conductor)
    @inbounds for j2 in 1:n2, j1 in 1:n1, f in 1:nf
        sp = _face_to_vol_node(axis, side, f, P, Val(ND))
        if axis == 1
            for h in 1:nm
                sgn = (is_ref && isodd(modes[h][1])) ? -one(FT) : one(FT)
                nbr[h, f, j1, j2] = sgn * C[h, sp, cell_fixed, j1, j2]
            end
        elseif axis == 2
            for h in 1:nm
                sgn = (is_ref && isodd(modes[h][2])) ? -one(FT) : one(FT)
                nbr[h, f, j1, j2] = sgn * C[h, sp, j1, cell_fixed, j2]
            end
        else
            for h in 1:nm
                sgn = (is_ref && isodd(modes[h][3])) ? -one(FT) : one(FT)
                nbr[h, f, j1, j2] = sgn * C[h, sp, j1, j2, cell_fixed]
            end
        end
    end
    return nothing
end

function exchange_face_traces!(
        state::SparseSpeciesState{ND, FT},
        grid::HermiteGrid{ND};
        bc_type::Symbol = :outflow,
        bc_config::Union{Nothing, BoundaryConfig{ND}} = nothing,
        species_idx::Int = 1,
        ext_trace_bc_cb = nothing,
    ) where {ND, FT <: AbstractFloat}
    if grid.is_gpu
        _gpu_exchange_face_traces!(grid, state, bc_type, ext_trace_bc_cb)
        return nothing
    end
    P = grid.P
    nf = ND == 1 ? 1 : P^(ND - 1)
    nh = state.table.n_modes
    per = grid.is_periodic

    if Int(AMReX.parallel_nprocs()) == 1
        _exchange_local_face_traces!(state, P, nf, nh)
    else
        ch = state.chunk_h
        geom = AMReX.geometry(grid, grid.coupling_level)
        mf = state.trace_mf
        for ax in 1:ND
            c0 = 1
            while c0 <= nh
                c1 = min(nh, c0 + ch - 1)
                nc = c1 - c0 + 1
                hi_offset = nf * nc
                _exchange_trace_chunk!(state, mf, geom, ax, c0, nc, hi_offset, P, nf, nh)
                c0 = c1 + 1
            end
        end
    end

    if ext_trace_bc_cb !== nothing
        ext_trace_bc_cb(state, grid)
    elseif bc_config !== nothing && !all(per)
        drx, dry, drz = grid.dom_bounds
        xlo, xhi = first(drx), last(drx)
        ylo, yhi = first(dry), last(dry)
        zlo, zhi = first(drz), last(drz)
        modes = state.table.modes
        for ax in 1:ND
            per[ax] && continue
            fb_lo = bc_config.faces[2 * ax - 1]
            fb_hi = bc_config.faces[2 * ax]
            c_lo = (fb_lo.kind === :inflow || fb_lo.kind === :open) && 1 <= species_idx <= length(fb_lo.C_in) && !isempty(fb_lo.C_in[species_idx]) ? fb_lo.C_in[species_idx] : nothing
            c_hi = (fb_hi.kind === :inflow || fb_hi.kind === :open) && 1 <= species_idx <= length(fb_hi.C_in) && !isempty(fb_hi.C_in[species_idx]) ? fb_hi.C_in[species_idx] : nothing
            for patch in state.patches
                rx, ry, rz = patch.rx, patch.ry, patch.rz
                nx, ny, nz = length(rx), length(ry), length(rz)
                C = patch.C
                if ax == 1
                    if first(rx) == xlo
                        c_lo !== nothing ? _fill_domain_trace_const_sparse!(patch.x_lo_nbr, c_lo) :
                            _fill_domain_trace_sparse!(patch.x_lo_nbr, C, 1, 1, 1, P, ny, nz, Val(ND), modes, fb_lo.kind)
                    end
                    if last(rx) == xhi
                        c_hi !== nothing ? _fill_domain_trace_const_sparse!(patch.x_hi_nbr, c_hi) :
                            _fill_domain_trace_sparse!(patch.x_hi_nbr, C, nx, 1, P, P, ny, nz, Val(ND), modes, fb_hi.kind)
                    end
                elseif ax == 2
                    if first(ry) == ylo
                        c_lo !== nothing ? _fill_domain_trace_const_sparse!(patch.y_lo_nbr, c_lo) :
                            _fill_domain_trace_sparse!(patch.y_lo_nbr, C, 1, 2, 1, P, nx, nz, Val(ND), modes, fb_lo.kind)
                    end
                    if last(ry) == yhi
                        c_hi !== nothing ? _fill_domain_trace_const_sparse!(patch.y_hi_nbr, c_hi) :
                            _fill_domain_trace_sparse!(patch.y_hi_nbr, C, ny, 2, P, P, nx, nz, Val(ND), modes, fb_hi.kind)
                    end
                else
                    if first(rz) == zlo
                        c_lo !== nothing ? _fill_domain_trace_const_sparse!(patch.z_lo_nbr, c_lo) :
                            _fill_domain_trace_sparse!(patch.z_lo_nbr, C, 1, 3, 1, P, nx, ny, Val(3), modes, fb_lo.kind)
                    end
                    if last(rz) == zhi
                        c_hi !== nothing ? _fill_domain_trace_const_sparse!(patch.z_hi_nbr, c_hi) :
                            _fill_domain_trace_sparse!(patch.z_hi_nbr, C, nz, 3, P, P, nx, ny, Val(3), modes, fb_hi.kind)
                    end
                end
            end
        end
    elseif !all(per)
        drx, dry, drz = grid.dom_bounds
        xlo, xhi = first(drx), last(drx)
        ylo, yhi = first(dry), last(dry)
        zlo, zhi = first(drz), last(drz)
        modes = state.table.modes
        for ax in 1:ND
            per[ax] && continue
            for patch in state.patches
                rx, ry, rz = patch.rx, patch.ry, patch.rz
                nx, ny, nz = length(rx), length(ry), length(rz)
                C = patch.C
                if ax == 1
                    first(rx) == xlo && _fill_domain_trace_sparse!(patch.x_lo_nbr, C, 1, 1, 1, P, ny, nz, Val(ND), modes, bc_type)
                    last(rx) == xhi && _fill_domain_trace_sparse!(patch.x_hi_nbr, C, nx, 1, P, P, ny, nz, Val(ND), modes, bc_type)
                elseif ax == 2
                    first(ry) == ylo && _fill_domain_trace_sparse!(patch.y_lo_nbr, C, 1, 2, 1, P, nx, nz, Val(ND), modes, bc_type)
                    last(ry) == yhi && _fill_domain_trace_sparse!(patch.y_hi_nbr, C, ny, 2, P, P, nx, nz, Val(ND), modes, bc_type)
                else
                    first(rz) == zlo && _fill_domain_trace_sparse!(patch.z_lo_nbr, C, 1, 3, 1, P, nx, ny, Val(3), modes, bc_type)
                    last(rz) == zhi && _fill_domain_trace_sparse!(patch.z_hi_nbr, C, nz, 3, P, P, nx, ny, Val(3), modes, bc_type)
                end
            end
        end
    end
    return nothing
end
