# GPU descriptor cache, stream synchronization helper, multi-slot reducers,
# species operator caches, and batched GMRES scratch utilities.

const _MF_DESC_CACHE = WeakKeyDict{Any, Any}()
const _GRID_BACKEND_CACHE = WeakKeyDict{Any, Any}()
const _RED_CACHE = Dict{Any, Any}()
const _SP_CACHE = WeakKeyDict{Any, Any}()
const _SPARSE_SP_CACHE = WeakKeyDict{Any, Any}()
const _GMRES_SCRATCH_CACHE = Dict{Any, Any}()

const _RED_MAX_GROUPS = 512
const _RED_MAX_SLOTS = 8

function _compute_max_fab_dims(mf)::NTuple{3, Int32}
    raw = AMReX._collect_raw_fab_batch(mf)
    mx = Int32(0)
    my = Int32(0)
    mz = Int32(0)
    @inbounds for e in raw
        e.fab_nx > mx && (mx = e.fab_nx)
        e.fab_ny > my && (my = e.fab_ny)
        e.fab_nz > mz && (mz = e.fab_nz)
    end
    return (mx, my, mz)
end

function _get_desc_and_fabdims(mf)
    if mf isa AMReX.JlMultiFabAllocated || mf isa AMReX.JliMultiFabAllocated
        cached = get(_MF_DESC_CACHE, mf, nothing)
        if cached !== nothing
            return cached::Tuple{AMReX.BatchedMFDescriptor, NTuple{3, Int32}}
        end
        desc = AMReX.batched_mf_descriptor(mf)
        fdims = _compute_max_fab_dims(mf)
        pair = (desc, fdims)
        _MF_DESC_CACHE[mf] = pair
        return pair
    end
    desc = AMReX.batched_mf_descriptor(mf)
    return (desc, _compute_max_fab_dims(mf))
end

function _get_desc(mf)
    if mf isa AMReX.JlMultiFabAllocated || mf isa AMReX.JliMultiFabAllocated
        desc, _ = _get_desc_and_fabdims(mf)
        return desc
    end
    return AMReX.batched_mf_descriptor(mf)
end

function _ensure_grid_backend(grid::LH.HermiteGrid, mf)
    b = get(_GRID_BACKEND_CACHE, grid, nothing)
    b !== nothing && return b
    b2 = KA.get_backend(_get_desc(mf).entries)
    _GRID_BACKEND_CACHE[grid] = b2
    return b2
end

function _grid_backend(grid::LH.HermiteGrid)
    b = get(_GRID_BACKEND_CACHE, grid, nothing)
    b !== nothing && return b
    ba = AMReX.box_array(grid, grid.coupling_level)
    dm = AMReX.dist_map(grid, grid.coupling_level)
    tmp = AMReX.MultiFab(ba, dm, 1, 0)
    b2 = KA.get_backend(_get_desc(tmp).entries)
    _GRID_BACKEND_CACHE[grid] = b2
    return b2
end

@inline function _with_ext_stream(f::F; sync_on_exit::Bool = true) where {F}
    _ = sync_on_exit
    if LH._IN_GPU_STREAM[]
        return f()
    end
    LH._IN_GPU_STREAM[] = true
    try
        return AMReX.with_julia_stream(f; sync_on_exit = true)
    finally
        LH._IN_GPU_STREAM[] = false
    end
end

@inline function _decode_linear_cell(idx0::Int, max_nx::Int, max_ny::Int, max_nz::Int)
    tx0 = idx0 % max_nx
    rem1 = idx0 ÷ max_nx
    ty0 = rem1 % max_ny
    rem2 = rem1 ÷ max_ny
    tz0 = rem2 % max_nz
    fab_idx = rem2 ÷ max_nz + 1
    return (tx0, ty0, tz0, fab_idx)
end

@inline function _face_to_vol_node_gpu(ax::Int, side::Int, f::Int, P::Int, ::Val{1})::Int
    return side
end

@inline function _face_to_vol_node_gpu(ax::Int, side::Int, f::Int, P::Int, ::Val{2})::Int
    return ax == 1 ? node_index_2d(side, f, P) : node_index_2d(f, side, P)
end

@inline function _face_to_vol_node_gpu(ax::Int, side::Int, f::Int, P::Int, ::Val{3})::Int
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

# ---------------------------------------------------------------------------
# Reusable Multi-Slot Reduction Scratch & Pass-2 Reducers (Sum / Max)
# ---------------------------------------------------------------------------

struct _RedGpuScratch{VT <: AbstractVector{Float64}}
    d_buf::VT
    h_buf::Vector{Float64}
end

function _get_red_scratch(backend)
    sc = get(_RED_CACHE, backend, nothing)
    if sc !== nothing
        return sc::_RedGpuScratch
    end
    d_buf = KA.zeros(backend, Float64, _RED_MAX_GROUPS * _RED_MAX_SLOTS)
    h_buf = Vector{Float64}(undef, _RED_MAX_SLOTS)
    sc = _RedGpuScratch(d_buf, h_buf)
    _RED_CACHE[backend] = sc
    return sc
end

@kernel function _red_sum_pass2_kernel!(
        buf, @Const(ngroups::Int), @Const(nslots::Int),
    )
    lid = Int(@index(Local, Linear))
    sdata = @localmem(Float64, (256, 8))
    @inbounds for slot in 1:nslots
        acc = 0.0
        g = lid
        while g <= ngroups
            acc += buf[(g - 1) * nslots + slot]
            g += 256
        end
        sdata[lid, slot] = acc
    end
    @synchronize()
    stride = 128
    while stride >= 1
        if lid <= stride
            @inbounds for slot in 1:nslots
                sdata[lid, slot] += sdata[lid + stride, slot]
            end
        end
        @synchronize()
        stride >>= 1
    end
    if lid == 1
        @inbounds for slot in 1:nslots
            buf[slot] = sdata[1, slot]
        end
    end
end

@kernel function _red_max_pass2_kernel!(
        buf, @Const(ngroups::Int), @Const(nslots::Int),
    )
    lid = Int(@index(Local, Linear))
    sdata = @localmem(Float64, (256, 8))
    @inbounds for slot in 1:nslots
        acc = 0.0
        g = lid
        while g <= ngroups
            v = buf[(g - 1) * nslots + slot]
            v > acc && (acc = v)
            g += 256
        end
        sdata[lid, slot] = acc
    end
    @synchronize()
    stride = 128
    while stride >= 1
        if lid <= stride
            @inbounds for slot in 1:nslots
                v = sdata[lid + stride, slot]
                v > sdata[lid, slot] && (sdata[lid, slot] = v)
            end
        end
        @synchronize()
        stride >>= 1
    end
    if lid == 1
        @inbounds for slot in 1:nslots
            buf[slot] = sdata[1, slot]
        end
    end
end

function _finish_sum_reduction!(backend, sc::_RedGpuScratch, ngroups::Int, nslots::Int)::Vector{Float64}
    _red_sum_pass2_kernel!(backend, 256)(sc.d_buf, ngroups, nslots; ndrange = 256)
    KA.synchronize(backend)
    copyto!(sc.h_buf, 1, sc.d_buf, 1, nslots)
    return sc.h_buf
end

function _finish_max_reduction!(backend, sc::_RedGpuScratch, ngroups::Int, nslots::Int)::Vector{Float64}
    _red_max_pass2_kernel!(backend, 256)(sc.d_buf, ngroups, nslots; ndrange = 256)
    KA.synchronize(backend)
    copyto!(sc.h_buf, 1, sc.d_buf, 1, nslots)
    return sc.h_buf
end

# ---------------------------------------------------------------------------
# Species GPU Operator Caches (Dense & Sparse) with Basis Fingerprint
# ---------------------------------------------------------------------------

function _upload_vec(backend, v::AbstractVector{T}) where {T}
    d = KA.allocate(backend, T, length(v))
    copyto!(d, v)
    return d
end

function _upload_mat(backend, m::AbstractMatrix{T}) where {T}
    d = KA.allocate(backend, T, size(m))
    copyto!(d, m)
    return d
end

function _upload_arr(backend, a::AbstractArray{T, N}) where {T, N}
    d = KA.allocate(backend, T, size(a))
    copyto!(d, a)
    return d
end

struct _SpeciesGpuCache{A3 <: AbstractArray, V1 <: AbstractVector, M2 <: AbstractMatrix}
    u::NTuple{3, Float64}
    alpha::NTuple{3, Float64}
    coll_rate::A3
    sqrt_idx::V1
    A_pos::NTuple{3, M2}
    A_neg::NTuple{3, M2}
end

function _get_species_gpu_cache(backend, sp::LH.HermiteSpecies{FT}) where {FT}
    u_fp = (Float64(sp.u[1]), Float64(sp.u[2]), Float64(sp.u[3]))
    a_fp = (Float64(sp.alpha[1]), Float64(sp.alpha[2]), Float64(sp.alpha[3]))
    cached = get(_SP_CACHE, sp, nothing)
    if cached !== nothing && cached.u == u_fp && cached.alpha == a_fp
        return cached
    end
    d_crates = cached !== nothing ? cached.coll_rate : _upload_arr(backend, sp.coll_rate)
    d_sidx = cached !== nothing ? cached.sqrt_idx : _upload_vec(backend, sp.sqrt_idx)
    d_ap = ntuple(d -> _upload_mat(backend, sp.A_pos[d]), Val(3))
    d_an = ntuple(d -> _upload_mat(backend, sp.A_neg[d]), Val(3))
    sc = _SpeciesGpuCache(u_fp, a_fp, d_crates, d_sidx, d_ap, d_an)
    _SP_CACHE[sp] = sc
    return sc
end

struct _FiberAxisGpuData{VI <: AbstractVector{Int32}, VT <: AbstractVector}
    mode_fib::VI
    mode_pos::VI
    fib_off::VI
    fib_idx::VI
    fib_mat_off::VI
    Ap_flat::VT
    An_flat::VT
end

function _build_fiber_axis_gpu(backend, fibs::Vector{Vector{Int}}, ap_fib::Vector{Matrix{FT}}, an_fib::Vector{Matrix{FT}}, nh::Int) where {FT}
    nfibs = length(fibs)
    mode_fib = Vector{Int32}(undef, nh)
    mode_pos = Vector{Int32}(undef, nh)
    fib_off = Vector{Int32}(undef, nfibs + 1)
    fib_mat_off = Vector{Int32}(undef, nfibs)

    tot_idx = 0
    tot_mat = 0
    @inbounds for fid in 1:nfibs
        fib = fibs[fid]
        L = length(fib)
        fib_off[fid] = Int32(tot_idx + 1)
        fib_mat_off[fid] = Int32(tot_mat)
        for pos in 1:L
            h = fib[pos]
            mode_fib[h] = Int32(fid)
            mode_pos[h] = Int32(pos)
        end
        tot_idx += L
        tot_mat += L * L
    end
    fib_off[nfibs + 1] = Int32(tot_idx + 1)

    fib_idx = Vector{Int32}(undef, tot_idx)
    Ap_flat = Vector{FT}(undef, tot_mat)
    An_flat = Vector{FT}(undef, tot_mat)
    @inbounds for fid in 1:nfibs
        fib = fibs[fid]
        L = length(fib)
        idx0 = Int(fib_off[fid]) - 1
        moff = Int(fib_mat_off[fid])
        Ap = ap_fib[L]
        An = an_fib[L]
        for b in 1:L
            fib_idx[idx0 + b] = Int32(fib[b])
            col_off = moff + (b - 1) * L
            for a in 1:L
                Ap_flat[col_off + a] = Ap[a, b]
                An_flat[col_off + a] = An[a, b]
            end
        end
    end

    return _FiberAxisGpuData(
        _upload_vec(backend, mode_fib),
        _upload_vec(backend, mode_pos),
        _upload_vec(backend, fib_off),
        _upload_vec(backend, fib_idx),
        _upload_vec(backend, fib_mat_off),
        _upload_vec(backend, Ap_flat),
        _upload_vec(backend, An_flat),
    )
end

struct _SparseSpeciesGpuCache{VT <: AbstractVector, VI <: AbstractVector{Int32}, VM <: AbstractVector{NTuple{3, Int32}}, FD <: _FiberAxisGpuData}
    u::NTuple{3, Float64}
    alpha::NTuple{3, Float64}
    coll_rate_1d::VT
    sqrt_idx::VT
    modes::VM
    xm::VI; xp::VI; ym::VI; yp::VI; zm::VI; zp::VI
    mm_yz::VI; mp_yz::VI; pm_yz::VI
    mm_xz::VI; np_xz::VI; pm_xz::VI
    mm_yx::VI; nm_yx::VI; mn_yx::VI
    fibers::NTuple{3, FD}
end

function _get_sparse_species_gpu_cache(backend, st::LH.SparseSpeciesState{ND, FT}) where {ND, FT}
    sp = st.species
    u_fp = (Float64(sp.u[1]), Float64(sp.u[2]), Float64(sp.u[3]))
    a_fp = (Float64(sp.alpha[1]), Float64(sp.alpha[2]), Float64(sp.alpha[3]))
    cached = get(_SPARSE_SP_CACHE, st, nothing)
    if cached !== nothing && cached.u == u_fp && cached.alpha == a_fp
        return cached
    end
    tbl = st.table
    nh = tbl.n_modes
    d_fibs = (
        _build_fiber_axis_gpu(backend, tbl.fibers_x, st.A_pos_fib[1], st.A_neg_fib[1], nh),
        _build_fiber_axis_gpu(backend, tbl.fibers_y, st.A_pos_fib[2], st.A_neg_fib[2], nh),
        _build_fiber_axis_gpu(backend, tbl.fibers_z, st.A_pos_fib[3], st.A_neg_fib[3], nh),
    )
    if cached !== nothing
        sc = _SparseSpeciesGpuCache(
            u_fp, a_fp, cached.coll_rate_1d, cached.sqrt_idx, cached.modes,
            cached.xm, cached.xp, cached.ym, cached.yp, cached.zm, cached.zp,
            cached.mm_yz, cached.mp_yz, cached.pm_yz,
            cached.mm_xz, cached.np_xz, cached.pm_xz,
            cached.mm_yx, cached.nm_yx, cached.mn_yx,
            d_fibs,
        )
        _SPARSE_SP_CACHE[st] = sc
        return sc
    end

    modes32 = NTuple{3, Int32}[(Int32(n), Int32(m), Int32(p)) for (n, m, p) in tbl.modes]
    to32 = v -> _upload_vec(backend, Int32.(v))
    sc = _SparseSpeciesGpuCache(
        u_fp, a_fp,
        _upload_vec(backend, st.coll_rate_1d),
        _upload_vec(backend, sp.sqrt_idx),
        _upload_vec(backend, modes32),
        to32(tbl.xm), to32(tbl.xp), to32(tbl.ym), to32(tbl.yp), to32(tbl.zm), to32(tbl.zp),
        to32(tbl.mm_yz), to32(tbl.mp_yz), to32(tbl.pm_yz),
        to32(tbl.mm_xz), to32(tbl.np_xz), to32(tbl.pm_xz),
        to32(tbl.mm_yx), to32(tbl.nm_yx), to32(tbl.mn_yx),
        d_fibs,
    )
    _SPARSE_SP_CACHE[st] = sc
    return sc
end

# ---------------------------------------------------------------------------
# Batched Coalesced Scratch for Stiff Local Implicit GMRES Solver
# ---------------------------------------------------------------------------

struct _LocalGMRESGpuScratch{M2 <: AbstractMatrix{Float64}, A3 <: AbstractArray{Float64, 3}}
    B::Int
    nh::Int
    mmax::Int
    V::A3
    H::A3
    cs::M2
    sn::M2
    g::M2
    y::M2
    w::M2
    z::M2
    r::M2
    inv_diag::M2
    x::M2
    b::M2
end

function _get_gmres_gpu_scratch(backend, nh::Int, n_nodes::Int)
    mmax = min(max(nh, 1), 30)
    # Target <= 64 MB per scratch allocation, bounded cleanly
    per_node_floats = nh * (mmax + 8) + mmax * mmax + 4 * mmax + 1
    max_B = clamp(8_000_000 ÷ max(per_node_floats, 1), 1, max(n_nodes, 1))
    B = min(n_nodes, max(max_B, 1))
    cached = get(_GMRES_SCRATCH_CACHE, (backend, nh, mmax), nothing)
    if cached !== nothing && cached.B >= B
        return cached
    end
    alloc_B = max(B, min(n_nodes, 2048))
    alloc_B = min(alloc_B, max(max_B, 1))
    sc = _LocalGMRESGpuScratch(
        alloc_B, nh, mmax,
        KA.zeros(backend, Float64, alloc_B, nh, mmax + 1),
        KA.zeros(backend, Float64, alloc_B, mmax + 1, mmax),
        KA.zeros(backend, Float64, alloc_B, mmax),
        KA.zeros(backend, Float64, alloc_B, mmax),
        KA.zeros(backend, Float64, alloc_B, mmax + 1),
        KA.zeros(backend, Float64, alloc_B, mmax),
        KA.zeros(backend, Float64, alloc_B, nh),
        KA.zeros(backend, Float64, alloc_B, nh),
        KA.zeros(backend, Float64, alloc_B, nh),
        KA.zeros(backend, Float64, alloc_B, nh),
        KA.zeros(backend, Float64, alloc_B, nh),
        KA.zeros(backend, Float64, alloc_B, nh),
    )
    _GMRES_SCRATCH_CACHE[(backend, nh, mmax)] = sc
    return sc
end
