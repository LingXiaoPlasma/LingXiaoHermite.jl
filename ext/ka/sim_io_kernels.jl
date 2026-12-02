# CUDA/KA kernels for initialization, time reversal, Hermite basis remapping,
# adaptive basis moment reductions, global diagnostics, plotfiles, checkpoints, and VTK export.

# ---------------------------------------------------------------------------
# Field & Benchmark Initialization + Time Reversal
# ---------------------------------------------------------------------------

function LH._gpu_init_single_field!(
        grid::LH.HermiteGrid{ND},
        mf::AMReX.JlMultiFab,
        fn::Function,
        ξ::SVector{P, Float64},
        dx::NTuple{3, Float64},
    )::Nothing where {ND, P}
    nn = P^ND
    h_mf = AMReX.pinned_multifab(mf; ncomp = nn, nghost = 0)
    AMReX.each_fab(h_mf) do _, vbx, arr
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for k in rz, j in ry, i in rx, s in 1:nn
            x, y, z = LH._node_xyz(grid, ξ, dx, i, j, k, s)
            arr[i, j, k, s] = Float64(fn(x, y, z))
        end
    end
    AMReX.copy_mf_to_device!(mf, h_mf; scomp = 0, dcomp = 0, ncomp = nn, nghost = 0, sync = true)
    return nothing
end

@kernel function _whistler_c010_kernel!(
        C, @Const(ξ), @Const(x0::Float64), @Const(dx1::Float64),
        @Const(rx_lo::Int), @Const(nx::Int), @Const(P::Int), @Const(c010_amp::Float64),
        ::Type{FT},
    ) where {FT}
    tid = Int(@index(Global, Linear))
    tot = P * nx
    if tid <= tot
        s = (tid - 1) % P + 1
        ix = (tid - 1) ÷ P + 1
        i_glob = rx_lo + ix - 1
        x = @inbounds LH.cell_node_coord(x0, dx1, i_glob, ξ[s])
        @inbounds C[1, 2, 1, s, ix, 1, 1] = FT(c010_amp * cos(x))
    end
end

function LH._gpu_set_whistler_c010!(
        grid::LH.HermiteGrid{ND},
        st_e::LH.AbstractSpeciesState{ND, FT},
        ξ::SVector{P, Float64},
        dx::NTuple{3, Float64},
        c010_amp::Float64,
    )::Nothing where {ND, FT <: AbstractFloat, P}
    backend = _ensure_grid_backend(grid, st_e.trace_mf)
    d_xi = _upload_vec(backend, collect(ξ))
    x0 = grid.prob_lo[1]
    dx1 = dx[1]
    _with_ext_stream(; sync_on_exit = true) do
        for patch in st_e.patches
            nx = length(patch.rx)
            tot = P * nx
            tot == 0 && continue
            _whistler_c010_kernel!(backend, 256)(
                patch.C, d_xi, x0, dx1, first(patch.rx), nx, P, c010_amp, FT;
                ndrange = tot,
            )
        end
    end
    return nothing
end

@kernel function _reverse_time_dense_kernel!(
        C, @Const(Mx::Int), @Const(My::Int), @Const(Mz::Int),
        @Const(nh::Int), @Const(nn::Int), @Const(nx::Int), @Const(ny::Int), @Const(nz::Int),
    )
    tid = Int(@index(Global, Linear))
    tot = nh * nn * nx * ny * nz
    if tid <= tot
        h = (tid - 1) % nh + 1
        n = (h - 1) % Mx + 1
        remh = (h - 1) ÷ Mx
        m = remh % My + 1
        p = remh ÷ My + 1
        if isodd((n - 1) + (m - 1) + (p - 1))
            @inbounds C[tid] = -C[tid]
        end
    end
end

@kernel function _reverse_time_sparse_kernel!(
        C, @Const(modes), @Const(nm::Int),
        @Const(nn::Int), @Const(nx::Int), @Const(ny::Int), @Const(nz::Int),
    )
    tid = Int(@index(Global, Linear))
    tot = nm * nn * nx * ny * nz
    if tid <= tot
        h = (tid - 1) % nm + 1
        md = @inbounds modes[h]
        if isodd(Int(md[1]) + Int(md[2]) + Int(md[3]))
            @inbounds C[tid] = -C[tid]
        end
    end
end

function LH._gpu_reverse_time_species!(
        grid::LH.HermiteGrid{ND}, st::LH.AbstractSpeciesState{ND, FT},
    )::Nothing where {ND, FT <: AbstractFloat}
    backend = _ensure_grid_backend(grid, st.trace_mf)
    _with_ext_stream(; sync_on_exit = false) do
        if st isa LH.SpeciesState
            Mx, My, Mz = st.species.M
            nh = Mx * My * Mz
            for patch in st.patches
                nx, ny, nz = length(patch.rx), length(patch.ry), length(patch.rz)
                tot = nh * patch.n_nodes * nx * ny * nz
                tot == 0 && continue
                _reverse_time_dense_kernel!(backend, 256)(
                    patch.C, Mx, My, Mz, nh, patch.n_nodes, nx, ny, nz;
                    ndrange = tot,
                )
            end
        else
            sp_c = _get_sparse_species_gpu_cache(backend, st)
            nm = st.table.n_modes
            for patch in st.patches
                nx, ny, nz = length(patch.rx), length(patch.ry), length(patch.rz)
                tot = nm * patch.n_nodes * nx * ny * nz
                tot == 0 && continue
                _reverse_time_sparse_kernel!(backend, 256)(
                    patch.C, sp_c.modes, nm, patch.n_nodes, nx, ny, nz;
                    ndrange = tot,
                )
            end
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Conservative Separable Basis Remapping & Adaptive Moment Reduction
# ---------------------------------------------------------------------------

@kernel function _remap_x_kernel!(
        dst, @Const(src), @Const(Tx),
        @Const(Mx::Int), @Const(My::Int), @Const(Mz::Int),
        @Const(nh::Int), @Const(nn::Int), @Const(nx::Int), @Const(ny::Int), @Const(nz::Int),
    )
    tid = Int(@index(Global, Linear))
    tot = nh * nn * nx * ny * nz
    if tid <= tot
        h = (tid - 1) % nh + 1
        n2 = (h - 1) % Mx + 1
        node_off = tid - n2
        acc = 0.0
        @inbounds for n1 in 1:Mx
            acc += Tx[n2, n1] * Float64(src[node_off + n1])
        end
        @inbounds dst[tid] = acc
    end
end

@kernel function _remap_y_kernel!(
        dst, @Const(src), @Const(Ty),
        @Const(Mx::Int), @Const(My::Int), @Const(Mz::Int),
        @Const(nh::Int), @Const(nn::Int), @Const(nx::Int), @Const(ny::Int), @Const(nz::Int),
    )
    tid = Int(@index(Global, Linear))
    tot = nh * nn * nx * ny * nz
    if tid <= tot
        h = (tid - 1) % nh + 1
        n = (h - 1) % Mx + 1
        remh = (h - 1) ÷ Mx
        m2 = remh % My + 1
        p = remh ÷ My + 1
        s_off = tid - h + (n - 1) + (p - 1) * (Mx * My)
        acc = 0.0
        @inbounds for m1 in 1:My
            acc += Ty[m2, m1] * src[s_off + (m1 - 1) * Mx + 1]
        end
        @inbounds dst[tid] = acc
    end
end

@kernel function _remap_z_kernel!(
        dst, @Const(src), @Const(Tz),
        @Const(Mx::Int), @Const(My::Int), @Const(Mz::Int),
        @Const(nh::Int), @Const(nn::Int), @Const(nx::Int), @Const(ny::Int), @Const(nz::Int),
        ::Type{OutT},
    ) where {OutT}
    tid = Int(@index(Global, Linear))
    tot = nh * nn * nx * ny * nz
    if tid <= tot
        h = (tid - 1) % nh + 1
        n = (h - 1) % Mx + 1
        remh = (h - 1) ÷ Mx
        m = remh % My + 1
        p2 = remh ÷ My + 1
        MxMy = Mx * My
        s_off = tid - h + n + (m - 1) * Mx
        acc = 0.0
        @inbounds for p1 in 1:Mz
            acc += Tz[p2, p1] * src[s_off + (p1 - 1) * MxMy]
        end
        @inbounds dst[tid] = OutT(acc)
    end
end

@kernel function _sparse_scatter_dense_kernel!(
        buf0, @Const(C), @Const(modes),
        @Const(nm::Int), @Const(Mx::Int), @Const(My::Int),
        @Const(nh_d::Int), @Const(nn::Int), @Const(nx::Int), @Const(ny::Int), @Const(nz::Int),
    )
    tid = Int(@index(Global, Linear))
    tot = nm * nn * nx * ny * nz
    if tid <= tot
        h = (tid - 1) % nm + 1
        node_idx = (tid - 1) ÷ nm
        md = @inbounds modes[h]
        h_d = Int(md[1]) + 1 + Mx * (Int(md[2]) + My * Int(md[3]))
        @inbounds buf0[node_idx * nh_d + h_d] = Float64(C[tid])
    end
end

@kernel function _sparse_gather_dense_kernel!(
        C, @Const(buf1), @Const(modes),
        @Const(nm::Int), @Const(Mx::Int), @Const(My::Int),
        @Const(nh_d::Int), @Const(nn::Int), @Const(nx::Int), @Const(ny::Int), @Const(nz::Int),
        ::Type{FT},
    ) where {FT}
    tid = Int(@index(Global, Linear))
    tot = nm * nn * nx * ny * nz
    if tid <= tot
        h = (tid - 1) % nm + 1
        node_idx = (tid - 1) ÷ nm
        md = @inbounds modes[h]
        h_d = Int(md[1]) + 1 + Mx * (Int(md[2]) + My * Int(md[3]))
        @inbounds C[tid] = FT(buf1[node_idx * nh_d + h_d])
    end
end

function LH._gpu_remap_species_basis!(
        grid::LH.HermiteGrid{ND},
        st::LH.AbstractSpeciesState{ND, FT},
        Tx::AbstractMatrix{Float64},
        Ty::AbstractMatrix{Float64},
        Tz::AbstractMatrix{Float64},
    )::Nothing where {ND, FT <: AbstractFloat}
    backend = _ensure_grid_backend(grid, st.trace_mf)
    d_Tx = _upload_mat(backend, Tx)
    d_Ty = _upload_mat(backend, Ty)
    d_Tz = _upload_mat(backend, Tz)
    Mx, My, Mz = st.species.M
    nh_d = Mx * My * Mz

    _with_ext_stream(; sync_on_exit = true) do
        if st isa LH.SpeciesState
            for patch in st.patches
                nx, ny, nz = length(patch.rx), length(patch.ry), length(patch.rz)
                tot = nh_d * patch.n_nodes * nx * ny * nz
                tot == 0 && continue
                buf1 = KA.allocate(backend, Float64, size(patch.C))
                buf2 = KA.allocate(backend, Float64, size(patch.C))
                _remap_x_kernel!(backend, 256)(buf1, patch.C, d_Tx, Mx, My, Mz, nh_d, patch.n_nodes, nx, ny, nz; ndrange = tot)
                _remap_y_kernel!(backend, 256)(buf2, buf1, d_Ty, Mx, My, Mz, nh_d, patch.n_nodes, nx, ny, nz; ndrange = tot)
                _remap_z_kernel!(backend, 256)(patch.C, buf2, d_Tz, Mx, My, Mz, nh_d, patch.n_nodes, nx, ny, nz, FT; ndrange = tot)
            end
        else
            sp_c = _get_sparse_species_gpu_cache(backend, st)
            nm = st.table.n_modes
            for patch in st.patches
                nx, ny, nz = length(patch.rx), length(patch.ry), length(patch.rz)
                tot_s = nm * patch.n_nodes * nx * ny * nz
                tot_d = nh_d * patch.n_nodes * nx * ny * nz
                (tot_s == 0 || tot_d == 0) && continue
                buf0 = KA.zeros(backend, Float64, Mx, My, Mz, patch.n_nodes, nx, ny, nz)
                buf1 = KA.allocate(backend, Float64, Mx, My, Mz, patch.n_nodes, nx, ny, nz)
                buf2 = KA.allocate(backend, Float64, Mx, My, Mz, patch.n_nodes, nx, ny, nz)
                _sparse_scatter_dense_kernel!(backend, 256)(
                    buf0, patch.C, sp_c.modes, nm, Mx, My, nh_d, patch.n_nodes, nx, ny, nz;
                    ndrange = tot_s,
                )
                _remap_x_kernel!(backend, 256)(buf1, buf0, d_Tx, Mx, My, Mz, nh_d, patch.n_nodes, nx, ny, nz; ndrange = tot_d)
                _remap_y_kernel!(backend, 256)(buf2, buf1, d_Ty, Mx, My, Mz, nh_d, patch.n_nodes, nx, ny, nz; ndrange = tot_d)
                _remap_z_kernel!(backend, 256)(buf1, buf2, d_Tz, Mx, My, Mz, nh_d, patch.n_nodes, nx, ny, nz, Float64; ndrange = tot_d)
                _sparse_gather_dense_kernel!(backend, 256)(
                    patch.C, buf1, sp_c.modes, nm, Mx, My, nh_d, patch.n_nodes, nx, ny, nz, FT;
                    ndrange = tot_s,
                )
            end
        end
    end
    return nothing
end

@kernel function _species_basis_moments_pass1_kernel!(
        out_buf, @Const(C), @Const(is_sparse::Bool),
        @Const(Mx::Int), @Const(My::Int), @Const(Mz::Int),
        @Const(i000::Int), @Const(i100::Int), @Const(i010::Int), @Const(i001::Int),
        @Const(i200::Int), @Const(i020::Int), @Const(i002::Int),
        @Const(w_sp), @Const(vol_x::Float64), @Const(αvol::Float64),
        @Const(ux::Float64), @Const(uy::Float64), @Const(uz::Float64),
        @Const(αx::Float64), @Const(αy::Float64), @Const(αz::Float64),
        @Const(inv_sqrt2::Float64), @Const(sqrt2::Float64),
        @Const(nn::Int), @Const(nx::Int), @Const(ny::Int), @Const(nz::Int),
    )
    gid = Int(@index(Global, Linear))
    lid = Int(@index(Local, Linear))
    grpid = Int(@index(Group, Linear))
    tot = nn * nx * ny * nz
    stride = Int(@ndrange()[1])

    lN = 0.0; lvx = 0.0; lvy = 0.0; lvz = 0.0; lv2x = 0.0; lv2y = 0.0; lv2z = 0.0
    tid = gid
    @inbounds while tid <= tot
        s = (tid - 1) % nn + 1
        rem1 = (tid - 1) ÷ nn
        ix = rem1 % nx + 1
        rem2 = rem1 ÷ nx
        jy = rem2 % ny + 1
        kz = rem2 ÷ ny + 1

        ws = w_sp[s] * vol_x * αvol
        c000 = 0.0; c100 = 0.0; c010 = 0.0; c001 = 0.0; c200 = 0.0; c020 = 0.0; c002 = 0.0
        if !is_sparse
            c000 = Float64(C[1, 1, 1, s, ix, jy, kz])
            c100 = Mx >= 2 ? Float64(C[2, 1, 1, s, ix, jy, kz]) : 0.0
            c010 = My >= 2 ? Float64(C[1, 2, 1, s, ix, jy, kz]) : 0.0
            c001 = Mz >= 2 ? Float64(C[1, 1, 2, s, ix, jy, kz]) : 0.0
            c200 = Mx >= 3 ? Float64(C[3, 1, 1, s, ix, jy, kz]) : 0.0
            c020 = My >= 3 ? Float64(C[1, 3, 1, s, ix, jy, kz]) : 0.0
            c002 = Mz >= 3 ? Float64(C[1, 1, 3, s, ix, jy, kz]) : 0.0
        else
            c000 = i000 > 0 ? Float64(C[i000, s, ix, jy, kz]) : 0.0
            c100 = i100 > 0 ? Float64(C[i100, s, ix, jy, kz]) : 0.0
            c010 = i010 > 0 ? Float64(C[i010, s, ix, jy, kz]) : 0.0
            c001 = i001 > 0 ? Float64(C[i001, s, ix, jy, kz]) : 0.0
            c200 = i200 > 0 ? Float64(C[i200, s, ix, jy, kz]) : 0.0
            c020 = i020 > 0 ? Float64(C[i020, s, ix, jy, kz]) : 0.0
            c002 = i002 > 0 ? Float64(C[i002, s, ix, jy, kz]) : 0.0
        end

        lN += ws * c000
        lvx += ws * (ux * c000 + αx * inv_sqrt2 * c100)
        lvy += ws * (uy * c000 + αy * inv_sqrt2 * c010)
        lvz += ws * (uz * c000 + αz * inv_sqrt2 * c001)
        lv2x += ws * ((ux * ux + 0.5 * αx * αx) * c000 + sqrt2 * ux * αx * c100 + αx * αx * inv_sqrt2 * c200)
        lv2y += ws * ((uy * uy + 0.5 * αy * αy) * c000 + sqrt2 * uy * αy * c010 + αy * αy * inv_sqrt2 * c020)
        lv2z += ws * ((uz * uz + 0.5 * αz * αz) * c000 + sqrt2 * uz * αz * c001 + αz * αz * inv_sqrt2 * c002)
        tid += stride
    end

    sdata = @localmem(Float64, (256, 7))
    @inbounds begin
        sdata[lid, 1] = lN; sdata[lid, 2] = lvx; sdata[lid, 3] = lvy; sdata[lid, 4] = lvz
        sdata[lid, 5] = lv2x; sdata[lid, 6] = lv2y; sdata[lid, 7] = lv2z
    end
    @synchronize()
    half = 128
    while half >= 1
        if lid <= half
            @inbounds for slot in 1:7
                sdata[lid, slot] += sdata[lid + half, slot]
            end
        end
        @synchronize()
        half >>= 1
    end
    if lid == 1
        base = (grpid - 1) * 7
        @inbounds for slot in 1:7
            out_buf[base + slot] = sdata[1, slot]
        end
    end
end

function LH._gpu_species_basis_moments(
        grid::LH.HermiteGrid{ND},
        st::LH.AbstractSpeciesState{ND, FT},
        w_sp::AbstractVector{Float64},
        vol_x::Float64,
    )::NTuple{7, Float64} where {ND, FT <: AbstractFloat}
    backend = _ensure_grid_backend(grid, st.trace_mf)
    d_w = _upload_vec(backend, collect(w_sp))
    sc = _get_red_scratch(backend)
    sp = st.species
    Mx, My, Mz = sp.M
    ux, uy, uz = Float64(sp.u[1]), Float64(sp.u[2]), Float64(sp.u[3])
    αx, αy, αz = Float64(sp.alpha[1]), Float64(sp.alpha[2]), Float64(sp.alpha[3])
    αvol = αx * αy * αz
    is_sparse = st isa LH.SparseSpeciesState
    i000 = is_sparse ? st.table.idx_000 : 0
    i100 = is_sparse ? st.table.idx_100 : 0
    i010 = is_sparse ? st.table.idx_010 : 0
    i001 = is_sparse ? st.table.idx_001 : 0
    i200 = is_sparse ? st.table.idx_200 : 0
    i020 = is_sparse ? st.table.idx_020 : 0
    i002 = is_sparse ? st.table.idx_002 : 0
    inv_sqrt2 = inv(sqrt(2.0))
    sqrt2 = sqrt(2.0)

    acc = zeros(Float64, 7)
    _with_ext_stream(; sync_on_exit = true) do
        for patch in st.patches
            nx, ny, nz = length(patch.rx), length(patch.ry), length(patch.rz)
            tot = patch.n_nodes * nx * ny * nz
            tot == 0 && continue
            ng = min(_RED_MAX_GROUPS, cld(tot, 256))
            _species_basis_moments_pass1_kernel!(backend, 256)(
                sc.d_buf, patch.C, is_sparse,
                Mx, My, Mz, i000, i100, i010, i001, i200, i020, i002,
                d_w, vol_x, αvol, ux, uy, uz, αx, αy, αz, inv_sqrt2, sqrt2,
                patch.n_nodes, nx, ny, nz;
                ndrange = ng * 256,
            )
            res = _finish_sum_reduction!(backend, sc, ng, 7)
            for slot in 1:7
                acc[slot] += res[slot]
            end
        end
    end
    return (acc[1], acc[2], acc[3], acc[4], acc[5], acc[6], acc[7])
end

# ---------------------------------------------------------------------------
# Global Conservation & Energy Diagnostics
# ---------------------------------------------------------------------------

@kernel function _diag_species_pass1_kernel!(
        out_buf, @Const(C), @Const(is_sparse::Bool),
        @Const(Mx::Int), @Const(My::Int), @Const(Mz::Int),
        @Const(i000::Int), @Const(i100::Int), @Const(i010::Int), @Const(i001::Int),
        @Const(i200::Int), @Const(i020::Int), @Const(i002::Int),
        @Const(w_sp), @Const(vol_x::Float64), @Const(ms::Float64), @Const(αvol::Float64),
        @Const(ux::Float64), @Const(uy::Float64), @Const(uz::Float64),
        @Const(αx::Float64), @Const(αy::Float64), @Const(αz::Float64),
        @Const(inv_sqrt2::Float64), @Const(sqrt2::Float64),
        @Const(nn::Int), @Const(nx::Int), @Const(ny::Int), @Const(nz::Int),
    )
    gid = Int(@index(Global, Linear))
    lid = Int(@index(Local, Linear))
    grpid = Int(@index(Group, Linear))
    tot = nn * nx * ny * nz
    stride = Int(@ndrange()[1])

    lN = 0.0; lK = 0.0; lpx = 0.0; lpy = 0.0; lpz = 0.0
    tid = gid
    @inbounds while tid <= tot
        s = (tid - 1) % nn + 1
        rem1 = (tid - 1) ÷ nn
        ix = rem1 % nx + 1
        rem2 = rem1 ÷ nx
        jy = rem2 % ny + 1
        kz = rem2 ÷ ny + 1

        ws = w_sp[s] * vol_x * αvol
        c000 = 0.0; c100 = 0.0; c010 = 0.0; c001 = 0.0; c200 = 0.0; c020 = 0.0; c002 = 0.0
        if !is_sparse
            c000 = Float64(C[1, 1, 1, s, ix, jy, kz])
            c100 = Mx >= 2 ? Float64(C[2, 1, 1, s, ix, jy, kz]) : 0.0
            c010 = My >= 2 ? Float64(C[1, 2, 1, s, ix, jy, kz]) : 0.0
            c001 = Mz >= 2 ? Float64(C[1, 1, 2, s, ix, jy, kz]) : 0.0
            c200 = Mx >= 3 ? Float64(C[3, 1, 1, s, ix, jy, kz]) : 0.0
            c020 = My >= 3 ? Float64(C[1, 3, 1, s, ix, jy, kz]) : 0.0
            c002 = Mz >= 3 ? Float64(C[1, 1, 3, s, ix, jy, kz]) : 0.0
        else
            c000 = i000 > 0 ? Float64(C[i000, s, ix, jy, kz]) : 0.0
            c100 = i100 > 0 ? Float64(C[i100, s, ix, jy, kz]) : 0.0
            c010 = i010 > 0 ? Float64(C[i010, s, ix, jy, kz]) : 0.0
            c001 = i001 > 0 ? Float64(C[i001, s, ix, jy, kz]) : 0.0
            c200 = i200 > 0 ? Float64(C[i200, s, ix, jy, kz]) : 0.0
            c020 = i020 > 0 ? Float64(C[i020, s, ix, jy, kz]) : 0.0
            c002 = i002 > 0 ? Float64(C[i002, s, ix, jy, kz]) : 0.0
        end

        lN += ws * c000
        lpx += ms * ws * (ux * c000 + αx * inv_sqrt2 * c100)
        lpy += ms * ws * (uy * c000 + αy * inv_sqrt2 * c010)
        lpz += ms * ws * (uz * c000 + αz * inv_sqrt2 * c001)
        v2_x = (ux^2 + 0.5 * αx^2) * c000 + sqrt2 * ux * αx * c100 + αx^2 * inv_sqrt2 * c200
        v2_y = (uy^2 + 0.5 * αy^2) * c000 + sqrt2 * uy * αy * c010 + αy^2 * inv_sqrt2 * c020
        v2_z = (uz^2 + 0.5 * αz^2) * c000 + sqrt2 * uz * αz * c001 + αz^2 * inv_sqrt2 * c002
        lK += 0.5 * ms * ws * (v2_x + v2_y + v2_z)
        tid += stride
    end

    sdata = @localmem(Float64, (256, 5))
    @inbounds begin
        sdata[lid, 1] = lN; sdata[lid, 2] = lK
        sdata[lid, 3] = lpx; sdata[lid, 4] = lpy; sdata[lid, 5] = lpz
    end
    @synchronize()
    half = 128
    while half >= 1
        if lid <= half
            @inbounds for slot in 1:5
                sdata[lid, slot] += sdata[lid + half, slot]
            end
        end
        @synchronize()
        half >>= 1
    end
    if lid == 1
        base = (grpid - 1) * 5
        @inbounds for slot in 1:5
            out_buf[base + slot] = sdata[1, slot]
        end
    end
end

@kernel function _diag_em_pass1_kernel!(
        out_buf,
        @Const(ex_e), @Const(ey_e), @Const(ez_e),
        @Const(bx_e), @Const(by_e), @Const(bz_e),
        @Const(rho_e), @Const(mask_e),
        @Const(w_sp), @Const(D::SMatrix{P, P, Float64}),
        @Const(vol_x::Float64), @Const(inv_dx::NTuple{3, Float64}),
        @Const(Ω::Float64), @Const(inv_Ω2::Float64), @Const(gauss_q_fac::Float64),
        @Const(max_nx::Int), @Const(max_ny::Int), @Const(max_nz::Int), @Const(n_fabs::Int),
        ::Val{ND}, ::Val{P},
    ) where {ND, P}
    nn = P^ND
    gid = Int(@index(Global, Linear))
    lid = Int(@index(Local, Linear))
    grpid = Int(@index(Group, Linear))
    tot = nn * max_nx * max_ny * max_nz * n_fabs
    stride = Int(@ndrange()[1])

    f_ee = 0.0; f_me = 0.0; f_pemx = 0.0; f_pemy = 0.0; f_pemz = 0.0
    f_divB2 = 0.0; f_gauss2 = 0.0
    idx = gid
    @inbounds while idx <= tot
        s = (idx - 1) % nn + 1
        cell_lin = (idx - 1) ÷ nn
        tx0, ty0, tz0, f = _decode_linear_cell(cell_lin, max_nx, max_ny, max_nz)
        ef = ex_e[f]
        vnx, vny, vnz = Int(ef.valid_dims[1]), Int(ef.valid_dims[2]), Int(ef.valid_dims[3])
        if tx0 < vnx && ty0 < vny && tz0 < vnz
            i = Int(ef.valid_lo[1]) + tx0
            j = Int(ef.valid_lo[2]) + ty0
            k = Int(ef.valid_lo[3]) + tz0
            uncovered = true
            if mask_e !== nothing
                uncovered = mask_e[f].arr[i, j, k, 1] == 0
            end
            if uncovered
                wt = w_sp[s] * vol_x
                ex = ef.arr; ey = ey_e[f].arr; ez = ez_e[f].arr
                bx = bx_e[f].arr; by = by_e[f].arr; bz = bz_e[f].arr
                Exv, Eyv, Ezv = ex[i, j, k, s], ey[i, j, k, s], ez[i, j, k, s]
                Bxv, Byv, Bzv = bx[i, j, k, s], by[i, j, k, s], bz[i, j, k, s]
                f_ee += 0.5 * inv_Ω2 * wt * (Exv^2 + Eyv^2 + Ezv^2)
                f_me += 0.5 * inv_Ω2 * wt * (Bxv^2 + Byv^2 + Bzv^2)
                f_pemx += inv_Ω2 * wt * (Eyv * Bzv - Ezv * Byv)
                f_pemy += inv_Ω2 * wt * (Ezv * Bxv - Exv * Bzv)
                f_pemz += inv_Ω2 * wt * (Exv * Byv - Eyv * Bxv)
                if P >= 2
                    ax, ay, az = _decode_node(s, Val(ND), Val(P))
                    divE = 0.0; divB = 0.0
                    for g in 1:P
                        dgx = 2.0 * inv_dx[1] * D[ax, g]
                        sgx = _encode_node(g, ay, az, Val(ND), Val(P))
                        divE += dgx * ex[i, j, k, sgx]
                        divB += dgx * bx[i, j, k, sgx]
                        if ND >= 2
                            dgy = 2.0 * inv_dx[2] * D[ay, g]
                            sgy = _encode_node(ax, g, az, Val(ND), Val(P))
                            divE += dgy * ey[i, j, k, sgy]
                            divB += dgy * by[i, j, k, sgy]
                        end
                        if ND == 3
                            dgz = 2.0 * inv_dx[3] * D[az, g]
                            sgz = node_index_3d(ax, ay, g, P)
                            divE += dgz * ez[i, j, k, sgz]
                            divB += dgz * bz[i, j, k, sgz]
                        end
                    end
                    f_divB2 += wt * divB^2
                    f_gauss2 += wt * (divE - gauss_q_fac * rho_e[f].arr[i, j, k, s])^2
                end
            end
        end
        idx += stride
    end

    sdata = @localmem(Float64, (256, 7))
    @inbounds begin
        sdata[lid, 1] = f_ee; sdata[lid, 2] = f_me
        sdata[lid, 3] = f_pemx; sdata[lid, 4] = f_pemy; sdata[lid, 5] = f_pemz
        sdata[lid, 6] = f_divB2; sdata[lid, 7] = f_gauss2
    end
    @synchronize()
    half = 128
    while half >= 1
        if lid <= half
            @inbounds for slot in 1:7
                sdata[lid, slot] += sdata[lid + half, slot]
            end
        end
        @synchronize()
        half >>= 1
    end
    if lid == 1
        base = (grpid - 1) * 7
        @inbounds for slot in 1:7
            out_buf[base + slot] = sdata[1, slot]
        end
    end
end

function LH._gpu_compute_diagnostics(
        grid::LH.HermiteGrid{ND}, sim::LH.AbstractPlasmaSimulation,
    )::LH.SimulationDiagnostics where {ND}
    backend = _ensure_grid_backend(grid, sim.fields.Ex)
    P = grid.P
    dx = AMReX.cell_sizes(grid, grid.coupling_level)
    inv_dx = AMReX.inv_cell_sizes(grid, grid.coupling_level)
    vol_x = prod(d -> dx[d] * 0.5, 1:ND)
    w_sp = LH.spatial_node_weights(sim.basis_f64, Val(ND))
    d_w = _upload_vec(backend, collect(w_sp))
    nn = P^ND
    Ω = sim.wpe_wce
    inv_Ω2 = 1.0 / (Ω * Ω)
    inv_sqrt2 = inv(sqrt(2.0))
    sqrt2 = sqrt(2.0)

    sc = _get_red_scratch(backend)
    ns = length(sim.species_states)
    part_nums = zeros(Float64, ns)
    kin_es = zeros(Float64, ns)
    loc_px = 0.0; loc_py = 0.0; loc_pz = 0.0

    _with_ext_stream(; sync_on_exit = true) do
        for (si, st) in enumerate(sim.species_states)
            sp = st.species
            Mx, My, Mz = sp.M
            ms = Float64(sp.m)
            αx, αy, αz = Float64(sp.alpha[1]), Float64(sp.alpha[2]), Float64(sp.alpha[3])
            ux, uy, uz = Float64(sp.u[1]), Float64(sp.u[2]), Float64(sp.u[3])
            αvol = αx * αy * αz
            is_sparse = st isa LH.SparseSpeciesState
            i000 = is_sparse ? st.table.idx_000 : 0
            i100 = is_sparse ? st.table.idx_100 : 0
            i010 = is_sparse ? st.table.idx_010 : 0
            i001 = is_sparse ? st.table.idx_001 : 0
            i200 = is_sparse ? st.table.idx_200 : 0
            i020 = is_sparse ? st.table.idx_020 : 0
            i002 = is_sparse ? st.table.idx_002 : 0

            loc_N = 0.0; loc_K = 0.0
            for patch in st.patches
                nx, ny, nz = length(patch.rx), length(patch.ry), length(patch.rz)
                tot = nn * nx * ny * nz
                tot == 0 && continue
                ng = min(_RED_MAX_GROUPS, cld(tot, 256))
                _diag_species_pass1_kernel!(backend, 256)(
                    sc.d_buf, patch.C, is_sparse,
                    Mx, My, Mz, i000, i100, i010, i001, i200, i020, i002,
                    d_w, vol_x, ms, αvol, ux, uy, uz, αx, αy, αz, inv_sqrt2, sqrt2,
                    nn, nx, ny, nz;
                    ndrange = ng * 256,
                )
                res = _finish_sum_reduction!(backend, sc, ng, 5)
                loc_N += res[1]; loc_K += res[2]
                loc_px += res[3]; loc_py += res[4]; loc_pz += res[5]
            end
            part_nums[si] = Float64(AMReX.parallel_reduce_sum_real(loc_N))
            kin_es[si] = Float64(AMReX.parallel_reduce_sum_real(loc_K))
        end

        LH.compute_moments!(sim.fields, sim.species_states, grid)
    end

    d_ex = _get_desc(sim.fields.Ex)
    ee_loc = 0.0; me_loc = 0.0
    pemx_loc = 0.0; pemy_loc = 0.0; pemz_loc = 0.0
    divB2_loc = 0.0; gauss2_loc = 0.0
    if d_ex.n_fabs > 0
        mx, my, mz = Int(d_ex.max_valid_dims[1]), Int(d_ex.max_valid_dims[2]), Int(d_ex.max_valid_dims[3])
        tot_em = nn * mx * my * mz * d_ex.n_fabs
        if tot_em > 0
            ng = min(_RED_MAX_GROUPS, cld(tot_em, 256))
            _with_ext_stream(; sync_on_exit = true) do
                _diag_em_pass1_kernel!(backend, 256)(
                    sc.d_buf,
                    d_ex.entries, _get_desc(sim.fields.Ey).entries, _get_desc(sim.fields.Ez).entries,
                    _get_desc(sim.fields.Bx).entries, _get_desc(sim.fields.By).entries, _get_desc(sim.fields.Bz).entries,
                    _get_desc(sim.fields.rho).entries, nothing,
                    d_w, sim.basis_f64.D, vol_x, inv_dx, Ω, inv_Ω2, Ω,
                    mx, my, mz, d_ex.n_fabs, Val(ND), Val(P);
                    ndrange = ng * 256,
                )
                res = _finish_sum_reduction!(backend, sc, ng, 7)
                ee_loc = res[1]; me_loc = res[2]
                pemx_loc = res[3]; pemy_loc = res[4]; pemz_loc = res[5]
                divB2_loc = res[6]; gauss2_loc = res[7]
            end
        end
    end

    ee = Float64(AMReX.parallel_reduce_sum_real(ee_loc))
    me = Float64(AMReX.parallel_reduce_sum_real(me_loc))
    tot_e = ee + me + sum(kin_es)
    return LH.SimulationDiagnostics(
        sim.t, sim.step, part_nums,
        (
            Float64(AMReX.parallel_reduce_sum_real(loc_px)),
            Float64(AMReX.parallel_reduce_sum_real(loc_py)),
            Float64(AMReX.parallel_reduce_sum_real(loc_pz)),
        ),
        (
            Float64(AMReX.parallel_reduce_sum_real(pemx_loc)),
            Float64(AMReX.parallel_reduce_sum_real(pemy_loc)),
            Float64(AMReX.parallel_reduce_sum_real(pemz_loc)),
        ),
        kin_es, ee, me, tot_e,
        sqrt(max(0.0, Float64(AMReX.parallel_reduce_sum_real(divB2_loc)))),
        sqrt(max(0.0, Float64(AMReX.parallel_reduce_sum_real(gauss2_loc)))),
    )
end

# ---------------------------------------------------------------------------
# Plotfile Filling, Legacy Checkpoint Upload & VTK Cell Averaging
# ---------------------------------------------------------------------------

@kernel function _plotfile_em_avg_kernel!(
        @Const(dst_e),
        @Const(ex_e), @Const(ey_e), @Const(ez_e),
        @Const(bx_e), @Const(by_e), @Const(bz_e),
        @Const(jx_e), @Const(jy_e), @Const(jz_e),
        @Const(rho_e),
        @Const(w_sp), @Const(inv_vol_ref::Float64),
        @Const(nn::Int),
        @Const(max_nx::Int), @Const(max_ny::Int), @Const(max_nz::Int), @Const(n_fabs::Int),
    )
    gid = Int(@index(Global, Linear))
    tot = max_nx * max_ny * max_nz * n_fabs
    if gid <= tot
        tx0, ty0, tz0, f = _decode_linear_cell(gid - 1, max_nx, max_ny, max_nz)
        @inbounds begin
            df = dst_e[f]
            vnx, vny, vnz = Int(df.valid_dims[1]), Int(df.valid_dims[2]), Int(df.valid_dims[3])
            if tx0 < vnx && ty0 < vny && tz0 < vnz
                i = Int(df.valid_lo[1]) + tx0
                j = Int(df.valid_lo[2]) + ty0
                k = Int(df.valid_lo[3]) + tz0
                a1 = 0.0; a2 = 0.0; a3 = 0.0; a4 = 0.0; a5 = 0.0
                a6 = 0.0; a7 = 0.0; a8 = 0.0; a9 = 0.0; a10 = 0.0
                ex = ex_e[f].arr; ey = ey_e[f].arr; ez = ez_e[f].arr
                bx = bx_e[f].arr; by = by_e[f].arr; bz = bz_e[f].arr
                jx = jx_e[f].arr; jy = jy_e[f].arr; jz = jz_e[f].arr; rho = rho_e[f].arr
                for s in 1:nn
                    w = w_sp[s]
                    a1 += w * ex[i, j, k, s]; a2 += w * ey[i, j, k, s]; a3 += w * ez[i, j, k, s]
                    a4 += w * bx[i, j, k, s]; a5 += w * by[i, j, k, s]; a6 += w * bz[i, j, k, s]
                    a7 += w * jx[i, j, k, s]; a8 += w * jy[i, j, k, s]; a9 += w * jz[i, j, k, s]
                    a10 += w * rho[i, j, k, s]
                end
                dst = df.arr
                dst[i, j, k, 1] = a1 * inv_vol_ref; dst[i, j, k, 2] = a2 * inv_vol_ref; dst[i, j, k, 3] = a3 * inv_vol_ref
                dst[i, j, k, 4] = a4 * inv_vol_ref; dst[i, j, k, 5] = a5 * inv_vol_ref; dst[i, j, k, 6] = a6 * inv_vol_ref
                dst[i, j, k, 7] = a7 * inv_vol_ref; dst[i, j, k, 8] = a8 * inv_vol_ref; dst[i, j, k, 9] = a9 * inv_vol_ref
                dst[i, j, k, 10] = a10 * inv_vol_ref
            end
        end
    end
end

@kernel function _plotfile_species_patch_kernel!(
        @Const(dst_e), @Const(fab_idx::Int), @Const(comp0::Int),
        @Const(C), @Const(is_sparse::Bool),
        @Const(Mx::Int), @Const(My::Int), @Const(Mz::Int),
        @Const(i000::Int), @Const(i100::Int), @Const(i010::Int), @Const(i001::Int),
        @Const(w_sp), @Const(inv_vol_ref::Float64), @Const(αvol::Float64),
        @Const(ux::Float64), @Const(uy::Float64), @Const(uz::Float64),
        @Const(αx::Float64), @Const(αy::Float64), @Const(αz::Float64),
        @Const(inv_sqrt2::Float64),
        @Const(nn::Int), @Const(nx::Int), @Const(ny::Int), @Const(nz::Int),
        @Const(ix0::Int), @Const(jy0::Int), @Const(kz0::Int),
    )
    tid = Int(@index(Global, Linear))
    tot = nx * ny * nz
    if tid <= tot
        ix = (tid - 1) % nx + 1
        rem = (tid - 1) ÷ nx
        jy = rem % ny + 1
        kz = rem ÷ ny + 1
        ig = ix0 + ix
        jg = jy0 + jy
        kg = kz0 + kz
        n_acc = 0.0; vx_acc = 0.0; vy_acc = 0.0; vz_acc = 0.0
        @inbounds for s in 1:nn
            wt = w_sp[s] * inv_vol_ref * αvol
            c000 = 0.0; c100 = 0.0; c010 = 0.0; c001 = 0.0
            if !is_sparse
                c000 = Float64(C[1, 1, 1, s, ix, jy, kz])
                c100 = Mx >= 2 ? Float64(C[2, 1, 1, s, ix, jy, kz]) : 0.0
                c010 = My >= 2 ? Float64(C[1, 2, 1, s, ix, jy, kz]) : 0.0
                c001 = Mz >= 2 ? Float64(C[1, 1, 2, s, ix, jy, kz]) : 0.0
            else
                c000 = i000 > 0 ? Float64(C[i000, s, ix, jy, kz]) : 0.0
                c100 = i100 > 0 ? Float64(C[i100, s, ix, jy, kz]) : 0.0
                c010 = i010 > 0 ? Float64(C[i010, s, ix, jy, kz]) : 0.0
                c001 = i001 > 0 ? Float64(C[i001, s, ix, jy, kz]) : 0.0
            end
            n_acc += wt * c000
            vx_acc += wt * (ux * c000 + αx * inv_sqrt2 * c100)
            vy_acc += wt * (uy * c000 + αy * inv_sqrt2 * c010)
            vz_acc += wt * (uz * c000 + αz * inv_sqrt2 * c001)
        end
        inv_n = abs(n_acc) > 1.0e-30 ? inv(n_acc) : 0.0
        dst = @inbounds dst_e[fab_idx].arr
        @inbounds begin
            dst[ig, jg, kg, comp0 + 1] = n_acc
            dst[ig, jg, kg, comp0 + 2] = vx_acc * inv_n
            dst[ig, jg, kg, comp0 + 3] = vy_acc * inv_n
            dst[ig, jg, kg, comp0 + 4] = vz_acc * inv_n
        end
    end
end

function LH._gpu_fill_hermite_plotfile!(
        grid::LH.HermiteGrid{ND},
        plt::AMReX.JlMultiFab,
        sim::LH.AbstractPlasmaSimulation,
        w_sp::AbstractVector{Float64},
        inv_vol_ref::Float64,
    )::Nothing where {ND}
    backend = _ensure_grid_backend(grid, plt)
    d_plt = _get_desc(plt)
    n_fabs = d_plt.n_fabs
    n_fabs == 0 && return nothing
    d_w = _upload_vec(backend, collect(w_sp))
    nn = grid.P^ND
    mx, my, mz = Int(d_plt.max_valid_dims[1]), Int(d_plt.max_valid_dims[2]), Int(d_plt.max_valid_dims[3])
    tot = mx * my * mz * n_fabs
    flds = sim.fields
    gid_map = _gid_to_fab_map(plt)
    inv_sqrt2 = inv(sqrt(2.0))

    _with_ext_stream(; sync_on_exit = true) do
        if tot > 0
            _plotfile_em_avg_kernel!(backend, 256)(
                d_plt.entries,
                _get_desc(flds.Ex).entries, _get_desc(flds.Ey).entries, _get_desc(flds.Ez).entries,
                _get_desc(flds.Bx).entries, _get_desc(flds.By).entries, _get_desc(flds.Bz).entries,
                _get_desc(flds.Jx).entries, _get_desc(flds.Jy).entries, _get_desc(flds.Jz).entries,
                _get_desc(flds.rho).entries,
                d_w, inv_vol_ref, nn, mx, my, mz, n_fabs;
                ndrange = tot,
            )
        end
        comp0 = 10
        for st in sim.species_states
            sp = st.species
            Mx, My, Mz = sp.M
            αx, αy, αz = Float64(sp.alpha[1]), Float64(sp.alpha[2]), Float64(sp.alpha[3])
            ux, uy, uz = Float64(sp.u[1]), Float64(sp.u[2]), Float64(sp.u[3])
            αvol = αx * αy * αz
            is_sparse = st isa LH.SparseSpeciesState
            i000 = is_sparse ? st.table.idx_000 : 0
            i100 = is_sparse ? st.table.idx_100 : 0
            i010 = is_sparse ? st.table.idx_010 : 0
            i001 = is_sparse ? st.table.idx_001 : 0
            for patch in st.patches
                nx, ny, nz = length(patch.rx), length(patch.ry), length(patch.rz)
                tot_p = nx * ny * nz
                tot_p == 0 && continue
                fab_idx = gid_map[patch.grid_idx]
                _plotfile_species_patch_kernel!(backend, 256)(
                    d_plt.entries, fab_idx, comp0, patch.C, is_sparse,
                    Mx, My, Mz, i000, i100, i010, i001,
                    d_w, inv_vol_ref, αvol, ux, uy, uz, αx, αy, αz, inv_sqrt2,
                    nn, nx, ny, nz,
                    first(patch.rx) - 1, first(patch.ry) - 1, first(patch.rz) - 1;
                    ndrange = tot_p,
                )
            end
            comp0 += 4
        end
    end
    return nothing
end

function LH._gpu_load_legacy_em_mfs!(
        grid::LH.HermiteGrid{ND},
        fields::LH.MaxwellFields{ND},
        em_data::Dict{Symbol, Vector{Array{Float64, 4}}},
    )::Nothing where {ND}
    for (nm, mf) in (
            (:Ex, fields.Ex), (:Ey, fields.Ey), (:Ez, fields.Ez),
            (:Bx, fields.Bx), (:By, fields.By), (:Bz, fields.Bz),
        )
        arrs = em_data[nm]
        nc = Int(AMReX.n_comp(mf))
        h_mf = AMReX.pinned_multifab(mf; ncomp = nc, nghost = 0)
        idx = 0
        AMReX.each_fab(h_mf) do _, vbx, arr
            idx += 1
            rx, ry, rz = AMReX.bounds(vbx)
            arr[rx, ry, rz, :] .= arrs[idx]
        end
        AMReX.copy_mf_to_device!(mf, h_mf; scomp = 0, dcomp = 0, ncomp = nc, nghost = 0, sync = true)
    end
    return nothing
end

@kernel function _mf_cell_avg_kernel!(
        @Const(dst_e), @Const(src_e), @Const(w_sp), @Const(inv_vol_ref::Float64),
        @Const(nn::Int), @Const(max_nx::Int), @Const(max_ny::Int), @Const(max_nz::Int), @Const(n_fabs::Int),
    )
    gid = Int(@index(Global, Linear))
    tot = max_nx * max_ny * max_nz * n_fabs
    if gid <= tot
        tx0, ty0, tz0, f = _decode_linear_cell(gid - 1, max_nx, max_ny, max_nz)
        @inbounds begin
            df = dst_e[f]
            vnx, vny, vnz = Int(df.valid_dims[1]), Int(df.valid_dims[2]), Int(df.valid_dims[3])
            if tx0 < vnx && ty0 < vny && tz0 < vnz
                i = Int(df.valid_lo[1]) + tx0
                j = Int(df.valid_lo[2]) + ty0
                k = Int(df.valid_lo[3]) + tz0
                s_arr = src_e[f].arr
                acc = 0.0
                for s in 1:nn
                    acc += w_sp[s] * s_arr[i, j, k, s]
                end
                df.arr[i, j, k, 1] = acc * inv_vol_ref
            end
        end
    end
end

function LH._gpu_gather_cell_avg(
        grid::LH.HermiteGrid{ND},
        mf::AMReX.JlMultiFab,
        w_sp::AbstractVector{Float64},
        inv_vol_ref::Float64,
    )::Array{Float64, 3} where {ND}
    backend = _ensure_grid_backend(grid, mf)
    nx, ny, nz = grid.n_cells
    out = zeros(Float64, nx, ny, nz)
    ba = AMReX.box_array(grid, grid.coupling_level)
    dm = AMReX.dist_map(grid, grid.coupling_level)
    avg_mf = AMReX.MultiFab(ba, dm, 1, 0)
    d_avg = _get_desc(avg_mf)
    if d_avg.n_fabs > 0
        d_src = _get_desc(mf)
        d_w = _upload_vec(backend, collect(w_sp))
        mx, my, mz = Int(d_avg.max_valid_dims[1]), Int(d_avg.max_valid_dims[2]), Int(d_avg.max_valid_dims[3])
        tot = mx * my * mz * d_avg.n_fabs
        if tot > 0
            _with_ext_stream(; sync_on_exit = true) do
                _mf_cell_avg_kernel!(backend, 256)(
                    d_avg.entries, d_src.entries, d_w, inv_vol_ref, grid.P^ND, mx, my, mz, d_avg.n_fabs;
                    ndrange = tot,
                )
            end
        end
        h_avg = AMReX.pinned_multifab(avg_mf; ncomp = 1, nghost = 0)
        AMReX.copy_mf_to_host!(h_avg, avg_mf; scomp = 0, dcomp = 0, ncomp = 1, nghost = 0, sync = true)
        AMReX.each_fab(h_avg) do _, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx
                out[i + 1, j + 1, k + 1] = arr[i, j, k, 1]
            end
        end
    end
    AMReX.parallel_reduce_sum_real_vec!(vec(out))
    return out
end
