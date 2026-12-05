# CUDA/KA kernels for CFL reductions, RK/IMEX stage linear combinations,
# adaptive error norms (BS32, RKF45), and Strang/IMEX array updates.

# ---------------------------------------------------------------------------
# CFL Scan Reductions
# ---------------------------------------------------------------------------

@kernel function _scan_max_eb2_pass1_kernel!(
        out_buf,
        @Const(ex_e), @Const(ey_e), @Const(ez_e),
        @Const(bx_e), @Const(by_e), @Const(bz_e),
        @Const(b0x_e), @Const(b0y_e), @Const(b0z_e),
        @Const(max_nx::Int), @Const(max_ny::Int), @Const(max_nz::Int),
        @Const(n_fabs::Int), @Const(nn::Int),
    )
    gid = Int(@index(Global, Linear))
    lid = Int(@index(Local, Linear))
    grpid = Int(@index(Group, Linear))
    tot = nn * max_nx * max_ny * max_nz * n_fabs
    stride = Int(@ndrange()[1])

    e2m = 0.0
    b2m = 0.0
    idx = gid
    @inbounds while idx <= tot
        s = (idx - 1) % nn + 1
        cell_lin = (idx - 1) ÷ nn
        tx0, ty0, tz0, f = _decode_linear_cell(cell_lin, max_nx, max_ny, max_nz)
        e = ex_e[f]
        vnx, vny, vnz = Int(e.valid_dims[1]), Int(e.valid_dims[2]), Int(e.valid_dims[3])
        if tx0 < vnx && ty0 < vny && tz0 < vnz
            i = Int(e.valid_lo[1]) + tx0
            j = Int(e.valid_lo[2]) + ty0
            k = Int(e.valid_lo[3]) + tz0
            exv = e.arr[i, j, k, s]; eyv = ey_e[f].arr[i, j, k, s]; ezv = ez_e[f].arr[i, j, k, s]
            bxv = bx_e[f].arr[i, j, k, s] + (b0x_e !== nothing ? b0x_e[f].arr[i, j, k, s] : 0.0)
            byv = by_e[f].arr[i, j, k, s] + (b0y_e !== nothing ? b0y_e[f].arr[i, j, k, s] : 0.0)
            bzv = bz_e[f].arr[i, j, k, s] + (b0z_e !== nothing ? b0z_e[f].arr[i, j, k, s] : 0.0)
            e2 = exv * exv + eyv * eyv + ezv * ezv
            b2 = bxv * bxv + byv * byv + bzv * bzv
            e2 > e2m && (e2m = e2)
            b2 > b2m && (b2m = b2)
        end
        idx += stride
    end

    sdata = @localmem(Float64, (256, 2))
    @inbounds begin
        sdata[lid, 1] = e2m
        sdata[lid, 2] = b2m
    end
    @synchronize()
    half = 128
    while half >= 1
        if lid <= half
            @inbounds begin
                v1 = sdata[lid + half, 1]; v1 > sdata[lid, 1] && (sdata[lid, 1] = v1)
                v2 = sdata[lid + half, 2]; v2 > sdata[lid, 2] && (sdata[lid, 2] = v2)
            end
        end
        @synchronize()
        half >>= 1
    end
    if lid == 1
        base = (grpid - 1) * 2
        @inbounds begin
            out_buf[base + 1] = sdata[1, 1]
            out_buf[base + 2] = sdata[1, 2]
        end
    end
end

function LH._gpu_scan_max_EB(
        grid::LH.HermiteGrid{ND}, fields::LH.MaxwellFields{ND},
    )::Tuple{Float64, Float64} where {ND}
    backend = _ensure_grid_backend(grid, fields.Ex)
    d_ex = _get_desc(fields.Ex)
    n_fabs = d_ex.n_fabs
    n_fabs == 0 && return (0.0, 0.0)
    mx, my, mz = Int(d_ex.max_valid_dims[1]), Int(d_ex.max_valid_dims[2]), Int(d_ex.max_valid_dims[3])
    tot = fields.n_nodes * mx * my * mz * n_fabs
    tot == 0 && return (0.0, 0.0)

    d_ey = _get_desc(fields.Ey); d_ez = _get_desc(fields.Ez)
    d_bx = _get_desc(fields.Bx); d_by = _get_desc(fields.By); d_bz = _get_desc(fields.Bz)
    has_B0 = fields.has_B0[]
    b0x_e = has_B0 ? _get_desc(fields.B0x).entries : nothing
    b0y_e = has_B0 ? _get_desc(fields.B0y).entries : nothing
    b0z_e = has_B0 ? _get_desc(fields.B0z).entries : nothing
    sc = _get_red_scratch(backend)
    ng = min(_RED_MAX_GROUPS, cld(tot, 256))
    vals = _with_ext_stream(; sync_on_exit = true) do
        _scan_max_eb2_pass1_kernel!(backend, 256)(
            sc.d_buf,
            d_ex.entries, d_ey.entries, d_ez.entries,
            d_bx.entries, d_by.entries, d_bz.entries,
            b0x_e, b0y_e, b0z_e,
            mx, my, mz, n_fabs, fields.n_nodes;
            ndrange = ng * 256,
        )
        _finish_max_reduction!(backend, sc, ng, 2)
    end
    return (sqrt(vals[1]), sqrt(vals[2]))
end

@kernel function _max_c000_pass1_kernel!(
        out_buf, @Const(C), @Const(i000::Int), @Const(stride_h::Int), @Const(total_nodes::Int),
    )
    gid = Int(@index(Global, Linear))
    lid = Int(@index(Local, Linear))
    grpid = Int(@index(Group, Linear))
    nstride = Int(@ndrange()[1])
    cmax = 0.0
    k = gid - 1
    @inbounds while k < total_nodes
        v = Float64(C[i000 + k * stride_h])
        v > cmax && (cmax = v)
        k += nstride
    end
    sdata = @localmem(Float64, 256)
    @inbounds sdata[lid] = cmax
    @synchronize()
    half = 128
    while half >= 1
        if lid <= half
            @inbounds begin
                v = sdata[lid + half]
                v > sdata[lid] && (sdata[lid] = v)
            end
        end
        @synchronize()
        half >>= 1
    end
    if lid == 1
        @inbounds out_buf[grpid] = sdata[1]
    end
end

function LH._gpu_max_c000(
        grid::LH.HermiteGrid{ND}, st::LH.AbstractSpeciesState{ND, FT}, i000::Int,
    )::Float64 where {ND, FT <: AbstractFloat}
    backend = _ensure_grid_backend(grid, st.trace_mf)
    stride_h = st isa LH.SpeciesState ? LH.n_hermite(st.species) : st.table.n_modes
    sc = _get_red_scratch(backend)
    c000_max = 0.0
    _with_ext_stream(; sync_on_exit = true) do
        for patch in st.patches
            total_nodes = patch.n_nodes * length(patch.rx) * length(patch.ry) * length(patch.rz)
            total_nodes == 0 && continue
            ng = min(_RED_MAX_GROUPS, cld(total_nodes, 256))
            _max_c000_pass1_kernel!(backend, 256)(
                sc.d_buf, patch.C, i000, stride_h, total_nodes;
                ndrange = ng * 256,
            )
            v = _finish_max_reduction!(backend, sc, ng, 1)[1]
            v > c000_max && (c000_max = v)
        end
    end
    return c000_max
end

# ---------------------------------------------------------------------------
# Stage Combinations (_stage_combine!, _set_from_stages!, _set_glm_from_stages!)
# ---------------------------------------------------------------------------

@kernel function _stage_combine_em6_kernel!(
        @Const(u1), @Const(u0_1), @Const(r1),
        @Const(u2), @Const(u0_2), @Const(r2),
        @Const(u3), @Const(u0_3), @Const(r3),
        @Const(u4), @Const(u0_4), @Const(r4),
        @Const(u5), @Const(u0_5), @Const(r5),
        @Const(u6), @Const(u0_6), @Const(r6),
        @Const(a::Float64), @Const(b::Float64), @Const(c_dt::Float64),
        @Const(max_nx::Int), @Const(max_ny::Int), @Const(max_nz::Int),
        @Const(n_fabs::Int), @Const(nn::Int),
    )
    g_id = Int(@index(Global, Linear))
    tot = nn * max_nx * max_ny * max_nz * n_fabs
    if g_id <= tot
        s = (g_id - 1) % nn + 1
        cell_lin = (g_id - 1) ÷ nn
        tx0, ty0, tz0, f = _decode_linear_cell(cell_lin, max_nx, max_ny, max_nz)
        @inbounds begin
            e = u1[f]
            vnx, vny, vnz = Int(e.valid_dims[1]), Int(e.valid_dims[2]), Int(e.valid_dims[3])
            if tx0 < vnx && ty0 < vny && tz0 < vnz
                i = Int(e.valid_lo[1]) + tx0
                j = Int(e.valid_lo[2]) + ty0
                k = Int(e.valid_lo[3]) + tz0
                e.arr[i, j, k, s] = a * u0_1[f].arr[i, j, k, s] + b * e.arr[i, j, k, s] + c_dt * r1[f].arr[i, j, k, s]
                u2[f].arr[i, j, k, s] = a * u0_2[f].arr[i, j, k, s] + b * u2[f].arr[i, j, k, s] + c_dt * r2[f].arr[i, j, k, s]
                u3[f].arr[i, j, k, s] = a * u0_3[f].arr[i, j, k, s] + b * u3[f].arr[i, j, k, s] + c_dt * r3[f].arr[i, j, k, s]
                u4[f].arr[i, j, k, s] = a * u0_4[f].arr[i, j, k, s] + b * u4[f].arr[i, j, k, s] + c_dt * r4[f].arr[i, j, k, s]
                u5[f].arr[i, j, k, s] = a * u0_5[f].arr[i, j, k, s] + b * u5[f].arr[i, j, k, s] + c_dt * r5[f].arr[i, j, k, s]
                u6[f].arr[i, j, k, s] = a * u0_6[f].arr[i, j, k, s] + b * u6[f].arr[i, j, k, s] + c_dt * r6[f].arr[i, j, k, s]
            end
        end
    end
end

@kernel function _stage_combine_em2_kernel!(
        @Const(u1), @Const(u0_1), @Const(r1),
        @Const(u2), @Const(u0_2), @Const(r2),
        @Const(a::Float64), @Const(b::Float64), @Const(c_dt::Float64),
        @Const(max_nx::Int), @Const(max_ny::Int), @Const(max_nz::Int),
        @Const(n_fabs::Int), @Const(nn::Int),
    )
    g_id = Int(@index(Global, Linear))
    tot = nn * max_nx * max_ny * max_nz * n_fabs
    if g_id <= tot
        s = (g_id - 1) % nn + 1
        cell_lin = (g_id - 1) ÷ nn
        tx0, ty0, tz0, f = _decode_linear_cell(cell_lin, max_nx, max_ny, max_nz)
        @inbounds begin
            e = u1[f]
            vnx, vny, vnz = Int(e.valid_dims[1]), Int(e.valid_dims[2]), Int(e.valid_dims[3])
            if tx0 < vnx && ty0 < vny && tz0 < vnz
                i = Int(e.valid_lo[1]) + tx0
                j = Int(e.valid_lo[2]) + ty0
                k = Int(e.valid_lo[3]) + tz0
                e.arr[i, j, k, s] = a * u0_1[f].arr[i, j, k, s] + b * e.arr[i, j, k, s] + c_dt * r1[f].arr[i, j, k, s]
                u2[f].arr[i, j, k, s] = a * u0_2[f].arr[i, j, k, s] + b * u2[f].arr[i, j, k, s] + c_dt * r2[f].arr[i, j, k, s]
            end
        end
    end
end

@kernel function _stage_combine_sp_kernel!(
        C, @Const(C0), @Const(R), @Const(af::FT), @Const(bf::FT), @Const(cf::FT), @Const(n::Int),
    ) where {FT}
    idx = Int(@index(Global, Linear))
    if idx <= n
        @inbounds C[idx] = muladd(cf, R[idx], muladd(bf, C[idx], af * C0[idx]))
    end
end

function LH._gpu_stage_combine!(
        grid::LH.HermiteGrid{ND}, sim::LH.AbstractPlasmaSimulation,
        a::Float64, b::Float64, c_dt::Float64,
    )::Nothing where {ND}
    flds = sim.fields
    backend = _ensure_grid_backend(grid, flds.Ex)
    d_ex = _get_desc(flds.Ex)
    n_fabs = d_ex.n_fabs
    n_fabs == 0 && return nothing
    mx, my, mz = Int(d_ex.max_valid_dims[1]), Int(d_ex.max_valid_dims[2]), Int(d_ex.max_valid_dims[3])
    nn = flds.n_nodes
    tot = nn * mx * my * mz * n_fabs

    _with_ext_stream(; sync_on_exit = false) do
        if tot > 0
            _stage_combine_em6_kernel!(backend, 256)(
                d_ex.entries, _get_desc(flds.Ex0).entries, _get_desc(flds.rhs_Ex).entries,
                _get_desc(flds.Ey).entries, _get_desc(flds.Ey0).entries, _get_desc(flds.rhs_Ey).entries,
                _get_desc(flds.Ez).entries, _get_desc(flds.Ez0).entries, _get_desc(flds.rhs_Ez).entries,
                _get_desc(flds.Bx).entries, _get_desc(flds.Bx0).entries, _get_desc(flds.rhs_Bx).entries,
                _get_desc(flds.By).entries, _get_desc(flds.By0).entries, _get_desc(flds.rhs_By).entries,
                _get_desc(flds.Bz).entries, _get_desc(flds.Bz0).entries, _get_desc(flds.rhs_Bz).entries,
                a, b, c_dt, mx, my, mz, n_fabs, nn;
                ndrange = tot,
            )
            if sim.glm_ch > 0.0 || sim.glm_ce > 0.0
                _stage_combine_em2_kernel!(backend, 256)(
                    _get_desc(flds.psi_B).entries, _get_desc(flds.psi_B0).entries, _get_desc(flds.rhs_psi_B).entries,
                    _get_desc(flds.phi_E).entries, _get_desc(flds.phi_E0).entries, _get_desc(flds.rhs_phi_E).entries,
                    a, b, c_dt, mx, my, mz, n_fabs, nn;
                    ndrange = tot,
                )
            end
        end
        for st in sim.species_states, patch in st.patches
            C = patch.C
            n = length(C)
            n == 0 && continue
            FT = eltype(C)
            _stage_combine_sp_kernel!(backend, 256)(
                C, patch.C0, patch.rhs, FT(a), FT(b), FT(c_dt), n;
                ndrange = n,
            )
        end
    end
    return nothing
end

@inline _accum_gpu_em(acc::FT, k_es::Tuple{}, ws::Tuple{}, f::Int, i::Int, j::Int, k::Int, s::Int) where {FT} = acc
@inline function _accum_gpu_em(acc::FT, k_es::Tuple, ws::Tuple, f::Int, i::Int, j::Int, k::Int, s::Int) where {FT}
    @inbounds acc2 = muladd(ws[1], k_es[1][f].arr[i, j, k, s], acc)
    return _accum_gpu_em(acc2, Base.tail(k_es), Base.tail(ws), f, i, j, k, s)
end

@kernel function _set_em_stages_kernel!(
        @Const(u_e), @Const(u0_e), @Const(k_es::Tuple), @Const(ws::NTuple{M, FT}),
        @Const(max_nx::Int), @Const(max_ny::Int), @Const(max_nz::Int),
        @Const(n_fabs::Int), @Const(nn::Int),
    ) where {M, FT}
    g_id = Int(@index(Global, Linear))
    tot = nn * max_nx * max_ny * max_nz * n_fabs
    if g_id <= tot
        s = (g_id - 1) % nn + 1
        cell_lin = (g_id - 1) ÷ nn
        tx0, ty0, tz0, f = _decode_linear_cell(cell_lin, max_nx, max_ny, max_nz)
        @inbounds begin
            e = u_e[f]
            vnx, vny, vnz = Int(e.valid_dims[1]), Int(e.valid_dims[2]), Int(e.valid_dims[3])
            if tx0 < vnx && ty0 < vny && tz0 < vnz
                i = Int(e.valid_lo[1]) + tx0
                j = Int(e.valid_lo[2]) + ty0
                k = Int(e.valid_lo[3]) + tz0
                e.arr[i, j, k, s] = _accum_gpu_em(u0_e[f].arr[i, j, k, s], k_es, ws, f, i, j, k, s)
            end
        end
    end
end

@inline _accum_gpu_sp(acc::FT, ks::Tuple{}, ws::Tuple{}, idx::Int) where {FT} = acc
@inline function _accum_gpu_sp(acc::FT, ks::Tuple, ws::Tuple, idx::Int) where {FT}
    @inbounds acc2 = muladd(ws[1], ks[1][idx], acc)
    return _accum_gpu_sp(acc2, Base.tail(ks), Base.tail(ws), idx)
end

@kernel function _set_sp_stages_kernel!(
        C, @Const(C0), @Const(ks::Tuple), @Const(ws::NTuple{M, FT}), @Const(n::Int),
    ) where {M, FT}
    idx = Int(@index(Global, Linear))
    if idx <= n
        @inbounds C[idx] = _accum_gpu_sp(C0[idx], ks, ws, idx)
    end
end

function LH._gpu_set_from_stages!(
        grid::LH.HermiteGrid{ND}, sim::LH.AbstractPlasmaSimulation,
        dt::Float64, weights::Tuple, k_em_list::Tuple, k_sp_list::Tuple,
    )::Nothing where {ND}
    flds = sim.fields
    backend = _ensure_grid_backend(grid, flds.Ex)
    em = LH._em_tuple(flds)
    em0 = LH._em0_tuple(flds)
    d_em1 = _get_desc(em[1])
    n_fabs = d_em1.n_fabs
    mx, my, mz = Int(d_em1.max_valid_dims[1]), Int(d_em1.max_valid_dims[2]), Int(d_em1.max_valid_dims[3])
    nn = flds.n_nodes
    tot = nn * mx * my * mz * n_fabs
    M = length(weights)
    ws_f64 = ntuple(m -> weights[m] * dt, Val(M))
    FT_EM = AMReX.AMREX_REAL_TYPE
    ws_em = ntuple(m -> FT_EM(ws_f64[m]), Val(M))

    _with_ext_stream(; sync_on_exit = false) do
        if tot > 0
            for c in 1:6
                u_e = _get_desc(em[c]).entries
                u0_e = _get_desc(em0[c]).entries
                k_es = ntuple(m -> _get_desc(k_em_list[m][c]).entries, Val(M))
                _set_em_stages_kernel!(backend, 256)(
                    u_e, u0_e, k_es, ws_em, mx, my, mz, n_fabs, nn;
                    ndrange = tot,
                )
            end
        end
        if !isempty(k_sp_list)
            for (s, st) in enumerate(sim.species_states), (p, patch) in enumerate(st.patches)
                C = patch.C
                n = length(C)
                n == 0 && continue
                FT = eltype(C)
                ks = ntuple(m -> k_sp_list[m][s][p], Val(M))
                ws_ft = ntuple(m -> FT(ws_f64[m]), Val(M))
                _set_sp_stages_kernel!(backend, 256)(
                    C, patch.C0, ks, ws_ft, n;
                    ndrange = n,
                )
            end
        end
    end
    return nothing
end

function LH._gpu_set_glm_from_stages!(
        grid::LH.HermiteGrid{ND}, sim::LH.AbstractPlasmaSimulation,
        dt::Float64, weights::Tuple, k_glm_list::Tuple,
    )::Nothing where {ND}
    flds = sim.fields
    backend = _ensure_grid_backend(grid, flds.psi_B)
    glm = LH._glm_tuple(flds)
    glm0 = LH._glm0_tuple(flds)
    d1 = _get_desc(glm[1])
    n_fabs = d1.n_fabs
    n_fabs == 0 && return nothing
    mx, my, mz = Int(d1.max_valid_dims[1]), Int(d1.max_valid_dims[2]), Int(d1.max_valid_dims[3])
    nn = flds.n_nodes
    tot = nn * mx * my * mz * n_fabs
    tot == 0 && return nothing
    M = length(weights)
    FT_EM = AMReX.AMREX_REAL_TYPE
    ws_em = ntuple(m -> FT_EM(weights[m] * dt), Val(M))

    _with_ext_stream(; sync_on_exit = false) do
        for c in 1:2
            u_e = _get_desc(glm[c]).entries
            u0_e = _get_desc(glm0[c]).entries
            k_es = ntuple(m -> _get_desc(k_glm_list[m][c]).entries, Val(M))
            _set_em_stages_kernel!(backend, 256)(
                u_e, u0_e, k_es, ws_em, mx, my, mz, n_fabs, nn;
                ndrange = tot,
            )
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Adaptive Error Norms (BS32, RKF45)
# ---------------------------------------------------------------------------

@inline function _em_err4_contrib(
        u_e, u0_e, a1_e, a2_e, a3_e, a4_e,
        f::Int, i::Int, j::Int, k::Int, s::Int,
        dt_try::Float64, rtol::Float64, atol::Float64,
        e1::Float64, e2::Float64, e3::Float64, e4::Float64,
    )::Float64
    @inbounds begin
        err = dt_try * (
            e1 * a1_e[f].arr[i, j, k, s] + e2 * a2_e[f].arr[i, j, k, s] +
                e3 * a3_e[f].arr[i, j, k, s] + e4 * a4_e[f].arr[i, j, k, s]
        )
        sc = atol + rtol * max(abs(u0_e[f].arr[i, j, k, s]), abs(u_e[f].arr[i, j, k, s]))
        r = err / sc
        return r * r
    end
end

@kernel function _bs32_em_err_pass1_kernel!(
        out_buf,
        @Const(u1), @Const(u0_1), @Const(k1_1), @Const(k2_1), @Const(k3_1), @Const(k4_1),
        @Const(u2), @Const(u0_2), @Const(k1_2), @Const(k2_2), @Const(k3_2), @Const(k4_2),
        @Const(u3), @Const(u0_3), @Const(k1_3), @Const(k2_3), @Const(k3_3), @Const(k4_3),
        @Const(u4), @Const(u0_4), @Const(k1_4), @Const(k2_4), @Const(k3_4), @Const(k4_4),
        @Const(u5), @Const(u0_5), @Const(k1_5), @Const(k2_5), @Const(k3_5), @Const(k4_5),
        @Const(u6), @Const(u0_6), @Const(k1_6), @Const(k2_6), @Const(k3_6), @Const(k4_6),
        @Const(dt_try::Float64), @Const(rtol::Float64), @Const(atol::Float64),
        @Const(e1::Float64), @Const(e2::Float64), @Const(e3::Float64), @Const(e4::Float64),
        @Const(max_nx::Int), @Const(max_ny::Int), @Const(max_nz::Int),
        @Const(n_fabs::Int), @Const(nn::Int),
    )
    gid = Int(@index(Global, Linear))
    lid = Int(@index(Local, Linear))
    grpid = Int(@index(Group, Linear))
    tot = nn * max_nx * max_ny * max_nz * n_fabs
    stride = Int(@ndrange()[1])
    acc_e = 0.0
    acc_n = 0.0
    idx = gid
    @inbounds while idx <= tot
        s = (idx - 1) % nn + 1
        cell_lin = (idx - 1) ÷ nn
        tx0, ty0, tz0, f = _decode_linear_cell(cell_lin, max_nx, max_ny, max_nz)
        ef = u1[f]
        vnx, vny, vnz = Int(ef.valid_dims[1]), Int(ef.valid_dims[2]), Int(ef.valid_dims[3])
        if tx0 < vnx && ty0 < vny && tz0 < vnz
            i = Int(ef.valid_lo[1]) + tx0
            j = Int(ef.valid_lo[2]) + ty0
            k = Int(ef.valid_lo[3]) + tz0
            acc_e += _em_err4_contrib(u1, u0_1, k1_1, k2_1, k3_1, k4_1, f, i, j, k, s, dt_try, rtol, atol, e1, e2, e3, e4)
            acc_e += _em_err4_contrib(u2, u0_2, k1_2, k2_2, k3_2, k4_2, f, i, j, k, s, dt_try, rtol, atol, e1, e2, e3, e4)
            acc_e += _em_err4_contrib(u3, u0_3, k1_3, k2_3, k3_3, k4_3, f, i, j, k, s, dt_try, rtol, atol, e1, e2, e3, e4)
            acc_e += _em_err4_contrib(u4, u0_4, k1_4, k2_4, k3_4, k4_4, f, i, j, k, s, dt_try, rtol, atol, e1, e2, e3, e4)
            acc_e += _em_err4_contrib(u5, u0_5, k1_5, k2_5, k3_5, k4_5, f, i, j, k, s, dt_try, rtol, atol, e1, e2, e3, e4)
            acc_e += _em_err4_contrib(u6, u0_6, k1_6, k2_6, k3_6, k4_6, f, i, j, k, s, dt_try, rtol, atol, e1, e2, e3, e4)
            acc_n += 6.0
        end
        idx += stride
    end
    sdata = @localmem(Float64, (256, 2))
    @inbounds begin
        sdata[lid, 1] = acc_e
        sdata[lid, 2] = acc_n
    end
    @synchronize()
    half = 128
    while half >= 1
        if lid <= half
            @inbounds begin
                sdata[lid, 1] += sdata[lid + half, 1]
                sdata[lid, 2] += sdata[lid + half, 2]
            end
        end
        @synchronize()
        half >>= 1
    end
    if lid == 1
        base = (grpid - 1) * 2
        @inbounds begin
            out_buf[base + 1] = sdata[1, 1]
            out_buf[base + 2] = sdata[1, 2]
        end
    end
end

@kernel function _sp_err4_pass1_kernel!(
        out_buf, @Const(C), @Const(C0), @Const(s1), @Const(s2), @Const(s3), @Const(s4),
        @Const(n::Int), @Const(dt_try::Float64), @Const(rtol::Float64), @Const(atol::Float64),
        @Const(e1::Float64), @Const(e2::Float64), @Const(e3::Float64), @Const(e4::Float64),
    )
    gid = Int(@index(Global, Linear))
    lid = Int(@index(Local, Linear))
    grpid = Int(@index(Group, Linear))
    stride = Int(@ndrange()[1])
    acc = 0.0
    idx = gid
    @inbounds while idx <= n
        err = dt_try * (
            e1 * Float64(s1[idx]) + e2 * Float64(s2[idx]) +
                e3 * Float64(s3[idx]) + e4 * Float64(s4[idx])
        )
        sc = atol + rtol * max(abs(Float64(C0[idx])), abs(Float64(C[idx])))
        r = err / sc
        acc += r * r
        idx += stride
    end
    sdata = @localmem(Float64, 256)
    @inbounds sdata[lid] = acc
    @synchronize()
    half = 128
    while half >= 1
        if lid <= half
            @inbounds sdata[lid] += sdata[lid + half]
        end
        @synchronize()
        half >>= 1
    end
    if lid == 1
        @inbounds out_buf[grpid] = sdata[1]
    end
end

function LH._gpu_bs32_adaptive_error_norm(
        grid::LH.HermiteGrid{ND}, sim::LH.AbstractPlasmaSimulation,
        dt_try::Float64, rtol::Float64, atol::Float64,
        k1_em::Tuple, k2_em::Tuple, k3_em::Tuple,
        k1_sp::AbstractVector, k2_sp::AbstractVector, k3_sp::AbstractVector,
    )::Float64 where {ND}
    flds = sim.fields
    backend = _ensure_grid_backend(grid, flds.Ex)
    em = LH._em_tuple(flds); em0 = LH._em0_tuple(flds); rhs = LH._em_rhs_tuple(flds)
    d1 = _get_desc(em[1])
    n_fabs = d1.n_fabs
    mx, my, mz = Int(d1.max_valid_dims[1]), Int(d1.max_valid_dims[2]), Int(d1.max_valid_dims[3])
    nn = flds.n_nodes
    tot = nn * mx * my * mz * n_fabs
    e1, e2, e3, e4 = -5.0 / 72.0, 1.0 / 12.0, 1.0 / 9.0, -1.0 / 8.0
    sc = _get_red_scratch(backend)

    loc_err2 = 0.0
    loc_n = 0.0
    _with_ext_stream(; sync_on_exit = true) do
        if tot > 0
            ng = min(_RED_MAX_GROUPS, cld(tot, 256))
            _bs32_em_err_pass1_kernel!(backend, 256)(
                sc.d_buf,
                _get_desc(em[1]).entries, _get_desc(em0[1]).entries, _get_desc(k1_em[1]).entries, _get_desc(k2_em[1]).entries, _get_desc(k3_em[1]).entries, _get_desc(rhs[1]).entries,
                _get_desc(em[2]).entries, _get_desc(em0[2]).entries, _get_desc(k1_em[2]).entries, _get_desc(k2_em[2]).entries, _get_desc(k3_em[2]).entries, _get_desc(rhs[2]).entries,
                _get_desc(em[3]).entries, _get_desc(em0[3]).entries, _get_desc(k1_em[3]).entries, _get_desc(k2_em[3]).entries, _get_desc(k3_em[3]).entries, _get_desc(rhs[3]).entries,
                _get_desc(em[4]).entries, _get_desc(em0[4]).entries, _get_desc(k1_em[4]).entries, _get_desc(k2_em[4]).entries, _get_desc(k3_em[4]).entries, _get_desc(rhs[4]).entries,
                _get_desc(em[5]).entries, _get_desc(em0[5]).entries, _get_desc(k1_em[5]).entries, _get_desc(k2_em[5]).entries, _get_desc(k3_em[5]).entries, _get_desc(rhs[5]).entries,
                _get_desc(em[6]).entries, _get_desc(em0[6]).entries, _get_desc(k1_em[6]).entries, _get_desc(k2_em[6]).entries, _get_desc(k3_em[6]).entries, _get_desc(rhs[6]).entries,
                dt_try, rtol, atol, e1, e2, e3, e4, mx, my, mz, n_fabs, nn;
                ndrange = ng * 256,
            )
            res = _finish_sum_reduction!(backend, sc, ng, 2)
            loc_err2 += res[1]
            loc_n += res[2]
        end
        for (s, st) in enumerate(sim.species_states), (p, patch) in enumerate(st.patches)
            n = length(patch.C)
            n == 0 && continue
            ng = min(_RED_MAX_GROUPS, cld(n, 256))
            _sp_err4_pass1_kernel!(backend, 256)(
                sc.d_buf, patch.C, patch.C0, k1_sp[s][p], k2_sp[s][p], k3_sp[s][p], patch.rhs,
                n, dt_try, rtol, atol, e1, e2, e3, e4;
                ndrange = ng * 256,
            )
            loc_err2 += _finish_sum_reduction!(backend, sc, ng, 1)[1]
            loc_n += Float64(n)
        end
    end

    tot_err2 = Float64(AMReX.parallel_reduce_sum_real(loc_err2))
    tot_n = max(1.0, Float64(AMReX.parallel_reduce_sum_real(loc_n)))
    return sqrt(tot_err2 / tot_n)
end

@kernel function _em_err5_comp_pass1_kernel!(
        out_buf,
        @Const(u_e), @Const(u0_e),
        @Const(k1_e), @Const(k3_e), @Const(k4_e), @Const(k5_e), @Const(k6_e),
        @Const(dt_try::Float64), @Const(rtol::Float64), @Const(atol::Float64),
        @Const(e1::Float64), @Const(e3::Float64), @Const(e4::Float64), @Const(e5::Float64), @Const(e6::Float64),
        @Const(max_nx::Int), @Const(max_ny::Int), @Const(max_nz::Int),
        @Const(n_fabs::Int), @Const(nn::Int),
    )
    gid = Int(@index(Global, Linear))
    lid = Int(@index(Local, Linear))
    grpid = Int(@index(Group, Linear))
    tot = nn * max_nx * max_ny * max_nz * n_fabs
    stride = Int(@ndrange()[1])
    acc_e = 0.0
    acc_n = 0.0
    idx = gid
    @inbounds while idx <= tot
        s = (idx - 1) % nn + 1
        cell_lin = (idx - 1) ÷ nn
        tx0, ty0, tz0, f = _decode_linear_cell(cell_lin, max_nx, max_ny, max_nz)
        ef = u_e[f]
        vnx, vny, vnz = Int(ef.valid_dims[1]), Int(ef.valid_dims[2]), Int(ef.valid_dims[3])
        if tx0 < vnx && ty0 < vny && tz0 < vnz
            i = Int(ef.valid_lo[1]) + tx0
            j = Int(ef.valid_lo[2]) + ty0
            k = Int(ef.valid_lo[3]) + tz0
            err = dt_try * (
                e1 * k1_e[f].arr[i, j, k, s] + e3 * k3_e[f].arr[i, j, k, s] +
                    e4 * k4_e[f].arr[i, j, k, s] + e5 * k5_e[f].arr[i, j, k, s] +
                    e6 * k6_e[f].arr[i, j, k, s]
            )
            sc = atol + rtol * max(abs(u0_e[f].arr[i, j, k, s]), abs(ef.arr[i, j, k, s]))
            r = err / sc
            acc_e += r * r
            acc_n += 1.0
        end
        idx += stride
    end
    sdata = @localmem(Float64, (256, 2))
    @inbounds begin
        sdata[lid, 1] = acc_e
        sdata[lid, 2] = acc_n
    end
    @synchronize()
    half = 128
    while half >= 1
        if lid <= half
            @inbounds begin
                sdata[lid, 1] += sdata[lid + half, 1]
                sdata[lid, 2] += sdata[lid + half, 2]
            end
        end
        @synchronize()
        half >>= 1
    end
    if lid == 1
        base = (grpid - 1) * 2
        @inbounds begin
            out_buf[base + 1] = sdata[1, 1]
            out_buf[base + 2] = sdata[1, 2]
        end
    end
end

@kernel function _sp_err5_pass1_kernel!(
        out_buf, @Const(C), @Const(C0), @Const(s1), @Const(s3), @Const(s4), @Const(s5), @Const(s6),
        @Const(n::Int), @Const(dt_try::Float64), @Const(rtol::Float64), @Const(atol::Float64),
        @Const(e1::Float64), @Const(e3::Float64), @Const(e4::Float64), @Const(e5::Float64), @Const(e6::Float64),
    )
    gid = Int(@index(Global, Linear))
    lid = Int(@index(Local, Linear))
    grpid = Int(@index(Group, Linear))
    stride = Int(@ndrange()[1])
    acc = 0.0
    idx = gid
    @inbounds while idx <= n
        err = dt_try * (
            e1 * Float64(s1[idx]) + e3 * Float64(s3[idx]) +
                e4 * Float64(s4[idx]) + e5 * Float64(s5[idx]) + e6 * Float64(s6[idx])
        )
        sc = atol + rtol * max(abs(Float64(C0[idx])), abs(Float64(C[idx])))
        r = err / sc
        acc += r * r
        idx += stride
    end
    sdata = @localmem(Float64, 256)
    @inbounds sdata[lid] = acc
    @synchronize()
    half = 128
    while half >= 1
        if lid <= half
            @inbounds sdata[lid] += sdata[lid + half]
        end
        @synchronize()
        half >>= 1
    end
    if lid == 1
        @inbounds out_buf[grpid] = sdata[1]
    end
end

function LH._gpu_rkf45_error_norm(
        grid::LH.HermiteGrid{ND}, sim::LH.AbstractPlasmaSimulation,
        dt_try::Float64, rtol::Float64, atol::Float64,
        k1_em::Tuple, k3_em::Tuple, k4_em::Tuple, k5_em::Tuple, k6_em::Tuple,
        k1_sp::AbstractVector, k3_sp::AbstractVector, k4_sp::AbstractVector, k5_sp::AbstractVector, k6_sp::AbstractVector,
    )::Float64 where {ND}
    flds = sim.fields
    backend = _ensure_grid_backend(grid, flds.Ex)
    em = LH._em_tuple(flds); em0 = LH._em0_tuple(flds)
    d1 = _get_desc(em[1])
    n_fabs = d1.n_fabs
    mx, my, mz = Int(d1.max_valid_dims[1]), Int(d1.max_valid_dims[2]), Int(d1.max_valid_dims[3])
    nn = flds.n_nodes
    tot = nn * mx * my * mz * n_fabs
    e1, e3, e4, e5, e6 = 1.0 / 360.0, -128.0 / 4275.0, -2197.0 / 75240.0, 1.0 / 50.0, 2.0 / 55.0
    sc = _get_red_scratch(backend)

    loc_err2 = 0.0
    loc_n = 0.0
    _with_ext_stream(; sync_on_exit = true) do
        if tot > 0
            ng = min(_RED_MAX_GROUPS, cld(tot, 256))
            for c in 1:6
                _em_err5_comp_pass1_kernel!(backend, 256)(
                    sc.d_buf,
                    _get_desc(em[c]).entries, _get_desc(em0[c]).entries,
                    _get_desc(k1_em[c]).entries, _get_desc(k3_em[c]).entries,
                    _get_desc(k4_em[c]).entries, _get_desc(k5_em[c]).entries, _get_desc(k6_em[c]).entries,
                    dt_try, rtol, atol, e1, e3, e4, e5, e6, mx, my, mz, n_fabs, nn;
                    ndrange = ng * 256,
                )
                res = _finish_sum_reduction!(backend, sc, ng, 2)
                loc_err2 += res[1]
                loc_n += res[2]
            end
        end
        for (s, st) in enumerate(sim.species_states), (p, patch) in enumerate(st.patches)
            n = length(patch.C)
            n == 0 && continue
            ng = min(_RED_MAX_GROUPS, cld(n, 256))
            _sp_err5_pass1_kernel!(backend, 256)(
                sc.d_buf, patch.C, patch.C0,
                k1_sp[s][p], k3_sp[s][p], k4_sp[s][p], k5_sp[s][p], k6_sp[s][p],
                n, dt_try, rtol, atol, e1, e3, e4, e5, e6;
                ndrange = ng * 256,
            )
            loc_err2 += _finish_sum_reduction!(backend, sc, ng, 1)[1]
            loc_n += Float64(n)
        end
    end

    tot_err2 = Float64(AMReX.parallel_reduce_sum_real(loc_err2))
    tot_n = max(1.0, Float64(AMReX.parallel_reduce_sum_real(loc_n)))
    return sqrt(tot_err2 / tot_n)
end

# ---------------------------------------------------------------------------
# IMEX / Strang 1D Species Stage Combination Kernels
# ---------------------------------------------------------------------------

@kernel function _imex_diff_scale_kernel!(K, @Const(C), @Const(inv_ft::FT), @Const(n::Int)) where {FT}
    idx = Int(@index(Global, Linear))
    if idx <= n
        @inbounds K[idx] = (C[idx] - K[idx]) * inv_ft
    end
end

@kernel function _imex_add_save_kernel!(C, @Const(K), R, @Const(dt1g_ft::FT), @Const(n::Int)) where {FT}
    idx = Int(@index(Global, Linear))
    if idx <= n
        @inbounds begin
            c_rhs = C[idx] + dt1g_ft * K[idx]
            C[idx] = c_rhs
            R[idx] = c_rhs
        end
    end
end

@kernel function _imex_add2_kernel!(C, @Const(K1), @Const(K2), @Const(w1::FT), @Const(w2::FT), @Const(n::Int)) where {FT}
    idx = Int(@index(Global, Linear))
    if idx <= n
        @inbounds C[idx] += w1 * K1[idx] + w2 * K2[idx]
    end
end

@kernel function _strang_midpoint_kernel!(C, @Const(C0), @Const(n::Int))
    idx = Int(@index(Global, Linear))
    if idx <= n
        @inbounds C[idx] = 2 * C[idx] - C0[idx]
    end
end

@kernel function _strang_sdirk_kernel!(C, @Const(C0), @Const(f_ft::FT), @Const(n::Int)) where {FT}
    idx = Int(@index(Global, Linear))
    if idx <= n
        @inbounds C[idx] = C0[idx] + f_ft * (C[idx] - C0[idx])
    end
end

function LH._gpu_imex_diff_scale!(
        grid::LH.HermiteGrid, K::AbstractArray{FT}, C::AbstractArray{FT}, inv_ft::Float64,
    )::Nothing where {FT <: AbstractFloat}
    n = length(C)
    n == 0 && return nothing
    backend = KA.get_backend(C)
    _with_ext_stream(; sync_on_exit = false) do
        _imex_diff_scale_kernel!(backend, 256)(K, C, FT(inv_ft), n; ndrange = n)
    end
    return nothing
end

function LH._gpu_imex_add_save!(
        grid::LH.HermiteGrid, C::AbstractArray{FT}, K::AbstractArray{FT}, R::AbstractArray{FT}, dt1g_ft::Float64,
    )::Nothing where {FT <: AbstractFloat}
    n = length(C)
    n == 0 && return nothing
    backend = KA.get_backend(C)
    _with_ext_stream(; sync_on_exit = false) do
        _imex_add_save_kernel!(backend, 256)(C, K, R, FT(dt1g_ft), n; ndrange = n)
    end
    return nothing
end

function LH._gpu_imex_add2!(
        grid::LH.HermiteGrid, C::AbstractArray{FT}, K1::AbstractArray{FT}, K2::AbstractArray{FT}, w1::Float64, w2::Float64,
    )::Nothing where {FT <: AbstractFloat}
    n = length(C)
    n == 0 && return nothing
    backend = KA.get_backend(C)
    _with_ext_stream(; sync_on_exit = false) do
        _imex_add2_kernel!(backend, 256)(C, K1, K2, FT(w1), FT(w2), n; ndrange = n)
    end
    return nothing
end

function LH._gpu_strang_midpoint_update!(
        grid::LH.HermiteGrid, C::AbstractArray{FT}, C0::AbstractArray{FT},
    )::Nothing where {FT <: AbstractFloat}
    n = length(C)
    n == 0 && return nothing
    backend = KA.get_backend(C)
    _with_ext_stream(; sync_on_exit = false) do
        _strang_midpoint_kernel!(backend, 256)(C, C0, n; ndrange = n)
    end
    return nothing
end

function LH._gpu_strang_sdirk_update!(
        grid::LH.HermiteGrid, C::AbstractArray{FT}, C0::AbstractArray{FT}, f_ft::Float64,
    )::Nothing where {FT <: AbstractFloat}
    n = length(C)
    n == 0 && return nothing
    backend = KA.get_backend(C)
    _with_ext_stream(; sync_on_exit = false) do
        _strang_sdirk_kernel!(backend, 256)(C, C0, FT(f_ft), n; ndrange = n)
    end
    return nothing
end
