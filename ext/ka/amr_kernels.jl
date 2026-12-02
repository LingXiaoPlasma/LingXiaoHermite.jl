# CUDA/KA kernels for high-order GLL DG AMR mortars (prolongation & L² restriction),
# MultiFab & species level transfers, coarse-fine boundary traces, GPU error-tagging masks,
# temporal blending, and composite multi-level diagnostics.

@kernel function _fill_valid_const_kernel!(
        @Const(mf_e), @Const(val::Float64),
        @Const(max_nx::Int), @Const(max_ny::Int), @Const(max_nz::Int), @Const(n_fabs::Int),
    )
    gid = Int(@index(Global, Linear))
    tot = max_nx * max_ny * max_nz * n_fabs
    if gid <= tot
        tx0, ty0, tz0, f = _decode_linear_cell(gid - 1, max_nx, max_ny, max_nz)
        @inbounds begin
            ef = mf_e[f]
            vnx, vny, vnz = Int(ef.valid_dims[1]), Int(ef.valid_dims[2]), Int(ef.valid_dims[3])
            if tx0 < vnx && ty0 < vny && tz0 < vnz
                i = Int(ef.valid_lo[1]) + tx0
                j = Int(ef.valid_lo[2]) + ty0
                k = Int(ef.valid_lo[3]) + tz0
                ef.arr[i, j, k, 1] = val
            end
        end
    end
end

function LH._gpu_fill_valid_const!(
        grid::LH.HermiteGrid, mf::AMReX.JlMultiFab, val::Float64,
    )::Nothing
    backend = _ensure_grid_backend(grid, mf)
    d_mf = _get_desc(mf)
    d_mf.n_fabs == 0 && return nothing
    mx, my, mz = Int(d_mf.max_valid_dims[1]), Int(d_mf.max_valid_dims[2]), Int(d_mf.max_valid_dims[3])
    tot = mx * my * mz * d_mf.n_fabs
    tot == 0 && return nothing
    _with_ext_stream(; sync_on_exit = false) do
        _fill_valid_const_kernel!(backend, 256)(
            d_mf.entries, val, mx, my, mz, d_mf.n_fabs;
            ndrange = tot,
        )
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Tensor-Product Prolongation & L² Conservative Restriction Helpers
# ---------------------------------------------------------------------------

@inline function _prolongate_node_from_arr4(
        carr, ic::Int, jc::Int, kc::Int, off::Int,
        s_f::Int, cx::Int, cy::Int, cz::Int,
        PL::SMatrix{P, P, Float64}, PR::SMatrix{P, P, Float64},
        ::Val{1}, ::Val{P},
    )::Float64 where {P}
    ix = s_f
    acc = 0.0
    @inbounds for jx in 1:P
        wx = cx == 0 ? PL[ix, jx] : PR[ix, jx]
        acc += wx * carr[ic, jc, kc, off + jx]
    end
    return acc
end

@inline function _prolongate_node_from_arr4(
        carr, ic::Int, jc::Int, kc::Int, off::Int,
        s_f::Int, cx::Int, cy::Int, cz::Int,
        PL::SMatrix{P, P, Float64}, PR::SMatrix{P, P, Float64},
        ::Val{2}, ::Val{P},
    )::Float64 where {P}
    ix = (s_f - 1) % P + 1
    iy = (s_f - 1) ÷ P + 1
    acc = 0.0
    @inbounds for jy in 1:P
        wy = cy == 0 ? PL[iy, jy] : PR[iy, jy]
        row = 0.0
        for jx in 1:P
            wx = cx == 0 ? PL[ix, jx] : PR[ix, jx]
            row += wx * carr[ic, jc, kc, off + node_index_2d(jx, jy, P)]
        end
        acc += wy * row
    end
    return acc
end

@inline function _prolongate_node_from_arr4(
        carr, ic::Int, jc::Int, kc::Int, off::Int,
        s_f::Int, cx::Int, cy::Int, cz::Int,
        PL::SMatrix{P, P, Float64}, PR::SMatrix{P, P, Float64},
        ::Val{3}, ::Val{P},
    )::Float64 where {P}
    ix = (s_f - 1) % P + 1
    t = (s_f - 1) ÷ P
    iy = t % P + 1
    iz = t ÷ P + 1
    acc = 0.0
    @inbounds for jz in 1:P
        wz = cz == 0 ? PL[iz, jz] : PR[iz, jz]
        acc_y = 0.0
        for jy in 1:P
            wy = cy == 0 ? PL[iy, jy] : PR[iy, jy]
            acc_x = 0.0
            for jx in 1:P
                wx = cx == 0 ? PL[ix, jx] : PR[ix, jx]
                acc_x += wx * carr[ic, jc, kc, off + node_index_3d(jx, jy, jz, P)]
            end
            acc_y += wy * acc_x
        end
        acc += wz * acc_y
    end
    return acc
end

@inline function _restrict_node_from_arr4(
        farr, ic::Int, jc::Int, kc::Int, off::Int,
        s_c::Int,
        RL::SMatrix{P, P, Float64}, RR::SMatrix{P, P, Float64},
        ::Val{1}, ::Val{P},
    )::Float64 where {P}
    jx = s_c
    if0 = 2 * ic
    acc = 0.0
    @inbounds for cx in 0:1, ix in 1:P
        wx = cx == 0 ? RL[jx, ix] : RR[jx, ix]
        acc += wx * farr[if0 + cx, jc, kc, off + ix]
    end
    return acc
end

@inline function _restrict_node_from_arr4(
        farr, ic::Int, jc::Int, kc::Int, off::Int,
        s_c::Int,
        RL::SMatrix{P, P, Float64}, RR::SMatrix{P, P, Float64},
        ::Val{2}, ::Val{P},
    )::Float64 where {P}
    jx = (s_c - 1) % P + 1
    jy = (s_c - 1) ÷ P + 1
    if0 = 2 * ic
    jf0 = 2 * jc
    acc = 0.0
    @inbounds for cy in 0:1, iy in 1:P
        wy = cy == 0 ? RL[jy, iy] : RR[jy, iy]
        acc_x = 0.0
        for cx in 0:1, ix in 1:P
            wx = cx == 0 ? RL[jx, ix] : RR[jx, ix]
            acc_x += wx * farr[if0 + cx, jf0 + cy, kc, off + node_index_2d(ix, iy, P)]
        end
        acc += wy * acc_x
    end
    return acc
end

@inline function _restrict_node_from_arr4(
        farr, ic::Int, jc::Int, kc::Int, off::Int,
        s_c::Int,
        RL::SMatrix{P, P, Float64}, RR::SMatrix{P, P, Float64},
        ::Val{3}, ::Val{P},
    )::Float64 where {P}
    jx = (s_c - 1) % P + 1
    t = (s_c - 1) ÷ P
    jy = t % P + 1
    jz = t ÷ P + 1
    if0 = 2 * ic
    jf0 = 2 * jc
    kf0 = 2 * kc
    acc = 0.0
    @inbounds for cz in 0:1, iz in 1:P
        wz = cz == 0 ? RL[jz, iz] : RR[jz, iz]
        acc_y = 0.0
        for cy in 0:1, iy in 1:P
            wy = cy == 0 ? RL[jy, iy] : RR[jy, iy]
            acc_x = 0.0
            for cx in 0:1, ix in 1:P
                wx = cx == 0 ? RL[jx, ix] : RR[jx, ix]
                acc_x += wx * farr[if0 + cx, jf0 + cy, kf0 + cz, off + node_index_3d(ix, iy, iz, P)]
            end
            acc_y += wy * acc_x
        end
        acc += wz * acc_y
    end
    return acc
end

# ---------------------------------------------------------------------------
# MultiFab Level Prolongation, Restriction & Masked Copy
# ---------------------------------------------------------------------------

@kernel function _prolongate_multifab_kernel!(
        @Const(f_e), @Const(c_e),
        @Const(PL::SMatrix{P, P, Float64}), @Const(PR::SMatrix{P, P, Float64}),
        @Const(n_fields::Int), @Const(nn::Int),
        @Const(max_nx::Int), @Const(max_ny::Int), @Const(max_nz::Int), @Const(n_fabs::Int),
        ::Val{ND}, ::Val{P},
    ) where {ND, P}
    gid = Int(@index(Global, Linear))
    nc = n_fields * nn
    tot = nc * max_nx * max_ny * max_nz * n_fabs
    if gid <= tot
        comp = (gid - 1) % nc + 1
        cell_lin = (gid - 1) ÷ nc
        tx0, ty0, tz0, f = _decode_linear_cell(cell_lin, max_nx, max_ny, max_nz)
        @inbounds begin
            ef = f_e[f]
            vnx, vny, vnz = Int(ef.valid_dims[1]), Int(ef.valid_dims[2]), Int(ef.valid_dims[3])
            if tx0 < vnx && ty0 < vny && tz0 < vnz
                fi = Int(ef.valid_lo[1]) + tx0
                fj = Int(ef.valid_lo[2]) + ty0
                fk = Int(ef.valid_lo[3]) + tz0
                fld = (comp - 1) ÷ nn + 1
                s_f = (comp - 1) % nn + 1
                off = (fld - 1) * nn
                ic = fld_div(fi, 2)
                cx = fi - 2 * ic
                jc = ND >= 2 ? fld_div(fj, 2) : fj
                cy = ND >= 2 ? fj - 2 * jc : 0
                kc = ND == 3 ? fld_div(fk, 2) : fk
                cz = ND == 3 ? fk - 2 * kc : 0
                ef.arr[fi, fj, fk, comp] = _prolongate_node_from_arr4(
                    c_e[f].arr, ic, jc, kc, off, s_f, cx, cy, cz, PL, PR, Val(ND), Val(P),
                )
            end
        end
    end
end

@inline fld_div(a::Int, b::Int)::Int = Base.fld(a, b)

function LH._gpu_prolongate_multifab!(
        grid_f::LH.HermiteGrid{ND},
        mf_f::AMReX.JlMultiFab,
        mf_c_stage::AMReX.JlMultiFab,
        n_fields::Int,
        mortar::GLLMortar{P},
    )::Nothing where {ND, P}
    backend = _ensure_grid_backend(grid_f, mf_f)
    d_f = _get_desc(mf_f)
    d_f.n_fabs == 0 && return nothing
    d_c = _get_desc(mf_c_stage)
    mx, my, mz = Int(d_f.max_valid_dims[1]), Int(d_f.max_valid_dims[2]), Int(d_f.max_valid_dims[3])
    nn = P^ND
    tot = n_fields * nn * mx * my * mz * d_f.n_fabs
    tot == 0 && return nothing
    _with_ext_stream(; sync_on_exit = false) do
        _prolongate_multifab_kernel!(backend, 256)(
            d_f.entries, d_c.entries, mortar.P_left, mortar.P_right,
            n_fields, nn, mx, my, mz, d_f.n_fabs, Val(ND), Val(P);
            ndrange = tot,
        )
    end
    return nothing
end

@kernel function _restrict_multifab_kernel!(
        @Const(c_e), @Const(f_e),
        @Const(RL::SMatrix{P, P, Float64}), @Const(RR::SMatrix{P, P, Float64}),
        @Const(n_fields::Int), @Const(nn::Int),
        @Const(max_nx::Int), @Const(max_ny::Int), @Const(max_nz::Int), @Const(n_fabs::Int),
        ::Val{ND}, ::Val{P},
    ) where {ND, P}
    gid = Int(@index(Global, Linear))
    nc = n_fields * nn
    tot = nc * max_nx * max_ny * max_nz * n_fabs
    if gid <= tot
        comp = (gid - 1) % nc + 1
        cell_lin = (gid - 1) ÷ nc
        tx0, ty0, tz0, f = _decode_linear_cell(cell_lin, max_nx, max_ny, max_nz)
        @inbounds begin
            ec = c_e[f]
            vnx, vny, vnz = Int(ec.valid_dims[1]), Int(ec.valid_dims[2]), Int(ec.valid_dims[3])
            if tx0 < vnx && ty0 < vny && tz0 < vnz
                ic = Int(ec.valid_lo[1]) + tx0
                jc = Int(ec.valid_lo[2]) + ty0
                kc = Int(ec.valid_lo[3]) + tz0
                fld = (comp - 1) ÷ nn + 1
                s_c = (comp - 1) % nn + 1
                off = (fld - 1) * nn
                ec.arr[ic, jc, kc, comp] = _restrict_node_from_arr4(
                    f_e[f].arr, ic, jc, kc, off, s_c, RL, RR, Val(ND), Val(P),
                )
            end
        end
    end
end

function LH._gpu_restrict_multifab!(
        grid_f::LH.HermiteGrid{ND},
        mf_c_fine::AMReX.JlMultiFab,
        mf_f::AMReX.JlMultiFab,
        n_fields::Int,
        mortar::GLLMortar{P},
    )::Nothing where {ND, P}
    backend = _ensure_grid_backend(grid_f, mf_c_fine)
    d_c = _get_desc(mf_c_fine)
    d_c.n_fabs == 0 && return nothing
    d_f = _get_desc(mf_f)
    mx, my, mz = Int(d_c.max_valid_dims[1]), Int(d_c.max_valid_dims[2]), Int(d_c.max_valid_dims[3])
    nn = P^ND
    tot = n_fields * nn * mx * my * mz * d_c.n_fabs
    tot == 0 && return nothing
    _with_ext_stream(; sync_on_exit = false) do
        _restrict_multifab_kernel!(backend, 256)(
            d_c.entries, d_f.entries, mortar.R_left, mortar.R_right,
            n_fields, nn, mx, my, mz, d_c.n_fabs, Val(ND), Val(P);
            ndrange = tot,
        )
    end
    return nothing
end

@kernel function _masked_copy_multifab_kernel!(
        @Const(dst_e), @Const(src_e), @Const(mask_e),
        @Const(nc_comp::Int),
        @Const(max_nx::Int), @Const(max_ny::Int), @Const(max_nz::Int), @Const(n_fabs::Int),
    )
    gid = Int(@index(Global, Linear))
    tot = nc_comp * max_nx * max_ny * max_nz * n_fabs
    if gid <= tot
        c = (gid - 1) % nc_comp + 1
        cell_lin = (gid - 1) ÷ nc_comp
        tx0, ty0, tz0, f = _decode_linear_cell(cell_lin, max_nx, max_ny, max_nz)
        @inbounds begin
            ed = dst_e[f]
            vnx, vny, vnz = Int(ed.valid_dims[1]), Int(ed.valid_dims[2]), Int(ed.valid_dims[3])
            if tx0 < vnx && ty0 < vny && tz0 < vnz
                i = Int(ed.valid_lo[1]) + tx0
                j = Int(ed.valid_lo[2]) + ty0
                k = Int(ed.valid_lo[3]) + tz0
                if mask_e[f].arr[i, j, k, 1] != 0
                    ed.arr[i, j, k, c] = src_e[f].arr[i, j, k, c]
                end
            end
        end
    end
end

function LH._gpu_masked_copy_multifab!(
        grid_c::LH.HermiteGrid,
        mf_c::AMReX.JlMultiFab,
        mf_c_recv::AMReX.JlMultiFab,
        mask_c::AMReX.JliMultiFab,
        nc_comp::Int,
    )::Nothing
    backend = _ensure_grid_backend(grid_c, mf_c)
    d_d = _get_desc(mf_c)
    d_d.n_fabs == 0 && return nothing
    d_s = _get_desc(mf_c_recv)
    d_m = _get_desc(mask_c)
    mx, my, mz = Int(d_d.max_valid_dims[1]), Int(d_d.max_valid_dims[2]), Int(d_d.max_valid_dims[3])
    tot = nc_comp * mx * my * mz * d_d.n_fabs
    tot == 0 && return nothing
    _with_ext_stream(; sync_on_exit = false) do
        _masked_copy_multifab_kernel!(backend, 256)(
            d_d.entries, d_s.entries, d_m.entries, nc_comp, mx, my, mz, d_d.n_fabs;
            ndrange = tot,
        )
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Coarse-Fine EM Packing & Ghost Prolongation
# ---------------------------------------------------------------------------

@kernel function _pack_single_em_fld_kernel!(
        @Const(dst_e), @Const(src_e), @Const(off::Int), @Const(nn::Int),
        @Const(max_nx::Int), @Const(max_ny::Int), @Const(max_nz::Int), @Const(n_fabs::Int),
    )
    gid = Int(@index(Global, Linear))
    tot = nn * max_nx * max_ny * max_nz * n_fabs
    if gid <= tot
        s = (gid - 1) % nn + 1
        cell_lin = (gid - 1) ÷ nn
        tx0, ty0, tz0, f = _decode_linear_cell(cell_lin, max_nx, max_ny, max_nz)
        @inbounds begin
            ed = dst_e[f]
            vnx, vny, vnz = Int(ed.valid_dims[1]), Int(ed.valid_dims[2]), Int(ed.valid_dims[3])
            if tx0 < vnx && ty0 < vny && tz0 < vnz
                i = Int(ed.valid_lo[1]) + tx0
                j = Int(ed.valid_lo[2]) + ty0
                k = Int(ed.valid_lo[3]) + tz0
                ed.arr[i, j, k, off + s] = src_e[f].arr[i, j, k, s]
            end
        end
    end
end

function LH._gpu_pack_em_mfs!(
        grid_c::LH.HermiteGrid{ND},
        mf_c_src::AMReX.JlMultiFab,
        mfs_c::Tuple,
        nn::Int,
    )::Nothing where {ND}
    backend = _ensure_grid_backend(grid_c, mf_c_src)
    d_dst = _get_desc(mf_c_src)
    d_dst.n_fabs == 0 && return nothing
    mx, my, mz = Int(d_dst.max_valid_dims[1]), Int(d_dst.max_valid_dims[2]), Int(d_dst.max_valid_dims[3])
    tot = nn * mx * my * mz * d_dst.n_fabs
    tot == 0 && return nothing
    _with_ext_stream(; sync_on_exit = false) do
        for fld in eachindex(mfs_c)
            d_src = _get_desc(mfs_c[fld])
            _pack_single_em_fld_kernel!(backend, 256)(
                d_dst.entries, d_src.entries, (fld - 1) * nn, nn, mx, my, mz, d_dst.n_fabs;
                ndrange = tot,
            )
        end
    end
    return nothing
end

@inline function _is_active_cf_ghost_dev(
        cov_arr, ig::Int, jg::Int, kg::Int,
        dx_lo::Int, dx_hi::Int, dy_lo::Int, dy_hi::Int, dz_lo::Int, dz_hi::Int,
        per::NTuple{3, Bool}, ::Val{ND},
    )::Bool where {ND}
    @inbounds cov_arr[ig, jg, kg, 1] >= 0.5 && return false
    (!per[1] && (ig < dx_lo || ig > dx_hi)) && return false
    (ND >= 2 && !per[2] && (jg < dy_lo || jg > dy_hi)) && return false
    (ND == 3 && !per[3] && (kg < dz_lo || kg > dz_hi)) && return false
    return true
end

@kernel function _fill_cf_em_single_fld_kernel!(
        @Const(dst_e), @Const(cov_e), @Const(carr_e),
        @Const(off::Int), @Const(nn::Int),
        @Const(PL::SMatrix{P, P, Float64}), @Const(PR::SMatrix{P, P, Float64}),
        @Const(dx_lo::Int), @Const(dx_hi::Int),
        @Const(dy_lo::Int), @Const(dy_hi::Int),
        @Const(dz_lo::Int), @Const(dz_hi::Int),
        @Const(per::NTuple{3, Bool}),
        @Const(max_nx::Int), @Const(max_ny::Int), @Const(max_nz::Int), @Const(n_fabs::Int),
        ::Val{ND}, ::Val{P},
    ) where {ND, P}
    gid = Int(@index(Global, Linear))
    tot = nn * max_nx * max_ny * max_nz * n_fabs
    if gid <= tot
        s = (gid - 1) % nn + 1
        cell_lin = (gid - 1) ÷ nn
        tx0, ty0, tz0, f = _decode_linear_cell(cell_lin, max_nx, max_ny, max_nz)
        @inbounds begin
            ef = cov_e[f]
            vnx, vny, vnz = Int(ef.valid_dims[1]), Int(ef.valid_dims[2]), Int(ef.valid_dims[3])
            if tx0 < vnx && ty0 < vny && tz0 < vnz
                vlo1 = Int(ef.valid_lo[1]); vhi1 = vlo1 + vnx - 1
                vlo2 = Int(ef.valid_lo[2]); vhi2 = vlo2 + vny - 1
                vlo3 = Int(ef.valid_lo[3]); vhi3 = vlo3 + vnz - 1
                i = vlo1 + tx0
                j = vlo2 + ty0
                k = vlo3 + tz0
                cov_arr = ef.arr
                carr = carr_e[f].arr
                dst = dst_e[f].arr

                if i == vlo1 && _is_active_cf_ghost_dev(cov_arr, vlo1 - 1, j, k, dx_lo, dx_hi, dy_lo, dy_hi, dz_lo, dz_hi, per, Val(ND))
                    ig = vlo1 - 1
                    ic = fld_div(ig, 2); cx = ig - 2 * ic
                    jc = ND >= 2 ? fld_div(j, 2) : j; cy = ND >= 2 ? j - 2 * jc : 0
                    kc = ND == 3 ? fld_div(k, 2) : k; cz = ND == 3 ? k - 2 * kc : 0
                    dst[ig, j, k, s] = _prolongate_node_from_arr4(carr, ic, jc, kc, off, s, cx, cy, cz, PL, PR, Val(ND), Val(P))
                end
                if i == vhi1 && _is_active_cf_ghost_dev(cov_arr, vhi1 + 1, j, k, dx_lo, dx_hi, dy_lo, dy_hi, dz_lo, dz_hi, per, Val(ND))
                    ig = vhi1 + 1
                    ic = fld_div(ig, 2); cx = ig - 2 * ic
                    jc = ND >= 2 ? fld_div(j, 2) : j; cy = ND >= 2 ? j - 2 * jc : 0
                    kc = ND == 3 ? fld_div(k, 2) : k; cz = ND == 3 ? k - 2 * kc : 0
                    dst[ig, j, k, s] = _prolongate_node_from_arr4(carr, ic, jc, kc, off, s, cx, cy, cz, PL, PR, Val(ND), Val(P))
                end
                if ND >= 2
                    if j == vlo2 && _is_active_cf_ghost_dev(cov_arr, i, vlo2 - 1, k, dx_lo, dx_hi, dy_lo, dy_hi, dz_lo, dz_hi, per, Val(ND))
                        jg = vlo2 - 1
                        ic = fld_div(i, 2); cx = i - 2 * ic
                        jc = fld_div(jg, 2); cy = jg - 2 * jc
                        kc = ND == 3 ? fld_div(k, 2) : k; cz = ND == 3 ? k - 2 * kc : 0
                        dst[i, jg, k, s] = _prolongate_node_from_arr4(carr, ic, jc, kc, off, s, cx, cy, cz, PL, PR, Val(ND), Val(P))
                    end
                    if j == vhi2 && _is_active_cf_ghost_dev(cov_arr, i, vhi2 + 1, k, dx_lo, dx_hi, dy_lo, dy_hi, dz_lo, dz_hi, per, Val(ND))
                        jg = vhi2 + 1
                        ic = fld_div(i, 2); cx = i - 2 * ic
                        jc = fld_div(jg, 2); cy = jg - 2 * jc
                        kc = ND == 3 ? fld_div(k, 2) : k; cz = ND == 3 ? k - 2 * kc : 0
                        dst[i, jg, k, s] = _prolongate_node_from_arr4(carr, ic, jc, kc, off, s, cx, cy, cz, PL, PR, Val(ND), Val(P))
                    end
                end
                if ND == 3
                    if k == vlo3 && _is_active_cf_ghost_dev(cov_arr, i, j, vlo3 - 1, dx_lo, dx_hi, dy_lo, dy_hi, dz_lo, dz_hi, per, Val(ND))
                        kg = vlo3 - 1
                        ic = fld_div(i, 2); cx = i - 2 * ic
                        jc = fld_div(j, 2); cy = j - 2 * jc
                        kc = fld_div(kg, 2); cz = kg - 2 * kc
                        dst[i, j, kg, s] = _prolongate_node_from_arr4(carr, ic, jc, kc, off, s, cx, cy, cz, PL, PR, Val(3), Val(P))
                    end
                    if k == vhi3 && _is_active_cf_ghost_dev(cov_arr, i, j, vhi3 + 1, dx_lo, dx_hi, dy_lo, dy_hi, dz_lo, dz_hi, per, Val(ND))
                        kg = vhi3 + 1
                        ic = fld_div(i, 2); cx = i - 2 * ic
                        jc = fld_div(j, 2); cy = j - 2 * jc
                        kc = fld_div(kg, 2); cz = kg - 2 * kc
                        dst[i, j, kg, s] = _prolongate_node_from_arr4(carr, ic, jc, kc, off, s, cx, cy, cz, PL, PR, Val(3), Val(P))
                    end
                end
            end
        end
    end
end

function LH._gpu_fill_cf_em_ghosts!(
        grid_f::LH.HermiteGrid{ND},
        mfs_f::Tuple,
        cov_f::AMReX.JlMultiFab,
        mf_c_stage::AMReX.JlMultiFab,
        mortar::GLLMortar{P},
    )::Nothing where {ND, P}
    backend = _ensure_grid_backend(grid_f, cov_f)
    d_cov = _get_desc(cov_f)
    d_cov.n_fabs == 0 && return nothing
    d_c = _get_desc(mf_c_stage)
    mx, my, mz = Int(d_cov.max_valid_dims[1]), Int(d_cov.max_valid_dims[2]), Int(d_cov.max_valid_dims[3])
    nn = P^ND
    tot = nn * mx * my * mz * d_cov.n_fabs
    tot == 0 && return nothing
    dom_f = grid_f.dom_bounds

    _with_ext_stream(; sync_on_exit = false) do
        for fld in eachindex(mfs_f)
            d_f = _get_desc(mfs_f[fld])
            _fill_cf_em_single_fld_kernel!(backend, 256)(
                d_f.entries, d_cov.entries, d_c.entries,
                (fld - 1) * nn, nn, mortar.P_left, mortar.P_right,
                first(dom_f[1]), last(dom_f[1]),
                first(dom_f[2]), last(dom_f[2]),
                first(dom_f[3]), last(dom_f[3]),
                grid_f.is_periodic, mx, my, mz, d_cov.n_fabs,
                Val(ND), Val(P);
                ndrange = tot,
            )
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Species Level Prolongation, Restriction, Chunk Pack/Unpack & C-F Traces
# ---------------------------------------------------------------------------

@kernel function _pack_species_patch_chunk_kernel!(
        @Const(dst_e), @Const(fab_idx::Int), @Const(C),
        @Const(nh_stride::Int), @Const(c0::Int), @Const(nc::Int), @Const(nn::Int),
        @Const(rx_lo::Int), @Const(ry_lo::Int), @Const(rz_lo::Int),
        @Const(nx::Int), @Const(ny::Int), @Const(nz::Int),
    )
    tid = Int(@index(Global, Linear))
    tot = nc * nn * nx * ny * nz
    if tid <= tot
        h_loc = (tid - 1) % nc + 1
        rem1 = (tid - 1) ÷ nc
        s = rem1 % nn + 1
        cell_lin = rem1 ÷ nn
        ix = cell_lin % nx + 1
        rem2 = cell_lin ÷ nx
        jy = rem2 % ny + 1
        kz = rem2 ÷ ny + 1
        comp = (h_loc - 1) * nn + s
        c_idx = (c0 + h_loc - 1) + nh_stride * ((s - 1) + nn * cell_lin)
        @inbounds dst_e[fab_idx].arr[rx_lo + ix - 1, ry_lo + jy - 1, rz_lo + kz - 1, comp] = Float64(C[c_idx])
    end
end

@kernel function _unpack_species_patch_chunk_kernel!(
        C, @Const(src_e), @Const(mask_e), @Const(fab_idx::Int),
        @Const(nh_stride::Int), @Const(c0::Int), @Const(nc::Int), @Const(nn::Int),
        @Const(rx_lo::Int), @Const(ry_lo::Int), @Const(rz_lo::Int),
        @Const(nx::Int), @Const(ny::Int), @Const(nz::Int),
        ::Type{FT},
    ) where {FT}
    tid = Int(@index(Global, Linear))
    tot = nc * nn * nx * ny * nz
    if tid <= tot
        h_loc = (tid - 1) % nc + 1
        rem1 = (tid - 1) ÷ nc
        s = rem1 % nn + 1
        cell_lin = rem1 ÷ nn
        ix = cell_lin % nx + 1
        rem2 = cell_lin ÷ nx
        jy = rem2 % ny + 1
        kz = rem2 ÷ ny + 1
        ic = rx_lo + ix - 1; jc = ry_lo + jy - 1; kc = rz_lo + kz - 1
        write_ok = true
        if mask_e !== nothing
            write_ok = @inbounds(mask_e[fab_idx].arr[ic, jc, kc, 1]) != 0
        end
        if write_ok
            comp = (h_loc - 1) * nn + s
            c_idx = (c0 + h_loc - 1) + nh_stride * ((s - 1) + nn * cell_lin)
            @inbounds C[c_idx] = FT(src_e[fab_idx].arr[ic, jc, kc, comp])
        end
    end
end

function LH._gpu_pack_species_chunk!(
        grid::LH.HermiteGrid{ND}, mf::AMReX.JlMultiFab, state::LH.AbstractSpeciesState{ND, FT},
        c0::Int, nc::Int, nn::Int,
    )::Nothing where {ND, FT <: AbstractFloat}
    backend = _ensure_grid_backend(grid, mf)
    d_mf = _get_desc(mf)
    d_mf.n_fabs == 0 && return nothing
    gid_map = _gid_to_fab_map(mf)
    nh_stride = state isa LH.SpeciesState ? LH.n_hermite(state.species) : state.table.n_modes
    _with_ext_stream(; sync_on_exit = false) do
        for patch in state.patches
            nx, ny, nz = length(patch.rx), length(patch.ry), length(patch.rz)
            tot = nc * nn * nx * ny * nz
            tot == 0 && continue
            fab_idx = gid_map[patch.grid_idx]
            _pack_species_patch_chunk_kernel!(backend, 256)(
                d_mf.entries, fab_idx, patch.C, nh_stride, c0, nc, nn,
                first(patch.rx), first(patch.ry), first(patch.rz), nx, ny, nz;
                ndrange = tot,
            )
        end
    end
    return nothing
end

function LH._gpu_unpack_species_chunk!(
        grid::LH.HermiteGrid{ND}, state::LH.AbstractSpeciesState{ND, FT}, mf::AMReX.JlMultiFab,
        c0::Int, nc::Int, nn::Int, mask::Union{Nothing, AMReX.JliMultiFab},
    )::Nothing where {ND, FT <: AbstractFloat}
    backend = _ensure_grid_backend(grid, mf)
    d_mf = _get_desc(mf)
    d_mf.n_fabs == 0 && return nothing
    d_mask = mask !== nothing ? _get_desc(mask).entries : nothing
    gid_map = _gid_to_fab_map(mf)
    nh_stride = state isa LH.SpeciesState ? LH.n_hermite(state.species) : state.table.n_modes
    _with_ext_stream(; sync_on_exit = false) do
        for patch in state.patches
            nx, ny, nz = length(patch.rx), length(patch.ry), length(patch.rz)
            tot = nc * nn * nx * ny * nz
            tot == 0 && continue
            fab_idx = gid_map[patch.grid_idx]
            _unpack_species_patch_chunk_kernel!(backend, 256)(
                patch.C, d_mf.entries, d_mask, fab_idx, nh_stride, c0, nc, nn,
                first(patch.rx), first(patch.ry), first(patch.rz), nx, ny, nz, FT;
                ndrange = tot,
            )
        end
    end
    return nothing
end

function LH._gpu_pack_species_snap_chunk!(
        grid::LH.HermiteGrid{ND}, mf::AMReX.JlMultiFab, patches::AbstractVector,
        patch_map::Dict{Int, Int}, nh::Int, c0::Int, nc::Int, nn::Int,
    )::Nothing where {ND}
    backend = _ensure_grid_backend(grid, mf)
    d_mf = _get_desc(mf)
    raw = AMReX._collect_raw_fab_batch(mf)
    isempty(raw) && return nothing
    _with_ext_stream(; sync_on_exit = false) do
        for (fab_idx, e) in enumerate(raw)
            p_old = patches[patch_map[Int(e.gid)]]
            nx, ny, nz = length(p_old.rx), length(p_old.ry), length(p_old.rz)
            tot = nc * nn * nx * ny * nz
            tot == 0 && continue
            _pack_species_patch_chunk_kernel!(backend, 256)(
                d_mf.entries, fab_idx, p_old.C, nh, c0, nc, nn,
                first(p_old.rx), first(p_old.ry), first(p_old.rz), nx, ny, nz;
                ndrange = tot,
            )
        end
    end
    return nothing
end

@kernel function _prolongate_species_patch_chunk_kernel!(
        C_f, @Const(carr_e), @Const(fab_idx::Int),
        @Const(nh::Int), @Const(c0::Int), @Const(nc::Int), @Const(nn::Int),
        @Const(rx_lo::Int), @Const(ry_lo::Int), @Const(rz_lo::Int),
        @Const(nx::Int), @Const(ny::Int), @Const(nz::Int),
        @Const(PL::SMatrix{P, P, Float64}), @Const(PR::SMatrix{P, P, Float64}),
        ::Val{ND}, ::Val{P}, ::Type{FT},
    ) where {ND, P, FT}
    tid = Int(@index(Global, Linear))
    tot = nc * nn * nx * ny * nz
    if tid <= tot
        h_loc = (tid - 1) % nc + 1
        rem1 = (tid - 1) ÷ nc
        s_f = rem1 % nn + 1
        cell_lin = rem1 ÷ nn
        ix = cell_lin % nx + 1
        rem2 = cell_lin ÷ nx
        jy = rem2 % ny + 1
        kz = rem2 ÷ ny + 1
        fi = rx_lo + ix - 1; fj = ry_lo + jy - 1; fk = rz_lo + kz - 1
        ic = fld_div(fi, 2); cx = fi - 2 * ic
        jc = ND >= 2 ? fld_div(fj, 2) : fj; cy = ND >= 2 ? fj - 2 * jc : 0
        kc = ND == 3 ? fld_div(fk, 2) : fk; cz = ND == 3 ? fk - 2 * kc : 0
        val = _prolongate_node_from_arr4(
            @inbounds(carr_e[fab_idx].arr), ic, jc, kc, (h_loc - 1) * nn,
            s_f, cx, cy, cz, PL, PR, Val(ND), Val(P),
        )
        c_idx = (c0 + h_loc - 1) + nh * ((s_f - 1) + nn * cell_lin)
        @inbounds C_f[c_idx] = FT(val)
    end
end

function LH._gpu_prolongate_species_level!(
        grid_f::LH.HermiteGrid{ND}, grid_c::LH.HermiteGrid{ND},
        state_f::LH.AbstractSpeciesState{ND, FT}, state_c::LH.AbstractSpeciesState{ND, FT},
        mortar::GLLMortar{P},
    )::Nothing where {ND, FT <: AbstractFloat, P}
    backend = _ensure_grid_backend(grid_f, state_f.trace_mf)
    nh = LH.n_hermite(state_c.species)
    nh == LH.n_hermite(state_f.species) ||
        throw(ArgumentError("Cross-level Hermite mode count mismatch ($nh vs $(LH.n_hermite(state_f.species)))"))
    ch = min(nh, state_c.chunk_h, state_f.chunk_h)
    rr = LH._amr_ref_ratio(Val(ND))
    nn = P^ND

    cba = AMReX.box_array(grid_c.amr, Int32(grid_c.coupling_level))
    cdm = AMReX.dmap(grid_c.amr, Int32(grid_c.coupling_level))
    fba = AMReX.box_array(grid_f.amr, Int32(grid_f.coupling_level))
    fdm = AMReX.dmap(grid_f.amr, Int32(grid_f.coupling_level))
    geom_c = AMReX.geometry(grid_c.amr, Int32(grid_c.coupling_level))
    cba_on_f = AMReX.coarsen(fba, rr)

    mf_c_src = AMReX.MultiFab(cba, cdm, ch * nn, 0)
    mf_c_stage = AMReX.MultiFab(cba_on_f, fdm, ch * nn, 0)
    d_stage = _get_desc(mf_c_stage)
    gid_map_f = _gid_to_fab_map(mf_c_stage)

    _with_ext_stream(; sync_on_exit = false) do
        c0 = 1
        while c0 <= nh
            nc = min(ch, nh - c0 + 1)
            LH._gpu_pack_species_chunk!(grid_c, mf_c_src, state_c, c0, nc, nn)
            AMReX.parallel_copy!(mf_c_stage, mf_c_src, geom_c; scomp = 0, dcomp = 0, ncomp = nc * nn, snghost = 0, dnghost = 0)
            for patch_f in state_f.patches
                nx, ny, nz = length(patch_f.rx), length(patch_f.ry), length(patch_f.rz)
                tot = nc * nn * nx * ny * nz
                tot == 0 && continue
                fab_idx = gid_map_f[patch_f.grid_idx]
                _prolongate_species_patch_chunk_kernel!(backend, 256)(
                    patch_f.C, d_stage.entries, fab_idx, nh, c0, nc, nn,
                    first(patch_f.rx), first(patch_f.ry), first(patch_f.rz), nx, ny, nz,
                    mortar.P_left, mortar.P_right, Val(ND), Val(P), FT;
                    ndrange = tot,
                )
            end
            c0 += nc
        end
    end
    return nothing
end

@inline function _restrict_species_node_val(
        C_f, nh::Int, nn::Int, nx_f::Int, ny_f::Int,
        ix0_f::Int, jy0_f::Int, kz0_f::Int,
        ic::Int, jc::Int, kc::Int, h_abs::Int, s_c::Int,
        RL::SMatrix{P, P, Float64}, RR::SMatrix{P, P, Float64},
        ::Val{1}, ::Val{P},
    )::Float64 where {P}
    jx = s_c
    if0 = 2 * ic
    ix_base = if0 - ix0_f
    acc = 0.0
    @inbounds for cx in 0:1, ix in 1:P
        wx = cx == 0 ? RL[jx, ix] : RR[jx, ix]
        cell_f = (ix_base + cx) - 1
        c_idx = h_abs + nh * ((ix - 1) + nn * cell_f)
        acc += wx * Float64(C_f[c_idx])
    end
    return acc
end

@inline function _restrict_species_node_val(
        C_f, nh::Int, nn::Int, nx_f::Int, ny_f::Int,
        ix0_f::Int, jy0_f::Int, kz0_f::Int,
        ic::Int, jc::Int, kc::Int, h_abs::Int, s_c::Int,
        RL::SMatrix{P, P, Float64}, RR::SMatrix{P, P, Float64},
        ::Val{2}, ::Val{P},
    )::Float64 where {P}
    jx = (s_c - 1) % P + 1
    jy = (s_c - 1) ÷ P + 1
    ix_base = 2 * ic - ix0_f
    jy_base = 2 * jc - jy0_f
    acc = 0.0
    @inbounds for cy in 0:1, iy in 1:P
        wy = cy == 0 ? RL[jy, iy] : RR[jy, iy]
        jy_f = jy_base + cy
        acc_x = 0.0
        for cx in 0:1, ix in 1:P
            wx = cx == 0 ? RL[jx, ix] : RR[jx, ix]
            ix_f = ix_base + cx
            cell_f = (ix_f - 1) + nx_f * (jy_f - 1)
            s_f = node_index_2d(ix, iy, P)
            c_idx = h_abs + nh * ((s_f - 1) + nn * cell_f)
            acc_x += wx * Float64(C_f[c_idx])
        end
        acc += wy * acc_x
    end
    return acc
end

@inline function _restrict_species_node_val(
        C_f, nh::Int, nn::Int, nx_f::Int, ny_f::Int,
        ix0_f::Int, jy0_f::Int, kz0_f::Int,
        ic::Int, jc::Int, kc::Int, h_abs::Int, s_c::Int,
        RL::SMatrix{P, P, Float64}, RR::SMatrix{P, P, Float64},
        ::Val{3}, ::Val{P},
    )::Float64 where {P}
    jx = (s_c - 1) % P + 1
    t = (s_c - 1) ÷ P
    jy = t % P + 1
    jz = t ÷ P + 1
    ix_base = 2 * ic - ix0_f
    jy_base = 2 * jc - jy0_f
    kz_base = 2 * kc - kz0_f
    acc = 0.0
    @inbounds for cz in 0:1, iz in 1:P
        wz = cz == 0 ? RL[jz, iz] : RR[jz, iz]
        kz_f = kz_base + cz
        acc_y = 0.0
        for cy in 0:1, iy in 1:P
            wy = cy == 0 ? RL[jy, iy] : RR[jy, iy]
            jy_f = jy_base + cy
            acc_x = 0.0
            for cx in 0:1, ix in 1:P
                wx = cx == 0 ? RL[jx, ix] : RR[jx, ix]
                ix_f = ix_base + cx
                cell_f = (ix_f - 1) + nx_f * ((jy_f - 1) + ny_f * (kz_f - 1))
                s_f = node_index_3d(ix, iy, iz, P)
                c_idx = h_abs + nh * ((s_f - 1) + nn * cell_f)
                acc_x += wx * Float64(C_f[c_idx])
            end
            acc_y += wy * acc_x
        end
        acc += wz * acc_y
    end
    return acc
end

@kernel function _restrict_species_patch_chunk_kernel!(
        @Const(c_fine_e), @Const(fab_idx::Int), @Const(C_f),
        @Const(nh::Int), @Const(c0::Int), @Const(nc::Int), @Const(nn::Int),
        @Const(nx_f::Int), @Const(ny_f::Int),
        @Const(ix0_f::Int), @Const(jy0_f::Int), @Const(kz0_f::Int),
        @Const(RL::SMatrix{P, P, Float64}), @Const(RR::SMatrix{P, P, Float64}),
        ::Val{ND}, ::Val{P},
    ) where {ND, P}
    tid = Int(@index(Global, Linear))
    @inbounds ef = c_fine_e[fab_idx]
    nx_c, ny_c, nz_c = Int(ef.valid_dims[1]), Int(ef.valid_dims[2]), Int(ef.valid_dims[3])
    tot = nc * nn * nx_c * ny_c * nz_c
    if tid <= tot
        h_loc = (tid - 1) % nc + 1
        rem1 = (tid - 1) ÷ nc
        s_c = rem1 % nn + 1
        cell_lin = rem1 ÷ nn
        ix_c = cell_lin % nx_c
        rem2 = cell_lin ÷ nx_c
        jy_c = rem2 % ny_c
        kz_c = rem2 ÷ ny_c
        ic = Int(ef.valid_lo[1]) + ix_c
        jc = Int(ef.valid_lo[2]) + jy_c
        kc = Int(ef.valid_lo[3]) + kz_c
        val = _restrict_species_node_val(
            C_f, nh, nn, nx_f, ny_f, ix0_f, jy0_f, kz0_f,
            ic, jc, kc, c0 + h_loc - 1, s_c, RL, RR, Val(ND), Val(P),
        )
        comp = (h_loc - 1) * nn + s_c
        @inbounds ef.arr[ic, jc, kc, comp] = val
    end
end

function LH._gpu_average_down_species_level!(
        grid_c::LH.HermiteGrid{ND}, grid_f::LH.HermiteGrid{ND},
        state_c::LH.AbstractSpeciesState{ND, FT}, state_f::LH.AbstractSpeciesState{ND, FT},
        mask_c::AMReX.JliMultiFab, mortar::GLLMortar{P},
    )::Nothing where {ND, FT <: AbstractFloat, P}
    backend = _ensure_grid_backend(grid_f, state_f.trace_mf)
    nh = LH.n_hermite(state_c.species)
    nh == LH.n_hermite(state_f.species) ||
        throw(ArgumentError("Cross-level Hermite mode count mismatch ($nh vs $(LH.n_hermite(state_f.species)))"))
    ch = min(nh, state_c.chunk_h, state_f.chunk_h)
    rr = LH._amr_ref_ratio(Val(ND))
    nn = P^ND

    cba = AMReX.box_array(grid_c.amr, Int32(grid_c.coupling_level))
    cdm = AMReX.dmap(grid_c.amr, Int32(grid_c.coupling_level))
    fba = AMReX.box_array(grid_f.amr, Int32(grid_f.coupling_level))
    fdm = AMReX.dmap(grid_f.amr, Int32(grid_f.coupling_level))
    geom_c = AMReX.geometry(grid_c.amr, Int32(grid_c.coupling_level))
    cba_on_f = AMReX.coarsen(fba, rr)

    mf_c_fine = AMReX.MultiFab(cba_on_f, fdm, ch * nn, 0)
    mf_c_recv = AMReX.MultiFab(cba, cdm, ch * nn, 0)
    d_fine = _get_desc(mf_c_fine)
    raw_fine = AMReX._collect_raw_fab_batch(mf_c_fine)

    _with_ext_stream(; sync_on_exit = false) do
        c0 = 1
        while c0 <= nh
            nc = min(ch, nh - c0 + 1)
            for (fab_idx, ef) in enumerate(raw_fine)
                patch_f = state_f.patches[state_f.patch_map[Int(ef.gid)]]
                tot = nc * nn * Int(ef.valid_nx) * Int(ef.valid_ny) * Int(ef.valid_nz)
                tot == 0 && continue
                _restrict_species_patch_chunk_kernel!(backend, 256)(
                    d_fine.entries, fab_idx, patch_f.C, nh, c0, nc, nn,
                    length(patch_f.rx), length(patch_f.ry),
                    first(patch_f.rx) - 1, first(patch_f.ry) - 1, first(patch_f.rz) - 1,
                    mortar.R_left, mortar.R_right, Val(ND), Val(P);
                    ndrange = tot,
                )
            end
            AMReX.parallel_copy!(mf_c_recv, mf_c_fine, geom_c; scomp = 0, dcomp = 0, ncomp = nc * nn, snghost = 0, dnghost = 0)
            LH._gpu_unpack_species_chunk!(grid_c, state_c, mf_c_recv, c0, nc, nn, mask_c)
            c0 += nc
        end
    end
    return nothing
end

function LH._gpu_fill_cf_domain_trace!(
        grid_f::LH.HermiteGrid{ND},
        state_f::LH.AbstractSpeciesState{ND, FT},
        ax::Int,
        bc_type::Symbol,
    )::Nothing where {ND, FT <: AbstractFloat}
    backend = _ensure_grid_backend(grid_f, state_f.trace_mf)
    P = grid_f.P
    nf = ND == 1 ? 1 : P^(ND - 1)
    drx, dry, drz = grid_f.dom_bounds
    alo = ax == 1 ? first(drx) : (ax == 2 ? first(dry) : first(drz))
    ahi = ax == 1 ? last(drx) : (ax == 2 ? last(dry) : last(drz))
    is_ref = (bc_type === :reflect || bc_type === :perfect_conductor)

    _with_ext_stream(; sync_on_exit = false) do
        if state_f isa LH.SpeciesState
            Mx, My, Mz = state_f.species.M
            nh = Mx * My * Mz
            for patch in state_f.patches
                rx, ry, rz = patch.rx, patch.ry, patch.rz
                nx, ny, nz = length(rx), length(ry), length(rz)
                n1 = ax == 1 ? ny : nx
                n2 = ax == 3 ? ny : nz
                tot = nh * nf * n1 * n2
                tot == 0 && continue
                r_ax = ax == 1 ? rx : (ax == 2 ? ry : rz)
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
        else
            sp_c = _get_sparse_species_gpu_cache(backend, state_f)
            nh = state_f.table.n_modes
            for patch in state_f.patches
                rx, ry, rz = patch.rx, patch.ry, patch.rz
                nx, ny, nz = length(rx), length(ry), length(rz)
                n1 = ax == 1 ? ny : nx
                n2 = ax == 3 ? ny : nz
                tot = nh * nf * n1 * n2
                tot == 0 && continue
                r_ax = ax == 1 ? rx : (ax == 2 ? ry : rz)
                n_ax = ax == 1 ? nx : (ax == 2 ? ny : nz)
                lo_nbr = ax == 1 ? patch.x_lo_nbr : (ax == 2 ? patch.y_lo_nbr : patch.z_lo_nbr)
                hi_nbr = ax == 1 ? patch.x_hi_nbr : (ax == 2 ? patch.y_hi_nbr : patch.z_hi_nbr)
                if first(r_ax) == alo
                    _fill_domain_trace_sparse_kernel!(backend, 256)(
                        lo_nbr, patch.C, sp_c.modes, 1, ax, 1, P, nf, nh, nx, ny, nz, is_ref, Val(ND), FT;
                        ndrange = tot,
                    )
                end
                if last(r_ax) == ahi
                    _fill_domain_trace_sparse_kernel!(backend, 256)(
                        hi_nbr, patch.C, sp_c.modes, n_ax, ax, P, P, nf, nh, nx, ny, nz, is_ref, Val(ND), FT;
                        ndrange = tot,
                    )
                end
            end
        end
    end
    return nothing
end

@kernel function _fill_cf_species_patch_chunk_kernel!(
        xlo_n, xhi_n, ylo_n, yhi_n, zlo_n, zhi_n,
        @Const(cov_e), @Const(carr_e), @Const(fab_idx::Int),
        @Const(nh::Int), @Const(c0::Int), @Const(nc::Int), @Const(nn::Int), @Const(nf::Int),
        @Const(PL::SMatrix{P, P, Float64}), @Const(PR::SMatrix{P, P, Float64}),
        @Const(dx_lo::Int), @Const(dx_hi::Int),
        @Const(dy_lo::Int), @Const(dy_hi::Int),
        @Const(dz_lo::Int), @Const(dz_hi::Int),
        @Const(per::NTuple{3, Bool}),
        @Const(rx_lo::Int), @Const(ry_lo::Int), @Const(rz_lo::Int),
        @Const(nx::Int), @Const(ny::Int), @Const(nz::Int),
        ::Val{ND}, ::Val{P}, ::Type{FT},
    ) where {ND, P, FT}
    tid = Int(@index(Global, Linear))
    # X faces
    tot_x = nc * nf * ny * nz
    if tid <= tot_x
        h_loc = (tid - 1) % nc + 1
        rem1 = (tid - 1) ÷ nc
        f = rem1 % nf + 1
        rem2 = rem1 ÷ nf
        jy = rem2 % ny + 1
        kz = rem2 ÷ ny + 1
        jg = ry_lo + jy - 1; kg = rz_lo + kz - 1
        ig_lo = rx_lo - 1; ig_hi = rx_lo + nx
        cov_arr = @inbounds cov_e[fab_idx].arr
        carr = @inbounds carr_e[fab_idx].arr
        off = (h_loc - 1) * nn
        nbr_off = ((f - 1) + nf * ((jy - 1) + ny * (kz - 1))) * nh + c0 + h_loc - 1
        if _is_active_cf_ghost_dev(cov_arr, ig_lo, jg, kg, dx_lo, dx_hi, dy_lo, dy_hi, dz_lo, dz_hi, per, Val(ND))
            sp = _face_to_vol_node_gpu(1, P, f, P, Val(ND))
            ic = fld_div(ig_lo, 2); cx = ig_lo - 2 * ic
            jc = ND >= 2 ? fld_div(jg, 2) : jg; cy = ND >= 2 ? jg - 2 * jc : 0
            kc = ND == 3 ? fld_div(kg, 2) : kg; cz = ND == 3 ? kg - 2 * kc : 0
            val = _prolongate_node_from_arr4(carr, ic, jc, kc, off, sp, cx, cy, cz, PL, PR, Val(ND), Val(P))
            @inbounds xlo_n[nbr_off] = FT(val)
        end
        if _is_active_cf_ghost_dev(cov_arr, ig_hi, jg, kg, dx_lo, dx_hi, dy_lo, dy_hi, dz_lo, dz_hi, per, Val(ND))
            sp = _face_to_vol_node_gpu(1, 1, f, P, Val(ND))
            ic = fld_div(ig_hi, 2); cx = ig_hi - 2 * ic
            jc = ND >= 2 ? fld_div(jg, 2) : jg; cy = ND >= 2 ? jg - 2 * jc : 0
            kc = ND == 3 ? fld_div(kg, 2) : kg; cz = ND == 3 ? kg - 2 * kc : 0
            val = _prolongate_node_from_arr4(carr, ic, jc, kc, off, sp, cx, cy, cz, PL, PR, Val(ND), Val(P))
            @inbounds xhi_n[nbr_off] = FT(val)
        end
    end
    # Y faces
    if ND >= 2 && ylo_n !== nothing && yhi_n !== nothing
        tot_y = nc * nf * nx * nz
        if tid <= tot_y
            h_loc = (tid - 1) % nc + 1
            rem1 = (tid - 1) ÷ nc
            f = rem1 % nf + 1
            rem2 = rem1 ÷ nf
            ix = rem2 % nx + 1
            kz = rem2 ÷ nx + 1
            ig = rx_lo + ix - 1; kg = rz_lo + kz - 1
            jg_lo = ry_lo - 1; jg_hi = ry_lo + ny
            cov_arr = @inbounds cov_e[fab_idx].arr
            carr = @inbounds carr_e[fab_idx].arr
            off = (h_loc - 1) * nn
            nbr_off = ((f - 1) + nf * ((ix - 1) + nx * (kz - 1))) * nh + c0 + h_loc - 1
            if _is_active_cf_ghost_dev(cov_arr, ig, jg_lo, kg, dx_lo, dx_hi, dy_lo, dy_hi, dz_lo, dz_hi, per, Val(ND))
                sp = _face_to_vol_node_gpu(2, P, f, P, Val(ND))
                ic = fld_div(ig, 2); cx = ig - 2 * ic
                jc = fld_div(jg_lo, 2); cy = jg_lo - 2 * jc
                kc = ND == 3 ? fld_div(kg, 2) : kg; cz = ND == 3 ? kg - 2 * kc : 0
                val = _prolongate_node_from_arr4(carr, ic, jc, kc, off, sp, cx, cy, cz, PL, PR, Val(ND), Val(P))
                @inbounds ylo_n[nbr_off] = FT(val)
            end
            if _is_active_cf_ghost_dev(cov_arr, ig, jg_hi, kg, dx_lo, dx_hi, dy_lo, dy_hi, dz_lo, dz_hi, per, Val(ND))
                sp = _face_to_vol_node_gpu(2, 1, f, P, Val(ND))
                ic = fld_div(ig, 2); cx = ig - 2 * ic
                jc = fld_div(jg_hi, 2); cy = jg_hi - 2 * jc
                kc = ND == 3 ? fld_div(kg, 2) : kg; cz = ND == 3 ? kg - 2 * kc : 0
                val = _prolongate_node_from_arr4(carr, ic, jc, kc, off, sp, cx, cy, cz, PL, PR, Val(ND), Val(P))
                @inbounds yhi_n[nbr_off] = FT(val)
            end
        end
    end
    # Z faces
    if ND == 3 && zlo_n !== nothing && zhi_n !== nothing
        tot_z = nc * nf * nx * ny
        if tid <= tot_z
            h_loc = (tid - 1) % nc + 1
            rem1 = (tid - 1) ÷ nc
            f = rem1 % nf + 1
            rem2 = rem1 ÷ nf
            ix = rem2 % nx + 1
            jy = rem2 ÷ nx + 1
            ig = rx_lo + ix - 1; jg = ry_lo + jy - 1
            kg_lo = rz_lo - 1; kg_hi = rz_lo + nz
            cov_arr = @inbounds cov_e[fab_idx].arr
            carr = @inbounds carr_e[fab_idx].arr
            off = (h_loc - 1) * nn
            nbr_off = ((f - 1) + nf * ((ix - 1) + nx * (jy - 1))) * nh + c0 + h_loc - 1
            if _is_active_cf_ghost_dev(cov_arr, ig, jg, kg_lo, dx_lo, dx_hi, dy_lo, dy_hi, dz_lo, dz_hi, per, Val(3))
                sp = _face_to_vol_node_gpu(3, P, f, P, Val(3))
                ic = fld_div(ig, 2); cx = ig - 2 * ic
                jc = fld_div(jg, 2); cy = jg - 2 * jc
                kc = fld_div(kg_lo, 2); cz = kg_lo - 2 * kc
                val = _prolongate_node_from_arr4(carr, ic, jc, kc, off, sp, cx, cy, cz, PL, PR, Val(3), Val(P))
                @inbounds zlo_n[nbr_off] = FT(val)
            end
            if _is_active_cf_ghost_dev(cov_arr, ig, jg, kg_hi, dx_lo, dx_hi, dy_lo, dy_hi, dz_lo, dz_hi, per, Val(3))
                sp = _face_to_vol_node_gpu(3, 1, f, P, Val(3))
                ic = fld_div(ig, 2); cx = ig - 2 * ic
                jc = fld_div(jg, 2); cy = jg - 2 * jc
                kc = fld_div(kg_hi, 2); cz = kg_hi - 2 * kc
                val = _prolongate_node_from_arr4(carr, ic, jc, kc, off, sp, cx, cy, cz, PL, PR, Val(3), Val(P))
                @inbounds zhi_n[nbr_off] = FT(val)
            end
        end
    end
end

function LH._gpu_fill_cf_species_traces!(
        grid_f::LH.HermiteGrid{ND}, grid_c::LH.HermiteGrid{ND},
        state_f::LH.AbstractSpeciesState{ND, FT}, state_c::LH.AbstractSpeciesState{ND, FT},
        cov_f::AMReX.JlMultiFab, mortar::GLLMortar{P},
    )::Nothing where {ND, FT <: AbstractFloat, P}
    backend = _ensure_grid_backend(grid_f, cov_f)
    nh = LH.n_hermite(state_c.species)
    nh == LH.n_hermite(state_f.species) ||
        throw(ArgumentError("Cross-level Hermite mode count mismatch ($nh vs $(LH.n_hermite(state_f.species)))"))
    ch = min(nh, state_c.chunk_h, state_f.chunk_h)
    rr = LH._amr_ref_ratio(Val(ND))
    ng1 = LH._amr_ng1(Val(ND))
    nn = P^ND
    nf = ND == 1 ? 1 : P^(ND - 1)
    dom_f = grid_f.dom_bounds
    per = grid_f.is_periodic

    cba = AMReX.box_array(grid_c.amr, Int32(grid_c.coupling_level))
    cdm = AMReX.dmap(grid_c.amr, Int32(grid_c.coupling_level))
    fba = AMReX.box_array(grid_f.amr, Int32(grid_f.coupling_level))
    fdm = AMReX.dmap(grid_f.amr, Int32(grid_f.coupling_level))
    geom_c = AMReX.geometry(grid_c.amr, Int32(grid_c.coupling_level))
    cba_grown = AMReX.grow(AMReX.coarsen(fba, rr), ng1)

    mf_c_src = AMReX.MultiFab(cba, cdm, ch * nn, 0)
    mf_c_stage = AMReX.MultiFab(cba_grown, fdm, ch * nn, 0)
    d_cov = _get_desc(cov_f)
    d_stage = _get_desc(mf_c_stage)
    gid_map_f = _gid_to_fab_map(cov_f)

    _with_ext_stream(; sync_on_exit = false) do
        c0 = 1
        while c0 <= nh
            nc = min(ch, nh - c0 + 1)
            LH._gpu_pack_species_chunk!(grid_c, mf_c_src, state_c, c0, nc, nn)
            AMReX.parallel_copy!(mf_c_stage, mf_c_src, geom_c; scomp = 0, dcomp = 0, ncomp = nc * nn, snghost = 0, dnghost = 0)
            for patch in state_f.patches
                nx, ny, nz = length(patch.rx), length(patch.ry), length(patch.rz)
                tot_max = max(
                    nc * nf * ny * nz,
                    ND >= 2 ? nc * nf * nx * nz : 0,
                    ND == 3 ? nc * nf * nx * ny : 0,
                )
                tot_max == 0 && continue
                fab_idx = gid_map_f[patch.grid_idx]
                yln = ND >= 2 ? patch.y_lo_nbr : nothing
                yhn = ND >= 2 ? patch.y_hi_nbr : nothing
                zln = ND == 3 ? patch.z_lo_nbr : nothing
                zhn = ND == 3 ? patch.z_hi_nbr : nothing
                _fill_cf_species_patch_chunk_kernel!(backend, 256)(
                    patch.x_lo_nbr, patch.x_hi_nbr, yln, yhn, zln, zhn,
                    d_cov.entries, d_stage.entries, fab_idx,
                    nh, c0, nc, nn, nf, mortar.P_left, mortar.P_right,
                    first(dom_f[1]), last(dom_f[1]),
                    first(dom_f[2]), last(dom_f[2]),
                    first(dom_f[3]), last(dom_f[3]),
                    per, first(patch.rx), first(patch.ry), first(patch.rz),
                    nx, ny, nz, Val(ND), Val(P), FT;
                    ndrange = tot_max,
                )
            end
            c0 += nc
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------
# GPU AMR Error-Tagging iMultiFab Mask Construction
# ---------------------------------------------------------------------------

@kernel function _tag_current_kernel!(
        @Const(tag_e), @Const(jx_e), @Const(jy_e), @Const(jz_e),
        @Const(threshold::Float64), @Const(nn::Int),
        @Const(max_nx::Int), @Const(max_ny::Int), @Const(max_nz::Int), @Const(n_fabs::Int),
    )
    gid = Int(@index(Global, Linear))
    tot = max_nx * max_ny * max_nz * n_fabs
    if gid <= tot
        tx0, ty0, tz0, f = _decode_linear_cell(gid - 1, max_nx, max_ny, max_nz)
        @inbounds begin
            tf = tag_e[f]
            vnx, vny, vnz = Int(tf.valid_dims[1]), Int(tf.valid_dims[2]), Int(tf.valid_dims[3])
            if tx0 < vnx && ty0 < vny && tz0 < vnz
                i = Int(tf.valid_lo[1]) + tx0
                j = Int(tf.valid_lo[2]) + ty0
                k = Int(tf.valid_lo[3]) + tz0
                jx = jx_e[f].arr; jy = jy_e[f].arr; jz = jz_e[f].arr
                jm = 0.0
                for s in 1:nn
                    jm = max(jm, sqrt(jx[i, j, k, s]^2 + jy[i, j, k, s]^2 + jz[i, j, k, s]^2))
                end
                if jm >= threshold
                    tf.arr[i, j, k, 1] = Int32(AMReX.TagSet)
                end
            end
        end
    end
end

@kernel function _tag_curl_b_kernel!(
        @Const(tag_e), @Const(bx_e), @Const(by_e), @Const(bz_e),
        @Const(D::SMatrix{P, P, Float64}), @Const(inv_dx::NTuple{3, Float64}),
        @Const(threshold::Float64),
        @Const(max_nx::Int), @Const(max_ny::Int), @Const(max_nz::Int), @Const(n_fabs::Int),
        ::Val{ND}, ::Val{P},
    ) where {ND, P}
    gid = Int(@index(Global, Linear))
    tot = max_nx * max_ny * max_nz * n_fabs
    if gid <= tot
        tx0, ty0, tz0, f = _decode_linear_cell(gid - 1, max_nx, max_ny, max_nz)
        @inbounds begin
            tf = tag_e[f]
            vnx, vny, vnz = Int(tf.valid_dims[1]), Int(tf.valid_dims[2]), Int(tf.valid_dims[3])
            if tx0 < vnx && ty0 < vny && tz0 < vnz
                i = Int(tf.valid_lo[1]) + tx0
                j = Int(tf.valid_lo[2]) + ty0
                k = Int(tf.valid_lo[3]) + tz0
                bx = bx_e[f].arr; by = by_e[f].arr; bz = bz_e[f].arr
                tx = 2.0 * inv_dx[1]
                ty = ND >= 2 ? 2.0 * inv_dx[2] : 0.0
                tz = ND == 3 ? 2.0 * inv_dx[3] : 0.0
                max_val = 0.0
                if ND == 1
                    for ax in 1:P
                        dby = 0.0; dbz = 0.0
                        for gx in 1:P
                            dx_fac = tx * D[ax, gx]
                            dby += dx_fac * by[i, j, k, gx]
                            dbz += dx_fac * bz[i, j, k, gx]
                        end
                        max_val = max(max_val, hypot(dby, dbz))
                    end
                elseif ND == 2
                    for ay in 1:P, ax in 1:P
                        dbx_dy = 0.0; dby_dx = 0.0; dbz_dx = 0.0; dbz_dy = 0.0
                        for gx in 1:P
                            dx_fac = tx * D[ax, gx]
                            idx_x = node_index_2d(gx, ay, P)
                            dby_dx += dx_fac * by[i, j, k, idx_x]
                            dbz_dx += dx_fac * bz[i, j, k, idx_x]
                        end
                        for gy in 1:P
                            dy_fac = ty * D[ay, gy]
                            idx_y = node_index_2d(ax, gy, P)
                            dbx_dy += dy_fac * bx[i, j, k, idx_y]
                            dbz_dy += dy_fac * bz[i, j, k, idx_y]
                        end
                        cx = dbz_dy; cy = -dbz_dx; cz = dby_dx - dbx_dy
                        max_val = max(max_val, sqrt(cx * cx + cy * cy + cz * cz))
                    end
                else
                    for az in 1:P, ay in 1:P, ax in 1:P
                        dbx_dy = 0.0; dbx_dz = 0.0; dby_dx = 0.0; dby_dz = 0.0; dbz_dx = 0.0; dbz_dy = 0.0
                        for g in 1:P
                            ix = node_index_3d(g, ay, az, P)
                            iy = node_index_3d(ax, g, az, P)
                            iz = node_index_3d(ax, ay, g, P)
                            fx, fy, fz = tx * D[ax, g], ty * D[ay, g], tz * D[az, g]
                            dby_dx += fx * by[i, j, k, ix]; dbz_dx += fx * bz[i, j, k, ix]
                            dbx_dy += fy * bx[i, j, k, iy]; dbz_dy += fy * bz[i, j, k, iy]
                            dbx_dz += fz * bx[i, j, k, iz]; dby_dz += fz * bz[i, j, k, iz]
                        end
                        cx = dbz_dy - dby_dz; cy = dbx_dz - dbz_dx; cz = dby_dx - dbx_dy
                        max_val = max(max_val, sqrt(cx * cx + cy * cy + cz * cz))
                    end
                end
                if max_val >= threshold
                    tf.arr[i, j, k, 1] = Int32(AMReX.TagSet)
                end
            end
        end
    end
end

@kernel function _tag_hermite_tail_dense_kernel!(
        @Const(tag_e), @Const(fab_idx::Int), @Const(C),
        @Const(Mx::Int), @Const(My::Int), @Const(Mz::Int),
        @Const(deg_thr::Int), @Const(threshold::Float64),
        @Const(nn::Int), @Const(rx_lo::Int), @Const(ry_lo::Int), @Const(rz_lo::Int),
        @Const(nx::Int), @Const(ny::Int), @Const(nz::Int),
    )
    tid = Int(@index(Global, Linear))
    tot = nx * ny * nz
    if tid <= tot
        ix = (tid - 1) % nx + 1
        rem = (tid - 1) ÷ nx
        jy = rem % ny + 1
        kz = rem ÷ ny + 1
        e_tot = 0.0; e_tail = 0.0
        @inbounds for s in 1:nn, p in 1:Mz, m in 1:My, n in 1:Mx
            val2 = Float64(C[n, m, p, s, ix, jy, kz])^2
            e_tot += val2
            if (n - 1) + (m - 1) + (p - 1) >= deg_thr
                e_tail += val2
            end
        end
        if e_tot > 0.0 && sqrt(e_tail / e_tot) >= threshold
            @inbounds tag_e[fab_idx].arr[rx_lo + ix - 1, ry_lo + jy - 1, rz_lo + kz - 1, 1] = Int32(AMReX.TagSet)
        end
    end
end

@kernel function _tag_hermite_tail_sparse_kernel!(
        @Const(tag_e), @Const(fab_idx::Int), @Const(C), @Const(modes),
        @Const(nm::Int), @Const(deg_thr::Int), @Const(threshold::Float64),
        @Const(nn::Int), @Const(rx_lo::Int), @Const(ry_lo::Int), @Const(rz_lo::Int),
        @Const(nx::Int), @Const(ny::Int), @Const(nz::Int),
    )
    tid = Int(@index(Global, Linear))
    tot = nx * ny * nz
    if tid <= tot
        ix = (tid - 1) % nx + 1
        rem = (tid - 1) ÷ nx
        jy = rem % ny + 1
        kz = rem ÷ ny + 1
        e_tot = 0.0; e_tail = 0.0
        @inbounds for s in 1:nn, h in 1:nm
            val2 = Float64(C[h, s, ix, jy, kz])^2
            e_tot += val2
            md = modes[h]
            if Int(md[1]) + Int(md[2]) + Int(md[3]) >= deg_thr
                e_tail += val2
            end
        end
        if e_tot > 0.0 && sqrt(e_tail / e_tot) >= threshold
            @inbounds tag_e[fab_idx].arr[rx_lo + ix - 1, ry_lo + jy - 1, rz_lo + kz - 1, 1] = Int32(AMReX.TagSet)
        end
    end
end

function LH._gpu_build_amr_tag_mask!(
        grid::LH.HermiteGrid{ND}, sim::LH.AbstractPlasmaSimulation,
        criterion::Symbol, threshold::Float64,
        tag_fn::Union{Nothing, Function}, lev::Int,
    )::AMReX.JliMultiFabAllocated where {ND}
    ba = AMReX.box_array(grid.amr, Int32(lev))
    dm = AMReX.dmap(grid.amr, Int32(lev))
    mask = AMReX.iMultiFab(ba, dm, 1, 0)
    AMReX.set_val!(mask, Int32(AMReX.TagClear))
    backend = _ensure_grid_backend(grid, sim.fields.Ex)
    d_mask = _get_desc(mask)
    d_mask.n_fabs == 0 && return mask
    mx, my, mz = Int(d_mask.max_valid_dims[1]), Int(d_mask.max_valid_dims[2]), Int(d_mask.max_valid_dims[3])
    tot = mx * my * mz * d_mask.n_fabs
    P = grid.P
    nn = P^ND

    if criterion === :current
        LH.compute_moments!(sim.fields, sim.species_states, sim.grid)
        _with_ext_stream(; sync_on_exit = true) do
            tot > 0 && _tag_current_kernel!(backend, 256)(
                d_mask.entries, _get_desc(sim.fields.Jx).entries,
                _get_desc(sim.fields.Jy).entries, _get_desc(sim.fields.Jz).entries,
                threshold, nn, mx, my, mz, d_mask.n_fabs;
                ndrange = tot,
            )
        end
    elseif criterion === :curl_B
        inv_dx = AMReX.inv_cell_sizes(sim.grid, lev)
        _with_ext_stream(; sync_on_exit = true) do
            tot > 0 && _tag_curl_b_kernel!(backend, 256)(
                d_mask.entries, _get_desc(sim.fields.Bx).entries,
                _get_desc(sim.fields.By).entries, _get_desc(sim.fields.Bz).entries,
                sim.basis_f64.D, inv_dx, threshold, mx, my, mz, d_mask.n_fabs,
                Val(ND), Val(P);
                ndrange = tot,
            )
        end
    elseif criterion === :hermite_tail
        st = sim.species_states[1]
        gid_map = _gid_to_fab_map(mask)
        _with_ext_stream(; sync_on_exit = true) do
            if st isa LH.SpeciesState
                Mx, My, Mz = st.species.M
                deg_thr = max(1, (Mx - 1) + (My - 1) + (Mz - 1) - 1)
                for patch in st.patches
                    nx, ny, nz = length(patch.rx), length(patch.ry), length(patch.rz)
                    tp = nx * ny * nz
                    tp == 0 && continue
                    fab_idx = gid_map[patch.grid_idx]
                    _tag_hermite_tail_dense_kernel!(backend, 256)(
                        d_mask.entries, fab_idx, patch.C, Mx, My, Mz, deg_thr, threshold,
                        nn, first(patch.rx), first(patch.ry), first(patch.rz), nx, ny, nz;
                        ndrange = tp,
                    )
                end
            else
                sp_c = _get_sparse_species_gpu_cache(backend, st)
                max_d = isempty(st.table.modes) ? 0 : maximum(m -> m[1] + m[2] + m[3], st.table.modes)
                deg_thr = max(1, max_d - 1)
                for patch in st.patches
                    nx, ny, nz = length(patch.rx), length(patch.ry), length(patch.rz)
                    tp = nx * ny * nz
                    tp == 0 && continue
                    fab_idx = gid_map[patch.grid_idx]
                    _tag_hermite_tail_sparse_kernel!(backend, 256)(
                        d_mask.entries, fab_idx, patch.C, sp_c.modes, st.table.n_modes,
                        deg_thr, threshold, nn, first(patch.rx), first(patch.ry), first(patch.rz), nx, ny, nz;
                        ndrange = tp,
                    )
                end
            end
        end
    elseif criterion === :custom && tag_fn !== nothing
        h_mask = AMReX.pinned_imultifab(mask; ncomp = 1, nghost = 0)
        AMReX.set_val!(h_mask, Int32(AMReX.TagClear))
        AMReX.each_fab(h_mask) do mfi, vbx, tarr
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx
                if tag_fn(lev, sim, mfi, i, j, k)
                    tarr[i, j, k, 1] = Int32(AMReX.TagSet)
                end
            end
        end
        AMReX.copy_mf_to_device!(mask, h_mask; scomp = 0, dcomp = 0, ncomp = 1, nghost = 0, sync = true)
    else
        throw(ArgumentError("Unsupported regrid criterion :$criterion (use :current, :curl_B, :hermite_tail, or :custom with tag_fn)"))
    end
    return mask
end

# ---------------------------------------------------------------------------
# Temporal Linear Blending (Berger-Colella Subcycling) & Composite AMR Diagnostics
# ---------------------------------------------------------------------------

@kernel function _blend_em_kernel!(
        @Const(dst_e), @Const(s0_e), @Const(s1_e),
        @Const(w0::Float64), @Const(w1::Float64),
        @Const(max_nx::Int), @Const(max_ny::Int), @Const(max_nz::Int),
        @Const(n_fabs::Int), @Const(nn::Int),
    )
    gid = Int(@index(Global, Linear))
    tot = nn * max_nx * max_ny * max_nz * n_fabs
    if gid <= tot
        s = (gid - 1) % nn + 1
        cell_lin = (gid - 1) ÷ nn
        tx0, ty0, tz0, f = _decode_linear_cell(cell_lin, max_nx, max_ny, max_nz)
        @inbounds begin
            ef = dst_e[f]
            vnx, vny, vnz = Int(ef.valid_dims[1]), Int(ef.valid_dims[2]), Int(ef.valid_dims[3])
            if tx0 < vnx && ty0 < vny && tz0 < vnz
                i = Int(ef.valid_lo[1]) + tx0
                j = Int(ef.valid_lo[2]) + ty0
                k = Int(ef.valid_lo[3]) + tz0
                ef.arr[i, j, k, s] = w0 * s0_e[f].arr[i, j, k, s] + w1 * s1_e[f].arr[i, j, k, s]
            end
        end
    end
end

@kernel function _blend_sp_kernel!(
        Cd, @Const(C0), @Const(C1), @Const(w0_f::FT), @Const(w1_f::FT), @Const(n::Int),
    ) where {FT}
    idx = Int(@index(Global, Linear))
    if idx <= n
        @inbounds Cd[idx] = w0_f * C0[idx] + w1_f * C1[idx]
    end
end

function LH._gpu_blend_coarse_for_cf!(
        grid::LH.HermiteGrid{ND},
        buf_fields::LH.MaxwellFields{ND},
        buf_states::AbstractVector,
        old_snap::NamedTuple,
        new_sim::LH.AbstractPlasmaSimulation,
        θ::Float64,
        glm_B::Bool,
        glm_E::Bool,
    )::Nothing where {ND}
    backend = _ensure_grid_backend(grid, buf_fields.Ex)
    nn = grid.P^ND
    w0 = 1.0 - θ
    w1 = θ
    mfs_buf = LH._pack_em_mfs_for_copy(buf_fields; glm_B = glm_B, glm_E = glm_E)
    mfs_new = LH._pack_em_mfs_for_copy(new_sim.fields; glm_B = glm_B, glm_E = glm_E)
    d1 = _get_desc(mfs_buf[1])
    mx, my, mz = Int(d1.max_valid_dims[1]), Int(d1.max_valid_dims[2]), Int(d1.max_valid_dims[3])
    tot = nn * mx * my * mz * d1.n_fabs

    _with_ext_stream(; sync_on_exit = false) do
        if tot > 0
            for k in eachindex(mfs_buf)
                _blend_em_kernel!(backend, 256)(
                    _get_desc(mfs_buf[k]).entries,
                    _get_desc(old_snap.em[k]).entries,
                    _get_desc(mfs_new[k]).entries,
                    w0, w1, mx, my, mz, d1.n_fabs, nn;
                    ndrange = tot,
                )
            end
        end
        for (sp_idx, st_buf) in enumerate(buf_states)
            st_new = new_sim.species_states[sp_idx]
            old_sp = old_snap.sp[sp_idx]
            for p_idx in eachindex(st_buf.patches)
                Cd = st_buf.patches[p_idx].C
                n = length(Cd)
                n == 0 && continue
                FT = eltype(Cd)
                _blend_sp_kernel!(backend, 256)(
                    Cd, old_sp[p_idx], st_new.patches[p_idx].C, FT(w0), FT(w1), n;
                    ndrange = n,
                )
            end
        end
    end
    return nothing
end

@kernel function _amr_diag_species_masked_pass1_kernel!(
        out_buf, @Const(C), @Const(mask_e), @Const(fab_idx::Int), @Const(is_sparse::Bool),
        @Const(Mx::Int), @Const(My::Int), @Const(Mz::Int),
        @Const(i000::Int), @Const(i100::Int), @Const(i010::Int), @Const(i001::Int),
        @Const(i200::Int), @Const(i020::Int), @Const(i002::Int),
        @Const(w_sp), @Const(vol_x::Float64), @Const(ms::Float64), @Const(αvol::Float64),
        @Const(ux::Float64), @Const(uy::Float64), @Const(uz::Float64),
        @Const(αx::Float64), @Const(αy::Float64), @Const(αz::Float64),
        @Const(inv_sqrt2::Float64), @Const(sqrt2::Float64),
        @Const(rx_lo::Int), @Const(ry_lo::Int), @Const(rz_lo::Int),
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

        uncovered = true
        if mask_e !== nothing
            uncovered = mask_e[fab_idx].arr[rx_lo + ix - 1, ry_lo + jy - 1, rz_lo + kz - 1, 1] == 0
        end
        if uncovered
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
        end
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

function LH._gpu_compute_amr_diagnostics(
        grid0::LH.HermiteGrid{ND}, hier::LH.HermiteAMRHierarchy,
    )::LH.SimulationDiagnostics where {ND}
    nlev = length(hier.levels)
    sim0 = hier.levels[1]
    backend = _ensure_grid_backend(grid0, sim0.fields.Ex)
    P = grid0.P
    nn = P^ND
    w_sp = LH.spatial_node_weights(sim0.basis_f64, Val(ND))
    d_w = _upload_vec(backend, collect(w_sp))
    Ω = sim0.wpe_wce
    inv_Ω2 = 1.0 / (Ω * Ω)
    inv_sqrt2 = inv(sqrt(2.0))
    sqrt2 = sqrt(2.0)
    sc = _get_red_scratch(backend)

    ns = length(sim0.species_states)
    part_nums = zeros(Float64, ns)
    kin_es = zeros(Float64, ns)
    loc_px = 0.0; loc_py = 0.0; loc_pz = 0.0
    loc_ee = 0.0; loc_me = 0.0
    loc_pemx = 0.0; loc_pemy = 0.0; loc_pemz = 0.0
    loc_divB2 = 0.0; loc_gauss2 = 0.0

    for L in 1:nlev
        sim = hier.levels[L]
        mask = L < nlev ? hier.covered_masks[L] : nothing
        mask_e = mask !== nothing ? _get_desc(mask).entries : nothing
        dx = AMReX.cell_sizes(sim.grid, sim.grid.coupling_level)
        inv_dx = AMReX.inv_cell_sizes(sim.grid, sim.grid.coupling_level)
        vol_x = prod(d -> dx[d] * 0.5, 1:ND)
        gid_map = _gid_to_fab_map(sim.fields.Ex)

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

                for patch in st.patches
                    nx, ny, nz = length(patch.rx), length(patch.ry), length(patch.rz)
                    tot = nn * nx * ny * nz
                    tot == 0 && continue
                    fab_idx = gid_map[patch.grid_idx]
                    ng = min(_RED_MAX_GROUPS, cld(tot, 256))
                    _amr_diag_species_masked_pass1_kernel!(backend, 256)(
                        sc.d_buf, patch.C, mask_e, fab_idx, is_sparse,
                        Mx, My, Mz, i000, i100, i010, i001, i200, i020, i002,
                        d_w, vol_x, ms, αvol, ux, uy, uz, αx, αy, αz, inv_sqrt2, sqrt2,
                        first(patch.rx), first(patch.ry), first(patch.rz),
                        nn, nx, ny, nz;
                        ndrange = ng * 256,
                    )
                    res = _finish_sum_reduction!(backend, sc, ng, 5)
                    part_nums[si] += res[1]; kin_es[si] += res[2]
                    loc_px += res[3]; loc_py += res[4]; loc_pz += res[5]
                end
            end

            LH.compute_moments!(sim.fields, sim.species_states, sim.grid)
            d_ex = _get_desc(sim.fields.Ex)
            if d_ex.n_fabs > 0
                mx, my, mz = Int(d_ex.max_valid_dims[1]), Int(d_ex.max_valid_dims[2]), Int(d_ex.max_valid_dims[3])
                tot_em = nn * mx * my * mz * d_ex.n_fabs
                if tot_em > 0
                    ng = min(_RED_MAX_GROUPS, cld(tot_em, 256))
                    _diag_em_pass1_kernel!(backend, 256)(
                        sc.d_buf,
                        d_ex.entries, _get_desc(sim.fields.Ey).entries, _get_desc(sim.fields.Ez).entries,
                        _get_desc(sim.fields.Bx).entries, _get_desc(sim.fields.By).entries, _get_desc(sim.fields.Bz).entries,
                        _get_desc(sim.fields.rho).entries, mask_e,
                        d_w, sim0.basis_f64.D, vol_x, inv_dx, Ω, inv_Ω2, Ω * Ω,
                        mx, my, mz, d_ex.n_fabs, Val(ND), Val(P);
                        ndrange = ng * 256,
                    )
                    res = _finish_sum_reduction!(backend, sc, ng, 7)
                    loc_ee += res[1]; loc_me += res[2]
                    loc_pemx += res[3]; loc_pemy += res[4]; loc_pemz += res[5]
                    loc_divB2 += res[6]; loc_gauss2 += res[7]
                end
            end
        end
    end

    for si in 1:ns
        part_nums[si] = Float64(AMReX.parallel_reduce_sum_real(part_nums[si]))
        kin_es[si] = Float64(AMReX.parallel_reduce_sum_real(kin_es[si]))
    end
    px_g = Float64(AMReX.parallel_reduce_sum_real(loc_px))
    py_g = Float64(AMReX.parallel_reduce_sum_real(loc_py))
    pz_g = Float64(AMReX.parallel_reduce_sum_real(loc_pz))
    ee_g = Float64(AMReX.parallel_reduce_sum_real(loc_ee))
    me_g = Float64(AMReX.parallel_reduce_sum_real(loc_me))
    pemx_g = Float64(AMReX.parallel_reduce_sum_real(loc_pemx))
    pemy_g = Float64(AMReX.parallel_reduce_sum_real(loc_pemy))
    pemz_g = Float64(AMReX.parallel_reduce_sum_real(loc_pemz))
    divB_l2 = sqrt(max(0.0, Float64(AMReX.parallel_reduce_sum_real(loc_divB2))))
    gauss_err_l2 = sqrt(max(0.0, Float64(AMReX.parallel_reduce_sum_real(loc_gauss2))))
    tot_e = sum(kin_es) + ee_g + me_g

    return LH.SimulationDiagnostics(
        hier.t, hier.step, part_nums,
        (px_g, py_g, pz_g), (pemx_g, pemy_g, pemz_g),
        kin_es, ee_g, me_g, tot_e, divB_l2, gauss_err_l2,
    )
end
