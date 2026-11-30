# ==============================================================================
# AW Hermite - Nodal GLL DG Vlasov RHS Kernel (1D3V / 2D3V / 3D3V)
# ==============================================================================
# Implements Koshkarov et al. (2020) Eqs. (20), (31), (38)-(41), (87) & Appendix A
# in strong-form nodal GLL DG:
#   - Volume streaming: exact 3-point tridiagonal A_β^s coupled with GLL matrix D
#   - Face penalties: single characteristic upwind matvec (A_β⁻ on right jump,
#     A_β⁺ on left jump) per face
#   - Lorentz acceleration (E + v × B): pointwise at each spatial GLL node
#   - Artificial collisions: diagonal damping in Hermite space

# Packed isbits parameter block so `@_cpu_batch` stays below Polyester's capture limit
# and incurs zero heap allocations across multiple threads.
struct _VlasovKernelParams{FT <: AbstractFloat, M}
    nx::Int
    ny::Int
    nz::Int
    ix0::Int
    jy0::Int
    kz0::Int
    ux::FT
    uy::FT
    uz::FT
    αx_sh::FT
    αy_sh::FT
    αz_sh::FT
    inv_αx::FT
    inv_αy::FT
    inv_αz::FT
    r_zy::FT
    r_yz::FT
    diff_zy::FT
    r_xz::FT
    r_zx::FT
    diff_xz::FT
    r_yx::FT
    r_xy::FT
    diff_yx::FT
    qm_om::FT
    two_inv_dx::FT
    two_inv_dy::FT
    two_inv_dz::FT
    fac_x_lo::FT
    fac_x_hi::FT
    fac_y_lo::FT
    fac_y_hi::FT
    fac_z_lo::FT
    fac_z_hi::FT
    D::M
end

@inline _scatter_dg!(rhs::AbstractArray{FT, 7}, s_nodes::Tuple{}, dgs::Tuple{}, flux::FT, mp_off::Int, cs::Int, n::Int) where {FT} = nothing
@inline function _scatter_dg!(
        rhs::AbstractArray{FT, 7},
        s_nodes::Tuple,
        dgs::Tuple,
        flux::FT,
        mp_off::Int,
        cs::Int,
        n::Int,
    ) where {FT}
    dg = dgs[1]
    if dg != zero(FT)
        @inbounds rhs[mp_off + (s_nodes[1] - 1) * cs + n] -= dg * flux
    end
    _scatter_dg!(rhs, Base.tail(s_nodes), Base.tail(dgs), flux, mp_off, cs, n)
    return nothing
end

@inline function _face_matvec_yz!(
        rhs::AbstractArray{FT, 7},
        o_rhs_base::Int,
        C::AbstractArray{FT, 7},
        o_self_base::Int,
        src_nbr::AbstractArray{FT},
        o_nbr_base::Int,
        A::AbstractMatrix{FT},
        fac::FT,
        len::Int,
        M_ax::Int,
    ) where {FT}
    @inbounds for m in 1:M_ax
        o_r = o_rhs_base + (m - 1) * len
        for m2 in 1:M_ax
            a = fac * A[m, m2]
            a == zero(FT) && continue
            o_s = o_self_base + (m2 - 1) * len
            o_n = o_nbr_base + (m2 - 1) * len
            @simd for idx in 1:len
                rhs[o_r + idx] += a * (src_nbr[o_n + idx] - C[o_s + idx])
            end
        end
    end
    return nothing
end

@muladd @inline function _vlasov_cell_rhs!(
        cell_id::Int,
        rhs::AbstractArray{FT, 7},
        C::AbstractArray{FT, 7},
        crates::AbstractArray{FT, 3},
        sidx::AbstractVector{FT},
        x_lo_nbr::AbstractArray{FT, 6},
        x_hi_nbr::AbstractArray{FT, 6},
        y_lo_nbr,
        y_hi_nbr,
        z_lo_nbr,
        z_hi_nbr,
        Axp::AbstractMatrix{FT},
        Axn::AbstractMatrix{FT},
        Ayp,
        Ayn,
        Azp,
        Azn,
        ex, ey, ez, bx, by, bz,
        pr::_VlasovKernelParams{FT, M},
        ::Val{ND}, ::Val{P},
    ) where {ND, FT <: AbstractFloat, P, M}
    nx, ny, nz = pr.nx, pr.ny, pr.nz
    rem1 = cell_id - 1
    ix = rem1 % nx + 1
    rem2 = rem1 ÷ nx
    jy = rem2 % ny + 1
    kz = rem2 ÷ ny + 1
    ig = pr.ix0 + ix
    jg = pr.jy0 + jy
    kg = pr.kz0 + kz

    Mx, My, Mz = size(C, 1), size(C, 2), size(C, 3)
    nn = P^ND
    nh = Mx * My * Mz
    MxMy = Mx * My
    cell_lin = (ix - 1) + nx * ((jy - 1) + ny * (kz - 1))
    cell_off = cell_lin * nn * nh
    sqrt2 = FT(sqrt(2.0))

    # 1. Local Lorentz force (E + v × B) + artificial collisions (overwrites rhs)
    @inbounds for s in 1:nn
        s_off = cell_off + (s - 1) * nh
        Ex = FT(ex[ig, jg, kg, s]) * pr.qm_om
        Ey = FT(ey[ig, jg, kg, s]) * pr.qm_om
        Ez = FT(ez[ig, jg, kg, s]) * pr.qm_om
        Bx = FT(bx[ig, jg, kg, s]) * pr.qm_om
        By = FT(by[ig, jg, kg, s]) * pr.qm_om
        Bz = FT(bz[ig, jg, kg, s]) * pr.qm_om

        Ex_eff = (Ex + pr.uy * Bz - pr.uz * By) * pr.inv_αx
        Ey_eff = (Ey + pr.uz * Bx - pr.ux * Bz) * pr.inv_αy
        Ez_eff = (Ez + pr.ux * By - pr.uy * Bx) * pr.inv_αz

        has_Bx = Bx != zero(FT)
        has_By = By != zero(FT)
        has_Bz = Bz != zero(FT)
        c_ex = sqrt2 * Ex_eff

        for p in 1:Mz
            sp1 = sidx[p]
            sp0 = sidx[p + 1]
            c_ez = p > 1 ? (sqrt2 * sp1) * Ez_eff : zero(FT)
            c_by_mm = (has_By && p > 1 && pr.diff_xz != zero(FT)) ? By * (sp1 * pr.diff_xz) : zero(FT)
            c_by_np = (has_By && p > 1) ? By * (sp1 * pr.r_xz) : zero(FT)
            c_by_pm = (has_By && p < Mz) ? -By * (sp0 * pr.r_zx) : zero(FT)

            for m in 1:My
                sm1 = sidx[m]
                sm0 = sidx[m + 1]
                o_c = Mx * ((m - 1) + My * (p - 1))
                o_mp = s_off + o_c

                c_ey = m > 1 ? (sqrt2 * sm1) * Ey_eff : zero(FT)
                c_bx_mm = (has_Bx && m > 1 && p > 1 && pr.diff_zy != zero(FT)) ? Bx * (sm1 * sp1 * pr.diff_zy) : zero(FT)
                c_bx_mp = (has_Bx && m > 1 && p < Mz) ? Bx * (sm1 * sp0 * pr.r_zy) : zero(FT)
                c_bx_pm = (has_Bx && m < My && p > 1) ? -Bx * (sm0 * sp1 * pr.r_yz) : zero(FT)
                c_bz_mm = (has_Bz && m > 1 && pr.diff_yx != zero(FT)) ? Bz * (sm1 * pr.diff_yx) : zero(FT)
                c_bz_nm = (has_Bz && m < My) ? Bz * (sm0 * pr.r_yx) : zero(FT)
                c_bz_mn = (has_Bz && m > 1) ? -Bz * (sm1 * pr.r_xy) : zero(FT)

                @simd for n in 1:Mx
                    rhs[o_mp + n] = -crates[o_c + n] * C[o_mp + n]
                end

                if c_ey != zero(FT)
                    o_m1p = o_mp - Mx
                    @simd for n in 1:Mx
                        rhs[o_mp + n] += c_ey * C[o_m1p + n]
                    end
                end
                if c_ez != zero(FT)
                    o_mp1 = o_mp - MxMy
                    @simd for n in 1:Mx
                        rhs[o_mp + n] += c_ez * C[o_mp1 + n]
                    end
                end
                if c_bx_mm != zero(FT)
                    o_mm = o_mp - Mx - MxMy
                    @simd for n in 1:Mx
                        rhs[o_mp + n] += c_bx_mm * C[o_mm + n]
                    end
                end
                if c_bx_mp != zero(FT)
                    o_mp_ = o_mp - Mx + MxMy
                    @simd for n in 1:Mx
                        rhs[o_mp + n] += c_bx_mp * C[o_mp_ + n]
                    end
                end
                if c_bx_pm != zero(FT)
                    o_pm = o_mp + Mx - MxMy
                    @simd for n in 1:Mx
                        rhs[o_mp + n] += c_bx_pm * C[o_pm + n]
                    end
                end

                if Mx >= 2
                    if c_ex != zero(FT)
                        @simd for n in 2:Mx
                            rhs[o_mp + n] += c_ex * sidx[n] * C[o_mp + n - 1]
                        end
                    end
                    if c_by_mm != zero(FT)
                        o_mp1 = o_mp - MxMy
                        @simd for n in 2:Mx
                            rhs[o_mp + n] += c_by_mm * sidx[n] * C[o_mp1 + n - 1]
                        end
                    end
                    if c_by_pm != zero(FT)
                        o_mp2 = o_mp + MxMy
                        @simd for n in 2:Mx
                            rhs[o_mp + n] += c_by_pm * sidx[n] * C[o_mp2 + n - 1]
                        end
                    end
                    if c_bz_mm != zero(FT)
                        o_m1p = o_mp - Mx
                        @simd for n in 2:Mx
                            rhs[o_mp + n] += c_bz_mm * sidx[n] * C[o_m1p + n - 1]
                        end
                    end
                    if c_bz_nm != zero(FT)
                        o_m2p = o_mp + Mx
                        @simd for n in 2:Mx
                            rhs[o_mp + n] += c_bz_nm * sidx[n] * C[o_m2p + n - 1]
                        end
                    end
                    if c_by_np != zero(FT)
                        o_mp1 = o_mp - MxMy
                        @simd for n in 1:(Mx - 1)
                            rhs[o_mp + n] += c_by_np * sidx[n + 1] * C[o_mp1 + n + 1]
                        end
                    end
                    if c_bz_mn != zero(FT)
                        o_m1p = o_mp - Mx
                        @simd for n in 1:(Mx - 1)
                            rhs[o_mp + n] += c_bz_mn * sidx[n + 1] * C[o_m1p + n + 1]
                        end
                    end
                end
            end
        end
    end

    # 2. Spatial streaming along x: volume derivative + characteristic upwind face penalties
    @inbounds begin
        nf_x = ND == 1 ? 1 : P^(ND - 1)
        has_xr = ix < nx
        has_xl = ix > 1
        ux = pr.ux
        αx_sh = pr.αx_sh
        for f in 1:nf_x
            if P > 1
                s_nodes = ntuple(ax -> _face_to_vol_node(1, ax, f, P, Val(ND)), Val(P))
                for g in 1:P
                    s_g = s_nodes[g]
                    dgs = ntuple(ax -> pr.two_inv_dx * pr.D[ax, g], Val(P))
                    s_g_off = cell_off + (s_g - 1) * nh
                    for p in 1:Mz, m in 1:My
                        o_c = Mx * ((m - 1) + My * (p - 1))
                        o_src = s_g_off + o_c
                        mp_off = cell_off + o_c
                        flux1 = ux * C[o_src + 1] + (Mx > 1 ? αx_sh * sidx[2] * C[o_src + 2] : zero(FT))
                        _scatter_dg!(rhs, s_nodes, dgs, flux1, mp_off, nh, 1)
                        if Mx > 2
                            @simd for n in 2:(Mx - 1)
                                flux = ux * C[o_src + n] + αx_sh * (sidx[n] * C[o_src + n - 1] + sidx[n + 1] * C[o_src + n + 1])
                                _scatter_dg!(rhs, s_nodes, dgs, flux, mp_off, nh, n)
                            end
                        end
                        if Mx > 1
                            fluxM = ux * C[o_src + Mx] + αx_sh * sidx[Mx] * C[o_src + Mx - 1]
                            _scatter_dg!(rhs, s_nodes, dgs, fluxM, mp_off, nh, Mx)
                        end
                    end
                end
            end

            # Face penalties along x (column-wise AXPY: unit stride on Axn[:, n2], Axp[:, n2], rhs)
            s_lo = _face_to_vol_node(1, 1, f, P, Val(ND))
            s_hi = _face_to_vol_node(1, P, f, P, Val(ND))
            hi_off = cell_off + (s_hi - 1) * nh
            lo_off = cell_off + (s_lo - 1) * nh
            r_cell_off = (cell_lin + 1) * nn * nh + (s_lo - 1) * nh
            l_cell_off = (cell_lin - 1) * nn * nh + (s_hi - 1) * nh
            nbr_x_off = ((f - 1) + nf_x * ((jy - 1) + ny * (kz - 1))) * nh
            for p in 1:Mz, m in 1:My
                o_c = Mx * ((m - 1) + My * (p - 1))
                o_hi = hi_off + o_c
                o_lo = lo_off + o_c
                o_rc = r_cell_off + o_c
                o_lc = l_cell_off + o_c
                o_xn = nbr_x_off + o_c
                for n2 in 1:Mx
                    c_r = has_xr ? C[o_rc + n2] : x_hi_nbr[o_xn + n2]
                    c_l = has_xl ? C[o_lc + n2] : x_lo_nbr[o_xn + n2]
                    diff_r = -pr.fac_x_hi * (c_r - C[o_hi + n2])
                    diff_l = pr.fac_x_lo * (c_l - C[o_lo + n2])
                    @simd for n in 1:Mx
                        rhs[o_hi + n] += Axn[n, n2] * diff_r
                        rhs[o_lo + n] += Axp[n, n2] * diff_l
                    end
                end
            end
        end
    end

    # 3. Spatial streaming along y (ND >= 2)
    if ND >= 2
        @inbounds begin
            nf_y = P^(ND - 1)
            has_yr = jy < ny
            has_yl = jy > 1
            uy = pr.uy
            αy_sh = pr.αy_sh
            ynbr_base = nx * (kz - 1)
            for f in 1:nf_y
                if P > 1
                    s_nodes = ntuple(ay -> _face_to_vol_node(2, ay, f, P, Val(ND)), Val(P))
                    for g in 1:P
                        s_g = s_nodes[g]
                        dgs = ntuple(ay -> pr.two_inv_dy * pr.D[ay, g], Val(P))
                        s_g_off = cell_off + (s_g - 1) * nh
                        for p in 1:Mz, m in 1:My
                            o_c = Mx * ((m - 1) + My * (p - 1))
                            o_src = s_g_off + o_c
                            mp_off = cell_off + o_c
                            α_lo = m > 1 ? αy_sh * sidx[m] : zero(FT)
                            α_hi = m < My ? αy_sh * sidx[m + 1] : zero(FT)
                            o_m1 = m > 1 ? o_src - Mx : o_src
                            o_m2 = m < My ? o_src + Mx : o_src
                            @simd for n in 1:Mx
                                flux = uy * C[o_src + n] + α_lo * C[o_m1 + n] + α_hi * C[o_m2 + n]
                                _scatter_dg!(rhs, s_nodes, dgs, flux, mp_off, nh, n)
                            end
                        end
                    end
                end

                s_lo = _face_to_vol_node(2, 1, f, P, Val(ND))
                s_hi = _face_to_vol_node(2, P, f, P, Val(ND))
                hi_off = cell_off + (s_hi - 1) * nh
                lo_off = cell_off + (s_lo - 1) * nh
                r_cell_off = (cell_lin + nx) * nn * nh + (s_lo - 1) * nh
                l_cell_off = (cell_lin - nx) * nn * nh + (s_hi - 1) * nh
                nbr_y_off = ((f - 1) + nf_y * ((ix - 1) + ynbr_base)) * nh
                for p in 1:Mz
                    p_off = (p - 1) * MxMy
                    if has_yr
                        _face_matvec_yz!(rhs, hi_off + p_off, C, hi_off + p_off, C, r_cell_off + p_off, Ayn, -pr.fac_y_hi, Mx, My)
                    else
                        _face_matvec_yz!(rhs, hi_off + p_off, C, hi_off + p_off, y_hi_nbr, nbr_y_off + p_off, Ayn, -pr.fac_y_hi, Mx, My)
                    end
                    if has_yl
                        _face_matvec_yz!(rhs, lo_off + p_off, C, lo_off + p_off, C, l_cell_off + p_off, Ayp, pr.fac_y_lo, Mx, My)
                    else
                        _face_matvec_yz!(rhs, lo_off + p_off, C, lo_off + p_off, y_lo_nbr, nbr_y_off + p_off, Ayp, pr.fac_y_lo, Mx, My)
                    end
                end
            end
        end
    end

    # 4. Spatial streaming along z (ND == 3)
    if ND == 3
        @inbounds begin
            nf_z = P * P
            has_zr = kz < nz
            has_zl = kz > 1
            uz = pr.uz
            αz_sh = pr.αz_sh
            znbr_base = (ix - 1) + nx * (jy - 1)
            for f in 1:nf_z
                if P > 1
                    s_nodes = ntuple(az -> _face_to_vol_node(3, az, f, P, Val(3)), Val(P))
                    for g in 1:P
                        s_g = s_nodes[g]
                        dgs = ntuple(az -> pr.two_inv_dz * pr.D[az, g], Val(P))
                        s_g_off = cell_off + (s_g - 1) * nh
                        for p in 1:Mz
                            α_lo = p > 1 ? αz_sh * sidx[p] : zero(FT)
                            α_hi = p < Mz ? αz_sh * sidx[p + 1] : zero(FT)
                            p_off = (p - 1) * MxMy
                            o_src = s_g_off + p_off
                            mp_off = cell_off + p_off
                            o_p1 = p > 1 ? o_src - MxMy : o_src
                            o_p2 = p < Mz ? o_src + MxMy : o_src
                            @simd for mn in 1:MxMy
                                flux = uz * C[o_src + mn] + α_lo * C[o_p1 + mn] + α_hi * C[o_p2 + mn]
                                _scatter_dg!(rhs, s_nodes, dgs, flux, mp_off, nh, mn)
                            end
                        end
                    end
                end

                s_lo = _face_to_vol_node(3, 1, f, P, Val(3))
                s_hi = _face_to_vol_node(3, P, f, P, Val(3))
                hi_off = cell_off + (s_hi - 1) * nh
                lo_off = cell_off + (s_lo - 1) * nh
                r_cell_off = (cell_lin + nx * ny) * nn * nh + (s_lo - 1) * nh
                l_cell_off = (cell_lin - nx * ny) * nn * nh + (s_hi - 1) * nh
                nbr_z_off = ((f - 1) + nf_z * znbr_base) * nh
                if has_zr
                    _face_matvec_yz!(rhs, hi_off, C, hi_off, C, r_cell_off, Azn, -pr.fac_z_hi, MxMy, Mz)
                else
                    _face_matvec_yz!(rhs, hi_off, C, hi_off, z_hi_nbr, nbr_z_off, Azn, -pr.fac_z_hi, MxMy, Mz)
                end
                if has_zl
                    _face_matvec_yz!(rhs, lo_off, C, lo_off, C, l_cell_off, Azp, pr.fac_z_lo, MxMy, Mz)
                else
                    _face_matvec_yz!(rhs, lo_off, C, lo_off, z_lo_nbr, nbr_z_off, Azp, pr.fac_z_lo, MxMy, Mz)
                end
            end
        end
    end
    return nothing
end

function _vlasov_batch_1d!(
        n_cells_tot::Int,
        rhs::Array{FT, 7}, C::Array{FT, 7}, crates::Array{FT, 3}, sidx::Vector{FT},
        x_lo_nbr::Array{FT, 6}, x_hi_nbr::Array{FT, 6},
        Axp::Matrix{FT}, Axn::Matrix{FT},
        ex, ey, ez, bx, by, bz,
        pr::_VlasovKernelParams{FT, M}, valP::Val{P},
    ) where {FT, M, P}
    @_cpu_batch for cell_id in 1:n_cells_tot
        _vlasov_cell_rhs!(
            cell_id, rhs, C, crates, sidx,
            x_lo_nbr, x_hi_nbr, nothing, nothing, nothing, nothing,
            Axp, Axn, nothing, nothing, nothing, nothing,
            ex, ey, ez, bx, by, bz, pr, Val(1), valP,
        )
    end
    return nothing
end

function _vlasov_batch_2d!(
        n_cells_tot::Int,
        rhs::Array{FT, 7}, C::Array{FT, 7}, crates::Array{FT, 3}, sidx::Vector{FT},
        x_lo_nbr::Array{FT, 6}, x_hi_nbr::Array{FT, 6},
        y_lo_nbr::Array{FT, 6}, y_hi_nbr::Array{FT, 6},
        Axp::Matrix{FT}, Axn::Matrix{FT}, Ayp::Matrix{FT}, Ayn::Matrix{FT},
        ex, ey, ez, bx, by, bz,
        pr::_VlasovKernelParams{FT, M}, valP::Val{P},
    ) where {FT, M, P}
    @_cpu_batch for cell_id in 1:n_cells_tot
        _vlasov_cell_rhs!(
            cell_id, rhs, C, crates, sidx,
            x_lo_nbr, x_hi_nbr, y_lo_nbr, y_hi_nbr, nothing, nothing,
            Axp, Axn, Ayp, Ayn, nothing, nothing,
            ex, ey, ez, bx, by, bz, pr, Val(2), valP,
        )
    end
    return nothing
end

function _vlasov_batch_3d!(
        n_cells_tot::Int,
        rhs::Array{FT, 7}, C::Array{FT, 7}, crates::Array{FT, 3}, sidx::Vector{FT},
        x_lo_nbr::Array{FT, 6}, x_hi_nbr::Array{FT, 6},
        y_lo_nbr::Array{FT, 6}, y_hi_nbr::Array{FT, 6},
        z_lo_nbr::Array{FT, 6}, z_hi_nbr::Array{FT, 6},
        Axp::Matrix{FT}, Axn::Matrix{FT}, Ayp::Matrix{FT}, Ayn::Matrix{FT}, Azp::Matrix{FT}, Azn::Matrix{FT},
        ex, ey, ez, bx, by, bz,
        pr::_VlasovKernelParams{FT, M}, valP::Val{P},
    ) where {FT, M, P}
    @_cpu_batch for cell_id in 1:n_cells_tot
        _vlasov_cell_rhs!(
            cell_id, rhs, C, crates, sidx,
            x_lo_nbr, x_hi_nbr, y_lo_nbr, y_hi_nbr, z_lo_nbr, z_hi_nbr,
            Axp, Axn, Ayp, Ayn, Azp, Azn,
            ex, ey, ez, bx, by, bz, pr, Val(3), valP,
        )
    end
    return nothing
end

# Pure-Julia patch kernel (shared by runtime and PrecompileTools)
function _vlasov_patch_rhs!(
        rhs::Array{FT, 7},
        C::Array{FT, 7},
        ex, ey, ez, bx, by, bz,
        patch::SpeciesPatch{ND, FT},
        sp::HermiteSpecies{FT},
        basis::GLLBasis{P, FT},
        inv_dx::NTuple{3, Float64},
        wpe_wce::Float64,
        ::Val{ND}, ::Val{P},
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

    pr = _VlasovKernelParams(
        nx, ny, nz, ix0, jy0, kz0,
        ux, uy, uz, αx_sh, αy_sh, αz_sh, inv_αx, inv_αy, inv_αz,
        r_zy, r_yz, diff_zy, r_xz, r_zx, diff_xz, r_yx, r_xy, diff_yx,
        qm_om, two_inv_dx, two_inv_dy, two_inv_dz,
        two_inv_dx * w1_inv, two_inv_dx * wP_inv,
        two_inv_dy * w1_inv, two_inv_dy * wP_inv,
        two_inv_dz * w1_inv, two_inv_dz * wP_inv,
        basis.D,
    )

    n_cells_tot = nx * ny * nz
    if ND == 1
        _vlasov_batch_1d!(
            n_cells_tot, rhs, C, sp.coll_rate, sp.sqrt_idx,
            patch.x_lo_nbr, patch.x_hi_nbr,
            sp.A_pos[1], sp.A_neg[1],
            ex, ey, ez, bx, by, bz, pr, Val(P),
        )
    elseif ND == 2
        _vlasov_batch_2d!(
            n_cells_tot, rhs, C, sp.coll_rate, sp.sqrt_idx,
            patch.x_lo_nbr, patch.x_hi_nbr, patch.y_lo_nbr, patch.y_hi_nbr,
            sp.A_pos[1], sp.A_neg[1], sp.A_pos[2], sp.A_neg[2],
            ex, ey, ez, bx, by, bz, pr, Val(P),
        )
    else
        _vlasov_batch_3d!(
            n_cells_tot, rhs, C, sp.coll_rate, sp.sqrt_idx,
            patch.x_lo_nbr, patch.x_hi_nbr, patch.y_lo_nbr, patch.y_hi_nbr, patch.z_lo_nbr, patch.z_hi_nbr,
            sp.A_pos[1], sp.A_neg[1], sp.A_pos[2], sp.A_neg[2], sp.A_pos[3], sp.A_neg[3],
            ex, ey, ez, bx, by, bz, pr, Val(P),
        )
    end
    return nothing
end

function _mask_vlasov_patch_rhs!(
        R::Array{FT, 7},
        active_mask::AMReX.JliMultiFab,
        mfi,
        rx::UnitRange{Int},
        ry::UnitRange{Int},
        rz::UnitRange{Int},
    ) where {FT <: AbstractFloat}
    cs_a = AMReX.iarray4(active_mask, mfi)
    Mx, My, Mz, nn = size(R, 1), size(R, 2), size(R, 3), size(R, 4)
    ix0, jy0, kz0 = first(rx) - 1, first(ry) - 1, first(rz) - 1
    @inbounds for k in rz, j in ry, i in rx
        st_val = cs_a[i, j, k, 1]
        if !Bit.is_kinetic_active(st_val) && !Bit.is_kinetic_buffer(st_val)
            ix = i - ix0
            jy = j - jy0
            kz = k - kz0
            for s in 1:nn, p in 1:Mz, m in 1:My, n in 1:Mx
                R[n, m, p, s, ix, jy, kz] = zero(FT)
            end
        end
    end
    return nothing
end

function _mask_em_rhs!(fields::MaxwellFields, active_mask::AMReX.JliMultiFab)
    nn = fields.n_nodes
    AMReX.each_fab(fields.rhs_Ex) do mfi, vbx, rex
        rey = AMReX.array4(fields.rhs_Ey, mfi)
        rez = AMReX.array4(fields.rhs_Ez, mfi)
        rbx = AMReX.array4(fields.rhs_Bx, mfi)
        rby = AMReX.array4(fields.rhs_By, mfi)
        rbz = AMReX.array4(fields.rhs_Bz, mfi)
        cs_a = AMReX.iarray4(active_mask, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for k in rz, j in ry, i in rx
            st_val = cs_a[i, j, k, 1]
            if !Bit.is_kinetic_active(st_val) && !Bit.is_kinetic_buffer(st_val)
                for s in 1:nn
                    rex[i, j, k, s] = 0.0
                    rey[i, j, k, s] = 0.0
                    rez[i, j, k, s] = 0.0
                    rbx[i, j, k, s] = 0.0
                    rby[i, j, k, s] = 0.0
                    rbz[i, j, k, s] = 0.0
                end
            end
        end
    end
    return nothing
end

"""
    vlasov_rhs!(state::SpeciesState{ND, FT}, fields::MaxwellFields{ND},
                grid::HermiteGrid{ND}, basis::GLLBasis{P, FT};
                wpe_wce=1.0, bc_type=:outflow, active_mask=nothing)

Evaluate the full semi-discrete AW Hermite-DG Vlasov right-hand side for a
single species into `patch.rhs` for every patch in `state`. When `active_mask`
is provided, cells where `!Bit.is_kinetic_active(st) && !Bit.is_kinetic_buffer(st)`
have their RHS zeroed.
"""
function vlasov_rhs!(
        state::SpeciesState{ND, FT},
        fields::MaxwellFields{ND},
        grid::HermiteGrid{ND},
        basis::GLLBasis{P, FT};
        wpe_wce::Float64 = 1.0,
        bc_type::Symbol = :outflow,
        ext_trace_bc_cb = nothing,
        active_mask::Union{Nothing, AMReX.JliMultiFab} = nothing,
    ) where {ND, FT <: AbstractFloat, P}
    exchange_face_traces!(state, grid; bc_type = bc_type, ext_trace_bc_cb = ext_trace_bc_cb)
    inv_dx = AMReX.inv_cell_sizes(grid, grid.coupling_level)
    sp = state.species

    AMReX.each_fab(fields.Ex) do mfi, _, ex
        gidx = Int(AMReX.grid_index(mfi))
        patch = state.patches[state.patch_map[gidx]]
        ey = AMReX.array4(fields.Ey, mfi)
        ez = AMReX.array4(fields.Ez, mfi)
        bx = AMReX.array4(fields.Bx, mfi)
        by = AMReX.array4(fields.By, mfi)
        bz = AMReX.array4(fields.Bz, mfi)
        _vlasov_patch_rhs!(
            patch.rhs, patch.C,
            ex, ey, ez, bx, by, bz,
            patch, sp, basis, inv_dx, wpe_wce,
            Val(ND), Val(P),
        )
        if active_mask !== nothing
            _mask_vlasov_patch_rhs!(patch.rhs, active_mask, mfi, patch.rx, patch.ry, patch.rz)
        end
    end
    return nothing
end

"""
    compute_rhs!(sim; active_mask=nothing, ...)

Evaluate the coupled semi-discrete Vlasov-Maxwell right-hand side for all
species and electromagnetic fields in `sim`. When `active_mask` is provided,
cells outside kinetic active and buffer regions have their species and EM RHS
zeroed so masked exterior cells stay frozen.
"""
function compute_rhs!(
        sim;
        ext_em_bc_cb = nothing,
        ext_trace_bc_cb = nothing,
        rhs_post_cb = nothing,
        active_mask::Union{Nothing, AMReX.JliMultiFab} = nothing,
    )
    @timeit sim.timer "compute_moments" compute_moments!(sim.fields, sim.species_states, sim.grid)
    @timeit sim.timer "maxwell_rhs" maxwell_rhs!(
        sim.fields, sim.grid, sim.basis_f64;
        flux = sim.maxwell_flux, wpe_wce = sim.wpe_wce, bc_type = sim.bc_type,
        ext_em_bc_cb = ext_em_bc_cb,
    )
    if active_mask !== nothing
        _mask_em_rhs!(sim.fields, active_mask)
    end
    @timeit sim.timer "vlasov_rhs" for st in sim.species_states
        vlasov_rhs!(
            st, sim.fields, sim.grid, sim.basis;
            wpe_wce = sim.wpe_wce, bc_type = sim.bc_type,
            ext_trace_bc_cb = ext_trace_bc_cb,
            active_mask = active_mask,
        )
    end
    rhs_post_cb !== nothing && rhs_post_cb(sim)
    return nothing
end
