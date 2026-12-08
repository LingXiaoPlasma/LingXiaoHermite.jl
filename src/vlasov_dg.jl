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

struct _EMPatchViews{A}
    ex::A
    ey::A
    ez::A
    bx::A
    by::A
    bz::A
    b0x::A
    b0y::A
    b0z::A
    has_B0::Bool
end

@inline _scatter_dg!(rhs::AbstractArray{FT}, s_nodes::Tuple{}, dgs::Tuple{}, flux::FT, mp_off::Int, cs::Int, n::Int) where {FT} = nothing
@inline function _scatter_dg!(
        rhs::AbstractArray{FT},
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
        em,
        pr::_VlasovKernelParams{FT, M},
        ::Val{ND}, ::Val{P}, ::Val{Mode} = Val(:full),
    ) where {ND, FT <: AbstractFloat, P, M, Mode}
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
    if Mode === :full || Mode === :local
        has_b0 = em.has_B0
        @inbounds for s in 1:nn
            s_off = cell_off + (s - 1) * nh
            Ex = FT(em.ex[ig, jg, kg, s]) * pr.qm_om
            Ey = FT(em.ey[ig, jg, kg, s]) * pr.qm_om
            Ez = FT(em.ez[ig, jg, kg, s]) * pr.qm_om
            Bx = FT(em.bx[ig, jg, kg, s] + (has_b0 ? em.b0x[ig, jg, kg, s] : 0.0)) * pr.qm_om
            By = FT(em.by[ig, jg, kg, s] + (has_b0 ? em.b0y[ig, jg, kg, s] : 0.0)) * pr.qm_om
            Bz = FT(em.bz[ig, jg, kg, s] + (has_b0 ? em.b0z[ig, jg, kg, s] : 0.0)) * pr.qm_om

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
    else
        @inbounds for s in 1:nn
            s_off = cell_off + (s - 1) * nh
            @simd for h in 1:nh
                rhs[s_off + h] = zero(FT)
            end
        end
    end

    if Mode === :local
        return nothing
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
        em,
        pr::_VlasovKernelParams{FT, M}, valP::Val{P}, valMode::Val{Mode} = Val(:full),
    ) where {FT, M, P, Mode}
    @_cpu_batch for cell_id in 1:n_cells_tot
        _vlasov_cell_rhs!(
            cell_id, rhs, C, crates, sidx,
            x_lo_nbr, x_hi_nbr, nothing, nothing, nothing, nothing,
            Axp, Axn, nothing, nothing, nothing, nothing,
            em, pr, Val(1), valP, valMode,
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
        em,
        pr::_VlasovKernelParams{FT, M}, valP::Val{P}, valMode::Val{Mode} = Val(:full),
    ) where {FT, M, P, Mode}
    @_cpu_batch for cell_id in 1:n_cells_tot
        _vlasov_cell_rhs!(
            cell_id, rhs, C, crates, sidx,
            x_lo_nbr, x_hi_nbr, y_lo_nbr, y_hi_nbr, nothing, nothing,
            Axp, Axn, Ayp, Ayn, nothing, nothing,
            em, pr, Val(2), valP, valMode,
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
        em,
        pr::_VlasovKernelParams{FT, M}, valP::Val{P}, valMode::Val{Mode} = Val(:full),
    ) where {FT, M, P, Mode}
    @_cpu_batch for cell_id in 1:n_cells_tot
        _vlasov_cell_rhs!(
            cell_id, rhs, C, crates, sidx,
            x_lo_nbr, x_hi_nbr, y_lo_nbr, y_hi_nbr, z_lo_nbr, z_hi_nbr,
            Axp, Axn, Ayp, Ayn, Azp, Azn,
            em, pr, Val(3), valP, valMode,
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
        ::Val{ND}, ::Val{P}, ::Val{Mode} = Val(:full);
        b0x = bx, b0y = by, b0z = bz, has_B0::Bool = false,
    ) where {ND, FT <: AbstractFloat, P, Mode}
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

    em = ex === nothing ? nothing : _EMPatchViews(ex, ey, ez, bx, by, bz, b0x, b0y, b0z, has_B0)
    n_cells_tot = nx * ny * nz
    if ND == 1
        _vlasov_batch_1d!(
            n_cells_tot, rhs, C, sp.coll_rate, sp.sqrt_idx,
            patch.x_lo_nbr, patch.x_hi_nbr,
            sp.A_pos[1], sp.A_neg[1],
            em, pr, Val(P), Val(Mode),
        )
    elseif ND == 2
        _vlasov_batch_2d!(
            n_cells_tot, rhs, C, sp.coll_rate, sp.sqrt_idx,
            patch.x_lo_nbr, patch.x_hi_nbr, patch.y_lo_nbr, patch.y_hi_nbr,
            sp.A_pos[1], sp.A_neg[1], sp.A_pos[2], sp.A_neg[2],
            em, pr, Val(P), Val(Mode),
        )
    else
        _vlasov_batch_3d!(
            n_cells_tot, rhs, C, sp.coll_rate, sp.sqrt_idx,
            patch.x_lo_nbr, patch.x_hi_nbr, patch.y_lo_nbr, patch.y_hi_nbr, patch.z_lo_nbr, patch.z_hi_nbr,
            sp.A_pos[1], sp.A_neg[1], sp.A_pos[2], sp.A_neg[2], sp.A_pos[3], sp.A_neg[3],
            em, pr, Val(P), Val(Mode),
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

function _mask_vlasov_patch_rhs!(
        R::Array{FT, 5},
        active_mask::AMReX.JliMultiFab,
        mfi,
        rx::UnitRange{Int},
        ry::UnitRange{Int},
        rz::UnitRange{Int},
    ) where {FT <: AbstractFloat}
    cs_a = AMReX.iarray4(active_mask, mfi)
    nh, nn = size(R, 1), size(R, 2)
    ix0, jy0, kz0 = first(rx) - 1, first(ry) - 1, first(rz) - 1
    @inbounds for k in rz, j in ry, i in rx
        st_val = cs_a[i, j, k, 1]
        if !Bit.is_kinetic_active(st_val) && !Bit.is_kinetic_buffer(st_val)
            ix = i - ix0
            jy = j - jy0
            kz = k - kz0
            for s in 1:nn, h in 1:nh
                R[h, s, ix, jy, kz] = zero(FT)
            end
        end
    end
    return nothing
end

function _mask_em_rhs!(
        fields::MaxwellFields,
        active_mask::AMReX.JliMultiFab;
        glm_B::Bool = false,
        glm_E::Bool = false,
    )
    nn = fields.n_nodes
    AMReX.each_fab(fields.rhs_Ex) do mfi, vbx, rex
        rey = AMReX.array4(fields.rhs_Ey, mfi)
        rez = AMReX.array4(fields.rhs_Ez, mfi)
        rbx = AMReX.array4(fields.rhs_Bx, mfi)
        rby = AMReX.array4(fields.rhs_By, mfi)
        rbz = AMReX.array4(fields.rhs_Bz, mfi)
        rpsi = glm_B ? AMReX.array4(fields.rhs_psi_B, mfi) : rex
        rphi = glm_E ? AMReX.array4(fields.rhs_phi_E, mfi) : rex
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
                    glm_B && (rpsi[i, j, k, s] = 0.0)
                    glm_E && (rphi[i, j, k, s] = 0.0)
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
        bc_config::Union{Nothing, BoundaryConfig{ND}} = nothing,
        species_idx::Int = 1,
        ext_trace_bc_cb = nothing,
        active_mask::Union{Nothing, AMReX.JliMultiFab} = nothing,
    ) where {ND, FT <: AbstractFloat, P}
    exchange_face_traces!(state, grid; bc_type = bc_type, bc_config = bc_config, species_idx = species_idx, ext_trace_bc_cb = ext_trace_bc_cb)
    if grid.is_gpu
        _gpu_vlasov_rhs!(grid, state, fields, basis, wpe_wce, active_mask, Val(:full))
        return nothing
    end
    inv_dx = AMReX.inv_cell_sizes(grid, grid.coupling_level)
    sp = state.species
    has_B0 = fields.has_B0[]

    AMReX.each_fab(fields.Ex) do mfi, _, ex
        gidx = Int(AMReX.grid_index(mfi))
        patch = state.patches[state.patch_map[gidx]]
        ey = AMReX.array4(fields.Ey, mfi)
        ez = AMReX.array4(fields.Ez, mfi)
        bx = AMReX.array4(fields.Bx, mfi)
        by = AMReX.array4(fields.By, mfi)
        bz = AMReX.array4(fields.Bz, mfi)
        b0x = has_B0 ? AMReX.array4(fields.B0x, mfi) : bx
        b0y = has_B0 ? AMReX.array4(fields.B0y, mfi) : by
        b0z = has_B0 ? AMReX.array4(fields.B0z, mfi) : bz
        _vlasov_patch_rhs!(
            patch.rhs, patch.C,
            ex, ey, ez, bx, by, bz,
            patch, sp, basis, inv_dx, wpe_wce,
            Val(ND), Val(P), Val(:full);
            b0x = b0x, b0y = b0y, b0z = b0z, has_B0 = has_B0,
        )
        if active_mask !== nothing
            _mask_vlasov_patch_rhs!(patch.rhs, active_mask, mfi, patch.rx, patch.ry, patch.rz)
        end
    end
    return nothing
end

"""
    vlasov_streaming_rhs!(state::SpeciesState{ND, FT}, grid::HermiteGrid{ND}, basis::GLLBasis{P, FT};
                          bc_type=:outflow, ext_trace_bc_cb=nothing, active_mask=nothing)

Evaluate only the non-stiff spatial DG streaming and upwind face-penalty part of
the AW Hermite-DG Vlasov right-hand side into `patch.rhs`.
"""
function vlasov_streaming_rhs!(
        state::SpeciesState{ND, FT},
        grid::HermiteGrid{ND},
        basis::GLLBasis{P, FT};
        bc_type::Symbol = :outflow,
        bc_config::Union{Nothing, BoundaryConfig{ND}} = nothing,
        species_idx::Int = 1,
        ext_trace_bc_cb = nothing,
        active_mask::Union{Nothing, AMReX.JliMultiFab} = nothing,
    ) where {ND, FT <: AbstractFloat, P}
    exchange_face_traces!(state, grid; bc_type = bc_type, bc_config = bc_config, species_idx = species_idx, ext_trace_bc_cb = ext_trace_bc_cb)
    if grid.is_gpu
        _gpu_vlasov_rhs!(grid, state, nothing, basis, 1.0, active_mask, Val(:streaming))
        return nothing
    end
    inv_dx = AMReX.inv_cell_sizes(grid, grid.coupling_level)
    sp = state.species

    if active_mask === nothing
        for patch in state.patches
            _vlasov_patch_rhs!(
                patch.rhs, patch.C,
                nothing, nothing, nothing, nothing, nothing, nothing,
                patch, sp, basis, inv_dx, 1.0,
                Val(ND), Val(P), Val(:streaming),
            )
        end
    else
        AMReX.each_fab(active_mask) do mfi, _, _
            gidx = Int(AMReX.grid_index(mfi))
            patch = state.patches[state.patch_map[gidx]]
            _vlasov_patch_rhs!(
                patch.rhs, patch.C,
                nothing, nothing, nothing, nothing, nothing, nothing,
                patch, sp, basis, inv_dx, 1.0,
                Val(ND), Val(P), Val(:streaming),
            )
            _mask_vlasov_patch_rhs!(patch.rhs, active_mask, mfi, patch.rx, patch.ry, patch.rz)
        end
    end
    return nothing
end

"""
    vlasov_local_rhs!(state::SpeciesState{ND, FT}, fields::MaxwellFields{ND}, grid::HermiteGrid{ND};
                      wpe_wce=1.0, active_mask=nothing)

Evaluate only the stiff node-local Lorentz force and artificial collision operator
into `patch.rhs` (no spatial derivatives or trace exchange).
"""
function vlasov_local_rhs!(
        state::SpeciesState{ND, FT},
        fields::MaxwellFields{ND},
        grid::HermiteGrid{ND};
        wpe_wce::Float64 = 1.0,
        active_mask::Union{Nothing, AMReX.JliMultiFab} = nothing,
    ) where {ND, FT <: AbstractFloat}
    P = grid.P
    basis_dummy = gll_basis(Val(P), FT)
    if grid.is_gpu
        _gpu_vlasov_rhs!(grid, state, fields, basis_dummy, wpe_wce, active_mask, Val(:local))
        return nothing
    end
    inv_dx = AMReX.inv_cell_sizes(grid, grid.coupling_level)
    sp = state.species
    has_B0 = fields.has_B0[]

    AMReX.each_fab(fields.Ex) do mfi, _, ex
        gidx = Int(AMReX.grid_index(mfi))
        patch = state.patches[state.patch_map[gidx]]
        ey = AMReX.array4(fields.Ey, mfi)
        ez = AMReX.array4(fields.Ez, mfi)
        bx = AMReX.array4(fields.Bx, mfi)
        by = AMReX.array4(fields.By, mfi)
        bz = AMReX.array4(fields.Bz, mfi)
        b0x = has_B0 ? AMReX.array4(fields.B0x, mfi) : bx
        b0y = has_B0 ? AMReX.array4(fields.B0y, mfi) : by
        b0z = has_B0 ? AMReX.array4(fields.B0z, mfi) : bz
        _vlasov_patch_rhs!(
            patch.rhs, patch.C,
            ex, ey, ez, bx, by, bz,
            patch, sp, basis_dummy, inv_dx, wpe_wce,
            Val(ND), Val(P), Val(:local);
            b0x = b0x, b0y = b0y, b0z = b0z, has_B0 = has_B0,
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
        bc_config = sim.bc_config, ext_em_bc_cb = ext_em_bc_cb,
        glm_ch = sim.glm_ch, glm_cr = sim.glm_cr,
        glm_ce = sim.glm_ce, glm_ce_cr = sim.glm_ce_cr,
    )
    if active_mask !== nothing
        if sim.grid.is_gpu
            _gpu_mask_em_rhs!(sim.grid, sim.fields, active_mask, sim.glm_ch > 0.0, sim.glm_ce > 0.0)
        else
            _mask_em_rhs!(sim.fields, active_mask; glm_B = sim.glm_ch > 0.0, glm_E = sim.glm_ce > 0.0)
        end
    end
    @timeit sim.timer "vlasov_rhs" for (s_idx, st) in enumerate(sim.species_states)
        vlasov_rhs!(
            st, sim.fields, sim.grid, sim.basis;
            wpe_wce = sim.wpe_wce, bc_type = sim.bc_type,
            bc_config = sim.bc_config, species_idx = s_idx,
            ext_trace_bc_cb = ext_trace_bc_cb,
            active_mask = active_mask,
        )
    end
    rhs_post_cb !== nothing && rhs_post_cb(sim)
    return nothing
end

"""
    compute_explicit_rhs!(sim; active_mask=nothing, ...)

Evaluate the non-stiff explicit operator (Maxwell DG + Vlasov spatial streaming)
for IMEX and Strang-split time integrators.
"""
function compute_explicit_rhs!(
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
        bc_config = sim.bc_config, ext_em_bc_cb = ext_em_bc_cb,
        glm_ch = sim.glm_ch, glm_cr = sim.glm_cr,
        glm_ce = sim.glm_ce, glm_ce_cr = sim.glm_ce_cr,
    )
    if active_mask !== nothing
        if sim.grid.is_gpu
            _gpu_mask_em_rhs!(sim.grid, sim.fields, active_mask, sim.glm_ch > 0.0, sim.glm_ce > 0.0)
        else
            _mask_em_rhs!(sim.fields, active_mask; glm_B = sim.glm_ch > 0.0, glm_E = sim.glm_ce > 0.0)
        end
    end
    @timeit sim.timer "vlasov_streaming_rhs" for (s_idx, st) in enumerate(sim.species_states)
        vlasov_streaming_rhs!(
            st, sim.grid, sim.basis;
            bc_type = sim.bc_type, bc_config = sim.bc_config, species_idx = s_idx,
            ext_trace_bc_cb = ext_trace_bc_cb,
            active_mask = active_mask,
        )
    end
    rhs_post_cb !== nothing && rhs_post_cb(sim)
    return nothing
end

# ------------------------------------------------------------------------------
# Node-Local Stiff Implicit Solver: (I - dt_gamma * L_local(E, B)) C_new = C_rhs
# ------------------------------------------------------------------------------
@inline function _apply_vlasov_local_node!(
        y::AbstractVector{Float64},
        x::AbstractVector{Float64},
        crates::AbstractArray{FT, 3},
        sidx::AbstractVector{FT},
        Mx::Int, My::Int, Mz::Int,
        Ex::Float64, Ey::Float64, Ez::Float64,
        Bx::Float64, By::Float64, Bz::Float64,
        ux::Float64, uy::Float64, uz::Float64,
        inv_αx::Float64, inv_αy::Float64, inv_αz::Float64,
        r_zy::Float64, r_yz::Float64, diff_zy::Float64,
        r_xz::Float64, r_zx::Float64, diff_xz::Float64,
        r_yx::Float64, r_xy::Float64, diff_yx::Float64,
        dt_gamma::Float64,
    ) where {FT}
    MxMy = Mx * My
    sqrt2 = sqrt(2.0)
    Ex_eff = (Ex + uy * Bz - uz * By) * inv_αx
    Ey_eff = (Ey + uz * Bx - ux * Bz) * inv_αy
    Ez_eff = (Ez + ux * By - uy * Bx) * inv_αz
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
                lx = -Float64(crates[idx]) * x[idx]
                c_ey != 0.0 && (lx += c_ey * x[idx - Mx])
                c_ez != 0.0 && (lx += c_ez * x[idx - MxMy])
                c_bx_mm != 0.0 && (lx += c_bx_mm * x[idx - Mx - MxMy])
                c_bx_mp != 0.0 && (lx += c_bx_mp * x[idx - Mx + MxMy])
                c_bx_pm != 0.0 && (lx += c_bx_pm * x[idx + Mx - MxMy])
                if Mx >= 2
                    if n > 1
                        sn = Float64(sidx[n])
                        c_ex != 0.0 && (lx += c_ex * sn * x[idx - 1])
                        c_by_mm != 0.0 && (lx += c_by_mm * sn * x[idx - MxMy - 1])
                        c_by_pm != 0.0 && (lx += c_by_pm * sn * x[idx + MxMy - 1])
                        c_bz_mm != 0.0 && (lx += c_bz_mm * sn * x[idx - Mx - 1])
                        c_bz_nm != 0.0 && (lx += c_bz_nm * sn * x[idx + Mx - 1])
                    end
                    if n < Mx
                        sn1 = Float64(sidx[n + 1])
                        c_by_np != 0.0 && (lx += c_by_np * sn1 * x[idx - MxMy + 1])
                        c_bz_mn != 0.0 && (lx += c_bz_mn * sn1 * x[idx - Mx + 1])
                    end
                end
                y[idx] = x[idx] - dt_gamma * lx
            end
        end
    end
    return y
end

function _assemble_vlasov_local_matrix!(
        A::Matrix{Float64},
        Ex_raw::Float64, Ey_raw::Float64, Ez_raw::Float64,
        Bx_raw::Float64, By_raw::Float64, Bz_raw::Float64,
        sp::HermiteSpecies{FT},
        wpe_wce::Float64,
        dt_gamma::Float64,
    ) where {FT <: AbstractFloat}
    Mx, My, Mz = sp.M
    nh = Mx * My * Mz
    MxMy = Mx * My
    sidx = sp.sqrt_idx
    crates = sp.coll_rate

    qm_om = (Float64(sp.q) / Float64(sp.m)) / wpe_wce
    Ex, Ey, Ez = Ex_raw * qm_om, Ey_raw * qm_om, Ez_raw * qm_om
    Bx, By, Bz = Bx_raw * qm_om, By_raw * qm_om, Bz_raw * qm_om
    ux, uy, uz = Float64(sp.u[1]), Float64(sp.u[2]), Float64(sp.u[3])
    αx, αy, αz = Float64(sp.alpha[1]), Float64(sp.alpha[2]), Float64(sp.alpha[3])
    inv_αx, inv_αy, inv_αz = inv(αx), inv(αy), inv(αz)
    r_zy = αz * inv_αy; r_yz = αy * inv_αz; diff_zy = r_zy - r_yz
    r_xz = αx * inv_αz; r_zx = αz * inv_αx; diff_xz = r_xz - r_zx
    r_yx = αy * inv_αx; r_xy = αx * inv_αy; diff_yx = r_yx - r_xy

    sqrt2 = sqrt(2.0)
    Ex_eff = (Ex + uy * Bz - uz * By) * inv_αx
    Ey_eff = (Ey + uz * Bx - ux * Bz) * inv_αy
    Ez_eff = (Ez + ux * By - uy * Bx) * inv_αz
    c_ex = sqrt2 * Ex_eff
    has_Bx = Bx != 0.0
    has_By = By != 0.0
    has_Bz = Bz != 0.0

    fill!(A, 0.0)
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
                row = o_c + n
                A[row, row] = 1.0 + dt_gamma * Float64(crates[row])
                c_ey != 0.0 && (A[row, row - Mx] -= dt_gamma * c_ey)
                c_ez != 0.0 && (A[row, row - MxMy] -= dt_gamma * c_ez)
                c_bx_mm != 0.0 && (A[row, row - Mx - MxMy] -= dt_gamma * c_bx_mm)
                c_bx_mp != 0.0 && (A[row, row - Mx + MxMy] -= dt_gamma * c_bx_mp)
                c_bx_pm != 0.0 && (A[row, row + Mx - MxMy] -= dt_gamma * c_bx_pm)
                if Mx >= 2
                    if n > 1
                        sn = Float64(sidx[n])
                        c_ex != 0.0 && (A[row, row - 1] -= dt_gamma * c_ex * sn)
                        c_by_mm != 0.0 && (A[row, row - MxMy - 1] -= dt_gamma * c_by_mm * sn)
                        c_by_pm != 0.0 && (A[row, row + MxMy - 1] -= dt_gamma * c_by_pm * sn)
                        c_bz_mm != 0.0 && (A[row, row - Mx - 1] -= dt_gamma * c_bz_mm * sn)
                        c_bz_nm != 0.0 && (A[row, row + Mx - 1] -= dt_gamma * c_bz_nm * sn)
                    end
                    if n < Mx
                        sn1 = Float64(sidx[n + 1])
                        c_by_np != 0.0 && (A[row, row - MxMy + 1] -= dt_gamma * c_by_np * sn1)
                        c_bz_mn != 0.0 && (A[row, row - Mx + 1] -= dt_gamma * c_bz_mn * sn1)
                    end
                end
            end
        end
    end
    return A
end

struct _LocalGMRESScratch
    V::Matrix{Float64}
    H::Matrix{Float64}
    cs::Vector{Float64}
    sn::Vector{Float64}
    g::Vector{Float64}
    y::Vector{Float64}
    w::Vector{Float64}
    z::Vector{Float64}
    r::Vector{Float64}
    inv_diag::Vector{Float64}
    x::Vector{Float64}
    b::Vector{Float64}
end

function _LocalGMRESScratch(nh::Int, m::Int = 30)
    return _LocalGMRESScratch(
        zeros(Float64, nh, m + 1),
        zeros(Float64, m + 1, m),
        zeros(Float64, m),
        zeros(Float64, m),
        zeros(Float64, m + 1),
        zeros(Float64, m),
        zeros(Float64, nh),
        zeros(Float64, nh),
        zeros(Float64, nh),
        zeros(Float64, nh),
        zeros(Float64, nh),
        zeros(Float64, nh),
    )
end

function _gmres_vlasov_local!(
        sc::_LocalGMRESScratch,
        crates::AbstractArray{FT, 3}, sidx::AbstractVector{FT},
        Mx::Int, My::Int, Mz::Int,
        Ex::Float64, Ey::Float64, Ez::Float64,
        Bx::Float64, By::Float64, Bz::Float64,
        ux::Float64, uy::Float64, uz::Float64,
        inv_αx::Float64, inv_αy::Float64, inv_αz::Float64,
        r_zy::Float64, r_yz::Float64, diff_zy::Float64,
        r_xz::Float64, r_zx::Float64, diff_xz::Float64,
        r_yx::Float64, r_xy::Float64, diff_yx::Float64,
        dt_gamma::Float64;
        tol::Float64 = 1.0e-12,
        max_restarts::Int = 20,
    ) where {FT}
    nh = length(sc.x)
    mmax = size(sc.H, 2)
    b = sc.b
    x = sc.x
    inv_d = sc.inv_diag
    @inbounds for idx in 1:nh
        inv_d[idx] = 1.0 / (1.0 + dt_gamma * Float64(crates[idx]))
        x[idx] = b[idx] * inv_d[idx]
    end
    bnorm = max(1.0, norm(b))
    thr = tol * bnorm

    for _ in 1:max_restarts
        _apply_vlasov_local_node!(
            sc.w, x, crates, sidx, Mx, My, Mz,
            Ex, Ey, Ez, Bx, By, Bz, ux, uy, uz,
            inv_αx, inv_αy, inv_αz, r_zy, r_yz, diff_zy, r_xz, r_zx, diff_xz, r_yx, r_xy, diff_yx,
            dt_gamma,
        )
        @inbounds for idx in 1:nh
            sc.r[idx] = b[idx] - sc.w[idx]
        end
        beta = norm(sc.r)
        beta <= thr && return x

        V = sc.V
        H = sc.H
        g = sc.g
        fill!(g, 0.0)
        g[1] = beta
        inv_b = inv(beta)
        @inbounds for idx in 1:nh
            V[idx, 1] = sc.r[idx] * inv_b
        end

        k_last = 0
        for j in 1:mmax
            @inbounds for idx in 1:nh
                sc.z[idx] = V[idx, j] * inv_d[idx]
            end
            _apply_vlasov_local_node!(
                sc.w, sc.z, crates, sidx, Mx, My, Mz,
                Ex, Ey, Ez, Bx, By, Bz, ux, uy, uz,
                inv_αx, inv_αy, inv_αz, r_zy, r_yz, diff_zy, r_xz, r_zx, diff_xz, r_yx, r_xy, diff_yx,
                dt_gamma,
            )
            @inbounds for i in 1:j
                s = 0.0
                for idx in 1:nh
                    s += V[idx, i] * sc.w[idx]
                end
                H[i, j] = s
                for idx in 1:nh
                    sc.w[idx] -= s * V[idx, i]
                end
            end
            hn = norm(sc.w)
            H[j + 1, j] = hn
            if hn > 1.0e-30
                inv_h = inv(hn)
                @inbounds for idx in 1:nh
                    V[idx, j + 1] = sc.w[idx] * inv_h
                end
            end
            @inbounds for i in 1:(j - 1)
                h1 = H[i, j]
                h2 = H[i + 1, j]
                H[i, j] = sc.cs[i] * h1 + sc.sn[i] * h2
                H[i + 1, j] = -sc.sn[i] * h1 + sc.cs[i] * h2
            end
            hjj = H[j, j]
            hj1 = H[j + 1, j]
            denom = hypot(hjj, hj1)
            c_j = denom > 0.0 ? hjj / denom : 1.0
            s_j = denom > 0.0 ? hj1 / denom : 0.0
            sc.cs[j] = c_j
            sc.sn[j] = s_j
            H[j, j] = c_j * hjj + s_j * hj1
            H[j + 1, j] = 0.0
            g1 = g[j]
            g[j] = c_j * g1
            g[j + 1] = -s_j * g1
            k_last = j
            abs(g[j + 1]) <= thr && break
        end

        @inbounds for i in k_last:-1:1
            s = g[i]
            for l in (i + 1):k_last
                s -= H[i, l] * sc.y[l]
            end
            sc.y[i] = s / H[i, i]
        end
        @inbounds for j in 1:k_last
            yj = sc.y[j]
            for idx in 1:nh
                x[idx] += yj * V[idx, j] * inv_d[idx]
            end
        end
        abs(g[k_last + 1]) <= thr && return x
    end
    return x
end

@inline function _solve_vlasov_dense_cell!(
        cell_id::Int,
        C::AbstractArray{FT, 7},
        ex, ey, ez, bx, by, bz,
        b0x, b0y, b0z, has_B0::Bool,
        cs_a,
        rx::UnitRange{Int}, ry::UnitRange{Int}, rz::UnitRange{Int},
        nx::Int, ny::Int, nn::Int,
        sp::HermiteSpecies,
        wpe_wce::Float64,
        qm_om::Float64,
        ux::Float64, uy::Float64, uz::Float64,
        inv_αx::Float64, inv_αy::Float64, inv_αz::Float64,
        r_zy::Float64, r_yz::Float64, diff_zy::Float64,
        r_xz::Float64, r_zx::Float64, diff_xz::Float64,
        r_yx::Float64, r_xy::Float64, diff_yx::Float64,
        dt_gamma::Float64,
        A_bufs::Vector{Matrix{Float64}},
        rhs_bufs::Vector{Vector{Float64}},
        gmres_scs,
    ) where {FT <: AbstractFloat}
    rem1 = cell_id - 1
    ix = rem1 % nx + 1
    rem2 = rem1 ÷ nx
    jy = rem2 % ny + 1
    kz = rem2 ÷ ny + 1
    ig = first(rx) + ix - 1
    jg = first(ry) + jy - 1
    kg = first(rz) + kz - 1
    if cs_a !== nothing
        @inbounds st_val = cs_a[ig, jg, kg, 1]
        (!Bit.is_kinetic_active(st_val) && !Bit.is_kinetic_buffer(st_val)) && return nothing
    end
    Mx, My, Mz = sp.M
    nh = Mx * My * Mz
    MxMy = Mx * My
    crates = sp.coll_rate
    sidx = sp.sqrt_idx
    sqrt2 = sqrt(2.0)
    tid = Threads.threadid()
    cell_off = (cell_id - 1) * nn * nh
    @inbounds for s in 1:nn
        s_off = cell_off + (s - 1) * nh
        Ex_r = Float64(ex[ig, jg, kg, s])
        Ey_r = Float64(ey[ig, jg, kg, s])
        Ez_r = Float64(ez[ig, jg, kg, s])
        Bx_r = has_B0 ? Float64(bx[ig, jg, kg, s]) + Float64(b0x[ig, jg, kg, s]) : Float64(bx[ig, jg, kg, s])
        By_r = has_B0 ? Float64(by[ig, jg, kg, s]) + Float64(b0y[ig, jg, kg, s]) : Float64(by[ig, jg, kg, s])
        Bz_r = has_B0 ? Float64(bz[ig, jg, kg, s]) + Float64(b0z[ig, jg, kg, s]) : Float64(bz[ig, jg, kg, s])

        if Bx_r == 0.0 && By_r == 0.0 && Bz_r == 0.0
            if Ex_r == 0.0 && Ey_r == 0.0 && Ez_r == 0.0
                for idx in 1:nh
                    C[s_off + idx] /= FT(1.0 + dt_gamma * Float64(crates[idx]))
                end
            else
                Ex_eff = (Ex_r * qm_om) * inv_αx
                Ey_eff = (Ey_r * qm_om) * inv_αy
                Ez_eff = (Ez_r * qm_om) * inv_αz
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
        elseif nh <= 32
            A_buf = A_bufs[tid]
            rhs_buf = rhs_bufs[tid]
            for idx in 1:nh
                rhs_buf[idx] = Float64(C[s_off + idx])
            end
            _assemble_vlasov_local_matrix!(A_buf, Ex_r, Ey_r, Ez_r, Bx_r, By_r, Bz_r, sp, wpe_wce, dt_gamma)
            F = lu!(A_buf)
            ldiv!(F, rhs_buf)
            for idx in 1:nh
                C[s_off + idx] = FT(rhs_buf[idx])
            end
        else
            gmres_sc = gmres_scs[tid]
            for idx in 1:nh
                gmres_sc.b[idx] = Float64(C[s_off + idx])
            end
            _gmres_vlasov_local!(
                gmres_sc, crates, sidx, Mx, My, Mz,
                Ex_r * qm_om, Ey_r * qm_om, Ez_r * qm_om,
                Bx_r * qm_om, By_r * qm_om, Bz_r * qm_om,
                ux, uy, uz, inv_αx, inv_αy, inv_αz,
                r_zy, r_yz, diff_zy, r_xz, r_zx, diff_xz, r_yx, r_xy, diff_yx,
                dt_gamma,
            )
            for idx in 1:nh
                C[s_off + idx] = FT(gmres_sc.x[idx])
            end
        end
    end
    return nothing
end

function _solve_vlasov_local_implicit!(
        state::SpeciesState{ND, FT},
        fields::MaxwellFields{ND},
        grid::HermiteGrid{ND},
        dt_gamma::Float64;
        wpe_wce::Float64 = 1.0,
        active_mask::Union{Nothing, AMReX.JliMultiFab} = nothing,
    ) where {ND, FT <: AbstractFloat}
    dt_gamma == 0.0 && return nothing
    if grid.is_gpu
        _gpu_solve_vlasov_local_implicit!(grid, state, fields, dt_gamma, wpe_wce, active_mask)
        return nothing
    end
    sp = state.species
    Mx, My, Mz = sp.M
    nh = Mx * My * Mz
    nn = grid.P^ND

    qm_om = (Float64(sp.q) / Float64(sp.m)) / wpe_wce
    ux, uy, uz = Float64(sp.u[1]), Float64(sp.u[2]), Float64(sp.u[3])
    αx, αy, αz = Float64(sp.alpha[1]), Float64(sp.alpha[2]), Float64(sp.alpha[3])
    inv_αx, inv_αy, inv_αz = inv(αx), inv(αy), inv(αz)
    r_zy = αz * inv_αy; r_yz = αy * inv_αz; diff_zy = r_zy - r_yz
    r_xz = αx * inv_αz; r_zx = αz * inv_αx; diff_xz = r_xz - r_zx
    r_yx = αy * inv_αx; r_xy = αx * inv_αy; diff_yx = r_yx - r_xy

    nt = Threads.maxthreadid()
    A_bufs = [nh <= 32 ? zeros(Float64, nh, nh) : zeros(Float64, 0, 0) for _ in 1:nt]
    rhs_bufs = [nh <= 32 ? zeros(Float64, nh) : zeros(Float64, 0) for _ in 1:nt]
    gmres_scs = nh > 32 ? [_LocalGMRESScratch(nh) for _ in 1:nt] : nothing
    has_B0 = fields.has_B0[]

    AMReX.each_fab(fields.Ex) do mfi, _, ex
        gidx = Int(AMReX.grid_index(mfi))
        patch = state.patches[state.patch_map[gidx]]
        ey = AMReX.array4(fields.Ey, mfi)
        ez = AMReX.array4(fields.Ez, mfi)
        bx = AMReX.array4(fields.Bx, mfi)
        by = AMReX.array4(fields.By, mfi)
        bz = AMReX.array4(fields.Bz, mfi)
        b0x = has_B0 ? AMReX.array4(fields.B0x, mfi) : bx
        b0y = has_B0 ? AMReX.array4(fields.B0y, mfi) : by
        b0z = has_B0 ? AMReX.array4(fields.B0z, mfi) : bz
        cs_a = active_mask !== nothing ? AMReX.iarray4(active_mask, mfi) : nothing

        rx, ry, rz = patch.rx, patch.ry, patch.rz
        nx, ny, nz = length(rx), length(ry), length(rz)
        C = patch.C
        n_cells = nx * ny * nz

        @_cpu_batch for cell_id in 1:n_cells
            _solve_vlasov_dense_cell!(
                cell_id, C, ex, ey, ez, bx, by, bz, b0x, b0y, b0z, has_B0, cs_a,
                rx, ry, rz, nx, ny, nn, sp, wpe_wce, qm_om,
                ux, uy, uz, inv_αx, inv_αy, inv_αz,
                r_zy, r_yz, diff_zy, r_xz, r_zx, diff_xz, r_yx, r_xy, diff_yx,
                dt_gamma, A_bufs, rhs_bufs, gmres_scs,
            )
        end
    end
    return nothing
end

# ------------------------------------------------------------------------------
# Compressed SparseSpeciesState Vlasov RHS & Node-Local Implicit Solver
# ------------------------------------------------------------------------------

@muladd @inline function _vlasov_sparse_cell_rhs!(
        cell_id::Int,
        rhs::AbstractArray{FT, 5},
        C::AbstractArray{FT, 5},
        crates::AbstractVector{FT},
        sidx::AbstractVector{FT},
        tbl::SparseModeTable,
        x_lo_nbr::AbstractArray{FT, 4},
        x_hi_nbr::AbstractArray{FT, 4},
        y_lo_nbr,
        y_hi_nbr,
        z_lo_nbr,
        z_hi_nbr,
        ap_x::AbstractVector{Matrix{FT}}, an_x::AbstractVector{Matrix{FT}},
        ap_y, an_y,
        ap_z, an_z,
        em::Union{Nothing, _EMPatchViews},
        pr::_VlasovKernelParams{FT, M},
        ::Val{ND}, ::Val{P}, ::Val{Mode} = Val(:full),
    ) where {ND, FT <: AbstractFloat, P, M, Mode}
    nx, ny, nz = pr.nx, pr.ny, pr.nz
    rem1 = cell_id - 1
    ix = rem1 % nx + 1
    rem2 = rem1 ÷ nx
    jy = rem2 % ny + 1
    kz = rem2 ÷ ny + 1
    ig = pr.ix0 + ix
    jg = pr.jy0 + jy
    kg = pr.kz0 + kz

    nh = tbl.n_modes
    nn = P^ND
    cell_lin = (ix - 1) + nx * ((jy - 1) + ny * (kz - 1))
    cell_off = cell_lin * nn * nh
    sqrt2 = FT(sqrt(2.0))
    modes = tbl.modes
    xm, xp = tbl.xm, tbl.xp
    ym, yp = tbl.ym, tbl.yp
    zm, zp = tbl.zm, tbl.zp

    if Mode === :full || Mode === :local
        mm_yz, mp_yz, pm_yz = tbl.mm_yz, tbl.mp_yz, tbl.pm_yz
        mm_xz, np_xz, pm_xz = tbl.mm_xz, tbl.np_xz, tbl.pm_xz
        mm_yx, nm_yx, mn_yx = tbl.mm_yx, tbl.nm_yx, tbl.mn_yx
        ex = em.ex; ey = em.ey; ez = em.ez
        bx = em.bx; by = em.by; bz = em.bz
        b0x = em.b0x; b0y = em.b0y; b0z = em.b0z
        has_B0 = em.has_B0
        @inbounds for s in 1:nn
            s_off = cell_off + (s - 1) * nh
            Ex = FT(ex[ig, jg, kg, s]) * pr.qm_om
            Ey = FT(ey[ig, jg, kg, s]) * pr.qm_om
            Ez = FT(ez[ig, jg, kg, s]) * pr.qm_om
            Bx_tot = has_B0 ? (FT(bx[ig, jg, kg, s]) + FT(b0x[ig, jg, kg, s])) : FT(bx[ig, jg, kg, s])
            By_tot = has_B0 ? (FT(by[ig, jg, kg, s]) + FT(b0y[ig, jg, kg, s])) : FT(by[ig, jg, kg, s])
            Bz_tot = has_B0 ? (FT(bz[ig, jg, kg, s]) + FT(b0z[ig, jg, kg, s])) : FT(bz[ig, jg, kg, s])
            Bx = Bx_tot * pr.qm_om
            By = By_tot * pr.qm_om
            Bz = Bz_tot * pr.qm_om

            Ex_eff = (Ex + pr.uy * Bz - pr.uz * By) * pr.inv_αx
            Ey_eff = (Ey + pr.uz * Bx - pr.ux * Bz) * pr.inv_αy
            Ez_eff = (Ez + pr.ux * By - pr.uy * Bx) * pr.inv_αz
            c_ex0 = sqrt2 * Ex_eff
            c_ey0 = sqrt2 * Ey_eff
            c_ez0 = sqrt2 * Ez_eff
            has_Bx = Bx != zero(FT)
            has_By = By != zero(FT)
            has_Bz = Bz != zero(FT)

            for h in 1:nh
                n, m, p = modes[h]
                acc = -crates[h] * C[s_off + h]
                xm[h] > 0 && (acc += (c_ex0 * sidx[n + 1]) * C[s_off + xm[h]])
                ym[h] > 0 && (acc += (c_ey0 * sidx[m + 1]) * C[s_off + ym[h]])
                zm[h] > 0 && (acc += (c_ez0 * sidx[p + 1]) * C[s_off + zm[h]])
                if has_Bx
                    if mm_yz[h] > 0 && pr.diff_zy != zero(FT)
                        acc += Bx * (sidx[m + 1] * sidx[p + 1] * pr.diff_zy) * C[s_off + mm_yz[h]]
                    end
                    mp_yz[h] > 0 && (acc += Bx * (sidx[m + 1] * sidx[p + 2] * pr.r_zy) * C[s_off + mp_yz[h]])
                    pm_yz[h] > 0 && (acc -= Bx * (sidx[m + 2] * sidx[p + 1] * pr.r_yz) * C[s_off + pm_yz[h]])
                end
                if has_By
                    if mm_xz[h] > 0 && pr.diff_xz != zero(FT)
                        acc += By * (sidx[n + 1] * sidx[p + 1] * pr.diff_xz) * C[s_off + mm_xz[h]]
                    end
                    np_xz[h] > 0 && (acc += By * (sidx[n + 2] * sidx[p + 1] * pr.r_xz) * C[s_off + np_xz[h]])
                    pm_xz[h] > 0 && (acc -= By * (sidx[n + 1] * sidx[p + 2] * pr.r_zx) * C[s_off + pm_xz[h]])
                end
                if has_Bz
                    if mm_yx[h] > 0 && pr.diff_yx != zero(FT)
                        acc += Bz * (sidx[n + 1] * sidx[m + 1] * pr.diff_yx) * C[s_off + mm_yx[h]]
                    end
                    nm_yx[h] > 0 && (acc += Bz * (sidx[n + 1] * sidx[m + 2] * pr.r_yx) * C[s_off + nm_yx[h]])
                    mn_yx[h] > 0 && (acc -= Bz * (sidx[n + 2] * sidx[m + 1] * pr.r_xy) * C[s_off + mn_yx[h]])
                end
                rhs[s_off + h] = acc
            end
        end
    else
        @inbounds for s in 1:nn
            s_off = cell_off + (s - 1) * nh
            @simd for h in 1:nh
                rhs[s_off + h] = zero(FT)
            end
        end
    end

    if Mode === :local
        return nothing
    end

    # Spatial streaming along x
    @inbounds begin
        nf_x = ND == 1 ? 1 : P^(ND - 1)
        has_xr = ix < nx
        has_xl = ix > 1
        ux = pr.ux
        αx_sh = pr.αx_sh
        fibs_x = tbl.fibers_x
        for f in 1:nf_x
            if P > 1
                s_nodes = ntuple(ax -> _face_to_vol_node(1, ax, f, P, Val(ND)), Val(P))
                for g in 1:P
                    s_g = s_nodes[g]
                    dgs = ntuple(ax -> pr.two_inv_dx * pr.D[ax, g], Val(P))
                    s_g_off = cell_off + (s_g - 1) * nh
                    for h in 1:nh
                        n = modes[h][1]
                        flux = ux * C[s_g_off + h]
                        xm[h] > 0 && (flux += αx_sh * sidx[n + 1] * C[s_g_off + xm[h]])
                        xp[h] > 0 && (flux += αx_sh * sidx[n + 2] * C[s_g_off + xp[h]])
                        _scatter_dg!(rhs, s_nodes, dgs, flux, cell_off, nh, h)
                    end
                end
            end
            s_lo = _face_to_vol_node(1, 1, f, P, Val(ND))
            s_hi = _face_to_vol_node(1, P, f, P, Val(ND))
            hi_off = cell_off + (s_hi - 1) * nh
            lo_off = cell_off + (s_lo - 1) * nh
            r_cell_off = (cell_lin + 1) * nn * nh + (s_lo - 1) * nh
            l_cell_off = (cell_lin - 1) * nn * nh + (s_hi - 1) * nh
            nbr_x_off = ((f - 1) + nf_x * ((jy - 1) + ny * (kz - 1))) * nh
            for fib in fibs_x
                L = length(fib)
                Ap = ap_x[L]; An = an_x[L]
                for b in 1:L
                    hb = fib[b]
                    c_r = has_xr ? C[r_cell_off + hb] : x_hi_nbr[nbr_x_off + hb]
                    c_l = has_xl ? C[l_cell_off + hb] : x_lo_nbr[nbr_x_off + hb]
                    diff_r = -pr.fac_x_hi * (c_r - C[hi_off + hb])
                    diff_l = pr.fac_x_lo * (c_l - C[lo_off + hb])
                    for a in 1:L
                        ha = fib[a]
                        rhs[hi_off + ha] += An[a, b] * diff_r
                        rhs[lo_off + ha] += Ap[a, b] * diff_l
                    end
                end
            end
        end
    end

    # Spatial streaming along y
    if ND >= 2
        @inbounds begin
            nf_y = P^(ND - 1)
            has_yr = jy < ny
            has_yl = jy > 1
            uy = pr.uy
            αy_sh = pr.αy_sh
            fibs_y = tbl.fibers_y
            ynbr_base = nx * (kz - 1)
            for f in 1:nf_y
                if P > 1
                    s_nodes = ntuple(ay -> _face_to_vol_node(2, ay, f, P, Val(ND)), Val(P))
                    for g in 1:P
                        s_g = s_nodes[g]
                        dgs = ntuple(ay -> pr.two_inv_dy * pr.D[ay, g], Val(P))
                        s_g_off = cell_off + (s_g - 1) * nh
                        for h in 1:nh
                            m = modes[h][2]
                            flux = uy * C[s_g_off + h]
                            ym[h] > 0 && (flux += αy_sh * sidx[m + 1] * C[s_g_off + ym[h]])
                            yp[h] > 0 && (flux += αy_sh * sidx[m + 2] * C[s_g_off + yp[h]])
                            _scatter_dg!(rhs, s_nodes, dgs, flux, cell_off, nh, h)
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
                for fib in fibs_y
                    L = length(fib)
                    Ap = ap_y[L]; An = an_y[L]
                    for b in 1:L
                        hb = fib[b]
                        c_r = has_yr ? C[r_cell_off + hb] : y_hi_nbr[nbr_y_off + hb]
                        c_l = has_yl ? C[l_cell_off + hb] : y_lo_nbr[nbr_y_off + hb]
                        diff_r = -pr.fac_y_hi * (c_r - C[hi_off + hb])
                        diff_l = pr.fac_y_lo * (c_l - C[lo_off + hb])
                        for a in 1:L
                            ha = fib[a]
                            rhs[hi_off + ha] += An[a, b] * diff_r
                            rhs[lo_off + ha] += Ap[a, b] * diff_l
                        end
                    end
                end
            end
        end
    end

    # Spatial streaming along z
    if ND == 3
        @inbounds begin
            nf_z = P * P
            has_zr = kz < nz
            has_zl = kz > 1
            uz = pr.uz
            αz_sh = pr.αz_sh
            fibs_z = tbl.fibers_z
            znbr_base = (ix - 1) + nx * (jy - 1)
            for f in 1:nf_z
                if P > 1
                    s_nodes = ntuple(az -> _face_to_vol_node(3, az, f, P, Val(3)), Val(P))
                    for g in 1:P
                        s_g = s_nodes[g]
                        dgs = ntuple(az -> pr.two_inv_dz * pr.D[az, g], Val(P))
                        s_g_off = cell_off + (s_g - 1) * nh
                        for h in 1:nh
                            p = modes[h][3]
                            flux = uz * C[s_g_off + h]
                            zm[h] > 0 && (flux += αz_sh * sidx[p + 1] * C[s_g_off + zm[h]])
                            zp[h] > 0 && (flux += αz_sh * sidx[p + 2] * C[s_g_off + zp[h]])
                            _scatter_dg!(rhs, s_nodes, dgs, flux, cell_off, nh, h)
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
                for fib in fibs_z
                    L = length(fib)
                    Ap = ap_z[L]; An = an_z[L]
                    for b in 1:L
                        hb = fib[b]
                        c_r = has_zr ? C[r_cell_off + hb] : z_hi_nbr[nbr_z_off + hb]
                        c_l = has_zl ? C[l_cell_off + hb] : z_lo_nbr[nbr_z_off + hb]
                        diff_r = -pr.fac_z_hi * (c_r - C[hi_off + hb])
                        diff_l = pr.fac_z_lo * (c_l - C[lo_off + hb])
                        for a in 1:L
                            ha = fib[a]
                            rhs[hi_off + ha] += An[a, b] * diff_r
                            rhs[lo_off + ha] += Ap[a, b] * diff_l
                        end
                    end
                end
            end
        end
    end
    return nothing
end

function _vlasov_sparse_patch_rhs!(
        rhs::Array{FT, 5},
        C::Array{FT, 5},
        ex, ey, ez, bx, by, bz,
        patch::SparseSpeciesPatch{ND, FT},
        state::SparseSpeciesState{ND, FT},
        basis::GLLBasis{P, FT},
        inv_dx::NTuple{3, Float64},
        wpe_wce::Float64,
        ::Val{ND}, ::Val{P}, ::Val{Mode} = Val(:full);
        b0x = bx, b0y = by, b0z = bz, has_B0::Bool = false,
    ) where {ND, FT <: AbstractFloat, P, Mode}
    sp = state.species
    tbl = state.table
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
    crates = state.coll_rate_1d
    sidx = sp.sqrt_idx
    ap_x, an_x = state.A_pos_fib[1], state.A_neg_fib[1]
    ap_y = ND >= 2 ? state.A_pos_fib[2] : nothing
    an_y = ND >= 2 ? state.A_neg_fib[2] : nothing
    ap_z = ND == 3 ? state.A_pos_fib[3] : nothing
    an_z = ND == 3 ? state.A_neg_fib[3] : nothing
    em = ex === nothing ? nothing : _EMPatchViews(ex, ey, ez, bx, by, bz, b0x, b0y, b0z, has_B0)
    @_cpu_batch for cell_id in 1:n_cells_tot
        _vlasov_sparse_cell_rhs!(
            cell_id, rhs, C, crates, sidx, tbl,
            patch.x_lo_nbr, patch.x_hi_nbr, patch.y_lo_nbr, patch.y_hi_nbr, patch.z_lo_nbr, patch.z_hi_nbr,
            ap_x, an_x, ap_y, an_y, ap_z, an_z,
            em, pr, Val(ND), Val(P), Val(Mode),
        )
    end
    return nothing
end

function vlasov_rhs!(
        state::SparseSpeciesState{ND, FT},
        fields::MaxwellFields{ND},
        grid::HermiteGrid{ND},
        basis::GLLBasis{P, FT};
        wpe_wce::Float64 = 1.0,
        bc_type::Symbol = :outflow,
        bc_config::Union{Nothing, BoundaryConfig{ND}} = nothing,
        species_idx::Int = 1,
        ext_trace_bc_cb = nothing,
        active_mask::Union{Nothing, AMReX.JliMultiFab} = nothing,
    ) where {ND, FT <: AbstractFloat, P}
    exchange_face_traces!(state, grid; bc_type = bc_type, bc_config = bc_config, species_idx = species_idx, ext_trace_bc_cb = ext_trace_bc_cb)
    if grid.is_gpu
        _gpu_vlasov_rhs!(grid, state, fields, basis, wpe_wce, active_mask, Val(:full))
        return nothing
    end
    inv_dx = AMReX.inv_cell_sizes(grid, grid.coupling_level)
    has_B0 = fields.has_B0[]
    AMReX.each_fab(fields.Ex) do mfi, _, ex
        gidx = Int(AMReX.grid_index(mfi))
        patch = state.patches[state.patch_map[gidx]]
        ey = AMReX.array4(fields.Ey, mfi)
        ez = AMReX.array4(fields.Ez, mfi)
        bx = AMReX.array4(fields.Bx, mfi)
        by = AMReX.array4(fields.By, mfi)
        bz = AMReX.array4(fields.Bz, mfi)
        b0x = has_B0 ? AMReX.array4(fields.B0x, mfi) : bx
        b0y = has_B0 ? AMReX.array4(fields.B0y, mfi) : by
        b0z = has_B0 ? AMReX.array4(fields.B0z, mfi) : bz
        _vlasov_sparse_patch_rhs!(
            patch.rhs, patch.C, ex, ey, ez, bx, by, bz,
            patch, state, basis, inv_dx, wpe_wce, Val(ND), Val(P), Val(:full);
            b0x = b0x, b0y = b0y, b0z = b0z, has_B0 = has_B0,
        )
        if active_mask !== nothing
            _mask_vlasov_patch_rhs!(patch.rhs, active_mask, mfi, patch.rx, patch.ry, patch.rz)
        end
    end
    return nothing
end

function vlasov_streaming_rhs!(
        state::SparseSpeciesState{ND, FT},
        grid::HermiteGrid{ND},
        basis::GLLBasis{P, FT};
        bc_type::Symbol = :outflow,
        bc_config::Union{Nothing, BoundaryConfig{ND}} = nothing,
        species_idx::Int = 1,
        ext_trace_bc_cb = nothing,
        active_mask::Union{Nothing, AMReX.JliMultiFab} = nothing,
    ) where {ND, FT <: AbstractFloat, P}
    exchange_face_traces!(state, grid; bc_type = bc_type, bc_config = bc_config, species_idx = species_idx, ext_trace_bc_cb = ext_trace_bc_cb)
    if grid.is_gpu
        _gpu_vlasov_rhs!(grid, state, nothing, basis, 1.0, active_mask, Val(:streaming))
        return nothing
    end
    inv_dx = AMReX.inv_cell_sizes(grid, grid.coupling_level)
    if active_mask === nothing
        for patch in state.patches
            _vlasov_sparse_patch_rhs!(
                patch.rhs, patch.C, nothing, nothing, nothing, nothing, nothing, nothing,
                patch, state, basis, inv_dx, 1.0, Val(ND), Val(P), Val(:streaming),
            )
        end
    else
        AMReX.each_fab(active_mask) do mfi, _, _
            gidx = Int(AMReX.grid_index(mfi))
            patch = state.patches[state.patch_map[gidx]]
            _vlasov_sparse_patch_rhs!(
                patch.rhs, patch.C, nothing, nothing, nothing, nothing, nothing, nothing,
                patch, state, basis, inv_dx, 1.0, Val(ND), Val(P), Val(:streaming),
            )
            _mask_vlasov_patch_rhs!(patch.rhs, active_mask, mfi, patch.rx, patch.ry, patch.rz)
        end
    end
    return nothing
end

function vlasov_local_rhs!(
        state::SparseSpeciesState{ND, FT},
        fields::MaxwellFields{ND},
        grid::HermiteGrid{ND};
        wpe_wce::Float64 = 1.0,
        active_mask::Union{Nothing, AMReX.JliMultiFab} = nothing,
    ) where {ND, FT <: AbstractFloat}
    P = grid.P
    basis_dummy = gll_basis(Val(P), FT)
    if grid.is_gpu
        _gpu_vlasov_rhs!(grid, state, fields, basis_dummy, wpe_wce, active_mask, Val(:local))
        return nothing
    end
    inv_dx = AMReX.inv_cell_sizes(grid, grid.coupling_level)
    has_B0 = fields.has_B0[]
    AMReX.each_fab(fields.Ex) do mfi, _, ex
        gidx = Int(AMReX.grid_index(mfi))
        patch = state.patches[state.patch_map[gidx]]
        ey = AMReX.array4(fields.Ey, mfi)
        ez = AMReX.array4(fields.Ez, mfi)
        bx = AMReX.array4(fields.Bx, mfi)
        by = AMReX.array4(fields.By, mfi)
        bz = AMReX.array4(fields.Bz, mfi)
        b0x = has_B0 ? AMReX.array4(fields.B0x, mfi) : bx
        b0y = has_B0 ? AMReX.array4(fields.B0y, mfi) : by
        b0z = has_B0 ? AMReX.array4(fields.B0z, mfi) : bz
        _vlasov_sparse_patch_rhs!(
            patch.rhs, patch.C, ex, ey, ez, bx, by, bz,
            patch, state, basis_dummy, inv_dx, wpe_wce, Val(ND), Val(P), Val(:local);
            b0x = b0x, b0y = b0y, b0z = b0z, has_B0 = has_B0,
        )
        if active_mask !== nothing
            _mask_vlasov_patch_rhs!(patch.rhs, active_mask, mfi, patch.rx, patch.ry, patch.rz)
        end
    end
    return nothing
end

function _assemble_vlasov_sparse_local_matrix!(
        A::Matrix{Float64},
        Ex_raw::Float64, Ey_raw::Float64, Ez_raw::Float64,
        Bx_raw::Float64, By_raw::Float64, Bz_raw::Float64,
        state::SparseSpeciesState,
        wpe_wce::Float64,
        dt_gamma::Float64,
    )
    sp = state.species
    tbl = state.table
    nh = tbl.n_modes
    modes = tbl.modes
    sidx = sp.sqrt_idx
    crates = state.coll_rate_1d

    qm_om = (Float64(sp.q) / Float64(sp.m)) / wpe_wce
    Ex, Ey, Ez = Ex_raw * qm_om, Ey_raw * qm_om, Ez_raw * qm_om
    Bx, By, Bz = Bx_raw * qm_om, By_raw * qm_om, Bz_raw * qm_om
    ux, uy, uz = Float64(sp.u[1]), Float64(sp.u[2]), Float64(sp.u[3])
    αx, αy, αz = Float64(sp.alpha[1]), Float64(sp.alpha[2]), Float64(sp.alpha[3])
    inv_αx, inv_αy, inv_αz = inv(αx), inv(αy), inv(αz)
    r_zy = αz * inv_αy; r_yz = αy * inv_αz; diff_zy = r_zy - r_yz
    r_xz = αx * inv_αz; r_zx = αz * inv_αx; diff_xz = r_xz - r_zx
    r_yx = αy * inv_αx; r_xy = αx * inv_αy; diff_yx = r_yx - r_xy

    sqrt2 = sqrt(2.0)
    c_ex0 = sqrt2 * (Ex + uy * Bz - uz * By) * inv_αx
    c_ey0 = sqrt2 * (Ey + uz * Bx - ux * Bz) * inv_αy
    c_ez0 = sqrt2 * (Ez + ux * By - uy * Bx) * inv_αz
    has_Bx = Bx != 0.0; has_By = By != 0.0; has_Bz = Bz != 0.0

    fill!(A, 0.0)
    xm, ym, zm = tbl.xm, tbl.ym, tbl.zm
    mm_yz, mp_yz, pm_yz = tbl.mm_yz, tbl.mp_yz, tbl.pm_yz
    mm_xz, np_xz, pm_xz = tbl.mm_xz, tbl.np_xz, tbl.pm_xz
    mm_yx, nm_yx, mn_yx = tbl.mm_yx, tbl.nm_yx, tbl.mn_yx
    @inbounds for h in 1:nh
        n, m, p = modes[h]
        A[h, h] = 1.0 + dt_gamma * Float64(crates[h])
        xm[h] > 0 && c_ex0 != 0.0 && (A[h, xm[h]] -= dt_gamma * c_ex0 * Float64(sidx[n + 1]))
        ym[h] > 0 && c_ey0 != 0.0 && (A[h, ym[h]] -= dt_gamma * c_ey0 * Float64(sidx[m + 1]))
        zm[h] > 0 && c_ez0 != 0.0 && (A[h, zm[h]] -= dt_gamma * c_ez0 * Float64(sidx[p + 1]))
        if has_Bx
            mm_yz[h] > 0 && diff_zy != 0.0 && (A[h, mm_yz[h]] -= dt_gamma * Bx * Float64(sidx[m + 1] * sidx[p + 1]) * diff_zy)
            mp_yz[h] > 0 && (A[h, mp_yz[h]] -= dt_gamma * Bx * Float64(sidx[m + 1] * sidx[p + 2]) * r_zy)
            pm_yz[h] > 0 && (A[h, pm_yz[h]] += dt_gamma * Bx * Float64(sidx[m + 2] * sidx[p + 1]) * r_yz)
        end
        if has_By
            mm_xz[h] > 0 && diff_xz != 0.0 && (A[h, mm_xz[h]] -= dt_gamma * By * Float64(sidx[n + 1] * sidx[p + 1]) * diff_xz)
            np_xz[h] > 0 && (A[h, np_xz[h]] -= dt_gamma * By * Float64(sidx[n + 2] * sidx[p + 1]) * r_xz)
            pm_xz[h] > 0 && (A[h, pm_xz[h]] += dt_gamma * By * Float64(sidx[n + 1] * sidx[p + 2]) * r_zx)
        end
        if has_Bz
            mm_yx[h] > 0 && diff_yx != 0.0 && (A[h, mm_yx[h]] -= dt_gamma * Bz * Float64(sidx[n + 1] * sidx[m + 1]) * diff_yx)
            nm_yx[h] > 0 && (A[h, nm_yx[h]] -= dt_gamma * Bz * Float64(sidx[n + 1] * sidx[m + 2]) * r_yx)
            mn_yx[h] > 0 && (A[h, mn_yx[h]] += dt_gamma * Bz * Float64(sidx[n + 2] * sidx[m + 1]) * r_xy)
        end
    end
    return A
end

@inline function _apply_vlasov_sparse_local_node!(
        y::AbstractVector{Float64},
        x::AbstractVector{Float64},
        crates::Vector{FT},
        sidx::Vector{FT},
        tbl::SparseModeTable,
        Ex::Float64, Ey::Float64, Ez::Float64,
        Bx::Float64, By::Float64, Bz::Float64,
        ux::Float64, uy::Float64, uz::Float64,
        inv_αx::Float64, inv_αy::Float64, inv_αz::Float64,
        r_zy::Float64, r_yz::Float64, diff_zy::Float64,
        r_xz::Float64, r_zx::Float64, diff_xz::Float64,
        r_yx::Float64, r_xy::Float64, diff_yx::Float64,
        dt_gamma::Float64,
    ) where {FT}
    nh = tbl.n_modes
    modes = tbl.modes
    sqrt2 = sqrt(2.0)
    c_ex0 = sqrt2 * (Ex + uy * Bz - uz * By) * inv_αx
    c_ey0 = sqrt2 * (Ey + uz * Bx - ux * Bz) * inv_αy
    c_ez0 = sqrt2 * (Ez + ux * By - uy * Bx) * inv_αz
    has_Bx = Bx != 0.0; has_By = By != 0.0; has_Bz = Bz != 0.0
    xm, ym, zm = tbl.xm, tbl.ym, tbl.zm
    mm_yz, mp_yz, pm_yz = tbl.mm_yz, tbl.mp_yz, tbl.pm_yz
    mm_xz, np_xz, pm_xz = tbl.mm_xz, tbl.np_xz, tbl.pm_xz
    mm_yx, nm_yx, mn_yx = tbl.mm_yx, tbl.nm_yx, tbl.mn_yx

    @inbounds for h in 1:nh
        n, m, p = modes[h]
        lx = -Float64(crates[h]) * x[h]
        xm[h] > 0 && c_ex0 != 0.0 && (lx += c_ex0 * Float64(sidx[n + 1]) * x[xm[h]])
        ym[h] > 0 && c_ey0 != 0.0 && (lx += c_ey0 * Float64(sidx[m + 1]) * x[ym[h]])
        zm[h] > 0 && c_ez0 != 0.0 && (lx += c_ez0 * Float64(sidx[p + 1]) * x[zm[h]])
        if has_Bx
            mm_yz[h] > 0 && diff_zy != 0.0 && (lx += Bx * Float64(sidx[m + 1] * sidx[p + 1]) * diff_zy * x[mm_yz[h]])
            mp_yz[h] > 0 && (lx += Bx * Float64(sidx[m + 1] * sidx[p + 2]) * r_zy * x[mp_yz[h]])
            pm_yz[h] > 0 && (lx -= Bx * Float64(sidx[m + 2] * sidx[p + 1]) * r_yz * x[pm_yz[h]])
        end
        if has_By
            mm_xz[h] > 0 && diff_xz != 0.0 && (lx += By * Float64(sidx[n + 1] * sidx[p + 1]) * diff_xz * x[mm_xz[h]])
            np_xz[h] > 0 && (lx += By * Float64(sidx[n + 2] * sidx[p + 1]) * r_xz * x[np_xz[h]])
            pm_xz[h] > 0 && (lx -= By * Float64(sidx[n + 1] * sidx[p + 2]) * r_zx * x[pm_xz[h]])
        end
        if has_Bz
            mm_yx[h] > 0 && diff_yx != 0.0 && (lx += Bz * Float64(sidx[n + 1] * sidx[m + 1]) * diff_yx * x[mm_yx[h]])
            nm_yx[h] > 0 && (lx += Bz * Float64(sidx[n + 1] * sidx[m + 2]) * r_yx * x[nm_yx[h]])
            mn_yx[h] > 0 && (lx -= Bz * Float64(sidx[n + 2] * sidx[m + 1]) * r_xy * x[mn_yx[h]])
        end
        y[h] = x[h] - dt_gamma * lx
    end
    return y
end

function _gmres_vlasov_sparse_local!(
        sc::_LocalGMRESScratch,
        crates::Vector{FT}, sidx::Vector{FT}, tbl::SparseModeTable,
        Ex::Float64, Ey::Float64, Ez::Float64,
        Bx::Float64, By::Float64, Bz::Float64,
        ux::Float64, uy::Float64, uz::Float64,
        inv_αx::Float64, inv_αy::Float64, inv_αz::Float64,
        r_zy::Float64, r_yz::Float64, diff_zy::Float64,
        r_xz::Float64, r_zx::Float64, diff_xz::Float64,
        r_yx::Float64, r_xy::Float64, diff_yx::Float64,
        dt_gamma::Float64;
        tol::Float64 = 1.0e-12,
        max_restarts::Int = 20,
    ) where {FT}
    nh = tbl.n_modes
    mmax = size(sc.H, 2)
    b = sc.b; x = sc.x; inv_d = sc.inv_diag
    @inbounds for idx in 1:nh
        inv_d[idx] = 1.0 / (1.0 + dt_gamma * Float64(crates[idx]))
        x[idx] = b[idx] * inv_d[idx]
    end
    thr = tol * max(1.0, norm(b))
    for _ in 1:max_restarts
        _apply_vlasov_sparse_local_node!(
            sc.w, x, crates, sidx, tbl,
            Ex, Ey, Ez, Bx, By, Bz, ux, uy, uz,
            inv_αx, inv_αy, inv_αz, r_zy, r_yz, diff_zy, r_xz, r_zx, diff_xz, r_yx, r_xy, diff_yx,
            dt_gamma,
        )
        @inbounds for idx in 1:nh
            sc.r[idx] = b[idx] - sc.w[idx]
        end
        beta = norm(sc.r)
        beta <= thr && return x
        V = sc.V; H = sc.H; g = sc.g
        fill!(g, 0.0); g[1] = beta
        inv_b = inv(beta)
        @inbounds for idx in 1:nh
            V[idx, 1] = sc.r[idx] * inv_b
        end
        k_last = 0
        for j in 1:mmax
            @inbounds for idx in 1:nh
                sc.z[idx] = V[idx, j] * inv_d[idx]
            end
            _apply_vlasov_sparse_local_node!(
                sc.w, sc.z, crates, sidx, tbl,
                Ex, Ey, Ez, Bx, By, Bz, ux, uy, uz,
                inv_αx, inv_αy, inv_αz, r_zy, r_yz, diff_zy, r_xz, r_zx, diff_xz, r_yx, r_xy, diff_yx,
                dt_gamma,
            )
            @inbounds for i in 1:j
                s = 0.0
                for idx in 1:nh
                    s += V[idx, i] * sc.w[idx]
                end
                H[i, j] = s
                for idx in 1:nh
                    sc.w[idx] -= s * V[idx, i]
                end
            end
            hn = norm(sc.w)
            H[j + 1, j] = hn
            if hn > 1.0e-30
                inv_h = inv(hn)
                @inbounds for idx in 1:nh
                    V[idx, j + 1] = sc.w[idx] * inv_h
                end
            end
            @inbounds for i in 1:(j - 1)
                h1 = H[i, j]; h2 = H[i + 1, j]
                H[i, j] = sc.cs[i] * h1 + sc.sn[i] * h2
                H[i + 1, j] = -sc.sn[i] * h1 + sc.cs[i] * h2
            end
            hjj = H[j, j]; hj1 = H[j + 1, j]
            denom = hypot(hjj, hj1)
            c_j = denom > 0.0 ? hjj / denom : 1.0
            s_j = denom > 0.0 ? hj1 / denom : 0.0
            sc.cs[j] = c_j; sc.sn[j] = s_j
            H[j, j] = c_j * hjj + s_j * hj1
            H[j + 1, j] = 0.0
            g1 = g[j]; g[j] = c_j * g1; g[j + 1] = -s_j * g1
            k_last = j
            abs(g[j + 1]) <= thr && break
        end
        @inbounds for i in k_last:-1:1
            s = g[i]
            for l in (i + 1):k_last
                s -= H[i, l] * sc.y[l]
            end
            sc.y[i] = s / H[i, i]
        end
        @inbounds for j in 1:k_last
            yj = sc.y[j]
            for idx in 1:nh
                x[idx] += yj * V[idx, j] * inv_d[idx]
            end
        end
        abs(g[k_last + 1]) <= thr && return x
    end
    return x
end

@inline function _solve_vlasov_sparse_cell!(
        cell_id::Int,
        C::AbstractArray{FT, 5},
        ex, ey, ez, bx, by, bz,
        b0x, b0y, b0z, has_B0::Bool,
        cs_a,
        rx::UnitRange{Int}, ry::UnitRange{Int}, rz::UnitRange{Int},
        nx::Int, ny::Int, nn::Int,
        state::SparseSpeciesState{ND, FT},
        wpe_wce::Float64,
        qm_om::Float64,
        ux::Float64, uy::Float64, uz::Float64,
        inv_αx::Float64, inv_αy::Float64, inv_αz::Float64,
        r_zy::Float64, r_yz::Float64, diff_zy::Float64,
        r_xz::Float64, r_zx::Float64, diff_xz::Float64,
        r_yx::Float64, r_xy::Float64, diff_yx::Float64,
        dt_gamma::Float64,
        A_bufs::Vector{Matrix{Float64}},
        rhs_bufs::Vector{Vector{Float64}},
        gmres_scs,
    ) where {ND, FT <: AbstractFloat}
    rem1 = cell_id - 1
    ix = rem1 % nx + 1
    rem2 = rem1 ÷ nx
    jy = rem2 % ny + 1
    kz = rem2 ÷ ny + 1
    ig = first(rx) + ix - 1
    jg = first(ry) + jy - 1
    kg = first(rz) + kz - 1
    if cs_a !== nothing
        @inbounds st_val = cs_a[ig, jg, kg, 1]
        (!Bit.is_kinetic_active(st_val) && !Bit.is_kinetic_buffer(st_val)) && return nothing
    end
    sp = state.species
    tbl = state.table
    nh = tbl.n_modes
    modes = tbl.modes
    xm, ym, zm = tbl.xm, tbl.ym, tbl.zm
    crates = state.coll_rate_1d
    sidx = sp.sqrt_idx
    sqrt2 = sqrt(2.0)
    tid = Threads.threadid()
    cell_off = (cell_id - 1) * nn * nh
    @inbounds for s in 1:nn
        s_off = cell_off + (s - 1) * nh
        Ex_r = Float64(ex[ig, jg, kg, s])
        Ey_r = Float64(ey[ig, jg, kg, s])
        Ez_r = Float64(ez[ig, jg, kg, s])
        Bx_r = has_B0 ? Float64(bx[ig, jg, kg, s]) + Float64(b0x[ig, jg, kg, s]) : Float64(bx[ig, jg, kg, s])
        By_r = has_B0 ? Float64(by[ig, jg, kg, s]) + Float64(b0y[ig, jg, kg, s]) : Float64(by[ig, jg, kg, s])
        Bz_r = has_B0 ? Float64(bz[ig, jg, kg, s]) + Float64(b0z[ig, jg, kg, s]) : Float64(bz[ig, jg, kg, s])

        if Bx_r == 0.0 && By_r == 0.0 && Bz_r == 0.0
            if Ex_r == 0.0 && Ey_r == 0.0 && Ez_r == 0.0
                for h in 1:nh
                    C[s_off + h] /= FT(1.0 + dt_gamma * Float64(crates[h]))
                end
            else
                c_ex0 = sqrt2 * (Ex_r * qm_om) * inv_αx
                c_ey0 = sqrt2 * (Ey_r * qm_om) * inv_αy
                c_ez0 = sqrt2 * (Ez_r * qm_om) * inv_αz
                for h in 1:nh
                    n, m, p = modes[h]
                    sum_off = 0.0
                    xm[h] > 0 && c_ex0 != 0.0 && (sum_off += c_ex0 * Float64(sidx[n + 1]) * Float64(C[s_off + xm[h]]))
                    ym[h] > 0 && c_ey0 != 0.0 && (sum_off += c_ey0 * Float64(sidx[m + 1]) * Float64(C[s_off + ym[h]]))
                    zm[h] > 0 && c_ez0 != 0.0 && (sum_off += c_ez0 * Float64(sidx[p + 1]) * Float64(C[s_off + zm[h]]))
                    C[s_off + h] = FT((Float64(C[s_off + h]) + dt_gamma * sum_off) / (1.0 + dt_gamma * Float64(crates[h])))
                end
            end
        elseif nh <= 32
            A_buf = A_bufs[tid]
            rhs_buf = rhs_bufs[tid]
            for h in 1:nh
                rhs_buf[h] = Float64(C[s_off + h])
            end
            _assemble_vlasov_sparse_local_matrix!(A_buf, Ex_r, Ey_r, Ez_r, Bx_r, By_r, Bz_r, state, wpe_wce, dt_gamma)
            F = lu!(A_buf)
            ldiv!(F, rhs_buf)
            for h in 1:nh
                C[s_off + h] = FT(rhs_buf[h])
            end
        else
            gmres_sc = gmres_scs[tid]
            for h in 1:nh
                gmres_sc.b[h] = Float64(C[s_off + h])
            end
            _gmres_vlasov_sparse_local!(
                gmres_sc, crates, sidx, tbl,
                Ex_r * qm_om, Ey_r * qm_om, Ez_r * qm_om,
                Bx_r * qm_om, By_r * qm_om, Bz_r * qm_om,
                ux, uy, uz, inv_αx, inv_αy, inv_αz,
                r_zy, r_yz, diff_zy, r_xz, r_zx, diff_xz, r_yx, r_xy, diff_yx,
                dt_gamma,
            )
            for h in 1:nh
                C[s_off + h] = FT(gmres_sc.x[h])
            end
        end
    end
    return nothing
end

function _solve_vlasov_local_implicit!(
        state::SparseSpeciesState{ND, FT},
        fields::MaxwellFields{ND},
        grid::HermiteGrid{ND},
        dt_gamma::Float64;
        wpe_wce::Float64 = 1.0,
        active_mask::Union{Nothing, AMReX.JliMultiFab} = nothing,
    ) where {ND, FT <: AbstractFloat}
    dt_gamma == 0.0 && return nothing
    if grid.is_gpu
        _gpu_solve_vlasov_local_implicit!(grid, state, fields, dt_gamma, wpe_wce, active_mask)
        return nothing
    end
    sp = state.species
    nh = state.table.n_modes
    nn = grid.P^ND

    qm_om = (Float64(sp.q) / Float64(sp.m)) / wpe_wce
    ux, uy, uz = Float64(sp.u[1]), Float64(sp.u[2]), Float64(sp.u[3])
    αx, αy, αz = Float64(sp.alpha[1]), Float64(sp.alpha[2]), Float64(sp.alpha[3])
    inv_αx, inv_αy, inv_αz = inv(αx), inv(αy), inv(αz)
    r_zy = αz * inv_αy; r_yz = αy * inv_αz; diff_zy = r_zy - r_yz
    r_xz = αx * inv_αz; r_zx = αz * inv_αx; diff_xz = r_xz - r_zx
    r_yx = αy * inv_αx; r_xy = αx * inv_αy; diff_yx = r_yx - r_xy

    nt = Threads.maxthreadid()
    A_bufs = [nh <= 32 ? zeros(Float64, nh, nh) : zeros(Float64, 0, 0) for _ in 1:nt]
    rhs_bufs = [nh <= 32 ? zeros(Float64, nh) : zeros(Float64, 0) for _ in 1:nt]
    gmres_scs = nh > 32 ? [_LocalGMRESScratch(nh) for _ in 1:nt] : nothing
    has_B0 = fields.has_B0[]

    AMReX.each_fab(fields.Ex) do mfi, _, ex
        gidx = Int(AMReX.grid_index(mfi))
        patch = state.patches[state.patch_map[gidx]]
        ey = AMReX.array4(fields.Ey, mfi)
        ez = AMReX.array4(fields.Ez, mfi)
        bx = AMReX.array4(fields.Bx, mfi)
        by = AMReX.array4(fields.By, mfi)
        bz = AMReX.array4(fields.Bz, mfi)
        b0x = has_B0 ? AMReX.array4(fields.B0x, mfi) : bx
        b0y = has_B0 ? AMReX.array4(fields.B0y, mfi) : by
        b0z = has_B0 ? AMReX.array4(fields.B0z, mfi) : bz
        cs_a = active_mask !== nothing ? AMReX.iarray4(active_mask, mfi) : nothing
        rx, ry, rz = patch.rx, patch.ry, patch.rz
        nx, ny, nz = length(rx), length(ry), length(rz)
        C = patch.C
        n_cells = nx * ny * nz

        @_cpu_batch for cell_id in 1:n_cells
            _solve_vlasov_sparse_cell!(
                cell_id, C, ex, ey, ez, bx, by, bz, b0x, b0y, b0z, has_B0, cs_a,
                rx, ry, rz, nx, ny, nn, state, wpe_wce, qm_om,
                ux, uy, uz, inv_αx, inv_αy, inv_αz,
                r_zy, r_yz, diff_zy, r_xz, r_zx, diff_xz, r_yx, r_xy, diff_yx,
                dt_gamma, A_bufs, rhs_bufs, gmres_scs,
            )
        end
    end
    return nothing
end

# ------------------------------------------------------------------------------
# Local-Maxwellian-Preserving Exponential Relaxation Collision Operator
# ------------------------------------------------------------------------------

@inline function _fill_local_maxwellian_1d!(
        cx::Vector{Float64}, cy::Vector{Float64}, cz::Vector{Float64},
        Mx::Int, My::Int, Mz::Int,
        c000::Float64,
        c100::Float64, c010::Float64, c001::Float64,
        c200::Float64, c020::Float64, c002::Float64,
        ux::Float64, uy::Float64, uz::Float64,
        αx::Float64, αy::Float64, αz::Float64,
        t_floor::Float64, r2_max::Float64, delta_max::Float64,
    )::Float64
    inv_sqrt2 = inv(sqrt(2.0))
    dens = αx * αy * αz * c000
    if !isfinite(dens) || dens <= 1.0e-12
        return 0.0
    end
    inv_c0 = 1.0 / c000
    c1x = c100 * inv_c0
    c1y = c010 * inv_c0
    c1z = c001 * inv_c0
    c2x = c200 * inv_c0
    c2y = c020 * inv_c0
    c2z = c002 * inv_c0

    vx = ux + αx * inv_sqrt2 * c1x
    vy = uy + αy * inv_sqrt2 * c1y
    vz = uz + αz * inv_sqrt2 * c1z

    # Exact cancellation of bulk shift u when subtracting <v_d^2> - V_d^2
    tx = max(t_floor, αx * αx * (0.5 + inv_sqrt2 * c2x - 0.5 * c1x * c1x))
    ty = max(t_floor, αy * αy * (0.5 + inv_sqrt2 * c2y - 0.5 * c1y * c1y))
    tz = max(t_floor, αz * αz * (0.5 + inv_sqrt2 * c2z - 0.5 * c1z * c1z))

    # Keep only the high-mode target (deg >= min_mode) inside the AW-Hermite L^2 envelope
    vx_t = clamp(vx, ux - delta_max * αx, ux + delta_max * αx)
    vy_t = clamp(vy, uy - delta_max * αy, uy + delta_max * αy)
    vz_t = clamp(vz, uz - delta_max * αz, uz + delta_max * αz)
    one_plus_r2 = 0.5 * (1.0 + r2_max)
    tx_t = clamp(tx, t_floor, max(t_floor, one_plus_r2 * αx * αx))
    ty_t = clamp(ty, t_floor, max(t_floor, one_plus_r2 * αy * αy))
    tz_t = clamp(tz, t_floor, max(t_floor, one_plus_r2 * αz * αz))

    fill_maxwellian_1d_coeffs!(cx, Mx, vx_t, sqrt(tx_t), ux, αx)
    fill_maxwellian_1d_coeffs!(cy, My, vy_t, sqrt(ty_t), uy, αy)
    fill_maxwellian_1d_coeffs!(cz, Mz, vz_t, sqrt(tz_t), uz, αz)
    return dens
end

function _apply_local_maxwellian_patch!(
        C::Array{FT, 5},
        cs_a,
        rx::UnitRange{Int}, ry::UnitRange{Int}, rz::UnitRange{Int},
        nn::Int,
        tbl::SparseModeTable,
        dfacs::Vector{Float64},
        ux::Float64, uy::Float64, uz::Float64,
        αx::Float64, αy::Float64, αz::Float64,
        t_floor::Float64, r2_max::Float64, delta_max::Float64,
        cxs::Vector{Vector{Float64}},
        cys::Vector{Vector{Float64}},
        czs::Vector{Vector{Float64}},
    ) where {FT <: AbstractFloat}
    nx, ny, nz = length(rx), length(ry), length(rz)
    n_cells = nx * ny * nz
    Mx, My, Mz = tbl.M
    nh = tbl.n_modes
    modes = tbl.modes
    i000, i100, i010, i001 = tbl.idx_000, tbl.idx_100, tbl.idx_010, tbl.idx_001
    i200, i020, i002 = tbl.idx_200, tbl.idx_020, tbl.idx_002
    i000 > 0 || return nothing
    rx0, ry0, rz0 = first(rx), first(ry), first(rz)

    @_cpu_batch for cell_id in 1:n_cells
        rem1 = cell_id - 1
        ix = rem1 % nx + 1
        rem2 = rem1 ÷ nx
        jy = rem2 % ny + 1
        kz = rem2 ÷ ny + 1
        if cs_a !== nothing
            @inbounds st_val = cs_a[rx0 + ix - 1, ry0 + jy - 1, rz0 + kz - 1, 1]
            (!Bit.is_kinetic_active(st_val) && !Bit.is_kinetic_buffer(st_val)) && continue
        end
        tid = Threads.threadid()
        cx = cxs[tid]; cy = cys[tid]; cz = czs[tid]
        cell_off = (cell_id - 1) * nn * nh
        @inbounds for s in 1:nn
            s_off = cell_off + (s - 1) * nh
            c000 = Float64(C[s_off + i000])
            c100 = i100 > 0 ? Float64(C[s_off + i100]) : 0.0
            c010 = i010 > 0 ? Float64(C[s_off + i010]) : 0.0
            c001 = i001 > 0 ? Float64(C[s_off + i001]) : 0.0
            c200 = i200 > 0 ? Float64(C[s_off + i200]) : 0.0
            c020 = i020 > 0 ? Float64(C[s_off + i020]) : 0.0
            c002 = i002 > 0 ? Float64(C[s_off + i002]) : 0.0
            dens = _fill_local_maxwellian_1d!(
                cx, cy, cz, Mx, My, Mz,
                c000, c100, c010, c001, c200, c020, c002,
                ux, uy, uz, αx, αy, αz, t_floor, r2_max, delta_max,
            )
            dens == 0.0 && continue
            for h in 1:nh
                d = dfacs[h]
                d == 1.0 && continue
                n, m, p = modes[h]
                cm = dens * cx[n + 1] * cy[m + 1] * cz[p + 1]
                C[s_off + h] = FT(cm + d * (Float64(C[s_off + h]) - cm))
            end
        end
    end
    return nothing
end

function _apply_local_maxwellian_patch!(
        C::Array{FT, 7},
        cs_a,
        rx::UnitRange{Int}, ry::UnitRange{Int}, rz::UnitRange{Int},
        nn::Int,
        Mx::Int, My::Int, Mz::Int,
        dfacs::Vector{Float64},
        ux::Float64, uy::Float64, uz::Float64,
        αx::Float64, αy::Float64, αz::Float64,
        t_floor::Float64, r2_max::Float64, delta_max::Float64,
        cxs::Vector{Vector{Float64}},
        cys::Vector{Vector{Float64}},
        czs::Vector{Vector{Float64}},
    ) where {FT <: AbstractFloat}
    nx, ny, nz = length(rx), length(ry), length(rz)
    n_cells = nx * ny * nz
    MxMy = Mx * My
    nh = MxMy * Mz
    rx0, ry0, rz0 = first(rx), first(ry), first(rz)

    @_cpu_batch for cell_id in 1:n_cells
        rem1 = cell_id - 1
        ix = rem1 % nx + 1
        rem2 = rem1 ÷ nx
        jy = rem2 % ny + 1
        kz = rem2 ÷ ny + 1
        if cs_a !== nothing
            @inbounds st_val = cs_a[rx0 + ix - 1, ry0 + jy - 1, rz0 + kz - 1, 1]
            (!Bit.is_kinetic_active(st_val) && !Bit.is_kinetic_buffer(st_val)) && continue
        end
        tid = Threads.threadid()
        cx = cxs[tid]; cy = cys[tid]; cz = czs[tid]
        cell_off = (cell_id - 1) * nn * nh
        @inbounds for s in 1:nn
            s_off = cell_off + (s - 1) * nh
            c000 = Float64(C[s_off + 1])
            c100 = Mx >= 2 ? Float64(C[s_off + 2]) : 0.0
            c010 = My >= 2 ? Float64(C[s_off + 1 + Mx]) : 0.0
            c001 = Mz >= 2 ? Float64(C[s_off + 1 + MxMy]) : 0.0
            c200 = Mx >= 3 ? Float64(C[s_off + 3]) : 0.0
            c020 = My >= 3 ? Float64(C[s_off + 1 + 2 * Mx]) : 0.0
            c002 = Mz >= 3 ? Float64(C[s_off + 1 + 2 * MxMy]) : 0.0
            dens = _fill_local_maxwellian_1d!(
                cx, cy, cz, Mx, My, Mz,
                c000, c100, c010, c001, c200, c020, c002,
                ux, uy, uz, αx, αy, αz, t_floor, r2_max, delta_max,
            )
            dens == 0.0 && continue
            idx = 0
            for p in 1:Mz, m in 1:My
                d_cp_cm = dens * cz[p] * cy[m]
                for n in 1:Mx
                    idx += 1
                    d = dfacs[idx]
                    d == 1.0 && continue
                    cm = d_cp_cm * cx[n]
                    C[s_off + idx] = FT(cm + d * (Float64(C[s_off + idx]) - cm))
                end
            end
        end
    end
    return nothing
end

"""
    apply_local_maxwellian_collisions!(state::AbstractSpeciesState, dt::Real; active_mask = nothing)

Apply exact exponential relaxation toward the local shifted anisotropic Maxwellian
for species configured with [`LocalMaxwellianCollisions`](@ref). Modes of total
degree `< min_mode` (including density, bulk velocity, and pressure tensor when
`min_mode >= 3`) are strictly preserved.
"""
function apply_local_maxwellian_collisions!(
        state::AbstractSpeciesState{ND, FT},
        dt::Real;
        active_mask::Union{Nothing, AMReX.JliMultiFab} = nothing,
    ) where {ND, FT <: AbstractFloat}
    sp = state.species
    model = sp.collisions
    model isa LocalMaxwellianCollisions || return nothing
    dt_f = Float64(dt)
    (dt_f <= 0.0 || model.nu == 0.0) && return nothing

    Mx, My, Mz = sp.M
    ux, uy, uz = Float64(sp.u[1]), Float64(sp.u[2]), Float64(sp.u[3])
    αx, αy, αz = Float64(sp.alpha[1]), Float64(sp.alpha[2]), Float64(sp.alpha[3])
    nmax = max(1, maximum(sp.Nv))
    inv_nmax = 1.0 / Float64(nmax)
    nu = model.nu
    pw = model.power
    mmin = model.min_mode
    t_floor = model.t_floor
    r2_max = model.r2_max
    delta_max = model.delta_max

    if state isa SparseSpeciesState
        tbl = state.table
        nh = tbl.n_modes
        dfacs = Vector{Float64}(undef, nh)
        @inbounds for h in 1:nh
            n, m, p = tbl.modes[h]
            deg = n + m + p
            dfacs[h] = deg >= mmin ? exp(-nu * (Float64(deg) * inv_nmax)^pw * dt_f) : 1.0
        end
    else
        nh = Mx * My * Mz
        dfacs = Vector{Float64}(undef, nh)
        idx = 0
        @inbounds for p in 0:(Mz - 1), m in 0:(My - 1), n in 0:(Mx - 1)
            idx += 1
            deg = n + m + p
            dfacs[idx] = deg >= mmin ? exp(-nu * (Float64(deg) * inv_nmax)^pw * dt_f) : 1.0
        end
    end
    all(==(1.0), dfacs) && return nothing

    nt = Threads.maxthreadid()
    cxs = [Vector{Float64}(undef, Mx) for _ in 1:nt]
    cys = [Vector{Float64}(undef, My) for _ in 1:nt]
    czs = [Vector{Float64}(undef, Mz) for _ in 1:nt]

    if active_mask !== nothing
        AMReX.each_fab(active_mask) do mfi, _, cs_a
            gidx = Int(AMReX.grid_index(mfi))
            patch = state.patches[state.patch_map[gidx]]
            if state isa SparseSpeciesState
                _apply_local_maxwellian_patch!(
                    patch.C, cs_a, patch.rx, patch.ry, patch.rz, patch.n_nodes,
                    state.table, dfacs, ux, uy, uz, αx, αy, αz, t_floor, r2_max, delta_max, cxs, cys, czs,
                )
            else
                _apply_local_maxwellian_patch!(
                    patch.C, cs_a, patch.rx, patch.ry, patch.rz, patch.n_nodes,
                    Mx, My, Mz, dfacs, ux, uy, uz, αx, αy, αz, t_floor, r2_max, delta_max, cxs, cys, czs,
                )
            end
        end
    else
        for patch in state.patches
            if state isa SparseSpeciesState
                _apply_local_maxwellian_patch!(
                    patch.C, nothing, patch.rx, patch.ry, patch.rz, patch.n_nodes,
                    state.table, dfacs, ux, uy, uz, αx, αy, αz, t_floor, r2_max, delta_max, cxs, cys, czs,
                )
            else
                _apply_local_maxwellian_patch!(
                    patch.C, nothing, patch.rx, patch.ry, patch.rz, patch.n_nodes,
                    Mx, My, Mz, dfacs, ux, uy, uz, αx, αy, αz, t_floor, r2_max, delta_max, cxs, cys, czs,
                )
            end
        end
    end
    return nothing
end
