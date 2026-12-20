# ==============================================================================
# Algebraic Moment Evaluation & Nodal GLL DG Maxwell Solver (Central / Upwind)
# ==============================================================================

"""
    compute_moments!(fields::MaxwellFields{ND}, species_states, grid::HermiteGrid{ND})

Compute macroscopic charge density `rho` and electric current density
`Jx, Jy, Jz` at every spatial GLL node directly from the lowest AW Hermite
moments `C_{0,0,0}`, `C_{1,0,0}`, `C_{0,1,0}`, `C_{0,0,1}` (Koshkarov Eqs. 68-69).
"""
function compute_moments!(
        fields::MaxwellFields{ND},
        species_states::AbstractVector{<:AbstractSpeciesState{ND}},
        grid::HermiteGrid{ND},
    ) where {ND}
    AMReX.set_val!(fields.rho, 0.0)
    AMReX.set_val!(fields.Jx, 0.0)
    AMReX.set_val!(fields.Jy, 0.0)
    AMReX.set_val!(fields.Jz, 0.0)
    if grid.is_gpu
        _gpu_compute_moments!(grid, fields, species_states)
        return nothing
    end
    inv_sqrt2 = inv(sqrt(2.0))

    for st in species_states
        sp = st.species
        q = Float64(sp.q)
        αx, αy, αz = Float64(sp.alpha[1]), Float64(sp.alpha[2]), Float64(sp.alpha[3])
        ux, uy, uz = Float64(sp.u[1]), Float64(sp.u[2]), Float64(sp.u[3])
        q_vol = q * αx * αy * αz
        mi = _moment_indices(st)
        nh = mi.nh
        i000, i100, i010, i001 = mi.i000, mi.i100, mi.i010, mi.i001

        AMReX.each_fab(fields.rho) do mfi, _, rho_arr
            gidx = Int(AMReX.grid_index(mfi))
            patch = st.patches[st.patch_map[gidx]]
            jx_arr = AMReX.array4(fields.Jx, mfi)
            jy_arr = AMReX.array4(fields.Jy, mfi)
            jz_arr = AMReX.array4(fields.Jz, mfi)
            C = patch.C
            rx, ry, rz = patch.rx, patch.ry, patch.rz
            nx, ny, nz = length(rx), length(ry), length(rz)
            nn = patch.n_nodes
            @inbounds for kz in 1:nz, jy in 1:ny, ix in 1:nx
                ig = first(rx) + ix - 1
                jg = first(ry) + jy - 1
                kg = first(rz) + kz - 1
                cell_off = ((ix - 1) + nx * ((jy - 1) + ny * (kz - 1))) * nn * nh
                for s in 1:nn
                    s_off = cell_off + (s - 1) * nh
                    c000 = _get_moment(C, s_off, i000)
                    c100 = _get_moment(C, s_off, i100)
                    c010 = _get_moment(C, s_off, i010)
                    c001 = _get_moment(C, s_off, i001)

                    rho_arr[ig, jg, kg, s] += q_vol * c000
                    jx_arr[ig, jg, kg, s] += q_vol * (ux * c000 + αx * inv_sqrt2 * c100)
                    jy_arr[ig, jg, kg, s] += q_vol * (uy * c000 + αy * inv_sqrt2 * c010)
                    jz_arr[ig, jg, kg, s] += q_vol * (uz * c000 + αz * inv_sqrt2 * c001)
                end
            end
        end
    end
    return nothing
end

"""
    extract_hermite_moments!(
        rho_mf, mx_mf, my_mf, mz_mf,
        pxx_mf, pyy_mf, pzz_mf, pxy_mf, pxz_mf, pyz_mf,
        species_states, grid;
        pe_mf = nothing,
    )

Evaluate nodal GLL mass density `rho_mf`, momentum density `mx..mz_mf`,
center-of-mass thermal pressure tensor components `pxx..pyz_mf` (and optionally
isotropic electron thermal pressure `pe_mf` over species with `q < 0`) across
all species in `species_states`.
"""
function extract_hermite_moments!(
        rho_mf::AMReX.JlMultiFab,
        mx_mf::AMReX.JlMultiFab,
        my_mf::AMReX.JlMultiFab,
        mz_mf::AMReX.JlMultiFab,
        pxx_mf::AMReX.JlMultiFab,
        pyy_mf::AMReX.JlMultiFab,
        pzz_mf::AMReX.JlMultiFab,
        pxy_mf::AMReX.JlMultiFab,
        pxz_mf::AMReX.JlMultiFab,
        pyz_mf::AMReX.JlMultiFab,
        species_states::AbstractVector{<:AbstractSpeciesState{ND}},
        grid::HermiteGrid{ND};
        pe_mf::Union{Nothing, AMReX.JlMultiFab} = nothing,
    ) where {ND}
    _ = grid
    for mf in (rho_mf, mx_mf, my_mf, mz_mf, pxx_mf, pyy_mf, pzz_mf, pxy_mf, pxz_mf, pyz_mf)
        AMReX.set_val!(mf, 0.0)
    end
    pe_mf !== nothing && AMReX.set_val!(pe_mf, 0.0)
    if grid.is_gpu
        _gpu_extract_hermite_moments!(
            grid,
            rho_mf, mx_mf, my_mf, mz_mf,
            pxx_mf, pyy_mf, pzz_mf, pxy_mf, pxz_mf, pyz_mf,
            species_states, pe_mf,
        )
        return nothing
    end

    inv_sqrt2 = inv(sqrt(2.0))
    sqrt2 = sqrt(2.0)

    for st in species_states
        sp = st.species
        ms = Float64(sp.m)
        qs = Float64(sp.q)
        is_ele = qs < 0.0
        αx, αy, αz = Float64(sp.alpha[1]), Float64(sp.alpha[2]), Float64(sp.alpha[3])
        ux, uy, uz = Float64(sp.u[1]), Float64(sp.u[2]), Float64(sp.u[3])
        vol = αx * αy * αz
        m_vol = ms * vol
        mi = _moment_indices(st)
        nh = mi.nh

        AMReX.each_fab(rho_mf) do mfi, _, rho_arr
            gidx = Int(AMReX.grid_index(mfi))
            patch = st.patches[st.patch_map[gidx]]
            mx_a = AMReX.array4(mx_mf, mfi)
            my_a = AMReX.array4(my_mf, mfi)
            mz_a = AMReX.array4(mz_mf, mfi)
            pxx_a = AMReX.array4(pxx_mf, mfi)
            pyy_a = AMReX.array4(pyy_mf, mfi)
            pzz_a = AMReX.array4(pzz_mf, mfi)
            pxy_a = AMReX.array4(pxy_mf, mfi)
            pxz_a = AMReX.array4(pxz_mf, mfi)
            pyz_a = AMReX.array4(pyz_mf, mfi)
            pe_a = pe_mf !== nothing ? AMReX.array4(pe_mf, mfi) : rho_arr
            C = patch.C
            rx, ry, rz = patch.rx, patch.ry, patch.rz
            nx, ny, nz = length(rx), length(ry), length(rz)
            nn = patch.n_nodes

            @inbounds for kz in 1:nz, jy in 1:ny, ix in 1:nx
                ig = first(rx) + ix - 1
                jg = first(ry) + jy - 1
                kg = first(rz) + kz - 1
                cell_off = ((ix - 1) + nx * ((jy - 1) + ny * (kz - 1))) * nn * nh
                for s in 1:nn
                    s_off = cell_off + (s - 1) * nh
                    c000 = _get_moment(C, s_off, mi.i000)
                    c100 = _get_moment(C, s_off, mi.i100)
                    c010 = _get_moment(C, s_off, mi.i010)
                    c001 = _get_moment(C, s_off, mi.i001)
                    c200 = _get_moment(C, s_off, mi.i200)
                    c020 = _get_moment(C, s_off, mi.i020)
                    c002 = _get_moment(C, s_off, mi.i002)
                    c110 = _get_moment(C, s_off, mi.i110)
                    c101 = _get_moment(C, s_off, mi.i101)
                    c011 = _get_moment(C, s_off, mi.i011)

                    nvx = ux * c000 + αx * inv_sqrt2 * c100
                    nvy = uy * c000 + αy * inv_sqrt2 * c010
                    nvz = uz * c000 + αz * inv_sqrt2 * c001
                    nv2x = (ux * ux + 0.5 * αx * αx) * c000 + sqrt2 * ux * αx * c100 + (αx * αx * inv_sqrt2) * c200
                    nv2y = (uy * uy + 0.5 * αy * αy) * c000 + sqrt2 * uy * αy * c010 + (αy * αy * inv_sqrt2) * c020
                    nv2z = (uz * uz + 0.5 * αz * αz) * c000 + sqrt2 * uz * αz * c001 + (αz * αz * inv_sqrt2) * c002
                    nvxy = ux * uy * c000 + (ux * αy * inv_sqrt2) * c010 + (uy * αx * inv_sqrt2) * c100 + 0.5 * αx * αy * c110
                    nvxz = ux * uz * c000 + (ux * αz * inv_sqrt2) * c001 + (uz * αx * inv_sqrt2) * c100 + 0.5 * αx * αz * c101
                    nvyz = uy * uz * c000 + (uy * αz * inv_sqrt2) * c001 + (uz * αy * inv_sqrt2) * c010 + 0.5 * αy * αz * c011

                    rho_arr[ig, jg, kg, s] += m_vol * c000
                    mx_a[ig, jg, kg, s] += m_vol * nvx
                    my_a[ig, jg, kg, s] += m_vol * nvy
                    mz_a[ig, jg, kg, s] += m_vol * nvz
                    pxx_a[ig, jg, kg, s] += m_vol * nv2x
                    pyy_a[ig, jg, kg, s] += m_vol * nv2y
                    pzz_a[ig, jg, kg, s] += m_vol * nv2z
                    pxy_a[ig, jg, kg, s] += m_vol * nvxy
                    pxz_a[ig, jg, kg, s] += m_vol * nvxz
                    pyz_a[ig, jg, kg, s] += m_vol * nvyz

                    if pe_mf !== nothing && is_ele
                        n_s = vol * c000
                        if n_s > 1.0e-30
                            ux_s = vol * nvx
                            uy_s = vol * nvy
                            uz_s = vol * nvz
                            tr_p_s = ms * (vol * (nv2x + nv2y + nv2z) - (ux_s * ux_s + uy_s * uy_s + uz_s * uz_s) / n_s)
                            pe_a[ig, jg, kg, s] += max(0.0, tr_p_s / 3.0)
                        end
                    end
                end
            end
        end
    end

    nn = grid.P^ND
    AMReX.each_fab(rho_mf) do mfi, vbx, rho_arr
        mx_a = AMReX.array4(mx_mf, mfi)
        my_a = AMReX.array4(my_mf, mfi)
        mz_a = AMReX.array4(mz_mf, mfi)
        pxx_a = AMReX.array4(pxx_mf, mfi)
        pyy_a = AMReX.array4(pyy_mf, mfi)
        pzz_a = AMReX.array4(pzz_mf, mfi)
        pxy_a = AMReX.array4(pxy_mf, mfi)
        pxz_a = AMReX.array4(pxz_mf, mfi)
        pyz_a = AMReX.array4(pyz_mf, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for k in rz, j in ry, i in rx, s in 1:nn
            rho = max(rho_arr[i, j, k, s], 1.0e-30)
            inv_r = inv(rho)
            mx = mx_a[i, j, k, s]
            my = my_a[i, j, k, s]
            mz = mz_a[i, j, k, s]
            pxx_a[i, j, k, s] -= mx * mx * inv_r
            pyy_a[i, j, k, s] -= my * my * inv_r
            pzz_a[i, j, k, s] -= mz * mz * inv_r
            pxy_a[i, j, k, s] -= mx * my * inv_r
            pxz_a[i, j, k, s] -= mx * mz * inv_r
            pyz_a[i, j, k, s] -= my * mz * inv_r
        end
    end
    return nothing
end

# ------------------------------------------------------------------------------
# Pure-Julia nodal GLL Maxwell DG FAB loop (shared by runtime & PrecompileTools)
# ------------------------------------------------------------------------------
# Single 1D GLL line along any axis using cyclic permutation:
#   axis x: (u1, u2, v1, v2) = (Ey, Ez, By, Bz), (di, dj, dk) = (1, 0, 0), stride = 1
#   axis y: (u1, u2, v1, v2) = (Ez, Ex, Bz, Bx), (di, dj, dk) = (0, 1, 0), stride = P
#   axis z: (u1, u2, v1, v2) = (Ex, Ey, Bx, By), (di, dj, dk) = (0, 0, 1), stride = P*P
@muladd @inline function _maxwell_dg_line!(
        rhs_u1, rhs_u2, rhs_v1, rhs_v2,
        u1, u2, v1, v2,
        i::Int, j::Int, k::Int,
        di::Int, dj::Int, dk::Int,
        base::Int, stride::Int,
        D::SMatrix{P, P, Float64},
        two_inv_h::Float64,
        c_lo::Float64, c_hi::Float64,
        tau::Float64, ::Val{P},
    ) where {P}
    @inbounds begin
        if P > 1
            for a in 1:P
                d_u1 = 0.0; d_u2 = 0.0; d_v1 = 0.0; d_v2 = 0.0
                for g in 1:P
                    sg = base + (g - 1) * stride + 1
                    dg = D[a, g]
                    d_u1 += dg * u1[i, j, k, sg]
                    d_u2 += dg * u2[i, j, k, sg]
                    d_v1 += dg * v1[i, j, k, sg]
                    d_v2 += dg * v2[i, j, k, sg]
                end
                s = base + (a - 1) * stride + 1
                rhs_u1[i, j, k, s] -= two_inv_h * d_v2
                rhs_u2[i, j, k, s] += two_inv_h * d_v1
                rhs_v1[i, j, k, s] += two_inv_h * d_u2
                rhs_v2[i, j, k, s] -= two_inv_h * d_u1
            end
        end
        s1 = base + 1
        sP = base + (P - 1) * stride + 1
        du1 = u1[i + di, j + dj, k + dk, s1] - u1[i, j, k, sP]
        du2 = u2[i + di, j + dj, k + dk, s1] - u2[i, j, k, sP]
        dv1 = v1[i + di, j + dj, k + dk, s1] - v1[i, j, k, sP]
        dv2 = v2[i + di, j + dj, k + dk, s1] - v2[i, j, k, sP]
        rhs_u1[i, j, k, sP] -= c_hi * (dv2 - tau * du1)
        rhs_u2[i, j, k, sP] -= c_hi * (-dv1 - tau * du2)
        rhs_v1[i, j, k, sP] -= c_hi * (-du2 - tau * dv1)
        rhs_v2[i, j, k, sP] -= c_hi * (du1 - tau * dv2)

        du1 = u1[i, j, k, s1] - u1[i - di, j - dj, k - dk, sP]
        du2 = u2[i, j, k, s1] - u2[i - di, j - dj, k - dk, sP]
        dv1 = v1[i, j, k, s1] - v1[i - di, j - dj, k - dk, sP]
        dv2 = v2[i, j, k, s1] - v2[i - di, j - dj, k - dk, sP]
        rhs_u1[i, j, k, s1] -= c_lo * (dv2 + tau * du1)
        rhs_u2[i, j, k, s1] -= c_lo * (-dv1 + tau * du2)
        rhs_v1[i, j, k, s1] -= c_lo * (-du2 + tau * dv1)
        rhs_v2[i, j, k, s1] -= c_lo * (du1 + tau * dv2)
    end
    return nothing
end

@muladd function _maxwell_dg_fab!(
        rhs_ex, rhs_ey, rhs_ez, rhs_bx, rhs_by, rhs_bz,
        ex, ey, ez, bx, by, bz,
        jx, jy, jz,
        rx::UnitRange{Int}, ry::UnitRange{Int}, rz::UnitRange{Int},
        D::SMatrix{P, P, Float64},
        w1_inv::Float64, wP_inv::Float64,
        inv_dx::NTuple{3, Float64},
        wpe_wce::Float64,
        tau::Float64,
        ::Val{ND}, ::Val{P},
    ) where {ND, P}
    nn = P^ND
    two_inv_dx = 2.0 * inv_dx[1]
    two_inv_dy = ND >= 2 ? 2.0 * inv_dx[2] : 0.0
    two_inv_dz = ND == 3 ? 2.0 * inv_dx[3] : 0.0

    # Initialize RHS with current source: dE/dt = ... - (ωpe/ωce) J, dB/dt = ...
    @inbounds for k in rz, j in ry, i in rx, s in 1:nn
        rhs_ex[i, j, k, s] = -wpe_wce * jx[i, j, k, s]
        rhs_ey[i, j, k, s] = -wpe_wce * jy[i, j, k, s]
        rhs_ez[i, j, k, s] = -wpe_wce * jz[i, j, k, s]
        rhs_bx[i, j, k, s] = 0.0
        rhs_by[i, j, k, s] = 0.0
        rhs_bz[i, j, k, s] = 0.0
    end

    # ---- Axis x ----
    c_x_lo = inv_dx[1] * w1_inv
    c_x_hi = inv_dx[1] * wP_inv
    n_tx = ND == 1 ? 1 : P^(ND - 1)
    @inbounds for k in rz, j in ry, i in rx
        for t in 0:(n_tx - 1)
            _maxwell_dg_line!(
                rhs_ey, rhs_ez, rhs_by, rhs_bz, ey, ez, by, bz,
                i, j, k, 1, 0, 0, t * P, 1, D, two_inv_dx, c_x_lo, c_x_hi, tau, Val(P),
            )
        end
    end

    # ---- Axis y ----
    if ND >= 2
        c_y_lo = inv_dx[2] * w1_inv
        c_y_hi = inv_dx[2] * wP_inv
        nz_nodes = ND == 3 ? P : 1
        @inbounds for k in rz, j in ry, i in rx
            for az in 0:(nz_nodes - 1), ax in 0:(P - 1)
                base = az * (P * P) + ax
                _maxwell_dg_line!(
                    rhs_ez, rhs_ex, rhs_bz, rhs_bx, ez, ex, bz, bx,
                    i, j, k, 0, 1, 0, base, P, D, two_inv_dy, c_y_lo, c_y_hi, tau, Val(P),
                )
            end
        end
    end

    # ---- Axis z ----
    if ND == 3
        c_z_lo = inv_dx[3] * w1_inv
        c_z_hi = inv_dx[3] * wP_inv
        @inbounds for k in rz, j in ry, i in rx
            for t in 0:(P * P - 1)
                _maxwell_dg_line!(
                    rhs_ex, rhs_ey, rhs_bx, rhs_by, ex, ey, bx, by,
                    i, j, k, 0, 0, 1, t, P * P, D, two_inv_dz, c_z_lo, c_z_hi, tau, Val(P),
                )
            end
        end
    end
    return nothing
end

@muladd @inline function _maxwell_glm_line!(
        rhs_v, rhs_psi, v, psi,
        i::Int, j::Int, k::Int,
        di::Int, dj::Int, dk::Int,
        base::Int, stride::Int,
        D::SMatrix{P, P, Float64},
        ch_two_inv_h::Float64,
        c_lo_ch::Float64, c_hi_ch::Float64,
        ::Val{P},
    ) where {P}
    @inbounds begin
        if P > 1
            for a in 1:P
                d_v = 0.0; d_psi = 0.0
                for g in 1:P
                    sg = base + (g - 1) * stride + 1
                    dg = D[a, g]
                    d_v += dg * v[i, j, k, sg]
                    d_psi += dg * psi[i, j, k, sg]
                end
                s = base + (a - 1) * stride + 1
                rhs_v[i, j, k, s] -= ch_two_inv_h * d_psi
                rhs_psi[i, j, k, s] -= ch_two_inv_h * d_v
            end
        end
        s1 = base + 1
        sP = base + (P - 1) * stride + 1
        dV = v[i + di, j + dj, k + dk, s1] - v[i, j, k, sP]
        dP = psi[i + di, j + dj, k + dk, s1] - psi[i, j, k, sP]
        rhs_v[i, j, k, sP] -= c_hi_ch * (dP - dV)
        rhs_psi[i, j, k, sP] -= c_hi_ch * (dV - dP)

        dV = v[i, j, k, s1] - v[i - di, j - dj, k - dk, sP]
        dP = psi[i, j, k, s1] - psi[i - di, j - dj, k - dk, sP]
        rhs_v[i, j, k, s1] -= c_lo_ch * (dP + dV)
        rhs_psi[i, j, k, s1] -= c_lo_ch * (dV + dP)
    end
    return nothing
end

@muladd function _maxwell_glm_fab!(
        rhs_vx, rhs_vy, rhs_vz, rhs_psi,
        vx, vy, vz, psi,
        src,
        rx::UnitRange{Int}, ry::UnitRange{Int}, rz::UnitRange{Int},
        D::SMatrix{P, P, Float64},
        w1_inv::Float64, wP_inv::Float64,
        inv_dx::NTuple{3, Float64},
        ch::Float64,
        gamma::Float64,
        src_scale::Float64,
        ::Val{ND}, ::Val{P},
    ) where {ND, P}
    nn = P^ND
    ch_two_inv_dx = ch * 2.0 * inv_dx[1]
    ch_two_inv_dy = ND >= 2 ? ch * 2.0 * inv_dx[2] : 0.0
    ch_two_inv_dz = ND == 3 ? ch * 2.0 * inv_dx[3] : 0.0

    @inbounds for k in rz, j in ry, i in rx, s in 1:nn
        s_val = src === nothing ? 0.0 : src_scale * src[i, j, k, s]
        rhs_psi[i, j, k, s] = ch * s_val - gamma * psi[i, j, k, s]
    end

    c_x_lo = inv_dx[1] * w1_inv * ch
    c_x_hi = inv_dx[1] * wP_inv * ch
    n_tx = ND == 1 ? 1 : P^(ND - 1)
    @inbounds for k in rz, j in ry, i in rx
        for t in 0:(n_tx - 1)
            _maxwell_glm_line!(rhs_vx, rhs_psi, vx, psi, i, j, k, 1, 0, 0, t * P, 1, D, ch_two_inv_dx, c_x_lo, c_x_hi, Val(P))
        end
    end

    if ND >= 2
        c_y_lo = inv_dx[2] * w1_inv * ch
        c_y_hi = inv_dx[2] * wP_inv * ch
        nz_nodes = ND == 3 ? P : 1
        @inbounds for k in rz, j in ry, i in rx
            for az in 0:(nz_nodes - 1), ax in 0:(P - 1)
                _maxwell_glm_line!(rhs_vy, rhs_psi, vy, psi, i, j, k, 0, 1, 0, az * (P * P) + ax, P, D, ch_two_inv_dy, c_y_lo, c_y_hi, Val(P))
            end
        end
    end

    if ND == 3
        c_z_lo = inv_dx[3] * w1_inv * ch
        c_z_hi = inv_dx[3] * wP_inv * ch
        @inbounds for k in rz, j in ry, i in rx
            for t in 0:(P * P - 1)
                _maxwell_glm_line!(rhs_vz, rhs_psi, vz, psi, i, j, k, 0, 0, 1, t, P * P, D, ch_two_inv_dz, c_z_lo, c_z_hi, Val(P))
            end
        end
    end
    return nothing
end

@noinline function _maxwell_glm_rhs_cpu!(
        fields::MaxwellFields{ND},
        grid::HermiteGrid{ND},
        ::Val{P},
        use_glm_B::Bool,
        use_glm_E::Bool,
    ) where {ND, P}
    basis = _cached_gll_basis_f64(Val(P))
    buf = fields._glm_buf
    @inbounds begin
        glm_ch = buf[1]
        gamma_B = buf[2]
        glm_ce = buf[3]
        gamma_E = buf[4]
        wpe_wce = buf[5]
    end
    inv_dx = AMReX.inv_cell_sizes(grid, grid.coupling_level)
    D = basis.D
    w1_inv = basis.w_inv[1]
    wP_inv = basis.w_inv[P]
    AMReX.each_fab(fields.Ex) do mfi, vbx, ex
        rx, ry, rz = AMReX.bounds(vbx)
        if use_glm_B
            bx = AMReX.array4(fields.Bx, mfi)
            by = AMReX.array4(fields.By, mfi)
            bz = AMReX.array4(fields.Bz, mfi)
            rhs_bx = AMReX.array4(fields.rhs_Bx, mfi)
            rhs_by = AMReX.array4(fields.rhs_By, mfi)
            rhs_bz = AMReX.array4(fields.rhs_Bz, mfi)
            psi_B = AMReX.array4(fields.psi_B, mfi)
            rhs_psi_B = AMReX.array4(fields.rhs_psi_B, mfi)
            _maxwell_glm_fab!(
                rhs_bx, rhs_by, rhs_bz, rhs_psi_B,
                bx, by, bz, psi_B, nothing,
                rx, ry, rz, D, w1_inv, wP_inv, inv_dx, glm_ch, gamma_B, 0.0,
                Val(ND), Val(P),
            )
        end
        if use_glm_E
            ey = AMReX.array4(fields.Ey, mfi)
            ez = AMReX.array4(fields.Ez, mfi)
            rhs_ex = AMReX.array4(fields.rhs_Ex, mfi)
            rhs_ey = AMReX.array4(fields.rhs_Ey, mfi)
            rhs_ez = AMReX.array4(fields.rhs_Ez, mfi)
            phi_E = AMReX.array4(fields.phi_E, mfi)
            rhs_phi_E = AMReX.array4(fields.rhs_phi_E, mfi)
            rho = AMReX.array4(fields.rho, mfi)
            _maxwell_glm_fab!(
                rhs_ex, rhs_ey, rhs_ez, rhs_phi_E,
                ex, ey, ez, phi_E, rho,
                rx, ry, rz, D, w1_inv, wP_inv, inv_dx, glm_ce, gamma_E, wpe_wce,
                Val(ND), Val(P),
            )
        end
    end
    return nothing
end

function _maxwell_rhs_body!(
        fields::MaxwellFields{ND},
        grid::HermiteGrid{ND},
        basis::GLLBasis{P, Float64},
        tau::Float64,
        wpe_wce::Float64,
        use_glm_B::Bool,
        glm_ch::Float64,
        glm_cr::Float64,
        use_glm_E::Bool,
        glm_ce::Float64,
        glm_ce_cr::Float64,
    ) where {ND, P}
    inv_dx = AMReX.inv_cell_sizes(grid, grid.coupling_level)
    D = basis.D
    w1_inv = basis.w_inv[1]
    wP_inv = basis.w_inv[P]
    dx_min = (use_glm_B || use_glm_E) ? minimum(d -> 1.0 / inv_dx[d], 1:ND) : 1.0
    gamma_B = use_glm_B ? glm_ch / (glm_cr * dx_min) : 0.0
    gamma_E = use_glm_E ? glm_ce / (glm_ce_cr * dx_min) : 0.0
    if grid.is_gpu
        _gpu_maxwell_rhs!(
            grid, fields, basis, tau, wpe_wce,
            use_glm_B, glm_ch, gamma_B,
            use_glm_E, glm_ce, gamma_E,
        )
        return nothing
    end

    AMReX.each_fab(fields.Ex) do mfi, vbx, ex
        ey = AMReX.array4(fields.Ey, mfi)
        ez = AMReX.array4(fields.Ez, mfi)
        bx = AMReX.array4(fields.Bx, mfi)
        by = AMReX.array4(fields.By, mfi)
        bz = AMReX.array4(fields.Bz, mfi)
        jx = AMReX.array4(fields.Jx, mfi)
        jy = AMReX.array4(fields.Jy, mfi)
        jz = AMReX.array4(fields.Jz, mfi)
        rhs_ex = AMReX.array4(fields.rhs_Ex, mfi)
        rhs_ey = AMReX.array4(fields.rhs_Ey, mfi)
        rhs_ez = AMReX.array4(fields.rhs_Ez, mfi)
        rhs_bx = AMReX.array4(fields.rhs_Bx, mfi)
        rhs_by = AMReX.array4(fields.rhs_By, mfi)
        rhs_bz = AMReX.array4(fields.rhs_Bz, mfi)
        rx, ry, rz = AMReX.bounds(vbx)

        _maxwell_dg_fab!(
            rhs_ex, rhs_ey, rhs_ez, rhs_bx, rhs_by, rhs_bz,
            ex, ey, ez, bx, by, bz, jx, jy, jz,
            rx, ry, rz, D, w1_inv, wP_inv, inv_dx, wpe_wce, tau,
            Val(ND), Val(P),
        )
    end
    if use_glm_B || use_glm_E
        buf = fields._glm_buf
        @inbounds begin
            buf[1] = glm_ch
            buf[2] = gamma_B
            buf[3] = glm_ce
            buf[4] = gamma_E
            buf[5] = wpe_wce
        end
        _cold_call!(_maxwell_glm_rhs_cpu!, fields, grid, Val(P), use_glm_B, use_glm_E)
    end
    return nothing
end

function _maxwell_rhs_core!(
        fields::MaxwellFields{ND},
        grid::HermiteGrid{ND},
        basis::GLLBasis{P, Float64},
        flux::Symbol,
        wpe_wce::Float64,
        bc_type::Symbol,
        bc_config::Union{Nothing, BoundaryConfig{ND}},
        ext_em_bc_cb,
        glm_ch::Float64,
        glm_cr::Float64,
        glm_ce::Float64,
        glm_ce_cr::Float64,
    ) where {ND, P}
    tau = flux === :central ? 0.0 : (flux === :upwind ? 1.0 : throw(ArgumentError("Unsupported Maxwell flux :$flux (use :central or :upwind)")))
    use_glm_B = glm_ch > 0.0
    use_glm_E = glm_ce > 0.0
    _fill_em_ghosts_core!(fields, grid, bc_type, bc_config, ext_em_bc_cb, use_glm_B, use_glm_E)
    _maxwell_rhs_body!(fields, grid, basis, tau, wpe_wce, use_glm_B, glm_ch, glm_cr, use_glm_E, glm_ce, glm_ce_cr)
    return nothing
end

"""
    maxwell_rhs!(fields::MaxwellFields{ND}, grid::HermiteGrid{ND}, basis::GLLBasis{P, Float64};
                 flux=:central, wpe_wce=1.0, bc_type=:outflow, ext_em_bc_cb=nothing,
                 glm_ch=0.0, glm_cr=0.18, glm_ce=0.0, glm_ce_cr=0.18)

Compute the semi-discrete nodal GLL DG right-hand side for Maxwell's equations
into `fields.rhs_Ex..Bz` (and `fields.rhs_psi_B` / `fields.rhs_phi_E` when GLM
divergence cleaning is enabled), using `:central` (`τ = 0`, energy-conserving) or
`:upwind` (`τ = 1`, characteristic upwind) numerical fluxes.
"""
function maxwell_rhs!(
        fields::MaxwellFields{ND},
        grid::HermiteGrid{ND},
        basis::GLLBasis{P, Float64};
        flux::Symbol = :central,
        wpe_wce::Float64 = 1.0,
        bc_type::Symbol = :outflow,
        bc_config::Union{Nothing, BoundaryConfig{ND}} = nothing,
        ext_em_bc_cb = nothing,
        glm_ch::Float64 = 0.0,
        glm_cr::Float64 = 0.18,
        glm_ce::Float64 = 0.0,
        glm_ce_cr::Float64 = 0.18,
    ) where {ND, P}
    return _maxwell_rhs_core!(
        fields, grid, basis, flux, wpe_wce, bc_type, bc_config, ext_em_bc_cb,
        glm_ch, glm_cr, glm_ce, glm_ce_cr,
    )
end
