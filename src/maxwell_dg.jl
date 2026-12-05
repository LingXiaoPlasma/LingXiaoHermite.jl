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

        if st isa SpeciesState
            Mx, My, Mz = sp.M
            AMReX.each_fab(fields.rho) do mfi, vbx, rho_arr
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
                    for s in 1:nn
                        c000 = Float64(C[1, 1, 1, s, ix, jy, kz])
                        c100 = Mx >= 2 ? Float64(C[2, 1, 1, s, ix, jy, kz]) : 0.0
                        c010 = My >= 2 ? Float64(C[1, 2, 1, s, ix, jy, kz]) : 0.0
                        c001 = Mz >= 2 ? Float64(C[1, 1, 2, s, ix, jy, kz]) : 0.0

                        rho_arr[ig, jg, kg, s] += q_vol * c000
                        jx_arr[ig, jg, kg, s] += q_vol * (ux * c000 + αx * inv_sqrt2 * c100)
                        jy_arr[ig, jg, kg, s] += q_vol * (uy * c000 + αy * inv_sqrt2 * c010)
                        jz_arr[ig, jg, kg, s] += q_vol * (uz * c000 + αz * inv_sqrt2 * c001)
                    end
                end
            end
        else
            tbl = st.table
            i000, i100, i010, i001 = tbl.idx_000, tbl.idx_100, tbl.idx_010, tbl.idx_001
            AMReX.each_fab(fields.rho) do mfi, vbx, rho_arr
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
                    for s in 1:nn
                        c000 = i000 > 0 ? Float64(C[i000, s, ix, jy, kz]) : 0.0
                        c100 = i100 > 0 ? Float64(C[i100, s, ix, jy, kz]) : 0.0
                        c010 = i010 > 0 ? Float64(C[i010, s, ix, jy, kz]) : 0.0
                        c001 = i001 > 0 ? Float64(C[i001, s, ix, jy, kz]) : 0.0

                        rho_arr[ig, jg, kg, s] += q_vol * c000
                        jx_arr[ig, jg, kg, s] += q_vol * (ux * c000 + αx * inv_sqrt2 * c100)
                        jy_arr[ig, jg, kg, s] += q_vol * (uy * c000 + αy * inv_sqrt2 * c010)
                        jz_arr[ig, jg, kg, s] += q_vol * (uz * c000 + αz * inv_sqrt2 * c001)
                    end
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
        Mx, My, Mz = sp.M
        tbl = st isa SparseSpeciesState ? st.table : nothing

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
                for s in 1:nn
                    if tbl === nothing
                        c000 = Float64(C[1, 1, 1, s, ix, jy, kz])
                        c100 = Mx >= 2 ? Float64(C[2, 1, 1, s, ix, jy, kz]) : 0.0
                        c010 = My >= 2 ? Float64(C[1, 2, 1, s, ix, jy, kz]) : 0.0
                        c001 = Mz >= 2 ? Float64(C[1, 1, 2, s, ix, jy, kz]) : 0.0
                        c200 = Mx >= 3 ? Float64(C[3, 1, 1, s, ix, jy, kz]) : 0.0
                        c020 = My >= 3 ? Float64(C[1, 3, 1, s, ix, jy, kz]) : 0.0
                        c002 = Mz >= 3 ? Float64(C[1, 1, 3, s, ix, jy, kz]) : 0.0
                        c110 = (Mx >= 2 && My >= 2) ? Float64(C[2, 2, 1, s, ix, jy, kz]) : 0.0
                        c101 = (Mx >= 2 && Mz >= 2) ? Float64(C[2, 1, 2, s, ix, jy, kz]) : 0.0
                        c011 = (My >= 2 && Mz >= 2) ? Float64(C[1, 2, 2, s, ix, jy, kz]) : 0.0
                    else
                        c000 = tbl.idx_000 > 0 ? Float64(C[tbl.idx_000, s, ix, jy, kz]) : 0.0
                        c100 = tbl.idx_100 > 0 ? Float64(C[tbl.idx_100, s, ix, jy, kz]) : 0.0
                        c010 = tbl.idx_010 > 0 ? Float64(C[tbl.idx_010, s, ix, jy, kz]) : 0.0
                        c001 = tbl.idx_001 > 0 ? Float64(C[tbl.idx_001, s, ix, jy, kz]) : 0.0
                        c200 = tbl.idx_200 > 0 ? Float64(C[tbl.idx_200, s, ix, jy, kz]) : 0.0
                        c020 = tbl.idx_020 > 0 ? Float64(C[tbl.idx_020, s, ix, jy, kz]) : 0.0
                        c002 = tbl.idx_002 > 0 ? Float64(C[tbl.idx_002, s, ix, jy, kz]) : 0.0
                        c110 = tbl.idx_110 > 0 ? Float64(C[tbl.idx_110, s, ix, jy, kz]) : 0.0
                        c101 = tbl.idx_101 > 0 ? Float64(C[tbl.idx_101, s, ix, jy, kz]) : 0.0
                        c011 = tbl.idx_011 > 0 ? Float64(C[tbl.idx_011, s, ix, jy, kz]) : 0.0
                    end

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
    @inbounds for k in rz, j in ry, i in rx
        for s in 1:nn
            rhs_ex[i, j, k, s] = -wpe_wce * jx[i, j, k, s]
            rhs_ey[i, j, k, s] = -wpe_wce * jy[i, j, k, s]
            rhs_ez[i, j, k, s] = -wpe_wce * jz[i, j, k, s]
            rhs_bx[i, j, k, s] = 0.0
            rhs_by[i, j, k, s] = 0.0
            rhs_bz[i, j, k, s] = 0.0
        end
    end

    # ---- Axis x: Fx(U) = (0, Bz, -By, 0, -Ez, Ey), |Fx|(U) = (0, Ey, Ez, 0, By, Bz) ----
    c_x_lo = inv_dx[1] * w1_inv
    c_x_hi = inv_dx[1] * wP_inv
    @inbounds for k in rz, j in ry, i in rx
        if ND == 1
            if P > 1
                for ax in 1:P
                    d_ey = 0.0; d_ez = 0.0; d_by = 0.0; d_bz = 0.0
                    for g in 1:P
                        dg = D[ax, g]
                        d_ey += dg * ey[i, j, k, g]
                        d_ez += dg * ez[i, j, k, g]
                        d_by += dg * by[i, j, k, g]
                        d_bz += dg * bz[i, j, k, g]
                    end
                    rhs_ey[i, j, k, ax] -= two_inv_dx * d_bz
                    rhs_ez[i, j, k, ax] += two_inv_dx * d_by
                    rhs_by[i, j, k, ax] += two_inv_dx * d_ez
                    rhs_bz[i, j, k, ax] -= two_inv_dx * d_ey
                end
            end
            # Right face (i+1/2): Δ⁺U = U_{i+1, 1} - U_{i, P}
            dEy = ey[i + 1, j, k, 1] - ey[i, j, k, P]
            dEz = ez[i + 1, j, k, 1] - ez[i, j, k, P]
            dBy = by[i + 1, j, k, 1] - by[i, j, k, P]
            dBz = bz[i + 1, j, k, 1] - bz[i, j, k, P]
            rhs_ey[i, j, k, P] -= c_x_hi * (dBz - tau * dEy)
            rhs_ez[i, j, k, P] -= c_x_hi * (-dBy - tau * dEz)
            rhs_by[i, j, k, P] -= c_x_hi * (-dEz - tau * dBy)
            rhs_bz[i, j, k, P] -= c_x_hi * (dEy - tau * dBz)

            # Left face (i-1/2): Δ⁻U = U_{i, 1} - U_{i-1, P}
            dEy = ey[i, j, k, 1] - ey[i - 1, j, k, P]
            dEz = ez[i, j, k, 1] - ez[i - 1, j, k, P]
            dBy = by[i, j, k, 1] - by[i - 1, j, k, P]
            dBz = bz[i, j, k, 1] - bz[i - 1, j, k, P]
            rhs_ey[i, j, k, 1] -= c_x_lo * (dBz + tau * dEy)
            rhs_ez[i, j, k, 1] -= c_x_lo * (-dBy + tau * dEz)
            rhs_by[i, j, k, 1] -= c_x_lo * (-dEz + tau * dBy)
            rhs_bz[i, j, k, 1] -= c_x_lo * (dEy + tau * dBz)
        elseif ND == 2
            for ay in 1:P
                if P > 1
                    for ax in 1:P
                        d_ey = 0.0; d_ez = 0.0; d_by = 0.0; d_bz = 0.0
                        for g in 1:P
                            sg = node_index_2d(g, ay, P)
                            dg = D[ax, g]
                            d_ey += dg * ey[i, j, k, sg]
                            d_ez += dg * ez[i, j, k, sg]
                            d_by += dg * by[i, j, k, sg]
                            d_bz += dg * bz[i, j, k, sg]
                        end
                        s = node_index_2d(ax, ay, P)
                        rhs_ey[i, j, k, s] -= two_inv_dx * d_bz
                        rhs_ez[i, j, k, s] += two_inv_dx * d_by
                        rhs_by[i, j, k, s] += two_inv_dx * d_ez
                        rhs_bz[i, j, k, s] -= two_inv_dx * d_ey
                    end
                end
                s1 = node_index_2d(1, ay, P)
                sP = node_index_2d(P, ay, P)
                dEy = ey[i + 1, j, k, s1] - ey[i, j, k, sP]
                dEz = ez[i + 1, j, k, s1] - ez[i, j, k, sP]
                dBy = by[i + 1, j, k, s1] - by[i, j, k, sP]
                dBz = bz[i + 1, j, k, s1] - bz[i, j, k, sP]
                rhs_ey[i, j, k, sP] -= c_x_hi * (dBz - tau * dEy)
                rhs_ez[i, j, k, sP] -= c_x_hi * (-dBy - tau * dEz)
                rhs_by[i, j, k, sP] -= c_x_hi * (-dEz - tau * dBy)
                rhs_bz[i, j, k, sP] -= c_x_hi * (dEy - tau * dBz)

                dEy = ey[i, j, k, s1] - ey[i - 1, j, k, sP]
                dEz = ez[i, j, k, s1] - ez[i - 1, j, k, sP]
                dBy = by[i, j, k, s1] - by[i - 1, j, k, sP]
                dBz = bz[i, j, k, s1] - bz[i - 1, j, k, sP]
                rhs_ey[i, j, k, s1] -= c_x_lo * (dBz + tau * dEy)
                rhs_ez[i, j, k, s1] -= c_x_lo * (-dBy + tau * dEz)
                rhs_by[i, j, k, s1] -= c_x_lo * (-dEz + tau * dBy)
                rhs_bz[i, j, k, s1] -= c_x_lo * (dEy + tau * dBz)
            end
        else
            for az in 1:P, ay in 1:P
                if P > 1
                    for ax in 1:P
                        d_ey = 0.0; d_ez = 0.0; d_by = 0.0; d_bz = 0.0
                        for g in 1:P
                            sg = node_index_3d(g, ay, az, P)
                            dg = D[ax, g]
                            d_ey += dg * ey[i, j, k, sg]
                            d_ez += dg * ez[i, j, k, sg]
                            d_by += dg * by[i, j, k, sg]
                            d_bz += dg * bz[i, j, k, sg]
                        end
                        s = node_index_3d(ax, ay, az, P)
                        rhs_ey[i, j, k, s] -= two_inv_dx * d_bz
                        rhs_ez[i, j, k, s] += two_inv_dx * d_by
                        rhs_by[i, j, k, s] += two_inv_dx * d_ez
                        rhs_bz[i, j, k, s] -= two_inv_dx * d_ey
                    end
                end
                s1 = node_index_3d(1, ay, az, P)
                sP = node_index_3d(P, ay, az, P)
                dEy = ey[i + 1, j, k, s1] - ey[i, j, k, sP]
                dEz = ez[i + 1, j, k, s1] - ez[i, j, k, sP]
                dBy = by[i + 1, j, k, s1] - by[i, j, k, sP]
                dBz = bz[i + 1, j, k, s1] - bz[i, j, k, sP]
                rhs_ey[i, j, k, sP] -= c_x_hi * (dBz - tau * dEy)
                rhs_ez[i, j, k, sP] -= c_x_hi * (-dBy - tau * dEz)
                rhs_by[i, j, k, sP] -= c_x_hi * (-dEz - tau * dBy)
                rhs_bz[i, j, k, sP] -= c_x_hi * (dEy - tau * dBz)

                dEy = ey[i, j, k, s1] - ey[i - 1, j, k, sP]
                dEz = ez[i, j, k, s1] - ez[i - 1, j, k, sP]
                dBy = by[i, j, k, s1] - by[i - 1, j, k, sP]
                dBz = bz[i, j, k, s1] - bz[i - 1, j, k, sP]
                rhs_ey[i, j, k, s1] -= c_x_lo * (dBz + tau * dEy)
                rhs_ez[i, j, k, s1] -= c_x_lo * (-dBy + tau * dEz)
                rhs_by[i, j, k, s1] -= c_x_lo * (-dEz + tau * dBy)
                rhs_bz[i, j, k, s1] -= c_x_lo * (dEy + tau * dBz)
            end
        end
    end

    # ---- Axis y: Fy(U) = (-Bz, 0, Bx, Ez, 0, -Ex), |Fy|(U) = (Ex, 0, Ez, Bx, 0, Bz) ----
    if ND >= 2
        c_y_lo = inv_dx[2] * w1_inv
        c_y_hi = inv_dx[2] * wP_inv
        @inbounds for k in rz, j in ry, i in rx
            if ND == 2
                for ax in 1:P
                    if P > 1
                        for ay in 1:P
                            d_ex = 0.0; d_ez = 0.0; d_bx = 0.0; d_bz = 0.0
                            for g in 1:P
                                sg = node_index_2d(ax, g, P)
                                dg = D[ay, g]
                                d_ex += dg * ex[i, j, k, sg]
                                d_ez += dg * ez[i, j, k, sg]
                                d_bx += dg * bx[i, j, k, sg]
                                d_bz += dg * bz[i, j, k, sg]
                            end
                            s = node_index_2d(ax, ay, P)
                            rhs_ex[i, j, k, s] += two_inv_dy * d_bz
                            rhs_ez[i, j, k, s] -= two_inv_dy * d_bx
                            rhs_bx[i, j, k, s] -= two_inv_dy * d_ez
                            rhs_bz[i, j, k, s] += two_inv_dy * d_ex
                        end
                    end
                    s1 = node_index_2d(ax, 1, P)
                    sP = node_index_2d(ax, P, P)
                    dEx = ex[i, j + 1, k, s1] - ex[i, j, k, sP]
                    dEz = ez[i, j + 1, k, s1] - ez[i, j, k, sP]
                    dBx = bx[i, j + 1, k, s1] - bx[i, j, k, sP]
                    dBz = bz[i, j + 1, k, s1] - bz[i, j, k, sP]
                    rhs_ex[i, j, k, sP] -= c_y_hi * (-dBz - tau * dEx)
                    rhs_ez[i, j, k, sP] -= c_y_hi * (dBx - tau * dEz)
                    rhs_bx[i, j, k, sP] -= c_y_hi * (dEz - tau * dBx)
                    rhs_bz[i, j, k, sP] -= c_y_hi * (-dEx - tau * dBz)

                    dEx = ex[i, j, k, s1] - ex[i, j - 1, k, sP]
                    dEz = ez[i, j, k, s1] - ez[i, j - 1, k, sP]
                    dBx = bx[i, j, k, s1] - bx[i, j - 1, k, sP]
                    dBz = bz[i, j, k, s1] - bz[i, j - 1, k, sP]
                    rhs_ex[i, j, k, s1] -= c_y_lo * (-dBz + tau * dEx)
                    rhs_ez[i, j, k, s1] -= c_y_lo * (dBx + tau * dEz)
                    rhs_bx[i, j, k, s1] -= c_y_lo * (dEz + tau * dBx)
                    rhs_bz[i, j, k, s1] -= c_y_lo * (-dEx + tau * dBz)
                end
            else
                for az in 1:P, ax in 1:P
                    if P > 1
                        for ay in 1:P
                            d_ex = 0.0; d_ez = 0.0; d_bx = 0.0; d_bz = 0.0
                            for g in 1:P
                                sg = node_index_3d(ax, g, az, P)
                                dg = D[ay, g]
                                d_ex += dg * ex[i, j, k, sg]
                                d_ez += dg * ez[i, j, k, sg]
                                d_bx += dg * bx[i, j, k, sg]
                                d_bz += dg * bz[i, j, k, sg]
                            end
                            s = node_index_3d(ax, ay, az, P)
                            rhs_ex[i, j, k, s] += two_inv_dy * d_bz
                            rhs_ez[i, j, k, s] -= two_inv_dy * d_bx
                            rhs_bx[i, j, k, s] -= two_inv_dy * d_ez
                            rhs_bz[i, j, k, s] += two_inv_dy * d_ex
                        end
                    end
                    s1 = node_index_3d(ax, 1, az, P)
                    sP = node_index_3d(ax, P, az, P)
                    dEx = ex[i, j + 1, k, s1] - ex[i, j, k, sP]
                    dEz = ez[i, j + 1, k, s1] - ez[i, j, k, sP]
                    dBx = bx[i, j + 1, k, s1] - bx[i, j, k, sP]
                    dBz = bz[i, j + 1, k, s1] - bz[i, j, k, sP]
                    rhs_ex[i, j, k, sP] -= c_y_hi * (-dBz - tau * dEx)
                    rhs_ez[i, j, k, sP] -= c_y_hi * (dBx - tau * dEz)
                    rhs_bx[i, j, k, sP] -= c_y_hi * (dEz - tau * dBx)
                    rhs_bz[i, j, k, sP] -= c_y_hi * (-dEx - tau * dBz)

                    dEx = ex[i, j, k, s1] - ex[i, j - 1, k, sP]
                    dEz = ez[i, j, k, s1] - ez[i, j - 1, k, sP]
                    dBx = bx[i, j, k, s1] - bx[i, j - 1, k, sP]
                    dBz = bz[i, j, k, s1] - bz[i, j - 1, k, sP]
                    rhs_ex[i, j, k, s1] -= c_y_lo * (-dBz + tau * dEx)
                    rhs_ez[i, j, k, s1] -= c_y_lo * (dBx + tau * dEz)
                    rhs_bx[i, j, k, s1] -= c_y_lo * (dEz + tau * dBx)
                    rhs_bz[i, j, k, s1] -= c_y_lo * (-dEx + tau * dBz)
                end
            end
        end
    end

    # ---- Axis z: Fz(U) = (By, -Bx, 0, -Ey, Ex, 0), |Fz|(U) = (Ex, Ey, 0, Bx, By, 0) ----
    if ND == 3
        c_z_lo = inv_dx[3] * w1_inv
        c_z_hi = inv_dx[3] * wP_inv
        @inbounds for k in rz, j in ry, i in rx
            for ay in 1:P, ax in 1:P
                if P > 1
                    for az in 1:P
                        d_ex = 0.0; d_ey = 0.0; d_bx = 0.0; d_by = 0.0
                        for g in 1:P
                            sg = node_index_3d(ax, ay, g, P)
                            dg = D[az, g]
                            d_ex += dg * ex[i, j, k, sg]
                            d_ey += dg * ey[i, j, k, sg]
                            d_bx += dg * bx[i, j, k, sg]
                            d_by += dg * by[i, j, k, sg]
                        end
                        s = node_index_3d(ax, ay, az, P)
                        rhs_ex[i, j, k, s] -= two_inv_dz * d_by
                        rhs_ey[i, j, k, s] += two_inv_dz * d_bx
                        rhs_bx[i, j, k, s] += two_inv_dz * d_ey
                        rhs_by[i, j, k, s] -= two_inv_dz * d_ex
                    end
                end
                s1 = node_index_3d(ax, ay, 1, P)
                sP = node_index_3d(ax, ay, P, P)
                dEx = ex[i, j, k + 1, s1] - ex[i, j, k, sP]
                dEy = ey[i, j, k + 1, s1] - ey[i, j, k, sP]
                dBx = bx[i, j, k + 1, s1] - bx[i, j, k, sP]
                dBy = by[i, j, k + 1, s1] - by[i, j, k, sP]
                rhs_ex[i, j, k, sP] -= c_z_hi * (dBy - tau * dEx)
                rhs_ey[i, j, k, sP] -= c_z_hi * (-dBx - tau * dEy)
                rhs_bx[i, j, k, sP] -= c_z_hi * (-dEy - tau * dBx)
                rhs_by[i, j, k, sP] -= c_z_hi * (dEx - tau * dBy)

                dEx = ex[i, j, k, s1] - ex[i, j, k - 1, sP]
                dEy = ey[i, j, k, s1] - ey[i, j, k - 1, sP]
                dBx = bx[i, j, k, s1] - bx[i, j, k - 1, sP]
                dBy = by[i, j, k, s1] - by[i, j, k - 1, sP]
                rhs_ex[i, j, k, s1] -= c_z_lo * (dBy + tau * dEx)
                rhs_ey[i, j, k, s1] -= c_z_lo * (-dBx + tau * dEy)
                rhs_bx[i, j, k, s1] -= c_z_lo * (-dEy + tau * dBx)
                rhs_by[i, j, k, s1] -= c_z_lo * (dEx + tau * dBy)
            end
        end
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
    two_inv_dx = 2.0 * inv_dx[1]
    two_inv_dy = ND >= 2 ? 2.0 * inv_dx[2] : 0.0
    two_inv_dz = ND == 3 ? 2.0 * inv_dx[3] : 0.0

    # Initialize scalar multiplier RHS: dψ/dt = -ch (∇⋅V - src_scale*src) - γ ψ
    @inbounds for k in rz, j in ry, i in rx
        for s in 1:nn
            s_val = src === nothing ? 0.0 : src_scale * src[i, j, k, s]
            rhs_psi[i, j, k, s] = ch * s_val - gamma * psi[i, j, k, s]
        end
    end

    # ---- Axis x ----
    c_x_lo = inv_dx[1] * w1_inv
    c_x_hi = inv_dx[1] * wP_inv
    @inbounds for k in rz, j in ry, i in rx
        if ND == 1
            if P > 1
                for ax in 1:P
                    d_vx = 0.0; d_psi = 0.0
                    for g in 1:P
                        dg = D[ax, g]
                        d_vx += dg * vx[i, j, k, g]
                        d_psi += dg * psi[i, j, k, g]
                    end
                    rhs_vx[i, j, k, ax] -= ch * two_inv_dx * d_psi
                    rhs_psi[i, j, k, ax] -= ch * two_inv_dx * d_vx
                end
            end
            dVx = vx[i + 1, j, k, 1] - vx[i, j, k, P]
            dPsi = psi[i + 1, j, k, 1] - psi[i, j, k, P]
            rhs_vx[i, j, k, P] -= c_x_hi * ch * (dPsi - dVx)
            rhs_psi[i, j, k, P] -= c_x_hi * ch * (dVx - dPsi)

            dVx = vx[i, j, k, 1] - vx[i - 1, j, k, P]
            dPsi = psi[i, j, k, 1] - psi[i - 1, j, k, P]
            rhs_vx[i, j, k, 1] -= c_x_lo * ch * (dPsi + dVx)
            rhs_psi[i, j, k, 1] -= c_x_lo * ch * (dVx + dPsi)
        elseif ND == 2
            for ay in 1:P
                if P > 1
                    for ax in 1:P
                        d_vx = 0.0; d_psi = 0.0
                        for g in 1:P
                            sg = node_index_2d(g, ay, P)
                            dg = D[ax, g]
                            d_vx += dg * vx[i, j, k, sg]
                            d_psi += dg * psi[i, j, k, sg]
                        end
                        s = node_index_2d(ax, ay, P)
                        rhs_vx[i, j, k, s] -= ch * two_inv_dx * d_psi
                        rhs_psi[i, j, k, s] -= ch * two_inv_dx * d_vx
                    end
                end
                s1 = node_index_2d(1, ay, P)
                sP = node_index_2d(P, ay, P)
                dVx = vx[i + 1, j, k, s1] - vx[i, j, k, sP]
                dPsi = psi[i + 1, j, k, s1] - psi[i, j, k, sP]
                rhs_vx[i, j, k, sP] -= c_x_hi * ch * (dPsi - dVx)
                rhs_psi[i, j, k, sP] -= c_x_hi * ch * (dVx - dPsi)

                dVx = vx[i, j, k, s1] - vx[i - 1, j, k, sP]
                dPsi = psi[i, j, k, s1] - psi[i - 1, j, k, sP]
                rhs_vx[i, j, k, s1] -= c_x_lo * ch * (dPsi + dVx)
                rhs_psi[i, j, k, s1] -= c_x_lo * ch * (dVx + dPsi)
            end
        else
            for az in 1:P, ay in 1:P
                if P > 1
                    for ax in 1:P
                        d_vx = 0.0; d_psi = 0.0
                        for g in 1:P
                            sg = node_index_3d(g, ay, az, P)
                            dg = D[ax, g]
                            d_vx += dg * vx[i, j, k, sg]
                            d_psi += dg * psi[i, j, k, sg]
                        end
                        s = node_index_3d(ax, ay, az, P)
                        rhs_vx[i, j, k, s] -= ch * two_inv_dx * d_psi
                        rhs_psi[i, j, k, s] -= ch * two_inv_dx * d_vx
                    end
                end
                s1 = node_index_3d(1, ay, az, P)
                sP = node_index_3d(P, ay, az, P)
                dVx = vx[i + 1, j, k, s1] - vx[i, j, k, sP]
                dPsi = psi[i + 1, j, k, s1] - psi[i, j, k, sP]
                rhs_vx[i, j, k, sP] -= c_x_hi * ch * (dPsi - dVx)
                rhs_psi[i, j, k, sP] -= c_x_hi * ch * (dVx - dPsi)

                dVx = vx[i, j, k, s1] - vx[i - 1, j, k, sP]
                dPsi = psi[i, j, k, s1] - psi[i - 1, j, k, sP]
                rhs_vx[i, j, k, s1] -= c_x_lo * ch * (dPsi + dVx)
                rhs_psi[i, j, k, s1] -= c_x_lo * ch * (dVx + dPsi)
            end
        end
    end

    # ---- Axis y ----
    if ND >= 2
        c_y_lo = inv_dx[2] * w1_inv
        c_y_hi = inv_dx[2] * wP_inv
        @inbounds for k in rz, j in ry, i in rx
            if ND == 2
                for ax in 1:P
                    if P > 1
                        for ay in 1:P
                            d_vy = 0.0; d_psi = 0.0
                            for g in 1:P
                                sg = node_index_2d(ax, g, P)
                                dg = D[ay, g]
                                d_vy += dg * vy[i, j, k, sg]
                                d_psi += dg * psi[i, j, k, sg]
                            end
                            s = node_index_2d(ax, ay, P)
                            rhs_vy[i, j, k, s] -= ch * two_inv_dy * d_psi
                            rhs_psi[i, j, k, s] -= ch * two_inv_dy * d_vy
                        end
                    end
                    s1 = node_index_2d(ax, 1, P)
                    sP = node_index_2d(ax, P, P)
                    dVy = vy[i, j + 1, k, s1] - vy[i, j, k, sP]
                    dPsi = psi[i, j + 1, k, s1] - psi[i, j, k, sP]
                    rhs_vy[i, j, k, sP] -= c_y_hi * ch * (dPsi - dVy)
                    rhs_psi[i, j, k, sP] -= c_y_hi * ch * (dVy - dPsi)

                    dVy = vy[i, j, k, s1] - vy[i, j - 1, k, sP]
                    dPsi = psi[i, j, k, s1] - psi[i, j - 1, k, sP]
                    rhs_vy[i, j, k, s1] -= c_y_lo * ch * (dPsi + dVy)
                    rhs_psi[i, j, k, s1] -= c_y_lo * ch * (dVy + dPsi)
                end
            else
                for az in 1:P, ax in 1:P
                    if P > 1
                        for ay in 1:P
                            d_vy = 0.0; d_psi = 0.0
                            for g in 1:P
                                sg = node_index_3d(ax, g, az, P)
                                dg = D[ay, g]
                                d_vy += dg * vy[i, j, k, sg]
                                d_psi += dg * psi[i, j, k, sg]
                            end
                            s = node_index_3d(ax, ay, az, P)
                            rhs_vy[i, j, k, s] -= ch * two_inv_dy * d_psi
                            rhs_psi[i, j, k, s] -= ch * two_inv_dy * d_vy
                        end
                    end
                    s1 = node_index_3d(ax, 1, az, P)
                    sP = node_index_3d(ax, P, az, P)
                    dVy = vy[i, j + 1, k, s1] - vy[i, j, k, sP]
                    dPsi = psi[i, j + 1, k, s1] - psi[i, j, k, sP]
                    rhs_vy[i, j, k, sP] -= c_y_hi * ch * (dPsi - dVy)
                    rhs_psi[i, j, k, sP] -= c_y_hi * ch * (dVy - dPsi)

                    dVy = vy[i, j, k, s1] - vy[i, j - 1, k, sP]
                    dPsi = psi[i, j, k, s1] - psi[i, j - 1, k, sP]
                    rhs_vy[i, j, k, s1] -= c_y_lo * ch * (dPsi + dVy)
                    rhs_psi[i, j, k, s1] -= c_y_lo * ch * (dVy + dPsi)
                end
            end
        end
    end

    # ---- Axis z ----
    if ND == 3
        c_z_lo = inv_dx[3] * w1_inv
        c_z_hi = inv_dx[3] * wP_inv
        @inbounds for k in rz, j in ry, i in rx
            for ay in 1:P, ax in 1:P
                if P > 1
                    for az in 1:P
                        d_vz = 0.0; d_psi = 0.0
                        for g in 1:P
                            sg = node_index_3d(ax, ay, g, P)
                            dg = D[az, g]
                            d_vz += dg * vz[i, j, k, sg]
                            d_psi += dg * psi[i, j, k, sg]
                        end
                        s = node_index_3d(ax, ay, az, P)
                        rhs_vz[i, j, k, s] -= ch * two_inv_dz * d_psi
                        rhs_psi[i, j, k, s] -= ch * two_inv_dz * d_vz
                    end
                end
                s1 = node_index_3d(ax, ay, 1, P)
                sP = node_index_3d(ax, ay, P, P)
                dVz = vz[i, j, k + 1, s1] - vz[i, j, k, sP]
                dPsi = psi[i, j, k + 1, s1] - psi[i, j, k, sP]
                rhs_vz[i, j, k, sP] -= c_z_hi * ch * (dPsi - dVz)
                rhs_psi[i, j, k, sP] -= c_z_hi * ch * (dVz - dPsi)

                dVz = vz[i, j, k, s1] - vz[i, j, k - 1, sP]
                dPsi = psi[i, j, k, s1] - psi[i, j, k - 1, sP]
                rhs_vz[i, j, k, s1] -= c_z_lo * ch * (dPsi + dVz)
                rhs_psi[i, j, k, s1] -= c_z_lo * ch * (dVz + dPsi)
            end
        end
    end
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
    tau = flux === :central ? 0.0 : (flux === :upwind ? 1.0 : throw(ArgumentError("Unsupported Maxwell flux :$flux (use :central or :upwind)")))
    use_glm_B = glm_ch > 0.0
    use_glm_E = glm_ce > 0.0
    fill_em_ghosts!(fields, grid; bc_type = bc_type, bc_config = bc_config, ext_em_bc_cb = ext_em_bc_cb, glm_B = use_glm_B, glm_E = use_glm_E)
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
        if use_glm_B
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
