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
        species_states::AbstractVector{<:SpeciesState{ND}},
        grid::HermiteGrid{ND},
    ) where {ND}
    AMReX.set_val!(fields.rho, 0.0)
    AMReX.set_val!(fields.Jx, 0.0)
    AMReX.set_val!(fields.Jy, 0.0)
    AMReX.set_val!(fields.Jz, 0.0)
    inv_sqrt2 = inv(sqrt(2.0))

    for st in species_states
        sp = st.species
        Mx, My, Mz = sp.M
        q = Float64(sp.q)
        αx, αy, αz = Float64(sp.alpha[1]), Float64(sp.alpha[2]), Float64(sp.alpha[3])
        ux, uy, uz = Float64(sp.u[1]), Float64(sp.u[2]), Float64(sp.u[3])
        q_vol = q * αx * αy * αz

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
                    jx_arr[ig, jg, kg, s]  += q_vol * (ux * c000 + αx * inv_sqrt2 * c100)
                    jy_arr[ig, jg, kg, s]  += q_vol * (uy * c000 + αy * inv_sqrt2 * c010)
                    jz_arr[ig, jg, kg, s]  += q_vol * (uz * c000 + αz * inv_sqrt2 * c001)
                end
            end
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
            rhs_ey[i, j, k, P] -= c_x_hi * ( dBz - tau * dEy)
            rhs_ez[i, j, k, P] -= c_x_hi * (-dBy - tau * dEz)
            rhs_by[i, j, k, P] -= c_x_hi * (-dEz - tau * dBy)
            rhs_bz[i, j, k, P] -= c_x_hi * ( dEy - tau * dBz)

            # Left face (i-1/2): Δ⁻U = U_{i, 1} - U_{i-1, P}
            dEy = ey[i, j, k, 1] - ey[i - 1, j, k, P]
            dEz = ez[i, j, k, 1] - ez[i - 1, j, k, P]
            dBy = by[i, j, k, 1] - by[i - 1, j, k, P]
            dBz = bz[i, j, k, 1] - bz[i - 1, j, k, P]
            rhs_ey[i, j, k, 1] -= c_x_lo * ( dBz + tau * dEy)
            rhs_ez[i, j, k, 1] -= c_x_lo * (-dBy + tau * dEz)
            rhs_by[i, j, k, 1] -= c_x_lo * (-dEz + tau * dBy)
            rhs_bz[i, j, k, 1] -= c_x_lo * ( dEy + tau * dBz)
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
                rhs_ey[i, j, k, sP] -= c_x_hi * ( dBz - tau * dEy)
                rhs_ez[i, j, k, sP] -= c_x_hi * (-dBy - tau * dEz)
                rhs_by[i, j, k, sP] -= c_x_hi * (-dEz - tau * dBy)
                rhs_bz[i, j, k, sP] -= c_x_hi * ( dEy - tau * dBz)

                dEy = ey[i, j, k, s1] - ey[i - 1, j, k, sP]
                dEz = ez[i, j, k, s1] - ez[i - 1, j, k, sP]
                dBy = by[i, j, k, s1] - by[i - 1, j, k, sP]
                dBz = bz[i, j, k, s1] - bz[i - 1, j, k, sP]
                rhs_ey[i, j, k, s1] -= c_x_lo * ( dBz + tau * dEy)
                rhs_ez[i, j, k, s1] -= c_x_lo * (-dBy + tau * dEz)
                rhs_by[i, j, k, s1] -= c_x_lo * (-dEz + tau * dBy)
                rhs_bz[i, j, k, s1] -= c_x_lo * ( dEy + tau * dBz)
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
                rhs_ey[i, j, k, sP] -= c_x_hi * ( dBz - tau * dEy)
                rhs_ez[i, j, k, sP] -= c_x_hi * (-dBy - tau * dEz)
                rhs_by[i, j, k, sP] -= c_x_hi * (-dEz - tau * dBy)
                rhs_bz[i, j, k, sP] -= c_x_hi * ( dEy - tau * dBz)

                dEy = ey[i, j, k, s1] - ey[i - 1, j, k, sP]
                dEz = ez[i, j, k, s1] - ez[i - 1, j, k, sP]
                dBy = by[i, j, k, s1] - by[i - 1, j, k, sP]
                dBz = bz[i, j, k, s1] - bz[i - 1, j, k, sP]
                rhs_ey[i, j, k, s1] -= c_x_lo * ( dBz + tau * dEy)
                rhs_ez[i, j, k, s1] -= c_x_lo * (-dBy + tau * dEz)
                rhs_by[i, j, k, s1] -= c_x_lo * (-dEz + tau * dBy)
                rhs_bz[i, j, k, s1] -= c_x_lo * ( dEy + tau * dBz)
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
                    rhs_ez[i, j, k, sP] -= c_y_hi * ( dBx - tau * dEz)
                    rhs_bx[i, j, k, sP] -= c_y_hi * ( dEz - tau * dBx)
                    rhs_bz[i, j, k, sP] -= c_y_hi * (-dEx - tau * dBz)

                    dEx = ex[i, j, k, s1] - ex[i, j - 1, k, sP]
                    dEz = ez[i, j, k, s1] - ez[i, j - 1, k, sP]
                    dBx = bx[i, j, k, s1] - bx[i, j - 1, k, sP]
                    dBz = bz[i, j, k, s1] - bz[i, j - 1, k, sP]
                    rhs_ex[i, j, k, s1] -= c_y_lo * (-dBz + tau * dEx)
                    rhs_ez[i, j, k, s1] -= c_y_lo * ( dBx + tau * dEz)
                    rhs_bx[i, j, k, s1] -= c_y_lo * ( dEz + tau * dBx)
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
                    rhs_ez[i, j, k, sP] -= c_y_hi * ( dBx - tau * dEz)
                    rhs_bx[i, j, k, sP] -= c_y_hi * ( dEz - tau * dBx)
                    rhs_bz[i, j, k, sP] -= c_y_hi * (-dEx - tau * dBz)

                    dEx = ex[i, j, k, s1] - ex[i, j - 1, k, sP]
                    dEz = ez[i, j, k, s1] - ez[i, j - 1, k, sP]
                    dBx = bx[i, j, k, s1] - bx[i, j - 1, k, sP]
                    dBz = bz[i, j, k, s1] - bz[i, j - 1, k, sP]
                    rhs_ex[i, j, k, s1] -= c_y_lo * (-dBz + tau * dEx)
                    rhs_ez[i, j, k, s1] -= c_y_lo * ( dBx + tau * dEz)
                    rhs_bx[i, j, k, s1] -= c_y_lo * ( dEz + tau * dBx)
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
                rhs_ex[i, j, k, sP] -= c_z_hi * ( dBy - tau * dEx)
                rhs_ey[i, j, k, sP] -= c_z_hi * (-dBx - tau * dEy)
                rhs_bx[i, j, k, sP] -= c_z_hi * (-dEy - tau * dBx)
                rhs_by[i, j, k, sP] -= c_z_hi * ( dEx - tau * dBy)

                dEx = ex[i, j, k, s1] - ex[i, j, k - 1, sP]
                dEy = ey[i, j, k, s1] - ey[i, j, k - 1, sP]
                dBx = bx[i, j, k, s1] - bx[i, j, k - 1, sP]
                dBy = by[i, j, k, s1] - by[i, j, k - 1, sP]
                rhs_ex[i, j, k, s1] -= c_z_lo * ( dBy + tau * dEx)
                rhs_ey[i, j, k, s1] -= c_z_lo * (-dBx + tau * dEy)
                rhs_bx[i, j, k, s1] -= c_z_lo * (-dEy + tau * dBx)
                rhs_by[i, j, k, s1] -= c_z_lo * ( dEx + tau * dBy)
            end
        end
    end
    return nothing
end

"""
    maxwell_rhs!(fields::MaxwellFields{ND}, grid::HermiteGrid{ND}, basis::GLLBasis{P, Float64};
                 flux=:central, wpe_wce=1.0, bc_type=:outflow)

Compute the semi-discrete nodal GLL DG right-hand side for Maxwell's equations
into `fields.rhs_Ex..Bz`, using `:central` (`τ = 0`, energy-conserving) or
`:upwind` (`τ = 1`, characteristic upwind) numerical fluxes.
"""
function maxwell_rhs!(
        fields::MaxwellFields{ND},
        grid::HermiteGrid{ND},
        basis::GLLBasis{P, Float64};
        flux::Symbol = :central,
        wpe_wce::Float64 = 1.0,
        bc_type::Symbol = :outflow,
    ) where {ND, P}
    tau = flux === :central ? 0.0 : (flux === :upwind ? 1.0 : throw(ArgumentError("Unsupported Maxwell flux :$flux (use :central or :upwind)")))
    fill_em_ghosts!(fields, grid; bc_type = bc_type)
    inv_dx = AMReX.inv_cell_sizes(grid, 0)
    D = basis.D
    w1_inv = basis.w_inv[1]
    wP_inv = basis.w_inv[P]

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
    return nothing
end
