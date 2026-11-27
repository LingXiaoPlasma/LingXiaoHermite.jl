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

# Helper: apply tridiagonal streaming operator A_x^s to C[:, m, p, sp, ix, jy, kz]
@inline function _apply_Ax_mode(C, n::Int, m::Int, p::Int, s::Int, ix::Int, jy::Int, kz::Int, Mx::Int, ux::FT, αx::FT, sh_x::AbstractVector{FT})::FT where {FT}
    @inbounds begin
        val = ux * C[n, m, p, s, ix, jy, kz]
        if n > 1
            val += αx * sh_x[n] * C[n - 1, m, p, s, ix, jy, kz]
        end
        if n < Mx
            val += αx * sh_x[n + 1] * C[n + 1, m, p, s, ix, jy, kz]
        end
        return val
    end
end

@inline function _apply_Ay_mode(C, n::Int, m::Int, p::Int, s::Int, ix::Int, jy::Int, kz::Int, My::Int, uy::FT, αy::FT, sh_y::AbstractVector{FT})::FT where {FT}
    @inbounds begin
        val = uy * C[n, m, p, s, ix, jy, kz]
        if m > 1
            val += αy * sh_y[m] * C[n, m - 1, p, s, ix, jy, kz]
        end
        if m < My
            val += αy * sh_y[m + 1] * C[n, m + 1, p, s, ix, jy, kz]
        end
        return val
    end
end

@inline function _apply_Az_mode(C, n::Int, m::Int, p::Int, s::Int, ix::Int, jy::Int, kz::Int, Mz::Int, uz::FT, αz::FT, sh_z::AbstractVector{FT})::FT where {FT}
    @inbounds begin
        val = uz * C[n, m, p, s, ix, jy, kz]
        if p > 1
            val += αz * sh_z[p] * C[n, m, p - 1, s, ix, jy, kz]
        end
        if p < Mz
            val += αz * sh_z[p + 1] * C[n, m, p + 1, s, ix, jy, kz]
        end
        return val
    end
end

# Pure-Julia patch kernel (shared by runtime and PrecompileTools)
@muladd function _vlasov_patch_rhs!(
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
    Mx, My, Mz = sp.M
    nn = P^ND
    rx, ry, rz = patch.rx, patch.ry, patch.rz
    nx, ny, nz = length(rx), length(ry), length(rz)
    ix0, jy0, kz0 = first(rx) - 1, first(ry) - 1, first(rz) - 1

    ux, uy, uz = sp.u[1], sp.u[2], sp.u[3]
    αx, αy, αz = sp.alpha[1], sp.alpha[2], sp.alpha[3]
    inv_αx, inv_αy, inv_αz = inv(αx), inv(αy), inv(αz)
    r_zy = αz * inv_αy; r_yz = αy * inv_αz; diff_zy = r_zy - r_yz
    r_xz = αx * inv_αz; r_zx = αz * inv_αx; diff_xz = r_xz - r_zx
    r_yx = αy * inv_αx; r_xy = αx * inv_αy; diff_yx = r_yx - r_xy

    sh_x, sh_y, sh_z = sp.sqrt_half[1], sp.sqrt_half[2], sp.sqrt_half[3]
    st_x, st_y, st_z = sp.sqrt_two[1], sp.sqrt_two[2], sp.sqrt_two[3]
    Axp, Ayp, Azp = sp.A_pos[1], sp.A_pos[2], sp.A_pos[3]
    Axn, Ayn, Azn = sp.A_neg[1], sp.A_neg[2], sp.A_neg[3]
    crates = sp.coll_rate

    qm_om = FT((Float64(sp.q) / Float64(sp.m)) / wpe_wce)
    D = basis.D
    w1_inv = basis.w_inv[1]
    wP_inv = basis.w_inv[P]
    two_inv_dx = FT(2.0 * inv_dx[1])
    two_inv_dy = ND >= 2 ? FT(2.0 * inv_dx[2]) : zero(FT)
    two_inv_dz = ND == 3 ? FT(2.0 * inv_dx[3]) : zero(FT)
    fac_x_lo = two_inv_dx * w1_inv
    fac_x_hi = two_inv_dx * wP_inv
    fac_y_lo = two_inv_dy * w1_inv
    fac_y_hi = two_inv_dy * wP_inv
    fac_z_lo = two_inv_dz * w1_inv
    fac_z_hi = two_inv_dz * wP_inv

    x_lo_nbr = patch.x_lo_nbr
    x_hi_nbr = patch.x_hi_nbr
    y_lo_nbr = patch.y_lo_nbr
    y_hi_nbr = patch.y_hi_nbr
    z_lo_nbr = patch.z_lo_nbr
    z_hi_nbr = patch.z_hi_nbr

    n_cells_tot = nx * ny * nz
    @_cpu_batch for cell_id in 1:n_cells_tot
        # Decode 1-based local (ix, jy, kz)
        rem1 = cell_id - 1
        ix = rem1 % nx + 1
        rem2 = rem1 ÷ nx
        jy = rem2 % ny + 1
        kz = rem2 ÷ ny + 1
        ig = ix0 + ix
        jg = jy0 + jy
        kg = kz0 + kz

        # 1. Local Lorentz force (E + v × B) + artificial collisions (overwrites rhs)
        @inbounds for s in 1:nn
            Ex = FT(ex[ig, jg, kg, s]) * qm_om
            Ey = FT(ey[ig, jg, kg, s]) * qm_om
            Ez = FT(ez[ig, jg, kg, s]) * qm_om
            Bx = FT(bx[ig, jg, kg, s]) * qm_om
            By = FT(by[ig, jg, kg, s]) * qm_om
            Bz = FT(bz[ig, jg, kg, s]) * qm_om

            # Combined effective electric + drift-magnetic coefficients
            # E_x_eff = Ex + (uy * Bz - uz * By), etc.
            Ex_eff = (Ex + uy * Bz - uz * By) * inv_αx
            Ey_eff = (Ey + uz * Bx - ux * Bz) * inv_αy
            Ez_eff = (Ez + ux * By - uy * Bx) * inv_αz

            for p in 1:Mz
                pm1 = p - 1
                sp_p = st_z[p]
                for m in 1:My
                    mm1 = m - 1
                    sp_m = st_y[m]
                    for n in 1:Mx
                        nm1 = n - 1
                        acc = -crates[n, m, p] * C[n, m, p, s, ix, jy, kz]

                        # Electric + u × B terms
                        if n > 1
                            acc += st_x[n] * Ex_eff * C[n - 1, m, p, s, ix, jy, kz]
                        end
                        if m > 1
                            acc += sp_m * Ey_eff * C[n, m - 1, p, s, ix, jy, kz]
                        end
                        if p > 1
                            acc += sp_p * Ez_eff * C[n, m, p - 1, s, ix, jy, kz]
                        end

                        # Magnetic rotation terms (Bx, By, Bz)
                        if Bx != zero(FT)
                            bx_acc = zero(FT)
                            if m > 1 && p > 1
                                bx_acc += sqrt(FT(mm1 * pm1)) * diff_zy * C[n, m - 1, p - 1, s, ix, jy, kz]
                            end
                            if m > 1 && p < Mz
                                bx_acc += sqrt(FT(mm1 * p)) * r_zy * C[n, m - 1, p + 1, s, ix, jy, kz]
                            end
                            if m < My && p > 1
                                bx_acc -= sqrt(FT(m * pm1)) * r_yz * C[n, m + 1, p - 1, s, ix, jy, kz]
                            end
                            acc += Bx * bx_acc
                        end

                        if By != zero(FT)
                            by_acc = zero(FT)
                            if p > 1 && n > 1
                                by_acc += sqrt(FT(pm1 * nm1)) * diff_xz * C[n - 1, m, p - 1, s, ix, jy, kz]
                            end
                            if p > 1 && n < Mx
                                by_acc += sqrt(FT(pm1 * n)) * r_xz * C[n + 1, m, p - 1, s, ix, jy, kz]
                            end
                            if p < Mz && n > 1
                                by_acc -= sqrt(FT(p * nm1)) * r_zx * C[n - 1, m, p + 1, s, ix, jy, kz]
                            end
                            acc += By * by_acc
                        end

                        if Bz != zero(FT)
                            bz_acc = zero(FT)
                            if n > 1 && m > 1
                                bz_acc += sqrt(FT(nm1 * mm1)) * diff_yx * C[n - 1, m - 1, p, s, ix, jy, kz]
                            end
                            if n > 1 && m < My
                                bz_acc += sqrt(FT(nm1 * m)) * r_yx * C[n - 1, m + 1, p, s, ix, jy, kz]
                            end
                            if n < Mx && m > 1
                                bz_acc -= sqrt(FT(n * mm1)) * r_xy * C[n + 1, m - 1, p, s, ix, jy, kz]
                            end
                            acc += Bz * bz_acc
                        end

                        rhs[n, m, p, s, ix, jy, kz] = acc
                    end
                end
            end
        end

        # 2. Spatial streaming along x: volume derivative + characteristic upwind face penalties
        @inbounds begin
            nf_x = ND == 1 ? 1 : P^(ND - 1)
            for f in 1:nf_x
                # Volume derivative along x (for P > 1)
                if P > 1
                    for ax in 1:P
                        s_ax = _face_to_vol_node(1, ax, f, P, Val(ND))
                        for g in 1:P
                            dg = two_inv_dx * D[ax, g]
                            dg == zero(FT) && continue
                            s_g = _face_to_vol_node(1, g, f, P, Val(ND))
                            for p in 1:Mz, m in 1:My, n in 1:Mx
                                flux_g = _apply_Ax_mode(C, n, m, p, s_g, ix, jy, kz, Mx, ux, αx, sh_x)
                                rhs[n, m, p, s_ax, ix, jy, kz] -= dg * flux_g
                            end
                        end
                    end
                end

                # Face penalties along x
                s_lo = _face_to_vol_node(1, 1, f, P, Val(ND))
                s_hi = _face_to_vol_node(1, P, f, P, Val(ND))
                for p in 1:Mz, m in 1:My
                    # Right face (i+1/2): rhs_P -= fac_x_hi * A_x^- * (C_{i+1,1} - C_{i,P})
                    # Left  face (i-1/2): rhs_1 += fac_x_lo * A_x^+ * (C_{i-1,P} - C_{i,1})
                    for n in 1:Mx
                        acc_hi = zero(FT)
                        acc_lo = zero(FT)
                        for n2 in 1:Mx
                            c_r = ix < nx ? C[n2, m, p, s_lo, ix + 1, jy, kz] : x_hi_nbr[n2, m, p, f, jy, kz]
                            c_l = ix > 1 ? C[n2, m, p, s_hi, ix - 1, jy, kz] : x_lo_nbr[n2, m, p, f, jy, kz]
                            acc_hi += Axn[n, n2] * (c_r - C[n2, m, p, s_hi, ix, jy, kz])
                            acc_lo += Axp[n, n2] * (c_l - C[n2, m, p, s_lo, ix, jy, kz])
                        end
                        rhs[n, m, p, s_hi, ix, jy, kz] -= fac_x_hi * acc_hi
                        rhs[n, m, p, s_lo, ix, jy, kz] += fac_x_lo * acc_lo
                    end
                end
            end
        end

        # 3. Spatial streaming along y (ND >= 2)
        if ND >= 2
            @inbounds begin
                nf_y = P^(ND - 1)
                for f in 1:nf_y
                    if P > 1
                        for ay in 1:P
                            s_ay = _face_to_vol_node(2, ay, f, P, Val(ND))
                            for g in 1:P
                                dg = two_inv_dy * D[ay, g]
                                dg == zero(FT) && continue
                                s_g = _face_to_vol_node(2, g, f, P, Val(ND))
                                for p in 1:Mz, m in 1:My, n in 1:Mx
                                    flux_g = _apply_Ay_mode(C, n, m, p, s_g, ix, jy, kz, My, uy, αy, sh_y)
                                    rhs[n, m, p, s_ay, ix, jy, kz] -= dg * flux_g
                                end
                            end
                        end
                    end

                    s_lo = _face_to_vol_node(2, 1, f, P, Val(ND))
                    s_hi = _face_to_vol_node(2, P, f, P, Val(ND))
                    for p in 1:Mz, n in 1:Mx
                        for m in 1:My
                            acc_hi = zero(FT)
                            acc_lo = zero(FT)
                            for m2 in 1:My
                                c_r = jy < ny ? C[n, m2, p, s_lo, ix, jy + 1, kz] : y_hi_nbr[n, m2, p, f, ix, kz]
                                c_l = jy > 1 ? C[n, m2, p, s_hi, ix, jy - 1, kz] : y_lo_nbr[n, m2, p, f, ix, kz]
                                acc_hi += Ayn[m, m2] * (c_r - C[n, m2, p, s_hi, ix, jy, kz])
                                acc_lo += Ayp[m, m2] * (c_l - C[n, m2, p, s_lo, ix, jy, kz])
                            end
                            rhs[n, m, p, s_hi, ix, jy, kz] -= fac_y_hi * acc_hi
                            rhs[n, m, p, s_lo, ix, jy, kz] += fac_y_lo * acc_lo
                        end
                    end
                end
            end
        end

        # 4. Spatial streaming along z (ND == 3)
        if ND == 3
            @inbounds begin
                nf_z = P * P
                for f in 1:nf_z
                    if P > 1
                        for az in 1:P
                            s_az = _face_to_vol_node(3, az, f, P, Val(3))
                            for g in 1:P
                                dg = two_inv_dz * D[az, g]
                                dg == zero(FT) && continue
                                s_g = _face_to_vol_node(3, g, f, P, Val(3))
                                for p in 1:Mz, m in 1:My, n in 1:Mx
                                    flux_g = _apply_Az_mode(C, n, m, p, s_g, ix, jy, kz, Mz, uz, αz, sh_z)
                                    rhs[n, m, p, s_az, ix, jy, kz] -= dg * flux_g
                                end
                            end
                        end
                    end

                    s_lo = _face_to_vol_node(3, 1, f, P, Val(3))
                    s_hi = _face_to_vol_node(3, P, f, P, Val(3))
                    for m in 1:My, n in 1:Mx
                        for p in 1:Mz
                            acc_hi = zero(FT)
                            acc_lo = zero(FT)
                            for p2 in 1:Mz
                                c_r = kz < nz ? C[n, m, p2, s_lo, ix, jy, kz + 1] : z_hi_nbr[n, m, p2, f, ix, jy]
                                c_l = kz > 1 ? C[n, m, p2, s_hi, ix, jy, kz - 1] : z_lo_nbr[n, m, p2, f, ix, jy]
                                acc_hi += Azn[p, p2] * (c_r - C[n, m, p2, s_hi, ix, jy, kz])
                                acc_lo += Azp[p, p2] * (c_l - C[n, m, p2, s_lo, ix, jy, kz])
                            end
                            rhs[n, m, p, s_hi, ix, jy, kz] -= fac_z_hi * acc_hi
                            rhs[n, m, p, s_lo, ix, jy, kz] += fac_z_lo * acc_lo
                        end
                    end
                end
            end
        end
    end
    return nothing
end

"""
    vlasov_rhs!(state::SpeciesState{ND, FT}, fields::MaxwellFields{ND},
                grid::HermiteGrid{ND}, basis::GLLBasis{P, FT};
                wpe_wce=1.0, bc_type=:outflow)

Evaluate the full semi-discrete AW Hermite-DG Vlasov right-hand side for a
single species into `patch.rhs` for every patch in `state`.
"""
function vlasov_rhs!(
        state::SpeciesState{ND, FT},
        fields::MaxwellFields{ND},
        grid::HermiteGrid{ND},
        basis::GLLBasis{P, FT};
        wpe_wce::Float64 = 1.0,
        bc_type::Symbol = :outflow,
    ) where {ND, FT <: AbstractFloat, P}
    exchange_face_traces!(state, grid; bc_type = bc_type)
    inv_dx = AMReX.inv_cell_sizes(grid, 0)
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
    end
    return nothing
end

"""
    compute_rhs!(sim)

Evaluate the coupled semi-discrete Vlasov-Maxwell right-hand side for all
species and electromagnetic fields in `sim`.
"""
function compute_rhs!(sim)
    @timeit sim.timer "compute_moments" compute_moments!(sim.fields, sim.species_states, sim.grid)
    @timeit sim.timer "maxwell_rhs" maxwell_rhs!(
        sim.fields, sim.grid, sim.basis_f64;
        flux = sim.maxwell_flux, wpe_wce = sim.wpe_wce, bc_type = sim.bc_type,
    )
    @timeit sim.timer "vlasov_rhs" for st in sim.species_states
        vlasov_rhs!(
            st, sim.fields, sim.grid, sim.basis;
            wpe_wce = sim.wpe_wce, bc_type = sim.bc_type,
        )
    end
    return nothing
end
