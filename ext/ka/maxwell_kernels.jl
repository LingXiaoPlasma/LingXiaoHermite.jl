# CUDA/KA kernels for MaxwellFields boundary ghosts, algebraic moments,
# nodal GLL DG Maxwell RHS, GLM divergence cleaning, and active_mask masking.

@inline function _gid_to_fab_map(mf)::Dict{Int, Int}
    raw = AMReX._collect_raw_fab_batch(mf)
    m = Dict{Int, Int}()
    sizehint!(m, length(raw))
    @inbounds for (idx, e) in enumerate(raw)
        m[Int(e.gid)] = idx
    end
    return m
end

@inline function _decode_node(s::Int, ::Val{1}, ::Val{P}) where {P}
    return (s, 1, 1)
end

@inline function _decode_node(s::Int, ::Val{2}, ::Val{P}) where {P}
    ax = (s - 1) % P + 1
    ay = (s - 1) ÷ P + 1
    return (ax, ay, 1)
end

@inline function _decode_node(s::Int, ::Val{3}, ::Val{P}) where {P}
    ax = (s - 1) % P + 1
    rem = (s - 1) ÷ P
    ay = rem % P + 1
    az = rem ÷ P + 1
    return (ax, ay, az)
end

@inline function _encode_node(ax::Int, ay::Int, az::Int, ::Val{1}, ::Val{P}) where {P}
    return ax
end

@inline function _encode_node(ax::Int, ay::Int, az::Int, ::Val{2}, ::Val{P}) where {P}
    return node_index_2d(ax, ay, P)
end

@inline function _encode_node(ax::Int, ay::Int, az::Int, ::Val{3}, ::Val{P}) where {P}
    return node_index_3d(ax, ay, az, P)
end

# ---------------------------------------------------------------------------
# Non-Periodic EM Domain Boundary Ghost Filling
# ---------------------------------------------------------------------------

@inline function _apply_domain_ghost_arr!(
        arr, i::Int, j::Int, k::Int, ax::Int, ay::Int, az::Int,
        xlo::Int, xhi::Int, ylo::Int, yhi::Int, zlo::Int, zhi::Int,
        per::NTuple{3, Bool}, sgn::NTuple{3, Float64},
        ::Val{ND}, ::Val{P},
    ) where {ND, P}
    @inbounds begin
        if !per[1]
            if i == xlo && ax == 1
                s_src = _encode_node(1, ay, az, Val(ND), Val(P))
                s_dst = _encode_node(P, ay, az, Val(ND), Val(P))
                arr[xlo - 1, j, k, s_dst] = sgn[1] * arr[xlo, j, k, s_src]
            end
            if i == xhi && ax == P
                s_src = _encode_node(P, ay, az, Val(ND), Val(P))
                s_dst = _encode_node(1, ay, az, Val(ND), Val(P))
                arr[xhi + 1, j, k, s_dst] = sgn[1] * arr[xhi, j, k, s_src]
            end
        end
        if ND >= 2 && !per[2]
            if j == ylo && ay == 1
                s_src = _encode_node(ax, 1, az, Val(ND), Val(P))
                s_dst = _encode_node(ax, P, az, Val(ND), Val(P))
                arr[i, ylo - 1, k, s_dst] = sgn[2] * arr[i, ylo, k, s_src]
            end
            if j == yhi && ay == P
                s_src = _encode_node(ax, P, az, Val(ND), Val(P))
                s_dst = _encode_node(ax, 1, az, Val(ND), Val(P))
                arr[i, yhi + 1, k, s_dst] = sgn[2] * arr[i, yhi, k, s_src]
            end
        end
        if ND == 3 && !per[3]
            if k == zlo && az == 1
                s_src = _encode_node(ax, ay, 1, Val(3), Val(P))
                s_dst = _encode_node(ax, ay, P, Val(3), Val(P))
                arr[i, j, zlo - 1, s_dst] = sgn[3] * arr[i, j, zlo, s_src]
            end
            if k == zhi && az == P
                s_src = _encode_node(ax, ay, P, Val(3), Val(P))
                s_dst = _encode_node(ax, ay, 1, Val(3), Val(P))
                arr[i, j, zhi + 1, s_dst] = sgn[3] * arr[i, j, zhi, s_src]
            end
        end
    end
    return nothing
end

@kernel function _fill_em_domain_ghosts_kernel!(
        @Const(ex_e), @Const(ey_e), @Const(ez_e),
        @Const(bx_e), @Const(by_e), @Const(bz_e),
        @Const(psi_e), @Const(phi_e),
        @Const(xlo::Int), @Const(xhi::Int),
        @Const(ylo::Int), @Const(yhi::Int),
        @Const(zlo::Int), @Const(zhi::Int),
        @Const(per::NTuple{3, Bool}),
        @Const(is_pec::Bool),
        @Const(max_nx::Int), @Const(max_ny::Int), @Const(max_nz::Int),
        @Const(n_fabs::Int),
        ::Val{ND}, ::Val{P},
    ) where {ND, P}
    nn = P^ND
    g_id = Int(@index(Global, Linear))
    tot_cells = max_nx * max_ny * max_nz * n_fabs
    if g_id <= nn * tot_cells
        s = (g_id - 1) % nn + 1
        cell_lin = (g_id - 1) ÷ nn
        tx0, ty0, tz0, f = _decode_linear_cell(cell_lin, max_nx, max_ny, max_nz)
        @inbounds begin
            e = ex_e[f]
            vnx, vny, vnz = Int(e.valid_dims[1]), Int(e.valid_dims[2]), Int(e.valid_dims[3])
            if tx0 < vnx && ty0 < vny && tz0 < vnz
                i = Int(e.valid_lo[1]) + tx0
                j = Int(e.valid_lo[2]) + ty0
                k = Int(e.valid_lo[3]) + tz0
                ax, ay, az = _decode_node(s, Val(ND), Val(P))
                if (i == xlo || i == xhi) || (ND >= 2 && (j == ylo || j == yhi)) || (ND == 3 && (k == zlo || k == zhi))
                    sgn_ex = is_pec ? (1.0, -1.0, -1.0) : (1.0, 1.0, 1.0)
                    sgn_ey = is_pec ? (-1.0, 1.0, -1.0) : (1.0, 1.0, 1.0)
                    sgn_ez = is_pec ? (-1.0, -1.0, 1.0) : (1.0, 1.0, 1.0)
                    sgn_bx = is_pec ? (-1.0, 1.0, 1.0) : (1.0, 1.0, 1.0)
                    sgn_by = is_pec ? (1.0, -1.0, 1.0) : (1.0, 1.0, 1.0)
                    sgn_bz = is_pec ? (1.0, 1.0, -1.0) : (1.0, 1.0, 1.0)
                    sgn_sc = is_pec ? (-1.0, -1.0, -1.0) : (1.0, 1.0, 1.0)

                    _apply_domain_ghost_arr!(e.arr, i, j, k, ax, ay, az, xlo, xhi, ylo, yhi, zlo, zhi, per, sgn_ex, Val(ND), Val(P))
                    _apply_domain_ghost_arr!(ey_e[f].arr, i, j, k, ax, ay, az, xlo, xhi, ylo, yhi, zlo, zhi, per, sgn_ey, Val(ND), Val(P))
                    _apply_domain_ghost_arr!(ez_e[f].arr, i, j, k, ax, ay, az, xlo, xhi, ylo, yhi, zlo, zhi, per, sgn_ez, Val(ND), Val(P))
                    _apply_domain_ghost_arr!(bx_e[f].arr, i, j, k, ax, ay, az, xlo, xhi, ylo, yhi, zlo, zhi, per, sgn_bx, Val(ND), Val(P))
                    _apply_domain_ghost_arr!(by_e[f].arr, i, j, k, ax, ay, az, xlo, xhi, ylo, yhi, zlo, zhi, per, sgn_by, Val(ND), Val(P))
                    _apply_domain_ghost_arr!(bz_e[f].arr, i, j, k, ax, ay, az, xlo, xhi, ylo, yhi, zlo, zhi, per, sgn_bz, Val(ND), Val(P))
                    if psi_e !== nothing
                        _apply_domain_ghost_arr!(psi_e[f].arr, i, j, k, ax, ay, az, xlo, xhi, ylo, yhi, zlo, zhi, per, sgn_sc, Val(ND), Val(P))
                    end
                    if phi_e !== nothing
                        _apply_domain_ghost_arr!(phi_e[f].arr, i, j, k, ax, ay, az, xlo, xhi, ylo, yhi, zlo, zhi, per, sgn_sc, Val(ND), Val(P))
                    end
                end
            end
        end
    end
end

function LH._gpu_fill_em_domain_ghosts!(
        grid::LH.HermiteGrid{ND},
        fields::LH.MaxwellFields{ND},
        bc_type::Symbol,
        glm_B::Bool,
        glm_E::Bool,
    )::Nothing where {ND}
    _ensure_grid_backend(grid, fields.Ex)
    backend = _grid_backend(grid)
    d_ex = _get_desc(fields.Ex)
    n_fabs = d_ex.n_fabs
    n_fabs == 0 && return nothing
    d_ey = _get_desc(fields.Ey)
    d_ez = _get_desc(fields.Ez)
    d_bx = _get_desc(fields.Bx)
    d_by = _get_desc(fields.By)
    d_bz = _get_desc(fields.Bz)
    psi_e = glm_B ? _get_desc(fields.psi_B).entries : nothing
    phi_e = glm_E ? _get_desc(fields.phi_E).entries : nothing

    mx, my, mz = Int(d_ex.max_valid_dims[1]), Int(d_ex.max_valid_dims[2]), Int(d_ex.max_valid_dims[3])
    P = grid.P
    nn = P^ND
    tot = nn * mx * my * mz * n_fabs
    tot == 0 && return nothing

    drx, dry, drz = grid.dom_bounds
    is_pec = (bc_type === :perfect_conductor || bc_type === :reflect)

    _with_ext_stream(; sync_on_exit = false) do
        _fill_em_domain_ghosts_kernel!(backend, 256)(
            d_ex.entries, d_ey.entries, d_ez.entries,
            d_bx.entries, d_by.entries, d_bz.entries,
            psi_e, phi_e,
            first(drx), last(drx), first(dry), last(dry), first(drz), last(drz),
            grid.is_periodic, is_pec, mx, my, mz, n_fabs,
            Val(ND), Val(P);
            ndrange = tot,
        )
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Algebraic Moments: compute_moments! & extract_hermite_moments!
# ---------------------------------------------------------------------------

@kernel function _compute_moments_dense_patch_kernel!(
        @Const(rho_e), @Const(jx_e), @Const(jy_e), @Const(jz_e),
        @Const(fab_idx::Int),
        @Const(C),
        @Const(Mx::Int), @Const(My::Int), @Const(Mz::Int),
        @Const(nn::Int), @Const(nx::Int), @Const(ny::Int), @Const(nz::Int),
        @Const(ix0::Int), @Const(jy0::Int), @Const(kz0::Int),
        @Const(q_vol::Float64),
        @Const(ux::Float64), @Const(uy::Float64), @Const(uz::Float64),
        @Const(αx::Float64), @Const(αy::Float64), @Const(αz::Float64),
        @Const(inv_sqrt2::Float64),
    )
    tid = Int(@index(Global, Linear))
    tot = nn * nx * ny * nz
    if tid <= tot
        s = (tid - 1) % nn + 1
        rem1 = (tid - 1) ÷ nn
        ix = rem1 % nx + 1
        rem2 = rem1 ÷ nx
        jy = rem2 % ny + 1
        kz = rem2 ÷ ny + 1
        ig = ix0 + ix
        jg = jy0 + jy
        kg = kz0 + kz
        @inbounds begin
            c000 = Float64(C[1, 1, 1, s, ix, jy, kz])
            c100 = Mx >= 2 ? Float64(C[2, 1, 1, s, ix, jy, kz]) : 0.0
            c010 = My >= 2 ? Float64(C[1, 2, 1, s, ix, jy, kz]) : 0.0
            c001 = Mz >= 2 ? Float64(C[1, 1, 2, s, ix, jy, kz]) : 0.0
            rho_e[fab_idx].arr[ig, jg, kg, s] += q_vol * c000
            jx_e[fab_idx].arr[ig, jg, kg, s] += q_vol * (ux * c000 + αx * inv_sqrt2 * c100)
            jy_e[fab_idx].arr[ig, jg, kg, s] += q_vol * (uy * c000 + αy * inv_sqrt2 * c010)
            jz_e[fab_idx].arr[ig, jg, kg, s] += q_vol * (uz * c000 + αz * inv_sqrt2 * c001)
        end
    end
end

@kernel function _compute_moments_sparse_patch_kernel!(
        @Const(rho_e), @Const(jx_e), @Const(jy_e), @Const(jz_e),
        @Const(fab_idx::Int),
        @Const(C),
        @Const(i000::Int), @Const(i100::Int), @Const(i010::Int), @Const(i001::Int),
        @Const(nn::Int), @Const(nx::Int), @Const(ny::Int), @Const(nz::Int),
        @Const(ix0::Int), @Const(jy0::Int), @Const(kz0::Int),
        @Const(q_vol::Float64),
        @Const(ux::Float64), @Const(uy::Float64), @Const(uz::Float64),
        @Const(αx::Float64), @Const(αy::Float64), @Const(αz::Float64),
        @Const(inv_sqrt2::Float64),
    )
    tid = Int(@index(Global, Linear))
    tot = nn * nx * ny * nz
    if tid <= tot
        s = (tid - 1) % nn + 1
        rem1 = (tid - 1) ÷ nn
        ix = rem1 % nx + 1
        rem2 = rem1 ÷ nx
        jy = rem2 % ny + 1
        kz = rem2 ÷ ny + 1
        ig = ix0 + ix
        jg = jy0 + jy
        kg = kz0 + kz
        @inbounds begin
            c000 = i000 > 0 ? Float64(C[i000, s, ix, jy, kz]) : 0.0
            c100 = i100 > 0 ? Float64(C[i100, s, ix, jy, kz]) : 0.0
            c010 = i010 > 0 ? Float64(C[i010, s, ix, jy, kz]) : 0.0
            c001 = i001 > 0 ? Float64(C[i001, s, ix, jy, kz]) : 0.0
            rho_e[fab_idx].arr[ig, jg, kg, s] += q_vol * c000
            jx_e[fab_idx].arr[ig, jg, kg, s] += q_vol * (ux * c000 + αx * inv_sqrt2 * c100)
            jy_e[fab_idx].arr[ig, jg, kg, s] += q_vol * (uy * c000 + αy * inv_sqrt2 * c010)
            jz_e[fab_idx].arr[ig, jg, kg, s] += q_vol * (uz * c000 + αz * inv_sqrt2 * c001)
        end
    end
end

function LH._gpu_compute_moments!(
        grid::LH.HermiteGrid{ND},
        fields::LH.MaxwellFields{ND},
        species_states::AbstractVector{<:LH.AbstractSpeciesState{ND}},
    )::Nothing where {ND}
    backend = _ensure_grid_backend(grid, fields.rho)
    d_rho = _get_desc(fields.rho)
    d_rho.n_fabs == 0 && return nothing
    d_jx = _get_desc(fields.Jx)
    d_jy = _get_desc(fields.Jy)
    d_jz = _get_desc(fields.Jz)
    gid_map = _gid_to_fab_map(fields.rho)
    inv_sqrt2 = inv(sqrt(2.0))

    _with_ext_stream(; sync_on_exit = false) do
        for st in species_states
            sp = st.species
            αx, αy, αz = Float64(sp.alpha[1]), Float64(sp.alpha[2]), Float64(sp.alpha[3])
            ux, uy, uz = Float64(sp.u[1]), Float64(sp.u[2]), Float64(sp.u[3])
            q_vol = Float64(sp.q) * αx * αy * αz
            if st isa LH.SpeciesState
                Mx, My, Mz = sp.M
                for patch in st.patches
                    nx, ny, nz = length(patch.rx), length(patch.ry), length(patch.rz)
                    tot = patch.n_nodes * nx * ny * nz
                    tot == 0 && continue
                    fab_idx = gid_map[patch.grid_idx]
                    _compute_moments_dense_patch_kernel!(backend, 256)(
                        d_rho.entries, d_jx.entries, d_jy.entries, d_jz.entries,
                        fab_idx, patch.C, Mx, My, Mz,
                        patch.n_nodes, nx, ny, nz,
                        first(patch.rx) - 1, first(patch.ry) - 1, first(patch.rz) - 1,
                        q_vol, ux, uy, uz, αx, αy, αz, inv_sqrt2;
                        ndrange = tot,
                    )
                end
            else
                tbl = st.table
                for patch in st.patches
                    nx, ny, nz = length(patch.rx), length(patch.ry), length(patch.rz)
                    tot = patch.n_nodes * nx * ny * nz
                    tot == 0 && continue
                    fab_idx = gid_map[patch.grid_idx]
                    _compute_moments_sparse_patch_kernel!(backend, 256)(
                        d_rho.entries, d_jx.entries, d_jy.entries, d_jz.entries,
                        fab_idx, patch.C, tbl.idx_000, tbl.idx_100, tbl.idx_010, tbl.idx_001,
                        patch.n_nodes, nx, ny, nz,
                        first(patch.rx) - 1, first(patch.ry) - 1, first(patch.rz) - 1,
                        q_vol, ux, uy, uz, αx, αy, αz, inv_sqrt2;
                        ndrange = tot,
                    )
                end
            end
        end
    end
    return nothing
end

@kernel function _extract_moments_patch_kernel!(
        @Const(rho_e), @Const(mx_e), @Const(my_e), @Const(mz_e),
        @Const(pxx_e), @Const(pyy_e), @Const(pzz_e),
        @Const(pxy_e), @Const(pxz_e), @Const(pyz_e),
        @Const(pe_e), @Const(is_ele::Bool),
        @Const(fab_idx::Int), @Const(C), @Const(is_sparse::Bool),
        @Const(Mx::Int), @Const(My::Int), @Const(Mz::Int),
        @Const(i000::Int), @Const(i100::Int), @Const(i010::Int), @Const(i001::Int),
        @Const(i200::Int), @Const(i020::Int), @Const(i002::Int),
        @Const(i110::Int), @Const(i101::Int), @Const(i011::Int),
        @Const(nn::Int), @Const(nx::Int), @Const(ny::Int), @Const(nz::Int),
        @Const(ix0::Int), @Const(jy0::Int), @Const(kz0::Int),
        @Const(ms::Float64), @Const(vol::Float64), @Const(m_vol::Float64),
        @Const(ux::Float64), @Const(uy::Float64), @Const(uz::Float64),
        @Const(αx::Float64), @Const(αy::Float64), @Const(αz::Float64),
        @Const(inv_sqrt2::Float64), @Const(sqrt2::Float64),
    )
    tid = Int(@index(Global, Linear))
    tot = nn * nx * ny * nz
    if tid <= tot
        s = (tid - 1) % nn + 1
        rem1 = (tid - 1) ÷ nn
        ix = rem1 % nx + 1
        rem2 = rem1 ÷ nx
        jy = rem2 % ny + 1
        kz = rem2 ÷ ny + 1
        ig = ix0 + ix
        jg = jy0 + jy
        kg = kz0 + kz
        @inbounds begin
            c000 = 0.0; c100 = 0.0; c010 = 0.0; c001 = 0.0
            c200 = 0.0; c020 = 0.0; c002 = 0.0
            c110 = 0.0; c101 = 0.0; c011 = 0.0
            if !is_sparse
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
                c000 = i000 > 0 ? Float64(C[i000, s, ix, jy, kz]) : 0.0
                c100 = i100 > 0 ? Float64(C[i100, s, ix, jy, kz]) : 0.0
                c010 = i010 > 0 ? Float64(C[i010, s, ix, jy, kz]) : 0.0
                c001 = i001 > 0 ? Float64(C[i001, s, ix, jy, kz]) : 0.0
                c200 = i200 > 0 ? Float64(C[i200, s, ix, jy, kz]) : 0.0
                c020 = i020 > 0 ? Float64(C[i020, s, ix, jy, kz]) : 0.0
                c002 = i002 > 0 ? Float64(C[i002, s, ix, jy, kz]) : 0.0
                c110 = i110 > 0 ? Float64(C[i110, s, ix, jy, kz]) : 0.0
                c101 = i101 > 0 ? Float64(C[i101, s, ix, jy, kz]) : 0.0
                c011 = i011 > 0 ? Float64(C[i011, s, ix, jy, kz]) : 0.0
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

            rho_e[fab_idx].arr[ig, jg, kg, s] += m_vol * c000
            mx_e[fab_idx].arr[ig, jg, kg, s] += m_vol * nvx
            my_e[fab_idx].arr[ig, jg, kg, s] += m_vol * nvy
            mz_e[fab_idx].arr[ig, jg, kg, s] += m_vol * nvz
            pxx_e[fab_idx].arr[ig, jg, kg, s] += m_vol * nv2x
            pyy_e[fab_idx].arr[ig, jg, kg, s] += m_vol * nv2y
            pzz_e[fab_idx].arr[ig, jg, kg, s] += m_vol * nv2z
            pxy_e[fab_idx].arr[ig, jg, kg, s] += m_vol * nvxy
            pxz_e[fab_idx].arr[ig, jg, kg, s] += m_vol * nvxz
            pyz_e[fab_idx].arr[ig, jg, kg, s] += m_vol * nvyz

            if pe_e !== nothing && is_ele
                n_s = vol * c000
                if n_s > 1.0e-30
                    ux_s = vol * nvx
                    uy_s = vol * nvy
                    uz_s = vol * nvz
                    tr_p_s = ms * (vol * (nv2x + nv2y + nv2z) - (ux_s * ux_s + uy_s * uy_s + uz_s * uz_s) / n_s)
                    pe_e[fab_idx].arr[ig, jg, kg, s] += max(0.0, tr_p_s / 3.0)
                end
            end
        end
    end
end

@kernel function _subtract_ke_pressure_kernel!(
        @Const(rho_e), @Const(mx_e), @Const(my_e), @Const(mz_e),
        @Const(pxx_e), @Const(pyy_e), @Const(pzz_e),
        @Const(pxy_e), @Const(pxz_e), @Const(pyz_e),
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
            e = rho_e[f]
            vnx, vny, vnz = Int(e.valid_dims[1]), Int(e.valid_dims[2]), Int(e.valid_dims[3])
            if tx0 < vnx && ty0 < vny && tz0 < vnz
                i = Int(e.valid_lo[1]) + tx0
                j = Int(e.valid_lo[2]) + ty0
                k = Int(e.valid_lo[3]) + tz0
                rho = max(e.arr[i, j, k, s], 1.0e-30)
                inv_r = inv(rho)
                mx = mx_e[f].arr[i, j, k, s]
                my = my_e[f].arr[i, j, k, s]
                mz = mz_e[f].arr[i, j, k, s]
                pxx_e[f].arr[i, j, k, s] -= mx * mx * inv_r
                pyy_e[f].arr[i, j, k, s] -= my * my * inv_r
                pzz_e[f].arr[i, j, k, s] -= mz * mz * inv_r
                pxy_e[f].arr[i, j, k, s] -= mx * my * inv_r
                pxz_e[f].arr[i, j, k, s] -= mx * mz * inv_r
                pyz_e[f].arr[i, j, k, s] -= my * mz * inv_r
            end
        end
    end
end

function LH._gpu_extract_hermite_moments!(
        grid::LH.HermiteGrid{ND},
        rho_mf::AMReX.JlMultiFab, mx_mf::AMReX.JlMultiFab, my_mf::AMReX.JlMultiFab, mz_mf::AMReX.JlMultiFab,
        pxx_mf::AMReX.JlMultiFab, pyy_mf::AMReX.JlMultiFab, pzz_mf::AMReX.JlMultiFab,
        pxy_mf::AMReX.JlMultiFab, pxz_mf::AMReX.JlMultiFab, pyz_mf::AMReX.JlMultiFab,
        species_states::AbstractVector{<:LH.AbstractSpeciesState{ND}},
        pe_mf::Union{Nothing, AMReX.JlMultiFab},
    )::Nothing where {ND}
    backend = _ensure_grid_backend(grid, rho_mf)
    d_rho = _get_desc(rho_mf)
    d_rho.n_fabs == 0 && return nothing
    d_mx = _get_desc(mx_mf); d_my = _get_desc(my_mf); d_mz = _get_desc(mz_mf)
    d_pxx = _get_desc(pxx_mf); d_pyy = _get_desc(pyy_mf); d_pzz = _get_desc(pzz_mf)
    d_pxy = _get_desc(pxy_mf); d_pxz = _get_desc(pxz_mf); d_pyz = _get_desc(pyz_mf)
    pe_e = pe_mf !== nothing ? _get_desc(pe_mf).entries : nothing
    gid_map = _gid_to_fab_map(rho_mf)

    inv_sqrt2 = inv(sqrt(2.0))
    sqrt2 = sqrt(2.0)

    _with_ext_stream(; sync_on_exit = false) do
        for st in species_states
            sp = st.species
            ms = Float64(sp.m)
            is_ele = Float64(sp.q) < 0.0
            αx, αy, αz = Float64(sp.alpha[1]), Float64(sp.alpha[2]), Float64(sp.alpha[3])
            ux, uy, uz = Float64(sp.u[1]), Float64(sp.u[2]), Float64(sp.u[3])
            vol = αx * αy * αz
            m_vol = ms * vol
            Mx, My, Mz = sp.M
            is_sparse = st isa LH.SparseSpeciesState
            i000 = is_sparse ? st.table.idx_000 : 0
            i100 = is_sparse ? st.table.idx_100 : 0
            i010 = is_sparse ? st.table.idx_010 : 0
            i001 = is_sparse ? st.table.idx_001 : 0
            i200 = is_sparse ? st.table.idx_200 : 0
            i020 = is_sparse ? st.table.idx_020 : 0
            i002 = is_sparse ? st.table.idx_002 : 0
            i110 = is_sparse ? st.table.idx_110 : 0
            i101 = is_sparse ? st.table.idx_101 : 0
            i011 = is_sparse ? st.table.idx_011 : 0

            for patch in st.patches
                nx, ny, nz = length(patch.rx), length(patch.ry), length(patch.rz)
                tot = patch.n_nodes * nx * ny * nz
                tot == 0 && continue
                fab_idx = gid_map[patch.grid_idx]
                _extract_moments_patch_kernel!(backend, 256)(
                    d_rho.entries, d_mx.entries, d_my.entries, d_mz.entries,
                    d_pxx.entries, d_pyy.entries, d_pzz.entries,
                    d_pxy.entries, d_pxz.entries, d_pyz.entries,
                    pe_e, is_ele, fab_idx, patch.C, is_sparse,
                    Mx, My, Mz,
                    i000, i100, i010, i001, i200, i020, i002, i110, i101, i011,
                    patch.n_nodes, nx, ny, nz,
                    first(patch.rx) - 1, first(patch.ry) - 1, first(patch.rz) - 1,
                    ms, vol, m_vol, ux, uy, uz, αx, αy, αz, inv_sqrt2, sqrt2;
                    ndrange = tot,
                )
            end
        end

        nn = grid.P^ND
        mx, my, mz = Int(d_rho.max_valid_dims[1]), Int(d_rho.max_valid_dims[2]), Int(d_rho.max_valid_dims[3])
        tot_c = nn * mx * my * mz * d_rho.n_fabs
        if tot_c > 0
            _subtract_ke_pressure_kernel!(backend, 256)(
                d_rho.entries, d_mx.entries, d_my.entries, d_mz.entries,
                d_pxx.entries, d_pyy.entries, d_pzz.entries,
                d_pxy.entries, d_pxz.entries, d_pyz.entries,
                mx, my, mz, d_rho.n_fabs, nn;
                ndrange = tot_c,
            )
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Nodal GLL DG Maxwell RHS & GLM Cleaning
# ---------------------------------------------------------------------------

@kernel function _maxwell_dg_batched_kernel!(
        @Const(rex_e), @Const(rey_e), @Const(rez_e),
        @Const(rbx_e), @Const(rby_e), @Const(rbz_e),
        @Const(ex_e), @Const(ey_e), @Const(ez_e),
        @Const(bx_e), @Const(by_e), @Const(bz_e),
        @Const(jx_e), @Const(jy_e), @Const(jz_e),
        @Const(D::SMatrix{P, P, Float64}),
        @Const(w1_inv::Float64), @Const(wP_inv::Float64),
        @Const(inv_dx::NTuple{3, Float64}),
        @Const(wpe_wce::Float64), @Const(tau::Float64),
        @Const(max_nx::Int), @Const(max_ny::Int), @Const(max_nz::Int),
        @Const(n_fabs::Int),
        ::Val{ND}, ::Val{P},
    ) where {ND, P}
    nn = P^ND
    g_id = Int(@index(Global, Linear))
    tot = nn * max_nx * max_ny * max_nz * n_fabs
    if g_id <= tot
        s = (g_id - 1) % nn + 1
        cell_lin = (g_id - 1) ÷ nn
        tx0, ty0, tz0, f = _decode_linear_cell(cell_lin, max_nx, max_ny, max_nz)
        @inbounds begin
            efab = ex_e[f]
            vnx, vny, vnz = Int(efab.valid_dims[1]), Int(efab.valid_dims[2]), Int(efab.valid_dims[3])
            if tx0 < vnx && ty0 < vny && tz0 < vnz
                i = Int(efab.valid_lo[1]) + tx0
                j = Int(efab.valid_lo[2]) + ty0
                k = Int(efab.valid_lo[3]) + tz0
                ax, ay, az = _decode_node(s, Val(ND), Val(P))

                ex = efab.arr; ey = ey_e[f].arr; ez = ez_e[f].arr
                bx = bx_e[f].arr; by = by_e[f].arr; bz = bz_e[f].arr
                jx = jx_e[f].arr; jy = jy_e[f].arr; jz = jz_e[f].arr

                r_ex = -wpe_wce * jx[i, j, k, s]
                r_ey = -wpe_wce * jy[i, j, k, s]
                r_ez = -wpe_wce * jz[i, j, k, s]
                r_bx = 0.0
                r_by = 0.0
                r_bz = 0.0

                # ---- Axis x ----
                two_inv_dx = 2.0 * inv_dx[1]
                c_x_lo = inv_dx[1] * w1_inv
                c_x_hi = inv_dx[1] * wP_inv
                if P > 1
                    d_ey = 0.0; d_ez = 0.0; d_by = 0.0; d_bz = 0.0
                    for g in 1:P
                        sg = _encode_node(g, ay, az, Val(ND), Val(P))
                        dg = D[ax, g]
                        d_ey += dg * ey[i, j, k, sg]
                        d_ez += dg * ez[i, j, k, sg]
                        d_by += dg * by[i, j, k, sg]
                        d_bz += dg * bz[i, j, k, sg]
                    end
                    r_ey -= two_inv_dx * d_bz
                    r_ez += two_inv_dx * d_by
                    r_by += two_inv_dx * d_ez
                    r_bz -= two_inv_dx * d_ey
                end
                if ax == P
                    s1 = _encode_node(1, ay, az, Val(ND), Val(P))
                    dEy = ey[i + 1, j, k, s1] - ey[i, j, k, s]
                    dEz = ez[i + 1, j, k, s1] - ez[i, j, k, s]
                    dBy = by[i + 1, j, k, s1] - by[i, j, k, s]
                    dBz = bz[i + 1, j, k, s1] - bz[i, j, k, s]
                    r_ey -= c_x_hi * (dBz - tau * dEy)
                    r_ez -= c_x_hi * (-dBy - tau * dEz)
                    r_by -= c_x_hi * (-dEz - tau * dBy)
                    r_bz -= c_x_hi * (dEy - tau * dBz)
                end
                if ax == 1
                    sP = _encode_node(P, ay, az, Val(ND), Val(P))
                    dEy = ey[i, j, k, s] - ey[i - 1, j, k, sP]
                    dEz = ez[i, j, k, s] - ez[i - 1, j, k, sP]
                    dBy = by[i, j, k, s] - by[i - 1, j, k, sP]
                    dBz = bz[i, j, k, s] - bz[i - 1, j, k, sP]
                    r_ey -= c_x_lo * (dBz + tau * dEy)
                    r_ez -= c_x_lo * (-dBy + tau * dEz)
                    r_by -= c_x_lo * (-dEz + tau * dBy)
                    r_bz -= c_x_lo * (dEy + tau * dBz)
                end

                # ---- Axis y ----
                if ND >= 2
                    two_inv_dy = 2.0 * inv_dx[2]
                    c_y_lo = inv_dx[2] * w1_inv
                    c_y_hi = inv_dx[2] * wP_inv
                    if P > 1
                        d_ex = 0.0; d_ez = 0.0; d_bx = 0.0; d_bz = 0.0
                        for g in 1:P
                            sg = _encode_node(ax, g, az, Val(ND), Val(P))
                            dg = D[ay, g]
                            d_ex += dg * ex[i, j, k, sg]
                            d_ez += dg * ez[i, j, k, sg]
                            d_bx += dg * bx[i, j, k, sg]
                            d_bz += dg * bz[i, j, k, sg]
                        end
                        r_ex += two_inv_dy * d_bz
                        r_ez -= two_inv_dy * d_bx
                        r_bx -= two_inv_dy * d_ez
                        r_bz += two_inv_dy * d_ex
                    end
                    if ay == P
                        s1 = _encode_node(ax, 1, az, Val(ND), Val(P))
                        dEx = ex[i, j + 1, k, s1] - ex[i, j, k, s]
                        dEz = ez[i, j + 1, k, s1] - ez[i, j, k, s]
                        dBx = bx[i, j + 1, k, s1] - bx[i, j, k, s]
                        dBz = bz[i, j + 1, k, s1] - bz[i, j, k, s]
                        r_ex -= c_y_hi * (-dBz - tau * dEx)
                        r_ez -= c_y_hi * (dBx - tau * dEz)
                        r_bx -= c_y_hi * (dEz - tau * dBx)
                        r_bz -= c_y_hi * (-dEx - tau * dBz)
                    end
                    if ay == 1
                        sP = _encode_node(ax, P, az, Val(ND), Val(P))
                        dEx = ex[i, j, k, s] - ex[i, j - 1, k, sP]
                        dEz = ez[i, j, k, s] - ez[i, j - 1, k, sP]
                        dBx = bx[i, j, k, s] - bx[i, j - 1, k, sP]
                        dBz = bz[i, j, k, s] - bz[i, j - 1, k, sP]
                        r_ex -= c_y_lo * (-dBz + tau * dEx)
                        r_ez -= c_y_lo * (dBx + tau * dEz)
                        r_bx -= c_y_lo * (dEz + tau * dBx)
                        r_bz -= c_y_lo * (-dEx + tau * dBz)
                    end
                end

                # ---- Axis z ----
                if ND == 3
                    two_inv_dz = 2.0 * inv_dx[3]
                    c_z_lo = inv_dx[3] * w1_inv
                    c_z_hi = inv_dx[3] * wP_inv
                    if P > 1
                        d_ex = 0.0; d_ey = 0.0; d_bx = 0.0; d_by = 0.0
                        for g in 1:P
                            sg = node_index_3d(ax, ay, g, P)
                            dg = D[az, g]
                            d_ex += dg * ex[i, j, k, sg]
                            d_ey += dg * ey[i, j, k, sg]
                            d_bx += dg * bx[i, j, k, sg]
                            d_by += dg * by[i, j, k, sg]
                        end
                        r_ex -= two_inv_dz * d_by
                        r_ey += two_inv_dz * d_bx
                        r_bx += two_inv_dz * d_ey
                        r_by -= two_inv_dz * d_ex
                    end
                    if az == P
                        s1 = node_index_3d(ax, ay, 1, P)
                        dEx = ex[i, j, k + 1, s1] - ex[i, j, k, s]
                        dEy = ey[i, j, k + 1, s1] - ey[i, j, k, s]
                        dBx = bx[i, j, k + 1, s1] - bx[i, j, k, s]
                        dBy = by[i, j, k + 1, s1] - by[i, j, k, s]
                        r_ex -= c_z_hi * (dBy - tau * dEx)
                        r_ey -= c_z_hi * (-dBx - tau * dEy)
                        r_bx -= c_z_hi * (-dEy - tau * dBx)
                        r_by -= c_z_hi * (dEx - tau * dBy)
                    end
                    if az == 1
                        sP = node_index_3d(ax, ay, P, P)
                        dEx = ex[i, j, k, s] - ex[i, j, k - 1, sP]
                        dEy = ey[i, j, k, s] - ey[i, j, k - 1, sP]
                        dBx = bx[i, j, k, s] - bx[i, j, k - 1, sP]
                        dBy = by[i, j, k, s] - by[i, j, k - 1, sP]
                        r_ex -= c_z_lo * (dBy + tau * dEx)
                        r_ey -= c_z_lo * (-dBx + tau * dEy)
                        r_bx -= c_z_lo * (-dEy + tau * dBx)
                        r_by -= c_z_lo * (dEx + tau * dBy)
                    end
                end

                rex_e[f].arr[i, j, k, s] = r_ex
                rey_e[f].arr[i, j, k, s] = r_ey
                rez_e[f].arr[i, j, k, s] = r_ez
                rbx_e[f].arr[i, j, k, s] = r_bx
                rby_e[f].arr[i, j, k, s] = r_by
                rbz_e[f].arr[i, j, k, s] = r_bz
            end
        end
    end
end

@kernel function _maxwell_glm_batched_kernel!(
        @Const(rvx_e), @Const(rvy_e), @Const(rvz_e), @Const(rpsi_e),
        @Const(vx_e), @Const(vy_e), @Const(vz_e), @Const(psi_e), @Const(src_e),
        @Const(D::SMatrix{P, P, Float64}),
        @Const(w1_inv::Float64), @Const(wP_inv::Float64),
        @Const(inv_dx::NTuple{3, Float64}),
        @Const(ch::Float64), @Const(gamma::Float64), @Const(src_scale::Float64),
        @Const(max_nx::Int), @Const(max_ny::Int), @Const(max_nz::Int),
        @Const(n_fabs::Int),
        ::Val{ND}, ::Val{P},
    ) where {ND, P}
    nn = P^ND
    g_id = Int(@index(Global, Linear))
    tot = nn * max_nx * max_ny * max_nz * n_fabs
    if g_id <= tot
        s = (g_id - 1) % nn + 1
        cell_lin = (g_id - 1) ÷ nn
        tx0, ty0, tz0, f = _decode_linear_cell(cell_lin, max_nx, max_ny, max_nz)
        @inbounds begin
            vfab = vx_e[f]
            vnx, vny, vnz = Int(vfab.valid_dims[1]), Int(vfab.valid_dims[2]), Int(vfab.valid_dims[3])
            if tx0 < vnx && ty0 < vny && tz0 < vnz
                i = Int(vfab.valid_lo[1]) + tx0
                j = Int(vfab.valid_lo[2]) + ty0
                k = Int(vfab.valid_lo[3]) + tz0
                ax, ay, az = _decode_node(s, Val(ND), Val(P))

                vx = vfab.arr; vy = vy_e[f].arr; vz = vz_e[f].arr; psi = psi_e[f].arr
                s_val = src_e === nothing ? 0.0 : src_scale * src_e[f].arr[i, j, k, s]
                r_psi = ch * s_val - gamma * psi[i, j, k, s]
                r_vx = 0.0
                r_vy = 0.0
                r_vz = 0.0

                # ---- Axis x ----
                two_inv_dx = 2.0 * inv_dx[1]
                c_x_lo = inv_dx[1] * w1_inv
                c_x_hi = inv_dx[1] * wP_inv
                if P > 1
                    d_vx = 0.0; d_psi = 0.0
                    for g in 1:P
                        sg = _encode_node(g, ay, az, Val(ND), Val(P))
                        dg = D[ax, g]
                        d_vx += dg * vx[i, j, k, sg]
                        d_psi += dg * psi[i, j, k, sg]
                    end
                    r_vx -= ch * two_inv_dx * d_psi
                    r_psi -= ch * two_inv_dx * d_vx
                end
                if ax == P
                    s1 = _encode_node(1, ay, az, Val(ND), Val(P))
                    dVx = vx[i + 1, j, k, s1] - vx[i, j, k, s]
                    dPsi = psi[i + 1, j, k, s1] - psi[i, j, k, s]
                    r_vx -= c_x_hi * ch * (dPsi - dVx)
                    r_psi -= c_x_hi * ch * (dVx - dPsi)
                end
                if ax == 1
                    sP = _encode_node(P, ay, az, Val(ND), Val(P))
                    dVx = vx[i, j, k, s] - vx[i - 1, j, k, sP]
                    dPsi = psi[i, j, k, s] - psi[i - 1, j, k, sP]
                    r_vx -= c_x_lo * ch * (dPsi + dVx)
                    r_psi -= c_x_lo * ch * (dVx + dPsi)
                end

                # ---- Axis y ----
                if ND >= 2
                    two_inv_dy = 2.0 * inv_dx[2]
                    c_y_lo = inv_dx[2] * w1_inv
                    c_y_hi = inv_dx[2] * wP_inv
                    if P > 1
                        d_vy = 0.0; d_psi = 0.0
                        for g in 1:P
                            sg = _encode_node(ax, g, az, Val(ND), Val(P))
                            dg = D[ay, g]
                            d_vy += dg * vy[i, j, k, sg]
                            d_psi += dg * psi[i, j, k, sg]
                        end
                        r_vy -= ch * two_inv_dy * d_psi
                        r_psi -= ch * two_inv_dy * d_vy
                    end
                    if ay == P
                        s1 = _encode_node(ax, 1, az, Val(ND), Val(P))
                        dVy = vy[i, j + 1, k, s1] - vy[i, j, k, s]
                        dPsi = psi[i, j + 1, k, s1] - psi[i, j, k, s]
                        r_vy -= c_y_hi * ch * (dPsi - dVy)
                        r_psi -= c_y_hi * ch * (dVy - dPsi)
                    end
                    if ay == 1
                        sP = _encode_node(ax, P, az, Val(ND), Val(P))
                        dVy = vy[i, j, k, s] - vy[i, j - 1, k, sP]
                        dPsi = psi[i, j, k, s] - psi[i, j - 1, k, sP]
                        r_vy -= c_y_lo * ch * (dPsi + dVy)
                        r_psi -= c_y_lo * ch * (dVy + dPsi)
                    end
                end

                # ---- Axis z ----
                if ND == 3
                    two_inv_dz = 2.0 * inv_dx[3]
                    c_z_lo = inv_dx[3] * w1_inv
                    c_z_hi = inv_dx[3] * wP_inv
                    if P > 1
                        d_vz = 0.0; d_psi = 0.0
                        for g in 1:P
                            sg = node_index_3d(ax, ay, g, P)
                            dg = D[az, g]
                            d_vz += dg * vz[i, j, k, sg]
                            d_psi += dg * psi[i, j, k, sg]
                        end
                        r_vz -= ch * two_inv_dz * d_psi
                        r_psi -= ch * two_inv_dz * d_vz
                    end
                    if az == P
                        s1 = node_index_3d(ax, ay, 1, P)
                        dVz = vz[i, j, k + 1, s1] - vz[i, j, k, s]
                        dPsi = psi[i, j, k + 1, s1] - psi[i, j, k, s]
                        r_vz -= c_z_hi * ch * (dPsi - dVz)
                        r_psi -= c_z_hi * ch * (dVz - dPsi)
                    end
                    if az == 1
                        sP = node_index_3d(ax, ay, P, P)
                        dVz = vz[i, j, k, s] - vz[i, j, k - 1, sP]
                        dPsi = psi[i, j, k, s] - psi[i, j, k - 1, sP]
                        r_vz -= c_z_lo * ch * (dPsi + dVz)
                        r_psi -= c_z_lo * ch * (dVz + dPsi)
                    end
                end

                rvx_e[f].arr[i, j, k, s] += r_vx
                rvy_e[f].arr[i, j, k, s] += r_vy
                rvz_e[f].arr[i, j, k, s] += r_vz
                rpsi_e[f].arr[i, j, k, s] = r_psi
            end
        end
    end
end

function LH._gpu_maxwell_rhs!(
        grid::LH.HermiteGrid{ND},
        fields::LH.MaxwellFields{ND},
        basis::GLLBasis{P, Float64},
        tau::Float64,
        wpe_wce::Float64,
        use_glm_B::Bool, glm_ch::Float64, gamma_B::Float64,
        use_glm_E::Bool, glm_ce::Float64, gamma_E::Float64,
    )::Nothing where {ND, P}
    backend = _ensure_grid_backend(grid, fields.Ex)
    d_ex = _get_desc(fields.Ex)
    n_fabs = d_ex.n_fabs
    n_fabs == 0 && return nothing
    mx, my, mz = Int(d_ex.max_valid_dims[1]), Int(d_ex.max_valid_dims[2]), Int(d_ex.max_valid_dims[3])
    nn = P^ND
    tot = nn * mx * my * mz * n_fabs
    tot == 0 && return nothing
    inv_dx = AMReX.inv_cell_sizes(grid, grid.coupling_level)

    d_ey = _get_desc(fields.Ey); d_ez = _get_desc(fields.Ez)
    d_bx = _get_desc(fields.Bx); d_by = _get_desc(fields.By); d_bz = _get_desc(fields.Bz)
    d_jx = _get_desc(fields.Jx); d_jy = _get_desc(fields.Jy); d_jz = _get_desc(fields.Jz)
    d_rex = _get_desc(fields.rhs_Ex); d_rey = _get_desc(fields.rhs_Ey); d_rez = _get_desc(fields.rhs_Ez)
    d_rbx = _get_desc(fields.rhs_Bx); d_rby = _get_desc(fields.rhs_By); d_rbz = _get_desc(fields.rhs_Bz)

    _with_ext_stream(; sync_on_exit = false) do
        _maxwell_dg_batched_kernel!(backend, 256)(
            d_rex.entries, d_rey.entries, d_rez.entries,
            d_rbx.entries, d_rby.entries, d_rbz.entries,
            d_ex.entries, d_ey.entries, d_ez.entries,
            d_bx.entries, d_by.entries, d_bz.entries,
            d_jx.entries, d_jy.entries, d_jz.entries,
            basis.D, basis.w_inv[1], basis.w_inv[P], inv_dx, wpe_wce, tau,
            mx, my, mz, n_fabs, Val(ND), Val(P);
            ndrange = tot,
        )
        if use_glm_B
            d_psi = _get_desc(fields.psi_B)
            d_rpsi = _get_desc(fields.rhs_psi_B)
            _maxwell_glm_batched_kernel!(backend, 256)(
                d_rbx.entries, d_rby.entries, d_rbz.entries, d_rpsi.entries,
                d_bx.entries, d_by.entries, d_bz.entries, d_psi.entries, nothing,
                basis.D, basis.w_inv[1], basis.w_inv[P], inv_dx, glm_ch, gamma_B, 0.0,
                mx, my, mz, n_fabs, Val(ND), Val(P);
                ndrange = tot,
            )
        end
        if use_glm_E
            d_phi = _get_desc(fields.phi_E)
            d_rphi = _get_desc(fields.rhs_phi_E)
            d_rho = _get_desc(fields.rho)
            _maxwell_glm_batched_kernel!(backend, 256)(
                d_rex.entries, d_rey.entries, d_rez.entries, d_rphi.entries,
                d_ex.entries, d_ey.entries, d_ez.entries, d_phi.entries, d_rho.entries,
                basis.D, basis.w_inv[1], basis.w_inv[P], inv_dx, glm_ce, gamma_E, wpe_wce,
                mx, my, mz, n_fabs, Val(ND), Val(P);
                ndrange = tot,
            )
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------
# active_mask Masking on EM RHS
# ---------------------------------------------------------------------------

@kernel function _mask_em_rhs_kernel!(
        @Const(rex_e), @Const(rey_e), @Const(rez_e),
        @Const(rbx_e), @Const(rby_e), @Const(rbz_e),
        @Const(rpsi_e), @Const(rphi_e),
        @Const(mask_e),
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
            e = rex_e[f]
            vnx, vny, vnz = Int(e.valid_dims[1]), Int(e.valid_dims[2]), Int(e.valid_dims[3])
            if tx0 < vnx && ty0 < vny && tz0 < vnz
                i = Int(e.valid_lo[1]) + tx0
                j = Int(e.valid_lo[2]) + ty0
                k = Int(e.valid_lo[3]) + tz0
                st_val = mask_e[f].arr[i, j, k, 1]
                if !Bit.is_kinetic_active(st_val) && !Bit.is_kinetic_buffer(st_val)
                    e.arr[i, j, k, s] = 0.0
                    rey_e[f].arr[i, j, k, s] = 0.0
                    rez_e[f].arr[i, j, k, s] = 0.0
                    rbx_e[f].arr[i, j, k, s] = 0.0
                    rby_e[f].arr[i, j, k, s] = 0.0
                    rbz_e[f].arr[i, j, k, s] = 0.0
                    if rpsi_e !== nothing
                        rpsi_e[f].arr[i, j, k, s] = 0.0
                    end
                    if rphi_e !== nothing
                        rphi_e[f].arr[i, j, k, s] = 0.0
                    end
                end
            end
        end
    end
end

function LH._gpu_mask_em_rhs!(
        grid::LH.HermiteGrid{ND},
        fields::LH.MaxwellFields{ND},
        active_mask::AMReX.JliMultiFab,
        glm_B::Bool,
        glm_E::Bool,
    )::Nothing where {ND}
    backend = _ensure_grid_backend(grid, fields.rhs_Ex)
    d_rex = _get_desc(fields.rhs_Ex)
    n_fabs = d_rex.n_fabs
    n_fabs == 0 && return nothing
    mx, my, mz = Int(d_rex.max_valid_dims[1]), Int(d_rex.max_valid_dims[2]), Int(d_rex.max_valid_dims[3])
    nn = fields.n_nodes
    tot = nn * mx * my * mz * n_fabs
    tot == 0 && return nothing

    d_rey = _get_desc(fields.rhs_Ey); d_rez = _get_desc(fields.rhs_Ez)
    d_rbx = _get_desc(fields.rhs_Bx); d_rby = _get_desc(fields.rhs_By); d_rbz = _get_desc(fields.rhs_Bz)
    rpsi_e = glm_B ? _get_desc(fields.rhs_psi_B).entries : nothing
    rphi_e = glm_E ? _get_desc(fields.rhs_phi_E).entries : nothing
    d_mask = _get_desc(active_mask)

    _with_ext_stream(; sync_on_exit = false) do
        _mask_em_rhs_kernel!(backend, 256)(
            d_rex.entries, d_rey.entries, d_rez.entries,
            d_rbx.entries, d_rby.entries, d_rbz.entries,
            rpsi_e, rphi_e, d_mask.entries,
            mx, my, mz, n_fabs, nn;
            ndrange = tot,
        )
    end
    return nothing
end
