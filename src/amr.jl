# ==============================================================================
# High-Order Nodal GLL DG Mortars & Multi-Level AMReX AMR for LingXiaoHermite
# ==============================================================================
# Provides exact 1D/2D/3D 2:1 Lagrange prolongation and conservative L² restriction
# via LingXiaoBase.GLLMortar, MPI-safe coarse–fine ghost/face-trace transfer,
# dynamic error tagging & fine-preserving regridding, and multi-level stepping.

const _HermiteBasisOrMortar{P} = Union{GLLBasis{P}, GLLMortar{P}}
@inline _as_hermite_mortar(m::GLLMortar) = m
@inline _as_hermite_mortar(b::GLLBasis{P, FT}) where {P, FT} = gll_mortar(Val(P), FT)

@inline _amr_ref_ratio(::Val{ND}) where {ND} = (2, ND >= 2 ? 2 : 1, ND == 3 ? 2 : 1)
@inline _amr_ng1(::Val{ND}) where {ND} = (1, ND >= 2 ? 1 : 0, ND == 3 ? 1 : 0)

# ------------------------------------------------------------------------------
# Exact 1D / 2D / 3D GLL DG Element Prolongation & Conservative L² Restriction
# ------------------------------------------------------------------------------

@inline function _prolongate_1d!(
        u_0::AbstractVector{FT},
        u_1::AbstractVector{FT},
        u_c::AbstractVector{FT},
        mortar::GLLMortar{P},
    ) where {P, FT}
    PL, PR = mortar.P_left, mortar.P_right
    @inbounds for i in 1:P
        s0 = zero(FT)
        s1 = zero(FT)
        for j in 1:P
            uc = u_c[j]
            s0 += FT(PL[i, j]) * uc
            s1 += FT(PR[i, j]) * uc
        end
        u_0[i] = s0
        u_1[i] = s1
    end
    return nothing
end

@inline function _restrict_1d!(
        u_c::AbstractVector{FT},
        u_0::AbstractVector{FT},
        u_1::AbstractVector{FT},
        mortar::GLLMortar{P},
    ) where {P, FT}
    RL, RR = mortar.R_left, mortar.R_right
    @inbounds for i in 1:P
        s = zero(FT)
        for j in 1:P
            s += FT(RL[i, j]) * u_0[j] + FT(RR[i, j]) * u_1[j]
        end
        u_c[i] = s
    end
    return nothing
end

function _prolongate_2d!(
        u_00::AbstractVector{FT},
        u_10::AbstractVector{FT},
        u_01::AbstractVector{FT},
        u_11::AbstractVector{FT},
        u_c::AbstractVector{FT},
        mortar::GLLMortar{P},
    ) where {P, FT}
    PL, PR = mortar.P_left, mortar.P_right
    tmp_L = MMatrix{P, P, FT}(undef)
    tmp_R = MMatrix{P, P, FT}(undef)
    @inbounds for ay in 1:P, ix in 1:P
        s0 = zero(FT)
        s1 = zero(FT)
        for jx in 1:P
            uc = u_c[node_index_2d(jx, ay, P)]
            s0 += FT(PL[ix, jx]) * uc
            s1 += FT(PR[ix, jx]) * uc
        end
        tmp_L[ix, ay] = s0
        tmp_R[ix, ay] = s1
    end
    @inbounds for iy in 1:P, ix in 1:P
        s00 = zero(FT); s10 = zero(FT); s01 = zero(FT); s11 = zero(FT)
        for jy in 1:P
            ply = FT(PL[iy, jy])
            pry = FT(PR[iy, jy])
            tl = tmp_L[ix, jy]
            tr = tmp_R[ix, jy]
            s00 += ply * tl
            s10 += ply * tr
            s01 += pry * tl
            s11 += pry * tr
        end
        idx = node_index_2d(ix, iy, P)
        u_00[idx] = s00
        u_10[idx] = s10
        u_01[idx] = s01
        u_11[idx] = s11
    end
    return nothing
end

function _restrict_2d!(
        u_c::AbstractVector{FT},
        u_00::AbstractVector{FT},
        u_10::AbstractVector{FT},
        u_01::AbstractVector{FT},
        u_11::AbstractVector{FT},
        mortar::GLLMortar{P},
    ) where {P, FT}
    RL, RR = mortar.R_left, mortar.R_right
    tmp_0 = MMatrix{P, P, FT}(undef)
    tmp_1 = MMatrix{P, P, FT}(undef)
    @inbounds for jy in 1:P, ix in 1:P
        s0 = zero(FT); s1 = zero(FT)
        for iy in 1:P
            rly = FT(RL[jy, iy])
            rry = FT(RR[jy, iy])
            idx = node_index_2d(ix, iy, P)
            s0 += rly * u_00[idx] + rry * u_01[idx]
            s1 += rly * u_10[idx] + rry * u_11[idx]
        end
        tmp_0[ix, jy] = s0
        tmp_1[ix, jy] = s1
    end
    @inbounds for jy in 1:P, jx in 1:P
        s = zero(FT)
        for ix in 1:P
            s += FT(RL[jx, ix]) * tmp_0[ix, jy] + FT(RR[jx, ix]) * tmp_1[ix, jy]
        end
        u_c[node_index_2d(jx, jy, P)] = s
    end
    return nothing
end

function _prolongate_3d!(
        u_children::NTuple{8, AbstractVector{FT}},
        u_c::AbstractVector{FT},
        mortar::GLLMortar{P},
    ) where {P, FT}
    PL, PR = mortar.P_left, mortar.P_right
    tmp_x = zeros(FT, 2, P, P, P)
    tmp_xy = zeros(FT, 2, 2, P, P, P)
    @inbounds for az in 1:P, ay in 1:P, ix in 1:P
        s0 = zero(FT); s1 = zero(FT)
        for jx in 1:P
            uc = u_c[node_index_3d(jx, ay, az, P)]
            s0 += FT(PL[ix, jx]) * uc
            s1 += FT(PR[ix, jx]) * uc
        end
        tmp_x[1, ix, ay, az] = s0
        tmp_x[2, ix, ay, az] = s1
    end
    @inbounds for az in 1:P, iy in 1:P, ix in 1:P
        for cx in 1:2
            s0 = zero(FT); s1 = zero(FT)
            for jy in 1:P
                tx = tmp_x[cx, ix, jy, az]
                s0 += FT(PL[iy, jy]) * tx
                s1 += FT(PR[iy, jy]) * tx
            end
            tmp_xy[cx, 1, ix, iy, az] = s0
            tmp_xy[cx, 2, ix, iy, az] = s1
        end
    end
    @inbounds for iz in 1:P, iy in 1:P, ix in 1:P
        idx = node_index_3d(ix, iy, iz, P)
        for cy in 1:2, cx in 1:2
            s0 = zero(FT); s1 = zero(FT)
            for jz in 1:P
                txy = tmp_xy[cx, cy, ix, iy, jz]
                s0 += FT(PL[iz, jz]) * txy
                s1 += FT(PR[iz, jz]) * txy
            end
            c0 = cx + 2 * (cy - 1)
            u_children[c0][idx] = s0
            u_children[c0 + 4][idx] = s1
        end
    end
    return nothing
end

function _restrict_3d!(
        u_c::AbstractVector{FT},
        u_children::NTuple{8, AbstractVector{FT}},
        mortar::GLLMortar{P},
    ) where {P, FT}
    RL, RR = mortar.R_left, mortar.R_right
    tmp_z = zeros(FT, 2, 2, P, P, P)
    tmp_yz = zeros(FT, 2, P, P, P)
    @inbounds for jz in 1:P, iy in 1:P, ix in 1:P
        for cy in 1:2, cx in 1:2
            c0 = cx + 2 * (cy - 1)
            u0 = u_children[c0]
            u1 = u_children[c0 + 4]
            s = zero(FT)
            for iz in 1:P
                idx = node_index_3d(ix, iy, iz, P)
                s += FT(RL[jz, iz]) * u0[idx] + FT(RR[jz, iz]) * u1[idx]
            end
            tmp_z[cx, cy, ix, iy, jz] = s
        end
    end
    @inbounds for jz in 1:P, jy in 1:P, ix in 1:P
        for cx in 1:2
            s = zero(FT)
            for iy in 1:P
                s += FT(RL[jy, iy]) * tmp_z[cx, 1, ix, iy, jz] +
                     FT(RR[jy, iy]) * tmp_z[cx, 2, ix, iy, jz]
            end
            tmp_yz[cx, ix, jy, jz] = s
        end
    end
    @inbounds for jz in 1:P, jy in 1:P, jx in 1:P
        s = zero(FT)
        for ix in 1:P
            s += FT(RL[jx, ix]) * tmp_yz[1, ix, jy, jz] +
                 FT(RR[jx, ix]) * tmp_yz[2, ix, jy, jz]
        end
        u_c[node_index_3d(jx, jy, jz, P)] = s
    end
    return nothing
end

"""
    prolongate_dg_element!(children, u_coarse, basis_or_mortar, ::Val{ND})

Exact Lagrange prolongation of a coarse `P^ND` nodal GLL DG element (`u_coarse`)
onto its `2^ND` children ordered lexicographically as `1 + cx + 2*cy + 4*cz`
(`cx, cy, cz ∈ {0, 1}`).
"""
function prolongate_dg_element!(
        children::Union{Tuple, AbstractVector},
        u_coarse::AbstractVector{FT},
        basis::_HermiteBasisOrMortar{P},
        ::Val{ND},
    ) where {P, FT, ND}
    m = _as_hermite_mortar(basis)
    if ND == 1
        length(children) == 2 || throw(ArgumentError("1D prolongation expects 2 children"))
        _prolongate_1d!(children[1], children[2], u_coarse, m)
    elseif ND == 2
        length(children) == 4 || throw(ArgumentError("2D prolongation expects 4 children"))
        _prolongate_2d!(children[1], children[2], children[3], children[4], u_coarse, m)
    elseif ND == 3
        length(children) == 8 || throw(ArgumentError("3D prolongation expects 8 children"))
        c8 = ntuple(i -> children[i], Val(8))
        _prolongate_3d!(c8, u_coarse, m)
    else
        throw(ArgumentError("ND must be 1, 2, or 3, got $ND"))
    end
    return children
end

"""
    restrict_dg_element!(u_coarse, children, basis_or_mortar, ::Val{ND})

Exact conservative `L²` restriction of `2^ND` child `P^ND` GLL DG elements onto
their coarse parent element (`u_coarse`). Satisfies exact polynomial reproduction
and integral conservation across AMR interfaces.
"""
function restrict_dg_element!(
        u_coarse::AbstractVector{FT},
        children::Union{Tuple, AbstractVector},
        basis::_HermiteBasisOrMortar{P},
        ::Val{ND},
    ) where {P, FT, ND}
    m = _as_hermite_mortar(basis)
    if ND == 1
        length(children) == 2 || throw(ArgumentError("1D restriction expects 2 children"))
        _restrict_1d!(u_coarse, children[1], children[2], m)
    elseif ND == 2
        length(children) == 4 || throw(ArgumentError("2D restriction expects 4 children"))
        _restrict_2d!(u_coarse, children[1], children[2], children[3], children[4], m)
    elseif ND == 3
        length(children) == 8 || throw(ArgumentError("3D restriction expects 8 children"))
        c8 = ntuple(i -> children[i], Val(8))
        _restrict_3d!(u_coarse, c8, m)
    else
        throw(ArgumentError("ND must be 1, 2, or 3, got $ND"))
    end
    return u_coarse
end

# ------------------------------------------------------------------------------
# Coarse-Fine Mask & MultiFab Prolongation / Average-Down Helpers
# ------------------------------------------------------------------------------

function _build_covered_mask(amr::AMReX.JlAmrCore, clev::Integer)
    return AMReX.make_fine_mask(amr, clev; crse_val = 0, fine_val = 1)
end

function _build_fine_cov_mask(grid::HermiteGrid{ND}, flev::Integer) where {ND}
    amr = grid.amr
    ba_f = AMReX.box_array(amr, Int32(flev))
    dm_f = AMReX.dmap(amr, Int32(flev))
    geom_f = AMReX.geometry(amr, Int32(flev))
    cov = AMReX.MultiFab(ba_f, dm_f, 1, 1)
    AMReX.set_val!(cov, 0.0)
    if grid.is_gpu
        _gpu_fill_valid_const!(grid, cov, 1.0)
    else
        AMReX.each_fab(cov) do _, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx
                arr[i, j, k, 1] = 1.0
            end
        end
    end
    AMReX.fill_boundary!(cov, geom_f)
    return cov
end

@inline function _is_active_cf_ghost(
        cov_arr,
        ig::Int,
        jg::Int,
        kg::Int,
        dom_f::NTuple{3, UnitRange{Int}},
        per::NTuple{3, Bool},
        ::Val{ND},
    )::Bool where {ND}
    @inbounds cov_arr[ig, jg, kg, 1] >= 0.5 && return false
    (!per[1] && !(ig in dom_f[1])) && return false
    (ND >= 2 && !per[2] && !(jg in dom_f[2])) && return false
    (ND == 3 && !per[3] && !(kg in dom_f[3])) && return false
    return true
end

# Prolongate a single coarse cell (ic, jc, kc) of `n_fields * nn` components into
# child scratch buffer `cbuf[1:2^ND, 1:nn]`, then store all children into fine array.
function _prolongate_cell_chunk!(
        farr,
        carr,
        ic::Int,
        jc::Int,
        kc::Int,
        n_fields::Int,
        nn::Int,
        mortar::GLLMortar{P},
        ::Val{ND},
        uc::Vector{FT},
        child_vecs::Vector{Vector{FT}},
    ) where {P, FT, ND}
    nc_tot = 1 << ND
    if0 = 2 * ic
    jf0 = ND >= 2 ? 2 * jc : jc
    kf0 = ND == 3 ? 2 * kc : kc

    @inbounds for f in 1:n_fields
        off = (f - 1) * nn
        for s in 1:nn
            uc[s] = FT(carr[ic, jc, kc, off + s])
        end
        prolongate_dg_element!(child_vecs, uc, mortar, Val(ND))
        for cid in 1:nc_tot
            cx = (cid - 1) & 1
            cy = ND >= 2 ? ((cid - 1) >> 1) & 1 : 0
            cz = ND == 3 ? ((cid - 1) >> 2) & 1 : 0
            fi = if0 + cx
            fj = jf0 + cy
            fk = kf0 + cz
            cv = child_vecs[cid]
            for s in 1:nn
                farr[fi, fj, fk, off + s] = Float64(cv[s])
            end
        end
    end
    return nothing
end

function _restrict_cell_chunk!(
        carr,
        farr,
        ic::Int,
        jc::Int,
        kc::Int,
        n_fields::Int,
        nn::Int,
        mortar::GLLMortar{P},
        ::Val{ND},
        uc::Vector{FT},
        child_vecs::Vector{Vector{FT}},
    ) where {P, FT, ND}
    nc_tot = 1 << ND
    if0 = 2 * ic
    jf0 = ND >= 2 ? 2 * jc : jc
    kf0 = ND == 3 ? 2 * kc : kc

    @inbounds for f in 1:n_fields
        off = (f - 1) * nn
        for cid in 1:nc_tot
            cx = (cid - 1) & 1
            cy = ND >= 2 ? ((cid - 1) >> 1) & 1 : 0
            cz = ND == 3 ? ((cid - 1) >> 2) & 1 : 0
            fi = if0 + cx
            fj = jf0 + cy
            fk = kf0 + cz
            cv = child_vecs[cid]
            for s in 1:nn
                cv[s] = FT(farr[fi, fj, fk, off + s])
            end
        end
        restrict_dg_element!(uc, child_vecs, mortar, Val(ND))
        for s in 1:nn
            carr[ic, jc, kc, off + s] = Float64(uc[s])
        end
    end
    return nothing
end

function _prolongate_multifab_level!(
        mf_f::AMReX.JlMultiFab,
        mf_c::AMReX.JlMultiFab,
        grid_f::HermiteGrid{ND},
        grid_c::HermiteGrid{ND},
        mortar::GLLMortar{P},
    ) where {ND, P}
    rr = _amr_ref_ratio(Val(ND))
    nn = P^ND
    nc_comp = Int(AMReX.n_comp(mf_f))
    n_fields = nc_comp ÷ nn
    fba = AMReX.box_array(grid_f.amr, Int32(grid_f.coupling_level))
    fdm = AMReX.dmap(grid_f.amr, Int32(grid_f.coupling_level))
    geom_c = AMReX.geometry(grid_c.amr, Int32(grid_c.coupling_level))
    cba_on_f = AMReX.coarsen(fba, rr)
    mf_c_stage = AMReX.MultiFab(cba_on_f, fdm, nc_comp, 0)
    AMReX.parallel_copy!(mf_c_stage, mf_c, geom_c; scomp = 0, dcomp = 0, ncomp = nc_comp, snghost = 0, dnghost = 0)

    if grid_f.is_gpu
        _gpu_prolongate_multifab!(grid_f, mf_f, mf_c_stage, n_fields, mortar)
        return nothing
    end
    uc = zeros(Float64, nn)
    child_vecs = [zeros(Float64, nn) for _ in 1:(1 << ND)]
    AMReX.each_fab(mf_c_stage) do mfi, vbx_c, carr
        farr = AMReX.array4(mf_f, mfi)
        rx, ry, rz = AMReX.bounds(vbx_c)
        for kc in rz, jc in ry, ic in rx
            _prolongate_cell_chunk!(farr, carr, ic, jc, kc, n_fields, nn, mortar, Val(ND), uc, child_vecs)
        end
    end
    return nothing
end

function _average_down_multifab_level!(
        mf_c::AMReX.JlMultiFab,
        mf_f::AMReX.JlMultiFab,
        mask_c::AMReX.JliMultiFab,
        grid_f::HermiteGrid{ND},
        grid_c::HermiteGrid{ND},
        mortar::GLLMortar{P},
    ) where {ND, P}
    rr = _amr_ref_ratio(Val(ND))
    nn = P^ND
    nc_comp = Int(AMReX.n_comp(mf_f))
    n_fields = nc_comp ÷ nn
    fba = AMReX.box_array(grid_f.amr, Int32(grid_f.coupling_level))
    fdm = AMReX.dmap(grid_f.amr, Int32(grid_f.coupling_level))
    cba = AMReX.box_array(grid_c.amr, Int32(grid_c.coupling_level))
    cdm = AMReX.dmap(grid_c.amr, Int32(grid_c.coupling_level))
    geom_c = AMReX.geometry(grid_c.amr, Int32(grid_c.coupling_level))

    cba_on_f = AMReX.coarsen(fba, rr)
    mf_c_fine = AMReX.MultiFab(cba_on_f, fdm, nc_comp, 0)
    if grid_f.is_gpu
        _gpu_restrict_multifab!(grid_f, mf_c_fine, mf_f, n_fields, mortar)
    else
        uc = zeros(Float64, nn)
        child_vecs = [zeros(Float64, nn) for _ in 1:(1 << ND)]

        AMReX.each_fab(mf_c_fine) do mfi, vbx_c, carr
            farr = AMReX.array4(mf_f, mfi)
            rx, ry, rz = AMReX.bounds(vbx_c)
            for kc in rz, jc in ry, ic in rx
                _restrict_cell_chunk!(carr, farr, ic, jc, kc, n_fields, nn, mortar, Val(ND), uc, child_vecs)
            end
        end
    end

    mf_c_recv = AMReX.MultiFab(cba, cdm, nc_comp, 0)
    AMReX.parallel_copy!(mf_c_recv, mf_c_fine, geom_c; scomp = 0, dcomp = 0, ncomp = nc_comp, snghost = 0, dnghost = 0)

    if grid_c.is_gpu
        _gpu_masked_copy_multifab!(grid_c, mf_c, mf_c_recv, mask_c, nc_comp)
    else
        AMReX.each_fab(mf_c) do mfi, vbx_c, dst_arr
            src_arr = AMReX.array4(mf_c_recv, mfi)
            marr = AMReX.iarray4(mask_c, mfi)
            rx, ry, rz = AMReX.bounds(vbx_c)
            @inbounds for kc in rz, jc in ry, ic in rx
                marr[ic, jc, kc, 1] != 0 || continue
                for c in 1:nc_comp
                    dst_arr[ic, jc, kc, c] = src_arr[ic, jc, kc, c]
                end
            end
        end
    end
    return nothing
end

# ------------------------------------------------------------------------------
# EM Field Level Transfer & Coarse–Fine Ghost Filling
# ------------------------------------------------------------------------------

@inline _em_active_mfs(fields::MaxwellFields; glm_B::Bool = true, glm_E::Bool = true) =
    if glm_B && glm_E
        (fields.Ex, fields.Ey, fields.Ez, fields.Bx, fields.By, fields.Bz, fields.psi_B, fields.phi_E)
    elseif glm_B
        (fields.Ex, fields.Ey, fields.Ez, fields.Bx, fields.By, fields.Bz, fields.psi_B)
    elseif glm_E
        (fields.Ex, fields.Ey, fields.Ez, fields.Bx, fields.By, fields.Bz, fields.phi_E)
    else
        (fields.Ex, fields.Ey, fields.Ez, fields.Bx, fields.By, fields.Bz)
    end

function prolongate_em_level!(
        fields_f::MaxwellFields{ND},
        fields_c::MaxwellFields{ND},
        grid_f::HermiteGrid{ND},
        grid_c::HermiteGrid{ND},
        mortar::GLLMortar{P};
        glm_B::Bool = true,
        glm_E::Bool = true,
    ) where {ND, P}
    mfs_f = _em_active_mfs(fields_f; glm_B = glm_B, glm_E = glm_E)
    mfs_c = _em_active_mfs(fields_c; glm_B = glm_B, glm_E = glm_E)
    for k in eachindex(mfs_f)
        _prolongate_multifab_level!(mfs_f[k], mfs_c[k], grid_f, grid_c, mortar)
    end
    return nothing
end

function average_down_em_level!(
        fields_c::MaxwellFields{ND},
        fields_f::MaxwellFields{ND},
        mask_c::AMReX.JliMultiFab,
        grid_f::HermiteGrid{ND},
        grid_c::HermiteGrid{ND},
        mortar::GLLMortar{P};
        glm_B::Bool = true,
        glm_E::Bool = true,
    ) where {ND, P}
    mfs_f = _em_active_mfs(fields_f; glm_B = glm_B, glm_E = glm_E)
    mfs_c = _em_active_mfs(fields_c; glm_B = glm_B, glm_E = glm_E)
    for k in eachindex(mfs_f)
        _average_down_multifab_level!(mfs_c[k], mfs_f[k], mask_c, grid_f, grid_c, mortar)
    end
    return nothing
end

function fill_cf_em_ghosts!(
        fields_f::MaxwellFields{ND},
        fields_c::MaxwellFields{ND},
        grid_f::HermiteGrid{ND},
        grid_c::HermiteGrid{ND},
        cov_f::AMReX.JlMultiFab,
        mortar::GLLMortar{P};
        bc_type::Symbol = :outflow,
        glm_B::Bool = false,
        glm_E::Bool = false,
    ) where {ND, P}
    # First handle physical non-periodic domain boundaries cleanly via existing helper
    # (note: fill_em_ghosts! also calls fill_boundary! for fine-fine ghosts)
    fill_em_ghosts!(fields_f, grid_f; bc_type = bc_type, glm_B = glm_B, glm_E = glm_E)

    rr = _amr_ref_ratio(Val(ND))
    ng1 = _amr_ng1(Val(ND))
    nn = P^ND
    fba = AMReX.box_array(grid_f.amr, Int32(grid_f.coupling_level))
    fdm = AMReX.dmap(grid_f.amr, Int32(grid_f.coupling_level))
    geom_c = AMReX.geometry(grid_c.amr, Int32(grid_c.coupling_level))
    cba_grown = AMReX.grow(AMReX.coarsen(fba, rr), ng1)
    dom_f = grid_f.dom_bounds
    per = grid_f.is_periodic

    mfs_f = _em_active_mfs(fields_f; glm_B = glm_B, glm_E = glm_E)
    mfs_c = _em_active_mfs(fields_c; glm_B = glm_B, glm_E = glm_E)
    nflds = length(mfs_f)
    nc_tot = nflds * nn

    mf_c_stage = AMReX.MultiFab(cba_grown, fdm, nc_tot, 0)
    cba = AMReX.box_array(grid_c.amr, Int32(grid_c.coupling_level))
    cdm = AMReX.dmap(grid_c.amr, Int32(grid_c.coupling_level))
    mf_c_src = AMReX.MultiFab(cba, cdm, nc_tot, 0)

    if grid_f.is_gpu
        _gpu_pack_em_mfs!(grid_c, mf_c_src, mfs_c, nn)
        AMReX.parallel_copy!(mf_c_stage, mf_c_src, geom_c; scomp = 0, dcomp = 0, ncomp = nc_tot, snghost = 0, dnghost = 0)
        _gpu_fill_cf_em_ghosts!(grid_f, mfs_f, cov_f, mf_c_stage, mortar)
        return nothing
    end

    AMReX.each_fab(mf_c_src) do mfi, vbx_c, dst
        rx, ry, rz = AMReX.bounds(vbx_c)
        for fld in 1:nflds
            src = AMReX.array4(mfs_c[fld], mfi)
            off = (fld - 1) * nn
            @inbounds for kc in rz, jc in ry, ic in rx, s in 1:nn
                dst[ic, jc, kc, off + s] = src[ic, jc, kc, s]
            end
        end
    end
    AMReX.parallel_copy!(mf_c_stage, mf_c_src, geom_c; scomp = 0, dcomp = 0, ncomp = nc_tot, snghost = 0, dnghost = 0)

    uc = zeros(Float64, nn)
    child_vecs = [zeros(Float64, nn) for _ in 1:(1 << ND)]

    AMReX.each_fab(cov_f) do mfi, vbx_f, cov_arr
        carr = AMReX.array4(mf_c_stage, mfi)
        rx, ry, rz = AMReX.bounds(vbx_f)
        f_arrs = ntuple(k -> AMReX.array4(mfs_f[k], mfi), nflds)

        # Visit all face ghost layers on active axes
        xlo_g, xhi_g = first(rx) - 1, last(rx) + 1
        for k in rz, j in ry
            for ig in (xlo_g, xhi_g)
                _is_active_cf_ghost(cov_arr, ig, j, k, dom_f, per, Val(ND)) || continue
                _write_cf_em_cell!(f_arrs, carr, ig, j, k, nflds, nn, rr, mortar, Val(ND), uc, child_vecs)
            end
        end
        if ND >= 2
            ylo_g, yhi_g = first(ry) - 1, last(ry) + 1
            for k in rz, i in rx
                for jg in (ylo_g, yhi_g)
                    _is_active_cf_ghost(cov_arr, i, jg, k, dom_f, per, Val(ND)) || continue
                    _write_cf_em_cell!(f_arrs, carr, i, jg, k, nflds, nn, rr, mortar, Val(ND), uc, child_vecs)
                end
            end
        end
        if ND == 3
            zlo_g, zhi_g = first(rz) - 1, last(rz) + 1
            for j in ry, i in rx
                for kg in (zlo_g, zhi_g)
                    _is_active_cf_ghost(cov_arr, i, j, kg, dom_f, per, Val(ND)) || continue
                    _write_cf_em_cell!(f_arrs, carr, i, j, kg, nflds, nn, rr, mortar, Val(ND), uc, child_vecs)
                end
            end
        end
    end
    return nothing
end

@inline function _write_cf_em_cell!(
        f_arrs,
        carr,
        ig::Int,
        jg::Int,
        kg::Int,
        nflds::Int,
        nn::Int,
        rr::NTuple{3, Int},
        mortar::GLLMortar{P},
        ::Val{ND},
        uc::Vector{Float64},
        child_vecs::Vector{Vector{Float64}},
    ) where {ND, P}
    ic = fld(ig, rr[1])
    jc = ND >= 2 ? fld(jg, rr[2]) : jg
    kc = ND == 3 ? fld(kg, rr[3]) : kg
    cx = mod(ig, rr[1])
    cy = ND >= 2 ? mod(jg, rr[2]) : 0
    cz = ND == 3 ? mod(kg, rr[3]) : 0
    cid = 1 + cx + 2 * cy + 4 * cz
    cv = child_vecs[cid]

    @inbounds for fld_i in 1:nflds
        off = (fld_i - 1) * nn
        for s in 1:nn
            uc[s] = carr[ic, jc, kc, off + s]
        end
        prolongate_dg_element!(child_vecs, uc, mortar, Val(ND))
        dst = f_arrs[fld_i]
        for s in 1:nn
            dst[ig, jg, kg, s] = cv[s]
        end
    end
    return nothing
end

# ------------------------------------------------------------------------------
# Species Distribution Transfer & Coarse–Fine Face Traces (Dense + Sparse)
# ------------------------------------------------------------------------------

function _pack_species_chunk!(
        mf_c::AMReX.JlMultiFab,
        state::AbstractSpeciesState{ND, FT},
        c0::Int,
        nc::Int,
        nn::Int,
    ) where {ND, FT}
    AMReX.each_fab(mf_c) do mfi, vbx, dst
        gidx = Int(AMReX.grid_index(mfi))
        patch = state.patches[state.patch_map[gidx]]
        C = patch.C
        rx, ry, rz = AMReX.bounds(vbx)
        ix0, jy0, kz0 = first(patch.rx) - 1, first(patch.ry) - 1, first(patch.rz) - 1
        if state isa SpeciesState
            nh_stride = n_hermite(state.species)
            Cflat = reshape(C, nh_stride, nn, length(patch.rx), length(patch.ry), length(patch.rz))
            @inbounds for kc in rz, jc in ry, ic in rx
                ix, jy, kz = ic - ix0, jc - jy0, kc - kz0
                for s in 1:nn, h_loc in 1:nc
                    comp = (h_loc - 1) * nn + s
                    dst[ic, jc, kc, comp] = Float64(Cflat[c0 + h_loc - 1, s, ix, jy, kz])
                end
            end
        else
            @inbounds for kc in rz, jc in ry, ic in rx
                ix, jy, kz = ic - ix0, jc - jy0, kc - kz0
                for s in 1:nn, h_loc in 1:nc
                    comp = (h_loc - 1) * nn + s
                    dst[ic, jc, kc, comp] = Float64(C[c0 + h_loc - 1, s, ix, jy, kz])
                end
            end
        end
    end
    return nothing
end

function _unpack_species_chunk!(
        state::AbstractSpeciesState{ND, FT},
        mf::AMReX.JlMultiFab,
        c0::Int,
        nc::Int,
        nn::Int;
        mask::Union{Nothing, AMReX.JliMultiFab} = nothing,
    ) where {ND, FT}
    nh_stride = state isa SpeciesState ? n_hermite(state.species) : state.table.n_modes
    AMReX.each_fab(mf) do mfi, vbx, src
        gidx = Int(AMReX.grid_index(mfi))
        patch = state.patches[state.patch_map[gidx]]
        Cflat = reshape(patch.C, nh_stride, nn, length(patch.rx), length(patch.ry), length(patch.rz))
        marr = mask !== nothing ? AMReX.iarray4(mask, mfi) : nothing
        rx, ry, rz = AMReX.bounds(vbx)
        ix0, jy0, kz0 = first(patch.rx) - 1, first(patch.ry) - 1, first(patch.rz) - 1
        @inbounds for kc in rz, jc in ry, ic in rx
            if marr !== nothing
                marr[ic, jc, kc, 1] != 0 || continue
            end
            ix, jy, kz = ic - ix0, jc - jy0, kc - kz0
            for s in 1:nn, h_loc in 1:nc
                comp = (h_loc - 1) * nn + s
                Cflat[c0 + h_loc - 1, s, ix, jy, kz] = FT(src[ic, jc, kc, comp])
            end
        end
    end
    return nothing
end

function prolongate_species_level!(
        state_f::AbstractSpeciesState{ND, FT},
        state_c::AbstractSpeciesState{ND, FT},
        grid_f::HermiteGrid{ND},
        grid_c::HermiteGrid{ND},
        mortar::GLLMortar{P},
    ) where {ND, FT, P}
    if grid_f.is_gpu
        _gpu_prolongate_species_level!(grid_f, grid_c, state_f, state_c, mortar)
        return nothing
    end
    nh = n_hermite(state_c.species)
    nh == n_hermite(state_f.species) ||
        throw(ArgumentError("Cross-level Hermite mode count mismatch ($nh vs $(n_hermite(state_f.species)))"))
    ch = min(nh, state_c.chunk_h, state_f.chunk_h)
    rr = _amr_ref_ratio(Val(ND))
    nn = P^ND

    cba = AMReX.box_array(grid_c.amr, Int32(grid_c.coupling_level))
    cdm = AMReX.dmap(grid_c.amr, Int32(grid_c.coupling_level))
    fba = AMReX.box_array(grid_f.amr, Int32(grid_f.coupling_level))
    fdm = AMReX.dmap(grid_f.amr, Int32(grid_f.coupling_level))
    geom_c = AMReX.geometry(grid_c.amr, Int32(grid_c.coupling_level))
    cba_on_f = AMReX.coarsen(fba, rr)

    mf_c_src = AMReX.MultiFab(cba, cdm, ch * nn, 0)
    mf_c_stage = AMReX.MultiFab(cba_on_f, fdm, ch * nn, 0)
    uc = zeros(Float64, nn)
    child_vecs = [zeros(Float64, nn) for _ in 1:(1 << ND)]
    nc_tot = 1 << ND

    c0 = 1
    while c0 <= nh
        nc = min(ch, nh - c0 + 1)
        _pack_species_chunk!(mf_c_src, state_c, c0, nc, nn)
        AMReX.parallel_copy!(mf_c_stage, mf_c_src, geom_c; scomp = 0, dcomp = 0, ncomp = nc * nn, snghost = 0, dnghost = 0)

        AMReX.each_fab(mf_c_stage) do mfi, vbx_c, carr
            gidx = Int(AMReX.grid_index(mfi))
            patch_f = state_f.patches[state_f.patch_map[gidx]]
            Cflat = reshape(patch_f.C, nh, nn, length(patch_f.rx), length(patch_f.ry), length(patch_f.rz))
            ix0, jy0, kz0 = first(patch_f.rx) - 1, first(patch_f.ry) - 1, first(patch_f.rz) - 1
            rxc, ryc, rzc = AMReX.bounds(vbx_c)
            @inbounds for kc in rzc, jc in ryc, ic in rxc
                if0 = 2 * ic
                jf0 = ND >= 2 ? 2 * jc : jc
                kf0 = ND == 3 ? 2 * kc : kc
                for h_loc in 1:nc
                    off = (h_loc - 1) * nn
                    for s in 1:nn
                        uc[s] = carr[ic, jc, kc, off + s]
                    end
                    prolongate_dg_element!(child_vecs, uc, mortar, Val(ND))
                    h_abs = c0 + h_loc - 1
                    for cid in 1:nc_tot
                        cx = (cid - 1) & 1
                        cy = ND >= 2 ? ((cid - 1) >> 1) & 1 : 0
                        cz = ND == 3 ? ((cid - 1) >> 2) & 1 : 0
                        ix = (if0 + cx) - ix0
                        jy = (jf0 + cy) - jy0
                        kz = (kf0 + cz) - kz0
                        cv = child_vecs[cid]
                        for s in 1:nn
                            Cflat[h_abs, s, ix, jy, kz] = FT(cv[s])
                        end
                    end
                end
            end
        end
        c0 += nc
    end
    return nothing
end

function average_down_species_level!(
        state_c::AbstractSpeciesState{ND, FT},
        state_f::AbstractSpeciesState{ND, FT},
        mask_c::AMReX.JliMultiFab,
        grid_f::HermiteGrid{ND},
        grid_c::HermiteGrid{ND},
        mortar::GLLMortar{P},
    ) where {ND, FT, P}
    if grid_f.is_gpu
        _gpu_average_down_species_level!(grid_c, grid_f, state_c, state_f, mask_c, mortar)
        return nothing
    end
    nh = n_hermite(state_c.species)
    nh == n_hermite(state_f.species) ||
        throw(ArgumentError("Cross-level Hermite mode count mismatch ($nh vs $(n_hermite(state_f.species)))"))
    ch = min(nh, state_c.chunk_h, state_f.chunk_h)
    rr = _amr_ref_ratio(Val(ND))
    nn = P^ND

    cba = AMReX.box_array(grid_c.amr, Int32(grid_c.coupling_level))
    cdm = AMReX.dmap(grid_c.amr, Int32(grid_c.coupling_level))
    fba = AMReX.box_array(grid_f.amr, Int32(grid_f.coupling_level))
    fdm = AMReX.dmap(grid_f.amr, Int32(grid_f.coupling_level))
    geom_c = AMReX.geometry(grid_c.amr, Int32(grid_c.coupling_level))
    cba_on_f = AMReX.coarsen(fba, rr)

    mf_c_fine = AMReX.MultiFab(cba_on_f, fdm, ch * nn, 0)
    mf_c_recv = AMReX.MultiFab(cba, cdm, ch * nn, 0)
    uc = zeros(Float64, nn)
    child_vecs = [zeros(Float64, nn) for _ in 1:(1 << ND)]
    nc_tot = 1 << ND

    c0 = 1
    while c0 <= nh
        nc = min(ch, nh - c0 + 1)
        AMReX.each_fab(mf_c_fine) do mfi, vbx_c, carr
            gidx = Int(AMReX.grid_index(mfi))
            patch_f = state_f.patches[state_f.patch_map[gidx]]
            Cflat = reshape(patch_f.C, nh, nn, length(patch_f.rx), length(patch_f.ry), length(patch_f.rz))
            ix0, jy0, kz0 = first(patch_f.rx) - 1, first(patch_f.ry) - 1, first(patch_f.rz) - 1
            rxc, ryc, rzc = AMReX.bounds(vbx_c)
            @inbounds for kc in rzc, jc in ryc, ic in rxc
                if0 = 2 * ic
                jf0 = ND >= 2 ? 2 * jc : jc
                kf0 = ND == 3 ? 2 * kc : kc
                for h_loc in 1:nc
                    h_abs = c0 + h_loc - 1
                    for cid in 1:nc_tot
                        cx = (cid - 1) & 1
                        cy = ND >= 2 ? ((cid - 1) >> 1) & 1 : 0
                        cz = ND == 3 ? ((cid - 1) >> 2) & 1 : 0
                        ix = (if0 + cx) - ix0
                        jy = (jf0 + cy) - jy0
                        kz = (kf0 + cz) - kz0
                        cv = child_vecs[cid]
                        for s in 1:nn
                            cv[s] = Float64(Cflat[h_abs, s, ix, jy, kz])
                        end
                    end
                    restrict_dg_element!(uc, child_vecs, mortar, Val(ND))
                    off = (h_loc - 1) * nn
                    for s in 1:nn
                        carr[ic, jc, kc, off + s] = uc[s]
                    end
                end
            end
        end
        AMReX.parallel_copy!(mf_c_recv, mf_c_fine, geom_c; scomp = 0, dcomp = 0, ncomp = nc * nn, snghost = 0, dnghost = 0)
        _unpack_species_chunk!(state_c, mf_c_recv, c0, nc, nn; mask = mask_c)
        c0 += nc
    end
    return nothing
end

function fill_cf_species_traces!(
        state_f::AbstractSpeciesState{ND, FT},
        state_c::AbstractSpeciesState{ND, FT},
        grid_f::HermiteGrid{ND},
        grid_c::HermiteGrid{ND},
        cov_f::AMReX.JlMultiFab,
        mortar::GLLMortar{P};
        bc_type::Symbol = :outflow,
        fill_internal::Bool = true,
    ) where {ND, FT, P}
    # Fill fine-fine interpatch/MPI traces if requested; always apply non-periodic domain BCs
    if fill_internal
        exchange_face_traces!(state_f, grid_f; bc_type = bc_type)
    elseif !all(grid_f.is_periodic)
        drx, dry, drz = grid_f.dom_bounds
        xlo, xhi = first(drx), last(drx)
        ylo, yhi = first(dry), last(dry)
        zlo, zhi = first(drz), last(drz)
        per = grid_f.is_periodic
        for ax in 1:ND
            per[ax] && continue
            if grid_f.is_gpu
                _gpu_fill_cf_domain_trace!(grid_f, state_f, ax, bc_type)
            else
                for patch in state_f.patches
                    rx, ry, rz = patch.rx, patch.ry, patch.rz
                    nx, ny, nz = length(rx), length(ry), length(rz)
                    if state_f isa SparseSpeciesState
                        _fill_domain_trace_sparse!(patch, patch.C, ax, P, nx, ny, nz, rx, ry, rz, xlo, xhi, ylo, yhi, zlo, zhi, Val(ND), bc_type)
                    elseif ax == 1
                        first(rx) == xlo && _fill_domain_trace_x!(patch.x_lo_nbr, patch.C, 1, 1, P, ny, nz, Val(ND), bc_type)
                        last(rx) == xhi && _fill_domain_trace_x!(patch.x_hi_nbr, patch.C, nx, P, P, ny, nz, Val(ND), bc_type)
                    elseif ax == 2
                        first(ry) == ylo && _fill_domain_trace_y!(patch.y_lo_nbr, patch.C, 1, 1, P, nx, nz, Val(ND), bc_type)
                        last(ry) == yhi && _fill_domain_trace_y!(patch.y_hi_nbr, patch.C, ny, P, P, nx, nz, Val(ND), bc_type)
                    else
                        first(rz) == zlo && _fill_domain_trace_z!(patch.z_lo_nbr, patch.C, 1, 1, P, nx, ny, bc_type)
                        last(rz) == zhi && _fill_domain_trace_z!(patch.z_hi_nbr, patch.C, nz, P, P, nx, ny, bc_type)
                    end
                end
            end
        end
    end

    if grid_f.is_gpu
        _gpu_fill_cf_species_traces!(grid_f, grid_c, state_f, state_c, cov_f, mortar)
        return nothing
    end

    nh = n_hermite(state_c.species)
    nh == n_hermite(state_f.species) ||
        throw(ArgumentError("Cross-level Hermite mode count mismatch ($nh vs $(n_hermite(state_f.species)))"))
    ch = min(nh, state_c.chunk_h, state_f.chunk_h)
    rr = _amr_ref_ratio(Val(ND))
    ng1 = _amr_ng1(Val(ND))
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
    uc = zeros(Float64, nn)
    child_vecs = [zeros(Float64, nn) for _ in 1:(1 << ND)]

    c0 = 1
    while c0 <= nh
        nc = min(ch, nh - c0 + 1)
        _pack_species_chunk!(mf_c_src, state_c, c0, nc, nn)
        AMReX.parallel_copy!(mf_c_stage, mf_c_src, geom_c; scomp = 0, dcomp = 0, ncomp = nc * nn, snghost = 0, dnghost = 0)

        AMReX.each_fab(cov_f) do mfi, vbx_f, cov_arr
            gidx = Int(AMReX.grid_index(mfi))
            patch = state_f.patches[state_f.patch_map[gidx]]
            carr = AMReX.array4(mf_c_stage, mfi)
            rx, ry, rz = AMReX.bounds(vbx_f)
            nx, ny, nz = length(rx), length(ry), length(rz)
            is_sparse = state_f isa SparseSpeciesState

            # X faces
            xlo_n = is_sparse ? patch.x_lo_nbr : reshape(patch.x_lo_nbr, nh, nf, ny, nz)
            xhi_n = is_sparse ? patch.x_hi_nbr : reshape(patch.x_hi_nbr, nh, nf, ny, nz)
            ig_lo, ig_hi = first(rx) - 1, last(rx) + 1
            for kz in 1:nz, jy in 1:ny
                jg = first(ry) + jy - 1
                kg = first(rz) + kz - 1
                if _is_active_cf_ghost(cov_arr, ig_lo, jg, kg, dom_f, per, Val(ND))
                    _write_cf_face_trace!(xlo_n, jy, kz, carr, ig_lo, jg, kg, 1, P, nf, c0, nc, nn, rr, mortar, Val(ND), uc, child_vecs)
                end
                if _is_active_cf_ghost(cov_arr, ig_hi, jg, kg, dom_f, per, Val(ND))
                    _write_cf_face_trace!(xhi_n, jy, kz, carr, ig_hi, jg, kg, 1, 1, nf, c0, nc, nn, rr, mortar, Val(ND), uc, child_vecs)
                end
            end

            # Y faces
            if ND >= 2
                ylo_n = is_sparse ? patch.y_lo_nbr : reshape(patch.y_lo_nbr, nh, nf, nx, nz)
                yhi_n = is_sparse ? patch.y_hi_nbr : reshape(patch.y_hi_nbr, nh, nf, nx, nz)
                jg_lo, jg_hi = first(ry) - 1, last(ry) + 1
                for kz in 1:nz, ix in 1:nx
                    ig = first(rx) + ix - 1
                    kg = first(rz) + kz - 1
                    if _is_active_cf_ghost(cov_arr, ig, jg_lo, kg, dom_f, per, Val(ND))
                        _write_cf_face_trace!(ylo_n, ix, kz, carr, ig, jg_lo, kg, 2, P, nf, c0, nc, nn, rr, mortar, Val(ND), uc, child_vecs)
                    end
                    if _is_active_cf_ghost(cov_arr, ig, jg_hi, kg, dom_f, per, Val(ND))
                        _write_cf_face_trace!(yhi_n, ix, kz, carr, ig, jg_hi, kg, 2, 1, nf, c0, nc, nn, rr, mortar, Val(ND), uc, child_vecs)
                    end
                end
            end

            # Z faces
            if ND == 3
                zlo_n = is_sparse ? patch.z_lo_nbr : reshape(patch.z_lo_nbr, nh, nf, nx, ny)
                zhi_n = is_sparse ? patch.z_hi_nbr : reshape(patch.z_hi_nbr, nh, nf, nx, ny)
                kg_lo, kg_hi = first(rz) - 1, last(rz) + 1
                for jy in 1:ny, ix in 1:nx
                    ig = first(rx) + ix - 1
                    jg = first(ry) + jy - 1
                    if _is_active_cf_ghost(cov_arr, ig, jg, kg_lo, dom_f, per, Val(ND))
                        _write_cf_face_trace!(zlo_n, ix, jy, carr, ig, jg, kg_lo, 3, P, nf, c0, nc, nn, rr, mortar, Val(ND), uc, child_vecs)
                    end
                    if _is_active_cf_ghost(cov_arr, ig, jg, kg_hi, dom_f, per, Val(ND))
                        _write_cf_face_trace!(zhi_n, ix, jy, carr, ig, jg, kg_hi, 3, 1, nf, c0, nc, nn, rr, mortar, Val(ND), uc, child_vecs)
                    end
                end
            end
        end
        c0 += nc
    end
    return nothing
end

@inline function _write_cf_face_trace!(
        nbr::AbstractArray{FT, 4},
        t1::Int,
        t2::Int,
        carr,
        ig::Int,
        jg::Int,
        kg::Int,
        ax::Int,
        side::Int,
        nf::Int,
        c0::Int,
        nc::Int,
        nn::Int,
        rr::NTuple{3, Int},
        mortar::GLLMortar{P},
        ::Val{ND},
        uc::Vector{Float64},
        child_vecs::Vector{Vector{Float64}},
    ) where {FT, ND, P}
    ic = fld(ig, rr[1])
    jc = ND >= 2 ? fld(jg, rr[2]) : jg
    kc = ND == 3 ? fld(kg, rr[3]) : kg
    cx = mod(ig, rr[1])
    cy = ND >= 2 ? mod(jg, rr[2]) : 0
    cz = ND == 3 ? mod(kg, rr[3]) : 0
    cid = 1 + cx + 2 * cy + 4 * cz
    cv = child_vecs[cid]

    @inbounds for h_loc in 1:nc
        off = (h_loc - 1) * nn
        for s in 1:nn
            uc[s] = carr[ic, jc, kc, off + s]
        end
        prolongate_dg_element!(child_vecs, uc, mortar, Val(ND))
        h_abs = c0 + h_loc - 1
        for f in 1:nf
            sp = _face_to_vol_node(ax, side, f, P, Val(ND))
            nbr[h_abs, f, t1, t2] = FT(cv[sp])
        end
    end
    return nothing
end

# ------------------------------------------------------------------------------
# HermiteAMRHierarchy Container, Initialization & Dynamic Regridding
# ------------------------------------------------------------------------------

"""
    HermiteAMRHierarchy{SimT}

Multi-level block-structured AMR container for `LingXiaoHermite`, managing
a level hierarchy of [`HermiteSimulation`](@ref) objects backed by a single shared
`AMReX.JlAmrCoreAllocated` (`grid.amr`), coarse–fine masks, and regrid / subcycling state.
"""
mutable struct HermiteAMRHierarchy{SimT <: HermiteSimulation}
    grid::HermiteGrid
    levels::Vector{SimT}
    covered_masks::Vector{AMReX.JliMultiFabAllocated}
    cf_cov_masks::Vector{AMReX.JlMultiFabAllocated}
    t::Float64
    step::Int
    dt::Float64
end

function _rebuild_amr_masks!(
        covered_masks::Vector{AMReX.JliMultiFabAllocated},
        cf_cov_masks::Vector{AMReX.JlMultiFabAllocated},
        grid::HermiteGrid{ND},
        nlev::Int,
    ) where {ND}
    empty!(covered_masks)
    empty!(cf_cov_masks)
    for clev in 0:(nlev - 2)
        push!(covered_masks, _build_covered_mask(grid.amr, clev))
        push!(cf_cov_masks, _build_fine_cov_mask(grid, clev + 1))
    end
    return nothing
end

"""
    HermiteAMRHierarchy(grid::HermiteGrid{ND}; species, kwargs...)

Build a multi-level `HermiteAMRHierarchy` across all active AMR levels `0:finest_level(grid.amr)`,
forwarding keyword arguments (`wpe_wce`, `cfl`, `stepper`, `maxwell_flux`, `bc_type`, etc.)
to [`HermiteSimulation`](@ref) on each level.
"""
function HermiteAMRHierarchy(
        grid::HermiteGrid{ND};
        species::Vector{HermiteSpecies{FT}},
        kwargs...,
    ) where {ND, FT <: AbstractFloat}
    grid.geoms = cache_level_geometries(grid.amr)
    nlev = Int(AMReX.finest_level(grid.amr)) + 1
    levels = [
        HermiteSimulation(
            HermiteGrid{ND}(grid.amr; P = grid.P, coupling_level = lev - 1, max_grid_size = grid.max_grid_size);
            species = species, kwargs...,
        )
        for lev in 1:nlev
    ]
    covered = AMReX.JliMultiFabAllocated[]
    cf_cov = AMReX.JlMultiFabAllocated[]
    _rebuild_amr_masks!(covered, cf_cov, grid, nlev)
    SimT = eltype(levels)
    hier = HermiteAMRHierarchy{SimT}(grid, levels, covered, cf_cov, 0.0, 0, 0.0)
    hier.dt = compute_amr_cfl_dt(hier)
    return hier
end

"""
    compute_amr_cfl_dt(hier::HermiteAMRHierarchy) -> Float64

Compute the global coarsest CFL time step across all AMR levels (synchronized across MPI).
For subcycled stepping, fine levels take `dt_c / 2` substeps cleanly without violating
level-local stability.
"""
function compute_amr_cfl_dt(hier::HermiteAMRHierarchy)::Float64
    dt_min = Inf
    for sim in hier.levels
        dt_min = min(dt_min, compute_cfl_dt(sim))
    end
    return Float64(AMReX.parallel_reduce_min_real(dt_min))
end

"""
    init_amr_fields!(hier::HermiteAMRHierarchy; Ex=0.0, Ey=0.0, Ez=0.0, Bx=0.0, By=0.0, Bz=0.0)

Evaluate analytic EM initial condition functions across all active AMR levels and
synchronize via exact DG conservative `average_down_em_level!`.
"""
function init_amr_fields!(
        hier::HermiteAMRHierarchy;
        Ex = 0.0, Ey = 0.0, Ez = 0.0,
        Bx = 0.0, By = 0.0, Bz = 0.0,
    )
    nlev = length(hier.levels)
    for sim in hier.levels
        init_fields!(sim; Ex = Ex, Ey = Ey, Ez = Ez, Bx = Bx, By = By, Bz = Bz)
    end
    _sync_amr_down!(hier; glm_B = any(s -> s.glm_ch > 0.0, hier.levels), glm_E = any(s -> s.glm_ce > 0.0, hier.levels))
    for L in 2:nlev
        sim_c, sim_f = hier.levels[L - 1], hier.levels[L]
        mortar = _as_hermite_mortar(sim_f.basis_f64)
        fill_cf_em_ghosts!(
            sim_f.fields, sim_c.fields, sim_f.grid, sim_c.grid,
            hier.cf_cov_masks[L - 1], mortar;
            bc_type = sim_f.bc_type,
            glm_B = sim_f.glm_ch > 0.0, glm_E = sim_f.glm_ce > 0.0,
        )
    end
    return hier
end

"""
    init_amr_maxwellian!(hier::HermiteAMRHierarchy, species_idx::Int;
                         density=1.0, Vx=0.0, Vy=0.0, Vz=0.0, vTx=nothing, vTy=nothing, vTz=nothing)

Initialize species `species_idx` across all active AMR levels and synchronize fine-to-coarse
via exact `average_down_species_level!` and coarse–fine face trace prolongation.
"""
function init_amr_maxwellian!(
        hier::HermiteAMRHierarchy,
        species_idx::Int;
        density = 1.0,
        Vx = 0.0, Vy = 0.0, Vz = 0.0,
        vTx = nothing, vTy = nothing, vTz = nothing,
    )
    nlev = length(hier.levels)
    for sim in hier.levels
        init_maxwellian!(
            sim, species_idx;
            density = density, Vx = Vx, Vy = Vy, Vz = Vz,
            vTx = vTx, vTy = vTy, vTz = vTz,
        )
    end
    for L in nlev:-1:2
        sim_c, sim_f = hier.levels[L - 1], hier.levels[L]
        mortar = _as_hermite_mortar(sim_f.basis_f64)
        average_down_species_level!(
            sim_c.species_states[species_idx], sim_f.species_states[species_idx],
            hier.covered_masks[L - 1], sim_f.grid, sim_c.grid, mortar,
        )
    end
    for L in 2:nlev
        sim_c, sim_f = hier.levels[L - 1], hier.levels[L]
        mortar = _as_hermite_mortar(sim_f.basis_f64)
        fill_cf_species_traces!(
            sim_f.species_states[species_idx], sim_c.species_states[species_idx],
            sim_f.grid, sim_c.grid, hier.cf_cov_masks[L - 1], mortar;
            bc_type = sim_f.bc_type,
        )
    end
    hier.dt = compute_amr_cfl_dt(hier)
    return hier
end

function _sync_amr_down!(hier::HermiteAMRHierarchy; glm_B::Bool = true, glm_E::Bool = true)
    nlev = length(hier.levels)
    for L in nlev:-1:2
        sim_c, sim_f = hier.levels[L - 1], hier.levels[L]
        mortar = _as_hermite_mortar(sim_f.basis_f64)
        mask_c = hier.covered_masks[L - 1]
        average_down_em_level!(sim_c.fields, sim_f.fields, mask_c, sim_f.grid, sim_c.grid, mortar; glm_B = glm_B, glm_E = glm_E)
        for sp_idx in eachindex(sim_c.species_states)
            average_down_species_level!(
                sim_c.species_states[sp_idx], sim_f.species_states[sp_idx],
                mask_c, sim_f.grid, sim_c.grid, mortar,
            )
        end
    end
    return nothing
end

# ------------------------------------------------------------------------------
# Error Tagging Criteria (:current, :curl_B, :hermite_tail, or custom tag_fn)
# ------------------------------------------------------------------------------

function _cell_max_curl_B(
        bx, by, bz, i::Int, j::Int, k::Int,
        D::AbstractMatrix{Float64}, inv_dx::NTuple{3, Float64},
        ::Val{ND}, ::Val{P},
    )::Float64 where {ND, P}
    tx = 2.0 * inv_dx[1]
    ty = ND >= 2 ? 2.0 * inv_dx[2] : 0.0
    tz = ND == 3 ? 2.0 * inv_dx[3] : 0.0
    max_val = 0.0
    @inbounds if ND == 1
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
            cx = dbz_dy
            cy = -dbz_dx
            cz = dby_dx - dbx_dy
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
                dby_dx += fx * by[i, j, k, ix]
                dbz_dx += fx * bz[i, j, k, ix]
                dbx_dy += fy * bx[i, j, k, iy]
                dbz_dy += fy * bz[i, j, k, iy]
                dbx_dz += fz * bx[i, j, k, iz]
                dby_dz += fz * bz[i, j, k, iz]
            end
            cx = dbz_dy - dby_dz
            cy = dbx_dz - dbz_dx
            cz = dby_dx - dbx_dy
            max_val = max(max_val, sqrt(cx * cx + cy * cy + cz * cz))
        end
    end
    return max_val
end

function _tag_level_cells!(
        tags,
        sim::HermiteSimulation{ND, FT, P},
        criterion::Symbol,
        threshold::Float64,
        tag_fn,
        lev::Int,
    ) where {ND, FT, P}
    nn = P^ND
    if criterion === :current
        compute_moments!(sim.fields, sim.species_states, sim.grid)
        AMReX.each_fab(tags) do mfi, vbx, tarr
            jx = AMReX.array4(sim.fields.Jx, mfi)
            jy = AMReX.array4(sim.fields.Jy, mfi)
            jz = AMReX.array4(sim.fields.Jz, mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx
                jm = 0.0
                for s in 1:nn
                    jm = max(jm, sqrt(jx[i, j, k, s]^2 + jy[i, j, k, s]^2 + jz[i, j, k, s]^2))
                end
                if jm >= threshold
                    tarr[i, j, k, 1] = Int8(AMReX.TagSet)
                end
            end
        end
    elseif criterion === :curl_B
        D = sim.basis_f64.D
        inv_dx = AMReX.inv_cell_sizes(sim.grid, lev)
        AMReX.each_fab(tags) do mfi, vbx, tarr
            bx = AMReX.array4(sim.fields.Bx, mfi)
            by = AMReX.array4(sim.fields.By, mfi)
            bz = AMReX.array4(sim.fields.Bz, mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx
                if _cell_max_curl_B(bx, by, bz, i, j, k, D, inv_dx, Val(ND), Val(P)) >= threshold
                    tarr[i, j, k, 1] = Int8(AMReX.TagSet)
                end
            end
        end
    elseif criterion === :hermite_tail
        st = sim.species_states[1]
        AMReX.each_fab(tags) do mfi, vbx, tarr
            gidx = Int(AMReX.grid_index(mfi))
            patch = st.patches[st.patch_map[gidx]]
            rx, ry, rz = AMReX.bounds(vbx)
            ix0, jy0, kz0 = first(rx) - 1, first(ry) - 1, first(rz) - 1
            if st isa SpeciesState
                C = patch.C
                Mx, My, Mz = st.species.M
                deg_max = (Mx - 1) + (My - 1) + (Mz - 1)
                @inbounds for k in rz, j in ry, i in rx
                    ix, jy, kz = i - ix0, j - jy0, k - kz0
                    e_tot = 0.0; e_tail = 0.0
                    for s in 1:nn, p in 1:Mz, m in 1:My, n in 1:Mx
                        val2 = Float64(C[n, m, p, s, ix, jy, kz])^2
                        e_tot += val2
                        if (n - 1) + (m - 1) + (p - 1) >= max(1, deg_max - 1)
                            e_tail += val2
                        end
                    end
                    if e_tot > 0.0 && sqrt(e_tail / e_tot) >= threshold
                        tarr[i, j, k, 1] = Int8(AMReX.TagSet)
                    end
                end
            else
                C = patch.C
                tbl = st.table
                max_d = isempty(tbl.modes) ? 0 : maximum(m -> m[1] + m[2] + m[3], tbl.modes)
                @inbounds for k in rz, j in ry, i in rx
                    ix, jy, kz = i - ix0, j - jy0, k - kz0
                    e_tot = 0.0; e_tail = 0.0
                    for s in 1:nn, h in 1:tbl.n_modes
                        val2 = Float64(C[h, s, ix, jy, kz])^2
                        e_tot += val2
                        m_idx = tbl.modes[h]
                        if m_idx[1] + m_idx[2] + m_idx[3] >= max(1, max_d - 1)
                            e_tail += val2
                        end
                    end
                    if e_tot > 0.0 && sqrt(e_tail / e_tot) >= threshold
                        tarr[i, j, k, 1] = Int8(AMReX.TagSet)
                    end
                end
            end
        end
    elseif criterion === :custom && tag_fn !== nothing
        AMReX.each_fab(tags) do mfi, vbx, tarr
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx
                if tag_fn(lev, sim, mfi, i, j, k)
                    tarr[i, j, k, 1] = Int8(AMReX.TagSet)
                end
            end
        end
    else
        throw(ArgumentError("Unsupported regrid criterion :$criterion (use :current, :curl_B, :hermite_tail, or :custom with tag_fn)"))
    end
    return nothing
end

# Snapshot / restore helpers shared between dynamic regrid and Berger-Colella time interp
function _pack_em_mfs_for_copy(fields::MaxwellFields{ND}; glm_B::Bool = true, glm_E::Bool = true) where {ND}
    return _em_active_mfs(fields; glm_B = glm_B, glm_E = glm_E)
end

"""
    regrid_hermite!(hier::HermiteAMRHierarchy; criterion=:current, threshold=0.1,
                    tag_fn=nothing, refine_boxes=NTuple{6, Float64}[])

Dynamically regrid `hier.grid.amr` using `:current`, `:curl_B`, `:hermite_tail`,
custom `tag_fn(lev, sim, mfi, i, j, k)::Bool`, or explicit `refine_boxes`.
Preserves existing fine-level solutions via MPI-safe `parallel_copy!`, prolongates
newly refined regions from coarse levels via exact DG mortars, rebuilds coarse–fine
masks, and updates `hier.dt`. Supports both refinement and derefinement/coarsening.
"""
function regrid_hermite!(
        hier::HermiteAMRHierarchy{SimT};
        criterion::Symbol = :current,
        threshold::Real = 0.1,
        tag_fn = nothing,
        refine_boxes::AbstractVector{<:NTuple{6, Real}} = NTuple{6, Float64}[],
    ) where {SimT}
    grid = hier.grid
    ND = ndim_spatial(grid)
    amr = grid.amr
    old_nlev = length(hier.levels)
    sim0 = hier.levels[1]
    glm_B = sim0.glm_ch > 0.0
    glm_E = sim0.glm_ce > 0.0
    P = grid.P
    nn = P^ND
    mortar = _as_hermite_mortar(sim0.basis_f64)

    # 1. Snapshot existing fine levels (levels[2:end]) before AMReX mutates BoxArrays
    old_ba_dm = Vector{Tuple{AMReX.JlBoxArray, AMReX.JlDistributionMapping}}(undef, max(0, old_nlev - 1))
    old_em_snaps = Vector{Any}(undef, max(0, old_nlev - 1))
    old_sp_snaps = Vector{Vector{Any}}(undef, max(0, old_nlev - 1))
    for L in 2:old_nlev
        old_sim = hier.levels[L]
        ba_old = AMReX.box_array(old_sim.grid.amr, Int32(L - 1))
        dm_old = AMReX.dmap(old_sim.grid.amr, Int32(L - 1))
        old_ba_dm[L - 1] = (ba_old, dm_old)

        # Copy EM fields onto standalone MultiFabs sharing old (ba, dm)
        mfs_src = _pack_em_mfs_for_copy(old_sim.fields; glm_B = glm_B, glm_E = glm_E)
        mfs_copy = ntuple(k -> begin
            m = AMReX.MultiFab(ba_old, dm_old, nn, 0)
            AMReX.parallel_copy!(m, mfs_src[k], AMReX.geometry(amr, Int32(L - 1)); scomp = 0, dcomp = 0, ncomp = nn, snghost = 0, dnghost = 0)
            m
        end, length(mfs_src))
        old_em_snaps[L - 1] = mfs_copy

        # Snapshot per-species patch arrays + patch_map on old BoxArray/dmap
        old_sp_snaps[L - 1] = [
            (
                patches = [(grid_idx = p.grid_idx, rx = p.rx, ry = p.ry, rz = p.rz, C = copy(p.C)) for p in st.patches],
                patch_map = copy(st.patch_map),
                species = st.species,
            )
            for st in old_sim.species_states
        ]
    end

    # 2. Configure error tagging + regrid AMReX AmrCore cleanly
    AMReX.clear_tag_masks!(amr)
    AMReX.clear_refine_boxes!(amr)
    if !isempty(refine_boxes)
        for lev in 0:(grid.max_level - 1), b in refine_boxes
            AMReX.add_tag_box!(amr, b[1], b[2], b[3], b[4], b[5], b[6]; lev = lev)
        end
    end

    thresh_f = Float64(threshold)
    use_fn = tag_fn !== nothing ? :custom : criterion
    used_gpu_masks = false
    if grid.is_gpu && isempty(refine_boxes)
        masks = AMReX.JliMultiFabAllocated[]
        for lev in 0:(min(old_nlev, grid.max_level) - 1)
            sim_L = hier.levels[lev + 1]
            push!(masks, _gpu_build_amr_tag_mask!(sim_L.grid, sim_L, use_fn, thresh_f, tag_fn, lev))
        end
        AMReX.on_error_est!(nothing, amr)
        AMReX.clear_tag_masks!(amr)
        for lev in 0:(length(masks) - 1)
            AMReX.set_tag_mask!(amr, Int32(lev), masks[lev + 1])
        end
        used_gpu_masks = true
    else
        AMReX.on_error_est!(amr) do lev, tags, _
            L = Int(lev) + 1
            if L <= length(hier.levels) && isempty(refine_boxes)
                _tag_level_cells!(tags, hier.levels[L], use_fn, thresh_f, tag_fn, Int(lev))
            end
        end
    end

    try
        AMReX.regrid_levels!(amr, 0, hier.t)
    finally
        if used_gpu_masks
            AMReX.clear_tag_masks!(amr)
        else
            AMReX.on_error_est!(nothing, amr)
        end
    end

    # 3. Refresh geometries & rebuild level simulations `levels[2:new_nlev]`
    grid.geoms = cache_level_geometries(amr)
    new_nlev = Int(AMReX.finest_level(amr)) + 1

    # Sync level-0 grid metadata cleanly without reallocating level-0 state
    grid.n_cells = (
        length(grid.dom_bounds[1]),
        length(grid.dom_bounds[2]),
        length(grid.dom_bounds[3]),
    )
    sim0.grid.geoms = grid.geoms

    if new_nlev < old_nlev
        resize!(hier.levels, new_nlev)
    end

    species_vec = HermiteSpecies{eltype(sim0.basis.ξ)}[st.species for st in sim0.species_states]
    for L in 2:new_nlev
        lev = L - 1
        new_grid_L = HermiteGrid{ND}(amr; P = grid.P, coupling_level = lev, max_grid_size = grid.max_grid_size)
        new_sim_L = HermiteSimulation(
            new_grid_L;
            species = species_vec,
            wpe_wce = sim0.wpe_wce,
            cfl = sim0.cfl,
            stepper = sim0.stepper,
            maxwell_flux = sim0.maxwell_flux,
            bc_type = sim0.bc_type,
            adaptive_dt = sim0.adaptive_dt,
            rtol = sim0.rtol,
            atol = sim0.atol,
            glm_ch = sim0.glm_ch,
            glm_cr = sim0.glm_cr,
            glm_ce = sim0.glm_ce,
            glm_ce_cr = sim0.glm_ce_cr,
            chunk_h = sim0.chunk_h,
            units = sim0.units,
        )
        new_sim_L.t = sim0.t
        new_sim_L.step = sim0.step

        if L <= length(hier.levels)
            hier.levels[L] = new_sim_L
        else
            push!(hier.levels, new_sim_L)
        end

        # Prolongate from coarse level L - 1
        sim_c = hier.levels[L - 1]
        prolongate_em_level!(
            new_sim_L.fields, sim_c.fields, new_sim_L.grid, sim_c.grid, mortar;
            glm_B = glm_B, glm_E = glm_E,
        )
        for sp_idx in eachindex(species_vec)
            prolongate_species_level!(
                new_sim_L.species_states[sp_idx], sim_c.species_states[sp_idx],
                new_sim_L.grid, sim_c.grid, mortar,
            )
        end

        # Preserve old fine values on overlapping boxes via MPI-safe parallel_copy!
        if L <= old_nlev
            geom_L = AMReX.geometry(amr, Int32(lev))
            ba_old, dm_old = old_ba_dm[L - 1]
            ba_new = AMReX.box_array(amr, Int32(lev))
            dm_new = AMReX.dmap(amr, Int32(lev))

            mfs_dst = _pack_em_mfs_for_copy(new_sim_L.fields; glm_B = glm_B, glm_E = glm_E)
            mfs_old = old_em_snaps[L - 1]
            for k in eachindex(mfs_dst)
                AMReX.parallel_copy!(mfs_dst[k], mfs_old[k], geom_L; scomp = 0, dcomp = 0, ncomp = nn, snghost = 0, dnghost = 0)
            end

            for (sp_idx, st_new) in enumerate(new_sim_L.species_states)
                snap = old_sp_snaps[L - 1][sp_idx]
                nh = n_hermite(snap.species)
                ch = min(nh, st_new.chunk_h)
                mf_old = AMReX.MultiFab(ba_old, dm_old, ch * nn, 0)
                mf_new = AMReX.MultiFab(ba_new, dm_new, ch * nn, 0)

                # Pack prolongation result as base so non-overlapping cells keep prolongated data
                c0 = 1
                while c0 <= nh
                    nc = min(ch, nh - c0 + 1)
                    if grid.is_gpu
                        _gpu_pack_species_chunk!(new_grid_L, mf_new, st_new, c0, nc, nn)
                        _gpu_pack_species_snap_chunk!(new_grid_L, mf_old, snap.patches, snap.patch_map, nh, c0, nc, nn)
                        AMReX.parallel_copy!(mf_new, mf_old, geom_L; scomp = 0, dcomp = 0, ncomp = nc * nn, snghost = 0, dnghost = 0)
                        _gpu_unpack_species_chunk!(new_grid_L, st_new, mf_new, c0, nc, nn, nothing)
                    else
                        _pack_species_chunk!(mf_new, st_new, c0, nc, nn)
                        AMReX.each_fab(mf_old) do mfi, vbx, dst
                            gidx = Int(AMReX.grid_index(mfi))
                            p_old = snap.patches[snap.patch_map[gidx]]
                            Cflat = reshape(p_old.C, nh, nn, length(p_old.rx), length(p_old.ry), length(p_old.rz))
                            rx, ry, rz = AMReX.bounds(vbx)
                            ix0, jy0, kz0 = first(p_old.rx) - 1, first(p_old.ry) - 1, first(p_old.rz) - 1
                            @inbounds for kc in rz, jc in ry, ic in rx
                                ix, jy, kz = ic - ix0, jc - jy0, kc - kz0
                                for s in 1:nn, h_loc in 1:nc
                                    dst[ic, jc, kc, (h_loc - 1) * nn + s] = Float64(Cflat[c0 + h_loc - 1, s, ix, jy, kz])
                                end
                            end
                        end
                        AMReX.parallel_copy!(mf_new, mf_old, geom_L; scomp = 0, dcomp = 0, ncomp = nc * nn, snghost = 0, dnghost = 0)
                        _unpack_species_chunk!(st_new, mf_new, c0, nc, nn)
                    end
                    c0 += nc
                end
            end
        end
    end

    # 4. Rebuild masks & refresh ghosts/CFL
    _rebuild_amr_masks!(hier.covered_masks, hier.cf_cov_masks, grid, new_nlev)
    _sync_amr_down!(hier; glm_B = glm_B, glm_E = glm_E)
    for L in 2:new_nlev
        sim_c, sim_f = hier.levels[L - 1], hier.levels[L]
        fill_cf_em_ghosts!(
            sim_f.fields, sim_c.fields, sim_f.grid, sim_c.grid,
            hier.cf_cov_masks[L - 1], mortar;
            bc_type = sim_f.bc_type, glm_B = glm_B, glm_E = glm_E,
        )
        for sp_idx in eachindex(sim_f.species_states)
            fill_cf_species_traces!(
                sim_f.species_states[sp_idx], sim_c.species_states[sp_idx],
                sim_f.grid, sim_c.grid, hier.cf_cov_masks[L - 1], mortar;
                bc_type = sim_f.bc_type,
            )
        end
    end
    hier.dt = compute_amr_cfl_dt(hier)
    return hier
end

# ------------------------------------------------------------------------------
# Multi-Level Recursive Stepping (Synchronous or Berger–Colella Subcycling)
# ------------------------------------------------------------------------------

function _snapshot_level_state(sim::HermiteSimulation{ND, FT}; glm_B::Bool = true, glm_E::Bool = true) where {ND, FT}
    ba = AMReX.box_array(sim.grid.amr, Int32(sim.grid.coupling_level))
    dm = AMReX.dmap(sim.grid.amr, Int32(sim.grid.coupling_level))
    geom = AMReX.geometry(sim.grid.amr, Int32(sim.grid.coupling_level))
    nn = sim.grid.P^ND
    mfs_src = _pack_em_mfs_for_copy(sim.fields; glm_B = glm_B, glm_E = glm_E)
    em_snap = ntuple(k -> begin
        m = AMReX.MultiFab(ba, dm, nn, 0)
        AMReX.parallel_copy!(m, mfs_src[k], geom; scomp = 0, dcomp = 0, ncomp = nn, snghost = 0, dnghost = 0)
        m
    end, length(mfs_src))
    sp_snap = [[copy(p.C) for p in st.patches] for st in sim.species_states]
    return (em = em_snap, sp = sp_snap)
end

function _blend_coarse_for_cf!(
        buf_fields::MaxwellFields{ND},
        buf_states::Vector{SS},
        old_snap,
        new_sim::HermiteSimulation{ND, FT},
        θ::Float64;
        glm_B::Bool = true,
        glm_E::Bool = true,
    ) where {ND, FT, SS}
    if new_sim.grid.is_gpu
        _gpu_blend_coarse_for_cf!(new_sim.grid, buf_fields, buf_states, old_snap, new_sim, θ, glm_B, glm_E)
        return nothing
    end
    nn = new_sim.grid.P^ND
    w0 = 1.0 - θ
    w1 = θ
    mfs_buf = _pack_em_mfs_for_copy(buf_fields; glm_B = glm_B, glm_E = glm_E)
    mfs_new = _pack_em_mfs_for_copy(new_sim.fields; glm_B = glm_B, glm_E = glm_E)
    for k in eachindex(mfs_buf)
        AMReX.each_fab(mfs_buf[k]) do mfi, vbx, dst
            s0 = AMReX.array4(old_snap.em[k], mfi)
            s1 = AMReX.array4(mfs_new[k], mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for kz in rz, jy in ry, ix in rx, s in 1:nn
                dst[ix, jy, kz, s] = w0 * s0[ix, jy, kz, s] + w1 * s1[ix, jy, kz, s]
            end
        end
    end
    for (sp_idx, st_buf) in enumerate(buf_states)
        st_new = new_sim.species_states[sp_idx]
        old_sp = old_snap.sp[sp_idx]
        w0_f, w1_f = FT(w0), FT(w1)
        for p_idx in eachindex(st_buf.patches)
            Cd = st_buf.patches[p_idx].C
            C0 = old_sp[p_idx]
            C1 = st_new.patches[p_idx].C
            @inbounds @simd for idx in eachindex(Cd)
                Cd[idx] = w0_f * C0[idx] + w1_f * C1[idx]
            end
        end
    end
    return nothing
end

function _step_amr_level!(
        hier::HermiteAMRHierarchy{SimT},
        lev::Int,
        dt_lev::Float64,
        parent_fields::Union{Nothing, MaxwellFields},
        parent_states::Union{Nothing, AbstractVector},
        parent_grid::Union{Nothing, HermiteGrid};
        subcycle::Bool = true,
    ) where {SimT}
    sim = hier.levels[lev]
    ND = ndim_spatial(sim.grid)
    nlev = length(hier.levels)
    glm_B = sim.glm_ch > 0.0
    glm_E = sim.glm_ce > 0.0
    mortar = _as_hermite_mortar(sim.basis_f64)

    # Set C-F boundary callbacks reading from parent_fields / parent_states when lev > 1
    if lev > 1
        cov_f = hier.cf_cov_masks[lev - 1]
        em_cb = (flds, gf) -> fill_cf_em_ghosts!(
            flds, parent_fields, gf, parent_grid, cov_f, mortar;
            bc_type = sim.bc_type, glm_B = glm_B, glm_E = glm_E,
        )
        sp_cb = (st, gf) -> begin
            sp_idx = findfirst(x -> x === st, sim.species_states)
            st_p = parent_states[sp_idx === nothing ? 1 : sp_idx]
            fill_cf_species_traces!(
                st, st_p, gf, parent_grid, cov_f, mortar;
                bc_type = sim.bc_type, fill_internal = false,
            )
        end
    else
        em_cb = nothing
        sp_cb = nothing
    end

    if lev == nlev
        step!(sim; dt = dt_lev, ext_em_bc_cb = em_cb, ext_trace_bc_cb = sp_cb)
        return nothing
    end

    # Snapshot coarse state at t^n before stepping coarse level so fine substeps interpolate C-F BCs
    old_snap = _snapshot_level_state(sim; glm_B = glm_B, glm_E = glm_E)
    buf_fields = MaxwellFields(sim.grid)
    buf_states = [_make_species_state(sim.grid, st.species; chunk_h = sim.chunk_h) for st in sim.species_states]

    step!(sim; dt = dt_lev, ext_em_bc_cb = em_cb, ext_trace_bc_cb = sp_cb)

    n_sub = subcycle ? 2 : 1
    dt_fine = dt_lev / n_sub
    for s in 1:n_sub
        θ = (s - 0.5) / n_sub
        _blend_coarse_for_cf!(buf_fields, buf_states, old_snap, sim, θ; glm_B = glm_B, glm_E = glm_E)
        _step_amr_level!(
            hier, lev + 1, dt_fine,
            buf_fields, buf_states, sim.grid;
            subcycle = subcycle,
        )
    end

    # Average down fine solution onto covered coarse cells
    sim_f = hier.levels[lev + 1]
    mask_c = hier.covered_masks[lev]
    average_down_em_level!(sim.fields, sim_f.fields, mask_c, sim_f.grid, sim.grid, mortar; glm_B = glm_B, glm_E = glm_E)
    for sp_idx in eachindex(sim.species_states)
        average_down_species_level!(
            sim.species_states[sp_idx], sim_f.species_states[sp_idx],
            mask_c, sim_f.grid, sim.grid, mortar,
        )
    end
    return nothing
end

"""
    step_amr!(hier::HermiteAMRHierarchy; dt=nothing, subcycle=true) -> Float64

Advance the multi-level AMR hierarchy by `dt` (defaults to `hier.dt` or `compute_amr_cfl_dt(hier)`).
When `subcycle == true`, each finer level advances with `2` substeps of `dt / 2` using
midpoint linear-in-time coarse–fine interpolation, then averages down onto covered coarse cells.
"""
function step_amr!(
        hier::HermiteAMRHierarchy;
        dt::Union{Nothing, Real} = nothing,
        subcycle::Bool = true,
    )::Float64
    dt_use = if dt !== nothing
        Float64(dt)
    elseif hier.dt > 0.0
        hier.dt
    else
        compute_amr_cfl_dt(hier)
    end
    # Ensure coarse-level dt stability matches subcycling if needed:
    # if dt_use is already computed from coarsest or finest, subcycling runs at dt_use on lev 1 and dt_use / 2^(lev-1) on lev
    if hier.grid.is_gpu
        _with_gpu_stream(hier.grid; sync_on_exit = true) do
            _step_amr_level!(hier, 1, dt_use, nothing, nothing, nothing; subcycle = subcycle)
        end
    else
        _step_amr_level!(hier, 1, dt_use, nothing, nothing, nothing; subcycle = subcycle)
    end
    hier.t = hier.levels[1].t
    hier.step += 1
    hier.dt = dt_use
    return dt_use
end

# ------------------------------------------------------------------------------
# Composite Multi-Level Diagnostics
# ------------------------------------------------------------------------------

"""
    compute_amr_diagnostics(hier::HermiteAMRHierarchy) -> SimulationDiagnostics

Compute exact MPI-reduced composite diagnostics over uncovered cells on coarse levels
(`0:finest_level - 1`) and all cells on the finest level.
"""
function compute_amr_diagnostics(hier::HermiteAMRHierarchy)::SimulationDiagnostics
    nlev = length(hier.levels)
    sim0 = hier.levels[1]
    if sim0.grid.is_gpu
        return _gpu_compute_amr_diagnostics(sim0.grid, hier)
    end
    ND = ndim_spatial(sim0.grid)
    P = sim0.grid.P
    nn = P^ND
    w_sp = spatial_node_weights(sim0.basis_f64, Val(ND))
    Ω = sim0.wpe_wce
    inv_Ω2 = 1.0 / (Ω * Ω)
    inv_sqrt2 = inv(sqrt(2.0))
    sqrt2 = sqrt(2.0)

    ns = length(sim0.species_states)
    part_nums = zeros(Float64, ns)
    kin_es = zeros(Float64, ns)
    loc_px = 0.0; loc_py = 0.0; loc_pz = 0.0
    loc_ee = 0.0; loc_me = 0.0
    loc_pemx = 0.0; loc_pemy = 0.0; loc_pemz = 0.0
    loc_divB2 = 0.0; loc_gauss2 = 0.0
    D = sim0.basis_f64.D

    for L in 1:nlev
        sim = hier.levels[L]
        mask = L < nlev ? hier.covered_masks[L] : nothing
        dx = AMReX.cell_sizes(sim.grid, sim.grid.coupling_level)
        inv_dx = AMReX.inv_cell_sizes(sim.grid, sim.grid.coupling_level)
        vol_x = prod(d -> dx[d] * 0.5, 1:ND)

        # Species moments over active (uncovered) cells on level L
        for (si, st) in enumerate(sim.species_states)
            sp = st.species
            Mx, My, Mz = sp.M
            ms = Float64(sp.m)
            αx, αy, αz = Float64(sp.alpha[1]), Float64(sp.alpha[2]), Float64(sp.alpha[3])
            ux, uy, uz = Float64(sp.u[1]), Float64(sp.u[2]), Float64(sp.u[3])
            αvol = αx * αy * αz
            loc_N = 0.0
            loc_K = 0.0

            AMReX.each_fab(sim.fields.Ex) do mfi, vbx, _
                gidx = Int(AMReX.grid_index(mfi))
                patch = st.patches[st.patch_map[gidx]]
                marr = mask !== nothing ? AMReX.iarray4(mask, mfi) : nothing
                rx, ry, rz = AMReX.bounds(vbx)
                ix0, jy0, kz0 = first(rx) - 1, first(ry) - 1, first(rz) - 1
                C = patch.C
                if st isa SpeciesState
                    @inbounds for k in rz, j in ry, i in rx
                        (marr !== nothing && marr[i, j, k, 1] != 0) && continue
                        ix, jy, kz = i - ix0, j - jy0, k - kz0
                        for s in 1:nn
                            ws = w_sp[s] * vol_x * αvol
                            c000 = Float64(C[1, 1, 1, s, ix, jy, kz])
                            c100 = Mx >= 2 ? Float64(C[2, 1, 1, s, ix, jy, kz]) : 0.0
                            c010 = My >= 2 ? Float64(C[1, 2, 1, s, ix, jy, kz]) : 0.0
                            c001 = Mz >= 2 ? Float64(C[1, 1, 2, s, ix, jy, kz]) : 0.0
                            c200 = Mx >= 3 ? Float64(C[3, 1, 1, s, ix, jy, kz]) : 0.0
                            c020 = My >= 3 ? Float64(C[1, 3, 1, s, ix, jy, kz]) : 0.0
                            c002 = Mz >= 3 ? Float64(C[1, 1, 3, s, ix, jy, kz]) : 0.0
                            loc_N += ws * c000
                            loc_px += ms * ws * (ux * c000 + αx * inv_sqrt2 * c100)
                            loc_py += ms * ws * (uy * c000 + αy * inv_sqrt2 * c010)
                            loc_pz += ms * ws * (uz * c000 + αz * inv_sqrt2 * c001)
                            v2_x = (ux^2 + 0.5 * αx^2) * c000 + sqrt2 * ux * αx * c100 + αx^2 * inv_sqrt2 * c200
                            v2_y = (uy^2 + 0.5 * αy^2) * c000 + sqrt2 * uy * αy * c010 + αy^2 * inv_sqrt2 * c020
                            v2_z = (uz^2 + 0.5 * αz^2) * c000 + sqrt2 * uz * αz * c001 + αz^2 * inv_sqrt2 * c002
                            loc_K += 0.5 * ms * ws * (v2_x + v2_y + v2_z)
                        end
                    end
                else
                    tbl = st.table
                    i000, i100, i010, i001 = tbl.idx_000, tbl.idx_100, tbl.idx_010, tbl.idx_001
                    i200, i020, i002 = tbl.idx_200, tbl.idx_020, tbl.idx_002
                    @inbounds for k in rz, j in ry, i in rx
                        (marr !== nothing && marr[i, j, k, 1] != 0) && continue
                        ix, jy, kz = i - ix0, j - jy0, k - kz0
                        for s in 1:nn
                            ws = w_sp[s] * vol_x * αvol
                            c000 = i000 > 0 ? Float64(C[i000, s, ix, jy, kz]) : 0.0
                            c100 = i100 > 0 ? Float64(C[i100, s, ix, jy, kz]) : 0.0
                            c010 = i010 > 0 ? Float64(C[i010, s, ix, jy, kz]) : 0.0
                            c001 = i001 > 0 ? Float64(C[i001, s, ix, jy, kz]) : 0.0
                            c200 = i200 > 0 ? Float64(C[i200, s, ix, jy, kz]) : 0.0
                            c020 = i020 > 0 ? Float64(C[i020, s, ix, jy, kz]) : 0.0
                            c002 = i002 > 0 ? Float64(C[i002, s, ix, jy, kz]) : 0.0
                            loc_N += ws * c000
                            loc_px += ms * ws * (ux * c000 + αx * inv_sqrt2 * c100)
                            loc_py += ms * ws * (uy * c000 + αy * inv_sqrt2 * c010)
                            loc_pz += ms * ws * (uz * c000 + αz * inv_sqrt2 * c001)
                            v2_x = (ux^2 + 0.5 * αx^2) * c000 + sqrt2 * ux * αx * c100 + αx^2 * inv_sqrt2 * c200
                            v2_y = (uy^2 + 0.5 * αy^2) * c000 + sqrt2 * uy * αy * c010 + αy^2 * inv_sqrt2 * c020
                            v2_z = (uz^2 + 0.5 * αz^2) * c000 + sqrt2 * uz * αz * c001 + αz^2 * inv_sqrt2 * c002
                            loc_K += 0.5 * ms * ws * (v2_x + v2_y + v2_z)
                        end
                    end
                end
            end
            part_nums[si] += loc_N
            kin_es[si] += loc_K
        end

        compute_moments!(sim.fields, sim.species_states, sim.grid)
        AMReX.each_fab(sim.fields.Ex) do mfi, vbx, ex
            ey = AMReX.array4(sim.fields.Ey, mfi)
            ez = AMReX.array4(sim.fields.Ez, mfi)
            bx = AMReX.array4(sim.fields.Bx, mfi)
            by = AMReX.array4(sim.fields.By, mfi)
            bz = AMReX.array4(sim.fields.Bz, mfi)
            rho = AMReX.array4(sim.fields.rho, mfi)
            marr = mask !== nothing ? AMReX.iarray4(mask, mfi) : nothing
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx
                (marr !== nothing && marr[i, j, k, 1] != 0) && continue
                for s in 1:nn
                    wt = w_sp[s] * vol_x
                    Exv, Eyv, Ezv = ex[i, j, k, s], ey[i, j, k, s], ez[i, j, k, s]
                    Bxv, Byv, Bzv = bx[i, j, k, s], by[i, j, k, s], bz[i, j, k, s]
                    loc_ee += 0.5 * inv_Ω2 * wt * (Exv^2 + Eyv^2 + Ezv^2)
                    loc_me += 0.5 * inv_Ω2 * wt * (Bxv^2 + Byv^2 + Bzv^2)
                    loc_pemx += inv_Ω2 * wt * (Eyv * Bzv - Ezv * Byv)
                    loc_pemy += inv_Ω2 * wt * (Ezv * Bxv - Exv * Bzv)
                    loc_pemz += inv_Ω2 * wt * (Exv * Byv - Eyv * Bxv)
                end
                if P >= 2
                    for s in 1:nn
                        wt = w_sp[s] * vol_x
                        dEx, dBx = 0.0, 0.0
                        if ND == 1
                            for g in 1:P
                                fac = 2.0 * inv_dx[1] * D[s, g]
                                dEx += fac * ex[i, j, k, g]
                                dBx += fac * bx[i, j, k, g]
                            end
                        elseif ND == 2
                            ax = (s - 1) % P + 1
                            ay = (s - 1) ÷ P + 1
                            for g in 1:P
                                fx = 2.0 * inv_dx[1] * D[ax, g]
                                fy = 2.0 * inv_dx[2] * D[ay, g]
                                idx_x = node_index_2d(g, ay, P)
                                idx_y = node_index_2d(ax, g, P)
                                dEx += fx * ex[i, j, k, idx_x] + fy * ey[i, j, k, idx_y]
                                dBx += fx * bx[i, j, k, idx_x] + fy * by[i, j, k, idx_y]
                            end
                        else
                            ax = (s - 1) % P + 1
                            t_yz = (s - 1) ÷ P
                            ay = t_yz % P + 1
                            az = t_yz ÷ P + 1
                            for g in 1:P
                                fx = 2.0 * inv_dx[1] * D[ax, g]
                                fy = 2.0 * inv_dx[2] * D[ay, g]
                                fz = 2.0 * inv_dx[3] * D[az, g]
                                idx_x = node_index_3d(g, ay, az, P)
                                idx_y = node_index_3d(ax, g, az, P)
                                idx_z = node_index_3d(ax, ay, g, P)
                                dEx += fx * ex[i, j, k, idx_x] + fy * ey[i, j, k, idx_y] + fz * ez[i, j, k, idx_z]
                                dBx += fx * bx[i, j, k, idx_x] + fy * by[i, j, k, idx_y] + fz * bz[i, j, k, idx_z]
                            end
                        end
                        loc_divB2 += wt * dBx^2
                        loc_gauss2 += wt * (dEx - Ω * Ω * rho[i, j, k, s])^2
                    end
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

    return SimulationDiagnostics(
        hier.t, hier.step, part_nums,
        (px_g, py_g, pz_g), (pemx_g, pemy_g, pemz_g),
        kin_es, ee_g, me_g, tot_e, divB_l2, gauss_err_l2,
    )
end
