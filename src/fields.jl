# ==============================================================================
# AMReX MultiFab-Backed DG Electromagnetic Fields & Macroscopic Moments
# ==============================================================================

"""
    MaxwellFields{ND}

Electromagnetic fields (`Ex, Ey, Ez, Bx, By, Bz`), macroscopic moments
(`Jx, Jy, Jz, rho`), and RK scratch buffers stored in AMReX `MultiFab`s
(`ncomp = P^ND`, `nghost = 1` for E/B, `nghost = 0` for J/rho/RHS).
"""
struct MaxwellFields{ND}
    P::Int
    n_nodes::Int
    Ex::AMReX.JlMultiFabAllocated
    Ey::AMReX.JlMultiFabAllocated
    Ez::AMReX.JlMultiFabAllocated
    Bx::AMReX.JlMultiFabAllocated
    By::AMReX.JlMultiFabAllocated
    Bz::AMReX.JlMultiFabAllocated
    psi_B::AMReX.JlMultiFabAllocated
    phi_E::AMReX.JlMultiFabAllocated
    Jx::AMReX.JlMultiFabAllocated
    Jy::AMReX.JlMultiFabAllocated
    Jz::AMReX.JlMultiFabAllocated
    rho::AMReX.JlMultiFabAllocated
    # RK base-state and RHS buffers
    Ex0::AMReX.JlMultiFabAllocated
    Ey0::AMReX.JlMultiFabAllocated
    Ez0::AMReX.JlMultiFabAllocated
    Bx0::AMReX.JlMultiFabAllocated
    By0::AMReX.JlMultiFabAllocated
    Bz0::AMReX.JlMultiFabAllocated
    psi_B0::AMReX.JlMultiFabAllocated
    phi_E0::AMReX.JlMultiFabAllocated
    rhs_Ex::AMReX.JlMultiFabAllocated
    rhs_Ey::AMReX.JlMultiFabAllocated
    rhs_Ez::AMReX.JlMultiFabAllocated
    rhs_Bx::AMReX.JlMultiFabAllocated
    rhs_By::AMReX.JlMultiFabAllocated
    rhs_Bz::AMReX.JlMultiFabAllocated
    rhs_psi_B::AMReX.JlMultiFabAllocated
    rhs_phi_E::AMReX.JlMultiFabAllocated
end

function _alloc_em_mf(grid::HermiteGrid, ncomp::Int, nghost::Int; init_val::Float64 = 0.0)
    ba = AMReX.box_array(grid, grid.coupling_level)
    dm = AMReX.dist_map(grid, grid.coupling_level)
    mf = AMReX.MultiFab(ba, dm, ncomp, nghost)
    AMReX.set_val!(mf, init_val)
    return mf
end

function MaxwellFields(grid::HermiteGrid{ND}) where {ND}
    P = grid.P
    nn = P^ND
    return MaxwellFields{ND}(
        P, nn,
        _alloc_em_mf(grid, nn, 1),
        _alloc_em_mf(grid, nn, 1),
        _alloc_em_mf(grid, nn, 1),
        _alloc_em_mf(grid, nn, 1),
        _alloc_em_mf(grid, nn, 1),
        _alloc_em_mf(grid, nn, 1),
        _alloc_em_mf(grid, nn, 1),
        _alloc_em_mf(grid, nn, 1),
        _alloc_em_mf(grid, nn, 0),
        _alloc_em_mf(grid, nn, 0),
        _alloc_em_mf(grid, nn, 0),
        _alloc_em_mf(grid, nn, 0),
        _alloc_em_mf(grid, nn, 0),
        _alloc_em_mf(grid, nn, 0),
        _alloc_em_mf(grid, nn, 0),
        _alloc_em_mf(grid, nn, 0),
        _alloc_em_mf(grid, nn, 0),
        _alloc_em_mf(grid, nn, 0),
        _alloc_em_mf(grid, nn, 0),
        _alloc_em_mf(grid, nn, 0),
        _alloc_em_mf(grid, nn, 0),
        _alloc_em_mf(grid, nn, 0),
        _alloc_em_mf(grid, nn, 0),
        _alloc_em_mf(grid, nn, 0),
        _alloc_em_mf(grid, nn, 0),
        _alloc_em_mf(grid, nn, 0),
        _alloc_em_mf(grid, nn, 0),
        _alloc_em_mf(grid, nn, 0),
    )
end

@inline function _fill_em_face_ghost_x!(arr, ig::Int, ii::Int, j::Int, k::Int, P::Int, ::Val{ND}, is_lo::Bool, sign_bc::Float64) where {ND}
    ax_src = is_lo ? 1 : P
    ax_dst = is_lo ? P : 1
    if ND == 1
        @inbounds arr[ig, j, k, ax_dst] = sign_bc * arr[ii, j, k, ax_src]
    elseif ND == 2
        @inbounds for ay in 1:P
            arr[ig, j, k, node_index_2d(ax_dst, ay, P)] = sign_bc * arr[ii, j, k, node_index_2d(ax_src, ay, P)]
        end
    else
        @inbounds for az in 1:P, ay in 1:P
            arr[ig, j, k, node_index_3d(ax_dst, ay, az, P)] = sign_bc * arr[ii, j, k, node_index_3d(ax_src, ay, az, P)]
        end
    end
    return nothing
end

@inline function _fill_em_face_ghost_y!(arr, i::Int, jg::Int, ji::Int, k::Int, P::Int, ::Val{ND}, is_lo::Bool, sign_bc::Float64) where {ND}
    ay_src = is_lo ? 1 : P
    ay_dst = is_lo ? P : 1
    if ND == 2
        @inbounds for ax in 1:P
            arr[i, jg, k, node_index_2d(ax, ay_dst, P)] = sign_bc * arr[i, ji, k, node_index_2d(ax, ay_src, P)]
        end
    else
        @inbounds for az in 1:P, ax in 1:P
            arr[i, jg, k, node_index_3d(ax, ay_dst, az, P)] = sign_bc * arr[i, ji, k, node_index_3d(ax, ay_src, az, P)]
        end
    end
    return nothing
end

@inline function _fill_em_face_ghost_z!(arr, i::Int, j::Int, kg::Int, ki::Int, P::Int, is_lo::Bool, sign_bc::Float64)
    az_src = is_lo ? 1 : P
    az_dst = is_lo ? P : 1
    @inbounds for ay in 1:P, ax in 1:P
        arr[i, j, kg, node_index_3d(ax, ay, az_dst, P)] = sign_bc * arr[i, j, ki, node_index_3d(ax, ay, az_src, P)]
    end
    return nothing
end

function _fill_single_em_ghost!(
        mf::AMReX.JlMultiFab,
        geom::AMReX.JlGeometry,
        dom_bounds::NTuple{3, UnitRange{Int}},
        P::Int,
        ::Val{ND},
        is_periodic::NTuple{3, Bool},
        sign_xyz::NTuple{3, Float64},
    ) where {ND}
    AMReX.fill_boundary!(mf, geom)
    all_per = is_periodic[1] && (ND < 2 || is_periodic[2]) && (ND < 3 || is_periodic[3])
    all_per && return nothing

    drx, dry, drz = dom_bounds
    xlo, xhi = first(drx), last(drx)
    ylo, yhi = first(dry), last(dry)
    zlo, zhi = first(drz), last(drz)

    AMReX.each_fab(mf) do _, vbx, arr
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds begin
            if !is_periodic[1]
                if first(rx) == xlo
                    for k in rz, j in ry
                        _fill_em_face_ghost_x!(arr, xlo - 1, xlo, j, k, P, Val(ND), true, sign_xyz[1])
                    end
                end
                if last(rx) == xhi
                    for k in rz, j in ry
                        _fill_em_face_ghost_x!(arr, xhi + 1, xhi, j, k, P, Val(ND), false, sign_xyz[1])
                    end
                end
            end
            if ND >= 2 && !is_periodic[2]
                if first(ry) == ylo
                    for k in rz, i in rx
                        _fill_em_face_ghost_y!(arr, i, ylo - 1, ylo, k, P, Val(ND), true, sign_xyz[2])
                    end
                end
                if last(ry) == yhi
                    for k in rz, i in rx
                        _fill_em_face_ghost_y!(arr, i, yhi + 1, yhi, k, P, Val(ND), false, sign_xyz[2])
                    end
                end
            end
            if ND == 3 && !is_periodic[3]
                if first(rz) == zlo
                    for j in ry, i in rx
                        _fill_em_face_ghost_z!(arr, i, j, zlo - 1, zlo, P, true, sign_xyz[3])
                    end
                end
                if last(rz) == zhi
                    for j in ry, i in rx
                        _fill_em_face_ghost_z!(arr, i, j, zhi + 1, zhi, P, false, sign_xyz[3])
                    end
                end
            end
        end
    end
    return nothing
end

"""
    fill_em_ghosts!(fields::MaxwellFields{ND}, grid::HermiteGrid{ND}; bc_type=:outflow, ext_em_bc_cb=nothing)

Exchange inter-patch, periodic, and MPI guard cells of `Ex, Ey, Ez, Bx, By, Bz`
via `AMReX.fill_boundary!`, and apply non-periodic domain boundary conditions
(`:outflow`, `:perfect_conductor`, or an external coupling callback `ext_em_bc_cb(fields, grid)`).
"""
function fill_em_ghosts!(
        fields::MaxwellFields{ND},
        grid::HermiteGrid{ND};
        bc_type::Symbol = :outflow,
        ext_em_bc_cb = nothing,
        glm_B::Bool = false,
        glm_E::Bool = false,
    ) where {ND}
    geom = AMReX.geometry(grid, grid.coupling_level)
    if ext_em_bc_cb !== nothing
        ext_em_bc_cb(fields, grid)
        AMReX.fill_boundary!(fields.Ex, geom)
        AMReX.fill_boundary!(fields.Ey, geom)
        AMReX.fill_boundary!(fields.Ez, geom)
        AMReX.fill_boundary!(fields.Bx, geom)
        AMReX.fill_boundary!(fields.By, geom)
        AMReX.fill_boundary!(fields.Bz, geom)
        glm_B && AMReX.fill_boundary!(fields.psi_B, geom)
        glm_E && AMReX.fill_boundary!(fields.phi_E, geom)
        return nothing
    end
    dom_bounds = grid.dom_bounds
    per = grid.is_periodic
    if grid.is_gpu
        AMReX.fill_boundary!(fields.Ex, geom)
        AMReX.fill_boundary!(fields.Ey, geom)
        AMReX.fill_boundary!(fields.Ez, geom)
        AMReX.fill_boundary!(fields.Bx, geom)
        AMReX.fill_boundary!(fields.By, geom)
        AMReX.fill_boundary!(fields.Bz, geom)
        glm_B && AMReX.fill_boundary!(fields.psi_B, geom)
        glm_E && AMReX.fill_boundary!(fields.phi_E, geom)
        all_per = per[1] && (ND < 2 || per[2]) && (ND < 3 || per[3])
        if !all_per
            _gpu_fill_em_domain_ghosts!(grid, fields, bc_type, glm_B, glm_E)
        end
        return nothing
    end
    P = grid.P
    if bc_type === :perfect_conductor || bc_type === :reflect
        # PEC: tangential E odd (-1), normal E even (+1); normal B odd (-1), tangential B even (+1)
        _fill_single_em_ghost!(fields.Ex, geom, dom_bounds, P, Val(ND), per, (1.0, -1.0, -1.0))
        _fill_single_em_ghost!(fields.Ey, geom, dom_bounds, P, Val(ND), per, (-1.0, 1.0, -1.0))
        _fill_single_em_ghost!(fields.Ez, geom, dom_bounds, P, Val(ND), per, (-1.0, -1.0, 1.0))
        _fill_single_em_ghost!(fields.Bx, geom, dom_bounds, P, Val(ND), per, (-1.0, 1.0, 1.0))
        _fill_single_em_ghost!(fields.By, geom, dom_bounds, P, Val(ND), per, (1.0, -1.0, 1.0))
        _fill_single_em_ghost!(fields.Bz, geom, dom_bounds, P, Val(ND), per, (1.0, 1.0, -1.0))
        if glm_B
            _fill_single_em_ghost!(fields.psi_B, geom, dom_bounds, P, Val(ND), per, (-1.0, -1.0, -1.0))
        end
        if glm_E
            _fill_single_em_ghost!(fields.phi_E, geom, dom_bounds, P, Val(ND), per, (-1.0, -1.0, -1.0))
        end
    else
        ones3 = (1.0, 1.0, 1.0)
        _fill_single_em_ghost!(fields.Ex, geom, dom_bounds, P, Val(ND), per, ones3)
        _fill_single_em_ghost!(fields.Ey, geom, dom_bounds, P, Val(ND), per, ones3)
        _fill_single_em_ghost!(fields.Ez, geom, dom_bounds, P, Val(ND), per, ones3)
        _fill_single_em_ghost!(fields.Bx, geom, dom_bounds, P, Val(ND), per, ones3)
        _fill_single_em_ghost!(fields.By, geom, dom_bounds, P, Val(ND), per, ones3)
        _fill_single_em_ghost!(fields.Bz, geom, dom_bounds, P, Val(ND), per, ones3)
        if glm_B
            _fill_single_em_ghost!(fields.psi_B, geom, dom_bounds, P, Val(ND), per, ones3)
        end
        if glm_E
            _fill_single_em_ghost!(fields.phi_E, geom, dom_bounds, P, Val(ND), per, ones3)
        end
    end
    return nothing
end
