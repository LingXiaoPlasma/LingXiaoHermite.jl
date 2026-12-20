# ==============================================================================
# AMReX MultiFab-Backed DG Electromagnetic Fields & Macroscopic Moments
# ==============================================================================

"""
    FaceBoundary(kind = :outflow; E_ext = (0, 0, 0), B_ext = (0, 0, 0),
                 shield_B0 = false, C_in = Vector{Vector{Float64}}())

Per-face physical boundary condition descriptor used inside `BoundaryConfig`.
Supported `kind` values are `:periodic`, `:outflow`, `:perfect_conductor`, `:reflect`,
`:inflow`, `:open`, and `:absorbing`.
"""
struct FaceBoundary
    kind::Symbol
    E_ext::NTuple{3, Float64}
    B_ext::NTuple{3, Float64}
    shield_B0::Bool
    C_in::Vector{Vector{Float64}}
end

function Base.:(==)(a::FaceBoundary, b::FaceBoundary)
    return a.kind === b.kind && a.E_ext == b.E_ext && a.B_ext == b.B_ext &&
        a.shield_B0 == b.shield_B0 && a.C_in == b.C_in
end

function Base.hash(a::FaceBoundary, h::UInt)
    return hash(a.C_in, hash(a.shield_B0, hash(a.B_ext, hash(a.E_ext, hash(a.kind, hash(:FaceBoundary, h))))))
end

function FaceBoundary(
        kind::Symbol = :outflow;
        E_ext = (0.0, 0.0, 0.0),
        B_ext = (0.0, 0.0, 0.0),
        shield_B0::Bool = false,
        C_in::Vector{Vector{Float64}} = Vector{Vector{Float64}}(),
    )
    kind in (:periodic, :outflow, :perfect_conductor, :reflect, :inflow, :open, :absorbing) ||
        throw(ArgumentError("Unsupported FaceBoundary kind :$kind"))
    return FaceBoundary(
        kind,
        (Float64(E_ext[1]), Float64(E_ext[2]), Float64(E_ext[3])),
        (Float64(B_ext[1]), Float64(B_ext[2]), Float64(B_ext[3])),
        shield_B0,
        C_in,
    )
end

"""
    BoundaryConfig{ND}(; x_lo = FaceBoundary(:outflow), x_hi = ...,
                       y_lo = ..., y_hi = ..., z_lo = ..., z_hi = ...)

Per-face boundary condition container holding the six `FaceBoundary`
descriptors `(x_lo, x_hi, y_lo, y_hi, z_lo, z_hi)` for an `ND`-dimensional
`HermiteSimulation`.
"""
mutable struct BoundaryConfig{ND}
    const faces::NTuple{6, FaceBoundary}
end

Base.:(==)(a::BoundaryConfig{ND}, b::BoundaryConfig{ND}) where {ND} = a.faces == b.faces
Base.hash(a::BoundaryConfig{ND}, h::UInt) where {ND} = hash(a.faces, hash(:BoundaryConfig, hash(ND, h)))

function BoundaryConfig{ND}(
        ;
        x_lo::FaceBoundary = FaceBoundary(:outflow),
        x_hi::FaceBoundary = FaceBoundary(:outflow),
        y_lo::FaceBoundary = FaceBoundary(:outflow),
        y_hi::FaceBoundary = FaceBoundary(:outflow),
        z_lo::FaceBoundary = FaceBoundary(:outflow),
        z_hi::FaceBoundary = FaceBoundary(:outflow),
    ) where {ND}
    return BoundaryConfig{ND}((x_lo, x_hi, y_lo, y_hi, z_lo, z_hi))
end

"""
    MaxwellFields{ND}

Electromagnetic fields (`Ex, Ey, Ez, Bx, By, Bz`), macroscopic moments
(`Jx, Jy, Jz, rho`), and RK scratch buffers stored in AMReX `MultiFab`s
(`ncomp = P^ND`, `nghost = 1` for E/B, `nghost = 0` for J/rho/RHS).
"""
mutable struct MaxwellFields{ND}
    const P::Int
    const n_nodes::Int
    const Ex::AMReX.JlMultiFabAllocated
    const Ey::AMReX.JlMultiFabAllocated
    const Ez::AMReX.JlMultiFabAllocated
    const Bx::AMReX.JlMultiFabAllocated
    const By::AMReX.JlMultiFabAllocated
    const Bz::AMReX.JlMultiFabAllocated
    const B0x::AMReX.JlMultiFabAllocated
    const B0y::AMReX.JlMultiFabAllocated
    const B0z::AMReX.JlMultiFabAllocated
    const has_B0::Base.RefValue{Bool}
    const psi_B::AMReX.JlMultiFabAllocated
    const phi_E::AMReX.JlMultiFabAllocated
    const Jx::AMReX.JlMultiFabAllocated
    const Jy::AMReX.JlMultiFabAllocated
    const Jz::AMReX.JlMultiFabAllocated
    const rho::AMReX.JlMultiFabAllocated
    # RK base-state and RHS buffers
    const Ex0::AMReX.JlMultiFabAllocated
    const Ey0::AMReX.JlMultiFabAllocated
    const Ez0::AMReX.JlMultiFabAllocated
    const Bx0::AMReX.JlMultiFabAllocated
    const By0::AMReX.JlMultiFabAllocated
    const Bz0::AMReX.JlMultiFabAllocated
    const psi_B0::AMReX.JlMultiFabAllocated
    const phi_E0::AMReX.JlMultiFabAllocated
    const rhs_Ex::AMReX.JlMultiFabAllocated
    const rhs_Ey::AMReX.JlMultiFabAllocated
    const rhs_Ez::AMReX.JlMultiFabAllocated
    const rhs_Bx::AMReX.JlMultiFabAllocated
    const rhs_By::AMReX.JlMultiFabAllocated
    const rhs_Bz::AMReX.JlMultiFabAllocated
    const rhs_psi_B::AMReX.JlMultiFabAllocated
    const rhs_phi_E::AMReX.JlMultiFabAllocated
    const _glm_buf::Vector{Float64}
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
        _alloc_em_mf(grid, nn, 1),
        Ref(false),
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
        zeros(Float64, 5),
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
    init_background_B!(fields::MaxwellFields{ND}, grid::HermiteGrid{ND}, basis;
                       Bx = 0.0, By = 0.0, Bz = 0.0)
    init_background_B!(fields::MaxwellFields{ND}, grid::HermiteGrid{ND}, B0_fn::Function)

Populate the static background magnetic field `B0 = (B0x, B0y, B0z)` on all valid and
guard GLL nodes, exchange guard cells via `AMReX.fill_boundary!`, and set
`fields.has_B0[] = true` for `B = B0 + B1` field splitting.
"""
function init_background_B!(
        fields::MaxwellFields{ND},
        grid::HermiteGrid{ND},
        basis;
        Bx = 0.0,
        By = 0.0,
        Bz = 0.0,
    ) where {ND}
    return init_background_B!(
        fields, grid,
        (x, y, z) -> (
            Bx isa Function ? Float64(Bx(x, y, z)) : Float64(Bx),
            By isa Function ? Float64(By(x, y, z)) : Float64(By),
            Bz isa Function ? Float64(Bz(x, y, z)) : Float64(Bz),
        ),
    )
end

function init_background_B!(
        fields::MaxwellFields{ND},
        grid::HermiteGrid{ND},
        B0_fn::Function,
    ) where {ND}
    P = grid.P
    nn = fields.n_nodes
    basis = gll_basis(Val(P), Float64)
    ξ = basis.ξ
    geom = AMReX.geometry(grid, grid.coupling_level)
    dx = AMReX.cell_sizes(geom)

    AMReX.each_fab(fields.B0x) do mfi, vbx, b0x
        b0y = AMReX.array4(fields.B0y, mfi)
        b0z = AMReX.array4(fields.B0z, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        rx_g = (first(rx) - 1):(last(rx) + 1)
        ry_g = ND >= 2 ? ((first(ry) - 1):(last(ry) + 1)) : ry
        rz_g = ND == 3 ? ((first(rz) - 1):(last(rz) + 1)) : rz
        @inbounds for k in rz_g, j in ry_g, i in rx_g, s in 1:nn
            x, y, z = _node_xyz(grid, ξ, dx, i, j, k, s)
            bv = B0_fn(x, y, z)
            b0x[i, j, k, s] = Float64(bv[1])
            b0y[i, j, k, s] = Float64(bv[2])
            b0z[i, j, k, s] = Float64(bv[3])
        end
    end
    AMReX.fill_boundary!(fields.B0x, geom)
    AMReX.fill_boundary!(fields.B0y, geom)
    AMReX.fill_boundary!(fields.B0z, geom)
    fields.has_B0[] = true
    return fields
end

@inline function _fill_ghost_face_range!(arr, dom_bounds, P::Int, ::Val{ND}, ax::Int, is_lo::Bool, sign_bc::Float64, rx, ry, rz) where {ND}
    drx, dry, drz = dom_bounds
    xlo, xhi = first(drx), last(drx)
    ylo, yhi = first(dry), last(dry)
    zlo, zhi = first(drz), last(drz)
    if ax == 1
        ig = is_lo ? xlo - 1 : xhi + 1
        ii = is_lo ? xlo : xhi
        ((is_lo && first(rx) == xlo) || (!is_lo && last(rx) == xhi)) || return
        for k in rz, j in ry
            _fill_em_face_ghost_x!(arr, ig, ii, j, k, P, Val(ND), is_lo, sign_bc)
        end
    elseif ax == 2 && ND >= 2
        jg = is_lo ? ylo - 1 : yhi + 1
        ji = is_lo ? ylo : yhi
        ((is_lo && first(ry) == ylo) || (!is_lo && last(ry) == yhi)) || return
        for k in rz, i in rx
            _fill_em_face_ghost_y!(arr, i, jg, ji, k, P, Val(ND), is_lo, sign_bc)
        end
    elseif ax == 3 && ND == 3
        kg = is_lo ? zlo - 1 : zhi + 1
        ki = is_lo ? zlo : zhi
        ((is_lo && first(rz) == zlo) || (!is_lo && last(rz) == zhi)) || return
        for j in ry, i in rx
            _fill_em_face_ghost_z!(arr, i, j, kg, ki, P, is_lo, sign_bc)
        end
    end
    return nothing
end

@inline function _fill_ghost_split_B_face_range!(
        b1, b0, dom_bounds, P::Int, ::Val{ND}, ax::Int, is_lo::Bool, rx, ry, rz,
    ) where {ND}
    drx, dry, drz = dom_bounds
    xlo, xhi = first(drx), last(drx)
    ylo, yhi = first(dry), last(dry)
    zlo, zhi = first(drz), last(drz)
    if ax == 1
        ig = is_lo ? xlo - 1 : xhi + 1
        ii = is_lo ? xlo : xhi
        ((is_lo && first(rx) == xlo) || (!is_lo && last(rx) == xhi)) || return
        ax_src = is_lo ? 1 : P
        ax_dst = is_lo ? P : 1
        @inbounds for k in rz, j in ry
            if ND == 1
                b1[ig, j, k, ax_dst] = b1[ii, j, k, ax_src] + b0[ii, j, k, ax_src] - b0[ig, j, k, ax_dst]
            elseif ND == 2
                for ay in 1:P
                    ss = node_index_2d(ax_src, ay, P); sd = node_index_2d(ax_dst, ay, P)
                    b1[ig, j, k, sd] = b1[ii, j, k, ss] + b0[ii, j, k, ss] - b0[ig, j, k, sd]
                end
            else
                for az in 1:P, ay in 1:P
                    ss = node_index_3d(ax_src, ay, az, P); sd = node_index_3d(ax_dst, ay, az, P)
                    b1[ig, j, k, sd] = b1[ii, j, k, ss] + b0[ii, j, k, ss] - b0[ig, j, k, sd]
                end
            end
        end
    elseif ax == 2 && ND >= 2
        jg = is_lo ? ylo - 1 : yhi + 1
        ji = is_lo ? ylo : yhi
        ((is_lo && first(ry) == ylo) || (!is_lo && last(ry) == yhi)) || return
        ay_src = is_lo ? 1 : P
        ay_dst = is_lo ? P : 1
        @inbounds for k in rz, i in rx
            if ND == 2
                for axn in 1:P
                    ss = node_index_2d(axn, ay_src, P); sd = node_index_2d(axn, ay_dst, P)
                    b1[i, jg, k, sd] = b1[i, ji, k, ss] + b0[i, ji, k, ss] - b0[i, jg, k, sd]
                end
            else
                for az in 1:P, axn in 1:P
                    ss = node_index_3d(axn, ay_src, az, P); sd = node_index_3d(axn, ay_dst, az, P)
                    b1[i, jg, k, sd] = b1[i, ji, k, ss] + b0[i, ji, k, ss] - b0[i, jg, k, sd]
                end
            end
        end
    elseif ax == 3 && ND == 3
        kg = is_lo ? zlo - 1 : zhi + 1
        ki = is_lo ? zlo : zhi
        ((is_lo && first(rz) == zlo) || (!is_lo && last(rz) == zhi)) || return
        az_src = is_lo ? 1 : P
        az_dst = is_lo ? P : 1
        @inbounds for j in ry, i in rx, ay in 1:P, axn in 1:P
            ss = node_index_3d(axn, ay, az_src, P); sd = node_index_3d(axn, ay, az_dst, P)
            b1[i, j, kg, sd] = b1[i, j, ki, ss] + b0[i, j, ki, ss] - b0[i, j, kg, sd]
        end
    end
    return nothing
end

@inline function _set_em_ext_node!(
        ex, ey, ez, bx, by, bz, b0x, b0y, b0z, psi, phi,
        i::Int, j::Int, k::Int, sd::Int,
        Eext::NTuple{3, Float64}, Bext::NTuple{3, Float64},
        shield::Bool, glm_B::Bool, glm_E::Bool,
    )
    @inbounds begin
        ex[i, j, k, sd] = Eext[1]; ey[i, j, k, sd] = Eext[2]; ez[i, j, k, sd] = Eext[3]
        bx[i, j, k, sd] = Bext[1] - (shield ? b0x[i, j, k, sd] : 0.0)
        by[i, j, k, sd] = Bext[2] - (shield ? b0y[i, j, k, sd] : 0.0)
        bz[i, j, k, sd] = Bext[3] - (shield ? b0z[i, j, k, sd] : 0.0)
        glm_B && (psi[i, j, k, sd] = 0.0)
        glm_E && (phi[i, j, k, sd] = 0.0)
    end
    return nothing
end

@noinline function _fill_em_ghosts_config!(
        fields::MaxwellFields{ND},
        grid::HermiteGrid{ND},
        bc_config::BoundaryConfig{ND},
        glm_B::Bool,
        glm_E::Bool,
    ) where {ND}
    P = grid.P
    dom_bounds = grid.dom_bounds
    drx, dry, drz = dom_bounds
    xlo, xhi = first(drx), last(drx)
    ylo, yhi = first(dry), last(dry)
    zlo, zhi = first(drz), last(drz)
    per = grid.is_periodic
    has_B0 = fields.has_B0[]

    AMReX.each_fab(fields.Ex) do mfi, vbx, ex
        ey = AMReX.array4(fields.Ey, mfi)
        ez = AMReX.array4(fields.Ez, mfi)
        bx = AMReX.array4(fields.Bx, mfi)
        by = AMReX.array4(fields.By, mfi)
        bz = AMReX.array4(fields.Bz, mfi)
        b0x = has_B0 ? AMReX.array4(fields.B0x, mfi) : bx
        b0y = has_B0 ? AMReX.array4(fields.B0y, mfi) : by
        b0z = has_B0 ? AMReX.array4(fields.B0z, mfi) : bz
        psi = glm_B ? AMReX.array4(fields.psi_B, mfi) : ex
        phi = glm_E ? AMReX.array4(fields.phi_E, mfi) : ex
        rx, ry, rz = AMReX.bounds(vbx)

        # Outflow/PEC faces first, then :absorbing, then :inflow so inflow wins at shared corners
        @inbounds for pass in 1:3
            for ax in 1:ND
                per[ax] && continue
                for (is_lo, face_idx) in ((true, 2 * ax - 1), (false, 2 * ax))
                    fb = bc_config.faces[face_idx]
                    is_ext = (fb.kind === :inflow || fb.kind === :absorbing)
                    pass == 1 && is_ext && continue
                    pass == 2 && fb.kind !== :absorbing && continue
                    pass == 3 && fb.kind !== :inflow && continue
                    if pass == 1
                        is_pec = fb.kind === :perfect_conductor || fb.kind === :reflect
                        se = is_pec ? (ax == 1 ? (1.0, -1.0, -1.0) : ax == 2 ? (-1.0, 1.0, -1.0) : (-1.0, -1.0, 1.0)) : (1.0, 1.0, 1.0)
                        sb = is_pec ? (ax == 1 ? (-1.0, 1.0, 1.0) : ax == 2 ? (1.0, -1.0, 1.0) : (1.0, 1.0, -1.0)) : (1.0, 1.0, 1.0)
                        sg = is_pec ? -1.0 : 1.0
                        _fill_ghost_face_range!(ex, dom_bounds, P, Val(ND), ax, is_lo, se[1], rx, ry, rz)
                        _fill_ghost_face_range!(ey, dom_bounds, P, Val(ND), ax, is_lo, se[2], rx, ry, rz)
                        _fill_ghost_face_range!(ez, dom_bounds, P, Val(ND), ax, is_lo, se[3], rx, ry, rz)
                        if !is_pec && has_B0 && (fb.kind === :outflow || fb.kind === :open)
                            _fill_ghost_split_B_face_range!(bx, b0x, dom_bounds, P, Val(ND), ax, is_lo, rx, ry, rz)
                            _fill_ghost_split_B_face_range!(by, b0y, dom_bounds, P, Val(ND), ax, is_lo, rx, ry, rz)
                            _fill_ghost_split_B_face_range!(bz, b0z, dom_bounds, P, Val(ND), ax, is_lo, rx, ry, rz)
                        else
                            _fill_ghost_face_range!(bx, dom_bounds, P, Val(ND), ax, is_lo, sb[1], rx, ry, rz)
                            _fill_ghost_face_range!(by, dom_bounds, P, Val(ND), ax, is_lo, sb[2], rx, ry, rz)
                            _fill_ghost_face_range!(bz, dom_bounds, P, Val(ND), ax, is_lo, sb[3], rx, ry, rz)
                        end
                        glm_B && _fill_ghost_face_range!(psi, dom_bounds, P, Val(ND), ax, is_lo, sg, rx, ry, rz)
                        glm_E && _fill_ghost_face_range!(phi, dom_bounds, P, Val(ND), ax, is_lo, sg, rx, ry, rz)
                    else
                        shield = fb.shield_B0 && has_B0
                        Eext = fb.E_ext; Bext = fb.B_ext
                        dst_side = is_lo ? P : 1
                        if ax == 1 && ((is_lo && first(rx) == xlo) || (!is_lo && last(rx) == xhi))
                            ig = is_lo ? xlo - 1 : xhi + 1
                            for k in rz, j in ry
                                if ND == 1
                                    _set_em_ext_node!(ex, ey, ez, bx, by, bz, b0x, b0y, b0z, psi, phi, ig, j, k, dst_side, Eext, Bext, shield, glm_B, glm_E)
                                elseif ND == 2
                                    for ay in 1:P
                                        _set_em_ext_node!(ex, ey, ez, bx, by, bz, b0x, b0y, b0z, psi, phi, ig, j, k, node_index_2d(dst_side, ay, P), Eext, Bext, shield, glm_B, glm_E)
                                    end
                                else
                                    for az in 1:P, ay in 1:P
                                        _set_em_ext_node!(ex, ey, ez, bx, by, bz, b0x, b0y, b0z, psi, phi, ig, j, k, node_index_3d(dst_side, ay, az, P), Eext, Bext, shield, glm_B, glm_E)
                                    end
                                end
                            end
                        elseif ax == 2 && ND >= 2 && ((is_lo && first(ry) == ylo) || (!is_lo && last(ry) == yhi))
                            jg = is_lo ? ylo - 1 : yhi + 1
                            for k in rz, i in rx
                                if ND == 2
                                    for axn in 1:P
                                        _set_em_ext_node!(ex, ey, ez, bx, by, bz, b0x, b0y, b0z, psi, phi, i, jg, k, node_index_2d(axn, dst_side, P), Eext, Bext, shield, glm_B, glm_E)
                                    end
                                else
                                    for az in 1:P, axn in 1:P
                                        _set_em_ext_node!(ex, ey, ez, bx, by, bz, b0x, b0y, b0z, psi, phi, i, jg, k, node_index_3d(axn, dst_side, az, P), Eext, Bext, shield, glm_B, glm_E)
                                    end
                                end
                            end
                        elseif ax == 3 && ND == 3 && ((is_lo && first(rz) == zlo) || (!is_lo && last(rz) == zhi))
                            kg = is_lo ? zlo - 1 : zhi + 1
                            for j in ry, i in rx, ay in 1:P, axn in 1:P
                                _set_em_ext_node!(ex, ey, ez, bx, by, bz, b0x, b0y, b0z, psi, phi, i, j, kg, node_index_3d(axn, ay, dst_side, P), Eext, Bext, shield, glm_B, glm_E)
                            end
                        end
                    end
                end
            end
        end
    end
    return nothing
end

@inline function _fill_em_boundaries!(fields::MaxwellFields, geom::AMReX.JlGeometry, glm_B::Bool, glm_E::Bool)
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

function _fill_em_domain_ghosts_cpu!(
        fields::MaxwellFields{ND},
        grid::HermiteGrid{ND},
        bc_type::Symbol,
        glm_B::Bool,
        glm_E::Bool,
    ) where {ND}
    geom = AMReX.geometry(grid, grid.coupling_level)
    dom_bounds = grid.dom_bounds
    per = grid.is_periodic
    P = grid.P
    is_pec = bc_type === :perfect_conductor || bc_type === :reflect
    s_ex = is_pec ? (1.0, -1.0, -1.0) : (1.0, 1.0, 1.0)
    s_ey = is_pec ? (-1.0, 1.0, -1.0) : (1.0, 1.0, 1.0)
    s_ez = is_pec ? (-1.0, -1.0, 1.0) : (1.0, 1.0, 1.0)
    s_bx = is_pec ? (-1.0, 1.0, 1.0) : (1.0, 1.0, 1.0)
    s_by = is_pec ? (1.0, -1.0, 1.0) : (1.0, 1.0, 1.0)
    s_bz = is_pec ? (1.0, 1.0, -1.0) : (1.0, 1.0, 1.0)
    s_g = is_pec ? (-1.0, -1.0, -1.0) : (1.0, 1.0, 1.0)

    _fill_single_em_ghost!(fields.Ex, geom, dom_bounds, P, Val(ND), per, s_ex)
    _fill_single_em_ghost!(fields.Ey, geom, dom_bounds, P, Val(ND), per, s_ey)
    _fill_single_em_ghost!(fields.Ez, geom, dom_bounds, P, Val(ND), per, s_ez)
    _fill_single_em_ghost!(fields.Bx, geom, dom_bounds, P, Val(ND), per, s_bx)
    _fill_single_em_ghost!(fields.By, geom, dom_bounds, P, Val(ND), per, s_by)
    _fill_single_em_ghost!(fields.Bz, geom, dom_bounds, P, Val(ND), per, s_bz)
    glm_B && _fill_single_em_ghost!(fields.psi_B, geom, dom_bounds, P, Val(ND), per, s_g)
    glm_E && _fill_single_em_ghost!(fields.phi_E, geom, dom_bounds, P, Val(ND), per, s_g)
    return nothing
end

function _fill_em_ghosts_core!(
        fields::MaxwellFields{ND},
        grid::HermiteGrid{ND},
        bc_type::Symbol,
        bc_config::Union{Nothing, BoundaryConfig{ND}},
        ext_em_bc_cb,
        glm_B::Bool,
        glm_E::Bool,
    ) where {ND}
    geom = AMReX.geometry(grid, grid.coupling_level)
    if ext_em_bc_cb !== nothing
        ext_em_bc_cb(fields, grid)
        _fill_em_boundaries!(fields, geom, glm_B, glm_E)
        return nothing
    end
    if bc_config !== nothing && !grid.is_gpu
        _fill_em_boundaries!(fields, geom, glm_B, glm_E)
        _cold_call!(_fill_em_ghosts_config!, fields, grid, bc_config, glm_B, glm_E)
        return nothing
    end
    per = grid.is_periodic
    all_per = per[1] && (ND < 2 || per[2]) && (ND < 3 || per[3])
    if grid.is_gpu
        _fill_em_boundaries!(fields, geom, glm_B, glm_E)
        if !all_per
            _gpu_fill_em_domain_ghosts!(grid, fields, bc_type, glm_B, glm_E)
        end
        return nothing
    end
    if all_per
        _fill_em_boundaries!(fields, geom, glm_B, glm_E)
        return nothing
    end
    _fill_em_domain_ghosts_cpu!(fields, grid, bc_type, glm_B, glm_E)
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
        bc_config::Union{Nothing, BoundaryConfig{ND}} = nothing,
        ext_em_bc_cb = nothing,
        glm_B::Bool = false,
        glm_E::Bool = false,
    ) where {ND}
    return _fill_em_ghosts_core!(fields, grid, bc_type, bc_config, ext_em_bc_cb, glm_B, glm_E)
end
