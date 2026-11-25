# ==============================================================================
# HermiteGrid wrapping AMReX.AmrCore for 1D3V, 2D3V, and 3D3V Spatial Meshes
# ==============================================================================

"""
    HermiteGrid{ND}

Spatial grid descriptor for an `ND`-dimensional (`ND ∈ {1, 2, 3}`) nodal GLL
Hermite-DG Vlasov-Maxwell solver backed by `AMReX.JlAmrCoreAllocated`.

In AMReX (compiled with `SPACEDIM = 3`):
- `ND == 1`: spatial cells `(Nx, 1, 1)`, active axis `x`
- `ND == 2`: spatial cells `(Nx, Ny, 1)`, active axes `x, y`
- `ND == 3`: spatial cells `(Nx, Ny, Nz)`, active axes `x, y, z`

Each AMReX cell `(i, j, k)` represents one DG element containing `P^ND` GLL nodes.
"""
mutable struct HermiteGrid{ND}
    amr::AMReX.JlAmrCoreAllocated
    P::Int
    n_cells::NTuple{3, Int}
    prob_lo::NTuple{3, Float64}
    prob_hi::NTuple{3, Float64}
    is_periodic::NTuple{3, Bool}
    max_level::Int
    max_grid_size::NTuple{3, Int}
end

function _ensure_amrex_init()
    if !AMReX.amrex_initialized()
        AMReX.amrex_init(false)
    end
    return nothing
end

function HermiteGrid{ND}(
        n_spatial::NTuple{ND, Int},
        x_bounds::NTuple{ND, Tuple{Real, Real}};
        P::Int = 3,
        is_periodic::NTuple{ND, Bool} = ntuple(_ -> true, Val(ND)),
        max_level::Int = 0,
        max_grid_size::Union{Int, NTuple{3, Int}} = 16,
    ) where {ND}
    1 <= ND <= 3 || throw(ArgumentError("Spatial dimension ND must be 1, 2, or 3, got $ND"))
    P >= 1 || throw(ArgumentError("P must be >= 1, got $P"))
    _ensure_amrex_init()

    n_cells = (
        n_spatial[1],
        ND >= 2 ? n_spatial[2] : 1,
        ND >= 3 ? n_spatial[3] : 1,
    )
    plo = (
        Float64(x_bounds[1][1]),
        ND >= 2 ? Float64(x_bounds[2][1]) : 0.0,
        ND >= 3 ? Float64(x_bounds[3][1]) : 0.0,
    )
    phi = (
        Float64(x_bounds[1][2]),
        ND >= 2 ? Float64(x_bounds[2][2]) : 1.0,
        ND >= 3 ? Float64(x_bounds[3][2]) : 1.0,
    )
    per3 = (
        is_periodic[1],
        ND >= 2 ? is_periodic[2] : true,
        ND >= 3 ? is_periodic[3] : true,
    )

    mgs = if max_grid_size isa Int
        (
            max_grid_size,
            ND >= 2 ? max_grid_size : 1,
            ND >= 3 ? max_grid_size : 1,
        )
    else
        (
            max_grid_size[1],
            ND >= 2 ? max_grid_size[2] : 1,
            ND >= 3 ? max_grid_size[3] : 1,
        )
    end

    bfx = min(4, max(1, gcd(n_cells[1], 4)))
    bfy = ND >= 2 ? min(4, max(1, gcd(n_cells[2], 4))) : 1
    bfz = ND >= 3 ? min(4, max(1, gcd(n_cells[3], 4))) : 1

    rb = AMReX.RealBox(plo[1], plo[2], plo[3], phi[1], phi[2], phi[3])
    amr = AMReX.AmrCore(
        rb, n_cells;
        max_level = max_level,
        coord = 0,
        is_periodic = per3,
        max_grid_size = mgs,
        blocking_factor = (bfx, bfy, bfz),
    )
    AMReX.init_from_scratch!(amr, 0.0)

    return HermiteGrid{ND}(amr, P, n_cells, plo, phi, per3, max_level, mgs)
end

"Return the spatial dimension `ND ∈ {1, 2, 3}` of `HermiteGrid{ND}`."
@inline ndim_spatial(::HermiteGrid{ND}) where {ND} = ND
"Return the 0-based finest AMR level index of `grid`."
@inline AMReX.finest_level(g::HermiteGrid)::Int = Int(AMReX.finest_level(g.amr))
"Return the total number of AMR levels (`finest_level(g) + 1`)."
@inline n_levels(g::HermiteGrid)::Int = finest_level(g) + 1
@inline AMReX.geometry(g::HermiteGrid, lev::Int = 0) = AMReX.geometry(g.amr, Int32(lev))
@inline AMReX.box_array(g::HermiteGrid, lev::Int = 0) = AMReX.box_array(g.amr, Int32(lev))
@inline AMReX.dist_map(g::HermiteGrid, lev::Int = 0) = AMReX.dist_map(g.amr, Int32(lev))
@inline AMReX.cell_sizes(g::HermiteGrid, lev::Int = 0) = AMReX.cell_sizes(AMReX.geometry(g, lev))
@inline AMReX.inv_cell_sizes(g::HermiteGrid, lev::Int = 0) = AMReX.inv_cell_sizes(AMReX.geometry(g, lev))
@inline AMReX.prob_lo_tuple(g::HermiteGrid, lev::Int = 0) = AMReX.prob_lo_tuple(AMReX.geometry(g, lev))
@inline AMReX.prob_hi_tuple(g::HermiteGrid, lev::Int = 0) = AMReX.prob_hi_tuple(AMReX.geometry(g, lev))

"Return the total number of spatial DG elements on AMR level `lev`."
@inline function total_spatial_cells(g::HermiteGrid{ND}, lev::Int = 0)::Int where {ND}
    dom = AMReX.domain(AMReX.geometry(g, lev))
    rx, ry, rz = AMReX.bounds(dom)
    return length(rx) * (ND >= 2 ? length(ry) : 1) * (ND >= 3 ? length(rz) : 1)
end
