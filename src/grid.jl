# ==============================================================================
# HermiteGrid wrapping AMReX.AmrCore via LingXiaoBaseAMReXExt for 1D3V, 2D3V, and 3D3V
# ==============================================================================

"""
    HermiteGrid{ND} <: AbstractAMReXGrid{ND}

Spatial grid descriptor for an `ND`-dimensional (`ND ∈ {1, 2, 3}`) nodal GLL
Hermite-DG Vlasov-Maxwell solver backed by `AMReX.JlAmrCoreAllocated`.
"""
struct HermiteGrid{ND} <: AbstractAMReXGrid{ND}
    amr::AMReX.JlAmrCoreAllocated
    geoms::Vector{AMReX.JlGeometryAllocated}
    P::Int
    n_cells::NTuple{3, Int}
    prob_lo::NTuple{3, Float64}
    prob_hi::NTuple{3, Float64}
    is_periodic::NTuple{3, Bool}
    max_level::Int
    max_grid_size::NTuple{3, Int}
    dom_bounds::NTuple{3, UnitRange{Int}}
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

    n_cells = (n_spatial[1], ND >= 2 ? n_spatial[2] : 1, ND >= 3 ? n_spatial[3] : 1)
    plo = (Float64(x_bounds[1][1]), ND >= 2 ? Float64(x_bounds[2][1]) : 0.0, ND >= 3 ? Float64(x_bounds[3][1]) : 0.0)
    phi = (Float64(x_bounds[1][2]), ND >= 2 ? Float64(x_bounds[2][2]) : 1.0, ND >= 3 ? Float64(x_bounds[3][2]) : 1.0)
    per3 = (is_periodic[1], ND >= 2 ? is_periodic[2] : true, ND >= 3 ? is_periodic[3] : true)
    mgs = max_grid_size isa Int ?
        (max_grid_size, ND >= 2 ? max_grid_size : 1, ND >= 3 ? max_grid_size : 1) :
        (max_grid_size[1], ND >= 2 ? max_grid_size[2] : 1, ND >= 3 ? max_grid_size[3] : 1)

    amr = build_amrcore(
        n_cells, plo, phi;
        max_level = max_level, is_periodic = per3,
        max_grid_size = mgs, blocking_factor = 4, init = true,
    )
    geoms = cache_level_geometries(amr)
    dom_bounds = AMReX.bounds(AMReX.domain(geoms[1]))
    return HermiteGrid{ND}(amr, geoms, P, n_cells, plo, phi, per3, max_level, mgs, dom_bounds)
end
