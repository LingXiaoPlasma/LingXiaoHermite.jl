# ==============================================================================
# HermiteGrid wrapping AMReX.AmrCore via LingXiaoBaseAMReXExt for 1D3V, 2D3V, and 3D3V
# ==============================================================================

"""
    HermiteGrid{ND} <: AbstractAMReXGrid{ND}

Spatial grid descriptor for an `ND`-dimensional (`ND ∈ {1, 2, 3}`) nodal GLL
Hermite-DG Vlasov-Maxwell solver backed by `AMReX.JlAmrCoreAllocated`.
"""
mutable struct HermiteGrid{ND} <: AbstractAMReXGrid{ND}
    const amr::AMReX.JlAmrCoreAllocated
    geoms::Vector{AMReX.JlGeometryAllocated}
    const P::Int
    n_cells::NTuple{3, Int}
    const prob_lo::NTuple{3, Float64}
    const prob_hi::NTuple{3, Float64}
    const is_periodic::NTuple{3, Bool}
    const max_level::Int
    const max_grid_size::NTuple{3, Int}
    dom_bounds::NTuple{3, UnitRange{Int}}
    coupling_level::Int
    const is_gpu::Bool
end

const _IN_GPU_STREAM = Ref(false)

@inline function _with_gpu_stream(f::F, grid::HermiteGrid; sync_on_exit::Bool = false) where {F}
    if !grid.is_gpu || _IN_GPU_STREAM[]
        return f()
    end
    _IN_GPU_STREAM[] = true
    try
        return AMReX.with_julia_stream(f; sync_on_exit = sync_on_exit)
    finally
        _IN_GPU_STREAM[] = false
    end
end

function HermiteGrid{ND}(
        n_spatial::NTuple{ND, Int},
        x_bounds::NTuple{ND, Tuple{Real, Real}};
        P::Int = 3,
        is_periodic::NTuple{ND, Bool} = ntuple(_ -> true, Val(ND)),
        max_level::Int = 0,
        max_grid_size::Union{Int, NTuple{3, Int}} = 16,
        refine_boxes::AbstractVector{<:NTuple{6, Real}} = NTuple{6, Float64}[],
        n_error_buf::Int = 1,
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
        max_grid_size = mgs, blocking_factor = 4,
        n_error_buf = n_error_buf, refine_boxes = refine_boxes,
        init = true,
    )
    geoms = cache_level_geometries(amr)
    dom_bounds = AMReX.bounds(AMReX.domain(geoms[1]))
    return HermiteGrid{ND}(
        amr, geoms, P, n_cells, plo, phi, per3, max_level, mgs, dom_bounds, 0,
        AMReX.is_gpu_build(),
    )
end

"""
    HermiteGrid{ND}(amr::AMReX.JlAmrCoreAllocated; P=3, coupling_level=0, max_grid_size=16)

Wrap an existing `AMReX.JlAmrCoreAllocated` at AMR level `coupling_level` so that
`LingXiaoHermite` operates directly on the shared `AmrCore` grid.
"""
function HermiteGrid{ND}(
        amr::AMReX.JlAmrCoreAllocated;
        P::Int = 3,
        coupling_level::Int = 0,
        max_grid_size::Union{Int, NTuple{3, Int}} = 16,
    ) where {ND}
    1 <= ND <= 3 || throw(ArgumentError("Spatial dimension ND must be 1, 2, or 3, got $ND"))
    P >= 1 || throw(ArgumentError("P must be >= 1, got $P"))
    fin_lev = Int(AMReX.finest_level(amr))
    0 <= coupling_level <= fin_lev ||
        throw(ArgumentError("coupling_level ($coupling_level) must be in 0:$fin_lev"))

    geoms = cache_level_geometries(amr)
    geom = geoms[coupling_level + 1]
    dom_bounds = AMReX.bounds(AMReX.domain(geom))
    n_cells = (length(dom_bounds[1]), length(dom_bounds[2]), length(dom_bounds[3]))
    plo = AMReX.prob_lo_tuple(geom)
    phi = AMReX.prob_hi_tuple(geom)
    per3 = ntuple(d -> AMReX.is_periodic(geom, Int32(d - 1)), Val(3))
    max_lev = Int(AMReX.max_level(amr))
    mgs = max_grid_size isa Int ?
        (max_grid_size, ND >= 2 ? max_grid_size : 1, ND >= 3 ? max_grid_size : 1) :
        (max_grid_size[1], ND >= 2 ? max_grid_size[2] : 1, ND >= 3 ? max_grid_size[3] : 1)
    return HermiteGrid{ND}(
        amr, geoms, P, n_cells, plo, phi, per3, max_lev, mgs, dom_bounds, coupling_level,
        AMReX.is_gpu_build(),
    )
end
