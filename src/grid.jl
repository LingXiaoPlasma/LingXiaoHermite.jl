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

# Opaque cold-branch invoker: prevents Julia from eagerly inferring and codegen'ing
# rarely taken branches (unused steppers, MPI chunk exchange on 1 rank, GLM, BodyConfig,
# BoundaryConfig) while incurring zero heap allocations when all arguments are mutable
# structs or runtime singletons (`Nothing`, `Bool`, `Val`, small `Int`).
@inline function _cold_call!(f::F, a1) where {F <: Function}
    (Base.inferencebarrier(f)::Function)(a1)
    return nothing
end
@inline function _cold_call!(f::F, a1, a2) where {F <: Function}
    (Base.inferencebarrier(f)::Function)(a1, a2)
    return nothing
end
@inline function _cold_call!(f::F, a1, a2, a3, a4) where {F <: Function}
    (Base.inferencebarrier(f)::Function)(a1, a2, a3, a4)
    return nothing
end
@inline function _cold_call!(f::F, a1, a2, a3, a4, a5) where {F <: Function}
    (Base.inferencebarrier(f)::Function)(a1, a2, a3, a4, a5)
    return nothing
end

const _GLL_BASIS_F64_CACHE = ntuple(P -> gll_basis(Val(P), Float64), Val(8))

@inline function _cached_gll_basis_f64(::Val{P}) where {P}
    return 1 <= P <= 8 ? @inbounds(_GLL_BASIS_F64_CACHE[P]) : gll_basis(Val(P), Float64)
end

@inline function _normalize_max_grid_size(max_grid_size::Union{Int, NTuple{3, Int}}, ::Val{ND})::NTuple{3, Int} where {ND}
    return max_grid_size isa Int ?
        (max_grid_size, ND >= 2 ? max_grid_size : 1, ND >= 3 ? max_grid_size : 1) :
        (max_grid_size[1], ND >= 2 ? max_grid_size[2] : 1, ND >= 3 ? max_grid_size[3] : 1)
end

@inline function _node_xyz_plo(
        plo::NTuple{3, Float64}, ξ::SVector{P, Float64}, dx::NTuple{3, Float64},
        i::Int, j::Int, k::Int, s::Int, ::Val{ND},
    ) where {ND, P}
    if ND == 1
        x = cell_node_coord(plo[1], dx[1], i, ξ[s])
        return (x, 0.0, 0.0)
    elseif ND == 2
        ax = (s - 1) % P + 1
        ay = (s - 1) ÷ P + 1
        x = cell_node_coord(plo[1], dx[1], i, ξ[ax])
        y = cell_node_coord(plo[2], dx[2], j, ξ[ay])
        return (x, y, 0.0)
    else
        ax = (s - 1) % P + 1
        rem = (s - 1) ÷ P
        ay = rem % P + 1
        az = rem ÷ P + 1
        x = cell_node_coord(plo[1], dx[1], i, ξ[ax])
        y = cell_node_coord(plo[2], dx[2], j, ξ[ay])
        z = cell_node_coord(plo[3], dx[3], k, ξ[az])
        return (x, y, z)
    end
end

@inline function _node_xyz(
        grid::HermiteGrid{ND}, ξ::SVector{P, Float64}, dx::NTuple{3, Float64},
        i::Int, j::Int, k::Int, s::Int,
    ) where {ND, P}
    return _node_xyz_plo(grid.prob_lo, ξ, dx, i, j, k, s, Val(ND))
end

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
    mgs = _normalize_max_grid_size(max_grid_size, Val(ND))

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
    mgs = _normalize_max_grid_size(max_grid_size, Val(ND))
    return HermiteGrid{ND}(
        amr, geoms, P, n_cells, plo, phi, per3, max_lev, mgs, dom_bounds, coupling_level,
        AMReX.is_gpu_build(),
    )
end
