"""
    LingXiaoHermite

Multi-dimensional (1D3V / 2D3V / 3D3V) asymmetrically-weighted (AW) Hermite
velocity-space expansion coupled with a nodal Gauss-Lobatto-Legendre (GLL)
Discontinuous Galerkin (DG) spatial discretization for the Vlasov-Maxwell
equations, built on top of `AMReX.jl`, `LingXiaoBase`, and `LingXiaoIO`.

Follows Koshkarov et al. (2020) (*"The multi-dimensional Hermite-discontinuous
Galerkin method for the Vlasov-Maxwell equations"*) with Koshkarov cubic
artificial collisions and optional Viriato-style hypercollisions
(Loureiro et al. 2015).
"""
module LingXiaoHermite

using AMReX: AMReX, build_amrcore, cache_level_geometries, n_levels
using JLD2: jldsave, load
using LinearAlgebra: Diagonal, SymTridiagonal, eigen
using LingXiaoBase: @_cpu_batch, AbstractAMReXGrid, AbstractCallback, AbstractPlasmaSimulation,
    AbstractPlasmaSpecies, AbstractTimedObject, AbstractUnitSystem, GLLBasis,
    LingXiaoBase, NormalizedUnits, cell_node_coord, gll_basis, ndim_spatial, node_index_1d,
    node_index_2d, node_index_3d, reallocate_fields!, spatial_node_weights, step!,
    total_spatial_cells, units
using LingXiaoIO: LingXiaoIO
using MuladdMacro: @muladd
using PrecompileTools: @compile_workload, @setup_workload
using Printf: @printf, @sprintf
using StaticArrays: SMatrix, SVector
using TimerOutputs: TimerOutput, @timeit, print_timer, reset_timer!
using WriteVTK: vtk_grid

include("hermite.jl")
include("grid.jl")
include("fields.jl")
include("distribution.jl")
include("maxwell_dg.jl")
include("vlasov_dg.jl")
include("time_integration.jl")
include("io.jl")
include("simulation.jl")

export GLLBasis, gll_basis, node_index_1d, node_index_2d, node_index_3d,
    spatial_node_weights, cell_node_coord
export AbstractCollisionModel, NoCollisions, KoshkarovCubicCollisions, HyperCollisions,
    HermiteSpecies, n_hermite, maxwellian_hermite_coeff, fill_maxwellian_1d_coeffs!,
    evaluate_vdf, build_streaming_matrices, build_collision_rates
export HermiteGrid, ndim_spatial, n_levels, total_spatial_cells
export MaxwellFields, fill_em_ghosts!
export SpeciesPatch, SpeciesState, exchange_face_traces!
export compute_moments!, extract_hermite_moments!, maxwell_rhs!
export vlasov_rhs!, compute_rhs!
export compute_cfl_dt, ssprk3_step!, bs32_step!, rk4_step!, rkf45_step!
export SimulationDiagnostics, compute_diagnostics, write_hermite_plotfile,
    save_checkpoint, load_checkpoint!, write_vtk_fields,
    AbstractCallback, SummaryCallback, PlotfileCallback, CheckpointCallback
export HermiteSimulation, step!, run_simulation!, init_fields!,
    init_maxwellian!, init_whistler_1d3v!, init_tearing_2d3v!, init_orszag_tang_2d3v!,
    reverse_time_state!, reallocate_fields!, units

include("precompile.jl")

function __init__()
    if !haskey(ENV, "OMP_NUM_THREADS")
        ENV["OMP_NUM_THREADS"] = "1"
        for lib in Base.Libc.Libdl.dllist()
            if occursin("libgomp", lib) || occursin("libomp", lib)
                h = Base.Libc.Libdl.dlopen(lib)
                sym = Base.Libc.Libdl.dlsym(h, :omp_set_num_threads; throw_error = false)
                sym !== nothing && ccall(sym, Cvoid, (Cint,), 1)
            end
        end
    end
    return nothing
end

end # module LingXiaoHermite
