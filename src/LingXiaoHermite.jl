"""
    LingXiaoHermite

Multi-dimensional (1D3V / 2D3V / 3D3V) asymmetrically-weighted (AW) Hermite
velocity-space expansion coupled with a nodal Gauss-Lobatto-Legendre (GLL)
Discontinuous Galerkin (DG) spatial discretization for the Vlasov-Maxwell
equations, built on top of `AMReX.jl`, `LingXiaoBase`, and `LingXiaoIO`.

Follows Koshkarov et al. (2020) (*"The multi-dimensional Hermite-discontinuous
Galerkin method for the Vlasov-Maxwell equations"*) with cubic
artificial collisions and optional Viriato-style hypercollisions
(Loureiro et al. 2015).
"""
module LingXiaoHermite

using AMReX: AMReX, build_amrcore, cache_level_geometries, n_levels
using ErrorFunctions: erfc
using LinearAlgebra: Diagonal, SymTridiagonal, eigen, ldiv!, lu!, mul!, norm
using LingXiaoBase: @_cpu_batch, AbstractAMReXGrid, AbstractCallback, AbstractPlasmaSimulation,
    AbstractPlasmaSpecies, AbstractUnitSystem, Bit, GLLBasis, GLLMortar, HermiteUnits,
    LingXiaoBase, NormalizedUnits, cell_node_coord, gll_basis, gll_mortar, ndim_spatial, node_index_1d,
    node_index_2d, node_index_3d, reallocate_fields!, spatial_node_weights, step!,
    total_spatial_cells, units
using LingXiaoIO: LingXiaoIO
using MuladdMacro: @muladd
using PrecompileTools: @compile_workload, @setup_workload
using Printf: @printf, @sprintf
using StaticArrays: MMatrix, MVector, SMatrix, SVector
using TimerOutputs: TimerOutput, @timeit

include("mode_index.jl")
include("hermite.jl")
include("vdf_projection.jl")
include("grid.jl")
include("fields.jl")
include("distribution.jl")
include("maxwell_dg.jl")
include("vlasov_dg.jl")
include("body.jl")
include("time_integration.jl")
include("io.jl")
include("simulation.jl")
include("amr.jl")
include("gpu_hooks.jl")

export GLLBasis, GLLMortar, gll_basis, gll_mortar, node_index_1d, node_index_2d, node_index_3d,
    spatial_node_weights, cell_node_coord
export AbstractModeIndexSet, TensorProductModes, TotalDegreeModes, HyperbolicCrossModes,
    SparseModeTable, build_mode_table, build_fiber_streaming_matrices
export AbstractCollisionModel, NoCollisions, CubicCollisions, HyperCollisions,
    LocalMaxwellianCollisions, apply_local_maxwellian_collisions!,
    HermiteSpecies, n_hermite, maxwellian_hermite_coeff, fill_maxwellian_1d_coeffs!,
    NormalizedHermites, AWHermiteFunctions, SWHermiteFunctions, fill_hermite_values!,
    evaluate_vdf, evaluate_vdf!, build_streaming_matrices, build_collision_rates,
    hermite_basis_transform_matrix, hermite_sw_to_aw_matrix, hermite_aw_to_sw_matrix,
    update_species_basis!
export maxwellian_sum_coeffs, project_vdf_1d, project_vdf, project_gyrotropic_vdf,
    project_sw_gyrotropic_coeffs, extract_gyrotropic_sw_coeffs
export HermiteGrid, ndim_spatial, n_levels, total_spatial_cells
export MaxwellFields, FaceBoundary, BoundaryConfig, BodyConfig,
    fill_em_ghosts!, init_background_B!, apply_body_post_step!
export AbstractSpeciesState, SpeciesPatch, SpeciesState, SparseSpeciesPatch, SparseSpeciesState,
    exchange_face_traces!
export compute_moments!, extract_hermite_moments!, maxwell_rhs!
export vlasov_rhs!, vlasov_streaming_rhs!, vlasov_local_rhs!, compute_rhs!, compute_explicit_rhs!
export compute_cfl_dt, ssprk3_step!, bs32_step!, rk4_step!, rkf45_step!,
    imex_ars222_step!, strang_imex_step!
export SimulationDiagnostics, compute_diagnostics, write_hermite_plotfile,
    save_checkpoint, load_checkpoint!, write_vtk_fields,
    AbstractCallback, SummaryCallback, PlotfileCallback, CheckpointCallback,
    AdaptiveBasisCallback
export HermiteSimulation, step!, run_simulation!, init_fields!,
    init_maxwellian!, init_vdf!, init_whistler_1d3v!, init_tearing_2d3v!, init_orszag_tang_2d3v!,
    reverse_time_state!, remap_species_basis!, adapt_hermite_basis!, reallocate_fields!, units,
    to_plasma, to_hermite_vdf
export prolongate_dg_element!, restrict_dg_element!, HermiteAMRHierarchy,
    init_amr_fields!, init_amr_maxwellian!, regrid_hermite!,
    compute_amr_cfl_dt, step_amr!, compute_amr_diagnostics

include("precompile.jl")

function __init__()
    if !haskey(ENV, "OMP_NUM_THREADS")
        ENV["OMP_NUM_THREADS"] = "1"
        AMReX.set_omp_num_threads!(1)
    end
    return nothing
end

end # module LingXiaoHermite
