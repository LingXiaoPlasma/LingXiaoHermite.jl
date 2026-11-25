"""
    LingXiaoHermite

Multi-dimensional (1D3V / 2D3V / 3D3V) asymmetrically-weighted (AW) Hermite
velocity-space expansion coupled with a nodal Gauss-Lobatto-Legendre (GLL)
Discontinuous Galerkin (DG) spatial discretization for the Vlasov-Maxwell
equations, built on top of `AMReX.jl`.

Follows Koshkarov et al. (2020) (*"The multi-dimensional Hermite-discontinuous
Galerkin method for the Vlasov-Maxwell equations"*) with Koshkarov cubic
artificial collisions and optional Viriato-style hypercollisions
(Loureiro et al. 2015).

Architecture:
- Spatial domain decomposition, multi-patch MPI parallelism (`AmrCore`), and
  native/HDF5 plotfile I/O are managed by `AMReX.jl`.
- Electromagnetic fields and macroscopic moments (`Ex, Ey, Ez, Bx, By, Bz,
  Jx, Jy, Jz, rho`) live in AMReX `MultiFab`s (`ncomp = P^ND`, `nghost = 1`)
  with zero-copy `OffsetArray` views and automatic `AMReX.fill_boundary!`.
- Per-species AW Hermite coefficients `C_{n,m,p}^s` live in per-patch contiguous
  Julia `SpeciesPatch` buffers `(Mx, My, Mz, P^ND, nx, ny, nz)` (velocity indices
  innermost for cache locality), exchanging only `P^(ND-1)` boundary face traces
  across patches and MPI ranks via AMReX face-trace `MultiFab`s.
"""
module LingXiaoHermite

using AMReX
using FastGaussQuadrature
using JLD2
using LinearAlgebra
using MuladdMacro: @muladd
using OffsetArrays
using Polyester: @batch
using PolynomialBases
using PrecompileTools: @setup_workload, @compile_workload
using Printf
using StaticArrays
using TimerOutputs: TimerOutput, @timeit, reset_timer!, print_timer
using WriteVTK

include("basis.jl")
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
       HermiteSpecies, n_hermite, maxwellian_hermite_coeff, evaluate_vdf,
       build_streaming_matrices, build_collision_rates
export HermiteGrid, ndim_spatial, n_levels, total_spatial_cells
export MaxwellFields, fill_em_ghosts!
export SpeciesPatch, SpeciesState, exchange_face_traces!
export compute_moments!, maxwell_rhs!
export vlasov_rhs!, compute_rhs!
export compute_cfl_dt, ssprk3_step!, bs32_step!, rk4_step!, rkf45_step!
export SimulationDiagnostics, compute_diagnostics, write_hermite_plotfile,
       save_checkpoint, load_checkpoint!, write_vtk_fields,
       AbstractCallback, SummaryCallback, PlotfileCallback, CheckpointCallback
export HermiteSimulation, step!, run_simulation!, init_fields!,
       init_maxwellian!, init_whistler_1d3v!, init_tearing_2d3v!, init_orszag_tang_2d3v!,
       reverse_time_state!

include("precompile.jl")

end # module LingXiaoHermite
