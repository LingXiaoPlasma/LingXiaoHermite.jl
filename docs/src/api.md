# API Reference

Complete reference for all exported types and functions in `LingXiaoHermite.jl`.

## Entry Points & Simulation Driver

```@docs
LingXiaoHermite
HermiteSimulation
step!
run_simulation!
init_fields!
init_maxwellian!
init_vdf!
init_whistler_1d3v!
init_tearing_2d3v!
init_orszag_tang_2d3v!
reverse_time_state!
to_plasma
to_hermite_vdf
```

## Spatial GLL Basis & Grid

```@docs
GLLBasis
gll_basis
node_index_1d
node_index_2d
node_index_3d
spatial_node_weights
cell_node_coord
HermiteGrid
ndim_spatial
n_levels
total_spatial_cells
```

## AW Hermite Basis & Collisions

```@docs
AbstractCollisionModel
NoCollisions
CubicCollisions
HyperCollisions
HermiteSpecies
n_hermite
build_streaming_matrices
build_collision_rates
maxwellian_hermite_coeff
fill_maxwellian_1d_coeffs!
NormalizedHermites
AWHermiteFunctions
SWHermiteFunctions
fill_hermite_values!
evaluate_vdf
evaluate_vdf!
hermite_sw_to_aw_matrix
hermite_aw_to_sw_matrix
maxwellian_sum_coeffs
project_vdf_1d
project_vdf
project_gyrotropic_vdf
project_sw_gyrotropic_coeffs
extract_gyrotropic_sw_coeffs
```

## State Containers & DG Kernels

```@docs
MaxwellFields
fill_em_ghosts!
SpeciesPatch
SpeciesState
exchange_face_traces!
compute_moments!
maxwell_rhs!
vlasov_rhs!
compute_rhs!
```

## Time Integration

```@docs
compute_cfl_dt
ssprk3_step!
bs32_step!
rk4_step!
rkf45_step!
```

## Diagnostics, I/O & Callbacks

```@docs
SimulationDiagnostics
compute_diagnostics
write_hermite_plotfile
save_checkpoint
load_checkpoint!
write_vtk_fields
AbstractCallback
SummaryCallback
PlotfileCallback
CheckpointCallback
```
