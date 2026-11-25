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
init_whistler_1d3v!
init_tearing_2d3v!
init_orszag_tang_2d3v!
reverse_time_state!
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
KoshkarovCubicCollisions
HyperCollisions
HermiteSpecies
n_hermite
build_streaming_matrices
build_collision_rates
maxwellian_hermite_coeff
evaluate_vdf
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
