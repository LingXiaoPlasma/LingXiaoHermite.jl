# Time Integration, MPI & I/O

## Explicit Runge-Kutta Integrators

All integrators advance the coupled semi-discrete Vlasov–Maxwell ODE system using the method of lines:

| `stepper` | Method | Stages | Order | Notes |
|---|---|---|---|---|
| `:ssprk3` | Shu–Osher SSP-RK3 | 3 | 3 | Minimal memory footprint (no extra stage arrays) |
| `:bs32` | Bogacki–Shampine RK3(2) | 3 (4 FSAL) | 3 (2) | Primary Koshkarov (2020) integrator; supports `adaptive_dt = true` |
| `:rk4` | Classic RK4 | 4 | 4 | High temporal accuracy |
| `:rkf45` | Runge–Kutta–Fehlberg | 6 | 5 | 5th-order accuracy for convergence / time-reversibility studies |

`compute_cfl_dt(sim; cfl)` computes a safe explicit time step from the electromagnetic wave speed $c = 1$, the maximum Hermite streaming eigenvalue $\lambda_{\max,\beta}^s$ of each species, and the maximum artificial collision rate.

## MPI Parallelism

`LingXiaoHermite.jl` inherits distributed-memory parallelism directly from `AMReX.jl`:
- Spatial cells are partitioned into patches of size `max_grid_size` and distributed across MPI ranks via `AMReX.DistributionMapping`.
- Electromagnetic ghost cells are exchanged via `AMReX.fill_boundary!`.
- Hermite distribution face traces are exchanged via chunked face-trace `MultiFab`s (`chunk_h` modes per `fill_boundary!` call), transferring only $P^{ND-1}$ face nodes per boundary cell.
- All global diagnostics in `compute_diagnostics(sim)` are MPI-reduced via `AMReX.parallel_reduce_sum_real`.

## Diagnostics, Plotfiles, Checkpoints & Callbacks

- **Global diagnostics**: `compute_diagnostics(sim)` returns `SimulationDiagnostics` containing per-species particle numbers, plasma & EM momenta, per-species kinetic energies, electric/magnetic/total energies, and element-interior $\|\nabla\cdot\mathbf{B}\|_{L^2}$ and Gauss's law errors.
- **AMReX plotfiles**: `write_hermite_plotfile(filename, sim; hdf5=false)` writes cell-averaged EM fields, current, charge density, and per-species moments (`n_s, ux_s, uy_s, uz_s`).
- **JLD2 checkpoints**: `save_checkpoint(filename, sim)` and `load_checkpoint!(filename, sim)` save/restore exact nodal fields and Hermite coefficients (per-rank `.rank<r>.jld2` under MPI).
- **VTK export**: `write_vtk_fields(filename, sim)` exports rectilinear `.vtr` files via `WriteVTK`.
- **Callbacks**: `SummaryCallback`, `PlotfileCallback`, and `CheckpointCallback` mirror `LingXiaoBoltzX.jl`'s callback API.
