<img align="right" src="docs/src/assets/logo.svg" alt="LingXiaoPlasma logo" width="110">

# LingXiaoHermite.jl

Multi-dimensional (**1D3V / 2D3V / 3D3V**) asymmetrically-weighted (AW) **Hermite–Discontinuous Galerkin (DG) Vlasov–Maxwell** solver in Julia (**灵鸮 / 凌霄**, *Língxiāo*), built on top of [`AMReX.jl`](https://github.com/henry2004y/AMReX.jl).

Follows Koshkarov et al. (2020) (*"The multi-dimensional Hermite-discontinuous Galerkin method for the Vlasov-Maxwell equations"*) using a **nodal Gauss-Lobatto-Legendre (GLL)** tensor-product DG spatial discretization (no Fourier/spectral spatial discretization) with cubic artificial collisions and optional Viriato-style hypercollisions (Loureiro et al. 2015).

## Features

- **AW Hermite Velocity Expansion**: Multi-species shifted/scaled Hermite basis with precomputed symmetric tridiagonal streaming operators $A_\beta^s$ and exact characteristic upwind splittings $A_\beta^{s,\pm}$.
- **Nodal GLL Spatial DG ($P \ge 1$)**: Supports $N_{DG} = 0$ (finite-volume limit) through arbitrary-order GLL elements in 1D, 2D, and 3D, with pointwise Lorentz coupling $(\mathbf{E} + \mathbf{v} \times \mathbf{B})$ and selectable `:central` (energy-conserving) or `:upwind` Maxwell fluxes.
- **Conservation-Preserving Artificial Collisions**: Cubic collision operator (`CubicCollisions`) and Viriato-style hypercollisions (`HyperCollisions`), vanishing for modes $\zeta \le 2$ to preserve mass, momentum, and energy.
- **AMReX.jl Multi-Patch & MPI Parallelism**: Domain decomposition via `AMReX.AmrCore`, EM fields in `AMReX.MultiFab`s, velocity-innermost per-patch Julia arrays with chunked face-trace `MultiFab` MPI exchange, native/HDF5 plotfiles, `JLD2` checkpoints, and `WriteVTK` export.
- **Explicit RK Integrators**: `SSPRK3`, Bogacki-Shampine `BS32` (fixed & adaptive), `RK4`, and `RKF45`.

## Running Tests

```bash
# Single-rank unit, conservation, convergence, Whistler, and I/O tests
julia --project=LingXiaoHermite.jl -e 'using Pkg; Pkg.instantiate(); Pkg.test()'

# 2-rank MPI parity test
julia --project=LingXiaoHermite.jl -e '
using AMReX
mpi = getfield(AMReX.jlamrex_jll, Symbol(AMReX.jlamrex_jll.MPIPreferences.binary))
run(`$(mpi.mpiexec()) -n 2 env -u LD_LIBRARY_PATH $(Base.julia_cmd()) --project=LingXiaoHermite.jl LingXiaoHermite.jl/test/test_mpi_parity.jl`)
'
```
