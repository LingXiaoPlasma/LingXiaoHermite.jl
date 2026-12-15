# Getting Started

## Installation

`LingXiaoHermite.jl` depends on [`AMReX.jl`](https://github.com/henry2004y/AMReX.jl) (registered in Julia `General`). From the workspace root:

```bash
julia --project=LingXiaoHermite.jl -e 'using Pkg; Pkg.instantiate()'
```

## Running the Test Suite

Run the full single-rank test suite (basis/Hermite unit tests, 1D/2D/3D conservation, Koshkarov Sec. 8.1 spatial convergence, Koshkarov Sec. 8.2 Whistler instability, and I/O/checkpointing):

```bash
julia --project=LingXiaoHermite.jl -e 'using Pkg; Pkg.test()'
```

Run the 2-rank MPI parity test using the MPI launcher bundled with `jlamrex_jll`:

```bash
julia --project=LingXiaoHermite.jl -e '
using AMReX
mpi = getfield(AMReX.jlamrex_jll, Symbol(AMReX.jlamrex_jll.MPIPreferences.binary))
run(`$(mpi.mpiexec()) -n 2 env -u LD_LIBRARY_PATH $(Base.julia_cmd()) --project=LingXiaoHermite.jl LingXiaoHermite.jl/test/test_mpi_parity.jl`)
'
```

## Building a Custom Simulation

1. **Define plasma species** with `HermiteSpecies`, specifying normalized charge `q`, mass `m`, Hermite truncation `Nv = (Nvx, Nvy, Nvz)`, optional shift `u`, thermal scale `alpha`, and artificial collision model (`NoCollisions()`, `KoshkarovCubicCollisions(nu)`, or `HyperCollisions(nu_H, h)`).
2. **Construct `HermiteSimulation`** with spatial dimension `dim ∈ {1, 2, 3}`, element counts `N_cells`, domain bounds `x_bounds`, GLL node count `P = N_DG + 1`, frequency ratio `wpe_wce = ωpe / ωce`, Maxwell flux (`:central` or `:upwind`), and RK stepper (`:ssprk3`, `:bs32`, `:rk4`, `:rkf45`).
3. **Initialize fields and species** with `init_fields!` and `init_maxwellian!`.
4. **Integrate in time** using `step!` or `run_simulation!` with `SummaryCallback`, `PlotfileCallback`, and `CheckpointCallback`.

```julia
using AMReX, LingXiaoHermite

AMReX.amrex_init(false)
try
    sp_e = HermiteSpecies(:e; q = -1.0, m = 1.0, Nv = (5, 5, 5), alpha = (0.2, 0.2, 0.2),
                          collisions = KoshkarovCubicCollisions(0.5))
    sp_i = HermiteSpecies(:i; q =  1.0, m = 25.0, Nv = (5, 5, 5), alpha = (0.04, 0.04, 0.04),
                          collisions = KoshkarovCubicCollisions(0.5))

    sim = HermiteSimulation(;
        dim = 2, N_cells = (16, 16), x_bounds = ((0.0, 2π), (0.0, 2π)),
        species = [sp_e, sp_i], P = 3, max_grid_size = 8,
        wpe_wce = 2.0, stepper = :bs32, maxwell_flux = :central,
    )
    init_fields!(sim; Bz = 1.0, Bx = (x, y, z) -> 0.05 * sin(y))
    init_maxwellian!(sim, 1; density = 1.0)
    init_maxwellian!(sim, 2; density = 1.0)

    run_simulation!(sim, 1.0; callbacks = [SummaryCallback(20)])
finally
    AMReX.amrex_finalize()
end
```
