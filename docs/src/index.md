```@meta
CurrentModule = LingXiaoHermite
```

# LingXiaoHermite.jl

**`LingXiaoHermite.jl`** (**灵鸮 / 凌霄**, *Língxiāo*) is a multi-dimensional (**1D3V / 2D3V / 3D3V**) asymmetrically-weighted (AW) **Hermite–Discontinuous Galerkin (DG) Vlasov–Maxwell** solver in Julia, built on top of [`AMReX.jl`](https://github.com/henry2004y/AMReX.jl).

Following **Koshkarov et al. (2020)** (*"The multi-dimensional Hermite-discontinuous Galerkin method for the Vlasov-Maxwell equations"*, SPS-DG) — while replacing modal triple-integral contractions with a **nodal Gauss-Lobatto-Legendre (GLL) tensor-product DG** discretization in physical space (no Fourier/spectral spatial discretization) — `LingXiaoHermite.jl` provides:

- **Intrinsic fluid–kinetic coupling**: low-order AW Hermite modes directly represent fluid density, current, and pressure while higher modes capture kinetic wave–particle resonances.
- **Exact algebraic moments & single-mode Maxwellians**: zero velocity-space quadrature is needed for $\rho$, $\mathbf{J}$, or kinetic energy, and any Maxwellian matched to $\alpha_\beta^s = \sqrt{2}\,v_{T\beta}^s$ is represented by a single mode $C_{0,0,0}^s$.
- **Arbitrary-order nodal GLL DG in 1D/2D/3D ($P \ge 1$)**: supports $N_{DG} = 0$ (finite-volume limit) through high-order GLL elements with exact characteristic upwind streaming fluxes and selectable `:central` (energy-conserving) or `:upwind` Maxwell fluxes.
- **Conservation-preserving artificial collisions**: cubic artificial collisions and Viriato-style hypercollisions (Loureiro et al. 2015), vanishing for modes $\zeta \le 2$ so species mass, momentum, and energy are strictly conserved.
- **AMReX.jl multi-patch & MPI parallelism**: `AmrCore` domain decomposition, zero-copy `MultiFab` `OffsetArray` views for $\mathbf{E}, \mathbf{B}, \mathbf{J}, \rho$, velocity-innermost per-patch Julia arrays with chunked face-trace `MultiFab` MPI exchange, native/HDF5 plotfiles, `JLD2` checkpoints, and `WriteVTK` export.

## Quick Example

```julia
using AMReX
using LingXiaoHermite

AMReX.amrex_init(false)
try
    # Koshkarov et al. (2020) Sec. 8.2: 1D3V Whistler instability
    sim = init_whistler_1d3v!(;
        Nx = 32, P = 3, Nv = (5, 5, 5), nu = 1.0,
        maxwell_flux = :central, stepper = :bs32,
    )
    run_simulation!(sim, 100.0; dt = 0.02, callbacks = [SummaryCallback(500)])
finally
    AMReX.amrex_finalize()
end
```
