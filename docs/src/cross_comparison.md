# Cross-Comparison with `LingXiaoBoltzX.jl`

Because both **`LingXiaoHermite.jl`** (AW Hermite velocity expansion + nodal GLL spatial DG) and **`LingXiaoBoltzX.jl`** (6D phase-space GLL velocity-grid DG + nodal GLL spatial DG) share the same [`AMReX.jl`](https://github.com/henry2004y/AMReX.jl) backend, we can directly cross-compare them on identical initial conditions using `examples/cross_compare_lingxiaoboltzx.jl`:

```bash
julia LingXiaoHermite.jl/examples/cross_compare_lingxiaoboltzx.jl
```

## Head-to-Head Benchmark Results

| Metric | `LingXiaoHermite.jl` (AW Hermite) | `LingXiaoBoltzX.jl` (Velocity-Grid DG) | Reference |
|---|---|---|---|
| **Gyration $\|u(2\pi) - u_0\|$** | `3.925e-07` | `1.287e-03` | `0` |
| **Gyration wall time** | `2.156 s` | `0.285 s` | — |
| **Landau damping $\gamma_L$** | `-0.1575` | `-0.1582` | `-0.1533` |
| **Landau frequency $\omega_r$** | `1.4121` | `1.4129` | `1.4156` |
| **Landau wall time** | `4.084 s` | `6.799 s` | — |
| **Two-stream $\max W_E$** | `1.2471` | `1.1298` | `~1.2–1.5` |
| **Two-stream $t_{\text{sat}}$** | `13.34` | `13.62` | `~13–14` |
| **Two-stream wall time** | `7.078 s` | `11.810 s` | — |

## Key Takeaways

1. **Velocity-Space Gyration**: AW Hermite preserves low-order velocity moments algebraically with zero velocity-domain truncation error, achieving **~3,280× smaller** bulk-velocity orbit error than the bounded velocity-grid DG discretization.
2. **Collisionless Landau Damping**: Using 1D Ampère's law ($\partial_t E_x = -J_x$, mathematically equivalent to 1D Vlasov–Poisson without an elliptic solve) and 33 AW Hermite modes with `KoshkarovCubicCollisions(0.5)`, `LingXiaoHermite.jl` agrees with `LingXiaoBoltzX.jl` to **< 0.5%** on both $\gamma_L$ and $\omega_r$ while running **1.66× faster**.
3. **Two-Stream Instability**: `LingXiaoHermite.jl` reproduces the nonlinear saturation time ($13.34$ vs $13.62$) and electrostatic energy peak ($1.247$ vs $1.130$) while running **1.67× faster** than the velocity-grid DG solver (`7.08 s` vs `11.81 s`), using 37 1D1V Hermite modes without a positivity limiter or Poisson solve.
4. **Complementary Regimes**: `LingXiaoHermite.jl` excels for near-Maxwellian / weakly-to-moderately non-Maxwellian multi-species Vlasov–Maxwell plasmas (fluid–kinetic coupling, whistler/tearing/turbulence), whereas `LingXiaoBoltzX.jl` excels when strict VDF positivity ($f \ge 0$), strongly non-Maxwellian multi-beam/ring distributions, or 2:1 spatial AMR + hybrid fluid-electron timescales are required.
