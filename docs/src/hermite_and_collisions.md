# AW Hermite Basis & Artificial Collisions

## Asymmetrically-Weighted (AW) Hermite Expansion

For each species $s$ with constant velocity shift $\mathbf{u}^s = (u_x^s, u_y^s, u_z^s)$ and thermal scale $\boldsymbol{\alpha}^s = (\alpha_x^s, \alpha_y^s, \alpha_z^s)$, define $\xi_\beta^s = (v_\beta - u_\beta^s) / \alpha_\beta^s$. The distribution function is expanded as:

$$f^s(\mathbf{x}, \mathbf{v}, t) = \sum_{n=0}^{N_{vx}} \sum_{m=0}^{N_{vy}} \sum_{p=0}^{N_{vz}} C_{n,m,p}^s(\mathbf{x}, t)\, \psi_n(\xi_x^s)\,\psi_m(\xi_y^s)\,\psi_p(\xi_z^s)$$

with biorthogonal basis functions $\psi_\zeta(\xi) = (\pi 2^\zeta \zeta!)^{-1/2} H_\zeta(\xi) e^{-\xi^2}$ and $\psi^\zeta(\xi) = (2^\zeta \zeta!)^{-1/2} H_\zeta(\xi)$ satisfying $\int \psi_\zeta(\xi)\psi^{\zeta'}(\xi)\,d\xi = \delta_{\zeta,\zeta'}$.

### Exact Algebraic Moments
- **Density**: $n^s = \alpha_x^s \alpha_y^s \alpha_z^s C_{0,0,0}^s$
- **Current density**: $J_\beta = \sum_s q^s \alpha_x^s \alpha_y^s \alpha_z^s \left(u_\beta^s C_{0,0,0}^s + \frac{\alpha_\beta^s}{\sqrt{2}} C_{\mathbf{e}_\beta}^s\right)$
- **Kinetic energy**: depends exclusively on $C_{0,0,0}^s$, $C_{\mathbf{e}_\beta}^s$, and $C_{2\mathbf{e}_\beta}^s$.

### Shifted & Anisotropic Maxwellian Projection
`maxwellian_hermite_coeff(n, m, p, density, V, vT, u, alpha)` and `fill_maxwellian_1d_coeffs!` evaluate the exact AW Hermite coefficients using the closed-form three-term recurrence (reducing to Koshkarov Eq. (104) when $\alpha_\beta^s = \sqrt{2}\,v_{T\beta}^s$, and handling general thermal widths $v_{T\beta}^s \ne \alpha_\beta^s / \sqrt{2}$ analytically via $r^2 = 2 v_{T\beta}^2 / \alpha_\beta^2 - 1$ with no quadrature error).

## Hermite Iterators & SW ↔ AW Conversion

`LingXiaoHermite.jl` provides zero-allocation, type-generic (`Float32`/`Float64`/`BigFloat`) three-term recurrence iterators inspired by `PlasmaBO.jl#73`:

- `NormalizedHermites(ξ, N)`: $h_n(\xi) = H_n(\xi)/\sqrt{2^n n!}$
- `AWHermiteFunctions(ξ, N)`: $\psi_n(\xi) = \pi^{-1/2} e^{-\xi^2} h_n(\xi)$ (with `isinf`/underflow guards preventing `0 * Inf = NaN` in extreme tails)
- `SWHermiteFunctions(ξ, N)`: $\phi_n(\xi) = e^{-\xi^2/2} h_n(\xi)$ (matching `PlasmaBO.WeightedHermites` at $\xi = \sqrt{2}(v - v_0)/w$)

When AW and symmetrically-weighted (SW) expansions share the same shift and $1/e$ width ($u = v_0$, $\alpha = w$), they are related by exact upper-triangular matrices built in $O(M^2)$ time:

- `hermite_sw_to_aw_matrix(M, FT)`: $S$ satisfying $h_l(\sqrt{2}\xi) = \sum_{n=0}^{l} S_{n,l}\,h_n(\xi)$
- `hermite_aw_to_sw_matrix(M, FT)`: $R = S^{-1}$ satisfying $h_n(\xi) = \sum_{l=0}^{n} R_{l,n}\,h_l(\sqrt{2}\xi)$

Because $S_{n,n} = 2^{n/2}$, converting very high SW orders amplifies floating-point roundoff by $2^{L/2}$. Because $S$ is upper-triangular, truncating SW at $L = M - 1$ would omit higher-order SW modes that feed down into lower AW modes. Projection via `:sw` therefore defaults to `min(max(M - 1, M + 15), 28)` in `Float64` (`min(max(M - 1, M + 7), 14)` in `Float32`) unless overridden with `sw_order`.

## General Non-Maxwellian & Tabulated VDF Projection

- `maxwellian_sum_coeffs(components, sp)`: exact closed-form AW coefficients for weighted sums of shifted anisotropic Maxwellians (two-stream, beam-plasma, core-halo).
- `project_vdf_1d(f, M, u, alpha; method=:sw)`: 1D projection using `:sw` (trapezoid SW projection + exact $S$-map), `:aw` (direct AW trapezoid), or `:gauss_hermite` (Golub–Welsch quadrature).
- `project_vdf(vx, vy, vz, F, sp; method=:aw)`: projects a 3D Cartesian table directly on its own velocity nodes (avoiding interpolation error).
- `project_vdf(f, sp; method=:sw)`: projects an arbitrary 3D callable `f(vx, vy, vz)` using separable contractions.
- `project_gyrotropic_vdf`: projects a 2D gyrotropic callable or table $F[i_\perp, i_\parallel]$ (using the mirrored trapezoid rule from `PlasmaBO.jl#73`) aligned with `b_hat`.
- `project_sw_gyrotropic_coeffs` / `extract_gyrotropic_sw_coeffs`: bidirectional conversion between normalized gyrotropic SW coefficients `c[l+1, m+1]` (`PlasmaBO.HermiteVDF` format) and 3D Cartesian AW Hermite coefficients (exact along coordinate-aligned $\hat{\mathbf{b}}$).
- `init_vdf!(sim, species_idx, ...; density=1.0)`: initializes a species on dense, sparse, or GPU states from a prototype array, callable, 3D Cartesian table, or 2D gyrotropic table (auto-inferring `b_hat` from the volume-weighted mean magnetic field in `sim.fields`, falling back to `(0, 0, 1)` when zero).

## Optional `PlasmaPopulations.jl` & `PlasmaBO.jl` Coupling

Loading `PlasmaPopulations` activates `LingXiaoHermitePlasmaPopulationsExt`, enabling `init_vdf!(sim, sp_idx, vdf)` / `project_vdf(vdf, sp)` for `BiMaxwellian` (exact closed-form when axis-aligned), `CartesianGridVDF`, `GyrotropicGridVDF`, `ProductBiKappa`, `DoryGuestHarris`, `GaussianRing`, `Oriented`, and `Population`, plus `to_plasma(sim)` via `LingXiaoBase.HermiteUnits`.

Loading both `PlasmaBO` and `PlasmaPopulations` additionally activates `LingXiaoHermitePlasmaBOExt`, enabling `init_vdf!(sim, sp_idx, h::HermiteVDF)`, `to_hermite_vdf(C_slice, sp; b_hat, v_scale)`, and `to_plasma(sim, Val(:hermite))` for direct dispersion analysis with `PlasmaBO.BOHH`.

## Artificial Collision Models

Collisionless phase-mixing cascades energy toward high Hermite modes (velocity-space filamentation), causing numerical recurrence if undamped. `LingXiaoHermite.jl` provides three collision models:

| Model | Formula | Conservation |
|---|---|---|
| `NoCollisions()` | $0$ | Exact mass, momentum, energy |
| `CubicCollisions(nu)` | $-\nu \sum_\beta \frac{\zeta(\zeta-1)(\zeta-2)}{N_{v\beta}(N_{v\beta}-1)(N_{v\beta}-2)} C_{n,m,p}^s$ | Exact mass, momentum, energy (vanishes for $\zeta \le 2$) |
| `HyperCollisions(nu_H, h; min_mode=3)` | $-\nu_H \sum_\beta \mathbf{1}_{\zeta \ge \text{min\_mode}} (\zeta / N_{v\beta})^h C_{n,m,p}^s$ | Exact mass, momentum, energy for `min_mode >= 3` |
