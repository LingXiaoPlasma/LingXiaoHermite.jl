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
`maxwellian_hermite_coeff(n, m, p, density, V, vT, u, alpha)` evaluates the exact AW Hermite coefficients:
- When $\alpha_\beta^s = \sqrt{2}\,v_{T\beta}^s$, it uses the closed-form Koshkarov Eq. (104) generating formula.
- For general thermal widths $v_{T\beta}^s \ne \alpha_\beta^s / \sqrt{2}$ (e.g. off-center beams or counter-streaming two-stream distributions), it projects accurately via Gauss-Hermite quadrature.

## Artificial Collision Models

Collisionless phase-mixing cascades energy toward high Hermite modes (velocity-space filamentation), causing numerical recurrence if undamped. `LingXiaoHermite.jl` provides three collision models:

| Model | Formula | Conservation |
|---|---|---|
| `NoCollisions()` | $0$ | Exact mass, momentum, energy |
| `KoshkarovCubicCollisions(nu)` | $-\nu \sum_\beta \frac{\zeta(\zeta-1)(\zeta-2)}{N_{v\beta}(N_{v\beta}-1)(N_{v\beta}-2)} C_{n,m,p}^s$ | Exact mass, momentum, energy (vanishes for $\zeta \le 2$) |
| `HyperCollisions(nu_H, h; min_mode=3)` | $-\nu_H \sum_\beta \mathbf{1}_{\zeta \ge \text{min\_mode}} (\zeta / N_{v\beta})^h C_{n,m,p}^s$ | Exact mass, momentum, energy for `min_mode >= 3` |
