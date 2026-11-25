# Mathematical Formulation & AMReX Architecture

## Normalized Vlasov–Maxwell System

Following Koshkarov et al. (2020), Eqs. (1)–(7), time is normalized to $\omega_{pe}^{-1}$, velocity to $c$, space to the electron inertial length $d_e = c/\omega_{pe}$, magnetic field to $B_0$, electric field to $c B_0$, charge to $e$, and mass to $m_e$. Let $\Omega \equiv \omega_{pe}/\omega_{ce}$ (`wpe_wce`):

$$\frac{\partial f^s}{\partial t} + \mathbf{v} \cdot \nabla_x f^s + \frac{q^s}{m^s \Omega} (\mathbf{E} + \mathbf{v} \times \mathbf{B}) \cdot \nabla_v f^s = \mathcal{C}[f^s]$$

$$\frac{\partial \mathbf{E}}{\partial t} - \nabla_x \times \mathbf{B} = -\Omega \mathbf{J}, \qquad \frac{\partial \mathbf{B}}{\partial t} + \nabla_x \times \mathbf{E} = \mathbf{0}$$

## Nodal GLL Discontinuous Galerkin Discretization

In each Cartesian spatial element $I = (i, j, k)$ of size $(\Delta x, \Delta y, \Delta z)$, fields and Hermite coefficients are represented at $P^{ND}$ tensor-product Gauss-Lobatto-Legendre (GLL) nodes ($P = N_{DG} + 1 \ge 1$, including the $P = 1$ finite-volume limit).

Using the Summation-by-Parts (SBP) strong form along each active spatial axis $\beta \in \{x, y, z\}$:

### Vlasov Streaming
- **Volume derivative**: $-\frac{2}{\Delta\beta} \sum_{\gamma=1}^{P} D_{\alpha_\beta, \gamma} (A_\beta^s \mathbf{C}_\gamma)$, where $A_\beta^s$ is the 3-point symmetric tridiagonal AW Hermite streaming operator.
- **Characteristic upwind face penalties** (one dense $M_\beta \times M_\beta$ matrix-vector product per face):
  - Right face ($\alpha_\beta = P$): $-\frac{2}{\Delta\beta\, w_P} A_\beta^{s,-} (\mathbf{C}_{i+1, 1} - \mathbf{C}_{i, P})$
  - Left face ($\alpha_\beta = 1$): $+\frac{2}{\Delta\beta\, w_1} A_\beta^{s,+} (\mathbf{C}_{i-1, P} - \mathbf{C}_{i, 1})$

### Maxwell Curl Equations
Writing $\mathbf{U} = (\mathbf{E}, \mathbf{B})^T$ with directional fluxes $F_\beta \mathbf{U} = (-\mathbf{e}_\beta \times \mathbf{B},\; \mathbf{e}_\beta \times \mathbf{E})^T$ and exact characteristic dissipation $|F_\beta|\mathbf{U} = (\mathbf{E}_\perp, \mathbf{B}_\perp)^T$:
- **Central flux** (`maxwell_flux = :central`, $\tau = 0$): strictly conserves semi-discrete electromagnetic + kinetic energy under periodic BCs and yields optimal $N_{DG}+1$ spatial convergence.
- **Upwind flux** (`maxwell_flux = :upwind`, $\tau = 1$): adds transverse jump dissipation $-\frac{\tau}{2} |F_\beta|(\mathbf{U}^+ - \mathbf{U}^-)$ for enhanced high-$k$ stability.

## AMReX.jl Memory & Communication Layout

- **Spatial mesh**: `HermiteGrid{ND}` wraps `AMReX.AmrCore` (`max_level = 0`), decomposing the domain into patches of size `max_grid_size` distributed across MPI ranks.
- **Electromagnetic fields & moments**: `Ex, Ey, Ez, Bx, By, Bz` (`nghost = 1`) and `Jx, Jy, Jz, rho` (`nghost = 0`) live in AMReX `MultiFab`s with `ncomp = P^ND` and zero-copy 4D `OffsetArray` views via `AMReX.each_fab`.
- **Hermite coefficients**: Each species stores per-patch contiguous Julia arrays `C::Array{FT, 7}` of shape `(Mx, My, Mz, P^ND, nx, ny, nz)` (velocity modes innermost for SIMD vectorization of the Lorentz and streaming kernels). Only the $P^{ND-1}$ boundary face traces are packed into a chunked AMReX face-trace `MultiFab` and exchanged across patches and MPI ranks via `AMReX.fill_boundary!`.
