# Runnable Demos & Koshkarov Benchmarks

`LingXiaoHermite.jl` includes 9 runnable examples under `examples/` — covering all four **Koshkarov et al. (2020)** Sec. 8 Vlasov–Maxwell benchmarks and five plasma physics demos ported directly from [`LingXiaoBoltzX.jl`](https://github.com/LingXiaoPlasma/LingXiaoBoltzX.jl).

All ported examples support `HERMITEDG_EXAMPLE_STEPS=N` for fast smoke-mode runs.

## Ported Demos (Shared with `LingXiaoBoltzX.jl`)

| Script | Physics | Dimension | Key Observable |
|---|---|---|---|
| `examples/demo_velocity_rotation.jl` | Off-center Maxwellian gyration in $B_z = B_0$ | 1D2V (`Nv=(14,14,0)`) | Exact cyclotron orbit $(u_0 \cos t, -u_0 \sin t)$ |
| `examples/demo_landau_damping.jl` | Collisionless Langmuir wave damping (1D Ampère = Vlasov–Poisson) | 1D1V (`Nvx=32`) | $\omega_r \approx 1.4156$, $\gamma_L \approx -0.1533$ |
| `examples/demo_two_stream.jl` | Counter-streaming beam instability & BGK vortex | 1D1V (`Nvx=36`) | Exponential $W_E$ growth & saturation at $t \approx 13.3$ |
| `examples/demo_alfven_wave.jl` | Finite-amplitude circularly polarized Alfvén wave (2-species) | 1D3V (`Nv=(4,4,4)`) | Energy conservation & wave propagation |
| `examples/demo_pcai.jl` | Proton Cyclotron Anisotropy Instability ($T_{\perp i}/T_{\parallel i} = 3$) | 1D3V (`Nv=(5,5,5)`) | Full-kinetic 2-species ion cyclotron instability |

## Koshkarov et al. (2020) Vlasov–Maxwell Benchmarks

| Script | Paper Section | Dimension | Key Diagnostic |
|---|---|---|---|
| `examples/demo_time_reversal_convergence.jl` | Sec. 8.1 (Time-reversal spatial convergence, Figs. 3–4 & Table 1) | 1D3V | $L_2$ error vs. DOF for $N_{\text{DG}}=0..3$, `:central` & `:upwind` |
| `examples/demo_whistler_1d3v.jl` | Sec. 8.2 (Whistler instability, $m_i/m_e = 1836$, Fig. 5) | 1D3V | $|\hat{B}_z(1)|$ vs. $\gamma = 0.035$ & energy partition |
| `examples/demo_tearing_2d3v.jl` | Sec. 8.3 (Double Harris-sheet tearing, 4 species, Figs. 6–7) | 2D3V | Half-domain $\hat{B}(0,1)$ growth & $J_z(x,y)$ + $\psi$ contours |
| `examples/demo_orszag_tang_2d3v.jl` | Sec. 8.4 (Orszag–Tang turbulence, $t_A = 500$, Figs. 8, 10–11) | 2D3V | Thin current sheets $J_z(x,y)$, $P_B(k)$ spectrum & $\Delta E/E_{\text{pert}}$ |

## Running Any Demo

```bash
# Full run (set OMP_NUM_THREADS=1 when using multiple Julia threads)
OMP_NUM_THREADS=1 julia --project=LingXiaoHermite.jl -t auto LingXiaoHermite.jl/examples/demo_landau_damping.jl

# Regenerate all 8 documentation figures with CairoMakie
OMP_NUM_THREADS=1 julia --project=LingXiaoHermite.jl/docs -t auto LingXiaoHermite.jl/docs/generate_figures.jl

# Fast smoke run (10 steps)
HERMITEDG_EXAMPLE_STEPS=10 julia --project=LingXiaoHermite.jl LingXiaoHermite.jl/examples/demo_two_stream.jl
```

## Demo Figures

### Velocity Space Gyration
![](assets/figures/fig_demo_velocity_rotation.png)

### Collisionless Kinetic Landau Damping
![](assets/figures/fig_demo_landau_damping.png)

### Counter-Streaming Two-Stream Instability
![](assets/figures/fig_demo_two_stream.png)

### Circularly Polarized Alfvén Wave
![](assets/figures/fig_demo_alfven_wave.png)

### Proton Cyclotron Anisotropy Instability (PCAI)
![](assets/figures/fig_demo_pcai.png)

### Koshkarov Sec. 8.1 — Time-Reversal Spatial Convergence
![](assets/figures/fig_demo_time_reversal_convergence.png)

### Koshkarov Sec. 8.2 — 1D3V Whistler Instability
![](assets/figures/fig_demo_whistler_1d3v.png)

### Koshkarov Sec. 8.3 — 2D3V Double Harris-Sheet Tearing
![](assets/figures/fig_demo_tearing_2d3v.png)

### Koshkarov Sec. 8.4 — 2D3V Orszag–Tang Turbulence
![](assets/figures/fig_demo_orszag_tang_2d3v.png)
