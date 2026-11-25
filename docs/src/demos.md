# Runnable Demos & Koshkarov Benchmarks

`HermiteDG.jl` includes 8 runnable examples under `examples/` — covering both the three **Koshkarov et al. (2020)** Vlasov–Maxwell benchmarks and five plasma physics demos ported directly from [`LingXiaoXDG.jl`](https://github.com/henry2004y/LingXiaoXDG.jl).

All ported examples support `HERMITEDG_EXAMPLE_STEPS=N` for fast smoke-mode runs.

## Ported Demos (Shared with `LingXiaoXDG.jl`)

| Script | Physics | Dimension | Key Observable |
|---|---|---|---|
| `examples/demo_velocity_rotation.jl` | Off-center Maxwellian gyration in $B_z = B_0$ | 1D2V (`Nv=(14,14,0)`) | Exact cyclotron orbit $(u_0 \cos t, -u_0 \sin t)$ |
| `examples/demo_landau_damping.jl` | Collisionless Langmuir wave damping (1D Ampère = Vlasov–Poisson) | 1D1V (`Nvx=32`) | $\omega_r \approx 1.4156$, $\gamma_L \approx -0.1533$ |
| `examples/demo_two_stream.jl` | Counter-streaming beam instability & BGK vortex | 1D1V (`Nvx=36`) | Exponential $W_E$ growth & saturation at $t \approx 13.3$ |
| `examples/demo_alfven_wave.jl` | Finite-amplitude circularly polarized Alfvén wave (2-species) | 1D3V (`Nv=(4,4,4)`) | Energy conservation & wave propagation |
| `examples/demo_pcai.jl` | Proton Cyclotron Anisotropy Instability ($T_{\perp i}/T_{\parallel i} = 3$) | 1D3V (`Nv=(5,5,5)`) | Full-kinetic 2-species ion cyclotron instability |

## Koshkarov et al. (2020) Vlasov–Maxwell Benchmarks

| Script | Paper Section | Dimension | Initializer |
|---|---|---|---|
| `examples/demo_whistler_1d3v.jl` | Sec. 8.2 (Whistler instability, $m_i/m_e = 1836$) | 1D3V | `init_whistler_1d3v!` |
| `examples/demo_tearing_2d3v.jl` | Sec. 8.3 (Double Harris-sheet tearing, 4 species) | 2D3V | `init_tearing_2d3v!` |
| `examples/demo_orszag_tang_2d3v.jl` | Sec. 8.4 (Orszag–Tang plasma turbulence, 2 species) | 2D3V | `init_orszag_tang_2d3v!` |

## Running Any Demo

```bash
# Full run (set OMP_NUM_THREADS=1 when using multiple Julia threads)
OMP_NUM_THREADS=1 julia --project=HermiteDG.jl -t auto HermiteDG.jl/examples/demo_landau_damping.jl

# Regenerate all 8 documentation figures with CairoMakie
OMP_NUM_THREADS=1 julia --project=HermiteDG.jl/docs -t auto HermiteDG.jl/docs/generate_figures.jl

# Fast smoke run (10 steps)
HERMITEDG_EXAMPLE_STEPS=10 julia --project=HermiteDG.jl HermiteDG.jl/examples/demo_two_stream.jl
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

### Koshkarov Sec. 8.2 — 1D3V Whistler Instability
![](assets/figures/fig_demo_whistler_1d3v.png)

### Koshkarov Sec. 8.3 — 2D3V Double Harris-Sheet Tearing
![](assets/figures/fig_demo_tearing_2d3v.png)

### Koshkarov Sec. 8.4 — 2D3V Orszag–Tang Turbulence
![](assets/figures/fig_demo_orszag_tang_2d3v.png)
