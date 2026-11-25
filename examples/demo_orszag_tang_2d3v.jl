# ==============================================================================
# Koshkarov et al. (2020) Sec. 8.4: 2D3V Orszag-Tang Vortex Turbulence Benchmark
# ==============================================================================
using AMReX
using HermiteDG

AMReX.amrex_init(false)
try
    sim = init_orszag_tang_2d3v!(;
        Nx = 64, Ny = 64, P = 3, Nv = (7, 7, 7), nu = 1.0,
        max_grid_size = 16, maxwell_flux = :central, stepper = :bs32,
    )
    run_simulation!(sim, 10.0; dt = 0.05, callbacks = [SummaryCallback(20)])
finally
    AMReX.amrex_finalize()
end
