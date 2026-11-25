# ==============================================================================
# Koshkarov et al. (2020) Sec. 8.2: 1D3V Whistler Instability Benchmark
# ==============================================================================
using AMReX
using HermiteDG
using Printf

AMReX.amrex_init(false)
try
    sim = init_whistler_1d3v!(;
        Nx = 50, P = 3, Nv = (9, 9, 9), nu = 1.0,
        max_grid_size = 25, maxwell_flux = :central, stepper = :bs32,
    )
    run_simulation!(sim, 300.0; dt = 0.02, callbacks = [SummaryCallback(500)])
finally
    AMReX.amrex_finalize()
end
