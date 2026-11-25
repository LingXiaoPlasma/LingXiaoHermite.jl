using Test
using Printf
using AMReX
using LingXiaoHermite

# Koshkarov et al. (2020) Sec. 8.1: Time-reversibility spatial convergence test
# Integrates forward to T, reverses v -> -v and B -> -B, integrates to 2T,
# and measures L2 error against the initial state for N_DG = 0, 1, 2 (P = 1, 2, 3).
function _time_reversibility_l2_error(Nx::Int, P::Int, flux::Symbol; T::Float64 = 0.2, dt::Float64 = 0.002)
    mi_me = 1836.0
    vTe = 0.125
    vTi = vTe / sqrt(mi_me)
    αe = (sqrt(2.0) * vTe, sqrt(2.0) * vTe, sqrt(2.0) * vTe)
    αi = (sqrt(2.0) * vTi, sqrt(2.0) * vTi, sqrt(2.0) * vTi)

    sp_e = HermiteSpecies(:e; q = -1.0, m = 1.0, Nv = (3, 3, 3), alpha = αe)
    sp_i = HermiteSpecies(:i; q =  1.0, m = mi_me, Nv = (3, 3, 3), alpha = αi)

    sim = HermiteSimulation(;
        dim = 1, N_cells = (Nx,), x_bounds = ((0.0, 1.0),),
        species = [sp_e, sp_i], P = P, max_grid_size = max(8, Nx ÷ 2),
        wpe_wce = 4.0, stepper = :rk4, maxwell_flux = flux,
    )
    init_fields!(sim; Bx = 1.0)
    init_maxwellian!(sim, 1; density = 1.0)
    init_maxwellian!(sim, 2; density = 1.0)

    # Smooth current perturbation Jz(x) = sin(2π x + 1) via C_{0,0,1}^e
    st_e = sim.species_states[1]
    dx = AMReX.cell_sizes(sim.grid, 0)
    ξ = sim.basis_f64.ξ
    c001_amp = sqrt(2.0) / (Float64(sp_e.q) * αe[1] * αe[2] * αe[3] * αe[3])
    for patch in st_e.patches
        C = patch.C
        rx = patch.rx
        @inbounds for ix in 1:length(rx), s in 1:P
            x = cell_node_coord(sim.grid.prob_lo[1], dx[1], first(rx) + ix - 1, ξ[s])
            C[1, 1, 2, s, ix, 1, 1] = c001_amp * sin(2π * x + 1.0)
        end
    end

    # Snapshot initial electron C and B
    C_init = [copy(p.C) for p in st_e.patches]
    nsteps = round(Int, T / dt)

    # Forward [0, T]
    for _ in 1:nsteps
        step!(sim; dt = dt)
    end
    # Reverse v -> -v, B -> -B
    reverse_time_state!(sim)
    # Backward [T, 2T]
    for _ in 1:nsteps
        step!(sim; dt = dt)
    end
    # Reverse back to compare with t = 0
    reverse_time_state!(sim)

    # L2 error of electron Hermite coefficients and E_z
    w_sp = spatial_node_weights(sim.basis_f64, Val(1))
    vol_x = 0.5 * dx[1]
    err_C2 = 0.0
    for (pi, patch) in enumerate(st_e.patches)
        C = patch.C
        C0 = C_init[pi]
        nx = length(patch.rx)
        @inbounds for ix in 1:nx, s in 1:P
            wt = w_sp[s] * vol_x
            for p in 1:4, m in 1:4, n in 1:4
                d = C[n, m, p, s, ix, 1, 1] - C0[n, m, p, s, ix, 1, 1]
                err_C2 += wt * d * d
            end
        end
    end
    err_E2 = 0.0
    AMReX.each_fab(sim.fields.Ez) do _, vbx, ez
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for k in rz, j in ry, i in rx, s in 1:P
            err_E2 += w_sp[s] * vol_x * ez[i, j, k, s]^2
        end
    end
    return sqrt(err_C2), sqrt(err_E2)
end

@testset "Spatial Convergence (Koshkarov Sec. 8.1 Time-Reversibility)" begin
    # Match Koshkarov Sec. 8.1 final time T = 1.0 so waves cross multiple cells
    for (P, Nx1, Nx2, expected_order) in ((1, 24, 48, 0.80), (2, 24, 48, 1.75), (3, 16, 32, 2.85))
        dt1 = P == 3 ? 0.005 : 0.004
        dt2 = 0.5 * dt1
        eC1, eE1 = _time_reversibility_l2_error(Nx1, P, :central; T = 1.0, dt = dt1)
        eC2, eE2 = _time_reversibility_l2_error(Nx2, P, :central; T = 1.0, dt = dt2)
        order_C = log2(eC1 / eC2)
        order_E = log2(eE1 / eE2)
        @test order_C > expected_order
        @test order_E > expected_order
    end

    # Upwind Maxwell flux convergence check for N_DG = 2 (P = 3)
    eC1, eE1 = _time_reversibility_l2_error(16, 3, :upwind; T = 1.0, dt = 0.005)
    eC2, eE2 = _time_reversibility_l2_error(32, 3, :upwind; T = 1.0, dt = 0.0025)
    @test log2(eC1 / eC2) > 2.7
    @test log2(eE1 / eE2) > 2.3
end
