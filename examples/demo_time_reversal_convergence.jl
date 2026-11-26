# ==============================================================================
# Koshkarov et al. (2020) Sec. 8.1: Time-Reversal Spatial Accuracy Test
# ==============================================================================
# Integrates the collisionless Vlasov-Maxwell system forward from t = 0 to t = T,
# reverses (f(x, v) -> f(x, -v), B -> -B), and integrates backward from T to 2T
# using 5th-order RKF45 to isolate spatial DG discretization errors.
#
# Reproduces Koshkarov Figs. 3-4 & Table 1 in 1D3V at small cost:
# - :central Maxwell flux -> order N_DG + 1 for f_e, E, and B
# - :upwind  Maxwell flux -> order N_DG + 1 for f_e, ~N_DG + 1/2 for E and B

include(joinpath(@__DIR__, "example_utils.jl"))

using AMReX
using LingXiaoHermite
using Printf

function _time_reversal_error(Nx::Int, P::Int, flux::Symbol; T::Float64 = 0.2, dt::Float64 = 1.0e-3)
    mi_me = 1836.0
    vTe = (0.125, 0.125, 0.125)
    vTi = ntuple(_ -> 0.125 / sqrt(mi_me), Val(3))
    αe = ntuple(d -> sqrt(2.0) * vTe[d], Val(3))
    αi = ntuple(d -> sqrt(2.0) * vTi[d], Val(3))

    sp_e = HermiteSpecies(:e; q = -1.0, m = 1.0, Nv = (3, 3, 3), alpha = αe, collisions = NoCollisions())
    sp_i = HermiteSpecies(:i; q = 1.0, m = mi_me, Nv = (3, 3, 3), alpha = αi, collisions = NoCollisions())

    sim = HermiteSimulation(;
        dim = 1, N_cells = (Nx,), x_bounds = ((0.0, 1.0),),
        species = [sp_e, sp_i], P = P, max_grid_size = Nx,
        wpe_wce = 4.0, stepper = :rkf45, maxwell_flux = flux,
    )
    init_fields!(sim; Bx = 1.0)
    init_maxwellian!(sim, 1; density = 1.0)
    init_maxwellian!(sim, 2; density = 1.0)

    # Seed Jz(x) = sin(2π x + 1) via C_{0,0,1}^e (1D3V version of Koshkarov Sec. 8.1)
    st_e = sim.species_states[1]
    dx = AMReX.cell_sizes(sim.grid, 0)[1]
    ξ = sim.basis_f64.ξ
    c001_amp = sqrt(2.0) / (Float64(sp_e.q) * αe[1] * αe[2] * αe[3] * αe[3])
    for patch in st_e.patches
        C = patch.C
        rx = patch.rx
        @inbounds for ix in 1:length(rx), s in 1:P
            x = cell_node_coord(sim.grid.prob_lo[1], dx, first(rx) + ix - 1, ξ[s])
            C[1, 1, 2, s, ix, 1, 1] = c001_amp * sin(2π * x + 1.0)
        end
    end
    compute_moments!(sim.fields, sim.species_states, sim.grid)

    # Save exact initial state
    C_e0 = [copy(p.C) for p in st_e.patches]
    _, Ex0 = extract_1d_field(sim.fields.Ex, sim.basis_f64, sim.grid)
    _, Ey0 = extract_1d_field(sim.fields.Ey, sim.basis_f64, sim.grid)
    _, Ez0 = extract_1d_field(sim.fields.Ez, sim.basis_f64, sim.grid)
    _, Bx0 = extract_1d_field(sim.fields.Bx, sim.basis_f64, sim.grid)
    _, By0 = extract_1d_field(sim.fields.By, sim.basis_f64, sim.grid)
    _, Bz0 = extract_1d_field(sim.fields.Bz, sim.basis_f64, sim.grid)

    n_half = example_steps(max(1, round(Int, T / dt)))
    dt_use = smoke_mode() ? dt : T / n_half

    for _ in 1:n_half
        step!(sim; dt = dt_use)
    end
    reverse_time_state!(sim)
    for _ in 1:n_half
        step!(sim; dt = dt_use)
    end
    reverse_time_state!(sim)

    # L2 errors (GLL quadrature weighted)
    w = sim.basis_f64.w
    err_fe2 = 0.0
    for (pi, patch) in enumerate(st_e.patches)
        C = patch.C
        C0 = C_e0[pi]
        nx = length(patch.rx)
        @inbounds for ix in 1:nx, s in 1:P
            wt = 0.5 * dx * w[s]
            for p in axes(C, 3), m in axes(C, 2), n in axes(C, 1)
                d = C[n, m, p, s, ix, 1, 1] - C0[n, m, p, s, ix, 1, 1]
                err_fe2 += wt * d * d
            end
        end
    end
    _, Ex1 = extract_1d_field(sim.fields.Ex, sim.basis_f64, sim.grid)
    _, Ey1 = extract_1d_field(sim.fields.Ey, sim.basis_f64, sim.grid)
    _, Ez1 = extract_1d_field(sim.fields.Ez, sim.basis_f64, sim.grid)
    _, Bx1 = extract_1d_field(sim.fields.Bx, sim.basis_f64, sim.grid)
    _, By1 = extract_1d_field(sim.fields.By, sim.basis_f64, sim.grid)
    _, Bz1 = extract_1d_field(sim.fields.Bz, sim.basis_f64, sim.grid)

    wts = repeat(0.5 * dx .* collect(w), Nx)
    err_E = sqrt(sum(wts .* ((Ex1 .- Ex0) .^ 2 .+ (Ey1 .- Ey0) .^ 2 .+ (Ez1 .- Ez0) .^ 2)))
    err_B = sqrt(sum(wts .* ((Bx1 .- Bx0) .^ 2 .+ (By1 .- By0) .^ 2 .+ (Bz1 .- Bz0) .^ 2)))
    return (; dof = Nx * P, err_fe = sqrt(err_fe2), err_E = err_E, err_B = err_B)
end

function run_demo_time_reversal_convergence(;
        Nx_list = [8, 16, 32, 64],
        P_list = [1, 2, 3, 4],
        T::Real = 0.2,
        dt::Real = 1.0e-3,
    )
    results = Dict{Tuple{Symbol, Int}, NamedTuple}()
    for flux in (:central, :upwind), P in P_list
        dofs = Int[]; e_fe = Float64[]; e_E = Float64[]; e_B = Float64[]
        for Nx in Nx_list
            # Ensure CFL stability for high P and large Nx
            dt_safe = min(Float64(dt), 0.35 / ((2 * (P - 1) + 1) * Nx))
            r = _time_reversal_error(Nx, P, flux; T = Float64(T), dt = dt_safe)
            push!(dofs, r.dof); push!(e_fe, r.err_fe); push!(e_E, r.err_E); push!(e_B, r.err_B)
        end
        ord_fe = log(e_fe[end - 1] / e_fe[end]) / log(dofs[end] / dofs[end - 1])
        ord_E = log(e_E[end - 1] / e_E[end]) / log(dofs[end] / dofs[end - 1])
        ord_B = log(e_B[end - 1] / e_B[end]) / log(dofs[end] / dofs[end - 1])
        results[(flux, P)] = (; dofs, err_fe = e_fe, err_E = e_E, err_B = e_B, ord_fe, ord_E, ord_B)
    end
    return (; P_list = collect(P_list), Nx_list = collect(Nx_list), results = results)
end

if abspath(PROGRAM_FILE) == @__FILE__
    !AMReX.amrex_initialized() && AMReX.amrex_init(false)
    try
        res = run_demo_time_reversal_convergence()
        println("Koshkarov Sec. 8.1 Time-Reversal Spatial Convergence Orders (N_DG = P - 1):")
        for flux in (:central, :upwind)
            println("  Flux = :$flux")
            for P in res.P_list
                r = res.results[(flux, P)]
                @printf("    N_DG=%d (P=%d):  f_e=%.2f   E=%.2f   B=%.2f\n", P - 1, P, r.ord_fe, r.ord_E, r.ord_B)
            end
        end
    finally
        AMReX.amrex_finalize()
    end
end
