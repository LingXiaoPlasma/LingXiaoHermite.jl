# LingXiaoHermite.jl Demonstration 5: Proton Cyclotron Anisotropy Instability (PCAI)
# Ported from LingXiaoBoltzX.jl/examples/demo_pcai.jl (full-kinetic 2-species version)
#
# Physics: Bi-Maxwellian proton plasma (β_∥i = 1, T_⊥i/T_∥i = 3, kd_i = 2π/10.5)
# with isotropic neutralizing electrons in guide field Bx = 1. Left-hand
# electromagnetic ion-cyclotron waves grow (γ/Ω_ci ≈ 0.1621) and relax proton
# temperature anisotropy toward the marginal stability threshold P_⊥/P_∥ ≈ 1.8.

include(joinpath(@__DIR__, "example_utils.jl"))

using AMReX
using LingXiaoHermite
using Statistics: mean

function setup_pcai_demo(;
        Nx::Integer = 16,
        Nv::NTuple{3, Integer} = (7, 7, 7),
        P::Integer = 3,
        beta_par::Real = 1.0,
        anisotropy::Real = 3.0,
        mi_me::Real = 25.0,
        wpe_wce::Real = 2.0,
        amp::Real = 1.0e-3,
        handedness::Int = 1,
        counter_propagating::Bool = true,
        nu::Real = 1.0,
        FT::Type = Float64,
    )
    # Ion inertial length d_i = √(mi/me) d_e; match kd_i = 2π / 10.5 from FLEKS/LingXiaoBoltzX
    di = sqrt(Float64(mi_me))
    L = 10.5 * di
    k = 2π / L
    va = (1.0 / Float64(wpe_wce)) / di
    vTi_par = va * sqrt(0.5 * Float64(beta_par))
    vTi_perp = vTi_par * sqrt(Float64(anisotropy))
    vTe = vTi_par * sqrt(Float64(mi_me))

    αi = (sqrt(2.0) * vTi_par, sqrt(2.0) * vTi_perp, sqrt(2.0) * vTi_perp)
    αe = (sqrt(2.0) * vTe, sqrt(2.0) * vTe, sqrt(2.0) * vTe)
    coll = nu > 0 ? KoshkarovCubicCollisions(nu) : NoCollisions()

    sp_e = HermiteSpecies(:e; q = -1.0, m = 1.0, Nv = (Int(Nv[1]), Int(Nv[2]), Int(Nv[3])), alpha = αe, collisions = coll, FT = FT)
    sp_i = HermiteSpecies(:i; q =  1.0, m = Float64(mi_me), Nv = (Int(Nv[1]), Int(Nv[2]), Int(Nv[3])), alpha = αi, collisions = coll, FT = FT)

    sim = HermiteSimulation(;
        dim = 1, N_cells = (Int(Nx),), x_bounds = ((0.0, L),),
        species = [sp_e, sp_i], P = Int(P), max_grid_size = max(4, Int(Nx) ÷ 2),
        wpe_wce = Float64(wpe_wce), stepper = :bs32, maxwell_flux = :central,
    )

    a = Float64(amp)
    h = Float64(handedness)
    if counter_propagating
        # Linearly polarized standing perturbation = equal +x and -x circular modes
        By_fn = (x, y, z) -> sqrt(2.0) * a * cos(k * x)
        Bz_fn = 0.0
        Vy_i  = 0.0
        Vz_i  = (x, y, z) -> -sqrt(2.0) * h * va * a * sin(k * x)
        Ey_fn = (x, y, z) -> -sqrt(2.0) * h * va * a * sin(k * x) # -(-Vz * Bx) = Vz * Bx
        Ez_fn = 0.0
        # Match initial current Jz = ∂x By / (ωpe/ωce) so ∂t Ez(0) = 0
        Vy_e  = 0.0
        Vz_e  = (x, y, z) -> -sqrt(2.0) * h * va * a * sin(k * x) + (sqrt(2.0) * k * a / Float64(wpe_wce)) * sin(k * x)
    else
        # Single circularly polarized traveling perturbation
        By_fn = (x, y, z) -> a * cos(k * x)
        Bz_fn = (x, y, z) -> h * a * sin(k * x)
        Vy_i  = (x, y, z) -> -va * a * cos(k * x)
        Vz_i  = (x, y, z) -> -h * va * a * sin(k * x)
        Ey_fn = (x, y, z) -> -h * va * a * sin(k * x)
        Ez_fn = (x, y, z) ->  va * a * cos(k * x)
        # Match J = (∇ × B) / (ωpe/ωce): Jy = -∂x Bz / Ω, Jz = ∂x By / Ω
        Vy_e  = (x, y, z) -> -va * a * cos(k * x) + (h * k * a / Float64(wpe_wce)) * cos(k * x)
        Vz_e  = (x, y, z) -> -h * va * a * sin(k * x) + (k * a / Float64(wpe_wce)) * sin(k * x)
    end

    init_fields!(sim; Bx = 1.0, By = By_fn, Bz = Bz_fn, Ey = Ey_fn, Ez = Ez_fn)
    init_maxwellian!(sim, 1; density = 1.0, Vy = Vy_e, Vz = Vz_e)
    init_maxwellian!(sim, 2; density = 1.0, Vy = Vy_i, Vz = Vz_i)
    compute_moments!(sim.fields, sim.species_states, sim.grid)
    return sim
end

function _pcai_sample(sim::HermiteSimulation{1, FT, P}, di::Float64, va::Float64) where {FT, P}
    grid = sim.grid
    st = sim.species_states[2] # ions
    sp = st.species
    αx, αy, αz = Float64(sp.alpha[1]), Float64(sp.alpha[2]), Float64(sp.alpha[3])
    αvol = αx * αy * αz
    inv_sqrt2 = inv(sqrt(2.0))
    dx = AMReX.cell_sizes(grid, 0)[1]
    plo = grid.prob_lo[1]
    L = grid.prob_hi[1] - plo
    ξ = sim.basis_f64.ξ
    w = sim.basis_f64.w

    xs = Float64[]
    uys = Float64[]
    P_par = 0.0
    P_perp = 0.0
    u2_int = 0.0
    for patch in st.patches
        C = patch.C
        rx = patch.rx
        for ix in 1:length(rx), s in 1:P
            ig = first(rx) + ix - 1
            push!(xs, cell_node_coord(plo, dx, ig, ξ[s]) / di)
            c000 = Float64(C[1, 1, 1, s, ix, 1, 1])
            c100 = Float64(C[2, 1, 1, s, ix, 1, 1])
            c010 = Float64(C[1, 2, 1, s, ix, 1, 1])
            c001 = Float64(C[1, 1, 2, s, ix, 1, 1])
            c200 = Float64(C[3, 1, 1, s, ix, 1, 1])
            c020 = Float64(C[1, 3, 1, s, ix, 1, 1])
            c002 = Float64(C[1, 1, 3, s, ix, 1, 1])

            n_loc = αvol * c000
            ux = (αx * inv_sqrt2 * c100) / max(c000, 1.0e-30)
            uy = (αy * inv_sqrt2 * c010) / max(c000, 1.0e-30)
            uz = (αz * inv_sqrt2 * c001) / max(c000, 1.0e-30)
            push!(uys, uy / va)

            wt = w[s] * 0.5 * dx
            u2_int += wt * (ux^2 + uy^2 + uz^2)
            pxx = αvol * (0.5 * αx^2 * c000 + αx^2 * inv_sqrt2 * c200) - n_loc * ux^2
            pyy = αvol * (0.5 * αy^2 * c000 + αy^2 * inv_sqrt2 * c020) - n_loc * uy^2
            pzz = αvol * (0.5 * αz^2 * c000 + αz^2 * inv_sqrt2 * c002) - n_loc * uz^2
            P_par += wt * pxx
            P_perp += wt * 0.5 * (pyy + pzz)
        end
    end
    perm = sortperm(xs)
    _, By = extract_1d_field(sim.fields.By, sim.basis_f64, grid)
    _, Bz = extract_1d_field(sim.fields.Bz, sim.basis_f64, grid)
    dB = sqrt(mean(By .^ 2 .+ Bz .^ 2))
    dU = sqrt(u2_int / L) / va
    return (; x = xs[perm], uy = uys[perm], dU = dU, aniso = P_perp / max(P_par, 1.0e-30), dB = dB)
end

function run_demo_pcai(;
        n_steps::Integer = example_steps(18000),
        dt::Real = 0.2,
        sample_every::Integer = 100,
        mi_me::Real = 25.0,
        wpe_wce::Real = 2.0,
        kwargs...,
    )
    sim = setup_pcai_demo(; mi_me = mi_me, wpe_wce = wpe_wce, kwargs...)
    di = sqrt(Float64(mi_me))
    va = (1.0 / Float64(wpe_wce)) / di
    wci = 1.0 / (Float64(mi_me) * Float64(wpe_wce))

    d0 = compute_diagnostics(sim)
    s0 = _pcai_sample(sim, di, va)
    times = Float64[0.0]
    uy_hist = Vector{Float64}[s0.uy]
    dU_hist = Float64[s0.dU]
    aniso_hist = Float64[s0.aniso]
    dB_hist = Float64[s0.dB]

    for s in 1:n_steps
        step!(sim; dt = Float64(dt))
        if s % sample_every == 0 || s == n_steps
            sm = _pcai_sample(sim, di, va)
            push!(times, sim.t * wci)
            push!(uy_hist, sm.uy)
            push!(dU_hist, sm.dU)
            push!(aniso_hist, sm.aniso)
            push!(dB_hist, sm.dB)
        end
    end
    d1 = compute_diagnostics(sim)
    return (
        sim = sim, x = s0.x, t = times, uy = uy_hist,
        dU = dU_hist, aniso = aniso_hist, dB = dB_hist,
        gamma_ref = 0.1621, t_final = sim.t * wci,
        dE_rel = abs(d1.total_energy - d0.total_energy) / d0.total_energy,
        dN_rel = abs(d1.particle_numbers[2] - d0.particle_numbers[2]) / d0.particle_numbers[2],
    )
end

if abspath(PROGRAM_FILE) == @__FILE__
    !AMReX.amrex_initialized() && AMReX.amrex_init(false)
    try
        res = run_demo_pcai()
        println("PCAI demo finished at t = $(round(res.t_final, digits = 1)) Ω_ci^-1: |δB⊥| $(round(res.dB[1], sigdigits = 3)) -> $(round(maximum(res.dB), sigdigits = 3)), P⊥/P∥ $(round(res.aniso[1], digits = 2)) -> $(round(res.aniso[end], digits = 2)), ΔE/E0 = $(round(res.dE_rel, sigdigits = 3)).")
    finally
        AMReX.amrex_finalize()
    end
end
