module LingXiaoHermitePlasmaPopulationsExt

using LinearAlgebra: norm
using LingXiaoBase: HermiteUnits, NormalizedUnits
using LingXiaoHermite: HermiteSimulation, HermiteSpecies, _axis_aligned_info,
    _field_aligned_frame, _infer_mean_B, _mean_species_coeffs, _pack_species_coeffs,
    _resolve_b_hat, _slice_moments_3d, fill_maxwellian_1d_coeffs!
import LingXiaoHermite: init_vdf!, project_gyrotropic_vdf, project_vdf, to_plasma
using PlasmaPopulations: PlasmaPopulations, AbstractVDF, BiMaxwellian,
    Oriented, Particle, Plasma, Population, isgyrotropic, pdf
using StaticArrays: SVector

const _GyrotropicGridVDF = isdefined(PlasmaPopulations, :GyrotropicGridVDF) ?
    PlasmaPopulations.GyrotropicGridVDF : PlasmaPopulations.GridVDF

@inline function _velocity_scale(u, v_scale)::Float64
    v_scale !== nothing && return Float64(v_scale)
    return u isa HermiteUnits ? u.U0 : 1.0
end

function _project_bimaxwellian_aligned(
        vdf::BiMaxwellian,
        sp::HermiteSpecies{FT},
        d_para::Int,
        sgn::Float64,
        v_scale::Float64,
        density::Float64,
    ) where {FT <: AbstractFloat}
    Mx, My, Mz = sp.M
    vT_perp = Float64(vdf.vth_perp) / (sqrt(2.0) * v_scale)
    vT_para = Float64(vdf.vth_para) / (sqrt(2.0) * v_scale)
    vd_para = sgn * Float64(vdf.vd_para) / v_scale

    V = ntuple(d -> d == d_para ? vd_para : 0.0, Val(3))
    vT = ntuple(d -> d == d_para ? vT_para : vT_perp, Val(3))

    cx = Vector{Float64}(undef, Mx)
    cy = Vector{Float64}(undef, My)
    cz = Vector{Float64}(undef, Mz)
    fill_maxwellian_1d_coeffs!(cx, Mx, V[1], vT[1], Float64(sp.u[1]), Float64(sp.alpha[1]))
    fill_maxwellian_1d_coeffs!(cy, My, V[2], vT[2], Float64(sp.u[2]), Float64(sp.alpha[2]))
    fill_maxwellian_1d_coeffs!(cz, Mz, V[3], vT[3], Float64(sp.u[3]), Float64(sp.alpha[3]))

    C_dense = Array{Float64, 3}(undef, Mx, My, Mz)
    @inbounds for p in 1:Mz, m in 1:My
        d_cp_cm = density * cz[p] * cy[m]
        for n in 1:Mx
            C_dense[n, m, p] = d_cp_cm * cx[n]
        end
    end
    return _pack_species_coeffs(C_dense, sp)
end

function project_vdf(
        vdf::BiMaxwellian,
        sp::HermiteSpecies{FT};
        b_hat::NTuple{3, Real} = (0.0, 0.0, 1.0),
        v_scale::Real = 1.0,
        density::Real = 1.0,
        method::Symbol = :sw,
        kwargs...,
    ) where {FT <: AbstractFloat}
    vs = Float64(v_scale)
    dens = Float64(density)
    _, _, b = _field_aligned_frame(b_hat)
    d_para, sgn = _axis_aligned_info(b)
    if d_para != 0
        return _project_bimaxwellian_aligned(vdf, sp, d_para, sgn, vs, dens)
    end
    f_pdf = pdf(vdf)
    jac = dens * vs * vs * vs
    f_gyro = (v_perp::Float64, v_para::Float64) -> jac * Float64(f_pdf(v_perp * vs, v_para * vs))
    return project_gyrotropic_vdf(f_gyro, sp; b_hat = (b[1], b[2], b[3]), method = method, kwargs...)
end

@static if isdefined(PlasmaPopulations, :CartesianGridVDF)
    function project_vdf(
            vdf::PlasmaPopulations.CartesianGridVDF,
            sp::HermiteSpecies{FT};
            v_scale::Real = 1.0,
            density::Real = 1.0,
            method::Symbol = :aw,
            kwargs...,
        ) where {FT <: AbstractFloat}
        vs = Float64(v_scale)
        inv_vs = inv(vs)
        scale_f = Float64(density) * vs * vs * vs / Float64(vdf.n)
        vx = Float64.(vdf.vx) .* inv_vs
        vy = Float64.(vdf.vy) .* inv_vs
        vz = Float64.(vdf.vz) .* inv_vs
        F = Float64.(Array(vdf.f)) .* scale_f
        return project_vdf(vx, vy, vz, F, sp; method = method, kwargs...)
    end
end

function project_vdf(
        vdf::_GyrotropicGridVDF,
        sp::HermiteSpecies{FT};
        b_hat::NTuple{3, Real} = (0.0, 0.0, 1.0),
        v_scale::Real = 1.0,
        density::Real = 1.0,
        method::Symbol = :sw,
        kwargs...,
    ) where {FT <: AbstractFloat}
    vs = Float64(v_scale)
    inv_vs = inv(vs)
    scale_f = Float64(density) * vs * vs * vs / Float64(vdf.n)
    v_perp = Float64.(vdf.v_perp) .* inv_vs
    v_para = Float64.(vdf.v_para) .* inv_vs
    F = Float64.(Array(vdf.f)) .* scale_f
    return project_gyrotropic_vdf(v_perp, v_para, F, sp; b_hat = b_hat, method = method, kwargs...)
end

function project_vdf(
        vdf::Oriented,
        sp::HermiteSpecies{FT};
        v_scale::Real = 1.0,
        density::Real = 1.0,
        method::Symbol = :sw,
        kwargs...,
    ) where {FT <: AbstractFloat}
    vs = Float64(v_scale)
    jac = Float64(density) * vs * vs * vs
    f_pdf = pdf(vdf)
    f_cart = (vx::Float64, vy::Float64, vz::Float64) -> jac * Float64(f_pdf(SVector{3, Float64}(vx * vs, vy * vs, vz * vs)))
    return project_vdf(f_cart, sp; method = method, kwargs...)
end

function project_vdf(
        vdf::AbstractVDF,
        sp::HermiteSpecies{FT};
        b_hat::NTuple{3, Real} = (0.0, 0.0, 1.0),
        v_scale::Real = 1.0,
        density::Real = 1.0,
        method::Symbol = :sw,
        kwargs...,
    ) where {FT <: AbstractFloat}
    vs = Float64(v_scale)
    jac = Float64(density) * vs * vs * vs
    f_pdf = pdf(vdf)
    if isgyrotropic(vdf)
        f_gyro = (v_perp::Float64, v_para::Float64) -> jac * Float64(f_pdf(v_perp * vs, v_para * vs))
        return project_gyrotropic_vdf(f_gyro, sp; b_hat = b_hat, method = method, kwargs...)
    else
        f_cart = (vx::Float64, vy::Float64, vz::Float64) -> jac * Float64(f_pdf(SVector{3, Float64}(vx * vs, vy * vs, vz * vs)))
        return project_vdf(f_cart, sp; method = method, kwargs...)
    end
end

function init_vdf!(
        sim::HermiteSimulation,
        species_idx::Int,
        vdf::AbstractVDF;
        density = 1.0,
        b_hat::Union{Nothing, NTuple{3, Real}} = nothing,
        v_scale::Union{Nothing, Real} = nothing,
        kwargs...,
    )
    sp = sim.species_states[species_idx].species
    vs = _velocity_scale(sim.units, v_scale)
    if vdf isa Oriented
        b_hat === nothing || throw(
            ArgumentError("Oriented VDF already specifies its axis; do not pass `b_hat`")
        )
        C_proto = project_vdf(vdf, sp; v_scale = vs, kwargs...)
    elseif isdefined(PlasmaPopulations, :CartesianGridVDF) && vdf isa PlasmaPopulations.CartesianGridVDF
        C_proto = project_vdf(vdf, sp; v_scale = vs, kwargs...)
    else
        bh = _resolve_b_hat(sim, b_hat)
        C_proto = project_vdf(vdf, sp; b_hat = bh, v_scale = vs, kwargs...)
    end
    return init_vdf!(sim, species_idx, C_proto; density = density)
end

function init_vdf!(
        sim::HermiteSimulation,
        species_idx::Int,
        pop::Population;
        density = nothing,
        b_hat::Union{Nothing, NTuple{3, Real}} = nothing,
        v_scale::Union{Nothing, Real} = nothing,
        kwargs...,
    )
    dens_use = density === nothing ? (sim.units isa HermiteUnits ? Float64(pop.n) / sim.units.n0 : 1.0) : density
    return init_vdf!(sim, species_idx, pop.vdf; density = dens_use, b_hat = b_hat, v_scale = v_scale, kwargs...)
end

function to_plasma(
        sim::HermiteSimulation;
        b_hat::Union{Nothing, NTuple{3, Real}} = nothing,
        B0::Union{Nothing, NTuple{3, Real}} = nothing,
    )
    u = sim.units isa HermiteUnits ? sim.units : HermiteUnits(; wpe_wce = sim.wpe_wce)
    bm = B0 === nothing ? _infer_mean_B(sim) : (Float64(B0[1]), Float64(B0[2]), Float64(B0[3]))
    bm_norm = norm(SVector{3, Float64}(bm[1], bm[2], bm[3]))
    bh = if b_hat !== nothing
        _resolve_b_hat(sim, b_hat)
    elseif bm_norm > 1.0e-30
        (bm[1] / bm_norm, bm[2] / bm_norm, bm[3] / bm_norm)
    else
        (0.0, 0.0, 1.0)
    end
    e1, e2, b = _field_aligned_frame(bh)

    pops = Vector{Population}(undef, length(sim.species_states))
    for (si, st) in enumerate(sim.species_states)
        sp = st.species
        C_mean = _mean_species_coeffs(sim, si)
        moms = _slice_moments_3d(C_mean, sp)
        vd_par = Float64(b[1] * moms.V[1] + b[2] * moms.V[2] + b[3] * moms.V[3])
        var_par = Float64(b' * moms.cov * b)
        var_perp = 0.5 * Float64(e1' * moms.cov * e1 + e2' * moms.cov * e2)
        w_par = max(1.0e-12, sqrt(2.0 * max(0.0, var_par)))
        w_perp = max(1.0e-12, sqrt(2.0 * max(0.0, var_perp)))
        particle = Particle(; q = Float64(sp.q) * u.q_e, m = Float64(sp.m) * u.m_e)
        vdf = BiMaxwellian(; vth_perp = w_perp * u.U0, vth_para = w_par * u.U0, vd_para = vd_par * u.U0)
        pops[si] = Population(particle, vdf; n = moms.density * u.n0)
    end
    return Plasma(pops...; B0 = bm_norm * u.B0)
end

end # module LingXiaoHermitePlasmaPopulationsExt
