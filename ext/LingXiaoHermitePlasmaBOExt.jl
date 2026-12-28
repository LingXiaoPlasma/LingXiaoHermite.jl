module LingXiaoHermitePlasmaBOExt

using LinearAlgebra: LowerTriangular, norm
using LingXiaoBase: HermiteUnits
using LingXiaoHermite: HermiteSimulation, HermiteSpecies, _infer_mean_B,
    _mean_species_coeffs, _resolve_b_hat, extract_gyrotropic_sw_coeffs,
    project_sw_gyrotropic_coeffs
import LingXiaoHermite: init_vdf!, project_vdf, to_hermite_vdf, to_plasma
using PlasmaBO: HermiteVDF
using PlasmaPopulations: Particle, Plasma, Population
using StaticArrays: SVector

@inline function _velocity_scale(u, v_scale)::Float64
    v_scale !== nothing && return Float64(v_scale)
    return u isa HermiteUnits ? u.U0 : 1.0
end

# M[n+1, k+1] = [ζ^k] h_n(√2 ζ), matching PlasmaBO._power_basis
function _power_basis_matrix(N::Int)::Matrix{Float64}
    M = zeros(Float64, N + 1, N + 1)
    @inbounds begin
        M[1, 1] = 1.0
        for n in 0:(N - 1), k in 0:(n + 1)
            t1 = k >= 1 ? 2.0 * M[n + 1, k] : 0.0
            t2 = n >= 1 ? sqrt(Float64(n) / Float64(n + 1)) * M[n, k + 1] : 0.0
            M[n + 2, k + 1] = t1 / sqrt(Float64(n + 1)) - t2
        end
    end
    return M
end

# Support both PlasmaBO >= 0.3.3 (`coefficients`) and PlasmaBO 0.3.1-0.3.2 (`alm`)
function _get_hermite_coefficients(h::HermiteVDF)::Matrix{Float64}
    if hasproperty(h, :coefficients)
        return Matrix{Float64}(getproperty(h, :coefficients))
    end
    alm = Matrix{Float64}(getproperty(h, :alm))
    Mpara = LowerTriangular(_power_basis_matrix(size(alm, 1) - 1))
    Mperp = LowerTriangular(_power_basis_matrix(size(alm, 2) - 1))
    return (transpose(Mpara) \ alm) / Mperp
end

function _make_hermite_vdf(;
        w_perp::Float64,
        w_para::Float64,
        vd_para::Float64,
        vr_perp::Float64,
        coefficients::Matrix{Float64},
    )::HermiteVDF
    if hasfield(HermiteVDF, :coefficients)
        return HermiteVDF(;
            w_perp = w_perp, w_para = w_para,
            vd_para = vd_para, vr_perp = vr_perp,
            coefficients = coefficients,
        )
    end
    Mpara = _power_basis_matrix(size(coefficients, 1) - 1)
    Mperp = _power_basis_matrix(size(coefficients, 2) - 1)
    alm = transpose(Mpara) * coefficients * Mperp
    return HermiteVDF(;
        w_perp = w_perp, w_para = w_para,
        vd_para = vd_para, vr_perp = vr_perp,
        alm = alm,
    )
end

function project_vdf(
        h::HermiteVDF,
        sp::HermiteSpecies{FT};
        b_hat::NTuple{3, Real} = (0.0, 0.0, 1.0),
        v_scale::Real = 1.0,
        density::Real = 1.0,
        method::Symbol = :sw,
        kwargs...,
    ) where {FT <: AbstractFloat}
    vs = Float64(v_scale)
    inv_vs = inv(vs)
    coeffs = _get_hermite_coefficients(h) .* Float64(density)
    return project_sw_gyrotropic_coeffs(
        coeffs,
        Float64(h.w_perp) * inv_vs,
        Float64(h.w_para) * inv_vs,
        Float64(h.vd_para) * inv_vs,
        Float64(h.vr_perp) * inv_vs,
        sp;
        b_hat = b_hat,
        method = method,
        kwargs...,
    )
end

function init_vdf!(
        sim::HermiteSimulation,
        species_idx::Int,
        h::HermiteVDF;
        density = 1.0,
        b_hat::Union{Nothing, NTuple{3, Real}} = nothing,
        v_scale::Union{Nothing, Real} = nothing,
        kwargs...,
    )
    sp = sim.species_states[species_idx].species
    vs = _velocity_scale(sim.units, v_scale)
    bh = _resolve_b_hat(sim, b_hat)
    C_proto = project_vdf(h, sp; b_hat = bh, v_scale = vs, kwargs...)
    return init_vdf!(sim, species_idx, C_proto; density = density)
end

function to_hermite_vdf(
        C_slice::AbstractArray{<:Real},
        sp::HermiteSpecies;
        b_hat::NTuple{3, Real} = (0.0, 0.0, 1.0),
        v_scale::Real = 1.0,
        w_perp::Union{Nothing, Real} = nothing,
        w_para::Union{Nothing, Real} = nothing,
        vd_para::Union{Nothing, Real} = nothing,
        vr_perp::Real = 0.0,
        N_para::Union{Nothing, Int} = nothing,
        N_perp::Union{Nothing, Int} = nothing,
        normalize::Bool = true,
    )::HermiteVDF
    vs = Float64(v_scale)
    res = extract_gyrotropic_sw_coeffs(
        C_slice, sp;
        b_hat = b_hat,
        w_perp = w_perp, w_para = w_para,
        vd_para = vd_para, vr_perp = vr_perp,
        N_para = N_para, N_perp = N_perp,
        normalize = normalize,
    )
    return _make_hermite_vdf(;
        w_perp = res.w_perp * vs,
        w_para = res.w_para * vs,
        vd_para = res.vd_para * vs,
        vr_perp = res.vr_perp * vs,
        coefficients = res.coefficients,
    )
end

function to_plasma(
        sim::HermiteSimulation,
        ::Val{:hermite};
        b_hat::Union{Nothing, NTuple{3, Real}} = nothing,
        B0::Union{Nothing, NTuple{3, Real}} = nothing,
        N_para::Union{Nothing, Int} = nothing,
        N_perp::Union{Nothing, Int} = nothing,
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

    pops = Vector{Population}(undef, length(sim.species_states))
    for (si, st) in enumerate(sim.species_states)
        sp = st.species
        C_mean = _mean_species_coeffs(sim, si)
        res = extract_gyrotropic_sw_coeffs(
            C_mean, sp; b_hat = bh, N_para = N_para, N_perp = N_perp, normalize = true,
        )
        hvdf = _make_hermite_vdf(;
            w_perp = res.w_perp * u.U0,
            w_para = res.w_para * u.U0,
            vd_para = res.vd_para * u.U0,
            vr_perp = res.vr_perp * u.U0,
            coefficients = res.coefficients,
        )
        particle = Particle(; q = Float64(sp.q) * u.q_e, m = Float64(sp.m) * u.m_e)
        pops[si] = Population(particle, hvdf; n = res.density * u.n0)
    end
    return Plasma(pops...; B0 = bm_norm * u.B0)
end

end # module LingXiaoHermitePlasmaBOExt
