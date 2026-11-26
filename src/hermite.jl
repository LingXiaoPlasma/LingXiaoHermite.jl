# ==============================================================================
# Asymmetrically-Weighted (AW) Hermite Velocity-Space Basis & Collision Models
# ==============================================================================
# Implements Koshkarov et al. (2020) Eqs. (8)-(15), Remark 3.4, Eq. (87), Eq. (104),
# and optional Viriato-style hypercollisions (Loureiro et al. 2015, Sec. 3.1).

"Abstract supertype for velocity-space artificial collision operators."
abstract type AbstractCollisionModel end

"Collisionless Vlasov-Maxwell (no artificial velocity-space dissipation)."
struct NoCollisions <: AbstractCollisionModel end

"""
    KoshkarovCubicCollisions(nu::Real)

Artificial cubic collisional operator (Koshkarov et al. 2020, Eq. 87):

    C_{n,m,p} = -ν * ( n(n-1)(n-2)/(Nvx(Nvx-1)(Nvx-2))
                     + m(m-1)(m-2)/(Nvy(Nvy-1)(Nvy-2))
                     + p(p-1)(p-2)/(Nvz(Nvz-1)(Nvz-2)) ) * C_{n,m,p}

Vanishes identically for `n, m, p <= 2`, strictly preserving species mass,
momentum, and kinetic energy.
"""
struct KoshkarovCubicCollisions <: AbstractCollisionModel
    nu::Float64
    KoshkarovCubicCollisions(nu::Real) = new(Float64(nu))
end

"""
    HyperCollisions(nu_H::Real, h::Int = 6; min_mode::Int = 3)

Viriato-style hypercollision operator (Loureiro et al. 2015, Sec. 3.1):

    C_{n,m,p} = -ν_H * ∑_{β} 1_{ζ >= min_mode} * (ζ / Nv_β)^h * C_{n,m,p}

With `min_mode >= 3` (default), vanishes for the first three Hermite modes
(`0, 1, 2`), strictly preserving species mass, momentum, and kinetic energy.
"""
struct HyperCollisions <: AbstractCollisionModel
    nu_H::Float64
    h::Int
    min_mode::Int
    function HyperCollisions(nu_H::Real, h::Int = 6; min_mode::Int = 3)
        h >= 1 || throw(ArgumentError("Hypercollision order h must be >= 1, got $h"))
        min_mode >= 0 || throw(ArgumentError("min_mode must be >= 0, got $min_mode"))
        return new(Float64(nu_H), h, min_mode)
    end
end

"""
    build_streaming_matrices(Nv::Int, u::FT, alpha::FT) -> (A_pos, A_neg, lambda_max)

Build the `(Nv+1) × (Nv+1)` real symmetric tridiagonal AW Hermite streaming
matrix `A` (Koshkarov 2020, Remark 3.4):
- `A[i, i] = u`
- `A[i, i+1] = A[i+1, i] = alpha * sqrt(i / 2)` for `i = 1:Nv`

and return its characteristic upwind split `A_pos = R Λ⁺ Rᵀ`, `A_neg = R Λ⁻ Rᵀ`
satisfying `A_pos + A_neg == A`, along with `lambda_max = maximum(abs, Λ)`.
"""
function build_streaming_matrices(Nv::Int, u::FT, alpha::FT) where {FT <: AbstractFloat}
    Nv >= 0 || throw(ArgumentError("Hermite truncation Nv must be >= 0, got $Nv"))
    alpha > zero(FT) || throw(ArgumentError("Thermal scaling alpha must be > 0, got $alpha"))
    M = Nv + 1
    if M == 1
        λ = Float64(u)
        Ap = fill(FT(max(λ, 0.0)), 1, 1)
        An = fill(FT(min(λ, 0.0)), 1, 1)
        return Ap, An, FT(abs(λ))
    end

    dv = fill(Float64(u), M)
    ev = [Float64(alpha) * sqrt(0.5 * i) for i in 1:Nv]
    F = eigen(SymTridiagonal(dv, ev))
    λ = F.values
    R = F.vectors

    λp = max.(λ, 0.0)
    λn = min.(λ, 0.0)
    Ap = Matrix{FT}(R * Diagonal(λp) * R')
    An = Matrix{FT}(R * Diagonal(λn) * R')
    λmax = FT(maximum(abs, λ))
    return Ap, An, λmax
end

"""
    build_collision_rates(Nv::NTuple{3, Int}, model::AbstractCollisionModel, ::Type{FT})

Precompute the 3D array `rate[n+1, m+1, p+1] >= 0` of diagonal Hermite damping
rates (`dC/dt = ... - rate * C`).
"""
function build_collision_rates(
        Nv::NTuple{3, Int},
        model::AbstractCollisionModel,
        ::Type{FT} = Float64,
    ) where {FT <: AbstractFloat}
    Mx, My, Mz = Nv[1] + 1, Nv[2] + 1, Nv[3] + 1
    rates = zeros(FT, Mx, My, Mz)
    if model isa NoCollisions
        return rates
    elseif model isa KoshkarovCubicCollisions
        ν = model.nu
        ν == 0.0 && return rates
        dx_den = Nv[1] >= 3 ? Float64(Nv[1] * (Nv[1] - 1) * (Nv[1] - 2)) : 0.0
        dy_den = Nv[2] >= 3 ? Float64(Nv[2] * (Nv[2] - 1) * (Nv[2] - 2)) : 0.0
        dz_den = Nv[3] >= 3 ? Float64(Nv[3] * (Nv[3] - 1) * (Nv[3] - 2)) : 0.0
        @inbounds for p in 0:Nv[3], m in 0:Nv[2], n in 0:Nv[1]
            rx = (dx_den > 0.0 && n >= 3) ? (n * (n - 1) * (n - 2)) / dx_den : 0.0
            ry = (dy_den > 0.0 && m >= 3) ? (m * (m - 1) * (m - 2)) / dy_den : 0.0
            rz = (dz_den > 0.0 && p >= 3) ? (p * (p - 1) * (p - 2)) / dz_den : 0.0
            rates[n + 1, m + 1, p + 1] = FT(ν * (rx + ry + rz))
        end
    elseif model isa HyperCollisions
        νH = model.nu_H
        νH == 0.0 && return rates
        h = model.h
        mmin = model.min_mode
        @inbounds for p in 0:Nv[3], m in 0:Nv[2], n in 0:Nv[1]
            rx = (Nv[1] > 0 && n >= mmin) ? (n / Nv[1])^h : 0.0
            ry = (Nv[2] > 0 && m >= mmin) ? (m / Nv[2])^h : 0.0
            rz = (Nv[3] > 0 && p >= mmin) ? (p / Nv[3])^h : 0.0
            rates[n + 1, m + 1, p + 1] = FT(νH * (rx + ry + rz))
        end
    else
        throw(ArgumentError("Unsupported collision model $(typeof(model))"))
    end
    return rates
end

"""
    HermiteSpecies{FT}

Descriptor and precomputed AW Hermite operators for a single plasma species `s`.

Fields:
- `name::Symbol`: species label (e.g., `:e`, `:i`, `:e1`, `:i1`)
- `q::FT`, `m::FT`: normalized charge and mass (electrons: `q = -1, m = 1`)
- `Nv::NTuple{3, Int}`: maximum Hermite mode indices `(Nvx, Nvy, Nvz)` (`M = Nv .+ 1` modes)
- `u::SVector{3, FT}`: constant velocity-space shift `(ux, uy, uz)`
- `alpha::SVector{3, FT}`: constant thermal velocity scaling `(αx, αy, αz) = √2 v_T`
- `A_pos`, `A_neg`: precomputed characteristic upwind matrices along `(x, y, z)`
- `lambda_max::SVector{3, FT}`: maximum characteristic streaming speeds along `(x, y, z)`
- `collisions::AbstractCollisionModel` & `coll_rate::Array{FT, 3}`
"""
struct HermiteSpecies{FT <: AbstractFloat} <: AbstractPlasmaSpecies
    name::Symbol
    q::FT
    m::FT
    Nv::NTuple{3, Int}
    M::NTuple{3, Int}
    u::SVector{3, FT}
    alpha::SVector{3, FT}
    A_pos::NTuple{3, Matrix{FT}}
    A_neg::NTuple{3, Matrix{FT}}
    lambda_max::SVector{3, FT}
    collisions::AbstractCollisionModel
    coll_rate::Array{FT, 3}
    # Precomputed √(k/2) and √(2k) tables for inner loops
    sqrt_half::NTuple{3, Vector{FT}}
    sqrt_two::NTuple{3, Vector{FT}}
end

function HermiteSpecies(
        name::Symbol;
        q::Real,
        m::Real,
        Nv::NTuple{3, Int},
        u::NTuple{3, Real} = (0.0, 0.0, 0.0),
        alpha::NTuple{3, Real} = (1.0, 1.0, 1.0),
        collisions::AbstractCollisionModel = NoCollisions(),
        FT::Type{<:AbstractFloat} = Float64,
    )
    M = (Nv[1] + 1, Nv[2] + 1, Nv[3] + 1)
    u_sv = SVector{3, FT}(FT(u[1]), FT(u[2]), FT(u[3]))
    α_sv = SVector{3, FT}(FT(alpha[1]), FT(alpha[2]), FT(alpha[3]))

    Axp, Axn, λx = build_streaming_matrices(Nv[1], u_sv[1], α_sv[1])
    Ayp, Ayn, λy = build_streaming_matrices(Nv[2], u_sv[2], α_sv[2])
    Azp, Azn, λz = build_streaming_matrices(Nv[3], u_sv[3], α_sv[3])

    crates = build_collision_rates(Nv, collisions, FT)
    sh = ntuple(d -> FT[sqrt(0.5 * k) for k in 0:(Nv[d] + 1)], Val(3))
    st = ntuple(d -> FT[sqrt(2.0 * k) for k in 0:(Nv[d] + 1)], Val(3))

    return HermiteSpecies{FT}(
        name, FT(q), FT(m), Nv, M, u_sv, α_sv,
        (Axp, Ayp, Azp), (Axn, Ayn, Azn),
        SVector{3, FT}(λx, λy, λz),
        collisions, crates, sh, st,
    )
end

"Total number of Hermite modes `(Nvx+1)*(Nvy+1)*(Nvz+1)` for species `sp`."
@inline n_hermite(sp::HermiteSpecies)::Int = sp.M[1] * sp.M[2] * sp.M[3]

function _maxwellian_1d_coeff(ζ::Int, V::Float64, vT::Float64, u::Float64, α::Float64)::Float64
    δ = (V - u) / α
    r2 = (2.0 * vT^2) / (α^2) - 1.0 # = 0 when α = √2 vT
    if abs(r2) < 1.0e-14
        # Exact Koshkarov Eq. (104): (√2 δ)^ζ / √(ζ!) / α
        val = 1.0 / α
        for k in 1:ζ
            val *= (sqrt(2.0) * δ) / sqrt(Float64(k))
        end
        return val
    end
    # Exact projection via Gauss-Hermite quadrature of order ≥ ζ + 1
    # ∫ f_1d(v) ψ^ζ((v-u)/α) dξ = (1 / (α √π)) ∫ exp(-t^2) ψ^ζ(δ + (√2 vT / α) t) dt
    nq = max(ζ + 4, 16)
    t_nodes, t_weights = gausshermite(nq)
    s = 0.0
    scale = sqrt(2.0) * vT / α
    inv_norm = 1.0 / sqrt(2.0^ζ * factorial(big(ζ)))
    for q in 1:nq
        ξ = δ + scale * t_nodes[q]
        # Evaluate physicists' Hermite polynomial H_ζ(ξ) via recurrence
        h0 = 1.0
        h1 = 2.0 * ξ
        hζ = ζ == 0 ? h0 : (
                ζ == 1 ? h1 : begin
                    hp, hc = h0, h1
                    for k in 2:ζ
                        hn = 2.0 * ξ * hc - 2.0 * (k - 1) * hp
                        hp, hc = hc, hn
                end
                    hc
                end
            )
        s += t_weights[q] * hζ
    end
    return Float64(s * inv_norm / (α * sqrt(pi)))
end

"""
    maxwellian_hermite_coeff(n, m, p, density, V, vT, u, alpha) -> Float64

Exact AW Hermite expansion coefficient `C_{n,m,p}` for a shifted anisotropic
Maxwellian distribution with density `density`, bulk drift `V = (Vx, Vy, Vz)`,
and thermal speed `vT = (vTx, vTy, vTz)` expanded in the Hermite basis with
shift `u` and scale `alpha`.
"""
function maxwellian_hermite_coeff(
        n::Int, m::Int, p::Int,
        density::Real,
        V::NTuple{3, Real},
        vT::NTuple{3, Real},
        u::AbstractVector{<:Real},
        alpha::AbstractVector{<:Real},
    )::Float64
    cx = _maxwellian_1d_coeff(n, Float64(V[1]), Float64(vT[1]), Float64(u[1]), Float64(alpha[1]))
    cy = _maxwellian_1d_coeff(m, Float64(V[2]), Float64(vT[2]), Float64(u[2]), Float64(alpha[2]))
    cz = _maxwellian_1d_coeff(p, Float64(V[3]), Float64(vT[3]), Float64(u[3]), Float64(alpha[3]))
    return Float64(density) * cx * cy * cz
end

"""
    evaluate_vdf(C_slice, vx, vy, vz, sp::HermiteSpecies) -> Float64

Reconstruct the velocity distribution function `f^s(vx, vy, vz)` from a 3D
Hermite coefficient array `C_slice[n+1, m+1, p+1]` using Koshkarov Eq. (14).
"""
function evaluate_vdf(
        C_slice::AbstractArray{<:Real, 3},
        vx::Real, vy::Real, vz::Real,
        sp::HermiteSpecies,
    )::Float64
    function _eval_psi_vec(M::Int, ξ::Float64)
        ψ = Vector{Float64}(undef, M)
        e = exp(-ξ^2) / sqrt(pi)
        ψ[1] = e
        M == 1 && return ψ
        ψ[2] = sqrt(2.0) * ξ * e
        for k in 2:(M - 1)
            ψ[k + 1] = sqrt(2.0 / k) * ξ * ψ[k] - sqrt((k - 1) / k) * ψ[k - 1]
        end
        return ψ
    end

    ψx = _eval_psi_vec(sp.M[1], (Float64(vx) - Float64(sp.u[1])) / Float64(sp.alpha[1]))
    ψy = _eval_psi_vec(sp.M[2], (Float64(vy) - Float64(sp.u[2])) / Float64(sp.alpha[2]))
    ψz = _eval_psi_vec(sp.M[3], (Float64(vz) - Float64(sp.u[3])) / Float64(sp.alpha[3]))

    val = 0.0
    @inbounds for p in 1:sp.M[3], m in 1:sp.M[2], n in 1:sp.M[1]
        val += Float64(C_slice[n, m, p]) * ψx[n] * ψy[m] * ψz[p]
    end
    return val
end
