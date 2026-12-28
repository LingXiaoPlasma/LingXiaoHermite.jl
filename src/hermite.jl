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
    CubicCollisions(nu::Real)

Artificial cubic collisional operator (Koshkarov et al. 2020, Eq. 87):

    C_{n,m,p} = -ν * ( n(n-1)(n-2)/(Nvx(Nvx-1)(Nvx-2))
                     + m(m-1)(m-2)/(Nvy(Nvy-1)(Nvy-2))
                     + p(p-1)(p-2)/(Nvz(Nvz-1)(Nvz-2)) ) * C_{n,m,p}

Vanishes identically for `n, m, p <= 2`, strictly preserving species mass,
momentum, and kinetic energy.
"""
struct CubicCollisions <: AbstractCollisionModel
    nu::Float64
    CubicCollisions(nu::Real) = new(Float64(nu))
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
    LocalMaxwellianCollisions(nu::Real; power::Int = 2, min_mode::Int = 3,
                              t_floor::Real = 1.0e-8, r2_max::Real = 0.85,
                              delta_max::Real = 1.5)

Local-Maxwellian-preserving Hermite relaxation operator:

    dC_{n,m,p}/dt = -ν * (deg / N_max)^power * (C_{n,m,p} - C_{n,m,p}^{Maxw}(n, V_t, T_t))

for modes with total degree `deg = n + m + p >= min_mode`, where `C^{Maxw}` is the
AW Hermite expansion of the local shifted anisotropic Maxwellian having the same
density `n`, bulk velocity `V`, and directional temperatures `(T_x, T_y, T_z)` at
that GLL node (clamped to the AW-Hermite L^2-convergence envelope `|δ| <= delta_max`
and `r^2 = 2 v_T^2 / α^2 - 1 <= r2_max` when generating high modes `deg >= min_mode`).
Applied analytically via Strang exponential splitting in `step!`, leaving shifted/cold/hot
Maxwellians within the envelope exact and strictly conserving all moments of degree
`< min_mode` (mass, momentum, and pressure tensor for `min_mode >= 3`).
"""
struct LocalMaxwellianCollisions <: AbstractCollisionModel
    nu::Float64
    power::Int
    min_mode::Int
    t_floor::Float64
    r2_max::Float64
    delta_max::Float64
    function LocalMaxwellianCollisions(
            nu::Real;
            power::Int = 2,
            min_mode::Int = 3,
            t_floor::Real = 1.0e-8,
            r2_max::Real = 0.85,
            delta_max::Real = 1.5,
        )
        nu_f = Float64(nu)
        tf_f = Float64(t_floor)
        r2_f = Float64(r2_max)
        dm_f = Float64(delta_max)
        (isfinite(nu_f) && nu_f >= 0.0) || throw(ArgumentError("nu must be finite and >= 0, got $nu"))
        power >= 0 || throw(ArgumentError("power must be >= 0, got $power"))
        min_mode >= 0 || throw(ArgumentError("min_mode must be >= 0, got $min_mode"))
        (isfinite(tf_f) && tf_f > 0.0) || throw(ArgumentError("t_floor must be finite and > 0, got $t_floor"))
        (isfinite(r2_f) && r2_f > -1.0) || throw(ArgumentError("r2_max must be finite and > -1, got $r2_max"))
        (isfinite(dm_f) && dm_f > 0.0) || throw(ArgumentError("delta_max must be finite and > 0, got $delta_max"))
        return new(nu_f, power, min_mode, tf_f, r2_f, dm_f)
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
    build_fiber_streaming_matrices(M::NTuple{3, Int}, u::SVector{3, FT}, alpha::SVector{3, FT}) -> (A_pos_fib, A_neg_fib)

Precompute exact characteristic upwind splitting matrices `(A_pos, A_neg)` for
every 1D fiber length `1:M[d]` along each velocity axis `d ∈ 1:3`.
"""
function build_fiber_streaming_matrices(
        M::NTuple{3, Int},
        u::SVector{3, FT},
        alpha::SVector{3, FT},
    ) where {FT <: AbstractFloat}
    ap_fib = ntuple(d -> Vector{Matrix{FT}}(undef, M[d]), Val(3))
    an_fib = ntuple(d -> Vector{Matrix{FT}}(undef, M[d]), Val(3))
    for d in 1:3
        ud, αd = u[d], alpha[d]
        for L in 1:M[d]
            Ap, An, _ = build_streaming_matrices(L - 1, ud, αd)
            ap_fib[d][L] = Ap
            an_fib[d][L] = An
        end
    end
    return ap_fib, an_fib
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
    elseif model isa CubicCollisions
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
    elseif model isa LocalMaxwellianCollisions
        # Applied analytically via exponential relaxation in apply_local_maxwellian_collisions!
        return rates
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
mutable struct HermiteSpecies{FT <: AbstractFloat} <: AbstractPlasmaSpecies
    const name::Symbol
    const q::FT
    const m::FT
    const Nv::NTuple{3, Int}
    const M::NTuple{3, Int}
    const mode_table::Union{Nothing, SparseModeTable}
    u::SVector{3, FT}
    alpha::SVector{3, FT}
    A_pos::NTuple{3, Matrix{FT}}
    A_neg::NTuple{3, Matrix{FT}}
    lambda_max::SVector{3, FT}
    const collisions::AbstractCollisionModel
    const coll_rate::Array{FT, 3}
    # Precomputed √(k/2), √(2k), and √k tables for inner loops
    const sqrt_half::NTuple{3, Vector{FT}}
    const sqrt_two::NTuple{3, Vector{FT}}
    const sqrt_idx::Vector{FT}
end

function HermiteSpecies(
        name::Symbol;
        q::Real,
        m::Real,
        Nv::Union{Nothing, NTuple{3, Int}} = nothing,
        mode_set::Union{Nothing, AbstractModeIndexSet} = nothing,
        u::NTuple{3, Real} = (0.0, 0.0, 0.0),
        alpha::NTuple{3, Real} = (1.0, 1.0, 1.0),
        collisions::AbstractCollisionModel = NoCollisions(),
        FT::Type{<:AbstractFloat} = Float64,
    )
    if mode_set === nothing
        Nv === nothing && throw(ArgumentError("HermiteSpecies requires either `Nv` or `mode_set`"))
        Nv_use = Nv
        mt = nothing
    elseif mode_set isa TensorProductModes
        Nv_use = mode_set.Nv
        mt = nothing
    else
        mt = build_mode_table(mode_set)
        Nv_use = mt.Nv
    end
    all(>=(0), Nv_use) || throw(ArgumentError("Nv entries must be >= 0, got $Nv_use"))

    M = (Nv_use[1] + 1, Nv_use[2] + 1, Nv_use[3] + 1)
    u_sv = SVector{3, FT}(FT(u[1]), FT(u[2]), FT(u[3]))
    α_sv = SVector{3, FT}(FT(alpha[1]), FT(alpha[2]), FT(alpha[3]))

    Axp, Axn, λx = build_streaming_matrices(Nv_use[1], u_sv[1], α_sv[1])
    Ayp, Ayn, λy = build_streaming_matrices(Nv_use[2], u_sv[2], α_sv[2])
    Azp, Azn, λz = build_streaming_matrices(Nv_use[3], u_sv[3], α_sv[3])

    crates = build_collision_rates(Nv_use, collisions, FT)
    sh = ntuple(d -> FT[sqrt(0.5 * k) for k in 0:(Nv_use[d] + 1)], Val(3))
    st = ntuple(d -> FT[sqrt(2.0 * k) for k in 0:(Nv_use[d] + 1)], Val(3))
    nmax = max(Nv_use[1], Nv_use[2], Nv_use[3]) + 1
    sidx = FT[sqrt(Float64(k)) for k in 0:nmax]

    return HermiteSpecies{FT}(
        name, FT(q), FT(m), Nv_use, M, mt, u_sv, α_sv,
        (Axp, Ayp, Azp), (Axn, Ayn, Azn),
        SVector{3, FT}(λx, λy, λz),
        collisions, crates, sh, st, sidx,
    )
end

"Total number of Hermite modes stored for species `sp`."
@inline n_hermite(sp::HermiteSpecies)::Int =
    sp.mode_table === nothing ? (sp.M[1] * sp.M[2] * sp.M[3]) : sp.mode_table.n_modes

function _maxwellian_1d_coeff(ζ::Int, V::Float64, vT::Float64, u::Float64, α::Float64)::Float64
    δ = (V - u) / α
    r2 = (2.0 * vT * vT) / (α * α) - 1.0 # = 0 when α = √2 vT
    c0 = 1.0 / α
    ζ == 0 && return c0
    c1 = sqrt(2.0) * δ * c0
    ζ == 1 && return c1
    @inbounds for k in 1:(ζ - 1)
        cn = sqrt(2.0 / (k + 1)) * δ * c1 + sqrt(k / (k + 1)) * r2 * c0
        c0 = c1
        c1 = cn
    end
    return c1
end

"""
    fill_maxwellian_1d_coeffs!(out::AbstractVector{T}, M::Int, V::Real, vT::Real, u::Real, α::Real)

Fill `out[1:M]` with 1D AW Hermite expansion coefficients `C_k` (`k = 0:(M-1)`)
for a Maxwellian with bulk velocity `V`, thermal velocity `vT`, shift `u`, and scale `α`.
"""
function fill_maxwellian_1d_coeffs!(
        out::AbstractVector{T},
        M::Int,
        V::Real,
        vT::Real,
        u::Real,
        α::Real,
    ) where {T <: AbstractFloat}
    M >= 1 || return out
    Vf = Float64(V)
    vTf = Float64(vT)
    uf = Float64(u)
    αf = Float64(α)
    δ = (Vf - uf) / αf
    r2 = (2.0 * vTf * vTf) / (αf * αf) - 1.0
    c0 = 1.0 / αf
    @inbounds out[1] = T(c0)
    M == 1 && return out
    c1 = sqrt(2.0) * δ * c0
    @inbounds out[2] = T(c1)
    @inbounds for k in 1:(M - 2)
        cn = sqrt(2.0 / (k + 1)) * δ * c1 + sqrt(k / (k + 1)) * r2 * c0
        out[k + 2] = T(cn)
        c0 = c1
        c1 = cn
    end
    return out
end

const _fill_maxwellian_1d_coeffs! = fill_maxwellian_1d_coeffs!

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
    NormalizedHermites(ξ, N)

Zero-allocation iterator yielding the normalized physicists' Hermite polynomials
`h_n(ξ) = H_n(ξ) / √(2^n n!)` for `n = 0:N` via the three-term recurrence
`h_{n+1}(ξ) = (√2 ξ h_n(ξ) - √n h_{n-1}(ξ)) / √(n + 1)`.
"""
struct NormalizedHermites{T <: AbstractFloat}
    ξ::T
    N::Int
    function NormalizedHermites{T}(ξ::T, N::Int) where {T <: AbstractFloat}
        N >= 0 || throw(ArgumentError("Hermite order N must be >= 0, got $N"))
        return new{T}(ξ, N)
    end
end
NormalizedHermites(ξ::T, N::Int) where {T <: AbstractFloat} = NormalizedHermites{T}(ξ, N)
NormalizedHermites(ξ::Real, N::Int) = NormalizedHermites(float(ξ), N)

Base.length(h::NormalizedHermites) = h.N + 1
Base.eltype(::Type{NormalizedHermites{T}}) where {T <: AbstractFloat} = T

@inline function Base.iterate(h::NormalizedHermites{T}) where {T <: AbstractFloat}
    o = one(T)
    return (o, (0, zero(T), o))
end

@inline function Base.iterate(
        h::NormalizedHermites{T},
        (n, h_prev, h_curr)::Tuple{Int, T, T},
    ) where {T <: AbstractFloat}
    n == h.N && return nothing
    h_next = (sqrt(T(2)) * h.ξ * h_curr - sqrt(T(n)) * h_prev) / sqrt(T(n + 1))
    return (h_next, (n + 1, h_curr, h_next))
end

"""
    AWHermiteFunctions(ξ, N)

Zero-allocation iterator yielding the asymmetrically-weighted (AW) Hermite basis
functions `ψ_n(ξ) = π^(-1/2) exp(-ξ²) h_n(ξ)` for `n = 0:N`, where
`h_n = H_n / √(2^n n!)`. Safely returns `zero(T)` in extreme tails (`isinf(ξ)` or
after `exp(-ξ²)` underflows) without producing `0 * Inf = NaN`.
"""
struct AWHermiteFunctions{T <: AbstractFloat}
    ξ::T
    N::Int
    function AWHermiteFunctions{T}(ξ::T, N::Int) where {T <: AbstractFloat}
        N >= 0 || throw(ArgumentError("Hermite order N must be >= 0, got $N"))
        return new{T}(ξ, N)
    end
end
AWHermiteFunctions(ξ::T, N::Int) where {T <: AbstractFloat} = AWHermiteFunctions{T}(ξ, N)
AWHermiteFunctions(ξ::Real, N::Int) = AWHermiteFunctions(float(ξ), N)

Base.length(h::AWHermiteFunctions) = h.N + 1
Base.eltype(::Type{AWHermiteFunctions{T}}) where {T <: AbstractFloat} = T

@inline function Base.iterate(h::AWHermiteFunctions{T}) where {T <: AbstractFloat}
    ψ0 = isinf(h.ξ) ? zero(T) : exp(-h.ξ * h.ξ) * inv(sqrt(T(pi)))
    return (ψ0, (0, zero(T), ψ0))
end

@inline function Base.iterate(
        h::AWHermiteFunctions{T},
        (n, prev, curr)::Tuple{Int, T, T},
    ) where {T <: AbstractFloat}
    n == h.N && return nothing
    if isinf(h.ξ) || (iszero(prev) && iszero(curr))
        return (zero(T), (n + 1, zero(T), zero(T)))
    end
    nxt = (sqrt(T(2)) * h.ξ * curr - sqrt(T(n)) * prev) / sqrt(T(n + 1))
    return (nxt, (n + 1, curr, nxt))
end

"""
    SWHermiteFunctions(ξ, N)

Zero-allocation iterator yielding the symmetrically-weighted (SW) Hermite basis
functions `φ_n(ξ) = exp(-ξ² / 2) h_n(ξ)` for `n = 0:N`, where `h_n = H_n / √(2^n n!)`.
Matches `PlasmaBO.WeightedHermites` when evaluated at `ξ = √2 (v - v0) / w`.
Safely returns `zero(T)` in extreme tails (`isinf(ξ)` or after `exp(-ξ²/2)` underflows).
"""
struct SWHermiteFunctions{T <: AbstractFloat}
    ξ::T
    N::Int
    function SWHermiteFunctions{T}(ξ::T, N::Int) where {T <: AbstractFloat}
        N >= 0 || throw(ArgumentError("Hermite order N must be >= 0, got $N"))
        return new{T}(ξ, N)
    end
end
SWHermiteFunctions(ξ::T, N::Int) where {T <: AbstractFloat} = SWHermiteFunctions{T}(ξ, N)
SWHermiteFunctions(ξ::Real, N::Int) = SWHermiteFunctions(float(ξ), N)

Base.length(h::SWHermiteFunctions) = h.N + 1
Base.eltype(::Type{SWHermiteFunctions{T}}) where {T <: AbstractFloat} = T

@inline function Base.iterate(h::SWHermiteFunctions{T}) where {T <: AbstractFloat}
    g = isinf(h.ξ) ? zero(T) : exp(-(h.ξ * h.ξ) / T(2))
    return (g, (0, zero(T), g))
end

@inline function Base.iterate(
        h::SWHermiteFunctions{T},
        (n, prev, curr)::Tuple{Int, T, T},
    ) where {T <: AbstractFloat}
    n == h.N && return nothing
    if isinf(h.ξ) || (iszero(prev) && iszero(curr))
        return (zero(T), (n + 1, zero(T), zero(T)))
    end
    nxt = (sqrt(T(2)) * h.ξ * curr - sqrt(T(n)) * prev) / sqrt(T(n + 1))
    return (nxt, (n + 1, curr, nxt))
end

"""
    fill_hermite_values!(out::AbstractVector, iter) -> out

Populate `out[1:length(iter)]` in place with values produced by a Hermite iterator
([`NormalizedHermites`](@ref), [`AWHermiteFunctions`](@ref), or
[`SWHermiteFunctions`](@ref)) with zero heap allocations.
"""
@inline function fill_hermite_values!(
        out::AbstractVector,
        iter::Union{NormalizedHermites, AWHermiteFunctions, SWHermiteFunctions},
    )
    @inbounds for (j, val) in enumerate(iter)
        out[j] = val
    end
    return out
end

"""
    evaluate_vdf(C_slice, vx, vy, vz, sp::HermiteSpecies)

Reconstruct the velocity distribution function `f^s(vx, vy, vz)` from a 3D
dense Hermite coefficient array `C_slice[n+1, m+1, p+1]` or a compressed
sparse coefficient vector `C_vec` using Koshkarov Eq. (14). Preserves the
promoted floating-point type of the inputs (e.g. `Float32` or `Float64`).
"""
function evaluate_vdf(
        C_slice::AbstractArray{<:Real, 3},
        vx::Real, vy::Real, vz::Real,
        sp::HermiteSpecies,
    )
    T = float(promote_type(eltype(C_slice), typeof(vx), typeof(vy), typeof(vz), eltype(sp.u)))
    ξx = (T(vx) - T(sp.u[1])) / T(sp.alpha[1])
    ξy = (T(vy) - T(sp.u[2])) / T(sp.alpha[2])
    ξz = (T(vz) - T(sp.u[3])) / T(sp.alpha[3])
    Mx, My, Mz = sp.M

    val = zero(T)
    @inbounds for (p, ψz) in enumerate(AWHermiteFunctions{T}(ξz, Mz - 1))
        s_m = zero(T)
        for (m, ψy) in enumerate(AWHermiteFunctions{T}(ξy, My - 1))
            s_n = zero(T)
            for (n, ψx) in enumerate(AWHermiteFunctions{T}(ξx, Mx - 1))
                s_n += T(C_slice[n, m, p]) * ψx
            end
            s_m += ψy * s_n
        end
        val += ψz * s_m
    end
    return val
end

"""
    evaluate_vdf!(ψx, ψy, ψz, C_vec, vx, vy, vz, sp::HermiteSpecies)

Zero-allocation evaluation of `f^s(vx, vy, vz)` for a compressed
`SparseModeTable` species using caller-supplied scratch vectors `ψx`, `ψy`, `ψz`
of lengths `sp.M`.
"""
function evaluate_vdf!(
        ψx::AbstractVector{T},
        ψy::AbstractVector{T},
        ψz::AbstractVector{T},
        C_vec::AbstractVector{<:Real},
        vx::Real, vy::Real, vz::Real,
        sp::HermiteSpecies,
    )::T where {T <: AbstractFloat}
    mt = sp.mode_table
    mt === nothing && throw(
        ArgumentError("evaluate_vdf!(..., ::AbstractVector, ...) requires a compressed SparseModeTable species")
    )
    Mx, My, Mz = sp.M
    ξx = (T(vx) - T(sp.u[1])) / T(sp.alpha[1])
    ξy = (T(vy) - T(sp.u[2])) / T(sp.alpha[2])
    ξz = (T(vz) - T(sp.u[3])) / T(sp.alpha[3])

    fill_hermite_values!(ψx, AWHermiteFunctions{T}(ξx, Mx - 1))
    fill_hermite_values!(ψy, AWHermiteFunctions{T}(ξy, My - 1))
    fill_hermite_values!(ψz, AWHermiteFunctions{T}(ξz, Mz - 1))

    val = zero(T)
    @inbounds for h in 1:mt.n_modes
        n, m, p = mt.modes[h]
        val += T(C_vec[h]) * ψx[n + 1] * ψy[m + 1] * ψz[p + 1]
    end
    return val
end

function evaluate_vdf(
        C_vec::AbstractVector{<:Real},
        vx::Real, vy::Real, vz::Real,
        sp::HermiteSpecies,
    )
    sp.mode_table === nothing && throw(
        ArgumentError("evaluate_vdf(::AbstractVector, ...) requires a compressed SparseModeTable species")
    )
    T = float(promote_type(eltype(C_vec), typeof(vx), typeof(vy), typeof(vz), eltype(sp.u)))
    Mx, My, Mz = sp.M
    buf = Vector{T}(undef, Mx + My + Mz)
    ψx = @view buf[1:Mx]
    ψy = @view buf[(Mx + 1):(Mx + My)]
    ψz = @view buf[(Mx + My + 1):(Mx + My + Mz)]
    return evaluate_vdf!(ψx, ψy, ψz, C_vec, vx, vy, vz, sp)
end

"""
    hermite_sw_to_aw_matrix(M::Int, ::Type{FT} = Float64) -> Matrix{FT}

Build the exact `M × M` upper-triangular conversion matrix `S` mapping normalized
symmetrically-weighted (SW) Hermite coefficients `c` (in `h_l(√2 ξ)`) to
asymmetrically-weighted (AW) Hermite coefficients `C` (in `h_n(ξ)`):

    h_l(√2 ξ) = ∑_{n=0}^{l} S[n+1, l+1] h_n(ξ)

so that for matching shift and width (`u = v0`, `α = w`),
`e^{-ξ²} ∑_l c_l h_l(√2 ξ) = ∑_n C_n ψ_n(ξ)` with `C = (√π / α) * S * c`
when `ψ_n(ξ) = π^(-1/2) e^{-ξ²} h_n(ξ)` (or `C = (1 / α) * S * c` for unit-density
SW series whose prefactor already contains `π^(-1/2)`).

Note: `S[n+1, n+1] = 2^(n/2)`, so converting very high SW orders amplifies
floating-point roundoff by `2^(L/2)`.
"""
function hermite_sw_to_aw_matrix(M::Int, ::Type{FT} = Float64) where {FT <: AbstractFloat}
    M >= 1 || throw(ArgumentError("Hermite mode count M must be >= 1, got $M"))
    S = zeros(Float64, M, M)
    @inbounds begin
        S[1, 1] = 1.0
        if M >= 2
            S[2, 2] = sqrt(2.0)
        end
        for l in 1:(M - 2)
            inv_sl = inv(sqrt(Float64(l + 1)))
            sl = sqrt(Float64(l))
            for n in 0:(l + 1)
                tm = n > 0 ? sqrt(2.0 * n) * S[n, l + 1] : 0.0
                tp = (n + 1) <= l ? sqrt(2.0 * (n + 1)) * S[n + 2, l + 1] : 0.0
                tl = n <= (l - 1) ? sl * S[n + 1, l] : 0.0
                S[n + 1, l + 2] = inv_sl * (tm + tp - tl)
            end
        end
    end
    return Matrix{FT}(S)
end

"""
    hermite_aw_to_sw_matrix(M::Int, ::Type{FT} = Float64) -> Matrix{FT}

Build the exact `M × M` upper-triangular conversion matrix `R = S⁻¹` mapping
normalized asymmetrically-weighted (AW) Hermite coefficients (in `h_n(ξ)`) to
symmetrically-weighted (SW) Hermite coefficients (in `h_l(√2 ξ)`):

    h_n(ξ) = ∑_{l=0}^{n} R[l+1, n+1] h_l(√2 ξ)
"""
function hermite_aw_to_sw_matrix(M::Int, ::Type{FT} = Float64) where {FT <: AbstractFloat}
    M >= 1 || throw(ArgumentError("Hermite mode count M must be >= 1, got $M"))
    R = zeros(Float64, M, M)
    @inbounds begin
        R[1, 1] = 1.0
        if M >= 2
            R[2, 2] = inv(sqrt(2.0))
        end
        for n in 1:(M - 2)
            inv_sn = inv(sqrt(Float64(n + 1)))
            sn = sqrt(Float64(n))
            for l in 0:(n + 1)
                tm = l > 0 ? sqrt(0.5 * l) * R[l, n + 1] : 0.0
                tp = (l + 1) <= n ? sqrt(0.5 * (l + 1)) * R[l + 2, n + 1] : 0.0
                tn = l <= (n - 1) ? sn * R[l + 1, n] : 0.0
                R[l + 1, n + 2] = inv_sn * (tm + tp - tn)
            end
        end
    end
    return Matrix{FT}(R)
end

# Golub-Welsch Gauss-Hermite nodes and weights for ∫ exp(-ξ²) g(ξ) dξ ≈ ∑ w_q g(ξ_q)
function _gauss_hermite_nodes_weights(Q::Int)::Tuple{Vector{Float64}, Vector{Float64}}
    Q >= 1 || throw(ArgumentError("Quadrature order Q must be >= 1, got $Q"))
    Q == 1 && return ([0.0], [sqrt(pi)])
    ev = [sqrt(0.5 * i) for i in 1:(Q - 1)]
    F = eigen(SymTridiagonal(zeros(Q), ev))
    nodes = F.values
    sq_pi = sqrt(pi)
    weights = [sq_pi * F.vectors[1, j] * F.vectors[1, j] for j in 1:Q]
    return nodes, weights
end

"""
    hermite_basis_transform_matrix(M, u_old, alpha_old, u_new, alpha_new, ::Type{FT}=Float64) -> Matrix{FT}

Compute the exact `M × M` lower-triangular AW Hermite change-of-basis matrix `T`
mapping coefficients expanded around `(u_old, alpha_old)` to `(u_new, alpha_new)`,
strictly conserving moments up to degree `M - 1` (including mass, momentum, and energy
whenever `M >= 3`).
"""
function hermite_basis_transform_matrix(
        M::Int,
        u_old::Real,
        alpha_old::Real,
        u_new::Real,
        alpha_new::Real,
        ::Type{FT} = Float64,
    ) where {FT <: AbstractFloat}
    M >= 1 || throw(ArgumentError("Hermite mode count M must be >= 1, got $M"))
    ao = Float64(alpha_old)
    an = Float64(alpha_new)
    ao > 0.0 || throw(ArgumentError("alpha_old must be > 0, got $alpha_old"))
    an > 0.0 || throw(ArgumentError("alpha_new must be > 0, got $alpha_new"))

    ρ = ao / an
    δ = (Float64(u_old) - Float64(u_new)) / an
    sqrt2 = sqrt(2.0)

    T = zeros(Float64, M, M)
    @inbounds begin
        T[1, 1] = ρ
        if M >= 2
            T[2, 1] = sqrt2 * δ * ρ
            T[2, 2] = ρ * ρ
        end
        for k in 1:(M - 2)
            inv_sk = inv(sqrt(Float64(k + 1)))
            sk = sqrt(Float64(k))
            row = k + 2
            for n in 0:(k + 1)
                col = n + 1
                tm = n > 0 ? sqrt(Float64(n)) * T[k + 1, n] : 0.0
                tp = (n + 1) <= k ? sqrt(Float64(n + 1)) * T[k + 1, n + 2] : 0.0
                ts = n <= k ? sqrt2 * δ * T[k + 1, col] : 0.0
                tk = n <= (k - 1) ? sk * T[k, col] : 0.0
                T[row, col] = inv_sk * (ρ * (tm + tp) + ts - tk)
            end
        end
    end
    return Matrix{FT}(T)
end

"""
    update_species_basis!(sp::HermiteSpecies{FT}, u_new::NTuple{3, Real}, alpha_new::NTuple{3, Real})

Update the shift `u`, scaling `alpha`, and upwind streaming matrices `(A_pos, A_neg, lambda_max)`
of `sp` in place.
"""
function update_species_basis!(
        sp::HermiteSpecies{FT},
        u_new::NTuple{3, Real},
        alpha_new::NTuple{3, Real},
    ) where {FT <: AbstractFloat}
    all(a -> a > 0, alpha_new) || throw(ArgumentError("alpha_new must have positive components, got $alpha_new"))
    u_sv = SVector{3, FT}(FT(u_new[1]), FT(u_new[2]), FT(u_new[3]))
    α_sv = SVector{3, FT}(FT(alpha_new[1]), FT(alpha_new[2]), FT(alpha_new[3]))

    Axp, Axn, λx = build_streaming_matrices(sp.Nv[1], u_sv[1], α_sv[1])
    Ayp, Ayn, λy = build_streaming_matrices(sp.Nv[2], u_sv[2], α_sv[2])
    Azp, Azn, λz = build_streaming_matrices(sp.Nv[3], u_sv[3], α_sv[3])

    sp.u = u_sv
    sp.alpha = α_sv
    sp.A_pos = (Axp, Ayp, Azp)
    sp.A_neg = (Axn, Ayn, Azn)
    sp.lambda_max = SVector{3, FT}(λx, λy, λz)
    return sp
end
