# ==============================================================================
# General Non-Maxwellian & Tabulated VDF Projection (AW / SW / Gauss-Hermite)
# ==============================================================================
# Pure-Julia, AMReX-free projection utilities inspired by PlasmaBO.jl#73's
# separable trapezoid contractions and normalized Hermite iterators.

function _trapezoid_weights(x::AbstractVector)::Vector{Float64}
    nx = length(x)
    nx >= 2 || throw(ArgumentError("Velocity grid must have at least 2 nodes, got $nx"))
    w = zeros(Float64, nx)
    @inbounds for i in 1:(nx - 1)
        x0 = Float64(x[i])
        x1 = Float64(x[i + 1])
        h = x1 - x0
        h > 0.0 || throw(ArgumentError("Velocity grid must be strictly ascending"))
        half_h = 0.5 * h
        w[i] += half_h
        w[i + 1] += half_h
    end
    return w
end

# Orthonormal right-handed frame (e1, e2, b) matching PlasmaPopulations._field_aligned_basis
function _field_aligned_frame(
        b_hat::NTuple{3, Real},
    )::Tuple{SVector{3, Float64}, SVector{3, Float64}, SVector{3, Float64}}
    bv = SVector{3, Float64}(Float64(b_hat[1]), Float64(b_hat[2]), Float64(b_hat[3]))
    bn = norm(bv)
    bn > 0.0 || throw(ArgumentError("b_hat must be nonzero, got $b_hat"))
    b = bv / bn
    x, y, z = b[1], b[2], b[3]
    if z < 0.0
        ρ = hypot(x, y)
        if iszero(ρ)
            return (
                SVector{3, Float64}(1.0, 0.0, 0.0),
                SVector{3, Float64}(0.0, -1.0, 0.0),
                b,
            )
        end
        x /= ρ
        y /= ρ
        k = 1.0 - z
    else
        k = inv(1.0 + z)
    end
    c = -x * y * k
    e1 = SVector{3, Float64}(1.0 - x * x * k, c, -b[1])
    e2 = SVector{3, Float64}(c, 1.0 - y * y * k, -b[2])
    return (e1, e2, b)
end

function _axis_aligned_info(b::SVector{3, Float64})::Tuple{Int, Float64}
    tol = 1.0e-12
    @inbounds for d in 1:3
        if abs(abs(b[d]) - 1.0) <= tol
            return (d, b[d] >= 0.0 ? 1.0 : -1.0)
        end
    end
    return (0, 0.0)
end

# Ring normalization integral A_s = ∫_0^∞ 2 χ exp(-(χ - b_s)²) dχ = exp(-b_s²) + √π b_s erfc(-b_s)
function _ring_norm_factor(b_s::Float64)::Float64
    b_s >= 0.0 || throw(ArgumentError("b_s = vr_perp / w_perp must be >= 0, got $b_s"))
    b_s == 0.0 && return 1.0
    x_max = b_s + 10.0
    step = 0.05
    n = ceil(Int, x_max / step) + 1
    xs = range(0.0, x_max; length = n)
    h = Float64(xs[2] - xs[1])
    acc = 0.0
    @inbounds for i in 1:n
        χ = xs[i]
        d = χ - b_s
        val = 2.0 * χ * exp(-d * d)
        wt = (i == 1 || i == n) ? 0.5 : 1.0
        acc += wt * val
    end
    return acc * h
end

@inline function _default_sw_order(M::Int, ::Type{FT} = Float64)::Int where {FT <: AbstractFloat}
    if FT === Float32
        return min(max(M - 1, M + 7), 14)
    end
    return min(max(M - 1, M + 15), 28)
end

function _aw_projection_matrix(
        v::AbstractVector,
        u::Float64,
        α::Float64,
        M::Int,
    )::Matrix{Float64}
    w = _trapezoid_weights(v)
    B = zeros(Float64, length(v), M)
    inv_α = inv(α)
    @inbounds for i in eachindex(v)
        ξ = (Float64(v[i]) - u) * inv_α
        wi = w[i] * inv_α
        for (n, h) in enumerate(NormalizedHermites{Float64}(ξ, M - 1))
            B[i, n] = wi * h
        end
    end
    return B
end

# B[i, l+1] = √2 * w_i * ∑_{s ∈ signs} φ_l(√2 (s * v_i - u) / α)
function _sw_projection_matrix(
        v::AbstractVector,
        u::Float64,
        α::Float64,
        L::Int;
        signs = (1,),
    )::Matrix{Float64}
    w = _trapezoid_weights(v)
    B = zeros(Float64, length(v), L + 1)
    sqrt2 = sqrt(2.0)
    inv_α = inv(α)
    @inbounds for i in eachindex(v)
        wi = sqrt2 * w[i]
        vi = Float64(v[i])
        for s in signs
            ξ = sqrt2 * (s * vi - u) * inv_α
            for (l, φ) in enumerate(SWHermiteFunctions{Float64}(ξ, L))
                B[i, l] += wi * φ
            end
        end
    end
    return B
end

function _sw_to_aw_projection_matrix(
        v::AbstractVector,
        u::Float64,
        α::Float64,
        M::Int,
        L_sw::Int,
    )::Matrix{Float64}
    B_sw = _sw_projection_matrix(v, u, α, L_sw)
    S = hermite_sw_to_aw_matrix(max(M, L_sw + 1), Float64)
    return (B_sw * transpose(@view S[1:M, 1:(L_sw + 1)])) ./ α
end

function _gh_aw_projection_matrix(
        u::Float64,
        α::Float64,
        M::Int,
        Q::Int,
    )::Tuple{Vector{Float64}, Matrix{Float64}}
    nodes, weights = _gauss_hermite_nodes_weights(Q)
    v = [u + α * ξ for ξ in nodes]
    B = zeros(Float64, Q, M)
    @inbounds for q in 1:Q
        ξ = nodes[q]
        # Integral ∫ f(v) h_n(ξ) dξ = ∫ [f(u+αξ) exp(ξ²) h_n(ξ)] exp(-ξ²) dξ
        wq = weights[q] * exp(ξ * ξ)
        for (n, h) in enumerate(NormalizedHermites{Float64}(ξ, M - 1))
            B[q, n] = wq * h
        end
    end
    return v, B
end

function _contract_3d_separable(
        F::AbstractArray{<:Real, 3},
        Bx::Matrix{Float64},
        By::Matrix{Float64},
        Bz::Matrix{Float64},
    )::Array{Float64, 3}
    nx, ny, nz = size(F)
    mx = size(Bx, 2)
    my = size(By, 2)
    mz = size(Bz, 2)
    F64 = F isa Array{Float64, 3} ? F : Array{Float64, 3}(F)

    T1 = Matrix{Float64}(undef, mx, ny * nz)
    mul!(T1, transpose(Bx), reshape(F64, nx, ny * nz))
    T1_3 = reshape(T1, mx, ny, nz)

    T2 = Array{Float64, 3}(undef, mx, my, nz)
    tmp_y = Matrix{Float64}(undef, mx, my)
    @inbounds for k in 1:nz
        mul!(tmp_y, @view(T1_3[:, :, k]), By)
        @views T2[:, :, k] .= tmp_y
    end

    out = Matrix{Float64}(undef, mx * my, mz)
    mul!(out, reshape(T2, mx * my, nz), Bz)
    return reshape(out, mx, my, mz)
end

function _pack_species_coeffs(C_dense::Array{Float64, 3}, sp::HermiteSpecies{FT}) where {FT <: AbstractFloat}
    mt = sp.mode_table
    if mt === nothing
        return Array{FT, 3}(C_dense)
    end
    nm = mt.n_modes
    out = Vector{FT}(undef, nm)
    @inbounds for h in 1:nm
        n, m, p = mt.modes[h]
        out[h] = FT(C_dense[n + 1, m + 1, p + 1])
    end
    return out
end

function _unpack_species_coeffs(C_in::AbstractArray{<:Real}, sp::HermiteSpecies)::Array{Float64, 3}
    if ndims(C_in) == 3
        size(C_in) == sp.M || throw(
            DimensionMismatch("Expected dense coefficient shape $(sp.M), got $(size(C_in))")
        )
        return Array{Float64, 3}(C_in)
    elseif ndims(C_in) == 1
        mt = sp.mode_table
        mt === nothing && throw(
            ArgumentError("1D coefficient vector requires a compressed SparseModeTable species")
        )
        length(C_in) == mt.n_modes || throw(
            DimensionMismatch("Expected sparse coefficient length $(mt.n_modes), got $(length(C_in))")
        )
        C_dense = zeros(Float64, sp.M...)
        @inbounds for h in 1:mt.n_modes
            n, m, p = mt.modes[h]
            C_dense[n + 1, m + 1, p + 1] = Float64(C_in[h])
        end
        return C_dense
    else
        throw(ArgumentError("Coefficient array must be 3D (dense) or 1D (sparse), got $(ndims(C_in))D"))
    end
end

"""
    maxwellian_sum_coeffs(components, sp::HermiteSpecies{FT})

Compute exact AW Hermite expansion coefficients for a weighted sum of shifted
anisotropic Maxwellian populations `components`, where each entry is a tuple or
named tuple `(density, V, vT)` with scalar `density` and 3-tuples/vectors `V`, `vT`.
Returns an `Array{FT, 3}` for dense species or a `Vector{FT}` for compressed
`SparseModeTable` species.
"""
function maxwellian_sum_coeffs(components, sp::HermiteSpecies{FT}) where {FT <: AbstractFloat}
    Mx, My, Mz = sp.M
    C_dense = zeros(Float64, Mx, My, Mz)
    cx = Vector{Float64}(undef, Mx)
    cy = Vector{Float64}(undef, My)
    cz = Vector{Float64}(undef, Mz)
    ux, uy, uz = Float64(sp.u[1]), Float64(sp.u[2]), Float64(sp.u[3])
    αx, αy, αz = Float64(sp.alpha[1]), Float64(sp.alpha[2]), Float64(sp.alpha[3])

    for comp in components
        dens = Float64(comp[1])
        V = comp[2]
        vT = comp[3]
        fill_maxwellian_1d_coeffs!(cx, Mx, Float64(V[1]), Float64(vT[1]), ux, αx)
        fill_maxwellian_1d_coeffs!(cy, My, Float64(V[2]), Float64(vT[2]), uy, αy)
        fill_maxwellian_1d_coeffs!(cz, Mz, Float64(V[3]), Float64(vT[3]), uz, αz)
        @inbounds for p in 1:Mz, m in 1:My
            d_cp_cm = dens * cz[p] * cy[m]
            for n in 1:Mx
                C_dense[n, m, p] += d_cp_cm * cx[n]
            end
        end
    end
    return _pack_species_coeffs(C_dense, sp)
end

function _build_1d_proj_pair(
        M::Int,
        u::Float64,
        α::Float64,
        method::Symbol,
        v_half_width::Float64,
        n_pts::Union{Nothing, Int},
        n_quad::Union{Nothing, Int},
        sw_order::Union{Nothing, Int},
        ::Type{FT} = Float64,
    )::Tuple{Vector{Float64}, Matrix{Float64}} where {FT <: AbstractFloat}
    if method === :gauss_hermite
        Q = n_quad === nothing ? max(M + 12, 2 * M + 4) : n_quad
        return _gh_aw_projection_matrix(u, α, M, Q)
    elseif method === :sw || method === :aw
        np = n_pts === nothing ? max(65, ceil(Int, 12 * v_half_width) + 1) : n_pts
        v = collect(range(u - v_half_width * α, u + v_half_width * α; length = np))
        if method === :sw
            L_sw = sw_order === nothing ? _default_sw_order(M, FT) : sw_order
            B = _sw_to_aw_projection_matrix(v, u, α, M, L_sw)
        else
            B = _aw_projection_matrix(v, u, α, M)
        end
        return v, B
    else
        throw(ArgumentError("Unsupported projection method :$method (use :sw, :aw, or :gauss_hermite)"))
    end
end

"""
    project_vdf_1d(f, M::Int, u::Real, alpha::Real;
                   method::Symbol = :sw, v_half_width::Real = 10.0,
                   n_pts = nothing, n_quad = nothing, sw_order = nothing) -> Vector{Float64}

Project a 1D velocity distribution callable `f(v)` onto `M` AW Hermite modes
(`n = 0:(M-1)`) centered at shift `u` with thermal scale `alpha`.

Supported `method` values:
- `:sw` (default): symmetrically-weighted trapezoid projection followed by the
  exact upper-triangular [`hermite_sw_to_aw_matrix`](@ref) conversion (stable
  for heavy-tailed or sharp-cutoff distributions).
- `:aw`: direct asymmetrically-weighted trapezoid projection.
- `:gauss_hermite`: Golub–Welsch Gauss–Hermite quadrature (exact for polynomials
  times a Gaussian).
"""
function project_vdf_1d(
        f,
        M::Int,
        u::Real,
        alpha::Real;
        method::Symbol = :sw,
        v_half_width::Real = 10.0,
        n_pts::Union{Nothing, Int} = nothing,
        n_quad::Union{Nothing, Int} = nothing,
        sw_order::Union{Nothing, Int} = nothing,
    )::Vector{Float64}
    M >= 1 || throw(ArgumentError("Hermite mode count M must be >= 1, got $M"))
    αf = Float64(alpha)
    αf > 0.0 || throw(ArgumentError("Thermal scaling alpha must be > 0, got $alpha"))
    np_use = (n_pts === nothing && method !== :gauss_hermite) ? max(201, 20 * ceil(Int, Float64(v_half_width)) + 1) : n_pts
    v, B = _build_1d_proj_pair(
        M, Float64(u), αf, method, Float64(v_half_width), np_use, n_quad, sw_order, Float64,
    )
    vals = Float64[Float64(f(vi)) for vi in v]
    return transpose(B) * vals
end

"""
    project_vdf(vx, vy, vz, F::AbstractArray{<:Real, 3}, sp::HermiteSpecies{FT};
                method::Symbol = :aw, sw_order = nothing)
    project_vdf(f, sp::HermiteSpecies{FT};
                method::Symbol = :sw, v_half_width::Real = 8.0,
                n_pts = nothing, n_quad = nothing, sw_order = nothing)

Project a 3D velocity distribution function onto the AW Hermite basis of `sp`.

- Tabulated form `(vx, vy, vz, F)` integrates directly on the provided ascending
  velocity grid nodes (default `method = :aw`, avoiding interpolation error and
  preserving discrete low-order moments).
- Callable form `f(vx, vy, vz)` integrates on a separable 3D grid (default
  `method = :sw` for `L²` stability on heavy-tailed distributions; also supports
  `:aw` and `:gauss_hermite`).

Returns an `Array{FT, 3}` for dense species or a `Vector{FT}` for compressed
`SparseModeTable` species.
"""
function project_vdf(
        vx::AbstractVector,
        vy::AbstractVector,
        vz::AbstractVector,
        F::AbstractArray{<:Real, 3},
        sp::HermiteSpecies{FT};
        method::Symbol = :aw,
        sw_order::Union{Nothing, Int, NTuple{3, Int}} = nothing,
    ) where {FT <: AbstractFloat}
    size(F) == (length(vx), length(vy), length(vz)) || throw(
        DimensionMismatch(
            "F has size $(size(F)), expected ($(length(vx)), $(length(vy)), $(length(vz)))"
        )
    )
    Mx, My, Mz = sp.M
    ux, uy, uz = Float64(sp.u[1]), Float64(sp.u[2]), Float64(sp.u[3])
    αx, αy, αz = Float64(sp.alpha[1]), Float64(sp.alpha[2]), Float64(sp.alpha[3])
    if method === :aw
        Bx = _aw_projection_matrix(vx, ux, αx, Mx)
        By = _aw_projection_matrix(vy, uy, αy, My)
        Bz = _aw_projection_matrix(vz, uz, αz, Mz)
    elseif method === :sw
        sw_t = sw_order === nothing ?
            (_default_sw_order(Mx, FT), _default_sw_order(My, FT), _default_sw_order(Mz, FT)) :
            (sw_order isa Int ? (sw_order, sw_order, sw_order) : sw_order)
        Bx = _sw_to_aw_projection_matrix(vx, ux, αx, Mx, sw_t[1])
        By = _sw_to_aw_projection_matrix(vy, uy, αy, My, sw_t[2])
        Bz = _sw_to_aw_projection_matrix(vz, uz, αz, Mz, sw_t[3])
    else
        throw(ArgumentError("Unsupported tabulated projection method :$method (use :aw or :sw)"))
    end
    C_dense = _contract_3d_separable(F, Bx, By, Bz)
    return _pack_species_coeffs(C_dense, sp)
end

function project_vdf(
        f,
        sp::HermiteSpecies{FT};
        method::Symbol = :sw,
        v_half_width::Real = 8.0,
        n_pts::Union{Nothing, Int, NTuple{3, Int}} = nothing,
        n_quad::Union{Nothing, Int, NTuple{3, Int}} = nothing,
        sw_order::Union{Nothing, Int, NTuple{3, Int}} = nothing,
    ) where {FT <: AbstractFloat}
    Mx, My, Mz = sp.M
    vw = Float64(v_half_width)
    np_t = n_pts === nothing ? (nothing, nothing, nothing) :
        (n_pts isa Int ? (n_pts, n_pts, n_pts) : n_pts)
    nq_t = n_quad === nothing ? (nothing, nothing, nothing) :
        (n_quad isa Int ? (n_quad, n_quad, n_quad) : n_quad)
    sw_t = sw_order === nothing ? (nothing, nothing, nothing) :
        (sw_order isa Int ? (sw_order, sw_order, sw_order) : sw_order)

    # Keep default 3D grid fast (65³ ≈ 2.7e5 evals) while resolving active axes
    np_use = ntuple(3) do d
        if np_t[d] !== nothing
            return np_t[d]
        elseif method === :gauss_hermite
            return nothing
        else
            return max(65, ceil(Int, 8 * vw) + 1)
        end
    end
    nq_use = ntuple(3) do d
        if nq_t[d] !== nothing
            return nq_t[d]
        elseif method === :gauss_hermite
            return max(sp.M[d] + 8, 16)
        else
            return nothing
        end
    end

    vx, Bx = _build_1d_proj_pair(Mx, Float64(sp.u[1]), Float64(sp.alpha[1]), method, vw, np_use[1], nq_use[1], sw_t[1], FT)
    vy, By = _build_1d_proj_pair(My, Float64(sp.u[2]), Float64(sp.alpha[2]), method, vw, np_use[2], nq_use[2], sw_t[2], FT)
    vz, Bz = _build_1d_proj_pair(Mz, Float64(sp.u[3]), Float64(sp.alpha[3]), method, vw, np_use[3], nq_use[3], sw_t[3], FT)

    F = Array{Float64, 3}(undef, length(vx), length(vy), length(vz))
    @inbounds for k in eachindex(vz), j in eachindex(vy), i in eachindex(vx)
        F[i, j, k] = Float64(f(vx[i], vy[j], vz[k]))
    end
    C_dense = _contract_3d_separable(F, Bx, By, Bz)
    return _pack_species_coeffs(C_dense, sp)
end

# Compute normalized SW gyrotropic coefficients c[l+1, m+1] from 2D table F[i_perp, i_para]
# using the mirrored trapezoid formula of PlasmaBO.jl#73.
function _project_gyrotropic_table_to_sw(
        v_perp::AbstractVector,
        v_para::AbstractVector,
        F::AbstractMatrix{<:Real},
        w_perp::Float64,
        w_para::Float64,
        vd_para::Float64,
        vr_perp::Float64,
        N_para::Int,
        N_perp::Int,
    )::Matrix{Float64}
    size(F) == (length(v_perp), length(v_para)) || throw(
        DimensionMismatch(
            "Gyrotropic F has size $(size(F)), expected ($(length(v_perp)), $(length(v_para)))"
        )
    )
    Float64(v_perp[1]) >= 0.0 || throw(
        DomainError(v_perp[1], "Gyrotropic v_perp grid must satisfy v_perp[1] >= 0")
    )
    B_perp = _sw_projection_matrix(v_perp, vr_perp, w_perp, N_perp; signs = (1, -1))
    B_para = _sw_projection_matrix(v_para, vd_para, w_para, N_para; signs = (1,))
    A_s = _ring_norm_factor(vr_perp / w_perp)
    # 1 / (π w_para w_perp f0_peak) = √π w_perp A_s (the factor of 2 is already in √2 * √2)
    scale = sqrt(pi) * w_perp * A_s
    F64 = F isa Matrix{Float64} ? F : Matrix{Float64}(F)
    return scale .* (transpose(B_para) * transpose(F64) * B_perp)
end

# Helper: project a 2D array G[i1, i2] onto (M1, M2) AW modes using separable B1, B2
function _contract_2d_separable!(
        out::AbstractMatrix{Float64},
        G::Matrix{Float64},
        B1::Matrix{Float64},
        B2::Matrix{Float64},
        tmp::Matrix{Float64},
    )
    mul!(tmp, transpose(B1), G)
    mul!(out, tmp, B2)
    return out
end

"""
    project_sw_gyrotropic_coeffs(c::AbstractMatrix{<:Real}, w_perp, w_para, vd_para, vr_perp,
                                 sp::HermiteSpecies{FT};
                                 b_hat = (0.0, 0.0, 1.0), method = :sw,
                                 v_half_width = 8.0, n_pts = nothing)

Convert normalized gyrotropic symmetrically-weighted (SW) Hermite coefficients
`c[l+1, m+1]` (the `PlasmaBO.HermiteVDF` representation about a Gaussian ring with
widths `(w_perp, w_para)`, parallel drift `vd_para`, and ring speed `vr_perp`)
into 3D Cartesian AW Hermite coefficients for `sp`.

When `b_hat` is aligned with a Cartesian axis, the parallel direction is mapped
**exactly** via [`hermite_sw_to_aw_matrix`](@ref) composed with
[`hermite_basis_transform_matrix`](@ref), while the perpendicular plane is projected
separably.
"""
function project_sw_gyrotropic_coeffs(
        c::AbstractMatrix{<:Real},
        w_perp::Real,
        w_para::Real,
        vd_para::Real,
        vr_perp::Real,
        sp::HermiteSpecies{FT};
        b_hat::NTuple{3, Real} = (0.0, 0.0, 1.0),
        method::Symbol = :sw,
        v_half_width::Real = 8.0,
        n_pts::Union{Nothing, Int, NTuple{3, Int}} = nothing,
    ) where {FT <: AbstractFloat}
    wp = Float64(w_perp)
    wl = Float64(w_para)
    vdl = Float64(vd_para)
    vr = Float64(vr_perp)
    (wp > 0.0 && wl > 0.0) || throw(ArgumentError("w_perp and w_para must be positive"))
    vr >= 0.0 || throw(ArgumentError("vr_perp must be >= 0"))

    L_c = size(c, 1) - 1
    M_c = size(c, 2) - 1
    A_s = _ring_norm_factor(vr / wp)
    f0_peak = inv(sqrt(pi)^3 * wl * wp * wp * A_s)
    c64 = c isa Matrix{Float64} ? c : Matrix{Float64}(c)

    e1, e2, b = _field_aligned_frame(b_hat)
    d_para, sgn = _axis_aligned_info(b)

    if d_para != 0
        # Fast exact-parallel + 2D-perpendicular separable path
        d1, d2 = d_para == 1 ? (2, 3) : (d_para == 2 ? (1, 3) : (1, 2))
        M_para = sp.M[d_para]
        M1, M2 = sp.M[d1], sp.M[d2]
        u_para_ref = sgn * vdl

        # Parallel AW matrix C_para[n_para + 1, m + 1] mapped to (sp.u[d_para], sp.alpha[d_para])
        M_work = max(M_para, L_c + 1)
        S = hermite_sw_to_aw_matrix(M_work, Float64)
        C_l = zeros(Float64, M_work, M_c + 1)
        mul!(C_l, @view(S[:, 1:(L_c + 1)]), c64)
        C_l ./= wl
        if sgn < 0.0
            @inbounds for m in 1:(M_c + 1), l in 1:M_work
                iseven(l) && (C_l[l, m] = -C_l[l, m])
            end
        end
        T_para = hermite_basis_transform_matrix(
            M_work, u_para_ref, wl, Float64(sp.u[d_para]), Float64(sp.alpha[d_para]), Float64,
        )
        C_para = (@view(T_para[1:M_para, :])) * C_l

        # 2D perpendicular projection of each radial SW basis function g_m(v_perp)
        vw = Float64(v_half_width)
        np_t = n_pts === nothing ? (nothing, nothing, nothing) :
            (n_pts isa Int ? (n_pts, n_pts, n_pts) : n_pts)
        np1 = np_t[d1] === nothing ? max(81, ceil(Int, 12 * vw) + 1) : np_t[d1]
        np2 = np_t[d2] === nothing ? max(81, ceil(Int, 12 * vw) + 1) : np_t[d2]
        u1, u2 = Float64(sp.u[d1]), Float64(sp.u[d2])
        α1, α2 = Float64(sp.alpha[d1]), Float64(sp.alpha[d2])
        half1 = max(vw * α1, vr + vw * wp)
        half2 = max(vw * α2, vr + vw * wp)
        v1 = collect(range(u1 - half1, u1 + half1; length = np1))
        v2 = collect(range(u2 - half2, u2 + half2; length = np2))
        if method === :sw
            L1 = _default_sw_order(M1, FT)
            L2 = _default_sw_order(M2, FT)
            B1 = _sw_to_aw_projection_matrix(v1, u1, α1, M1, L1)
            B2 = _sw_to_aw_projection_matrix(v2, u2, α2, M2, L2)
        elseif method === :aw
            B1 = _aw_projection_matrix(v1, u1, α1, M1)
            B2 = _aw_projection_matrix(v2, u2, α2, M2)
        else
            throw(ArgumentError("Unsupported method :$method for project_sw_gyrotropic_coeffs (use :sw or :aw)"))
        end

        perp_norm = inv(pi * wp * wp * A_s)
        sqrt2 = sqrt(2.0)
        inv_wp = inv(wp)
        # Precompute 2D perpendicular AW mode tables for m = 0:M_c
        # P_m[i1, i2, m+1] evaluated on the fly into G_m
        C_perp = Array{Float64, 3}(undef, M1, M2, M_c + 1)
        G_m = Matrix{Float64}(undef, np1, np2)
        tmp_2d = Matrix{Float64}(undef, M1, np2)
        r_mat = Matrix{Float64}(undef, np1, np2)
        @inbounds for j in 1:np2, i in 1:np1
            r_mat[i, j] = hypot(v1[i], v2[j])
        end
        # Evaluate φ_m(√2 (r - vr) / wp) recurrence directly across grid
        g_prev = zeros(Float64, np1, np2)
        g_curr = Matrix{Float64}(undef, np1, np2)
        @inbounds for j in 1:np2, i in 1:np1
            ξ = sqrt2 * (r_mat[i, j] - vr) * inv_wp
            g_curr[i, j] = exp(-0.5 * ξ * ξ)
            G_m[i, j] = perp_norm * g_curr[i, j]
        end
        _contract_2d_separable!(@view(C_perp[:, :, 1]), G_m, B1, B2, tmp_2d)
        for m in 0:(M_c - 1)
            inv_sm = inv(sqrt(Float64(m + 1)))
            sm = sqrt(Float64(m))
            @inbounds for j in 1:np2, i in 1:np1
                ξ = sqrt2 * (r_mat[i, j] - vr) * inv_wp
                g_next = (sqrt2 * ξ * g_curr[i, j] - sm * g_prev[i, j]) * inv_sm
                g_prev[i, j] = g_curr[i, j]
                g_curr[i, j] = g_next
                G_m[i, j] = perp_norm * g_next
            end
            _contract_2d_separable!(@view(C_perp[:, :, m + 2]), G_m, B1, B2, tmp_2d)
        end

        C_dense = zeros(Float64, sp.M...)
        @inbounds if d_para == 1
            for m in 1:(M_c + 1), p in 1:M2, j in 1:M1, n in 1:M_para
                C_dense[n, j, p] += C_para[n, m] * C_perp[j, p, m]
            end
        elseif d_para == 2
            for m in 1:(M_c + 1), p in 1:M2, j in 1:M_para, n in 1:M1
                C_dense[n, j, p] += C_para[j, m] * C_perp[n, p, m]
            end
        else
            for m in 1:(M_c + 1), p in 1:M_para, j in 1:M2, n in 1:M1
                C_dense[n, j, p] += C_para[p, m] * C_perp[n, j, m]
            end
        end
        return _pack_species_coeffs(C_dense, sp)
    end

    # General oblique b_hat path
    sqrt2 = sqrt(2.0)
    inv_wl = inv(wl)
    inv_wp = inv(wp)
    hpara_buf = Vector{Float64}(undef, L_c + 1)
    hperp_buf = Vector{Float64}(undef, M_c + 1)
    f_sw = function (v_perp::Float64, v_para::Float64)
        ξl = sqrt2 * (v_para - vdl) * inv_wl
        ξp = sqrt2 * (v_perp - vr) * inv_wp
        fill_hermite_values!(hpara_buf, SWHermiteFunctions{Float64}(ξl, L_c))
        fill_hermite_values!(hperp_buf, SWHermiteFunctions{Float64}(ξp, M_c))
        s = 0.0
        @inbounds for m in 1:(M_c + 1)
            hm = hperp_buf[m]
            sl = 0.0
            for l in 1:(L_c + 1)
                sl += c64[l, m] * hpara_buf[l]
            end
            s += hm * sl
        end
        return f0_peak * s
    end
    return project_gyrotropic_vdf(
        f_sw, sp; b_hat = (b[1], b[2], b[3]),
        method = method, v_half_width = v_half_width, n_pts = n_pts,
    )
end

"""
    project_gyrotropic_vdf(f_gyro, sp::HermiteSpecies{FT};
                           b_hat = (0.0, 0.0, 1.0), method = :sw,
                           v_half_width = 8.0, n_pts = nothing,
                           n_quad = nothing, sw_order = nothing)
    project_gyrotropic_vdf(v_perp, v_para, F::AbstractMatrix{<:Real}, sp::HermiteSpecies{FT};
                           b_hat = (0.0, 0.0, 1.0), w_perp = nothing, w_para = nothing,
                           vd_para = nothing, vr_perp = 0.0,
                           N_para = nothing, N_perp = nothing, method = :sw)

Project a 2D gyrotropic distribution `f(v_perp, v_para)` (callable or tabulated
matrix `F[i_perp, i_para]` with `v_perp[1] >= 0`) aligned with magnetic unit
vector `b_hat` onto the 3D Cartesian AW Hermite basis of `sp`.

For tabulated inputs, the table is integrated directly on its own velocity nodes
via the mirrored trapezoid rule (matching `PlasmaBO.jl#73`) before mapping to
3D Cartesian AW modes.
"""
function project_gyrotropic_vdf(
        f_gyro,
        sp::HermiteSpecies{FT};
        b_hat::NTuple{3, Real} = (0.0, 0.0, 1.0),
        method::Symbol = :sw,
        v_half_width::Real = 8.0,
        n_pts::Union{Nothing, Int, NTuple{3, Int}} = nothing,
        n_quad::Union{Nothing, Int, NTuple{3, Int}} = nothing,
        sw_order::Union{Nothing, Int, NTuple{3, Int}} = nothing,
    ) where {FT <: AbstractFloat}
    e1, e2, b = _field_aligned_frame(b_hat)
    f_cart = function (vx::Float64, vy::Float64, vz::Float64)
        v1 = vx * e1[1] + vy * e1[2] + vz * e1[3]
        v2 = vx * e2[1] + vy * e2[2] + vz * e2[3]
        v_para = vx * b[1] + vy * b[2] + vz * b[3]
        v_perp = hypot(v1, v2)
        return Float64(f_gyro(v_perp, v_para))
    end
    return project_vdf(
        f_cart, sp;
        method = method, v_half_width = v_half_width,
        n_pts = n_pts, n_quad = n_quad, sw_order = sw_order,
    )
end

function project_gyrotropic_vdf(
        v_perp::AbstractVector,
        v_para::AbstractVector,
        F::AbstractMatrix{<:Real},
        sp::HermiteSpecies{FT};
        b_hat::NTuple{3, Real} = (0.0, 0.0, 1.0),
        w_perp::Union{Nothing, Real} = nothing,
        w_para::Union{Nothing, Real} = nothing,
        vd_para::Union{Nothing, Real} = nothing,
        vr_perp::Real = 0.0,
        N_para::Union{Nothing, Int} = nothing,
        N_perp::Union{Nothing, Int} = nothing,
        method::Symbol = :sw,
    ) where {FT <: AbstractFloat}
    _, _, b = _field_aligned_frame(b_hat)
    d_para, sgn = _axis_aligned_info(b)
    if d_para != 0
        d1, d2 = d_para == 1 ? (2, 3) : (d_para == 2 ? (1, 3) : (1, 2))
        wp = w_perp === nothing ? 0.5 * (Float64(sp.alpha[d1]) + Float64(sp.alpha[d2])) : Float64(w_perp)
        wl = w_para === nothing ? Float64(sp.alpha[d_para]) : Float64(w_para)
        vdl = vd_para === nothing ? sgn * Float64(sp.u[d_para]) : Float64(vd_para)
        Nl = N_para === nothing ? min(sp.Nv[d_para], _default_sw_order(sp.M[d_para], FT)) : N_para
        Np = N_perp === nothing ? min(max(sp.Nv[d1], sp.Nv[d2]), _default_sw_order(max(sp.M[d1], sp.M[d2]), FT)) : N_perp
    else
        wp = w_perp === nothing ? (Float64(sp.alpha[1]) + Float64(sp.alpha[2]) + Float64(sp.alpha[3])) / 3.0 : Float64(w_perp)
        wl = w_para === nothing ? wp : Float64(w_para)
        vdl = vd_para === nothing ? Float64(sp.u[1] * b[1] + sp.u[2] * b[2] + sp.u[3] * b[3]) : Float64(vd_para)
        Nmax = max(sp.Nv[1], sp.Nv[2], sp.Nv[3])
        Nl = N_para === nothing ? min(Nmax, _default_sw_order(Nmax + 1, FT)) : N_para
        Np = N_perp === nothing ? min(Nmax, _default_sw_order(Nmax + 1, FT)) : N_perp
    end
    c = _project_gyrotropic_table_to_sw(
        v_perp, v_para, F, wp, wl, vdl, Float64(vr_perp), Nl, Np,
    )
    return project_sw_gyrotropic_coeffs(
        c, wp, wl, vdl, vr_perp, sp; b_hat = (b[1], b[2], b[3]), method = method,
    )
end

# Compute macroscopic (density, V, v2_tensor) from a 3D dense AW Hermite slice
function _slice_moments_3d(C_dense::Array{Float64, 3}, sp::HermiteSpecies)
    Mx, My, Mz = sp.M
    ux, uy, uz = Float64(sp.u[1]), Float64(sp.u[2]), Float64(sp.u[3])
    αx, αy, αz = Float64(sp.alpha[1]), Float64(sp.alpha[2]), Float64(sp.alpha[3])
    αvol = αx * αy * αz
    inv_sqrt2 = inv(sqrt(2.0))
    sqrt2 = sqrt(2.0)

    c000 = C_dense[1, 1, 1]
    c100 = Mx >= 2 ? C_dense[2, 1, 1] : 0.0
    c010 = My >= 2 ? C_dense[1, 2, 1] : 0.0
    c001 = Mz >= 2 ? C_dense[1, 1, 2] : 0.0
    c200 = Mx >= 3 ? C_dense[3, 1, 1] : 0.0
    c020 = My >= 3 ? C_dense[1, 3, 1] : 0.0
    c002 = Mz >= 3 ? C_dense[1, 1, 3] : 0.0
    c110 = (Mx >= 2 && My >= 2) ? C_dense[2, 2, 1] : 0.0
    c101 = (Mx >= 2 && Mz >= 2) ? C_dense[2, 1, 2] : 0.0
    c011 = (My >= 2 && Mz >= 2) ? C_dense[1, 2, 2] : 0.0

    dens = αvol * c000
    if abs(dens) <= 1.0e-30
        return (
            density = dens,
            V = SVector{3, Float64}(ux, uy, uz),
            cov = SMatrix{3, 3, Float64, 9}(
                0.5 * αx * αx, 0.0, 0.0,
                0.0, 0.5 * αy * αy, 0.0,
                0.0, 0.0, 0.5 * αz * αz,
            ),
        )
    end
    inv_c0 = inv(c000)
    c1x, c1y, c1z = c100 * inv_c0, c010 * inv_c0, c001 * inv_c0
    Vx = ux + αx * inv_sqrt2 * c1x
    Vy = uy + αy * inv_sqrt2 * c1y
    Vz = uz + αz * inv_sqrt2 * c1z

    vxx = max(0.0, αx * αx * (0.5 + inv_sqrt2 * c200 * inv_c0 - 0.5 * c1x * c1x))
    vyy = max(0.0, αy * αy * (0.5 + inv_sqrt2 * c020 * inv_c0 - 0.5 * c1y * c1y))
    vzz = max(0.0, αz * αz * (0.5 + inv_sqrt2 * c002 * inv_c0 - 0.5 * c1z * c1z))
    vxy = 0.5 * αx * αy * (c110 * inv_c0 - c1x * c1y)
    vxz = 0.5 * αx * αz * (c101 * inv_c0 - c1x * c1z)
    vyz = 0.5 * αy * αz * (c011 * inv_c0 - c1y * c1z)
    _ = sqrt2

    cov = SMatrix{3, 3, Float64, 9}(
        vxx, vxy, vxz,
        vxy, vyy, vyz,
        vxz, vyz, vzz,
    )
    return (density = dens, V = SVector{3, Float64}(Vx, Vy, Vz), cov = cov)
end

"""
    extract_gyrotropic_sw_coeffs(C_slice, sp::HermiteSpecies;
                                b_hat = (0.0, 0.0, 1.0),
                                w_perp = nothing, w_para = nothing,
                                vd_para = nothing, vr_perp = 0.0,
                                N_para = nothing, N_perp = nothing,
                                normalize::Bool = true)

Extract normalized gyrotropic symmetrically-weighted (SW) Hermite coefficients
`c[l+1, m+1]` (matching `PlasmaBO.HermiteVDF`) from a 3D dense AW Hermite slice
`C_slice` or compressed 1D sparse vector `C_vec`.

When `b_hat` is aligned with a Cartesian axis, the parallel modes are converted
**exactly** via [`hermite_basis_transform_matrix`](@ref) composed with
[`hermite_aw_to_sw_matrix`](@ref), and the perpendicular plane is azimuthally
averaged onto mirrored SW radial modes.

Returns `(; coefficients, density, w_perp, w_para, vd_para, vr_perp)`.
"""
function extract_gyrotropic_sw_coeffs(
        C_slice::AbstractArray{<:Real},
        sp::HermiteSpecies;
        b_hat::NTuple{3, Real} = (0.0, 0.0, 1.0),
        w_perp::Union{Nothing, Real} = nothing,
        w_para::Union{Nothing, Real} = nothing,
        vd_para::Union{Nothing, Real} = nothing,
        vr_perp::Real = 0.0,
        N_para::Union{Nothing, Int} = nothing,
        N_perp::Union{Nothing, Int} = nothing,
        normalize::Bool = true,
    )
    C_dense = _unpack_species_coeffs(C_slice, sp)
    e1, e2, b = _field_aligned_frame(b_hat)
    moms = _slice_moments_3d(C_dense, sp)
    dens = moms.density

    v_par_mean = Float64(b[1] * moms.V[1] + b[2] * moms.V[2] + b[3] * moms.V[3])
    var_par = Float64(b' * moms.cov * b)
    var_perp = 0.5 * Float64(e1' * moms.cov * e1 + e2' * moms.cov * e2)

    vdl = vd_para === nothing ? v_par_mean : Float64(vd_para)
    wl = w_para === nothing ? max(1.0e-12, sqrt(2.0 * max(0.0, var_par))) : Float64(w_para)
    wp = w_perp === nothing ? max(1.0e-12, sqrt(2.0 * max(0.0, var_perp))) : Float64(w_perp)
    vr = Float64(vr_perp)
    (wp > 0.0 && wl > 0.0) || throw(ArgumentError("w_perp and w_para must be positive"))
    vr >= 0.0 || throw(ArgumentError("vr_perp must be >= 0"))

    d_para, sgn = _axis_aligned_info(b)
    if d_para != 0
        d1, d2 = d_para == 1 ? (2, 3) : (d_para == 2 ? (1, 3) : (1, 2))
        Nl = N_para === nothing ? min(sp.Nv[d_para], 16) : N_para
        Np = N_perp === nothing ? min(max(sp.Nv[d1], sp.Nv[d2]), 16) : N_perp
        M_para = sp.M[d_para]
        M_work = max(M_para, Nl + 1)

        # Transform parallel AW modes to (sgn * vdl, wl) then apply exact R = S⁻¹
        T_para = hermite_basis_transform_matrix(
            M_work, Float64(sp.u[d_para]), Float64(sp.alpha[d_para]), sgn * vdl, wl, Float64,
        )
        R = hermite_aw_to_sw_matrix(M_work, Float64)
        # Parallel SW transform matrix mapping M_para AW modes -> (Nl + 1) SW modes
        P_para = wl .* (@view(R[1:(Nl + 1), :]) * @view(T_para[:, 1:M_para]))
        if sgn < 0.0
            @inbounds for k in 1:M_para, l in 1:(Nl + 1)
                iseven(l) && (P_para[l, k] = -P_para[l, k])
            end
        end

        # Contract parallel axis into (Nl+1, M1, M2)
        M1, M2 = sp.M[d1], sp.M[d2]
        C_sw_par = Array{Float64, 3}(undef, Nl + 1, M1, M2)
        @inbounds if d_para == 1
            for p in 1:M2, j in 1:M1, l in 1:(Nl + 1)
                acc = 0.0
                for n in 1:M_para
                    acc += P_para[l, n] * C_dense[n, j, p]
                end
                C_sw_par[l, j, p] = acc
            end
        elseif d_para == 2
            for p in 1:M2, j in 1:M1, l in 1:(Nl + 1)
                acc = 0.0
                for m in 1:M_para
                    acc += P_para[l, m] * C_dense[j, m, p]
                end
                C_sw_par[l, j, p] = acc
            end
        else
            for p in 1:M2, j in 1:M1, l in 1:(Nl + 1)
                acc = 0.0
                for k in 1:M_para
                    acc += P_para[l, k] * C_dense[j, p, k]
                end
                C_sw_par[l, j, p] = acc
            end
        end

        # Azimuthally average the 2D perpendicular AW expansion on polar nodes and project onto SW
        v_perp_grid = range(0.0, vr + 10.0 * wp; step = wp / 20.0)
        n_vp = length(v_perp_grid)
        n_theta = max(16, 2 * max(M1, M2) + 8)
        u1, u2 = Float64(sp.u[d1]), Float64(sp.u[d2])
        α1, α2 = Float64(sp.alpha[d1]), Float64(sp.alpha[d2])
        ψ1 = zeros(Float64, M1)
        ψ2 = zeros(Float64, M2)
        inv_nt = inv(Float64(n_theta))
        # W_perp[i_vp, m1, m2] = azimuthal average of ψ_{m1}(ξ1) ψ_{m2}(ξ2)
        F_vp_l = zeros(Float64, n_vp, Nl + 1)
        dθ = 2.0 * pi * inv_nt
        @inbounds for (iv, vp) in enumerate(v_perp_grid)
            for it in 0:(n_theta - 1)
                θ = it * dθ
                sθ, cθ = sincos(θ)
                ξ1 = (vp * cθ - u1) / α1
                ξ2 = (vp * sθ - u2) / α2
                fill_hermite_values!(ψ1, AWHermiteFunctions{Float64}(ξ1, M1 - 1))
                fill_hermite_values!(ψ2, AWHermiteFunctions{Float64}(ξ2, M2 - 1))
                for l in 1:(Nl + 1)
                    acc = 0.0
                    for j2 in 1:M2
                        p2 = ψ2[j2]
                        s1 = 0.0
                        for j1 in 1:M1
                            s1 += C_sw_par[l, j1, j2] * ψ1[j1]
                        end
                        acc += p2 * s1
                    end
                    F_vp_l[iv, l] += acc
                end
            end
            for l in 1:(Nl + 1)
                F_vp_l[iv, l] *= inv_nt
            end
        end

        B_perp = _sw_projection_matrix(collect(v_perp_grid), vr, wp, Np; signs = (1, -1))
        A_s = _ring_norm_factor(vr / wp)
        coeffs = (sqrt(pi) * wp * A_s) .* (transpose(F_vp_l) * B_perp)
    else
        Nmax = max(sp.Nv[1], sp.Nv[2], sp.Nv[3])
        Nl = N_para === nothing ? min(Nmax, 16) : N_para
        Np = N_perp === nothing ? min(Nmax, 16) : N_perp
        v_perp_grid = collect(range(0.0, vr + 10.0 * wp; step = wp / 20.0))
        v_para_grid = collect(range(vdl - 10.0 * wl, vdl + 10.0 * wl; step = wl / 20.0))
        n_theta = max(16, 2 * max(sp.M[1], sp.M[2], sp.M[3]) + 8)
        inv_nt = inv(Float64(n_theta))
        dθ = 2.0 * pi * inv_nt
        F_gyro = zeros(Float64, length(v_perp_grid), length(v_para_grid))
        @inbounds for (iz, vz_p) in enumerate(v_para_grid), (ir, vp) in enumerate(v_perp_grid)
            acc = 0.0
            for it in 0:(n_theta - 1)
                θ = it * dθ
                sθ, cθ = sincos(θ)
                vx = vp * cθ * e1[1] + vp * sθ * e2[1] + vz_p * b[1]
                vy = vp * cθ * e1[2] + vp * sθ * e2[2] + vz_p * b[2]
                vz = vp * cθ * e1[3] + vp * sθ * e2[3] + vz_p * b[3]
                acc += Float64(evaluate_vdf(C_dense, vx, vy, vz, sp))
            end
            F_gyro[ir, iz] = acc * inv_nt
        end
        coeffs = _project_gyrotropic_table_to_sw(
            v_perp_grid, v_para_grid, F_gyro, wp, wl, vdl, vr, Nl, Np,
        )
    end

    if normalize && abs(dens) > 1.0e-30
        coeffs ./= dens
    end
    return (
        coefficients = coeffs,
        density = dens,
        w_perp = wp,
        w_para = wl,
        vd_para = vdl,
        vr_perp = vr,
    )
end
