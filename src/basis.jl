# ==============================================================================
# Nodal Gauss-Lobatto-Legendre (GLL) Basis (P >= 1, including P = 1 FV limit)
# ==============================================================================

"""
    GLLBasis{P, FT}

Nodal Gauss-Lobatto-Legendre (GLL) spectral-element basis with `P` nodes per
spatial dimension (polynomial degree `N_DG = P - 1`).

Supports `P = 1` (`N_DG = 0`, first-order finite-volume limit with `ξ = [0]`,
`w = [2]`, `D = [0]`) as well as `P >= 2` high-order nodal GLL bases.

Stores:
- `ξ`: GLL nodes on `[-1, 1]`
- `w`, `w_inv`: GLL quadrature weights (`∑ w = 2`) and their reciprocals
- `D`: strong differentiation matrix
- `D_weak`: weak differentiation matrix `-M⁻¹ Dᵀ M`
- `P_left`, `P_right`: `P × P` Lagrange prolongation matrices for 2:1 AMR
- `R_left`, `R_right`: `P × P` exact conservative `L²` restriction matrices
"""
struct GLLBasis{P, FT, M <: SMatrix{P, P, FT}}
    ξ::SVector{P, FT}
    w::SVector{P, FT}
    w_inv::SVector{P, FT}
    D::M
    D_weak::M
    P_left::M
    P_right::M
    R_left::M
    R_right::M
end

function _lagrange_eval_matrix(ξ_src::AbstractVector{Float64}, ξ_dst::AbstractVector{Float64})
    P = length(ξ_src)
    P == 1 && return ones(Float64, 1, 1)
    bw = ones(Float64, P)
    for j in 1:P
        prod_w = 1.0
        for k in 1:P
            k == j && continue
            prod_w *= (ξ_src[j] - ξ_src[k])
        end
        bw[j] = 1.0 / prod_w
    end
    M = zeros(Float64, P, P)
    for i in 1:P
        x = ξ_dst[i]
        exact = 0
        for j in 1:P
            if abs(x - ξ_src[j]) < 1.0e-14
                exact = j
                break
            end
        end
        if exact > 0
            M[i, exact] = 1.0
        else
            s = 0.0
            for j in 1:P
                t = bw[j] / (x - ξ_src[j])
                M[i, j] = t
                s += t
            end
            for j in 1:P
                M[i, j] /= s
            end
        end
    end
    return M
end

function _build_gll_basis(::Val{P}, ::Type{FT}) where {P, FT <: AbstractFloat}
    P >= 1 || throw(ArgumentError("GLLBasis requires P >= 1, got P = $P"))
    MType = SMatrix{P, P, FT, P * P}
    if P == 1
        return GLLBasis{1, FT, MType}(
            SVector{1, FT}(zero(FT)),
            SVector{1, FT}(FT(2)),
            SVector{1, FT}(FT(0.5)),
            MType(zero(FT)),
            MType(zero(FT)),
            MType(one(FT)),
            MType(one(FT)),
            MType(FT(0.5)),
            MType(FT(0.5)),
        )
    end

    nodes, weights = gausslobatto(P)
    nodes[1] = -1.0
    nodes[end] = 1.0

    b = LobattoLegendre(P - 1)
    D_f64 = Matrix{Float64}(b.D)

    Dw_f64 = Matrix{Float64}(undef, P, P)
    for n in 1:P, m in 1:P
        Dw_f64[n, m] = -(weights[m] / weights[n]) * D_f64[m, n]
    end

    ξ_left = 0.5 .* (nodes .- 1.0)
    ξ_right = 0.5 .* (nodes .+ 1.0)
    PL_f64 = _lagrange_eval_matrix(nodes, ξ_left)
    PR_f64 = _lagrange_eval_matrix(nodes, ξ_right)

    M_gll = Diagonal(weights)
    G = 0.5 .* (PL_f64' * M_gll * PL_f64 .+ PR_f64' * M_gll * PR_f64)
    G_inv = inv(G)
    RL_f64 = 0.5 .* (G_inv * PL_f64' * M_gll)
    RR_f64 = 0.5 .* (G_inv * PR_f64' * M_gll)

    return GLLBasis{P, FT, MType}(
        SVector{P, FT}(nodes),
        SVector{P, FT}(weights),
        SVector{P, FT}(inv.(weights)),
        MType(D_f64),
        MType(Dw_f64),
        MType(PL_f64),
        MType(PR_f64),
        MType(RL_f64),
        MType(RR_f64),
    )
end

const _BASIS_CACHE_F64 = (
    _build_gll_basis(Val(1), Float64),
    _build_gll_basis(Val(2), Float64),
    _build_gll_basis(Val(3), Float64),
    _build_gll_basis(Val(4), Float64),
    _build_gll_basis(Val(5), Float64),
)

const _BASIS_CACHE_F32 = (
    _build_gll_basis(Val(1), Float32),
    _build_gll_basis(Val(2), Float32),
    _build_gll_basis(Val(3), Float32),
    _build_gll_basis(Val(4), Float32),
    _build_gll_basis(Val(5), Float32),
)

"Return a cached `GLLBasis{P, FT}` for `P ∈ 1:5` (or build on demand for higher `P`)."
@inline function gll_basis(::Val{P}, ::Type{FT} = Float64) where {P, FT <: AbstractFloat}
    if FT === Float64 && 1 <= P <= 5
        return _BASIS_CACHE_F64[P]
    elseif FT === Float32 && 1 <= P <= 5
        return _BASIS_CACHE_F32[P]
    end
    return _build_gll_basis(Val(P), FT)
end

gll_basis(P::Integer, ::Type{FT} = Float64) where {FT <: AbstractFloat} =
    gll_basis(Val(Int(P)), FT)

# Linear GLL node index within a spatial element (1-based for MultiFab component)
"1D linear GLL node index within a spatial element."
@inline node_index_1d(ax::Int) = ax
"2D column-major linear GLL node index `ax + P * (ay - 1)` within a spatial element."
@inline node_index_2d(ax::Int, ay::Int, P::Int) = ax + P * (ay - 1)
"3D column-major linear GLL node index `ax + P * ((ay - 1) + P * (az - 1))` within a spatial element."
@inline node_index_3d(ax::Int, ay::Int, az::Int, P::Int) = ax + P * ((ay - 1) + P * (az - 1))

"Tensor-product GLL quadrature weights for all `P^ND` spatial nodes in an element."
function spatial_node_weights(basis::GLLBasis{P, FT}, ::Val{ND}) where {P, FT, ND}
    nn = P^ND
    w = Vector{FT}(undef, nn)
    if ND == 1
        @inbounds for ax in 1:P
            w[ax] = basis.w[ax]
        end
    elseif ND == 2
        @inbounds for ay in 1:P, ax in 1:P
            w[node_index_2d(ax, ay, P)] = basis.w[ax] * basis.w[ay]
        end
    else
        @inbounds for az in 1:P, ay in 1:P, ax in 1:P
            w[node_index_3d(ax, ay, az, P)] = basis.w[ax] * basis.w[ay] * basis.w[az]
        end
    end
    return w
end

"Physical coordinate of GLL node `α` in 0-based AMReX cell index `idx` along an axis."
@inline function cell_node_coord(plo::Float64, dx::Float64, idx::Int, ξ_α::Real)::Float64
    return plo + dx * (idx + 0.5 * (Float64(ξ_α) + 1.0))
end
