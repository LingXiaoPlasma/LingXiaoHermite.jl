# ==============================================================================
# Compressed Hermite Velocity-Space Index Sets & Neighbor Tables
# ==============================================================================
# Supports full tensor-product, total-degree (n + m + p <= N_tot), and
# hyperbolic-cross ((n+1)(m+1)(p+1) <= K) velocity-space truncations via
# downward-closed 1D velocity fibers and precomputed Lorentz/streaming links.

"Abstract supertype for 3D AW Hermite velocity-space index sets."
abstract type AbstractModeIndexSet end

"""
    TensorProductModes(Nv::NTuple{3, Int})

Full tensor-product Hermite basis `{0..Nv[1]} × {0..Nv[2]} × {0..Nv[3]}`.
"""
struct TensorProductModes <: AbstractModeIndexSet
    Nv::NTuple{3, Int}
    function TensorProductModes(Nv::NTuple{3, Int})
        all(>=(0), Nv) || throw(ArgumentError("Nv entries must be >= 0, got $Nv"))
        return new(Nv)
    end
end

"""
    TotalDegreeModes(N_tot::Int; Nv = (N_tot, N_tot, N_tot))

Total-degree compressed Hermite index set: `0 <= n <= Nv[1]`, `0 <= m <= Nv[2]`,
`0 <= p <= Nv[3]` with `n + m + p <= N_tot`.
"""
struct TotalDegreeModes <: AbstractModeIndexSet
    N_tot::Int
    Nv::NTuple{3, Int}
    function TotalDegreeModes(N_tot::Int; Nv::NTuple{3, Int} = (N_tot, N_tot, N_tot))
        N_tot >= 0 || throw(ArgumentError("N_tot must be >= 0, got $N_tot"))
        all(>=(0), Nv) || throw(ArgumentError("Nv entries must be >= 0, got $Nv"))
        return new(N_tot, (min(Nv[1], N_tot), min(Nv[2], N_tot), min(Nv[3], N_tot)))
    end
end

"""
    HyperbolicCrossModes(K::Int; Nv = (K - 1, K - 1, K - 1))

Hyperbolic-cross compressed Hermite index set: `0 <= n <= Nv[1]`,
`0 <= m <= Nv[2]`, `0 <= p <= Nv[3]` with `(n + 1)(m + 1)(p + 1) <= K`.
"""
struct HyperbolicCrossModes <: AbstractModeIndexSet
    K::Int
    Nv::NTuple{3, Int}
    function HyperbolicCrossModes(K::Int; Nv::NTuple{3, Int} = (K - 1, K - 1, K - 1))
        K >= 1 || throw(ArgumentError("HyperbolicCrossModes K must be >= 1, got $K"))
        all(>=(0), Nv) || throw(ArgumentError("Nv entries must be >= 0, got $Nv"))
        return new(K, (min(Nv[1], K - 1), min(Nv[2], K - 1), min(Nv[3], K - 1)))
    end
end

@inline _mode_in_set(ms::TensorProductModes, n::Int, m::Int, p::Int)::Bool =
    (0 <= n <= ms.Nv[1]) && (0 <= m <= ms.Nv[2]) && (0 <= p <= ms.Nv[3])
@inline _mode_in_set(ms::TotalDegreeModes, n::Int, m::Int, p::Int)::Bool =
    (0 <= n <= ms.Nv[1]) && (0 <= m <= ms.Nv[2]) && (0 <= p <= ms.Nv[3]) && (n + m + p <= ms.N_tot)
@inline _mode_in_set(ms::HyperbolicCrossModes, n::Int, m::Int, p::Int)::Bool =
    (0 <= n <= ms.Nv[1]) && (0 <= m <= ms.Nv[2]) && (0 <= p <= ms.Nv[3]) && ((n + 1) * (m + 1) * (p + 1) <= ms.K)

"""
    SparseModeTable

Precomputed mode map, 1-step neighbor links (for streaming, electric acceleration,
and magnetic rotation), low-order moment indices, and 1D downward-closed velocity
fibers for a compressed `AbstractModeIndexSet`.
"""
struct SparseModeTable
    n_modes::Int
    Nv::NTuple{3, Int}
    M::NTuple{3, Int}
    modes::Vector{NTuple{3, Int}}
    lookup::Array{Int, 3}
    # Streaming & E-field neighbors (0 if outside index set)
    xm::Vector{Int}
    xp::Vector{Int}
    ym::Vector{Int}
    yp::Vector{Int}
    zm::Vector{Int}
    zp::Vector{Int}
    # Magnetic rotation neighbors (0 if outside index set)
    mm_yz::Vector{Int}
    mp_yz::Vector{Int}
    pm_yz::Vector{Int}
    mm_xz::Vector{Int}
    np_xz::Vector{Int}
    pm_xz::Vector{Int}
    mm_yx::Vector{Int}
    nm_yx::Vector{Int}
    mn_yx::Vector{Int}
    # Direct indices for macroscopic density, current, and pressure tensor
    idx_000::Int
    idx_100::Int
    idx_010::Int
    idx_001::Int
    idx_200::Int
    idx_020::Int
    idx_002::Int
    idx_110::Int
    idx_101::Int
    idx_011::Int
    # 1D downward-closed fibers along each velocity axis
    fibers_x::Vector{Vector{Int}}
    fibers_y::Vector{Vector{Int}}
    fibers_z::Vector{Vector{Int}}
end

"""
    build_mode_table(ms::AbstractModeIndexSet) -> SparseModeTable

Construct a [`SparseModeTable`](@ref) for `ms`.
"""
function build_mode_table(ms::AbstractModeIndexSet)::SparseModeTable
    Nv = ms.Nv
    M = (Nv[1] + 1, Nv[2] + 1, Nv[3] + 1)
    lookup = zeros(Int, M[1], M[2], M[3])
    modes = NTuple{3, Int}[]

    for p in 0:Nv[3], m in 0:Nv[2], n in 0:Nv[1]
        if _mode_in_set(ms, n, m, p)
            push!(modes, (n, m, p))
            lookup[n + 1, m + 1, p + 1] = length(modes)
        end
    end

    nm = length(modes)
    @inline function _lk(n::Int, m::Int, p::Int)::Int
        (0 <= n <= Nv[1] && 0 <= m <= Nv[2] && 0 <= p <= Nv[3]) || return 0
        return lookup[n + 1, m + 1, p + 1]
    end

    xm = zeros(Int, nm); xp = zeros(Int, nm)
    ym = zeros(Int, nm); yp = zeros(Int, nm)
    zm = zeros(Int, nm); zp = zeros(Int, nm)
    mm_yz = zeros(Int, nm); mp_yz = zeros(Int, nm); pm_yz = zeros(Int, nm)
    mm_xz = zeros(Int, nm); np_xz = zeros(Int, nm); pm_xz = zeros(Int, nm)
    mm_yx = zeros(Int, nm); nm_yx = zeros(Int, nm); mn_yx = zeros(Int, nm)

    @inbounds for h in 1:nm
        n, m, p = modes[h]
        xm[h] = _lk(n - 1, m, p)
        xp[h] = _lk(n + 1, m, p)
        ym[h] = _lk(n, m - 1, p)
        yp[h] = _lk(n, m + 1, p)
        zm[h] = _lk(n, m, p - 1)
        zp[h] = _lk(n, m, p + 1)

        mm_yz[h] = _lk(n, m - 1, p - 1)
        mp_yz[h] = _lk(n, m - 1, p + 1)
        pm_yz[h] = _lk(n, m + 1, p - 1)

        mm_xz[h] = _lk(n - 1, m, p - 1)
        np_xz[h] = _lk(n + 1, m, p - 1)
        pm_xz[h] = _lk(n - 1, m, p + 1)

        mm_yx[h] = _lk(n - 1, m - 1, p)
        nm_yx[h] = _lk(n - 1, m + 1, p)
        mn_yx[h] = _lk(n + 1, m - 1, p)
    end

    fibers_x = Vector{Int}[]
    for p in 0:Nv[3], m in 0:Nv[2]
        _lk(0, m, p) == 0 && continue
        fib = Int[]
        for n in 0:Nv[1]
            idx = _lk(n, m, p)
            idx == 0 && break
            push!(fib, idx)
        end
        !isempty(fib) && push!(fibers_x, fib)
    end

    fibers_y = Vector{Int}[]
    for p in 0:Nv[3], n in 0:Nv[1]
        _lk(n, 0, p) == 0 && continue
        fib = Int[]
        for m in 0:Nv[2]
            idx = _lk(n, m, p)
            idx == 0 && break
            push!(fib, idx)
        end
        !isempty(fib) && push!(fibers_y, fib)
    end

    fibers_z = Vector{Int}[]
    for m in 0:Nv[2], n in 0:Nv[1]
        _lk(n, m, 0) == 0 && continue
        fib = Int[]
        for p in 0:Nv[3]
            idx = _lk(n, m, p)
            idx == 0 && break
            push!(fib, idx)
        end
        !isempty(fib) && push!(fibers_z, fib)
    end

    return SparseModeTable(
        nm, Nv, M, modes, lookup,
        xm, xp, ym, yp, zm, zp,
        mm_yz, mp_yz, pm_yz, mm_xz, np_xz, pm_xz, mm_yx, nm_yx, mn_yx,
        _lk(0, 0, 0), _lk(1, 0, 0), _lk(0, 1, 0), _lk(0, 0, 1),
        _lk(2, 0, 0), _lk(0, 2, 0), _lk(0, 0, 2),
        _lk(1, 1, 0), _lk(1, 0, 1), _lk(0, 1, 1),
        fibers_x, fibers_y, fibers_z,
    )
end
