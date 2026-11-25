# Shared helpers for LingXiaoHermite.jl runnable examples (mirroring LingXiaoBoltzX.jl)

using AMReX
using LingXiaoHermite

"""
    example_steps(default::Integer) -> Int

Number of time steps to run. Returns `default` unless `HERMITEDG_EXAMPLE_STEPS`
is set to a positive integer (smoke-mode override).
"""
function example_steps(default::Integer)
    default > 0 || throw(ArgumentError("default step count must be positive, got $default"))
    raw = get(ENV, "HERMITEDG_EXAMPLE_STEPS", "")
    isempty(raw) && return Int(default)
    n = tryparse(Int, raw)
    n === nothing && error("HERMITEDG_EXAMPLE_STEPS must be an integer, got \"$raw\"")
    return max(1, n)
end

smoke_mode() = !isempty(get(ENV, "HERMITEDG_EXAMPLE_STEPS", ""))

"""
    extract_1d_field(mf, basis, grid) -> (x, vals)

Gather all GLL nodal coordinates and values of a 1D AMReX `MultiFab` in sorted `x` order.
"""
function extract_1d_field(mf::AMReX.JlMultiFab, basis::GLLBasis{P, Float64}, grid::HermiteGrid{1}) where {P}
    geom = AMReX.geometry(grid, 0)
    plo = AMReX.prob_lo_tuple(geom)[1]
    dx = AMReX.cell_sizes(geom)[1]
    ξ = basis.ξ
    xs = Float64[]
    ys = Float64[]
    AMReX.each_fab(mf) do _, vbx, arr
        rx, _, _ = AMReX.bounds(vbx)
        for i in rx, a in 1:P
            push!(xs, cell_node_coord(plo, dx, i, ξ[a]))
            push!(ys, arr[i, 0, 0, a])
        end
    end
    perm = sortperm(xs)
    return xs[perm], ys[perm]
end

"""
    extract_1d_phase_space(sim, species_idx=1; vx_grid=range(-5.0, 5.0, length=129)) -> (x, vx, f_phase)

Reconstruct the reduced 1D1V phase-space distribution `f(x, vx) = ∫∫ f dvy dvz`
from the AW Hermite expansion for a 1D3V `HermiteSimulation`.
"""
function extract_1d_phase_space(
        sim::HermiteSimulation{1, FT, P},
        species_idx::Int = 1;
        vx_grid = collect(range(-5.0, 5.0, length = 129)),
    ) where {FT, P}
    grid = sim.grid
    st = sim.species_states[species_idx]
    sp = st.species
    geom = AMReX.geometry(grid, 0)
    plo = AMReX.prob_lo_tuple(geom)[1]
    dx = AMReX.cell_sizes(geom)[1]
    ξ = sim.basis_f64.ξ
    αy, αz = Float64(sp.alpha[2]), Float64(sp.alpha[3])
    αyz = αy * αz

    # Precompute 1D Hermite basis functions ψ_n((vx - ux)/αx) on vx_grid
    Mx = sp.M[1]
    Nvx_pts = length(vx_grid)
    ψx = Matrix{Float64}(undef, Mx, Nvx_pts)
    for (j, vx) in enumerate(vx_grid)
        ξv = (Float64(vx) - Float64(sp.u[1])) / Float64(sp.alpha[1])
        e = exp(-ξv^2) / sqrt(pi)
        ψx[1, j] = e
        if Mx >= 2
            ψx[2, j] = sqrt(2.0) * ξv * e
        end
        for k in 2:(Mx - 1)
            ψx[k + 1, j] = sqrt(2.0 / k) * ξv * ψx[k, j] - sqrt((k - 1) / k) * ψx[k - 1, j]
        end
    end

    xs = Float64[]
    rows = Vector{Vector{Float64}}()
    for patch in st.patches
        C = patch.C
        rx = patch.rx
        for ix in 1:length(rx), s in 1:P
            push!(xs, cell_node_coord(plo, dx, first(rx) + ix - 1, ξ[s]))
            row = zeros(Float64, Nvx_pts)
            # ∫∫ ψ_m(ξy) ψ_p(ξz) dvy dvz = αy αz δ_{m,0} δ_{p,0}
            @inbounds for j in 1:Nvx_pts
                acc = 0.0
                for n in 1:Mx
                    acc += Float64(C[n, 1, 1, s, ix, 1, 1]) * ψx[n, j]
                end
                row[j] = αyz * acc
            end
            push!(rows, row)
        end
    end

    perm = sortperm(xs)
    f_phase = Matrix{Float64}(undef, length(xs), Nvx_pts)
    for (i, p) in enumerate(perm)
        f_phase[i, :] .= rows[p]
    end
    return xs[perm], Float64.(vx_grid), f_phase
end

"""
    extract_vdf_slice_vx_vy(sim, species_idx=1; vx_grid, vy_grid, cell_i=0, sp_node=1)

Reconstruct a 2D `(vx, vy)` VDF slice integrated over `vz` at 0-based spatial cell `cell_i`.
"""
function extract_vdf_slice_vx_vy(
        sim::HermiteSimulation{1, FT, P},
        species_idx::Int = 1;
        vx_grid = collect(range(-4.0, 4.0, length = 65)),
        vy_grid = collect(range(-4.0, 4.0, length = 65)),
        cell_i::Int = 0,
        sp_node::Int = 1,
    ) where {FT, P}
    st = sim.species_states[species_idx]
    sp = st.species
    Mx, My = sp.M[1], sp.M[2]
    αz = Float64(sp.alpha[3])

    function _psi_mat(M::Int, grid_v, u::Float64, α::Float64)
        mat = Matrix{Float64}(undef, M, length(grid_v))
        for (j, v) in enumerate(grid_v)
            ξv = (Float64(v) - u) / α
            e = exp(-ξv^2) / sqrt(pi)
            mat[1, j] = e
            M >= 2 && (mat[2, j] = sqrt(2.0) * ξv * e)
            for k in 2:(M - 1)
                mat[k + 1, j] = sqrt(2.0 / k) * ξv * mat[k, j] - sqrt((k - 1) / k) * mat[k - 1, j]
            end
        end
        return mat
    end

    ψx = _psi_mat(Mx, vx_grid, Float64(sp.u[1]), Float64(sp.alpha[1]))
    ψy = _psi_mat(My, vy_grid, Float64(sp.u[2]), Float64(sp.alpha[2]))
    slice = zeros(Float64, length(vx_grid), length(vy_grid))

    for patch in st.patches
        cell_i in patch.rx || continue
        ix = cell_i - first(patch.rx) + 1
        C = patch.C
        @inbounds for jy in 1:length(vy_grid), jx in 1:length(vx_grid)
            acc = 0.0
            for m in 1:My, n in 1:Mx
                acc += Float64(C[n, m, 1, sp_node, ix, 1, 1]) * ψx[n, jx] * ψy[m, jy]
            end
            slice[jx, jy] = αz * acc
        end
        break
    end
    return (; vx = Float64.(vx_grid), vy = Float64.(vy_grid), slice = slice)
end
