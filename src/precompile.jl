# ==============================================================================
# PrecompileTools Workload (AMReX-Free Pure-Julia Hot Kernels)
# ==============================================================================
# Precompiles GLL basis, Hermite operator setup, nodal Maxwell DG, and AW
# Hermite Vlasov DG kernels without calling `AMReX.amrex_init()` during
# package precompilation.

function _precompile_dim(::Val{ND}, ::Val{P}) where {ND, P}
    FT = Float64
    basis = gll_basis(Val(P), FT)
    sp = HermiteSpecies(
        :e; q = -1.0, m = 1.0, Nv = (2, 2, 2), alpha = (0.2, 0.2, 0.2),
        collisions = CubicCollisions(0.1), FT = FT
    )
    Mx, My, Mz = sp.M
    nn = P^ND
    nf = ND == 1 ? 1 : P^(ND - 1)

    C = zeros(FT, Mx, My, Mz, nn, 1, 1, 1)
    C[1, 1, 1, :, 1, 1, 1] .= FT(1.0)
    C0 = copy(C)
    rhs = zeros(FT, Mx, My, Mz, nn, 1, 1, 1)
    x_lo = zeros(FT, Mx, My, Mz, nf, 1, 1); x_hi = zeros(FT, Mx, My, Mz, nf, 1, 1)
    y_lo = ND >= 2 ? zeros(FT, Mx, My, Mz, nf, 1, 1) : zeros(FT, 0, 0, 0, 0, 0, 0)
    y_hi = ND >= 2 ? zeros(FT, Mx, My, Mz, nf, 1, 1) : zeros(FT, 0, 0, 0, 0, 0, 0)
    z_lo = ND == 3 ? zeros(FT, Mx, My, Mz, nf, 1, 1) : zeros(FT, 0, 0, 0, 0, 0, 0)
    z_hi = ND == 3 ? zeros(FT, Mx, My, Mz, nf, 1, 1) : zeros(FT, 0, 0, 0, 0, 0, 0)

    patch = SpeciesPatch{ND, FT}(
        0, 0:0, 0:0, 0:0, P, nn, nf, C, C0, rhs,
        x_lo, x_hi, y_lo, y_hi, z_lo, z_hi,
    )

    nx_g = 3
    ny_g = ND >= 2 ? 3 : 1
    nz_g = ND == 3 ? 3 : 1
    rgx = -1:1
    rgy = ND >= 2 ? (-1:1) : (0:0)
    rgz = ND == 3 ? (-1:1) : (0:0)
    bufs = Vector{Vector{Float64}}()
    function mk_arr(v = 0.0)
        b = fill(FT(v), nx_g * ny_g * nz_g * nn)
        push!(bufs, b)
        return AMReX.Array4View{FT}(pointer(b), (first(rgx), first(rgy), first(rgz)), (nx_g, ny_g, nz_g, nn))
    end
    ex = mk_arr(0.01); ey = mk_arr(-0.01); ez = mk_arr(0.0)
    bx = mk_arr(1.0);  by = mk_arr(0.1);   bz = mk_arr(-0.1)
    jx = mk_arr(0.0);  jy = mk_arr(0.0);   jz = mk_arr(0.0)
    rex = mk_arr(0.0); rey = mk_arr(0.0);  rez = mk_arr(0.0)
    rbx = mk_arr(0.0); rby = mk_arr(0.0);  rbz = mk_arr(0.0)
    inv_dx = (1.0, 1.0, 1.0)

    GC.@preserve bufs begin
        _maxwell_dg_fab!(
            rex, rey, rez, rbx, rby, rbz,
            ex, ey, ez, bx, by, bz, jx, jy, jz,
            0:0, 0:0, 0:0, basis.D, basis.w_inv[1], basis.w_inv[P],
            inv_dx, 1.0, 0.0, Val(ND), Val(P),
        )
        _vlasov_patch_rhs!(
            patch.rhs, patch.C, ex, ey, ez, bx, by, bz,
            patch, sp, basis, inv_dx, 1.0, Val(ND), Val(P),
        )
    end
    return nothing
end

@setup_workload begin
    @compile_workload begin
        for P in (1, 2, 3, 4)
            _ = gll_basis(Val(P), Float64)
        end
        _ = HermiteSpecies(:e; q = -1.0, m = 1.0, Nv = (2, 2, 2), alpha = (0.2, 0.2, 0.2))
        _ = collect(AWHermiteFunctions(0.1, 4))
        _ = collect(SWHermiteFunctions(0.1, 4))
        _ = hermite_sw_to_aw_matrix(5, Float64)
        _ = hermite_aw_to_sw_matrix(5, Float64)
        sp_pc = HermiteSpecies(:pc; q = -1.0, m = 1.0, Nv = (3, 1, 1), alpha = (0.5, 0.5, 0.5))
        _ = maxwellian_sum_coeffs(((0.5, (0.2, 0.0, 0.0), (0.3, 0.3, 0.3)), (0.5, (-0.2, 0.0, 0.0), (0.3, 0.3, 0.3))), sp_pc)
        _ = project_vdf_1d(v -> exp(-v * v) / sqrt(pi), 4, 0.0, 1.0; method = :sw, n_pts = 41)
        _precompile_dim(Val(1), Val(3))
        _precompile_dim(Val(2), Val(3))
        _precompile_dim(Val(3), Val(2))

        for (ND, P) in ((1, 3), (2, 3))
            M = SMatrix{P, P, Float64, P * P}
            SS_CPU = SpeciesState{ND, Float64, Array{Float64, 7}, Array{Float64, 6}}
            SimT = HermiteSimulation{ND, Float64, P, M, M, NormalizedUnits, SS_CPU, Array{Float64, 7}}
            precompile(MaxwellFields, (HermiteGrid{ND},))
            precompile(_cpu_make_species_state, (HermiteGrid{ND}, HermiteSpecies{Float64}, Int))
            precompile(
                _finalize_hermite_simulation,
                (
                    HermiteGrid{ND}, GLLBasis{P, Float64, M}, GLLBasis{P, Float64, M},
                    MaxwellFields{ND}, Vector{SS_CPU}, Type{Array{Float64, 7}}, _SimConfig{ND, NormalizedUnits},
                ),
            )
            precompile(compute_cfl_dt, (SimT,))
            precompile(step!, (SimT,))
            precompile(_step_entry_bs32!, (SimT, Nothing, Nothing, Nothing, Nothing))
            precompile(_step_entry_ssprk3!, (SimT, Nothing, Nothing, Nothing, Nothing))
            precompile(bs32_step!, (SimT, Float64))
            precompile(ssprk3_step!, (SimT, Float64))
            precompile(compute_rhs!, (SimT,))
            precompile(maxwell_rhs!, (MaxwellFields{ND}, HermiteGrid{ND}, GLLBasis{P, Float64, M}))
            precompile(vlasov_rhs!, (SS_CPU, MaxwellFields{ND}, HermiteGrid{ND}, GLLBasis{P, Float64, M}))
            precompile(compute_moments!, (MaxwellFields{ND}, Vector{SS_CPU}, HermiteGrid{ND}))
            precompile(compute_diagnostics, (SimT,))
            precompile(_init_single_field!, (AMReX.JlMultiFabAllocated, Float64, HermiteGrid{ND}, SVector{P, Float64}, NTuple{3, Float64}))
            precompile(
                _init_maxwellian_patch!,
                (
                    Array{Float64, 7}, Nothing, Vector{Float64}, Vector{Float64}, Vector{Float64},
                    HermiteGrid{ND}, SVector{P, Float64}, NTuple{3, Float64},
                    UnitRange{Int}, UnitRange{Int}, UnitRange{Int}, HermiteSpecies{Float64},
                    Float64, Float64, Float64, Float64, Float64, Float64, Float64,
                ),
            )
        end
        precompile(init_whistler_1d3v!, ())
    end
end
