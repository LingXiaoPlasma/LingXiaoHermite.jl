# Extension hooks implemented by `ext/LingXiaoHermiteKAExt.jl` when
# KernelAbstractions and Adapt are loaded.
#
# Stubs use `::AbstractAMReXGrid` (or abstract containers) with explicit concrete
# return types so extension methods specializing on `HermiteGrid{ND}` do not trigger
# method overwriting warnings, while CPU hot paths retain exact type inference and
# zero heap allocations.

function _ka_ext_missing(fn::AbstractString)
    error(
        "GPU execution for `LingXiaoHermite.$fn` requires `KernelAbstractions` and `Adapt` " *
            "(and `using CUDA` for NVIDIA GPUs) to activate `LingXiaoHermiteKAExt`.",
    )
end

# ---------------------------------------------------------------------------
# Species State Allocation & Face Trace Exchange
# ---------------------------------------------------------------------------

@noinline function _gpu_make_species_state(
        ::AbstractAMReXGrid{ND}, ::HermiteSpecies{FT}, ::Int,
    )::SpeciesState{ND, FT} where {ND, FT <: AbstractFloat}
    return _ka_ext_missing("_gpu_make_species_state")
end

@noinline function _gpu_make_sparse_species_state(
        ::AbstractAMReXGrid{ND}, ::HermiteSpecies{FT}, ::Int,
    )::SparseSpeciesState{ND, FT} where {ND, FT <: AbstractFloat}
    return _ka_ext_missing("_gpu_make_sparse_species_state")
end

@noinline function _gpu_exchange_face_traces!(
        ::AbstractAMReXGrid{ND},
        ::AbstractSpeciesState{ND, FT},
        ::Symbol,
        ::Union{Nothing, Function},
    )::Nothing where {ND, FT <: AbstractFloat}
    return _ka_ext_missing("_gpu_exchange_face_traces!")
end

# ---------------------------------------------------------------------------
# EM Ghost Filling, Moments & Maxwell DG
# ---------------------------------------------------------------------------

@noinline function _gpu_fill_em_domain_ghosts!(
        ::AbstractAMReXGrid{ND}, ::MaxwellFields{ND}, ::Symbol, ::Bool, ::Bool,
    )::Nothing where {ND}
    return _ka_ext_missing("_gpu_fill_em_domain_ghosts!")
end

@noinline function _gpu_compute_moments!(
        ::AbstractAMReXGrid{ND},
        ::MaxwellFields{ND},
        ::AbstractVector{<:AbstractSpeciesState{ND}},
    )::Nothing where {ND}
    return _ka_ext_missing("_gpu_compute_moments!")
end

@noinline function _gpu_extract_hermite_moments!(
        ::AbstractAMReXGrid{ND},
        ::AMReX.JlMultiFab, ::AMReX.JlMultiFab, ::AMReX.JlMultiFab, ::AMReX.JlMultiFab,
        ::AMReX.JlMultiFab, ::AMReX.JlMultiFab, ::AMReX.JlMultiFab, ::AMReX.JlMultiFab,
        ::AMReX.JlMultiFab, ::AMReX.JlMultiFab,
        ::AbstractVector{<:AbstractSpeciesState{ND}},
        ::Union{Nothing, AMReX.JlMultiFab},
    )::Nothing where {ND}
    return _ka_ext_missing("_gpu_extract_hermite_moments!")
end

@noinline function _gpu_maxwell_rhs!(
        ::AbstractAMReXGrid{ND},
        ::MaxwellFields{ND},
        ::GLLBasis{P, Float64},
        ::Float64,
        ::Float64,
        ::Bool, ::Float64, ::Float64,
        ::Bool, ::Float64, ::Float64,
    )::Nothing where {ND, P}
    return _ka_ext_missing("_gpu_maxwell_rhs!")
end

@noinline function _gpu_mask_em_rhs!(
        ::AbstractAMReXGrid{ND},
        ::MaxwellFields{ND},
        ::AMReX.JliMultiFab,
        ::Bool,
        ::Bool,
    )::Nothing where {ND}
    return _ka_ext_missing("_gpu_mask_em_rhs!")
end

# ---------------------------------------------------------------------------
# Vlasov DG RHS & Node-Local Implicit Solver
# ---------------------------------------------------------------------------

@noinline function _gpu_vlasov_rhs!(
        ::AbstractAMReXGrid{ND},
        ::AbstractSpeciesState{ND, FT},
        ::Union{Nothing, MaxwellFields{ND}},
        ::GLLBasis{P, FT},
        ::Float64,
        ::Union{Nothing, AMReX.JliMultiFab},
        ::Val,
    )::Nothing where {ND, FT <: AbstractFloat, P}
    return _ka_ext_missing("_gpu_vlasov_rhs!")
end

@noinline function _gpu_solve_vlasov_local_implicit!(
        ::AbstractAMReXGrid{ND},
        ::AbstractSpeciesState{ND, FT},
        ::MaxwellFields{ND},
        ::Float64,
        ::Float64,
        ::Union{Nothing, AMReX.JliMultiFab},
    )::Nothing where {ND, FT <: AbstractFloat}
    return _ka_ext_missing("_gpu_solve_vlasov_local_implicit!")
end

# ---------------------------------------------------------------------------
# Time Integration, CFL & Adaptive Error Norms
# ---------------------------------------------------------------------------

@noinline function _gpu_scan_max_EB(
        ::AbstractAMReXGrid{ND}, ::MaxwellFields{ND},
    )::Tuple{Float64, Float64} where {ND}
    return _ka_ext_missing("_gpu_scan_max_EB")
end

@noinline function _gpu_max_c000(
        ::AbstractAMReXGrid{ND}, ::AbstractSpeciesState{ND, FT}, ::Int,
    )::Float64 where {ND, FT <: AbstractFloat}
    return _ka_ext_missing("_gpu_max_c000")
end

@noinline function _gpu_stage_combine!(
        ::AbstractAMReXGrid{ND}, ::AbstractPlasmaSimulation, ::Float64, ::Float64, ::Float64,
    )::Nothing where {ND}
    return _ka_ext_missing("_gpu_stage_combine!")
end

@noinline function _gpu_set_from_stages!(
        ::AbstractAMReXGrid{ND}, ::AbstractPlasmaSimulation, ::Float64, ::Tuple, ::Tuple, ::Tuple,
    )::Nothing where {ND}
    return _ka_ext_missing("_gpu_set_from_stages!")
end

@noinline function _gpu_set_glm_from_stages!(
        ::AbstractAMReXGrid{ND}, ::AbstractPlasmaSimulation, ::Float64, ::Tuple, ::Tuple,
    )::Nothing where {ND}
    return _ka_ext_missing("_gpu_set_glm_from_stages!")
end

@noinline function _gpu_bs32_adaptive_error_norm(
        ::AbstractAMReXGrid{ND}, ::AbstractPlasmaSimulation,
        ::Float64, ::Float64, ::Float64,
        ::Tuple, ::Tuple, ::Tuple,
        ::AbstractVector, ::AbstractVector, ::AbstractVector,
    )::Float64 where {ND}
    return _ka_ext_missing("_gpu_bs32_adaptive_error_norm")
end

@noinline function _gpu_rkf45_error_norm(
        ::AbstractAMReXGrid{ND}, ::AbstractPlasmaSimulation,
        ::Float64, ::Float64, ::Float64,
        ::Tuple, ::Tuple, ::Tuple, ::Tuple, ::Tuple,
        ::AbstractVector, ::AbstractVector, ::AbstractVector, ::AbstractVector, ::AbstractVector,
    )::Float64 where {ND}
    return _ka_ext_missing("_gpu_rkf45_error_norm")
end

@noinline function _gpu_imex_diff_scale!(
        ::AbstractAMReXGrid, ::AbstractArray{FT}, ::AbstractArray{FT}, ::Float64,
    )::Nothing where {FT <: AbstractFloat}
    return _ka_ext_missing("_gpu_imex_diff_scale!")
end

@noinline function _gpu_imex_add_save!(
        ::AbstractAMReXGrid, ::AbstractArray{FT}, ::AbstractArray{FT}, ::AbstractArray{FT}, ::Float64,
    )::Nothing where {FT <: AbstractFloat}
    return _ka_ext_missing("_gpu_imex_add_save!")
end

@noinline function _gpu_imex_add2!(
        ::AbstractAMReXGrid, ::AbstractArray{FT}, ::AbstractArray{FT}, ::AbstractArray{FT}, ::Float64, ::Float64,
    )::Nothing where {FT <: AbstractFloat}
    return _ka_ext_missing("_gpu_imex_add2!")
end

@noinline function _gpu_strang_midpoint_update!(
        ::AbstractAMReXGrid, ::AbstractArray{FT}, ::AbstractArray{FT},
    )::Nothing where {FT <: AbstractFloat}
    return _ka_ext_missing("_gpu_strang_midpoint_update!")
end

@noinline function _gpu_strang_sdirk_update!(
        ::AbstractAMReXGrid, ::AbstractArray{FT}, ::AbstractArray{FT}, ::Float64,
    )::Nothing where {FT <: AbstractFloat}
    return _ka_ext_missing("_gpu_strang_sdirk_update!")
end

# ---------------------------------------------------------------------------
# Initialization, Time Reversal, Basis Adaptation & I/O
# ---------------------------------------------------------------------------

@noinline function _gpu_init_single_field!(
        ::AbstractAMReXGrid{ND}, ::AMReX.JlMultiFab, ::Function,
        ::SVector{P, Float64}, ::NTuple{3, Float64},
    )::Nothing where {ND, P}
    return _ka_ext_missing("_gpu_init_single_field!")
end

@noinline function _gpu_set_whistler_c010!(
        ::AbstractAMReXGrid{ND}, ::AbstractSpeciesState{ND, FT},
        ::SVector{P, Float64}, ::NTuple{3, Float64}, ::Float64,
    )::Nothing where {ND, FT <: AbstractFloat, P}
    return _ka_ext_missing("_gpu_set_whistler_c010!")
end

@noinline function _gpu_reverse_time_species!(
        ::AbstractAMReXGrid{ND}, ::AbstractSpeciesState{ND, FT},
    )::Nothing where {ND, FT <: AbstractFloat}
    return _ka_ext_missing("_gpu_reverse_time_species!")
end

@noinline function _gpu_remap_species_basis!(
        ::AbstractAMReXGrid{ND}, ::AbstractSpeciesState{ND, FT},
        ::AbstractMatrix{Float64}, ::AbstractMatrix{Float64}, ::AbstractMatrix{Float64},
    )::Nothing where {ND, FT <: AbstractFloat}
    return _ka_ext_missing("_gpu_remap_species_basis!")
end

@noinline function _gpu_species_basis_moments(
        ::AbstractAMReXGrid{ND}, ::AbstractSpeciesState{ND, FT},
        ::AbstractVector{Float64}, ::Float64,
    )::NTuple{7, Float64} where {ND, FT <: AbstractFloat}
    return _ka_ext_missing("_gpu_species_basis_moments")
end

@noinline function _gpu_compute_diagnostics(
        ::AbstractAMReXGrid{ND}, ::AbstractPlasmaSimulation,
    )::SimulationDiagnostics where {ND}
    return _ka_ext_missing("_gpu_compute_diagnostics")
end

@noinline function _gpu_fill_hermite_plotfile!(
        ::AbstractAMReXGrid{ND}, ::AMReX.JlMultiFab, ::AbstractPlasmaSimulation,
        ::AbstractVector{Float64}, ::Float64,
    )::Nothing where {ND}
    return _ka_ext_missing("_gpu_fill_hermite_plotfile!")
end

@noinline function _gpu_load_legacy_em_mfs!(
        ::AbstractAMReXGrid{ND}, ::MaxwellFields{ND}, ::Dict{Symbol, Vector{Array{Float64, 4}}},
    )::Nothing where {ND}
    return _ka_ext_missing("_gpu_load_legacy_em_mfs!")
end

@noinline function _gpu_gather_cell_avg(
        ::AbstractAMReXGrid{ND}, ::AMReX.JlMultiFab, ::AbstractVector{Float64}, ::Float64,
    )::Array{Float64, 3} where {ND}
    return _ka_ext_missing("_gpu_gather_cell_avg")
end

# ---------------------------------------------------------------------------
# Multi-Level AMR Mortars, Regridding & Composite Diagnostics
# ---------------------------------------------------------------------------

@noinline function _gpu_fill_valid_const!(
        ::AbstractAMReXGrid, ::AMReX.JlMultiFab, ::Float64,
    )::Nothing
    return _ka_ext_missing("_gpu_fill_valid_const!")
end

@noinline function _gpu_prolongate_multifab!(
        ::AbstractAMReXGrid{ND}, ::AMReX.JlMultiFab, ::AMReX.JlMultiFab, ::Int, ::GLLMortar{P},
    )::Nothing where {ND, P}
    return _ka_ext_missing("_gpu_prolongate_multifab!")
end

@noinline function _gpu_restrict_multifab!(
        ::AbstractAMReXGrid{ND}, ::AMReX.JlMultiFab, ::AMReX.JlMultiFab, ::Int, ::GLLMortar{P},
    )::Nothing where {ND, P}
    return _ka_ext_missing("_gpu_restrict_multifab!")
end

@noinline function _gpu_masked_copy_multifab!(
        ::AbstractAMReXGrid, ::AMReX.JlMultiFab, ::AMReX.JlMultiFab, ::AMReX.JliMultiFab, ::Int,
    )::Nothing
    return _ka_ext_missing("_gpu_masked_copy_multifab!")
end

@noinline function _gpu_pack_em_mfs!(
        ::AbstractAMReXGrid{ND}, ::AMReX.JlMultiFab, ::Tuple, ::Int,
    )::Nothing where {ND}
    return _ka_ext_missing("_gpu_pack_em_mfs!")
end

@noinline function _gpu_fill_cf_em_ghosts!(
        ::AbstractAMReXGrid{ND}, ::Tuple, ::AMReX.JlMultiFab, ::AMReX.JlMultiFab, ::GLLMortar{P},
    )::Nothing where {ND, P}
    return _ka_ext_missing("_gpu_fill_cf_em_ghosts!")
end

@noinline function _gpu_prolongate_species_level!(
        ::AbstractAMReXGrid{ND}, ::AbstractAMReXGrid{ND},
        ::AbstractSpeciesState{ND, FT}, ::AbstractSpeciesState{ND, FT}, ::GLLMortar{P},
    )::Nothing where {ND, FT <: AbstractFloat, P}
    return _ka_ext_missing("_gpu_prolongate_species_level!")
end

@noinline function _gpu_average_down_species_level!(
        ::AbstractAMReXGrid{ND}, ::AbstractAMReXGrid{ND},
        ::AbstractSpeciesState{ND, FT}, ::AbstractSpeciesState{ND, FT},
        ::AMReX.JliMultiFab, ::GLLMortar{P},
    )::Nothing where {ND, FT <: AbstractFloat, P}
    return _ka_ext_missing("_gpu_average_down_species_level!")
end

@noinline function _gpu_fill_cf_domain_trace!(
        ::AbstractAMReXGrid{ND}, ::AbstractSpeciesState{ND, FT}, ::Int, ::Symbol,
    )::Nothing where {ND, FT <: AbstractFloat}
    return _ka_ext_missing("_gpu_fill_cf_domain_trace!")
end

@noinline function _gpu_fill_cf_species_traces!(
        ::AbstractAMReXGrid{ND}, ::AbstractAMReXGrid{ND},
        ::AbstractSpeciesState{ND, FT}, ::AbstractSpeciesState{ND, FT},
        ::AMReX.JlMultiFab, ::GLLMortar{P},
    )::Nothing where {ND, FT <: AbstractFloat, P}
    return _ka_ext_missing("_gpu_fill_cf_species_traces!")
end

@noinline function _gpu_build_amr_tag_mask!(
        ::AbstractAMReXGrid{ND}, ::AbstractPlasmaSimulation, ::Symbol, ::Float64,
        ::Union{Nothing, Function}, ::Int,
    )::AMReX.JliMultiFabAllocated where {ND}
    return _ka_ext_missing("_gpu_build_amr_tag_mask!")
end

@noinline function _gpu_pack_species_chunk!(
        ::AbstractAMReXGrid{ND}, ::AMReX.JlMultiFab, ::AbstractSpeciesState{ND, FT}, ::Int, ::Int, ::Int,
    )::Nothing where {ND, FT <: AbstractFloat}
    return _ka_ext_missing("_gpu_pack_species_chunk!")
end

@noinline function _gpu_unpack_species_chunk!(
        ::AbstractAMReXGrid{ND}, ::AbstractSpeciesState{ND, FT}, ::AMReX.JlMultiFab,
        ::Int, ::Int, ::Int, ::Union{Nothing, AMReX.JliMultiFab},
    )::Nothing where {ND, FT <: AbstractFloat}
    return _ka_ext_missing("_gpu_unpack_species_chunk!")
end

@noinline function _gpu_pack_species_snap_chunk!(
        ::AbstractAMReXGrid{ND}, ::AMReX.JlMultiFab, ::AbstractVector, ::Dict{Int, Int},
        ::Int, ::Int, ::Int, ::Int,
    )::Nothing where {ND}
    return _ka_ext_missing("_gpu_pack_species_snap_chunk!")
end

@noinline function _gpu_blend_coarse_for_cf!(
        ::AbstractAMReXGrid{ND}, ::MaxwellFields{ND}, ::AbstractVector,
        ::NamedTuple, ::AbstractPlasmaSimulation, ::Float64, ::Bool, ::Bool,
    )::Nothing where {ND}
    return _ka_ext_missing("_gpu_blend_coarse_for_cf!")
end

@noinline function _gpu_compute_amr_diagnostics(
        ::AbstractAMReXGrid{ND}, ::HermiteAMRHierarchy,
    )::SimulationDiagnostics where {ND}
    return _ka_ext_missing("_gpu_compute_amr_diagnostics")
end
