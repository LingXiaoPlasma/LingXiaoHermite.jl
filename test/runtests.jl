using Test
using Printf
using AMReX
using JLD2
using WriteVTK
using LingXiaoHermite
using LingXiaoTest: run_hygiene_checks

if !AMReX.amrex_initialized()
    AMReX.amrex_init(false)
end

try
    @testset "LingXiaoHermite.jl Full Test Suite" begin
        @testset "Package Hygiene" begin
            run_hygiene_checks(LingXiaoHermite; check_explicit_imports = false)
        end
        include("test_basis_and_hermite.jl")
        include("test_vdf_projection.jl")
        include("test_conservation.jl")
        include("test_convergence.jl")
        include("test_whistler.jl")
        include("test_io.jl")
        include("test_active_mask.jl")
        include("test_performance.jl")
        include("test_phase3_m3e1.jl")
        include("test_phase3_m3e2.jl")
        include("test_magnetosphere_features.jl")
    end
finally
    AMReX.amrex_finalize()
end
