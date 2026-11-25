using Test
using Printf
using AMReX
using LingXiaoHermite

if !AMReX.amrex_initialized()
    AMReX.amrex_init(false)
end

try
    @testset "LingXiaoHermite.jl Full Test Suite" begin
        include("test_basis_and_hermite.jl")
        include("test_conservation.jl")
        include("test_convergence.jl")
        include("test_whistler.jl")
        include("test_io.jl")
    end
finally
    AMReX.amrex_finalize()
end
