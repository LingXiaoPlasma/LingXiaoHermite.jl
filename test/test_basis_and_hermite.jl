using Test
using LinearAlgebra
using LingXiaoBase: gll_mortar
using LingXiaoHermite

@testset "GLL Basis & AW Hermite Operators" begin
    @testset "GLL Basis SBP & AMR Identities (P = 1..5)" begin
        for P in 1:5
            b = gll_basis(Val(P), Float64)
            m = gll_mortar(b)
            @test length(b.ξ) == P
            @test isapprox(sum(b.w), 2.0; atol = 1.0e-14)
            # Conservation of prolongation & restriction: R_L P_L + R_R P_R = I
            @test isapprox(Matrix(m.R_left * m.P_left + m.R_right * m.P_right), I(P); atol = 1.0e-13)
            if P >= 2
                # Summation-by-Parts: M D + Dᵀ M = diag(-1, 0, ..., 0, 1)
                M = Diagonal(Vector(b.w))
                B = zeros(P, P); B[1, 1] = -1.0; B[P, P] = 1.0
                @test isapprox(M * Matrix(b.D) + Matrix(b.D)' * M, B; atol = 1.0e-13)
                # Exact derivative of polynomials up to degree P-1
                for deg in 0:(P - 1)
                    f = [x^deg for x in b.ξ]
                    df_exact = deg == 0 ? zeros(P) : [deg * x^(deg - 1) for x in b.ξ]
                    @test isapprox(Matrix(b.D) * f, df_exact; atol = 1.0e-12)
                end
            end
        end
    end

    @testset "AW Hermite Streaming Matrix & Upwind Split" begin
        for Nv in (0, 1, 3, 9)
            u = 0.15
            α = 0.25
            Ap, An, λmax = build_streaming_matrices(Nv, u, α)
            M = Nv + 1
            A_exact = zeros(M, M)
            for i in 1:M
                A_exact[i, i] = u
                if i < M
                    A_exact[i, i + 1] = α * sqrt(0.5 * i)
                    A_exact[i + 1, i] = α * sqrt(0.5 * i)
                end
            end
            @test isapprox(Ap + An, A_exact; atol = 1.0e-14)
            @test isapprox(Ap, Ap'; atol = 1.0e-14)
            @test isapprox(An, An'; atol = 1.0e-14)
            @test minimum(eigvals(Symmetric(Ap))) >= -1.0e-14
            @test maximum(eigvals(Symmetric(An))) <= 1.0e-14
            @test isapprox(λmax, maximum(abs, eigvals(Symmetric(A_exact))); atol = 1.0e-14)
        end
    end

    @testset "Shifted Maxwellian Projection & VDF Reconstruction" begin
        α = (0.25, 0.2, 0.3)
        u = (0.05, -0.02, 0.0)
        V = (0.12, -0.05, 0.08)
        vT = ntuple(d -> α[d] / sqrt(2.0), 3)
        dens = 1.7
        sp = HermiteSpecies(:e; q = -1.0, m = 1.0, Nv = (8, 8, 8), u = u, alpha = α)

        C = zeros(sp.M...)
        for p in 0:8, m in 0:8, n in 0:8
            C[n + 1, m + 1, p + 1] = maxwellian_hermite_coeff(n, m, p, dens, V, vT, sp.u, sp.alpha)
        end

        # Exact density, bulk velocity, and kinetic energy from modes 0, 1, 2
        αvol = α[1] * α[2] * α[3]
        @test isapprox(αvol * C[1, 1, 1], dens; rtol = 1.0e-13)
        @test isapprox(αvol * (u[1] * C[1, 1, 1] + α[1] / sqrt(2.0) * C[2, 1, 1]), dens * V[1]; rtol = 1.0e-13)
        @test isapprox(αvol * (u[2] * C[1, 1, 1] + α[2] / sqrt(2.0) * C[1, 2, 1]), dens * V[2]; rtol = 1.0e-13)
        @test isapprox(αvol * (u[3] * C[1, 1, 1] + α[3] / sqrt(2.0) * C[1, 1, 2]), dens * V[3]; rtol = 1.0e-13)

        # VDF pointwise reconstruction matches analytical Maxwellian
        vx, vy, vz = 0.15, -0.03, 0.1
        f_num = evaluate_vdf(C, vx, vy, vz, sp)
        f_exact = dens * prod(d -> exp(-(([vx, vy, vz][d] - V[d])^2) / (2 * vT[d]^2)) / (sqrt(2π) * vT[d]), 1:3)
        @test isapprox(f_num, f_exact; rtol = 1.0e-6)
    end

    @testset "Collision Models Preserve Low Modes (n,m,p <= 2)" begin
        for model in (KoshkarovCubicCollisions(1.5), HyperCollisions(2.0, 6))
            rates = build_collision_rates((9, 9, 9), model, Float64)
            for p in 1:3, m in 1:3, n in 1:3
                @test rates[n, m, p] == 0.0
            end
            @test rates[10, 1, 1] > 0.0
            @test rates[1, 10, 1] > 0.0
            @test rates[1, 1, 10] > 0.0
        end
    end
end
