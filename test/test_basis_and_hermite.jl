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

        # Mismatched thermal widths (r2 != 0): vT > alpha/sqrt(2) and vT < alpha/sqrt(2)
        # within the AW Hermite convergence condition vT < alpha
        vT_mis = (0.2, 0.11, 0.23)
        C_mis = zeros(19, 19, 19)
        for p in 0:18, m in 0:18, n in 0:18
            C_mis[n + 1, m + 1, p + 1] = maxwellian_hermite_coeff(n, m, p, dens, V, vT_mis, sp.u, sp.alpha)
        end
        @test isapprox(αvol * C_mis[1, 1, 1], dens; rtol = 1.0e-13)
        @test isapprox(αvol * (u[1] * C_mis[1, 1, 1] + α[1] / sqrt(2.0) * C_mis[2, 1, 1]), dens * V[1]; rtol = 1.0e-13)
        @test isapprox(αvol * (u[2] * C_mis[1, 1, 1] + α[2] / sqrt(2.0) * C_mis[1, 2, 1]), dens * V[2]; rtol = 1.0e-13)
        @test isapprox(αvol * (u[3] * C_mis[1, 1, 1] + α[3] / sqrt(2.0) * C_mis[1, 1, 2]), dens * V[3]; rtol = 1.0e-13)
        # Second moments <v_d^2> = V_d^2 + vT_d^2
        v2x_num = αvol * ((u[1]^2 + 0.5 * α[1]^2) * C_mis[1, 1, 1] + sqrt(2.0) * u[1] * α[1] * C_mis[2, 1, 1] + (α[1]^2 / sqrt(2.0)) * C_mis[3, 1, 1])
        v2y_num = αvol * ((u[2]^2 + 0.5 * α[2]^2) * C_mis[1, 1, 1] + sqrt(2.0) * u[2] * α[2] * C_mis[1, 2, 1] + (α[2]^2 / sqrt(2.0)) * C_mis[1, 3, 1])
        v2z_num = αvol * ((u[3]^2 + 0.5 * α[3]^2) * C_mis[1, 1, 1] + sqrt(2.0) * u[3] * α[3] * C_mis[1, 1, 2] + (α[3]^2 / sqrt(2.0)) * C_mis[1, 1, 3])
        @test isapprox(v2x_num, dens * (V[1]^2 + vT_mis[1]^2); rtol = 1.0e-12)
        @test isapprox(v2y_num, dens * (V[2]^2 + vT_mis[2]^2); rtol = 1.0e-12)
        @test isapprox(v2z_num, dens * (V[3]^2 + vT_mis[3]^2); rtol = 1.0e-12)

        sp_mis = HermiteSpecies(:e; q = -1.0, m = 1.0, Nv = (18, 18, 18), u = u, alpha = α)
        f_mis_num = @inferred evaluate_vdf(C_mis, vx, vy, vz, sp_mis)
        f_mis_exact = dens * prod(d -> exp(-(([vx, vy, vz][d] - V[d])^2) / (2 * vT_mis[d]^2)) / (sqrt(2π) * vT_mis[d]), 1:3)
        @test isapprox(f_mis_num, f_mis_exact; rtol = 1.0e-3)

        _alloc_vdf(C_s, sp_s) = @allocated evaluate_vdf(C_s, 0.15, -0.03, 0.1, sp_s)
        _alloc_maxw(sp_s) = @allocated maxwellian_hermite_coeff(5, 4, 3, 1.7, (0.12, -0.05, 0.08), (0.3, 0.09, 0.2), sp_s.u, sp_s.alpha)
        _alloc_vdf(C, sp); _alloc_maxw(sp)
        @test _alloc_vdf(C, sp) == 0
        @test _alloc_maxw(sp) == 0
        @inferred maxwellian_hermite_coeff(5, 4, 3, 1.7, (0.12, -0.05, 0.08), (0.3, 0.09, 0.2), sp.u, sp.alpha)
    end

    @testset "Collision Models Preserve Low Modes (n,m,p <= 2)" begin
        for model in (CubicCollisions(1.5), HyperCollisions(2.0, 6))
            rates = build_collision_rates((9, 9, 9), model, Float64)
            for p in 1:3, m in 1:3, n in 1:3
                @test rates[n, m, p] == 0.0
            end
            @test rates[10, 1, 1] > 0.0
            @test rates[1, 10, 1] > 0.0
            @test rates[1, 1, 10] > 0.0
        end
    end

    @testset "Hermite Iterators, Tail Safety & Float32 Support" begin
        for T in (Float64, Float32)
            ξ = T(0.75)
            hs = collect(NormalizedHermites(ξ, 5))
            @test eltype(hs) == T
            @test length(hs) == 6
            # Analytic low-order normalized Hermite polynomials h_n(ξ) = H_n(ξ)/√(2^n n!)
            @test isapprox(hs[1], one(T); atol = eps(T) * 10)
            @test isapprox(hs[2], sqrt(T(2)) * ξ; atol = eps(T) * 10)
            @test isapprox(hs[3], (T(2) * ξ^2 - one(T)) / sqrt(T(2)); atol = eps(T) * 10)
            @test isapprox(hs[4], (T(2) * ξ^3 - T(3) * ξ) / sqrt(T(3)); atol = eps(T) * 10)

            ψs = collect(AWHermiteFunctions(ξ, 5))
            φs = collect(SWHermiteFunctions(ξ, 5))
            @test eltype(ψs) == T
            @test eltype(φs) == T
            @test isapprox(ψs, hs .* (exp(-ξ^2) / sqrt(T(pi))); rtol = eps(T) * 20)
            @test isapprox(φs, hs .* exp(-ξ^2 / T(2)); rtol = eps(T) * 20)

            # Extreme tails / Inf must never produce NaN or Inf
            for ξ_ext in (T(100), T(Inf), T(-Inf))
                @test all(x -> isfinite(x) && iszero(x), AWHermiteFunctions(ξ_ext, 30))
                @test all(x -> isfinite(x) && iszero(x), SWHermiteFunctions(ξ_ext, 30))
            end
        end

        # Zero-allocation fill_hermite_values! and Float32 evaluate_vdf
        buf = Vector{Float64}(undef, 10)
        _fill_alloc(b) = @allocated fill_hermite_values!(b, AWHermiteFunctions(0.3, 9))
        _fill_alloc(buf)
        @test _fill_alloc(buf) == 0

        sp32 = HermiteSpecies(:e; q = -1.0, m = 1.0, Nv = (4, 4, 4), alpha = (0.3, 0.3, 0.3), FT = Float32)
        C32 = zeros(Float32, sp32.M...)
        C32[1, 1, 1] = 1.0f0 / (0.3f0^3)
        _eval32(C, s) = @allocated evaluate_vdf(C, 0.1f0, -0.05f0, 0.02f0, s)
        @test (@inferred evaluate_vdf(C32, 0.1f0, -0.05f0, 0.02f0, sp32)) isa Float32
        _eval32(C32, sp32)
        @test _eval32(C32, sp32) == 0

        # Zero-allocation evaluate_vdf! for compressed SparseModeTable species
        sp_td = HermiteSpecies(:e; q = -1.0, m = 1.0, mode_set = TotalDegreeModes(4), alpha = (0.3, 0.3, 0.3))
        Cvec = zeros(Float64, n_hermite(sp_td))
        Cvec[1] = 1.0 / (0.3^3)
        ψx = Vector{Float64}(undef, sp_td.M[1])
        ψy = Vector{Float64}(undef, sp_td.M[2])
        ψz = Vector{Float64}(undef, sp_td.M[3])
        _eval_sp(px, py, pz, cv, s) = @allocated evaluate_vdf!(px, py, pz, cv, 0.1, -0.05, 0.02, s)
        _eval_sp(ψx, ψy, ψz, Cvec, sp_td)
        @test _eval_sp(ψx, ψy, ψz, Cvec, sp_td) == 0
        @test isapprox(
            evaluate_vdf!(ψx, ψy, ψz, Cvec, 0.1, -0.05, 0.02, sp_td),
            evaluate_vdf(Cvec, 0.1, -0.05, 0.02, sp_td);
            atol = 1.0e-15,
        )

        # SW orthogonality ∫ φ_m(ξ) φ_n(ξ) dξ = √π δ_{mn}
        ξs = range(-10.0, 10.0; length = 2001)
        dξ = step(ξs)
        G = zeros(6, 6)
        for ξ in ξs
            φ = collect(SWHermiteFunctions(ξ, 5))
            for n in 1:6, m in 1:6
                G[m, n] += φ[m] * φ[n] * dξ
            end
        end
        @test isapprox(G, sqrt(pi) * I(6); atol = 1.0e-11)
    end

    @testset "SW <-> AW Conversion Matrices" begin
        for M in (1, 2, 5, 12, 24)
            S = hermite_sw_to_aw_matrix(M, Float64)
            R = hermite_aw_to_sw_matrix(M, Float64)
            @test isapprox(S * R, I(M); atol = 1.0e-12 * max(1.0, 2.0^(M / 4)))
            @test isapprox(R * S, I(M); atol = 1.0e-12 * max(1.0, 2.0^(M / 4)))
            @test isapprox(diag(S), [2.0^(k / 2) for k in 0:(M - 1)]; rtol = 1.0e-13)
        end

        # Pointwise equivalence on PlasmaBO's quartic test vector c = [1/4, 0, 1/√2, 0, 1/√6]
        c_sw = [0.25, 0.0, inv(sqrt(2.0)), 0.0, inv(sqrt(6.0))]
        S5 = hermite_sw_to_aw_matrix(5, Float64)
        R5 = hermite_aw_to_sw_matrix(5, Float64)
        α = 1.3
        C_aw = (S5 * c_sw) ./ α
        @test isapprox(R5 * C_aw .* α, c_sw; atol = 1.0e-14)
        # Unit-density quartic: C_0 = 1/α (since f/f0 = 4 ξ^4 / 3 has integral 1)
        @test isapprox(α * C_aw[1], 1.0; atol = 1.0e-14)
        for v in (-2.5, -0.7, 0.0, 0.8, 2.1)
            ξ = v / α
            f_sw = inv(sqrt(pi) * α) * exp(-ξ^2) * dot(c_sw, collect(NormalizedHermites(sqrt(2.0) * ξ, 4)))
            f_aw = dot(C_aw, collect(AWHermiteFunctions(ξ, 4)))
            @test isapprox(f_aw, f_sw; atol = 1.0e-13)
        end
    end
end
