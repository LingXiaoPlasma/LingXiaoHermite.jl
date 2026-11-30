using Test
using AMReX
using LingXiaoBase: Bit
using LingXiaoHermite

@testset "M2B: active_mask Support" begin
    # All-active+buffer mask matches active_mask = nothing identically
    sim_ref = init_whistler_1d3v!(;
        Nx = 16, P = 2, Nv = (4, 4, 4), nu = 1.0,
        max_grid_size = 8, maxwell_flux = :central, stepper = :bs32,
    )
    sim_all = init_whistler_1d3v!(;
        Nx = 16, P = 2, Nv = (4, 4, 4), nu = 1.0,
        max_grid_size = 8, maxwell_flux = :central, stepper = :bs32,
    )
    lev = sim_all.grid.coupling_level
    mask_all = AMReX.iMultiFab(AMReX.box_array(sim_all.grid, lev), AMReX.dist_map(sim_all.grid, lev), 1, 0)
    AMReX.each_fab(mask_all) do mfi, vbx, a
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for k in rz, j in ry, i in rx
            a[i, j, k, 1] = i < 8 ? Bit.set_kinetic_active(Int32(0)) : Bit.set_kinetic_buffer(Int32(0))
        end
    end

    dt = 0.01
    step!(sim_ref; dt = dt)
    step!(sim_all; dt = dt, active_mask = mask_all)

    for s in eachindex(sim_ref.species_states), p in eachindex(sim_ref.species_states[s].patches)
        @test sim_all.species_states[s].patches[p].C ≈ sim_ref.species_states[s].patches[p].C
    end
    AMReX.each_fab(sim_ref.fields.By) do mfi, vbx, by_ref
        by_all = AMReX.array4(sim_all.fields.By, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        @test by_all[rx, ry, rz, :] ≈ by_ref[rx, ry, rz, :]
    end

    # Partial mask: interior active & buffer evolve, masked exterior stays frozen
    for stepper in (:ssprk3, :bs32, :rk4, :rkf45)
        sim_part = init_whistler_1d3v!(;
            Nx = 16, P = 2, Nv = (4, 4, 4), nu = 1.0,
            max_grid_size = 8, maxwell_flux = :central, stepper = stepper,
        )
        mask = AMReX.iMultiFab(
            AMReX.box_array(sim_part.grid, sim_part.grid.coupling_level),
            AMReX.dist_map(sim_part.grid, sim_part.grid.coupling_level),
            1, 0,
        )
        AMReX.each_fab(mask) do mfi, vbx, a
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx
                if 4 <= i <= 10
                    a[i, j, k, 1] = Bit.set_kinetic_active(Int32(0))
                elseif i == 3 || i == 11
                    a[i, j, k, 1] = Bit.set_kinetic_buffer(Int32(0))
                else
                    a[i, j, k, 1] = Int32(0)
                end
            end
        end

        C_init = [[copy(p.C) for p in st.patches] for st in sim_part.species_states]
        By_init = Dict{Int, Array{Float64, 4}}()
        Ez_init = Dict{Int, Array{Float64, 4}}()
        AMReX.each_fab(sim_part.fields.By) do mfi, vbx, by
            gidx = Int(AMReX.grid_index(mfi))
            ez = AMReX.array4(sim_part.fields.Ez, mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            By_init[gidx] = Array(by[rx, ry, rz, :])
            Ez_init[gidx] = Array(ez[rx, ry, rz, :])
        end

        if stepper === :bs32
            bs32_step!(sim_part, dt; adaptive = true, active_mask = mask)
            bs32_step!(sim_part, dt; adaptive = true, active_mask = mask)
        else
            step!(sim_part; dt = dt, active_mask = mask)
            step!(sim_part; dt = dt, active_mask = mask)
        end

        any_active_changed = false
        for (s, st) in enumerate(sim_part.species_states), (p, patch) in enumerate(st.patches)
            ix0 = first(patch.rx) - 1
            for k in patch.rz, j in patch.ry, i in patch.rx
                ix = i - ix0
                is_exterior = !(3 <= i <= 11)
                if is_exterior
                    @test isapprox(patch.C[:, :, :, :, ix, 1, 1], C_init[s][p][:, :, :, :, ix, 1, 1]; rtol = 1.0e-15, atol = 0.0)
                else
                    if maximum(abs, patch.C[:, :, :, :, ix, 1, 1] .- C_init[s][p][:, :, :, :, ix, 1, 1]) > 0.0
                        any_active_changed = true
                    end
                end
            end
        end
        @test any_active_changed

        AMReX.each_fab(sim_part.fields.By) do mfi, vbx, by
            gidx = Int(AMReX.grid_index(mfi))
            ez = AMReX.array4(sim_part.fields.Ez, mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            ix0 = first(rx) - 1
            for i in rx
                if !(3 <= i <= 11)
                    ix = i - ix0
                    @test by[i, 0, 0, :] == By_init[gidx][ix, 1, 1, :]
                    @test ez[i, 0, 0, :] == Ez_init[gidx][ix, 1, 1, :]
                end
            end
        end
    end
end
