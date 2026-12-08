# Scaled 2D Global Magnetosphere Benchmark in LingXiaoHermite.jl
#
# Full-kinetic AW Hermite - nodal GLL DG Vlasov-Maxwell solver in 2D3V with
# background-perturbation B0/B1 splitting, shielded supersonic inflow BCs, and
# immersed planetary body + reservoir collar (`BodyConfig`).
#
# Physical setup matches `LingXiaoPIC.jl/examples/scaled_magnetosphere_implicit.jl`
# converted to Koshkarov electron skin-depth (d_e, omega_pe^-1, c) units:
#   - m_i / m_e = 25 (d_i / d_e = 5), v_A / c = 0.06 => wpe / wce = 10/3
#   - Omega_ci = 1 / (m_i * wpe_wce) = 0.012 omega_pe
#   - Domain: [-36, 44] x [-32, 32] d_i = [-180, 220] x [-160, 160] d_e
#   - Body core R_body = 3.2 d_i (16 d_e), collar R_collar = 5.6 d_i (28 d_e)
#   - 2D line dipole scaled so |B0(R_mp=10 d_i)| = 4 B_imf, u_sw = 3.5 v_A
#   - beta_i = 0.25, beta_e = 0.75, southward IMF (IMF_SIGN = -1.0)
#   - t_end = 11.52 Omega_ci^-1 (= 960 omega_pe^-1)
#
# Outputs unified d_i-normalized binary snapshots (`snapshot_hermite_strang_imex.bin`)
# and timeseries (`timeseries_hermite_strang_imex.csv`) compatible with the
# LingXiaoPlasma cross-comparison suite.
#
# Run:
#   OMP_NUM_THREADS=1 julia -t 4 --project=LingXiaoHermite.jl \
#       LingXiaoHermite.jl/examples/scaled_magnetosphere_hermite.jl

using AMReX
using LingXiaoHermite
using Printf
using Statistics

function _shielded_delta_B_2d(x::Real, y::Real, m_dip::Real, B_imf_vec, r1::Real, r2::Real)
    xf = Float64(x)
    yf = Float64(y)
    r = hypot(xf, yf)
    if r <= r1 || r < 1.0e-12
        return B_imf_vec
    end
    r2_inv = 1.0 / (r * r)
    r4_inv = r2_inv * r2_inv
    Az = Float64(m_dip) * xf * r2_inv
    b0x = -2.0 * Float64(m_dip) * xf * yf * r4_inv
    b0y = Float64(m_dip) * (xf * xf - yf * yf) * r4_inv
    if r >= r2
        w = -1.0
        dg_dr = 0.0
    else
        s = (r - r1) / (r2 - r1)
        g = 1.0 - s^3 * (10.0 - 15.0 * s + 6.0 * s^2)
        w = g - 1.0
        dg_dr = -30.0 * s^2 * (1.0 - s)^2 / (r2 - r1)
    end
    coeff = Az * dg_dr / r
    return (
        B_imf_vec[1] + w * b0x + coeff * yf,
        B_imf_vec[2] + w * b0y - coeff * xf,
        B_imf_vec[3],
    )
end

function _build_inflow_hermite_vector(
        sp::HermiteSpecies,
        dens::Float64,
        vx::Float64,
        vy::Float64,
        vz::Float64,
        vtx::Float64,
        vty::Float64,
        vtz::Float64;
        max_deg::Int = typemax(Int),
    )::Vector{Float64}
    Mx, My, Mz = sp.M
    cx = Vector{Float64}(undef, Mx)
    cy = Vector{Float64}(undef, My)
    cz = Vector{Float64}(undef, Mz)
    fill_maxwellian_1d_coeffs!(cx, Mx, vx, vtx, Float64(sp.u[1]), Float64(sp.alpha[1]))
    fill_maxwellian_1d_coeffs!(cy, My, vy, vty, Float64(sp.u[2]), Float64(sp.alpha[2]))
    fill_maxwellian_1d_coeffs!(cz, Mz, vz, vtz, Float64(sp.u[3]), Float64(sp.alpha[3]))
    tbl = sp.mode_table
    if tbl === nothing
        vec = Vector{Float64}(undef, Mx * My * Mz)
        idx = 1
        @inbounds for p in 1:Mz, m in 1:My, n in 1:Mx
            vec[idx] = (n + m + p - 3) <= max_deg ? dens * cx[n] * cy[m] * cz[p] : 0.0
            idx += 1
        end
        return vec
    else
        vec = Vector{Float64}(undef, tbl.n_modes)
        @inbounds for h in 1:tbl.n_modes
            n, m, p = tbl.modes[h]
            vec[h] = (n + m + p) <= max_deg ? dens * cx[n + 1] * cy[m + 1] * cz[p + 1] : 0.0
        end
        return vec
    end
end

function _write_magnetosphere_snapshot_bin(
        path::String,
        xr_di::Vector{Float64},
        yr_di::Vector{Float64},
        ni_norm::Matrix{Float64},
        ne_norm::Matrix{Float64},
        rhoq_norm::Matrix{Float64},
        epar_norm::Matrix{Float64},
        bx::Matrix{Float64},
        by::Matrix{Float64},
        bz::Matrix{Float64},
        ex::Matrix{Float64},
        ey::Matrix{Float64},
        ez::Matrix{Float64},
        R_body_di::Float64,
        R_collar_di::Float64,
    )
    nx, ny = size(ni_norm)
    open(path, "w") do io
        write(
            io,
            Float64(nx), Float64(ny),
            Float64(first(xr_di)), Float64(last(xr_di)),
            Float64(first(yr_di)), Float64(last(yr_di)),
            R_body_di, R_collar_di,
        )
        write(io, Matrix{Float64}(ni_norm))
        write(io, Matrix{Float64}(ne_norm))
        write(io, Matrix{Float64}(rhoq_norm))
        write(io, Matrix{Float64}(epar_norm))
        write(io, Matrix{Float64}(bx))
        write(io, Matrix{Float64}(by))
        write(io, Matrix{Float64}(bz))
        write(io, Matrix{Float64}(ex))
        write(io, Matrix{Float64}(ey))
        write(io, Matrix{Float64}(ez))
    end
    return path
end

function _extract_cell_fields(
        sim::LingXiaoHermite.AbstractPlasmaSimulation,
        xr_di::Vector{Float64},
        yr_di::Vector{Float64},
        R_body_di::Float64,
        R_collar_di::Float64,
        B_imf::Float64,
        E_va_mag::Float64,
        E_sw_mag::Float64,
        imf_sign::Float64 = -1.0,
    )
    grid = sim.grid
    nx, ny = grid.n_cells[1], grid.n_cells[2]
    P = grid.P
    nn = P * P
    w_cell = LingXiaoHermite.spatial_node_weights(sim.basis_f64, Val(2)) ./ 4.0

    ni_mat = zeros(Float64, nx, ny)
    ne_mat = zeros(Float64, nx, ny)
    bx_mat = zeros(Float64, nx, ny)
    by_mat = zeros(Float64, nx, ny)
    bz_mat = zeros(Float64, nx, ny)
    ex_mat = zeros(Float64, nx, ny)
    ey_mat = zeros(Float64, nx, ny)
    ez_mat = zeros(Float64, nx, ny)

    ix_off = first(grid.dom_bounds[1]) - 1
    jy_off = first(grid.dom_bounds[2]) - 1

    # Species 1: e-, Species 2: H+
    for (si, target_mat) in ((1, ne_mat), (2, ni_mat))
        st = sim.species_states[si]
        sp = st.species
        αvol = Float64(sp.alpha[1] * sp.alpha[2] * sp.alpha[3])
        nh = st isa SparseSpeciesState ? st.table.n_modes : n_hermite(sp)
        i000 = st isa SparseSpeciesState ? st.table.idx_000 : 1
        for patch in st.patches
            C = patch.C
            rx, ry = patch.rx, patch.ry
            pnx, pny = length(rx), length(ry)
            ix0, jy0 = first(rx) - 1, first(ry) - 1
            @inbounds for jy in 1:pny, ix in 1:pnx
                ig = ix0 + ix - ix_off
                jg = jy0 + jy - jy_off
                cell_lin = (ix - 1) + pnx * (jy - 1)
                val = 0.0
                for s in 1:nn
                    c0 = Float64(C[cell_lin * nn * nh + (s - 1) * nh + i000])
                    val += w_cell[s] * c0 * αvol
                end
                target_mat[ig, jg] = val
            end
        end
    end

    fields = sim.fields
    has_B0 = fields.has_B0[]
    AMReX.each_fab(fields.Ex) do mfi, vbx, ex
        ey = AMReX.array4(fields.Ey, mfi)
        ez = AMReX.array4(fields.Ez, mfi)
        bx = AMReX.array4(fields.Bx, mfi)
        by = AMReX.array4(fields.By, mfi)
        bz = AMReX.array4(fields.Bz, mfi)
        b0x = has_B0 ? AMReX.array4(fields.B0x, mfi) : bx
        b0y = has_B0 ? AMReX.array4(fields.B0y, mfi) : by
        b0z = has_B0 ? AMReX.array4(fields.B0z, mfi) : bz
        rx, ry, rz = AMReX.bounds(vbx)
        k = first(rz)
        @inbounds for j in ry, i in rx
            ig = i - ix_off
            jg = j - jy_off
            ex_c = 0.0; ey_c = 0.0; ez_c = 0.0
            bx_c = 0.0; by_c = 0.0; bz_c = 0.0
            for s in 1:nn
                wt = w_cell[s]
                ex_c += wt * Float64(ex[i, j, k, s])
                ey_c += wt * Float64(ey[i, j, k, s])
                ez_c += wt * Float64(ez[i, j, k, s])
                bx_c += wt * (Float64(bx[i, j, k, s]) + (has_B0 ? Float64(b0x[i, j, k, s]) : 0.0))
                by_c += wt * (Float64(by[i, j, k, s]) + (has_B0 ? Float64(b0y[i, j, k, s]) : 0.0))
                bz_c += wt * (Float64(bz[i, j, k, s]) + (has_B0 ? Float64(b0z[i, j, k, s]) : 0.0))
            end
            ex_mat[ig, jg] = ex_c / E_va_mag
            ey_mat[ig, jg] = ey_c / E_va_mag
            ez_mat[ig, jg] = ez_c / E_va_mag
            bx_mat[ig, jg] = bx_c / B_imf
            by_mat[ig, jg] = by_c / B_imf
            bz_mat[ig, jg] = bz_c / B_imf
        end
    end

    rhoq_mat = ni_mat .- ne_mat
    epar_mat = zeros(Float64, nx, ny)
    shell_hi = R_body_di + 3.0 * (xr_di[2] - xr_di[1])
    max_ni = 0.0
    epar_sq = 0.0; epar_max = 0.0; n_sh = 0
    rhoq_sq = 0.0
    inv_u_sw = E_va_mag / E_sw_mag
    @inbounds for j in 1:ny, i in 1:nx
        r = hypot(xr_di[i], yr_di[j])
        bm = sqrt(bx_mat[i, j]^2 + by_mat[i, j]^2 + bz_mat[i, j]^2)
        ep = bm > 1.0e-10 ? ((ex_mat[i, j] * bx_mat[i, j] + ey_mat[i, j] * by_mat[i, j] + ez_mat[i, j] * bz_mat[i, j]) / bm) * inv_u_sw : 0.0
        epar_mat[i, j] = ep
        if r > R_collar_di
            ni_mat[i, j] > max_ni && (max_ni = ni_mat[i, j])
        end
        if R_body_di < r <= shell_hi
            n_sh += 1
            epar_sq += ep * ep
            rhoq_sq += rhoq_mat[i, j]^2
            abs(ep) > epar_max && (epar_max = abs(ep))
        end
    end
    rms_epar_sh = n_sh > 0 ? sqrt(epar_sq / n_sh) : 0.0
    rms_rhoq_sh = n_sh > 0 ? sqrt(rhoq_sq / n_sh) : 0.0

    # Subsolar bow-shock & magnetopause locations along y ~ 0
    abs_y = abs.(yr_di)
    min_ay = minimum(abs_y)
    j_rows = findall(v -> abs(v - min_ay) <= 1.0e-9 + 1.0e-6, abs_y)
    x_bs = NaN
    x_mp = NaN
    prev_by = NaN
    prev_x = NaN
    for i in 1:nx
        x = xr_di[i]
        x >= -R_body_di && break
        ni_c = sum(@view ni_mat[i, j_rows]) / length(j_rows)
        by_c = sum(@view by_mat[i, j_rows]) / length(j_rows)
        if isnan(x_bs) && ni_c >= 1.5
            x_bs = x
        end
        if imf_sign < 0.0
            if !isnan(prev_by) && prev_by <= 0.0 && by_c > 0.0
                alpha = abs(prev_by) / max(1.0e-30, abs(prev_by) + abs(by_c))
                x_mp = prev_x + alpha * (x - prev_x)
            end
        end
        prev_by = by_c
        prev_x = x
    end
    if isnan(x_mp) && imf_sign >= 0.0
        dx_di = xr_di[2] - xr_di[1]
        b_mp_thresh = sqrt(2.0) * 3.5
        for i in nx:-1:1
            xr_di[i] >= -R_body_di && continue
            bm = 0.0
            for j in j_rows
                bm += sqrt(bx_mat[i, j]^2 + by_mat[i, j]^2 + bz_mat[i, j]^2)
            end
            bm /= length(j_rows)
            if bm >= b_mp_thresh
                x_mp = xr_di[i]
                if i > 1
                    bm_l = 0.0
                    for j in j_rows
                        bm_l += sqrt(bx_mat[i - 1, j]^2 + by_mat[i - 1, j]^2 + bz_mat[i - 1, j]^2)
                    end
                    bm_l /= length(j_rows)
                    if bm_l < b_mp_thresh
                        frac = (b_mp_thresh - bm_l) / max(bm - bm_l, 1.0e-12)
                        x_mp = xr_di[i - 1] + frac * dx_di
                    end
                end
                break
            end
        end
    end

    return (
        ni_norm = ni_mat,
        ne_norm = ne_mat,
        rhoq_norm = rhoq_mat,
        epar_norm = epar_mat,
        bx = bx_mat,
        by = by_mat,
        bz = bz_mat,
        ex = ex_mat,
        ey = ey_mat,
        ez = ez_mat,
        max_ni_norm = max_ni,
        rms_Epar_shell = rms_epar_sh,
        max_Epar_shell = epar_max,
        rms_rhoq_shell = rms_rhoq_sh,
        x_bs = x_bs,
        x_mp = x_mp,
    )
end

function _apply_outflow_sponge!(
        sim::LingXiaoHermite.AbstractPlasmaSimulation,
        dt_s::Float64,
        x_lo_de::Float64,
        x_hi_de::Float64,
        dx_de::Float64,
        E_sw_z::Float64,
    )
    w_sp = 4.0 * dx_de
    x_sp = x_hi_de - w_sp
    sigma = 0.25
    nn = sim.grid.P^2

    AMReX.each_fab(sim.fields.Ex) do mfi, vbx, ex
        ey = AMReX.array4(sim.fields.Ey, mfi)
        ez = AMReX.array4(sim.fields.Ez, mfi)
        bz = AMReX.array4(sim.fields.Bz, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        k = first(rz)
        @inbounds for j in ry, i in rx
            x = x_lo_de + (i + 0.5) * dx_de
            x > x_sp || continue
            wx = ((x - x_sp) / w_sp)^2
            d = exp(-sigma * wx * dt_s)
            for s in 1:nn
                ex[i, j, k, s] *= d
                ey[i, j, k, s] *= d
                ez[i, j, k, s] = E_sw_z + d * (ez[i, j, k, s] - E_sw_z)
                bz[i, j, k, s] *= d
            end
        end
    end
    return nothing
end

function run_scaled_magnetosphere_hermite()
    dx_di = parse(Float64, get(ENV, "DX_DI", "1.0"))
    P_order = parse(Int, get(ENV, "P_ORDER", "2"))
    h_override = strip(get(ENV, "H_ORDER", ""))
    H_order_e = parse(Int, get(ENV, "H_ORDER_E", isempty(h_override) ? "4" : h_override))
    H_order_i = parse(Int, get(ENV, "H_ORDER_I", isempty(h_override) ? "6" : h_override))
    imf_sign = parse(Float64, get(ENV, "IMF_SIGN", "-1.0"))
    va_over_c = parse(Float64, get(ENV, "VA_OVER_C", "0.06"))
    cfl = parse(Float64, get(ENV, "CFL", "0.20"))
    stepper = Symbol(strip(get(ENV, "STEPPER", "imex_ars222")))
    hyper_nu = parse(Float64, get(ENV, "HYPER_NU", "4.0"))
    u_shift_e = parse(Float64, get(ENV, "U_SHIFT_E", "0.10"))
    u_shift_i = parse(Float64, get(ENV, "U_SHIFT_I", "0.12"))
    alpha_i_val = parse(Float64, get(ENV, "ALPHA_I", "0.18"))
    alpha_e_val = parse(Float64, get(ENV, "ALPHA_E", "0.44"))
    glm_ch = parse(Float64, get(ENV, "GLM_CH", "0.20"))
    glm_ce = parse(Float64, get(ENV, "GLM_CE", "0.20"))
    filter_strength = parse(Float64, get(ENV, "FILTER_STRENGTH", "0.01"))
    filter_strength_fields = parse(Float64, get(ENV, "FILTER_STRENGTH_FIELDS", "0.005"))
    n_floor = parse(Float64, get(ENV, "N_FLOOR", "0.05"))
    t_end_di = parse(Float64, get(ENV, "T_END_DI", "11.52"))
    diag_every_t = parse(Float64, get(ENV, "DIAG_EVERY_T", "0.2"))
    max_steps = parse(Int, get(ENV, "MAX_STEPS", "0"))
    out_dir = get(ENV, "OUT_DIR", joinpath(@__DIR__, "output_magnetosphere"))
    mkpath(out_dir)

    # Koshkarov d_e unit conversion (m_e = 1, n_0 = 1, d_e = 1)
    m_e = 1.0
    m_i = 25.0
    di_over_de = sqrt(m_i / m_e) # 5.0
    wpe_wce = 1.0 / (di_over_de * va_over_c) # 10 / 3
    omega_ci = 1.0 / (m_i * wpe_wce) # 0.012 omega_pe

    x_lo_di, x_hi_di = -36.0, 44.0
    y_lo_di, y_hi_di = -32.0, 32.0
    R_body_di = 3.2
    R_collar_di = 5.6
    R_mp_init_di = 10.0

    nx = round(Int, (x_hi_di - x_lo_di) / dx_di)
    ny = round(Int, (y_hi_di - y_lo_di) / dx_di)
    x_lo_de, x_hi_de = x_lo_di * di_over_de, x_hi_di * di_over_de
    y_lo_de, y_hi_de = y_lo_di * di_over_de, y_hi_di * di_over_de
    R_body_de = R_body_di * di_over_de
    R_collar_de = R_collar_di * di_over_de
    R_mp_init_de = R_mp_init_di * di_over_de

    B_imf = 1.0
    B_imf_vec = (0.0, imf_sign * B_imf, 0.0)
    u_sw = 3.5 * va_over_c # 0.21 c
    E_va_mag = va_over_c * B_imf
    E_sw_mag = u_sw * B_imf
    E_sw_vec = (0.0, 0.0, -imf_sign * u_sw * B_imf)

    # Thermal speeds v_T = sqrt(T / m) in c units:
    # beta_i = 0.25 => v_th,i = sqrt(beta_i / 2) * v_A
    # beta_e = 0.75 => v_th,e = sqrt(beta_e * m_i / (2 * m_e)) * v_A
    beta_i = 0.25
    beta_e = 0.75
    vth_i = sqrt(0.5 * beta_i) * va_over_c
    vth_e = sqrt(0.5 * beta_e * (m_i / m_e)) * va_over_c

    # Mixed-order isotropic shifted Hermite bases:
    # - Electrons (N_H = 4, u_shift_e = 0.10 c, alpha_e = 0.44 c): subluminal streaming
    #   (|lambda_e| < c, keeping dt = 0.167) and wide L^2 envelope for shocked electrons.
    # - Ions (N_H = 6, u_shift_i = 0.12 c, alpha_i = 0.18 c): higher velocity resolution
    #   for cold supersonic solar-wind inflow and heated magnetosheath ions.
    # Both use LocalMaxwellianCollisions to preserve shifted/heated Maxwellians and n, V, P.
    α_e = max(sqrt(2.0) * vth_e, alpha_e_val)
    α_i = max(sqrt(2.0) * vth_i, alpha_i_val)
    mode_set_e = TotalDegreeModes(H_order_e)
    mode_set_i = TotalDegreeModes(H_order_i)
    coll_lm = LocalMaxwellianCollisions(hyper_nu; power = 2, min_mode = 3)
    sp_e = HermiteSpecies(
        :e; q = -1.0, m = m_e, mode_set = mode_set_e,
        u = (u_shift_e, 0.0, 0.0),
        alpha = (α_e, α_e, α_e), collisions = coll_lm,
    )
    sp_i = HermiteSpecies(
        :i; q = 1.0, m = m_i, mode_set = mode_set_i,
        u = (u_shift_i, 0.0, 0.0),
        alpha = (α_i, α_i, α_i), collisions = coll_lm,
    )

    c_in_e = _build_inflow_hermite_vector(sp_e, 1.0, u_sw, 0.0, 0.0, vth_e, vth_e, vth_e)
    c_in_i = _build_inflow_hermite_vector(sp_i, 1.0, u_sw, 0.0, 0.0, vth_i, vth_i, vth_i)

    bc_cfg = BoundaryConfig{2}(
        ;
        x_lo = FaceBoundary(:inflow; E_ext = E_sw_vec, B_ext = B_imf_vec, shield_B0 = true, C_in = [c_in_e, c_in_i]),
        x_hi = FaceBoundary(:outflow),
        y_lo = FaceBoundary(:absorbing; E_ext = E_sw_vec, B_ext = B_imf_vec, shield_B0 = true),
        y_hi = FaceBoundary(:absorbing; E_ext = E_sw_vec, B_ext = B_imf_vec, shield_B0 = true),
    )

    n_reservoir = 0.35
    tau_collar_omega = 0.25 / omega_ci
    c_collar_e = _build_inflow_hermite_vector(sp_e, n_reservoir, 0.0, 0.0, 0.0, sqrt(0.5) * vth_e, sqrt(0.5) * vth_e, sqrt(0.5) * vth_e)
    c_collar_i = _build_inflow_hermite_vector(sp_i, n_reservoir, 0.0, 0.0, 0.0, sqrt(0.5) * vth_i, sqrt(0.5) * vth_i, sqrt(0.5) * vth_i)
    body = BodyConfig(
        ;
        center = (0.0, 0.0, 0.0),
        R_body = R_body_de,
        R_collar = R_collar_de,
        tau_core = 1.0e-12,
        tau_collar_species = [tau_collar_omega, tau_collar_omega],
        c0_collar = [n_reservoir / α_e^3, n_reservoir / α_i^3],
        C_collar = [c_collar_e, c_collar_i],
        sigma_par_collar = 1.0,
        filter_strength = P_order >= 2 ? filter_strength : 0.0,
        filter_strength_fields = P_order >= 2 ? filter_strength_fields : 0.0,
        n_floor = n_floor,
    )

    grid = HermiteGrid{2}(
        (nx, ny), ((x_lo_de, x_hi_de), (y_lo_de, y_hi_de));
        P = P_order, is_periodic = (false, false), max_grid_size = 64,
    )
    sim = HermiteSimulation(
        grid;
        species = [sp_e, sp_i],
        wpe_wce = wpe_wce,
        cfl = cfl,
        stepper = stepper,
        maxwell_flux = :upwind,
        bc_type = :outflow,
        bc_config = bc_cfg,
        body = body,
        glm_ch = glm_ch,
        glm_cr = 0.18,
        glm_ce = glm_ce,
        glm_ce_cr = 0.18,
    )

    m_dip_de = 400.0 * (di_over_de^2) * B_imf
    r_soft2 = (0.5 * R_body_de)^2
    b0x_fn(x, y, z) = -2.0 * m_dip_de * x * y / max(x * x + y * y, r_soft2)^2
    b0y_fn(x, y, z) = m_dip_de * (x * x - y * y) / max(x * x + y * y, r_soft2)^2
    init_background_B!(sim.fields, sim.grid, sim.basis_f64; Bx = b0x_fn, By = b0y_fn, Bz = 0.0)

    r1_de = 6.5 * di_over_de
    r2_de = 17.5 * di_over_de
    bx1_fn(x, y, z) = _shielded_delta_B_2d(x, y, m_dip_de, B_imf_vec, r1_de, r2_de)[1]
    by1_fn(x, y, z) = _shielded_delta_B_2d(x, y, m_dip_de, B_imf_vec, r1_de, r2_de)[2]

    tanh_width_de = 1.5 * di_over_de
    f_tap(x, y) = 0.5 * (1.0 + tanh((hypot(x, y) - R_mp_init_de) / tanh_width_de))
    n_init_fn(x, y, z) = n_reservoir + (1.0 - n_reservoir) * f_tap(x, y)
    vx_init_fn(x, y, z) = u_sw * f_tap(x, y)
    ez_init_fn(x, y, z) = -vx_init_fn(x, y, z) * (b0y_fn(x, y, z) + by1_fn(x, y, z))

    init_fields!(sim; Ex = 0.0, Ey = 0.0, Ez = ez_init_fn, Bx = bx1_fn, By = by1_fn, Bz = 0.0)

    init_maxwellian!(sim, 1; density = n_init_fn, Vx = vx_init_fn, Vy = 0.0, Vz = 0.0, vTx = vth_e, vTy = vth_e, vTz = vth_e)
    init_maxwellian!(sim, 2; density = n_init_fn, Vx = vx_init_fn, Vy = 0.0, Vz = 0.0, vTx = vth_i, vTy = vth_i, vTz = vth_i)
    apply_body_post_step!(sim, body, 1.0)
    fill_em_ghosts!(sim.fields, sim.grid; bc_type = sim.bc_type, bc_config = sim.bc_config, glm_B = true, glm_E = sim.glm_ce > 0.0)

    sim.dt = min(compute_cfl_dt(sim; include_plasma_stiffness = false), 0.35)
    t_end_omega = t_end_di / omega_ci
    xr_di = [x_lo_di + (i + 0.5) * dx_di for i in 0:(nx - 1)]
    yr_di = [y_lo_di + (j + 0.5) * dx_di for j in 0:(ny - 1)]

    csv_path = joinpath(out_dir, "timeseries_hermite_strang_imex.csv")
    snap_path = joinpath(out_dir, "snapshot_hermite_strang_imex.bin")
    io_csv = open(csv_path, "w")
    println(io_csv, "step,t,dt,max_ni_norm,rms_Epar_shell,max_Epar_shell,x_bs,x_mp,rms_rhoq_shell,E_tot,divB_l2,wall_s")

    @printf(
        "=== Hermite 2D Magnetosphere: %dx%d (dx=%.2f d_i = %.2f d_e), P=%d, N_He=%d (modes=%d), N_Hi=%d (modes=%d), dt0=%.4f wpe^-1 (%.5f Wci^-1) ===\n",
        nx, ny, dx_di, dx_di * di_over_de, P_order,
        H_order_e, sp_e.mode_table.n_modes, H_order_i, sp_i.mode_table.n_modes,
        sim.dt, sim.dt * omega_ci,
    )
    flush(stdout)

    next_diag_di = diag_every_t
    t_wall0 = time()
    last_ext = nothing

    function _record(wall_s::Float64)
        ext = _extract_cell_fields(sim, xr_di, yr_di, R_body_di, R_collar_di, B_imf, E_va_mag, E_sw_mag, imf_sign)
        last_ext = ext
        gd = compute_diagnostics(sim)
        t_di = sim.t * omega_ci
        dt_di = sim.dt * omega_ci
        @printf(
            io_csv, "%d,%.6f,%.6e,%.8e,%.8e,%.8e,%.4f,%.4f,%.8e,%.8e,%.8e,%.4f\n",
            sim.step, t_di, dt_di, ext.max_ni_norm, ext.rms_Epar_shell, ext.max_Epar_shell,
            ext.x_bs, ext.x_mp, ext.rms_rhoq_shell, gd.total_energy, gd.divB_l2, wall_s,
        )
        flush(io_csv)
        @printf(
            "  step=%4d  t=%.4f Wci^-1  dt=%.5f  max_ni=%.3f  rms_Ep=%.3e  rms_rhoq=%.3e  x_bs=%.2f  x_mp=%.2f  wall=%.1fs\n",
            sim.step, t_di, dt_di, ext.max_ni_norm, ext.rms_Epar_shell, ext.rms_rhoq_shell, ext.x_bs, ext.x_mp, wall_s,
        )
        flush(stdout)
        return ext
    end

    _record(0.0)
    try
        while sim.t < t_end_omega - 1.0e-12
            if max_steps > 0 && sim.step >= max_steps
                break
            end
            dt_step = min(compute_cfl_dt(sim; include_plasma_stiffness = false), 0.35, t_end_omega - sim.t)
            step!(sim; dt = dt_step)
            _apply_outflow_sponge!(sim, dt_step, x_lo_de, x_hi_de, dx_di * di_over_de, E_sw_vec[3])
            ex_max = AMReX.norm0(sim.fields.Ex, Int32(0), Int32(0))
            if !isfinite(ex_max) || ex_max > 1.0e4
                @printf("[hermite] ABORTED at step=%d (t=%.4f Wci^-1): Ex norm0=%.3e\n", sim.step, sim.t * omega_ci, ex_max)
                break
            end
            t_di = sim.t * omega_ci
            if t_di >= next_diag_di - 1.0e-12 || sim.t >= t_end_omega - 1.0e-12 || (max_steps > 0 && sim.step == max_steps)
                ext = _record(time() - t_wall0)
                if !isfinite(ext.max_ni_norm) || ext.max_ni_norm > 1.0e4 || !isfinite(ext.rms_Epar_shell)
                    @printf("[hermite] ABORTED at step=%d (t=%.4f Wci^-1): max_ni=%.3e rms_Ep=%.3e\n", sim.step, t_di, ext.max_ni_norm, ext.rms_Epar_shell)
                    break
                end
                while next_diag_di <= t_di + 1.0e-12
                    next_diag_di += diag_every_t
                end
            end
        end
        last_ext === nothing && (last_ext = _extract_cell_fields(sim, xr_di, yr_di, R_body_di, R_collar_di, B_imf, E_va_mag, E_sw_mag, imf_sign))
        _write_magnetosphere_snapshot_bin(
            snap_path, xr_di, yr_di,
            last_ext.ni_norm, last_ext.ne_norm, last_ext.rhoq_norm, last_ext.epar_norm,
            last_ext.bx, last_ext.by, last_ext.bz, last_ext.ex, last_ext.ey, last_ext.ez,
            R_body_di, R_collar_di,
        )
        @printf("Saved snapshot: %s\n", snap_path)
    finally
        close(io_csv)
    end
    return snap_path, csv_path
end

function main()
    AMReX.amrex_init(false)
    try
        return run_scaled_magnetosphere_hermite()
    finally
        AMReX.amrex_finalize()
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
