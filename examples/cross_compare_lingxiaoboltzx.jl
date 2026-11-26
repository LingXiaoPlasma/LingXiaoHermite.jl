# ==============================================================================
# Cross-Comparison Benchmark: LingXiaoHermite.jl vs LingXiaoBoltzX.jl
# ==============================================================================
# Runs identical physical initial conditions in both packages (in isolated
# `--project` Julia subprocesses so there are no dependency or symbol conflicts)
# and prints a side-by-side accuracy, conservation, and runtime comparison for:
#   1. Velocity-Space Gyration (t = 2π)
#   2. Collisionless Kinetic Landau Damping (k = 0.5, α = 0.05, t = 10.0)
#   3. Counter-Streaming Two-Stream Instability (k = 0.5, v0 = 1.3, t = 13.8)

using Printf

const HERMITE_ROOT = abspath(joinpath(@__DIR__, ".."))
const LINGXIAO_ROOT = abspath(joinpath(@__DIR__, "..", "..", "LingXiaoBoltzX.jl"))

function _run_worker(project_dir::String, code::String)
    cmd = `$(Base.julia_cmd()) --project=$project_dir -e $code`
    out = read(cmd, String)
    results = Dict{String, String}()
    for line in split(out, '\n')
        if startswith(line, "RESULT|")
            parts = split(line, '|')
            if length(parts) >= 3
                results[parts[2]] = parts[3]
            end
        end
    end
    return results
end

const HERMITE_CODE = """
using AMReX, LingXiaoHermite, Printf
AMReX.amrex_init(false)
try
    # 1. Velocity Rotation
    include(joinpath($(repr(HERMITE_ROOT)), "examples", "demo_velocity_rotation.jl"))
    # Warmup
    _ = run_demo_velocity_rotation(; t_end = 0.02)
    t_rot = @elapsed res_rot = run_demo_velocity_rotation(; t_end = 2π, Nv = (14, 14, 0), P = 2, dt = 0.01)
    u_err = hypot(res_rot.ux_final - res_rot.u0, res_rot.uy_final)
    println("RESULT|rot_u_err|\$(u_err)")
    println("RESULT|rot_time|\$(t_rot)")

    # 2. Landau Damping
    include(joinpath($(repr(HERMITE_ROOT)), "examples", "demo_landau_damping.jl"))
    _ = run_demo_landau_damping(; t_end = 0.05)
    t_ld = @elapsed res_ld = run_demo_landau_damping(; t_end = 10.0, Nx = 16, Nvx = 32, P = 4, nu = 0.5)
    # Find local peaks of |Ex| to measure damping rate γ_L and frequency ω_r
    ts = res_ld.times; eh = res_ld.E_history
    peaks = Int[]
    for i in 2:(length(eh) - 1)
        if eh[i] > eh[i - 1] && eh[i] >= eh[i + 1] && ts[i] > 1.0 && ts[i] < 9.5
            push!(peaks, i)
        end
    end
    gamma_ld = length(peaks) >= 2 ? (log(eh[peaks[end]]) - log(eh[peaks[1]])) / (ts[peaks[end]] - ts[peaks[1]]) : NaN
    omega_ld = length(peaks) >= 2 ? π * (length(peaks) - 1) / (ts[peaks[end]] - ts[peaks[1]]) : NaN
    println("RESULT|ld_gamma|\$(gamma_ld)")
    println("RESULT|ld_omega|\$(omega_ld)")
    println("RESULT|ld_e0|\$(eh[1])")
    println("RESULT|ld_eend|\$(eh[end])")
    println("RESULT|ld_time|\$(t_ld)")

    # 3. Two-Stream Instability
    include(joinpath($(repr(HERMITE_ROOT)), "examples", "demo_two_stream.jl"))
    _ = run_demo_two_stream(; t_end = 0.05)
    t_ts = @elapsed res_ts = run_demo_two_stream(; t_end = 13.8, Nx = 20, Nvx = 36, P = 4, nu = 1.0)
    idx_max = argmax(res_ts.WE_history)
    println("RESULT|ts_we_max|\$(res_ts.WE_history[idx_max])")
    println("RESULT|ts_t_sat|\$(res_ts.times[idx_max])")
    println("RESULT|ts_time|\$(t_ts)")
finally
    AMReX.amrex_finalize()
end
"""

const LINGXIAO_CODE = """
using AMReX, LingXiaoBoltzX, Printf
AMReX.amrex_init(false)
try
    # 1. Velocity Rotation
    include(joinpath($(repr(LINGXIAO_ROOT)), "examples", "demo_velocity_rotation.jl"))
    _ = run_demo_velocity_rotation(; t_end = 0.02)
    t_rot = @elapsed res_rot = run_demo_velocity_rotation(; t_end = 2π)
    d_rot = compute_diagnostics(res_rot.sim)
    ux_f = d_rot.momentum[1] / d_rot.mass
    uy_f = d_rot.momentum[2] / d_rot.mass
    u_err = hypot(ux_f - res_rot.u0, uy_f)
    println("RESULT|rot_u_err|\$(u_err)")
    println("RESULT|rot_time|\$(t_rot)")

    # 2. Landau Damping
    include(joinpath($(repr(LINGXIAO_ROOT)), "examples", "demo_landau_damping.jl"))
    _ = run_demo_landau_damping(; t_end = 0.05)
    t_ld = @elapsed res_ld = run_demo_landau_damping(; t_end = 10.0)
    ts = res_ld.times; eh = res_ld.E_history
    peaks = Int[]
    for i in 2:(length(eh) - 1)
        if eh[i] > eh[i - 1] && eh[i] >= eh[i + 1] && ts[i] > 1.0 && ts[i] < 9.5
            push!(peaks, i)
        end
    end
    gamma_ld = length(peaks) >= 2 ? (log(eh[peaks[end]]) - log(eh[peaks[1]])) / (ts[peaks[end]] - ts[peaks[1]]) : NaN
    omega_ld = length(peaks) >= 2 ? π * (length(peaks) - 1) / (ts[peaks[end]] - ts[peaks[1]]) : NaN
    println("RESULT|ld_gamma|\$(gamma_ld)")
    println("RESULT|ld_omega|\$(omega_ld)")
    println("RESULT|ld_e0|\$(eh[1])")
    println("RESULT|ld_eend|\$(eh[end])")
    println("RESULT|ld_time|\$(t_ld)")

    # 3. Two-Stream Instability
    include(joinpath($(repr(LINGXIAO_ROOT)), "examples", "demo_two_stream.jl"))
    _ = run_demo_two_stream(; t_end = 0.05)
    t_ts = @elapsed res_ts = run_demo_two_stream(; t_end = 13.8)
    idx_max = argmax(res_ts.WE_history)
    println("RESULT|ts_we_max|\$(res_ts.WE_history[idx_max])")
    println("RESULT|ts_t_sat|\$(res_ts.times[idx_max])")
    println("RESULT|ts_time|\$(t_ts)")
finally
    AMReX.amrex_finalize()
end
"""

function main()
    println("Running LingXiaoHermite.jl benchmarks...")
    h = _run_worker(HERMITE_ROOT, HERMITE_CODE)
    println("Running LingXiaoBoltzX.jl benchmarks...")
    l = _run_worker(LINGXIAO_ROOT, LINGXIAO_CODE)

    f(d, k) = parse(Float64, get(d, k, "NaN"))

    println()
    println("==========================================================================")
    println(" Cross-Comparison: LingXiaoHermite.jl (AW Hermite) vs LingXiaoBoltzX.jl (Grid DG)")
    println("==========================================================================")
    @printf("%-28s | %-18s | %-18s | %s\n", "Metric", "LingXiaoHermite.jl", "LingXiaoBoltzX.jl", "Reference")
    println("-----------------------------|--------------------|--------------------|-----------")
    @printf("%-28s | %18.3e | %18.3e | %s\n", "Gyration |u(2π) - u0|", f(h, "rot_u_err"), f(l, "rot_u_err"), "0")
    @printf("%-28s | %16.3f s | %16.3f s | %s\n", "Gyration wall time", f(h, "rot_time"), f(l, "rot_time"), "-")
    @printf("%-28s | %18.4f | %18.4f | %s\n", "Landau damping γ_L", f(h, "ld_gamma"), f(l, "ld_gamma"), "-0.1533")
    @printf("%-28s | %18.4f | %18.4f | %s\n", "Landau frequency ω_r", f(h, "ld_omega"), f(l, "ld_omega"), "1.4156")
    @printf("%-28s | %16.3f s | %16.3f s | %s\n", "Landau wall time", f(h, "ld_time"), f(l, "ld_time"), "-")
    @printf("%-28s | %18.4f | %18.4f | %s\n", "Two-stream max W_E", f(h, "ts_we_max"), f(l, "ts_we_max"), "~1.5")
    @printf("%-28s | %18.2f | %18.2f | %s\n", "Two-stream t_sat", f(h, "ts_t_sat"), f(l, "ts_t_sat"), "~11-13")
    @printf("%-28s | %16.3f s | %16.3f s | %s\n", "Two-stream wall time", f(h, "ts_time"), f(l, "ts_time"), "-")
    return println("==========================================================================")
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
