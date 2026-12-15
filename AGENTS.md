See [README.md](./README.md) for the package overview, [docs/src/api.md](./docs/src/api.md) for the public API, [docs/src/mathematical_formulation.md](./docs/src/mathematical_formulation.md) for the AW Hermite–GLL DG formulation, and [docs/src/hermite_and_collisions.md](./docs/src/hermite_and_collisions.md) for Hermite operators and artificial collisions.

# Code, invariants, and commits
- Format Julia code with [Runic.jl](https://github.com/fredrikekre/Runic.jl) (92-char limit; checked by [`.github/workflows/CI.yml`](./.github/workflows/CI.yml)).
- Avoid `Any` in function signatures, use an explicit `;` before keyword arguments in calls, and prefer explicit imports (`using Pkg: sym`) in `src/`.
- Spatial discretization is strictly nodal GLL DG (delegated to `LingXiaoBase`), never Fourier/spectral. Preserve mass, momentum, and energy conservation under `KoshkarovCubicCollisions` / `HyperCollisions` (vanishing for modes ζ ≤ 2) and `:central` Maxwell fluxes ([test/test_conservation.jl](./test/test_conservation.jl)).
- Keep `HermiteSimulation` basis/geometry fields concrete and hot-path Vlasov/Maxwell/RK kernels type-stable and free of `Core.Box` allocations; wrap AMReX sessions cleanly with `AMReX.amrex_init`, `GC.gc()`, and `AMReX.amrex_finalize()`.
- Document every exported symbol and keep [docs/src/api.md](./docs/src/api.md) and [src/precompile.jl](./src/precompile.jl) in sync with API changes.
- Commit titles follow `<type>(scope): brief summary` (e.g., `feat:`, `fix:`, `perf:`, `refactor:`, `docs:`); link external issues/PRs as `owner/repo#123`.
- Respect manual user edits to code you wrote; explain concerns and ask before reintroducing modified or deleted code.

# Dependencies and environments
- Never edit `Manifest.toml` manually. Manage dependencies with `Pkg.add` and `Pkg.rm`; edit [Project.toml](./Project.toml) directly only for `[compat]` (keep `run_hygiene_checks` passing; minimum supported Julia version is `1.13`).
- [docs/Project.toml](./docs/Project.toml) wires the root package via `[sources]`. Keep test-only packages (`LingXiaoTest`, `Test`, `Printf`) in `[extras]`/`[targets]`.

# Testing and docs
- Full single-rank test suite (hygiene, basis/Hermite, conservation, convergence, Whistler, and I/O): `julia --project=. -e 'using Pkg; Pkg.test()'`
- 2-rank MPI parity suite ([test/test_mpi_parity.jl](./test/test_mpi_parity.jl), matching [`.github/workflows/mpi.yml`](./.github/workflows/mpi.yml)):
  `julia --project=. -e 'using AMReX; mpi = getfield(AMReX.jlamrex_jll, Symbol(AMReX.jlamrex_jll.MPIPreferences.binary)); run(`$(mpi.mpiexec()) -n 2 env -u LD_LIBRARY_PATH $(Base.julia_cmd()) --project=. test/test_mpi_parity.jl`)'`
- Docs build (`BUILD_VITEPRESS` defaults to `false` in [docs/make.jl](./docs/make.jl)): `julia --project=docs docs/make.jl` (and `julia --project=docs docs/generate_figures.jl` to regenerate figures).
