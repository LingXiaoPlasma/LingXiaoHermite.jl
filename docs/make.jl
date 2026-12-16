using Documenter
using DocumenterVitepress
using AMReX
using LingXiaoHermite

!AMReX.amrex_initialized() && AMReX.amrex_init(false)

DocMeta.setdocmeta!(LingXiaoHermite, :DocTestSetup, :(using AMReX, LingXiaoHermite); recursive = true)

try
    has_git = isdir(joinpath(@__DIR__, "..", ".git"))
    makedocs(;
        modules = [LingXiaoHermite],
        authors = "Hongyang Zhou <hyzhou@umich.edu> and contributors",
        repo = has_git ? Remotes.GitHub("LingXiaoPlasma", "LingXiaoHermite.jl") : "",
        remotes = has_git ? nothing : nothing,
        sitename = "LingXiaoHermite.jl",
        format = DocumenterVitepress.MarkdownVitepress(
            repo = "github.com/LingXiaoPlasma/LingXiaoHermite.jl",
            devbranch = "main",
            devurl = "dev",
            build_vitepress = get(ENV, "BUILD_VITEPRESS", "false") == "true",
        ),
        pages = [
            "Home" => "index.md",
            "User Guide" => [
                "Getting Started" => "getting_started.md",
                "Mathematical Formulation & AMReX Architecture" => "mathematical_formulation.md",
                "AW Hermite Basis & Artificial Collisions" => "hermite_and_collisions.md",
                "Time Integration, MPI & I/O" => "time_integration_and_mpi.md",
            ],
            "Benchmarks & Cross-Comparison" => [
                "Runnable Demos & Koshkarov Benchmarks" => "demos.md",
                "Cross-Comparison with LingXiaoBoltzX.jl" => "cross_comparison.md",
            ],
            "API Reference" => "api.md",
        ],
        warnonly = [:missing_docs, :cross_references],
    )

    DocumenterVitepress.deploydocs(;
        repo = "github.com/LingXiaoPlasma/LingXiaoHermite.jl",
        target = joinpath(@__DIR__, "build"),
        branch = "gh-pages",
        devbranch = "main",
        push_preview = true,
    )
finally
    GC.gc()
    if AMReX.amrex_initialized()
        AMReX.amrex_finalize()
    end
end
