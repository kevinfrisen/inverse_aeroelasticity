include(joinpath(@__DIR__, "..", "..", "..", "src", "output", "gp_export.jl"))

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 2 || error(
        "Usage: julia --project=. experiments/expected_convergence/analysis/export_saved_gp.jl " *
        "FINAL_GP.bin OUTPUT_DIRECTORY",
    )
    export_saved_gp(ARGS[1], ARGS[2])
end
