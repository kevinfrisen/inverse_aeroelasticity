module ExpectedConvergence

using InverseAeroelasticity
using Random, SHA, Serialization, Dates, LinearAlgebra, Distributed, QuasiMonteCarlo, TOML

const PROJECT_DIRECTORY = normpath(pkgdir(InverseAeroelasticity))
const RESULTS_DIRECTORY = joinpath(PROJECT_DIRECTORY, "results", "expected_convergence")
const SHARED_DIRECTORY = joinpath(PROJECT_DIRECTORY, "experiments", "shared")
const OUTPUT_SOURCE_DIRECTORY = joinpath(PROJECT_DIRECTORY, "src", "output")
const CASE1 = InverseAeroelasticity.BayesianOptimizationCase1
const CASE2 = InverseAeroelasticity.BayesianOptimizationCase2

include(joinpath(SHARED_DIRECTORY, "forward_model.jl"))
include(joinpath(OUTPUT_SOURCE_DIRECTORY, "study_storage.jl"))
include(joinpath(OUTPUT_SOURCE_DIRECTORY, "study_results.jl"))
include(joinpath(OUTPUT_SOURCE_DIRECTORY, "gp_export.jl"))

include("configuration.jl")
include("provenance.jl")
include("seeds.jl")
include("reference.jl")
include("runner.jl")
include("cli.jl")
include("study.jl")

export run_experiment, experiment_settings, experiment_seeds, initial_design

end
