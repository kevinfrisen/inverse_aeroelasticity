module DeformationAndFlow

using InverseAeroelasticity
using Dates, LinearAlgebra, Random, Serialization, SHA, TOML
import Ferrite

const PROJECT_DIRECTORY = normpath(pkgdir(InverseAeroelasticity))
include(joinpath(PROJECT_DIRECTORY, "src", "output", "study_storage.jl"))
include(joinpath(@__DIR__, "..", "shared", "forward_model.jl"))

const IA = InverseAeroelasticity
const CASE1 = IA.BayesianOptimizationCase1

include("src/cli.jl")
include("src/fields.jl")
include("src/export.jl")

function solve_and_export(config)
    (; settings, material, samples, seed) = config
    directory = settings.output_directory
    solver = init_candidate_solver(settings, material, joinpath(directory, "ordering"))
    try
        result = solve_aeroelasticity!(solver, material;
            solver_options(settings)..., return_joint_posterior = true)
        result.finite && result.joint_mean_converged ||
            error("Joint solve failed to converge to a finite solution: $(result.convergence)")
        points = CASE1.observation_point_grid(settings.observation_elements)
        H = CASE1.deformation_observation_operator(solver, points)
        w = structural_observation_marginals(solver, result.posterior, H)
        isapprox(w.mean, H * result.structural_w; rtol = 1e-12, atol = 1e-14) ||
            error("Projected posterior mean differs from the solved deformation.")
        println("Evaluating $samples joint posterior samples for velocity and pressure.")
        flow = flow_statistics(solver, result, H, samples, seed)
        grid = solver.discretization.aerodynamic.grid
        write_fields(directory, grid, result.time_values, points, w, flow)
        write_metadata(config, result)
        println("Fields saved in $directory")
        return (; directory, times = result.time_values, points, deformation = w, flow)
    finally
        close_aeroelastic_solver!(solver)
    end
end

function run_experiment(config)
    directory = config.settings.output_directory
    previous = BLAS.get_num_threads()
    try
        BLAS.set_num_threads(config.settings.blas_threads)
        return with_directory_lock(joinpath(directory, ".export.lock"); timeout = 0) do
            any(file -> ispath(joinpath(directory, file)), OUTPUT_FILES) &&
                error("Results already exist in $directory. Select a new --output directory.")
            solve_and_export(config)
        end
    finally
        BLAS.set_num_threads(previous)
    end
end

end

if abspath(PROGRAM_FILE) == @__FILE__
    DeformationAndFlow.main()
end
