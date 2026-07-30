using LinearAlgebra
using Random
using Statistics
using QuasiMonteCarlo
using Optim
using ForwardDiff
using SpecialFunctions: erfc, erfcx

import NLopt

const INVERSE_STRUCT_SRC = joinpath(
    @__DIR__,
    "src",
)

if !isdefined(@__MODULE__, :StructuralSPDEModel)
    include(joinpath(INVERSE_STRUCT_SRC, "spde", "spde.jl"))
end

if !isdefined(@__MODULE__, :trajectory_distance)
    include(joinpath(INVERSE_STRUCT_SRC, "bo", "objective.jl"))
end

if !isdefined(@__MODULE__, :GradientRBFKernel)
    include(joinpath(INVERSE_STRUCT_SRC, "bo", "kernel.jl"))
end

if !isdefined(@__MODULE__, :BOPosteriorPlots) ||
   !isdefined(BOPosteriorPlots, :BO_POSTERIOR_PLOTS_API_VERSION) ||
   BOPosteriorPlots.BO_POSTERIOR_PLOTS_API_VERSION < v"0.7.0"
    include(joinpath(@__DIR__, "src", "visualization", "bo_posterior_plots.jl"))
end

include(joinpath(INVERSE_STRUCT_SRC, "case1", "defaults.jl"))
include(joinpath(INVERSE_STRUCT_SRC, "bo", "shared.jl"))
include(joinpath(INVERSE_STRUCT_SRC, "case1", "case1.jl"))

function main(seed=0000)
    Random.seed!(seed)
    NLopt.srand(seed)
    Δt = 0.01
    n_steps = 10

    plate = PlateDiscretization(2.0, 1.0; elements=(12, 8))
    reference_plate = PlateDiscretization(2.0, 1.0; elements=(100, 50))

    u_ref = observed_reference_solution(
        reference_plate,
        plate,
        Δt,
        n_steps,
    )
    observation_dofs = nodal_field_dofs(plate.dh, :w)
    length(observation_dofs) == size(u_ref, 1) ||
        throw(DimensionMismatch(
            "Observation DOFs and reference observations do not match.",
        ))
    objective = define_objective(
        u_ref,
        plate,
        Δt,
        n_steps,
        observation_dofs,
    )

    bo = run_bayesian_optimization(
        objective;
        n_initial=50,
        n_iter=100,
        exploration_weight=0.0,
        prior_regularization_weight=3.0e-3,
        maxeval=10_000,
        noise=FUNCTION_NOISE_VARIANCE,
    )
    predicted_minimum = find_predicted_minimum(
        bo.gp,
        length(lowerBounds);
        maxeval=10_000,
        prior_regularization_weight=bo.prior_regularization_weight,
        x_prior=bo.x_prior,
    )

    predicted_evaluation = objective(
        predicted_minimum.x_pred_min_scaled,
    )
    best_evaluation = objective(bo.x_best_scaled)
    reference_evaluation = objective(
        scale_params(REFERENCE_PARAMETERS),
    )
    print_physical_parameters(
        "Best observed parameters:",
        bo.x_best,
    )
    print_physical_parameters(
        "Predicted minimum parameters:",
        predicted_minimum.x_pred_min,
    )
    println("Best observed distance = ", best_evaluation.value)
    println("Predicted-minimum distance = ", predicted_evaluation.value)
    println("Reference distance = ", reference_evaluation.value)
    println(
        "Distance difference (best-reference) = ",
        abs(best_evaluation.value - reference_evaluation.value),
    )

    html_paths = write_final_case1_posterior_html(
        bo,
        predicted_minimum,
    )
end

# main()
