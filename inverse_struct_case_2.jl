using LinearAlgebra
using Random
using SparseArrays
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

if !isdefined(@__MODULE__, :GradientRBFKernel)
    include(joinpath(INVERSE_STRUCT_SRC, "bo", "kernel.jl"))
end

if !isdefined(@__MODULE__, :trajectory_distance)
    include(joinpath(INVERSE_STRUCT_SRC, "bo", "objective.jl"))
end

if !isdefined(@__MODULE__, :BOPosteriorPlots) ||
   !isdefined(BOPosteriorPlots, :BO_POSTERIOR_PLOTS_API_VERSION) ||
   BOPosteriorPlots.BO_POSTERIOR_PLOTS_API_VERSION < v"0.7.0"
    include(
        joinpath(
            @__DIR__,
            "src",
            "visualization",
            "bo_posterior_plots.jl",
        ),
    )
end

include(joinpath(INVERSE_STRUCT_SRC, "case2", "bo_defaults.jl"))
include(joinpath(INVERSE_STRUCT_SRC, "bo", "regulations.jl"))
include(joinpath(INVERSE_STRUCT_SRC, "bo", "shared.jl"))
include(joinpath(INVERSE_STRUCT_SRC, "case2", "bo_case.jl"))

"""
Run the full case-2 experiment used when this file is started as a script.

Keeping the executable experiment behind this function makes the definitions
safe to `include` from tests and from other Julia scripts.
"""

function main(seed=0000)
    # Plate for sampling
    plate = PlateDiscretization(2.0, 1.0; elements=(12, 8))
    richardson_coarse_plate = coarse_plate_for_richardson(plate)
    # A more accurate plate for reference
    reference_plate = PlateDiscretization(
        2.0,
        1.0;
        elements=(100, 50),
    )

    rng = MersenneTwister(seed)
    NLopt.srand(seed)

    dt = 0.01
    n_steps = 10
    reference_parameters = REFERENCE_PARAMETERS

    # Use the same Richardson precision calibration as
    # inverse_struct/examples/generate_dynamic_struct_viz_data.jl.
    # The resulting fieldwise scales remain fixed for the complete BO run.
    precision_calibration = solve_struct_mean_problem(
        reference_parameters,
        plate,
        dt,
        n_steps,
    )
    precision_scales = richardson_precision_scales(
        reference_parameters,
        precision_calibration,
        richardson_coarse_plate,
        dt,
        n_steps,
    ).precision

    u_ref = observed_reference_solution(
        reference_plate,
        plate,
        dt,
        n_steps,
    )
    observation_dofs = nodal_field_dofs(plate.dh, :w)
    length(observation_dofs) == size(u_ref, 1) ||
        throw(DimensionMismatch(
            "Observation DOFs and reference observations do not match.",
        ))
    distance_samples = 10
    block_size = spatial_state_dimension(precision_calibration.model)
    objective = define_objective(
        u_ref,
        plate,
        dt,
        n_steps,
        distance_samples,
        observation_dofs,
        block_size,
        precision_scales,
        rng,
    )

    bo = run_bayesian_optimization(
        objective;
        n_initial=50,
        n_iter=100,
        exploration_weight=0.0,
        maxeval=1_000,
        prior_regularization_weight=3.0e-3,
    )

    surrogate_model = bo.gp
    pred_min = find_predicted_minimum(
        surrogate_model,
        length(lowerBounds);
        maxeval=5_000,
    )

    println("Predicted minimum x: ", pred_min.x_pred_min)
    println("Predicted minimum y: ", pred_min.y_pred_min)
    println("Predicted minimum return: ", pred_min.global_ret)
    pred_eval = real_obj(
        pred_min.x_pred_min,
        u_ref,
        plate,
        dt,
        n_steps,
    )
    println("pred eval = ", pred_eval)
    println()

    best_eval = real_obj(
        bo.x_best,
        u_ref,
        plate,
        dt,
        n_steps,
    )
    println("best eval = ", best_eval)

    true_F_ref = real_obj(
        reference_parameters,
        u_ref,
        plate,
        dt,
        n_steps,
    )
    println("true F(ϑ_ref) = $true_F_ref")
    println("Difference = $(abs(true_F_ref - best_eval))")

    final_html_paths = write_final_case2_posterior_html(
        bo,
        pred_min,
    )
    println(
        "Wrote final posterior HTML files to: ",
        abspath(dirname(first(final_html_paths))),
    )

end

#main()
