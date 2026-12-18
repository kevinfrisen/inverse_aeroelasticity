using Ferrite
using LinearAlgebra
using Optim
using QuasiMonteCarlo
using Random
using Serialization
using SparseArrays
using Statistics
using SpecialFunctions: erfc, erfcx

import NLopt
import DifferentiationInterface as DI
import SHA

const INVERSE_AEROELASTICITY_CASE1_ROOT = @__DIR__

include(joinpath(@__DIR__, "src", "case1", "case1.jl"))

export main
export define_deterministic_objective
export deterministic_distance_objective
export deterministic_mean_distance
export prepare_reference_deformation
export run_bayesian_optimization
export trajectory_deformation_distance
export observation_point_grid
export unscale_material_parameters
export scale_material_parameters

"""
    main(; kwargs...)

Run deterministic inverse aeroelasticity (Case 1). Candidate values
use the causal trajectory followed by the joint mean, as in Case 2;
no posterior trajectory is sampled. The dense reference is validated by settings and mesh
SHA-256 before reuse.
The GP trains only on objective values. Its observation-noise variance is fitted
jointly with the kernel hyperparameters; `function_noise_variance` supplies the
starting value. Set `optimize_noise=false` to keep this variance fixed.
"""
function main(;
    seed::Integer = 0,
    candidate_mesh_file::AbstractString = joinpath(
        INVERSE_AEROELASTICITY_CASE1_ROOT,
        "meshes",
        "wind_candidates_medium.msh",
    ),
    reference_mesh_file::AbstractString = joinpath(
        INVERSE_AEROELASTICITY_CASE1_ROOT,
        "meshes",
        "wing_reference.msh",
    ),
    reference_cache_file::AbstractString = _DEFAULT_BO_OUTPUT_PATHS.reference_cache_file,
    rebuild_reference::Bool = false,
    candidate_structure_elements::NTuple{2,Int} = (10, 20),
    reference_structure_elements::NTuple{2,Int} = (20, 40),
    observation_elements::NTuple{2,Int} = candidate_structure_elements,
    n_time_steps::Integer = 10,
    time_step_size::Real = 0.01,
    k_kutta::Real = 100.0,
    solver_regularization::Real = 1.0e-10,
    flow_parameters = (
        attack_deg = 10.0,
        mach_inf = 0.3,
        a_inf = 340.29,
        rho_inf = 1.225,
        gamma = 1.4,
    ),
    matern_prior_parameters = DEFAULT_MATERN_PRIOR_PARAMETERS,
    reference_parameters = REFERENCE_PARAMETERS,
    initial_material_parameters = PRIOR_PARAMETERS,
    prior_parameters = PRIOR_PARAMETERS,
    nonlinear_max_iterations::Integer = 30,
    joint_max_iterations::Integer = 2,
    reference_joint_max_iterations::Integer = 30,
    newton_dec_tol::Real = 1.0e-5,
    mean_change_tol::Real = 1.0e-4,
    joint_factorization_ordering::Symbol = :auto,
    joint_ordering_cache_directory = joinpath(
        INVERSE_AEROELASTICITY_CASE1_ROOT,
        ".aeroelasticity_cache_case1",
    ),
    joint_cholmod_postorder::Union{Nothing,Bool} = nothing,
    n_initial::Integer = 25,
    n_iterations::Integer = 100,
    exploration_weight::Real = 0.0,
    prior_regularization_weight::Real = 3.0e-3,
    hyperparameter_refit_interval::Integer = 10,
    hyperparameter_maxeval::Integer = 100,
    wide_hyperparameter_bounds::Bool = false,
    acquisition_maxeval = nothing,
    acquisition_sobol_points::Integer = 10_000,
    acquisition_starts::Integer = 20,
    acquisition_local_iterations::Integer = acquisition_maxeval === nothing ? 50 :
        max(1, min(300, div(max(acquisition_maxeval, acquisition_starts), acquisition_starts))),
    function_noise_variance::Real = FUNCTION_NOISE_VARIANCE,
    optimize_noise::Bool = true,
    surrogate_minimum_maxeval::Integer = 5_000,
    convergence_csv_path = _DEFAULT_BO_OUTPUT_PATHS.convergence_csv_path,
    checkpoint_file = _DEFAULT_BO_OUTPUT_PATHS.checkpoint_file,
    verbose_solver::Bool = false,
    garbage_collect_on_close::Bool = true,
)
    resolved_candidate_mesh = _resolve_mesh_file(candidate_mesh_file)
    Random.seed!(seed)
    points = observation_point_grid(observation_elements)
    reference = prepare_reference_deformation(
        observation_points = points,
        reference_mesh_file = reference_mesh_file,
        reference_cache_file = reference_cache_file,
        rebuild_reference = rebuild_reference,
        reference_parameters = reference_parameters,
        reference_structure_elements = reference_structure_elements,
        n_time_steps = n_time_steps,
        time_step_size = time_step_size,
        k_kutta = k_kutta,
        solver_regularization = solver_regularization,
        flow_parameters = flow_parameters,
        matern_prior_parameters = matern_prior_parameters,
        nonlinear_max_iterations = nonlinear_max_iterations,
        joint_max_iterations = reference_joint_max_iterations,
        newton_dec_tol = newton_dec_tol,
        mean_change_tol = mean_change_tol,
        joint_factorization_ordering = joint_factorization_ordering,
        joint_ordering_cache_directory = joint_ordering_cache_directory,
        joint_cholmod_postorder = joint_cholmod_postorder,
        verbose = verbose_solver,
    )

    candidate_solver = init_aeroelastic_solver(
        mesh_file = resolved_candidate_mesh,
        structure_elements = candidate_structure_elements,
        n_time_steps = n_time_steps,
        time_step_size = time_step_size,
        k_kutta = k_kutta,
        solver_regularization = solver_regularization,
        flow_parameters = flow_parameters,
        initial_material = material_named_tuple(initial_material_parameters),
        matern_prior_parameters = matern_prior_parameters,
        joint_factorization_ordering = joint_factorization_ordering,
        joint_ordering_cache_directory = joint_ordering_cache_directory,
        joint_cholmod_postorder = joint_cholmod_postorder,
        init_joint = true,
    )
    try
        all(isapprox.(
            reference.time_values,
            candidate_solver.state.time_values;
            rtol = 100 * eps(Float64),
            atol = 100 * eps(Float64),
        )) || error(
            "Reference and candidate time grids do not match.",
        )
        observation_operator = deformation_observation_operator(
            candidate_solver,
            points,
        )
        objective = define_deterministic_objective(
            candidate_solver,
            observation_operator,
            reference.deformation;
            nonlinear_max_iterations = nonlinear_max_iterations,
            joint_max_iterations = joint_max_iterations,
            newton_dec_tol = newton_dec_tol,
            mean_change_tol = mean_change_tol,
            verbose = verbose_solver,
        )
        bo = run_bayesian_optimization(
            objective;
            n_initial = n_initial,
            n_iter = n_iterations,
            exploration_weight = exploration_weight,
            acquisition_sobol_points = acquisition_sobol_points,
            acquisition_starts = acquisition_starts,
            acquisition_local_iterations = acquisition_local_iterations,
            noise = function_noise_variance,
            optimize_noise = optimize_noise,
            hyperparam_maxeval = hyperparameter_maxeval,
            wide_hyperparameter_bounds = wide_hyperparameter_bounds,
            hyperparameter_refit_interval = hyperparameter_refit_interval,
            prior_regularization_weight =
                prior_regularization_weight,
            x_prior = prior_parameters,
            convergence_csv_path = convergence_csv_path,
            checkpoint_file = checkpoint_file,
        )
        predicted_minimum = find_surrogate_minimum(
            bo.gp;
            maxeval = surrogate_minimum_maxeval,
        )
        predicted_distance = deterministic_mean_distance(
            candidate_solver,
            observation_operator,
            reference.deformation,
            predicted_minimum.x_pred_min;
            nonlinear_max_iterations = nonlinear_max_iterations,
            joint_max_iterations = joint_max_iterations,
            newton_dec_tol = newton_dec_tol,
            mean_change_tol = mean_change_tol,
            verbose = verbose_solver,
        )
        best_distance = deterministic_mean_distance(
            candidate_solver,
            observation_operator,
            reference.deformation,
            bo.x_best;
            nonlinear_max_iterations = nonlinear_max_iterations,
            joint_max_iterations = joint_max_iterations,
            newton_dec_tol = newton_dec_tol,
            mean_change_tol = mean_change_tol,
            verbose = verbose_solver,
        )
        reference_parameter_distance = deterministic_mean_distance(
            candidate_solver,
            observation_operator,
            reference.deformation,
            reference_parameters;
            nonlinear_max_iterations = nonlinear_max_iterations,
            joint_max_iterations = joint_max_iterations,
            newton_dec_tol = newton_dec_tol,
            mean_change_tol = mean_change_tol,
            verbose = verbose_solver,
        )
        println("Predicted minimum parameters: ", predicted_minimum.x_pred_min)
        println("Predicted surrogate value: ", predicted_minimum.y_pred_min)
        println("Predicted-parameter mean distance: ", predicted_distance)
        println("Best-observed mean distance: ", best_distance)
        println("Reference-parameter mean distance: ", reference_parameter_distance)
        return (
            bo = bo,
            predicted_minimum = predicted_minimum,
            validation = (
                predicted_mean_distance = predicted_distance,
                best_mean_distance = best_distance,
                predicted_distance = predicted_distance,
                best_distance = best_distance,
                reference_parameter_distance =
                    reference_parameter_distance,
            ),
            reference = reference,
            observation_points = points,
        )
    finally
        close_aeroelastic_solver!(
            candidate_solver;
            garbage_collect = garbage_collect_on_close,
        )
    end
end

"""Positional-seed convenience wrapper; no experiment runs on include."""
main(seed::Integer; kwargs...) = main(; seed = seed, kwargs...)

# Deliberately no automatic `main()` call.
