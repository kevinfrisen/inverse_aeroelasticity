# Both cases include the same package-local BO workflow, without depending on
# the other case namespace. Only this objective adapter is Case-1-specific.
include(joinpath(@__DIR__, "..", "bo", "workflow.jl"))

const _DEFAULT_BO_OUTPUT_PATHS = _default_bo_output_paths(INVERSE_AEROELASTICITY_CASE1_ROOT, "case1")

function run_bayesian_optimization(
    objective;
    n_initial::Integer = 25,
    initial_unit_parameters = nothing,
    evaluation_callback = nothing,
    n_iter::Integer = 100,
    n_iterations::Integer = n_iter,
    exploration_weight::Real = 0.0,
    maxeval = nothing,
    noise::Real = FUNCTION_NOISE_VARIANCE,
    optimize_noise::Bool = true,
    hyperparam_maxeval::Integer = 100,
    hyperparameter_maxeval::Integer = hyperparam_maxeval,
    wide_hyperparameter_bounds::Bool = false,
    hyperparameter_starts::Integer = 1,
    hyperparameter_seed::Integer = 0,
    hyperparameter_initial_step::Real = 0.5,
    hyperparameter_xtol_rel::Real = 1.0e-8,
    hyperparameter_ftol_rel::Real = 1.0e-9,
    hyperparameter_refit_interval::Integer = 10,
    prior_regularization_weight::Real = 3.0e-3,
    x_prior = PRIOR_PARAMETERS,
    acquisition_sobol_points::Integer = 10_000,
    acquisition_starts::Integer = 20,
    # Preserve explicit legacy maxeval calls; common defaults use 50.
    acquisition_local_iterations::Integer = maxeval === nothing ? 50 :
        max(1, min(300, div(max(maxeval, acquisition_starts), acquisition_starts))),
    convergence_csv_path = _DEFAULT_BO_OUTPUT_PATHS.convergence_csv_path,
    checkpoint_file = _DEFAULT_BO_OUTPUT_PATHS.checkpoint_file,
)
    function mean_objective(unit_parameters)
        evaluation = objective(unit_parameters)
        return (
            value = evaluation.value,
            mean_distance = evaluation.value,
            value_variance = Float64(noise),
            # One deterministic evaluation; no trajectory samples are drawn.
            n_distance_samples = 1,
        )
    end
    result = run_function_bayesian_optimization(
        mean_objective;
        n_initial = n_initial,
        initial_unit_parameters = initial_unit_parameters,
        evaluation_callback = evaluation_callback,
        n_iterations = n_iterations,
        exploration_weight = exploration_weight,
        prior_regularization_weight = prior_regularization_weight,
        prior_parameters = x_prior,
        hyperparameter_refit_interval = hyperparameter_refit_interval,
        hyperparameter_maxeval = hyperparameter_maxeval,
        wide_hyperparameter_bounds = wide_hyperparameter_bounds,
        hyperparameter_starts = hyperparameter_starts,
        hyperparameter_seed = hyperparameter_seed,
        hyperparameter_initial_step = hyperparameter_initial_step,
        hyperparameter_xtol_rel = hyperparameter_xtol_rel,
        hyperparameter_ftol_rel = hyperparameter_ftol_rel,
        optimize_noise = optimize_noise,
        acquisition_sobol_points = acquisition_sobol_points,
        acquisition_starts = acquisition_starts,
        acquisition_local_iterations = acquisition_local_iterations,
        convergence_csv_path = convergence_csv_path,
        checkpoint_file = checkpoint_file,
    )
    # Keep the existing Case-1 result field names alongside the common fields.
    return merge(result, (
        X_train = result.X,
        x_prior = result.prior_parameters,
        objective_best = result.y_best,
    ))
end
