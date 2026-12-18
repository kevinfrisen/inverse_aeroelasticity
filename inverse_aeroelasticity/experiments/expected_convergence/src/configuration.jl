"""
Configure one method and mesh. `n_runs` is the total target, including completed seeds.
All methods pass the same numerical options through to `forward_settings`.
"""
function experiment_settings(;
    method::Symbol = :case1,
    density::Symbol = :low,
    output_directory::AbstractString = joinpath(RESULTS_DIRECTORY, "mesh_study"),
    n_runs::Integer = 20,
    n_workers::Integer = 1,
    master_seed::Integer = 2026,
    reference_mesh_file::AbstractString = joinpath(PROJECT_DIRECTORY, "meshes", "wing_reference.msh"),
    reference_structure_elements::NTuple{2,Int} = (20, 40),
    matern_prior_parameters = InverseAeroelasticity.DEFAULT_MATERN_PRIOR_PARAMETERS,
    reference_parameters = CASE1.REFERENCE_PARAMETERS,
    initial_material_parameters = CASE1.PRIOR_PARAMETERS,
    prior_parameters = CASE1.PRIOR_PARAMETERS,
    reference_joint_max_iterations::Integer = 50,
    n_initial::Integer = 25,
    n_iterations::Integer = 100,
    exploration_weight::Real = 0.0,
    prior_regularization_weight::Real = 0.003,
    hyperparameter_refit_interval::Integer = 10,
    hyperparameter_maxeval::Integer = 100,
    wide_hyperparameter_bounds::Bool = false,
    hyperparameter_starts::Integer = 1,
    hyperparameter_initial_step::Real = 0.5,
    hyperparameter_xtol_rel::Real = 1.0e-8,
    hyperparameter_ftol_rel::Real = 1.0e-9,
    acquisition_sobol_points::Integer = 10_000,
    acquisition_starts::Integer = 20,
    acquisition_local_iterations::Integer = 50,
    function_noise_variance::Real = 1.0e-8,
    case1_optimize_noise::Bool = true,
    distance_samples::Integer = 10,
    write_final_gp::Bool = false,
    forward_kwargs...,
)
    method in (:case1, :case2, :random_search) ||
        throw(ArgumentError("Choose :case1, :case2 or :random_search."))
    write_final_gp && !(method in (:case1, :case2)) &&
        throw(ArgumentError("Saved GPs are available only for :case1 and :case2."))
    for (name, value) in ((:hyperparameter_initial_step, hyperparameter_initial_step),
        (:hyperparameter_xtol_rel, hyperparameter_xtol_rel), (:hyperparameter_ftol_rel, hyperparameter_ftol_rel))
        isfinite(value) && value > 0 || throw(ArgumentError("$name must be finite and positive."))
    end
    forward = forward_settings(; density, output_directory, forward_kwargs...)
    all(>(0), reference_structure_elements) ||
        throw(ArgumentError("Reference element counts must be positive."))
    for (name, value) in (
        (:n_runs, n_runs), (:n_workers, n_workers),
        (:reference_joint_max_iterations, reference_joint_max_iterations),
        (:hyperparameter_refit_interval, hyperparameter_refit_interval),
        (:hyperparameter_maxeval, hyperparameter_maxeval),
        (:hyperparameter_starts, hyperparameter_starts),
        (:acquisition_sobol_points, acquisition_sobol_points),
        (:acquisition_starts, acquisition_starts),
        (:acquisition_local_iterations, acquisition_local_iterations),
    )
        value >= 1 || throw(ArgumentError("$name must be positive."))
    end
    if method == :random_search
        n_iterations >= 1 || throw(ArgumentError("Random search needs at least one sample."))
        n_initial >= 0 || throw(ArgumentError("n_initial must be nonnegative; it is unused by random search."))
    else
        n_iterations >= 0 || throw(ArgumentError("n_iterations must be nonnegative."))
        n_initial >= 2 || throw(ArgumentError("The GP fit needs at least two initial points."))
        distance_samples >= 2 || throw(ArgumentError("Case2 needs at least two distance samples."))
    end
    return (;
        forward...,
        n_runs = Int(n_runs), n_workers = Int(n_workers), master_seed = Int(master_seed),
        reference_mesh_file = _experiment_mesh_path(reference_mesh_file),
        reference_structure_elements = reference_structure_elements,
        matern_prior_parameters = CASE1._canonical_matern_parameters(matern_prior_parameters),
        reference_parameters = collect(Float64, reference_parameters),
        initial_material_parameters = collect(Float64, initial_material_parameters),
        prior_parameters = collect(Float64, prior_parameters),
        reference_joint_max_iterations = Int(reference_joint_max_iterations),
        n_initial = Int(n_initial), n_iterations = Int(n_iterations),
        exploration_weight = Float64(exploration_weight),
        prior_regularization_weight = Float64(prior_regularization_weight),
        hyperparameter_refit_interval = Int(hyperparameter_refit_interval),
        hyperparameter_maxeval = Int(hyperparameter_maxeval),
        wide_hyperparameter_bounds = wide_hyperparameter_bounds,
        hyperparameter_optimizer = :LN_BOBYQA,
        hyperparameter_starts = Int(hyperparameter_starts),
        hyperparameter_initial_step = Float64(hyperparameter_initial_step),
        hyperparameter_xtol_rel = Float64(hyperparameter_xtol_rel),
        hyperparameter_ftol_rel = Float64(hyperparameter_ftol_rel),
        acquisition_sobol_points = Int(acquisition_sobol_points),
        acquisition_starts = Int(acquisition_starts),
        acquisition_local_iterations = Int(acquisition_local_iterations),
        function_noise_variance = Float64(function_noise_variance),
        case1_optimize_noise = case1_optimize_noise,
        distance_samples = Int(distance_samples),
        write_final_gp = write_final_gp,
    )
end
