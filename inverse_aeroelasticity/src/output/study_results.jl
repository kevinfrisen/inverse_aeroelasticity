# Result paths, evaluation histories, snapshots and completion records for ExpectedConvergence.
function prepare_mesh_directory(case::Symbol, settings, signature)
    mesh = (
        study_signature = signature,
        mesh_id = settings.mesh_id,
        sha256 = file_digest(settings.candidate_mesh_file),
    )
    registry = joinpath(settings.output_directory, "meshes")
    mkpath(registry)
    metadata_file = joinpath(registry, settings.mesh_id * ".bin")
    with_directory_lock(metadata_file * ".lock") do
        if isfile(metadata_file)
            deserialize(metadata_file).identity == mesh || error(
                "Mesh ID $(settings.mesh_id) already belongs to a different mesh or study. " *
                "Use a different --output for a study with changed mesh files.",
            )
        else
            atomic_serialize(metadata_file, (
                identity = mesh, mesh_file = settings.candidate_mesh_file,
            ))
        end
    end
    directory = joinpath(settings.output_directory, String(case), settings.mesh_id)
    mkpath(directory)
    return (directory = directory, signature = fingerprint((case = case, mesh = mesh)))
end

function run_paths(directory, case, seed)
    stem = joinpath(directory, "$(case)_$(seed)")
    return (
        csv = stem * ".csv", partial = stem * ".partial.csv",
        completion = stem * ".done.bin", log = stem * ".log",
        lock = stem * ".lock", ordering = stem * "_ordering",
        final_gp = stem * "_final_gp.bin", gp_export = stem * "_gp_export",
    )
end

"""Save the final surrogate as training data and hyperparameters, without solver state."""
function save_final_gp(
    path,
    case,
    seed,
    bo;
    reference_parameters = CASE1.REFERENCE_PARAMETERS,
    hyperparameter_maxeval = nothing,
    hyperparameter_refit_interval = nothing,
    hyperparameter_bounds = nothing,
    hyperparameter_starts::Integer = 1,
    hyperparameter_seed = nothing,
    hyperparameter_initial_step::Real = 0.5,
    hyperparameter_xtol_rel::Real = 1.0e-8,
    hyperparameter_ftol_rel::Real = 1.0e-9,
)
    case in (:case1, :case2) || throw(ArgumentError("Only the BO cases have a GP."))
    atomic_serialize(path, (
        version = 1, kernel = :ard_rbf, case = case, seed = seed,
        parameter_names = copy(CASE1.PARAMETER_NAMES),
        lower_bounds = copy(CASE1.LOWER_BOUNDS), upper_bounds = copy(CASE1.UPPER_BOUNDS),
        X = Matrix{Float64}(bo.X), values = collect(Float64, bo.observations),
        value_variances = collect(Float64, bo.observation_variances),
        length_scales = collect(Float64, bo.length_scales),
        signal_variance = Float64(bo.signal_variance),
        noise_hyperparameters = bo.noise_hyperparameters, gp_jitter = bo.gp.jitter,
        hyperparameter_optimization = isnothing(hyperparameter_bounds) ?
            :bounded_log_space_bobyqa : :wide_bounds_log_space_bobyqa,
        hyperparameter_maxeval = isnothing(hyperparameter_maxeval) ? nothing :
            Int(hyperparameter_maxeval),
        hyperparameter_refit_interval = isnothing(hyperparameter_refit_interval) ? nothing :
            Int(hyperparameter_refit_interval),
        hyperparameter_bounds = hyperparameter_bounds,
        hyperparameter_optimizer = :LN_BOBYQA,
        hyperparameter_starts = Int(hyperparameter_starts),
        hyperparameter_seed = isnothing(hyperparameter_seed) ? nothing : Int(hyperparameter_seed),
        hyperparameter_initial_step = Float64(hyperparameter_initial_step),
        hyperparameter_xtol_rel = Float64(hyperparameter_xtol_rel),
        hyperparameter_ftol_rel = Float64(hyperparameter_ftol_rel),
        hyperparameter_start_rng = :mersenne_twister_run_seed_observation_count_v1,
        hyperparameter_initialization = :fresh_initial_data_then_same_run_incumbent,
        best_unit_parameters = collect(Float64, bo.x_best_scaled),
        best_value = Float64(bo.y_best),
        reference_parameters = collect(Float64, reference_parameters),
    ))
    return abspath(path)
end

function completed_run(paths, signature, seed, n_evaluations)
    isfile(paths.csv) && isfile(paths.completion) || return false
    completion = try
        deserialize(paths.completion)
    catch
        return false
    end
    return completion.signature == signature && completion.seed == seed &&
        completion.n_evaluations == n_evaluations &&
        completion.csv_sha256 == file_digest(paths.csv)
end

const ITERATION_COLUMNS = (
    "master_seed", "seed", "evaluation", "phase", "bo_iteration",
    "E", "nu", "h", "rho", "distance", "mean_distance",
    "best_distance", "incumbent_mean_distance", "best_mean_distance",
    "parameter_error_unit", "incumbent_E", "incumbent_nu", "incumbent_h", "incumbent_rho",
    "distance_variance", "n_distance_samples",
    "evaluation_seconds", "iteration_seconds", "elapsed_seconds", "log_acquisition",
    "log_ei", "gp_noise_variance",
)

function iteration_writer(io, settings, seed)
    println(io, join(ITERATION_COLUMNS, ','))
    flush(io)
    best_distance = Inf
    incumbent = zeros(4)
    count = Ref(0)
    function record(event)
        if event.value < best_distance
            best_distance = event.value
            incumbent .= event.physical_parameters
        end
        parameter_error = norm(
            (event.physical_parameters .- settings.reference_parameters) ./ CASE1.PARAMETER_RANGES,
        )
        row = (
            settings.master_seed, seed, event.evaluation, event.phase, event.bo_iteration,
            event.physical_parameters..., event.value, event.mean_distance,
            event.best_value, event.incumbent_mean_distance, event.best_evaluated_mean_distance,
            parameter_error, incumbent..., event.value_variance, event.n_distance_samples,
            event.evaluation_seconds, event.iteration_seconds, event.elapsed_seconds,
            event.log_acquisition, event.log_ei, event.gp_noise_variance,
        )
        println(io, join(row, ','))
        flush(io)
        count[] += 1
        return nothing
    end
    return (callback = record, count = count)
end

const RANDOM_SEARCH_COLUMNS = (
    "master_seed", "seed", "evaluation",
    "normal_E", "normal_nu", "normal_h", "normal_rho",
    "unit_E", "unit_nu", "unit_h", "unit_rho",
    "E", "nu", "h", "rho", "distance", "best_distance",
    "parameter_error_unit", "incumbent_E", "incumbent_nu", "incumbent_h", "incumbent_rho",
    "evaluation_seconds", "iteration_seconds", "elapsed_seconds",
)

"""Write the random-search observations without GP or gradient placeholders."""
function random_search_writer(io, settings, seed)
    println(io, join(RANDOM_SEARCH_COLUMNS, ','))
    flush(io)
    count = Ref(0)
    function record(event)
        parameter_error = norm(
            (event.physical_parameters .- settings.reference_parameters) ./ CASE1.PARAMETER_RANGES,
        )
        row = (
            settings.master_seed, seed, event.evaluation,
            event.normal_parameters..., event.unit_parameters..., event.physical_parameters...,
            event.value, event.best_value, parameter_error, event.best_physical_parameters...,
            event.evaluation_seconds, event.iteration_seconds, event.elapsed_seconds,
        )
        println(io, join(row, ','))
        flush(io)
        count[] += 1
        return nothing
    end
    return (callback = record, count = count)
end

function evaluation_writer(case, io, settings, seed)
    case == :random_search && return random_search_writer(io, settings, seed)
    return iteration_writer(io, settings, seed)
end

evaluation_count(case, settings) = case == :random_search ?
    settings.n_iterations : settings.n_initial + settings.n_iterations

function publish_run(paths, signature, seed, count; runtime = nothing)
    # Only the final name denotes success; interrupted runs retain .partial.csv.
    Base.Filesystem.rename(paths.partial, paths.csv)
    atomic_serialize(paths.completion, (
        signature = signature, seed = seed, n_evaluations = count,
        csv_sha256 = file_digest(paths.csv), completed_at = string(now(UTC)),
        runtime = runtime,
    ))
    return nothing
end
