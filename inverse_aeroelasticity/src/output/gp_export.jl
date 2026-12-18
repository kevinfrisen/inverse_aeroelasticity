using Printf
using Serialization
using SHA
using TOML

function write_number(io, value)
    @printf(io, "%.17g", Float64(value))
end

function export_saved_gp(snapshot_path::AbstractString, output_directory::AbstractString)
    isfile(snapshot_path) || throw(ArgumentError(
        "No saved final GP at $snapshot_path. Use --save-gp true when running the study to save a snapshot.",
    ))
    # Hash the exact bytes being deserialized, binding portable data to this
    # snapshot rather than merely to its filename.
    snapshot_bytes = read(snapshot_path)
    snapshot_sha256 = bytes2hex(SHA.sha256(snapshot_bytes))
    saved = deserialize(IOBuffer(snapshot_bytes))
    saved.version == 1 && saved.kernel == :ard_rbf ||
        throw(ArgumentError("Unsupported final GP snapshot."))

    X = Matrix{Float64}(saved.X)
    values = collect(Float64, saved.values)
    value_variances = collect(Float64, saved.value_variances)
    n_parameters, n_observations = size(X)
    length(values) == n_observations || error("Invalid observation count in snapshot.")
    length(value_variances) == n_observations || error("Invalid variance count in snapshot.")

    effective_noise = if saved.noise_hyperparameters === nothing
        value_variances
    else
        fill(
            Float64(saved.noise_hyperparameters.function_noise_variance),
            n_observations,
        )
    end

    lower_bounds = collect(Float64, saved.lower_bounds)
    upper_bounds = collect(Float64, saved.upper_bounds)
    reference_parameters = collect(Float64, saved.reference_parameters)
    reference_unit_parameters =
        (reference_parameters .- lower_bounds) ./ (upper_bounds .- lower_bounds)

    output_path = abspath(output_directory)
    mkpath(output_path)

    metadata = Dict{String, Any}(
        "format_version" => 1,
        "snapshot_path" => abspath(snapshot_path),
        "snapshot_sha256" => snapshot_sha256,
        "case" => string(saved.case),
        "seed" => Int(saved.seed),
        "kernel" => string(saved.kernel),
        "parameter_names" => collect(String, saved.parameter_names),
        "lower_bounds" => lower_bounds,
        "upper_bounds" => upper_bounds,
        "reference_parameters" => reference_parameters,
        "reference_unit_parameters" => reference_unit_parameters,
        "best_unit_parameters" => collect(Float64, saved.best_unit_parameters),
        "best_value" => Float64(saved.best_value),
        "length_scales" => collect(Float64, saved.length_scales),
        "signal_variance" => Float64(saved.signal_variance),
        "gp_jitter" => Float64(saved.gp_jitter),
        "mean_value" => sum(values) / length(values),
        "n_observations" => n_observations,
        "noise_model" => saved.noise_hyperparameters === nothing ?
            "per_observation" : "shared_fitted",
    )
    if saved.noise_hyperparameters !== nothing
        metadata["shared_noise_variance"] =
            Float64(saved.noise_hyperparameters.function_noise_variance)
    end
    if hasproperty(saved, :hyperparameter_optimization)
        metadata["hyperparameter_optimization"] =
            string(saved.hyperparameter_optimization)
    end
    if hasproperty(saved, :hyperparameter_bounds) && saved.hyperparameter_bounds !== nothing
        metadata["hyperparameter_bounds"] = collect(Float64, saved.hyperparameter_bounds)
    end
    if hasproperty(saved, :hyperparameter_maxeval) &&
       saved.hyperparameter_maxeval !== nothing
        metadata["hyperparameter_maxeval"] = Int(saved.hyperparameter_maxeval)
    end
    if hasproperty(saved, :hyperparameter_refit_interval) &&
       saved.hyperparameter_refit_interval !== nothing
        metadata["hyperparameter_refit_interval"] =
            Int(saved.hyperparameter_refit_interval)
    end
    for key in (:hyperparameter_optimizer, :hyperparameter_start_rng, :hyperparameter_initialization)
        hasproperty(saved, key) && (metadata[string(key)] = string(getproperty(saved, key)))
    end
    for key in (:hyperparameter_starts, :hyperparameter_seed)
        if hasproperty(saved, key) && getproperty(saved, key) !== nothing
            metadata[string(key)] = Int(getproperty(saved, key))
        end
    end
    for key in (:hyperparameter_initial_step, :hyperparameter_xtol_rel, :hyperparameter_ftol_rel)
        hasproperty(saved, key) && (metadata[string(key)] = Float64(getproperty(saved, key)))
    end

    open(joinpath(output_path, "metadata.toml"), "w") do io
        TOML.print(io, metadata)
    end

    open(joinpath(output_path, "training.csv"), "w") do io
        for (index, name) in enumerate(saved.parameter_names)
            index == 1 || print(io, ',')
            print(io, "x_", name)
        end
        println(io, ",value,value_variance,effective_noise_variance")
        for observation in 1:n_observations
            for parameter in 1:n_parameters
                parameter == 1 || print(io, ',')
                write_number(io, X[parameter, observation])
            end
            print(io, ',')
            write_number(io, values[observation])
            print(io, ',')
            write_number(io, value_variances[observation])
            print(io, ',')
            write_number(io, effective_noise[observation])
            println(io)
        end
    end

    current_snapshot_sha256 = open(snapshot_path, "r") do io
        bytes2hex(SHA.sha256(io))
    end
    current_snapshot_sha256 == snapshot_sha256 ||
        error("GP snapshot changed while exporting portable data: $snapshot_path")
    println("Exported portable GP data: ", output_path)
    return output_path
end
