using Serialization: serialize

function _default_bo_output_paths(package_root, case_name)
    directory = joinpath(package_root, "results", case_name)
    return (
        convergence_csv_path = joinpath(directory, "convergence.csv"),
        checkpoint_file = joinpath(directory, "training_checkpoint.bin"),
        reference_cache_file = joinpath(directory, "reference_deformation.bin"),
    )
end

function write_convergence_csv(path::AbstractString, history)
    output_path = abspath(path)
    mkpath(dirname(output_path))
    temporary_path = tempname(dirname(output_path))
    try
        open(temporary_path, "w") do io
            println(io, join(vcat(
                ["iteration"],
                PARAMETER_NAMES,
                ["objective"],
            ), ","))
            for entry in history
                println(io, join(vcat(
                    [entry.iteration],
                    entry.physical_parameters,
                    [entry.objective_value],
                ), ","))
            end
        end
        mv(temporary_path, output_path; force = true)
    finally
        isfile(temporary_path) && rm(temporary_path; force = true)
    end
    return output_path
end

function _write_serialized_atomic(path::AbstractString, payload)
    output_path = abspath(path)
    mkpath(dirname(output_path))
    temporary_path = tempname(dirname(output_path))
    try
        open(temporary_path, "w") do io
            serialize(io, payload)
        end
        mv(temporary_path, output_path; force = true)
    finally
        isfile(temporary_path) && rm(temporary_path; force = true)
    end
    return output_path
end

# Case 1 also exposes this spelling for saving reference deformations.
const write_serialized_atomic = _write_serialized_atomic

function _write_training_checkpoint(
    path,
    stage,
    X,
    values,
    value_variances,
    best_unit_parameters,
    best_value;
    length_scales = nothing,
    signal_variance = nothing,
    noise_hyperparameters = nothing,
    gp_jitter = nothing,
)
    path === nothing && return nothing
    return _write_serialized_atomic(path, (
        version = 3,
        kernel = :ard_rbf,
        stage = stage,
        X = Matrix{Float64}(X),
        values = collect(Float64, values),
        value_variances = collect(Float64, value_variances),
        best_unit_parameters = collect(Float64, best_unit_parameters),
        best_value = Float64(best_value),
        length_scales = length_scales === nothing ? nothing :
            collect(Float64, length_scales),
        signal_variance = signal_variance === nothing ? nothing :
            Float64(signal_variance),
        noise_hyperparameters = noise_hyperparameters,
        gp_jitter = gp_jitter,
    ))
end
