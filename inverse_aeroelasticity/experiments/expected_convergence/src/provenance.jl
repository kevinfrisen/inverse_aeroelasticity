function computation_source_digest()
    paths = String[]
    for directory in (joinpath(PROJECT_DIRECTORY, "src"), SHARED_DIRECTORY, @__DIR__)
        for (root, _, files) in walkdir(directory), file in files
            endswith(file, ".jl") && push!(paths, joinpath(root, file))
        end
    end
    for name in ("inverse_aeroelasticity_case_1.jl", "inverse_aeroelasticity_case_2.jl")
        push!(paths, joinpath(PROJECT_DIRECTORY, name))
    end
    # Relative paths preserve the study signature when the project moves.
    entries = sort!([
        (replace(relpath(path, PROJECT_DIRECTORY), '\\' => '/'), file_digest(path))
        for path in paths
    ])
    return fingerprint(entries)
end

function study_configuration(settings)
    runtime_keys = (
        :density, :candidate_mesh_file, :mesh_id, :reference_mesh_file, :output_directory,
        :n_runs, :n_workers, :blas_threads, :verbose_solver,
        :write_final_gp,
    )
    scientific_settings = (; (
        key => value for (key, value) in pairs(settings) if !(key in runtime_keys)
    )...)
    manifest_path = joinpath(PROJECT_DIRECTORY, "Manifest.toml")
    return (
        schema_version = 1,
        julia_version = string(VERSION),
        project_sha256 = file_digest(joinpath(PROJECT_DIRECTORY, "Project.toml")),
        manifest_sha256 = isfile(manifest_path) ? file_digest(manifest_path) : nothing,
        computation_sha256 = computation_source_digest(),
        reference_mesh_name = basename(settings.reference_mesh_file),
        reference_mesh_sha256 = file_digest(settings.reference_mesh_file),
        initial_design = :randomly_shifted_sobol_sha256_seed_v1,
        settings = scientific_settings,
    )
end

study_signature(settings) = fingerprint(study_configuration(settings))
mesh_digest(settings) = file_digest(settings.candidate_mesh_file)

"""Create or verify the study's immutable scientific configuration."""
function ensure_study(settings)
    configuration = study_configuration(settings)
    signature = fingerprint(configuration)
    mkpath(settings.output_directory)
    with_directory_lock(joinpath(settings.output_directory, ".study.lock")) do
        manifest_path = joinpath(settings.output_directory, "study_manifest.bin")
        if isfile(manifest_path)
            previous = open(deserialize, manifest_path)
            previous.signature == signature || error(
                "The output directory contains a different scientific configuration, " *
                "code version, or reference mesh. Use a new output_directory for a new study.",
            )
        else
            atomic_serialize(manifest_path, (
                signature = signature, configuration = configuration, created_at = string(now()),
            ))
        end
    end
    return signature
end
