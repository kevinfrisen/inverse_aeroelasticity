const DESIGN_PATH = normpath(joinpath(@__DIR__, "..", "study_design.toml"))
const DESIGN = TOML.parsefile(DESIGN_PATH)

function plan(; density = :very_low, n_runs = DESIGN["runs_per_case_and_mesh"],
    n_workers = 1, blas_threads = 1, output_directory = RESULTS_DIRECTORY)
    string(density) in DESIGN["meshes"] || throw(ArgumentError("Unknown study mesh: $density"))
    all(>(0), (n_runs, n_workers, blas_threads)) || throw(ArgumentError("Counts must be positive."))
    common = (; density, n_runs, n_workers, blas_threads, master_seed = DESIGN["master_seed"])
    hp = DESIGN["hyperparameters"]
    bo = (; common..., output_directory = joinpath(output_directory, DESIGN["study"]),
        n_initial = DESIGN["n_initial"], n_iterations = DESIGN["n_iterations"],
        wide_hyperparameter_bounds = true, hyperparameter_starts = hp["starts"],
        hyperparameter_maxeval = hp["maxeval_per_start"], write_final_gp = DESIGN["save_gp"])
    random = (; common..., output_directory = joinpath(output_directory, DESIGN["random_search_study"]),
        n_iterations = bo.n_initial + bo.n_iterations)
    return (case1 = bo, case2 = bo, random_search = random)
end

function study_reference()
    name = "reference_deformation.bin"
    reference = joinpath(PROJECT_DIRECTORY, "inputs", name)
    if !isfile(reference)
        reference = joinpath(RESULTS_DIRECTORY, "reference", name)
    end
    isfile(reference) || error(
        "Missing local study reference: $reference. Supply the verified file or generate it with " *
        "julia --project=. experiments/expected_convergence/run_method.jl reference " *
        "--output results/expected_convergence/reference (expensive).",
    )
    file_digest(reference) == DESIGN["reference_sha256"] || error("Reference mismatch: $reference")
    return reference
end

function prepare_inputs(jobs)
    reference = study_reference()
    for options in (jobs.case1, jobs.random_search)
        directory = options.output_directory
        sources = (basename(reference) => reference, "repeat_settings.toml" => DESIGN_PATH)
        with_directory_lock(joinpath(directory, ".reference.lock")) do
            for (file, source) in sources
                target = joinpath(directory, file)
                ispath(target) || cp(source, target)
                file_digest(target) == file_digest(source) || error("Incompatible input: $target")
            end
        end
    end
end

function main(args = ARGS)
    if "--help" in args || "-h" in args
        println("""
        julia --project=. experiments/expected_convergence/run.jl
            [--density very_low|low|low_mid|medium] [--runs 50] [--workers 1]
            [--blas-threads 1] [--output results/expected_convergence] [--dry-run]
        Runs Case 1, Case 2 and Random Search on one mesh with 125 evaluations per seed.
        """)
        return
    end
    kwargs = parse_cli(filter(!=("--dry-run"), args))
    for option in keys(kwargs)
        option in (:density, :n_runs, :n_workers, :blas_threads, :output_directory) ||
            throw(ArgumentError("Only mesh, run count, workers, BLAS threads and output can be overridden. See --help."))
    end
    jobs = plan(; kwargs...)
    for (method, options) in pairs(jobs)
        count = evaluation_count(method, options)
        println("$method / $(options.density): $(options.n_runs) × $count -> $(options.output_directory)")
    end
    "--dry-run" in args && return jobs
    prepare_inputs(jobs)
    for (method, options) in pairs(jobs)
        result = run_experiment(method; options...)
        isempty(result.failed) || error("Failed $method runs. See logs under $(result.output_directory).")
    end
end
