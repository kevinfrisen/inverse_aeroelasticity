const CLI_OPTIONS = Dict(
    "density" => (:density, Symbol),
    "output" => (:output_directory, String),
    "runs" => (:n_runs, Int), "workers" => (:n_workers, Int),
    "master-seed" => (:master_seed, Int),
    "seed" => (:selected_seed, Int),
    "blas-threads" => (:blas_threads, Int),
    "n-initial" => (:n_initial, Int), "n-iterations" => (:n_iterations, Int),
    "time-steps" => (:n_time_steps, Int), "time-step-size" => (:time_step_size, Float64),
    "joint-iterations" => (:joint_max_iterations, Int),
    "candidate-aero-sigma" => (:candidate_aerodynamic_sigma, Float64),
    "candidate-kinematic-sigma" => (:candidate_kinematic_sigma, Float64),
    "candidate-dynamic-sigma" => (:candidate_dynamic_sigma, Float64),
    "causal-iterations" => (:nonlinear_max_iterations, Int),
    "reference-joint-iterations" => (:reference_joint_max_iterations, Int),
    "reference-structure-elements" => (:reference_structure_elements, NTuple{2,Int}),
    "newton-dec-tol" => (:newton_dec_tol, Float64),
    "mean-change-tol" => (:mean_change_tol, Float64),
    "distance-samples" => (:distance_samples, Int),
    "wide-gp-hyperparameters" => (:wide_hyperparameter_bounds, Bool),
    "gp-starts" => (:hyperparameter_starts, Int),
    "gp-maxeval" => (:hyperparameter_maxeval, Int),
    "save-gp" => (:write_final_gp, Bool),
    "verbose-solver" => (:verbose_solver, Bool),
)

function print_help(case; io::IO = stdout)
    defaults = experiment_settings(; method = case == :reference ? :case1 : case)
    initial_description = case == :random_search ?
        "Unused by random search; no initial evaluations" :
        "Initial randomized Sobol points per run ($(defaults.n_initial))"
    iterations_description = case == :random_search ?
        "Total independent random samples per run ($(defaults.n_iterations))" :
        "BO iterations per run ($(defaults.n_iterations))"
    println(io, """
    Run the aeroelasticity $case mesh study (default master seed $(defaults.master_seed)).

    julia --project=. experiments/expected_convergence/run_method.jl $case --density $(defaults.density) [options]

    Options:
      --density $(join(keys(CANDIDATE_MESH_FILES), '|'))
                                   Internal aerodynamic mesh selection ($(defaults.density))
      --runs N                    Total target runs, including completed seeds ($(defaults.n_runs))
      --master-seed N             Derive a separate reproducible run-seed list ($(defaults.master_seed))
      --seed N                    Run only this derived seed from the requested run prefix
      --workers N                 Parallel Julia processes, one Julia thread each ($(defaults.n_workers))
      --blas-threads N             BLAS threads per worker ($(defaults.blas_threads))
      --output PATH               Shared study directory (results/expected_convergence/mesh_study)
      --n-initial N               $initial_description
      --n-iterations N            $iterations_description
      --time-steps N              Time steps ($(defaults.n_time_steps))
      --time-step-size DT         Time-step size ($(defaults.time_step_size))
      --causal-iterations N       Causal nonlinear iteration limit ($(defaults.nonlinear_max_iterations))
      --joint-iterations N        Candidate joint iteration limit ($(defaults.joint_max_iterations))
      --candidate-aero-sigma S     Candidate aerodynamic residual standard deviation ($(defaults.candidate_residual_sigmas.aerodynamic))
      --candidate-kinematic-sigma S  Candidate structural kinematic residual standard deviation ($(defaults.candidate_residual_sigmas.structure_kinematic))
      --candidate-dynamic-sigma S  Candidate structural dynamic residual standard deviation ($(defaults.candidate_residual_sigmas.structure_dynamic))
      --reference-joint-iterations N  Reference joint iteration limit ($(defaults.reference_joint_max_iterations))
      --reference-structure-elements NX,NY  Reference plate elements ($(join(defaults.reference_structure_elements, ',')))
      --newton-dec-tol TOL        Newton decrement tolerance, reference and candidates ($(defaults.newton_dec_tol))
      --mean-change-tol TOL       Mean change tolerance, reference and candidates ($(defaults.mean_change_tol))
      --distance-samples N        Posterior samples per evaluation in Case 2 ($(defaults.distance_samples))
      --wide-gp-hyperparameters true|false
                                   Use [1e-12, 100000] for all optimized GP hyperparameters ($(defaults.wide_hyperparameter_bounds))
      --gp-starts N               BOBYQA starts per GP fit ($(defaults.hyperparameter_starts))
      --gp-maxeval N              BOBYQA evaluations per start ($(defaults.hyperparameter_maxeval))
      --save-gp true|false        Save final GP snapshot and portable export ($(defaults.write_final_gp))
      --verbose-solver true|false Print causal and joint solver iterations ($(defaults.verbose_solver))
      --help                      Show this message; do not run an experiment

    Both BO cases and random search share seeds and a cached reference across meshes in --output.
    Candidate residual sigmas affect all methods; the reference keeps sigma=1.
    Keep the same --output to resume. Use a new --output for changed search/solver settings.
    Completed seeds are skipped; interrupted seeds restart from the beginning.
    After a hard-killed job, verify its owner.txt before removing leftover .lock directories.
    Additional scientific settings are available as Julia keyword arguments.
    """)
    if case == :random_search
        println(io, "Random search draws z ~ N(0,I_4), maps u=Phi(z) into the physical bounds,")
        println(io, "and evaluates the relative L1 distance of the Joint mean without material gradients.")
        println(io, "For the 25+100 BO evaluation budget, use --n-iterations 125 and a new --output;")
        println(io, "copy the compatible reference_deformation.bin into that study directory first.")
    end
end

function parse_cli(args)
    options = Dict{Symbol,Any}()
    index = 1
    while index <= length(args)
        argument = args[index]
        startswith(argument, "--") || throw(ArgumentError("Expected --option, got $argument"))
        parts = split(argument[3:end], '='; limit = 2)
        name = first(parts)
        haskey(CLI_OPTIONS, name) || throw(ArgumentError("Unknown option --$name"))
        if length(parts) == 2
            value = parts[2]
        else
            index += 1
            index <= length(args) || throw(ArgumentError("Missing value for --$name"))
            value = args[index]
        end
        (isempty(strip(value)) || startswith(value, "--")) &&
            throw(ArgumentError("Missing value for --$name"))
        key, value_type = CLI_OPTIONS[name]
        haskey(options, key) && throw(ArgumentError("Repeated option --$name"))
        options[key] = if value_type == String
            String(value)
        elseif value_type == Symbol
            Symbol(value)
        elseif value_type == Bool
            value in ("true", "false") ||
                throw(ArgumentError("--$name expects true or false; got $(repr(value))."))
            value == "true"
        elseif key in (:hyperparameter_starts, :hyperparameter_maxeval)
            number = tryparse(Int, value)
            number !== nothing && number >= 1 ||
                throw(ArgumentError("--$name expects a positive integer; got $(repr(value))."))
            number
        elseif value_type == NTuple{2,Int}
            elements = tryparse.(Int, strip.(split(value, ',')))
            length(elements) == 2 && all(x -> x !== nothing && x > 0, elements) ||
                throw(ArgumentError("--$name expects two positive integers NX,NY, for example 20,40; got $(repr(value))."))
            (Int(elements[1]), Int(elements[2]))
        elseif key in (:newton_dec_tol, :mean_change_tol)
            tolerance = tryparse(Float64, value)
            tolerance !== nothing && isfinite(tolerance) && tolerance >= 0 ||
                throw(ArgumentError("--$name expects a finite nonnegative number, for example 1e-5; got $(repr(value))."))
            tolerance
        elseif key in (:candidate_aerodynamic_sigma, :candidate_kinematic_sigma, :candidate_dynamic_sigma)
            sigma = tryparse(Float64, value)
            sigma !== nothing && isfinite(sigma) && sigma > 0 ||
                throw(ArgumentError("--$name expects a finite positive standard deviation, for example 0.3; got $(repr(value))."))
            sigma
        else
            parse(value_type, value)
        end
        index += 1
    end
    return options
end

function cli_main(case, args = ARGS)
    if "--help" in args || "-h" in args
        print_help(case)
        return nothing
    end
    options = parse_cli(args)
    case == :reference && return prepare_experiment_reference(; options...)
    result = run_experiment(case; options...)
    isempty(result.failed) || error("$(length(result.failed)) $case runs failed. See per-seed logs; restart to retry.")
    return result
end

"""Entry point for individual methods and the shared reference job."""
function method_main(args = ARGS)
    usage = "julia --project=. experiments/expected_convergence/run_method.jl " *
        "{case1|case2|random_search|reference} [options]"
    isempty(args) && throw(ArgumentError(usage))
    first(args) in ("--help", "-h") && return println(usage)
    method = Symbol(first(args))
    method in (:case1, :case2, :random_search, :reference) || throw(ArgumentError(usage))
    return cli_main(method, args[2:end])
end
