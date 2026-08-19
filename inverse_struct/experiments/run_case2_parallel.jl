module Case2ParallelExperiment

using Distributed
using Random

include(joinpath(@__DIR__, "parallel_experiment_support.jl"))
using .ParallelExperimentSupport

const PROJECT_DIR = normpath(joinpath(@__DIR__, ".."))
const CASE2_SCRIPT = joinpath(PROJECT_DIR, "inverse_struct_case_2.jl")
const DEFAULT_RESULTS_DIR = joinpath(
    PROJECT_DIR,
    "results",
    "case2_parallel",
)
const DEFAULT_STATISTICS_PATH = joinpath(
    DEFAULT_RESULTS_DIR,
    "iteration_statistics.csv",
)
const DEFAULT_RUNS_DIR = joinpath(DEFAULT_RESULTS_DIR, "runs")
const DEFAULT_N_INITIAL = 25
const DEFAULT_N_ITER = 100
const DEFAULT_MAXEVAL = 2_000
const DEFAULT_HYPERPARAM_MAXEVAL = 500

# The supplied case-2 script is loaded into this isolated namespace on each
# worker. Its existing main method and all existing BO methods stay unchanged.
module Case2Runtime end

function load_case2!()
    if !isdefined(Case2Runtime, :run_bayesian_optimization)
        Base.include(Case2Runtime, CASE2_SCRIPT)
    end
    return nothing
end

function _execute_case2_run(job)
    case2 = Case2Runtime
    seed = job.seed

    plate = case2.PlateDiscretization(
        2.0, 
        1.0; 
        #elements=(12, 8)
        elements=(6, 4)
        )
    richardson_coarse_plate = case2.coarse_plate_for_richardson(plate)
    reference_plate = case2.PlateDiscretization(
        2.0,
        1.0;
        elements=(100, 50),
    )

    rng = MersenneTwister(seed)
    case2.NLopt.srand(seed)

    dt = 0.01
    n_steps = 10
    reference_parameters = case2.REFERENCE_PARAMETERS

    precision_calibration = case2.solve_struct_mean_problem(
        reference_parameters,
        plate,
        dt,
        n_steps,
    )
    precision_scales = case2.richardson_precision_scales(
        reference_parameters,
        precision_calibration,
        richardson_coarse_plate,
        dt,
        n_steps,
    ).precision

    u_ref = case2.observed_reference_solution(
        reference_plate,
        plate,
        dt,
        n_steps,
    )
    observation_dofs = case2.nodal_field_dofs(plate.dh, :w)
    length(observation_dofs) == size(u_ref, 1) ||
        throw(DimensionMismatch(
            "Observation DOFs and reference observations do not match.",
        ))

    distance_samples = 10
    block_size =
        case2.spatial_state_dimension(precision_calibration.model)
    objective = case2.define_objective(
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

    start_time = time()
    bo = case2.run_bayesian_optimization(
        objective;
        n_initial=job.n_initial,
        n_iter=job.n_iter,
        exploration_weight=0.0,
        maxeval=job.maxeval,
        prior_regularization_weight=3.0e-3,
        hyperparam_maxeval=job.hyperparam_maxeval,
        convergence_csv_path=job.history_csv_path,
    )
    elapsed_seconds = time() - start_time

    observations = Float64.(bo.observations)
    expected_observations = job.n_initial + job.n_iter
    length(observations) == expected_observations ||
        throw(DimensionMismatch(
            "Expected $expected_observations BO observations, got " *
            "$(length(observations)).",
        ))

    bo_indices = (job.n_initial + 1):expected_observations
    objective_values = observations[bo_indices]
    best_objective_values =
        accumulate(min, observations)[bo_indices]

    return (
        seed=seed,
        objective_values=objective_values,
        best_objective_values=best_objective_values,
        y_best=Float64(bo.y_best),
        x_best=Float64.(bo.x_best),
        history_csv_path=abspath(job.history_csv_path),
        log_path=abspath(job.log_path),
        elapsed_seconds=elapsed_seconds,
    )
end

function _run_single_seed(job, status_channel=nothing)
    mkpath(dirname(job.history_csv_path))
    mkpath(dirname(job.log_path))

    run_start_time = time()
    send_status(
        status_channel,
        (
            event=:started,
            run_index=job.run_index,
            seed=job.seed,
            worker_id=myid(),
            timestamp=run_start_time,
        ),
    )

    try
        result = open(job.log_path, "w") do log_io
            redirect_stdout(log_io) do
                redirect_stderr(log_io) do
                    _execute_case2_run(job)
                end
            end
        end
        send_status(
            status_channel,
            (
                event=:completed,
                run_index=job.run_index,
                seed=job.seed,
                worker_id=myid(),
                elapsed_seconds=time() - run_start_time,
                y_best=result.y_best,
            ),
        )
        return result
    catch exception
        send_status(
            status_channel,
            (
                event=:failed,
                run_index=job.run_index,
                seed=job.seed,
                worker_id=myid(),
                elapsed_seconds=time() - run_start_time,
                error_message=sprint(showerror, exception),
            ),
        )
        rethrow()
    end
end

function _prepare_worker(worker_id, experiment_file)
    remotecall_wait(
        Base.include,
        worker_id,
        Main,
        experiment_file,
    )
    remotecall_wait(
        Core.eval,
        worker_id,
        Main,
        :(Case2ParallelExperiment.load_case2!()),
    )
    return nothing
end

"""
Run `n_runs` case-2 BO experiments with distinct random seeds.

The runs use separate Julia worker processes. This main intentionally does not
calculate a predicted minimum and does not create posterior plots.
"""
function main(
    n_runs::Integer;
    n_workers::Integer=default_worker_count(n_runs),
    master_seed::Union{Nothing,Integer}=nothing,
    statistics_path::AbstractString=DEFAULT_STATISTICS_PATH,
    runs_dir::AbstractString=DEFAULT_RUNS_DIR,
    n_initial::Integer=DEFAULT_N_INITIAL,
    n_iter::Integer=DEFAULT_N_ITER,
    maxeval::Integer=DEFAULT_MAXEVAL,
    hyperparam_maxeval::Integer=DEFAULT_HYPERPARAM_MAXEVAL,
    status_interval_seconds::Real=30.0,
)
    n_runs > 0 || throw(ArgumentError("n_runs must be positive."))
    n_workers > 0 ||
        throw(ArgumentError("n_workers must be positive."))
    n_initial > 0 ||
        throw(ArgumentError("n_initial must be positive."))
    n_iter > 0 || throw(ArgumentError("n_iter must be positive."))
    maxeval > 0 || throw(ArgumentError("maxeval must be positive."))
    hyperparam_maxeval > 0 ||
        throw(ArgumentError("hyperparam_maxeval must be positive."))
    status_interval_seconds > 0 ||
        throw(ArgumentError(
            "status_interval_seconds must be positive.",
        ))

    overall_start_time = time()
    worker_count = min(n_workers, n_runs)
    output_path = abspath(statistics_path)
    output_runs_dir = abspath(runs_dir)
    mkpath(output_runs_dir)

    seeds = draw_unique_seeds(n_runs; master_seed=master_seed)
    jobs = [
        (
            run_index=run_index,
            seed=seed,
            history_csv_path=joinpath(
                output_runs_dir,
                "seed_$(seed)_history.csv",
            ),
            log_path=joinpath(
                output_runs_dir,
                "seed_$(seed).log",
            ),
            n_initial=Int(n_initial),
            n_iter=Int(n_iter),
            maxeval=Int(maxeval),
            hyperparam_maxeval=Int(hyperparam_maxeval),
        )
        for (run_index, seed) in enumerate(seeds)
    ]

    statistics_stem = splitext(basename(output_path))[1]
    seed_manifest_path = joinpath(
        dirname(output_path),
        "$(statistics_stem)_seeds.csv",
    )
    write_seed_manifest(seed_manifest_path, jobs)

    println(
        "[Setup] $n_runs case-2 BO runs | " *
        "$worker_count worker processes | " *
        "$n_iter BO iterations per run",
    )
    println("[Setup] Selected seeds: ", join(seeds, ", "))
    println("[Setup] Starting Julia worker processes.")

    project_flags = Cmd([
        "--project=$(PROJECT_DIR)",
        "--startup-file=no",
    ])
    added_workers = addprocs(
        worker_count;
        exeflags=project_flags,
    )

    results = try
        experiment_file = abspath(@__FILE__)
        for worker_id in added_workers
            _prepare_worker(worker_id, experiment_file)
            println(
                status_prefix(overall_start_time),
                " [Ready] Worker ",
                worker_id,
            )
        end

        status_channel = RemoteChannel(
            () -> Channel{Any}(max(32, 3 * n_runs + 1)),
            myid(),
        )
        monitor_task = @async monitor_status(
            status_channel,
            n_runs,
            worker_count,
            overall_start_time,
            Float64(status_interval_seconds),
        )

        try
            pmap(WorkerPool(added_workers), jobs) do job
                Main.Case2ParallelExperiment._run_single_seed(
                    job,
                    status_channel,
                )
            end
        finally
            put!(status_channel, (event=:stop,))
            wait(monitor_task)
        end
    finally
        rmprocs(added_workers)
    end

    statistics = aggregate_iteration_statistics(results)
    written_statistics_path = write_iteration_statistics(
        output_path,
        statistics,
        n_runs,
    )
    written_seed_manifest_path = write_seed_manifest(
        seed_manifest_path,
        jobs,
        results,
    )

    println("Wrote iteration statistics: ", written_statistics_path)
    println("Wrote seed manifest: ", written_seed_manifest_path)
    println("Wrote individual histories and logs: ", output_runs_dir)

    best_result_index = argmin([
        result.y_best for result in results
    ])
    best_result = results[best_result_index]
    total_elapsed_seconds = time() - overall_start_time
    println(
        "[Finished] ",
        n_runs,
        "/",
        n_runs,
        " runs completed successfully | total duration ",
        format_duration(total_elapsed_seconds),
    )
    println(
        "[Finished] Best run: seed ",
        best_result.seed,
        " | objective ",
        best_result.y_best,
    )

    return (
        seeds=seeds,
        results=results,
        statistics=statistics,
        statistics_path=written_statistics_path,
        seed_manifest_path=written_seed_manifest_path,
        runs_dir=output_runs_dir,
        total_elapsed_seconds=total_elapsed_seconds,
    )
end

function _usage()
    return """
Usage:
  julia --project=. experiments/run_case2_parallel.jl N [options]

Options:
  --workers=K               Number of parallel Julia worker processes
  --master-seed=S           Reproduce the random selection of BO seeds
  --output=PATH             Aggregated iteration-statistics CSV
  --runs-dir=PATH           Individual history CSV and log directory
  --n-initial=K             Sobol initialization count (default: 50)
  --n-iter=K                BO iteration count (default: 100)
  --maxeval=K               Acquisition optimization budget (default: 1000)
  --hyperparam-maxeval=K    GP hyperparameter budget (default: 100)
  --status-interval=SECONDS Status heartbeat interval (default: 30)
"""
end

function _parse_cli(args)
    if isempty(args) || any(argument -> argument in ("-h", "--help"), args)
        println(_usage())
        return nothing
    end

    n_runs = parse(Int, first(args))
    options = Dict{String,String}()
    for argument in Iterators.drop(args, 1)
        startswith(argument, "--") ||
            throw(ArgumentError("Unknown argument: $argument"))
        option = split(argument[3:end], "="; limit=2)
        length(option) == 2 ||
            throw(ArgumentError(
                "Options must use --name=value: $argument",
            ))
        options[first(option)] = last(option)
    end

    known_options = Set((
        "workers",
        "master-seed",
        "output",
        "runs-dir",
        "n-initial",
        "n-iter",
        "maxeval",
        "hyperparam-maxeval",
        "status-interval",
    ))
    unknown_options = setdiff(Set(keys(options)), known_options)
    isempty(unknown_options) ||
        throw(ArgumentError(
            "Unknown options: $(join(sort!(collect(unknown_options)), ", "))",
        ))

    return (
        n_runs=n_runs,
        n_workers=parse(
            Int,
            get(
                options,
                "workers",
                string(default_worker_count(n_runs)),
            ),
        ),
        master_seed=haskey(options, "master-seed") ?
                    parse(Int, options["master-seed"]) :
                    nothing,
        statistics_path=get(
            options,
            "output",
            DEFAULT_STATISTICS_PATH,
        ),
        runs_dir=get(options, "runs-dir", DEFAULT_RUNS_DIR),
        n_initial=parse(
            Int,
            get(options, "n-initial", string(DEFAULT_N_INITIAL)),
        ),
        n_iter=parse(
            Int,
            get(options, "n-iter", string(DEFAULT_N_ITER)),
        ),
        maxeval=parse(
            Int,
            get(options, "maxeval", string(DEFAULT_MAXEVAL)),
        ),
        hyperparam_maxeval=parse(
            Int,
            get(
                options,
                "hyperparam-maxeval",
                string(DEFAULT_HYPERPARAM_MAXEVAL),
            ),
        ),
        status_interval_seconds=parse(
            Float64,
            get(options, "status-interval", "30.0"),
        ),
    )
end

function main(args::AbstractVector{<:AbstractString})
    parsed = _parse_cli(args)
    isnothing(parsed) && return nothing
    return main(
        parsed.n_runs;
        n_workers=parsed.n_workers,
        master_seed=parsed.master_seed,
        statistics_path=parsed.statistics_path,
        runs_dir=parsed.runs_dir,
        n_initial=parsed.n_initial,
        n_iter=parsed.n_iter,
        maxeval=parsed.maxeval,
        hyperparam_maxeval=parsed.hyperparam_maxeval,
        status_interval_seconds=parsed.status_interval_seconds,
    )
end

end

if abspath(PROGRAM_FILE) == @__FILE__
    Case2ParallelExperiment.main(ARGS)
end
