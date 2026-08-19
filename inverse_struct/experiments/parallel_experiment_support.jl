module ParallelExperimentSupport

using Random
using Statistics

export default_worker_count, draw_unique_seeds
export send_status, format_duration, status_prefix, monitor_status
export aggregate_iteration_statistics
export write_iteration_statistics, write_seed_manifest

function default_worker_count(n_runs::Integer)
    available = max(1, Sys.CPU_THREADS - 1)
    return min(n_runs, available, 4)
end

function draw_unique_seeds(
    n_runs::Integer;
    master_seed::Union{Nothing,Integer}=nothing,
)
    n_runs > 0 || throw(ArgumentError("n_runs must be positive."))

    rng = isnothing(master_seed) ?
          Xoshiro() :
          Xoshiro(master_seed)
    seeds = Int[]
    selected = Set{Int}()
    sizehint!(seeds, n_runs)

    while length(seeds) < n_runs
        seed = rand(rng, 0:typemax(Int32))
        if seed ∉ selected
            push!(selected, seed)
            push!(seeds, seed)
        end
    end

    return seeds
end

function send_status(status_channel, message)
    isnothing(status_channel) || put!(status_channel, message)
    return nothing
end

function format_duration(seconds::Real)
    total_seconds = max(0, round(Int, seconds))
    hours, remainder = divrem(total_seconds, 3600)
    minutes, seconds_part = divrem(remainder, 60)
    return join(
        (
            lpad(hours, 2, '0'),
            lpad(minutes, 2, '0'),
            lpad(seconds_part, 2, '0'),
        ),
        ":",
    )
end

function status_prefix(overall_start_time)
    return "[$(format_duration(time() - overall_start_time))]"
end

function print_progress(
    completed,
    failed,
    n_runs,
    worker_count,
    active,
    completed_durations,
    overall_start_time,
)
    processed = completed + failed
    percentage = round(100 * processed / n_runs; digits=1)
    remaining = max(0, n_runs - processed)
    eta_text = if isempty(completed_durations) || remaining == 0
        remaining == 0 ? "00:00:00" : "unknown"
    else
        average_run_time = mean(completed_durations)
        format_duration(
            average_run_time * remaining / max(1, worker_count),
        )
    end
    active_seeds = isempty(active) ?
                   "none" :
                   join(sort!(collect(keys(active))), ", ")

    println(
        status_prefix(overall_start_time),
        " [Progress] ",
        processed,
        "/",
        n_runs,
        " (",
        percentage,
        " %) | completed: ",
        completed,
        " | failed: ",
        failed,
        " | active: ",
        length(active),
        " | ETA: ",
        eta_text,
    )
    println("             Active seeds: ", active_seeds)
    return nothing
end

function monitor_status(
    status_channel,
    n_runs,
    worker_count,
    overall_start_time,
    status_interval_seconds,
)
    active = Dict{Int,NamedTuple}()
    completed_durations = Float64[]
    completed = 0
    failed = 0

    while true
        ready = timedwait(
            () -> isready(status_channel),
            status_interval_seconds;
            pollint=min(0.5, status_interval_seconds),
        )

        if ready === :timed_out
            print_progress(
                completed,
                failed,
                n_runs,
                worker_count,
                active,
                completed_durations,
                overall_start_time,
            )
            continue
        end

        message = take!(status_channel)
        message.event === :stop && break

        if message.event === :started
            active[message.seed] = (
                worker_id=message.worker_id,
                run_index=message.run_index,
                timestamp=message.timestamp,
            )
            println(
                status_prefix(overall_start_time),
                " [Start] Run ",
                message.run_index,
                "/",
                n_runs,
                " | seed ",
                message.seed,
                " | worker ",
                message.worker_id,
            )
        elseif message.event === :completed
            pop!(active, message.seed, nothing)
            completed += 1
            push!(completed_durations, message.elapsed_seconds)
            println(
                status_prefix(overall_start_time),
                " [Done] Run ",
                message.run_index,
                "/",
                n_runs,
                " | seed ",
                message.seed,
                " | worker ",
                message.worker_id,
                " | duration ",
                format_duration(message.elapsed_seconds),
                " | best ",
                message.y_best,
            )
            print_progress(
                completed,
                failed,
                n_runs,
                worker_count,
                active,
                completed_durations,
                overall_start_time,
            )
        elseif message.event === :failed
            pop!(active, message.seed, nothing)
            failed += 1
            println(
                status_prefix(overall_start_time),
                " [Failed] Run ",
                message.run_index,
                "/",
                n_runs,
                " | seed ",
                message.seed,
                " | worker ",
                message.worker_id,
                " | duration ",
                format_duration(message.elapsed_seconds),
            )
            println("             Error: ", message.error_message)
            print_progress(
                completed,
                failed,
                n_runs,
                worker_count,
                active,
                completed_durations,
                overall_start_time,
            )
        end
    end

    return (
        completed=completed,
        failed=failed,
        completed_durations=completed_durations,
    )
end

function aggregate_iteration_statistics(results)
    isempty(results) &&
        throw(ArgumentError("At least one BO result is required."))

    n_iter = length(first(results).objective_values)
    all(
        length(result.objective_values) == n_iter &&
        length(result.best_objective_values) == n_iter
        for result in results
    ) || throw(DimensionMismatch(
        "All BO runs must contain the same number of iterations.",
    ))

    objective_matrix =
        hcat((result.objective_values for result in results)...)
    best_objective_matrix =
        hcat((result.best_objective_values for result in results)...)

    return [
        (
            iteration=iteration,
            objective_mean=mean(
                view(objective_matrix, iteration, :),
            ),
            objective_std=std(
                view(objective_matrix, iteration, :);
                corrected=false,
            ),
            best_objective_mean=mean(
                view(best_objective_matrix, iteration, :),
            ),
            best_objective_std=std(
                view(best_objective_matrix, iteration, :);
                corrected=false,
            ),
        )
        for iteration in 1:n_iter
    ]
end

function _csv_cell(value)
    value_string = string(value)
    if any(character -> character in (',', '"', '\r', '\n'), value_string)
        return "\"" *
               replace(value_string, "\"" => "\"\"") *
               "\""
    end
    return value_string
end

function write_csv(path, header, rows)
    output_path = abspath(path)
    mkpath(dirname(output_path))
    open(output_path, "w") do io
        println(io, join(_csv_cell.(header), ","))
        for row in rows
            println(io, join(_csv_cell.(row), ","))
        end
    end
    return output_path
end

function write_iteration_statistics(path, statistics, n_runs)
    rows = (
        (
            entry.iteration,
            n_runs,
            entry.objective_mean,
            entry.objective_std,
            entry.best_objective_mean,
            entry.best_objective_std,
        )
        for entry in statistics
    )
    return write_csv(
        path,
        (
            "iteration",
            "n_runs",
            "objective_mean",
            "objective_std",
            "best_objective_mean",
            "best_objective_std",
        ),
        rows,
    )
end

function write_seed_manifest(path, jobs, results=nothing)
    completed_results = isnothing(results) ?
                        Dict{Int,Any}() :
                        Dict(result.seed => result for result in results)
    rows = (
        begin
            result = get(completed_results, job.seed, nothing)
            (
                job.run_index,
                job.seed,
                abspath(job.history_csv_path),
                abspath(job.log_path),
                isnothing(result) ? "" : result.y_best,
                isnothing(result) ? "" : result.elapsed_seconds,
            )
        end
        for job in jobs
    )
    return write_csv(
        path,
        (
            "run",
            "seed",
            "history_csv",
            "log_file",
            "final_best_objective",
            "elapsed_seconds",
        ),
        rows,
    )
end

end
