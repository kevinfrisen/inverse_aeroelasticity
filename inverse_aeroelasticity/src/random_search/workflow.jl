"""
    run_random_search(objective; n_iterations=100, seed=2026, evaluation_callback=nothing)

Evaluate `objective(physical_parameters)` exactly once per sampled candidate.
The objective must return a finite real scalar. Sampling is completed before
evaluation so objective/callback randomness cannot change later candidates.
No initial design or extra final evaluation is added to `n_iterations`.

Return all normal, unit and physical candidates, objective and running-best
values, timings, and the best physical candidate. Ties retain the first
candidate. Objective errors and invalid values propagate to the caller;
failed evaluations are never silently replaced by additional draws.
"""
function run_random_search(
    objective;
    n_iterations::Integer = 100,
    seed::Integer = 2026,
    evaluation_callback = nothing,
)
    started = time_ns()
    seed_value = _validated_seed(seed)
    samples = sample_parameters(n_iterations; seed = seed_value)
    count = Int(n_iterations)
    values = Vector{Float64}(undef, count)
    best_values = similar(values)
    evaluation_seconds = similar(values)
    iteration_seconds = similar(values)
    best_value = Inf
    best_index = 0

    for index in 1:count
        iteration_started = time_ns()
        # An objective may mutate its argument without altering the recorded
        # design or the coordinates later supplied to callbacks.
        physical = copy(@view samples.physical_parameters[:, index])
        evaluation_started = time_ns()
        result = objective(physical)
        evaluation_seconds[index] = (time_ns() - evaluation_started) / 1.0e9
        result isa Real || throw(ArgumentError(
            "Objective at candidate $index must return a real scalar.",
        ))
        value = Float64(result)
        isfinite(value) || throw(ArgumentError(
            "Objective at candidate $index returned a non-finite value.",
        ))
        values[index] = value
        if value < best_value
            best_value = value
            best_index = index
        end
        best_values[index] = best_value
        # Per-iteration timing covers candidate evaluation and bookkeeping;
        # elapsed time additionally includes design generation and callbacks.
        iteration_seconds[index] = (time_ns() - iteration_started) / 1.0e9
        if evaluation_callback !== nothing
            evaluation_callback((
                evaluation = index,
                normal_parameters = copy(@view samples.normal_parameters[:, index]),
                unit_parameters = copy(@view samples.unit_parameters[:, index]),
                physical_parameters = copy(@view samples.physical_parameters[:, index]),
                value = value,
                best_value = best_value,
                best_physical_parameters = copy(@view samples.physical_parameters[:, best_index]),
                evaluation_seconds = evaluation_seconds[index],
                iteration_seconds = iteration_seconds[index],
                elapsed_seconds = (time_ns() - started) / 1.0e9,
            ))
        end
    end

    return merge(samples, (
        values = values,
        best_values = best_values,
        best_index = best_index,
        x_best = copy(@view samples.physical_parameters[:, best_index]),
        y_best = best_value,
        evaluation_seconds = evaluation_seconds,
        iteration_seconds = iteration_seconds,
        elapsed_seconds = (time_ns() - started) / 1.0e9,
        seed = seed_value,
        n_iterations = count,
    ))
end
