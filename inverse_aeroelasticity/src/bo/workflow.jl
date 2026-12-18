include(joinpath(@__DIR__, "..", "output", "bo_training.jl"))

# Identical BO design for the mean-only and sampled objectives.
function sobol_unit_samples(n_samples::Integer, dimension::Integer)
    return Float64.(QuasiMonteCarlo.sample(
        Int(n_samples),
        Int(dimension),
        SobolSample(),
    ))
end

function _gp_noise_variances(value_variances, noise_hyperparameters)
    noise_hyperparameters === nothing && return value_variances
    return fill(noise_hyperparameters.function_noise_variance, length(value_variances))
end

function optimize_gp_hyperparameters(
    X,
    values,
    length_scales,
    signal_variance,
    value_variances;
    maxeval::Integer = 100,
    optimize_noise::Bool = false,
    noise_hyperparameters = nothing,
    wide_hyperparameter_bounds::Bool = false,
    nstarts::Integer = 1,
    rng_seed::Integer = 0,
    initial_step::Real = 0.5,
    xtol_rel::Real = 1.0e-8,
    ftol_rel::Real = 1.0e-9,
)
    maxeval >= 1 && nstarts >= 1 && rng_seed >= 0 ||
        throw(ArgumentError("GP budgets must be positive and the GP RNG seed nonnegative."))
    for (name, value) in ((:initial_step, initial_step), (:xtol_rel, xtol_rel), (:ftol_rel, ftol_rel))
        isfinite(value) && value > 0 || throw(ArgumentError("$name must be finite and positive."))
    end
    dimension = length(length_scales)
    # All optimized parameters are strictly positive in log coordinates.
    # The wide experiment approximates the requested zero lower bound by 1e-12.
    lower_length_scales = fill(wide_hyperparameter_bounds ? 1.0e-12 : 0.02, dimension)
    upper_length_scales = fill(wide_hyperparameter_bounds ? 1.0e5 : 10.0, dimension)
    objective_variance = max(
        length(values) > 1 ? var(Float64.(values)) : 0.0,
        1.0e-12,
    )
    lower_signal_variance = wide_hyperparameter_bounds ? 1.0e-12 : 1.0e-4 * objective_variance
    upper_signal_variance = wide_hyperparameter_bounds ? 1.0e5 : 1.0e4 * objective_variance
    if !wide_hyperparameter_bounds && isfinite(signal_variance) && signal_variance > 0
        # Data-scaled bounds move at refits; keep the incumbent feasible.
        lower_signal_variance = min(lower_signal_variance, signal_variance)
        upper_signal_variance = max(upper_signal_variance, signal_variance)
    end
    physical_lower = vcat(lower_length_scales, lower_signal_variance)
    physical_upper = vcat(upper_length_scales, upper_signal_variance)
    initial_parameters = Float64[length_scales..., signal_variance]
    if optimize_noise
        # Bounds cover near-interpolation through noise above the observed variation.
        initial_noise = noise_hyperparameters === nothing ? mean(value_variances) :
            noise_hyperparameters.function_noise_variance
        noise_scale = max(objective_variance, initial_noise)
        lower_noise = wide_hyperparameter_bounds ? 1.0e-12 : 1.0e-12 * noise_scale
        if !wide_hyperparameter_bounds && initial_noise > 0
            lower_noise = min(lower_noise, initial_noise)
        end
        push!(physical_lower, lower_noise)
        push!(physical_upper, wide_hyperparameter_bounds ? 1.0e5 : 1.0e2 * noise_scale)
        push!(initial_parameters, initial_noise)
    end
    lower = log.(physical_lower)
    upper = log.(physical_upper)
    initial = log.(clamp.(initial_parameters, physical_lower, physical_upper))
    # exp(log(bound)) can land one floating-point step outside the physical box.
    to_physical(log_parameters) = clamp.(exp.(log_parameters), physical_lower, physical_upper)
    fitted_noise(parameters) = optimize_noise ? (function_noise_variance = parameters[end],) : nothing
    function negative_log_marginal_likelihood(log_parameters)
        physical_parameters = to_physical(log_parameters)
        all(value -> isfinite(value) && value > 0, physical_parameters) ||
            return Inf
        kernel = ARDRBFKernel(
            physical_parameters[1:dimension],
            physical_parameters[dimension + 1],
        )
        function_noise = _gp_noise_variances(
            value_variances, fitted_noise(physical_parameters),
        )
        try
            nll = gp_nll(
                X,
                values,
                kernel;
                function_noise = function_noise,
            )
            return isfinite(nll) ? nll : Inf
        catch error
            error isa PosDefException || rethrow()
            return Inf
        end
    end

    # Seed restarts independently of the objective and the acquisition search.
    seed_bits = UInt64(rng_seed)
    rng = MersenneTwister(UInt32[
        UInt32(seed_bits & 0xffffffff), UInt32(seed_bits >> 32), UInt32(length(values)),
    ])
    best_parameters = copy(initial)
    best_nll = negative_log_marginal_likelihood(initial)
    best_return_code = :INCUMBENT_RETAINED
    best_restart = 0
    restart_records = NamedTuple[]
    for restart in 1:nstarts
        start = restart == 1 ? copy(initial) : iseven(restart) ?
            clamp.(initial .+ 2.0 .* randn(rng, length(initial)), lower, upper) :
            lower .+ (upper .- lower) .* rand(rng, length(initial))
        optimizer = NLopt.Opt(:LN_BOBYQA, length(initial))
        NLopt.lower_bounds!(optimizer, lower)
        NLopt.upper_bounds!(optimizer, upper)
        NLopt.maxeval!(optimizer, Int(maxeval))
        NLopt.initial_step!(optimizer, fill(Float64(initial_step), length(initial)))
        NLopt.xtol_rel!(optimizer, Float64(xtol_rel))
        NLopt.ftol_rel!(optimizer, Float64(ftol_rel))
        function objective(parameters, _)
            nll = negative_log_marginal_likelihood(parameters)
            if isfinite(nll) && nll < best_nll
                best_nll = nll
                best_parameters = copy(parameters)
                best_restart = restart
            end
            return nll
        end
        # Score every start even when a very small optimizer budget stops
        # before its first evaluation, retaining the original incumbent.
        objective(start, nothing)
        NLopt.min_objective!(optimizer, objective)
        _, optimum, return_code = NLopt.optimize(optimizer, start)
        objective(optimum, nothing)
        best_restart == restart && (best_return_code = return_code)
        push!(restart_records, (
            restart = restart, return_code = return_code,
            evaluations = NLopt.numevals(optimizer), best_nll = best_nll,
        ))
    end
    isfinite(best_nll) || error("No finite GP hyperparameter likelihood was found.")
    optimized = to_physical(best_parameters)
    return (
        length_scales = optimized[1:dimension],
        signal_variance = optimized[dimension + 1],
        noise_hyperparameters = fitted_noise(optimized),
        return_code = best_return_code,
        nll = best_nll, best_restart = best_restart, restart_records = restart_records,
    )
end

function select_next_unit_parameters(
    gp,
    best_value::Real;
    exploration_weight::Real = 0.0,
    prior_regularization_weight::Real = 3.0e-3,
    prior_parameters = PRIOR_PARAMETERS,
    n_sobol::Integer = 10_000,
    nstarts::Integer = 20,
    local_iterations::Integer = 300,
)
    dimension = length(LOWER_BOUNDS)
    unit_prior = scale_material_parameters(collect(prior_parameters))

    function negative_log_acquisition(unit_parameters)
        deterministic_offset = prior_penalty(
            unit_parameters;
            prior_regularization_weight =
                prior_regularization_weight,
            x_prior = unit_prior,
        )
        log_acquisition = log_expected_improvement(
            gp,
            unit_parameters,
            best_value;
            ξ = exploration_weight,
            deterministic_offset = deterministic_offset,
        )
        log_acquisition += log_interior_penalty(
            unit_parameters;
            strength = 0.1,
        )
        return isfinite(log_acquisition) ?
            -log_acquisition : 1.0e100
    end

    acquisition_backend = DI.AutoForwardDiff()
    acquisition_preparation = DI.prepare_gradient(
        negative_log_acquisition,
        acquisition_backend,
        unit_prior,
    )
    gradient! = (storage, unit_parameters) -> DI.gradient!(
        negative_log_acquisition,
        storage,
        acquisition_preparation,
        acquisition_backend,
        unit_parameters,
    )
    solution = maximize_ei_sobol_multistart(
        negative_log_acquisition,
        gradient!,
        zeros(dimension),
        ones(dimension);
        n_sobol = Int(n_sobol),
        nstarts = Int(nstarts),
        iterations = Int(local_iterations),
    )
    solution.x === nothing && error(
        "The acquisition optimization did not produce a finite point.",
    )
    return (
        unit_parameters = collect(solution.x),
        log_acquisition = solution.ei,
        # Diagnose the selected point with the same GP/incumbent used for
        # selection, without either the parameter prior or interior penalty.
        log_ei = log_expected_improvement(
            gp, solution.x, best_value; ξ = exploration_weight,
        ),
    )
end

function _validate_objective_result(result)
    isfinite(result.value) || error(
        "The objective returned a non-finite value.",
    )
    isfinite(result.value_variance) && result.value_variance >= 0 ||
        error("The objective returned an invalid value variance.")
    if hasproperty(result, :mean_distance)
        isfinite(result.mean_distance) || error(
            "The objective returned a non-finite mean distance.",
        )
    end
    return result
end

function _notify_bo_evaluation(
    callback,
    result,
    unit_parameters;
    phase,
    evaluation,
    bo_iteration,
    best_value,
    incumbent_mean_distance,
    best_evaluated_mean_distance,
    evaluation_seconds,
    iteration_seconds,
    elapsed_seconds,
    log_acquisition = NaN,
    log_ei = NaN,
    gp_noise_variance = NaN,
)
    callback === nothing && return nothing
    # Copies keep a logging callback from changing the BO training arrays.
    callback((
        phase = phase,
        evaluation = evaluation,
        bo_iteration = bo_iteration,
        unit_parameters = collect(unit_parameters),
        physical_parameters = collect(unscale_material_parameters(unit_parameters)),
        value = result.value,
        mean_distance = get(result, :mean_distance, result.value),
        value_variance = result.value_variance,
        n_distance_samples = result.n_distance_samples,
        best_value = best_value,
        incumbent_mean_distance = incumbent_mean_distance,
        best_evaluated_mean_distance = best_evaluated_mean_distance,
        evaluation_seconds = evaluation_seconds,
        iteration_seconds = iteration_seconds,
        elapsed_seconds = elapsed_seconds,
        log_acquisition = log_acquisition,
        log_ei = log_ei,
        gp_noise_variance = gp_noise_variance,
    ))
    return nothing
end

"""
    run_function_bayesian_optimization(objective; kwargs...)

Run the shared BO using only function observations and an ARD-RBF kernel.
`initial_unit_parameters` optionally
supplies a `4 × n_initial` design in unit coordinates; otherwise the existing
deterministic Sobol design is used. `evaluation_callback(event)` receives one
event per initial/BO evaluation before its checkpoint is written. Event
iteration times exclude the current callback/checkpoint I/O; elapsed time
includes all previous BO work. Neither option changes the objective or GP
statistics. `optimize_noise=true` additionally fits a shared function noise
variance at each hyperparameter refit. This is returned as
`noise_hyperparameters`; the observation variance arrays and callback
`value_variance` retain the original objective-supplied statistics. The
BOBYQA fit starts at the current hyperparameters. Additional starts alternate
between nearby and box-wide points drawn using `hyperparameter_seed` and the
observation count. With `wide_hyperparameter_bounds=true`, BOBYQA searches
the same physical bounds [1e-12, 1e5] for every parameter in log coordinates.
BO events
also report `log_ei` before adding the new observation, without parameter-prior
or interior penalties, and `gp_noise_variance`: the fitted shared noise or,
when noise is not fitted, this observation's variance used in the GP. It excludes
numerical jitter. Both diagnostics are NaN during initial sampling, before the
first GP fit; `log_acquisition` retains the penalized selection value.
"""
function run_function_bayesian_optimization(
    objective;
    n_initial::Integer = 25,
    initial_unit_parameters = nothing,
    evaluation_callback = nothing,
    n_iterations::Integer = 100,
    exploration_weight::Real = 0.0,
    prior_regularization_weight::Real = 3.0e-3,
    prior_parameters = PRIOR_PARAMETERS,
    hyperparameter_refit_interval::Integer = 10,
    hyperparameter_maxeval::Integer = 100,
    wide_hyperparameter_bounds::Bool = false,
    hyperparameter_starts::Integer = 1,
    hyperparameter_seed::Integer = 0,
    hyperparameter_initial_step::Real = 0.5,
    hyperparameter_xtol_rel::Real = 1.0e-8,
    hyperparameter_ftol_rel::Real = 1.0e-9,
    optimize_noise::Bool = false,
    acquisition_sobol_points::Integer = 10_000,
    acquisition_starts::Integer = 20,
    acquisition_local_iterations::Integer = 50,
    convergence_csv_path = nothing,
    checkpoint_file = nothing,
)
    dimension = length(LOWER_BOUNDS)
    start_time = time()
    start_nanoseconds = time_ns()
    X = if initial_unit_parameters === nothing
        sobol_unit_samples(n_initial, dimension)
    else
        size(initial_unit_parameters) == (dimension, n_initial) ||
            throw(DimensionMismatch(
                "Initial unit parameters must have size ($dimension, $n_initial).",
            ))
        all(value -> isfinite(value) && 0 <= value <= 1,
            initial_unit_parameters) || throw(ArgumentError(
            "Initial unit parameters must be finite and inside [0, 1].",
        ))
        Matrix{Float64}(initial_unit_parameters)
    end
    values = Vector{Float64}(undef, n_initial)
    value_variances = Vector{Float64}(undef, n_initial)

    # The incumbent is the raw distance in both cases. The deterministic
    # parameter-prior penalty affects
    # candidate selection only through the expected-improvement mean offset.
    best_value = Inf
    best_unit_parameters = nothing
    incumbent_mean_distance = Inf
    best_evaluated_mean_distance = Inf
    for sample_index in 1:n_initial
        evaluation_start_nanoseconds = time_ns()
        evaluation = _validate_objective_result(
            objective(collect(@view X[:, sample_index])),
        )
        evaluation_seconds = Float64(time_ns() - evaluation_start_nanoseconds) / 1.0e9
        values[sample_index] = evaluation.value
        value_variances[sample_index] = evaluation.value_variance
        if evaluation.value < best_value
            best_value = evaluation.value
            best_unit_parameters = copy(@view X[:, sample_index])
            incumbent_mean_distance = get(evaluation, :mean_distance, evaluation.value)
        end
        best_evaluated_mean_distance = min(
            best_evaluated_mean_distance,
            get(evaluation, :mean_distance, evaluation.value),
        )
        println(
            "Initial parameter point $sample_index/$n_initial: distance = ",
            evaluation.value,
            ", observation variance",
            " (n = $(evaluation.n_distance_samples))",
            " = ",
            evaluation.value_variance,
        )
        _notify_bo_evaluation(
            evaluation_callback,
            evaluation,
            @view(X[:, sample_index]);
            phase = :initial,
            evaluation = sample_index,
            bo_iteration = 0,
            best_value = best_value,
            incumbent_mean_distance = incumbent_mean_distance,
            best_evaluated_mean_distance = best_evaluated_mean_distance,
            evaluation_seconds = evaluation_seconds,
            iteration_seconds = Float64(time_ns() - evaluation_start_nanoseconds) / 1.0e9,
            elapsed_seconds = Float64(time_ns() - start_nanoseconds) / 1.0e9,
        )
        _write_training_checkpoint(
            checkpoint_file,
            :initial_sampling,
            @view(X[:, 1:sample_index]),
            @view(values[1:sample_index]),
            @view(value_variances[1:sample_index]),
            best_unit_parameters,
            best_value,
        )
    end

    length_scales = fill(0.2, dimension)
    signal_variance = max(
        length(values) > 1 ? var(values) : 0.0,
        1.0e-12,
    )
    hyperparameters = optimize_gp_hyperparameters(
        X,
        values,
        length_scales,
        signal_variance,
        value_variances;
        maxeval = hyperparameter_maxeval,
        optimize_noise = optimize_noise,
        wide_hyperparameter_bounds = wide_hyperparameter_bounds,
        nstarts = hyperparameter_starts,
        rng_seed = hyperparameter_seed, initial_step = hyperparameter_initial_step,
        xtol_rel = hyperparameter_xtol_rel, ftol_rel = hyperparameter_ftol_rel,
    )
    length_scales = hyperparameters.length_scales
    signal_variance = hyperparameters.signal_variance
    noise_hyperparameters = hyperparameters.noise_hyperparameters
    optimize_noise && println("Fitted GP noise variances: ", noise_hyperparameters)
    gp = build_gp(
        X,
        values,
        length_scales,
        signal_variance,
        _gp_noise_variances(value_variances, noise_hyperparameters),
    )
    _write_training_checkpoint(
        checkpoint_file,
        :initial_model,
        X,
        values,
        value_variances,
        best_unit_parameters,
        best_value;
        length_scales = length_scales,
        signal_variance = signal_variance,
        noise_hyperparameters = noise_hyperparameters,
        gp_jitter = gp.jitter,
    )
    history = NamedTuple[]
    completed_iteration_nanoseconds = UInt64(0)

    for iteration in 1:n_iterations
        iteration_start_nanoseconds = time_ns()
        if iteration > 1 &&
           (iteration - 1) % hyperparameter_refit_interval == 0
            hyperparameters = optimize_gp_hyperparameters(
                X,
                values,
                length_scales,
                signal_variance,
                value_variances;
                maxeval = hyperparameter_maxeval,
                optimize_noise = optimize_noise,
                noise_hyperparameters = noise_hyperparameters,
                wide_hyperparameter_bounds = wide_hyperparameter_bounds,
                nstarts = hyperparameter_starts,
                rng_seed = hyperparameter_seed, initial_step = hyperparameter_initial_step,
                xtol_rel = hyperparameter_xtol_rel, ftol_rel = hyperparameter_ftol_rel,
            )
            length_scales = hyperparameters.length_scales
            signal_variance = hyperparameters.signal_variance
            noise_hyperparameters = hyperparameters.noise_hyperparameters
            optimize_noise && println("Fitted GP noise variances: ", noise_hyperparameters)
            gp = build_gp(
                X,
                values,
                length_scales,
                signal_variance,
                _gp_noise_variances(value_variances, noise_hyperparameters),
            )
        end

        acquisition = select_next_unit_parameters(
            gp,
            best_value;
            exploration_weight = exploration_weight,
            prior_regularization_weight =
                prior_regularization_weight,
            prior_parameters = prior_parameters,
            n_sobol = acquisition_sobol_points,
            nstarts = acquisition_starts,
            local_iterations = acquisition_local_iterations,
        )
        unit_parameters = acquisition.unit_parameters
        evaluation_start_nanoseconds = time_ns()
        evaluation = _validate_objective_result(
            objective(unit_parameters),
        )
        evaluation_seconds = Float64(time_ns() - evaluation_start_nanoseconds) / 1.0e9
        gp_noise_variance = noise_hyperparameters === nothing ?
            evaluation.value_variance : noise_hyperparameters.function_noise_variance

        X = hcat(X, unit_parameters)
        push!(values, evaluation.value)
        push!(value_variances, evaluation.value_variance)
        # Rebuild in both cases, including the empirical constant GP mean.
        gp = build_gp(
            X,
            values,
            length_scales,
            signal_variance,
            _gp_noise_variances(value_variances, noise_hyperparameters),
        )

        if evaluation.value < best_value
            best_value = evaluation.value
            best_unit_parameters = copy(unit_parameters)
            incumbent_mean_distance = get(evaluation, :mean_distance, evaluation.value)
        end
        best_evaluated_mean_distance = min(
            best_evaluated_mean_distance,
            get(evaluation, :mean_distance, evaluation.value),
        )
        physical_parameters =
            unscale_material_parameters(unit_parameters)
        println("Iteration $iteration:")
        println("  current distance = ", evaluation.value)
        println("  best distance = ", best_value)
        println("  current parameters = ", physical_parameters)
        println(
            "  observation variance",
            " (n = $(evaluation.n_distance_samples))",
            " = ",
            evaluation.value_variance,
        )
        println(
            "  penalized log acquisition = ",
            acquisition.log_acquisition,
        )
        push!(history, (
            iteration = iteration,
            physical_parameters = collect(physical_parameters),
            objective_value = evaluation.value,
            noise_hyperparameters = noise_hyperparameters,
            gp_jitter = gp.jitter,
        ))
        _notify_bo_evaluation(
            evaluation_callback,
            evaluation,
            unit_parameters;
            phase = :bo,
            evaluation = n_initial + iteration,
            bo_iteration = iteration,
            best_value = best_value,
            incumbent_mean_distance = incumbent_mean_distance,
            best_evaluated_mean_distance = best_evaluated_mean_distance,
            evaluation_seconds = evaluation_seconds,
            iteration_seconds = Float64(time_ns() - iteration_start_nanoseconds) / 1.0e9,
            elapsed_seconds = Float64(time_ns() - start_nanoseconds) / 1.0e9,
            log_acquisition = acquisition.log_acquisition,
            log_ei = acquisition.log_ei,
            gp_noise_variance = gp_noise_variance,
        )
        # Persist every completed expensive BO iteration atomically. A later
        # solver failure therefore does not discard the existing history.
        _write_training_checkpoint(
            checkpoint_file,
            :bo_iteration,
            X,
            values,
            value_variances,
            best_unit_parameters,
            best_value;
            length_scales = length_scales,
            signal_variance = signal_variance,
            noise_hyperparameters = noise_hyperparameters,
            gp_jitter = gp.jitter,
        )
        iteration_nanoseconds = time_ns() - iteration_start_nanoseconds
        completed_iteration_nanoseconds += iteration_nanoseconds
        iteration_seconds = Float64(iteration_nanoseconds) / 1.0e9
        average_iteration_seconds =
            Float64(completed_iteration_nanoseconds) /
            (1.0e9 * iteration)
        println(
            "  iteration time = ",
            round(iteration_seconds; digits = 3),
            " s",
        )
        println(
            "  average iteration time = ",
            round(average_iteration_seconds; digits = 3),
            " s",
        )
    end

    written_csv = convergence_csv_path === nothing ? nothing :
        write_convergence_csv(convergence_csv_path, history)
    return (
        x_best = unscale_material_parameters(best_unit_parameters),
        x_best_scaled = best_unit_parameters,
        y_best = best_value,
        gp = gp,
        observations = values,
        observation_variances = value_variances,
        X = X,
        history = history,
        length_scales = length_scales,
        signal_variance = signal_variance,
        noise_hyperparameters = noise_hyperparameters,
        prior_regularization_weight =
            Float64(prior_regularization_weight),
        prior_parameters = collect(prior_parameters),
        convergence_csv_path = written_csv,
        checkpoint_file = checkpoint_file === nothing ? nothing :
            abspath(checkpoint_file),
        elapsed_seconds = time() - start_time,
    )
end

"""Minimize the raw GP mean in unit coordinates with a bounded BOBYQA search."""
function find_surrogate_minimum(gp; maxeval::Integer = 5_000)
    maxeval >= 1 || throw(ArgumentError("maxeval must be positive."))
    dimension = length(LOWER_BOUNDS)
    best_point = fill(0.5, dimension)
    best_value = Inf
    function objective(point, _)
        value = gp_mean(gp, point)
        if isfinite(value) && value < best_value
            best_value = value
            best_point = copy(point)
        end
        return value
    end

    # Start near the lowest predicted mean, including narrow basins at observations.
    # Screening and local optimization share one budget of GP evaluations.
    screening_budget = div(maxeval, 2)
    n_observations = min(size(gp.X, 2), screening_budget)
    for i in 1:n_observations
        objective(clamp.(gp.X[:, i], 0.0, 1.0), nothing)
    end
    n_sobol = screening_budget - n_observations
    if n_sobol > 0
        for point in eachcol(sobol_unit_samples(n_sobol, dimension))
            objective(point, nothing)
        end
    end

    optimizer = NLopt.Opt(:LN_BOBYQA, dimension)
    NLopt.lower_bounds!(optimizer, zeros(dimension))
    NLopt.upper_bounds!(optimizer, ones(dimension))
    NLopt.xtol_rel!(optimizer, 1.0e-8)
    NLopt.maxeval!(optimizer, Int(maxeval - screening_budget))
    NLopt.min_objective!(optimizer, objective)
    _, _, return_code = NLopt.optimize(optimizer, best_point)
    isfinite(best_value) || error("No finite GP mean was found.")
    return (
        x_pred_min = unscale_material_parameters(best_point),
        x_pred_min_scaled = best_point,
        y_pred_min = best_value,
        return_code = return_code,
    )
end
