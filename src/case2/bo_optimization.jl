# Mechanically moved from struct_bayesian_optim_case_2_refactored.jl.
# Function bodies and signatures are unchanged.
function sobol_samples(n_samples::Int, input_dim::Int)
    n_samples >= 1 || throw(ArgumentError("n_samples must be at least 1."))
    input_dim >= 1 || throw(ArgumentError("input_dim must be at least 1."))
    input_dim == length(lowerBounds) ||
        throw(DimensionMismatch("input_dim must match the parameter dimension."))

    return Float64.(QuasiMonteCarlo.sample(
        n_samples,
        input_dim,
        SobolSample(),
    ))
end

# ---------------------------------------------------------------------------
# Differentiable mean response of the structural problem
# ---------------------------------------------------------------------------

function optimize_hyperparams(
    X,
    Y,
    gradients,
    length_scales,
    signal_variance,
    function_noise,
    gradient_noise;
    maxeval=100,
)
    d = length(length_scales)
    n_hyperparams = d + 1
    maxeval >= 1 ||
        throw(ArgumentError("maxeval must be positive."))
    all(value -> isfinite(value) && value > 0, length_scales) ||
        throw(ArgumentError(
            "length_scales must contain finite positive values.",
        ))
    isfinite(signal_variance) && signal_variance > 0 ||
        throw(ArgumentError(
            "signal_variance must be finite and positive.",
        ))

    # The GP input lives on the unit hypercube, hence all ARD length scales
    # are dimensionless and directly comparable across parameters.
    lower_length_scales = fill(0.02, d)
    upper_length_scales = fill(10.0, d)

    # Scale the kernel-amplitude search interval to the observed objective.
    # This remains meaningful when the definition or time horizon of the
    # trajectory objective changes.
    Y_vec = Float64.(vec(Y))
    scaled_gradients =
        gradients .* reshape(length_scales, :, 1)
    objective_variance = max(
        var(Y_vec),
        mean(abs2, scaled_gradients),
        1.0e-12,
    )
    lower_signal_variance = 1.0e-4 * objective_variance
    upper_signal_variance = 1.0e4 * objective_variance

    lower_bounds = vcat(
        log.(lower_length_scales),
        log(lower_signal_variance),
    )
    upper_bounds = vcat(
        log.(upper_length_scales),
        log(upper_signal_variance),
    )
    init = vcat(
        log.(clamp.(length_scales, lower_length_scales, upper_length_scales)),
        log(clamp(
            signal_variance,
            lower_signal_variance,
            upper_signal_variance,
        )),
    )

    # marginal negative-log-likelihood
    marginal_likelihood(log_params) = begin
        ls = exp.(log_params[1:d])
        sv = exp(log_params[d + 1])
        kernel = GradientRBFKernel(ls, sv)
        try
            gradient_gp_nll(
                X,
                Y,
                gradients,
                kernel;
                function_noise=function_noise,
                gradient_noise=gradient_noise,
            )
        catch error
            error isa PosDefException || rethrow()
            Inf
        end
    end

    optimizer = NLopt.Opt(:GN_DIRECT_L_RAND, n_hyperparams)

    # Set the bounds for the optimization of the acquisition function
    NLopt.lower_bounds!(optimizer, lower_bounds)
    NLopt.upper_bounds!(optimizer, upper_bounds)
    NLopt.maxeval!(optimizer, maxeval)

    # Define the objective function for the optimization of the marginal
    NLopt.min_objective!(optimizer, (x, grad) -> begin
        return marginal_likelihood(x)
    end
    )

    # Optimize the acquisition function to find the next point to sample
    _, xmin, _ = NLopt.optimize(optimizer, init)

    params = exp.(xmin)

    return (
        length_scale = params[1:d],
        signal_variance = params[d + 1],
    )
end

function find_next_sample(
    gp,
    y_best,
    parameter_dim;
    exploration_weight=0.01,
    maxeval=2000,
    n_sobol=10_000,
    nstarts=20,
    gd_maxiter=nothing,
    prior_regularization_weight=DEFAULT_PRIOR_REGULARIZATION_WEIGHT,
    x_prior=PRIOR_PARAMETERS,
)
    length(lowerBounds) == parameter_dim ||
        throw(DimensionMismatch("parameter_dim must match the number of structural parameters."))

    unit_lower = zeros(parameter_dim)
    unit_upper = ones(parameter_dim)

    negative_ei(u) = begin
        deterministic_offset = prior_penalty(
            u;
            prior_regularization_weight=prior_regularization_weight,
            x_prior=scale_params(x_prior),
        )
        logEI = log_expected_improvement(
            gp,
            u,
            y_best;
            ξ=exploration_weight,
            deterministic_offset=deterministic_offset,
        )
        logEI += log_interior_penalty(u; strength=0.1)

        return isfinite(logEI) ? -logEI : 1.0e100
    end

    negative_ei_gradient!(storage, u) =
        ForwardDiff.gradient!(storage, negative_ei, u)

    iterations = something(gd_maxiter, max(1, min(300, div(max(maxeval, nstarts), nstarts))))
    solution = maximize_ei_sobol_multistart(
        negative_ei,
        negative_ei_gradient!,
        unit_lower,
        unit_upper;
        n_sobol=n_sobol,
        nstarts=nstarts,
        iterations=iterations,
    )

    x_next = solution.x
    ei_next = solution.ei

    return x_next, ei_next
end

function initial_sobol_samples(
    n_samples::Integer,
    parameter_dim::Integer,
    objective,
)
    X = sobol_samples(Int(n_samples), Int(parameter_dim))
    Y = Vector{Float64}(undef, n_samples)
    X_grad = Matrix{Float64}(undef, parameter_dim, n_samples)
    X_noise = Vector{Float64}(undef, n_samples)
    X_grad_noise = Matrix{Float64}(undef, parameter_dim, n_samples)
    best_y = Inf
    best_x = nothing

    for i in 1:n_samples
        unit_parameters = collect(X[:, i])
        eval = objective(unit_parameters)
        Y[i] = eval.value
        X_grad[:, i] .= eval.gradient
        X_noise[i] = eval.value_variance
        X_grad_noise[:, i] .= eval.gradient_variance
        println(
            "Initial sample $(i)/$(n_samples): " *
            "distance=$(eval.value), " *
            "function-value estimator variance=$(eval.value_variance)",
        )

        if Y[i] < best_y
            best_y = Y[i]
            best_x = copy(unit_parameters)
        end
    end

    return (
        X = X,
        Y = Y,
        X_grad = X_grad,
        X_noise = X_noise,
        X_grad_noise = X_grad_noise,
        best_x = best_x,
        best_y = best_y,
    )
end


# Performs the fitting of the GP
function run_bayesian_optimization(
    objective;
    n_initial=5,
    n_iter=30,
    exploration_weight=0.01,
    maxeval=5000,
    prior_regularization_weight=DEFAULT_PRIOR_REGULARIZATION_WEIGHT,
    x_prior=PRIOR_PARAMETERS,
    hyperparam_maxeval=100,
    convergence_csv_path=joinpath(
        @__DIR__,
        "..",
        "..",
        "results",
        "bo_history_2.csv",
    ),
)
    bo_start_time = time()

    parameter_dim = length(lowerBounds)

    # All GP inputs live on the unit hypercube. The initialization helper
    # generates the Sobol points and evaluates their objectives, gradients,
    # and empirical observation variances.
    initial_evaluations = initial_sobol_samples(
        n_initial,
        parameter_dim,
        objective,
    )
    X_train = initial_evaluations.X
    Y_train = initial_evaluations.Y
    gradient_train = initial_evaluations.X_grad
    noise_train = initial_evaluations.X_noise
    gradient_noise_train = initial_evaluations.X_grad_noise
    best_x = initial_evaluations.best_x
    best_y = initial_evaluations.best_y

    # Initial Sobol samples train the first GP but are not BO iterations.
    # The exported convergence history therefore starts with iteration 1.
    convergence_history = NamedTuple[]

    # Initialize and fit dimensionless ARD length scales on [0, 1]^d.
    length_scale = fill(0.2, parameter_dim)
    signal_variance = max(
        var(Float64.(Y_train)),
        mean(abs2, gradient_train .* length_scale),
        1.0e-12,
    )

    # the BO loop
    #------------------------------------------------------------------
    gp_model = nothing
    for iter in 0:n_iter-1
        # Refit joint GP hyperparameters periodically.
        if iter % OPTIM_HYPERPARAMS == 0
            hyperparams = optimize_hyperparams(
                X_train,
                Y_train,
                gradient_train,
                length_scale,
                signal_variance,
                noise_train,
                gradient_noise_train;
                maxeval=hyperparam_maxeval,
            )
            length_scale = hyperparams.length_scale
            signal_variance = hyperparams.signal_variance
            gp_model = build_gp(
                X_train,
                Y_train,
                gradient_train,
                length_scale,
                signal_variance,
                noise_train,
                gradient_noise_train,
            )
        end

        x_next, ei_next = find_next_sample(
            gp_model,
            best_y,
            parameter_dim;
            exploration_weight=exploration_weight,
            maxeval=maxeval,
            prior_regularization_weight=prior_regularization_weight,
            x_prior=x_prior,
        )
        eval = objective(x_next)
        y_next = eval.value
        X_train = hcat(X_train, x_next)
        push!(Y_train, eval.value)
        gradient_train = hcat(
            gradient_train,
            eval.gradient,
        )
        push!(noise_train, eval.value_variance)
        gradient_noise_train = hcat(
            gradient_noise_train,
            eval.gradient_variance,
        )

        gp_model = build_gp(
            X_train,
            Y_train,
            gradient_train,
            length_scale,
            signal_variance,
            noise_train,
            gradient_noise_train,
        )

        if y_next < best_y
            best_y = y_next
            best_x = copy(x_next)
        end

        print_case2_iteration(
            iter,
            eval.value,
            eval.gradient,
            eval.value_variance,
            y_next,
            best_y,
            unscale(x_next),
            unscale(best_x),
            ei_next,
        )
        push!(
            convergence_history,
            (
                iteration=iter + 1,
                physical_parameters=collect(unscale(x_next)),
                objective_value=eval.value,
                physical_gradient=collect(
                    physical_parameter_gradient(eval.gradient),
                ),
            ),
        )
        println()
    end
    #------------------------------------------------------------------

    total_seconds = time() - bo_start_time
    written_convergence_csv_path =
        convergence_csv_path === nothing ? nothing :
        write_case2_convergence_csv(
            convergence_csv_path,
            convergence_history,
        )

    println("Total BO time: ", round(total_seconds; digits=3), " s")
    if written_convergence_csv_path !== nothing
        println(
            "Wrote convergence CSV: ",
            written_convergence_csv_path,
        )
    end

    return (
        x_best = unscale(best_x),
        x_best_scaled = best_x,
        y_best = best_y,
        gp = gp_model,
        observations = Y_train,
        observation_variances = noise_train,
        gradients = gradient_train,
        gradient_variances = gradient_noise_train,
        prior_regularization_weight = Float64(prior_regularization_weight),
        x_prior = collect(x_prior),
        convergence_csv_path = written_convergence_csv_path,
    )
end

# Predict the minimum of the GP posterior mean
function find_predicted_minimum(
    gp,
    parameter_dim;
    maxeval=5000,
)
    maxeval >= 2 ||
        throw(ArgumentError("maxeval must be at least 2."))

    unit_lower = zeros(parameter_dim)
    unit_upper = ones(parameter_dim)

    objective(u) = gradient_gp_mean(gp, u)

    # Stage 1: global DIRECT search
    global_maxeval = max(1, round(Int, 0.7 * maxeval))
    global_optimizer =
        NLopt.Opt(:GN_DIRECT_L_RAND, parameter_dim)

    NLopt.lower_bounds!(global_optimizer, unit_lower)
    NLopt.upper_bounds!(global_optimizer, unit_upper)
    NLopt.maxeval!(global_optimizer, global_maxeval)
    NLopt.min_objective!(
        global_optimizer,
        (u, gradient) -> objective(u),
    )

    global_value, global_minimum, global_ret =
        NLopt.optimize(
            global_optimizer,
            fill(0.5, parameter_dim),
        )

    # Stage 2: gradient-based local refinement
    function objective_gradient!(storage, u)
        _, posterior_gradient =
            gradient_gp_mean_and_gradient(gp, u)
        storage .= posterior_gradient
        return nothing
    end

    local_iterations = max(1, maxeval - global_maxeval)
    local_result = Optim.optimize(
        objective,
        objective_gradient!,
        unit_lower,
        unit_upper,
        global_minimum,
        Fminbox(LBFGS()),
        Optim.Options(
            iterations=local_iterations,
            g_tol=1.0e-9,
        ),
    )

    local_minimum = Optim.minimizer(local_result)
    local_value = Optim.minimum(local_result)

    # Keep DIRECT result if the local optimization failed.
    if isfinite(local_value) && local_value <= global_value
        unit_minimum = collect(local_minimum)
        minimum_value = local_value
        selected_method = :local_refinement
    else
        unit_minimum = collect(global_minimum)
        minimum_value = global_value
        selected_method = :global_direct
    end

    return (
        x_pred_min = unscale(unit_minimum),
        x_pred_min_scaled = unit_minimum,
        y_pred_min = minimum_value,
        selected_method = selected_method,
        global_ret = global_ret,
        local_converged = Optim.converged(local_result),
        local_iterations = Optim.iterations(local_result),
    )
end

