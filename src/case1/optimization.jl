# Mechanically moved from struct_bayesian_optim_case_1 GD.jl.
# Function bodies and signatures are unchanged.
function sample_sobol_params(n_samples::Int, input_dim::Int)
    return QuasiMonteCarlo.sample(n_samples, input_dim, SobolSample())
end

# ---------------------------------------------------------------------------
# Sampling of the structural problem
# ---------------------------------------------------------------------------

# Calculate the deterministic displacement trajectory with inverse_struct.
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
    maxeval >= 1 || throw(ArgumentError("maxeval must be positive."))

    lower_length_scales = fill(0.02, d)
    upper_length_scales = fill(10.0, d)
    Y_vec = Float64.(vec(Y))
    scaled_gradients = gradients .* reshape(length_scales, :, 1)
    objective_variance = max(
        var(Y_vec; corrected=false),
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
    NLopt.lower_bounds!(optimizer, lower_bounds)
    NLopt.upper_bounds!(optimizer, upper_bounds)
    NLopt.maxeval!(optimizer, maxeval)
    NLopt.min_objective!(
        optimizer,
        (x, gradient) -> marginal_likelihood(x),
    )
    _, xmin, _ = NLopt.optimize(optimizer, init)

    params = exp.(xmin)
    return (
        length_scale = params[1:d],
        signal_variance = params[d + 1],
    )
end

function log_interior_weight(
    x::AbstractVector,
    lower::AbstractVector,
    upper::AbstractVector;
    strength::Real = 0.1,
    epsilon::Real = 1e-12,
)
    u = (x .- lower) ./ (upper .- lower)
    u = clamp.(u, epsilon, 1.0 - epsilon)

    factors = 4.0 .* u .* (1.0 .- u)

    return strength * sum(log.(factors .+ epsilon))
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
    parameter_dim == length(lowerBounds) ||
        throw(DimensionMismatch("parameter_dim has the wrong value."))
    negative_log_ei(u) = begin
        prior = Float64(prior_regularization_weight) *
                parameter_prior_distance(u; x_prior=x_prior)
        log_ei = log_expected_improvement(
            gp,
            u,
            y_best;
            ξ=exploration_weight,
            deterministic_offset=prior,
        )
        log_ei += log_interior_weight(
            u,
            UNIT_LOWER_BOUNDS,
            UNIT_UPPER_BOUNDS;
            strength=0.1,
        )
        return isfinite(log_ei) ? -log_ei : 1.0e100
    end
    gradient!(storage, u) =
        ForwardDiff.gradient!(storage, negative_log_ei, u)
    iterations = something(
        gd_maxiter,
        max(1, min(300, div(max(maxeval, nstarts), nstarts))),
    )
    solution = maximize_ei_sobol_multistart(
        negative_log_ei,
        gradient!,
        UNIT_LOWER_BOUNDS,
        UNIT_UPPER_BOUNDS;
        n_sobol=n_sobol,
        nstarts=nstarts,
        iterations=iterations,
        barrier_margin=1.0e-6,
    )
    return solution.x, solution.ei
end

function initial_sobol_samples(
    n_samples::Integer,
    parameter_dim::Integer,
    objective,
)
    n_samples >= 1 || throw(ArgumentError("n_samples must be at least 1."))
    X = sample_sobol_params(Int(n_samples), Int(parameter_dim))
    Y = Vector{Float64}(undef, n_samples)
    gradients = Matrix{Float64}(undef, parameter_dim, n_samples)
    for index in 1:n_samples
        evaluation = objective(collect(view(X, :, index)))
        Y[index] = evaluation.value
        gradients[:, index] .= evaluation.gradient
        println(
            "Initial sample $(index)/$(n_samples): " *
            "distance=$(evaluation.value)",
        )
    end
    return (X=X, Y=Y, gradients=gradients)
end

function run_bayesian_optimization(
    objective;
    n_initial=5,
    n_iter=30,
    exploration_weight=0.01,
    maxeval=5000,
    noise=FUNCTION_NOISE_VARIANCE,
    gradient_noise_variance=DEFAULT_GRADIENT_NOISE_VARIANCE,
    hyperparam_maxeval=100,
    prior_regularization_weight=DEFAULT_PRIOR_REGULARIZATION_WEIGHT,
    x_prior=PRIOR_PARAMETERS,
    convergence_csv_path=joinpath(
        @__DIR__,
        "..",
        "..",
        "results",
        "bo_history_1.csv",
    ),
)
    n_initial >= 1 || throw(ArgumentError("n_initial must be at least 1."))
    n_iter >= 0 || throw(ArgumentError("n_iter must be non-negative."))
    parameter_dim = length(lowerBounds)
    start_time = time()

    initial = initial_sobol_samples(n_initial, parameter_dim, objective)
    X_train = initial.X
    Y_train = initial.Y
    gradient_train = initial.gradients
    function_noise = fill(Float64(noise), n_initial)
    total_train = [
        Y_train[index] +
        Float64(prior_regularization_weight) *
        parameter_prior_distance(
            view(X_train, :, index);
            x_prior=x_prior,
        )
        for index in axes(X_train, 2)
    ]

    # Initial Sobol samples train the first GP but are not BO iterations.
    # The exported convergence history therefore starts with iteration 1.
    convergence_history = NamedTuple[]

    length_scale = fill(0.2, parameter_dim)
    signal_variance = max(
        var(Y_train; corrected=false),
        mean(abs2, gradient_train .* length_scale),
        1.0e-12,
    )
    hyperparameters = optimize_hyperparams(
        X_train,
        Y_train,
        gradient_train,
        length_scale,
        signal_variance,
        function_noise,
        gradient_noise_variance;
        maxeval=hyperparam_maxeval,
    )
    length_scale = hyperparameters.length_scale
    signal_variance = hyperparameters.signal_variance
    gp_model = build_gp(
        X_train,
        Y_train,
        gradient_train,
        length_scale,
        signal_variance,
        function_noise,
        gradient_noise_variance,
    )

    for iteration in 1:n_iter
        best_index = argmin(total_train)
        x_next, log_ei = find_next_sample(
            gp_model,
            total_train[best_index],
            parameter_dim;
            exploration_weight=exploration_weight,
            maxeval=maxeval,
            prior_regularization_weight=prior_regularization_weight,
            x_prior=x_prior,
        )
        evaluation = objective(x_next)
        y_next = evaluation.value
        total_next =
            y_next +
            Float64(prior_regularization_weight) *
            parameter_prior_distance(x_next; x_prior=x_prior)

        X_train = hcat(X_train, x_next)
        push!(Y_train, y_next)
        gradient_train = hcat(gradient_train, evaluation.gradient)
        push!(function_noise, Float64(noise))
        push!(total_train, total_next)
        push!(
            convergence_history,
            history_entry(iteration, x_next, y_next, evaluation.gradient),
        )

        if iteration % OPTIM_HYPERPARAMS == 0
            # Changed kernel hyperparameters require a full refactorization.
            hyperparameters = optimize_hyperparams(
                X_train,
                Y_train,
                gradient_train,
                length_scale,
                signal_variance,
                function_noise,
                gradient_noise_variance;
                maxeval=hyperparam_maxeval,
            )
            length_scale = hyperparameters.length_scale
            signal_variance = hyperparameters.signal_variance
            gp_model = build_gp(
                X_train,
                Y_train,
                gradient_train,
                length_scale,
                signal_variance,
                function_noise,
                gradient_noise_variance,
            )
        else
            # With fixed hyperparameters, condition the existing posterior only
            # on the newly evaluated function value and gradient.
            gp_model = condition_gradient_gp(
                gp_model,
                x_next,
                y_next,
                evaluation.gradient;
                function_noise=Float64(noise),
                gradient_noise=gradient_noise_variance,
            )
        end

        best_index = argmin(total_train)
        println(
            "Iteration $(iteration):\n objective=$(y_next)\n " *
            "total=$(total_next)\n best=$(total_train[best_index])\n " *
            "x=$(unscale(x_next))\n " *
            "best physical x=" *
            "$(unscale(view(X_train, :, best_index)))\n " *
            "logEI=$(log_ei)",
        )
    end

    best_index = argmin(total_train)
    written_csv =
        convergence_csv_path === nothing ? nothing :
        write_case1_convergence_csv(
            convergence_csv_path,
            convergence_history,
        )

    println("Total BO time: ", round(time() - start_time; digits=3), " s")
    written_csv === nothing ||
        println("Wrote convergence CSV: ", written_csv)
    return (
        x_best=unscale(vec(X_train[:, best_index])),
        x_best_scaled=vec(X_train[:, best_index]),
        y_best=total_train[best_index],
        objective_best=Y_train[best_index],
        gp=gp_model,
        X_train=X_train,
        observations=Y_train,
        gradients=gradient_train,
        prior_regularization_weight=Float64(prior_regularization_weight),
        x_prior=collect(x_prior),
        history=convergence_history,
        convergence_csv_path=written_csv,
    )
end

function find_predicted_minimum(
    gp,
    parameter_dim;
    maxeval=5000,
    prior_regularization_weight=DEFAULT_PRIOR_REGULARIZATION_WEIGHT,
    x_prior=PRIOR_PARAMETERS,
)
    maxeval >= 2 || throw(ArgumentError("maxeval must be at least 2."))
    prior_weight = Float64(prior_regularization_weight)
    unit_prior = scale_params(collect(x_prior))

    objective(u) = begin
        predicted_mean = gradient_gp_mean(gp, u)
        return predicted_mean +
               prior_weight * sum(abs2, u .- unit_prior)
    end

    global_maxeval = max(1, round(Int, 0.7 * maxeval))
    global_optimizer = NLopt.Opt(:GN_DIRECT_L_RAND, parameter_dim)
    NLopt.lower_bounds!(global_optimizer, UNIT_LOWER_BOUNDS)
    NLopt.upper_bounds!(global_optimizer, UNIT_UPPER_BOUNDS)
    NLopt.maxeval!(global_optimizer, global_maxeval)
    NLopt.min_objective!(
        global_optimizer,
        (unit_parameters, gradient) -> objective(unit_parameters),
    )
    global_value, global_minimum, global_ret =
        NLopt.optimize(global_optimizer, fill(0.5, parameter_dim))

    function gradient!(storage, unit_parameters)
        _, posterior_gradient =
            gradient_gp_mean_and_gradient(gp, unit_parameters)
        storage .=
            posterior_gradient .+
            2.0 .* prior_weight .* (unit_parameters .- unit_prior)
        return nothing
    end
    local_result = optimize(
        objective,
        gradient!,
        UNIT_LOWER_BOUNDS,
        UNIT_UPPER_BOUNDS,
        global_minimum,
        Fminbox(LBFGS()),
        Optim.Options(
            iterations=max(1, maxeval - global_maxeval),
            g_tol=1.0e-9,
        ),
    )
    local_value = Optim.minimum(local_result)
    if isfinite(local_value) && local_value <= global_value
        unit_minimum = collect(Optim.minimizer(local_result))
        minimum_value = local_value
        selected_method = :local_refinement
    else
        unit_minimum = collect(global_minimum)
        minimum_value = global_value
        selected_method = :global_direct
    end
    return (
        x_pred_min=unscale(unit_minimum),
        x_pred_min_scaled=unit_minimum,
        y_pred_min=minimum_value,
        selected_method=selected_method,
        global_ret=global_ret,
        local_converged=Optim.converged(local_result),
    )
end
