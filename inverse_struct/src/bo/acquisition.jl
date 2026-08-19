INV_SQRT2 = inv(sqrt(2.0))
LOG_SQRT_2PI = 0.5 * log(2π)
LOG_SQRT_PI_OVER_2 = 0.5 * log(π / 2)

@inline function log1mexp(x::Real)
    x <= 0.0 || throw(DomainError(x, "log1mexp ist nur für x ≤ 0 definiert."))

    if x > -log(2.0)
        # stable if x is close to 0
        return log(-expm1(x))
    else
        # stable if x is significantly negative
        return log1p(-exp(x))
    end
end

@inline log_normal_pdf(z::Real) =
    -0.5 * z^2 - LOG_SQRT_2PI

@inline normal_cdf(z::Real) =
    0.5 * erfc(-z * INV_SQRT2)

function log_h(z::Real)
    if z > -1.0
        # In diesem Bereich ist die direkte Berechnung stabil.
        ϕ = exp(log_normal_pdf(z))
        Φ = normal_cdf(z)

        return log(ϕ + z * Φ)

    elseif z > -1.0e6
        # Moderate bis stark negative z:
        #
        # w = log(|z| Φ(z) / φ(z))
        #
        # über erfcx stabil berechnen.
        w = log(erfcx(-z * INV_SQRT2) * abs(z)) +
            LOG_SQRT_PI_OVER_2

        # Mathematisch gilt w < 0. Durch Rundung könnte w numerisch
        # minimal positiv oder exakt null werden.
        w = min(w, -eps(Float64))

        return log_normal_pdf(z) + log1mexp(w)

    else
        # Asymptotik für extrem negatives z:
        #
        # log h(z) ≈ log φ(z) - 2 log|z|
        return log_normal_pdf(z) - 2.0 * log(abs(z))
    end
end

function log_expected_improvement(
    gp,
    x,
    y_best;
    minimize::Bool = true,
    ξ::Real = 0.0,
    deterministic_offset::Real=0.0,
)
    predicted_mean, predicted_variance =
        gradient_gp_mean_and_var(gp, x)
    mean = predicted_mean + deterministic_offset
    std = sqrt(max(predicted_variance, 1e-12))
    ξ = Float64(ξ)

    if std <= 0.0
        improvement = minimize ?
            y_best - mean - ξ :
            mean - y_best - ξ

        return improvement > 0.0 ? log(improvement) : -Inf
    end

    z = if minimize
        (y_best - mean - ξ) / std
    else
        (mean - y_best - ξ) / std
    end
    return log(std) + log_h(z)
end

# Optimize the acquisition function to find the next point to sample.
# The acquisition function is the Expected Improvement in this case.
function maximize_ei_sobol_multistart(
    negative_ei,
    gradient!,
    lower,
    upper;
    n_sobol::Integer=1_000,
    nstarts::Integer=50,
    iterations::Integer=300,
    g_tol::Real=1.0e-8,
    barrier_margin::Real=1.0e-1,
)
    d = length(lower)
    length(upper) == d ||
        throw(DimensionMismatch("lower and upper must have the same length."))
    n_sobol > 0 ||
        throw(ArgumentError("n_sobol must be positive."))
    nstarts > 0 ||
        throw(ArgumentError("nstarts must be positive."))

    lower_vec = collect(Float64, lower)
    upper_vec = collect(Float64, upper)
    ranges = upper_vec .- lower_vec

    sobol_unit = QuasiMonteCarlo.sample(n_sobol, d, SobolSample())
    sobol_points = lower_vec .+ ranges .* sobol_unit
    sobol_losses = [
        negative_ei(sobol_points[:, sample_idx])
        for sample_idx in axes(sobol_points, 2)
    ]

    finite_indices = findall(isfinite, sobol_losses)
    if isempty(finite_indices)
        start_points = [(lower_vec .+ upper_vec) ./ 2]
    else
        sorted_finite_indices = finite_indices[sortperm(sobol_losses[finite_indices])]
        selected_indices = sorted_finite_indices[1:min(nstarts, length(sorted_finite_indices))]
        start_points = [
            sobol_points[:, sample_idx]
            for sample_idx in selected_indices
        ]
    end

    margin = Float64(barrier_margin) .* ranges
    interior_lower = lower_vec .+ margin
    interior_upper = upper_vec .- margin

    best_x = nothing
    best_loss = Inf
    best_result = nothing
    converged_count = 0

    for start_point in start_points
        x0 = clamp.(start_point, interior_lower, interior_upper)
        start_loss = negative_ei(x0)

        result = optimize(
            negative_ei,
            gradient!,
            lower_vec,
            upper_vec,
            x0,
            Fminbox(LBFGS()),
            Optim.Options(
                iterations=iterations,
                g_tol=g_tol,
            ),
        )

        result_loss = Optim.minimum(result)
        if Optim.converged(result)
            converged_count += 1
        end

        if isfinite(result_loss) && (!isfinite(start_loss) || result_loss <= start_loss)
            candidate_x = Optim.minimizer(result)
            candidate_loss = result_loss
        else
            candidate_x = x0
            candidate_loss = start_loss
        end

        if isfinite(candidate_loss) && candidate_loss < best_loss
            best_x = candidate_x
            best_loss = candidate_loss
            best_result = result
        end
    end

    return (
        x = best_x,
        ei = -best_loss,
        result = best_result,
        nstarts = length(start_points),
        converged_count = converged_count,
        iterations = iterations,
    )
end
