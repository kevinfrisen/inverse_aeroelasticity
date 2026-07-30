# Build a GP conditioned jointly on function values and gradients.
function build_gp(
    X,
    Y,
    gradients,
    length_scales,
    signal_variance,
    function_noise,
    gradient_noise,
)
    kernel = GradientRBFKernel(length_scales, signal_variance)
    return build_gradient_gp(
        X,
        Y,
        gradients,
        kernel;
        function_noise=function_noise,
        gradient_noise=gradient_noise,
    )
end

function gradient_gp_batch_mean_and_var(
    gp::GradientGP,
    X::AbstractMatrix,
)
    size(X, 1) == size(gp.X, 1) ||
        throw(DimensionMismatch(
            "X has $(size(X, 1)) rows; expected $(size(gp.X, 1)).",
        ))
    canonical_cross_covariance = gradient_function_cross_covariance(
        gp.kernel,
        gp.X,
        X,
    )
    cross_covariance =
        canonical_cross_covariance[gp.factor_order, :]
    means = gp.mean_value .+
            vec(cross_covariance' * gp.alpha)
    solved_covariance = gp.factor \ cross_covariance
    variances = Vector{Float64}(undef, size(X, 2))
    for column in axes(X, 2)
        prior_variance =
            gp.kernel(view(X, :, column), view(X, :, column))
        posterior_variance = prior_variance - dot(
            view(cross_covariance, :, column),
            view(solved_covariance, :, column),
        )
        variances[column] =
            max(posterior_variance, zero(posterior_variance))
    end
    return Float64.(means), variances
end
