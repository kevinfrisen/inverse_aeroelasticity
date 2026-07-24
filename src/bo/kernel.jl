using LinearAlgebra
using Statistics

"""
    GradientRBFKernel(length_scales, signal_variance)

ARD squared-exponential kernel for Gaussian processes conditioned on function
values and first derivatives.

The inputs should be dimensionless (preferably scaled to `[0, 1]^d`). Derivative
observations must be derivatives with respect to these scaled coordinates.
"""
struct GradientRBFKernel{T<:Real,V<:AbstractVector{T}}
    length_scales::V
    signal_variance::T

    function GradientRBFKernel(
        length_scales::AbstractVector{<:Real},
        signal_variance::Real,
    )
        isempty(length_scales) &&
            throw(ArgumentError("length_scales must not be empty."))
        all(isfinite, length_scales) ||
            throw(ArgumentError("length_scales must be finite."))
        all(>(0), length_scales) ||
            throw(ArgumentError("length_scales must be positive."))
        isfinite(signal_variance) ||
            throw(ArgumentError("signal_variance must be finite."))
        signal_variance > 0 ||
            throw(ArgumentError("signal_variance must be positive."))

        T = promote_type(eltype(length_scales), typeof(signal_variance))
        scales = collect(T, length_scales)
        variance = convert(T, signal_variance)
        return new{T,typeof(scales)}(scales, variance)
    end
end

Base.length(kernel::GradientRBFKernel) = length(kernel.length_scales)

function _check_kernel_inputs(kernel::GradientRBFKernel, x, y)
    dimension = length(kernel)
    length(x) == dimension ||
        throw(DimensionMismatch(
            "x has length $(length(x)); expected $dimension.",
        ))
    length(y) == dimension ||
        throw(DimensionMismatch(
            "y has length $(length(y)); expected $dimension.",
        ))
    all(isfinite, x) ||
        throw(ArgumentError("x must contain only finite values."))
    all(isfinite, y) ||
        throw(ArgumentError("y must contain only finite values."))
    return nothing
end

"""
    kernel(x, y)

Return `cov(f(x), f(y))`.
"""
function (kernel::GradientRBFKernel)(x::AbstractVector, y::AbstractVector)
    _check_kernel_inputs(kernel, x, y)
    scaled_squared_distance = sum(
        ((x[i] - y[i]) / kernel.length_scales[i])^2
        for i in eachindex(kernel.length_scales)
    )
    return kernel.signal_variance * exp(-scaled_squared_distance / 2)
end

"""
    function_kernel_matrix(kernel, X)

Build `cov(f(X), f(X))` for points stored in the columns of `X`.
"""
function function_kernel_matrix(
    kernel::GradientRBFKernel,
    X::AbstractMatrix,
)
    dimension, n_observations = size(X)
    dimension == length(kernel) ||
        throw(DimensionMismatch(
            "X has $dimension rows; expected $(length(kernel)).",
        ))
    n_observations >= 1 ||
        throw(ArgumentError("X must contain at least one observation."))

    first_covariance = kernel(view(X, :, 1), view(X, :, 1))
    covariance = Matrix{typeof(first_covariance)}(
        undef,
        n_observations,
        n_observations,
    )

    for point_x in 1:n_observations
        covariance[point_x, point_x] = kernel.signal_variance
        for point_y in point_x+1:n_observations
            value = kernel(
                view(X, :, point_x),
                view(X, :, point_y),
            )
            covariance[point_x, point_y] = value
            covariance[point_y, point_x] = value
        end
    end

    return covariance
end

"""
    gradient_rbf_blocks(kernel, x, y)

Return the covariance blocks between the function value and gradient at `x`
and the function value and gradient at `y`:

`ff = cov(f(x), f(y))`

`f_grad[j] = cov(f(x), ∂f(y)/∂y[j])`

`grad_f[i] = cov(∂f(x)/∂x[i], f(y))`

`grad_grad[i, j] = cov(∂f(x)/∂x[i], ∂f(y)/∂y[j])`
"""
function gradient_rbf_blocks(
    kernel::GradientRBFKernel,
    x::AbstractVector,
    y::AbstractVector,
)
    _check_kernel_inputs(kernel, x, y)

    delta = x .- y
    inverse_length_scale_squared = inv.(kernel.length_scales .^ 2)
    scaled_delta = delta .* inverse_length_scale_squared
    ff = kernel(x, y)

    f_grad = ff .* scaled_delta
    grad_f = -f_grad
    grad_grad = ff .* (
        Diagonal(inverse_length_scale_squared) -
        scaled_delta * scaled_delta'
    )

    return (
        ff = ff,
        f_grad = f_grad,
        grad_f = grad_f,
        grad_grad = grad_grad,
    )
end

"""
    gradient_kernel_matrix(kernel, X)

Build the joint covariance matrix for function values and gradients at the
columns of `X`, where `size(X) == (d, n)`.

The observation order is

`[f(x₁), ..., f(xₙ), ∇f(x₁)..., ∇f(xₙ)...]`.

Consequently, for a gradient matrix `G` with `size(G) == (d, n)`, the matching
observation vector is `vcat(y, vec(G))`.
"""
function gradient_kernel_matrix(
    kernel::GradientRBFKernel,
    X::AbstractMatrix,
)
    dimension, n_observations = size(X)
    dimension == length(kernel) ||
        throw(DimensionMismatch(
            "X has $dimension rows; expected $(length(kernel)).",
        ))
    n_observations >= 1 ||
        throw(ArgumentError("X must contain at least one observation."))

    first_covariance = kernel(view(X, :, 1), view(X, :, 1))
    matrix_dimension = n_observations * (dimension + 1)
    covariance = Matrix{typeof(first_covariance)}(
        undef,
        matrix_dimension,
        matrix_dimension,
    )

    gradient_index(point, component) =
        n_observations + (point - 1) * dimension + component

    for point_x in 1:n_observations
        x = view(X, :, point_x)

        for point_y in 1:n_observations
            y = view(X, :, point_y)
            blocks = gradient_rbf_blocks(kernel, x, y)

            covariance[point_x, point_y] = blocks.ff

            for component in 1:dimension
                covariance[
                    point_x,
                    gradient_index(point_y, component),
                ] = blocks.f_grad[component]
                covariance[
                    gradient_index(point_x, component),
                    point_y,
                ] = blocks.grad_f[component]
            end

            for component_x in 1:dimension
                for component_y in 1:dimension
                    covariance[
                        gradient_index(point_x, component_x),
                        gradient_index(point_y, component_y),
                    ] = blocks.grad_grad[component_x, component_y]
                end
            end
        end
    end

    return covariance
end

"""
    gradient_function_cross_covariance(kernel, X, X_test)

Build `cov([f(X), ∇f(X)], f(X_test))` using the same observation ordering as
[`gradient_kernel_matrix`](@ref). `X` and `X_test` store points in columns.
"""
function gradient_function_cross_covariance(
    kernel::GradientRBFKernel,
    X::AbstractMatrix,
    X_test::AbstractMatrix,
)
    dimension, n_observations = size(X)
    test_dimension, n_test = size(X_test)
    dimension == length(kernel) ||
        throw(DimensionMismatch(
            "X has $dimension rows; expected $(length(kernel)).",
        ))
    test_dimension == dimension ||
        throw(DimensionMismatch(
            "X_test has $test_dimension rows; expected $dimension.",
        ))
    n_observations >= 1 ||
        throw(ArgumentError("X must contain at least one observation."))
    n_test >= 1 ||
        throw(ArgumentError("X_test must contain at least one point."))

    first_covariance = kernel(view(X, :, 1), view(X_test, :, 1))
    cross_covariance = Matrix{typeof(first_covariance)}(
        undef,
        n_observations * (dimension + 1),
        n_test,
    )

    gradient_index(point, component) =
        n_observations + (point - 1) * dimension + component

    for observation in 1:n_observations
        x = view(X, :, observation)

        for test_point in 1:n_test
            x_test = view(X_test, :, test_point)
            blocks = gradient_rbf_blocks(kernel, x, x_test)

            cross_covariance[observation, test_point] = blocks.ff
            for component in 1:dimension
                cross_covariance[
                    gradient_index(observation, component),
                    test_point,
                ] = blocks.grad_f[component]
            end
        end
    end

    return cross_covariance
end

"""
    GradientGP

Posterior of a Gaussian process conditioned jointly on function values and
first derivatives. Training inputs and gradients use dimensionless coordinates.
"""
struct GradientGP{K,M,T,F,V}
    kernel::K
    X::M
    mean_value::T
    factor::F
    alpha::V
    jitter::T
end

function _gradient_noise_vector(
    gradient_noise,
    dimension::Int,
    n_observations::Int,
)
    expected_length = dimension * n_observations

    values = if gradient_noise isa Real
        fill(gradient_noise, expected_length)
    elseif gradient_noise isa AbstractMatrix
        size(gradient_noise) == (dimension, n_observations) ||
            throw(DimensionMismatch(
                "gradient_noise has size $(size(gradient_noise)); expected " *
                "($dimension, $n_observations).",
            ))
        vec(gradient_noise)
    else
        length(gradient_noise) == expected_length ||
            throw(DimensionMismatch(
                "gradient_noise has length $(length(gradient_noise)); " *
                "expected $expected_length.",
            ))
        collect(gradient_noise)
    end

    all(value -> isfinite(value) && value >= 0, values) ||
        throw(ArgumentError(
            "gradient_noise must contain finite non-negative variances.",
        ))
    return values
end

"""
    build_gradient_gp(
        X,
        y,
        gradients,
        kernel;
        function_noise,
        gradient_noise=1e-10,
        jitter=1e-10,
        max_cholesky_retries=8,
    )

Condition a [`GradientRBFKernel`](@ref) on function values and gradients.

`X` and `gradients` both have size `(d, n)`. The noise arguments contain
variances, not standard deviations.
"""
function build_gradient_gp(
    X::AbstractMatrix,
    y::AbstractVector,
    gradients::AbstractMatrix,
    kernel::GradientRBFKernel;
    function_noise=zeros(length(y)),
    gradient_noise=1e-10,
    jitter::Real=1e-10,
    max_cholesky_retries::Integer=8,
)
    dimension, n_observations = size(X)
    dimension == length(kernel) ||
        throw(DimensionMismatch(
            "X has $dimension rows; expected $(length(kernel)).",
        ))
    length(y) == n_observations ||
        throw(DimensionMismatch(
            "y has length $(length(y)); expected $n_observations.",
        ))
    size(gradients) == (dimension, n_observations) ||
        throw(DimensionMismatch(
            "gradients has size $(size(gradients)); expected " *
            "($dimension, $n_observations).",
        ))
    length(function_noise) == n_observations ||
        throw(DimensionMismatch(
            "function_noise has length $(length(function_noise)); expected " *
            "$n_observations.",
        ))
    all(value -> isfinite(value) && value >= 0, function_noise) ||
        throw(ArgumentError(
            "function_noise must contain finite non-negative variances.",
        ))
    all(isfinite, X) ||
        throw(ArgumentError("X must contain only finite values."))
    all(isfinite, y) ||
        throw(ArgumentError("y must contain only finite values."))
    all(isfinite, gradients) ||
        throw(ArgumentError("gradients must contain only finite values."))
    isfinite(jitter) && jitter > 0 ||
        throw(ArgumentError("jitter must be finite and positive."))
    max_cholesky_retries >= 1 ||
        throw(ArgumentError("max_cholesky_retries must be at least 1."))

    X_matrix = Matrix(X)
    y_vector = collect(y)
    gradient_matrix = Matrix(gradients)
    mean_value = mean(y_vector)
    observations = vcat(
        y_vector .- mean_value,
        vec(gradient_matrix),
    )
    observation_noise = vcat(
        collect(function_noise),
        _gradient_noise_vector(
            gradient_noise,
            dimension,
            n_observations,
        ),
    )
    covariance = gradient_kernel_matrix(kernel, X_matrix)

    used_jitter = convert(eltype(covariance), jitter)
    factor = nothing
    for attempt in 1:max_cholesky_retries
        regularized_covariance = Symmetric(
            covariance +
            Diagonal(observation_noise .+ used_jitter),
        )
        try
            factor = cholesky(regularized_covariance; check=true)
            break
        catch error
            error isa PosDefException || rethrow()
            attempt == max_cholesky_retries && rethrow()
            used_jitter *= 10
        end
    end

    alpha = factor \ observations
    return GradientGP(
        kernel,
        X_matrix,
        mean_value,
        factor,
        alpha,
        used_jitter,
    )
end

"""
    gradient_gp_nll(
        X,
        y,
        gradients,
        kernel;
        function_noise,
        gradient_noise,
    )

Return the negative log marginal likelihood of the joint function/gradient
observations.
"""
function gradient_gp_nll(
    X::AbstractMatrix,
    y::AbstractVector,
    gradients::AbstractMatrix,
    kernel::GradientRBFKernel;
    function_noise=zeros(length(y)),
    gradient_noise=1e-10,
)
    gp = build_gradient_gp(
        X,
        y,
        gradients,
        kernel;
        function_noise=function_noise,
        gradient_noise=gradient_noise,
    )
    centered_observations = vcat(
        y .- gp.mean_value,
        vec(gradients),
    )
    n_observations = length(centered_observations)

    return (
        0.5 * dot(centered_observations, gp.alpha) +
        sum(log, diag(gp.factor.U)) +
        0.5 * n_observations * log(2π)
    )
end

"""
    gradient_gp_mean_and_var(gp, x)

Return the posterior mean and latent-function variance at one dimensionless
input point `x`.
"""
function gradient_gp_mean_and_var(
    gp::GradientGP,
    x::AbstractVector,
)
    length(x) == size(gp.X, 1) ||
        throw(DimensionMismatch(
            "x has length $(length(x)); expected $(size(gp.X, 1)).",
        ))

    X_test = reshape(x, :, 1)
    cross_covariance = vec(
        gradient_function_cross_covariance(
            gp.kernel,
            gp.X,
            X_test,
        ),
    )
    posterior_mean = gp.mean_value + dot(cross_covariance, gp.alpha)
    solved_covariance = gp.factor \ cross_covariance
    posterior_variance = gp.kernel(x, x) -
                         dot(cross_covariance, solved_covariance)

    return posterior_mean, max(posterior_variance, zero(posterior_variance))
end
