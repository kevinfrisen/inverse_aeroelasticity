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
    factor_order::Vector{Int}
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
        collect(1:length(observations)),
    )
end

"""
    condition_gradient_gp(
        gp,
        x,
        y,
        gradient;
        function_noise=0,
        gradient_noise=1e-10,
    )

Condition an existing gradient-enhanced GP on one additional function value
and its gradient without rebuilding the covariance factorization. The kernel
hyperparameters and prior mean remain fixed.
"""
function condition_gradient_gp(
    gp::GradientGP,
    x::AbstractVector,
    y::Real,
    gradient::AbstractVector;
    function_noise::Real=0.0,
    gradient_noise=1e-10,
)
    dimension, old_n = size(gp.X)
    length(x) == dimension ||
        throw(DimensionMismatch(
            "x has length $(length(x)); expected $dimension.",
        ))
    length(gradient) == dimension ||
        throw(DimensionMismatch(
            "gradient has length $(length(gradient)); expected $dimension.",
        ))
    isfinite(y) || throw(ArgumentError("y must be finite."))
    all(isfinite, x) ||
        throw(ArgumentError("x must contain only finite values."))
    all(isfinite, gradient) ||
        throw(ArgumentError("gradient must contain only finite values."))
    isfinite(function_noise) && function_noise >= 0 ||
        throw(ArgumentError(
            "function_noise must be a finite non-negative variance.",
        ))

    new_gradient_noise =
        _gradient_noise_vector(gradient_noise, dimension, 1)
    block_size = dimension + 1
    canonical_cross = Matrix{Float64}(
        undef,
        old_n * block_size,
        block_size,
    )
    for point in 1:old_n
        blocks = gradient_rbf_blocks(
            gp.kernel,
            view(gp.X, :, point),
            x,
        )
        canonical_cross[point, 1] = blocks.ff
        for component in 1:dimension
            old_gradient_index =
                old_n + (point - 1) * dimension + component
            canonical_cross[point, component + 1] =
                blocks.f_grad[component]
            canonical_cross[old_gradient_index, 1] =
                blocks.grad_f[component]
            for new_component in 1:dimension
                canonical_cross[
                    old_gradient_index,
                    new_component + 1,
                ] = blocks.grad_grad[component, new_component]
            end
        end
    end
    cross_covariance =
        canonical_cross[gp.factor_order, :]

    self_blocks = gradient_rbf_blocks(gp.kernel, x, x)
    new_covariance = Matrix{Float64}(undef, block_size, block_size)
    new_covariance[1, 1] =
        self_blocks.ff + function_noise + gp.jitter
    new_covariance[1, 2:end] .= self_blocks.f_grad
    new_covariance[2:end, 1] .= self_blocks.grad_f
    new_covariance[2:end, 2:end] .= self_blocks.grad_grad
    for component in 1:dimension
        new_covariance[component + 1, component + 1] +=
            new_gradient_noise[component] + gp.jitter
    end

    old_lower = Matrix(gp.factor.L)
    solved_cross = old_lower \ cross_covariance
    schur_complement = Symmetric(
        new_covariance - solved_cross' * solved_cross,
    )
    new_lower_factor = cholesky(schur_complement; check=true).L
    augmented_lower = [
        old_lower zeros(eltype(old_lower), size(old_lower, 1), block_size)
        solved_cross' Matrix(new_lower_factor)
    ]
    augmented_factor = Cholesky(augmented_lower, 'L', 0)

    old_centered_observations =
        old_lower * (old_lower' * gp.alpha)
    new_centered_observations = vcat(
        y - gp.mean_value,
        collect(gradient),
    )
    centered_observations = vcat(
        old_centered_observations,
        new_centered_observations,
    )
    alpha = augmented_factor \ centered_observations

    new_n = old_n + 1
    old_to_new_canonical = [
        index <= old_n ? index : index + 1
        for index in gp.factor_order
    ]
    new_factor_order = vcat(
        old_to_new_canonical,
        new_n,
        [
            new_n + old_n * dimension + component
            for component in 1:dimension
        ],
    )

    return GradientGP(
        gp.kernel,
        hcat(gp.X, x),
        gp.mean_value,
        augmented_factor,
        alpha,
        gp.jitter,
        new_factor_order,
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
    gradient_gp_mean_and_gradient(gp, x)

Return the posterior mean and its gradient with respect to the dimensionless
query coordinates. Unlike [`gradient_gp_mean_and_var`](@ref), this does not
solve against the Cholesky factor and is therefore preferable for optimizing
the posterior mean.
"""
function gradient_gp_mean_and_gradient(
    gp::GradientGP,
    x::AbstractVector,
)
    dimension, n_observations = size(gp.X)
    length(x) == dimension ||
        throw(DimensionMismatch(
            "x has length $(length(x)); expected $dimension.",
        ))

    n_joint_observations = n_observations * (dimension + 1)
    canonical_cross_covariance =
        Vector{Float64}(undef, n_joint_observations)
    canonical_cross_gradient =
        Matrix{Float64}(undef, n_joint_observations, dimension)

    for point in 1:n_observations
        blocks = gradient_rbf_blocks(
            gp.kernel,
            view(gp.X, :, point),
            x,
        )
        canonical_cross_covariance[point] = blocks.ff
        canonical_cross_gradient[point, :] .= blocks.f_grad

        for component in 1:dimension
            gradient_index =
                n_observations + (point - 1) * dimension + component
            canonical_cross_covariance[gradient_index] =
                blocks.grad_f[component]
            canonical_cross_gradient[gradient_index, :] .=
                view(blocks.grad_grad, component, :)
        end
    end

    cross_covariance =
        canonical_cross_covariance[gp.factor_order]
    cross_gradient =
        canonical_cross_gradient[gp.factor_order, :]
    posterior_mean =
        gp.mean_value + dot(cross_covariance, gp.alpha)
    posterior_gradient = vec(cross_gradient' * gp.alpha)

    return posterior_mean, posterior_gradient
end

"""
    gradient_gp_mean(gp, x)

Return only the posterior mean without computing the posterior variance.
"""
function gradient_gp_mean(gp::GradientGP, x::AbstractVector)
    length(x) == size(gp.X, 1) ||
        throw(DimensionMismatch(
            "x has length $(length(x)); expected $(size(gp.X, 1)).",
        ))
    canonical_cross_covariance = vec(
        gradient_function_cross_covariance(
            gp.kernel,
            gp.X,
            reshape(x, :, 1),
        ),
    )
    cross_covariance =
        canonical_cross_covariance[gp.factor_order]
    return gp.mean_value + dot(cross_covariance, gp.alpha)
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
    canonical_cross_covariance = vec(
        gradient_function_cross_covariance(
            gp.kernel,
            gp.X,
            X_test,
        ),
    )
    cross_covariance =
        canonical_cross_covariance[gp.factor_order]
    posterior_mean = gp.mean_value + dot(cross_covariance, gp.alpha)
    solved_covariance = gp.factor \ cross_covariance
    posterior_variance = gp.kernel(x, x) -
                         dot(cross_covariance, solved_covariance)

    return posterior_mean, max(posterior_variance, zero(posterior_variance))
end
