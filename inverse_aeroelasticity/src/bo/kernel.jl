using LinearAlgebra
using Statistics

"""
    ARDRBFKernel(length_scales, signal_variance)

ARD squared-exponential covariance for function observations. Inputs should
be dimensionless (preferably scaled to `[0, 1]^d`). Each coordinate has its
own positive length scale.
"""
struct ARDRBFKernel{T<:Real,V<:AbstractVector{T}}
    length_scales::V
    signal_variance::T

    function ARDRBFKernel(
        length_scales::AbstractVector{<:Real},
        signal_variance::Real,
    )
        isempty(length_scales) &&
            throw(ArgumentError("length_scales must not be empty."))
        all(isfinite, length_scales) ||
            throw(ArgumentError("length_scales must be finite."))
        all(>(0), length_scales) ||
            throw(ArgumentError("length_scales must be positive."))
        isfinite(signal_variance) && signal_variance > 0 ||
            throw(ArgumentError("signal_variance must be finite and positive."))
        T = promote_type(eltype(length_scales), typeof(signal_variance))
        scales = collect(T, length_scales)
        return new{T,typeof(scales)}(scales, convert(T, signal_variance))
    end
end

Base.length(kernel::ARDRBFKernel) = length(kernel.length_scales)

function _check_kernel_point(kernel::ARDRBFKernel, x)
    length(x) == length(kernel) ||
        throw(DimensionMismatch(
            "Point has length $(length(x)); expected $(length(kernel)).",
        ))
    all(isfinite, x) ||
        throw(ArgumentError("Points must contain only finite values."))
    return nothing
end

function _check_kernel_matrix(kernel::ARDRBFKernel, X)
    size(X, 1) == length(kernel) ||
        throw(DimensionMismatch(
            "X has $(size(X, 1)) rows; expected $(length(kernel)).",
        ))
    size(X, 2) >= 1 ||
        throw(ArgumentError("X must contain at least one point."))
    all(isfinite, X) ||
        throw(ArgumentError("X must contain only finite values."))
    return nothing
end

function _kernel_value_unchecked(kernel::ARDRBFKernel, x, y)
    scaled_squared_distance = sum(
        ((x[i] - y[i]) / kernel.length_scales[i])^2
        for i in eachindex(kernel.length_scales)
    )
    return kernel.signal_variance * exp(-scaled_squared_distance / 2)
end

"""Return `cov(f(x), f(y))`."""
function (kernel::ARDRBFKernel)(x::AbstractVector, y::AbstractVector)
    _check_kernel_point(kernel, x)
    _check_kernel_point(kernel, y)
    return _kernel_value_unchecked(kernel, x, y)
end

function _rbf_function_cross_covariance_unchecked(
    kernel::ARDRBFKernel,
    X::AbstractMatrix,
    X_test::AbstractMatrix,
)
    # Retain dual numbers when differentiating the acquisition with respect
    # to query coordinates. No solver derivatives are involved.
    return [
        _kernel_value_unchecked(kernel, view(X, :, i), view(X_test, :, j))
        for i in axes(X, 2), j in axes(X_test, 2)
    ]
end

"""
    FunctionGP

Posterior of an ARD-RBF Gaussian process conditioned only on function values.
The factorization and weights contain exactly one observation per input.
"""
struct FunctionGP{K,M,T,F,V,J}
    kernel::K
    X::M
    mean_value::T
    factor::F
    alpha::V
    jitter::J
end

function _function_noise_vector(function_noise, n_observations::Integer)
    noise = function_noise isa Real ?
        fill(function_noise, n_observations) : collect(function_noise)
    length(noise) == n_observations ||
        throw(DimensionMismatch(
            "function_noise has length $(length(noise)); expected $n_observations.",
        ))
    all(value -> isfinite(value) && value >= 0, noise) ||
        throw(ArgumentError(
            "function_noise must contain finite non-negative variances.",
        ))
    return noise
end

"""
    build_rbf_gp(X, y, kernel; function_noise=zeros(length(y)),
                 jitter=1e-10, max_cholesky_retries=8)

Condition the GP on scalar function observations `y` at the columns of `X`.
`function_noise` contains variances (a vector or shared scalar).

The first Cholesky attempt adds only observation noise. On failure, add
`jitter`, increasing it tenfold on each subsequent failure. The returned GP
stores the actual jitter, which is zero if the initial attempt succeeds.
"""
function build_rbf_gp(
    X::AbstractMatrix,
    y::AbstractVector,
    kernel::ARDRBFKernel;
    function_noise=zeros(length(y)),
    jitter::Real=1e-10,
    max_cholesky_retries::Integer=8,
)
    _check_kernel_matrix(kernel, X)
    n_observations = size(X, 2)
    length(y) == n_observations ||
        throw(DimensionMismatch(
            "y has length $(length(y)); expected $n_observations.",
        ))
    all(isfinite, y) ||
        throw(ArgumentError("y must contain only finite values."))
    isfinite(jitter) && jitter > 0 ||
        throw(ArgumentError("jitter must be finite and positive."))
    max_cholesky_retries >= 1 ||
        throw(ArgumentError("max_cholesky_retries must be at least 1."))

    X_matrix = Matrix(X)
    mean_value = mean(y)
    observations = y .- mean_value
    noise = _function_noise_vector(function_noise, n_observations)
    covariance = _rbf_function_cross_covariance_unchecked(kernel, X_matrix, X_matrix)
    used_jitter = zero(eltype(covariance))
    factor = nothing
    for attempt in 0:max_cholesky_retries
        regularized_covariance = Symmetric(covariance + Diagonal(noise .+ used_jitter))
        try
            factor = cholesky(regularized_covariance; check=true)
            break
        catch error
            error isa PosDefException || rethrow()
            attempt == max_cholesky_retries && rethrow()
            used_jitter = attempt == 0 ?
                convert(eltype(covariance), jitter) : 10 * used_jitter
        end
    end
    if used_jitter > 0
        @warn "Cholesky required diagonal jitter for the function GP." jitter=used_jitter maxlog=1
    end
    return FunctionGP(kernel, X_matrix, mean_value, factor,
                      factor \ observations, used_jitter)
end

"""Return the negative log marginal likelihood of the function observations."""
function gp_nll(
    X::AbstractMatrix,
    y::AbstractVector,
    kernel::ARDRBFKernel;
    function_noise=zeros(length(y)),
)
    gp = build_rbf_gp(X, y, kernel; function_noise=function_noise)
    centered_observations = y .- gp.mean_value
    return 0.5 * dot(centered_observations, gp.alpha) +
           sum(log, diag(gp.factor.U)) + 0.5 * length(y) * log(2π)
end

function _function_cross_covariance(gp::FunctionGP, x::AbstractVector)
    _check_kernel_point(gp.kernel, x)
    return vec(_rbf_function_cross_covariance_unchecked(
        gp.kernel, gp.X, reshape(x, :, 1),
    ))
end

"""Return the posterior mean without computing a posterior variance."""
function gp_mean(gp::FunctionGP, x::AbstractVector)
    return gp.mean_value + dot(_function_cross_covariance(gp, x), gp.alpha)
end

"""Return the posterior mean and latent-function variance at `x`."""
function gp_mean_and_var(gp::FunctionGP, x::AbstractVector)
    cross_covariance = _function_cross_covariance(gp, x)
    posterior_mean = gp.mean_value + dot(cross_covariance, gp.alpha)
    solved_covariance = gp.factor \ cross_covariance
    posterior_variance = gp.kernel.signal_variance -
        dot(cross_covariance, solved_covariance)
    return posterior_mean, max(posterior_variance, zero(posterior_variance))
end
