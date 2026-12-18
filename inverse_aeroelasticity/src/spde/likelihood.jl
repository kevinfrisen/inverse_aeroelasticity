mutable struct GaussNewtonJacobianCache{X, J, H, WJ}
    state::X
    jacobian::J
    hessian::H
    weighted_jacobian::WJ
    valid::Bool
    hessian_valid::Bool
end

@inline function is_cached_state(cache::GaussNewtonJacobianCache, state)
    cache.valid || return false
    axes(cache.state) == axes(state) || return false
    eltype(cache.state) === eltype(state) || return false

    @inbounds for index in eachindex(cache.state, state)
        isequal(cache.state[index], state[index]) || return false
    end
    return true
end

function set_sparsity_pattern!(
    model::NonlinearLeastSquaresModel,
    jacobian_pattern::SparseMatrixCSC,
    hessian_pattern::SparseMatrixCSC =
        normal_equation_pattern(jacobian_pattern),
)
    jacobian_backend = DI.AutoSparse(
        DI.AutoForwardDiff();
        sparsity_detector =
            DI.ADTypes.KnownJacobianSparsityDetector(jacobian_pattern),
        # Smallest-last reduced the measured one-step coloring from 160 to
        # 136 colors while preserving the numerical Jacobian values.
        coloring_algorithm = GreedyColoringAlgorithm(SmallestLast()),
    )

    # GMRF materializes this backend even though the primal Gauss-Newton solve
    # uses J'WJ. Supplying its fixed super-pattern avoids a tracer pass.
    hessian_backend = DI.AutoSparse(
        DI.AutoForwardDiff();
        sparsity_detector =
            DI.ADTypes.KnownHessianSparsityDetector(hessian_pattern),
        coloring_algorithm = GreedyColoringAlgorithm(SmallestLast()),
    )

    cache = model.backend_cache
    lock(cache.lock) do
        cache.jacobian = jacobian_backend
        cache.hessian = hessian_backend
    end
    return model
end

struct CachedNonlinearLeastSquaresLikelihood{L, C, P} <:
       ObservationLikelihood
    base::L
    cache::C
    jacobian_preparation::P
end

# GaussianMarkovRandomFields caches the sparse-AD backend (pattern and
# coloring) on NonlinearLeastSquaresModel. This local cache complements it by
# retaining the prepared and numerically evaluated Jacobian J(x) so loggrad and
# loghessian can share the same AD evaluation at one Newton iterate. The
# residual weights are fixed for the lifetime of the likelihood. Preserve the
# identity path for σ=1 and reserve WJ once for nonunit residual weights.

function CachedNonlinearLeastSquaresLikelihood(
    base::NonlinearLeastSquaresLikelihood,
    state_template::AbstractVector,
    jacobian_pattern::SparseMatrixCSC,
    hessian_pattern::SparseMatrixCSC =
        normal_equation_pattern(jacobian_pattern),
)
    size(jacobian_pattern, 2) == length(state_template) ||
        throw(DimensionMismatch(
            "Jacobian pattern has $(size(jacobian_pattern, 2)) columns, " *
            "but the state has $(length(state_template)) entries.",
        ))

    cached_state = similar(state_template)
    index_type = eltype(jacobian_pattern.rowval)
    cached_jacobian = SparseMatrixCSC{
        eltype(state_template),
        index_type,
    }(jacobian_pattern)
    fill!(cached_jacobian.nzval, zero(eltype(cached_jacobian)))
    cached_hessian = SparseMatrixCSC{
        eltype(state_template),
        index_type,
    }(hessian_pattern)
    fill!(cached_hessian.nzval, zero(eltype(cached_hessian)))
    weighted_jacobian = all(isone, base.inv_σ²) ? nothing :
        copy(cached_jacobian)
    cache = GaussNewtonJacobianCache(
        cached_state,
        cached_jacobian,
        cached_hessian,
        weighted_jacobian,
        false,
        false,
    )
    residual_function = GaussianMarkovRandomFields._residual_function(base)
    jacobian_preparation = DI.prepare_jacobian(
        residual_function,
        base.jac_backend,
        state_template,
    )
    return CachedNonlinearLeastSquaresLikelihood(
        base,
        cache,
        jacobian_preparation,
    )
end

function _row_weighted_jacobian!(
    destination::SparseMatrixCSC,
    jacobian::SparseMatrixCSC,
    weights::AbstractVector,
)
    @inbounds for index in eachindex(jacobian.nzval)
        destination.nzval[index] =
            weights[jacobian.rowval[index]] * jacobian.nzval[index]
    end
    return destination
end

function _refresh_cached_jacobian!(
    likelihood::CachedNonlinearLeastSquaresLikelihood,
    state::AbstractVector,
)
    cache = likelihood.cache
    residual_function =
        GaussianMarkovRandomFields._residual_function(likelihood.base)
    DI.jacobian!(
        residual_function,
        cache.jacobian,
        likelihood.jacobian_preparation,
        likelihood.base.jac_backend,
        state,
    )

    copyto!(cache.state, state)
    cache.valid = true
    cache.hessian_valid = false
    return cache.jacobian
end

function cached_jacobian!(
    likelihood::CachedNonlinearLeastSquaresLikelihood,
    state::AbstractVector,
)
    cache = likelihood.cache
    is_cached_state(cache, state) && return cache.jacobian
    return _refresh_cached_jacobian!(likelihood, state)
end

# The residual closes over the converged fluid and structural history. These
# values can change between causal time steps without the trial state changing,
# so state equality alone cannot detect that the numeric Jacobian is stale.
function invalidate_nlsq_jacobian_cache!(
    likelihood::CachedNonlinearLeastSquaresLikelihood,
)
    likelihood.cache.valid = false
    likelihood.cache.hessian_valid = false
    return likelihood
end


function GaussianMarkovRandomFields.loglik(
    state,
    likelihood::CachedNonlinearLeastSquaresLikelihood,
)
    return GaussianMarkovRandomFields.loglik(state, likelihood.base)
end

function GaussianMarkovRandomFields.loggrad(
    state,
    likelihood::CachedNonlinearLeastSquaresLikelihood,
)
    base = likelihood.base
    residual_function = GaussianMarkovRandomFields._residual_function(base)
    residual = base.y .- residual_function(state)
    jacobian = cached_jacobian!(likelihood, state)
    if likelihood.cache.weighted_jacobian !== nothing
        residual .*= base.inv_σ²
    end
    return transpose(jacobian) * residual
end

function GaussianMarkovRandomFields.loghessian(
    state,
    likelihood::CachedNonlinearLeastSquaresLikelihood,
)
    cache = likelihood.cache
    state_is_cached = is_cached_state(cache, state)
    if state_is_cached
        cache.hessian_valid && return cache.hessian
        jacobian = cache.jacobian
    else
        jacobian = _refresh_cached_jacobian!(likelihood, state)
    end

    weighted_jacobian = cache.weighted_jacobian === nothing ? jacobian :
        _row_weighted_jacobian!(
            cache.weighted_jacobian, jacobian, likelihood.base.inv_σ²,
        )
    numeric_hessian = transpose(jacobian) * weighted_jacobian
    rmul!(numeric_hessian, -one(eltype(numeric_hessian)))

    # WorkspaceGMRF creates its Hessian-to-workspace mapping only once. Sparse
    # multiplication can omit numerical zeros, so its stored CSC pattern may
    # otherwise change between Newton iterations. Scatter every result into
    # the fixed symbolic J'J pattern before returning it.
    copy_sparse_values_to_pattern!(cache.hessian, numeric_hessian)
    cache.hessian_valid = true
    return cache.hessian
end

GaussianMarkovRandomFields._has_gauss_newton_jacobian(
    ::CachedNonlinearLeastSquaresLikelihood,
) = true
