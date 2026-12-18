# A Newton trial can leave the real-valued flow model's domain (for example,
# a negative isentropic density base). Reject that trial and backtrack; never
# change the density formula or suppress errors at the accepted current state.
function _domain_safe_trial_merit(prior, Q_p, h, likelihood, candidate)
    merit = try
        GaussianMarkovRandomFields._ga_merit(prior, Q_p, h, likelihood, candidate)
    catch error
        error isa DomainError || rethrow()
        return Inf
    end
    return isfinite(merit) ? merit : Inf
end

function _domain_safe_ga_line_search(
    prior, Q_p, h, energy_k, likelihood, x_k, step, alpha;
    max_linesearch_iter::Int, verbose::Bool,
)
    loglik_k = GaussianMarkovRandomFields.loglik(x_k, likelihood)
    obj_current = energy_k - loglik_k
    isfinite(obj_current) || error("Line search requires a finite current-state merit.")
    obj_accept = obj_current + GaussianMarkovRandomFields._merit_atol(
        abs(energy_k) + abs(loglik_k),
    )
    # Retry a full step first. After a damped step, resume backtracking
    # from the square root of the previously accepted scale.
    retry_scale = alpha < 1 ? sqrt(alpha) : 0.1
    trial_scale = 1.0
    for ls_iter in 1:max_linesearch_iter
        candidate = x_k - trial_scale * step
        merit = _domain_safe_trial_merit(prior, Q_p, h, likelihood, candidate)
        if isfinite(merit) && merit <= obj_accept
            verbose && ls_iter > 1 && println(
                "    Accepted at alpha=", trial_scale,
                " after ", ls_iter - 1, " backtracks",
            )
            return (state = candidate, alpha = trial_scale, merit = merit)
        end
        trial_scale = ls_iter == 1 ? retry_scale : trial_scale * 0.1
    end
    return nothing
end

function _precision_diagonal_scale(precision)
    n = size(precision, 1)
    size(precision, 2) == n || throw(DimensionMismatch(
        "The precision matrix must be square.",
    ))
    scale = Vector{Float64}(undef, n)
    rows = rowvals(precision)
    for column in 1:n
        found_diagonal = false
        for index in nzrange(precision, column)
            if rows[index] == column
                diagonal_value = Float64(precision.nzval[index])
                isfinite(diagonal_value) && diagonal_value > 0 || error(
                    "The precision matrix has a non-positive or non-finite " *
                    "diagonal at index $column.",
                )
                scale[column] = inv(sqrt(diagonal_value))
                found_diagonal = true
                break
            end
        end
        found_diagonal || error(
            "The precision matrix has no stored diagonal at index $column.",
        )
    end
    return scale
end

function _equilibrate_workspace_precision!(
    workspace,
    precision,
    scale::AbstractVector{Float64},
)
    rows = rowvals(precision)
    source_values = precision.nzval
    scaled_values = workspace.Q.nzval
    for column in axes(precision, 2)
        column_scale = scale[column]
        for index in nzrange(precision, column)
            scaled_values[index] = scale[rows[index]] *
                Float64(source_values[index]) * column_scale
        end
    end
    GaussianMarkovRandomFields._invalidate!(workspace)
    workspace.loaded_version = 0
    GaussianMarkovRandomFields.ensure_numeric!(workspace)
    return workspace
end

"""
Assemble and equilibrate `Q_prior - H_likelihood` directly in the workspace.
This fuses the package's prior copy with the diagonal congruence transform, so
the large posterior sparsity pattern is traversed once instead of twice.
The returned Hessian map is still valid for the package's final, unscaled
posterior construction.
"""
function _update_equilibrated_hessian!(
    workspace,
    likelihood_hessian,
    prior_values,
    diagonal_indices,
    sparse_hessian_map,
)
    length(prior_values) == length(workspace.Q.nzval) || throw(
        DimensionMismatch(
            "The prior and workspace precision patterns differ.",
        ),
    )
    hessian = likelihood_hessian isa Diagonal ||
        likelihood_hessian isa SparseMatrixCSC ?
        likelihood_hessian : sparse(likelihood_hessian)
    if hessian isa SparseMatrixCSC && sparse_hessian_map === nothing
        sparse_hessian_map =
            GaussianMarkovRandomFields._sparse_hessian_map(
                workspace.Q,
                hessian,
            )
    end

    n = size(workspace.Q, 1)
    scale = Vector{Float64}(undef, n)
    @inbounds for index in 1:n
        scale[index] = Float64(prior_values[diagonal_indices[index]])
    end
    if hessian isa Diagonal
        @inbounds for index in 1:n
            scale[index] -= Float64(hessian.diag[index])
        end
    else
        hessian_rows = rowvals(hessian)
        @inbounds for column in axes(hessian, 2)
            for hessian_index in nzrange(hessian, column)
                hessian_rows[hessian_index] == column || continue
                scale[column] -=
                    Float64(hessian.nzval[hessian_index])
                break
            end
        end
    end
    @inbounds for index in eachindex(scale)
        diagonal_value = scale[index]
        isfinite(diagonal_value) && diagonal_value > 0 || error(
            "The precision matrix has a non-positive or non-finite " *
            "diagonal at index $index.",
        )
        scale[index] = inv(sqrt(diagonal_value))
    end

    precision_rows = rowvals(workspace.Q)
    workspace_values = workspace.Q.nzval
    @inbounds for column in axes(workspace.Q, 2)
        column_scale = scale[column]
        for precision_index in nzrange(workspace.Q, column)
            workspace_values[precision_index] =
                scale[precision_rows[precision_index]] *
                Float64(prior_values[precision_index]) *
                column_scale
        end
    end
    if hessian isa Diagonal
        @inbounds for index in 1:n
            workspace_values[diagonal_indices[index]] -=
                scale[index]^2 * Float64(hessian.diag[index])
        end
    else
        hessian_rows = rowvals(hessian)
        @inbounds for column in axes(hessian, 2)
            column_scale = scale[column]
            for hessian_index in nzrange(hessian, column)
                precision_index = sparse_hessian_map[hessian_index]
                workspace_values[precision_index] -=
                    scale[hessian_rows[hessian_index]] *
                    Float64(hessian.nzval[hessian_index]) *
                    column_scale
            end
        end
    end
    GaussianMarkovRandomFields._invalidate!(workspace)
    workspace.loaded_version = 0
    GaussianMarkovRandomFields.ensure_numeric!(workspace)
    return (
        sparse_hessian_map = sparse_hessian_map,
        scale = scale,
    )
end

function _workspace_solve_with_diagonal_recovery(
    workspace,
    right_hand_side,
)
    return try
        GaussianMarkovRandomFields.workspace_solve(
            workspace,
            right_hand_side,
        )
    catch error
        error isa PosDefException || rethrow()
        diagonal_indices =
            GaussianMarkovRandomFields._diagonal_indices(workspace.Q)
        previous_shift = 0.0
        recovered_solution = nothing
        for diagonal_shift in (1.0e-12, 1.0e-10, 1.0e-8, 1.0e-6)
            shift_increment = diagonal_shift - previous_shift
            @inbounds for index in diagonal_indices
                workspace.Q.nzval[index] += shift_increment
            end
            GaussianMarkovRandomFields._invalidate!(workspace)
            GaussianMarkovRandomFields.ensure_numeric!(workspace)
            try
                recovered_solution =
                    GaussianMarkovRandomFields.workspace_solve(
                        workspace,
                        right_hand_side,
                    )
                @warn(
                    "The equilibrated V1 precision required a relative " *
                    "diagonal shift for numerical positive definiteness.",
                    diagonal_shift = diagonal_shift,
                    maxlog = 1,
                )
                break
            catch retry_error
                retry_error isa PosDefException || rethrow()
                previous_shift = diagonal_shift
            end
        end
        recovered_solution === nothing && rethrow()
        recovered_solution
    end
end

function _equilibrated_workspace_solve(
    workspace,
    right_hand_side,
    scale::AbstractVector{Float64},
)
    size(right_hand_side, 1) == length(scale) || throw(
        DimensionMismatch(
            "The right-hand side and diagonal scaling dimensions differ.",
        ),
    )
    scaled_right_hand_side = scale .* right_hand_side
    scaled_solution = _workspace_solve_with_diagonal_recovery(
        workspace,
        scaled_right_hand_side,
    )
    return scale .* scaled_solution
end

"""
Run the package workspace Gauss-Newton loop with an exact diagonal congruence
scaling of every Newton precision. The aeroelastic state mixes variables whose
posterior diagonal entries can differ by more than 1e20. Factoring `Q` directly
can therefore make CHOLMOD report a false loss of positive definiteness even
though `Q = Q_prior + J'J` is positive definite. Factoring `D*Q*D` and mapping
the solution back solves the same linear system. If the normalized matrix is
still numerically rank deficient, the solve helper adds the smallest successful
diagonal shift from its bounded retry sequence.
"""
function _equilibrated_gaussian_approximation(
    prior::WorkspaceGMRF,
    observation_likelihood::ObservationLikelihood;
    x0::Union{Nothing,AbstractVector} = nothing,
    max_iter::Int = 50,
    mean_change_tol::Real = 1.0e-4,
    newton_dec_tol::Real = 1.0e-5,
    max_linesearch_iter::Int = 10,
    predictive_convergence::Bool = true,
    convergence_report = nothing,
    mean_only::Bool = false,
    verbose::Bool = false,
)
    prior.constraints === nothing || throw(ArgumentError(
        "The equilibrated joint solve expects an unconstrained workspace prior.",
    ))
    workspace = prior.workspace
    GaussianMarkovRandomFields.ensure_loaded!(prior)
    x_k = x0 === nothing ? copy(mean(prior)) : copy(x0)
    length(x_k) == length(mean(prior)) || throw(DimensionMismatch(
        "The initial state and prior dimensions differ.",
    ))
    diagonal_indices =
        GaussianMarkovRandomFields._diagonal_indices(workspace.Q)
    sparse_hessian_map = nothing
    alpha = 1.0
    decrement_previous = 0.0
    decrement = mean_change = relative_mean_change = NaN
    termination = :maximum_iterations
    iterations_executed = 0
    frozen_decrement = nothing
    if verbose
        println("Starting diagonally equilibrated workspace Fisher scoring...")
        flush(stdout)
    end

    for iteration in 1:max_iter
        iterations_executed = iteration
        Q_prior, information, prior_energy =
            GaussianMarkovRandomFields._prior_local(prior, x_k)
        likelihood_gradient = GaussianMarkovRandomFields.loggrad(
            x_k,
            observation_likelihood,
        )
        prior_gradient = Q_prior * x_k - information
        likelihood_hessian = GaussianMarkovRandomFields.loghessian(
            x_k,
            observation_likelihood,
        )
        equilibrated_hessian = _update_equilibrated_hessian!(
            workspace,
            likelihood_hessian,
            Q_prior.nzval,
            diagonal_indices,
            sparse_hessian_map,
        )
        sparse_hessian_map = equilibrated_hessian.sparse_hessian_map
        scale = equilibrated_hessian.scale

        negative_score = prior_gradient .- likelihood_gradient
        step = _equilibrated_workspace_solve(
            workspace,
            negative_score,
            scale,
        )
        decrement = dot(negative_score, step)
        isfinite(decrement) && decrement >= 0 ||
            error("Invalid squared Newton decrement: $decrement")
        trial = _domain_safe_ga_line_search(
            prior,
            Q_prior,
            information,
            prior_energy,
            observation_likelihood,
            x_k,
            step,
            alpha;
            max_linesearch_iter = max_linesearch_iter,
            verbose = verbose,
        )
        if trial === nothing
            termination = :line_search_failed
            mean_change = relative_mean_change = NaN
            break
        end
        alpha_previous = alpha
        alpha = trial.alpha
        x_new = trial.state

        mean_change = norm(x_new - x_k)
        relative_mean_change = mean_change / max(norm(x_k), 1.0e-10)
        reason = _ga_convergence_reason(
            decrement, mean_change, relative_mean_change,
            newton_dec_tol, mean_change_tol, alpha,
        )
        if verbose
            println(
                "  Iter $iteration/$max_iter: Newton dec = ",
                round(decrement; sigdigits = 3),
                ", alpha = ",
                round(alpha; sigdigits = 3),
            )
            flush(stdout)
        end
        if reason !== nothing
            termination = reason
            x_k = x_new
            verbose && println("  Converged after $iteration iterations")
            break
        end

        if predictive_convergence &&
                GaussianMarkovRandomFields._predict_converged(
                    decrement,
                    decrement_previous,
                    alpha,
                    alpha_previous,
                    newton_dec_tol,
                    iteration,
                )
            finish = _guarded_frozen_finish(
                prior, Q_prior, information, observation_likelihood,
                workspace, scale, trial, newton_dec_tol,
            )
            if finish !== nothing
                termination = :predictive_newton_decrement
                frozen_decrement = finish.first_decrement
                x_k = finish.state
                verbose && println("  Converged with frozen-factorization finish")
                break
            end
        end

        decrement_previous = decrement
        x_k = x_new
    end

    _record_ga_convergence!(
        convergence_report, termination, iterations_executed,
        decrement, mean_change, relative_mean_change, frozen_decrement,
    )
    if termination === :line_search_failed
        message = "Line search failed at iteration $iterations_executed. No acceptable step found."
        convergence_report === nothing && error(message)
        verbose && println("  ", message)
    end
    termination === :maximum_iterations && verbose &&
        println("  Reached max_iter without convergence")
    return mean_only ? copy(x_k) :
        GaussianMarkovRandomFields._workspace_build_result(
            prior,
            workspace,
            observation_likelihood,
            prior.constraints,
            x_k,
            diagonal_indices,
            sparse_hessian_map,
        )
end

# The frozen factorization can be inaccurate away from the mode. Accept the
# optional corrections only if every one passes the merit and decrement checks.
# Otherwise the caller continues from the last accepted ordinary step.
function _guarded_frozen_finish(
    prior, Q_prior, information, likelihood, workspace, scale, trial, newton_dec_tol,
)
    x, merit = trial.state, trial.merit
    first_decrement = nothing
    for j in 1:GaussianMarkovRandomFields._FROZEN_FINISH_STEPS
        gradient = (Q_prior * x - information) .- GaussianMarkovRandomFields.loggrad(x, likelihood)
        step = _equilibrated_workspace_solve(workspace, gradient, scale)
        decrement = dot(gradient, step)
        0 <= decrement < newton_dec_tol || return nothing
        j == 1 && (first_decrement = decrement)
        candidate = x - step
        candidate_merit = _domain_safe_trial_merit(prior, Q_prior, information, likelihood, candidate)
        isfinite(candidate_merit) &&
            candidate_merit <= merit + GaussianMarkovRandomFields._merit_atol(abs(merit)) ||
            return nothing
        x, merit = candidate, candidate_merit
    end
    return (; state = x, first_decrement)
end
