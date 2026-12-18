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
    max_linesearch_iter::Int, newton_dec_tol::Real, verbose::Bool, retry_full::Bool,
)
    loglik_k = GaussianMarkovRandomFields.loglik(x_k, likelihood)
    obj_current = energy_k - loglik_k
    isfinite(obj_current) || error("Line search requires a finite current-state merit.")
    obj_accept = obj_current + GaussianMarkovRandomFields._merit_atol(
        abs(energy_k) + abs(loglik_k),
    )
    if retry_full && alpha < one(alpha)
        x_full = x_k - step
        merit_full = _domain_safe_trial_merit(prior, Q_p, h, likelihood, x_full)
        if isfinite(merit_full) && merit_full <= obj_accept
            verbose && println("    Accepted full step (alpha=1)")
            return x_full, one(alpha)
        end
        verbose && println("    Full step rejected, resuming at alpha=", round(alpha; digits=4))
    end
    for ls_iter in 1:max_linesearch_iter
        candidate_scale = alpha
        candidate = x_k - candidate_scale * step
        merit = _domain_safe_trial_merit(prior, Q_p, h, likelihood, candidate)
        if isfinite(merit) && merit <= obj_accept
            alpha = sqrt(alpha)
            verbose && ls_iter > 1 && println(
                "    Accepted at alpha=", round(candidate_scale; digits=3),
                " after ", ls_iter, " backtracks",
            )
            return candidate, alpha
        end
        alpha *= 0.1
        verbose && println("    Backtrack: alpha=", round(alpha; digits=4))
        if alpha * norm(step, Inf) < newton_dec_tol / 1000 && isfinite(merit)
            # Keep GMRF 0.14's small-step behavior for valid states. Its
            # previous candidate must never be accepted if outside the domain.
            return candidate, alpha
        end
    end
    # GMRF takes one final, smaller step after exhausting the backtrack budget.
    # Check it explicitly so invalid trials cannot escape via this fallback.
    candidate = x_k - alpha * step
    isfinite(_domain_safe_trial_merit(prior, Q_p, h, likelihood, candidate)) ||
        error("Line search exhausted without a finite admissible trial state.")
    return candidate, alpha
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
        alpha_previous = alpha
        x_new, alpha = _domain_safe_ga_line_search(
            prior,
            Q_prior,
            information,
            prior_energy,
            observation_likelihood,
            x_k,
            step,
            alpha;
            max_linesearch_iter = max_linesearch_iter,
            newton_dec_tol = newton_dec_tol,
            verbose = verbose,
            retry_full = true,
        )

        # Match GMRF 0.14's workspace loop: squared, undamped Newton
        # decrement and ordinary Euclidean changes in the accepted state.
        decrement = dot(negative_score, step)
        mean_change = norm(x_new - x_k)
        relative_mean_change = mean_change / max(norm(x_k), 1.0e-10)
        reason = _ga_convergence_reason(
            decrement, mean_change, relative_mean_change,
            newton_dec_tol, mean_change_tol,
        )
        if verbose
            println(
                "  Iter $iteration/$max_iter: Newton dec = ",
                round(decrement; sigdigits = 3),
                ", alpha = ",
                round(alpha; digits = 3),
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
            # Record the first polishing decrement: this is the framework's
            # actual convergence check, not the predictor's extrapolation.
            first_decrement = Ref{Union{Nothing,Float64}}(nothing)
            solve_with_current_factor = function (gradient)
                correction = _equilibrated_workspace_solve(
                    workspace, gradient, scale,
                )
                if first_decrement[] === nothing
                    first_decrement[] = dot(gradient, correction)
                end
                return correction
            end
            x_final = GaussianMarkovRandomFields._frozen_finish(
                prior,
                observation_likelihood,
                solve_with_current_factor,
                x_new,
                newton_dec_tol,
                verbose,
                iteration,
            )
            if x_final !== nothing
                termination = :predictive_newton_decrement
                frozen_decrement = first_decrement[]
                x_k = x_final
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
