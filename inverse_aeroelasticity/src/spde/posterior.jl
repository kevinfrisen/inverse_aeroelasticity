"""Compute marginal standard deviations from a joint GMRF."""
function gmrf_standard_deviation(posterior::AbstractGMRF)
    # The posterior already uses CHOLMOD, whose selected inversion returns the
    # marginal variances. Re-wrapping its already symmetric precision can fail
    # on Julia 1.10 when the stored triangle does not match the requested
    # `uplo`, and would discard the existing factorization.
    standard_deviation = GaussianMarkovRandomFields.std(posterior)
    all(isfinite, standard_deviation) || error(
        "The joint marginal standard deviation is not finite.",
    )
    minimum(standard_deviation) >= 0.0 || error(
        "The joint marginal standard deviation contains a negative " *
        "entry: $(minimum(standard_deviation)).",
    )
    return Float64.(standard_deviation)
end

function _has_structural_entry(
    matrix::SparseMatrixCSC,
    row::Integer,
    column::Integer,
)
    rows = rowvals(matrix)
    for index in nzrange(matrix, column)
        stored_row = rows[index]
        stored_row == row && return true
        stored_row > row && return false
    end
    return false
end

function _assert_linear_projection_pattern(
    precision::SparseMatrixCSC,
    projection::SparseMatrixCSC,
)
    size(precision, 1) == size(precision, 2) || throw(DimensionMismatch(
        "The posterior precision must be square.",
    ))
    size(projection, 2) == size(precision, 1) || throw(DimensionMismatch(
        "The projection has $(size(projection, 2)) columns, but the " *
        "posterior has $(size(precision, 1)) variables.",
    ))

    # `linear_predictor_marginals` obtains the local covariance entries from
    # selected inversion. It is exact only when every structurally required
    # entry of A'A is present in the (symmetric) precision pattern. Check the
    # row supports directly so cancellations in a numerical A'A product
    # cannot hide a required entry.
    projection_transpose = sparse(transpose(projection))
    support_rows = rowvals(projection_transpose)
    for output_index in axes(projection, 1)
        support = @view support_rows[nzrange(
            projection_transpose,
            output_index,
        )]
        for first_index in support, second_index in support
            if !_has_structural_entry(precision, first_index, second_index) &&
               !_has_structural_entry(precision, second_index, first_index)
                throw(ArgumentError(
                    "The posterior precision pattern is missing entry " *
                    "($first_index, $second_index), which is required by " *
                    "the structural observation projection A'A. Selected " *
                    "inversion would underestimate the projected variance; " *
                    "include this pattern in the posterior precision or use " *
                    "posterior sampling.",
                ))
            end
        end
    end
    return nothing
end

function _joint_structural_observation_projection(
    solver,
    observation_operator::AbstractMatrix,
)
    structural_observation = solver.structural_observation
    H_w = structural_observation.H_w
    w_reference = structural_observation.w_reference
    displacement_indices = collect(solver.state.layout.displacement)
    n_state = length(solver.state.zero)
    n_time_steps = solver.settings.n_time_steps

    n_time_steps >= 1 || throw(ArgumentError(
        "The solver must contain at least one time step.",
    ))
    size(observation_operator, 1) >= 1 || throw(ArgumentError(
        "The observation operator must contain at least one observation.",
    ))
    size(observation_operator, 2) == size(H_w, 1) ||
        throw(DimensionMismatch(
            "The observation operator has $(size(observation_operator, 2)) " *
            "columns, but the structural displacement map has " *
            "$(size(H_w, 1)) rows.",
        ))
    size(H_w, 2) == length(displacement_indices) ||
        throw(DimensionMismatch(
            "The structural displacement map has $(size(H_w, 2)) columns, " *
            "but the state layout contains $(length(displacement_indices)) " *
            "displacement variables.",
        ))
    length(w_reference) == size(H_w, 1) || throw(DimensionMismatch(
        "The structural reference has $(length(w_reference)) entries, but " *
        "the structural displacement map has $(size(H_w, 1)) rows.",
    ))
    all(index -> 1 <= index <= n_state, displacement_indices) ||
        throw(DimensionMismatch(
            "The displacement layout contains an index outside the " *
            "$n_state-variable one-step state.",
        ))

    observed_displacement = sparse(observation_operator * H_w)
    dropzeros!(observed_displacement)
    all(isfinite, nonzeros(observed_displacement)) || error(
        "The structural observation projection is not finite.",
    )
    observed_reference = Vector{Float64}(
        observation_operator * w_reference,
    )
    all(isfinite, observed_reference) || error(
        "The observed structural reference is not finite.",
    )

    local_rows, local_columns, local_values = findnz(observed_displacement)
    one_step_projection = sparse(
        local_rows,
        displacement_indices[local_columns],
        Float64.(local_values),
        size(observation_operator, 1),
        n_state,
    )
    time_identity = spdiagm(0 => ones(Float64, n_time_steps))
    joint_projection = sparse(kron(time_identity, one_step_projection))
    dropzeros!(joint_projection)
    joint_offset = repeat(observed_reference, n_time_steps)
    return joint_projection, joint_offset
end

"""
    structural_observation_marginals(solver, posterior, observation_operator)

Return the exact posterior mean and marginal standard deviation of vertical
structural displacement on a common observation grid. The returned matrices
have one row per observation point and one column per time step.

The projection includes the structural reference offset and propagates the
full joint GMRF covariance as `diag(A * cov(posterior) * A')`. Marginal state
standard deviations cannot be interpolated directly because that would omit
covariances between structural degrees of freedom. The sparse selected-inverse
calculation is used only after verifying that the posterior precision pattern
contains every entry required by `A'A`.
"""
function structural_observation_marginals(
    solver,
    posterior::AbstractGMRF,
    observation_operator::AbstractMatrix,
)
    projection, offset = _joint_structural_observation_projection(
        solver,
        observation_operator,
    )
    length(posterior) == size(projection, 2) || throw(DimensionMismatch(
        "The posterior has $(length(posterior)) variables, but the joint " *
        "structural projection requires $(size(projection, 2)).",
    ))

    precision = GaussianMarkovRandomFields.precision_matrix(posterior)
    precision isa SparseMatrixCSC || throw(ArgumentError(
        "Structural observation marginals require a sparse posterior " *
        "precision matrix.",
    ))
    _assert_linear_projection_pattern(precision, projection)

    n_outputs = size(projection, 1)
    base_likelihood = NormalLikelihood(
        IdentityLink(),
        zeros(Float64, n_outputs),
        1.0,
        1.0,
        0.0,
        nothing,
    )
    projected_likelihood = LinearlyTransformedLikelihood(
        base_likelihood,
        projection,
        offset,
    )
    projected_mean, projected_variance, _ =
        GaussianMarkovRandomFields.linear_predictor_marginals(
            posterior,
            projected_likelihood,
        )

    all(isfinite, projected_mean) || error(
        "The projected structural posterior mean is not finite.",
    )
    all(isfinite, projected_variance) || error(
        "The projected structural posterior variance is not finite.",
    )
    minimum(projected_variance) >= 0.0 || error(
        "The projected structural posterior variance contains a negative " *
        "entry: $(minimum(projected_variance)).",
    )

    n_points = size(observation_operator, 1)
    n_time_steps = solver.settings.n_time_steps
    return (
        mean = Matrix(reshape(
            Float64.(projected_mean),
            n_points,
            n_time_steps,
        )),
        standard_deviation = Matrix(reshape(
            sqrt.(Float64.(projected_variance)),
            n_points,
            n_time_steps,
        )),
    )
end

# Expand marginal standard deviations through a pure Dirichlet constraint
# matrix. A row with multiple reduced entries would require their covariances,
# which are not available from marginal variances alone.
function expand_dirichlet_standard_deviation(
    constraint_matrix::SparseMatrixCSC,
    reduced_standard_deviation::AbstractVector,
)
    size(constraint_matrix, 2) == length(reduced_standard_deviation) ||
        throw(DimensionMismatch(
            "Constraint matrix has $(size(constraint_matrix, 2)) columns, " *
            "but the reduced standard deviation has " *
            "$(length(reduced_standard_deviation)) entries.",
        ))

    T = promote_type(
        eltype(constraint_matrix),
        eltype(reduced_standard_deviation),
    )
    full_variance = zeros(T, size(constraint_matrix, 1))
    row_has_entry = falses(size(constraint_matrix, 1))
    rows = rowvals(constraint_matrix)

    for column in axes(constraint_matrix, 2)
        sigma = reduced_standard_deviation[column]
        isfinite(sigma) || error(
            "Reduced standard deviation $column is not finite.",
        )
        sigma >= zero(sigma) || error(
            "Reduced standard deviation $column is negative.",
        )

        for index in nzrange(constraint_matrix, column)
            coefficient = constraint_matrix.nzval[index]
            iszero(coefficient) && continue
            row = rows[index]
            row_has_entry[row] && error(
                "Full dof $row depends on multiple reduced dofs. " *
                "Its marginal variance requires covariance entries.",
            )
            row_has_entry[row] = true
            full_variance[row] = abs2(coefficient) * abs2(sigma)
        end
    end

    return sqrt.(full_variance)
end
