"""
Return a sparse upper factor `H` satisfying `Q ≈ H' * H`.
"""
function sparse_upper_cholesky_root(
    Q::SparseMatrixCSC{T,Int},
) where {T<:AbstractFloat}
    factorization = cholesky(Symmetric(Q); check=true)
    lower = sparse(factorization.L)
    permutation = factorization.p
    n = size(Q, 1)
    P = sparse(
        1:n,
        permutation,
        ones(T, n),
        n,
        n,
    )
    return sparse(lower' * P)
end

# CHOLMOD cannot factor sparse Dual matrices. For material derivatives these
# matrices contain zero partials, so factorize recursively on the value and
# lift the constant factor back to the original Dual type.
function sparse_upper_cholesky_root(
    Q::SparseMatrixCSC{D,Int},
) where {D<:ForwardDiff.Dual}
    value_matrix = sparse_with_values(
        Q,
        ForwardDiff.value.(Q.nzval),
    )
    value_root = sparse_upper_cholesky_root(value_matrix)
    dual_zero = zero(D)
    return sparse_with_values(
        value_root,
        [dual_zero + value for value in value_root.nzval],
    )
end

function initial_state_precision(
    model::StructuralSPDEModel;
    scale::Real=1.0e8,
)
    primal_value(scale) > 0 ||
        throw(ArgumentError("Initial precision scale must be positive."))
    T = promote_type(eltype(model.structural), typeof(scale))
    dimension = spatial_state_dimension(model)
    return spdiagm(
        0 => fill(convert(T, scale), dimension),
    )
end

"""
Assemble the block-bidiagonal square root `B` of the complete dimensionless
space-time precision without forming the normal equations `B' * B`.
"""
function joint_state_precision_sqrt(
    model::StructuralSPDEModel,
    initial_precision::AbstractMatrix,
    n_steps::Integer,
)
    n_steps >= 1 ||
        throw(ArgumentError("n_steps must be at least one."))

    structural = model.structural
    scaling = model.scaling
    full_dimension = size(structural.M, 1)
    free_dofs = structural.free_dofs
    n_free = length(free_dofs)
    block_size = 2 * n_free
    state_free_dofs =
        vcat(free_dofs, full_dimension .+ free_dofs)

    A_physical =
        sparse(structural.A[state_free_dofs, state_free_dofs])
    M = sparse(structural.M[free_dofs, free_dofs])
    Q = sparse(
        parent(model.prior.precision)[free_dofs, free_dofs],
    )
    Q_initial = sparse(initial_precision)

    size(A_physical) == (block_size, block_size) ||
        throw(DimensionMismatch(
            "Reduced structural matrix has the wrong size.",
        ))
    size(Q_initial) == size(A_physical) ||
        throw(DimensionMismatch(
            "Initial precision must match the reduced state.",
        ))

    T = promote_type(
        eltype(A_physical),
        eltype(M),
        eltype(Q),
        eltype(Q_initial),
        eltype(scaling.displacement),
        eltype(scaling.velocity),
        typeof(structural.Δt),
    )
    displacement_scale = spdiagm(0 => T.(scaling.displacement))
    velocity_scale = spdiagm(0 => T.(scaling.velocity))
    state_scaling = blockdiag(displacement_scale, velocity_scale)
    scaled_A = sparse(A_physical * state_scaling)

    initial_root = sparse_upper_cholesky_root(Q_initial)
    n_steps == 1 && return initial_root

    dynamic_mass = M / structural.Δt
    spatial_root = sparse_upper_cholesky_root(Q)
    previous_displacement = sparse(
        hcat(
            displacement_scale,
            spzeros(T, n_free, n_free),
        ),
    )
    previous_velocity = sparse(
        hcat(
            spzeros(T, n_free, n_free),
            dynamic_mass * velocity_scale,
        ),
    )
    next_displacement = sparse(scaled_A[1:n_free, :])
    next_velocity = sparse(scaled_A[(n_free + 1):block_size, :])

    previous_root = sparse(
        vcat(
            spatial_root * previous_displacement,
            spatial_root * previous_velocity,
        ),
    )
    next_root = sparse(
        vcat(
            spatial_root * next_displacement,
            spatial_root * next_velocity,
        ),
    )

    diagonal_roots = (
        initial_root,
        ntuple(_ -> next_root, n_steps - 1)...,
    )
    B = blockdiag(diagonal_roots...)
    time_shift = spdiagm(-1 => ones(T, n_steps - 1))
    B = sparse(B + kron(time_shift, -previous_root))
    dropzeros!(B)
    return B
end
