function equilibrated_sparse_factorization(
    A::SparseMatrixCSC;
    equilibration_steps::Integer=3,
)
    equilibration_steps >= 0 ||
        throw(ArgumentError(
            "equilibration_steps must be non-negative.",
        ))
    T = eltype(A)
    original = sparse(A)
    scaled = copy(original)
    left_scale = ones(T, size(A, 1))
    right_scale = ones(T, size(A, 2))

    for _ in 1:equilibration_steps
        row_norms =
            sqrt.(vec(sum(abs2, scaled; dims=2)))
        all(value -> isfinite(value) && value > 0, row_norms) ||
            throw(ArgumentError(
                "Equilibration requires positive row norms.",
            ))
        row_scale = one(T) ./ row_norms
        scaled =
            sparse(spdiagm(0 => row_scale) * scaled)
        left_scale .*= row_scale

        column_norms =
            sqrt.(vec(sum(abs2, scaled; dims=1)))
        all(
            value -> isfinite(value) && value > 0,
            column_norms,
        ) || throw(ArgumentError(
            "Equilibration requires positive column norms.",
        ))
        column_scale = one(T) ./ column_norms
        scaled = sparse(
            scaled * spdiagm(0 => column_scale),
        )
        right_scale .*= column_scale
    end

    return (
        matrix=original,
        left_scale=left_scale,
        right_scale=right_scale,
        factorization=qr(scaled),
    )
end

function solve_equilibrated_sparse(
    factorized,
    rhs::AbstractMatrix;
    refinement_steps::Integer=5,
    residual_tolerance::Real=1.0e-10,
)
    A = factorized.matrix
    scaled_solution =
        factorized.factorization \
        (factorized.left_scale .* rhs)
    solution =
        factorized.right_scale .* scaled_solution
    rhs_norm = max(norm(rhs), eps(real(one(eltype(A)))))
    relative_residual =
        norm(rhs - A * solution) / rhs_norm

    for _ in 1:refinement_steps
        relative_residual <= residual_tolerance && break
        residual = rhs - A * solution
        correction =
            factorized.factorization \
            (factorized.left_scale .* residual)
        solution .+=
            factorized.right_scale .* correction
        relative_residual =
            norm(rhs - A * solution) / rhs_norm
    end
    return solution, relative_residual
end

function marginal_std_from_square_root(
    root::SparseMatrixCSC,
    block_size::Integer,
    n_steps::Integer;
    samples::Integer=100,
    batch_size::Integer=32,
    equilibration_steps::Integer=3,
    refinement_steps::Integer=2,
    residual_tolerance::Real=1.0e-10,
    rng::AbstractRNG=Random.default_rng(),
)
    block_size >= 1 ||
        throw(ArgumentError("block_size must be positive."))
    n_steps >= 1 ||
        throw(ArgumentError("n_steps must be positive."))
    samples >= 1 ||
        throw(ArgumentError("samples must be positive."))
    batch_size >= 1 ||
        throw(ArgumentError("batch_size must be positive."))
    expected_dimension = block_size * n_steps
    size(root) == (expected_dimension, expected_dimension) ||
        throw(DimensionMismatch(
            "Precision root has the wrong size.",
        ))

    first_block = 1:block_size
    initial_factorization =
        equilibrated_sparse_factorization(
            sparse(root[first_block, first_block]);
            equilibration_steps=equilibration_steps,
        )
    T = eltype(root)
    real_type = typeof(real(zero(T)))
    marginal_variance =
        zeros(real_type, expected_dimension)
    maximum_residual = zero(real_type)

    transition_factorization = nothing
    coupling_block =
        spzeros(T, block_size, block_size)
    if n_steps > 1
        second_block =
            (block_size + 1):(2 * block_size)
        transition_factorization =
            equilibrated_sparse_factorization(
                sparse(root[second_block, second_block]);
                equilibration_steps=equilibration_steps,
            )
        coupling_block =
            sparse(-root[second_block, first_block])
    end

    function accumulate!(offset, state)
        @inbounds for sample in axes(state, 2)
            for index in axes(state, 1)
                marginal_variance[offset + index] +=
                    real(abs2(state[index, sample]))
            end
        end
    end

    for first_sample in 1:batch_size:samples
        batch_count =
            min(batch_size, samples - first_sample + 1)
        rhs = Matrix{T}(undef, block_size, batch_count)
        @inbounds for index in eachindex(rhs)
            rhs[index] =
                rand(rng, Bool) ? one(T) : -one(T)
        end

        state, residual = solve_equilibrated_sparse(
            initial_factorization,
            rhs;
            refinement_steps=refinement_steps,
            residual_tolerance=residual_tolerance,
        )
        maximum_residual = max(maximum_residual, residual)
        accumulate!(0, state)

        for step in 2:n_steps
            mul!(rhs, coupling_block, state)
            @inbounds for index in eachindex(rhs)
                rhs[index] +=
                    rand(rng, Bool) ? one(T) : -one(T)
            end
            state, residual = solve_equilibrated_sparse(
                transition_factorization,
                rhs;
                refinement_steps=refinement_steps,
                residual_tolerance=residual_tolerance,
            )
            maximum_residual =
                max(maximum_residual, residual)
            accumulate!((step - 1) * block_size, state)
        end
    end

    marginal_variance ./= samples
    maximum_residual <= 1.0e-6 ||
        @warn(
            "Stochastic block solves may be inaccurate.",
            maximum_residual,
        )
    all(isfinite, marginal_variance) ||
        error("Marginal variance estimation produced non-finite values.")
    return sqrt.(marginal_variance)
end
