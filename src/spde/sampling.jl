function _space_time_block_structure(
    mean::AbstractVector,
    model::StructuralSPDEModel,
)
    structural = model.structural
    n_full = spatial_dimension(structural)
    n_free = length(structural.free_dofs)
    block_size = 2 * n_free
    length(mean) % block_size == 0 ||
        throw(DimensionMismatch(
            "Mean does not contain complete time blocks.",
        ))
    n_steps = length(mean) ÷ block_size
    return (; n_full, n_free, block_size, n_steps)
end

function _store_displacement!(
    trajectories,
    state_deviation,
    mean,
    model::StructuralSPDEModel,
    step,
    sample_index,
)
    structure = _space_time_block_structure(mean, model)
    offset = (step - 1) * structure.block_size
    mean_displacement =
        view(mean, (offset + 1):(offset + structure.n_free))
    trajectories[
        model.structural.free_dofs,
        step,
        sample_index,
    ] .= model.scaling.displacement .* (
        mean_displacement +
        view(state_deviation, 1:structure.n_free)
    )
    return nothing
end

"""
Draw physical displacement trajectories using block forward substitution.
This method is intended for primal floating-point precision roots.
"""
function sample_displacement_trajectory(
    mean::AbstractVector,
    root::SparseMatrixCSC,
    model::StructuralSPDEModel,
    n_samples::Integer=1;
    rng::AbstractRNG=Random.default_rng(),
    batch_size::Integer=32,
)
    n_samples >= 1 ||
        throw(ArgumentError("n_samples must be positive."))
    batch_size >= 1 ||
        throw(ArgumentError("batch_size must be positive."))

    structure = _space_time_block_structure(mean, model)
    size(root) == (length(mean), length(mean)) ||
        throw(DimensionMismatch(
            "Precision root must match the mean.",
        ))
    eltype(root) <: AbstractFloat ||
        throw(ArgumentError(
            "Random sampling requires a primal floating-point root. " *
            "Use fixed innovations for ForwardDiff evaluations.",
        ))

    first_block = 1:structure.block_size
    initial_block = sparse(root[first_block, first_block])
    initial_factorization = lu(initial_block)

    transition_factorization = nothing
    coupling_block = spzeros(
        eltype(root),
        structure.block_size,
        structure.block_size,
    )
    if structure.n_steps > 1
        second_block =
            (structure.block_size + 1):(2 * structure.block_size)
        transition_block =
            sparse(root[second_block, second_block])
        coupling_block =
            sparse(-root[second_block, first_block])
        transition_factorization = lu(transition_block)
    end

    T = promote_type(eltype(mean), eltype(root))
    trajectories = zeros(
        T,
        structure.n_full,
        structure.n_steps,
        n_samples,
    )

    for first_sample in 1:batch_size:n_samples
        last_sample =
            min(first_sample + batch_size - 1, n_samples)
        sample_indices = first_sample:last_sample
        batch_count = length(sample_indices)
        innovations =
            Matrix{T}(undef, structure.block_size, batch_count)
        rhs = similar(innovations)
        state = similar(innovations)
        next_state = similar(innovations)

        randn!(rng, innovations)
        copyto!(state, innovations)
        ldiv!(initial_factorization, state)
        for (local_sample, sample_index) in
            enumerate(sample_indices)
            _store_displacement!(
                trajectories,
                view(state, :, local_sample),
                mean,
                model,
                1,
                sample_index,
            )
        end

        for step in 2:structure.n_steps
            mul!(rhs, coupling_block, state)
            randn!(rng, innovations)
            rhs .+= innovations
            copyto!(next_state, rhs)
            ldiv!(transition_factorization, next_state)
            state, next_state = next_state, state

            for (local_sample, sample_index) in
                enumerate(sample_indices)
                _store_displacement!(
                    trajectories,
                    view(state, :, local_sample),
                    mean,
                    model,
                    step,
                    sample_index,
                )
            end
        end
    end
    return trajectories
end

"""
Reparameterized sampling with fixed standard-normal innovations. This path is
deterministic and remains differentiable with ForwardDiff.
"""
function sample_displacement_trajectory(
    mean::AbstractVector,
    root::SparseMatrixCSC,
    model::StructuralSPDEModel,
    innovations::AbstractArray{<:Real,3},
)
    structure = _space_time_block_structure(mean, model)
    size(innovations, 1) == structure.block_size ||
        throw(DimensionMismatch(
            "Innovation state dimension is incorrect.",
        ))
    size(innovations, 2) == structure.n_steps ||
        throw(DimensionMismatch(
            "Innovation time dimension is incorrect.",
        ))
    n_samples = size(innovations, 3)
    n_samples >= 1 ||
        throw(ArgumentError(
            "At least one innovation sample is required.",
        ))

    first_block = 1:structure.block_size
    initial_block =
        sparse(root[first_block, first_block])
    initial_solver =
        build_direct_linear_solver(initial_block)

    transition_block = nothing
    transition_solver = nothing
    coupling_block = nothing
    if structure.n_steps > 1
        second_block =
            (structure.block_size + 1):(2 * structure.block_size)
        transition_block =
            sparse(root[second_block, second_block])
        transition_solver =
            build_direct_linear_solver(transition_block)
        coupling_block =
            sparse(-root[second_block, first_block])
    end

    T = promote_type(
        eltype(mean),
        eltype(root),
        eltype(innovations),
    )
    trajectories = zeros(
        T,
        structure.n_full,
        structure.n_steps,
        n_samples,
    )

    for sample_index in 1:n_samples
        initial_rhs =
            T.(view(innovations, :, 1, sample_index))
        state = solve_linear_system(
            initial_solver,
            initial_block,
            initial_rhs,
        )
        _store_displacement!(
            trajectories,
            state,
            mean,
            model,
            1,
            sample_index,
        )

        for step in 2:structure.n_steps
            rhs =
                coupling_block * state +
                T.(view(innovations, :, step, sample_index))
            state = solve_linear_system(
                transition_solver,
                transition_block,
                rhs,
            )
            _store_displacement!(
                trajectories,
                state,
                mean,
                model,
                step,
                sample_index,
            )
        end
    end
    return trajectories
end
