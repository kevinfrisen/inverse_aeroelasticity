"""
Compute the dimensionless reduced deterministic space-time mean.
"""
function solve_spde_mean(
    model::StructuralSPDEModel,
    n_steps::Integer,
)
    structural = model.structural
    scaling = model.scaling
    states = solve_trajectory(structural, n_steps)
    n_full = spatial_dimension(structural)
    free_dofs = structural.free_dofs
    n_free = length(free_dofs)
    block_size = 2 * n_free
    T = promote_type(
        eltype(structural),
        eltype(scaling.displacement),
        eltype(scaling.velocity),
    )
    mean = Vector{T}(undef, block_size * n_steps)

    for (step, state) in enumerate(states)
        offset = (step - 1) * block_size
        displacement =
            view(state, 1:n_full)
        velocity =
            view(state, (n_full + 1):(2 * n_full))

        mean[(offset + 1):(offset + n_free)] .=
            restrict_field_to_free_dofs(
                displacement,
                free_dofs,
            ) ./ scaling.displacement
        mean[
            (offset + n_free + 1):(offset + block_size)
        ] .= restrict_field_to_free_dofs(
            velocity,
            free_dofs,
        ) ./ scaling.velocity
    end
    return mean
end

function solve_spde_precision(
    model::StructuralSPDEModel,
    n_steps::Integer,
    initial_precision::AbstractMatrix=
        initial_state_precision(model),
)
    root = joint_state_precision_sqrt(
        model,
        initial_precision,
        n_steps,
    )
    expected_dimension =
        spatial_state_dimension(model) * n_steps
    size(root) == (expected_dimension, expected_dimension) ||
        throw(DimensionMismatch(
            "Space-time precision root has the wrong size.",
        ))
    return root
end