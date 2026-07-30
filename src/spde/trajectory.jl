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

"""
Convert a dimensionless reduced SPDE mean into a physical displacement
trajectory. The returned matrix is indexed as
`displacements[spatial_dof, time_step]`.
"""
function mean_displacement_trajectory(
    mean::AbstractVector,
    model::StructuralSPDEModel,
)
    structure = _space_time_block_structure(mean, model)
    structural = model.structural
    displacements = zeros(
        promote_type(
            eltype(mean),
            eltype(model.scaling.displacement),
        ),
        structure.n_full,
        structure.n_steps,
    )

    for step in 1:structure.n_steps
        offset = (step - 1) * structure.block_size
        reduced_displacement = view(
            mean,
            (offset + 1):(offset + structure.n_free),
        )
        displacements[
            structural.free_dofs,
            step,
        ] .= model.scaling.displacement .* reduced_displacement
    end
    return displacements
end

"""
    solve_spde_precision(
        model,
        n_steps,
        initial_precision=initial_state_precision(model);
        precision_scales=(w=1, theta1=1, theta2=1),
    )

Return the space-time precision root with fieldwise scaling of the spatial
Matérn precision. A scale `c` multiplies the precision associated with that
field by `c`; the separate initial-state precision remains unchanged.
"""
function solve_spde_precision(
    model::StructuralSPDEModel,
    n_steps::Integer,
    initial_precision::AbstractMatrix=
        initial_state_precision(model);
    precision_scales=(
        w=1.0,
        theta1=1.0,
        theta2=1.0,
    ),
)
    root = joint_state_precision_sqrt(
        model,
        initial_precision,
        n_steps,
        precision_scales=precision_scales,
    )
    expected_dimension =
        spatial_state_dimension(model) * n_steps
    size(root) == (expected_dimension, expected_dimension) ||
        throw(DimensionMismatch(
            "Space-time precision root has the wrong size.",
        ))
    return root
end
