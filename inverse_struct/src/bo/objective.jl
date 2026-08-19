
const DEFAULT_FIELD_DISTANCE_WEIGHTS = (
    w=1.0,
    theta1=0.0,
    theta2=0.0,
)

function relative_field_errors(
    u::AbstractVector,
    u_ref::AbstractVector,
    model::StructuralModel,
)
    length(u) == length(u_ref) ||
        throw(DimensionMismatch("State and reference must have the same length.",))
    length(u) == spatial_dimension(model) ||
        throw(DimensionMismatch("State length does not match the structural model.",))

    w_dofs, theta1_dofs, theta2_dofs = field_dof_indices(model.plate.dh)

    function relative_error(dofs)
        field = view(u, dofs)
        reference_field = view(u_ref, dofs)

        return norm(field .- reference_field, 1) / norm(reference_field, 1)
    end

    return (
        w=relative_error(w_dofs),
        theta1=relative_error(theta1_dofs),
        theta2=relative_error(theta2_dofs),
    )
end

function distance(
    u::AbstractVector,
    u_ref::AbstractVector,
    model::StructuralModel;
    weights=DEFAULT_FIELD_DISTANCE_WEIGHTS,
)
    all(weight -> isfinite(weight) && weight >= 0, weights) ||
        throw(ArgumentError(
            "Field-distance weights must be finite and non-negative.",
        ))

    field_errors = relative_field_errors(u, u_ref, model)
    return (
        weights.w * field_errors.w +
        weights.theta1 * field_errors.theta1 +
        weights.theta2 * field_errors.theta2
    )
end

function trajectory_distance(
    trajectory::AbstractMatrix,
    reference::AbstractMatrix,
)
    size(trajectory) == size(reference) ||
        throw(DimensionMismatch(
            "Observation trajectories must have equal sizes.",
        ))
    size(trajectory, 2) >= 1 ||
        throw(ArgumentError(
            "Observation trajectories must not be empty.",
        ))

    L1_norm = 1
    distance = sum(
        begin
            observed = view(trajectory, :, step)
            expected = view(reference, :, step)
            norm(observed .- expected, L1_norm)
        end
        for step in axes(trajectory, 2)
    )
    normalizer = sum(
        begin
            norm(view(reference, :, step), L1_norm)
        end
        for step in axes(reference, 2)
    )

    return distance / normalizer
end
