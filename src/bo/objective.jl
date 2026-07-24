
function distance(u::AbstractVector, u_ref::AbstractVector, problem::StructuralProblem)
    field_errors = relative_field_errors(u, u_ref, problem)
    return field_errors.w
end

function trajectory_distance(
    u_trajectory::AbstractVector{<:AbstractVector},
    u_ref_trajectory::AbstractVector{<:AbstractVector},
    problem::StructuralProblem;
)
    length(u_trajectory) == length(u_ref_trajectory) ||
        throw(DimensionMismatch(
            "Trajectory and reference must have the same number of time steps.", ))
    isempty(u_trajectory) &&
        throw(ArgumentError("The trajectories must not be empty."))

    distances_by_time = [
        distance(
            u_trajectory[step],
            u_ref_trajectory[step],
            problem;
        )
        for step in eachindex(u_trajectory)
    ]

    return problem.Δt * sum(distances_by_time)
end