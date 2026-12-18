function _update_structural_observation!(solver, states)
    layout = solver.state.layout.displacement
    observation = solver.structural_observation
    structural_w = solver.workspace.structural_w
    for time_step in axes(states, 2)
        w_at_time = @view structural_w[:, time_step]
        mul!(
            w_at_time,
            observation.H_w,
            @view(states[layout, time_step]),
        )
        w_at_time .+= observation.w_reference
    end
    return maximum(abs, structural_w)
end

function _structural_observation(solver, states::AbstractMatrix{T}) where {T}
    displacement_range = solver.state.layout.displacement
    observation = solver.structural_observation
    structural_w = Matrix{T}(
        undef,
        size(observation.H_w, 1),
        size(states, 2),
    )
    for time_step in axes(states, 2)
        w_at_time = @view structural_w[:, time_step]
        mul!(
            w_at_time,
            observation.H_w,
            @view(states[displacement_range, time_step]),
        )
        w_at_time .+= observation.w_reference
    end
    return structural_w
end
