function residual_space_time(
    step_residual!,
    allocate_step_workspace,
    initial_potential,
    initial_displacement,
    initial_structural_velocity,
    n_time_steps::Integer,
    n_state_per_step::Integer,
    n_residuals_per_step::Integer,
)
    n_time_steps > 0 || throw(ArgumentError(
        "n_time_steps must be positive.",
    ))

    n_space_time_residuals = n_time_steps * n_residuals_per_step
    workspace_cache = GeneralLazyBufferCache(
        space_time_state -> [
            allocate_step_workspace(space_time_state)
            for _ in 1:n_time_steps
        ],
    )

    operator = function residual!(space_time_state)
        residual = similar(
            space_time_state,
            n_space_time_residuals,
        )
        workspaces = workspace_cache[space_time_state]

        for time_step in 1:n_time_steps
            state_offset = (time_step - 1) * n_state_per_step
            residual_offset =
                (time_step - 1) * n_residuals_per_step

            state_at_time = @view space_time_state[
                (state_offset + 1):(state_offset + n_state_per_step)
            ]
            residual_at_time = @view residual[
                (residual_offset + 1):(residual_offset + n_residuals_per_step)
            ]
            workspace = workspaces[time_step]

            if time_step == 1
                potential_previous = initial_potential
                flow_previous = nothing
                displacement_previous = initial_displacement
                structural_velocity_previous =
                    initial_structural_velocity
            else
                previous_workspace = workspaces[time_step - 1]
                potential_previous = previous_workspace.potential
                flow_previous = previous_workspace.flow
                displacement_previous =
                    previous_workspace.displacement
                structural_velocity_previous =
                    previous_workspace.structural_velocity
            end

            step_residual!(
                residual_at_time,
                state_at_time,
                potential_previous,
                flow_previous,
                displacement_previous,
                structural_velocity_previous,
                workspace,
            )
        end

        return residual
    end

    return operator
end
