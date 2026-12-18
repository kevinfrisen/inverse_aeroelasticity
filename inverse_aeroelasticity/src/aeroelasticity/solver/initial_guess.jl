function safe_residual_norm(residual_function, state::AbstractVector)
    try
        residual = residual_function(state)
        residual_norm = norm(residual)
        return isfinite(residual_norm) ? Float64(residual_norm) : Inf
    catch exception
        # Extrapolated potential values can temporarily leave the admissible
        # density domain. This invalidates the candidate, not the model.
        if exception isa DomainError || exception isa OverflowError
            return Inf
        end
        rethrow()
    end
end

function select_causal_initial_guess(
    state_solution::AbstractMatrix,
    state_zero::AbstractVector,
    state_layout,
    time_step::Integer,
    time_step_size::Real,
    residual_function,
)
    baseline = time_step == 1 ?
        copy(state_zero) :
        copy(@view(state_solution[:, time_step - 1]))
    if time_step == 1
        return baseline
    end

    best_state = baseline
    best_norm = safe_residual_norm(
        residual_function,
        baseline,
    )

    structural_predictor = copy(baseline)
    previous_displacement =
        @view baseline[state_layout.displacement]
    previous_velocity =
        @view baseline[state_layout.structural_velocity]
    structural_predictor[state_layout.displacement] .=
        previous_displacement .+ time_step_size .* previous_velocity
    structural_norm = safe_residual_norm(
        residual_function,
        structural_predictor,
    )
    if structural_norm < best_norm
        best_state = structural_predictor
        best_norm = structural_norm
    end

    if time_step >= 3
        previous_previous = @view state_solution[:, time_step - 2]
        extrapolated = copy(baseline)
        extrapolated[state_layout.potential] .=
            @view(baseline[state_layout.potential]) .+
            (
                @view(baseline[state_layout.potential]) .-
                @view(previous_previous[state_layout.potential])
            )
        extrapolated[state_layout.structural_velocity] .=
            @view(baseline[state_layout.structural_velocity]) .+
            (
                @view(baseline[state_layout.structural_velocity]) .-
                @view(
                    previous_previous[
                        state_layout.structural_velocity
                    ]
                )
            )
        extrapolated[state_layout.displacement] .=
            @view(baseline[state_layout.displacement]) .+
            time_step_size .* @view(
                extrapolated[state_layout.structural_velocity]
            )
        extrapolated_norm = safe_residual_norm(
            residual_function,
            extrapolated,
        )
        if extrapolated_norm < best_norm
            best_state = extrapolated
        end
    end

    return best_state
end
