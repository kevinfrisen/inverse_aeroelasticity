function _joint_residual_norms!(solver, solution)
    joint_residual = solver.space_time_residual(solution)
    n_residuals = length(solver.state.zero)
    for time_step in eachindex(solver.workspace.residual_norms)
        residual_range =
            ((time_step - 1) * n_residuals + 1):(time_step * n_residuals)
        solver.workspace.residual_norms[time_step] =
            norm(@view(joint_residual[residual_range]))
    end
    return solver.workspace.residual_norms
end

@inline function _positive_convergence_scale(value, name::AbstractString)
    resolved = Float64(value)
    isfinite(resolved) && resolved > 0 || throw(ArgumentError(
        "$name must be finite and positive.",
    ))
    return resolved
end

function _resolve_convergence_scales(parameters, supplied)
    speed_inf = sqrt(Float64(parameters.v_inf2))
    chord = Float64(CHORD)
    defaults = (
        potential = speed_inf * chord,
        displacement = (w = chord, theta1 = 1.0, theta2 = 1.0),
        structural_velocity = (
            w = speed_inf,
            theta1 = speed_inf / chord,
            theta2 = speed_inf / chord,
        ),
    )
    if supplied === nothing
        speed_inf > 0 || throw(ArgumentError(
            "Automatic physical convergence scales require a positive " *
            "freestream speed.",
        ))
        return defaults
    end

    allowed = (:potential, :displacement, :structural_velocity)
    unknown = filter(name -> !(name in allowed), propertynames(supplied))
    isempty(unknown) || throw(ArgumentError(
        "Unknown convergence scale fields: $(join(unknown, ", ")).",
    ))
    displacement = hasproperty(supplied, :displacement) ?
        supplied.displacement : defaults.displacement
    structural_velocity = hasproperty(supplied, :structural_velocity) ?
        supplied.structural_velocity : defaults.structural_velocity
    for (name, values) in (
        (:displacement, displacement),
        (:structural_velocity, structural_velocity),
    )
        missing = filter(
            field -> !hasproperty(values, field),
            (:w, :theta1, :theta2),
        )
        isempty(missing) || throw(ArgumentError(
            "$name convergence scales must provide w, theta1 and theta2.",
        ))
    end
    return (
        potential = _positive_convergence_scale(
            hasproperty(supplied, :potential) ?
                supplied.potential : defaults.potential,
            "convergence_scales.potential",
        ),
        displacement = (
            w = _positive_convergence_scale(
                displacement.w,
                "convergence_scales.displacement.w",
            ),
            theta1 = _positive_convergence_scale(
                displacement.theta1,
                "convergence_scales.displacement.theta1",
            ),
            theta2 = _positive_convergence_scale(
                displacement.theta2,
                "convergence_scales.displacement.theta2",
            ),
        ),
        structural_velocity = (
            w = _positive_convergence_scale(
                structural_velocity.w,
                "convergence_scales.structural_velocity.w",
            ),
            theta1 = _positive_convergence_scale(
                structural_velocity.theta1,
                "convergence_scales.structural_velocity.theta1",
            ),
            theta2 = _positive_convergence_scale(
                structural_velocity.theta2,
                "convergence_scales.structural_velocity.theta2",
            ),
        ),
    )
end

# Damping can make a large Newton correction look arbitrarily small. Only use
# the change criteria for full steps. The decrement uses the undamped step.
function _ga_convergence_reason(decrement, change, relative_change, dec_tol, change_tol, alpha)
    decrement < dec_tol && return :newton_decrement
    alpha == 1 || return nothing
    change < change_tol && return :absolute_mean_change
    relative_change < change_tol && return :relative_mean_change
    return nothing
end

function _record_ga_convergence!(
    report, reason, iterations, decrement, change, relative_change, frozen_decrement,
)
    report === nothing && return nothing
    report[] = (
        converged = reason in (
            :newton_decrement, :absolute_mean_change, :relative_mean_change,
            :predictive_newton_decrement,
        ),
        reason = reason,
        iterations = iterations,
        # These three metrics belong to the last ordinary iteration.
        newton_decrement = decrement,
        mean_change = change,
        relative_mean_change = relative_change,
        frozen_newton_decrement = frozen_decrement,
        polishing_steps = reason === :predictive_newton_decrement ?
            GaussianMarkovRandomFields._FROZEN_FINISH_STEPS : 0,
    )
    return nothing
end
