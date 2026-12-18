"""Default standard deviations of the three Joint PDE residual blocks."""
const DEFAULT_JOINT_RESIDUAL_SIGMAS = (
    aerodynamic = 1.0,
    structure_kinematic = 1.0,
    structure_dynamic = 1.0,
)

function _canonical_joint_residual_sigmas(parameters)
    parameters isa NamedTuple || throw(ArgumentError(
        "joint_residual_sigmas must be a named tuple of residual block standard deviations.",
    ))
    fields = keys(DEFAULT_JOINT_RESIDUAL_SIGMAS)
    all(key -> key in fields, keys(parameters)) || throw(ArgumentError(
        "joint_residual_sigmas supports aerodynamic, structure_kinematic and structure_dynamic.",
    ))
    values = map(fields) do field
        value = get(parameters, field, getproperty(DEFAULT_JOINT_RESIDUAL_SIGMAS, field))
        value isa Real && isfinite(value) && value > 0 || throw(ArgumentError(
            "Joint residual sigma $field must be finite and positive.",
        ))
        sigma = Float64(value)
        inverse_variance = inv(sigma)^2
        isfinite(inverse_variance) && inverse_variance > 0 || throw(ArgumentError(
            "Joint residual sigma $field must have a finite positive Float64 inverse variance.",
        ))
        sigma
    end
    return NamedTuple{fields}(values)
end

function _joint_residual_sigma_vector(state, n_time_steps::Integer, parameters)
    sigmas = _canonical_joint_residual_sigmas(parameters)
    n_time_steps > 0 || throw(ArgumentError("n_time_steps must be positive."))
    one_step = Vector{Float64}(undef, length(state.zero))
    for field in keys(sigmas)
        one_step[getproperty(state.residual_layout, field)] .= getproperty(sigmas, field)
    end
    return repeat(one_step, n_time_steps)
end
