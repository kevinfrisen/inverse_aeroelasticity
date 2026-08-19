# Mechanically moved from struct_bayesian_optim_case_1 GD.jl.
# Function bodies and signatures are unchanged.
function observed_trajectory_distance(
    trajectory::AbstractMatrix,
    reference_observations::AbstractMatrix,
    observation_dofs::AbstractVector{<:Integer},
)
    length(observation_dofs) == size(reference_observations, 1) ||
        throw(DimensionMismatch(
            "The observation DOFs and reference observations do not match.",
        ))
    size(trajectory, 2) == size(reference_observations, 2) ||
        throw(DimensionMismatch(
            "Candidate and reference trajectories must have equal lengths.",
        ))
    return trajectory_distance(
        view(trajectory, observation_dofs, :),
        reference_observations,
    )
end

function parameter_prior_distance(unit_parameters; x_prior=PRIOR_PARAMETERS)
    unit_vec = collect(unit_parameters)
    unit_prior = scale_params(collect(x_prior))

    length(unit_vec) == length(unit_prior) == length(parameterRanges) ||
        throw(DimensionMismatch(
            "unit_parameters, x_prior, and parameterRanges must have the same length.",
        ))

    return sum(abs2, unit_vec .- unit_prior)
end

function deterministic_distance_objective(
    unit_parameters::AbstractVector,
    u_ref,
    plate::PlateDiscretization,
    Δt::Real,
    n_steps::Integer,
    observation_dofs::AbstractVector{<:Integer},
)
    all(value -> 0.0 <= value <= 1.0, unit_parameters) ||
        throw(ArgumentError("The optimization parameters must lie in [0, 1]."))
    physical_parameters = unscale(unit_parameters)
    trajectory = solve_struct_problem(
        physical_parameters,
        plate,
        Δt,
        n_steps,
    )
    return observed_trajectory_distance(
        trajectory,
        u_ref,
        observation_dofs,
    )
end

function deterministic_distance_and_gradient(
    unit_parameters::AbstractVector,
    u_ref,
    plate::PlateDiscretization,
    Δt::Real,
    n_steps::Integer,
    observation_dofs::AbstractVector{<:Integer},
)
    objective_function = parameters -> deterministic_distance_objective(
        parameters,
        u_ref,
        plate,
        Δt,
        n_steps,
        observation_dofs,
    )
    result = ForwardDiff.DiffResults.GradientResult(unit_parameters)
    ForwardDiff.gradient!(result, objective_function, unit_parameters)

    value = ForwardDiff.DiffResults.value(result)
    gradient = collect(ForwardDiff.DiffResults.gradient(result))
    isfinite(value) ||
        throw(ArgumentError("The deterministic distance is not finite."))
    all(isfinite, gradient) ||
        throw(ArgumentError(
            "The deterministic distance gradient contains non-finite values.",
        ))

    return (
        value = value,
        gradient = gradient,
    )
end

function define_objective(
    u_ref,
    plate::PlateDiscretization,
    Δt::Real,
    n_steps::Integer,
    observation_dofs::AbstractVector{<:Integer},
)
    return x -> deterministic_distance_and_gradient(
        x,
        u_ref,
        plate,
        Δt,
        n_steps,
        observation_dofs,
    )
end

