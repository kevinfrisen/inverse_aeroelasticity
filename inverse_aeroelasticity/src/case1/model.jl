"""Compute the coupled causal trajectory followed by its joint mean, without sampling."""
function solve_deterministic_aeroelasticity(
    solver,
    physical_parameters;
    nonlinear_max_iterations::Integer = 30,
    joint_max_iterations::Integer = 2,
    newton_dec_tol::Real = 1.0e-5,
    mean_change_tol::Real = 1.0e-4,
    verbose::Bool = false,
)
    result = solve_aeroelasticity!(
        solver,
        physical_parameters;
        nonlinear_max_iterations = nonlinear_max_iterations,
        joint_max_iterations = joint_max_iterations,
        newton_dec_tol = newton_dec_tol,
        mean_change_tol = mean_change_tol,
        return_joint_posterior = false,
        verbose = verbose,
    )
    result.finite || error(
        "The deterministic coupled solve produced a non-finite state for " *
        "parameters $physical_parameters.",
    )
    return result
end

function deterministic_mean_distance(
    solver,
    observation_operator,
    reference_deformation,
    physical_parameters;
    reference_norm = nothing,
    nonlinear_max_iterations::Integer = 30,
    joint_max_iterations::Integer = 2,
    newton_dec_tol::Real = 1.0e-5,
    mean_change_tol::Real = 1.0e-4,
    verbose::Bool = false,
)
    result = solve_deterministic_aeroelasticity(
        solver,
        physical_parameters;
        nonlinear_max_iterations = nonlinear_max_iterations,
        joint_max_iterations = joint_max_iterations,
        newton_dec_tol = newton_dec_tol,
        mean_change_tol = mean_change_tol,
        verbose = verbose,
    )
    deformation = observation_operator * result.structural_w
    return reference_norm === nothing ?
        trajectory_deformation_distance(deformation, reference_deformation) :
        _trajectory_deformation_distance(
            deformation,
            reference_deformation,
            reference_norm,
        )
end
