"""
Evaluate the deterministic coupled trajectory distance in unit material
coordinates.  The solve and distance formula are the same ones used by the
stochastic case before sampling is applied.
"""
function deterministic_distance_objective(
    unit_parameters::AbstractVector,
    solver,
    observation_operator,
    reference_deformation;
    reference_norm = nothing,
    nonlinear_max_iterations::Integer = 30,
    joint_max_iterations::Integer = 2,
    newton_dec_tol::Real = 1.0e-5,
    mean_change_tol::Real = 1.0e-4,
    verbose::Bool = false,
)
    physical_parameters = unscale_material_parameters(collect(Float64, unit_parameters))
    return deterministic_mean_distance(
        solver,
        observation_operator,
        reference_deformation,
        physical_parameters;
        reference_norm = reference_norm,
        nonlinear_max_iterations = nonlinear_max_iterations,
        joint_max_iterations = joint_max_iterations,
        newton_dec_tol = newton_dec_tol,
        mean_change_tol = mean_change_tol,
        verbose = verbose,
    )
end

"""Create a value-only objective using one ordinary forward solve per call."""
function define_deterministic_objective(
    solver,
    observation_operator,
    reference_deformation;
    nonlinear_max_iterations::Integer = 30,
    joint_max_iterations::Integer = 2,
    newton_dec_tol::Real = 1.0e-5,
    mean_change_tol::Real = 1.0e-4,
    verbose::Bool = false,
)
    size(reference_deformation, 1) ==
        size(observation_operator, 1) || throw(DimensionMismatch(
        "Reference observations and candidate operator do not match.",
    ))
    size(reference_deformation, 2) ==
        solver.settings.n_time_steps || throw(DimensionMismatch(
        "Reference and candidate time dimensions do not match.",
    ))
    reference_norm = _trajectory_reference_norm(reference_deformation)
    reference_norm > 0 || throw(ArgumentError(
        "The reference deformation has zero L1 norm.",
    ))
    function objective(unit_parameters)
        value = deterministic_distance_objective(
            unit_parameters,
            solver,
            observation_operator,
            reference_deformation;
            reference_norm = reference_norm,
            nonlinear_max_iterations = nonlinear_max_iterations,
            joint_max_iterations = joint_max_iterations,
            newton_dec_tol = newton_dec_tol,
            mean_change_tol = mean_change_tol,
            verbose = verbose,
        )
        isfinite(value) || error("The deterministic trajectory distance is not finite.")
        return (value = value,)
    end
    return objective
end
