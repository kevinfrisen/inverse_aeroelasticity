# BO-path diagnostic used by the package's test_solve entrypoint.
function _test_bo_objective_path(
    solver,
    primal_result,
    material;
    n_samples::Integer,
    seed::Integer,
    nonlinear_max_iterations::Integer,
    joint_max_iterations::Integer,
    newton_dec_tol::Real = 1.0e-5,
    mean_change_tol::Real = 1.0e-4,
    verbose::Bool,
)
    points = observation_point_grid(solver.settings.structure_elements)
    observation_operator = deformation_observation_operator(
        solver,
        points,
    )
    observed_deformation = observation_operator * primal_result.structural_w
    reference_scale = max(maximum(abs, observed_deformation), 1.0e-6)
    reference_deformation = observed_deformation .+ 0.01 * reference_scale
    objective = define_aeroelastic_spde_objective(
        solver,
        observation_operator,
        reference_deformation;
        n_samples = n_samples,
        rng = MersenneTwister(seed),
        nonlinear_max_iterations = nonlinear_max_iterations,
        joint_max_iterations = joint_max_iterations,
        newton_dec_tol = newton_dec_tol,
        mean_change_tol = mean_change_tol,
        verbose = verbose,
    )
    material_values = [material.E, material.nu, material.h, material.rho]
    result = objective(scale_material_parameters(material_values))
    verbose && println(
        "BO objective diagnostic: value = ",
        result.value,
        ", value variance = ",
        result.value_variance,
    )
    return result
end
