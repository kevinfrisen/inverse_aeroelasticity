# Coupled forward solves: posterior samples and joint-mean validation.
_material_named_tuple(parameters) = material_named_tuple(collect(Float64, parameters))

function _sampled_deformation_distances(
    solver,
    observation_operator,
    reference_deformation,
    reference_norm,
    unit_parameters,
    information_innovations;
    nonlinear_max_iterations,
    joint_max_iterations,
    newton_dec_tol = 1.0e-5,
    mean_change_tol = 1.0e-4,
    include_mean_distance::Bool = false,
    verbose,
)
    physical_parameters =
        unscale_material_parameters(collect(Float64, unit_parameters))
    result = solve_aeroelasticity!(
        solver,
        physical_parameters;
        nonlinear_max_iterations = nonlinear_max_iterations,
        joint_max_iterations = joint_max_iterations,
        return_joint_posterior = true,
        newton_dec_tol = newton_dec_tol,
        mean_change_tol = mean_change_tol,
        diagnostics = false,
        verbose = verbose,
    )
    posterior = result.posterior
    deformation_samples = sample_structural_deformation(
        solver,
        posterior,
        information_innovations,
    )
    n_w, n_time_steps, n_samples = size(deformation_samples)
    observed_flat = observation_operator * reshape(
        deformation_samples,
        n_w,
        n_time_steps * n_samples,
    )
    observed_samples = reshape(
        observed_flat,
        size(observation_operator, 1),
        n_time_steps,
        n_samples,
    )
    distances = [
        _trajectory_deformation_distance(
            @view(observed_samples[:, :, sample_index]),
            reference_deformation,
            reference_norm,
        )
        for sample_index in 1:n_samples
    ]
    if include_mean_distance
        # Diagnostic only: reuse the joint mean from this same solve. It is
        # appended after the samples and never enters their GP noise estimate.
        joint_states = reshape(mean(posterior), :, solver.settings.n_time_steps)
        mean_deformation = _structural_observation(solver, joint_states)
        push!(distances, _trajectory_deformation_distance(
            observation_operator * mean_deformation,
            reference_deformation,
            reference_norm,
        ))
    end
    return distances
end

function _joint_mean_distance(
    solver,
    observation_operator,
    reference_deformation,
    physical_parameters;
    nonlinear_max_iterations,
    joint_max_iterations,
    newton_dec_tol,
    mean_change_tol,
    verbose,
)
    result = solve_aeroelasticity!(
        solver,
        physical_parameters;
        nonlinear_max_iterations = nonlinear_max_iterations,
        joint_max_iterations = joint_max_iterations,
        newton_dec_tol =
            newton_dec_tol,
        mean_change_tol =
            mean_change_tol,
        verbose = verbose,
    )
    result.finite || error(
        "The deterministic validation solve is not finite.",
    )
    return trajectory_deformation_distance(
        observation_operator * result.structural_w,
        reference_deformation,
    )
end
