"""
    solve_aeroelasticity!(solver, material_parameters; kwargs...)

Solve one material parameter set without rebuilding any fixed model data.
`material_parameters` must provide `E`, `nu`, `h`, and `rho`. Every solve first
computes an adaptively predicted causal trajectory and then the joint MAP mean.
It never writes VTU files.

Both causal and joint iterations check the squared Newton decrement against
`newton_dec_tol=1e-5`. Only full steps can also stop on an absolute or relative
Euclidean mean change below `mean_change_tol=1e-4`. Predictive convergence
requires three successful corrections with the existing factorization.
With diagnostics enabled, a failed joint line search returns the last accepted
state with `joint_mean_converged=false` and reason `:line_search_failed`.
A line search failure without a diagnostic report raises an error.

The returned state array is a copy and therefore remains valid after the next
solve. Set `return_joint_posterior=true` only for immediate posterior
postprocessing such as marginal-standard-deviation computation. Otherwise the
joint solver returns only its mean and avoids constructing the posterior.

"""
function solve_aeroelasticity!(
    solver::AeroelasticSolver,
    material_parameters;
    nonlinear_max_iterations::Integer = 30,
    joint_max_iterations::Integer = 2,
    return_joint_posterior::Bool = false,
    diagnostics::Bool = true,
    newton_dec_tol::Real = 1.0e-5,
    mean_change_tol::Real = 1.0e-4,
    verbose::Bool = false,
)
    material = Material(
        material_parameters.E,
        material_parameters.nu,
        material_parameters.h,
        material_parameters.rho,
    )
    _update_structural_matrices!(
        solver.structural_matrices,
        solver.structural_assembly,
        material,
    )

    causal_measurement = @timed _solve_causal!(
        solver;
        nonlinear_max_iterations = nonlinear_max_iterations,
        newton_dec_tol = newton_dec_tol,
        mean_change_tol = mean_change_tol,
        verbose = verbose,
    )
    causal_states = solver.workspace.state_solution
    joint_posterior = nothing

    _ensure_joint_resources!(solver)
    solver.joint_workspace_metadata.information_sampling_context[] = nothing
    causal_trajectory = vec(copy(causal_states))
    invalidate_nlsq_jacobian_cache!(solver.joint_likelihood)
    convergence_report = diagnostics ? Ref{Any}(nothing) : nothing
    if verbose
        println(
            "Joint solve: up to $(Int(joint_max_iterations)) " *
            "Fisher-scoring iterations",
        )
        flush(stdout)
    end
    joint_measurement = @timed _equilibrated_gaussian_approximation(
        solver.joint_prior,
        solver.joint_likelihood;
        x0 = causal_trajectory,
        max_iter = Int(joint_max_iterations),
        newton_dec_tol = newton_dec_tol,
        mean_change_tol = mean_change_tol,
        convergence_report = convergence_report,
        mean_only = !return_joint_posterior,
        verbose = verbose,
    )
    if return_joint_posterior
        joint_posterior = joint_measurement.value
        joint_solution = copy(mean(joint_posterior))
    else
        joint_solution = joint_measurement.value
    end
    copyto!(causal_states, reshape(joint_solution, size(causal_states)))
    if return_joint_posterior
        jacobian = cached_jacobian!(
            solver.joint_likelihood,
            joint_solution,
        )
        inverse_variance = solver.joint_likelihood.base.inv_σ²
        solver.joint_workspace_metadata.information_sampling_context[] = (
            jacobian = jacobian,
            observation_precision_sqrt = sqrt.(inverse_variance),
        )
    end
    if !diagnostics
        return (posterior = return_joint_posterior ? joint_posterior : nothing,)
    end
    _joint_residual_norms!(solver, joint_solution)
    convergence = convergence_report[]
    finite = all(isfinite, causal_states) &&
             all(isfinite, solver.workspace.residual_norms)
    maximum_absolute_displacement =
        _update_structural_observation!(solver, causal_states)
    return (
        states = copy(causal_states),
        structural_w = copy(solver.workspace.structural_w),
        state_layout = solver.state.layout,
        time_values = copy(solver.state.time_values),
        residual_norms = copy(solver.workspace.residual_norms),
        maximum_absolute_displacement = maximum_absolute_displacement,
        finite = finite,
        material = (
            E = material.E,
            nu = material.nu,
            h = material.h,
            rho = material.rho,
        ),
        solution_kind = :joint_mean,
        posterior = return_joint_posterior ? joint_posterior : nothing,
        joint_mean_converged = convergence.converged,
        convergence = convergence,
        convergence_scales = solver.settings.convergence_scales,
        timings = (
            causal_seconds = causal_measurement.time,
            joint_seconds = joint_measurement.time,
            total_seconds = causal_measurement.time + joint_measurement.time,
            causal_allocated_bytes = causal_measurement.bytes,
            joint_allocated_bytes = joint_measurement.bytes,
        ),
    )
end

function solve_aeroelasticity!(
    solver::AeroelasticSolver,
    material_values::AbstractVector;
    kwargs...,
)
    return solve_aeroelasticity!(
        solver,
        (
            E = material_values[1],
            nu = material_values[2],
            h = material_values[3],
            rho = material_values[4],
        );
        kwargs...,
    )
end
