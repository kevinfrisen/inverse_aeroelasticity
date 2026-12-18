function _reset_history!(solver::AeroelasticSolver)
    workspace = solver.workspace
    state = solver.state
    copyto!(workspace.previous_potential, state.phi_reference)
    copyto!(workspace.previous_displacement, state.displacement_zero)
    copyto!(
        workspace.previous_structural_velocity,
        state.structural_velocity_zero,
    )
    workspace.previous_flow_valid[] = false
    fill!(workspace.state_solution, 0.0)
    fill!(workspace.residual_norms, NaN)
    return nothing
end

function _solve_causal!(
    solver::AeroelasticSolver;
    nonlinear_max_iterations::Integer,
    newton_dec_tol::Real = 1.0e-5,
    mean_change_tol::Real = 1.0e-4,
    verbose::Bool,
)
    _reset_history!(solver)
    workspace = solver.workspace
    state = solver.state
    n_time_steps = length(state.time_values)

    for time_step in 1:n_time_steps
        if verbose
            println("Causal time step $time_step/$n_time_steps")
            flush(stdout)
        end
        predictor = select_causal_initial_guess(
            workspace.state_solution,
            state.zero,
            state.layout,
            time_step,
            solver.settings.time_step_size,
            solver.one_step_residual,
        )
        invalidate_nlsq_jacobian_cache!(solver.causal_likelihood)
        solution = _equilibrated_gaussian_approximation(
            solver.causal_prior,
            solver.causal_likelihood;
            x0 = predictor,
            max_iter = Int(nonlinear_max_iterations),
            newton_dec_tol = newton_dec_tol,
            mean_change_tol = mean_change_tol,
            mean_only = true,
            verbose = verbose,
        )
        copyto!(@view(workspace.state_solution[:, time_step]), solution)

        final_residual = solver.one_step_residual(solution)
        workspace.residual_norms[time_step] = norm(final_residual)
        converged_workspace = solver.step_workspace_cache[solution]
        copyto!(
            workspace.previous_potential,
            converged_workspace.potential,
        )
        copyto!(
            workspace.previous_displacement,
            converged_workspace.displacement,
        )
        copyto!(
            workspace.previous_structural_velocity,
            converged_workspace.structural_velocity,
        )
        copyto!(
            workspace.previous_flow.velocity,
            converged_workspace.flow.velocity,
        )
        copyto!(
            workspace.previous_flow.potential_t,
            converged_workspace.flow.potential_t,
        )
        copyto!(
            workspace.previous_flow.rho,
            converged_workspace.flow.rho,
        )
        workspace.previous_flow_valid[] = true
    end
    return nothing
end

"""
    solve_causal_trajectory!(solver, material_parameters; kwargs...)

Solve only the causal, time-marching aeroelastic problem. This is the
causal-only diagnostic path (not BO Case 1). It invokes the same `_solve_causal!`
algorithm that supplies the initial trajectory of `solve_aeroelasticity!`,
but deliberately does not construct or solve the joint SPDE posterior.
"""
function solve_causal_trajectory!(
    solver::AeroelasticSolver,
    material_parameters;
    nonlinear_max_iterations::Integer = 30,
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
    states = solver.workspace.state_solution
    maximum_absolute_displacement =
        _update_structural_observation!(solver, states)
    finite = all(isfinite, states) &&
             all(isfinite, solver.workspace.residual_norms)
    return (
        states = copy(states),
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
        solution_kind = :causal_trajectory,
        posterior = nothing,
        joint_mean_converged = nothing,
        convergence = nothing,
        convergence_scales = solver.settings.convergence_scales,
        timings = (
            causal_seconds = causal_measurement.time,
            joint_seconds = 0.0,
            total_seconds = causal_measurement.time,
            causal_allocated_bytes = causal_measurement.bytes,
            joint_allocated_bytes = 0,
        ),
    )
end

function solve_causal_trajectory!(
    solver::AeroelasticSolver,
    material_values::AbstractVector;
    kwargs...,
)
    return solve_causal_trajectory!(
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

"""Alias for the causal time-marching solve."""
function solve_aeroelasticity_deterministic!(args...; kwargs...)
    return solve_causal_trajectory!(args...; kwargs...)
end
