function report_aeroelastic_problem(
    disc::Aeroelasticity,
    state,
)
    n_aerodynamic_free = length(state.layout.potential)
    n_structure_free = length(state.layout.displacement)
    n_wake = count(
        pair -> pair.plus_dof != pair.minus_dof,
        disc.aerodynamic.wake,
    )

    println("Full potential DOFs = ", ndofs(disc.aerodynamic.dh))
    println(
        "Prescribed potential DOFs = ",
        length(disc.aerodynamic.ch.prescribed_dofs),
    )
    println("Free potential DOFs = ", n_aerodynamic_free)
    println("Structural DOFs = ", ndofs(disc.structure.dh))
    println("Free structural DOFs = ", n_structure_free)
    println("Time steps = ", length(state.time_values))
    println("Wake node pairs assembled in the bulk = ", n_wake)
    println("Unknowns per solve = ", length(state.zero))
    println(
        "Residual equations per solve = ",
        n_aerodynamic_free + 2 * n_structure_free,
    )
    println(
        "Runtime threads: Julia = ",
        Threads.nthreads(),
        ", BLAS = ",
        BLAS.get_num_threads(),
    )
    println("BLAS backend = ", BLAS.get_config())

    return nothing
end

"""
    test_solve(; kwargs...)

Run one standalone diagnostic through the same reusable solver API. Fixed
model data are initialized once, the selected material is solved, and all
solver resources are released in a `finally` block. With `write_output=true`,
the potential and plate-deformation means and, by default, their marginal
standard deviations are written as VTU files before the solver is closed.

Set `compute_marginal_standard_deviation=false` for a faster mean-only VTU
export. Joint resources remain lazy unless `init_joint=true` is requested.

`check_bo_objective=false` keeps the diagnostic to one forward solve.
Explicitly setting it to `true` runs an additional value-only solve and
the information-form sampling path used by the optimization.

`measure_forward_time=true` measures the diagnostic solve itself; it never
repeats the solve. The printed and returned `forward_solve_seconds` covers
the complete causal + joint solve, including material-matrix updates, result
construction, and any requested posterior preparation. Lazy initialization
and first-call compilation inside the solve are included. The preceding
solver setup, VTU output, marginal standard-deviation computation, and optional
BO objective/sampling check are outside this timer. This is not a warmed-up
benchmark or the cost of an entire BO iteration. `measure_forward_time=false`
disables the measurement and returns `nothing` for this timing.

Use `init_aeroelastic_solver`, `solve_aeroelasticity!`, and
`close_aeroelastic_solver!` directly for repeated material solves.
"""
function test_solve(;
    mesh_file::AbstractString = "wind_candidates_medium.msh",
    structure_elements::NTuple{2,Int} = (10, 20),
    n_time_steps::Integer = 10,
    time_step_size::Real = 0.01,
    k_kutta::Real = 100.0,
    solver_regularization::Real = 1.0e-10,
    flow_parameters = (
        attack_deg = 10.0,
        mach_inf = 0.3,
        a_inf = 340.29,
        rho_inf = 1.225,
        gamma = 1.4,
    ),
    material = (
        E = 70.0e9,
        nu = 0.33,
        h = 0.035,
        rho = 2700.0,
    ),
    matern_prior_parameters = DEFAULT_MATERN_PRIOR_PARAMETERS,
    joint_residual_sigmas = DEFAULT_JOINT_RESIDUAL_SIGMAS,
    convergence_scales = nothing,
    nonlinear_max_iterations::Integer = 30,
    joint_max_iterations::Integer = 2,
    init_joint::Bool = false,
    newton_dec_tol::Real = 1.0e-5,
    mean_change_tol::Real = 1.0e-4,
    joint_factorization_ordering::Symbol = :auto,
    joint_ordering_cache_directory::Union{Nothing,AbstractString} =
        _default_joint_ordering_cache_directory(),
    joint_cholmod_postorder::Union{Nothing,Bool} = nothing,
    write_output::Bool = false,
    output_directory::AbstractString = joinpath(
        _AEROELASTICITY_PACKAGE_ROOT, "results", "diagnostics",
    ),
    compute_marginal_standard_deviation::Bool = write_output,
    check_bo_objective::Bool = false,
    measure_forward_time::Bool = true,
    bo_distance_samples::Integer = 2,
    bo_seed::Integer = 20260907,
    verbose::Bool = true,
    garbage_collect_on_close::Bool = false,
)
    solver = init_aeroelastic_solver(
        mesh_file = mesh_file,
        structure_elements = structure_elements,
        n_time_steps = n_time_steps,
        time_step_size = time_step_size,
        k_kutta = k_kutta,
        solver_regularization = solver_regularization,
        flow_parameters = flow_parameters,
        initial_material = material,
        matern_prior_parameters = matern_prior_parameters,
        joint_residual_sigmas = joint_residual_sigmas,
        convergence_scales = convergence_scales,
        joint_factorization_ordering = joint_factorization_ordering,
        joint_ordering_cache_directory =
            joint_ordering_cache_directory,
        joint_cholmod_postorder = joint_cholmod_postorder,
        init_joint = init_joint,
    )

    try
        verbose && report_aeroelastic_problem(
            solver.discretization,
            solver.state,
        )
        forward_solve_start = measure_forward_time ? time_ns() : nothing
        result = solve_aeroelasticity!(
            solver,
            material;
            nonlinear_max_iterations = nonlinear_max_iterations,
            joint_max_iterations = joint_max_iterations,
            return_joint_posterior =
                compute_marginal_standard_deviation,
            newton_dec_tol =
                newton_dec_tol,
            mean_change_tol =
                mean_change_tol,
            verbose = verbose,
        )
        forward_solve_seconds = measure_forward_time ?
            Float64(time_ns() - forward_solve_start) / 1.0e9 : nothing
        if measure_forward_time
            println(
                "Forward solve (causal + joint, single solve): ",
                round(forward_solve_seconds; digits = 3),
                " s",
            )
        end
        verbose && println(
            "V1 diagnostic solve complete: solution = ",
            result.solution_kind,
            ", max |w| = ",
            result.maximum_absolute_displacement,
            ", finite = ",
            result.finite,
        )
        output_result = if write_output ||
                           compute_marginal_standard_deviation
            write_aeroelasticity_vtu(
                solver.discretization,
                result.posterior,
                result.states,
                result.state_layout,
                solver.state.phi_reference,
                solver.state.structure_reference,
                result.time_values;
                compute_marginal_standard_deviation =
                    compute_marginal_standard_deviation,
                write_output = write_output,
                output_directory = output_directory,
            )
        else
            nothing
        end
        bo_objective = if check_bo_objective
            BayesianOptimizationCase2._test_bo_objective_path(
                solver,
                result,
                material;
                n_samples = bo_distance_samples,
                seed = bo_seed,
                nonlinear_max_iterations = nonlinear_max_iterations,
                joint_max_iterations = joint_max_iterations,
                newton_dec_tol = newton_dec_tol,
                mean_change_tol = mean_change_tol,
                verbose = verbose,
            )
        else
            nothing
        end
        return merge(
            result,
            (
                posterior = nothing,
                standard_deviation = output_result === nothing ?
                    nothing : output_result.standard_deviation,
                output_directory = write_output ?
                    output_result.output_directory : nothing,
                bo_objective = bo_objective,
                forward_solve_seconds = forward_solve_seconds,
            ),
        )
    finally
        close_aeroelastic_solver!(
            solver;
            garbage_collect = garbage_collect_on_close,
        )
    end
end
