"""
Prepare one canonical reference before starting workers. Both experiment
cases load this same file; their legacy standalone cache identities remain
unchanged. The fixed observation grid does not follow the candidate mesh.
"""
function ensure_reference(settings)
    path = joinpath(settings.output_directory, "reference_deformation.bin")
    with_directory_lock(joinpath(settings.output_directory, ".reference.lock")) do
        case1 = InverseAeroelasticity.BayesianOptimizationCase1
        # Candidate residual sigmas belong only to the candidate solver. Keep
        # the reference at its existing sigma=1 definition and cache identity.
        case1.prepare_reference_deformation(
            observation_points = case1.observation_point_grid(settings.observation_elements),
            reference_mesh_file = settings.reference_mesh_file,
            reference_cache_file = path,
            rebuild_reference = false,
            reference_parameters = settings.reference_parameters,
            reference_structure_elements = settings.reference_structure_elements,
            n_time_steps = settings.n_time_steps,
            time_step_size = settings.time_step_size,
            k_kutta = settings.k_kutta,
            solver_regularization = settings.solver_regularization,
            flow_parameters = settings.flow_parameters,
            matern_prior_parameters = settings.matern_prior_parameters,
            nonlinear_max_iterations = settings.nonlinear_max_iterations,
            joint_max_iterations = settings.reference_joint_max_iterations,
            newton_dec_tol = settings.newton_dec_tol,
            mean_change_tol = settings.mean_change_tol,
            joint_factorization_ordering = settings.joint_factorization_ordering,
            joint_ordering_cache_directory = joinpath(settings.output_directory, "reference_ordering"),
            joint_cholmod_postorder = settings.joint_cholmod_postorder,
            verbose = settings.verbose_solver,
        )
    end
    return path
end

"""Worker-side loading only: this function cannot generate a new reference."""
function read_reference(path::AbstractString)
    payload = open(deserialize, path)
    return (
        deformation = Matrix{Float64}(payload.deformation),
        time_values = collect(Float64, payload.time_values),
        observation_points = Matrix{Float64}(payload.signature.observation_points),
    )
end

"""Build/reuse the shared production reference without starting any BO workers."""
function prepare_experiment_reference(; kwargs...)
    settings = experiment_settings(; kwargs...)
    ensure_study(settings)
    previous_blas_threads = BLAS.get_num_threads()
    try
        BLAS.set_num_threads(settings.blas_threads)
        println("Reference structure: ", settings.reference_structure_elements,
            "; time steps: ", settings.n_time_steps,
            "; joint iteration limit: ", settings.reference_joint_max_iterations)
        measurement = @timed ensure_reference(settings)
        println("Reference ready: ", measurement.value)
        println("Reference preparation seconds (including setup/cache lookup): ", measurement.time)
        println("Process peak RSS GiB: ", Sys.maxrss() / 2.0^30)
        return measurement.value
    finally
        BLAS.set_num_threads(previous_blas_threads)
    end
end
