const CANDIDATE_MESH_FILES = (
    very_low = "wind_candidates_very_low.msh",
    low = "wind_candidates_low.msh",
    low_mid = "wind_candidates_low_mid.msh",
    medium = "wind_candidates_medium.msh",
    high_mid = "wind_candidates_high_mid.msh",
    high = "wind_candidates_high.msh",
)

# Both experiments use the candidate prior. The convergence reference has its own prior.
const DEFAULT_CANDIDATE_MATERN_PRIOR_PARAMETERS = (
    aerodynamic = (tau = 1.0e-5, range = 0.5, smoothness = 0),
    displacement = (tau = 1.0e-2, range = 0.5, smoothness = 1),
    velocity = (tau = 1.0e-2, range = 0.5, smoothness = 1),
)

function candidate_mesh_file(density::Symbol)
    haskey(CANDIDATE_MESH_FILES, density) || throw(ArgumentError(
        "density must be one of $(join(keys(CANDIDATE_MESH_FILES), ", ")).",
    ))
    return joinpath(PROJECT_DIRECTORY, "meshes", getproperty(CANDIDATE_MESH_FILES, density))
end

function _experiment_mesh_path(path::AbstractString)
    resolved = abspath(path)
    isfile(resolved) || throw(ArgumentError("Mesh file does not exist: $resolved"))
    lowercase(splitext(resolved)[2]) == ".msh" ||
        throw(ArgumentError("Select a Gmsh .msh file: $resolved"))
    return resolved
end

"""Numerical settings shared by the forward solve and all three search methods."""
function forward_settings(;
    density::Symbol,
    output_directory::AbstractString,
    blas_threads::Integer = 1,
    candidate_structure_elements::NTuple{2,Int} = (4, 8),
    observation_elements::NTuple{2,Int} = (10, 20),
    n_time_steps::Integer = 10,
    time_step_size::Real = 0.01,
    k_kutta::Real = 100.0,
    solver_regularization::Real = 1.0e-10,
    flow_parameters = (attack_deg = 10.0, mach_inf = 0.3, a_inf = 340.29, rho_inf = 1.225, gamma = 1.4),
    candidate_matern_prior_parameters = DEFAULT_CANDIDATE_MATERN_PRIOR_PARAMETERS,
    nonlinear_max_iterations::Integer = 30,
    joint_max_iterations::Integer = 15,
    candidate_aerodynamic_sigma::Real = 0.3,
    candidate_kinematic_sigma::Real = 1.0,
    candidate_dynamic_sigma::Real = 1.0,
    newton_dec_tol::Real = 1.0e-5,
    mean_change_tol::Real = 1.0e-4,
    joint_factorization_ordering::Symbol = :auto,
    joint_cholmod_postorder::Union{Nothing,Bool} = nothing,
    verbose_solver::Bool = false,
)
    for (name, value) in (
        (:blas_threads, blas_threads), (:n_time_steps, n_time_steps),
        (:nonlinear_max_iterations, nonlinear_max_iterations),
        (:joint_max_iterations, joint_max_iterations),
    )
        value >= 1 || throw(ArgumentError("$name must be positive."))
    end
    isfinite(time_step_size) && time_step_size > 0 ||
        throw(ArgumentError("time_step_size must be finite and positive."))
    for elements in (candidate_structure_elements, observation_elements)
        all(>(0), elements) || throw(ArgumentError("Structural and observation element counts must be positive."))
    end
    case1 = InverseAeroelasticity.BayesianOptimizationCase1
    sigmas = InverseAeroelasticity._canonical_joint_residual_sigmas((
        aerodynamic = candidate_aerodynamic_sigma,
        structure_kinematic = candidate_kinematic_sigma,
        structure_dynamic = candidate_dynamic_sigma,
    ))
    return (
        candidate_mesh_file = _experiment_mesh_path(candidate_mesh_file(density)),
        density = density, mesh_id = String(density),
        output_directory = abspath(output_directory), blas_threads = Int(blas_threads),
        candidate_structure_elements = candidate_structure_elements,
        observation_elements = observation_elements,
        n_time_steps = Int(n_time_steps), time_step_size = Float64(time_step_size),
        k_kutta = Float64(k_kutta), solver_regularization = Float64(solver_regularization),
        flow_parameters = case1._canonical_flow_parameters(flow_parameters),
        candidate_matern_prior_parameters = case1._canonical_matern_parameters(candidate_matern_prior_parameters),
        nonlinear_max_iterations = Int(nonlinear_max_iterations),
        joint_max_iterations = Int(joint_max_iterations),
        candidate_residual_sigmas = sigmas,
        newton_dec_tol = Float64(newton_dec_tol), mean_change_tol = Float64(mean_change_tol),
        joint_factorization_ordering = joint_factorization_ordering,
        joint_cholmod_postorder = joint_cholmod_postorder,
        verbose_solver = verbose_solver,
    )
end

function init_candidate_solver(settings, material, ordering_directory)
    return init_aeroelastic_solver(
        mesh_file = settings.candidate_mesh_file,
        structure_elements = settings.candidate_structure_elements,
        n_time_steps = settings.n_time_steps,
        time_step_size = settings.time_step_size,
        k_kutta = settings.k_kutta,
        solver_regularization = settings.solver_regularization,
        flow_parameters = settings.flow_parameters,
        initial_material = material,
        matern_prior_parameters = settings.candidate_matern_prior_parameters,
        joint_residual_sigmas = settings.candidate_residual_sigmas,
        joint_factorization_ordering = settings.joint_factorization_ordering,
        joint_ordering_cache_directory = ordering_directory,
        joint_cholmod_postorder = settings.joint_cholmod_postorder,
        init_joint = true,
    )
end

function solver_options(settings)
    return (
        nonlinear_max_iterations = settings.nonlinear_max_iterations,
        joint_max_iterations = settings.joint_max_iterations,
        newton_dec_tol = settings.newton_dec_tol,
        mean_change_tol = settings.mean_change_tol,
        verbose = settings.verbose_solver,
    )
end
