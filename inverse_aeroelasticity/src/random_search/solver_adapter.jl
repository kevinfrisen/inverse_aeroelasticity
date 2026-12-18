"""
    run_random_search(solver, observation_operator, reference_deformation; kwargs...)

Search physical material parameters with the existing deterministic causal
plus joint-mean forward solve. The score is the relative trajectory L1
distance used by Case 1 and the `mean_distance` diagnostic of Case 2.
The caller owns the solver and closes it after use. This adapter evaluates
scalar distances without requesting material derivatives or posterior samples.
"""
function run_random_search(
    solver::AeroelasticSolver,
    observation_operator::AbstractMatrix,
    reference_deformation::AbstractMatrix;
    n_iterations::Integer = 100,
    seed::Integer = 2026,
    evaluation_callback = nothing,
    nonlinear_max_iterations::Integer = 30,
    joint_max_iterations::Integer = 2,
    newton_dec_tol::Real = 1.0e-5,
    mean_change_tol::Real = 1.0e-4,
    verbose::Bool = false,
)
    size(reference_deformation, 1) == size(observation_operator, 1) ||
        throw(DimensionMismatch("Reference observations and candidate operator do not match."))
    size(reference_deformation, 2) == solver.settings.n_time_steps ||
        throw(DimensionMismatch("Reference and candidate time dimensions do not match."))
    size(observation_operator, 2) == size(solver.structural_observation.H_w, 1) ||
        throw(DimensionMismatch("Observation operator and structural displacement dimensions do not match."))
    all(isfinite, reference_deformation) || throw(ArgumentError("Reference deformation must be finite."))
    reference_norm = Case1._trajectory_reference_norm(reference_deformation)
    isfinite(reference_norm) && reference_norm > 0 ||
        throw(ArgumentError("Reference deformation must have a finite positive L1 norm."))
    objective = physical_parameters -> Case1.deterministic_mean_distance(
        solver, observation_operator, reference_deformation, physical_parameters;
        reference_norm,
        nonlinear_max_iterations,
        joint_max_iterations,
        newton_dec_tol,
        mean_change_tol,
        verbose,
    )
    return run_random_search(objective; n_iterations, seed, evaluation_callback)
end
