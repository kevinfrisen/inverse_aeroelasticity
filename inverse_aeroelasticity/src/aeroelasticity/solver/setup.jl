function _resolve_mesh_file(mesh_file::AbstractString)
    resolved = isabspath(mesh_file) ? normpath(mesh_file) : normpath(joinpath(
        _AEROELASTICITY_PACKAGE_ROOT,
        "meshes",
        mesh_file,
    ))
    isfile(resolved) || throw(ArgumentError(
        "The aeroelastic mesh file does not exist: $resolved",
    ))
    return resolved
end

function _default_joint_ordering_cache_directory()
    return joinpath(
        _AEROELASTICITY_PACKAGE_ROOT,
        ".aeroelasticity_cache_v1",
    )
end

"""
    init_aeroelastic_solver(; kwargs...) -> AeroelasticSolver

Initialize a completely independent V1 solver for repeated material solves in
which only `(E, nu, h, rho)` changes.  Mesh/discretization, coupling geometry,
fluid geometry, and the one-step sparsity/coloring/symbolic CHOLMOD workspace
are constructed exactly once. Joint Matern, AD, and CHOLMOD resources are
optional and otherwise initialized lazily on the first joint solve.

`convergence_scales=nothing` resolves fixed characteristic SI scales once from
the geometry and freestream. An explicit value may override `potential`,
`displacement=(w, theta1, theta2)`, and
`structural_velocity=(w, theta1, theta2)`. These scales are retained for physical
diagnostics only; the GMRF stopping tests use unscaled Euclidean norms.
They never rescale a state or a stored prior/posterior precision.

`joint_residual_sigmas=(aerodynamic=0.3,)` sets the standard deviation of
the aerodynamic Joint PDE residual. Omitted blocks (`structure_kinematic`,
`structure_dynamic`) default to 1. These are residual units, not displacement
standard deviations. Causal initialization keeps sigma=1. Create a new solver
to use different weights; do not modify an initialized solver's settings.

No VTU or marginal-standard-deviation work is part of this API.
"""
function init_aeroelastic_solver(;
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
    initial_material = (
        E = 70.0e9,
        nu = 0.33,
        h = 0.035,
        rho = 2700.0,
    ),
    matern_prior_parameters = DEFAULT_MATERN_PRIOR_PARAMETERS,
    joint_residual_sigmas = DEFAULT_JOINT_RESIDUAL_SIGMAS,
    convergence_scales = nothing,
    joint_factorization_ordering::Symbol = :auto,
    joint_ordering_cache_directory::Union{Nothing,AbstractString} =
        _default_joint_ordering_cache_directory(),
    joint_cholmod_postorder::Union{Nothing,Bool} = nothing,
    init_joint::Bool = false,
)
    resolved_joint_residual_sigmas = _canonical_joint_residual_sigmas(joint_residual_sigmas)
    n_time_steps > 0 || throw(ArgumentError(
        "n_time_steps must be positive.",
    ))
    time_step_size > 0 && isfinite(time_step_size) || throw(ArgumentError(
        "time_step_size must be finite and positive.",
    ))
    solver_regularization > 0 && isfinite(solver_regularization) || throw(
        ArgumentError("solver_regularization must be finite and positive."),
    )
    isfinite(k_kutta) && k_kutta >= 0 || throw(ArgumentError(
        "k_kutta must be finite and non-negative.",
    ))
    parameters = FullPotentialParameters(
        flow_parameters.attack_deg,
        flow_parameters.mach_inf,
        flow_parameters.a_inf,
        flow_parameters.rho_inf,
        flow_parameters.gamma,
    )
    material = Material(
        initial_material.E,
        initial_material.nu,
        initial_material.h,
        initial_material.rho,
    )
    resolved_mesh_file = _resolve_mesh_file(mesh_file)
    grid = run_timed("V1 solver mesh loading") do
        FerriteGmsh.togrid(resolved_mesh_file, domain = "FLUID")
    end
    disc = run_timed("V1 solver discretization setup") do
        Aeroelasticity(grid, structure_elements, parameters)
    end
    state = init_aeroelastic_state(
        disc,
        parameters,
        n_time_steps,
        time_step_size,
    )
    resolved_convergence_scales = _resolve_convergence_scales(
        parameters,
        convergence_scales,
    )

    # Keep only reusable CSC storage and the structural discretization. Exact
    # element assembly per material is cheap and avoids the roundoff change of
    # a global affine K/M combination.
    structural_assembly = (structure = disc.structure,)
    structural_matrices = (
        stiffness = allocate_matrix(
            SparseMatrixCSC{Float64,Int},
            disc.structure.dh,
        ),
        mass = allocate_matrix(
            SparseMatrixCSC{Float64,Int},
            disc.structure.dh,
        ),
    )
    _update_structural_matrices!(
        structural_matrices,
        structural_assembly,
        material,
    )
    operator = run_timed("V1 solver residual geometry setup") do
        _init_step_operator(
            disc,
            parameters,
            state,
            structural_matrices,
            time_step_size,
            k_kutta,
        )
    end

    previous_flow = allocate_cell_flow(
        state.phi_reference,
        disc.aerodynamic,
        parameters,
    )
    w_dofs, _, _ = field_dof_indices(disc.structure.dh)
    structural_observation = (
        H_w = sparse(
            disc.structure.constraint_matrix[w_dofs, :],
        ),
        w_reference = copy(state.structure_reference[w_dofs]),
        full_w_dofs = copy(w_dofs),
    )
    solver_workspace = AeroelasticSolverWorkspace(
        zeros(Float64, length(state.zero), n_time_steps),
        fill(NaN, n_time_steps),
        zeros(Float64, length(w_dofs), n_time_steps),
        copy(state.phi_reference),
        copy(state.displacement_zero),
        copy(state.structural_velocity_zero),
        previous_flow,
        Ref(false),
        false,
    )
    step_workspace_cache = GeneralLazyBufferCache(operator.allocate_workspace)
    one_step_residual = function (reduced_state)
        residual = similar(reduced_state, length(state.zero))
        step_workspace = step_workspace_cache[reduced_state]
        operator.residual!(
            residual,
            reduced_state,
            solver_workspace.previous_potential,
            solver_workspace.previous_flow_valid[] ?
                solver_workspace.previous_flow : nothing,
            solver_workspace.previous_displacement,
            solver_workspace.previous_structural_velocity,
            step_workspace,
        )
        return residual
    end

    C_aero = disc.aerodynamic.constraint_matrix
    C_structure = disc.structure.constraint_matrix
    one_step_jacobian_pattern = run_timed(
        "V1 solver one-step Jacobian sparsity setup",
    ) do
        build_aeroelastic_jacobian_pattern(disc, C_aero, C_structure, 1)
    end
    one_step_hessian_pattern = run_timed(
        "V1 solver one-step normal-equation sparsity setup",
    ) do
        normal_equation_pattern(one_step_jacobian_pattern)
    end
    one_step_model = NonlinearLeastSquaresModel(
        one_step_residual,
        length(state.zero),
    )
    set_sparsity_pattern!(
        one_step_model,
        one_step_jacobian_pattern,
        one_step_hessian_pattern,
    )
    one_step_base_likelihood = one_step_model(
        zeros(Float64, length(state.zero));
        σ = 1.0,
    )
    causal_likelihood = run_timed("V1 solver one-step AD preparation") do
        CachedNonlinearLeastSquaresLikelihood(
            one_step_base_likelihood,
            state.zero,
            one_step_jacobian_pattern,
            one_step_hessian_pattern,
        )
    end
    regularization_matrix = patterned_diagonal_precision(
        one_step_hessian_pattern,
        solver_regularization,
    )
    causal_workspace = run_timed(
        "V1 solver one-step symbolic CHOLMOD setup",
    ) do
        init_symbolic_gmrf_workspace(regularization_matrix)
    end
    causal_prior = WorkspaceGMRF(
        copy(state.zero),
        regularization_matrix,
        causal_workspace,
    )

    settings = (
        n_time_steps = Int(n_time_steps),
        time_step_size = Float64(time_step_size),
        k_kutta = Float64(k_kutta),
        solver_regularization = Float64(solver_regularization),
        matern_prior_parameters = matern_prior_parameters,
        joint_residual_sigmas = resolved_joint_residual_sigmas,
        convergence_scales = resolved_convergence_scales,
        mesh_file = resolved_mesh_file,
        structure_elements = structure_elements,
        joint_factorization_ordering = joint_factorization_ordering,
        joint_ordering_cache_directory =
            joint_ordering_cache_directory,
        joint_cholmod_postorder = joint_cholmod_postorder,
    )
    solver = AeroelasticSolver(
        disc,
        parameters,
        state,
        settings,
        structural_assembly,
        structural_matrices,
        operator,
        step_workspace_cache,
        one_step_residual,
        causal_likelihood,
        causal_prior,
        nothing,
        nothing,
        nothing,
        nothing,
        structural_observation,
        solver_workspace,
    )
    _reset_history!(solver)

    init_joint && _ensure_joint_resources!(solver)
    return solver
end

"""
Release references held by a V1 solver instance.

CHOLMOD memory is finalized by Julia after the references are dropped.  Pass
`garbage_collect=true` before a known long non-solver phase if immediate memory
reclamation is more important than GC latency.
"""
function close_aeroelastic_solver!(
    solver::AeroelasticSolver;
    garbage_collect::Bool = false,
)
    solver.workspace.closed && return false
    solver.workspace.closed = true
    solver.operator = nothing
    solver.step_workspace_cache = nothing
    solver.one_step_residual = nothing
    solver.causal_likelihood = nothing
    solver.causal_prior = nothing
    solver.space_time_residual = nothing
    solver.joint_likelihood = nothing
    solver.joint_prior = nothing
    solver.structural_assembly = nothing
    solver.structural_matrices = nothing
    solver.joint_workspace_metadata = nothing
    solver.structural_observation = nothing
    solver.discretization = nothing
    solver.flow_parameters = nothing
    solver.state = nothing
    solver.workspace.state_solution = nothing
    solver.workspace.residual_norms = nothing
    solver.workspace.structural_w = nothing
    solver.workspace.previous_potential = nothing
    solver.workspace.previous_displacement = nothing
    solver.workspace.previous_structural_velocity = nothing
    solver.workspace.previous_flow = nothing
    solver.workspace.previous_flow_valid = nothing
    garbage_collect && GC.gc()
    return true
end
