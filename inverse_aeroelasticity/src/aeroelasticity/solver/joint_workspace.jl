function _ensure_joint_resources!(solver::AeroelasticSolver)
    solver.joint_prior === nothing || return false

    disc = solver.discretization
    state = solver.state
    settings = solver.settings
    n_time_steps = settings.n_time_steps
    n_unknowns = length(state.zero)
    C_aero = disc.aerodynamic.constraint_matrix
    C_structure = disc.structure.constraint_matrix

    space_time_residual = residual_space_time(
        solver.operator.residual!,
        solver.operator.allocate_workspace,
        state.phi_reference,
        state.displacement_zero,
        state.structural_velocity_zero,
        n_time_steps,
        n_unknowns,
        n_unknowns,
    )
    joint_jacobian_pattern = run_timed(
        "V1 solver joint Jacobian sparsity setup",
    ) do
        build_aeroelastic_jacobian_pattern(
            disc,
            C_aero,
            C_structure,
            n_time_steps,
        )
    end
    joint_hessian_pattern = run_timed(
        "V1 solver joint normal-equation sparsity setup",
    ) do
        normal_equation_pattern(joint_jacobian_pattern)
    end
    joint_model = NonlinearLeastSquaresModel(
        space_time_residual,
        n_time_steps * n_unknowns,
    )
    set_sparsity_pattern!(
        joint_model,
        joint_jacobian_pattern,
        joint_hessian_pattern,
    )
    joint_state_template = zeros(Float64, n_time_steps * n_unknowns)
    joint_residual_sigmas = _joint_residual_sigma_vector(
        state, n_time_steps, settings.joint_residual_sigmas,
    )
    joint_base_likelihood = joint_model(
        zeros(Float64, n_time_steps * n_unknowns);
        σ = joint_residual_sigmas,
    )
    joint_likelihood = run_timed("V1 solver joint AD preparation") do
        CachedNonlinearLeastSquaresLikelihood(
            joint_base_likelihood,
            joint_state_template,
            joint_jacobian_pattern,
            joint_hessian_pattern,
        )
    end
    raw_joint_prior = run_timed("V1 solver joint Matern prior setup") do
        init_joint_matern_prior(
            disc,
            state,
            n_time_steps,
            settings.matern_prior_parameters,
        )
    end
    joint_workspace_setup = run_timed(
        "V1 solver joint symbolic CHOLMOD setup",
    ) do
        init_joint_prior_workspace(
            raw_joint_prior.mean,
            raw_joint_prior.precision,
            joint_hessian_pattern;
            factorization_ordering =
                settings.joint_factorization_ordering,
            ordering_cache_directory =
                settings.joint_ordering_cache_directory,
            cholmod_postorder = settings.joint_cholmod_postorder,
        )
    end

    solver.space_time_residual = space_time_residual
    solver.joint_likelihood = joint_likelihood
    solver.joint_prior = joint_workspace_setup.prior
    solver.joint_workspace_metadata = (
        residual_sigmas = joint_residual_sigmas,
        factorization_ordering = joint_workspace_setup.resolved_ordering,
        requested_factorization_ordering =
            settings.joint_factorization_ordering,
        ordering_cache_hit = joint_workspace_setup.ordering_cache_hit,
        ordering_pattern_digest =
            joint_workspace_setup.ordering_pattern_digest,
        ordering_cache_file = joint_workspace_setup.ordering_cache_file,
        cholmod_postorder = joint_workspace_setup.cholmod_postorder,
        workspace_precision_nnz =
            joint_workspace_setup.workspace_precision_nnz,
        # Built only when perturb-and-MAP sampling is first requested.  It is
        # deliberately independent of the posterior workspace, whose CHOLMOD
        # factor is overwritten at every material solve.
        information_prior_factor = Ref{Any}(nothing),
        # The final Gauss-Newton Jacobian belongs to exactly one returned
        # posterior.  It is refreshed by every solve and consumed immediately
        # by the information-form sampler.
        information_sampling_context = Ref{Any}(nothing),
        # A fixed diagonal equilibration is established by the first sampled
        # posterior and reused for every later material parameter set. Keeping
        # D fixed makes the Float64 sample map smooth across repeated solves.
        # The congruence itself is exact; if the normalized matrix remains
        # numerically rank deficient, the shared helper applies the smallest
        # successful relative diagonal shift.
        information_equilibration_scale = Ref{Any}(nothing),
    )

    raw_joint_prior = nothing
    GC.gc()
    return true
end
