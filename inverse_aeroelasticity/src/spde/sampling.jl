"""
    information_sampling_dimensions(solver)

Return the row counts required by the `prior` and `likelihood` innovation
blocks of the perturb-and-MAP sampler.
"""
function information_sampling_dimensions(
    solver::AeroelasticSolver,
)
    _ensure_joint_resources!(solver)
    return (
        prior = length(solver.joint_prior),
        likelihood = length(solver.joint_likelihood.base.y),
    )
end

function _structural_sampling_dimensions(
    solver,
    standard_normal_samples,
)
    n_state = length(solver.state.zero)
    n_time_steps = solver.settings.n_time_steps
    n_samples = size(standard_normal_samples, 2)
    return (
        n_state = n_state,
        n_time_steps = n_time_steps,
        n_samples = n_samples,
    )
end

function _information_sampling_context(solver)
    return solver.joint_workspace_metadata.information_sampling_context[]
end

function _information_prior_factor!(solver)
    factor_ref = solver.joint_workspace_metadata.information_prior_factor
    factor_data = factor_ref[]
    factor_data === nothing || return factor_data

    # The joint workspace is repeatedly refactorized at Q_post.  Keep a
    # separate, immutable factor of Q_prior for the information perturbation.
    # Explicit zeros originate from embedding the prior in the posterior
    # pattern and must be dropped before this one-time symbolic factorization.
    prior_precision = sparse(Symmetric(
        solver.joint_prior.precision,
        :U,
    ))
    dropzeros!(prior_precision)
    prior_precision_symmetric = Symmetric(prior_precision, :U)
    factor = cholesky(prior_precision_symmetric)

    # If Q[p,p] = L*L', then P'*L is a square root of Q.  Materialize the
    # sparse lower factor once and discard the CHOLMOD factor afterwards.
    # Forming the information perturbation directly as P'*L*z is much more
    # stable than the algebraically equivalent Q*(UP\z), which first creates
    # a potentially very large covariance sample and then multiplies it back
    # by the ill-conditioned precision.
    factor_data = (
        lower = sparse(factor.L),
        permutation = Vector{Int}(factor.p),
    )
    factor_ref[] = factor_data
    return factor_data
end

function _information_innovations(
    solver,
    innovations::NamedTuple,
)
    prior_innovations = innovations.prior
    likelihood_innovations = innovations.likelihood
    dimensions = _structural_sampling_dimensions(
        solver,
        prior_innovations,
    )
    return (
        dimensions = dimensions,
        prior = prior_innovations,
        likelihood = likelihood_innovations,
    )
end

function _prior_information_noise(
    factor_data,
    prior_innovations::AbstractMatrix,
)
    permuted_noise = factor_data.lower *
        Matrix{Float64}(prior_innovations)
    information_noise = similar(permuted_noise)
    information_noise[factor_data.permutation, :] .= permuted_noise
    return information_noise
end

function _information_precision_scale(
    precision,
)
    return _precision_diagonal_scale(precision)
end

function _information_equilibration_scale!(solver, precision)
    metadata = solver.joint_workspace_metadata
    scale_ref = metadata.information_equilibration_scale
    scale = scale_ref[]
    if scale === nothing
        workspace_precision = solver.joint_prior.workspace.Q
        size(precision) == size(workspace_precision) || throw(
            DimensionMismatch(
                "The precision and workspace dimensions differ.",
            ),
        )
        precision.colptr == workspace_precision.colptr &&
            precision.rowval == workspace_precision.rowval || throw(
            ArgumentError(
                "The precision and workspace sparsity patterns differ.",
            ),
        )
        scale = _information_precision_scale(precision)
        scale_ref[] = scale
    end
    return scale
end

function _equilibrate_information_precision!(
    workspace,
    precision,
    scale::AbstractVector{Float64},
)
    return _equilibrate_workspace_precision!(
        workspace,
        precision,
        scale,
    )
end

function _equilibrated_information_solve(
    workspace,
    scale::AbstractVector{Float64},
    right_hand_sides::AbstractMatrix{Float64};
    refinement_iterations::Integer = 2,
)
    scaled_right_hand_sides = scale .* right_hand_sides
    scaled_solution = _workspace_solve_with_diagonal_recovery(
        workspace,
        scaled_right_hand_sides,
    )
    if refinement_iterations > 0
        scaled_precision = Symmetric(workspace.Q, :U)
        residual = similar(scaled_right_hand_sides)
        for _ in 1:refinement_iterations
            mul!(residual, scaled_precision, scaled_solution)
            residual .= scaled_right_hand_sides .- residual
            correction = _workspace_solve_with_diagonal_recovery(
                workspace,
                residual,
            )
            scaled_solution .+= correction
        end
    end

    return scale .* scaled_solution
end

function _information_centered_samples(
    posterior::WorkspaceGMRF{T,B},
    context,
    prior_information_noise,
    likelihood_innovations,
    scale::AbstractVector{Float64},
) where {T<:AbstractFloat,B<:CHOLMODBackend}
    weighted_innovations =
        reshape(context.observation_precision_sqrt, :, 1) .*
        Matrix{T}(likelihood_innovations)
    information_noise = prior_information_noise .+
        transpose(context.jacobian) * weighted_innovations
    _equilibrate_information_precision!(
        posterior.workspace,
        posterior.precision,
        scale,
    )
    return _equilibrated_information_solve(
        posterior.workspace,
        scale,
        Matrix{Float64}(information_noise),
    )
end


"""
    sample_structural_deformation(
        solver,
        posterior,
        (prior = Z_prior, likelihood = Z_likelihood),
    )

Draw exact perturb-and-MAP samples from a Gauss-Newton posterior.  `Z_prior`
has one row per joint unknown and `Z_likelihood` one row per residual. The
sampler uses
`Q_post = Q_prior + J'WJ` and solves
`Q_post*x = ξ_prior + J'W^(1/2)ξ_likelihood` with Float64 CHOLMOD.
The information solve uses diagonal equilibration and iterative refinement.
"""
function sample_structural_deformation(
    solver::AeroelasticSolver,
    posterior::WorkspaceGMRF{T,B},
    innovations::NamedTuple,
) where {T<:AbstractFloat,B<:CHOLMODBackend}
    context = _information_sampling_context(solver)
    sampling = _information_innovations(solver, innovations)
    GaussianMarkovRandomFields.ensure_loaded!(posterior)
    factor_data = _information_prior_factor!(solver)
    prior_information_noise = _prior_information_noise(
        factor_data,
        sampling.prior,
    )
    equilibration_scale = _information_equilibration_scale!(
        solver,
        posterior.precision,
    )
    centered_samples = _information_centered_samples(
        posterior,
        context,
        prior_information_noise,
        sampling.likelihood,
        equilibration_scale,
    )
    centered_samples .+= mean(posterior)
    return _project_structural_samples(
        solver,
        centered_samples,
        sampling.dimensions,
    )
end

function _project_structural_samples(
    solver,
    joint_samples::AbstractMatrix{T},
    dimensions,
) where {T}
    observation = solver.structural_observation
    H_w = observation.H_w
    w_reference = observation.w_reference
    displacement_range = solver.state.layout.displacement
    deformation = Array{T}(
        undef,
        size(H_w, 1),
        dimensions.n_time_steps,
        dimensions.n_samples,
    )

    for sample_index in 1:dimensions.n_samples
        for time_step in 1:dimensions.n_time_steps
            state_offset = (time_step - 1) * dimensions.n_state
            displacement_indices = range(
                state_offset + first(displacement_range),
                state_offset + last(displacement_range),
            )
            deformation_at_time =
                @view deformation[:, time_step, sample_index]
            reduced_displacement =
                @view joint_samples[displacement_indices, sample_index]
            mul!(deformation_at_time, H_w, reduced_displacement)
            deformation_at_time .+= w_reference
        end
    end
    return deformation
end
