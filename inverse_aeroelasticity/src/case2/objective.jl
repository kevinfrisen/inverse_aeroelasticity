function sample_objective_statistics(
    distances::AbstractVector,
    ;
    include_empirical_mean_distance::Bool = false,
)
    n_samples = length(distances)
    n_samples >= 2 || throw(ArgumentError(
        "At least two posterior samples are needed to estimate variance.",
    ))
    all(isfinite, distances) || error("The sampled trajectory distances are not finite.")
    statistics = (
        # Optimize one sampled realization, not the sample average.
        value = first(distances),
        value_variance = var(distances),
        n_distance_samples = n_samples,
    )
    return include_empirical_mean_distance ? merge(
        statistics,
        (empirical_mean_distance = mean(distances),),
    ) : statistics
end

"""
    define_aeroelastic_spde_objective(...)

Create the stochastic value-only BO objective. The first sampled distance is
the reported objective, and the unbiased variance of all sampled distances
estimates its observation noise. One fresh random batch is drawn per call.
All distances use a single ordinary Float64 joint SPDE solve; no material
derivatives of the forward solve are requested.

With `include_mean_distance = true`, also report the distance of the joint
posterior mean from the same solve. This diagnostic does not enter the sampled
BO value or the estimated GP noise.

With `include_empirical_mean_distance = true`, additionally report the
arithmetic mean of the sampled trajectory distances. This estimates
`E[d(W_theta, W_ref)]` and remains separate from `mean_distance`, which is
`d(E[W_theta], W_ref)`.
"""
function define_aeroelastic_spde_objective(
    solver,
    observation_operator,
    reference_deformation;
    n_samples::Integer = 10,
    rng::AbstractRNG = MersenneTwister(0),
    nonlinear_max_iterations::Integer = 30,
    joint_max_iterations::Integer = 2,
    newton_dec_tol::Real = 1.0e-5,
    mean_change_tol::Real = 1.0e-4,
    include_mean_distance::Bool = false,
    include_empirical_mean_distance::Bool = false,
    verbose::Bool = false,
)
    n_samples >= 2 || throw(ArgumentError(
        "At least two posterior samples are needed to estimate variance.",
    ))
    size(reference_deformation, 1) ==
        size(observation_operator, 1) || throw(DimensionMismatch(
        "Reference observations and candidate operator do not match.",
    ))
    size(reference_deformation, 2) ==
        solver.settings.n_time_steps || throw(DimensionMismatch(
        "Reference and candidate time dimensions do not match.",
    ))
    reference_norm = _trajectory_reference_norm(reference_deformation)
    reference_norm > 0 || throw(ArgumentError(
        "The reference deformation has zero L1 norm.",
    ))
    innovation_dimensions = information_sampling_dimensions(solver)

    function objective(unit_parameters)
        # Draw one batch for this candidate and sample one joint posterior.
        information_innovations = (
            prior = randn(
                rng,
                innovation_dimensions.prior,
                n_samples,
            ),
            likelihood = randn(
                rng,
                innovation_dimensions.likelihood,
                n_samples,
            ),
        )
        distances = _sampled_deformation_distances(
            solver,
            observation_operator,
            reference_deformation,
            reference_norm,
            collect(Float64, unit_parameters),
            information_innovations;
            nonlinear_max_iterations = nonlinear_max_iterations,
            joint_max_iterations = joint_max_iterations,
            newton_dec_tol = newton_dec_tol,
            mean_change_tol = mean_change_tol,
            include_mean_distance = include_mean_distance,
            verbose = verbose,
        )
        if include_mean_distance
            statistics = sample_objective_statistics(
                @view(distances[1:n_samples]),
                include_empirical_mean_distance =
                    include_empirical_mean_distance,
            )
            isfinite(last(distances)) || error("The joint mean trajectory distance is not finite.")
            return merge(statistics, (mean_distance = last(distances),))
        end
        return sample_objective_statistics(
            distances;
            include_empirical_mean_distance =
                include_empirical_mean_distance,
        )
    end
    return objective
end
