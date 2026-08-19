"""
    quadratic_prior_distance(x; x_prior)

Squared Euclidean distance in dimensionless parameter coordinates.
"""
function quadratic_prior_distance(x; x_prior)
    x_vector = collect(x)
    prior_vector = collect(x_prior)
    length(x_vector) == length(prior_vector) ||
        throw(DimensionMismatch(
            "x and x_prior must have the same length.",
        ))
    all(isfinite, x_vector) && all(isfinite, prior_vector) ||
        throw(ArgumentError(
            "x and x_prior must contain only finite values.",
        ))
    return sum(abs2, x_vector .- prior_vector)
end

function log_interior_penalty(
    x::AbstractVector;
    strength::Real=0.1,
    epsilon::Real=1.0e-12,
)
    isfinite(strength) && strength >= 0 ||
        throw(ArgumentError(
            "strength must be finite and non-negative.",
        ))
    isfinite(epsilon) && epsilon > 0 ||
        throw(ArgumentError("epsilon must be finite and positive."))

    unit_coordinates = clamp.(x, epsilon, 1.0 - epsilon)
    factors =
        4.0 .* unit_coordinates .* (1.0 .- unit_coordinates)
    return strength * sum(log.(factors .+ epsilon))
end

"""
    prior_penalty(x; prior_regularization_weight, x_prior)

Quadratic deterministic objective penalty in dimensionless coordinates.
"""
function prior_penalty(
    x;
    prior_regularization_weight::Real,
    x_prior,
)
    isfinite(prior_regularization_weight) &&
        prior_regularization_weight >= 0 ||
        throw(ArgumentError(
            "prior_regularization_weight must be finite and non-negative.",
        ))
    return prior_regularization_weight *
           quadratic_prior_distance(x; x_prior=x_prior)
end
