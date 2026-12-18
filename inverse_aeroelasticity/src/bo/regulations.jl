"""
    quadratic_prior_distance(x; x_prior)

Squared Euclidean distance in dimensionless parameter coordinates.
"""
function quadratic_prior_distance(x; x_prior)
    return sum(abs2, x .- x_prior)
end

function log_interior_penalty(
    x::AbstractVector;
    strength::Real=0.1,
    epsilon::Real=1.0e-12,
)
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
    return prior_regularization_weight *
           quadratic_prior_distance(x; x_prior=x_prior)
end
