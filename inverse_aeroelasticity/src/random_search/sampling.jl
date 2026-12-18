function _validated_seed(seed::Integer)
    0 <= seed <= typemax(Int) || throw(ArgumentError("seed must fit in a nonnegative Int."))
    return Int(seed)
end

"""Map a finite four-dimensional standard-normal draw through the normal CDF."""
function normal_to_unit_parameters(normal_parameters::AbstractVector{<:Real})
    dimension = length(Case1.LOWER_BOUNDS)
    length(normal_parameters) == dimension || throw(DimensionMismatch(
        "Expected $dimension normal coordinates in the order E, nu, h, rho.",
    ))
    values = Float64.(normal_parameters)
    all(isfinite, values) || throw(ArgumentError("Normal coordinates must be finite."))
    # erfc avoids cancellation in the lower tail. Floating-point rounding can
    # reach an endpoint for extreme inputs; the existing closed bounds allow it.
    return 0.5 .* erfc.(-values ./ sqrt(2.0))
end

"""Transform a standard-normal draw to the existing physical material bounds."""
normal_to_material_parameters(normal_parameters::AbstractVector{<:Real}) =
    Case1.unscale_material_parameters(normal_to_unit_parameters(normal_parameters))

"""
    sample_parameters(n_iterations; seed=2026)

Draw exactly `n_iterations` independent N(0,I₄) material vectors. The normal
CDF makes the unit coordinates uniform, and the existing affine BO map
produces uniform physical parameters. Columns are candidates in E, nu, h,
rho order. A dedicated RNG and per-column draws give a stable seed prefix
when increasing the budget; the global RNG is not consumed.
"""
function sample_parameters(n_iterations::Integer; seed::Integer = 2026)
    n_iterations >= 1 || throw(ArgumentError("n_iterations must be positive."))
    seed_value = _validated_seed(seed)
    count = Int(n_iterations)
    rng = MersenneTwister(seed_value)
    dimension = length(Case1.LOWER_BOUNDS)
    normal_parameters = Matrix{Float64}(undef, dimension, count)
    unit_parameters = similar(normal_parameters)
    physical_parameters = similar(normal_parameters)
    for index in 1:count
        normal = randn(rng, dimension)
        unit = normal_to_unit_parameters(normal)
        normal_parameters[:, index] = normal
        unit_parameters[:, index] = unit
        physical_parameters[:, index] = Case1.unscale_material_parameters(unit)
    end
    return (; normal_parameters, unit_parameters, physical_parameters)
end
