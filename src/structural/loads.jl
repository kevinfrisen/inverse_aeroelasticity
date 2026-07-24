DEFAULT_PRESSURE = -1000.0
pressure_max = DEFAULT_PRESSURE

"""
Spatially and temporally constant surface pressure.
"""
struct ConstantPressure{T<:Real}
    value::T
end

(load::ConstantPressure)(x, time::Real=0.0) = load.value

constant_pressure(value::Real=DEFAULT_PRESSURE) =
    ConstantPressure(value)

"""
Linearly decreasing pressure whose magnitude is maximal at `corner` and zero
at `opposite_corner`.
"""
struct CornerPressure{T<:Real,V}
    maximum::T
    corner::V
    opposite_corner::V
end

function (load::CornerPressure)(x, time::Real=0.0)
    maximum_distance =
        norm(load.opposite_corner - load.corner)
    maximum_distance > 0 ||
        throw(ArgumentError(
            "corner and opposite_corner must differ.",
        ))
    distance = norm(x - load.corner)
    return load.maximum *
           max(zero(load.maximum), one(load.maximum) - distance / maximum_distance)
end

# Backwards-compatible default load used by the original monolithic script.
pressure(x, time::Real=0.0) =
    ConstantPressure(DEFAULT_PRESSURE)(x, time)
