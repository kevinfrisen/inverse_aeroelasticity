const DEFAULT_PRESSURE = -1000.0

"""
Spatially and temporally constant surface pressure.
"""
struct ConstantPressure{T<:Real}
    value::T
end

(load::ConstantPressure)(x, time::Real=0.0) = load.value

constant_pressure(value::Real=DEFAULT_PRESSURE) =
    ConstantPressure(value)
