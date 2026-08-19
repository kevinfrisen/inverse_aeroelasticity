function unscale(x_scaled; lowerBounds=lowerBounds, parameterRanges=parameterRanges)
    return lowerBounds .+ parameterRanges .* x_scaled
end

function scale_params(x; lowerBounds=lowerBounds, parameterRanges=parameterRanges)
    return (x .- lowerBounds) ./ parameterRanges
end

function physical_parameter_gradient(unit_gradient::AbstractVector)
    length(unit_gradient) == length(parameterRanges) ||
        throw(DimensionMismatch("The gradient has the wrong dimension."))
    return collect(unit_gradient) ./ parameterRanges
end
