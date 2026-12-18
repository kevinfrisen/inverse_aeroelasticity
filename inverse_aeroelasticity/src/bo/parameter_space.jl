"""Names and bounds of the four inferred structural material parameters."""
const PARAMETER_NAMES = ["E", "nu", "h", "rho"]
const LOWER_BOUNDS = [50.0e9, 0.25, 0.02, 2500.0]
const UPPER_BOUNDS = [150.0e9, 0.35, 0.05, 3000.0]
const PARAMETER_RANGES = UPPER_BOUNDS .- LOWER_BOUNDS
const REFERENCE_PARAMETERS = [70.0e9, 0.33, 0.035, 2700.0]
const PRIOR_PARAMETERS = (LOWER_BOUNDS .+ UPPER_BOUNDS) ./ 2

function unscale_material_parameters(unit_parameters)
    return LOWER_BOUNDS .+ PARAMETER_RANGES .* unit_parameters
end

function scale_material_parameters(physical_parameters)
    return (physical_parameters .- LOWER_BOUNDS) ./ PARAMETER_RANGES
end

function material_named_tuple(parameters)
    return (
        E = parameters[1],
        nu = parameters[2],
        h = parameters[3],
        rho = parameters[4],
    )
end
