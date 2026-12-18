import ..InverseAeroelasticity: _structural_observation,
    information_sampling_dimensions, sample_structural_deformation

include("defaults.jl")
include(joinpath(BO_SOURCE_DIRECTORY, "common.jl"))
include("model.jl")
include("objective.jl")
include("optimization.jl")
include("diagnostics.jl")
