include("defaults.jl")
include(joinpath(@__DIR__, "..", "bo", "common.jl"))

# Case 1 retains the input precision when initializing the reference solver.
const _material_named_tuple = material_named_tuple

include("model.jl")
include("objective.jl")
include("optimization.jl")
