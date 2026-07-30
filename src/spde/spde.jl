using ForwardDiff
using GaussianMarkovRandomFields
using LinearAlgebra
using LinearMaps
using Random
using SparseArrays

if !isdefined(@__MODULE__, :StructuralModel)
    include(
        joinpath(
            @__DIR__,
            "..",
            "structural",
            "structural.jl",
        ),
    )
end

include("types.jl")
include("matern.jl")
include("precision_root.jl")
include("trajectory.jl")
include("sampling.jl")
include("statistics.jl")
