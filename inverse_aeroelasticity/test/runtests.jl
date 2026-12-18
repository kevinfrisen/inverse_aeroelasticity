using Test
using InverseAeroelasticity
using LinearAlgebra

const IA = InverseAeroelasticity

@testset "InverseAeroelasticity" begin
    include("solver.jl")
    include("posterior.jl")
    include("search.jl")
end
