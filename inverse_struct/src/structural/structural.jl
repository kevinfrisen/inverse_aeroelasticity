using Ferrite
using ForwardDiff
using IterativeSolvers
using LinearAlgebra
using SparseArrays

if !isdefined(@__MODULE__, :PrimalPreconditionedSolver)
    include(
        joinpath(
            @__DIR__,
            "..",
            "autodiff",
            "linear_solver.jl",
        ),
    )
end

include("material.jl")
include("discretization.jl")
include("loads.jl")
include("dofs.jl")
include("observation.jl")
include("assembly.jl")
include("problem.jl")
include("dynamics.jl")
include("error_estimate.jl")
