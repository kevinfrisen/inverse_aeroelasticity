"""Independent Gaussian draws mapped to uniform material candidates in the BO bounds."""
module RandomSearch

using Random: MersenneTwister, randn
using SpecialFunctions: erfc
import ..BayesianOptimizationCase1 as Case1
import ..InverseAeroelasticity: AeroelasticSolver

include("sampling.jl")
include("workflow.jl")
include("solver_adapter.jl")

export normal_to_unit_parameters, normal_to_material_parameters
export sample_parameters, run_random_search

end
