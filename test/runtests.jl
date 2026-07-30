using Test

@testset "InverseStruct" begin
    include("test_linear_solver.jl")
    include("test_structural.jl")
    include("test_spde.jl")
    include("test_embedded_bo_cases.jl")
    include("test_case2_parallel_experiment.jl")
    include("test_case1_parallel_experiment.jl")
end
