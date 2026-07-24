using ForwardDiff
using LinearAlgebra
using SparseArrays
using Test

include(
    joinpath(
        @__DIR__,
        "..",
        "src",
        "autodiff",
        "linear_solver.jl",
    ),
)

@testset "SPDE type definitions parse" begin
    types_path =
        joinpath(@__DIR__, "..", "src", "spde", "types.jl")
    @test Meta.parseall(read(types_path, String)) isa Expr
end

@testset "Primal-preconditioned ForwardDiff solve" begin
    A = sparse([
        2.0 -0.1
        1.0  3.0
    ])
    rhs = [1.0, 2.0]
    solver = build_linear_solver(A; relative_tolerance=1.0e-12)
    solution = solve_linear_system(solver, A, rhs)

    @test A * solution ≈ rhs rtol=1.0e-10

    function objective(parameters)
        A_dual = sparse([
            2.0 + parameters[1] -0.1
            1.0                  3.0 + parameters[2]
        ])
        dual_solver = build_linear_solver(A_dual; relative_tolerance=1.0e-12)
        return sum(solve_linear_system(dual_solver, A_dual, rhs))
    end

    parameters = [0.2, 0.3]
    gradient = ForwardDiff.gradient(objective, parameters)
    hessian = ForwardDiff.hessian(objective, parameters)

    @test all(isfinite, gradient)
    @test all(isfinite, hessian)

    finite_difference_gradient = [
        (
            objective(parameters + [index == direction ? 1.0e-5 : 0.0 for index in 1:2]) -
            objective(parameters - [index == direction ? 1.0e-5 : 0.0 for index in 1:2])
        ) / 2.0e-5
        for direction in 1:2
    ]
    @test gradient ≈ finite_difference_gradient rtol=1.0e-6
    @test hessian ≈ hessian' atol=1.0e-10
end
