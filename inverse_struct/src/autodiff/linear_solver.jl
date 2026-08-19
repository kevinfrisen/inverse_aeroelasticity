using ForwardDiff
using IterativeSolvers
using LinearAlgebra
using SparseArrays

import Base: \
import LinearAlgebra: ldiv!

abstract type AbstractImplicitLinearSolver end

"""
    primal_value(x)

Recursively remove all `ForwardDiff.Dual` layers. Recursive extraction is
required for nested forward-mode evaluations such as `ForwardDiff.hessian`.
"""
primal_value(x) = x
primal_value(x::ForwardDiff.Dual) =
    primal_value(ForwardDiff.value(x))

function sparse_with_values(A::SparseMatrixCSC, values)
    return SparseMatrixCSC(
        size(A, 1),
        size(A, 2),
        copy(A.colptr),
        copy(A.rowval),
        values,
    )
end

function primal_sparse(A::SparseMatrixCSC)
    return sparse_with_values(A, primal_value.(A.nzval))
end

"""
Block lower Gauss-Seidel preconditioner for the doubled state system

    A = [A11 A12
         A21 A22].

The upper-right block is omitted. Sparse LU is used for the diagonal blocks,
so the preconditioner does not require symmetry or positive definiteness.
All stored data are primal values.
"""
struct PrimalBlockGaussSeidelPreconditioner{F1,F2,L}
    A11_factor::F1
    A22_factor::F2
    A21::L
    block_size::Int
end

function PrimalBlockGaussSeidelPreconditioner(
    A::SparseMatrixCSC{T,Int},
) where {T<:AbstractFloat}
    n_rows, n_columns = size(A)
    n_rows == n_columns ||
        throw(DimensionMismatch("The system matrix must be square."))
    iseven(n_rows) ||
        throw(DimensionMismatch(
            "The doubled state system must have an even dimension.",
        ))

    block_size = n_rows ÷ 2
    first_block = 1:block_size
    second_block = (block_size + 1):n_rows

    A11 = sparse(A[first_block, first_block])
    A22 = sparse(A[second_block, second_block])
    A21 = sparse(A[second_block, first_block])

    return PrimalBlockGaussSeidelPreconditioner(
        lu(A11),
        lu(A22),
        A21,
        block_size,
    )
end

Base.size(P::PrimalBlockGaussSeidelPreconditioner) =
    (2 * P.block_size, 2 * P.block_size)
Base.size(P::PrimalBlockGaussSeidelPreconditioner, dimension::Integer) =
    size(P)[dimension]

function ldiv!(
    y::AbstractVector,
    P::PrimalBlockGaussSeidelPreconditioner,
    x::AbstractVector,
)
    length(x) == size(P, 2) ||
        throw(DimensionMismatch("Preconditioner and right-hand side differ."))
    length(y) == size(P, 1) ||
        throw(DimensionMismatch("Preconditioner and output differ."))

    # Copy both inputs because iterative solvers may call ldiv!(x, P, x).
    n = P.block_size
    x1 = copy(view(x, 1:n))
    x2 = copy(view(x, (n + 1):(2 * n)))
    y1 = view(y, 1:n)
    y2 = view(y, (n + 1):(2 * n))

    y1 .= P.A11_factor \ x1
    y2 .= P.A22_factor \ (x2 - P.A21 * y1)
    return y
end

ldiv!(
    P::PrimalBlockGaussSeidelPreconditioner,
    x::AbstractVector,
) = ldiv!(x, P, x)

function \(P::PrimalBlockGaussSeidelPreconditioner, x::AbstractVector)
    y = similar(x)
    return ldiv!(y, P, x)
end

"""
Reusable GMRES configuration whose preconditioner contains primal values only.
The same object is used for the value, gradient, and Hessian linear systems.
"""
struct PrimalPreconditionedSolver{P} <: AbstractImplicitLinearSolver
    preconditioner::P
    relative_tolerance::Float64
    absolute_tolerance::Float64
    max_iterations::Int
    restart::Int
end

"""
Primal sparse direct solver used for ill-conditioned auxiliary systems such as
the diagonal blocks of a space-time precision root. Dual derivatives are still
computed implicitly; only the innermost primal systems use this factorization.
"""
struct PrimalDirectSolver{F} <: AbstractImplicitLinearSolver
    factorization::F
end

function build_direct_linear_solver(A::SparseMatrixCSC)
    return PrimalDirectSolver(lu(primal_sparse(A)))
end

function build_linear_solver(
    A::SparseMatrixCSC;
    relative_tolerance::Real=1.0e-11,
    absolute_tolerance::Real=0.0,
    max_iterations::Integer=1000,
    restart::Integer=50,
)
    relative_tolerance > 0 ||
        throw(ArgumentError("relative_tolerance must be positive."))
    absolute_tolerance >= 0 ||
        throw(ArgumentError("absolute_tolerance must be non-negative."))
    max_iterations >= 1 ||
        throw(ArgumentError("max_iterations must be positive."))
    restart >= 1 ||
        throw(ArgumentError("restart must be positive."))

    A_primal = primal_sparse(A)
    preconditioner =
        PrimalBlockGaussSeidelPreconditioner(A_primal)

    return PrimalPreconditionedSolver(
        preconditioner,
        Float64(relative_tolerance),
        Float64(absolute_tolerance),
        Int(max_iterations),
        Int(restart),
    )
end

function solve_linear_system(
    solver::PrimalPreconditionedSolver,
    A::SparseMatrixCSC{T,Int},
    rhs::AbstractVector,
) where {T<:AbstractFloat}
    rhs_primal =
        eltype(rhs) === T ? rhs : convert(Vector{T}, rhs)
    solution = IterativeSolvers.gmres(
        A,
        rhs_primal;
        # Right preconditioning keeps the convergence criterion in terms of
        # the original residual ||b - A*x||. With left preconditioning GMRES
        # may report convergence while the physical residual is still large
        # for strongly scaled structural systems.
        Pr=solver.preconditioner,
        reltol=solver.relative_tolerance,
        abstol=solver.absolute_tolerance,
        maxiter=solver.max_iterations,
        restart=min(solver.restart, size(A, 1)),
    )

    residual_norm = norm(rhs_primal - A * solution)
    residual_target = max(
        solver.absolute_tolerance,
        solver.relative_tolerance * norm(rhs_primal),
    )
    residual_norm <= max(10 * residual_target, 100 * eps(T)) ||
        error(
            "Preconditioned GMRES did not reach the requested tolerance: " *
            "residual=$residual_norm, target=$residual_target.",
        )

    return solution
end

function solve_linear_system(
    solver::PrimalDirectSolver,
    A::SparseMatrixCSC{T,Int},
    rhs::AbstractVector,
) where {T<:AbstractFloat}
    rhs_primal =
        eltype(rhs) === T ? rhs : convert(Vector{T}, rhs)
    return solver.factorization \ rhs_primal
end

dual_partial(x::ForwardDiff.Dual, index::Int) =
    ForwardDiff.partials(x)[index]

function dual_linear_solve(
    solver::AbstractImplicitLinearSolver,
    A::SparseMatrixCSC{D,Int},
    rhs::AbstractVector{D},
) where {Tag,V,N,D<:ForwardDiff.Dual{Tag,V,N}}
    A_value =
        sparse_with_values(A, ForwardDiff.value.(A.nzval))
    rhs_value = ForwardDiff.value.(rhs)

    # For nested Duals this dispatches recursively. At the innermost Float64
    # layer GMRES applies the one reusable primal preconditioner.
    u_value = solve_linear_system(solver, A_value, rhs_value)

    u_partials = Vector{Vector{V}}(undef, N)
    for index in 1:N
        dA = sparse_with_values(
            A,
            [dual_partial(value, index) for value in A.nzval],
        )
        drhs = [dual_partial(value, index) for value in rhs]
        derivative_rhs = drhs - dA * u_value
        u_partials[index] =
            solve_linear_system(solver, A_value, derivative_rhs)
    end

    return [
        ForwardDiff.Dual{Tag,V,N}(
            u_value[index],
            ForwardDiff.Partials{N,V}(
                ntuple(
                    partial -> u_partials[partial][index],
                    N,
                ),
            ),
        )
        for index in eachindex(u_value)
    ]
end

function solve_linear_system(
    solver::AbstractImplicitLinearSolver,
    A::SparseMatrixCSC{D,Int},
    rhs::AbstractVector,
) where {D<:ForwardDiff.Dual}
    rhs_dual =
        eltype(rhs) === D ? rhs : convert(Vector{D}, rhs)
    return dual_linear_solve(solver, A, rhs_dual)
end
