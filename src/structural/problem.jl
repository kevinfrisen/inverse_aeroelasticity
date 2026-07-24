"""
    StructuralModel

Immutable deterministic Mindlin-plate model. The assembled matrices and
primal preconditioned solver are reused across all time steps. The evolving
solution is stored separately in `StructuralState`.
"""
struct StructuralModel{
    MT<:Real,
    AT<:Real,
    S,
    L,
    DT<:Real,
}
    plate::PlateDiscretization
    material::Material{MT}
    K::SparseMatrixCSC{MT,Int}
    M::SparseMatrixCSC{MT,Int}
    A::SparseMatrixCSC{AT,Int}
    A_solver::S
    Δt::DT
    free_dofs::Vector{Int}
    constrained_state_dofs::Vector{Int}
    load::L
end

function StructuralModel(
    plate::PlateDiscretization,
    material::Material,
    Δt::Real;
    load=constant_pressure(),
    solver_builder=build_linear_solver,
)
    primal_value(Δt) > 0 ||
        throw(ArgumentError("Time step Δt must be positive."))

    matrices =
        assemble_structural_system(plate, material, Δt)
    A_solver = solver_builder(matrices.A)
    free_dofs = collect(Ferrite.free_dofs(plate.ch))

    return StructuralModel(
        plate,
        material,
        matrices.K,
        matrices.M,
        matrices.A,
        A_solver,
        Δt,
        free_dofs,
        matrices.constrained_dofs,
        load,
    )
end

Base.eltype(::StructuralModel{MT,AT}) where {MT,AT} = AT

state_dimension(model::StructuralModel) =
    size(model.A, 1)

spatial_dimension(model::StructuralModel) =
    ndofs(model.plate.dh)
