const DEFAULT_MATERN_PRIOR_PARAMETERS = (
    aerodynamic = (tau = 1.0e-5, range = 0.5, smoothness = 1),
    displacement = (tau = 1.0e-2, range = 0.5, smoothness = 1),
    velocity = (tau = 1.0e-2, range = 0.5, smoothness = 1),
)

function field_dof_indices(dh::DofHandler)
    fields = (:w, :theta1, :theta2)
    masks = Dict(field => falses(ndofs(dh)) for field in fields)

    for cell in CellIterator(dh)
        cell_dofs = celldofs(cell)
        for field in fields
            local_range = dof_range(dh, field)
            masks[field][cell_dofs[local_range]] .= true
        end
    end

    return (
        w = findall(masks[:w]),
        theta1 = findall(masks[:theta1]),
        theta2 = findall(masks[:theta2]),
    )
end

function reduce_precision(
    full_precision::SparseMatrixCSC,
    constraint_matrix::SparseMatrixCSC,
)
    size(full_precision, 1) == size(constraint_matrix, 1) ||
        throw(DimensionMismatch(
            "The full precision and constraint matrix dimensions differ.",
        ))
    reduced = sparse(
        transpose(constraint_matrix) *
        full_precision *
        constraint_matrix,
    )
    reduced = sparse(Symmetric(reduced, :L))
    dropzeros!(reduced)
    return reduced
end

function assemble_matern_precision(
    aerodynamic::AerodynamicDiscretization,
    tau::Real,
    matern_range::Real,
    smoothness::Int,
)
    matern_discretization = FEMDiscretization(
        aerodynamic.grid,
        aerodynamic.interpolation,
        aerodynamic.quad_rule,
    )
    model = MaternModel(
        matern_discretization;
        smoothness = smoothness,
    )
    full_precision = sparse(
        precision_matrix(
            model;
            τ = tau,
            range = matern_range,
        ),
    )
    return reduce_precision(
        full_precision,
        aerodynamic.constraint_matrix,
    )
end


function assemble_matern_precision(
    structure::StructureDiscretization,
    tau::Real,
    matern_range::Real,
    smoothness::Int,
)
    matern_discretization = FEMDiscretization(
        structure.grid,
        structure.interpolation,
        structure.quadrature_bending,
    )
    model = MaternModel(
        matern_discretization;
        smoothness = smoothness,
    )
    scalar_precision = sparse(
        precision_matrix(
            model;
            τ = tau,
            range = matern_range,
        ),
    )

    field_dofs = field_dof_indices(structure.dh)
    n_scalar = size(scalar_precision, 1)
    all(
        length(dofs) == n_scalar
        for dofs in values(field_dofs)
    ) || throw(DimensionMismatch(
        "The scalar Matérn precision does not match the structural " *
        "field DOF counts.",
    ))

    full_precision = spzeros(
        Float64,
        ndofs(structure.dh),
        ndofs(structure.dh),
    )
    full_precision[field_dofs.w, field_dofs.w] = scalar_precision
    full_precision[field_dofs.theta1, field_dofs.theta1] =
        scalar_precision
    full_precision[field_dofs.theta2, field_dofs.theta2] =
        scalar_precision

    return reduce_precision(
        full_precision,
        structure.constraint_matrix,
    )
end

function init_joint_matern_prior(
    disc::Aeroelasticity,
    state,
    n_time_steps::Integer,
    parameters,
)
    n_time_steps > 0 || throw(ArgumentError(
        "n_time_steps must be positive.",
    ))

    aerodynamic = parameters.aerodynamic
    displacement = parameters.displacement
    velocity = parameters.velocity

    aerodynamic_precision = assemble_matern_precision(
        disc.aerodynamic,
        aerodynamic.tau,
        aerodynamic.range,
        aerodynamic.smoothness,
    )
    displacement_precision = assemble_matern_precision(
        disc.structure,
        displacement.tau,
        displacement.range,
        displacement.smoothness,
    )
    velocity_precision = assemble_matern_precision(
        disc.structure,
        velocity.tau,
        velocity.range,
        velocity.smoothness,
    )

    step_precision = blockdiag(
        aerodynamic_precision,
        displacement_precision,
        velocity_precision,
    )
    size(step_precision) == (length(state.zero), length(state.zero)) ||
        throw(DimensionMismatch(
            "The one-step Matérn precision does not match the state size.",
        ))

    time_identity = spdiagm(
        0 => ones(Float64, n_time_steps),
    )
    joint_precision = sparse(kron(time_identity, step_precision))
    dropzeros!(joint_precision)

    return (
        mean = zeros(Float64, n_time_steps * length(state.zero)),
        precision = joint_precision,
        step_precision = step_precision,
        blocks = (
            aerodynamic = aerodynamic_precision,
            displacement = displacement_precision,
            velocity = velocity_precision,
        ),
        parameters = parameters,
    )
end
