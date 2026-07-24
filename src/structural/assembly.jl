function build_shear_mapping_matrices(
    dh,
    cellvalues,
    quadrature_point,
)
    n_basefunctions = getnbasefunctions(cellvalues)
    n_cell_dofs = ndofs_per_cell(dh)
    B_shear = zeros(2, n_cell_dofs)

    w_range = dof_range(dh, :w)
    theta1_range = dof_range(dh, :theta1)
    theta2_range = dof_range(dh, :theta2)

    for basis_index in 1:n_basefunctions
        shape = shape_value(
            cellvalues,
            quadrature_point,
            basis_index,
        )
        gradient = shape_gradient(
            cellvalues,
            quadrature_point,
            basis_index,
        )

        w_index = w_range[basis_index]
        theta1_index = theta1_range[basis_index]
        theta2_index = theta2_range[basis_index]

        B_shear[1, w_index] = gradient[1]
        B_shear[1, theta1_index] = -shape
        B_shear[2, w_index] = gradient[2]
        B_shear[2, theta2_index] = -shape
    end

    return B_shear
end

function build_bending_mapping_matrices(
    dh,
    cellvalues,
    quadrature_point,
)
    n_basefunctions = getnbasefunctions(cellvalues)
    n_cell_dofs = ndofs_per_cell(dh)
    B_bending = zeros(3, n_cell_dofs)

    theta1_range = dof_range(dh, :theta1)
    theta2_range = dof_range(dh, :theta2)

    for basis_index in 1:n_basefunctions
        gradient = shape_gradient(
            cellvalues,
            quadrature_point,
            basis_index,
        )
        theta1_index = theta1_range[basis_index]
        theta2_index = theta2_range[basis_index]

        B_bending[1, theta1_index] = gradient[1]
        B_bending[2, theta2_index] = gradient[2]
        B_bending[3, theta1_index] = gradient[2]
        B_bending[3, theta2_index] = gradient[1]
    end

    return B_bending
end

function assemble_kinetic_energy_matrix(
    plate::PlateDiscretization,
    material::Material,
)
    dh = plate.dh
    cellvalues = plate.cellvalues_bending

    translational_mass = material.rho * material.h
    rotational_mass = material.rho * material.Iᵣ
    T = promote_type(
        typeof(translational_mass),
        typeof(rotational_mass),
    )

    M = allocate_matrix(SparseMatrixCSC{T,Int}, dh)
    assembler = start_assemble(M)
    n_cell_dofs = ndofs_per_cell(dh)
    element_mass = zeros(T, n_cell_dofs, n_cell_dofs)

    w_range = dof_range(dh, :w)
    theta1_range = dof_range(dh, :theta1)
    theta2_range = dof_range(dh, :theta2)

    for cell in CellIterator(dh)
        fill!(element_mass, zero(T))
        Ferrite.reinit!(cellvalues, cell)

        for quadrature_point in 1:getnquadpoints(cellvalues)
            measure = getdetJdV(cellvalues, quadrature_point)

            for row in 1:getnbasefunctions(cellvalues)
                row_shape =
                    shape_value(cellvalues, quadrature_point, row)
                row_w = w_range[row]
                row_theta1 = theta1_range[row]
                row_theta2 = theta2_range[row]

                for column in 1:getnbasefunctions(cellvalues)
                    column_shape =
                        shape_value(
                            cellvalues,
                            quadrature_point,
                            column,
                        )
                    factor = row_shape * column_shape * measure
                    column_w = w_range[column]
                    column_theta1 = theta1_range[column]
                    column_theta2 = theta2_range[column]

                    element_mass[row_w, column_w] +=
                        translational_mass * factor
                    element_mass[row_theta1, column_theta1] +=
                        rotational_mass * factor
                    element_mass[row_theta2, column_theta2] +=
                        rotational_mass * factor
                end
            end
        end

        assemble!(
            assembler,
            celldofs(cell),
            element_mass,
        )
    end

    return M
end

function assemble_internal_energy(
    plate::PlateDiscretization,
    material::Material
)
    dh = plate.dh
    bending_values = plate.cellvalues_bending
    shear_values = plate.cellvalues_shear
    E_bending = bending_constitutive_matrix(material)
    E_shear = shear_constitutive_matrix(material)

    T = promote_type(eltype(E_bending), eltype(E_shear))
    K = allocate_matrix(SparseMatrixCSC{T,Int}, dh)
    assembler = start_assemble(K)
    n_cell_dofs = ndofs_per_cell(dh)
    element_stiffness =
        zeros(T, n_cell_dofs, n_cell_dofs)

    for cell in CellIterator(dh)
        fill!(element_stiffness, zero(T))
        Ferrite.reinit!(bending_values, cell)
        Ferrite.reinit!(shear_values, cell)

        for quadrature_point in 1:getnquadpoints(bending_values)
            B = build_bending_mapping_matrices(
                dh,
                bending_values,
                quadrature_point,
            )
            element_stiffness .+=
                (B' * E_bending * B) *
                getdetJdV(bending_values, quadrature_point)
        end
        for quadrature_point in 1:getnquadpoints(shear_values)
            B = build_shear_mapping_matrices(
                dh,
                shear_values,
                quadrature_point,
            )
            element_stiffness .+=
                (B' * E_shear * B) *
                getdetJdV(shear_values, quadrature_point)
        end
        assemble!(
            assembler,
            celldofs(cell),
            element_stiffness,
        )
    end
    return K
end

function assemble_load(
    plate::PlateDiscretization,
    load,
    time::Real=0.0,
)
    dh = plate.dh
    cellvalues = plate.cellvalues_bending
    probe_position =
        Vec((plate.length / 2, plate.width / 2))
    T = promote_type(
        typeof(load(probe_position, time)),
        typeof(time),
        Float64,
    )
    force = zeros(T, ndofs(dh))
    w_range = dof_range(dh, :w)

    for cell in CellIterator(dh)
        Ferrite.reinit!(cellvalues, cell)
        dofs = celldofs(cell)
        coordinates = getcoordinates(cell)

        for quadrature_point in 1:getnquadpoints(cellvalues)
            position = spatial_coordinate(
                cellvalues,
                quadrature_point,
                coordinates,
            )
            pressure_value =
                load(position, time)
            measure =
                getdetJdV(cellvalues, quadrature_point)

            for basis_index in 1:getnbasefunctions(cellvalues)
                shape = shape_value(
                    cellvalues,
                    quadrature_point,
                    basis_index,
                )
                local_w = w_range[basis_index]
                force[dofs[local_w]] +=
                    shape * pressure_value * measure
            end
        end
    end

    return force
end

function apply_state_constraints(
    A::SparseMatrixCSC,
    constrained_dofs::AbstractVector{<:Integer},
)
    T = eltype(A)
    free_row = ones(T, size(A, 1))
    free_row[constrained_dofs] .= zero(T)
    constrained_row = one(T) .- free_row

    constrained_A = sparse(
        spdiagm(0 => free_row) * A +
        spdiagm(0 => constrained_row),
    )
    dropzeros!(constrained_A)
    return constrained_A
end

function assemble_structural_system(
    plate::PlateDiscretization,
    material::Material,
    Δt::Real,
)
    Δt > 0 ||
        throw(ArgumentError("Time step Δt must be positive."))

    K = assemble_internal_energy(plate, material)
    M = assemble_kinetic_energy_matrix(plate, material)
    n_dofs = ndofs(plate.dh)
    T = promote_type(eltype(K), eltype(M), typeof(Δt))
    identity_block =
        spdiagm(0 => ones(T, n_dofs))

    A = sparse([
        identity_block -Δt * identity_block
        K              M / Δt
    ])
    constrained_dofs = state_constrained_dofs(plate)
    A = apply_state_constraints(A, constrained_dofs)

    return (; K, M, A, constrained_dofs)
end
