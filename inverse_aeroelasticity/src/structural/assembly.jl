#--------------------------------------------------------------------------
# Assemble the matrices for the structural problem.
#--------------------------------------------------------------------------

# Assemble the B matrices for bending and shear
# The B matrices map the nodal dofs to the shear strains of the quadrature point,
# which is needed for the energy formulation.
function build_shear_mapping_matrices!(
    B_shear,
    dh,
    cellvalues,
    q_point,
)
    n_basefuncs = getnbasefunctions(cellvalues)
    fill!(B_shear, zero(eltype(B_shear)))

    w_range  = dof_range(dh, :w)
    theta1_range = dof_range(dh, :theta1)
    theta2_range = dof_range(dh, :theta2)

    for i in 1:n_basefuncs
        Ni  = shape_value(cellvalues, q_point, i)
        ∇Ni = shape_gradient(cellvalues, q_point, i)

        Ni_x = ∇Ni[1]
        Ni_y = ∇Ni[2]

        iw  = w_range[i]
        itheta1 = theta1_range[i]
        itheta2 = theta2_range[i]

        # Assemble mapping of the shear:
        B_shear[1, iw]  = Ni_x
        B_shear[1, itheta1] = -Ni

        B_shear[2, iw]  = Ni_y
        B_shear[2, itheta2] = -Ni
    end

    return B_shear
end

# Assemble the B matrices for bending and shear
# The B matrices map the nodal dofs  to the bending strains of the quadrature point,
# which is needed for the energy formulation.
function build_bending_mapping_matrices!(
    B_bending,
    dh,
    cellvalues,
    q_point,
)
    n_basefuncs = getnbasefunctions(cellvalues)
    fill!(B_bending, zero(eltype(B_bending)))

    theta1_range = dof_range(dh, :theta1)
    theta2_range = dof_range(dh, :theta2)

    for i in 1:n_basefuncs
        ∇Ni = shape_gradient(cellvalues, q_point, i)

        Ni_x = ∇Ni[1]
        Ni_y = ∇Ni[2]

        itheta1 = theta1_range[i]
        itheta2 = theta2_range[i]

        # Bending:
        B_bending[1, itheta1] = Ni_x
        B_bending[2, itheta2] = Ni_y
        B_bending[3, itheta1] = Ni_y
        B_bending[3, itheta2] = Ni_x
    end

    return B_bending
end


# Assemble the global stiffness matrix for the Mindlin plate problem in place.
function assemble_internal_energy!(
    K::SparseMatrixCSC,
    dh,
    cellvalues_b,
    cellvalues_s,
    E_bending,
    E_shear,
)
    T = eltype(K)

    # Preserve the sparsity pattern and reset all assembled values.
    fill!(K.nzval, zero(T))
    assembler = start_assemble(K)

    # Reusable element and quadrature-point work arrays.
    n_cell_dofs = ndofs_per_cell(dh)
    Kₑ = zeros(T, n_cell_dofs, n_cell_dofs)
    K_q = similar(Kₑ)

    B_bending = zeros(T, 3, n_cell_dofs)
    E_B_bending = similar(B_bending)

    B_shear = zeros(T, 2, n_cell_dofs)
    E_B_shear = similar(B_shear)

    for cell in CellIterator(dh)
        fill!(Kₑ, zero(T))
        Ferrite.reinit!(cellvalues_s, cell)
        Ferrite.reinit!(cellvalues_b, cell)

        # Assemble the bending term
        for q_point in 1:getnquadpoints(cellvalues_b)
            dΩ = getdetJdV(cellvalues_b, q_point)

            build_bending_mapping_matrices!(
                B_bending,
                dh,
                cellvalues_b,
                q_point,
            )
            mul!(E_B_bending, E_bending, B_bending)
            mul!(K_q, transpose(B_bending), E_B_bending)
            Kₑ .+= K_q .* dΩ
        end

        # Assemble the shear term
        for q_point in 1:getnquadpoints(cellvalues_s)
            dΩ = getdetJdV(cellvalues_s, q_point)

            build_shear_mapping_matrices!(
                B_shear,
                dh,
                cellvalues_s,
                q_point,
            )
            mul!(E_B_shear, E_shear, B_shear)
            mul!(K_q, transpose(B_shear), E_B_shear)
            Kₑ .+= K_q .* dΩ
        end
        assemble!(assembler, celldofs(cell), Kₑ)
    end
    return K
end

# Assemble the consistent global mass matrix of the Mindlin plate. The
# transverse displacement is weighted by rho * h, while the two rotations are
# weighted by the rotary inertia rho * h^3 / 12.
function assemble_kinetic_energy_matrix!(
    mass::SparseMatrixCSC,
    dh,
    cellvalues,
    material,
)
    translational_mass = material.rho * material.h
    rotational_mass = material.rho * material.h^3 / 12
    T = promote_type(
        typeof(translational_mass),
        typeof(rotational_mass),
    )

    fill!(mass.nzval, zero(T))
    assembler = start_assemble(mass)

    n_cell_dofs = ndofs_per_cell(dh)
    mass_element = zeros(T, n_cell_dofs, n_cell_dofs)

    w_range = dof_range(dh, :w)
    theta1_range = dof_range(dh, :theta1)
    theta2_range = dof_range(dh, :theta2)

    for cell in CellIterator(dh)
        fill!(mass_element, zero(T))
        Ferrite.reinit!(cellvalues, cell)

        for q_point in 1:getnquadpoints(cellvalues)
            dOmega = getdetJdV(cellvalues, q_point)

            for i in 1:getnbasefunctions(cellvalues)
                Ni = shape_value(cellvalues, q_point, i)
                iw = w_range[i]
                itheta1 = theta1_range[i]
                itheta2 = theta2_range[i]

                for j in 1:getnbasefunctions(cellvalues)
                    Nj = shape_value(cellvalues, q_point, j)
                    jw = w_range[j]
                    jtheta1 = theta1_range[j]
                    jtheta2 = theta2_range[j]

                    mass_element[iw, jw] +=
                        translational_mass * Ni * Nj * dOmega
                    mass_element[itheta1, jtheta1] +=
                        rotational_mass * Ni * Nj * dOmega
                    mass_element[itheta2, jtheta2] +=
                        rotational_mass * Ni * Nj * dOmega
                end
            end
        end

        assemble!(assembler, celldofs(cell), mass_element)
    end

    return mass
end

function assemble_kinetic_energy_matrix(
    dh,
    cellvalues,
    material,
)
    translational_mass = material.rho * material.h
    rotational_mass = material.rho * material.h^3 / 12
    T = promote_type(
        typeof(translational_mass),
        typeof(rotational_mass),
    )
    mass = allocate_matrix(SparseMatrixCSC{T,Int}, dh)
    return assemble_kinetic_energy_matrix!(
        mass,
        dh,
        cellvalues,
        material,
    )
end

# Assemble the first-order implicit-Euler residual for the structural state
# x_n = [q_n; v_n]:
#
#   d_q = q_n - q_{n-1} - dt * v_n
#   r_q = M * d_q / dt^2
#   r_v = K*q_n + M*(v_n - v_{n-1})/dt - f_n
#
# Both q_n and v_n are unknown. The preceding displacement and velocity are
# fixed history data during one causal nonlinear solve.
function assemble_structural_residual!(
    kinematic_residual::AbstractVector,
    dynamic_residual::AbstractVector,
    kinematic_defect::AbstractVector,
    velocity_increment::AbstractVector,
    displacement::AbstractVector,
    displacement_previous::AbstractVector,
    velocity::AbstractVector,
    velocity_previous::AbstractVector,
    stiffness::AbstractMatrix,
    mass::AbstractMatrix,
    external_force::AbstractVector,
    time_step_size::Real,
)
    @. kinematic_defect =
        displacement - displacement_previous - time_step_size * velocity
    @. velocity_increment =
        (velocity - velocity_previous) / time_step_size

    mul!(kinematic_residual, mass, kinematic_defect)
    kinematic_residual ./= time_step_size^2

    mul!(dynamic_residual, stiffness, displacement)
    unit = one(eltype(dynamic_residual))
    mul!(
        dynamic_residual,
        mass,
        velocity_increment,
        unit,
        unit,
    )
    dynamic_residual .-= external_force

    return (
        kinematic = kinematic_residual,
        dynamic = dynamic_residual,
    )
end


function assemble_structural_stiffness!(
    stiffness::SparseMatrixCSC,
    disc::StructureDiscretization,
    material::Material,
)
    T = typeof(material.D)
    zero_T = zero(T)
    one_T = one(T)

    E_bending = material.D * T[
        one_T       material.nu zero_T
        material.nu one_T       zero_T
        zero_T      zero_T      (one_T - material.nu) / 2
    ]

    shear_factor =
        material.shear_correction *
        material.G *
        material.h
    E_shear = shear_factor * T[
        one_T  zero_T
        zero_T one_T
    ]

    assemble_internal_energy!(
        stiffness,
        disc.dh,
        disc.cellvalues_bending,
        disc.cellvalues_shear,
        E_bending,
        E_shear,
    )

    return stiffness
end


function assemble_structural_stiffness(
    disc::StructureDiscretization,
    material::Material,
)
    stiffness = allocate_matrix(
        SparseMatrixCSC{typeof(material.D),Int},
        disc.dh,
    )
    return assemble_structural_stiffness!(stiffness, disc, material)
end
