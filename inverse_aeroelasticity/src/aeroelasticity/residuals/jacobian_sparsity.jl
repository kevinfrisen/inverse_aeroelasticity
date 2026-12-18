# Map every full degree of freedom to the reduced unknowns that enter it
# through the constraint matrix. This also supports affine/multipoint
# constraints where one full dof depends on several reduced dofs.
function full_to_reduced_dofs(C::SparseMatrixCSC)
    mapping = [Int[] for _ in axes(C, 1)]

    for reduced_dof in axes(C, 2)
        for index in nzrange(C, reduced_dof)
            iszero(C.nzval[index]) && continue
            full_dof = C.rowval[index]
            push!(mapping[full_dof], reduced_dof)
        end
    end

    return mapping
end

function collect_reduced_dofs(mapping, full_dofs)
    reduced = BitSet()
    for full_dof in full_dofs
        union!(reduced, mapping[full_dof])
    end
    return reduced
end

function add_dependencies!(row_dependencies, rows, columns)
    for row in rows
        union!(row_dependencies[row], columns)
    end
    return row_dependencies
end

function append_pattern_block!(
    row_indices,
    column_indices,
    row_dependencies,
    row_offset,
    column_offset,
)
    for local_row in eachindex(row_dependencies)
        global_row = row_offset + local_row
        for local_column in row_dependencies[local_row]
            push!(row_indices, global_row)
            push!(column_indices, column_offset + local_column)
        end
    end
    return nothing
end

function build_aeroelastic_jacobian_pattern(
    disc::Aeroelasticity,
    C::SparseMatrixCSC,
    C_structure::SparseMatrixCSC,
    n_time_steps::Integer,
)
    n_time_steps > 0 || throw(ArgumentError(
        "n_time_steps must be positive.",
    ))

    aerodynamic = disc.aerodynamic
    structure = disc.structure
    n_potential = size(C, 2)
    n_structure = size(C_structure, 2)
    n_state = n_potential + 2 * n_structure
    n_residual = n_state

    potential_map = full_to_reduced_dofs(C)
    structure_map = full_to_reduced_dofs(C_structure)

    bulk_potential = [BitSet() for _ in 1:n_potential]
    bulk_second_previous_potential = [
        BitSet() for _ in 1:n_potential
    ]
    bulk_displacement = [BitSet() for _ in 1:n_potential]
    bulk_velocity = [BitSet() for _ in 1:n_potential]
    dynamic_potential = [BitSet() for _ in 1:n_structure]
    structure_mass = [BitSet() for _ in 1:n_structure]
    structure_spatial = [BitSet() for _ in 1:n_structure]

    # Full-potential volume terms: every test function couples to all trial
    # functions of the same P1 cell. The density difference at time n also
    # contains rho_(n-1)(phi_(n-1), phi_(n-2)); its phi_(n-2) dependency is
    # tracked separately because it applies only to the volume contribution.
    cell_geometry = precompute_fluid_cell_geometry(aerodynamic)
    for cell_id in axes(cell_geometry.cell_dofs, 2)
        cell_reduced = collect_reduced_dofs(
            potential_map,
            @view(cell_geometry.cell_dofs[:, cell_id]),
        )
        add_dependencies!(
            bulk_potential,
            cell_reduced,
            cell_reduced,
        )
        add_dependencies!(
            bulk_second_previous_potential,
            cell_reduced,
            cell_reduced,
        )
    end

    # Kutta penalty: the adjacent fluid rows depend on the local potential and
    # on the leading-/trailing-edge displacement defining the deformed chord.
    kutta_geometry = precompute_kutta_geometry(disc)
    for point_id in axes(kutta_geometry.fluid_dofs, 2)
        fluid_rows = collect_reduced_dofs(
            potential_map,
            @view(kutta_geometry.fluid_dofs[:, point_id]),
        )
        structure_columns = collect_reduced_dofs(
            structure_map,
            vcat(
                @view(kutta_geometry.leading_edge_dofs[:, point_id]),
                @view(kutta_geometry.trailing_edge_dofs[:, point_id]),
            ),
        )
        add_dependencies!(
            bulk_displacement,
            fluid_rows,
            structure_columns,
        )
    end

    # The plate no-penetration condition couples structure to fluid.
    # The pressure load couples fluid to structure.
    interface_geometry = precompute_interface_geometry(disc)
    for point_id in axes(interface_geometry.structure_dofs, 2)
        structure_dofs = collect_reduced_dofs(
            structure_map,
            @view(interface_geometry.structure_dofs[:, point_id]),
        )
        plus_dofs = collect_reduced_dofs(
            potential_map,
            @view(interface_geometry.plus_dofs[:, point_id]),
        )
        minus_dofs = collect_reduced_dofs(
            potential_map,
            @view(interface_geometry.minus_dofs[:, point_id]),
        )

        add_dependencies!(bulk_displacement, plus_dofs, structure_dofs)
        add_dependencies!(bulk_displacement, minus_dofs, structure_dofs)
        add_dependencies!(bulk_velocity, plus_dofs, structure_dofs)
        add_dependencies!(bulk_velocity, minus_dofs, structure_dofs)
        add_dependencies!(dynamic_potential, structure_dofs, plus_dofs)
        add_dependencies!(dynamic_potential, structure_dofs, minus_dofs)
    end

    # The common numerical wake flux is assembled into the existing plus and
    # minus bulk rows. Each affected row depends on both adjacent cells.
    wake_facet_pairs = match_wake_facets(
        aerodynamic.grid,
        getfacetset(aerodynamic.grid, "WAKE_PLUS"),
        getfacetset(aerodynamic.grid, "WAKE_MINUS"),
    )
    phi_range = dof_range(aerodynamic.dh, :potential)
    for pair in wake_facet_pairs
        plus_cell_dofs = celldofs(aerodynamic.dh, pair.plus[1])
        minus_cell_dofs = celldofs(aerodynamic.dh, pair.minus[1])
        dependent_potential = collect_reduced_dofs(
            potential_map,
            vcat(
                @view(plus_cell_dofs[phi_range]),
                @view(minus_cell_dofs[phi_range]),
            ),
        )
        plus_rows = collect_reduced_dofs(
            potential_map,
            @view(plus_cell_dofs[phi_range]),
        )
        minus_rows = collect_reduced_dofs(
            potential_map,
            @view(minus_cell_dofs[phi_range]),
        )
        add_dependencies!(
            bulk_potential,
            union(plus_rows, minus_rows),
            dependent_potential,
        )
    end

    # Structural stiffness couples all fields in an element. The consistent
    # mass matrix is field-block-diagonal, so retain a separate, narrower
    # pattern for the kinematic residual and all velocity derivatives.
    structural_fields = (:w, :theta1, :theta2)
    for cell in CellIterator(structure.dh)
        cell_dofs = celldofs(cell)
        cell_reduced = collect_reduced_dofs(
            structure_map,
            cell_dofs,
        )
        add_dependencies!(
            structure_spatial,
            cell_reduced,
            cell_reduced,
        )
        for field in structural_fields
            field_reduced = collect_reduced_dofs(
                structure_map,
                @view(cell_dofs[dof_range(structure.dh, field)]),
            )
            add_dependencies!(
                structure_mass,
                field_reduced,
                field_reduced,
            )
        end
    end

    row_indices = Int[]
    column_indices = Int[]

    for time_step in 1:n_time_steps
        state_offset = (time_step - 1) * n_state
        residual_offset = (time_step - 1) * n_residual

        # Fluid density uses the current, preceding and second-preceding
        # potential. The second-preceding dependency enters through
        # rho_(n-1)(phi_(n-1), phi_(n-2)).
        append_pattern_block!(
            row_indices,
            column_indices,
            bulk_potential,
            residual_offset,
            state_offset,
        )
        if time_step >= 2
            append_pattern_block!(
                row_indices,
                column_indices,
                bulk_potential,
                residual_offset,
                state_offset - n_state,
            )
        end
        if time_step >= 3
            append_pattern_block!(
                row_indices,
                column_indices,
                bulk_second_previous_potential,
                residual_offset,
                state_offset - 2 * n_state,
            )
        end
        append_pattern_block!(
            row_indices,
            column_indices,
            bulk_displacement,
            residual_offset,
            state_offset + n_potential,
        )
        # The no-penetration condition uses the current implicit-Euler wall velocity v_n.
        append_pattern_block!(
            row_indices,
            column_indices,
            bulk_velocity,
            residual_offset,
            state_offset + n_potential + n_structure,
        )

        # Kinematic residual:
        # q_n - q_{n-1} - dt*v_n = 0.
        kinematic_offset = residual_offset + n_potential
        append_pattern_block!(
            row_indices,
            column_indices,
            structure_mass,
            kinematic_offset,
            state_offset + n_potential,
        )
        append_pattern_block!(
            row_indices,
            column_indices,
            structure_mass,
            kinematic_offset,
            state_offset + n_potential + n_structure,
        )
        if time_step >= 2
            append_pattern_block!(
                row_indices,
                column_indices,
                structure_mass,
                kinematic_offset,
                state_offset - n_state + n_potential,
            )
        end

        # Dynamic residual:
        # K*q_n + M*(v_n-v_{n-1})/dt - f_n = 0.
        dynamic_offset = kinematic_offset + n_structure
        append_pattern_block!(
            row_indices,
            column_indices,
            dynamic_potential,
            dynamic_offset,
            state_offset,
        )
        # The pressure at time n depends on phi_n and phi_{n-1}.
        if time_step >= 2
            append_pattern_block!(
                row_indices,
                column_indices,
                dynamic_potential,
                dynamic_offset,
                state_offset - n_state,
            )
        end
        append_pattern_block!(
            row_indices,
            column_indices,
            structure_spatial,
            dynamic_offset,
            state_offset + n_potential,
        )
        append_pattern_block!(
            row_indices,
            column_indices,
            structure_mass,
            dynamic_offset,
            state_offset + n_potential + n_structure,
        )
        if time_step >= 2
            append_pattern_block!(
                row_indices,
                column_indices,
                structure_mass,
                dynamic_offset,
                state_offset - n_state + n_potential + n_structure,
            )
        end
    end

    return sparse(
        row_indices,
        column_indices,
        fill(true, length(row_indices)),
        n_time_steps * n_residual,
        n_time_steps * n_state,
    )
end
