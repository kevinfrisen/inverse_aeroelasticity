# Assemble the consistent aerodynamic nodal force on the Mindlin plate.
# In the cracked mesh, PLATE_PLUS is adjacent to the fluid below the plate
# and PLATE_MINUS to the fluid above it. Therefore p_plus - p_minus acts in
# the positive w (positive z) direction.
function assemble_aerodynamic_force!(
    external_force::AbstractVector,
    flow,
    parameters::FullPotentialParameters,
    geometry,
)
    fill!(external_force, zero(eltype(external_force)))

    last_pair_id = 0
    pressure_jump = zero(eltype(flow.rho))

    for point_id in axes(geometry.structure_dofs, 2)
        pair_id = geometry.pair_ids[point_id]
        if pair_id != last_pair_id
            pressure_jump =
                pressure(
                    flow.rho[geometry.plus_cell_ids[point_id]],
                    parameters,
                ) -
                pressure(
                    flow.rho[geometry.minus_cell_ids[point_id]],
                    parameters,
                )
            last_pair_id = pair_id
        end

        for basis_index in axes(geometry.structure_dofs, 1)
            external_force[
                geometry.structure_dofs[basis_index, point_id]
            ] +=
                geometry.structure_shapes[basis_index, point_id] *
                pressure_jump *
                geometry.force_weights[point_id]
        end
    end

    return external_force
end
