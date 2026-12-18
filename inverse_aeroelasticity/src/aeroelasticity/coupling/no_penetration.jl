# Assemble the no-penetration condition on the fixed reference plane. The
# exact kinematic condition
#
#     (v_fluid - (0, 0, w_dot)) ⋅ (-w_x, -w_y, 1) = 0
#
# prescribes v_z = w_dot + v_x*w_x + v_y*w_y. In the weak form on the
# reference fluid mesh, only this prescribed outward mass flux is assembled;
# the unknown v_z contribution is already part of the volume integration.
function assemble_no_penetration_facet_point!(
    residual,
    fluid_dofs,
    shape_values,
    orientation,
    integration_weight,
    point_id,
    grad_w,
    w_dot,
    fluid_velocity,
    rho,
)
    prescribed_vertical_velocity =
        w_dot +
        fluid_velocity[1] * grad_w[1] +
        fluid_velocity[2] * grad_w[2]
    prescribed_outward_mass_flux =
        orientation * rho * prescribed_vertical_velocity

    for basis_index in axes(fluid_dofs, 1)
        residual[fluid_dofs[basis_index, point_id]] -=
            shape_values[basis_index, point_id] *
            prescribed_outward_mass_flux *
            integration_weight
    end

    return residual
end

function assemble_plate_no_penetration!(
    residual,
    displacement,
    structural_velocity,
    flow,
    geometry,
)
    for point_id in axes(geometry.structure_dofs, 2)
        grad_w =
            geometry.structure_shape_gradients[1, point_id] *
            zero(eltype(displacement))

        w_dot = zero(eltype(structural_velocity))

        for basis_index in axes(geometry.structure_dofs, 1)
            structure_dof =
                geometry.structure_dofs[basis_index, point_id]

            grad_w +=
                geometry.structure_shape_gradients[
                    basis_index,
                    point_id,
                ] * displacement[structure_dof]

            w_dot +=
                geometry.structure_shapes[
                    basis_index,
                    point_id,
                ] *
                structural_velocity[structure_dof]
        end

        plus_cell_id = geometry.plus_cell_ids[point_id]
        minus_cell_id = geometry.minus_cell_ids[point_id]

        assemble_no_penetration_facet_point!(
            residual,
            geometry.plus_dofs,
            geometry.plus_shapes,
            1,
            geometry.plus_weights[point_id],
            point_id,
            grad_w,
            w_dot,
            flow.velocity[plus_cell_id],
            flow.rho[plus_cell_id],
        )

        assemble_no_penetration_facet_point!(
            residual,
            geometry.minus_dofs,
            geometry.minus_shapes,
            -1,
            geometry.minus_weights[point_id],
            point_id,
            grad_w,
            w_dot,
            flow.velocity[minus_cell_id],
            flow.rho[minus_cell_id],
        )
    end

    return residual
end
