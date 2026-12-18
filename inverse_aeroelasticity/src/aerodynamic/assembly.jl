#--------------------------------------------------------------------------
# Assemble the matrices for the full potential flow problem.
#--------------------------------------------------------------------------

function calculate_cell_flow!(
    flow,
    potential,
    potential_previous,
    geometry,
    time_step_size,
    parameters::FullPotentialParameters,
)
    for cell_id in axes(geometry.cell_dofs, 2)
        velocity = zero(flow.velocity[cell_id])
        potential_t = zero(eltype(flow.potential_t))

        for basis_index in axes(geometry.cell_dofs, 1)
            global_dof = geometry.cell_dofs[basis_index, cell_id]
            potential_difference =
                potential[global_dof] - potential_previous[global_dof]

            velocity +=
                potential[global_dof] *
                geometry.shape_gradients[basis_index, cell_id]
            potential_t +=
                geometry.shape_values[basis_index, cell_id] *
                potential_difference / time_step_size
        end

        flow.velocity[cell_id] = velocity
        flow.potential_t[cell_id] = potential_t
        flow.rho[cell_id] = density(
            velocity,
            potential_t,
            parameters,
        )
    end

    return flow
end

function assemble_full_potential_cell!(
    residual,
    cell_id,
    geometry,
    flow,
    flow_previous,
    time_step_size,
)
    velocity = flow.velocity[cell_id]
    rho = flow.rho[cell_id]
    rho_t = (rho - flow_previous.rho[cell_id]) /  time_step_size

    for basis_index in axes(geometry.cell_dofs, 1)
        global_dof = geometry.cell_dofs[basis_index, cell_id]
        gradient = geometry.shape_gradients[basis_index, cell_id]
        shape = geometry.shape_values[basis_index, cell_id]
        residual[global_dof] +=
            (
                rho * (gradient ⋅ velocity) -
                shape * rho_t
            ) *
            geometry.integration_weights[cell_id]
    end

    return residual
end

function assemble_fluid!(
    residual,
    flow,
    flow_previous,
    geometry,
    time_step_size,
)
    for cell_id in axes(geometry.cell_dofs, 2)
        assemble_full_potential_cell!(
            residual,
            cell_id,
            geometry,
            flow,
            flow_previous,
            time_step_size,
        )
    end

    return residual
end

# Assemble the Neumann boundary contribution to the residual for the full potential flow problem.
# The boundary is the surface of the body, where the normal velocity is zero.
function assemble_full_potential_neumann_boundary!(
    residual,
    dh::DofHandler,
    boundary_facets,
    facetvalues,
    parameters::FullPotentialParameters,
)
    phi_range = dof_range(dh, :potential)

    for facet in FacetIterator(dh, boundary_facets)
        Ferrite.reinit!(facetvalues, facet)

        cell_dofs = celldofs(facet)

        for q_point in 1:getnquadpoints(facetvalues)
            dΓ = getdetJdV(facetvalues, q_point)
            normal = getnormal(facetvalues, q_point)

            g = mass_flux(normal, parameters)

            for (i, I) in pairs(phi_range)
                Nᵢ = shape_value(facetvalues, q_point, i)

                # R = B - F
                residual[cell_dofs[I]] -= Nᵢ * g * dΓ
            end
        end
    end

    return residual
end


# Assemble the Kutta condition using the deformed chord direction at every
# Kutta quadrature point. The chord connects the current leading- and
# trailing-edge positions at the same span coordinate.
function assemble_kutta_residual!(
    residual,
    displacement,
    flow,
    geometry,
    k_kutta::Real,
)
    for point_id in axes(geometry.fluid_dofs, 2)
        w_le = zero(eltype(displacement))
        w_te = zero(eltype(displacement))
        for basis_index in axes(geometry.leading_edge_dofs, 1)
            w_le +=
                geometry.leading_edge_shapes[basis_index, point_id] *
                displacement[
                    geometry.leading_edge_dofs[basis_index, point_id]
                ]
            w_te +=
                geometry.trailing_edge_shapes[basis_index, point_id] *
                displacement[
                    geometry.trailing_edge_dofs[basis_index, point_id]
                ]
        end
        delta_w = w_te - w_le

        normal_unnormalized = Vec((
            -delta_w,
            zero(delta_w),
            geometry.chord_length * one(delta_w),
        ))
        n_kutta = normal_unnormalized / norm(normal_unnormalized)

        velocity = flow.velocity[geometry.fluid_cell_ids[point_id]]
        normal_velocity = n_kutta ⋅ velocity

        for basis_index in axes(geometry.fluid_dofs, 1)
            shape_gradient_value =
                geometry.shape_gradients[basis_index, point_id]
            normal_shape_gradient =
                n_kutta ⋅ shape_gradient_value

            residual[geometry.fluid_dofs[basis_index, point_id]] +=
                k_kutta *
                normal_shape_gradient *
                normal_velocity *
                geometry.integration_weights[point_id]
        end
    end

    return residual
end

# Assemble the wake as an internal Neumann boundary. The same numerical mass
# flux is added to the existing bulk equations on both sides, with opposite
# outward orientations. The pressure jump enters through an acoustic
# stabilization of the central mass flux, so no independent wake equations
# are introduced.
function assemble_wake_neumann_boundary!(
    residual,
    dh::DofHandler,
    wake_facet_pairs,
    geometry,
    flow,
    parameters::FullPotentialParameters,
)
    phi_range = dof_range(dh, :potential)
    plus_values = geometry.plus_values
    minus_values = geometry.minus_values
    plus_cache = geometry.plus_cache
    minus_cache = geometry.minus_cache

    for pair in wake_facet_pairs
        Ferrite.reinit!(plus_cache, pair.plus)
        Ferrite.reinit!(minus_cache, pair.minus)
        Ferrite.reinit!(plus_values, plus_cache)
        Ferrite.reinit!(minus_values, minus_cache)

        plus_dofs = celldofs(plus_cache)
        minus_dofs = celldofs(minus_cache)
        plus_cell_id = pair.plus[1]
        minus_cell_id = pair.minus[1]
        velocity_plus = flow.velocity[plus_cell_id]
        velocity_minus = flow.velocity[minus_cell_id]
        rho_plus = flow.rho[plus_cell_id]
        rho_minus = flow.rho[minus_cell_id]
        pressure_plus = pressure(rho_plus, parameters)
        pressure_minus = pressure(rho_minus, parameters)

        for q_point in 1:getnquadpoints(plus_values)
            dΓ_plus = getdetJdV(plus_values, q_point)
            dΓ_minus = getdetJdV(minus_values, q_point)

            # Use the plus normal as the fixed interface orientation. The
            # acoustic pressure correction has the units of mass flux and
            # drives p_plus - p_minus to zero without a separate equation.
            normal_plus = getnormal(plus_values, q_point)
            mass_flux_plus = normal_plus ⋅ (rho_plus * velocity_plus)
            mass_flux_minus = normal_plus ⋅ (rho_minus * velocity_minus)
            pressure_correction =
                (pressure_plus - pressure_minus) /
                (2 * parameters.a_inf)
            numerical_mass_flux =
                (mass_flux_plus + mass_flux_minus) / 2 +
                pressure_correction

            for (basis_index, local_dof) in pairs(phi_range)
                N_plus = shape_value(
                    plus_values,
                    q_point,
                    basis_index,
                )
                N_minus = shape_value(
                    minus_values,
                    q_point,
                    basis_index,
                )

                # R = B - F. The minus facet has the opposite outward
                # orientation, hence the opposite sign of the same flux.
                residual[plus_dofs[local_dof]] -=
                    N_plus * numerical_mass_flux * dΓ_plus
                residual[minus_dofs[local_dof]] +=
                    N_minus * numerical_mass_flux * dΓ_minus
            end
        end
    end

    return residual
end


# Computes the velocity grad(Phi) as a cell field for VTK output. For the
# present P1 tetrahedra the potential gradient is constant inside each cell.
function calculate_cell_velocity(phi, grid, dh::DofHandler, cellvalues)
    spatial_dimension = length(Ferrite.get_node_coordinate(grid, 1))
    velocity = zeros(eltype(phi), spatial_dimension, getncells(grid))
    phi_range = dof_range(dh, :potential)
    phi_e = similar(phi, length(phi_range))

    for cell in CellIterator(dh)
        Ferrite.reinit!(cellvalues, cell)
        cell_dofs = celldofs(cell)
        @views phi_e .= phi[cell_dofs[phi_range]]

        velocity_cell = function_gradient(cellvalues, 1, phi_e)
        velocity[:, cellid(cell)] .= velocity_cell
    end

    return velocity
end
