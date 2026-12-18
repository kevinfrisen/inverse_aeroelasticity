#--------------------------------------------------------------------------
# Precompute the geometry
# The integration weights dΩ, the shape values Nᵢ and the shape gradients ∇Nᵢ
# do not change. We precompute them and use them throughout the computation.
#--------------------------------------------------------------------------

function precompute_fluid_cell_geometry(
    disc::AerodynamicDiscretization,
)
    n_cells = getncells(disc.grid)
    n_cells > 0 || error("The aerodynamic grid contains no cells.")

    phi_range = dof_range(disc.dh, :potential)
    n_phi_dofs = length(phi_range)
    @assert getnbasefunctions(disc.cellvalues) == n_phi_dofs

    cell_cache = CellCache(disc.dh)
    Ferrite.reinit!(cell_cache, 1)
    Ferrite.reinit!(disc.cellvalues, cell_cache)

    getnquadpoints(disc.cellvalues) == 1 || error(
        "The cellwise flow workspace requires one volume quadrature point.",
    )

    gradient_type = typeof(shape_gradient(disc.cellvalues, 1, 1))
    shape_type = typeof(shape_value(disc.cellvalues, 1, 1))
    weight_type = typeof(getdetJdV(disc.cellvalues, 1))
    cell_dofs = Matrix{Int}(undef, n_phi_dofs, n_cells)
    shape_gradients = Matrix{gradient_type}(undef, n_phi_dofs, n_cells)
    shape_values = Matrix{shape_type}(undef, n_phi_dofs, n_cells)
    integration_weights = Vector{weight_type}(undef, n_cells)

    for cell_id in 1:n_cells
        Ferrite.reinit!(cell_cache, cell_id)
        Ferrite.reinit!(disc.cellvalues, cell_cache)
        dofs = celldofs(cell_cache)

        for (basis_index, local_dof) in pairs(phi_range)
            cell_dofs[basis_index, cell_id] = dofs[local_dof]
            shape_gradients[basis_index, cell_id] =
                shape_gradient(disc.cellvalues, 1, basis_index)
            shape_values[basis_index, cell_id] =
                shape_value(disc.cellvalues, 1, basis_index)
        end

        integration_weight = zero(weight_type)
        for q_point in 1:getnquadpoints(disc.cellvalues)
            integration_weight += getdetJdV(disc.cellvalues, q_point)

            for basis_index in 1:n_phi_dofs
                isapprox(
                    shape_gradient(
                        disc.cellvalues,
                        q_point,
                        basis_index,
                    ),
                    shape_gradients[basis_index, cell_id];
                    rtol = 1.0e-12,
                    atol = 1.0e-14,
                ) || error(
                    "Precomputed cell geometry requires cellwise-constant " *
                    "P1 shape gradients.",
                )
            end
        end
        integration_weights[cell_id] = integration_weight
    end

    return (
        cell_dofs = cell_dofs,
        shape_gradients = shape_gradients,
        shape_values = shape_values,
        integration_weights = integration_weights,
    )
end
