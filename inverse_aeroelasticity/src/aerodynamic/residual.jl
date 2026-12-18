#--------------------------------------------------------------------------
# Residual operators for the structural and aerodynamic problems.
#--------------------------------------------------------------------------



function residual_full_potential(
    disc::AerodynamicDiscretization,
    parameters::FullPotentialParameters,
    initial_potential,
    time_step_size,
)
    time_step_size > 0 || throw(ArgumentError(
        "time_step_size must be positive.",
    ))
    cell_geometry = precompute_fluid_cell_geometry(disc)
    initial_flow = allocate_cell_flow(
        initial_potential,
        disc,
        parameters,
    )
    calculate_cell_flow!(
        initial_flow,
        initial_potential,
        initial_potential,
        cell_geometry,
        time_step_size,
        parameters,
    )

    # Get the facets which contribute to the boundary conditions
    boundary_facet = union(
        getfacetset(disc.grid, "OUTLET"),
        getfacetset(disc.grid, "SKY")
    )

    # Finds matching facet pairs on both wake sides
    wake_facet_pairs = match_wake_facets(
        disc.grid,
        getfacetset(disc.grid, "WAKE_PLUS"),
        getfacetset(disc.grid, "WAKE_MINUS"),
    )
    wake_geometry = (
        plus_values = FacetValues(
            disc.facet_quad_rule,
            disc.interpolation,
        ),
        minus_values = FacetValues(
            disc.facet_quad_rule,
            disc.interpolation,
        ),
        plus_cache = FacetCache(disc.dh),
        minus_cache = FacetCache(disc.dh),
    )
    phi_range = dof_range(disc.dh, :potential)
    getnbasefunctions(disc.facet_cellvalues) == length(phi_range) || error(
        "The aerodynamic facet interpolation and potential field differ.",
    )
    getnquadpoints(wake_geometry.plus_values) == 1 || error(
        "The present P1 wake implementation requires one facet quadrature point.",
    )
    getnquadpoints(wake_geometry.minus_values) == 1 || error(
        "The two wake sides must use the same one-point facet rule.",
    )
    for pair in wake_facet_pairs
        Ferrite.reinit!(wake_geometry.plus_cache, pair.plus)
        Ferrite.reinit!(wake_geometry.minus_cache, pair.minus)
        Ferrite.reinit!(wake_geometry.plus_values, wake_geometry.plus_cache)
        Ferrite.reinit!(wake_geometry.minus_values, wake_geometry.minus_cache)
        for q_point in 1:getnquadpoints(wake_geometry.plus_values)
            dΓ_plus = getdetJdV(wake_geometry.plus_values, q_point)
            dΓ_minus = getdetJdV(wake_geometry.minus_values, q_point)
            isapprox(dΓ_plus, dΓ_minus; rtol = 1.0e-10) || error(
                "Paired wake facets have different quadrature weights.",
            )
        end
    end

    # Define a function that computes the residual for the full potential flow problem given phi.
    operator = function residual!(
        residual,
        phi,
        phi_previous,
        flow,
        flow_previous,
    )
        fill!(residual, zero(eltype(phi)))

        calculate_cell_flow!(
            flow,
            phi,
            phi_previous,
            cell_geometry,
            time_step_size,
            parameters,
        )
        previous_flow = isnothing(flow_previous) ?
            initial_flow : flow_previous

        # Assemble the weak form of the full potential equation ∇(ρ ⋅ ∇ϕ) = 0
        assemble_fluid!(
            residual,
            flow,
            previous_flow,
            cell_geometry,
            time_step_size,
        )

        # Assemble the Neumann boundary condition for the full potential flow
        assemble_full_potential_neumann_boundary!(
            residual,
            disc.dh,
            boundary_facet,
            disc.facet_cellvalues,
            parameters,
        )

        # Assemble the conservative numerical wake flux directly into the
        # existing bulk equations on WAKE_PLUS and WAKE_MINUS.
        assemble_wake_neumann_boundary!(
            residual,
            disc.dh,
            wake_facet_pairs,
            wake_geometry,
            flow,
            parameters,
        )

        return residual
    end

    return operator
end
