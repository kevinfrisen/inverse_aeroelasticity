
#--------------------------------------------------------------------------
# Discretization of the aerodynamic problem.
#--------------------------------------------------------------------------

# Discretization of the aerodynamic. It is used to solve the potential equation
struct AerodynamicDiscretization
    grid::Grid
    interpolation::Lagrange
    quad_rule::QuadratureRule
    cellvalues::CellValues
    dh::DofHandler
    ch::ConstraintHandler
    constraint_matrix

    # Integration rules and cells for the facets of the domain boundaries
    facet_quad_rule::FacetQuadratureRule
    facet_cellvalues::FacetValues

    trailing_edge
    wake
    kutta_cells

    function AerodynamicDiscretization(grid::Grid, params::FullPotentialParameters)

        # Interpolation for the scalar potential field
        ip = Lagrange{RefTetrahedron, 1}()

        # Quadrature for the scalar potential field
        # and the facets of the domain boundaries
        qr = QuadratureRule{RefTetrahedron}(1)
        qr_facet = FacetQuadratureRule{RefTetrahedron}(1)

        # Cellvalues for the scalar potential field
        cv = CellValues(qr, ip)
        cv_facet = FacetValues(qr_facet, ip)

        # Discretize the scalar potential field
        dh = DofHandler(grid)
        add!(dh, :potential, ip)
        close!(dh)

        # Get facets
        inlet = getfacetset(grid, "INLET")
        ground = getfacetset(grid, "GROUND")
        inflow_facets = union(inlet, ground)

        # Identify the trailing edge.
        # Vector of [(plus_node, minus_node, plus_dof, minus_dof)]
        trailing_edge = identify_trailing_edge(grid, dh,
            getfacetset(grid, "PLATE_PLUS"),
            getfacetset(grid, "PLATE_MINUS"),
            getfacetset(grid, "WAKE_PLUS"),
            getfacetset(grid, "WAKE_MINUS"),
        )

        wake = identify_wake(grid, dh,
            getfacetset(grid, "WAKE_PLUS"),
            getfacetset(grid, "WAKE_MINUS"),
        )

        kutta_cells = identify_kutta_cells(grid, trailing_edge)

        # Constraints for the scalar potential field
        ch = ConstraintHandler(dh)
        add!(
            ch,
            Dirichlet(
                :potential,
                inflow_facets,
                x -> params.v_inf ⋅ x,
            ),
        )
        close!(ch)
        update!(ch, 0.0)
        constraint_matrix, _ = Ferrite.create_constraint_matrix(ch)

        return new(
            grid,
            ip,
            qr,
            cv,
            dh,
            ch,
            constraint_matrix,
            qr_facet,
            cv_facet,
            trailing_edge,
            wake,
            kutta_cells,
        )
    end
end
