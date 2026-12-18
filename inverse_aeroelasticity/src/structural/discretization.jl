# Discretization of the structure. It is used to solve the deformation of the plate.
# It contains also the coupling to the aerodynamic mesh
struct StructureDiscretization
    grid
    interpolation
    quadrature_bending
    quadrature_shear
    cellvalues_bending
    cellvalues_shear
    dh
    ch
    constraint_matrix
    constraint_values

    function StructureDiscretization(elements::NTuple{2,Int})
        all(>(0), elements) ||
            throw(ArgumentError("All structural element counts must be positive."))

        # x = chordwise, y = spanwise
        grid = generate_grid(
            Quadrilateral,
            elements,
            Vec((0.0, 0.0)),
            Vec((CHORD, SPAN)),
        )

        tolerance = 1.0e-10

        addfacetset!(grid, "WING_ROOT",
            x -> isapprox(
                x[2],
                0.0;
                atol = tolerance,
        ))

        addfacetset!(grid, "WING_TIP",
            x -> isapprox(
                x[2],
                SPAN;
                atol = tolerance,
        ))

        addfacetset!(grid, "LEADING_EDGE",
            x -> isapprox(
                x[1],
                0.0;
                atol = tolerance,
        ))

        addfacetset!(grid, "TRAILING_EDGE",
            x -> isapprox(
                x[1],
                CHORD;
                atol = tolerance,
        ))

        # Interpolation and quadrature
        interpolation = Lagrange{RefQuadrilateral, 1}()
        quadrature_bending = QuadratureRule{RefQuadrilateral}(2)
        quadrature_shear = QuadratureRule{RefQuadrilateral}(1)
        cellvalues_bending = CellValues(
            quadrature_bending,
            interpolation,
        )
        cellvalues_shear = CellValues(
            quadrature_shear,
            interpolation,
        )

        # Discrete approximation spaces for the structural unknowns:
        # w      = vertical displacement
        # theta  = rotation variable = (θ₁, θ₂)
        dh = DofHandler(grid)

        add!(dh, :w,  interpolation)
        add!(dh, :theta1, interpolation)
        add!(dh, :theta2, interpolation)

        close!(dh)

        # Constraints for essential boundary conditions.
        # Each condition should match one physical constraint from the derivation.
        # θ = w = 0 at the wing root => mounted on the wall
        ch = ConstraintHandler(dh)

        wing_root = getfacetset(grid, "WING_ROOT")

        add!(ch, Ferrite.Dirichlet(:w,  wing_root, (x, t) -> 0.0))
        add!(ch, Ferrite.Dirichlet(:theta1,  wing_root, (x, t) -> 0.0))
        add!(ch, Ferrite.Dirichlet(:theta2,  wing_root, (x, t) -> 0.0))

        close!(ch)
        update!(ch, 0.0)
        constraint_matrix, constraint_values =
            Ferrite.create_constraint_matrix(ch)

        return new(
            grid,
            interpolation,
            quadrature_bending,
            quadrature_shear,
            cellvalues_bending,
            cellvalues_shear,
            dh,
            ch,
            constraint_matrix,
            constraint_values,
        )

    end
end
