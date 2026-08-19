"""
Finite-element geometry and discretization of a rectangular Mindlin plate.
The left boundary is clamped by default.
"""
struct PlateDiscretization{
    G,
    I,
    QS,
    QB,
    CVB,
    CVS,
    DH,
    CH,
}
    length::Float64
    width::Float64
    elements::Tuple{Int,Int}
    grid::G
    interpolation::I
    qr_shear::QS
    qr_bending::QB
    cellvalues_bending::CVB
    cellvalues_shear::CVS
    dh::DH
    ch::CH
end

function PlateDiscretization(
    length::Real,
    width::Real;
    elements::Tuple{Int,Int}=(40, 20),
    clamped_facetset::AbstractString="left",
)
    length > 0 ||
        throw(ArgumentError("Plate length must be positive."))
    width > 0 ||
        throw(ArgumentError("Plate width must be positive."))
    all(>(0), elements) ||
        throw(ArgumentError("All element counts must be positive."))

    plate_length = Float64(length)
    plate_width = Float64(width)
    grid = generate_grid(
        Quadrilateral,
        elements,
        Vec((0.0, 0.0)),
        Vec((plate_length, plate_width)),
    )

    interpolation = Lagrange{RefQuadrilateral,1}()
    qr_bending = QuadratureRule{RefQuadrilateral}(2)
    qr_shear = QuadratureRule{RefQuadrilateral}(1)
    cellvalues_bending =
        CellValues(qr_bending, interpolation)
    cellvalues_shear =
        CellValues(qr_shear, interpolation)

    dh = DofHandler(grid)
    add!(dh, :w, interpolation)
    add!(dh, :theta1, interpolation)
    add!(dh, :theta2, interpolation)
    close!(dh)

    ch = ConstraintHandler(dh)
    clamped_facets = getfacetset(grid, clamped_facetset)
    zero_boundary = (x, t) -> 0.0
    add!(ch, Ferrite.Dirichlet(:w, clamped_facets, zero_boundary))
    add!(
        ch,
        Ferrite.Dirichlet(
            :theta1,
            clamped_facets,
            zero_boundary,
        ),
    )
    add!(
        ch,
        Ferrite.Dirichlet(
            :theta2,
            clamped_facets,
            zero_boundary,
        ),
    )
    close!(ch)
    update!(ch, 0.0)

    return PlateDiscretization(
        plate_length,
        plate_width,
        elements,
        grid,
        interpolation,
        qr_shear,
        qr_bending,
        cellvalues_bending,
        cellvalues_shear,
        dh,
        ch,
    )
end
