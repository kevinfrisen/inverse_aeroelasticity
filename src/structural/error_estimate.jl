"""
    richardson_error_estimate(
        coarse_plate,
        coarse_displacement,
        fine_plate,
        fine_displacement;
        convergence_order=2,
        quadrature_order=2,
    )

Estimate the spatial error of the finer FEM solution with Richardson
extrapolation. The fine mesh must contain twice as many elements as the coarse
mesh in each coordinate direction.

For every field, the returned named tuple contains an area-normalized `rms`
error and a quadrature-point `maximum` error. Consequently, the errors for `w`
have unit metres and the errors for `theta1` and `theta2` have unit radians.

The estimate assumes asymptotic convergence of order `convergence_order`:

```
error(fine) ≈ norm(fine - coarse) / (2^convergence_order - 1).
```
"""
function richardson_error_estimate(
    coarse_plate::PlateDiscretization,
    coarse_displacement::AbstractVector,
    fine_plate::PlateDiscretization,
    fine_displacement::AbstractVector;
    convergence_order::Real=2,
    quadrature_order::Integer=2,
)
    length(coarse_displacement) == ndofs(coarse_plate.dh) ||
        throw(DimensionMismatch(
            "coarse_displacement has length " *
            "$(length(coarse_displacement)); expected " *
            "$(ndofs(coarse_plate.dh)).",
        ))
    length(fine_displacement) == ndofs(fine_plate.dh) ||
        throw(DimensionMismatch(
            "fine_displacement has length " *
            "$(length(fine_displacement)); expected " *
            "$(ndofs(fine_plate.dh)).",
        ))
    convergence_order > 0 ||
        throw(ArgumentError(
            "convergence_order must be positive.",
        ))
    quadrature_order >= 1 ||
        throw(ArgumentError(
            "quadrature_order must be positive.",
        ))
    isapprox(coarse_plate.length, fine_plate.length) &&
        isapprox(coarse_plate.width, fine_plate.width) ||
        throw(ArgumentError(
            "Coarse and fine plate must have the same dimensions.",
        ))
    fine_plate.elements ==
        2 .* coarse_plate.elements ||
        throw(ArgumentError(
            "The fine mesh must have twice as many elements " *
            "as the coarse mesh in each direction.",
        ))

    points, measures, fine_values =
        _fine_field_quadrature_values(
            fine_plate,
            fine_displacement,
            quadrature_order,
        )
    area = sum(measures)
    factor = inv(2^convergence_order - 1)

    estimates = map((:w, :theta1, :theta2)) do field
        coarse_values =
            field_evaluation_matrix(
                coarse_plate,
                points;
                field=field,
            ) * coarse_displacement
        difference = fine_values[field] - coarse_values

        return (
            rms=factor * sqrt(
                sum(measures .* abs2.(difference)) / area,
            ),
            maximum=factor * maximum(abs, difference),
        )
    end

    return (
        w=estimates[1],
        theta1=estimates[2],
        theta2=estimates[3],
    )
end

"""
    richardson_error_scales(
        estimates;
        minimum_scale=eps(Float64),
    )

Return the largest Richardson RMS error over all supplied time steps for each
structural field. The returned named tuple can be passed as keyword arguments
to `StructuralSPDEModel`:

```
scales = richardson_error_scales(estimates)
spde_model = StructuralSPDEModel(structural_model; ..., scales...)
```

`minimum_scale` prevents an exactly zero error from producing an invalid state
scale.
"""
function richardson_error_scales(
    estimates;
    minimum_scale::Real=eps(Float64),
)
    isempty(estimates) &&
        throw(ArgumentError(
            "At least one Richardson estimate is required.",
        ))
    isfinite(minimum_scale) && minimum_scale > 0 ||
        throw(ArgumentError(
            "minimum_scale must be finite and positive.",
        ))

    function maximum_rms(field)
        values = (
            estimate[field].rms
            for estimate in estimates
        )
        scale = maximum(values)
        isfinite(scale) && scale >= 0 ||
            throw(ArgumentError(
                "Richardson RMS errors must be finite and non-negative.",
            ))
        return max(scale, minimum_scale)
    end

    return (
        w_scale=maximum_rms(:w),
        theta1_scale=maximum_rms(:theta1),
        theta2_scale=maximum_rms(:theta2),
    )
end

function _fine_field_quadrature_values(
    plate::PlateDiscretization,
    displacement::AbstractVector,
    quadrature_order::Integer,
)
    cellvalues = CellValues(
        QuadratureRule{RefQuadrilateral}(quadrature_order),
        plate.interpolation,
    )
    field_ranges = (
        w=dof_range(plate.dh, :w),
        theta1=dof_range(plate.dh, :theta1),
        theta2=dof_range(plate.dh, :theta2),
    )
    n_points =
        length(plate.grid.cells) *
        getnquadpoints(cellvalues)
    points = Matrix{Float64}(undef, n_points, 2)
    T = eltype(displacement)
    measures = Vector{Float64}(undef, n_points)
    fine_values = (
        w=Vector{T}(undef, n_points),
        theta1=Vector{T}(undef, n_points),
        theta2=Vector{T}(undef, n_points),
    )

    point_index = 0
    for cell in CellIterator(plate.dh)
        Ferrite.reinit!(cellvalues, cell)
        coordinates = getcoordinates(cell)
        cell_displacement = displacement[celldofs(cell)]

        for qp in 1:getnquadpoints(cellvalues)
            point_index += 1
            position =
                spatial_coordinate(cellvalues, qp, coordinates)
            points[point_index, 1] = position[1]
            points[point_index, 2] = position[2]
            measures[point_index] = getdetJdV(cellvalues, qp)

            for field in (:w, :theta1, :theta2)
                fine_values[field][point_index] =
                    function_value(
                        cellvalues,
                        qp,
                        cell_displacement,
                        field_ranges[field],
                    )
            end
        end
    end

    return points, measures, fine_values
end
