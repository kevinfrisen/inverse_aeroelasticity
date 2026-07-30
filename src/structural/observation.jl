"""
    field_evaluation_matrix(plate, points; field=:w)

Build a sparse matrix that evaluates one scalar structural finite-element field
at arbitrary physical points. `points` has size `(n_points, 2)`, with one
`(x, y)` coordinate per row. Multiplication by a full displacement vector
returns the selected field at those points.
"""
function field_evaluation_matrix(
    plate::PlateDiscretization,
    points::AbstractMatrix;
    field::Symbol=:w,
)
    size(points, 2) == 2 ||
        throw(DimensionMismatch(
            "points must have size (n_points, 2).",
        ))
    size(points, 1) >= 1 ||
        throw(ArgumentError(
            "At least one observation point is required.",
        ))
    field in (:w, :theta1, :theta2) ||
        throw(ArgumentError(
            "Unknown structural field: $field.",
        ))
    all(isfinite, points) ||
        throw(ArgumentError(
            "Observation points must contain only finite coordinates.",
        ))

    evaluation_points = [
        Vec(Tuple(points[point_index, :]))
        for point_index in axes(points, 1)
    ]
    point_handler = PointEvalHandler(plate.grid, evaluation_points)
    cell_cache = CellCache(plate.dh)
    local_field_dofs = dof_range(plate.dh, field)
    n_basis_functions = getnbasefunctions(plate.interpolation)
    length(local_field_dofs) == n_basis_functions ||
        throw(DimensionMismatch(
            "Field and interpolation have incompatible dimensions.",
        ))

    rows = Int[]
    columns = Int[]
    values = Float64[]
    expected_nonzeros =
        length(evaluation_points) * n_basis_functions
    sizehint!(rows, expected_nonzeros)
    sizehint!(columns, expected_nonzeros)
    sizehint!(values, expected_nonzeros)

    for point_index in eachindex(point_handler.cells)
        Ferrite.reinit!(
            cell_cache,
            point_handler.cells[point_index],
        )
        global_field_dofs = celldofs(cell_cache)[local_field_dofs]
        local_coordinate = point_handler.local_coords[point_index]

        for basis_index in 1:n_basis_functions
            push!(rows, point_index)
            push!(
                columns,
                global_field_dofs[basis_index],
            )
            push!(
                values,
                Ferrite.reference_shape_value(
                    plate.interpolation,
                    local_coordinate,
                    basis_index,
                ),
            )
        end
    end

    return sparse(
        rows,
        columns,
        values,
        length(evaluation_points),
        ndofs(plate.dh),
    )
end

"""
    observation_matrix(trajectory, plate, points; field=:w)

Evaluate a full structural trajectory at fixed physical observation points.
Rows correspond to observation points and columns to time steps.
"""
function observation_matrix(
    trajectory::AbstractMatrix,
    plate::PlateDiscretization,
    points::AbstractMatrix;
    field::Symbol=:w,
)
    size(trajectory, 1) == ndofs(plate.dh) ||
        throw(DimensionMismatch(
            "The trajectory has $(size(trajectory, 1)) rows; " *
            "expected $(ndofs(plate.dh)) structural degrees of freedom.",
        ))
    operator = field_evaluation_matrix(
        plate,
        points;
        field=field,
    )
    return operator * trajectory
end
