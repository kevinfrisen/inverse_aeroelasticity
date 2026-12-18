function precompute_kutta_geometry(disc::Aeroelasticity)
    aerodynamic = disc.aerodynamic
    structure = disc.structure
    coupling = disc.coupling
    phi_range = dof_range(aerodynamic.dh, :potential)
    w_range = dof_range(structure.dh, :w)
    n_phi_dofs = length(phi_range)
    n_w_dofs = length(w_range)
    n_points = length(coupling.kutta_cell_ids)
    @assert getnbasefunctions(aerodynamic.cellvalues) == n_phi_dofs

    leading_edge_values = PointValues(structure.interpolation)
    trailing_edge_values = PointValues(structure.interpolation)
    fluid_cache = CellCache(aerodynamic.dh)

    first_cell_id = coupling.kutta_cell_ids[1]
    first_q_point = coupling.kutta_quadrature_ids[1]
    Ferrite.reinit!(fluid_cache, first_cell_id)
    Ferrite.reinit!(aerodynamic.cellvalues, fluid_cache)
    gradient_type = typeof(shape_gradient(
        aerodynamic.cellvalues,
        first_q_point,
        1,
    ))
    weight_type = typeof(getdetJdV(
        aerodynamic.cellvalues,
        first_q_point,
    ))

    leading_edge_dofs = Matrix{Int}(undef, n_w_dofs, n_points)
    trailing_edge_dofs = Matrix{Int}(undef, n_w_dofs, n_points)
    leading_edge_shapes = Matrix{Float64}(undef, n_w_dofs, n_points)
    trailing_edge_shapes = Matrix{Float64}(undef, n_w_dofs, n_points)
    fluid_dofs = Matrix{Int}(undef, n_phi_dofs, n_points)
    shape_gradients = Matrix{gradient_type}(undef, n_phi_dofs, n_points)
    integration_weights = Vector{weight_type}(undef, n_points)

    point_pairs = zip(
        PointIterator(coupling.leading_edge_point_handler),
        PointIterator(coupling.trailing_edge_point_handler),
    )

    for (point_id, (leading_edge_point, trailing_edge_point)) in
        enumerate(point_pairs)
        leading_edge_point === nothing &&
            error("Kutta leading-edge point $point_id was not found.")
        trailing_edge_point === nothing &&
            error("Kutta trailing-edge point $point_id was not found.")
        point_id <= n_points || error(
            "More structural Kutta points than aerodynamic quadrature points.",
        )

        Ferrite.reinit!(leading_edge_values, leading_edge_point)
        Ferrite.reinit!(trailing_edge_values, trailing_edge_point)

        leading_dofs = celldofs(
            structure.dh,
            cellid(leading_edge_point),
        )
        trailing_dofs = celldofs(
            structure.dh,
            cellid(trailing_edge_point),
        )
        for (basis_index, local_dof) in pairs(w_range)
            leading_edge_dofs[basis_index, point_id] =
                leading_dofs[local_dof]
            trailing_edge_dofs[basis_index, point_id] =
                trailing_dofs[local_dof]
            leading_edge_shapes[basis_index, point_id] =
                shape_value(leading_edge_values, 1, basis_index)
            trailing_edge_shapes[basis_index, point_id] =
                shape_value(trailing_edge_values, 1, basis_index)
        end

        fluid_cell_id = coupling.kutta_cell_ids[point_id]
        q_point = coupling.kutta_quadrature_ids[point_id]
        Ferrite.reinit!(fluid_cache, fluid_cell_id)
        Ferrite.reinit!(aerodynamic.cellvalues, fluid_cache)
        dofs = celldofs(fluid_cache)
        integration_weights[point_id] =
            getdetJdV(aerodynamic.cellvalues, q_point)

        for (basis_index, local_dof) in pairs(phi_range)
            fluid_dofs[basis_index, point_id] = dofs[local_dof]
            shape_gradients[basis_index, point_id] = shape_gradient(
                aerodynamic.cellvalues,
                q_point,
                basis_index,
            )
        end
    end

    return (
        leading_edge_dofs = leading_edge_dofs,
        trailing_edge_dofs = trailing_edge_dofs,
        leading_edge_shapes = leading_edge_shapes,
        trailing_edge_shapes = trailing_edge_shapes,
        fluid_dofs = fluid_dofs,
        fluid_cell_ids = copy(coupling.kutta_cell_ids),
        shape_gradients = shape_gradients,
        integration_weights = integration_weights,
        chord_length = coupling.chord_length,
    )
end

# Opposite facets can number their vertices differently. Structural values
# follow the plus side, so match the minus rule in physical coordinates.
function _plate_minus_permutation(
    plus_values, minus_values, plus_coords, minus_coords, pair_id,
)
    n = getnquadpoints(plus_values)
    getnquadpoints(minus_values) == n ||
        error("Quadrature counts differ on plate facet pair $pair_id.")
    minus_points = [spatial_coordinate(minus_values, q, minus_coords) for q in 1:n]
    permutation = Vector{Int}(undef, n)
    for q in 1:n
        x = spatial_coordinate(plus_values, q, plus_coords)
        matches = findall(y -> norm(x - y) <= 1.0e-9, minus_points)
        length(matches) == 1 || error(
            "Expected one minus point for quadrature point $q on plate facet pair $pair_id.",
        )
        permutation[q] = only(matches)
    end
    isperm(permutation) ||
        error("Plate facet pair $pair_id has a repeated minus quadrature point.")
    return permutation
end

function precompute_interface_geometry(disc::Aeroelasticity)
    aerodynamic = disc.aerodynamic
    structure = disc.structure
    coupling = disc.coupling
    potential_range = dof_range(aerodynamic.dh, :potential)
    w_range = dof_range(structure.dh, :w)
    n_potential_dofs = length(potential_range)
    n_w_dofs = length(w_range)
    n_points = length(coupling.pair_ids)

    plus_values = FacetValues(
        coupling.facet_quadrature_rule,
        aerodynamic.interpolation,
    )
    minus_values = FacetValues(
        coupling.facet_quadrature_rule,
        aerodynamic.interpolation,
    )
    plus_cache = FacetCache(aerodynamic.dh)
    minus_cache = FacetCache(aerodynamic.dh)
    structure_pointvalues = PointValues(structure.interpolation)

    structure_dofs = Matrix{Int}(undef, n_w_dofs, n_points)
    structure_shapes = Matrix{Float64}(undef, n_w_dofs, n_points)
    structure_shape_gradients =
        Matrix{Vec{2,Float64}}(undef, n_w_dofs, n_points)
    plus_dofs = Matrix{Int}(undef, n_potential_dofs, n_points)
    minus_dofs = Matrix{Int}(undef, n_potential_dofs, n_points)
    plus_shapes = Matrix{Float64}(undef, n_potential_dofs, n_points)
    minus_shapes = Matrix{Float64}(undef, n_potential_dofs, n_points)
    plus_weights = Vector{Float64}(undef, n_points)
    minus_weights = Vector{Float64}(undef, n_points)
    plus_cell_ids = Vector{Int}(undef, n_points)
    minus_cell_ids = Vector{Int}(undef, n_points)

    last_pair_id = 0
    current_plus_dofs = Int[]
    current_minus_dofs = Int[]
    minus_permutation = Int[]
    point_count = 0

    for (point_id, structure_point) in enumerate(
        PointIterator(coupling.structure_point_handler),
    )
        structure_point === nothing &&
            error("Structural coupling point $point_id was not found.")
        point_id <= n_points || error(
            "More structural coupling points than fluid quadrature points.",
        )
        point_count = point_id

        Ferrite.reinit!(structure_pointvalues, structure_point)
        current_structure_dofs = celldofs(
            structure.dh,
            cellid(structure_point),
        )
        for (basis_index, local_dof) in pairs(w_range)
            structure_dofs[basis_index, point_id] =
                current_structure_dofs[local_dof]
            structure_shapes[basis_index, point_id] =
                shape_value(structure_pointvalues, 1, basis_index)
            structure_shape_gradients[basis_index, point_id] =
                shape_gradient(structure_pointvalues, 1, basis_index)
        end

        pair_id = coupling.pair_ids[point_id]
        q_point = coupling.quadrature_ids[point_id]
        pair = coupling.facet_pairs[pair_id]

        if pair_id != last_pair_id
            Ferrite.reinit!(plus_cache, pair.plus)
            Ferrite.reinit!(minus_cache, pair.minus)
            Ferrite.reinit!(plus_values, plus_cache)
            Ferrite.reinit!(minus_values, minus_cache)
            minus_permutation = _plate_minus_permutation(
                plus_values, minus_values,
                getcoordinates(plus_cache), getcoordinates(minus_cache), pair_id,
            )
            current_plus_dofs = celldofs(plus_cache)
            current_minus_dofs = celldofs(minus_cache)
            last_pair_id = pair_id
        end

        minus_q = minus_permutation[q_point]
        plus_cell_ids[point_id] = pair.plus[1]
        minus_cell_ids[point_id] = pair.minus[1]
        plus_weights[point_id] = getdetJdV(plus_values, q_point)
        minus_weights[point_id] = getdetJdV(minus_values, minus_q)

        for (basis_index, local_dof) in pairs(potential_range)
            plus_dofs[basis_index, point_id] =
                current_plus_dofs[local_dof]
            minus_dofs[basis_index, point_id] =
                current_minus_dofs[local_dof]
            plus_shapes[basis_index, point_id] =
                shape_value(plus_values, q_point, basis_index)
            minus_shapes[basis_index, point_id] =
                shape_value(minus_values, minus_q, basis_index)
        end
    end

    point_count == n_points || error(
        "Expected $n_points coupling points, found $point_count.",
    )

    return (
        structure_dofs = structure_dofs,
        structure_shapes = structure_shapes,
        structure_shape_gradients = structure_shape_gradients,
        plus_dofs = plus_dofs,
        minus_dofs = minus_dofs,
        plus_shapes = plus_shapes,
        minus_shapes = minus_shapes,
        plus_weights = plus_weights,
        minus_weights = minus_weights,
        force_weights = copy(coupling.weights),
        pair_ids = copy(coupling.pair_ids),
        plus_cell_ids = plus_cell_ids,
        minus_cell_ids = minus_cell_ids,
    )
end
