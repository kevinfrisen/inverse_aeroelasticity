"""
    extract_plate_pressure_jump(solver, result, time_step; cell_geometry=nothing)

Evaluate the unsteady aerodynamic pressure jump which loads the structural
plate at one time step of an aeroelastic solve.

The current and previous full potentials are reconstructed from the reduced
states in `result`.  Cell velocity, potential time derivative, and density are
then evaluated with [`calculate_cell_flow!`](@ref), i.e. with the same
backward difference and equation of state as the coupled residual.  On the
cracked aerodynamic mesh, `PLATE_PLUS` is adjacent to the fluid below the
plate and `PLATE_MINUS` to the fluid above it.  Consequently,

```
delta_p = p_lower - p_upper = p_plus - p_minus
```

has the same sign convention as [`assemble_aerodynamic_force!`](@ref): a
positive value acts in the positive structural `w` direction.

The return value contains two tables represented as named tuples of columns:

* `quadrature` has one row per coupling quadrature point.  Its `weight` is the
  exact surface-integration weight used by the structural load assembly.
* `facets` has one row per paired triangular plate facet.  `triangles` has
  size `(n_facets, 3, 2)` and stores the three `(x, y)` vertices of every
  triangle.  Because the aerodynamic potential is P1 on tetrahedra, the cell
  pressure and hence the pressure jump are constant on each paired facet.

`integrated_force_z` is the exact quadrature sum `sum(delta_p .* weight)`.
`delta_cp` and `integrated_force_coefficient` use the freestream dynamic
pressure `0.5 * rho_inf * |v_inf|^2`.  Passing a precomputed
`cell_geometry=precompute_fluid_cell_geometry(...)` avoids rebuilding the
cell geometry when several time steps from the same solver are extracted.

This function evaluates pressure at the returned joint/causal mean state.  It
does not compute the posterior expectation of the nonlinear pressure field.
"""
function extract_plate_pressure_jump(
    solver,
    result,
    time_step::Integer;
    cell_geometry = nothing,
)
    hasproperty(result, :states) || throw(ArgumentError(
        "result must provide a states matrix.",
    ))
    states = result.states
    states isa AbstractMatrix || throw(ArgumentError(
        "result.states must be a matrix with one column per time step.",
    ))
    1 <= time_step <= size(states, 2) || throw(BoundsError(
        axes(states, 2),
        time_step,
    ))

    disc = solver.discretization
    aerodynamic = disc.aerodynamic
    parameters = solver.flow_parameters
    state = solver.state
    layout = hasproperty(result, :state_layout) ?
        result.state_layout : state.layout
    potential_layout = layout.potential
    length(potential_layout) == size(
        aerodynamic.constraint_matrix,
        2,
    ) || throw(DimensionMismatch(
        "The result potential layout does not match the solver constraints.",
    ))

    potential = _expand_aerodynamic_potential(
        aerodynamic.constraint_matrix,
        state.phi_reference,
        @view(states[potential_layout, time_step]),
    )
    potential_previous = time_step == first(axes(states, 2)) ?
        copy(state.phi_reference) :
        _expand_aerodynamic_potential(
            aerodynamic.constraint_matrix,
            state.phi_reference,
            @view(states[potential_layout, time_step - 1]),
        )

    time_step_size = solver.settings.time_step_size
    isfinite(time_step_size) && time_step_size > 0 || throw(ArgumentError(
        "solver.settings.time_step_size must be finite and positive.",
    ))
    resolved_cell_geometry = isnothing(cell_geometry) ?
        precompute_fluid_cell_geometry(aerodynamic) : cell_geometry
    flow = allocate_cell_flow(potential, aerodynamic, parameters)
    calculate_cell_flow!(
        flow,
        potential,
        potential_previous,
        resolved_cell_geometry,
        time_step_size,
        parameters,
    )

    interface_geometry = solver.operator.interface_geometry
    coupling = disc.coupling
    facet_pairs = coupling.facet_pairs
    n_facets = length(facet_pairs)
    n_points = length(interface_geometry.pair_ids)
    n_facets > 0 || error("The aerodynamic plate contains no facet pairs.")
    n_points > 0 || error("The aerodynamic plate contains no quadrature points.")
    length(interface_geometry.force_weights) == n_points ||
        throw(DimensionMismatch("Interface pair IDs and weights differ in length."))
    length(coupling.quadrature_ids) == n_points ||
        throw(DimensionMismatch("Interface quadrature IDs have the wrong length."))

    dynamic_pressure =
        parameters.rho_inf * parameters.v_inf2 / 2
    isfinite(dynamic_pressure) && dynamic_pressure > 0 ||
        throw(ArgumentError(
            "The freestream dynamic pressure must be finite and positive " *
            "to compute delta_cp.",
        ))

    facet_data = _plate_facet_pressure_data(
        aerodynamic,
        coupling,
        interface_geometry,
        flow,
        parameters,
        dynamic_pressure,
    )
    quadrature_data = _plate_quadrature_pressure_data(
        aerodynamic,
        coupling,
        interface_geometry,
        facet_data,
    )

    integrated_force_z = sum(
        quadrature_data.delta_p .* quadrature_data.weight,
    )
    plate_area = sum(facet_data.area)
    isfinite(plate_area) && plate_area > 0 || error(
        "The integrated plate area must be finite and positive.",
    )
    integrated_force_coefficient =
        integrated_force_z / (dynamic_pressure * plate_area)

    time = hasproperty(result, :time_values) ? begin
        length(result.time_values) == size(states, 2) ||
            throw(DimensionMismatch(
                "result.time_values and result.states differ in length.",
            ))
        result.time_values[time_step]
    end : time_step * time_step_size

    return (
        time_step = Int(time_step),
        time = time,
        time_step_size = time_step_size,
        dynamic_pressure = dynamic_pressure,
        plate_area = plate_area,
        integrated_force_z = integrated_force_z,
        integrated_force_coefficient = integrated_force_coefficient,
        flow = flow,
        quadrature = quadrature_data,
        facets = facet_data,
    )
end

function _expand_aerodynamic_potential(
    constraint_matrix,
    phi_reference,
    potential_reduced,
)
    size(constraint_matrix, 1) == length(phi_reference) ||
        throw(DimensionMismatch(
            "The constraint matrix and reference potential differ in size.",
        ))
    size(constraint_matrix, 2) == length(potential_reduced) ||
        throw(DimensionMismatch(
            "The constraint matrix and reduced potential differ in size.",
        ))
    potential = constraint_matrix * potential_reduced
    potential .+= phi_reference
    return potential
end

function _plate_facet_pressure_data(
    aerodynamic,
    coupling,
    geometry,
    flow,
    parameters,
    dynamic_pressure,
)
    facet_pairs = coupling.facet_pairs
    n_facets = length(facet_pairs)
    pair_ids = collect(1:n_facets)
    plus_cell_id = Vector{Int}(undef, n_facets)
    minus_cell_id = Vector{Int}(undef, n_facets)
    vertex_node_ids = Matrix{Int}(undef, n_facets, 3)
    triangles = Array{Float64}(undef, n_facets, 3, 2)
    centroid_x = Vector{Float64}(undef, n_facets)
    centroid_y = Vector{Float64}(undef, n_facets)
    area = zeros(Float64, n_facets)
    p_lower = similar(flow.rho, n_facets)
    p_upper = similar(flow.rho, n_facets)
    delta_p = similar(flow.rho, n_facets)
    delta_cp = similar(flow.rho, n_facets)

    for point_id in eachindex(geometry.pair_ids)
        pair_id = geometry.pair_ids[point_id]
        1 <= pair_id <= n_facets || throw(BoundsError(pair_ids, pair_id))
        weight = geometry.force_weights[point_id]
        isfinite(weight) && weight > 0 || error(
            "Interface quadrature weight $point_id is not finite and positive.",
        )
        isapprox(weight, geometry.plus_weights[point_id]; rtol=1.0e-12) ||
            error("Structural and plus-side interface weights differ.")
        isapprox(weight, geometry.minus_weights[point_id]; rtol=1.0e-12) ||
            error("Paired plate facets have different quadrature weights.")
        area[pair_id] += weight
    end

    grid = aerodynamic.grid
    for (pair_id, pair) in pairs(facet_pairs)
        plus_cell_id[pair_id] = pair.plus[1]
        minus_cell_id[pair_id] = pair.minus[1]
        pressure_lower = pressure(flow.rho[pair.plus[1]], parameters)
        pressure_upper = pressure(flow.rho[pair.minus[1]], parameters)
        pressure_jump = pressure_lower - pressure_upper
        p_lower[pair_id] = pressure_lower
        p_upper[pair_id] = pressure_upper
        delta_p[pair_id] = pressure_jump
        delta_cp[pair_id] = pressure_jump / dynamic_pressure

        nodes = Ferrite.facets(
            getcells(grid, pair.plus[1]),
        )[pair.plus[2]]
        length(nodes) == 3 || error(
            "Plate facet $pair_id has $(length(nodes)) vertices; expected 3.",
        )
        coordinates = map(nodes) do node_id
            Ferrite.get_node_coordinate(grid, node_id)
        end
        for vertex_id in 1:3
            vertex_node_ids[pair_id, vertex_id] = nodes[vertex_id]
            triangles[pair_id, vertex_id, 1] = coordinates[vertex_id][1]
            triangles[pair_id, vertex_id, 2] = coordinates[vertex_id][2]
        end
        centroid_x[pair_id] = sum(point[1] for point in coordinates) / 3
        centroid_y[pair_id] = sum(point[2] for point in coordinates) / 3
        geometric_area = _triangle_area(coordinates...)
        isapprox(
            area[pair_id],
            geometric_area;
            rtol = 1.0e-10,
            atol = 1.0e-14,
        ) || error(
            "Quadrature and geometric area differ for plate facet $pair_id.",
        )
    end

    all(isfinite, p_lower) || error("Lower-surface pressure is not finite.")
    all(isfinite, p_upper) || error("Upper-surface pressure is not finite.")
    all(isfinite, delta_p) || error("Plate pressure jump is not finite.")

    return (
        pair_id = pair_ids,
        plus_cell_id = plus_cell_id,
        minus_cell_id = minus_cell_id,
        vertex_node_ids = vertex_node_ids,
        triangles = triangles,
        centroid_x = centroid_x,
        centroid_y = centroid_y,
        area = area,
        p_lower = p_lower,
        p_upper = p_upper,
        delta_p = delta_p,
        delta_cp = delta_cp,
        force_z = delta_p .* area,
    )
end

function _plate_quadrature_pressure_data(
    aerodynamic,
    coupling,
    geometry,
    facets,
)
    n_points = length(geometry.pair_ids)
    point_id = collect(1:n_points)
    pair_id = copy(geometry.pair_ids)
    quadrature_id = copy(coupling.quadrature_ids)
    plus_cell_id = copy(geometry.plus_cell_ids)
    minus_cell_id = copy(geometry.minus_cell_ids)
    x = Vector{Float64}(undef, n_points)
    y = Vector{Float64}(undef, n_points)
    z = Vector{Float64}(undef, n_points)
    weight = copy(geometry.force_weights)

    values = FacetValues(
        coupling.facet_quadrature_rule,
        aerodynamic.interpolation,
    )
    cache = FacetCache(aerodynamic.dh)
    last_pair_id = 0
    coordinates = nothing
    for index in eachindex(point_id)
        current_pair_id = pair_id[index]
        if current_pair_id != last_pair_id
            pair = coupling.facet_pairs[current_pair_id]
            Ferrite.reinit!(cache, pair.plus)
            Ferrite.reinit!(values, cache)
            coordinates = getcoordinates(cache)
            last_pair_id = current_pair_id
        end
        q_point = quadrature_id[index]
        1 <= q_point <= getnquadpoints(values) ||
            throw(BoundsError(1:getnquadpoints(values), q_point))
        point = spatial_coordinate(values, q_point, coordinates)
        x[index] = point[1]
        y[index] = point[2]
        z[index] = point[3]
    end

    return (
        point_id = point_id,
        pair_id = pair_id,
        quadrature_id = quadrature_id,
        plus_cell_id = plus_cell_id,
        minus_cell_id = minus_cell_id,
        x = x,
        y = y,
        z = z,
        weight = weight,
        p_lower = facets.p_lower[pair_id],
        p_upper = facets.p_upper[pair_id],
        delta_p = facets.delta_p[pair_id],
        delta_cp = facets.delta_cp[pair_id],
    )
end

function _triangle_area(a, b, c)
    ab1, ab2, ab3 = b[1] - a[1], b[2] - a[2], b[3] - a[3]
    ac1, ac2, ac3 = c[1] - a[1], c[2] - a[2], c[3] - a[3]
    cross1 = ab2 * ac3 - ab3 * ac2
    cross2 = ab3 * ac1 - ab1 * ac3
    cross3 = ab1 * ac2 - ab2 * ac1
    return sqrt(cross1^2 + cross2^2 + cross3^2) / 2
end
