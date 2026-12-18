struct InterfaceCoupling
    facet_pairs
    facet_quadrature_rule
    pair_ids::Vector{Int}
    quadrature_ids::Vector{Int}
    weights::Vector{Float64}
    structure_point_handler
    kutta_cell_ids::Vector{Int}
    kutta_quadrature_ids::Vector{Int}
    leading_edge_point_handler
    trailing_edge_point_handler
    chord_length::Float64
end

# Contains the whole aeroelastic discretization
struct Aeroelasticity
    aerodynamic::AerodynamicDiscretization
    structure::StructureDiscretization
    coupling::InterfaceCoupling

    function Aeroelasticity(
        grid::Grid,
        structure_elements::NTuple{2,Int},
        params::FullPotentialParameters,
    )
        aerodynamic = AerodynamicDiscretization(grid, params)
        structure = StructureDiscretization(structure_elements)
        coupling = InterfaceCoupling(aerodynamic, structure)

        return new(aerodynamic, structure, coupling)

    end
end

function InterfaceCoupling(
    aerodynamic,
    structure,
)
    facet_pairs = match_wake_facets(
        aerodynamic.grid,
        getfacetset(aerodynamic.grid, "PLATE_PLUS"),
        getfacetset(aerodynamic.grid, "PLATE_MINUS"),
    )

    # Keep this rule independent from the one-point wake quadrature.
    facet_quadrature_rule =
        FacetQuadratureRule{RefTetrahedron}(2)
    plus_values = FacetValues(
        facet_quadrature_rule,
        aerodynamic.interpolation,
    )
    plus_cache = FacetCache(aerodynamic.dh)

    structure_points = Vec{2,Float64}[]
    pair_ids = Int[]
    quadrature_ids = Int[]
    weights = Float64[]

    for (pair_id, pair) in pairs(facet_pairs)
        Ferrite.reinit!(plus_cache, pair.plus)
        Ferrite.reinit!(plus_values, plus_cache)
        coordinates = getcoordinates(plus_cache)

        for q_point in 1:getnquadpoints(plus_values)
            x_fluid = spatial_coordinate(
                plus_values,
                q_point,
                coordinates,
            )

            push!(
                structure_points,
                Vec((x_fluid[1], x_fluid[2])),
            )
            push!(pair_ids, pair_id)
            push!(quadrature_ids, q_point)
            push!(weights, getdetJdV(plus_values, q_point))
        end
    end

    structure_point_handler = PointEvalHandler(
        structure.grid,
        structure_points,
    )
    missing_points = findall(isnothing, structure_point_handler.cells)
    isempty(missing_points) ||
        error(
            "$(length(missing_points)) fluid interface quadrature points " *
            "were not found in the structural mesh.",
        )

    # Evaluate the chord direction at the spanwise position of every Kutta
    # quadrature point. Only the point locations are prepared here; w_LE and
    # w_TE are evaluated from the current structural state in the residual.
    structure_x_coordinates = [
        Ferrite.get_node_coordinate(structure.grid, node_id)[1]
        for node_id in 1:getnnodes(structure.grid)
    ]
    leading_edge_x, trailing_edge_x =
        extrema(structure_x_coordinates)
    chord_length = trailing_edge_x - leading_edge_x
    chord_length > 0 || error("The structural chord length must be positive.")

    kutta_values = CellValues(
        aerodynamic.quad_rule,
        aerodynamic.interpolation,
    )
    kutta_cache = CellCache(aerodynamic.dh)
    kutta_cell_ids = Int[]
    kutta_quadrature_ids = Int[]
    leading_edge_points = Vec{2,Float64}[]
    trailing_edge_points = Vec{2,Float64}[]

    for fluid_cell_id in sort!(collect(aerodynamic.kutta_cells))
        Ferrite.reinit!(kutta_cache, fluid_cell_id)
        Ferrite.reinit!(kutta_values, kutta_cache)
        coordinates = getcoordinates(kutta_cache)

        for q_point in 1:getnquadpoints(kutta_values)
            x_fluid = spatial_coordinate(
                kutta_values,
                q_point,
                coordinates,
            )
            span_coordinate = x_fluid[2]

            push!(kutta_cell_ids, fluid_cell_id)
            push!(kutta_quadrature_ids, q_point)
            push!(
                leading_edge_points,
                Vec((leading_edge_x, span_coordinate)),
            )
            push!(
                trailing_edge_points,
                Vec((trailing_edge_x, span_coordinate)),
            )
        end
    end

    leading_edge_point_handler = PointEvalHandler(
        structure.grid,
        leading_edge_points,
    )
    trailing_edge_point_handler = PointEvalHandler(
        structure.grid,
        trailing_edge_points,
    )

    missing_leading_edge_points = count(
        isnothing,
        leading_edge_point_handler.cells,
    )
    missing_trailing_edge_points = count(
        isnothing,
        trailing_edge_point_handler.cells,
    )
    missing_leading_edge_points == 0 ||
        error(
            "$missing_leading_edge_points Kutta leading-edge points " *
            "were not found in the structural mesh.",
        )
    missing_trailing_edge_points == 0 ||
        error(
            "$missing_trailing_edge_points Kutta trailing-edge points " *
            "were not found in the structural mesh.",
        )

    return InterfaceCoupling(
        facet_pairs,
        facet_quadrature_rule,
        pair_ids,
        quadrature_ids,
        weights,
        structure_point_handler,
        kutta_cell_ids,
        kutta_quadrature_ids,
        leading_edge_point_handler,
        trailing_edge_point_handler,
        chord_length,
    )
end
