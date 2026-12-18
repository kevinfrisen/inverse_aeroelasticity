#--------------------------------------------------------------------------
# Here are functions defined for handling the wake
#--------------------------------------------------------------------------

# Get all nodes of the facet
function collect_facet_nodes(grid::Grid, facets)
    nodes = Set{Int}()

    for facet in facets
        cell_id, local_facet_id = facet
        facet_nodes =
            Ferrite.facets(getcells(grid, cell_id))[local_facet_id]

        union!(nodes, facet_nodes)
    end

    return nodes
end

# Translates nodes to global dof numbers
function node_to_dof(dh::DofHandler)
    grid = dh.grid
    node_to_dof = fill(0, getnnodes(grid))
    potential_range = dof_range(dh, :potential)

    for cell_id in 1:getncells(grid)
        cell_nodes = Ferrite.vertices(getcells(grid, cell_id))
        cell_dofs = celldofs(dh, cell_id)

        for (local_node, node) in enumerate(cell_nodes)
            node_to_dof[node] =
                cell_dofs[potential_range[local_node]]
        end
    end

    return node_to_dof
end

function facet_coordinate_key(grid, facet; tolerance=1.0e-9)
    cell_id, local_facet_id = facet
    nodes = Ferrite.facets(getcells(grid, cell_id))[local_facet_id]

    coordinates = [
        coordinate_key(grid, node; tolerance=tolerance)
        for node in nodes
    ]

    return Tuple(sort(coordinates))
end

# Returns a coordidnate key for a node, to identify its position
function coordinate_key(grid::Grid, node::Int; tolerance=1.0e-9)
    x = Ferrite.get_node_coordinate(grid, node)
    return ntuple(i -> round(Int, x[i] / tolerance), 3)
end


function coordinate_dict(grid::Grid, nodes; tolerance=1.0e-9)
    coordinates = Dict(
        coordinate_key(grid, node; tolerance) => node
        for node in nodes
    )
    length(nodes) == length(coordinates) || error(
        "Multiple nodes have the same coordinate key."
    )
    return coordinates
end

#--------------------------------------------------------------------------
# These functions identifies matching nodes phi_plus and phi_minus
#--------------------------------------------------------------------------

# Identifies the matching nodes at the trainling edge
function identify_trailing_edge(grid::Grid, dh::DofHandler,
    plate_plus_facet, plate_minus_facet,
    wake_plus_facet, wake_minus_facet)

    # Get the facet nodes
    plate_plus_nodes = collect_facet_nodes(grid, plate_plus_facet)
    plate_minus_nodes = collect_facet_nodes(grid, plate_minus_facet)
    wake_plus_nodes = collect_facet_nodes(grid, wake_plus_facet)
    wake_minus_nodes = collect_facet_nodes(grid, wake_minus_facet)

    # The trailing edge is the intersect of the wake and the plate
    edge_plus_nodes = intersect(plate_plus_nodes, wake_plus_nodes)
    edge_minus_nodes = intersect(plate_minus_nodes, wake_minus_nodes)

    length(edge_plus_nodes) == length(edge_minus_nodes) || error(
        "Plus and minus sides have different numbers of trailing-edge nodes."
    )

    matching_nodes = match_nodes(grid, dh, edge_plus_nodes, edge_minus_nodes)
    return matching_nodes

end

# Identifies the wake nodes
function identify_wake(grid::Grid, dh::DofHandler,
    wake_plus_facet, wake_minus_facet)

    # Get the facet nodes
    wake_plus_nodes = collect_facet_nodes(grid, wake_plus_facet)
    wake_minus_nodes = collect_facet_nodes(grid, wake_minus_facet)

    matching_nodes = match_nodes(grid, dh, wake_plus_nodes, wake_minus_nodes)
    return matching_nodes

end

# Returns the Vector of mathing nodes (node_plus, node_minus)
function match_nodes(grid::Grid, dh::DofHandler, plus_nodes, minus_nodes)
    # Build the mapping from nodes to there physical position is space
    minus_coords =  coordinate_dict(grid, minus_nodes)

    node_dofs = node_to_dof(dh)

    # Sorts the modes along the span of the plate
    sorted_plus_nodes = sort(
        collect(plus_nodes);
        by = node -> Ferrite.get_node_coordinate(grid, node)[2],
    )

    # Map the nodes of the plus to the minus side
    node_mapping = map(sorted_plus_nodes) do plus_node
        key = coordinate_key(grid, plus_node)

        minus_node = get(minus_coords, key) do
            error("No matching trailing edge node $plus_node found.")
        end

        return (
            plus_node  = plus_node,
            minus_node = minus_node,
            plus_dof   = node_dofs[plus_node],
            minus_dof  = node_dofs[minus_node],
        )
    end
    return node_mapping
end

# Identifies the kutta cells
function identify_kutta_cells(
    grid::Grid,
    trailing_edge,
)
    trailing_edge_nodes = Set{Int}()

    for pair in trailing_edge
        push!(
            trailing_edge_nodes,
            pair.plus_node,
            pair.minus_node,
        )
    end

    kutta_cells = Set{Int}()

    for cell_id in 1:getncells(grid)
        cell_nodes = Ferrite.vertices(getcells(grid, cell_id))

        number_of_te_nodes = count(
            node -> node in trailing_edge_nodes,
            cell_nodes,
        )

        # Two TE nodes form a TE edge
        number_of_te_nodes >= 2 &&
            push!(kutta_cells, cell_id)
    end

    isempty(kutta_cells) &&
        error("No Kutta cells found.")

    return kutta_cells
end


function match_wake_facets(
    grid,
    wake_plus_facets,
    wake_minus_facets;
    tolerance=1.0e-9,
)
    minus_facets = Dict(
        facet_coordinate_key(grid, facet; tolerance=tolerance) => facet
        for facet in wake_minus_facets
    )

    pairs = map(collect(wake_plus_facets)) do plus_facet
        key = facet_coordinate_key(
            grid,
            plus_facet;
            tolerance=tolerance,
        )

        minus_facet = get(minus_facets, key) do
            error("Keine passende Minus-Facette für $plus_facet")
        end

        return (
            plus  = plus_facet,
            minus = minus_facet,
        )
    end

    length(pairs) == length(wake_minus_facets) ||
        error("Unterschiedliche Anzahl von Plus- und Minus-Facetten")

    return pairs
end
