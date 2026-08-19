# Physical coordinates of all nodes in the lower-resolution sample mesh.
function observation_points(
    plate::PlateDiscretization,
)
    points = Matrix{Float64}(
        undef,
        length(plate.grid.nodes),
        2,
    )
    for (node_index, node) in pairs(plate.grid.nodes)
        points[node_index, 1] = node.x[1]
        points[node_index, 2] = node.x[2]
    end
    return points
end
