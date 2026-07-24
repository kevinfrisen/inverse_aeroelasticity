function field_dof_indices(dh::DofHandler)
    n = ndofs(dh)
    is_w = falses(n)
    is_theta1 = falses(n)
    is_theta2 = falses(n)

    w_range = dof_range(dh, :w)
    theta1_range = dof_range(dh, :theta1)
    theta2_range = dof_range(dh, :theta2)

    for cell in CellIterator(dh)
        dofs = celldofs(cell)
        is_w[dofs[w_range]] .= true
        is_theta1[dofs[theta1_range]] .= true
        is_theta2[dofs[theta2_range]] .= true
    end

    return (
        findall(is_w),
        findall(is_theta1),
        findall(is_theta2),
    )
end

"""Map every mesh node to the global dof of a scalar nodal Q1 field."""
function nodal_field_dofs(dh::DofHandler, field::Symbol)
    grid = dh.grid
    dofs_by_node = zeros(Int, length(grid.nodes))
    local_range = dof_range(dh, field)

    for (cell_id, cell) in pairs(grid.cells)
        global_cell_dofs = celldofs(dh, cell_id)
        length(local_range) == length(cell.nodes) ||
            throw(ArgumentError(
                "$field is not a scalar nodal Q1 field.",
            ))

        for local_node in eachindex(cell.nodes)
            node_id = cell.nodes[local_node]
            dof =
                global_cell_dofs[local_range[local_node]]
            previous = dofs_by_node[node_id]
            (previous == 0 || previous == dof) ||
                error("Inconsistent dof mapping for field $field.")
            dofs_by_node[node_id] = dof
        end
    end

    all(!=(0), dofs_by_node) ||
        error("Could not associate every node with field $field.")
    return dofs_by_node
end

function restrict_field_to_free_dofs(
    full_field::AbstractVector,
    free_dofs::AbstractVector{<:Integer},
)
    all(index -> 1 <= index <= length(full_field), free_dofs) ||
        throw(BoundsError(full_field, free_dofs))
    return full_field[free_dofs]
end

function expand_free_dofs_to_field(
    free_field::AbstractVector,
    free_dofs::AbstractVector{<:Integer},
    n_dofs::Integer,
)
    n_dofs >= 0 ||
        throw(ArgumentError("n_dofs must be non-negative."))
    length(free_field) == length(free_dofs) ||
        throw(DimensionMismatch(
            "The free field has length $(length(free_field)); " *
            "expected $(length(free_dofs)).",
        ))
    all(index -> 1 <= index <= n_dofs, free_dofs) ||
        throw(BoundsError(1:n_dofs, free_dofs))

    full_field = zeros(eltype(free_field), n_dofs)
    full_field[free_dofs] .= free_field
    return full_field
end

function state_constrained_dofs(plate::PlateDiscretization)
    n_dofs = ndofs(plate.dh)
    return vcat(
        plate.ch.prescribed_dofs,
        n_dofs .+ plate.ch.prescribed_dofs,
    )
end

function displacement_view(
    state::AbstractVector,
    plate::PlateDiscretization,
)
    n_dofs = ndofs(plate.dh)
    length(state) == 2 * n_dofs ||
        throw(DimensionMismatch(
            "The state must contain displacement and velocity.",
        ))
    return view(state, 1:n_dofs)
end

function velocity_view(
    state::AbstractVector,
    plate::PlateDiscretization,
)
    n_dofs = ndofs(plate.dh)
    length(state) == 2 * n_dofs ||
        throw(DimensionMismatch(
            "The state must contain displacement and velocity.",
        ))
    return view(state, (n_dofs + 1):(2 * n_dofs))
end

function apply_state_constraints!(
    vector::AbstractVector,
    constrained_dofs::AbstractVector{<:Integer},
)
    vector[constrained_dofs] .= zero(eltype(vector))
    return vector
end
