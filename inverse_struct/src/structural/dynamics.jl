"""
Mutable state associated with an immutable `StructuralModel`.
"""
mutable struct StructuralState{T<:Real,TT<:Real}
    current::Vector{T}
    time::TT
    step::Int
end

function StructuralState(
    model::StructuralModel;
    displacement=nothing,
    velocity=nothing,
)
    T = eltype(model)
    n_dofs = spatial_dimension(model)
    current = zeros(T, state_dimension(model))

    if displacement !== nothing
        length(displacement) == n_dofs ||
            throw(DimensionMismatch(
                "Initial displacement must have length $n_dofs.",
            ))
        current[1:n_dofs] .= displacement
    end
    if velocity !== nothing
        length(velocity) == n_dofs ||
            throw(DimensionMismatch(
                "Initial velocity must have length $n_dofs.",
            ))
        current[(n_dofs + 1):(2 * n_dofs)] .= velocity
    end

    apply_state_constraints!(
        current,
        model.constrained_state_dofs,
    )
    return StructuralState(current, zero(model.Δt), 0)
end

function reset!(
    state::StructuralState,
    model::StructuralModel;
    displacement=nothing,
    velocity=nothing,
)
    fresh = StructuralState(
        model;
        displacement=displacement,
        velocity=velocity,
    )
    eltype(state.current) === eltype(fresh.current) ||
        throw(ArgumentError(
            "State and model scalar types must agree.",
        ))
    length(state.current) == length(fresh.current) ||
        throw(DimensionMismatch(
            "State and model dimensions must agree.",
        ))

    copyto!(state.current, fresh.current)
    state.time = fresh.time
    state.step = 0
    return state
end

function solve_time_step!(
    state::StructuralState,
    model::StructuralModel,
)
    length(state.current) == state_dimension(model) ||
        throw(DimensionMismatch(
            "State and model dimensions must agree.",
        ))

    displacement =
        displacement_view(state.current, model.plate)
    velocity =
        velocity_view(state.current, model.plate)
    next_time = state.time + model.Δt
    external_force = assemble_load(
        model.plate,
        model.load,
        next_time,
    )

    rhs = vcat(
        displacement,
        external_force + (model.M / model.Δt) * velocity,
    )
    apply_state_constraints!(
        rhs,
        model.constrained_state_dofs,
    )

    next_state = solve_linear_system(
        model.A_solver,
        model.A,
        rhs,
    )
    copyto!(state.current, next_state)
    state.time = next_time
    state.step += 1
    return state.current
end

function run_time_steps!(
    state::StructuralState,
    model::StructuralModel,
    n_steps::Integer,
)
    n_steps >= 1 ||
        throw(ArgumentError("n_steps must be at least one."))

    trajectory =
        Vector{Vector{eltype(state.current)}}(undef, n_steps)
    for step in 1:n_steps
        trajectory[step] =
            copy(solve_time_step!(state, model))
    end
    return trajectory
end

function solve_trajectory(
    model::StructuralModel,
    n_steps::Integer;
    displacement=nothing,
    velocity=nothing,
)
    state = StructuralState(
        model;
        displacement=displacement,
        velocity=velocity,
    )
    return run_time_steps!(state, model, n_steps)
end
