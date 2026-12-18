# One trajectory per draw preserves correlations between cells, plate sides
# and time steps. Welford's update avoids storing a full field per draw.
function update_moments!(averages, sums, index, value, count)
    isfinite(value) || error("Non-finite posterior sample $count at index $index.")
    delta = value - averages[index]
    averages[index] += delta / count
    sums[index] += delta * (value - averages[index])
end

function update_flow!(fields, sums, jump, jump_sums, snapshot, parameters, t, count)
    flow = snapshot.flow
    for (c, u) in enumerate(flow.velocity)
        values = (u[1], u[2], u[3], norm(u), pressure(flow.rho[c], parameters))
        for k in eachindex(values)
            update_moments!(fields, sums, CartesianIndex(k, c, t), values[k], count)
        end
    end
    for (i, dp) in enumerate(snapshot.facets.delta_p)
        update_moments!(jump, jump_sums, CartesianIndex(i, t), dp, count)
    end
end

function flow_statistics(solver, result, H, samples, seed)
    aero = solver.discretization.aerodynamic
    geometry = IA.precompute_fluid_cell_geometry(aero)
    times = result.time_values
    cells = length(aero.grid.cells)
    pairs = solver.discretization.coupling.facet_pairs
    # Rows 1:3 are velocity components, 4 is speed, 5 is static pressure.
    fields = zeros(5, cells, length(times))
    sums = zero(fields)
    jump = zeros(length(pairs), length(times))
    jump_sums = zero(jump)
    vertical = H * solver.structural_observation.H_w
    velocity_dofs = result.state_layout.structural_velocity
    plate_velocity = zeros(size(H, 1), length(times))
    plate_sums = zero(plate_velocity)
    parameters = solver.flow_parameters
    rng = MersenneTwister(seed)
    for count in 1:samples
        states = reshape(rand(rng, result.posterior), size(result.states))
        v = vertical * view(states, velocity_dofs, :)
        for i in eachindex(v)
            update_moments!(plate_velocity, plate_sums, i, v[i], count)
        end
        for t in eachindex(times)
            snapshot = extract_plate_pressure_jump(solver, (; states), t; cell_geometry = geometry)
            update_flow!(fields, sums, jump, jump_sums, snapshot, parameters, t, count)
        end
    end

    # For linear velocities the solver mean is exact. Speed and pressure
    # are nonlinear, so retain their sample means.
    plate_velocity .= vertical * view(result.states, velocity_dofs, :)
    facets = nothing
    for t in eachindex(times)
        snapshot = extract_plate_pressure_jump(solver, result, t; cell_geometry = geometry)
        if t == firstindex(times)
            # Only geometry is shared across time. Pressure statistics are
            # computed from the sampled trajectories above.
            (; pair_id, centroid_x, centroid_y, area, plus_cell_id, minus_cell_id) = snapshot.facets
            facets = (; pair_id, centroid_x, centroid_y, area, plus_cell_id, minus_cell_id)
        end
        for (c, u) in enumerate(snapshot.flow.velocity), k in 1:3
            fields[k, c, t] = u[k]
        end
    end
    function sample_std(s)
        all(isfinite, s) || error("Non-finite posterior variance.")
        return sqrt.(s ./ (samples - 1))
    end
    return (; fields, fields_std = sample_std(sums), jump, jump_std = sample_std(jump_sums),
        plate_velocity, plate_velocity_std = sample_std(plate_sums), facets)
end
