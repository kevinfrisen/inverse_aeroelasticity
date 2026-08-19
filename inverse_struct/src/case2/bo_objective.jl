# Mechanically moved from struct_bayesian_optim_case_2_refactored.jl.
# Function bodies and signatures are unchanged.
function trajectory_distance(
    trajectory::AbstractMatrix,
    reference_observations::AbstractMatrix,
    observation_dofs::AbstractVector{<:Integer},
)
    # Measure the structure at the nodes
    observations = view(
        trajectory,
        observation_dofs,
        :,
    )

    return trajectory_distance(
        observations,
        reference_observations,
    )
end

# Calculates the distance of the reference to the n samples of the SPDE(x)
function sampled_distance(
    x::AbstractVector,
    u_ref,
    plate::PlateDiscretization,
    dt::Real,
    n_steps::Integer;
    innovations::AbstractArray{<:Real,3},
    observation_dofs::AbstractVector{<:Integer},
    precision_scales,
)
    size(innovations, 2) == n_steps ||
        throw(DimensionMismatch(
            "The innovations must contain one column per time step.",
        ))
    size(innovations, 3) >= 1 ||
        throw(ArgumentError(
            "The innovations must contain at least one sample.",
        ))

    x_phy = unscale(x)
    spde = solve_struct_problem(
        x_phy,
        plate,
        dt,
        n_steps;
        precision_scales=precision_scales,
    )

    # Sample the trajectory from the SPDE
    trajectories = sample_displacement_trajectory(
        spde.mean,
        spde.root,
        spde.model,
        innovations,
    )

    return [
        trajectory_distance(
            view(trajectories, :, :, sample_index),
            u_ref,
            observation_dofs,
        )
        for sample_index in axes(trajectories, 3)
    ]
end


function distance_gradients(
    x::AbstractVector,
    distance_function,
    n_samples::Integer,
)
    #Intialize the differential operator
    result = ForwardDiff.DiffResults.JacobianResult(
        zeros(Float64, n_samples),
        x,
    )
    # Compute the distance and its gradients
    ForwardDiff.jacobian!(result, distance_function, x,)

    return (
        distances=collect(ForwardDiff.DiffResults.value(result)),
        gradients=permutedims(
            Matrix(ForwardDiff.DiffResults.jacobian(result)),
        )
    )
end

function real_obj(
    x,
    u_ref,
    plate::PlateDiscretization,
    Δt::Real,
    n_steps::Integer,
)
    result = solve_struct_mean_problem(x, plate, Δt, n_steps)
    solution_mean = mean_displacement_trajectory(
        result.mean,
        result.model,
    )
    return trajectory_distance(
        solution_mean,
        u_ref,
        nodal_field_dofs(plate.dh, :w),
    )
end

function define_objective(
    u_ref,
    plate::PlateDiscretization,
    Δt::Real,
    n_steps::Integer,
    n_samples::Integer,
    observation_dofs::AbstractVector{<:Integer},
    block_size,
    precision_scales,
    rng::AbstractRNG,
)

    # Define a function that only needs parameters in unit space [0, 1]ᵈ.
    function objective(x)
        # Draw a fresh batch for every objective evaluation. The same batch is
        # then reused for all ForwardDiff chunks of this Jacobian evaluation.
        innovations = randn(
            rng,
            block_size,
            n_steps,
            n_samples,
        )
        dist_func = xᵢ -> sampled_distance(
            xᵢ,
            u_ref,
            plate,
            Δt,
            n_steps;
            innovations,
            observation_dofs,
            precision_scales,
        )
        samples = distance_gradients(x, dist_func, n_samples)

        distance_values = samples.distances
        gradients = samples.gradients

        return (
            value=first(distance_values),
            value_variance=var(distance_values),
            gradient=collect(view(gradients, :, 1)),
            gradient_variance=vec(var(gradients; dims=2)),
        )
    end
    return objective
end

