# Mechanically moved from struct_bayesian_optim_case_2_refactored.jl.
# Function bodies and signatures are unchanged.
function build_structural_spde_model(
    struct_parameters,
    plate::PlateDiscretization,
    dt::Real;
    tau::Real=DEFAULT_MATERN_TAU,
    matern_range::Real=DEFAULT_MATERN_RANGE,
    smoothness::Integer=DEFAULT_MATERN_SMOOTHNESS,
)
    length(struct_parameters) == length(lowerBounds) ||
        throw(DimensionMismatch(
            "struct_parameters must match the parameter dimension.",
        ))
    E, nu, h, rho = struct_parameters
    material = Material(E, nu, h, rho)
    structural = StructuralModel(
        plate,
        material,
        dt;
        load=constant_pressure(-1000.0),
        solver_builder=build_direct_linear_solver,
    )
    return StructuralSPDEModel(
        structural;
        tau=tau,
        matern_range=matern_range,
        smoothness=smoothness,
    )
end

# Compute only the differentiable GMRF mean. This avoids the sparse Cholesky
# factorization needed for stochastic trajectory sampling.
function solve_struct_mean_problem(
    struct_parameters,
    plate::PlateDiscretization,
    dt::Real,
    n_steps::Integer,
)
    n_steps >= 1 || throw(ArgumentError("n_steps must be at least 1."))
    model = build_structural_spde_model(
        struct_parameters,
        plate,
        dt,
    )
    mean = solve_spde_mean(
        model,
        Int(n_steps),
    )

    return (
        mean=mean,
        model=model,
    )
end

function coarse_plate_for_richardson(
    plate::PlateDiscretization,
)
    all(iseven, plate.elements) ||
        throw(ArgumentError(
            "The fine Richardson plate must have an even " *
            "number of elements in each direction.",
        ))
    return PlateDiscretization(
        plate.length,
        plate.width;
        elements=plate.elements .÷ 2,
    )
end

function richardson_precision_scales(
    struct_parameters,
    fine_result,
    coarse_plate::PlateDiscretization,
    dt::Real,
    n_steps::Integer,
)
    fine_model = fine_result.model
    fine_plate = fine_model.structural.plate
    fine_plate.elements == 2 .* coarse_plate.elements ||
        throw(ArgumentError(
            "The BO plate must have twice as many elements " *
            "as the coarse Richardson plate.",
        ))

    E, nu, h, rho = struct_parameters
    coarse_structural = StructuralModel(
        coarse_plate,
        Material(E, nu, h, rho),
        dt;
        load=constant_pressure(-1000.0),
        solver_builder=build_direct_linear_solver,
    )
    coarse_states = solve_trajectory(
        coarse_structural,
        Int(n_steps),
    )
    coarse_displacements = hcat([
        displacement_view(state, coarse_plate)
        for state in coarse_states
    ]...)
    fine_displacements = mean_displacement_trajectory(
        fine_result.mean,
        fine_model,
    )

    estimates = map(1:Int(n_steps)) do step
        richardson_error_estimate(
            coarse_plate,
            view(coarse_displacements, :, step),
            fine_plate,
            view(fine_displacements, :, step),
        )
    end
    error_scales = richardson_error_scales(estimates)

    return (
        errors=error_scales,
        precision = (
            w      = inv(DEFAULT_MATERN_TAU * error_scales.w_scale^2),
            theta1 = inv(DEFAULT_MATERN_TAU * error_scales.theta1_scale^2),
            theta2 = inv(DEFAULT_MATERN_TAU * error_scales.theta2_scale^2),
        )
    )
end

# Construct the SPDE mean and precision root needed for trajectory samples.
function solve_struct_problem(
    struct_parameters,
    plate::PlateDiscretization,
    dt::Real,
    n_steps::Integer;
    precision_scales,
    initial_precision_scale::Real=DEFAULT_INITIAL_PRECISION_SCALE,
)
    n_steps >= 1 || throw(ArgumentError("n_steps must be at least 1."))
    initial_precision_scale > 0 || throw(ArgumentError(
        "initial_precision_scale must be positive.",
    ))
    all(
        scale -> isfinite(scale) && scale > 0,
        precision_scales,
    ) || throw(ArgumentError(
        "precision_scales must contain finite positive values.",
    ))

    model = build_structural_spde_model(
        struct_parameters,
        plate,
        dt,
    )
    initial_precision = initial_state_precision(
        model;
        scale=initial_precision_scale,
    )
    mean = solve_spde_mean(model, Int(n_steps))
    root = solve_spde_precision(
        model,
        Int(n_steps),
        initial_precision,
        precision_scales=precision_scales,
    )

    return (
        mean=mean,
        root=root,
        model=model,
        precision_scales=precision_scales,
    )
end

# Calculates the reference solution for the structural problem.
# It is a synthetic solution for a given set of parameters. 
function reference_solution(
    plate::PlateDiscretization,
    Δt::Real,
    n_steps::Integer,
)
    result = solve_struct_mean_problem(
        REFERENCE_PARAMETERS,
        plate,
        Δt,
        n_steps,
    )
    return mean_displacement_trajectory(
        result.mean,
        result.model,
    )
end

function observed_reference_solution(
    reference_plate::PlateDiscretization,
    candidate_plate::PlateDiscretization,
    Δt::Real,
    n_steps::Integer;
    field::Symbol=:w,
)
    reference_trajectory = reference_solution(
        reference_plate,
        Δt,
        n_steps,
    )
    reference_operator = field_evaluation_matrix(
        reference_plate,
        observation_points(candidate_plate);
        field=field,
    )
    return reference_operator * reference_trajectory
end

