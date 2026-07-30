# Mechanically moved from struct_bayesian_optim_case_1 GD.jl.
# Function bodies and signatures are unchanged.
function solve_struct_problem(
    struct_parameters,
    plate::PlateDiscretization,
    Δt::Real,
    n_steps::Integer,
)
    E, nu, h, rho = struct_parameters
    material = Material(E, nu, h, rho)
    model = StructuralModel(
        plate,
        material,
        Δt;
        load=constant_pressure(-1000.0),
        solver_builder=build_direct_linear_solver,
    )
    states = solve_trajectory(model, n_steps)
    n_displacement_dofs = ndofs(plate.dh)
    return reduce(
        hcat,
        [
            collect(view(state, 1:n_displacement_dofs))
            for state in states
        ],
    )
end

# Compute a deterministic reference on a finer inverse_struct mesh and
# evaluate it at the discretization nodes of the sample mesh.
function observed_reference_solution(
    reference_plate::PlateDiscretization,
    sample_plate::PlateDiscretization,
    dt::Real,
    n_steps::Integer,
)
    reference_trajectory = solve_struct_problem(
        REFERENCE_PARAMETERS,
        reference_plate,
        dt,
        n_steps,
    )
    operator = field_evaluation_matrix(
        reference_plate,
        observation_points(sample_plate);
        field=:w,
    )
    return operator * reference_trajectory
end

# ---------------------------------------------------------------------------   
# Defining the objective function for the optimization problem.
# ---------------------------------------------------------------------------   

