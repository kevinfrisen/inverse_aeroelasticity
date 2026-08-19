using Ferrite: VTKGridFile, write_solution
using LinearAlgebra
using Random
using SparseArrays

include(
    joinpath(
        @__DIR__,
        "..",
        "src",
        "spde",
        "spde.jl",
    ),
)

# With no command-line argument, write below the repository's ignored results
# directory. An explicit first argument overrides the output directory.
output_directory = if isempty(ARGS)
    normpath(
        joinpath(
            @__DIR__,
            "..",
            "results",
            "precision_scaling_vtk",
        ),
    )
else
    abspath(ARGS[1])
end
mkpath(output_directory)

# Simulation configuration
Δt = 0.01
n_steps = 10
load_pressure = -1000.0
matern_tau = 1.0e8
parameters = (70.0e9, 0.33, 0.035, 2700.0)
plate = PlateDiscretization(
    2.0,
    1.0;
    elements=(12,8),
)
material = Material(parameters...)
@time "Structure" structural = StructuralModel(
    plate,
    material,
    Δt;
    load=constant_pressure(load_pressure),
    solver_builder=A -> build_linear_solver(
        A;
        relative_tolerance=1.0e-10,
        max_iterations=2000,
        restart=size(A, 1),
    ),
)
@time "SPDE" spde = StructuralSPDEModel(
    structural;
    tau=matern_tau,
    matern_range=0.4,
    smoothness=1,
)

# Compute dimensionless space-time mean and precision root separately.
@time "Mean" mean_trajectory =
    solve_spde_mean(spde, n_steps)
fine_displacements =
    mean_displacement_trajectory(mean_trajectory, spde)

all(iseven, plate.elements) ||
    throw(ArgumentError(
        "Plate elements must be even for Richardson extrapolation.",
    ))
coarse_plate = PlateDiscretization(
    plate.length,
    plate.width;
    elements=plate.elements .÷ 2,
)
coarse_structural = StructuralModel(
    coarse_plate,
    material,
    Δt;
    load=constant_pressure(load_pressure),
    solver_builder=build_direct_linear_solver,
)
@time "Richardson trajectory" coarse_states =
    solve_trajectory(coarse_structural, n_steps)
coarse_displacements = hcat([
    displacement_view(state, coarse_plate)
    for state in coarse_states
]...)
richardson_estimates = map(1:n_steps) do step
    richardson_error_estimate(
        coarse_plate,
        view(coarse_displacements, :, step),
        plate,
        view(fine_displacements, :, step),
    )
end
richardson_errors =
    richardson_error_scales(richardson_estimates)
precision_scales = (
    w=inv(matern_tau * richardson_errors.w_scale^2),
    theta1=inv(
        matern_tau * richardson_errors.theta1_scale^2,
    ),
    theta2=inv(
        matern_tau * richardson_errors.theta2_scale^2,
    ),
)

@time "Precision" precision_root = solve_spde_precision(
    spde,
    n_steps;
    precision_scales=precision_scales,
)
block_size = spatial_state_dimension(spde)
n_free = length(structural.free_dofs)
n_full = spatial_dimension(structural)

# Estimate dimensionless marginal standard deviations without forming a dense
# covariance matrix. A fixed seed makes the visualization reproducible.
@time "Standard deviation" joint_std = marginal_std_from_square_root(
    precision_root,
    block_size,
    n_steps;
    samples=500,
    batch_size=32,
    rng=MersenneTwister(1234),
)

mean_paths = String[]
std_paths = String[]
for step in 1:n_steps
    offset = (step - 1) * block_size
    displacement_range =
        (offset + 1):(offset + n_free)

    mean_displacement = expand_free_dofs_to_field(
        spde.scaling.displacement .*
        view(mean_trajectory, displacement_range),
        structural.free_dofs,
        n_full,
    )
    std_displacement = expand_free_dofs_to_field(
        spde.scaling.displacement .*
        view(joint_std, displacement_range),
        structural.free_dofs,
        n_full,
    )

    mean_prefix = joinpath(
        output_directory,
        "dynamic_mindlin_plate_mean_$step",
    )
    std_prefix = joinpath(
        output_directory,
        "dynamic_mindlin_plate_std_$step",
    )

    VTKGridFile(mean_prefix, plate.grid) do vtk
        write_solution(vtk, plate.dh, mean_displacement)
    end
    VTKGridFile(std_prefix, plate.grid) do vtk
        write_solution(vtk, plate.dh, std_displacement)
    end

    push!(mean_paths, mean_prefix * ".vtu")
    push!(std_paths, std_prefix * ".vtu")
end

println("Wrote $(length(mean_paths)) mean and $(length(std_paths)) std files.")
println("Output directory: ", output_directory)
println("Maximum Richardson errors: ", richardson_errors)
println("Fieldwise precision scales: ", precision_scales)
println(
    "Open viz/dynamic_struct_viz.ipynb and run all cells to inspect them.",
)
