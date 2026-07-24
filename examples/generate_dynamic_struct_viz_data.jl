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

# With no command-line argument, write exactly where
# viz/dynamic_struct_viz.ipynb expects the VTU files.
output_directory = if isempty(ARGS)
    normpath(
        joinpath(
            @__DIR__,
            "..",
            "..",
            "Masterthesis",
            "results",
        ),
    )
else
    abspath(ARGS[1])
end
mkpath(output_directory)

# Simulation configuration
Δt = 0.01
n_steps = 20
plate = PlateDiscretization(
    2.0,
    1.0;
    elements=(12,8),
)
material = Material(
    70.0e9,
    0.33,
    0.035,
    2700.0,
)
@time "Structure" structural = StructuralModel(
    plate,
    material,
    Δt;
    load=constant_pressure(-1000.0),
    solver_builder=A -> build_linear_solver(
        A;
        relative_tolerance=1.0e-10,
        max_iterations=2000,
        restart=size(A, 1),
    ),
)
@time "SPDE" spde = StructuralSPDEModel(
    structural;
    tau=1.0e6,
    matern_range=0.4,
    smoothness=1,
)

# Compute dimensionless space-time mean and precision root separately.
@time "Mean" mean_trajectory =
    solve_spde_mean(spde, n_steps)
@time "Precision" precision_root = solve_spde_precision(spde, n_steps)
block_size = spatial_state_dimension(spde)
n_free = length(structural.free_dofs)
n_full = spatial_dimension(structural)

# Estimate dimensionless marginal standard deviations without forming a dense
# covariance matrix. A fixed seed makes the visualization reproducible.
@time "Standard deviation" joint_std = marginal_std_from_square_root(
    precision_root,
    block_size,
    n_steps;
    samples=200,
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
println(
    "Open viz/dynamic_struct_viz.ipynb and run all cells to inspect them.",
)
