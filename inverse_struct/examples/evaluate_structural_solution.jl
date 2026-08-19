using LinearAlgebra
using Plots
using Printf

include(
    joinpath(
        @__DIR__,
        "..",
        "src",
        "structural",
        "structural.jl",
    ),
)

plate = PlateDiscretization(
    2.0,
    1.0;
    elements=(6, 4),
)
material = Material(
    70.0e9, # Young's modulus [Pa]
    0.33,   # Poisson ratio
    0.035,  # plate thickness [m]
    2700.0, # mass density [kg/m³]
)

Δt = 0.01
n_steps = 10
model = StructuralModel(
    plate,
    material,
    Δt;
    load=constant_pressure(-1000.0),
    # Full-restart GMRES is robust for this moderately sized example.
    solver_builder=A -> build_linear_solver(
        A;
        relative_tolerance=1.0e-10,
        max_iterations=2000,
        restart=size(A, 1),
    ),
)
trajectory = solve_trajectory(model, n_steps)

# Map the scalar displacement field w from global dofs to mesh nodes.
w_dofs_by_node = nodal_field_dofs(plate.dh, :w)
x_nodes = [node.x[1] for node in plate.grid.nodes]
y_nodes = [node.x[2] for node in plate.grid.nodes]
x_values = sort(unique(x_nodes))
y_values = sort(unique(y_nodes))

function nodal_grid(displacement)
    w_nodes = displacement[w_dofs_by_node]
    grid = zeros(length(y_values), length(x_values))
    for node in eachindex(w_nodes)
        x_index = searchsortedfirst(x_values, x_nodes[node])
        y_index = searchsortedfirst(y_values, y_nodes[node])
        grid[y_index, x_index] = w_nodes[node]
    end
    return grid
end

maximum_displacement = [
    maximum(
        abs,
        displacement_view(state, plate)[w_dofs_by_node],
    )
    for state in trajectory
]
times = Δt .* collect(1:n_steps)

final_displacement =
    displacement_view(last(trajectory), plate)
w_final = nodal_grid(final_displacement)

surface_plot = surface(
    x_values,
    y_values,
    w_final;
    color=:viridis,
    colorbar_title="w [m]",
    xlabel="x [m]",
    ylabel="y [m]",
    zlabel="w [m]",
    title="Final plate deformation",
    camera=(35, 30),
)

history_plot = plot(
    times,
    maximum_displacement;
    marker=:circle,
    linewidth=2,
    xlabel="time [s]",
    ylabel="max |w| [m]",
    title="Displacement over time",
    label=nothing,
    grid=true,
)

figure = plot(
    surface_plot,
    history_plot;
    layout=(1, 2),
    size=(1200, 500),
)

output_directory = normpath(
    joinpath(@__DIR__, "..", "results"),
)
mkpath(output_directory)
output_path = joinpath(
    output_directory,
    "structural_solution.png",
)
savefig(figure, output_path)

@printf(
    "Maximum final displacement: %.6e m\n",
    maximum(abs, w_final),
)
println("Visualization written to: ", output_path)
