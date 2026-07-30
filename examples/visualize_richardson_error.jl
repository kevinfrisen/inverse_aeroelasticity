using Plots
using Plots.PlotMeasures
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

function main()
# Problem definition: the second mesh has h/2 in both directions.
coarse_plate = PlateDiscretization(
    2.0,
    1.0;
    elements=(10, 5),
)
fine_plate = PlateDiscretization(
    2.0,
    1.0;
    elements=(20, 10),
)
material = Material(
    70.0e9, # Young's modulus [Pa]
    0.33,   # Poisson ratio
    0.035,  # plate thickness [m]
    2700.0, # mass density [kg/m^3]
)
dt = 0.01
n_steps = 10

coarse_model = StructuralModel(
    coarse_plate,
    material,
    dt;
    load=constant_pressure(-1000.0),
    solver_builder=build_direct_linear_solver,
)
fine_model = StructuralModel(
    fine_plate,
    material,
    dt;
    load=constant_pressure(-1000.0),
    solver_builder=build_direct_linear_solver,
)

# Solve the same dynamic system on both meshes.
coarse_trajectory = solve_trajectory(coarse_model, n_steps)
fine_trajectory = solve_trajectory(fine_model, n_steps)

# Estimate the error of the fine solution at every time step.
times = dt .* collect(1:n_steps)
error_w_rms = zeros(n_steps)
error_w_maximum = zeros(n_steps)
error_theta1_rms = zeros(n_steps)
error_theta2_rms = zeros(n_steps)
maximum_displacements = zeros(n_steps)

estimates = map(1:n_steps) do step
    coarse_displacement = displacement_view(
        coarse_trajectory[step],
        coarse_plate,
    )
    fine_displacement = displacement_view(
        fine_trajectory[step],
        fine_plate,
    )
    return richardson_error_estimate(
        coarse_plate,
        coarse_displacement,
        fine_plate,
        fine_displacement,
    )
end
error_scales = richardson_error_scales(estimates)

for step in 1:n_steps
    fine_displacement = displacement_view(
        fine_trajectory[step],
        fine_plate,
    )
    estimate = estimates[step]
    error_w_rms[step] = estimate.w.rms
    error_w_maximum[step] = estimate.w.maximum
    error_theta1_rms[step] = estimate.theta1.rms
    error_theta2_rms[step] = estimate.theta2.rms
    w_dofs = nodal_field_dofs(fine_plate.dh, :w)
    maximum_displacements[step] =
        maximum(abs, fine_displacement[w_dofs])

    @printf(
        "step %2d, time %.3f s: max|w| = %.6e m, estimated fine-grid RMS errors: w %.6e m, theta1 %.6e rad, theta2 %.6e rad\n",
        step,
        times[step],
        maximum_displacements[step],
        error_w_rms[step],
        error_theta1_rms[step],
        error_theta2_rms[step],
    )
end

@printf(
    "SPDE state scales from maximum Richardson RMS errors: w %.6e m, theta1 %.6e rad, theta2 %.6e rad\n",
    error_scales.w_scale,
    error_scales.theta1_scale,
    error_scales.theta2_scale,
)

# Put the final transverse displacement on the structured nodal grid. Use the
# known mesh indices instead of `unique` on floating-point coordinates.
w_dofs = nodal_field_dofs(fine_plate.dh, :w)
x_nodes = [node.x[1] for node in fine_plate.grid.nodes]
y_nodes = [node.x[2] for node in fine_plate.grid.nodes]
n_elements_x, n_elements_y = fine_plate.elements
x_values = collect(
    range(0.0, fine_plate.length; length=n_elements_x + 1),
)
y_values = collect(
    range(0.0, fine_plate.width; length=n_elements_y + 1),
)
w_final_nodes =
    displacement_view(last(fine_trajectory), fine_plate)[w_dofs]
w_final = zeros(length(y_values), length(x_values))

for node in eachindex(w_final_nodes)
    x_index = round(
        Int,
        x_nodes[node] / fine_plate.length * n_elements_x,
    ) + 1
    y_index = round(
        Int,
        y_nodes[node] / fine_plate.width * n_elements_y,
    ) + 1
    w_final[y_index, x_index] = w_final_nodes[node]
end

default(
    fontfamily="Computer Modern",
    titlefontsize=12,
    guidefontsize=10,
    tickfontsize=9,
    legendfontsize=9,
    linewidth=2,
)

w_final_mm = 1.0e3 .* w_final
maximum_displacements_mm = 1.0e3 .* maximum_displacements
error_w_rms_micrometre = 1.0e6 .* error_w_rms
error_w_maximum_micrometre = 1.0e6 .* error_w_maximum
error_theta1_microradian = 1.0e6 .* error_theta1_rms
error_theta2_microradian = 1.0e6 .* error_theta2_rms

deformation_plot = contourf(
    x_values,
    y_values,
    w_final_mm;
    levels=20,
    color=:viridis,
    colorbar_title="w [mm]",
    xlabel="x [m]",
    ylabel="y [m]",
    title="Final transverse displacement",
    aspect_ratio=:equal,
    xlims=(0.0, fine_plate.length),
    ylims=(0.0, fine_plate.width),
    widen=false,
)

displacement_plot = plot(
    times,
    maximum_displacements_mm;
    marker=:circle,
    xlabel="time [s]",
    ylabel="max |w| [mm]",
    title="Maximum transverse displacement",
    label=nothing,
    grid=true,
    ylims=(
        0.0,
        1.08 * maximum(maximum_displacements_mm),
    ),
)

error_plot = plot(
    times,
    error_w_rms_micrometre;
    xlabel="time [s]",
    ylabel="estimated error [μm]",
    title="Fine-grid error in w",
    label="RMS",
    grid=true,
    ylims=(
        0.0,
        1.08 * maximum(error_w_maximum_micrometre),
    ),
)
plot!(
    error_plot,
    times,
    error_w_maximum_micrometre;
    linestyle=:dash,
    label="maximum",
)

rotation_error_plot = plot(
    times,
    error_theta1_microradian;
    xlabel="time [s]",
    ylabel="estimated error [μrad]",
    title="Fine-grid rotation errors (RMS)",
    label="theta1",
    grid=true,
    ylims=(
        0.0,
        1.08 * maximum(
            max.(
                error_theta1_microradian,
                error_theta2_microradian,
            ),
        ),
    ),
)
plot!(
    rotation_error_plot,
    times,
    error_theta2_microradian;
    label="theta2",
)

figure = plot(
    deformation_plot,
    displacement_plot,
    rotation_error_plot,
    error_plot;
    layout=(2, 2),
    size=(1400, 950),
    margin=5mm,
    left_margin=10mm,
    bottom_margin=8mm,
    top_margin=6mm,
)

output_directory = normpath(
    joinpath(@__DIR__, "..", "results"),
)
mkpath(output_directory)
output_path = joinpath(
    output_directory,
    "structural_richardson_error.png",
)
savefig(figure, output_path)

println("Visualization written to: ", output_path)
return output_path
end

main()
