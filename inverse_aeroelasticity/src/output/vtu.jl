function write_aeroelasticity_vtu(
    disc::Aeroelasticity,
    posterior,
    state_solution,
    state_layout,
    phi_reference,
    structure_reference,
    time_values;
    compute_marginal_standard_deviation::Bool = true,
    write_output::Bool = true,
    output_directory::AbstractString = joinpath(
        _AEROELASTICITY_PACKAGE_ROOT, "results", "joint_space_time",
    ),
)
    aerodynamic = disc.aerodynamic
    structure = disc.structure
    C_aero = aerodynamic.constraint_matrix
    C_structure = structure.constraint_matrix
    n_unknowns, n_time_steps = size(state_solution)
    n_structure_dofs = ndofs(structure.dh)

    length(time_values) == n_time_steps || throw(DimensionMismatch(
        "Expected $n_time_steps time values, got $(length(time_values)).",
    ))

    potential_standard_deviation = nothing
    structure_standard_deviation = nothing
    structural_velocity_standard_deviation = nothing
    reduced_standard_deviation = nothing

    if compute_marginal_standard_deviation
        joint_standard_deviation = run_timed(
            "joint marginal standard deviation",
        ) do
            gmrf_standard_deviation(posterior)
        end
        reduced_standard_deviation = reshape(
            joint_standard_deviation,
            n_unknowns,
            n_time_steps,
        )
        potential_standard_deviation = Matrix{Float64}(
            undef,
            ndofs(aerodynamic.dh),
            n_time_steps,
        )
        structure_standard_deviation = Matrix{Float64}(
            undef,
            n_structure_dofs,
            n_time_steps,
        )
        structural_velocity_standard_deviation = Matrix{Float64}(
            undef,
            n_structure_dofs,
            n_time_steps,
        )

        for time_step in 1:n_time_steps
            reduced_at_time = @view(
                reduced_standard_deviation[:, time_step]
            )
            copyto!(
                @view(potential_standard_deviation[:, time_step]),
                expand_dirichlet_standard_deviation(
                    C_aero,
                    @view(reduced_at_time[state_layout.potential]),
                ),
            )
            copyto!(
                @view(structure_standard_deviation[:, time_step]),
                expand_dirichlet_standard_deviation(
                    C_structure,
                    @view(reduced_at_time[state_layout.displacement]),
                ),
            )
            copyto!(
                @view(
                    structural_velocity_standard_deviation[:, time_step]
                ),
                expand_dirichlet_standard_deviation(
                    C_structure,
                    @view(
                        reduced_at_time[state_layout.structural_velocity]
                    ),
                ),
            )
        end
    end

    write_output && mkpath(output_directory)
    maximum_displacement = 0.0

    for time_step in 1:n_time_steps
        state_at_time = @view state_solution[:, time_step]
        displacement_reduced =
            @view state_at_time[state_layout.displacement]

        structure_solution =
            structure_reference + C_structure * displacement_reduced
        maximum_displacement = max(
            maximum_displacement,
            maximum(abs, structure_solution),
        )

        write_output || continue

        potential_reduced = @view state_at_time[state_layout.potential]
        phi_solution = phi_reference + C_aero * potential_reduced
        velocity_solution = calculate_cell_velocity(
            phi_solution,
            aerodynamic.grid,
            aerodynamic.dh,
            aerodynamic.cellvalues,
        )

        step_label = lpad(string(time_step), 4, '0')
        potential_output_file = joinpath(
            output_directory,
            "full_potential_solution_$step_label",
        )
        structure_output_file = joinpath(
            output_directory,
            "plate_deformation_$step_label",
        )

        VTKGridFile(potential_output_file, aerodynamic.grid) do vtk
            write_solution(vtk, aerodynamic.dh, phi_solution)
            write_cell_data(vtk, velocity_solution, "velocity")
        end
        VTKGridFile(structure_output_file, structure.grid) do vtk
            write_solution(vtk, structure.dh, structure_solution)
        end

        if compute_marginal_standard_deviation
            potential_std_output_file = joinpath(
                output_directory,
                "full_potential_solution_std_$step_label",
            )
            structure_std_output_file = joinpath(
                output_directory,
                "plate_deformation_std_$step_label",
            )
            VTKGridFile(
                potential_std_output_file,
                aerodynamic.grid,
            ) do vtk
                write_solution(
                    vtk,
                    aerodynamic.dh,
                    @view(potential_standard_deviation[:, time_step]),
                )
            end
            VTKGridFile(
                structure_std_output_file,
                structure.grid,
            ) do vtk
                write_solution(
                    vtk,
                    structure.dh,
                    @view(structure_standard_deviation[:, time_step]),
                )
            end
            println(
                "Time step $time_step at t=$(time_values[time_step]): ",
                potential_output_file * ".vtu, ",
                structure_output_file * ".vtu, ",
                potential_std_output_file * ".vtu, ",
                structure_std_output_file * ".vtu",
            )
        else
            println(
                "Time step $time_step at t=$(time_values[time_step]): ",
                potential_output_file * ".vtu, ",
                structure_output_file * ".vtu",
            )
        end
    end

    return (
        standard_deviation = (
            potential = potential_standard_deviation,
            structure = structure_standard_deviation,
            structural_velocity =
                structural_velocity_standard_deviation,
            reduced = reduced_standard_deviation,
        ),
        maximum_displacement = maximum_displacement,
        output_directory = output_directory,
    )
end
