import Ferrite

@testset "Freestream and unsteady pressure" begin
    flow = FullPotentialParameters(10.0, 0.3, 340.29, 1.225, 1.4)
    rho = density(flow.v_inf, 0.0, flow)
    @test rho ≈ flow.rho_inf
    @test pressure(rho, flow) ≈ flow.rho_inf * flow.a_inf^2 / flow.gamma
    @test density(flow.v_inf, 2.5, flow) < rho
    @test mass_flux(normalize(flow.v_inf), flow) ≈ rho * 0.3 * flow.a_inf
end

@testset "Plate assembly" begin
    plate = StructureDiscretization((2, 4))
    material = Material(70e9, 0.33, 0.035, 2700.0)
    K = assemble_structural_stiffness(plate, material)
    M = assemble_kinetic_energy_matrix(plate.dh, plate.cellvalues_bending, material)
    w = field_dof_indices(plate.dh).w
    @test K ≈ transpose(K)
    @test M ≈ transpose(M)
    @test sum(M[w, w]) ≈ material.rho * material.h * SPAN * CHORD
    # A rigid translation of the unconstrained plate produces no internal force.
    @test norm(K[:, w] * ones(length(w))) ≤ 1e-12 * norm(K)
end

@testset "Coupled solve and pressure load" begin
    @test_throws ArgumentError init_aeroelastic_solver(n_time_steps = 0)
    solver = init_aeroelastic_solver(
        mesh_file = "wind_candidates_very_low.msh", structure_elements = (2, 4),
        n_time_steps = 1, time_step_size = 0.01, joint_ordering_cache_directory = nothing,
    )
    try
        # Reconstruct the physical points independently from the stored P1 shapes.
        aero = solver.discretization.aerodynamic
        geometry = solver.operator.interface_geometry
        xyz = zeros(3, Ferrite.ndofs(aero.dh))
        for (node, dof) in enumerate(IA.node_to_dof(aero.dh))
            xyz[:, dof] .= Ferrite.get_node_coordinate(aero.grid, node)
        end
        @test all(eachindex(geometry.pair_ids)) do i
            plus = xyz[:, geometry.plus_dofs[:, i]] * geometry.plus_shapes[:, i]
            minus = xyz[:, geometry.minus_dofs[:, i]] * geometry.minus_shapes[:, i]
            norm(plus - minus) <= 1.0e-10
        end

        material = (E = 70e9, nu = 0.33, h = 0.035, rho = 2700.0)
        result = solve_aeroelasticity!(solver, material; joint_max_iterations = 15)
        @test result.finite && result.joint_mean_converged
        @test result.time_values == [0.01]
        @test size(result.structural_w, 2) == 1
        @test maximum(abs, result.structural_w) > 0

        load = extract_plate_pressure_jump(solver, result, 1)
        faces = load.facets
        @test load.plate_area ≈ SPAN * CHORD
        @test faces.delta_p ≈ faces.p_lower - faces.p_upper
        @test load.integrated_force_z ≈ dot(faces.delta_p, faces.area)
    finally
        close_aeroelastic_solver!(solver)
    end
end
