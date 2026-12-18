function _init_step_operator(
    disc::Aeroelasticity,
    parameters::FullPotentialParameters,
    state,
    matrices,
    time_step_size::Real,
    k_kutta::Real,
)
    # Every geometry object below is independent of E, nu, h and rho.
    aerodynamic_operator = residual_full_potential(
        disc.aerodynamic,
        parameters,
        state.phi_reference,
        time_step_size,
    )
    kutta_geometry = precompute_kutta_geometry(disc)
    interface_geometry = precompute_interface_geometry(disc)
    C_aero = disc.aerodynamic.constraint_matrix
    C_structure = disc.structure.constraint_matrix
    C_aero_transpose = transpose(C_aero)
    C_structure_transpose = transpose(C_structure)

    allocate_workspace = reduced_state ->
        init_workspace_cache(reduced_state, disc, parameters)
    step_residual! = function (
        residual,
        reduced_state,
        potential_previous,
        flow_previous,
        displacement_previous,
        structural_velocity_previous,
        workspace,
    )
        expand_reduced_state!(
            workspace,
            reduced_state,
            state.layout,
            C_aero,
            C_structure,
            state.phi_reference,
            state.structure_reference,
        )
        aerodynamic_operator(
            workspace.aerodynamic.bulk,
            workspace.potential,
            potential_previous,
            workspace.flow,
            flow_previous,
        )
        assemble_kutta_residual!(
            workspace.aerodynamic.bulk,
            workspace.displacement,
            workspace.flow,
            kutta_geometry,
            k_kutta,
        )
        assemble_plate_no_penetration!(
            workspace.aerodynamic.bulk,
            workspace.displacement,
            workspace.structural_velocity,
            workspace.flow,
            interface_geometry,
        )
        assemble_aerodynamic_force!(
            workspace.external_force,
            workspace.flow,
            parameters,
            interface_geometry,
        )
        assemble_structural_residual!(
            workspace.structural_kinematic_residual,
            workspace.structural_dynamic_residual,
            workspace.structural_kinematic_defect,
            workspace.structural_velocity_increment,
            workspace.displacement,
            displacement_previous,
            workspace.structural_velocity,
            structural_velocity_previous,
            matrices.stiffness,
            matrices.mass,
            workspace.external_force,
            time_step_size,
        )
        coupled = (
            aerodynamic_bulk = workspace.aerodynamic.bulk,
            structure_kinematic = workspace.structural_kinematic_residual,
            structure_dynamic = workspace.structural_dynamic_residual,
        )
        return project_coupled_residual!(
            residual,
            coupled,
            state.residual_layout,
            C_aero_transpose,
            C_structure_transpose,
        )
    end
    return (
        residual! = step_residual!,
        allocate_workspace = allocate_workspace,
        interface_geometry = interface_geometry,
    )
end
