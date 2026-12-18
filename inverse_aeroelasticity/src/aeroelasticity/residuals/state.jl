function init_workspace_cache(
    state,
    disc::Aeroelasticity,
    parameters::FullPotentialParameters,
)
    aerodynamic = disc.aerodynamic
    structure = disc.structure
    n_aerodynamic_dofs = ndofs(aerodynamic.dh)
    n_structure_dofs = ndofs(structure.dh)

    return (
        potential = similar(state, n_aerodynamic_dofs),
        displacement = similar(state, n_structure_dofs),
        structural_velocity = similar(state, n_structure_dofs),
        external_force = similar(state, n_structure_dofs),
        structural_kinematic_residual = similar(
            state,
            n_structure_dofs,
        ),
        structural_kinematic_defect = similar(
            state,
            n_structure_dofs,
        ),
        structural_dynamic_residual = similar(
            state,
            n_structure_dofs,
        ),
        structural_velocity_increment = similar(
            state,
            n_structure_dofs,
        ),
        aerodynamic = (
            bulk = similar(state, n_aerodynamic_dofs),
        ),
        flow = allocate_cell_flow(
            state,
            aerodynamic,
            parameters,
        ),
    )
end

function expand_reduced_state!(
    workspace,
    state,
    state_layout,
    C_aero,
    C_structure,
    phi_reference,
    structure_reference,
)
    potential_reduced = @view state[state_layout.potential]
    displacement_reduced = @view state[state_layout.displacement]
    structural_velocity_reduced =
        @view state[state_layout.structural_velocity]

    mul!(workspace.potential, C_aero, potential_reduced)
    workspace.potential .+= phi_reference

    mul!(workspace.displacement, C_structure, displacement_reduced)
    workspace.displacement .+= structure_reference

    mul!(
        workspace.structural_velocity,
        C_structure,
        structural_velocity_reduced,
    )

    return nothing
end

function project_coupled_residual!(
    residual,
    coupled_residual,
    residual_layout,
    C_aero_transpose,
    C_structure_transpose,
)
    mul!(
        @view(residual[residual_layout.aerodynamic]),
        C_aero_transpose,
        coupled_residual.aerodynamic_bulk,
    )
    mul!(
        @view(residual[residual_layout.structure_kinematic]),
        C_structure_transpose,
        coupled_residual.structure_kinematic,
    )
    mul!(
        @view(residual[residual_layout.structure_dynamic]),
        C_structure_transpose,
        coupled_residual.structure_dynamic,
    )

    return residual
end


function init_aeroelastic_state(
    disc::Aeroelasticity,
    parameters::FullPotentialParameters,
    n_time_steps::Integer,
    time_step_size::Real,
)
    phi_reference = zeros(Float64, ndofs(disc.aerodynamic.dh))
    apply_analytical!(
        phi_reference,
        disc.aerodynamic.dh,
        :potential,
        x -> dot(parameters.v_inf, x),
    )
    apply!(phi_reference, disc.aerodynamic.ch)

    structure_reference = disc.structure.constraint_values
    displacement_zero = copy(structure_reference)
    structural_velocity_zero = zeros(
        Float64,
        ndofs(disc.structure.dh),
    )

    n_aerodynamic_free = size(
        disc.aerodynamic.constraint_matrix,
        2,
    )
    n_structure_free = size(
        disc.structure.constraint_matrix,
        2,
    )
    n_unknowns = n_aerodynamic_free + 2 * n_structure_free

    state_layout = (
        potential = 1:n_aerodynamic_free,
        displacement =
            (n_aerodynamic_free + 1):
            (n_aerodynamic_free + n_structure_free),
        structural_velocity =
            (n_aerodynamic_free + n_structure_free + 1):n_unknowns,
    )

    return (
        phi_reference = phi_reference,
        structure_reference = structure_reference,
        displacement_zero = displacement_zero,
        structural_velocity_zero = structural_velocity_zero,
        zero = zeros(Float64, n_unknowns),
        layout = state_layout,
        residual_layout = (
            aerodynamic = state_layout.potential,
            structure_kinematic = state_layout.displacement,
            structure_dynamic = state_layout.structural_velocity,
        ),
        time_values = collect(
            range(
                time_step_size;
                step = time_step_size,
                length = n_time_steps,
            ),
        ),
    )
end
