#--------------------------------------------------------------------------
# Reusable aeroelastic solver API (primary entry point)
#--------------------------------------------------------------------------
"""Reusable numeric and state buffers owned by one V1 solver instance."""
mutable struct AeroelasticSolverWorkspace
    state_solution
    residual_norms
    structural_w
    previous_potential
    previous_displacement
    previous_structural_velocity
    previous_flow
    previous_flow_valid
    closed::Bool
end

"""
Reusable V1 aeroelastic solver state for repeated material solves.

The fields deliberately remain an implementation detail. A solver instance is
mutable, is not task-safe, and must only be used by one solve at a time. For
outer parallelism, construct one solver per task/process.
"""
mutable struct AeroelasticSolver
    discretization
    flow_parameters
    state
    settings
    structural_assembly
    structural_matrices
    operator
    step_workspace_cache
    one_step_residual
    causal_likelihood
    causal_prior
    space_time_residual
    joint_likelihood
    joint_prior
    joint_workspace_metadata
    structural_observation
    workspace::AeroelasticSolverWorkspace
end

function _update_structural_matrices!(matrices, assembly, material::Material)
    # Preserve the exact floating-point operation order of the validated
    # original solver. The Gauss-Newton normal equations are ill-conditioned
    # enough to amplify even ~1e-18 relative differences from a global affine
    # K/M recombination into visible state changes. Matrix storage is reused;
    # only the small structural element integration is repeated per material
    # update.
    assemble_structural_stiffness!(
        matrices.stiffness,
        assembly.structure,
        material,
    )
    assemble_kinetic_energy_matrix!(
        matrices.mass,
        assembly.structure.dh,
        assembly.structure.cellvalues_bending,
        material,
    )
    return matrices
end
