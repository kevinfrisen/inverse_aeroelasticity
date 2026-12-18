module InverseAeroelasticity

using Ferrite
using FerriteGmsh
import Gmsh
import LibGEOS
using GaussianMarkovRandomFields
using CliqueTrees
import Metis

import DifferentiationInterface as DI
using SparseArrays
using SparseMatrixColorings
import ForwardDiff  # Load the backend for state Jacobians and acquisition gradients.
using PreallocationTools: GeneralLazyBufferCache
using LinearAlgebra
using Serialization
import SHA

const _AEROELASTICITY_PACKAGE_ROOT = dirname(@__DIR__)

# Fluid, plate and interface discretizations.
include("aerodynamic/parameters.jl")
include("structural/material.jl")
include("aerodynamic/wake.jl")
include("aerodynamic/discretization.jl")
include("structural/discretization.jl")
include("aeroelasticity/coupling/discretization.jl")
include("aerodynamic/flow.jl")
include("aeroelasticity/residuals/state.jl")
include("aerodynamic/geometry.jl")
include("aeroelasticity/coupling/quadrature.jl")
include("aerodynamic/assembly.jl")
include("structural/assembly.jl")
include("aeroelasticity/coupling/pressure_load.jl")
include("aeroelasticity/coupling/no_penetration.jl")
include("aerodynamic/residual.jl")

# Coupled time-step and space-time residuals.
include("aeroelasticity/residuals/time_step.jl")
include("aeroelasticity/residuals/space_time.jl")
include("aeroelasticity/residuals/jacobian_sparsity.jl")

# Joint SPDE/GMRF representation.
include("spde/sparsity.jl")
include("spde/workspace.jl")
include("spde/residual_weights.jl")
include("spde/likelihood.jl")
include("spde/prior.jl")
include("spde/posterior.jl")

# Reusable forward solver.
include("aeroelasticity/solver/types.jl")
include("aeroelasticity/solver/timing.jl")
include("aeroelasticity/solver/initial_guess.jl")
include("aeroelasticity/solver/convergence.jl")
include("spde/gaussian_approximation.jl")
include("aeroelasticity/solver/joint_workspace.jl")
include("aeroelasticity/solver/setup.jl")
include("aeroelasticity/solver/causal.jl")
include("aeroelasticity/solver/joint.jl")
include("spde/sampling.jl")

# Physical observations, VTU output and standalone diagnostics.
include("output/plate_displacement.jl")
include("output/plate_pressure.jl")
include("output/vtu.jl")
include("output/diagnostic_run.jl")

"""Deterministic coupled inverse aeroelasticity (BO Case 1)."""
module BayesianOptimizationCase1
include("../inverse_aeroelasticity_case_1.jl")
end

"""Stochastic coupled SPDE inverse aeroelasticity (BO Case 2)."""
module BayesianOptimizationCase2
include("../inverse_aeroelasticity_case_2.jl")
end

include("random_search/RandomSearch.jl")

export SPAN, CHORD, DEFAULT_MATERN_PRIOR_PARAMETERS
export DEFAULT_JOINT_RESIDUAL_SIGMAS
export FullPotentialParameters, Material
export AerodynamicDiscretization, StructureDiscretization
export InterfaceCoupling, Aeroelasticity
export density, pressure, mass_flux
export assemble_structural_stiffness, assemble_kinetic_energy_matrix
export field_dof_indices

export AeroelasticSolver
export init_aeroelastic_solver
export solve_causal_trajectory!, solve_aeroelasticity_deterministic!
export solve_aeroelasticity!, close_aeroelastic_solver!
export information_sampling_dimensions
export sample_structural_deformation
export extract_plate_pressure_jump
export gmrf_standard_deviation, structural_observation_marginals
export write_aeroelasticity_vtu, report_aeroelastic_problem, test_solve
export BayesianOptimizationCase1, BayesianOptimizationCase2
export RandomSearch

end
