module InverseStruct

using Ferrite
using ForwardDiff
using GaussianMarkovRandomFields
using IterativeSolvers
using LinearAlgebra
using LinearMaps
using Random
using SparseArrays
using Statistics

include("autodiff/linear_solver.jl")
include("structural/structural.jl")
include("spde/spde.jl")

include("bo/embedded_cases.jl")

export AbstractImplicitLinearSolver
export PrimalDirectSolver, PrimalPreconditionedSolver
export build_direct_linear_solver, build_linear_solver
export solve_linear_system

export Material, PlateDiscretization, StructuralModel
export StructuralState, ConstantPressure, constant_pressure
export bending_constitutive_matrix, shear_constitutive_matrix
export field_dof_indices, nodal_field_dofs
export state_constrained_dofs, displacement_view, velocity_view
export field_evaluation_matrix
export observation_matrix
export state_dimension, spatial_dimension
export solve_time_step!, reset!, solve_trajectory
export richardson_error_estimate, richardson_error_scales

export StateScaling, MaternPrior, StructuralSPDEModel
export spatial_state_dimension, initial_state_precision
export precision_scaling, solve_spde_mean, solve_spde_precision
export mean_displacement_trajectory
export sample_displacement_trajectory
export marginal_std_from_square_root

export BayesianOptimizationCase1
export BayesianOptimizationCase2

end
