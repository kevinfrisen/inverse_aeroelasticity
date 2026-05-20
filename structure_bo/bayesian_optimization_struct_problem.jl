using Surrogates
using QuasiMonteCarlo
using LinearAlgebra
using Statistics

include("dynamic_struct_spde.jl")

# Define the search space for the optimization
E_bounds = (50e9, 150e9) # Young's modulus bounds
nu_bounds = (0.25, 0.35) # Poisson's ratio bounds
h_bounds = (0.01, 0.05)    # Thickness bounds 
rho_bounds = (2500.0, 3000.0) # Density bounds

lowerBounds = [E_bounds[1], nu_bounds[1], h_bounds[1], rho_bounds[1]]
upperBounds = [E_bounds[2], nu_bounds[2], h_bounds[2], rho_bounds[2]]

# Define the limits for the objective function
w_max_percentage = 0.07  # Maximum deflection as a percentage of the span

# Bayesian optimization takes rather paramter is the range [0, 1],
# so we need to scale the input parameters accordingly.
# Here are two functions to scale and unscale the input parameters:

# Scales the input parameters to [0, 1] for optimization
# x is the vector of input parameters (E, nu, h, rho)
function scale(x, lowerBounds, upperBounds)
    return (x .- lowerBounds) ./ (upperBounds .- lowerBounds)
end

# Unscales the input parameters from [0, 1] back to their original range
# x_scaled is the vector of scaled input parameters (E_scaled, nu_scaled, h_scaled, rho_scaled)
function unscale(x_scaled, lowerBounds, upperBounds)
    return lowerBounds .+ x_scaled .* (upperBounds .- lowerBounds)
end

# Evaluates the structural response for given material parameters and returns the structural prior
function evaluate_structural_response(E, nu, h, rho, plate::PlateDiscretization, Δt::Real)
    # Create a material with the given parameters
    material = Material(E, nu, h, rho)
    struct_prior = solve_dynamic_problem(plate, material, Δt)

    return struct_prior
end

function collect_field_dofs(dh, field)
    local_range = dof_range(dh, field)
    field_dofs = Int[]

    for cell in CellIterator(dh)
        dofs = celldofs(cell)
        append!(field_dofs, dofs[local_range])
    end

    return unique(field_dofs)
end

# Defines the objective function for the optimization problem
# The objective function combines the surface mass of the plate with penalties
# for exceeding maximum deflection and rotation limits.
function objective_physical(material::Material, plate::PlateDiscretization, Δt::Real)
    # Define the penalty weights
    λ_W = 1000.0
    λ_Ω = 100.0

    u_prior = evaluate_structural_response(
        material.E, material.nu, material.h, material.rho, plate, Δt)
    u_mean = mean(u_prior)

    w_dofs = collect_field_dofs(plate.dh, :w)
    theta1_dofs = collect_field_dofs(plate.dh, :theta1)
    theta2_dofs = collect_field_dofs(plate.dh, :theta2)

    μ_w = u_mean[w_dofs]
    μ_theta1 = u_mean[theta1_dofs]
    μ_theta2 = u_mean[theta2_dofs]

    # Define the limits for the objective function
    W_max = w_max_percentage * plate.length
    Ω_max = 0.05

    # Compute the penalties
    W = maximum(abs.(μ_w))
    Ω = maximum(sqrt.(μ_theta1.^2 .+ μ_theta2.^2))

    println("Maximum deflection W: ", W)
    println("Maximum rotation Ω: ", Ω)

    surface_mass = material.rho * material.h
    deflection_penalty = max(0.0, W / W_max - 1.0)^2
    rotation_penalty = max(0.0, Ω / Ω_max - 1.0)^2

    println("Surface mass: ", surface_mass)
    println("Deflection penalty: ", deflection_penalty)
    println("Rotation penalty: ", rotation_penalty)

    J = surface_mass +
       λ_W * deflection_penalty +
       λ_Ω * rotation_penalty
    return J, surface_mass, W, Ω, deflection_penalty, rotation_penalty
end

# Defines the objective function for the optimization problem, which takes scaled input parameters,
function build_objective(plate::PlateDiscretization, Δt::Real, lowerBounds, upperBounds)
    return function objective(x_scaled)
        # Unscale the input parameters
        x = unscale(x_scaled, lowerBounds, upperBounds)
        E, nu, h, rho = x

        # Create a material with the given parameters
        material = Material(E, nu, h, rho)

        J, surface_mass, W, Ω, pW, pΩ =  objective_physical(material, plate, Δt)

        println("E = ", E, ", nu = ", nu, ", h = ", h, ", rho = ", rho)
        println("J = ", J, ", surface_mass = ", surface_mass, ", W = ", W, ", Ω = ", Ω)
        println("penalty W = ", pW, ", penalty Ω = ", pΩ)
        println("--------------------------------------------------")

        return J
    end
end

###########################################################################
# Define the optimization problem
###########################################################################

# Time step size for the dynamic problem
Δt = 0.01

# Define the bounds for the optimization problem
dimensions = length(lowerBounds)
scaled_lowerBounds = zeros(dimensions)
scaled_upperBounds = ones(dimensions)


# Define a material with initial parameters
h = 0.035
material = Material(70.0e9, 0.33, h, 2700.0)

# Define the plate discretization
span = (2.0, 1.0)        # The span of the plate in x and y directions
plate = PlateDiscretization(span[1], span[2])

objective_function = build_objective(plate, Δt, lowerBounds, upperBounds)

# Initial design points
n_initial = 5
X = sample(n_initial, scaled_lowerBounds, scaled_upperBounds, SobolSample())
X = vec(X)

# Evaluate expensive function at initial samples
Y = [objective_function(xᵢ) for xᵢ in X]

# Build Kriging surrogate
surrogate = Kriging(X, Y, scaled_lowerBounds, scaled_upperBounds)

W_max = w_max_percentage * plate.length # Maximum displacement
Ω_max = 0.05   # Maximum rotation


# Bayesian optimization
surrogate_optimize(
    objective_function,
    EI(),
    scaled_lowerBounds,
    scaled_upperBounds,
    surrogate,
    SobolSample();
    maxiters = 40,
    num_new_samples = 20
)

best_index = argmin(surrogate.y)

x_opt_scaled = surrogate.x[best_index]
f_opt = surrogate.y[best_index]

x_opt_physical = unscale(collect(x_opt_scaled), lowerBounds, upperBounds)

println("Best scaled x = ", x_opt_scaled)
println("Best physical x = ", x_opt_physical)
println("Best objective = ", f_opt)

