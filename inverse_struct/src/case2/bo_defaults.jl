# Define some constant for the optimization problem
OPTIM_HYPERPARAMS = 10

# ---------------------------------------------------------------------------
# Parameter space
# Define the bounds of the parameters of the structural problem.
# ---------------------------------------------------------------------------

E_bounds = (50e9, 150e9)
nu_bounds = (0.25, 0.35)
h_bounds = (0.02, 0.05)
rho_bounds = (2500.0, 3000.0)

lowerBounds = [E_bounds[1], nu_bounds[1], h_bounds[1], rho_bounds[1]]
upperBounds = [E_bounds[2], nu_bounds[2], h_bounds[2], rho_bounds[2]]
parameterRanges = upperBounds .- lowerBounds
parameterNames = ["E", "nu", "h", "rho"]
REFERENCE_PARAMETERS = [7.0e10, 0.33, 0.035, 2700.0]
PRIOR_PARAMETERS = (lowerBounds .+ upperBounds) ./ 2
DEFAULT_PRIOR_REGULARIZATION_WEIGHT = 1.0e-3
DEFAULT_INITIAL_PRECISION_SCALE = 1.0e8
DEFAULT_MATERN_TAU = 1.0e8
DEFAULT_MATERN_RANGE = 0.4
DEFAULT_MATERN_SMOOTHNESS = 1
