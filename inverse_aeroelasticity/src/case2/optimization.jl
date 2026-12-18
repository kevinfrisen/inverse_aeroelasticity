# Case-2 output defaults around the same BO workflow used by Case 1.
include(joinpath(BO_SOURCE_DIRECTORY, "workflow.jl"))

const _DEFAULT_BO_OUTPUT_PATHS = _default_bo_output_paths(INVERSE_AEROELASTICITY_ROOT, "case2")

function run_aeroelastic_bayesian_optimization(
    objective;
    convergence_csv_path = _DEFAULT_BO_OUTPUT_PATHS.convergence_csv_path,
    checkpoint_file = _DEFAULT_BO_OUTPUT_PATHS.checkpoint_file,
    kwargs...,
)
    return run_function_bayesian_optimization(
        objective;
        convergence_csv_path = convergence_csv_path,
        checkpoint_file = checkpoint_file,
        kwargs...,
    )
end
