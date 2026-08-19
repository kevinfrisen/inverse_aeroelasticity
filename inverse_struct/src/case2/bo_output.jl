# Mechanically moved from struct_bayesian_optim_case_2_refactored.jl.
# Function bodies and signatures are unchanged.
function print_case2_iteration(
    iteration,
    sampled_distance,
    mean_gradient,
    value_estimator_variance,
    y_next,
    y_best,
    x_next,
    x_best,
    ei,
)
    println("Iteration $(iteration):")
    println("y_next = $(y_next)")
    println("best_y = $(y_best)")
    println("best_x = $(x_best)")
    println("Current x_next = $(x_next)")
    println("Current sampled distance = $(sampled_distance)")
    println("Sample-distance gradient (unit coordinates) = $(mean_gradient)")
    println(
        "Current function-value estimator variance = " *
        "$(value_estimator_variance)",
    )
    println("EI at next point = $(ei)")
end

function write_case2_convergence_csv(path, history)
    output_path = abspath(path)
    mkpath(dirname(output_path))
    open(output_path, "w") do io
        gradient_names = "gradient_" .* parameterNames
        println(
            io,
            join(
                vcat(["iteration"], parameterNames, ["objective"], gradient_names),
                ",",
            ),
        )
        for entry in history
            println(
                io,
                join(
                    vcat(
                        [entry.iteration],
                        entry.physical_parameters,
                        [entry.objective_value],
                        entry.physical_gradient,
                    ),
                    ",",
                ),
            )
        end
    end
    return output_path
end

# Generate and evaluate the Sobol samples used to initialize the GP.
function write_final_case2_posterior_html(
    bo,
    predicted_minimum;
    output_dir=joinpath(
        @__DIR__,
        "..",
        "..",
        "results",
        "case_2_final_posterior",
    ),
    grid_size::Integer=100,
)
    parameter_dim = length(lowerBounds)
    return BOPosteriorPlots.write_posterior_slice_plots(
        bo.gp,
        predicted_minimum.x_pred_min_scaled,
        length(bo.observations);
        output_dir=output_dir,
        lower_bounds=zeros(parameter_dim),
        upper_bounds=ones(parameter_dim),
        parameter_names=parameterNames,
        filename_prefix="case_2_final",
        grid_size=grid_size,
        radius_fraction=nothing,
        plot_scope="final-global",
        reference_point=scale_params(REFERENCE_PARAMETERS),
        slice_center=predicted_minimum.x_pred_min_scaled,
        prediction_batch_size=2_500,
        prediction_function=X ->
            gradient_gp_batch_mean_and_var(bo.gp, X),
        write_static_plots=false,
        write_interactive_html=true,
        interactive_max_grid_size=grid_size,
    )
end

