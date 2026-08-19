# Mechanically moved from struct_bayesian_optim_case_1 GD.jl.
# Function bodies and signatures are unchanged.
function history_entry(iteration, unit_parameters, objective_value, unit_gradient)
    return (
        iteration=Int(iteration),
        physical_parameters=collect(unscale(unit_parameters)),
        objective_value=Float64(objective_value),
        physical_gradient=physical_parameter_gradient(unit_gradient),
    )
end

function write_case1_convergence_csv(path, history)
    output_path = abspath(path)
    mkpath(dirname(output_path))
    open(output_path, "w") do io
        println(
            io,
            join(
                vcat(
                    ["iteration"],
                    parameterNames,
                    ["objective"],
                    ["gradient_$name" for name in parameterNames],
                ),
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

function write_final_case1_posterior_html(
    bo,
    predicted_minimum;
    output_dir=joinpath(
        @__DIR__,
        "..",
        "..",
        "results",
        "case_1_final_posterior",
    ),
    grid_size::Integer=100,
)
    prior_weight = bo.prior_regularization_weight
    prior_parameters = bo.x_prior
    return BOPosteriorPlots.write_posterior_slice_plots(
        bo.gp,
        predicted_minimum.x_pred_min_scaled,
        length(bo.observations);
        output_dir=output_dir,
        lower_bounds=UNIT_LOWER_BOUNDS,
        upper_bounds=UNIT_UPPER_BOUNDS,
        parameter_names=parameterNames,
        filename_prefix="case_1_final",
        grid_size=grid_size,
        radius_fraction=nothing,
        plot_scope="final-global",
        reference_point=scale_params(REFERENCE_PARAMETERS),
        slice_center=predicted_minimum.x_pred_min_scaled,
        prediction_batch_size=2_500,
        prediction_function=X ->
            gradient_gp_batch_mean_and_var(bo.gp, X),
        mean_offset=u ->
            prior_weight *
            parameter_prior_distance(u; x_prior=prior_parameters),
        write_static_plots=false,
        write_interactive_html=true,
        interactive_max_grid_size=grid_size,
    )
end

function print_physical_parameters(label, parameters)
    println(label)
    println("  E   = ", parameters[1] / 1.0e9, " GPa")
    println("  nu  = ", parameters[2])
    println("  h   = ", parameters[3] * 1.0e3, " mm")
    println("  rho = ", parameters[4], " kg/m^3")
end
