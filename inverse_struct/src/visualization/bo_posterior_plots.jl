module BOPosteriorPlots

using AbstractGPs: ColVecs, mean_and_var

ENV["GKSwstype"] = get(ENV, "GKSwstype", "100")
using Plots

const BO_POSTERIOR_PLOTS_API_VERSION = v"0.7.0"

function parameter_name(parameter_names, parameter_index::Integer)
    if 1 <= parameter_index <= length(parameter_names)
        return parameter_names[parameter_index]
    end

    return "x$parameter_index"
end

function parameter_ranges(lower_bounds, upper_bounds)
    return Float64.(upper_bounds) .- Float64.(lower_bounds)
end

function local_parameter_axis(
    center::AbstractVector,
    parameter_index::Integer;
    lower_bounds,
    upper_bounds,
    radius_fraction,
    grid_size::Integer,
)
    grid_size >= 2 ||
        throw(ArgumentError("posterior plot grid size must be at least 2."))

    if radius_fraction === nothing
        return collect(range(
            lower_bounds[parameter_index],
            upper_bounds[parameter_index];
            length=grid_size,
        ))
    end

    radius_fraction > 0.0 ||
        throw(ArgumentError("posterior plot radius must be positive or nothing."))

    ranges = parameter_ranges(lower_bounds, upper_bounds)
    lower = max(
        lower_bounds[parameter_index],
        center[parameter_index] - radius_fraction * ranges[parameter_index],
    )
    upper = min(
        upper_bounds[parameter_index],
        center[parameter_index] + radius_fraction * ranges[parameter_index],
    )

    if lower == upper
        lower = lower_bounds[parameter_index]
        upper = upper_bounds[parameter_index]
    end

    return collect(range(lower, upper; length=grid_size))
end

function posterior_slice_grid(
    gp,
    center::AbstractVector,
    dimensions::Tuple{Int, Int};
    lower_bounds,
    upper_bounds,
    grid_size::Integer,
    radius_fraction,
    prediction_batch_size=nothing,
    mean_offset=nothing,
    prediction_function=nothing,
)
    parameter_dim = length(center)
    d1, d2 = dimensions
    1 <= d1 < d2 <= parameter_dim ||
        throw(ArgumentError("posterior plot dimensions must be a valid pair."))

    x_axis = local_parameter_axis(
        center,
        d1;
        lower_bounds=lower_bounds,
        upper_bounds=upper_bounds,
        radius_fraction=radius_fraction,
        grid_size=grid_size,
    )
    y_axis = local_parameter_axis(
        center,
        d2;
        lower_bounds=lower_bounds,
        upper_bounds=upper_bounds,
        radius_fraction=radius_fraction,
        grid_size=grid_size,
    )

    X_predict = Matrix{Float64}(
        undef,
        parameter_dim,
        length(x_axis) * length(y_axis),
    )
    column = 1
    for y_value in y_axis, x_value in x_axis
        x = Float64.(center)
        x[d1] = x_value
        x[d2] = y_value
        X_predict[:, column] = x
        column += 1
    end

    n_predict = size(X_predict, 2)
    mean_values = Vector{Float64}(undef, n_predict)
    std_values = Vector{Float64}(undef, n_predict)

    batch_size = prediction_batch_size === nothing ?
        n_predict :
        Int(prediction_batch_size)
    batch_size >= 1 ||
        throw(ArgumentError("prediction_batch_size must be positive or nothing."))

    for first_column in 1:batch_size:n_predict
        last_column = min(first_column + batch_size - 1, n_predict)
        batch_range = first_column:last_column
        X_batch = @view X_predict[:, batch_range]
        mean_vec, var_vec = if prediction_function === nothing
            fx = gp(ColVecs(X_batch))
            mean_and_var(fx)
        else
            prediction_function(X_batch)
        end
        length(mean_vec) == length(batch_range) ||
            throw(DimensionMismatch(
                "The prediction function returned $(length(mean_vec)) " *
                "means for a batch of $(length(batch_range)) points.",
            ))
        length(var_vec) == length(batch_range) ||
            throw(DimensionMismatch(
                "The prediction function returned $(length(var_vec)) " *
                "variances for a batch of $(length(batch_range)) points.",
            ))
        mean_values[batch_range] .= Float64.(mean_vec)
        std_values[batch_range] .= sqrt.(max.(Float64.(var_vec), 0.0))
    end

    if mean_offset !== nothing
        for column in axes(X_predict, 2)
            offset = Float64(mean_offset(@view X_predict[:, column]))
            isfinite(offset) ||
                throw(ArgumentError("The posterior mean offset must be finite."))
            mean_values[column] += offset
        end
    end

    mean_surface = Matrix{Float64}(undef, length(x_axis), length(y_axis))
    std_surface = Matrix{Float64}(undef, length(x_axis), length(y_axis))

    column = 1
    for y_index in eachindex(y_axis), x_index in eachindex(x_axis)
        mean_surface[x_index, y_index] = mean_values[column]
        std_surface[x_index, y_index] = std_values[column]
        column += 1
    end

    return (
        x_axis=x_axis,
        y_axis=y_axis,
        mean=mean_surface,
        std=std_surface,
    )
end

function posterior_plot_pairs(parameter_dim::Integer)
    return [
        (first_dimension, second_dimension)
        for first_dimension in 1:(parameter_dim - 1)
        for second_dimension in (first_dimension + 1):parameter_dim
    ]
end

function posterior_plot_filename(
    output_dir,
    iteration::Integer,
    dimensions;
    filename_prefix,
    parameter_names,
    extension=".png",
)
    d1, d2 = dimensions
    filename = filename_prefix *
               "_posterior_iter_" *
               lpad(iteration, 4, "0") *
               "_" *
               parameter_name(parameter_names, d1) *
               "_" *
               parameter_name(parameter_names, d2) *
               extension
    return joinpath(output_dir, filename)
end

function evenly_spaced_indices(length_axis::Integer, maximum_length::Integer)
    maximum_length >= 2 ||
        throw(ArgumentError("interactive_max_grid_size must be at least 2."))

    selected_length = min(length_axis, maximum_length)
    return unique(round.(Int, range(
        1,
        length_axis;
        length=selected_length,
    )))
end

function write_javascript_number(io, value::Real)
    if isfinite(value)
        print(io, Float64(value))
    else
        print(io, "null")
    end
    return nothing
end

function write_javascript_vector(io, values)
    print(io, "[")
    for (index, value) in enumerate(values)
        index == 1 || print(io, ",")
        write_javascript_number(io, value)
    end
    print(io, "]")
    return nothing
end

function write_javascript_matrix(io, values::AbstractMatrix)
    print(io, "[")
    for row in axes(values, 1)
        row == first(axes(values, 1)) || print(io, ",")
        write_javascript_vector(io, @view values[row, :])
    end
    print(io, "]")
    return nothing
end

function javascript_string(value)
    escaped = replace(
        string(value),
        "\\" => "\\\\",
        "\"" => "\\\"",
        "\r" => "\\r",
        "\n" => "\\n",
        "</" => "<\\/",
    )
    return "\"" * escaped * "\""
end

function write_interactive_posterior_html(
    file_path,
    surface,
    dimensions;
    x_best,
    reference_point,
    parameter_names,
    title_suffix,
    maximum_grid_size::Integer=300,
)
    d1, d2 = dimensions
    x_indices = evenly_spaced_indices(length(surface.x_axis), maximum_grid_size)
    y_indices = evenly_spaced_indices(length(surface.y_axis), maximum_grid_size)
    x_axis = surface.x_axis[x_indices]
    y_axis = surface.y_axis[y_indices]
    mean_surface = permutedims(surface.mean[x_indices, y_indices])
    std_surface = permutedims(surface.std[x_indices, y_indices])
    xlabel = parameter_name(parameter_names, d1)
    ylabel = parameter_name(parameter_names, d2)

    markers = [
        (
            x=Float64(x_best[d1]),
            y=Float64(x_best[d2]),
            name="x_best",
            color="white",
            symbol="x",
        ),
    ]
    if reference_point !== nothing &&
       point_is_inside_axes(reference_point, d1, d2, x_axis, y_axis)
        push!(
            markers,
            (
                x=Float64(reference_point[d1]),
                y=Float64(reference_point[d2]),
                name="x_ref",
                color="cyan",
                symbol="star",
            ),
        )
    end

    open(file_path, "w") do io
        print(io, """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Interactive posterior clipping</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    :root { color-scheme: light dark; font-family: system-ui, sans-serif; }
    body { margin: 0; padding: 18px; background: #111827; color: #f3f4f6; }
    h1 { margin: 0 0 14px; font-size: 20px; }
    .grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px; }
    .panel { min-width: 0; padding: 12px; border-radius: 10px; background: #1f2937; }
    .controls { display: grid; grid-template-columns: max-content 1fr max-content; gap: 8px 12px; align-items: center; }
    .controls input { width: 100%; }
    .plot { width: 100%; height: 660px; margin-top: 8px; }
    button { padding: 5px 12px; }
    .note { color: #d1d5db; font-size: 13px; margin: 8px 0 0; }
    @media (max-width: 1100px) { .grid { grid-template-columns: 1fr; } }
  </style>
</head>
<body>
  <h1>Posterior clipping — $(title_suffix)</h1>
  <div class="grid">
    <section class="panel">
      <div class="controls">
        <label for="mean-high">Upper percentile</label>
        <input id="mean-high" type="range" min="5" max="100" step="0.1" value="100">
        <output id="mean-high-output"></output>
        <span></span><button id="mean-reset" type="button">Reset</button><span></span>
      </div>
      <div id="mean-plot" class="plot"></div>
    </section>
    <section class="panel">
      <div class="controls">
        <label for="std-high">Upper percentile</label>
        <input id="std-high" type="range" min="5" max="100" step="0.1" value="100">
        <output id="std-high-output"></output>
        <span></span><button id="std-reset" type="button">Reset</button><span></span>
      </div>
      <div id="std-plot" class="plot"></div>
    </section>
  </div>
  <p class="note">The sliders only change the displayed color limits. Posterior values are not modified.</p>
  <script>
    const xAxis = """)
        write_javascript_vector(io, x_axis)
        print(io, ";\n    const yAxis = ")
        write_javascript_vector(io, y_axis)
        print(io, ";\n    const meanSurface = ")
        write_javascript_matrix(io, mean_surface)
        print(io, ";\n    const stdSurface = ")
        write_javascript_matrix(io, std_surface)
        print(io, ";\n    const markers = [")
        for (index, marker) in enumerate(markers)
            index == 1 || print(io, ",")
            print(
                io,
                "{x:",
                marker.x,
                ",y:",
                marker.y,
                ",name:",
                javascript_string(marker.name),
                ",color:",
                javascript_string(marker.color),
                ",symbol:",
                javascript_string(marker.symbol),
                "}",
            )
        end
        print(io, """
];

    function finiteSortedValues(z) {
      return z.flat().filter(Number.isFinite).sort((a, b) => a - b);
    }

    function quantile(sorted, probability) {
      if (sorted.length === 0) return NaN;
      const position = (sorted.length - 1) * probability;
      const lower = Math.floor(position);
      const upper = Math.ceil(position);
      if (lower === upper) return sorted[lower];
      const fraction = position - lower;
      return sorted[lower] * (1 - fraction) + sorted[upper] * fraction;
    }

    function formatValue(value) {
      if (!Number.isFinite(value)) return "n/a";
      return value.toExponential(5);
    }

    function markerTraces() {
      return markers.map(marker => ({
        type: "scatter",
        mode: "markers",
        x: [marker.x],
        y: [marker.y],
        name: marker.name,
        marker: {
          color: marker.color,
          symbol: marker.symbol,
          size: 12,
          line: { color: "black", width: 1 }
        }
      }));
    }

    function createClippedHeatmap(options) {
      const sortedValues = finiteSortedValues(options.z);
      const heatmap = {
        type: "heatmap",
        x: xAxis,
        y: yAxis,
        z: options.z,
        colorscale: options.colorscale,
        zmin: sortedValues[0],
        zmax: sortedValues[sortedValues.length - 1],
        colorbar: { title: options.colorbarTitle },
        hovertemplate:
          "$(xlabel)=%{x}<br>$(ylabel)=%{y}<br>value=%{z:.6e}<extra></extra>"
      };
      const layout = {
        title: options.title,
        xaxis: {
          title: $(javascript_string(xlabel)),
          range: [xAxis[0], xAxis[xAxis.length - 1]]
        },
        yaxis: {
          title: $(javascript_string(ylabel)),
          range: [yAxis[0], yAxis[yAxis.length - 1]]
        },
        margin: { l: 75, r: 40, t: 60, b: 65 },
        paper_bgcolor: "#1f2937",
        plot_bgcolor: "#1f2937",
        font: { color: "#f3f4f6" }
      };
      Plotly.newPlot(
        options.plotId,
        [heatmap, ...markerTraces()],
        layout,
        { responsive: true, displaylogo: false }
      );

      const highSlider = document.getElementById(options.highId);
      const highOutput = document.getElementById(options.highOutputId);

      function updateClipping() {
        const highPercentile = Number(highSlider.value);
        const zmin = sortedValues[0];
        const zmax = quantile(sortedValues, highPercentile / 100);
        highOutput.value =
          `\${highPercentile.toFixed(1)}% → \${formatValue(zmax)}`;
        Plotly.restyle(options.plotId, { zmin: [zmin], zmax: [zmax] }, [0]);
      }

      highSlider.addEventListener("input", updateClipping);
      document.getElementById(options.resetId).addEventListener("click", () => {
        highSlider.value = 100;
        updateClipping();
      });
      updateClipping();
    }

    createClippedHeatmap({
      plotId: "mean-plot",
      z: meanSurface,
      colorscale: "Viridis",
      colorbarTitle: "mean",
      title: $(javascript_string("mean " * title_suffix)),
      highId: "mean-high",
      highOutputId: "mean-high-output",
      resetId: "mean-reset"
    });

    createClippedHeatmap({
      plotId: "std-plot",
      z: stdSurface,
      colorscale: "Magma",
      colorbarTitle: "std",
      title: $(javascript_string("std " * title_suffix)),
      highId: "std-high",
      highOutputId: "std-high-output",
      resetId: "std-reset"
    });
  </script>
</body>
</html>
""")
    end

    return file_path
end

function point_is_inside_axes(point::AbstractVector, d1::Integer, d2::Integer, x_axis, y_axis)
    x_min, x_max = extrema(x_axis)
    y_min, y_max = extrema(y_axis)

    return x_min <= point[d1] <= x_max &&
           y_min <= point[d2] <= y_max
end

function add_reference_marker!(
    plot,
    reference_point,
    dimensions,
    x_axis,
    y_axis,
)
    reference_point === nothing && return plot

    d1, d2 = dimensions
    length(reference_point) >= max(d1, d2) ||
        throw(DimensionMismatch("reference_point has too few entries."))

    point_is_inside_axes(reference_point, d1, d2, x_axis, y_axis) ||
        return plot

    Plots.scatter!(
        plot,
        [reference_point[d1]],
        [reference_point[d2]];
        label="x_ref",
        color=:cyan,
        markershape=:star5,
        markerstrokecolor=:black,
        markersize=8,
    )

    return plot
end

function write_posterior_slice_plots(
    gp,
    x_best::AbstractVector,
    iteration::Integer;
    output_dir,
    lower_bounds,
    upper_bounds,
    parameter_names,
    filename_prefix,
    grid_size::Integer,
    radius_fraction,
    plot_scope="local",
    reference_point=nothing,
    slice_center=x_best,
    figure_size=(1200, 450),
    prediction_batch_size=nothing,
    mean_offset=nothing,
    prediction_function=nothing,
    write_static_plots::Bool=true,
    write_interactive_html::Bool=false,
    interactive_max_grid_size::Integer=300,
)
    output_dir === nothing && return String[]
    interactive_max_grid_size >= 2 ||
        throw(ArgumentError("interactive_max_grid_size must be at least 2."))

    output_path = abspath(output_dir)
    mkpath(output_path)

    written_files = String[]
    for dimensions in posterior_plot_pairs(length(x_best))
        d1, d2 = dimensions
        surface = posterior_slice_grid(
            gp,
            slice_center,
            dimensions;
            lower_bounds=lower_bounds,
            upper_bounds=upper_bounds,
            grid_size=grid_size,
            radius_fraction=radius_fraction,
            prediction_batch_size=prediction_batch_size,
            mean_offset=mean_offset,
            prediction_function=prediction_function,
        )

        xlabel = parameter_name(parameter_names, d1)
        ylabel = parameter_name(parameter_names, d2)
        title_suffix = xlabel *
                       "-" *
                       ylabel *
                       " | " *
                       string(plot_scope) *
                       " | center=" *
                       (reference_point !== nothing && slice_center == reference_point ? "x_ref" : "x_best") *
                       " | i=$iteration"

        if write_static_plots
            mean_plot = Plots.heatmap(
                surface.x_axis,
                surface.y_axis,
                permutedims(surface.mean);
                xlabel=xlabel,
                ylabel=ylabel,
                title="mean $title_suffix",
                titlefontsize=9,
                xlims=extrema(surface.x_axis),
                ylims=extrema(surface.y_axis),
                color=:viridis,
            )
            Plots.scatter!(
                mean_plot,
                [x_best[d1]],
                [x_best[d2]];
                label="x_best",
                color=:white,
                markershape=:cross,
                markersize=7,
            )
            add_reference_marker!(
                mean_plot,
                reference_point,
                dimensions,
                surface.x_axis,
                surface.y_axis,
            )

            std_plot = Plots.heatmap(
                surface.x_axis,
                surface.y_axis,
                permutedims(surface.std);
                xlabel=xlabel,
                ylabel=ylabel,
                title="std $title_suffix",
                titlefontsize=9,
                xlims=extrema(surface.x_axis),
                ylims=extrema(surface.y_axis),
                color=:magma,
            )
            Plots.scatter!(
                std_plot,
                [x_best[d1]],
                [x_best[d2]];
                label="x_best",
                color=:white,
                markershape=:cross,
                markersize=7,
            )
            add_reference_marker!(
                std_plot,
                reference_point,
                dimensions,
                surface.x_axis,
                surface.y_axis,
            )

            figure = Plots.plot(
                mean_plot,
                std_plot;
                layout=(1, 2),
                size=figure_size,
            )
            file_path = posterior_plot_filename(
                output_path,
                iteration,
                dimensions;
                filename_prefix=filename_prefix,
                parameter_names=parameter_names,
            )
            Plots.savefig(figure, file_path)
            push!(written_files, file_path)
        end

        if write_interactive_html
            html_path = posterior_plot_filename(
                output_path,
                iteration,
                dimensions;
                filename_prefix=filename_prefix,
                parameter_names=parameter_names,
                extension=".html",
            )
            write_interactive_posterior_html(
                html_path,
                surface,
                dimensions;
                x_best=x_best,
                reference_point=reference_point,
                parameter_names=parameter_names,
                title_suffix=title_suffix,
                maximum_grid_size=interactive_max_grid_size,
            )
            push!(written_files, html_path)
        end
    end

    return written_files
end

end
