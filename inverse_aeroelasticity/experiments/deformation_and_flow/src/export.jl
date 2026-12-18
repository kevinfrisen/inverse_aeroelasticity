const OUTPUT_FILES = (
    deformation = "deformation.csv",
    flow = "flow.csv",
    pressure = "pressure.csv",
    metadata = "metadata.toml",
)

function write_fields(directory, grid, times, points, w, flow)
    _atomic_write(joinpath(directory, OUTPUT_FILES.deformation)) do io
        println(io, "time_step,time,point_id,x,y,w_mean,w_std,plate_velocity_mean,plate_velocity_std")
        for t in eachindex(times), i in axes(points, 1)
            println(io, join((t, times[t], i, points[i, 1], points[i, 2], w.mean[i, t],
                w.standard_deviation[i, t], flow.plate_velocity[i, t], flow.plate_velocity_std[i, t]), ','))
        end
    end
    centers = map(grid.cells) do cell
        sum(id -> Ferrite.get_node_coordinate(grid, id), cell.nodes) / length(cell.nodes)
    end
    _atomic_write(joinpath(directory, OUTPUT_FILES.flow)) do io
        println(io, "time_step,time,cell_id,x,y,z,vx_mean,vy_mean,vz_mean,speed_mean,pressure_mean," *
                    "vx_std,vy_std,vz_std,speed_std,pressure_std")
        for t in eachindex(times), c in eachindex(centers)
            row = (t, times[t], c, centers[c]..., view(flow.fields, :, c, t)...,
                view(flow.fields_std, :, c, t)...)
            println(io, join(row, ','))
        end
    end
    f = flow.facets
    _atomic_write(joinpath(directory, OUTPUT_FILES.pressure)) do io
        println(io, "time_step,time,facet_id,x,y,area,lower_cell,upper_cell," *
                    "p_lower_mean,p_lower_std,p_upper_mean,p_upper_std,delta_p_mean,delta_p_std")
        for t in eachindex(times), i in f.pair_id
            lo, hi = f.plus_cell_id[i], f.minus_cell_id[i]
            println(io, join((t, times[t], i, f.centroid_x[i], f.centroid_y[i], f.area[i], lo, hi,
                flow.fields[5, lo, t], flow.fields_std[5, lo, t],
                flow.fields[5, hi, t], flow.fields_std[5, hi, t],
                flow.jump[i, t], flow.jump_std[i, t]), ','))
        end
    end
end

# Publish metadata last so it identifies a complete set of field files.
function write_metadata(config, result)
    (; settings, material, samples, seed) = config
    _atomic_write(joinpath(settings.output_directory, OUTPUT_FILES.metadata)) do io
        TOML.print(io, Dict(
            "material" => Dict(string(k) => v for (k, v) in pairs(material)),
            "mesh" => basename(settings.candidate_mesh_file),
            "structure_elements" => collect(settings.candidate_structure_elements),
            "observation_elements" => collect(settings.observation_elements),
            "time_values" => result.time_values, "samples" => samples, "seed" => seed,
            "joint_mean_converged" => result.joint_mean_converged,
            "deformation" => "joint Gaussian marginals",
            "velocity" => "joint mean, sample std",
            "speed_and_pressure" => "posterior sample mean and sample std",
            "delta_p" => "lower minus upper",
        ); sorted = true)
    end
end
