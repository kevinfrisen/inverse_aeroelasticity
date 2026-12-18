import FerriteGmsh
include("run.jl")

function check_mesh(name, path)
    grid = FerriteGmsh.togrid(path, domain = "FLUID")
    isempty(grid.cells) && error("Empty FLUID mesh: $path")
    println(name, " ready (", length(grid.nodes), " nodes)")
end

"""Export the verified numeric axes and deformation for the Python analysis."""
function export_reference_json(points, reference)
    directory = joinpath(ExpectedConvergence.RESULTS_DIRECTORY, "reference")
    path = joinpath(directory, "reference_data.json")
    # Numeric arrays only. The Python reader expects one row per time step.
    array(values) = "[" * join(values, ",") * "]"
    ExpectedConvergence.with_directory_lock(joinpath(directory, ".reference.lock")) do
        ispath(path) && error("Reference export already exists: $path")
        ExpectedConvergence._atomic_write(path) do io
            print(io, "{\"times\":", array(reference.time_values),
                ",\"points\":", array(array(row) for row in eachrow(points)),
                ",\"deformation\":", array(array(col) for col in eachcol(reference.deformation)), "}\n")
        end
    end
    println("Reference exported to ", path)
end

function check_setup(args = String[])
    args in (String[], ["--meshes-only"], ["--export-json"]) ||
        throw(ArgumentError("Use check_setup.jl [--meshes-only | --export-json]"))
    settings = ExpectedConvergence.experiment_settings()
    for mesh in ExpectedConvergence.DESIGN["meshes"]
        check_mesh(mesh, ExpectedConvergence.candidate_mesh_file(Symbol(mesh)))
    end
    check_mesh("reference", settings.reference_mesh_file)
    args == ["--meshes-only"] && return

    # Refuse missing or mismatched inputs before calling the solver's cache loader.
    path = ExpectedConvergence.study_reference()
    case1 = ExpectedConvergence.CASE1
    points = case1.observation_point_grid(settings.observation_elements)
    reference = case1.prepare_reference_deformation(;
        observation_points = points, reference_mesh_file = settings.reference_mesh_file,
        reference_cache_file = path, joint_max_iterations = settings.reference_joint_max_iterations,
    )
    println("Reference deformation verified.")
    args == ["--export-json"] && export_reference_json(points, reference)
end

if abspath(PROGRAM_FILE) == @__FILE__
    check_setup(ARGS)
end
