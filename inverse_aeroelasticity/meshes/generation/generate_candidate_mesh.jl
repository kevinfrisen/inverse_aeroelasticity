module CandidateMeshGeneration

using SHA
include("build_wing_mesh.jl")

# Deterministic calibration for the packaged Gmsh 4.13.1 mesh.
const LEVELS = (
    very_low = (h_near = 0.2, h_far = 0.951, nodes = cld(3317, 2)),
    low_mid = (h_near = 0.11, h_far = 0.7733, nodes = cld(3317 + 5568, 2)),
    high_mid = (h_near = 0.0765, h_far = 0.605735, nodes = cld(5568 + 12985, 2)),
)

"""Reproduce a calibrated mesh into a new file; existing files are preserved."""
function generate(density::Symbol, output::AbstractString)
    haskey(LEVELS, density) || throw(ArgumentError("Choose $(join(keys(LEVELS), ", "))."))
    settings = getproperty(LEVELS, density)
    destination = abspath(output)
    ispath(destination) && throw(ArgumentError("Output already exists: $destination"))
    endswith(lowercase(destination), ".msh") || throw(ArgumentError("Output must end in .msh"))
    gmsh.isInitialized() == 0 || error("Run mesh generation in a fresh Julia process.")
    Gmsh.initialize(; finalize_atexit = false)
    try
        version = gmsh.option.getString("General.Version")
        version == "4.13.1" || error("This mesh was calibrated with Gmsh 4.13.1; found $version.")
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.NumThreads", 1)
        for dimension in 1:3
            gmsh.option.setNumber("Mesh.MaxNumThreads$(dimension)D", 1)
        end
        gmsh.option.setNumber("Mesh.RandomSeed", 1)
        gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
        gmsh.option.setNumber("Mesh.Binary", 0)
        mktempdir() do directory
            temporary_mesh = joinpath(directory, "$density.msh")
            build_wing_mesh(;
                chord = 1.0, span = 2.0,
                farfield_x_upstream = 2.5, farfield_x_downstream = 5.0,
                farfield_y = 2.0, farfield_z = 2.0,
                h_near = settings.h_near, h_far = settings.h_far, refine_distance = 1.0,
                filename = temporary_mesh, finalize_gmsh = false,
            )
            lines = readlines(temporary_mesh)
            header = split(lines[findfirst(==("\$Nodes"), lines) + 1])
            nodes = parse(Int, header[2])
            nodes == settings.nodes || error(
                "Expected $(settings.nodes) nodes, generated $nodes. Output was not installed.",
            )
            mkpath(dirname(destination))
            cp(temporary_mesh, destination; force = false)
            println("Generated ", destination, " (", nodes, " nodes)")
            println("SHA-256: ", open(bytes2hex ∘ sha256, destination))
        end
    finally
        Gmsh.finalize()
    end
    return destination
end

function main(args = ARGS)
    if args == ["--help"]
        println("julia --project=. meshes/generation/generate_candidate_mesh.jl very_low|low_mid|high_mid [NEW_OUTPUT.msh]")
        println("Default: meshes/wind_candidates_<density>.msh. Existing files are never overwritten.")
        return
    end
    1 <= length(args) <= 2 || throw(ArgumentError("Expected density and optional output path; see --help."))
    density = Symbol(first(args))
    output = length(args) == 1 ? joinpath(@__DIR__, "..", "wind_candidates_$density.msh") : args[2]
    return generate(density, output)
end

end

if abspath(PROGRAM_FILE) == @__FILE__
    CandidateMeshGeneration.main()
end
