const DEFAULT_MATERIAL = CASE1.material_named_tuple(CASE1.REFERENCE_PARAMETERS)

function options(; E = DEFAULT_MATERIAL.E, nu = DEFAULT_MATERIAL.nu,
    h = DEFAULT_MATERIAL.h, rho = DEFAULT_MATERIAL.rho, density = :very_low,
    n_time_steps = 10, time_step_size = 0.01, samples::Integer = 256, seed::Integer = 2026,
    output = joinpath(PROJECT_DIRECTORY, "results", "deformation_and_flow", string(density)),
    blas_threads = 1, verbose_solver = false)
    material = (; E, nu, h, rho)
    all(isfinite, material) && E > 0 && h > 0 && rho > 0 && -1 < nu < 0.5 ||
        throw(ArgumentError("Expected finite E, h, rho > 0 and -1 < nu < 0.5."))
    samples >= 2 || throw(ArgumentError("At least two posterior samples are required."))
    seed >= 0 || throw(ArgumentError("The sampling seed must be nonnegative."))
    isfinite(time_step_size) || throw(ArgumentError("The time step must be finite."))
    settings = forward_settings(; density, n_time_steps, time_step_size,
        output_directory = output, blas_threads, verbose_solver)
    return (; settings, material, samples, seed)
end

function parse_cli(args)
    types = Dict("E" => Float64, "nu" => Float64, "h" => Float64, "rho" => Float64,
        "samples" => Int, "seed" => Int, "output" => String, "density" => Symbol,
        "time-steps" => Int, "time-step-size" => Float64, "blas-threads" => Int)
    kwargs = Dict{Symbol,Any}()
    i = 1
    while i <= length(args)
        parts = split(args[i], '='; limit = 2)
        startswith(parts[1], "--") || throw(ArgumentError("Expected an option, got $(args[i])"))
        name = parts[1][3:end]
        key = name == "time-steps" ? :n_time_steps : Symbol(replace(name, '-' => '_'))
        haskey(kwargs, key) && throw(ArgumentError("Repeated option --$name"))
        if args[i] == "--verbose-solver"
            kwargs[key] = true
        else
            haskey(types, name) || throw(ArgumentError("Unknown option --$name"))
            if length(parts) == 1
                i += 1
                i <= length(args) || throw(ArgumentError("Missing value for --$name"))
            end
            value = length(parts) == 2 ? parts[2] : args[i]
            (isempty(value) || startswith(value, "--")) && throw(ArgumentError("Missing value for --$name"))
            T = types[name]
            kwargs[key] = T in (String, Symbol) ? T(value) : parse(T, value)
        end
        i += 1
    end
    return options(; kwargs...)
end

function main(args = ARGS)
    if "--help" in args || "-h" in args
        println("""
        One coupled solve for a single material and mesh.
        julia --project=. experiments/deformation_and_flow/run.jl
            [--E 70e9] [--nu 0.33] [--h 0.035] [--rho 2700] [--density very_low]
            [--time-steps 10] [--time-step-size 0.01] [--samples 256] [--seed 2026]
            [--output results/deformation_and_flow/<density>] [--blas-threads 1] [--verbose-solver]
        """)
        return
    end
    return run_experiment(parse_cli(args))
end
