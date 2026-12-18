# Hash-derived positive Int32 seeds have a stable prefix independent of run
# count, process scheduling, and the global RNG. Resolve rare collisions in
# generation order so the persisted list contains distinct seeds.
function experiment_seeds(master_seed::Integer, n_runs::Integer)
    n_runs >= 0 || throw(ArgumentError("n_runs must be nonnegative."))
    n_runs <= typemax(Int32) || throw(ArgumentError("Too many distinct run seeds requested."))
    seeds = Int[]
    used = Set{Int}()
    for index in 1:n_runs
        attempt = 0
        while true
            digest = SHA.sha256("aeroelasticity-run-seed-v1:$master_seed:$index:$attempt")
            raw = foldl((value, byte) -> (value << 8) | UInt64(byte), digest[1:8]; init = UInt64(0))
            seed = Int(mod(raw, UInt64(typemax(Int32)))) + 1
            if !(seed in used)
                push!(seeds, seed)
                push!(used, seed)
                break
            end
            attempt += 1
        end
    end
    return seeds
end

"""Persist the shared ordered seed prefix; extending a study only appends seeds."""
function ensure_seed_manifest(settings)
    requested = experiment_seeds(settings.master_seed, settings.n_runs)
    with_directory_lock(joinpath(settings.output_directory, ".seeds.lock")) do
        path = joinpath(settings.output_directory, "seeds.csv")
        existing = Int[]
        if isfile(path)
            rows = readlines(path)
            !isempty(rows) && rows[1] == "run_index,master_seed,seed" ||
                error("Invalid seed manifest: $path")
            for (index, row) in enumerate(rows[2:end])
                values = parse.(Int, split(row, ','))
                length(values) == 3 && values[1] == index && values[2] == settings.master_seed ||
                    error("Seed manifest does not match master_seed or run order: $path")
                push!(existing, values[3])
            end
            existing == experiment_seeds(settings.master_seed, length(existing)) ||
                error("Seed manifest contains unexpected run seeds: $path")
        end
        if !isfile(path) || length(requested) > length(existing)
            _atomic_write(path) do io
                println(io, "run_index,master_seed,seed")
                for (index, seed) in enumerate(requested)
                    println(io, index, ',', settings.master_seed, ',', seed)
                end
            end
        end
    end
    return requested
end

"""
Randomly shifted Sobol design on [0,1)^4 (columns are material points).
The dedicated RNG never consumes the posterior/acquisition random stream;
one run seed gives exactly the same initial points in every case and mesh.
"""
function initial_design(seed::Integer, n_initial::Integer)
    n_initial >= 1 || throw(ArgumentError("n_initial must be positive."))
    digest = SHA.sha256("aeroelasticity-initial-sobol-shift-v1:$seed")
    rng_seed = foldl((value, byte) -> (value << 8) | UInt64(byte), digest[1:8]; init = UInt64(0))
    rng = Random.MersenneTwister(rng_seed)
    points = Float64.(QuasiMonteCarlo.sample(Int(n_initial), 4, QuasiMonteCarlo.SobolSample()))
    shift = rand(rng, 4)
    return mod.(points .+ shift, 1.0)
end
